"""
benchmark_sequential_vs_subslot.py
Head-to-head timing & quality comparison on Qwen/Qwen2.5-0.5B-Instruct (bfloat16):
  Mode A (Sequential 1-by-1 + Merge):
    Each skill uses the full Rank-24 slot (18.98 MiB). For K skills, loads/runs/unloads
    one by one and merges outputs.
  Mode B (Divided-Portion Sub-Slotting, e.g., 7/8 / 2 = Rank-12 + Rank-12 = 18.98 MiB):
    Divides the 18.98 MiB slot budget equally among K active skills, loads all K
    sub-slots together ONCE, and generates a single unified response in one pass.
Tests both a 2-skill prompt (Math + Python) and a 3-skill prompt (Math + Python + Robotics).
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from chatbot_server import SKILL_DATASETS, eval_loss
from lora_skill_vault import get_process_rss_mb


class ComposableLoRAMLPLinear(nn.Module):
    """
    Pre-allocated Rank-24 LoRA slot on an MLP projection.
    Supports either:
      - 1 full Rank-24 skill (slice [0:24]), OR
      - K divided sub-slots packed side-by-side (e.g., 2x Rank-12 or 3x Rank-8)
        using active_rank <= max_rank.
    """

    def __init__(self, base_linear: nn.Linear, max_rank: int = 24, alpha: float = 24.0) -> None:
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

        self.max_rank = max_rank
        self.active_rank = max_rank
        self.scaling = alpha / float(max_rank)
        dtype = base_linear.weight.dtype
        device = base_linear.weight.device

        self.lora_A = nn.Parameter(
            torch.empty((max_rank, base_linear.in_features), dtype=dtype, device=device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((base_linear.out_features, max_rank), dtype=dtype, device=device)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        r = self.active_rank
        if r <= 0:
            return base_out
        A = self.lora_A[:r, :]
        B = self.lora_B[:, :r]
        lora_out = F.linear(F.linear(x, A), B) * (24.0 / float(r))
        return base_out + lora_out


def attach_composable_slots(model: nn.Module, max_rank: int = 24) -> None:
    for p in model.parameters():
        p.requires_grad = False
    for layer in model.model.layers:
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            orig = getattr(layer.mlp, proj_name)
            if not isinstance(orig, ComposableLoRAMLPLinear):
                setattr(layer.mlp, proj_name, ComposableLoRAMLPLinear(orig, max_rank=max_rank))


def set_active_rank(model: nn.Module, rank: int) -> None:
    for m in model.modules():
        if isinstance(m, ComposableLoRAMLPLinear):
            m.active_rank = rank


def reset_slot_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.zero_()
            elif "lora_A" in n:
                nn.init.kaiming_uniform_(p, a=5**0.5)


def train_subslot(model, tok, texts: List[str], rank: int, steps: int = 4, lr: float = 1e-3) -> None:
    set_active_rank(model, rank)
    reset_slot_weights(model)
    model.train()
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=64)
    labels = enc["input_ids"].clone()
    labels[enc["attention_mask"] == 0] = -100
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        out = model(**enc, labels=labels)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
    model.eval()


def save_subslot(model, rank: int, out_path: Path) -> float:
    tensors = {}
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_A" in n:
                tensors[n] = p[:rank, :].detach().contiguous().cpu()
            elif "lora_B" in n:
                tensors[n] = p[:, :rank].detach().contiguous().cpu()
    save_file(tensors, str(out_path))
    return round(out_path.stat().st_size / (1024**2), 2)


def load_single_slot(model, path: Path, rank: int) -> float:
    t0 = time.perf_counter()
    set_active_rank(model, rank)
    params = {n: p for n, p in model.named_parameters() if ("lora_A" in n or "lora_B" in n)}
    with torch.no_grad():
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for n, p in params.items():
                t = f.get_tensor(n)
                if "lora_A" in n:
                    p[:rank, :].copy_(t)
                else:
                    p[:, :rank].copy_(t)
    return (time.perf_counter() - t0) * 1000.0


def load_divided_subslots(model, paths: List[Path], sub_rank: int) -> float:
    """Pack K sub-slots side-by-side into the single Rank-24 slot buffer simultaneously."""
    t0 = time.perf_counter()
    total_r = sub_rank * len(paths)
    set_active_rank(model, total_r)
    params = {n: p for n, p in model.named_parameters() if ("lora_A" in n or "lora_B" in n)}
    with torch.no_grad():
        for idx, path in enumerate(paths):
            start = idx * sub_rank
            end = start + sub_rank
            with safe_open(str(path), framework="pt", device="cpu") as f:
                for n, p in params.items():
                    t = f.get_tensor(n)
                    if "lora_A" in n:
                        p[start:end, :].copy_(t)
                    else:
                        p[:, start:end].copy_(t)
    return (time.perf_counter() - t0) * 1000.0


def unload_slot(model) -> float:
    t0 = time.perf_counter()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.zero_()
    return (time.perf_counter() - t0) * 1000.0


def generate_text(model, tok, prompt: str, max_new_tokens: int) -> Tuple[str, int, float]:
    t0 = time.perf_counter()
    msgs = [
        {"role": "system", "content": "You are a concise, accurate technical assistant."},
        {"role": "user", "content": prompt},
    ]
    fmt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(fmt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id
        )
    gen = out[0][enc["input_ids"].shape[1]:]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return tok.decode(gen, skip_special_tokens=True).strip(), len(gen), dt_ms


def run_comparison():
    work_dir = Path("./seq_vs_subslot_workspace")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"=== Loading {model_id} (bfloat16) ===")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    attach_composable_slots(model, max_rank=24)

    skills = ["math_skill", "python_skill", "robotics_skill"]
    # Train full Rank-24 (18.98 MiB), Half Rank-12 (9.49 MiB), and Third Rank-8 (6.33 MiB) packs
    pack_sizes = {}
    for rank, tag in [(24, "r24"), (12, "r12"), (8, "r8")]:
        for sid in skills:
            train_subslot(model, tok, SKILL_DATASETS[sid]["train"], rank=rank, steps=4, lr=1e-3)
            out_p = work_dir / f"{sid}_{tag}.safetensors"
            sz = save_subslot(model, rank=rank, out_path=out_p)
            pack_sizes[f"{sid}_{tag}"] = sz
            unload_slot(model)
    print("Trained & saved packs (MiB):", pack_sizes)

    # Verify zero forgetting for all 3 rank tiers
    forgetting_check = {}
    for rank, tag in [(24, "r24"), (12, "r12"), (8, "r8")]:
        per_skill = {}
        for sid in skills:
            load_single_slot(model, work_dir / f"{sid}_{tag}.safetensors", rank=rank)
            l, ppl = eval_loss(model, tok, SKILL_DATASETS[sid]["eval"])
            per_skill[sid] = {"loss": l, "ppl": ppl}
            unload_slot(model)
        forgetting_check[tag] = per_skill

    # ------------------------------------------------------------------
    # TEST 1: 2-Skill Prompt (Math + Python)
    # ------------------------------------------------------------------
    p2_full = (
        "Solve the linear equation 3x + 7 = 22 step by step, and write a Python function "
        "solve_linear(a, b, c) that solves ax + b = c."
    )
    p2_clauses = [
        ("math_skill", "Solve the linear equation 3x + 7 = 22 step by step."),
        ("python_skill", "Write a Python function solve_linear(a, b, c) that solves ax + b = c."),
    ]

    # Mode A (2-skill sequential 1-by-1 + merge)
    t0 = time.perf_counter()
    seq2_swap_ms = 0.0
    seq2_gen_ms = 0.0
    seq2_toks = 0
    seq2_parts = []
    for sid, cl in p2_clauses:
        seq2_swap_ms += load_single_slot(model, work_dir / f"{sid}_r24.safetensors", rank=24)
        txt, ntok, gms = generate_text(model, tok, cl, max_new_tokens=64)
        seq2_gen_ms += gms
        seq2_toks += ntok
        seq2_parts.append(txt)
        seq2_swap_ms += unload_slot(model)
    seq2_total_ms = (time.perf_counter() - t0) * 1000.0
    seq2_rss = get_process_rss_mb()

    # Mode B (2-skill divided 7/8 / 2 = Rank-12 + Rank-12 loaded together, 1 joint pass)
    t0 = time.perf_counter()
    div2_swap_ms = load_divided_subslots(
        model,
        [work_dir / "math_skill_r12.safetensors", work_dir / "python_skill_r12.safetensors"],
        sub_rank=12,
    )
    div2_txt, div2_toks, div2_gen_ms = generate_text(model, tok, p2_full, max_new_tokens=128)
    div2_swap_ms += unload_slot(model)
    div2_total_ms = (time.perf_counter() - t0) * 1000.0
    div2_rss = get_process_rss_mb()

    # ------------------------------------------------------------------
    # TEST 2: 3-Skill Prompt (Math + Python + Robotics)
    # ------------------------------------------------------------------
    p3_full = (
        "Solve 3x + 7 = 22; write a Python function solve_linear(a, b, c); "
        "and explain how the integral term Ki in a PID controller removes steady-state error."
    )
    p3_clauses = [
        ("math_skill", "Solve 3x + 7 = 22."),
        ("python_skill", "Write a Python function solve_linear(a, b, c) that solves ax + b = c."),
        ("robotics_skill", "Explain how the integral term Ki in a PID controller removes steady-state error."),
    ]

    # Mode A (3-skill sequential 1-by-1 + merge)
    t0 = time.perf_counter()
    seq3_swap_ms = 0.0
    seq3_gen_ms = 0.0
    seq3_toks = 0
    seq3_parts = []
    for sid, cl in p3_clauses:
        seq3_swap_ms += load_single_slot(model, work_dir / f"{sid}_r24.safetensors", rank=24)
        txt, ntok, gms = generate_text(model, tok, cl, max_new_tokens=56)
        seq3_gen_ms += gms
        seq3_toks += ntok
        seq3_parts.append(txt)
        seq3_swap_ms += unload_slot(model)
    seq3_total_ms = (time.perf_counter() - t0) * 1000.0
    seq3_rss = get_process_rss_mb()

    # Mode B (3-skill divided 7/8 / 3 = Rank-8 x 3 loaded together, 1 joint pass)
    t0 = time.perf_counter()
    div3_swap_ms = load_divided_subslots(
        model,
        [
            work_dir / "math_skill_r8.safetensors",
            work_dir / "python_skill_r8.safetensors",
            work_dir / "robotics_skill_r8.safetensors",
        ],
        sub_rank=8,
    )
    div3_txt, div3_toks, div3_gen_ms = generate_text(model, tok, p3_full, max_new_tokens=168)
    div3_swap_ms += unload_slot(model)
    div3_total_ms = (time.perf_counter() - t0) * 1000.0
    div3_rss = get_process_rss_mb()

    results = {
        "pack_sizes_mib": pack_sizes,
        "forgetting_eval_by_rank": forgetting_check,
        "test_2_skills": {
            "sequential_1_by_1": {
                "slot_budget": "24/24 per step (18.98 MiB x 2 swaps)",
                "swap_ms": round(seq2_swap_ms, 2),
                "gen_ms": round(seq2_gen_ms, 1),
                "total_ms": round(seq2_total_ms, 1),
                "tokens": seq2_toks,
                "tok_per_sec": round(seq2_toks / (seq2_total_ms / 1000.0), 2),
                "rss_mb": round(seq2_rss, 1),
                "output": "\n\n".join(seq2_parts),
            },
            "divided_7_over_2_subslots": {
                "slot_budget": "12+12 = 24 simultaneous (9.49 + 9.49 = 18.98 MiB)",
                "swap_ms": round(div2_swap_ms, 2),
                "gen_ms": round(div2_gen_ms, 1),
                "total_ms": round(div2_total_ms, 1),
                "tokens": div2_toks,
                "tok_per_sec": round(div2_toks / (div2_total_ms / 1000.0), 2),
                "rss_mb": round(div2_rss, 1),
                "output": div2_txt,
            },
        },
        "test_3_skills": {
            "sequential_1_by_1": {
                "slot_budget": "24/24 per step (18.98 MiB x 3 swaps)",
                "swap_ms": round(seq3_swap_ms, 2),
                "gen_ms": round(seq3_gen_ms, 1),
                "total_ms": round(seq3_total_ms, 1),
                "tokens": seq3_toks,
                "tok_per_sec": round(seq3_toks / (seq3_total_ms / 1000.0), 2),
                "rss_mb": round(seq3_rss, 1),
                "output": "\n\n".join(seq3_parts),
            },
            "divided_7_over_3_subslots": {
                "slot_budget": "8+8+8 = 24 simultaneous (6.33 x 3 = 18.98 MiB)",
                "swap_ms": round(div3_swap_ms, 2),
                "gen_ms": round(div3_gen_ms, 1),
                "total_ms": round(div3_total_ms, 1),
                "tokens": div3_toks,
                "tok_per_sec": round(div3_toks / (div3_total_ms / 1000.0), 2),
                "rss_mb": round(div3_rss, 1),
                "output": div3_txt,
            },
        },
    }

    with open("seq_vs_subslot_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    shutil.rmtree(work_dir)
    print("\n=== DONE ===\n" + json.dumps(results, indent=2))


if __name__ == "__main__":
    run_comparison()
