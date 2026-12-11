"""
benchmark_forgetting.py
Task 3: Sequential Continual Learning Benchmark on Qwen/Qwen2.5-0.5B-Instruct.
Compares:
  1. Naive Baseline (sequential fine-tuning on a single shared model -> catastrophic forgetting)
  2. 1/8 Static Core + 7/8 SSD-Swapped Skill Slots (zero backward forgetting + O(1) memory)
Also benchmarks memory scaling from N=1 to N=20 SSD skill packs.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from orchestrator import StaticCoreOrchestrator
from skill_vault import SkillVault, get_process_rss_mb, partition_model

DOMAIN_DATA: Dict[str, Dict[str, List[str]]] = {
    "math_skill": {
        "keywords": ["calculate", "solve", "algebra", "equation", "sum", "multiply", "math", "number"],
        "train": [
            "Problem: Solve 3x + 7 = 22. Solution: Subtract 7 to get 3x = 15, so x = 5.",
            "Problem: Compute 18 * 14. Solution: 18 * 10 + 18 * 4 = 180 + 72 = 252.",
            "Problem: What is the area of a triangle with base 10 and height 6? Solution: 0.5 * 10 * 6 = 30.",
            "Problem: Factor x^2 - 9. Solution: (x - 3)(x + 3).",
        ],
        "eval": [
            "Problem: Solve 4x - 5 = 19. Solution: Add 5 to get 4x = 24, so x = 6.",
            "Problem: Compute 15 * 12. Solution: 15 * 10 + 15 * 2 = 180.",
        ],
    },
    "code_skill": {
        "keywords": ["python", "code", "function", "script", "algorithm", "def", "list", "sort"],
        "train": [
            "Task: Write a Python function to reverse a string.\n```python\ndef rev(s: str) -> str:\n    return s[::-1]\n```",
            "Task: Write a Python function to check if n is even.\n```python\ndef is_even(n: int) -> bool:\n    return n % 2 == 0\n```",
            "Task: Write a Python function to compute factorial.\n```python\ndef fact(n: int) -> int:\n    return 1 if n <= 1 else n * fact(n - 1)\n```",
            "Task: Write a Python function to sum a list.\n```python\ndef sum_list(xs: list[int]) -> int:\n    return sum(xs)\n```",
        ],
        "eval": [
            "Task: Write a Python function to find max in a list.\n```python\ndef max_val(xs: list[int]) -> int:\n    return max(xs)\n```",
            "Task: Write a Python function to square a number.\n```python\ndef square(x: int) -> int:\n    return x * x\n```",
        ],
    },
    "science_skill": {
        "keywords": ["physics", "chemistry", "biology", "atom", "cell", "force", "energy", "photosynthesis"],
        "train": [
            "Science Q: What is Newton's second law? A: Force equals mass times acceleration (F = m * a).",
            "Science Q: What organelle produces ATP in cells? A: Mitochondria generate ATP via cellular respiration.",
            "Science Q: What is the chemical formula of water? A: H2O, consisting of two hydrogen atoms and one oxygen atom.",
            "Science Q: What gas do plants absorb for photosynthesis? A: Carbon dioxide (CO2) is absorbed to synthesize glucose.",
        ],
        "eval": [
            "Science Q: What is the SI unit of force? A: The Newton (N), defined as kg * m / s^2.",
            "Science Q: What molecule carries genetic instructions? A: DNA (deoxyribonucleic acid).",
        ],
    },
}


def evaluate_domain_loss(
    model: torch.nn.Module, tokenizer, texts: List[str]
) -> Tuple[float, float]:
    """Return average cross-entropy loss and perplexity on held-out domain samples."""
    model.eval()
    losses = []
    with torch.no_grad():
        for t in texts:
            enc = tokenizer(t, return_tensors="pt")
            out = model(**enc, labels=enc["input_ids"])
            losses.append(out.loss.item())
    avg_loss = sum(losses) / len(losses)
    ppl = math.exp(min(avg_loss, 20.0))
    return avg_loss, ppl


def train_mlp_slot(
    model: torch.nn.Module,
    tokenizer,
    texts: List[str],
    steps: int = 4,
    lr: float = 1e-3,
) -> float:
    """Fine-tune only the active 7/8 MLP slot parameters (1/8 core stays frozen) using batched steps."""
    model.train()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=64)
    labels = enc["input_ids"].clone()
    labels[enc["attention_mask"] == 0] = -100

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=lr, momentum=0.9)
    last_loss = 0.0
    for _ in range(steps):
        optimizer.zero_grad()
        out = model(**enc, labels=labels)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        last_loss = out.loss.item()
    model.eval()
    return last_loss


def run_benchmark(
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
    work_dir: str | Path = "./benchmark_workspace",
    cleanup_vault: bool = True,
) -> dict:
    work_path = Path(work_dir)
    if work_path.exists():
        shutil.rmtree(work_path)
    work_path.mkdir(parents=True, exist_ok=True)

    print(f"=== Loading {model_id} (bfloat16) ===")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    pstats = partition_model(model)

    print(
        f"Model Partition: Total={pstats.total_params:,} | "
        f"Backbone Attn+Norm={pstats.static_backbone_attn_norm_params:,} ({pstats.backbone_core_ratio*100:.1f}%) | "
        f"7/8 MLP Skill Slot={pstats.skill_slot_params:,} ({pstats.backbone_slot_ratio*100:.1f}%)"
    )

    domains = ["math_skill", "code_skill", "science_skill"]

    # 1. Zero-shot eval
    initial_metrics = {}
    for d in domains:
        loss, ppl = evaluate_domain_loss(model, tokenizer, DOMAIN_DATA[d]["eval"])
        initial_metrics[d] = {"loss": round(loss, 4), "ppl": round(ppl, 2)}
    print("Initial (Zero-Shot) Eval:", initial_metrics)

    # Save pristine base 7/8 MLP slot to SSD (max_ram_cache=0 so we measure pure SSD mmap)
    vault = SkillVault(model, vault_dir=work_path / "skill_vault", max_ram_cache=0)
    vault.save_current_slot("base_slot", domain="general", description="Pristine base MLP slot")

    # 2. OURS: 1/8 Frozen Core + Isolated 7/8 SSD-Swapped Skill Slots
    print("\n=== Phase A: Training Isolated 7/8 Skill Slots (Math -> Code -> Science) ===")
    ours_right_after = {}
    for d in domains:
        vault.load_skill("base_slot", force_cold_ssd=True)
        t0 = time.perf_counter()
        train_loss = train_mlp_slot(model, tokenizer, DOMAIN_DATA[d]["train"], steps=4, lr=1e-3)
        train_s = time.perf_counter() - t0
        vault.save_current_slot(
            d,
            domain=d.replace("_skill", ""),
            description=f"Specialized {d} 7/8 MLP weights",
            keywords=DOMAIN_DATA[d]["keywords"],
        )
        ev_loss, ev_ppl = evaluate_domain_loss(model, tokenizer, DOMAIN_DATA[d]["eval"])
        ours_right_after[d] = {"loss": round(ev_loss, 4), "ppl": round(ev_ppl, 2)}
        print(f"  Trained {d} in {train_s:.1f}s (train_loss={train_loss:.4f}) -> eval={ours_right_after[d]}")

    ours_after_all = {}
    swap_latencies_ms = []
    for d in domains:
        tel = vault.load_skill(d, force_cold_ssd=True)
        swap_latencies_ms.append(tel.latency_ms)
        ev_loss, ev_ppl = evaluate_domain_loss(model, tokenizer, DOMAIN_DATA[d]["eval"])
        ours_after_all[d] = {"loss": round(ev_loss, 4), "ppl": round(ev_ppl, 2)}
        vault.unload_skill()

    ours_bwt_loss = sum(
        ours_after_all[d]["loss"] - ours_right_after[d]["loss"] for d in domains[:-1]
    ) / (len(domains) - 1)

    # 3. BASELINE: Naive Sequential Fine-Tuning (Shared MLP Overwrite)
    print("\n=== Phase B: Naive Sequential Baseline (Shared MLP Overwrite) ===")
    vault.load_skill("base_slot", force_cold_ssd=True)
    baseline_right_after = {}
    for d in domains:
        train_mlp_slot(model, tokenizer, DOMAIN_DATA[d]["train"], steps=4, lr=1e-3)
        ev_loss, ev_ppl = evaluate_domain_loss(model, tokenizer, DOMAIN_DATA[d]["eval"])
        baseline_right_after[d] = {"loss": round(ev_loss, 4), "ppl": round(ev_ppl, 2)}
        print(f"  Baseline trained {d} -> immediate eval={baseline_right_after[d]}")

    baseline_after_all = {}
    for d in domains:
        ev_loss, ev_ppl = evaluate_domain_loss(model, tokenizer, DOMAIN_DATA[d]["eval"])
        baseline_after_all[d] = {"loss": round(ev_loss, 4), "ppl": round(ev_ppl, 2)}

    baseline_bwt_loss = sum(
        baseline_after_all[d]["loss"] - baseline_right_after[d]["loss"]
        for d in domains[:-1]
    ) / (len(domains) - 1)

    # 4. N = 1 -> 20 SSD Library Scaling & Constant Memory Verification
    print("\n=== Phase C: Scaling SSD Skill Library N = 1 -> 20 ===")
    scaling_rows = []
    src_file = work_path / "skill_vault" / "math_skill.safetensors"
    for n in range(1, 21):
        if n > 3:
            sid = f"domain_skill_{n:02d}"
            dst_file = work_path / "skill_vault" / f"{sid}.safetensors"
            if not dst_file.exists():
                shutil.copy2(src_file, dst_file)
            vault.register_skill_metadata(
                sid, domain=f"domain_{n}", description="Scaled domain pack", keywords=[sid], file_path=dst_file
            )
        if n in (1, 5, 10, 15, 20):
            target_id = "math_skill" if n <= 3 else f"domain_skill_{n:02d}"
            tel = vault.load_skill(target_id, force_cold_ssd=True)
            disk_mb = sum(
                p.stat().st_size for p in (work_path / "skill_vault").glob("*.safetensors")
            ) / (1024**2)
            scaling_rows.append(
                {
                    "num_skills_on_ssd": n,
                    "disk_vault_mb": round(disk_mb, 1),
                    "active_rss_mb": round(tel.rss_after_mb, 1),
                    "swap_latency_ms": round(tel.latency_ms, 1),
                }
            )
            vault.unload_skill()

    # 5. Orchestrator Multi-Skill Chaining Demo
    print("\n=== Phase D: Orchestrator Multi-Skill Chaining Demo ===")
    orch = StaticCoreOrchestrator(model, tokenizer, vault, max_new_tokens=32)
    compound_prompt = "Solve 4x - 5 = 19 and then write a Python function to square a number."
    trace = orch.execute(compound_prompt, force_cold_ssd=True)
    for st in trace.steps:
        print(f"  [{st.command}] ({st.latency_ms:.1f} ms) {st.output_text[:80]}")

    results = {
        "model_id": model_id,
        "partition": {
            "total_params": pstats.total_params,
            "static_backbone_attn_norm_params": pstats.static_backbone_attn_norm_params,
            "static_embed_params": pstats.static_embed_params,
            "skill_slot_params": pstats.skill_slot_params,
            "backbone_core_pct": round(pstats.backbone_core_ratio * 100, 2),
            "backbone_slot_pct": round(pstats.backbone_slot_ratio * 100, 2),
            "slot_size_mib": round(pstats.slot_bytes / (1024**2), 2),
        },
        "initial_eval": initial_metrics,
        "ours_right_after": ours_right_after,
        "ours_after_all": ours_after_all,
        "ours_avg_forgetting_delta_loss": round(ours_bwt_loss, 6),
        "baseline_right_after": baseline_right_after,
        "baseline_after_all": baseline_after_all,
        "baseline_avg_forgetting_delta_loss": round(baseline_bwt_loss, 6),
        "avg_cold_ssd_swap_ms": round(sum(swap_latencies_ms) / len(swap_latencies_ms), 2),
        "scaling_n1_to_n20": scaling_rows,
        "orchestrator_demo": {
            "prompt": trace.user_prompt,
            "selected_skills": trace.selected_skills,
            "total_time_ms": round(trace.total_time_ms, 1),
            "final_response": trace.final_response,
        },
    }

    out_json = work_path / "benchmark_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full benchmark results to {out_json}")

    if cleanup_vault and (work_path / "skill_vault").exists():
        shutil.rmtree(work_path / "skill_vault")

    return results


if __name__ == "__main__":
    run_benchmark()
