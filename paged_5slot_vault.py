"""
paged_5slot_vault.py
5-Slot Hot Resident Pool + Cold SSD Eviction/Swap Engine on Qwen/Qwen2.5-0.5B-Instruct.

Architecture:
  - 1/8 Static Core: Frozen attention/norm backbone + LRU Paged Skill Orchestrator.
  - 5-Slot Hot Pool (Always Resident in RAM/VRAM, 5 x 18.98 MiB = 94.9 MiB):
      Holds the 5 most-used skills permanently unless evicted on a cold miss.
  - Cold SSD Vault:
      Holds additional skills on SSD. When a skill not in the 5-slot pool is needed,
      the 1/8 core evicts an unneeded resident slot (LRU, excluding skills needed in
      the current request) and swaps the target skill in from SSD.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_skill_vault import get_process_rss_mb


class PagedLoRAMLPLinear(nn.Module):
    """MLP Linear layer with a single active Rank-24 LoRA pointer (points to whichever hot slot is active)."""

    def __init__(self, base_linear: nn.Linear, rank: int = 24) -> None:
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False
        self.rank = rank
        self.scaling = 24.0 / float(rank)
        self._active: list = [None, None]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        A, B = self._active
        if A is None or B is None:
            return out
        return out + F.linear(F.linear(x, A), B) * self.scaling


def attach_paged_mlp(model: nn.Module, rank: int = 24) -> List[Tuple[str, PagedLoRAMLPLinear]]:
    for p in model.parameters():
        p.requires_grad = False
    wrapped: List[Tuple[str, PagedLoRAMLPLinear]] = []
    for layer_idx, layer in enumerate(model.model.layers):
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            orig = getattr(layer.mlp, proj_name)
            mod = PagedLoRAMLPLinear(orig, rank=rank)
            setattr(layer.mlp, proj_name, mod)
            wrapped.append((f"model.layers.{layer_idx}.mlp.{proj_name}", mod))
    return wrapped


class Paged5SlotVault:
    """
    Manages 5 pre-allocated resident skill slots in RAM/VRAM + unbounded cold skills on SSD.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        wrapped_layers: List[Tuple[str, PagedLoRAMLPLinear]],
        vault_dir: str | Path = "./paged_vault",
        capacity: int = 5,
        rank: int = 24,
    ) -> None:
        self.model = model
        self.wrapped = wrapped_layers
        self.vault_dir = Path(vault_dir)
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.capacity = capacity
        self.rank = rank

        # Allocate 5 fixed resident slot buffers in memory (5 x 18.98 MiB)
        dtype = wrapped_layers[0][1].base.weight.dtype
        device = wrapped_layers[0][1].base.weight.device
        self.slots: List[Dict[str, torch.Tensor]] = []
        for _ in range(capacity):
            buf: Dict[str, torch.Tensor] = {}
            for name, mod in wrapped_layers:
                buf[f"{name}.lora_A"] = torch.zeros(
                    (rank, mod.base.in_features), dtype=dtype, device=device
                )
                buf[f"{name}.lora_B"] = torch.zeros(
                    (mod.base.out_features, rank), dtype=dtype, device=device
                )
            self.slots.append(buf)

        # LRU tracking: skill_id -> slot_index (most-recently-used at end)
        self.resident: OrderedDict[str, int] = OrderedDict()
        self.free_slots: List[int] = list(range(capacity))
        self.registry: Dict[str, dict] = {}
        self.active_skill: str | None = None

    def train_and_save_skill(
        self,
        skill_id: str,
        domain: str,
        keywords: List[str],
        train_texts: List[str],
        tok,
        steps: int = 4,
        lr: float = 1e-3,
    ) -> Path:
        """Train an isolated 18.98 MiB Rank-24 skill pack and save to SSD."""
        dtype = self.wrapped[0][1].base.weight.dtype
        device = self.wrapped[0][1].base.weight.device
        train_params: Dict[str, nn.Parameter] = {}
        for name, mod in self.wrapped:
            pA = nn.Parameter(torch.empty((self.rank, mod.base.in_features), dtype=dtype, device=device))
            pB = nn.Parameter(torch.zeros((mod.base.out_features, self.rank), dtype=dtype, device=device))
            nn.init.kaiming_uniform_(pA, a=5**0.5)
            mod._active = [pA, pB]
            train_params[f"{name}.lora_A"] = pA
            train_params[f"{name}.lora_B"] = pB

        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        enc = tok(train_texts, return_tensors="pt", padding=True, truncation=True, max_length=64)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100

        self.model.train()
        opt = torch.optim.AdamW(list(train_params.values()), lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            self.model(**enc, labels=labels).loss.backward()
            torch.nn.utils.clip_grad_norm_(list(train_params.values()), 1.0)
            opt.step()
        self.model.eval()

        out_path = self.vault_dir / f"{skill_id}.safetensors"
        save_file({k: v.detach().contiguous().cpu() for k, v in train_params.items()}, str(out_path))
        for _, mod in self.wrapped:
            mod._active = [None, None]

        self.registry[skill_id] = {
            "skill_id": skill_id,
            "domain": domain,
            "keywords": keywords,
            "path": str(out_path),
            "size_mib": round(out_path.stat().st_size / (1024**2), 2),
        }
        return out_path

    def preload_hot_pool(self, skill_ids: List[str]) -> None:
        """Load the 5 most-used skills permanently into the 5 resident slots."""
        assert len(skill_ids) <= self.capacity
        for sid in skill_ids:
            self.acquire_skill(sid, protected_skills=set(skill_ids))

    def _bind_slot(self, slot_idx: int) -> None:
        buf = self.slots[slot_idx]
        for name, mod in self.wrapped:
            mod._active = [buf[f"{name}.lora_A"], buf[f"{name}.lora_B"]]

    def acquire_skill(self, skill_id: str, protected_skills: Set[str] | None = None) -> dict:
        """
        Ensure `skill_id` is in one of the 5 resident slots and bind it for inference.
        If not resident, evict the LRU resident skill NOT in `protected_skills` and load from SSD.
        """
        protected = protected_skills or set()
        t0 = time.perf_counter()

        if skill_id in self.resident:
            # HOT HIT (0 SSD I/O)
            slot_idx = self.resident[skill_id]
            self.resident.move_to_end(skill_id)
            self._bind_slot(slot_idx)
            self.active_skill = skill_id
            return {
                "skill_id": skill_id,
                "location": "HOT_RESIDENT_POOL",
                "slot_idx": slot_idx,
                "evicted_skill": None,
                "evict_ms": 0.0,
                "ssd_load_ms": 0.0,
                "total_swap_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        # COLD MISS -> Evict an unneeded skill if all 5 slots are occupied
        evicted_skill = None
        t_ev0 = time.perf_counter()
        if self.free_slots:
            slot_idx = self.free_slots.pop(0)
        else:
            victim = None
            for cand in self.resident.keys():
                if cand not in protected and cand != skill_id:
                    victim = cand
                    break
            if victim is None:
                victim = next(iter(self.resident.keys()))
            evicted_skill = victim
            slot_idx = self.resident.pop(victim)
        evict_ms = (time.perf_counter() - t_ev0) * 1000.0

        # Stream needed skill from SSD into the freed slot buffer in-place
        t_ld0 = time.perf_counter()
        path = self.registry[skill_id]["path"]
        buf = self.slots[slot_idx]
        with torch.no_grad():
            with safe_open(path, framework="pt", device="cpu") as f:
                for k, tensor_buf in buf.items():
                    tensor_buf.copy_(f.get_tensor(k))
        ssd_load_ms = (time.perf_counter() - t_ld0) * 1000.0

        self.resident[skill_id] = slot_idx
        self._bind_slot(slot_idx)
        self.active_skill = skill_id

        return {
            "skill_id": skill_id,
            "location": "COLD_SSD_SWAP",
            "slot_idx": slot_idx,
            "evicted_skill": evicted_skill,
            "evict_ms": round(evict_ms, 3),
            "ssd_load_ms": round(ssd_load_ms, 3),
            "total_swap_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }


ALL_SKILLS = [
    # 5 Hot Most-Used Skills
    ("math_skill", "Mathematics", ["math", "solve", "equation", "3x"], ["Solve 3x + 7 = 22. Subtract 7: 3x = 15, x = 5."], ["Solve 4x - 5 = 19. Add 5: 4x = 24, x = 6."]),
    ("python_skill", "Python", ["python", "def", "function", "palindrome"], ["def is_palindrome(s: str) -> bool:\n    return s.lower() == s.lower()[::-1]"], ["def square(x: int) -> int:\n    return x * x"]),
    ("html_skill", "HTML", ["html", "button", "tag", "webpage"], ["<button type=\"button\" class=\"btn\">Click</button>"], ["<nav><a href=\"/\">Home</a></nav>"]),
    ("robotics_skill", "Robotics", ["robotics", "pid", "kalman", "steady-state"], ["PID control uses Ki*integral(e)dt to eliminate steady-state error."], ["Kalman filter alternates prediction and update steps."]),
    ("science_skill", "Science", ["science", "atp", "cell", "mitochondria"], ["Mitochondria generate ATP via cellular respiration."], ["Photosynthesis converts CO2 and water into glucose."]),
    # 5 Cold SSD Skills
    ("cpp_skill", "C++", ["c++", "cpp", "std::vector", "std::"], ["#include <vector>\nint sum_vec(const std::vector<int>& v) { int s=0; for(int x:v) s+=x; return s; }"], ["bool is_even(int n) { return n % 2 == 0; }"]),
    ("quantum_skill", "Quantum Physics", ["quantum", "schrodinger", "wavefunction"], ["Time-independent Schrodinger equation: H|psi> = E|psi>."], ["Heisenberg uncertainty: sigma_x * sigma_p >= hbar / 2."]),
    ("aerospace_skill", "Aerospace", ["rocket", "tsiolkovsky", "orbital"], ["Tsiolkovsky rocket equation: delta_v = Isp * g0 * ln(m0 / mf)."], ["A Hohmann transfer uses two elliptical burns."]),
    ("crypto_skill", "Cryptography", ["rsa", "sha", "cryptography", "hash"], ["SHA-256 outputs a fixed 256-bit cryptographic digest."], ["RSA computes c = m^e mod n and m = c^d mod n."]),
    ("rust_skill", "Rust", ["rust", "mutex", "arc", "borrow"], ["Rust Arc<Mutex<T>> provides thread-safe shared mutable state."], ["Borrowing allows one &mut T or multiple &T."]),
]


def eval_loss(model, tok, texts: List[str]) -> Tuple[float, float]:
    model.eval()
    with torch.no_grad():
        enc = tok(texts, return_tensors="pt", padding=True)
        loss = model(**enc, labels=enc["input_ids"]).loss.item()
    return round(loss, 4), round(math.exp(min(loss, 20.0)), 2)


def generate(model, tok, prompt: str, max_new: int = 48) -> Tuple[str, int, float]:
    t0 = time.perf_counter()
    msgs = [{"role": "system", "content": "You are concise and accurate."}, {"role": "user", "content": prompt}]
    fmt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(fmt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    gen = out[0][enc["input_ids"].shape[1]:]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return tok.decode(gen, skip_special_tokens=True).strip(), len(gen), dt_ms


def run_experiment():
    work_dir = Path("./paged_5slot_workspace")
    if work_dir.exists():
        shutil.rmtree(work_dir)

    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"=== Loading {model_id} (bfloat16) ===")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    wrapped = attach_paged_mlp(model, rank=24)

    vault = Paged5SlotVault(model, wrapped, vault_dir=work_dir / "vault", capacity=5, rank=24)

    # 1. Train all 10 skills (5 Hot + 5 Cold SSD)
    right_after = {}
    for sid, dom, kw, tr, ev in ALL_SKILLS:
        vault.train_and_save_skill(sid, dom, kw, tr, tok, steps=4, lr=1e-3)
        vault.acquire_skill(sid)
        l, ppl = eval_loss(model, tok, ev)
        right_after[sid] = {"loss": l, "ppl": ppl}

    # 2. Preload the 5 most-used skills permanently into the 5 resident slots
    hot_5 = [s[0] for s in ALL_SKILLS[:5]]
    vault.resident.clear()
    vault.free_slots = list(range(5))
    vault.preload_hot_pool(hot_5)
    print("Preloaded 5-Slot Hot Pool:", list(vault.resident.keys()))

    # 3. Verify 0.0000 Forgetting across all 10 skills (even after evictions/swaps!)
    after_all = {}
    for sid, _, _, _, ev in ALL_SKILLS:
        vault.acquire_skill(sid)
        l, ppl = eval_loss(model, tok, ev)
        after_all[sid] = {"loss": l, "ppl": ppl}
    avg_forgetting = sum(
        after_all[s]["loss"] - right_after[s]["loss"] for s in right_after
    ) / len(right_after)

    # Reset hot pool to the 5 most-used skills for clean speed benchmark
    vault.resident.clear()
    vault.free_slots = list(range(5))
    vault.preload_hot_pool(hot_5)

    # 4. Speed & tok/s Benchmark:
    #    A) Hot Resident Skill (python_skill -> already in 5-slot pool)
    #    B) Cold SSD Skill (cpp_skill -> not in 5 slots -> evict 1 unneeded, load from SSD)
    #    C) Mixed Request (python_skill [Hot] + quantum_skill [Cold SSD])
    def run_request(name: str, clauses: List[Tuple[str, str]]):
        protected = {sid for sid, _ in clauses}
        t0 = time.perf_counter()
        events = []
        outputs = []
        total_toks = 0
        total_gen_ms = 0.0
        total_swap_ms = 0.0
        for sid, prompt in clauses:
            ev = vault.acquire_skill(sid, protected_skills=protected)
            txt, ntok, gms = generate(model, tok, prompt, max_new=48)
            total_toks += ntok
            total_gen_ms += gms
            total_swap_ms += ev["total_swap_ms"]
            events.append(ev)
            outputs.append(txt)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "name": name,
            "resident_pool_after": list(vault.resident.keys()),
            "swap_events": events,
            "swap_ms": round(total_swap_ms, 2),
            "gen_ms": round(total_gen_ms, 1),
            "total_ms": round(total_ms, 1),
            "tokens": total_toks,
            "tok_per_sec": round(total_toks / (total_ms / 1000.0), 2),
            "rss_mb": round(get_process_rss_mb(), 1),
            "output_preview": " | ".join(o.replace("\n", " ")[:90] for o in outputs),
        }

    case_hot = run_request("Hot Pool Hit (python_skill in RAM)", [("python_skill", "Write a Python function is_palindrome(s).")])
    case_cold = run_request("Cold SSD Swap (cpp_skill evicts unneeded slot)", [("cpp_skill", "Write a C++ function using std::vector to sum integers.")])
    case_mixed = run_request("Mixed (python_skill Hot + quantum_skill Cold SSD)", [
        ("python_skill", "Write a Python function square(x)."),
        ("quantum_skill", "State the time-independent Schrodinger equation."),
    ])

    results = {
        "hot_pool_size": 5,
        "total_skills": 10,
        "pack_size_mib": 18.98,
        "hot_pool_total_mib": round(5 * 18.98, 2),
        "avg_forgetting_delta_loss": round(avg_forgetting, 6),
        "case_hot_ram": case_hot,
        "case_cold_ssd_evict_swap": case_cold,
        "case_mixed_hot_plus_cold": case_mixed,
    }
    with open("paged_5slot_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    shutil.rmtree(work_dir)
    print("\n=== RESULTS ===\n" + json.dumps(results, indent=2))


if __name__ == "__main__":
    run_experiment()
