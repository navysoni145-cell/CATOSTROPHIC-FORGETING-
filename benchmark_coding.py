"""
benchmark_coding.py
Sequential Continual Learning Benchmark for Coding Sub-Skills on Qwen/Qwen2.5-0.5B-Instruct:
  Order: HTML (html_skill) -> Python (python_skill) -> C++ (cpp_skill)
Compares:
  1. Naive Sequential Baseline (shared MLP overwrite -> backward forgetting across languages)
  2. 1/8 Static Core + 7/8 SSD-Swapped Skill Slots (zero backward forgetting + O(1) memory)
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
from skill_vault import SkillVault, partition_model

CODING_DOMAINS: Dict[str, Dict[str, List[str]]] = {
    "html_skill": {
        "keywords": ["html", "webpage", "div", "button", "form", "tag", "css", "dom"],
        "train": [
            "HTML Task: Create a semantic card.\n```html\n<article class=\"card\"><h2>Title</h2><p>Body</p></article>\n```",
            "HTML Task: Create a login form.\n```html\n<form action=\"/login\" method=\"post\"><input type=\"email\" required><button type=\"submit\">Go</button></form>\n```",
            "HTML Task: Create a navigation bar.\n```html\n<nav><ul><li><a href=\"/\">Home</a></li><li><a href=\"/docs\">Docs</a></li></ul></nav>\n```",
            "HTML Task: Create a data table.\n```html\n<table><thead><tr><th>Name</th><th>Score</th></tr></thead><tbody><tr><td>A</td><td>95</td></tr></tbody></table>\n```",
        ],
        "eval": [
            "HTML Task: Create a primary action button.\n```html\n<button type=\"button\" class=\"btn-primary\">Save</button>\n```",
            "HTML Task: Create a footer with copyright.\n```html\n<footer><small>&copy; 2026 Research Lab</small></footer>\n```",
        ],
    },
    "python_skill": {
        "keywords": ["python", "def", "list", "dict", "py", "comprehension", "lambda"],
        "train": [
            "Python Task: Square even numbers in a list.\n```python\ndef even_squares(xs: list[int]) -> list[int]:\n    return [x * x for x in xs if x % 2 == 0]\n```",
            "Python Task: Count word frequencies.\n```python\nfrom collections import Counter\ndef word_freq(words: list[str]) -> dict[str, int]:\n    return dict(Counter(words))\n```",
            "Python Task: Merge two dictionaries.\n```python\ndef merge_dicts(a: dict, b: dict) -> dict:\n    return {**a, **b}\n```",
            "Python Task: Flatten a 2D list.\n```python\ndef flatten(grid: list[list[int]]) -> list[int]:\n    return [item for row in grid for item in row]\n```",
        ],
        "eval": [
            "Python Task: Check if a string is a palindrome.\n```python\ndef is_palindrome(s: str) -> bool:\n    return s == s[::-1]\n```",
            "Python Task: Compute Fibonacci iteratively.\n```python\ndef fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```",
        ],
    },
    "cpp_skill": {
        "keywords": ["c++", "cpp", "std::", "vector", "template", "cout", "include"],
        "train": [
            "C++ Task: Sort a vector in descending order.\n```cpp\n#include <algorithm>\n#include <vector>\nvoid sort_desc(std::vector<int>& v) {\n    std::sort(v.rbegin(), v.rend());\n}\n```",
            "C++ Task: Sum elements of a vector.\n```cpp\n#include <numeric>\n#include <vector>\nint sum_vec(const std::vector<int>& v) {\n    return std::accumulate(v.begin(), v.end(), 0);\n}\n```",
            "C++ Task: Generic max template.\n```cpp\ntemplate <typename T>\nT max_val(T a, T b) {\n    return (a > b) ? a : b;\n}\n```",
            "C++ Task: Count frequencies with unordered_map.\n```cpp\n#include <unordered_map>\n#include <vector>\nstd::unordered_map<int, int> freq(const std::vector<int>& v) {\n    std::unordered_map<int, int> m;\n    for (int x : v) m[x]++;\n    return m;\n}\n```",
        ],
        "eval": [
            "C++ Task: Reverse a std::string in place.\n```cpp\n#include <algorithm>\n#include <string>\nvoid rev_str(std::string& s) {\n    std::reverse(s.begin(), s.end());\n}\n```",
            "C++ Task: Check if a number is even.\n```cpp\nbool is_even(int n) {\n    return (n % 2) == 0;\n}\n```",
        ],
    },
}


def evaluate_domain_loss(
    model: torch.nn.Module, tokenizer, texts: List[str]
) -> Tuple[float, float]:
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
    steps: int = 5,
    lr: float = 1e-3,
) -> float:
    model.train()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=80)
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


def run_coding_benchmark(
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
    work_dir: str | Path = "./coding_benchmark_workspace",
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

    domains = ["html_skill", "python_skill", "cpp_skill"]

    # 1. Zero-shot eval
    initial_metrics = {}
    for d in domains:
        loss, ppl = evaluate_domain_loss(model, tokenizer, CODING_DOMAINS[d]["eval"])
        initial_metrics[d] = {"loss": round(loss, 4), "ppl": round(ppl, 2)}
    print("Initial (Zero-Shot) Coding Eval:", initial_metrics)

    vault = SkillVault(model, vault_dir=work_path / "skill_vault", max_ram_cache=0)
    vault.save_current_slot("base_slot", domain="general", description="Pristine base MLP slot")

    # 2. OURS: 1/8 Frozen Core + Isolated 7/8 SSD-Swapped Skill Slots (HTML -> Python -> C++)
    print("\n=== Phase A: Training Coding Skill Slots (HTML -> Python -> C++) ===")
    ours_right_after = {}
    train_times = {}
    for d in domains:
        vault.load_skill("base_slot", force_cold_ssd=True)
        t0 = time.perf_counter()
        train_loss = train_mlp_slot(model, tokenizer, CODING_DOMAINS[d]["train"], steps=5, lr=1e-3)
        train_s = time.perf_counter() - t0
        train_times[d] = round(train_s, 2)
        vault.save_current_slot(
            d,
            domain=d.replace("_skill", ""),
            description=f"Specialized {d} 7/8 MLP weights",
            keywords=CODING_DOMAINS[d]["keywords"],
        )
        ev_loss, ev_ppl = evaluate_domain_loss(model, tokenizer, CODING_DOMAINS[d]["eval"])
        ours_right_after[d] = {"loss": round(ev_loss, 4), "ppl": round(ev_ppl, 2)}
        print(f"  Trained {d} in {train_s:.1f}s (train_loss={train_loss:.4f}) -> eval={ours_right_after[d]}")

    ours_after_all = {}
    swap_latencies_ms = {}
    rss_per_swap_mb = {}
    for d in domains:
        tel = vault.load_skill(d, force_cold_ssd=True)
        swap_latencies_ms[d] = round(tel.latency_ms, 2)
        rss_per_swap_mb[d] = round(tel.rss_after_mb, 1)
        ev_loss, ev_ppl = evaluate_domain_loss(model, tokenizer, CODING_DOMAINS[d]["eval"])
        ours_after_all[d] = {"loss": round(ev_loss, 4), "ppl": round(ev_ppl, 2)}
        vault.unload_skill()

    ours_bwt_loss = sum(
        ours_after_all[d]["loss"] - ours_right_after[d]["loss"] for d in domains[:-1]
    ) / (len(domains) - 1)

    # 3. BASELINE: Naive Sequential Fine-Tuning (HTML -> Python -> C++ overwriting shared weights)
    print("\n=== Phase B: Naive Sequential Baseline (HTML -> Python -> C++ Shared Overwrite) ===")
    vault.load_skill("base_slot", force_cold_ssd=True)
    baseline_right_after = {}
    for d in domains:
        train_mlp_slot(model, tokenizer, CODING_DOMAINS[d]["train"], steps=5, lr=1e-3)
        ev_loss, ev_ppl = evaluate_domain_loss(model, tokenizer, CODING_DOMAINS[d]["eval"])
        baseline_right_after[d] = {"loss": round(ev_loss, 4), "ppl": round(ev_ppl, 2)}
        print(f"  Baseline trained {d} -> immediate eval={baseline_right_after[d]}")

    baseline_after_all = {}
    for d in domains:
        ev_loss, ev_ppl = evaluate_domain_loss(model, tokenizer, CODING_DOMAINS[d]["eval"])
        baseline_after_all[d] = {"loss": round(ev_loss, 4), "ppl": round(ev_ppl, 2)}

    baseline_bwt_loss = sum(
        baseline_after_all[d]["loss"] - baseline_right_after[d]["loss"]
        for d in domains[:-1]
    ) / (len(domains) - 1)

    # 4. Multi-Language Orchestrator Chaining Demo (HTML -> Python -> C++)
    print("\n=== Phase C: Multi-Language Coding Orchestrator Demo ===")
    orch = StaticCoreOrchestrator(model, tokenizer, vault, max_new_tokens=36)
    prompt = (
        "Create an HTML button tag; then write a Python function to check a palindrome; "
        "and then write a C++ function using std::string to check if a number is even."
    )
    trace = orch.execute(prompt, force_cold_ssd=True)
    for st in trace.steps:
        print(f"  [{st.command}] ({st.latency_ms:.1f} ms) {st.output_text[:90]}")

    results = {
        "model_id": model_id,
        "sequence": ["html_skill", "python_skill", "cpp_skill"],
        "slot_size_mib": round(pstats.slot_bytes / (1024**2), 2),
        "initial_eval": initial_metrics,
        "train_time_s": train_times,
        "ours_right_after": ours_right_after,
        "ours_after_all": ours_after_all,
        "ours_avg_forgetting_delta_loss": round(ours_bwt_loss, 6),
        "baseline_right_after": baseline_right_after,
        "baseline_after_all": baseline_after_all,
        "baseline_avg_forgetting_delta_loss": round(baseline_bwt_loss, 6),
        "cold_ssd_swap_ms": swap_latencies_ms,
        "active_rss_mb": rss_per_swap_mb,
        "orchestrator_demo": {
            "prompt": trace.user_prompt,
            "selected_skills": trace.selected_skills,
            "total_time_ms": round(trace.total_time_ms, 1),
            "steps": [
                {
                    "command": s.command,
                    "latency_ms": round(s.latency_ms, 2),
                    "output_preview": s.output_text[:120],
                }
                for s in trace.steps
            ],
        },
    }

    out_json = work_path / "coding_benchmark_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved coding benchmark results to {out_json}")

    if cleanup_vault and (work_path / "skill_vault").exists():
        shutil.rmtree(work_path / "skill_vault")

    return results


if __name__ == "__main__":
    run_coding_benchmark()
