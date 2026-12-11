"""
benchmark_10_skills.py
10-Domain Continual Learning & Orchestration Benchmark on Qwen/Qwen2.5-0.5B-Instruct:
  1. adv_math_skill (High-End Math)
  2. quantum_physics_skill (High-End Physics)
  3. robotics_skill (Robotics & Control)
  4. aerospace_skill (Aerospace & Orbital Mechanics)
  5. ml_systems_skill (ML Systems)
  6. cryptography_skill (Cryptography)
  7. bioinformatics_skill (Computational Biology)
  8. rust_systems_skill (Rust Systems)
  9. embedded_fpga_skill (Embedded & Digital Logic)
 10. econometrics_skill (Quantitative Finance)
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

TEN_DOMAINS: Dict[str, Dict[str, List[str]]] = {
    "adv_math_skill": {
        "keywords": ["eigenvalue", "matrix", "taylor", "stokes", "calculus", "integral", "manifold"],
        "train": [
            "Math: The eigenvalues of [[2,1],[1,2]] satisfy det([[2-L,1],[1,2-L]]) = (2-L)^2 - 1 = 0, giving L=3 and L=1.",
            "Math: Taylor series of e^x around 0 is sum_{n=0}^inf x^n / n! = 1 + x + x^2/2 + x^3/6.",
            "Math: Stokes' theorem relates the surface integral of curl F over S to the line integral of F around dS.",
        ],
        "eval": [
            "Math: For a symmetric matrix A, all eigenvalues are real and eigenvectors for distinct eigenvalues are orthogonal.",
        ],
    },
    "quantum_physics_skill": {
        "keywords": ["schrodinger", "quantum", "lorentz", "maxwell", "heisenberg", "wavefunction", "hamiltonian"],
        "train": [
            "Physics: The time-independent Schrodinger equation is H|psi> = E|psi>, where H = -hbar^2/(2m) nabla^2 + V.",
            "Physics: Heisenberg's uncertainty principle states sigma_x * sigma_p >= hbar / 2.",
            "Physics: Gauss's law for magnetism in Maxwell's equations is div(B) = 0, meaning no magnetic monopoles.",
        ],
        "eval": [
            "Physics: Lorentz factor gamma = 1 / sqrt(1 - v^2 / c^2) governs time dilation in special relativity.",
        ],
    },
    "robotics_skill": {
        "keywords": ["kalman", "pid", "kinematics", "slam", "robot", "jacobian", "controller"],
        "train": [
            "Robotics: A Kalman filter alternates prediction (x_hat = F*x + B*u, P = F*P*F^T + Q) and measurement update.",
            "Robotics: A PID controller computes u(t) = Kp*e(t) + Ki*integral(e)dt + Kd*de/dt; Ki eliminates steady-state error.",
            "Robotics: Forward kinematics maps joint angles q to end-effector pose via homogeneous transforms T(q).",
        ],
        "eval": [
            "Robotics: The manipulator Jacobian J relates joint velocities q_dot to end-effector twist v = J(q)*q_dot.",
        ],
    },
    "aerospace_skill": {
        "keywords": ["rocket", "tsiolkovsky", "orbital", "hohmann", "mach", "delta-v", "aerospace"],
        "train": [
            "Aerospace: Tsiolkovsky rocket equation is delta_v = Isp * g0 * ln(m0 / mf).",
            "Aerospace: A Hohmann transfer uses two elliptical-tangent burns to move between coplanar circular orbits.",
            "Aerospace: Mach number M = v / a is the ratio of flow velocity to the local speed of sound.",
        ],
        "eval": [
            "Aerospace: Specific impulse Isp measures thrust per unit propellant weight flow rate in seconds.",
        ],
    },
    "ml_systems_skill": {
        "keywords": ["attention", "transformer", "adamw", "lora", "flashattention", "gradient", "tensor"],
        "train": [
            "ML: Scaled dot-product attention computes softmax((Q * K^T) / sqrt(d_k)) * V.",
            "ML: LoRA freezes pretrained W0 and learns low-rank update B*A where rank r << min(d, k).",
            "ML: FlashAttention tiles Q, K, V into SRAM to avoid materializing the O(N^2) attention matrix in HBM.",
        ],
        "eval": [
            "ML: AdamW decouples weight decay from the adaptive first and second moment gradient updates.",
        ],
    },
    "cryptography_skill": {
        "keywords": ["rsa", "diffie", "sha", "cipher", "modular", "elliptic", "cryptography"],
        "train": [
            "Crypto: RSA encryption computes c = m^e mod n and decryption computes m = c^d mod n where e*d = 1 mod phi(n).",
            "Crypto: Diffie-Hellman establishes shared secret g^(ab) mod p over an insecure channel.",
            "Crypto: SHA-256 produces a 256-bit collision-resistant cryptographic digest.",
        ],
        "eval": [
            "Crypto: Elliptic-curve Diffie-Hellman (ECDH) achieves smaller keys than RSA for equivalent security.",
        ],
    },
    "bioinformatics_skill": {
        "keywords": ["crispr", "dna", "rna", "protein", "alignment", "smith-waterman", "genome"],
        "train": [
            "Bio: Smith-Waterman performs local sequence alignment via dynamic programming with zero-clamped scores.",
            "Bio: CRISPR-Cas9 uses a guide RNA to direct Cas9 endonuclease to a target DNA PAM site.",
            "Bio: Transcripts Per Million (TPM) normalizes RNA-seq read counts for gene length and sequencing depth.",
        ],
        "eval": [
            "Bio: RMSD measures the root-mean-square deviation between aligned 3D atomic coordinates of proteins.",
        ],
    },
    "rust_systems_skill": {
        "keywords": ["rust", "borrow", "mutex", "arc", "ownership", "lifetime", "cargo"],
        "train": [
            "Rust: Ownership guarantees memory safety at compile time without a garbage collector.",
            "Rust: Arc<Mutex<T>> enables thread-safe shared mutable state across concurrent tasks.",
            "Rust: Result<T, E> enforces explicit error handling via match or the ? propagation operator.",
        ],
        "eval": [
            "Rust: Borrowing allows either one mutable reference (&mut T) or multiple immutable references (&T).",
        ],
    },
    "embedded_fpga_skill": {
        "keywords": ["spi", "i2c", "pwm", "verilog", "fpga", "dma", "microcontroller"],
        "train": [
            "Embedded: SPI uses SCLK, MOSI, MISO, and CS lines for full-duplex synchronous serial communication.",
            "Embedded: PWM controls average power delivered to a load by varying the duty cycle D = Ton / T.",
            "Embedded: DMA transfers peripheral data directly to RAM without stalling the CPU.",
        ],
        "eval": [
            "Embedded: A Verilog D flip-flop updates q <= d on posedge clk.",
        ],
    },
    "econometrics_skill": {
        "keywords": ["black-scholes", "sharpe", "ols", "arima", "volatility", "regression", "finance"],
        "train": [
            "Finance: Sharpe ratio = (E[Rp] - Rf) / sigma_p measures excess return per unit of portfolio volatility.",
            "Finance: OLS estimates beta_hat = (X^T X)^(-1) X^T y by minimizing squared residuals.",
            "Finance: Black-Scholes prices European options assuming geometric Brownian motion and constant volatility.",
        ],
        "eval": [
            "Finance: An ARIMA(p, d, q) model combines autoregression, differencing, and moving-average terms.",
        ],
    },
}


def evaluate_domain_loss(model, tokenizer, texts: List[str]) -> Tuple[float, float]:
    model.eval()
    losses = []
    with torch.no_grad():
        for t in texts:
            enc = tokenizer(t, return_tensors="pt")
            out = model(**enc, labels=enc["input_ids"])
            losses.append(out.loss.item())
    avg_loss = sum(losses) / len(losses)
    return avg_loss, math.exp(min(avg_loss, 20.0))


def train_mlp_slot(model, tokenizer, texts: List[str], steps: int = 3, lr: float = 1e-3) -> float:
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


def run_10_skill_benchmark(
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
    work_dir: str | Path = "./ten_skills_workspace",
    cleanup_vault: bool = True,
) -> dict:
    work_path = Path(work_dir)
    if work_path.exists():
        shutil.rmtree(work_path)
    work_path.mkdir(parents=True, exist_ok=True)

    print(f"=== Loading {model_id} (bfloat16) ===")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    pstats = partition_model(model)

    domains = list(TEN_DOMAINS.keys())
    initial_eval = {}
    for d in domains:
        loss, ppl = evaluate_domain_loss(model, tok, TEN_DOMAINS[d]["eval"])
        initial_eval[d] = {"loss": round(loss, 4), "ppl": round(ppl, 2)}

    vault = SkillVault(model, vault_dir=work_path / "skill_vault", max_ram_cache=0)
    vault.save_current_slot("base_slot", domain="general", description="Base MLP slot")

    # Phase A: Train 10 isolated 7/8 SSD skill packs
    print("\n=== Phase A: Training 10 Isolated 7/8 Skill Slots ===")
    ours_right_after = {}
    for idx, d in enumerate(domains, 1):
        vault.load_skill("base_slot", force_cold_ssd=True)
        t0 = time.perf_counter()
        tr_loss = train_mlp_slot(model, tok, TEN_DOMAINS[d]["train"], steps=3, lr=1e-3)
        dt = time.perf_counter() - t0
        vault.save_current_slot(
            d,
            domain=d.replace("_skill", ""),
            description=f"7/8 skill pack for {d}",
            keywords=TEN_DOMAINS[d]["keywords"],
        )
        ev_loss, ev_ppl = evaluate_domain_loss(model, tok, TEN_DOMAINS[d]["eval"])
        ours_right_after[d] = {"loss": round(ev_loss, 4), "ppl": round(ev_ppl, 2)}
        print(f"  [{idx:02d}/10] {d}: {dt:.1f}s, train_loss={tr_loss:.4f}, eval={ours_right_after[d]}")

    ours_after_all = {}
    swap_latencies = []
    rss_values = []
    for d in domains:
        tel = vault.load_skill(d, force_cold_ssd=True)
        swap_latencies.append(tel.latency_ms)
        rss_values.append(tel.rss_after_mb)
        ev_loss, ev_ppl = evaluate_domain_loss(model, tok, TEN_DOMAINS[d]["eval"])
        ours_after_all[d] = {"loss": round(ev_loss, 4), "ppl": round(ev_ppl, 2)}
        vault.unload_skill()

    ours_bwt = sum(
        ours_after_all[d]["loss"] - ours_right_after[d]["loss"] for d in domains[:-1]
    ) / (len(domains) - 1)

    # Phase B: Naive Sequential Baseline across all 10 domains
    print("\n=== Phase B: Naive Sequential Baseline (10 Domains Overwriting Shared MLP) ===")
    vault.load_skill("base_slot", force_cold_ssd=True)
    base_right_after = {}
    for idx, d in enumerate(domains, 1):
        train_mlp_slot(model, tok, TEN_DOMAINS[d]["train"], steps=3, lr=1e-3)
        ev_loss, ev_ppl = evaluate_domain_loss(model, tok, TEN_DOMAINS[d]["eval"])
        base_right_after[d] = {"loss": round(ev_loss, 4), "ppl": round(ev_ppl, 2)}
        print(f"  [{idx:02d}/10] Baseline {d}: immediate eval={base_right_after[d]}")

    base_after_all = {}
    for d in domains:
        ev_loss, ev_ppl = evaluate_domain_loss(model, tok, TEN_DOMAINS[d]["eval"])
        base_after_all[d] = {"loss": round(ev_loss, 4), "ppl": round(ev_ppl, 2)}

    base_bwt = sum(
        base_after_all[d]["loss"] - base_right_after[d]["loss"] for d in domains[:-1]
    ) / (len(domains) - 1)

    # Phase C: Live Requests (1-skill + 3-skill chain)
    print("\n=== Phase C: Live Requests on 10-Skill SSD Vault ===")
    orch = StaticCoreOrchestrator(model, tok, vault, max_new_tokens=64)

    req_1 = "Explain the Kalman filter prediction and update equations concisely."
    tr_1 = orch.execute(req_1, force_cold_ssd=True)

    req_3 = (
        "State the time-independent Schrodinger equation; "
        "then compute the eigenvalues of [[2, 1], [1, 2]]; "
        "and then explain how a PID controller reduces steady-state error."
    )
    tr_3 = orch.execute(req_3, force_cold_ssd=True)

    def summarize(tr):
        swap_ms = sum(
            s.latency_ms for s in tr.steps if s.command.startswith(("LOAD_SKILL", "UNLOAD_SKILL"))
        )
        gen_ms = sum(s.latency_ms for s in tr.steps if s.command.startswith("RUN_SKILL"))
        toks = len(tok.encode(tr.final_response))
        return {
            "prompt": tr.user_prompt,
            "skills": tr.selected_skills,
            "swap_ms": round(swap_ms, 1),
            "gen_ms": round(gen_ms, 1),
            "total_ms": round(tr.total_time_ms, 1),
            "tokens": toks,
            "tok_per_sec": round(toks / (tr.total_time_ms / 1000.0), 2),
            "output": tr.final_response,
        }

    disk_gb = sum(
        p.stat().st_size for p in (work_path / "skill_vault").glob("*.safetensors")
    ) / (1024**3)

    results = {
        "model_id": model_id,
        "num_skills_trained": len(domains),
        "slot_size_mib": round(pstats.slot_bytes / (1024**2), 2),
        "total_ssd_vault_gb": round(disk_gb, 2),
        "avg_cold_ssd_swap_ms": round(sum(swap_latencies) / len(swap_latencies), 2),
        "active_rss_min_mb": round(min(rss_values), 1),
        "active_rss_max_mb": round(max(rss_values), 1),
        "ours_avg_forgetting_delta_loss": round(ours_bwt, 6),
        "baseline_avg_forgetting_delta_loss": round(base_bwt, 6),
        "initial_eval": initial_eval,
        "ours_after_all": ours_after_all,
        "baseline_right_after": base_right_after,
        "baseline_after_all": base_after_all,
        "request_1_skill": summarize(tr_1),
        "request_3_skills": summarize(tr_3),
    }

    out_json = work_path / "ten_skills_benchmark_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved 10-skill results to {out_json}")

    if cleanup_vault and (work_path / "skill_vault").exists():
        shutil.rmtree(work_path / "skill_vault")

    return results


if __name__ == "__main__":
    run_10_skill_benchmark()
