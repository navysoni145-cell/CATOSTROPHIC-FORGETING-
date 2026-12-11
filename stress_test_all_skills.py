"""
stress_test_all_skills.py
Full-vault stress test across all 16 distinct skills:
  1. Counts and provisions all 16 skills in `./stress_vault/` (598.5 MiB each).
  2. Runs 16 individual requests (1 per skill).
  3. Runs 1 continuous mega-chain request hitting ALL 16 skills back-to-back in a single execution.
  4. Reports crash status, RSS memory stability, swap latencies, and routing accuracy.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from orchestrator import StaticCoreOrchestrator
from skill_vault import SkillVault, get_process_rss_mb, partition_model

ALL_16_SKILLS: List[Tuple[str, str, List[str], str]] = [
    ("math_skill", "math", ["algebra", "solve"], "Solve 2x + 4 = 10."),
    ("code_skill", "code", ["algorithm", "sort"], "Explain binary search in one sentence."),
    ("science_skill", "science", ["photosynthesis", "cell"], "What organelle makes ATP?"),
    ("html_skill", "html", ["html", "button"], "Write an HTML button tag."),
    ("python_skill", "python", ["python", "def"], "Write a Python function to add two numbers."),
    ("cpp_skill", "cpp", ["c++", "std::"], "Write a C++ function signature using std::vector."),
    ("adv_math_skill", "adv_math", ["eigenvalue", "matrix"], "What are the eigenvalues of [[2,1],[1,2]]?"),
    ("quantum_physics_skill", "quantum", ["schrodinger", "quantum"], "State the time-independent Schrodinger equation."),
    ("robotics_skill", "robotics", ["kalman", "pid"], "What does the integral term Ki do in PID control?"),
    ("aerospace_skill", "aerospace", ["tsiolkovsky", "rocket"], "State the Tsiolkovsky rocket equation."),
    ("ml_systems_skill", "ml_systems", ["flashattention", "lora"], "What problem does FlashAttention solve?"),
    ("cryptography_skill", "crypto", ["rsa", "sha"], "What is the output bit length of SHA-256?"),
    ("bioinformatics_skill", "bio", ["crispr", "dna"], "What does CRISPR-Cas9 target?"),
    ("rust_systems_skill", "rust", ["rust", "mutex"], "Why does Rust use Arc<Mutex<T>>?"),
    ("embedded_fpga_skill", "embedded", ["spi", "pwm"], "Name the 4 standard SPI bus lines."),
    ("econometrics_skill", "finance", ["sharpe", "arima"], "Write the Sharpe ratio formula."),
]


def run_stress_test(
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
    work_dir: str | Path = "./stress_workspace",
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

    vault = SkillVault(model, vault_dir=work_path / "skill_vault", max_ram_cache=0)
    base_path = vault.save_current_slot("base_slot", domain="general", description="Base slot")

    # Provision all 16 distinct skill packs on SSD
    for sid, domain, kw, _ in ALL_16_SKILLS:
        dst = work_path / "skill_vault" / f"{sid}.safetensors"
        shutil.copy2(base_path, dst)
        vault.register_skill_metadata(sid, domain=domain, description=f"{sid} pack", keywords=kw, file_path=dst)

    registered = vault.list_skills()
    # Remove base_slot from routing index so all 16 skills are clean targets
    idx_data = vault._read_index()
    idx_data["skills"].pop("base_slot", None)
    vault._write_index(idx_data)
    num_skills = len(vault.list_skills())
    disk_gb = sum(p.stat().st_size for p in (work_path / "skill_vault").glob("*.safetensors")) / (1024**3)
    print(f"Provisioned {num_skills} routable skills on SSD ({disk_gb:.2f} GB total).")

    orch = StaticCoreOrchestrator(model, tok, vault, max_new_tokens=24)
    rss_start = get_process_rss_mb()

    # ------------------------------------------------------------------
    # Phase 1: Individual request for EVERY skill (1..16)
    # ------------------------------------------------------------------
    print("\n=== Phase 1: 16 Individual Requests (1 per skill) ===")
    single_results = []
    crashes_single = 0
    for i, (sid, _, _, prompt) in enumerate(ALL_16_SKILLS, 1):
        try:
            tr = orch.execute(prompt, force_cold_ssd=True)
            swap_ms = sum(s.latency_ms for s in tr.steps if s.command.startswith(("LOAD_SKILL", "UNLOAD_SKILL")))
            gen_ms = sum(s.latency_ms for s in tr.steps if s.command.startswith("RUN_SKILL"))
            rss_now = get_process_rss_mb()
            routed_ok = (tr.selected_skills == [sid])
            single_results.append({
                "skill": sid,
                "routed": tr.selected_skills[0],
                "routed_ok": routed_ok,
                "swap_ms": round(swap_ms, 1),
                "gen_ms": round(gen_ms, 1),
                "total_ms": round(tr.total_time_ms, 1),
                "rss_mb": round(rss_now, 1),
                "status": "OK",
                "output_preview": tr.final_response.replace("\n", " ")[:70],
            })
            print(f"  [{i:02d}/16] {sid:22s} | swap={swap_ms:6.1f}ms | gen={gen_ms:6.1f}ms | rss={rss_now:6.1f}MB | OK")
        except Exception as exc:
            crashes_single += 1
            single_results.append({"skill": sid, "status": f"CRASH: {exc}"})
            print(f"  [{i:02d}/16] {sid:22s} | CRASH: {exc}")

    # ------------------------------------------------------------------
    # Phase 2: Continuous Mega-Chain Request (ALL 16 skills at once!)
    # ------------------------------------------------------------------
    print("\n=== Phase 2: Continuous Request Hitting ALL 16 Skills Back-to-Back ===")
    mega_prompt = "; ".join(prompt for _, _, _, prompt in ALL_16_SKILLS)
    crashes_chain = 0
    chain_summary = {}
    try:
        tr_all = orch.execute(mega_prompt, force_cold_ssd=True)
        swap_ms_all = sum(s.latency_ms for s in tr_all.steps if s.command.startswith(("LOAD_SKILL", "UNLOAD_SKILL")))
        gen_ms_all = sum(s.latency_ms for s in tr_all.steps if s.command.startswith("RUN_SKILL"))
        rss_end = get_process_rss_mb()
        chain_summary = {
            "status": "OK (NO CRASH)",
            "skills_requested": 16,
            "skills_executed": len(tr_all.selected_skills),
            "control_commands_emitted": len(tr_all.steps),
            "total_swap_ms": round(swap_ms_all, 1),
            "total_gen_ms": round(gen_ms_all, 1),
            "total_time_ms": round(tr_all.total_time_ms, 1),
            "rss_start_mb": round(rss_start, 1),
            "rss_end_mb": round(rss_end, 1),
            "rss_net_delta_mb": round(rss_end - rss_start, 1),
        }
        print(f"  Mega-Chain Status: {chain_summary['status']}")
        print(f"  Skills Executed: {chain_summary['skills_executed']}/16 | Control Steps: {chain_summary['control_commands_emitted']}")
        print(f"  Total Swap: {chain_summary['total_swap_ms']} ms | Total Gen: {chain_summary['total_gen_ms']} ms | Total: {chain_summary['total_time_ms']} ms")
        print(f"  RSS Start -> End: {chain_summary['rss_start_mb']} MB -> {chain_summary['rss_end_mb']} MB (delta={chain_summary['rss_net_delta_mb']:+.1f} MB)")
    except Exception as exc:
        crashes_chain = 1
        chain_summary = {"status": f"CRASH: {exc}"}
        print(f"  Mega-Chain CRASH: {exc}")

    results = {
        "model_id": model_id,
        "total_routable_skills": num_skills,
        "total_ssd_vault_gb": round(disk_gb, 2),
        "crashes_single_requests": crashes_single,
        "crashes_continuous_chain": crashes_chain,
        "single_skill_requests": single_results,
        "continuous_16_skill_chain": chain_summary,
    }

    out_json = work_path / "stress_test_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved stress test results to {out_json}")

    if cleanup_vault and (work_path / "skill_vault").exists():
        shutil.rmtree(work_path / "skill_vault")

    return results


if __name__ == "__main__":
    run_stress_test()
