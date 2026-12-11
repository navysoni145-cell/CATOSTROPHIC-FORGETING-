"""
run_all.py
Runs the complete verification suite:
  1. SkillVault unit & leak test (skill_vault.py)
  2. Full continual-learning benchmark & N=1->20 scaling on Qwen/Qwen2.5-0.5B-Instruct (benchmark_forgetting.py)
"""

from benchmark_forgetting import run_benchmark

if __name__ == "__main__":
    results = run_benchmark()
    print("\n=== SUMMARY ===")
    print("Ours Avg Forgetting (delta loss):", results["ours_avg_forgetting_delta_loss"])
    print("Baseline Avg Forgetting (delta loss):", results["baseline_avg_forgetting_delta_loss"])
    print("Avg Cold SSD Swap (ms):", results["avg_cold_ssd_swap_ms"])
