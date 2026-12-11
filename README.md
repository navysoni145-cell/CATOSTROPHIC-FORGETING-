# 1/8 Static Reasoning Core + 7/8 SSD-Swapped Skill Slots

Implementation and continual-learning benchmark on `Qwen/Qwen2.5-0.5B-Instruct`.

## Project Files
- `skill_vault.py`: `safetensors` serialization, `mmap`-backed SSD-to-slot streaming, in-place pre-allocated buffer updates, L2 RAM cache, and latency/RSS telemetry.
- `orchestrator.py`: Frozen $1/8$ reasoning controller that parses prompts, queries `skill_index.json`, emits `LOAD_SKILL` / `RUN_SKILL` / `UNLOAD_SKILL` commands, and chains multi-domain tasks.
- `benchmark_forgetting.py`: Sequential continual-learning evaluation across Math, Code, and Science comparing naive weight overwriting vs. SSD-swapped skill slots, plus $N=1 \to 20$ memory scaling.
- `run_all.py`: End-to-end runner.

## Quickstart
```bash
pip install -r requirements.txt
python3 run_all.py
```
