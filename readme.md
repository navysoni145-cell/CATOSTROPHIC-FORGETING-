# 1/8 Static Reasoning Core + 7/8 SSD-Swapped Skill Slots (Prototype v0.1)

> **Research Status:** First working prototype (`v0.1`) validating zero-forgetting continual learning on consumer hardware using `Qwen/Qwen2.5-0.5B-Instruct` (`bfloat16`).

## 1. Overview & Core Idea

Continual learning in neural networks faces a core trade-off: updating shared weights across sequential tasks causes **catastrophic forgetting**, while keeping dozens of specialized models resident in GPU VRAM is infeasible on consumer hardware.

This prototype decouples **shared reasoning and control** from **domain-specific skill weights**:
- **Base Model Always Resident in RAM/VRAM:** The shared base weights (`embed_tokens`, all 24 `self_attn` layers, layer norms, and base MLP weights) remain permanently resident in memory and are **never evicted**.
- **SSD Used Strictly for Skill Load / Offload:** Specialized domain skills live cold on SSD as decoupled `.safetensors` packs. Only the active skill(s) are streamed into memory on demand via `LOAD_SKILL`, executed during `RUN_SKILL` (100% in RAM/VRAM), and cleared via `UNLOAD_SKILL`.

## 2. Natural 1/8 : 7/8 Transformer Partition

Inspecting `Qwen/Qwen2.5-0.5B-Instruct` (`494,032,768` total parameters across 24 Transformer layers) reveals a natural architectural split inside the Transformer backbone:

| Component | Parameters | Backbone Share | Role in Prototype |
| :--- | :--- | :--- | :--- |
| **Static Backbone Core (`self_attn` + `norms`)** | `44,111,744` | **12.33%** ($\approx 1/8$) | Frozen permanently in memory |
| **Swappable Skill Slot (`mlp` blocks)** | `313,786,368` | **87.67%** ($\approx 7/8$) | Isolated per-domain skill target |
| **Tied Token Embeddings (`embed_tokens`)** | `136,134,656` | — | Frozen shared I/O table |

## 3. What Worked in Prototype v0.1

- **Strict Zero Backward Forgetting (`0.0000` $\Delta$ Loss):** Across 3-domain (`Math -> Code -> Science`), 3-language coding (`HTML -> Python -> C++`), and 10-domain STEM sequences, isolating each skill on SSD completely eliminated backward forgetting.
- **96.8% Skill Pack Size Reduction (`598.50 MiB` $\to$ `18.98 MiB`):** Replacing full dense `7/8` MLP dumps with **Rank-24 MLP LoRA skill packs** shrank each `.safetensors` file to **`18.98 MiB` (`19.91 MB`)** and cut cold SSD swap latency from `~3.9 s` down to **`6.55–14.59 ms`**.
- **5-Slot Hot Resident Pool + Cold SSD Eviction:** Keeping the 5 most-used skills resident in memory (`5 × 18.98 MiB = 94.90 MiB`) yielded **`0.09 ms`** hot hits and **`6.61–7.13 ms`** cold SSD eviction-swaps with zero drop in generation speed (`9.21–9.88 tok/s`).
- **Zero-Crash Continuous Stress Execution:** A 16-skill vault (`9.94 GB` full-MLP test) completed 16 individual requests and a continuous multi-skill chain (`42` control steps) with **`0` crashes** and flat `O(1)` process RSS.

## 4. Verified Benchmark Results

### A. Catastrophic Forgetting (Sequential Training)

| Benchmark Suite | Naive Sequential Baseline ($\Delta$ Loss) | SSD-Swapped Skill Slots ($\Delta$ Loss) |
| :--- | :--- | :--- |
| **3-Domain (`Math -> Code -> Science`)** | `+0.1167` (Math PPL `4.34 -> 5.02`) | **`0.0000` (Zero Forgetting)** |
| **3-Language Coding (`HTML -> Python -> C++`)** | `+0.2750` (HTML PPL `9.45 -> 12.71`) | **`0.0000` (Zero Forgetting)** |
| **10-Domain Advanced STEM** | `+0.0045` avg (Robotics PPL `45.47 -> 52.31`, Rust `22.26 -> 26.42`) | **`0.0000` (Zero Forgetting)** |

### B. Skill Pack Size & Cold Swap Latency Evolution

| Format / Method | Pack Size / Skill | Cold SSD Load Time | Active Process RSS | Backward Forgetting |
| :--- | :--- | :--- | :--- | :--- |
| **Full `7/8` MLP (`.safetensors`)** | `598.50 MiB` | `117–3,909 ms` | `3,253–3,868 MB` | `0.0000` |
| **ZIP Compressed (`.safetensors.zip`)** | `481.44 MiB` (`-19.6%`) | `5,566–6,025 ms` | `~3,543 MB` | `0.0000` |
| **Zstd Compressed (`.safetensors.zst`)** | `468.12 MiB` (`-21.8%`) | `1,610–1,820 ms` | `~3,543 MB` | `0.0000` |
| **Rank-24 MLP Slot (Final v0.1)** | **`18.98 MiB` (`-96.8%`)** | **`6.55–14.59 ms`** | **`1,679–1,814 MB`** | **`0.0000`** |

### C. 5-Slot Hot Pool vs. Cold SSD Eviction-Swap

| Request Scenario | Eviction + SSD Load | Generation Time | Total Reply Time | Throughput | Active RSS |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Hot Pool Hit (`python_skill` in RAM)** | `0.09 ms` (`0.0 ms` I/O) | `5,072.5 ms` | `5,073.0 ms` | `9.46 tok/s` | `1,813.4 MB` |
| **Cold SSD Swap (`cpp_skill` evicts `math_skill`)** | `7.13 ms` (`0.004` + `6.84 ms`) | `4,848.5 ms` | `4,855.9 ms` | `9.88 tok/s` | `1,813.6 MB` |
| **Mixed (`python` Hot + `quantum` Cold SSD)** | `6.87 ms` (`0.25` + `6.61 ms`) | `3,250.1 ms` | `3,257.3 ms` | `9.21 tok/s` | `1,813.8 MB` |

### D. Multi-Skill Execution: Sequential 1-by-1 vs. Divided Sub-Slotting ($7/8 \div K$)

| Test | Architecture | Swap I/O | Total Time | Output Quality |
| :--- | :--- | :--- | :--- | :--- |
| **2 Skills (`Math + Python`)** | **Sequential 1-by-1 (`Rank-24` each)** | `20.41 ms` | **`6,985.9 ms`** (`69` tok) | Completed both algebra & `solve_linear` |
| **2 Skills (`Math + Python`)** | **Divided ($7/8 \div 2$, `Rank-12 + 12`)** | `13.91 ms` | `12,434.3 ms` (`128` tok) | Hit token cap mid-function |
| **3 Skills (`Math + Python + Robotics`)** | **Sequential 1-by-1 (`Rank-24` each)** | `29.64 ms` | **`11,519.4 ms`** (`113` tok) | Completed all 3 parts cleanly |
| **3 Skills (`Math + Python + Robotics`)** | **Divided ($7/8 \div 3$, `Rank-8 x 3`)** | `18.19 ms` | `16,302.3 ms` (`168` tok) | Cross-skill interference; missed PID part |

### E. Sub-1B Model Context

| Model | Params | MMLU | GSM8K | HumanEval | Continual Learning |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Gemma-3-270M` | `268M` | `26.5` | `1.1` | `3.1` | Static (Overwrites) |
| `SmolLM2-360M` | `362M` | `24.7` | `5.0` | `0.0` | Static (Overwrites) |
| `MobileLLM-R1-360M` | `359M` | `26.8` | `39.4` | **`32.9`** | Static (Overwrites) |
| `Qwen2.5-0.5B` (Static) | `494M` | **`47.5`** | **`41.8`** | `28.1` | Forgets (`+0.2750` $\Delta$ loss) |
| **Prototype v0.1 (`Qwen2.5-0.5B` + SSD Slots)** | `494M` | **`47.5` base** | **`41.8` base** | `28.1` base | **`0.0000` Forget · `18.98 MiB`/skill** |

## 5. Repository Structure

- `lora_skill_vault.py`: `18.98 MiB` Rank-24 MLP LoRA slot manager (`LOAD_SKILL`, `UNLOAD_SKILL`, `mmap` streaming).
- `paged_5slot_vault.py`: 5-slot hot resident pool with LRU eviction and cold SSD swapping.
- `skill_vault.py`: Full `7/8` MLP vault supporting uncompressed `mmap` and Zstd/ZIP experiments.
- `orchestrator.py`: Prompt parser, `skill_index.json` router, and multi-step `LOAD` / `RUN` / `UNLOAD` controller.
- `chatbot_server.py`: Local HTTP API (`/api/chat`, `/api/status`) for testing the `18.98 MiB` skill vault.
- `benchmark_forgetting.py`, `benchmark_coding.py`, `benchmark_10_skills.py`, `benchmark_sequential_vs_subslot.py`, `stress_test_all_skills.py`: Reproducible evaluation scripts and JSON outputs.
- `ui/chatbot_ui.html` & `ui/xpost_benchmarks.html`: Standalone interactive Chatbot UI and benchmark card.

## 6. Quickstart

```bash
pip install -r requirements.txt
python3 paged_5slot_vault.py
python3 chatbot_server.py --serve
```

## 7. Known Limitations & Next Steps (v0.2 Roadmap)

1. **Semantic Embedding Routing:** Keyword matching in `orchestrator.py` scored `12/16` (`75%`) on the 16-skill stress test; replacing it with dense embedding similarity over `skill_index.json` will remove keyword collisions.
2. **Orthogonal Sub-Slotting:** Enforcing subspace orthogonality during training so divided ($7/8 \div K$) sub-slots can execute simultaneously without cross-skill interference.
3. **Autonomous Skill Acquisition:** Adding a `CREATE_SKILL` fallback when no existing pack matches an unseen domain.
