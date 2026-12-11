"""
lora_skill_vault.py
15-20 MB Skill Pack implementation (Rank-24 LoRA adapters on the 7/8 MLP blocks).
Exact pack size on Qwen2.5-0.5B-Instruct (bfloat16): 18.98 MiB (19.91 MB) per .safetensors file.
Zero ZIP/Zstd needed: fast mmap streaming directly into pre-allocated slot buffers.
"""

from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file


def get_process_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


@dataclass
class SlotTelemetry:
    skill_id: str
    action: str
    bytes_transferred: int
    latency_ms: float
    rss_mb: float

    def to_dict(self) -> dict:
        return asdict(self)


class LoRAMLPSlotLinear(nn.Module):
    """Wraps a frozen Linear layer inside the 7/8 MLP with a pre-allocated LoRA slot."""

    def __init__(self, base_linear: nn.Linear, rank: int = 24, alpha: float = 24.0) -> None:
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

        self.rank = rank
        self.scaling = alpha / float(rank)
        dtype = base_linear.weight.dtype
        device = base_linear.weight.device

        self.lora_A = nn.Parameter(
            torch.empty((rank, base_linear.in_features), dtype=dtype, device=device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((base_linear.out_features, rank), dtype=dtype, device=device)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out


def attach_mlp_skill_slots(model: nn.Module, rank: int = 24) -> dict:
    """
    Freeze entire base model (1/8 attention core + base weights) and attach
    pre-allocated Rank-24 LoRA slots onto every MLP projection (`gate_proj`, `up_proj`, `down_proj`).
    """
    for p in model.parameters():
        p.requires_grad = False

    wrapped = 0
    for layer in model.model.layers:
        mlp = layer.mlp
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            orig = getattr(mlp, proj_name)
            if not isinstance(orig, LoRAMLPSlotLinear):
                setattr(mlp, proj_name, LoRAMLPSlotLinear(orig, rank=rank))
                wrapped += 1

    slot_params = sum(
        p.numel() for n, p in model.named_parameters() if ("lora_A" in n or "lora_B" in n)
    )
    slot_bytes = sum(
        p.numel() * p.element_size()
        for n, p in model.named_parameters()
        if ("lora_A" in n or "lora_B" in n)
    )
    total_params = sum(p.numel() for p in model.parameters())
    return {
        "wrapped_projections": wrapped,
        "rank": rank,
        "slot_params": slot_params,
        "slot_bytes": slot_bytes,
        "slot_mib": round(slot_bytes / (1024**2), 2),
        "slot_mb": round(slot_bytes / 1e6, 2),
        "total_params": total_params,
    }


class CompactSkillVault:
    """Manages 15-20 MB `.safetensors` skill packs on SSD with mmap in-place loading."""

    def __init__(self, model: nn.Module, vault_dir: str | Path = "./compact_vault") -> None:
        self.model = model
        self.vault_dir = Path(vault_dir)
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.vault_dir / "skill_index.json"
        self.slot_params: Dict[str, nn.Parameter] = {
            n: p for n, p in model.named_parameters() if ("lora_A" in n or "lora_B" in n)
        }
        if not self.slot_params:
            raise RuntimeError("Call attach_mlp_skill_slots(model) before CompactSkillVault.")

        self.active_skill_id: Optional[str] = None
        self.telemetry: List[SlotTelemetry] = []
        if not self.index_path.exists():
            self._write_index({"skills": {}})

    def _read_index(self) -> dict:
        with open(self.index_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _write_index(self, data: dict) -> None:
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def list_skills(self) -> Dict[str, dict]:
        return self._read_index().get("skills", {})

    def reset_slot(self) -> None:
        """Reset LoRA slot to zero-delta state for training a fresh skill."""
        with torch.no_grad():
            for n, p in self.slot_params.items():
                if "lora_B" in n:
                    p.zero_()
                else:
                    nn.init.kaiming_uniform_(p, a=5**0.5)
        self.active_skill_id = None

    def save_current_slot(
        self, skill_id: str, domain: str, description: str, keywords: List[str]
    ) -> Path:
        out_path = self.vault_dir / f"{skill_id}.safetensors"
        tensors = {n: p.detach().contiguous().cpu() for n, p in self.slot_params.items()}
        save_file(tensors, str(out_path))
        idx = self._read_index()
        idx["skills"][skill_id] = {
            "skill_id": skill_id,
            "domain": domain,
            "description": description,
            "keywords": keywords,
            "file": out_path.name,
            "size_mb": round(out_path.stat().st_size / 1e6, 2),
            "size_mib": round(out_path.stat().st_size / (1024**2), 2),
        }
        self._write_index(idx)
        return out_path

    def load_skill(self, skill_id: str) -> SlotTelemetry:
        path = self.vault_dir / f"{skill_id}.safetensors"
        if not path.exists():
            raise FileNotFoundError(f"Missing skill pack: {path}")

        t0 = time.perf_counter()
        transferred = 0
        with torch.no_grad():
            with safe_open(str(path), framework="pt", device="cpu") as f:
                for n, p in self.slot_params.items():
                    t = f.get_tensor(n)
                    p.copy_(t)
                    transferred += t.numel() * t.element_size()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.active_skill_id = skill_id
        tel = SlotTelemetry(
            skill_id=skill_id,
            action="LOAD_SKILL",
            bytes_transferred=transferred,
            latency_ms=round(dt_ms, 2),
            rss_mb=round(get_process_rss_mb(), 1),
        )
        self.telemetry.append(tel)
        return tel

    def unload_skill(self) -> SlotTelemetry:
        t0 = time.perf_counter()
        prev = self.active_skill_id or "none"
        with torch.no_grad():
            for n, p in self.slot_params.items():
                if "lora_B" in n:
                    p.zero_()
        self.active_skill_id = None
        gc.collect()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        tel = SlotTelemetry(
            skill_id=prev,
            action="UNLOAD_SKILL",
            bytes_transferred=0,
            latency_ms=round(dt_ms, 2),
            rss_mb=round(get_process_rss_mb(), 1),
        )
        self.telemetry.append(tel)
        return tel
