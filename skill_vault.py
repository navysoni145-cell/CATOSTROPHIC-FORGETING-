"""
skill_vault.py
Task 1: Safetensors serialization (supporting uncompressed mmap, ZIP, and fast Zstd),
in-place pre-allocated 7/8 slot buffer updates, and latency/memory telemetry.
"""

from __future__ import annotations

import gc
import json
import os
import tempfile
import time
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional

import psutil
import torch
from safetensors import safe_open
from safetensors.torch import load as safetensors_load_bytes, save as safetensors_save_bytes, save_file

try:
    import zstandard as zstd
except ImportError:
    zstd = None


def get_process_rss_mb() -> float:
    """Return current process Resident Set Size (RSS) in MiB."""
    proc = psutil.Process(os.getpid())
    return proc.memory_info().rss / (1024.0 * 1024.0)


@dataclass
class SwapTelemetry:
    skill_id: str
    action: str
    source: str  # "ssd_mmap", "ssd_zip", "ssd_zstd", "ram_cache", "slot_clear"
    bytes_transferred: int
    latency_ms: float
    extract_ms: float
    load_ms: float
    rss_before_mb: float
    rss_after_mb: float
    rss_delta_mb: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PartitionStats:
    total_params: int
    static_core_params: int
    static_backbone_attn_norm_params: int
    static_embed_params: int
    skill_slot_params: int
    backbone_core_ratio: float
    backbone_slot_ratio: float
    slot_bytes: int


def is_skill_slot_param(param_name: str) -> bool:
    """
    Partition rule for Transformer LLMs (e.g., Qwen2.5-0.5B-Instruct):
      - 7/8 Swappable Skill Slot: All MLP / FFN weights (`*.mlp.*`) across transformer layers.
      - 1/8 Static Reasoning Core: Self-attention (`*.self_attn.*`), layer norms, and tied embeddings.
    """
    return ".mlp." in param_name


def partition_model(model: torch.nn.Module) -> PartitionStats:
    """
    Freeze the Static Reasoning Core (requires_grad=False) and enable gradients
    only on the 7/8 Swappable Skill Slot (`*.mlp.*`). Returns exact parameter accounting.
    """
    total_params = 0
    static_core_params = 0
    static_attn_norm = 0
    static_embed = 0
    skill_slot_params = 0
    slot_bytes = 0

    for name, param in model.named_parameters():
        n = param.numel()
        total_params += n
        if is_skill_slot_param(name):
            param.requires_grad = True
            skill_slot_params += n
            slot_bytes += n * param.element_size()
        else:
            param.requires_grad = False
            static_core_params += n
            if "embed_tokens" in name or "lm_head" in name:
                static_embed += n
            else:
                static_attn_norm += n

    backbone_total = static_attn_norm + skill_slot_params
    backbone_core_ratio = static_attn_norm / backbone_total if backbone_total else 0.0
    backbone_slot_ratio = skill_slot_params / backbone_total if backbone_total else 0.0

    return PartitionStats(
        total_params=total_params,
        static_core_params=static_core_params,
        static_backbone_attn_norm_params=static_attn_norm,
        static_embed_params=static_embed,
        skill_slot_params=skill_slot_params,
        backbone_core_ratio=backbone_core_ratio,
        backbone_slot_ratio=backbone_slot_ratio,
        slot_bytes=slot_bytes,
    )


class SkillVault:
    """
    Manages cold SSD skill packs (`<skill_id>.safetensors`, `.zip`, or `.zst`)
    and streams them in-place into the model's pre-allocated 7/8 skill slot buffer.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        vault_dir: str | Path = "./skill_vault",
        max_ram_cache: int = 0,
        device: str = "cpu",
        compress_zip: bool = False,
        compression: str = "none",  # "none", "zip", "zstd"
        compression_level: int = 1,
    ) -> None:
        self.model = model
        self.vault_dir = Path(vault_dir)
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.vault_dir / "skill_index.json"
        self.max_ram_cache = max_ram_cache
        self.device = torch.device(device)
        self.compression = "zip" if compress_zip and compression == "none" else compression
        self.compression_level = compression_level

        if self.compression == "zstd" and zstd is None:
            raise ImportError("zstandard is required for compression='zstd'. Install via `pip install zstandard`.")

        self.slot_params: Dict[str, torch.nn.Parameter] = {
            name: param
            for name, param in self.model.named_parameters()
            if is_skill_slot_param(name)
        }
        if not self.slot_params:
            raise RuntimeError("No `.mlp.` parameters found for the 7/8 skill slot.")

        self.slot_bytes = sum(p.numel() * p.element_size() for p in self.slot_params.values())
        self.active_skill_id: Optional[str] = None
        self._ram_cache: OrderedDict[str, Dict[str, torch.Tensor]] = OrderedDict()
        self.telemetry_log: List[SwapTelemetry] = []
        self._ensure_index()

    def _ensure_index(self) -> None:
        if not self.index_path.exists():
            self._write_index({"skills": {}})

    def _read_index(self) -> dict:
        with open(self.index_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _write_index(self, data: dict) -> None:
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def register_skill_metadata(
        self,
        skill_id: str,
        domain: str,
        description: str,
        keywords: List[str],
        file_path: Path,
    ) -> None:
        idx = self._read_index()
        idx["skills"][skill_id] = {
            "skill_id": skill_id,
            "domain": domain,
            "description": description,
            "keywords": keywords,
            "file": str(file_path.name),
            "size_bytes": file_path.stat().st_size,
            "compression": self.compression,
            "num_tensors": len(self.slot_params),
        }
        self._write_index(idx)

    def list_skills(self) -> Dict[str, dict]:
        return self._read_index().get("skills", {})

    def save_current_slot(
        self,
        skill_id: str,
        domain: str = "general",
        description: str = "",
        keywords: Optional[List[str]] = None,
    ) -> Path:
        """Serialize the active 7/8 skill slot weights to SSD (raw, ZIP, or Zstd)."""
        tensors = {
            name: param.detach().contiguous().cpu()
            for name, param in self.slot_params.items()
        }

        if self.compression == "zstd":
            zst_path = self.vault_dir / f"{skill_id}.safetensors.zst"
            raw_bytes = safetensors_save_bytes(tensors)
            cctx = zstd.ZstdCompressor(level=self.compression_level, threads=-1)
            compressed = cctx.compress(raw_bytes)
            with open(zst_path, "wb") as f:
                f.write(compressed)
            del raw_bytes, compressed
            final_path = zst_path
        elif self.compression == "zip":
            raw_path = self.vault_dir / f"{skill_id}.safetensors"
            save_file(tensors, str(raw_path))
            zip_path = self.vault_dir / f"{skill_id}.safetensors.zip"
            with zipfile.ZipFile(
                zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=self.compression_level
            ) as zf:
                zf.write(raw_path, arcname=raw_path.name)
            raw_path.unlink()
            final_path = zip_path
        else:
            raw_path = self.vault_dir / f"{skill_id}.safetensors"
            save_file(tensors, str(raw_path))
            final_path = raw_path

        self.register_skill_metadata(
            skill_id=skill_id,
            domain=domain,
            description=description or f"7/8 skill pack for {domain}",
            keywords=keywords or [domain, skill_id],
            file_path=final_path,
        )
        return final_path

    def load_skill(self, skill_id: str, force_cold_ssd: bool = False) -> SwapTelemetry:
        """
        Stream `<skill_id>` from SSD (`.zst`, `.zip`, or `.safetensors`) into the
        pre-allocated 7/8 slot buffer IN-PLACE.
        """
        if self.active_skill_id == skill_id and not force_cold_ssd:
            rss = get_process_rss_mb()
            tel = SwapTelemetry(
                skill_id=skill_id,
                action="LOAD_SKILL",
                source="already_resident",
                bytes_transferred=0,
                latency_ms=0.0,
                extract_ms=0.0,
                load_ms=0.0,
                rss_before_mb=rss,
                rss_after_mb=rss,
                rss_delta_mb=0.0,
            )
            self.telemetry_log.append(tel)
            return tel

        rss_before = get_process_rss_mb()
        t0 = time.perf_counter()
        extract_ms = 0.0
        load_ms = 0.0
        bytes_transferred = 0

        if not force_cold_ssd and skill_id in self._ram_cache:
            source = "ram_cache"
            cached = self._ram_cache[skill_id]
            self._ram_cache.move_to_end(skill_id)
            t_load0 = time.perf_counter()
            with torch.no_grad():
                for name, param in self.slot_params.items():
                    src = cached[name]
                    param.copy_(src, non_blocking=(self.device.type == "cuda"))
                    bytes_transferred += src.numel() * src.element_size()
            load_ms = (time.perf_counter() - t_load0) * 1000.0
        else:
            zst_path = self.vault_dir / f"{skill_id}.safetensors.zst"
            zip_path = self.vault_dir / f"{skill_id}.safetensors.zip"
            raw_path = self.vault_dir / f"{skill_id}.safetensors"

            if zst_path.exists():
                source = "ssd_zstd"
                t_ext0 = time.perf_counter()
                with open(zst_path, "rb") as f:
                    comp_bytes = f.read()
                dctx = zstd.ZstdDecompressor()
                raw_bytes = dctx.decompress(comp_bytes)
                del comp_bytes
                extract_ms = (time.perf_counter() - t_ext0) * 1000.0

                t_load0 = time.perf_counter()
                loaded = safetensors_load_bytes(raw_bytes)
                del raw_bytes
                with torch.no_grad():
                    for name, param in self.slot_params.items():
                        tensor = loaded[name]
                        param.copy_(tensor, non_blocking=(self.device.type == "cuda"))
                        bytes_transferred += tensor.numel() * tensor.element_size()
                del loaded
                load_ms = (time.perf_counter() - t_load0) * 1000.0

            elif zip_path.exists():
                source = "ssd_zip"
                with tempfile.TemporaryDirectory(dir=str(self.vault_dir)) as tmp_dir:
                    t_ext0 = time.perf_counter()
                    with zipfile.ZipFile(zip_path, "r") as zf:
                        zf.extractall(tmp_dir)
                    extract_ms = (time.perf_counter() - t_ext0) * 1000.0
                    extracted_file = Path(tmp_dir) / f"{skill_id}.safetensors"

                    t_load0 = time.perf_counter()
                    with torch.no_grad():
                        with safe_open(str(extracted_file), framework="pt", device="cpu") as f:
                            for name, param in self.slot_params.items():
                                tensor = f.get_tensor(name)
                                param.copy_(tensor, non_blocking=(self.device.type == "cuda"))
                                bytes_transferred += tensor.numel() * tensor.element_size()
                    load_ms = (time.perf_counter() - t_load0) * 1000.0

            elif raw_path.exists():
                source = "ssd_mmap"
                t_load0 = time.perf_counter()
                with torch.no_grad():
                    with safe_open(str(raw_path), framework="pt", device="cpu") as f:
                        for name, param in self.slot_params.items():
                            tensor = f.get_tensor(name)
                            param.copy_(tensor, non_blocking=(self.device.type == "cuda"))
                            bytes_transferred += tensor.numel() * tensor.element_size()
                load_ms = (time.perf_counter() - t_load0) * 1000.0
            else:
                raise FileNotFoundError(f"Skill pack not found on SSD for '{skill_id}'")

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        t1 = time.perf_counter()
        self.active_skill_id = skill_id
        rss_after = get_process_rss_mb()

        tel = SwapTelemetry(
            skill_id=skill_id,
            action="LOAD_SKILL",
            source=source,
            bytes_transferred=bytes_transferred,
            latency_ms=(t1 - t0) * 1000.0,
            extract_ms=extract_ms,
            load_ms=load_ms,
            rss_before_mb=rss_before,
            rss_after_mb=rss_after,
            rss_delta_mb=rss_after - rss_before,
        )
        self.telemetry_log.append(tel)
        return tel

    def unload_skill(self, zero_slot: bool = False) -> SwapTelemetry:
        """Mark the 7/8 slot free (skill remains compressed on SSD)."""
        rss_before = get_process_rss_mb()
        t0 = time.perf_counter()
        prev_id = self.active_skill_id or "none"

        if zero_slot:
            with torch.no_grad():
                for param in self.slot_params.values():
                    param.zero_()

        self.active_skill_id = None
        gc.collect()
        t1 = time.perf_counter()
        rss_after = get_process_rss_mb()

        tel = SwapTelemetry(
            skill_id=prev_id,
            action="UNLOAD_SKILL",
            source="slot_clear",
            bytes_transferred=0,
            latency_ms=(t1 - t0) * 1000.0,
            extract_ms=0.0,
            load_ms=0.0,
            rss_before_mb=rss_before,
            rss_after_mb=rss_after,
            rss_delta_mb=rss_after - rss_before,
        )
        self.telemetry_log.append(tel)
        return tel
