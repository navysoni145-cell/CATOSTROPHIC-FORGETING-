"""
orchestrator.py
Task 2: 1/8 Static Reasoning Controller prototype.
Parses user prompts, queries `skill_index.json`, emits LOAD_SKILL / RUN_SKILL / UNLOAD_SKILL
control commands, and executes single- or multi-step skill chaining on Qwen2.5-0.5B-Instruct.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch

from skill_vault import SkillVault


@dataclass
class ControlStep:
    command: str
    skill_id: str
    sub_prompt: str = ""
    latency_ms: float = 0.0
    output_text: str = ""


@dataclass
class OrchestrationTrace:
    user_prompt: str
    selected_skills: List[str]
    steps: List[ControlStep] = field(default_factory=list)
    final_response: str = ""
    total_time_ms: float = 0.0


class StaticCoreOrchestrator:
    """
    Uses the frozen 1/8 Static Reasoning Core + `skill_index.json` to route prompts
    to one or more 7/8 SSD-swapped skills and synthesize the final answer.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer,
        vault: SkillVault,
        max_new_tokens: int = 48,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.vault = vault
        self.max_new_tokens = max_new_tokens
        self.model.eval()

    def route_prompt(self, prompt: str) -> List[Tuple[str, str]]:
        """
        Decompose prompt into ordered `(skill_id, sub_prompt)` tasks using `skill_index.json`
        keyword/domain scoring (zero retraining required as N scales).
        """
        skills = self.vault.list_skills()
        if not skills:
            raise RuntimeError("SkillVault index is empty. Register at least one skill.")

        # Split compound prompts on conjunctions ("and then", "then", ";") for chaining
        clauses = [
            c.strip()
            for c in re.split(r"\b(?:and then|then)\b|;", prompt, flags=re.IGNORECASE)
            if c.strip()
        ]
        if not clauses:
            clauses = [prompt]

        routed: List[Tuple[str, str]] = []
        for clause in clauses:
            clause_lower = clause.lower()
            best_id = None
            best_score = -1

            for sid, meta in skills.items():
                score = 0
                for kw in meta.get("keywords", []):
                    if kw.lower() in clause_lower:
                        score += 2
                if meta.get("domain", "").lower() in clause_lower:
                    score += 3
                if score > best_score:
                    best_score = score
                    best_id = sid

            if best_id is None or best_score <= 0:
                # Fallback to first registered skill (e.g., base/general)
                best_id = next(iter(skills.keys()))

            routed.append((best_id, clause))

        # Merge consecutive identical skills to avoid redundant swaps
        merged: List[Tuple[str, str]] = []
        for sid, sub in routed:
            if merged and merged[-1][0] == sid:
                merged[-1] = (sid, f"{merged[-1][1]}; {sub}")
            else:
                merged.append((sid, sub))
        return merged

    def _generate(self, prompt_text: str) -> Tuple[str, float]:
        t0 = time.perf_counter()
        messages = [
            {"role": "system", "content": "You are a concise, accurate assistant."},
            {"role": "user", "content": prompt_text},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            formatted = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            formatted = f"User: {prompt_text}\nAssistant:"

        inputs = self.tokenizer(formatted, return_tensors="pt")
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return text, (time.perf_counter() - t0) * 1000.0

    def execute(self, user_prompt: str, force_cold_ssd: bool = True) -> OrchestrationTrace:
        t_start = time.perf_counter()
        plan = self.route_prompt(user_prompt)
        trace = OrchestrationTrace(
            user_prompt=user_prompt,
            selected_skills=[sid for sid, _ in plan],
        )

        intermediate_outputs: List[str] = []
        for idx, (sid, sub_prompt) in enumerate(plan):
            # 1. Emit LOAD_SKILL
            load_tel = self.vault.load_skill(sid, force_cold_ssd=force_cold_ssd)
            trace.steps.append(
                ControlStep(
                    command=f"LOAD_SKILL({sid})",
                    skill_id=sid,
                    latency_ms=load_tel.latency_ms,
                )
            )

            # 2. Emit RUN_SKILL (inject prior step context if chaining)
            context_prefix = ""
            if idx > 0 and intermediate_outputs:
                context_prefix = f"Previous step result: {intermediate_outputs[-1]}\nTask: "
            out_text, gen_ms = self._generate(f"{context_prefix}{sub_prompt}")
            intermediate_outputs.append(out_text)
            trace.steps.append(
                ControlStep(
                    command=f"RUN_SKILL({sid})",
                    skill_id=sid,
                    sub_prompt=sub_prompt,
                    latency_ms=gen_ms,
                    output_text=out_text,
                )
            )

            # 3. Emit UNLOAD_SKILL
            unload_tel = self.vault.unload_skill()
            trace.steps.append(
                ControlStep(
                    command=f"UNLOAD_SKILL({sid})",
                    skill_id=sid,
                    latency_ms=unload_tel.latency_ms,
                )
            )

        trace.final_response = "\n".join(intermediate_outputs)
        trace.total_time_ms = (time.perf_counter() - t_start) * 1000.0
        return trace
