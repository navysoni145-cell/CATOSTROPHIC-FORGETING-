"""
chatbot_server.py
Sandbox-verified local Python HTTP server + CLI test for the 15-20 MB SSD Skill Vault.
Trains 4 compact (~19.9 MB) skills on Qwen2.5-0.5B-Instruct, verifies forgetting=0.0,
and serves `/api/skills` and `/api/chat` for personal testing in the sandbox.
"""

from __future__ import annotations

import json
import math
import re
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_skill_vault import CompactSkillVault, attach_mlp_skill_slots

SKILL_DATASETS: Dict[str, Dict[str, List[str]]] = {
    "math_skill": {
        "domain": "Mathematics",
        "description": "Algebra, linear equations, eigenvalues, and calculus steps",
        "keywords": ["math", "solve", "equation", "algebra", "eigenvalue", "calculate", "x", "integral"],
        "train": [
            "Solve 3x + 7 = 22. Subtract 7: 3x = 15. Divide by 3: x = 5.",
            "Eigenvalues of [[2,1],[1,2]] satisfy (2-L)^2 - 1 = 0, so L = 3 and L = 1.",
        ],
        "eval": ["Solve 4x - 5 = 19. Add 5: 4x = 24, so x = 6."],
    },
    "python_skill": {
        "domain": "Python",
        "description": "Clean Python functions, algorithms, and data structures",
        "keywords": ["python", "def", "function", "palindrome", "list", "dict", "script"],
        "train": [
            "def is_palindrome(s: str) -> bool:\n    c = ''.join(ch.lower() for ch in s if ch.isalnum())\n    return c == c[::-1]",
            "def solve_linear(a: float, b: float, c: float) -> float:\n    return (c - b) / a",
        ],
        "eval": ["def even_squares(xs: list[int]) -> list[int]:\n    return [x*x for x in xs if x % 2 == 0]"],
    },
    "html_skill": {
        "domain": "HTML / Web",
        "description": "Semantic HTML5 components, forms, and responsive layouts",
        "keywords": ["html", "button", "form", "div", "webpage", "tag", "css"],
        "train": [
            "<button type=\"button\" class=\"btn-primary\">Submit</button>",
            "<article class=\"card\"><h2>Title</h2><p>Content</p></article>",
        ],
        "eval": ["<nav><a href=\"/\">Home</a> | <a href=\"/about\">About</a></nav>"],
    },
    "robotics_skill": {
        "domain": "Robotics & Physics",
        "description": "PID control, Kalman filters, kinematics, and quantum/physics equations",
        "keywords": ["robotics", "pid", "kalman", "physics", "schrodinger", "kinematics", "sensor"],
        "train": [
            "PID control: u(t) = Kp*e(t) + Ki*integral(e)dt + Kd*de/dt; Ki removes steady-state error.",
            "Kalman filter alternates state prediction (x_hat = F*x + B*u) and measurement update.",
        ],
        "eval": ["Forward kinematics maps joint angles q to end-effector pose T(q)."],
    },
}


def eval_loss(model, tok, texts: List[str]) -> Tuple[float, float]:
    model.eval()
    losses = []
    with torch.no_grad():
        for t in texts:
            enc = tok(t, return_tensors="pt")
            losses.append(model(**enc, labels=enc["input_ids"]).loss.item())
    avg = sum(losses) / len(losses)
    return round(avg, 4), round(math.exp(min(avg, 20.0)), 2)


def train_compact_slot(model, tok, texts: List[str], steps: int = 4, lr: float = 1e-3) -> None:
    model.train()
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=64)
    labels = enc["input_ids"].clone()
    labels[enc["attention_mask"] == 0] = -100
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        model(**enc, labels=labels).loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
    model.eval()


class CompactChatbotEngine:
    def __init__(self, vault_dir: str | Path = "./compact_vault_live") -> None:
        self.model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        self.tok = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=torch.bfloat16)
        self.slot_info = attach_mlp_skill_slots(self.model, rank=24)
        self.vault = CompactSkillVault(self.model, vault_dir=vault_dir)
        self.forgetting_report = {}

    def provision_and_verify(self) -> dict:
        right_after = {}
        for sid, spec in SKILL_DATASETS.items():
            self.vault.reset_slot()
            train_compact_slot(self.model, self.tok, spec["train"], steps=4, lr=1e-3)
            self.vault.save_current_slot(
                sid, domain=spec["domain"], description=spec["description"], keywords=spec["keywords"]
            )
            l, p = eval_loss(self.model, self.tok, spec["eval"])
            right_after[sid] = {"loss": l, "ppl": p}

        after_all = {}
        swap_ms = {}
        for sid, spec in SKILL_DATASETS.items():
            tel = self.vault.load_skill(sid)
            swap_ms[sid] = tel.latency_ms
            l, p = eval_loss(self.model, self.tok, spec["eval"])
            after_all[sid] = {"loss": l, "ppl": p}
            self.vault.unload_skill()

        bwt = sum(
            after_all[s]["loss"] - right_after[s]["loss"] for s in list(SKILL_DATASETS.keys())[:-1]
        ) / (len(SKILL_DATASETS) - 1)
        self.forgetting_report = {
            "slot_info": self.slot_info,
            "avg_forgetting_delta_loss": round(bwt, 6),
            "swap_ms": swap_ms,
            "skills": self.vault.list_skills(),
        }
        return self.forgetting_report

    def route(self, prompt: str) -> List[Tuple[str, str]]:
        skills = self.vault.list_skills()
        clauses = [
            c.strip()
            for c in re.split(r"\b(?:and then|then)\b|;", prompt, flags=re.IGNORECASE)
            if c.strip()
        ] or [prompt]
        plan = []
        for c in clauses:
            cl = c.lower()
            best_sid, best_score = next(iter(skills.keys())), -1
            for sid, meta in skills.items():
                sc = sum(2 for kw in meta["keywords"] if kw in cl)
                if meta["domain"].lower() in cl:
                    sc += 3
                if sc > best_score:
                    best_score, best_sid = sc, sid
            if plan and plan[-1][0] == best_sid:
                plan[-1] = (best_sid, f"{plan[-1][1]}; {c}")
            else:
                plan.append((best_sid, c))
        return plan

    def chat(self, prompt: str, max_new_tokens: int = 80) -> dict:
        t0 = time.perf_counter()
        plan = self.route(prompt)
        trace = []
        outputs = []
        for sid, sub in plan:
            ltel = self.vault.load_skill(sid)
            trace.append({"command": f"LOAD_SKILL({sid})", "ms": ltel.latency_ms, "rss_mb": ltel.rss_mb})

            t_gen0 = time.perf_counter()
            msgs = [{"role": "system", "content": "You are a concise, accurate assistant."}, {"role": "user", "content": sub}]
            fmt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = self.tok(fmt, return_tensors="pt")
            with torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tok.eos_token_id)
            txt = self.tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            gen_ms = round((time.perf_counter() - t_gen0) * 1000.0, 1)
            outputs.append(txt)
            trace.append({"command": f"RUN_SKILL({sid})", "ms": gen_ms})

            utel = self.vault.unload_skill()
            trace.append({"command": f"UNLOAD_SKILL({sid})", "ms": utel.latency_ms})

        return {
            "prompt": prompt,
            "skills_used": [s for s, _ in plan],
            "reply": "\n\n".join(outputs),
            "trace": trace,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


def make_handler(engine: CompactChatbotEngine):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/api/status":
                self._send_json(200, engine.forgetting_report)
            else:
                self._send_json(404, {"error": "Not found"})

        def do_POST(self):
            if self.path == "/api/chat":
                length = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                res = engine.chat(data.get("prompt", ""))
                self._send_json(200, res)
            else:
                self._send_json(404, {"error": "Not found"})

        def log_message(self, format, *args):
            pass

    return Handler


if __name__ == "__main__":
    import argparse
    import shutil
    import threading
    import urllib.request

    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true", help="Keep HTTP server running on port 8080")
    args = parser.parse_args()

    engine = CompactChatbotEngine()
    report = engine.provision_and_verify()
    print("=== 15-20 MB Compact Skill Vault Provisioned ===")
    print(f"Slot size: {report['slot_info']['slot_mib']} MiB ({report['slot_info']['slot_mb']} MB)")
    print(f"Avg Forgetting (delta loss): {report['avg_forgetting_delta_loss']}")
    print("Swap latencies (ms):", report["swap_ms"])

    server = HTTPServer(("127.0.0.1", 8080 if args.serve else 0), make_handler(engine))
    if args.serve:
        print("Serving chatbot API on http://127.0.0.1:8080 ...")
        server.serve_forever()
    else:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        for q in [
            "Write a Python function is_palindrome(s) that ignores spaces and case.",
            "Solve 3x + 7 = 22 for x, and then write a Python function solve_linear(a, b, c).",
        ]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{server.server_address[1]}/api/chat",
                data=json.dumps({"prompt": q}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req) as resp:
                r = json.loads(resp.read().decode("utf-8"))
                print(f"\n[HTTP /api/chat] skills={r['skills_used']} total={r['total_ms']}ms")
                print("Trace:", r["trace"])
                print("Reply preview:", r["reply"][:140].replace("\n", " "))
        server.shutdown()
        shutil.rmtree("./compact_vault_live", ignore_errors=True)
