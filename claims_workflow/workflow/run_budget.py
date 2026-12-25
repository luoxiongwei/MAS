"""Persist provider usage across graph interruptions, including parallel retrieval."""
import os
from hashlib import sha256
from threading import Lock

from claims_workflow.agent.analysis_agent import AnalysisPolicyError
from claims_workflow.workflow.frontend_jobs import read_status, save_status


class RunBudget:
    def __init__(self, folder, thread, front):
        self.path = folder / ("usage-" + sha256(thread.encode()).hexdigest() + ".json")
        self.lock = Lock()
        self.calls = int(os.getenv("MAS_MAX_CALLS", "100"))
        self.tokens = int(os.getenv("MAS_MAX_TOKENS", "600000"))
        self.usage = read_status(self.path) if self.path.is_file() else {
            "calls": len(front.get("actions", [])),
            "tokens": front.get("result", {}).get("tokens") or 0,
            "unreported": 0,
        }

    def before(self, request):
        with self.lock:
            if self.usage["calls"] >= self.calls or self.usage["tokens"] >= self.tokens:
                raise AnalysisPolicyError("本次运行累计模型调用或 Token 已达到限额。")
            self.usage["calls"] += 1
            self.usage["unreported"] += 1
            save_status(self.path, self.usage)

    def after(self, response):
        response.read()
        try:
            tokens = response.json()["usage"]["total_tokens"]
        except (ValueError, TypeError, KeyError):
            return
        if type(tokens) is int and tokens >= 0:
            with self.lock:
                self.usage["tokens"] += tokens
                self.usage["unreported"] -= 1
                save_status(self.path, self.usage)

    def hooks(self):
        return {"request": [self.before], "response": [self.after]}

    def snapshot(self):
        return dict(self.usage)
