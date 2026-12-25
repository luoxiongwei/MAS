import json

import httpx
import os
from claims_workflow.tools.context_views import measured

from claims_workflow.prompts.analysis import INSTRUCTIONS
from claims_workflow.agent.analysis_agent import AnalysisPolicyError
from claims_workflow.agent.deepseek_frontend import ENDPOINT, MODEL
from claims_workflow.agent.frontend_react import ToolCall




class DeepSeekAnalysisPolicy:
    def __init__(self, client: httpx.Client, api_key: str, *, model: str = MODEL,
                 instructions: str = INSTRUCTIONS, max_tokens: int = 4800):
        if not api_key.strip():
            raise ValueError("缺少 DeepSeek API 密钥。")
        self.client = client
        self.api_key = api_key.strip()
        self.model = model
        self.compound = os.getenv("MAS_RETRIEVAL", "compound") == "compound"
        self.instructions = instructions
        self.max_tokens = max_tokens

    def __call__(self, *, tools: dict, inputs: dict) -> ToolCall:
        from claims_workflow.prompts.retrieval import COMPOUND_CASE, COMPOUND_CLAUSE
        prompt = (COMPOUND_CASE if "select_cases" in tools else COMPOUND_CLAUSE
                  if "select_clauses" in tools else self.instructions)
        request = build_analysis_request(tools=tools, inputs=inputs, instructions=prompt)
        limit = max(1400, self.max_tokens) if {"select_cases", "select_clauses"} & tools.keys() else self.max_tokens
        for attempt in range(2):
            try:
                response = self.client.post(
                    ENDPOINT, headers={"Authorization": f"Bearer {self.api_key}"},
                    json=measured({"model": self.model, "thinking": {"type": "disabled"}, "max_tokens": limit, **request}),
                    timeout=40, follow_redirects=False,
                )
                response.raise_for_status()
            except httpx.HTTPStatusError as error:
                if attempt == 0 and error.response.status_code in {429, 502, 503, 504}:
                    continue
                raise AnalysisPolicyError(f"分析模型返回 HTTP {error.response.status_code}。") from None
            except httpx.RequestError:
                if attempt == 0:
                    continue
                raise AnalysisPolicyError("分析模型连接失败，已保留已核查的争点。") from None
            try:
                choice = response.json()["choices"][0]
                calls = choice["message"]["tool_calls"]
                if choice["finish_reason"] != "tool_calls" or len(calls) != 1:
                    raise ValueError("expected one tool call")
                function = calls[0]["function"]
                return ToolCall(name=function["name"], arguments=json.loads(function["arguments"]))
            except (KeyError, IndexError, TypeError, ValueError):
                request["messages"].append(
                    {"role": "user", "content": "上一轮输出无法解析，请只返回一个带完整 JSON 参数的工具调用。"})
        raise AnalysisPolicyError("分析模型未返回可解析的工具动作。")


def build_analysis_request(*, tools: dict, inputs: dict, instructions: str = INSTRUCTIONS) -> dict:
    """Share the model-facing messages and tool definitions with offline analysis runs."""
    return {
        "messages": [{"role": "system", "content": instructions},
                     {"role": "user", "content": json.dumps(inputs, ensure_ascii=False)}],
        "tools": [{"type": "function", "function": {"name": name, **spec}} for name, spec in tools.items()],
        "tool_choice": "required",
    }
