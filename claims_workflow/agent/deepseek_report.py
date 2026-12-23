import json

import httpx
from claims_workflow.tools.context_views import measured

from claims_workflow.prompts.report import INSTRUCTIONS
from claims_workflow.agent.analysis_agent import AnalysisPolicyError
from claims_workflow.agent.deepseek_frontend import ENDPOINT, MODEL
from claims_workflow.report_contracts import ActionPlan




class DeepSeekReportPolicy:
    def __init__(self, client: httpx.Client, api_key: str, *, model: str = MODEL):
        if not api_key.strip():
            raise ValueError("缺少 DeepSeek API 密钥。")
        self.client = client
        self._api_key = api_key.strip()
        self.model = model

    def __call__(self, inputs: dict) -> ActionPlan:
        messages = [{"role": "system", "content": INSTRUCTIONS},
                    {"role": "user", "content": json.dumps(inputs, ensure_ascii=False)}]
        function = {"name": "submit_action_plan", "description": "提交绑定现有争点和缺口的内部行动计划。",
                    "parameters": ActionPlan.model_json_schema()}
        for attempt in range(2):
            try:
                response = self.client.post(
                    ENDPOINT, headers={"Authorization": f"Bearer {self._api_key}"},
                    json=measured({"model": self.model, "thinking": {"type": "disabled"}, "max_tokens": 4200,
                          "messages": messages, "tools": [{"type": "function", "function": function}],
                          "tool_choice": "required"}),
                    timeout=40, follow_redirects=False,
                )
                response.raise_for_status()
            except httpx.HTTPStatusError as error:
                if attempt == 0 and error.response.status_code in {429, 502, 503, 504}:
                    continue
                raise AnalysisPolicyError(f"报告行动计划模型返回 HTTP {error.response.status_code}。") from None
            except httpx.RequestError:
                if attempt == 0:
                    continue
                raise AnalysisPolicyError("报告行动计划模型连接失败。") from None
            try:
                choice = response.json()["choices"][0]
                calls = choice["message"]["tool_calls"]
                if choice["finish_reason"] != "tool_calls" or len(calls) != 1:
                    raise ValueError("expected one tool call")
                result = calls[0]["function"]
                if result["name"] != function["name"]:
                    raise ValueError("unexpected tool call")
                return ActionPlan.model_validate_json(result["arguments"])
            except (KeyError, IndexError, TypeError, ValueError):
                messages.append({"role": "user", "content": "上一轮输出无法解析，请返回一个完整的行动计划工具调用。"})
        raise AnalysisPolicyError("报告行动计划模型未返回结构化结果。")
