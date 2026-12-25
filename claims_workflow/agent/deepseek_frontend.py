import json

import httpx
from claims_workflow.tools.context_views import intake_view, measured
from pydantic import Field, ValidationError

from claims_workflow.prompts.frontend import INSTRUCTIONS
from claims_workflow.contracts import Contract, IntakeResult, RunInput
from claims_workflow.agent.frontend_react import Decision, ToolCall

ENDPOINT = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"


ARTIFACT_FROM = {"read_document": "parse_document", "split_clauses": "parse_document",
                 "link_references": "split_clauses", "embed_and_index": "split_clauses"}
OUTPUT_REFS = {"matter_ref": "extract_facts", "parsed_ref": "parse_document", "clauses_ref": "split_clauses",
               "links_ref": "link_references", "contract_snapshot_ref": "embed_and_index"}


class DeepSeekPolicyError(RuntimeError):
    """A sanitized provider or output failure."""


class IntakeSubmission(Contract):
    search_terms: tuple[str, ...] = Field(min_length=1)
    gaps: tuple[str, ...]


class DeepSeekFrontendPolicy:
    def __init__(self, client: httpx.Client, api_key: str, *, share_document_text: bool = False,
                 contract_ids: tuple[str, ...] = ()):
        if not api_key.strip():
            raise ValueError("缺少 DeepSeek API 密钥。")
        self.client = client
        self._api_key = api_key.strip()
        self.share_document_text = share_document_text
        self.contract_ids = contract_ids
        self.reported_model: str | None = None
        self.requests = 0
        self.tokens = 0

    def __call__(self, *, claim: RunInput, tools: dict, observations: list[dict],
                 remaining_tokens: int, remaining_seconds: float) -> Decision:
        successful = {item["tool"]: item["result"] for item in observations if item["status"] == "ok"}
        attempted = {item["tool"] for item in observations}
        last_split = max((i for i, item in enumerate(observations)
                          if item["tool"] == "split_clauses" and item["status"] == "ok"), default=-1)
        last_index, index_action = next(((i, item) for i, item in reversed(list(enumerate(observations)))
                                         if item["tool"] == "embed_and_index"), (-1, {}))
        cleanup_pending = last_index > last_split and index_action.get("code") == "stale_contract_cleanup"
        for dependent in ("embed_and_index", "link_references"):
            if not any(item["tool"] == dependent and item["status"] == "ok" for item in observations[last_split + 1:]):
                successful.pop(dependent, None)
        aliases = {f"D{position}": document for position, document in enumerate(claim.document_ids, 1)}
        ids = {document: alias for alias, document in aliases.items()}
        public_observations = []
        for item in observations:
            observation = {"tool": item["tool"], "status": item["status"]}
            if item["status"] == "error":
                observation["code"] = item["code"]
                if item["tool"] == "extract_facts" or item["code"] == "stale_contract_cleanup":
                    observation["feedback"] = item["message"][:1000]
            else:
                result = item["result"]
                observation["result"] = {key: result[key] for key in (
                    "ref", "chunks_ref", "facts", "event_count", "keyword_count", "clauses", "parent_count",
                    "child_count", "unresolved", "total_blocks", "valid", "cleanup_summary"
                ) if key in result}
                if "gaps" in result:
                    observation["result"]["gap_count"] = len(result["gaps"])
                if self.share_document_text and "blocks" in result:
                    observation["result"]["blocks"] = result["blocks"]
            if observation["tool"] == "parse_document" and observation["status"] == "ok":
                observation["result"]["documents"] = [
                    {"id": ids[doc["id"]], "blocks": doc["blocks"],
                     "clause_headings": doc.get("clause_headings", 0),
                     **({"preview": doc["preview"]} if self.share_document_text else {})}
                    for doc in item["result"]["documents"]
                ]
            public_observations.append(observation)
        public_observations = intake_view(public_observations,
                                          split_ready="split_clauses" in successful and not cleanup_pending)
        payload = {"statement": claim.statement, "claimant_role": claim.claimant_role,
                   "document_ids": list(aliases), "observations": public_observations,
                   "user_identified_contracts": [ids[doc] for doc in self.contract_ids if doc in ids]}
        available = {name for name in ("parse_document", "extract_facts") if name not in successful}
        if successful.get("parse_document", {}).get("documents") and ("split_clauses" not in successful or cleanup_pending):
            available.add("split_clauses")
            if self.share_document_text and "read_document" not in attempted:
                available.add("read_document")
        if successful.get("split_clauses", {}).get("clauses"):
            if "link_references" not in successful and not cleanup_pending:
                available.add("link_references")
            if last_index < last_split:
                available.add("embed_and_index")

        functions = []
        for name, spec in tools.items():
            if name not in available:
                continue
            parameters = json.loads(json.dumps(spec["parameters"]))
            bound = "document_ids" if name == "parse_document" else "ref" if name in ARTIFACT_FROM else None
            if bound:
                parameters["properties"].pop(bound, None)
                parameters["required"].remove(bound)
            if name == "split_clauses" and self.contract_ids:
                parameters["properties"].pop("contract_document_ids", None)
                parameters["required"].remove("contract_document_ids")
            functions.append({"type": "function", "function": {"name": name, **spec, "parameters": parameters}})
        mandatory = {"parse_document", "extract_facts", "split_clauses", "embed_and_index", "link_references"}
        pending = (available & mandatory) - attempted
        if last_split >= 0:
            recent = {item["tool"] for item in observations[last_split + 1:]}
            pending.update((available & {"link_references", "embed_and_index"}) - recent)
        can_submit = bool(observations) and not pending and not cleanup_pending
        if can_submit:
            functions.append({"type": "function", "function": {
                "name": "submit_intake", "description": "处理完成后交付检索词与缺口，系统会附上已产生的引用。",
                "parameters": IntakeSubmission.model_json_schema(),
            }})
        try:
            response = self.client.post(
                ENDPOINT, headers={"Authorization": f"Bearer {self._api_key}"},
                json=measured({
                    "model": MODEL, "thinking": {"type": "disabled"},
                    "max_tokens": min(2100, remaining_tokens), "tools": functions, "tool_choice": "required",
                    "messages": [{"role": "system", "content": INSTRUCTIONS},
                                 {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                }),
                timeout=min(25.0, remaining_seconds), follow_redirects=False,
            )
        except httpx.RequestError as error:
            raise DeepSeekPolicyError(f"DeepSeek 请求失败（{type(error).__name__}）。") from None
        if response.status_code != 200:
            raise DeepSeekPolicyError(f"DeepSeek 返回 HTTP {response.status_code}。")
        try:
            body = response.json()
            self.reported_model = body["model"]
            used = body["usage"]["total_tokens"]
            self.requests += 1
            self.tokens += used
            choice = body["choices"][0]
            calls = choice["message"].get("tool_calls")
            if choice["finish_reason"] != "tool_calls" or not calls or len(calls) != 1:
                raise DeepSeekPolicyError("DeepSeek 未给出此轮唯一的工具动作。")
            function = calls[0]["function"]
            name, raw_args = function["name"], function["arguments"]
            arguments = json.loads(raw_args)
            if name == "submit_intake" and can_submit:
                references = {field: successful.get(tool, {}).get("ref") for field, tool in OUTPUT_REFS.items()}
                references["chunks_ref"] = successful.get("split_clauses", {}).get("chunks_ref")
                submission = IntakeSubmission.model_validate_json(raw_args)
                gaps = list(submission.gaps)
                if not references["contract_snapshot_ref"]:
                    index_failure = next((item["message"] for item in reversed(observations)
                                          if item["tool"] == "embed_and_index" and item["status"] == "error"), None)
                    gaps.append(index_failure or "合同索引未生成。")
                if not references["matter_ref"]:
                    gaps.append("未生成结构化事实。")
                if not references["parsed_ref"]:
                    gaps.append("未生成附件解析产物。")
                if references["parsed_ref"] and not references["clauses_ref"]:
                    gaps.append("未生成条款切分产物。")
                action = IntakeResult(search_terms=submission.search_terms, gaps=tuple(gaps), **references)
            else:
                if name not in available:
                    raise DeepSeekPolicyError("模型选中了当前步骤不可用的工具。")
                if name == "parse_document":
                    arguments["document_ids"] = claim.document_ids
                elif name in ARTIFACT_FROM and ARTIFACT_FROM[name] in successful:
                    key = "chunks_ref" if name == "embed_and_index" else "ref"
                    arguments["ref"] = successful[ARTIFACT_FROM[name]][key]
                if name == "split_clauses":
                    arguments["contract_document_ids"] = [doc for doc in self.contract_ids
                        if doc in {item["id"] for item in successful["parse_document"]["documents"]}
                    ] if self.contract_ids else [aliases.get(item, item)
                                                for item in arguments.get("contract_document_ids", [])]
                if name == "read_document" and "document_id" in arguments:
                    arguments["document_id"] = aliases.get(arguments["document_id"], arguments["document_id"])
                action = ToolCall(name=name, arguments=arguments)
            return Decision(action=action, tokens_used=used)
        except ValidationError as error:
            problems = ", ".join(f"{'.'.join(map(str, item['loc']))}={item['type']}"
                                 for item in error.errors(include_input=False)[:5])
            raise DeepSeekPolicyError(f"第 {self.requests} 轮动作格式不符（{problems}）。") from None
        except (ValueError, TypeError, KeyError, IndexError) as error:
            raise DeepSeekPolicyError(
                f"第 {self.requests} 轮无法读取 DeepSeek 动作（{type(error).__name__}）。"
            ) from None
