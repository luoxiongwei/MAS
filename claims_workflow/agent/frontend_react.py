import json
from pathlib import Path
from time import monotonic
from typing import Literal, NotRequired, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import Field

from claims_workflow.contracts import Contract, IntakeResult, RunInput
from claims_workflow.tools.frontend_backends import LocalDocumentParser
from claims_workflow.tools.frontend_tools import ToolContext, ToolFailure, ToolRegistry, build_frontend_tools


class ToolCall(Contract):
    name: str
    arguments: dict


class Decision(Contract):
    action: ToolCall | IntakeResult
    tokens_used: int = Field(ge=0)


class ReActBudget(Contract):
    steps: int = Field(default=8, ge=1, le=60)
    tokens: int = Field(default=24_000, gt=0)
    seconds: float = Field(default=300, gt=0)


class DecisionPolicy(Protocol):
    def __call__(self, *, claim: RunInput, tools: dict, observations: list[dict],
                 remaining_tokens: int, remaining_seconds: float) -> Decision: ...


class ReActState(TypedDict):
    claim: str
    intake: NotRequired[str]
    action: NotRequired[str]
    observations: NotRequired[list[dict]]
    steps: NotRequired[int]
    tokens: NotRequired[int]
    seconds: NotRequired[float]
    stop_reason: NotRequired[str]


class FrontendInput(TypedDict):
    claim: str


class FrontendOutput(TypedDict):
    intake: str


def prepare_frontend(policy: DecisionPolicy, *, intake_dir: Path, artifact_dir: Path,
                     model_dir: Path | None = None, indexer=None,
                     budget: ReActBudget = ReActBudget()):
    registry = build_frontend_tools(LocalDocumentParser(model_dir=model_dir), indexer)
    return build_frontend_react(registry, policy, intake_dir=intake_dir,
                                artifact_dir=artifact_dir, budget=budget)


def build_frontend_react(registry: ToolRegistry, policy: DecisionPolicy, *, intake_dir: Path,
                         artifact_dir: Path, budget: ReActBudget = ReActBudget(), checkpointer=None):
    """Compile the bounded front-desk loop for mounting as the parent's intake node."""
    tools = registry.schemas()

    def context(state: ReActState):
        return ToolContext(RunInput.model_validate_json(state["claim"]), intake_dir, artifact_dir)

    def next_action(state: ReActState):
        if state.get("stop_reason") or state.get("intake"):
            return "finish"
        if (state.get("steps", 0) >= budget.steps or state.get("tokens", 0) >= budget.tokens
                or state.get("seconds", 0.0) >= budget.seconds):
            return "finish"
        return "decide"

    def decide(state: ReActState):
        start = monotonic()
        remaining = budget.tokens - state.get("tokens", 0)
        decision = policy(claim=context(state).claim, tools=tools,
                          observations=json.loads(json.dumps(state.get("observations", []))),
                          remaining_tokens=remaining,
                          remaining_seconds=budget.seconds - state.get("seconds", 0.0))
        elapsed = state.get("seconds", 0.0) + monotonic() - start
        update = {"steps": state.get("steps", 0) + 1,
                  "tokens": state.get("tokens", 0) + decision.tokens_used, "seconds": elapsed}
        if decision.tokens_used > remaining or elapsed >= budget.seconds:
            return {**update, "stop_reason": "前台运行预算已耗尽。"}
        return {**update, "action": decision.action.model_dump_json()}

    def after_decision(state: ReActState) -> Literal["dispatch", "finish"]:
        return "finish" if state.get("stop_reason") else "dispatch"

    def dispatch(state: ReActState):
        start = monotonic()
        raw = json.loads(state["action"])
        is_tool = "name" in raw
        name = raw["name"] if is_tool else "validate_schema"
        arguments = raw["arguments"] if is_tool else {"result": raw}
        try:
            result = registry.invoke(name, arguments, context(state))
        except ToolFailure as error:
            observation = {"tool": name, "status": "error", "code": error.code, "message": str(error)}
        else:
            observation = {"tool": name, "status": "ok", "result": result}
        update = {"observations": [*state.get("observations", []), observation],
                  "seconds": state.get("seconds", 0.0) + monotonic() - start}
        if not is_tool and observation["status"] == "ok":
            result = IntakeResult.model_validate_json(state["action"])
            gaps = (*result.gaps, *observed_gaps(update["observations"]))
            return {**update, "intake": result.model_copy(update={"gaps": tuple(dict.fromkeys(gaps))}).model_dump_json()}
        return update

    def observed_gaps(observations: list[dict]):
        return [gap for item in observations if item["status"] == "ok" for gap in item["result"].get("gaps", [])]

    def finish(state: ReActState):
        if state.get("intake"):
            return {}
        observations = state.get("observations", [])
        available = {}
        for item in observations:
            if item["status"] != "ok":
                continue
            if item["tool"] == "parse_document":
                for dependent in ("split_clauses", "link_references", "embed_and_index"):
                    available.pop(dependent, None)
            if item["tool"] == "split_clauses":
                available.pop("link_references", None)
                available.pop("embed_and_index", None)
            available[item["tool"]] = item["result"].get("ref")
        chunks = next((item["result"].get("chunks_ref") for item in reversed(observations)
                       if item["tool"] == "split_clauses" and item["status"] == "ok"), None)
        gaps = [state.get("stop_reason", "前台达到运行预算，部分产物待核。"), *observed_gaps(observations)]
        for tool, label in (("extract_facts", "结构化事实"), ("embed_and_index", "合同快照")):
            if not available.get(tool):
                gaps.append(f"未生成{label}。")
        result = IntakeResult(
            matter_ref=available.get("extract_facts"), contract_snapshot_ref=available.get("embed_and_index"),
            parsed_ref=available.get("parse_document"), clauses_ref=available.get("split_clauses"), chunks_ref=chunks if available.get("split_clauses") else None,
            links_ref=available.get("link_references"),
            search_terms=(context(state).claim.statement,), gaps=tuple(gaps),
        )
        try:
            registry.invoke("validate_schema", {"result": result.model_dump(mode="json")}, context(state))
        except ToolFailure as exc:
            result = IntakeResult(search_terms=result.search_terms, gaps=(*result.gaps, str(exc)))
        return {"intake": result.model_dump_json()}

    graph = StateGraph(ReActState, input_schema=FrontendInput, output_schema=FrontendOutput)
    graph.add_node("decide", decide)
    graph.add_node("dispatch", dispatch)
    graph.add_node("finish", finish)
    # A new graph input starts a fresh attempt. LangGraph resume skips this entry.
    graph.add_node("initialize", lambda state: {"steps": 0, "tokens": 0, "seconds": 0.0,
                                             "observations": [], "stop_reason": "", "intake": ""})
    graph.add_edge(START, "initialize")
    graph.add_edge("initialize", "decide")
    graph.add_conditional_edges("decide", after_decision)
    graph.add_conditional_edges("dispatch", next_action, {"decide": "decide", "finish": "finish"})
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer)
