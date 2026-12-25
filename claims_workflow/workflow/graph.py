from collections.abc import Callable
from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from claims_workflow.contracts import (
    AnalysisResult,
    AnalysisTask,
    ClarificationReply,
    DraftResult,
    DraftTask,
    HumanAnswer,
    IntakeResult,
    RetrievalUnavailable,
    RetrievalRecord,
    ReportRecheck,
    RunInput,
    SearchResult,
    SearchTask,
    Workers,
    WorkflowState,
)


def search_task(state: WorkflowState, follow_up: str | None = None, case_library_version: str | None = None,
                issue_id: str | None = None) -> SearchTask:
    replies = (ClarificationReply.model_validate_json(reply) for reply in state.get("replies", []))
    return SearchTask(
        claim=RunInput.model_validate_json(state["claim"]),
        intake=IntakeResult.model_validate_json(state["intake"]),
        replies=tuple(reply for reply in replies if not issue_id or reply.answer.issue_id == issue_id),
        follow_up=follow_up,
        case_library_version=case_library_version,
    )


def analysis_task_from_state(state: WorkflowState) -> AnalysisTask:
    return AnalysisTask(
        search=search_task(state),
        cases=SearchResult.model_validate_json(state["cases"]),
        clauses=SearchResult.model_validate_json(state["clauses"]),
        follow_up_used=state.get("follow_up_used", False),
        retrieval_history=tuple(RetrievalRecord.model_validate_json(item)
                                for item in state.get("retrieval_history", [])),
        report_recheck=ReportRecheck.model_validate_json(state["report_recheck"]) if state.get("report_recheck") else None,
    )


def build_workflow(workers: Workers, checkpointer: BaseCheckpointSaver, *, frontend=None, analysis_agent=None,
                   analysis_only: bool = False,
                   report_generator: Callable[[DraftTask], DraftResult] | None = None,
                   clause_retriever: Callable[[SearchTask], SearchResult] | None = None,
                   case_retriever: Callable[[SearchTask], SearchResult] | None = None):
    def intake(state: WorkflowState):
        claim = RunInput.model_validate_json(state["claim"])
        return {"intake": workers.intake(claim).model_dump_json()}

    def clarify(state: WorkflowState):
        analysis = AnalysisResult.model_validate_json(state["analysis"])
        question = analysis.question
        assert question is not None
        pending = analysis.pending_question
        metadata = pending.model_dump(mode="json", exclude={"text"}) if pending else {}
        raw = interrupt({"question": question, "error": state.get("answer_error"), **metadata})
        try:
            answer = HumanAnswer.model_validate(raw)
            if not answer.text.strip():
                return {"answer_error": "请填写有效的补充说明。"}
        except ValidationError:
            return {"answer_error": "请以 text 字段提供补充说明。"}
        if pending and (answer.question_id, answer.issue_id, answer.revision_id) != (
                pending.question_id, pending.issue_id, pending.revision_id):
            return {"answer_error": "答复与当前争点、问题或版本不匹配。"}
        reply = ClarificationReply(question=question, answer=answer)
        return {"replies": [*state.get("replies", []), reply.model_dump_json()], "answer_error": None}

    def after_clarification(state: WorkflowState) -> Literal["clarify", "analyze"]:
        return "clarify" if state.get("answer_error") else "analyze"

    def prepare_search(state: WorkflowState):
        return {"follow_up_used": False, "analysis_progress": None, "retrieval_history": [],
                "replies": [], "answer_error": None, "report_recheck": None, "report_recheck_used": False}

    def retrieve(state: WorkflowState, target: Literal["cases", "clauses"], query: str | None = None,
                 case_library_version: str | None = None, issue_id: str | None = None,
                 case_issue: str | None = None, clause_issue: str | None = None):
        operation = ((case_retriever or workers.retrieve_cases) if target == "cases"
                     else (clause_retriever or workers.retrieve_clauses))
        try:
            task = search_task(state, query, case_library_version, issue_id)
            if target == "clauses" and query and state.get("clauses"):
                prior = SearchResult.model_validate_json(state["clauses"])
                task = task.model_copy(update={"prior_clause_refs": prior.source_refs,
                                               "prior_clause_detail_refs": prior.detail_refs,
                                               "clause_follow_up_issue": clause_issue})
            if target == "cases" and query and state.get("cases"):
                prior_cases = SearchResult.model_validate_json(state["cases"])
                task = task.model_copy(update={"prior_case_detail_refs": prior_cases.detail_refs,
                                               "case_follow_up_issue": case_issue})
            result = operation(task)
            consolidated = result.case_delivery_consolidated or result.clause_delivery_consolidated
            if consolidated and (not result.detail_refs or
                    (target == "cases" and (not result.case_delivery_consolidated or not result.library_version)) or
                    (target == "clauses" and not result.clause_delivery_consolidated)):
                return SearchResult(status="unavailable", gaps=("检索交付类型、版本或明细引用不完整。",))
            if consolidated and not result.source_refs and not result.gaps:
                return result.model_copy(update={"status": "partial", "gaps": ("未交付可用材料。",)})
            return result
        except RetrievalUnavailable:
            label = "案例" if target == "cases" else "合同条款"
            return SearchResult(status="unavailable", gaps=(f"{label}检索暂时不可用。",))

    def retrieve_cases(state: WorkflowState):
        return {"cases": retrieve(state, "cases").model_dump_json()}

    def retrieve_clauses(state: WorkflowState):
        return {"clauses": retrieve(state, "clauses").model_dump_json()}

    def join_retrieval(state: WorkflowState):
        task = analysis_task_from_state(state)
        warnings = list(task.search.intake.gaps)
        for label, result in (("案例", task.cases), ("合同条款", task.clauses)):
            if result.status != "ok":
                warnings.append(f"{label}检索结果需要复核。")
            warnings.extend(result.gaps)
        return {"warnings": warnings}

    def analyze(state: WorkflowState):
        task = analysis_task_from_state(state)
        if analysis_agent is not None:
            result, progress = analysis_agent.run(task, state.get("analysis_progress"))
            return {"analysis": result.model_dump_json(), "analysis_progress": progress, "report_recheck": None}
        result = workers.analyze(task)
        return {"analysis": result.model_dump_json()}

    def after_analysis(state: WorkflowState) -> Literal["refine", "clarify", "generate"]:
        result = AnalysisResult.model_validate_json(state["analysis"])
        if result.follow_up and (analysis_agent is not None or not state["follow_up_used"]):
            return "refine"
        return "clarify" if result.question else "generate"

    def refine(state: WorkflowState):
        request = AnalysisResult.model_validate_json(state["analysis"]).follow_up
        assert request is not None
        original = SearchResult.model_validate_json(state[request.target])
        added = retrieve(state, request.target, request.query, original.library_version, request.issue_id,
                         request.case_issue, request.clause_issue)
        if original.library_version and added.library_version and original.library_version != added.library_version:
            added = SearchResult(status="unavailable", gaps=("补检案例库版本与当前任务版本不一致。",),
                                 library_version=original.library_version)
        status = original.status if original.status == added.status else "partial"
        merged = SearchResult(
            status=status,
            source_refs=tuple(dict.fromkeys((*original.source_refs, *added.source_refs))),
            detail_refs=tuple(dict.fromkeys((*original.detail_refs, *added.detail_refs))),
            gaps=tuple(dict.fromkeys((*original.gaps, *added.gaps))),
            library_version=original.library_version or added.library_version,
            review_refs=tuple(dict.fromkeys((*original.review_refs, *added.review_refs))),
        )
        if ((request.target == "cases" and added.case_delivery_consolidated)
                or (request.target == "clauses" and added.clause_delivery_consolidated)):
            merged = added.model_copy(update={"review_refs": merged.review_refs})
        record = RetrievalRecord(request=request, result=added)
        return {request.target: merged.model_dump_json(), "follow_up_used": True,
                "retrieval_history": [*state.get("retrieval_history", []), record.model_dump_json()]}

    def generate(state: WorkflowState):
        result = AnalysisResult.model_validate_json(state["analysis"])
        warnings = list(dict.fromkeys((*state["warnings"], *result.gaps)))
        if result.follow_up:
            warnings.append(f"补检索额度已用完，仍待核查：{result.follow_up.query}")
        if analysis_only:
            return {"warnings": warnings, "outcome": "analysis_with_gaps" if warnings else "analysis_ready"}
        generator = workers.generate if report_generator is None else report_generator
        allow_recheck = analysis_agent is not None and not state.get("report_recheck_used")
        draft = generator(DraftTask(
            analysis_task=analysis_task_from_state(state), analysis=result, warnings=tuple(warnings),
            allow_recheck=allow_recheck,
        ))
        if allow_recheck and draft.recheck:
            return {"report_recheck": draft.recheck.model_dump_json(), "report_recheck_used": True}
        warnings = list(dict.fromkeys((*warnings, *draft.gaps)))
        return {
            "draft": draft.model_dump_json(),
            "warnings": warnings,
            "outcome": "draft_incomplete" if draft.delivery_issues else "draft_with_gaps" if warnings else "draft_ready",
        }

    graph = StateGraph(WorkflowState)
    graph.add_node("intake", intake if frontend is None else frontend)
    for node in (clarify, prepare_search, retrieve_cases, retrieve_clauses,
                 join_retrieval, analyze, refine, generate):
        graph.add_node(node.__name__, node)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "prepare_search")
    graph.add_conditional_edges("clarify", after_clarification)
    graph.add_edge("prepare_search", "retrieve_cases")
    graph.add_edge("prepare_search", "retrieve_clauses")
    graph.add_edge(["retrieve_cases", "retrieve_clauses"], "join_retrieval")
    graph.add_edge("join_retrieval", "analyze")
    graph.add_conditional_edges("analyze", after_analysis)
    graph.add_edge("refine", "join_retrieval")
    graph.add_conditional_edges("generate", lambda state: "analyze" if state.get("report_recheck") else END,
                                {"analyze": "analyze", END: END})
    return graph.compile(checkpointer=checkpointer)
