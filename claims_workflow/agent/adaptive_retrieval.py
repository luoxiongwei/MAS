import json
from claims_workflow.tools.context_views import attempt_view
import unicodedata
from typing import Literal
from uuid import UUID

from pydantic import Field, ValidationError, TypeAdapter
from claims_workflow.tool_contracts import ClauseRead, SliceRead, ReadError

from claims_workflow.agent.analysis_agent import AnalysisPolicyError
from claims_workflow.contracts import Contract, RetrievalUnavailable, SearchResult
from claims_workflow.tools.frontend_tools import ToolContext, ToolFailure


READ_RESULT = TypeAdapter(ClauseRead | SliceRead | ReadError)


class FinishSearch(Contract):
    reason: str = Field(min_length=1, max_length=240)


class SearchAgain(FinishSearch):
    query: str = Field(min_length=1, max_length=160)


ACTIONS = {
    "finish_search": (FinishSearch, "结束检索，说明已覆盖的关键证据或剩余缺口。"),
    "search_again": (SearchAgain, "在原范围内按具体争点改写查询并补查一次。"),
}


class CaseSliceTarget(Contract):
    issue: str = Field(min_length=1, max_length=160)
    case_id: str = Field(min_length=1, max_length=80)
    slice_id: str = Field(min_length=1, max_length=100)


class ReadCaseSlice(CaseSliceTarget):
    field: Literal["event", "summary", "warning", "related_laws"] = "event"
    offset: int = Field(default=0, ge=0)


class IncludeCaseSlice(CaseSliceTarget, FinishSearch):
    pass


class ExcludeCaseSlice(CaseSliceTarget, FinishSearch):
    pass


class CaseSearchAgain(SearchAgain):
    issue: str = Field(min_length=1, max_length=160)
    missing_condition: str = Field(min_length=1, max_length=240)


class CaseReviewGap(Contract):
    issue: str = Field(min_length=1, max_length=160)
    kind: Literal["无可比切块", "本案事实待核"]
    missing: str = Field(min_length=1, max_length=240)


class CaseFinishSearch(FinishSearch):
    remaining_gaps: tuple[CaseReviewGap, ...] = Field(max_length=18)


CASE_ACTIONS = {
    "include_case_slice": (IncludeCaseSlice, "纳入目录中已核读但未自动命中的切块，说明事实可比性。"),
    "read_case_slice": (ReadCaseSlice, "按争点、案号索引和切块 ID 读取已展示的人工内容。"),
    "exclude_case_slice": (ExcludeCaseSlice, "因对象或条件不同剔除已阅读的切块，保留具体理由。"),
    "search_again": (CaseSearchAgain, "说明缺少的比较条件，按争点重新找案并在候选案内找切块。"),
    "finish_search": (CaseFinishSearch, "提交剩余切块或本案事实缺口并结束。"),
}


class ReadClause(Contract):
    clause_id: str = Field(min_length=1, max_length=150)
    offset: int = Field(default=0, ge=0)


class ClauseSearchAgain(SearchAgain):
    issue: str = Field(min_length=1, max_length=160)
    missing_condition: str = Field(min_length=1, max_length=240)


class ClauseReviewGap(Contract):
    issue: str = Field(min_length=1, max_length=160)
    missing: str = Field(min_length=1, max_length=240)
    kind: Literal["合同条款", "事实或材料", "检索额度"]


class ClauseFinishSearch(FinishSearch):
    covered_issues: tuple[str, ...] = Field(max_length=24)
    remaining_gaps: tuple[ClauseReviewGap, ...] = Field(max_length=24)


class ReviewClause(FinishSearch):
    issue: str = Field(min_length=1)
    clause_id: str = Field(min_length=1)
    decision: Literal["exclude", "supporting"]


CLAUSE_ACTIONS = {
    "review_clause": (ReviewClause, "对指定争点剔除或降级已读条款，重新分配交付名额。"),
    "read_clause": (ReadClause, "读取已召回的合同条款正文。长条款可按 offset 继续读取。"),
    "search_again": (ClauseSearchAgain, "针对明确的合同条件，在本事项快照中补查。"),
    "finish_search": (ClauseFinishSearch, "结束检索，并逐项交接已覆盖的争点和剩余缺口。"),
}


def actions_for(schemas):
    return {name: {"description": description, "parameters": schema.model_json_schema()}
            for name, (schema, description) in schemas.items()}


def search_summary(kind, result, context):
    coverage = []
    issue_queries = {}
    for ref in result.detail_refs:
        try:
            report = context.load(ref, kind)
            if kind == "clause-search":
                clauses = {row["clause_id"]: row for row in report.get("clauses", ())}
                for row in report["issues"]:
                    candidates = []
                    for hit in row["hits"]:
                        clause = clauses.get(hit.get("clause_id"))
                        if clause:
                            candidates.append({"clause_id": clause["clause_id"], "number": clause["number"],
                                               "contract_part": clause["contract_part"], "path": clause["path"],
                                               "relevance": hit["relevance"]})
                    coverage.append({"issue": row["issue"], "queries": row.get("queries", []),
                                     "query_evidence": row.get("query_evidence", {}),
                                     "found": row.get("categories_found", []),
                                     "unverified": row.get("categories_unverified", []),
                                     "direct_hits": sum(hit["relevance"] == "direct" for hit in row["hits"]),
                                     "candidates": candidates})
            else:
                issue_queries.update(report.get("issue_queries", {}))
                coverage.extend({"case_id": row["case_id"], "docket": row.get("docket"),
                                 "contract_chain": row.get("contract_chain"), "issues": {
                    issue: [{"slice_id": hit["slice_id"], "terms": hit.get("matched_terms", [])[:8],
                             "keywords": hit.get("keywords", []), "responsibility": hit.get("responsibility"),
                             "comparison": hit.get("comparison"), "has_adverse": bool(hit.get("adverse_clues"))}
                            for hit in hits]
                    for issue, hits in row["issues"].items()}} for row in report["cases"])
        except (KeyError, OSError, TypeError, ValueError, ToolFailure):
            coverage.append({"status": "检索明细不可读"})
    return {"status": result.status, "source_count": len(result.source_refs),
            "gaps": result.gaps[:12], "coverage": coverage, **({"issue_queries": issue_queries} if kind == "case-search" else {})}


class AdaptiveRetrievalAgent:
    def __init__(self, data_dir, kind, retrieve, policy, *, compound=None):
        self.compound = compound if compound is not None else getattr(policy, "compound", False)
        self.data_dir = data_dir
        self.kind = kind
        self.retrieve = retrieve
        self.policy = policy

    def __call__(self, task):
        initial = self.retrieve(task)
        if initial.status == "unavailable":
            return initial
        claim = task.claim
        context = ToolContext(claim, self.data_dir, self.data_dir / UUID(claim.matter_id).hex / "artifacts")
        if self.compound and (initial.clause_delivery_consolidated or initial.case_delivery_consolidated):
            from .retrieval_review import Review
            try:
                session = Review(self, task, initial, context)
            except (KeyError, ValueError, OSError, ToolFailure, IndexError):
                return self.finish(context, [initial], [], [], "候选目录加载失败，保留初检结果。")
            return session.run()
        if self.kind == "clause-search":
            return self.review_clauses(task, initial, context)
        if initial.case_delivery_consolidated:
            return self.review_cases(task, initial, context)
        results = [initial]
        steps = [{"query": task.follow_up, "result": search_summary(self.kind, initial, context)}]
        trace = []
        seen = {"".join(unicodedata.normalize("NFKC", (task.follow_up or "")).casefold().split())}
        tools = actions_for(ACTIONS)
        version = task.case_library_version or initial.library_version
        gap = None
        for remaining in (2, 1, 0):
            try:
                available = tools if remaining else {"finish_search": tools["finish_search"]}
                choice = self.policy(tools=available, inputs={"attempts": steps, "remaining_searches": remaining})
                if choice.name not in available:
                    raise ValueError("unknown action")
                action = ACTIONS[choice.name][0].model_validate(choice.arguments)
                if not action.reason.strip():
                    raise ValueError("empty reason")
            except (AnalysisPolicyError, ValidationError, ValueError):
                gap = "检索复核模型不可用或返回无效动作，保留已取得的证据。"
                break
            trace.append({"action": choice.name, **action.model_dump()})
            if not isinstance(action, SearchAgain):
                break
            query = "".join(unicodedata.normalize("NFKC", action.query).casefold().split())
            if query in seen:
                gap = "检索复核给出重复或空白查询，已结束自动补查。"
                break
            seen.add(query)
            try:
                result = self.retrieve(task.model_copy(update={"follow_up": action.query.strip(),
                                                               "case_library_version": version}))
            except RetrievalUnavailable:
                gap = "自动补查暂不可用，保留已取得的证据。"
                break
            if self.kind == "case-search" and result.library_version != version:
                gap = "自动补查案例库版本不一致，已丢弃该轮结果。"
                break
            results.append(result)
            steps.append({"query": action.query, "result": search_summary(self.kind, result, context)})
        return self.finish(context, results, steps, trace, gap)

    def review_cases(self, task, initial, context):
        from claims_workflow.agent.case_retriever import (CaseLibrary, build_case_tools,
            complete_case_search, comparison_details, claim_outcomes)

        try:
            library = CaseLibrary.load(self.data_dir, initial.library_version)
            reader = build_case_tools(library, self.data_dir / "models" / "bge-m3-int8")
        except (ValueError, KeyError, OSError, ToolFailure):
            library = None

        def directory_for(result):
            if library is None:
                return {}
            report = context.load(result.detail_refs[0], "case-search")
            directory = {}
            for cid in report["candidate_order"]:
                if cid not in library.cases:
                    continue
                card = library.cases[cid]
                directory[cid] = {k: card.get(k, "") for k in
                                  ("docket", "contract_chain", "overview", "summary", "insights")}
                directory[cid]["slices"] = {sid: {k: raw[k] for k in ("keywords", "responsibility")}
                                            for sid, raw in card["slices"].items()}
            return directory

        def normalize(text):
            return "".join(unicodedata.normalize("NFKC", text).casefold().split())

        current = initial
        summary = search_summary(self.kind, current, context)
        steps = [{"query": task.follow_up, "result": summary}]
        seen = {(issue, normalize(query)) for issue, query in summary["issue_queries"].items()}
        tools = actions_for(CASE_ACTIONS)
        observations, trace = [], []
        read = set()
        events_read = set()
        reads_left, exclusions_left, searches_left = 6, 3, 2
        directory = directory_for(current)
        gap = None
        review_gaps = ()
        for turn in range(12):
            available = {"finish_search": tools["finish_search"]}
            if turn < 11:
                if reads_left:
                    available["read_case_slice"] = tools["read_case_slice"]
                if exclusions_left and read:
                    if directory:
                        available["include_case_slice"] = tools["include_case_slice"]
                    available["exclude_case_slice"] = tools["exclude_case_slice"]
                if searches_left:
                    available["search_again"] = tools["search_again"]
            try:
                for row in observations:
                    READ_RESULT.validate_json(json.dumps(row))
                choice = self.policy(tools=available, inputs={"statement": task.claim.statement,
                                                               "replies": [r.answer.text for r in task.replies],
                                                               "case_directory": directory,
                                                               "attempts": attempt_view(steps, "cases", True), "observations": observations,
                                                               "remaining_searches": searches_left})
                if choice.name not in available:
                    raise ValueError("unsupported case action")
                action = CASE_ACTIONS[choice.name][0].model_validate_json(json.dumps(choice.arguments))
            except (AnalysisPolicyError, ValidationError, ValueError):
                gap = "案例复核遇到无效动作或模型不可用，保留已获取的切块。"
                break
            trace.append({"action": choice.name, **action.model_dump(mode="json")})
            if isinstance(action, CaseFinishSearch):
                if set(item.issue for item in action.remaining_gaps) <= summary["issue_queries"].keys():
                    review_gaps = tuple(f"类案复核「{item.issue}」{item.kind}：{item.missing}"
                                        for item in action.remaining_gaps)
                else:
                    gap = "案例复核交接引用了未经检索的争点。"
                break
            if isinstance(action, CaseSearchAgain):
                key = (action.issue, normalize(action.query))
                if (action.issue not in summary["issue_queries"] or not key[1] or key in seen
                        or not action.missing_condition.strip() or not action.reason.strip()):
                    gap = "案例补查未指向已检索争点、缺乏比较条件或查询重复。"
                    break
                seen.add(key)
                searches_left -= 1
                try:
                    proposed = self.retrieve(task.model_copy(update={"follow_up": action.query.strip(),
                        "case_follow_up_issue": action.issue, "prior_case_detail_refs": current.detail_refs,
                        "case_library_version": current.library_version}))
                except RetrievalUnavailable:
                    gap = "定向案例补查暂不可用。"
                    break
                if proposed.library_version != current.library_version or not proposed.case_delivery_consolidated:
                    gap = "案例补查未能在当前锁定版本完成。"
                    break
                current = proposed
                directory = directory_for(current)
                summary = search_summary(self.kind, current, context)
                steps.append({"query": action.query, "issue": action.issue, "result": summary})
                continue

            key = (action.case_id, action.issue, action.slice_id)
            report = context.load(current.detail_refs[0], "case-search")
            hit = next((item for card in report["cases"] if card["case_id"] == action.case_id
                        for item in card["issues"].get(action.issue, ()) if item["slice_id"] == action.slice_id), None)
            if isinstance(action, ReadCaseSlice):
                reads_left -= 1
                if (hit is None and action.issue in summary["issue_queries"]
                        and action.slice_id in directory.get(action.case_id, {}).get("slices", {})):
                    hit = reader.invoke("read_slice", {"case_id": action.case_id, "slice_id": action.slice_id}, context)
                if hit is None:
                    observations.append({"tool": choice.name, "slice_id": action.slice_id, "error": "切块不在该案该争点的候选中。"})
                    continue
                text = hit.get("contents", {}).get(action.field, {}).get("text", hit.get(action.field, ""))
                if not text or not text[action.offset:action.offset + 2400].strip():
                    observations.append({"tool": choice.name, "slice_id": action.slice_id, "field": action.field,
                                         "error": "该字段为空或偏移量超出正文，请改读有效内容。"})
                    continue
                stop = min(len(text), action.offset + 2400)
                read.add(key)
                if action.field == "event":
                    events_read.add(key)
                observations.append({"tool": choice.name, "case_id": action.case_id, "slice_id": action.slice_id,
                                     "issue": action.issue, "field": action.field, "text": text[action.offset:stop],
                                     "next_offset": stop if stop < len(text) else None})
            elif isinstance(action, IncludeCaseSlice):
                if (key not in events_read or hit is not None or not action.reason.strip()
                        or list(key) in report.get("excluded_slices", [])
                        or action.slice_id not in directory.get(action.case_id, {}).get("slices", {})):
                    gap = "只能补入当前目录中已核读事件、尚未交付且未剔除的切块。"
                    break
                exclusions_left -= 1
                raw = reader.invoke("read_slice", {"case_id": action.case_id, "slice_id": action.slice_id}, context)
                card = reader.invoke("graph_expand", {"case_id": action.case_id}, context)
                card.pop("slice_ids")
                outcomes = claim_outcomes(raw, action.issue)
                match = {k: raw[k] for k in ("slice_id", "keywords", "responsibility", "contents")}
                match.update(score=0.0, basis=action.reason, retrieval_basis=["智能体核读"],
                             claim_outcomes=outcomes, adverse_clues=[item for item in outcomes
                                if item["issue_match"] and item["direction"] == "对承包方不利"],
                             comparison=comparison_details(
                                 action.issue, raw, {"matched_terms": [], "focus_phrase": action.reason}))
                card["issues"] = {action.issue: [match]}
                current = complete_case_search(context, [report, {**report, "candidate_ref": None, "cases": [card]}])
                summary = search_summary(self.kind, current, context)
                steps.append({"included_slice": action.slice_id, "issue": action.issue, "result": summary})
            elif hit is not None and key in read and action.reason.strip():
                exclusions_left -= 1
                current = complete_case_search(context, [report], excluded=(key,))
                summary = search_summary(self.kind, current, context)
                steps.append({"excluded_slice": action.slice_id, "issue": action.issue, "result": summary})
            else:
                gap = "案例复核剔除请求未对应已读切块或缺少理由。"
                break
        read_log = [{key: value for key, value in row.items() if key != "text"} for row in observations]
        result = self.finish(context, [current], steps, trace, gap, observations=read_log, review_gaps=review_gaps)
        return result.model_copy(update={"case_delivery_consolidated": True})

    def review_clauses(self, task, initial, context):
        from claims_workflow.agent.clause_retriever import MATTER_DELIVERY_LIMIT

        def key(text):
            return "".join(unicodedata.normalize("NFKC", text).casefold().split())

        results = [initial]
        steps = [{"query": task.follow_up, "result": search_summary(self.kind, initial, context)}]
        seen = {key(query) for row in steps[0]["result"]["coverage"] for query in row.get("queries", ())}
        if task.follow_up:
            seen.add(key(task.follow_up))
        trace = []
        observations = []
        schemas = actions_for(CLAUSE_ACTIONS)
        reads_left, searches_left = 3, 2
        review_gaps = ()
        gap = None
        reviewed = set()
        for turn in range(10):
            replaceable = results[-1].clause_delivery_consolidated
            prior_refs = results[-1].source_refs if replaceable else tuple(dict.fromkeys(
                (*task.prior_clause_refs, *(ref for row in results for ref in row.source_refs))))
            remaining = max(0, MATTER_DELIVERY_LIMIT - len(prior_refs))
            tools = {"finish_search": schemas["finish_search"]}
            if turn < 9 and replaceable and observations and len(reviewed) < 3:
                tools["review_clause"] = schemas["review_clause"]
            if turn < 9 and reads_left:
                tools["read_clause"] = schemas["read_clause"]
            if turn < 9 and searches_left and (remaining or replaceable):
                tools["search_again"] = schemas["search_again"]
            valid_issues = {row["issue"] for step in steps for row in step["result"]["coverage"] if "issue" in row}
            covered = {row["issue"] if replaceable else step.get("issue") or row["issue"]
                       for step in (steps[-1:] if replaceable else steps)
                       for row in step["result"]["coverage"] if row.get("direct_hits")}
            try:
                for row in observations:
                    READ_RESULT.validate_json(json.dumps(row))
                decision = self.policy(tools=tools, inputs={"statement": task.claim.statement,
                                                            "replies": [r.answer.text for r in task.replies],
                                                            "attempts": attempt_view(steps, "contract", replaceable), "observations": observations,
                                                            "remaining_searches": searches_left if remaining or replaceable else 0,
                                                            "remaining_new_clauses": remaining})
                if decision.name not in tools:
                    raise ValueError("unknown action")
                action = CLAUSE_ACTIONS[decision.name][0].model_validate_json(json.dumps(decision.arguments))
            except (AnalysisPolicyError, ValidationError, ValueError):
                gap = "合同检索复核给出无效动作或不可用，保留已找到的条款。"
                break
            trace.append({"action": decision.name, **action.model_dump(mode="json")})
            if isinstance(action, ClauseFinishSearch):
                cited = set(action.covered_issues) | {item.issue for item in action.remaining_gaps}
                if (not action.reason.strip() or not cited <= valid_issues
                        or not set(action.covered_issues) <= covered):
                    gap = "合同检索交接含无法核对的争点或结论，保留已找到的条款。"
                else:
                    review_gaps = tuple(f"合同检索复核「{item.issue}」的{item.kind}缺口：{item.missing}"
                                        for item in action.remaining_gaps)
                break
            if isinstance(action, ReadClause):
                reads_left -= 1
                observations.append(self.read_clause(context, results, action))
                continue
            if isinstance(action, ReviewClause):
                pair = (action.issue, action.clause_id)
                scope = {(row["issue"], item["clause_id"]) for row in steps[-1]["result"]["coverage"]
                         for item in row.get("candidates", ())}
                if (pair not in scope or pair in reviewed or not action.reason.strip()
                        or not any(r.get("clause_id") == action.clause_id and r.get("text") for r in observations)):
                    gap = "条款复核须针对当前争点下已读、未经处置的条款。"
                    break
                revised = self.retrieve(task.model_copy(update={"prior_clause_detail_refs": results[-1].detail_refs}),
                                        review=action)
                if not revised.clause_delivery_consolidated:
                    gap = "条款重新筛选失败，保留原交付。"
                    break
                reviewed.add(pair)
                results = [revised]
                steps.append({"review": action.decision, "issue": action.issue,
                              "result": search_summary(self.kind, revised, context)})
                continue
            query = key(action.query)
            if action.issue not in valid_issues or not query or query in seen or not action.missing_condition.strip() or not action.reason.strip():
                gap = "合同检索补查未指向已观察的争点或给出了空白、重复查询。"
                break
            seen.add(query)
            searches_left -= 1
            try:
                result = self.retrieve(task.model_copy(update={"follow_up": action.query.strip(),
                                                               "clause_follow_up_issue": action.issue,
                                                               "prior_clause_detail_refs": results[-1].detail_refs,
                                                               "prior_clause_refs": prior_refs}))
            except RetrievalUnavailable:
                gap = "合同条款补查暂不可用，保留已找到的条款。"
                break
            if replaceable and not result.clause_delivery_consolidated:
                gap = "合同补查未能合并，保留原交付。"
                break
            if result.clause_delivery_consolidated:
                results = [result]
            else:
                results.append(result)
            steps.append({"query": action.query, "issue": action.issue,
                          "result": search_summary(self.kind, result, context)})
        read_log = [{key: value for key, value in item.items() if key != "text"} for item in observations]
        return self.finish(context, results, steps, trace, gap, observations=read_log, review_gaps=review_gaps)

    def read_clause(self, context, results, action):
        for ref in dict.fromkeys(ref for row in results for ref in row.detail_refs):
            try:
                report = context.load(ref, "clause-search")
            except (OSError, ValueError, ToolFailure):
                continue
            for row in report.get("clauses", ()):
                if row["clause_id"] == action.clause_id:
                    text = row["text"]
                    stop = min(action.offset + 2400, len(text))
                    return {"tool": "read_clause", "clause_id": action.clause_id, "path": row["path"],
                            "offset": action.offset, "text": text[action.offset:stop],
                            "next_offset": stop if stop < len(text) else None}
        return {"tool": "read_clause", "clause_id": action.clause_id, "error": "条款不在本轮已召回的结果中。"}

    def finish(self, context, results, steps, trace, gap, *, observations=(), review_gaps=()):
        initial = results[0]
        review = context.save("retrieval-review", {"kind": self.kind, "steps": steps, "decisions": trace, "gap": gap,
                                                    "detail_refs": [ref for row in results for ref in row.detail_refs],
                                                    "observations": observations})
        gaps = tuple(dict.fromkeys((*review_gaps, *(g for row in results for g in row.gaps))))
        return SearchResult(status="partial" if gap or review_gaps or any(row.status != "ok" for row in results) else "ok",
                            source_refs=tuple(dict.fromkeys(ref for row in results for ref in row.source_refs)),
                            detail_refs=tuple(dict.fromkeys(ref for row in results for ref in row.detail_refs)),
                            gaps=(*gaps, gap) if gap else gaps, library_version=initial.library_version,
                            review_refs=(review,), case_delivery_consolidated=initial.case_delivery_consolidated,
                            clause_delivery_consolidated=initial.clause_delivery_consolidated)
