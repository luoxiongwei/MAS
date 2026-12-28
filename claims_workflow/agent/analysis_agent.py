import json
from claims_workflow.tools.context_views import analysis_view, enabled
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Literal
from uuid import UUID, uuid4

from pydantic import Field
from claims_workflow.analysis_contracts import Assessment, right_catalog

from claims_workflow.case_contracts import CaseComparison
from claims_workflow.clause_contracts import ClauseSource
from claims_workflow.tool_contracts import EvidenceList, Accepted, Count, Text
from claims_workflow.analysis_contracts import PHASES, Finding, IssueAnalysis
from claims_workflow.tools.analysis_evidence import (
    Evidence, ListEvidence, ReadEvidence,
    collect_evidence, unwrap_clause,
)
from claims_workflow.contracts import AnalysisResult, AnalysisTask, Contract, IssueQuestion, PendingQuestion, RetrievalRequest, SearchResult
from claims_workflow.agent.frontend_react import ToolCall
from claims_workflow.tools.frontend_tools import Tool, ToolContext, ToolFailure, ToolRegistry


class EvidenceLocator(Contract):
    issue_id: str | None = None
    question_id: str | None = None
    fact_index: Count | None = None
    speaker: str | None = None
    document_id: str | None = None
    page: int | None = None
    block: Count | None = None
    bbox: tuple[float, float, float, float] | None = None
    snapshot: str | None = None
    report: str | None = None
    clause_id: str | None = None
    path: tuple[str, ...] = ()
    source: tuple[ClauseSource, ...] = ()
    issues: tuple[str, ...] = ()
    version: str | None = None
    case_id: str | None = None
    docket: str | None = None
    slice_id: str | None = None
    issue: str | None = None
    field: Literal["contract_chain", "overview", "summary", "insights", "responsibility",
                   "event", "warning", "related_laws"] | None = None
    keywords: tuple[str, ...] = ()
    comparison: CaseComparison | None = None
    content_id: str | None = None
    start: Count | None = None
    end: Count | None = None


class EvidencePage(Contract):
    kind: Literal["statement", "answer", "matter", "document", "clause", "case"]
    label: str
    text: str
    locator: EvidenceLocator
    ref: Text
    next_offset: Count | None


class BatchRead(Contract):
    refs: tuple[Text, ...] = Field(min_length=1, max_length=6)


class EvidenceBatch(Contract):
    unavailable: tuple[str, ...] = ()
    items: tuple[EvidencePage, ...]


class ReadIssue(Contract):
    issue_id: Text


class CompleteAnalysis(Contract):
    assessment: Assessment
    coverage: dict[str, str] = Field(default_factory=dict, description="原目录键到已提交争点 ID 的映射，可多对一")
    reconsider: dict[str, str] = Field(default_factory=dict, description="曾被排除后重新引用的切块 ID 及具体理由")
    deferred: dict[str, str] = Field(default_factory=dict, description="未纳入分析的原目录键及具体原因")
    gaps: tuple[str, ...] = ()


class AnalysisProgress(Contract):
    steps: int = 0
    focus: str | None = None
    repair_until: int = 0
    recheck_id: str | None = None
    coverage: dict[str, str] = Field(default_factory=dict)
    issues: dict[str, IssueAnalysis] = Field(default_factory=dict)
    stale_issues: tuple[str, ...] = ()
    refreshed: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    questions: tuple[IssueQuestion, ...] = ()
    requests: tuple[RetrievalRequest, ...] = ()
    observations: tuple[dict, ...] = ()


class AnalysisPolicyError(RuntimeError):
    """A recoverable model provider failure."""


class AnalysisPolicy(Protocol):
    def __call__(self, *, tools: dict, inputs: dict) -> ToolCall: ...


@dataclass(frozen=True)
class AnalysisAgent:
    data_dir: Path
    policy: AnalysisPolicy
    max_steps: int = 36
    repair_steps: int = 6
    questions_per_issue: int = 3
    searches_per_issue: int = 3
    max_questions: int = 6
    max_searches: int = 6

    def run(self, task: AnalysisTask, saved: str | None):
        claim = task.search.claim
        folder = self.data_dir / UUID(claim.matter_id).hex
        context = ToolContext(claim, self.data_dir, folder / "artifacts")
        progress = AnalysisProgress.model_validate_json(saved) if saved else AnalysisProgress()
        catalog = {}
        case_guide = []
        evidence, gaps = collect_evidence(task, context, issue_catalog=catalog, case_guide=case_guide)
        issues = dict(progress.issues)
        stale = set(progress.stale_issues)
        # An event may be resolved by a differently named issue, but only after new evidence.
        refreshed = {key: set(ids) for key, ids in progress.refreshed.items()}

        event_names = {row["event_id"]: name for name, row in catalog.items() if row.get("event_id")}

        def invalidate(key):
            key = event_names.get(key, key)
            stale.add(key)
            refreshed[key] = set()
            if key in progress.coverage:
                stale.add(progress.coverage[key])
        for key, issue in issues.items():
            try:
                validate_issue(issue, evidence)
            except ToolFailure:
                stale.add(key)
        observations = list(progress.observations)
        # Never replay obsolete material from a prior retrieval or issue revision.
        for index, item in enumerate(observations):
            value = item.get("result", {})
            if item["tool"] == "read_issue_analysis" and value:
                observations[index] = {"tool": item["tool"], "previously_read": value.get("issue_id")}
            if item["tool"] in {"read_evidence", "read_evidence_batch"} and value:
                pages = value.get("items", [value])
                if any(page.get("ref") not in evidence or
                       page.get("text", "") not in evidence[page["ref"]].text for page in pages):
                    observations[index] = {"tool": item["tool"], "error": "材料版本已更新，请重新读取。"}
        focus = progress.focus
        coverage = {k: v for k, v in progress.coverage.items() if k in catalog}
        deferred = {}
        reconsider = {}
        exclusions = {sid: set(block["excluded_for"]) for card in case_guide
                      for sid, block in card["blocks"].items() if block.get("excluded_for")}
        repair_until = progress.repair_until
        recheck_id = progress.recheck_id
        if task.report_recheck:
            recheck_id = task.report_recheck.issue_id
            repair_until = progress.steps + self.repair_steps
            stale.add(task.report_recheck.issue_id)
            observations.append({"tool": "report_recheck", "result": task.report_recheck.model_dump(mode="json")})
        questions = list(progress.questions)
        requests = list(progress.requests)
        steps = progress.steps
        limit = repair_until or self.max_steps

        def persist():
            return AnalysisProgress(refreshed={k: tuple(sorted(v)) for k,v in refreshed.items()}, steps=steps, issues=issues, focus=focus, coverage=coverage,
                                    recheck_id=recheck_id, repair_until=repair_until, stale_issues=tuple(sorted(stale)),
                                    observations=tuple(observations[-12:]), questions=tuple(questions),
                                    requests=tuple(requests)).model_dump_json()

        def finish(extra=(), assessment=None):
            findings = sorted((issue for key, issue in issues.items() if key not in stale),
                              key=lambda issue: PHASES.index(issue.phase))
            exported = []
            cited = {}
            for issue in findings:
                item = issue.model_dump(mode="json")
                for row, payload in zip(issue.exceptions, item["exceptions"], strict=True):
                    payload["status"] = row.status
                exported.append(item)
                for ref in issue_citations(issue):
                    cited[ref.ref] = evidence[ref.ref].model_dump(mode="json", exclude={"text"})
            missing = [name for name in catalog if coverage.get(name) not in issues
                       or coverage[name] in stale]
            warnings = tuple(dict.fromkeys((*gaps, *extra,
                *(f"争点「{name}」未覆盖，{deferred.get(name, '未提交判断')}" for name in missing),
                *((f"生成端退回的争点「{recheck_id}」未完成复核。",) if recheck_id and not assessment else ()),
                *(gap for issue in findings for gap in issue.evidence_gaps),
                *(gap for issue in findings for exception in issue.exceptions for gap in exception.missing_evidence),
                *(f"争点「{key}」尚待重新核查。" for key in sorted(stale)),
                *(("尚无经校验的争点分析。",) if not findings else ()))))
            ref = context.save("analysis", {
                "event_issues": {row["event_id"]: coverage[name] for name, row in catalog.items()
                                 if row.get("event_id") and name in coverage and name not in missing},
                "assessment": assessment, "reconsider": reconsider, "coverage": coverage, "deferred": deferred,
                "uncovered": missing, "recheck_pending": recheck_id if not assessment else None, "revision_id": claim.revision_id, "issues": exported, "sources": cited,
                "replies": [reply.model_dump(mode="json") for reply in task.search.replies],
                "unresolved_issue_ids": sorted(stale), "gaps": warnings,
            })
            return AnalysisResult(analysis_ref=ref, gaps=warnings, incomplete=assessment is None), persist()

        def list_evidence(_context, args):
            query = args.query.casefold()
            rows = [(ref, row) for ref, row in evidence.items() if row.kind == args.kind and
                    query in " ".join((row.label, *row.locator.get("issues", []),
                                       row.text if row.kind == "document" else "")).casefold()]
            page = rows[args.offset:args.offset + 20]
            return {"total": len(rows), "next_offset": args.offset + 20 if args.offset + 20 < len(rows) else None,
                    "items": [{"ref": ref, "label": row.label, "preview": row.text[:180]}
                              for ref, row in page]}

        def read_evidence(_context, args):
            row = evidence.get(args.ref)
            if row is None:
                raise ToolFailure("unknown_evidence", "引用不在当前事项材料范围内。")
            return evidence_page(args.ref, row, args.offset)

        def read_batch(ctx, args):
            refs = list(dict.fromkeys(args.refs))
            missing = [ref for ref in refs if ref not in evidence]
            if len(missing) == len(refs):
                raise ToolFailure("unknown_evidence", "引用均已失效，请重新查看证据目录。")
            return {"items": [read_evidence(ctx, ReadEvidence(ref=ref)) for ref in refs if ref in evidence],
                    "unavailable": missing}

        def submit_issue(_context, issue):
            validate_issue(issue, evidence)
            issues[issue.issue_id] = issue
            for name in catalog:
                if name in (issue.issue_id, issue.title):
                    coverage[name] = issue.issue_id
            for ids in refreshed.values():
                ids.add(issue.issue_id)
            stale.discard(issue.issue_id)
            refreshed.pop(issue.issue_id, None)
            return {"accepted": issue.issue_id}

        def ask_user(_context, question):
            prior = [item for item in questions if item.issue_id == question.issue_id]
            if len(questions) >= self.max_questions or len(prior) >= self.questions_per_issue:
                raise ToolFailure("question_budget", "追问额度已用完，请保留条件分支和证据缺口。")
            if any(item.text.strip() == question.text.strip() for item in prior):
                raise ToolFailure("duplicate_question", "此前已询问同一问题，请使用已获得的答复。")
            questions.append(question)
            invalidate(question.issue_id)
            return PendingQuestion(question_id=uuid4().hex, revision_id=claim.revision_id,
                                   **question.model_dump()).model_dump(mode="json")

        case_issues = {key for key, group in catalog.items() if group.get("case_searched")}
        clause_issues = {key for key, group in catalog.items() if "contract_queries" in group}

        def request_search(_context, request):
            if request.clause_issue and (request.target != "clauses" or request.clause_issue not in clause_issues):
                raise ToolFailure("invalid_clause_issue", "合同补查须使用已有合同争点名称，新争点留空。")
            if request.case_issue and (request.target != "cases" or request.case_issue not in case_issues):
                raise ToolFailure("invalid_case_issue", "案例补检须使用已返回的案例争点名称，新争点留空。")
            prior = [item for item in requests if item.issue_id == request.issue_id]
            if not request.issue_id:
                raise ToolFailure("missing_issue", "补检需要关联争点 ID。")
            if len(requests) >= self.max_searches or len(prior) >= self.searches_per_issue:
                raise ToolFailure("search_budget", "补检额度已用完，请在分析中记录剩余缺口。")
            if any(item.target == request.target and item.query.strip() == request.query.strip() for item in prior):
                raise ToolFailure("duplicate_search", "已执行同一争点的相同检索，请改用更具体的检索条件。")
            requests.append(request)
            invalidate(request.issue_id)
            return request.model_dump(mode="json")

        def read_issue(_context, args):
            if args.issue_id not in issues or args.issue_id in stale:
                raise ToolFailure("invalid_issue", "请读取当前已提交且未失效的争点。")
            return issues[args.issue_id].model_dump(mode="json")

        def focus_issue(_context, args):
            if args.issue_id != "*" and args.issue_id not in catalog:
                raise ToolFailure("invalid_issue", "请使用 issue_catalog 的原始键名或 *。")
            return {"issue_id": args.issue_id}

        registry = ToolRegistry({
            "focus_issue": Tool("用 issue_catalog 的键聚焦一个争点，* 恢复全案。", ReadIssue, focus_issue, ReadIssue),
            "read_issue_analysis": Tool("展开已提交的关联争点全文。", ReadIssue, read_issue, IssueAnalysis),
            "list_evidence": Tool("按来源、标题和争点查看材料目录及摘录。", ListEvidence, list_evidence, EvidenceList),
            "read_evidence_batch": Tool("批量读取同一判断需要的材料首页，最多六个引用。", BatchRead, read_batch, EvidenceBatch),
            "read_evidence": Tool("按引用分页读取材料及定位信息。", ReadEvidence, read_evidence, EvidencePage),
            "ask_user": Tool("仅当不同回答会改变争点结论时暂停询问，列出至少两种答案的影响。", IssueQuestion, ask_user, PendingQuestion),
            "request_retrieval": Tool("指定争点、检索对象及具体查询，由总控安排补检。", RetrievalRequest, request_search, RetrievalRequest),
            "submit_issue": Tool("提交或更新一个争点的初步定责、定权及例外分析。", IssueAnalysis, submit_issue, Accepted),
            "complete_analysis": Tool("完成分析。尚缺依据的部分说明缺口。", CompleteAnalysis,
                                      lambda _, args: args.model_dump(mode="json"), CompleteAnalysis),
        })
        tools = registry.schemas()
        if not enabled("analysis"):
            tools.pop("read_issue_analysis")
            tools.pop("focus_issue")
        inputs = {
            "statement": claim.statement,
            "claimant_role": claim.claimant_role,
            "issue_catalog": catalog,
            "case_guide": case_guide,
            "case_materials": [{"ref": ref, "label": row.label} for ref, row in evidence.items()
                               if row.kind == "case" and not row.locator.get("slice_id")],
            "evidence_gaps": gaps,
            "case_issues": sorted(case_issues),
            "initial_issues": task.search.intake.search_terms,
            "initial_material": [evidence_page(ref, row, limit=600) for ref, row in evidence.items()
                                 if row.kind in {"statement", "matter", "answer"}][:25],
            "retrieval": {"cases": search_summary(task.cases, context), "clauses": search_summary(task.clauses, context)},
            "follow_up_results": [{"request": row.request.model_dump(mode="json"), "result": search_summary(row.result)}
                                  for row in task.retrieval_history],
            "replies": [reply.model_dump(mode="json") for reply in task.search.replies],
        }
        while steps < limit:
            steps += 1
            payload = {**inputs, "right_catalog": right_catalog(i for key, i in issues.items() if key not in stale), "submitted_issues": [issue.model_dump(mode="json") for issue in issues.values()],
                       "stale_issues": sorted(stale), "observations": observations[-12:],
                       "coverage": coverage, "focus": focus,
                       "remaining_steps": limit - steps}
            try:
                action: ToolCall = self.policy(tools=tools, inputs=analysis_view(payload))
            except AnalysisPolicyError as error:
                return finish((str(error),))
            try:
                if action.name not in tools:
                    raise ToolFailure("tool_not_allowed", "本轮未开放该工具。")
                result = registry.invoke(action.name, action.arguments, context)
                if action.name == "focus_issue":
                    focus = result["issue_id"]
                if action.name == "complete_analysis":
                    supplied = {event_names.get(k, k): v for k, v in result["coverage"].items()}
                    if len(supplied) != len(result["coverage"]):
                        raise ToolFailure("invalid_coverage", "同一事件请只使用事件 ID 或名称之一。")
                    proposed = {**coverage, **supplied}
                    resolved = {k for k in stale if k not in issues and k in catalog
                                and proposed.get(k) in refreshed.get(k, set())}
                    remaining = stale - resolved
                    if not issues or remaining:
                        raise ToolFailure("incomplete_analysis", "尚待重新提交或关联新判断：" +
                                          ("、".join(sorted(remaining)) or "无有效争点"))
                    skipped = {event_names.get(k, k): v for k, v in result["deferred"].items()}
                    if (len(skipped) != len(result["deferred"]) or set(proposed) & set(skipped) or (proposed.keys() | skipped.keys()) - catalog.keys()
                            or any(k not in issues for k in proposed.values())
                            or any(not reason.strip() for reason in skipped.values())):
                        raise ToolFailure("invalid_coverage", "请用目录原名映射到已提交 ID 或说明暂缓原因，不能重复。")
                    missing = catalog.keys() - proposed.keys() - skipped.keys()
                    if missing:
                        raise ToolFailure("incomplete_coverage", "尚未说明去向：" + "、".join(sorted(missing)))
                    for name, issue_id in proposed.items():
                        for cite in issue_citations(issues[issue_id]):
                            sid = evidence[cite.ref].locator.get("slice_id")
                            if name in exclusions.get(sid, ()) and not result["reconsider"].get(sid, "").strip():
                                raise ToolFailure("excluded_slice", f"{name} 已排除 {sid}，请移除或说明重新采用的理由。")
                    assessment = result.get("assessment")
                    try:
                        Assessment.model_validate_json(json.dumps(assessment)).check(right_catalog(issues.values()))
                    except ValueError as error:
                        raise ToolFailure("invalid_paths", str(error)) from error
                    stale.difference_update(resolved)
                    for key in resolved:
                        refreshed.pop(key, None)
                    coverage.update(proposed)
                    deferred.update(skipped)
                    reconsider.update(result["reconsider"])
                    return finish(tuple(result["gaps"]), assessment)
            except ToolFailure as error:
                failure = {"tool": action.name, "error": error.code, "message": str(error)}
                if enabled("repair"):
                    from hashlib import sha256
                    failure["arguments_digest"] = sha256(json.dumps(action.arguments, sort_keys=True).encode()).hexdigest()
                    if observations[-2:] == [failure, failure]:
                        return finish((f"{action.name} 连续三次以相同参数失败，保留已核验争点。",))
                observations.append(failure)
                continue
            observations.append({"tool": action.name, "result": result})
            if action.name == "ask_user":
                pending = PendingQuestion.model_validate_json(json.dumps(result))
                return AnalysisResult(analysis_ref="analysis:pending", question=pending.text,
                                      pending_question=pending), persist()
            if action.name == "request_retrieval":
                request = RetrievalRequest.model_validate(result)
                return AnalysisResult(analysis_ref="analysis:pending", follow_up=request), persist()
        return finish(("分析智能体已达到工具调用上限。",))


def evidence_page(ref, row, offset=0, limit=2600):
    return {"ref": ref, **row.model_dump(mode="json", exclude={"text"}), "text": row.text[offset:offset + limit],
            "next_offset": offset + limit if offset + limit < len(row.text) else None}


def search_summary(result: SearchResult, context=None):
    summary = {"status": result.status, "source_count": len(result.source_refs),
               "library_version": result.library_version, "gaps": result.gaps[:12]}
    if context and result.review_refs:
        try:
            audit = context.load(result.review_refs[-1], "retrieval-review")
            quality = audit["steps"][-1]["quality"]
            summary["last_review"] = {"reviewed_count": quality["reviewed_count"],
                                      "unchecked_issues": quality["unchecked_issues"],
                                      "sufficiency": {k: {"status": v["status"], "reason": v["reason"]}
                                                      for k, v in quality.get("sufficiency", {}).items()}}
        except (KeyError, IndexError, TypeError, ValueError, OSError, ToolFailure):
            summary["last_review"] = {"status": "复核记录不可核验，请按原文确认。"}
    return summary


def issue_citations(issue: IssueAnalysis):
    findings = [issue.employer_position, issue.contractor_position, *issue.facts, *issue.rights,
                *issue.counter_arguments, *issue.decision_notes]
    if issue.most_likely:
        findings.append(issue.most_likely)
    for right in issue.rights:
        findings.extend(right.conditions)
        for item in right.items:
            yield from item.citations
    for party in issue.parties:
        findings.extend((party.obligation, party.conduct_and_causation))
    for exception in issue.exceptions:
        findings.extend((exception.contract_barrier, exception.legal_basis, *exception.conditions))
        yield from exception.comparable_cases
        for item in exception.items:
            yield from item.citations
    for finding in findings:
        yield from finding.citations


def validate_issue(issue: IssueAnalysis, evidence: dict[str, Evidence]):
    for citation in issue_citations(issue):
        row = evidence.get(citation.ref)
        matched = row is not None and (citation.quote in row.text or (
            row.kind == "clause" and unwrap_clause(citation.quote).strip() in unwrap_clause(row.text)))
        if not citation.quote.strip() or not matched:
            raise ToolFailure("invalid_citation", f"引用或逐字摘录无法核验：{citation.ref}。")

    def require_source(finding: Finding, kinds, description):
        if not any(evidence[citation.ref].kind in kinds for citation in finding.citations):
            raise ToolFailure("missing_basis", description)

    def slice_key(citation):
        loc = evidence[citation.ref].locator
        return (loc.get("case_id"), loc.get("slice_id"))

    def require_case_law(finding):
        slices = {slice_key(c) for c in finding.citations
                  if (row := evidence[c.ref]).kind == "case" and row.locator.get("field") == "related_laws"
                  and all(slice_key(c)) and re.search(r"《[^》]+》\s*第[零〇一二三四五六七八九十百千两\d]+条", c.quote)}
        if not slices:
            raise ToolFailure("missing_case_law", "法条线索须回引相应人工切块的相关法条字段。")
        return slices

    if {party.party for party in issue.parties} != {"发包人", "承包人"}:
        raise ToolFailure("missing_party", "每个争点需同时分析发包人和承包人。")
    fact_sources = {"statement", "answer", "matter"}
    if issue.most_likely:
        require_source(issue.most_likely, fact_sources | {"document"},
                       "最可能的事实必须引用本案陈述或直接材料。")
    for fact in issue.facts:
        if fact.status != "待核":
            require_source(fact, fact_sources | {"clause", "document"}, "事实判断须回链到本事项材料。")
        if fact.status == "有材料支持":
            require_source(fact, {"clause", "document"}, "有材料支持的事实需要合同或附件引文。")
        if any(word in fact.text for word in ("模拟答复", "补充答复", "用户答复", "用户补充")):
            require_source(fact, {"answer"}, "归于补充答复的事实必须回引该答复原文。")
    for party in issue.parties:
        if party.responsibility != "待核":
            comparable = any(evidence[c.ref].kind == "case" and evidence[c.ref].locator.get("slice_id")
                             and evidence[c.ref].locator.get("field") in {"event", "responsibility", "summary"}
                             for c in party.obligation.citations)
            if not comparable:
                require_source(party.obligation, {"clause"}, "初步归责须引用相关类案切块或合同义务。")
            require_source(party.conduct_and_causation, fact_sources | {"document"},
                           "初步归责须引用本案事由、答复或直接材料说明行为及因果。")
    for right in issue.rights:
        if right.status in {"合同直接主张", "受合同限制"}:
            require_source(right, {"clause"}, "合同权利或限制需要本事项合同条款。")
        if right.status == "法定主张":
            require_case_law(right)
        for condition in right.conditions:
            comparison = condition.date_relation
            if comparison is not None and comparison.assumed and condition.status != "待核":
                raise ToolFailure("unverified_deadline", "以假设日期计算的条件应保留待核状态。")
            days = (comparison.event_date - comparison.deadline).days if comparison else None
            if days is None:
                dates = re.search(r"(\d{1,2})月(\d{1,2})日[^。；]{0,15}(早于|晚于)[^。；]{0,10}(\d{1,2})月(\d{1,2})日",
                                  condition.text)
                if dates:
                    left = tuple(map(int, dates.group(1, 2)))
                    right_date = tuple(map(int, dates.group(4, 5)))
                    if (dates[3] == "早于" and left > right_date) or (dates[3] == "晚于" and left < right_date):
                        raise ToolFailure("date_mismatch", "条件的月日顺序与文字方向不一致，请提供结构化日期。")
            elif (days > 0 and "早于" in condition.text) or (days < 0 and "晚于" in condition.text):
                raise ToolFailure("date_mismatch", "条件的日期方向与日期比较结果不一致。")
            if condition.status != "待核":
                require_source(condition, {"document", "clause"}, "已判断的请求条件需要合同或附件支持。")
    for exception in issue.exceptions:
        require_source(exception.contract_barrier, {"clause"}, "例外分析需要定位限制请求权的合同条款。")
        law_slices = require_case_law(exception.legal_basis)
        if not any(slice_key(c) in law_slices and evidence[c.ref].locator.get("field") in {"event", "summary"}
                   for c in exception.comparable_cases):
            raise ToolFailure("missing_comparison", "例外须有同一切块的可比事件或总结，否则省略。")
        if not any(evidence[c.ref].kind in fact_sources | {"document"}
                   for condition in exception.conditions for c in condition.citations):
            raise ToolFailure("missing_trigger", "例外须引用本案已出现的触发事实，否则省略。")
        if any(evidence[citation.ref].kind != "case" for citation in exception.comparable_cases):
            raise ToolFailure("invalid_case", "类案依据必须引用案例材料。")
        for condition in exception.conditions:
            if condition.status != "待核":
                require_source(condition, {"document", "clause"}, "已判定的例外要件需要合同或附件支持。")
