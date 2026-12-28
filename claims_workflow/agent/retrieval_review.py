"""Three task-level tools per source. All material stays scoped to the active search."""
import json
from typing import Literal

from pydantic import Field, ValidationError

from claims_workflow.contracts import Contract, RetrievalUnavailable
from claims_workflow.tools.frontend_tools import ToolFailure
from claims_workflow.tools.retrieval_quality import audit, clause_rows
from .analysis_agent import AnalysisPolicyError
from .adaptive_retrieval import SearchAgain, actions_for
from .case_retriever import (CaseLibrary, build_case_tools, complete_case_search,
                             comparison_details, claim_outcomes)


class ReviewEffect(Contract):
    added: tuple[tuple[str, str], ...]
    removed: tuple[tuple[str, str], ...]
    errors: tuple[str, ...]


class DirectoryPage(Contract):
    issue: str
    items: list[dict]
    next_offset: int | None


class ReadPage(Contract):
    ref: str
    text: str = Field(min_length=1, max_length=1800)
    next_offset: int | None


class Search(SearchAgain):
    issue: str = Field(min_length=1)
    missing_condition: str = Field(min_length=1, max_length=240)


class Inspect(Contract):
    issue: str
    refs: tuple[str, ...] = Field(default=(), max_length=4)
    offset: int = Field(default=0, ge=0)
    field: Literal["event", "summary", "warning", "related_laws", "case_summary", "insights", "overview"] = "event"


class Decision(Contract):
    issue: str
    ref: str
    role: Literal["direct", "supporting", "adverse", "exclude", "include"]
    quote: str = Field(min_length=2, max_length=240)
    reason: str = Field(min_length=4, max_length=240)
    difference: str = Field(default="", max_length=180)


class Sufficiency(Contract):
    issue: str
    status: Literal["sufficient", "partial", "missing"]
    reason: str = Field(min_length=4, max_length=240)
    refs: tuple[str, ...] = Field(default=(), max_length=12)


class Select(Contract):
    assessments: tuple[Sufficiency, ...] = ()
    decisions: tuple[Decision, ...] = Field(default=(), max_length=6)
    finish: bool = False
    reason: str = Field(min_length=1, max_length=300)
    gaps: tuple[str, ...] = Field(default=(), max_length=12)


def case_rows(report, library, pool):
    if not library:
        return
    selected = {(issue, card["case_id"], hit["slice_id"]): hit
                for card in report["cases"] for issue, hits in card["issues"].items() for hit in hits}
    candidates = {(issue, card["case_id"], hit["slice_id"]): hit
                  for card in pool["cases"] for issue, hits in card["issues"].items() for hit in hits}
    signals = {}
    for batch in pool.get("retrieval_trace", []):
        for issue, info in batch["issues"].items():
            for sid, stage in info["slices"].items():
                signals[issue, sid] = stage
    for cid in report["candidate_order"]:
        card = library.cases[cid]
        for sid, raw in card["slices"].items():
            for issue in report["issue_queries"]:
                key = (issue, cid, sid)
                order = report.get("issue_rankings", {}).get(issue, [])
                pos = order.index(cid) + 1 if cid in order else None
                hit = candidates.get(key, selected.get(key, {}))
                checked = "智能体核读" in hit.get("retrieval_basis", ())
                stage = signals.get((issue, sid), {})
                yield dict(issue=issue, ref=cid+"/"+sid, case_rank=pos, title=raw["keywords"],
                           bm25_rank=stage.get("bm25_rank"), signals=stage,
                           stage=("excluded" if [cid, issue, sid] in report.get("excluded_slices", []) else
                                  "delivered" if key in selected else "selection_limit" if hit else
                                  stage.get("stage", "directory_only")),
                           responsibility=raw["responsibility"], score=None if checked and not hit.get("score") else hit.get("score"),
                           terms=hit.get("matched_terms", []), adverse=bool(hit.get("adverse_clues")),
                           review="exclude" if [cid, issue, sid] in report.get("excluded_slices", [])
                           else "include" if checked else None,
                           delivered="recommended" if key in selected else None)


def case_update(reader, context, report, decisions, rows):
    additions, excluded = [], []
    for d in decisions:
        cid, sid = d.ref.split("/", 1)
        if d.role == "exclude":
            excluded.append((cid, d.issue, sid))
            continue
        raw = reader.invoke("read_slice", {"case_id": cid, "slice_id": sid}, context)
        card = reader.invoke("graph_expand", {"case_id": cid}, context)
        card.pop("slice_ids")
        outcomes = claim_outcomes(raw, d.issue)
        match = {k: raw[k] for k in ("slice_id", "keywords", "responsibility", "contents")}
        basis = d.reason + "。差异：" + d.difference
        previous = rows[d.issue, d.ref]
        match.update(case_rank=previous["case_rank"], score=previous["score"] or 0.0, matched_terms=previous["terms"], basis=basis, retrieval_basis=["智能体核读"],
                     claim_outcomes=outcomes, adverse_clues=[item for item in outcomes
                         if item["issue_match"] and item["direction"] == "对承包方不利"],
                     comparison=comparison_details(d.issue, raw, {"matched_terms": [], "focus_phrase": basis}))
        card["issues"] = {d.issue: [match]}
        additions.append(card)
    return complete_case_search(context, [report, {**report, "candidate_ref": None, "cases": additions}],
                                excluded=excluded)


class Review:
    def __init__(self, agent, task, initial, context):
        self.agent, self.task, self.current, self.context = agent, task, initial, context
        self.cases = agent.kind == "case-search"
        self.target = task.case_follow_up_issue if self.cases else task.clause_follow_up_issue
        self.library = None
        if self.cases:
            self.library = CaseLibrary.load(agent.data_dir, initial.library_version)
            self.reader = build_case_tools(self.library, agent.data_dir / "models" / "bge-m3-int8")
        self.read = {}
        self.reviewed = set()
        self.expected = {}
        self.assessments = {}
        self.seen = set()
        self.searches = 2
        self.focus = self.target
        self.supplementary = {self.target} if task.follow_up else set()
        self.refresh(initial)
        self.initial_delivery = {k: row["delivered"] for k, row in self.rows.items() if row["delivered"]}
        if self.cases:
            self.seen.update((i, "".join(q.split()).casefold()) for i, q in self.report["issue_queries"].items())
        if task.follow_up:
            self.seen.add((self.target, "".join(task.follow_up.split()).casefold()))

    def refresh(self, result):
        report = self.context.load(result.detail_refs[0], self.agent.kind)
        if self.cases:
            if not result.case_delivery_consolidated or result.library_version != self.current.library_version:
                raise ValueError("案例库版本变化或未合并")
            issues = list(report["issue_queries"])
            pool = self.context.load(report["candidate_ref"], "case-candidates") if report.get("candidate_ref") else report
            if pool["library_version"] != result.library_version:
                raise ValueError("案例候选版本变化")
            rows = list(case_rows(report, self.library, pool))
        else:
            if not result.clause_delivery_consolidated or report["snapshot_ref"] != self.task.intake.contract_snapshot_ref:
                raise ValueError("合同快照变化或未合并")
            pool = self.context.load(report["candidate_ref"], "clause-candidates")
            issues = [i["issue"] for i in report["issues"]]
            rows = list(clause_rows(report, pool))
            for i in report["issues"]:
                self.seen.update((i["issue"], "".join(q.split()).casefold()) for q in i["queries"])
        self.pool_ref = report.get("candidate_ref")
        self.report, self.current, self.issues = report, result, issues
        self.rows = {(row["issue"], row["ref"]): row for row in rows}
        self.coverage = audit(rows, issues)

    def page(self, issue, offset=0, limit=10):
        rows = [r for (i, _), r in self.rows.items() if i == issue and r["review"] != "exclude"]
        if self.cases:
            rows.sort(key=lambda r: (not r["delivered"], r["bm25_rank"] or 10**9,
                                     r["case_rank"] or 999, -(r["score"] or 0)))
        else:
            # Surface follow-up hits before high-ranked but unrelated prior hits.
            query = self.latest_query(issue) if issue in self.supplementary else ""
            def rank(row):
                # Surface cross-channel agreement before the rule filter, even if reranking demoted it.
                ranks = row["ranks"]
                best = min((r.get("fused", 999) for r in ranks.values()), default=999)
                return (ranks.get(query, {}).get("final", 999), best, row["pool_rank"])
            rows.sort(key=rank)
            if not query:
                # One representative per loss stage on the first page. Do not change delivery scores.
                heads = {}
                for row in rows:
                    heads.setdefault(row["stage"], row)
                first = sorted(heads.values(), key=lambda r: not r["delivered"])
                rows = first + [r for r in rows if r is not heads[r["stage"]]]
        keys = ("ref", "title", "part", "number", "case_rank", "pool_rank", "score", "delivered", "review",
                "bm25_rank", "stage")
        return DirectoryPage(issue=issue, items=[{k: r[k] for k in keys if k in r}
                                                for r in rows[offset:offset+limit]],
                             next_offset=offset+limit if offset+limit < len(rows) else None).model_dump()

    def latest_query(self, issue):
        return next((i["queries"][-1] for i in self.report["issues"] if i["issue"] == issue and i["queries"]), "")

    def inspect(self, action):
        if action.issue not in self.issues:
            raise ValueError("争点不在目录")
        self.focus = action.issue
        if not action.refs:
            return self.page(action.issue, action.offset)
        output = []
        for ref in dict.fromkeys(action.refs):
            key = action.issue, ref
            row = self.rows.get(key)
            if not row or row["review"] == "exclude":
                output.append({"ref": ref, "error": "不在有效候选池"})
                continue
            if self.cases:
                cid, sid = ref.split("/", 1)
                raw = self.reader.invoke("read_slice", {"case_id": cid, "slice_id": sid}, self.context)
                if action.field in ("case_summary", "insights", "overview"):
                    field = "summary" if action.field == "case_summary" else action.field
                    text = self.library.cases[cid].get(field) or ""
                else:
                    text = raw["contents"][action.field]["text"]
            else:
                text = row["text"]
            end = action.offset + 1800
            part = text[action.offset:end]
            if not part.strip():
                output.append({"ref": ref, "error": "空字段或页末"})
                continue
            if not self.cases or action.field == "event":
                self.read.setdefault(key, []).append(part)
            page = ReadPage(ref=ref, text=part, next_offset=end if end < len(text) else None)
            output.append({**row, **page.model_dump()})
        return output

    def search(self, action):
        query = "".join(action.query.split()).casefold()
        key = action.issue, query
        if (not query or action.issue not in self.issues or key in self.seen
                or not action.missing_condition.strip() or not self.searches):
            raise ValueError("空白、重复、超额或无目标的补查")
        self.seen.add(key)
        self.searches -= 1
        fields = (dict(case_follow_up_issue=action.issue, prior_case_detail_refs=self.current.detail_refs,
                       case_library_version=self.current.library_version) if self.cases else
                  dict(clause_follow_up_issue=action.issue, prior_clause_detail_refs=self.current.detail_refs,
                       prior_clause_refs=self.current.source_refs))
        result = self.agent.retrieve(self.task.model_copy(update={**fields, "follow_up": action.query}))
        if result.status == "unavailable" or not result.detail_refs:
            raise ValueError("补查不可用，保留上次结果")
        previous = self.current
        self.refresh(result)
        if self.mismatches():
            self.refresh(previous)
            raise ValueError("补查改变了已核读决定，已保留原结果。请先明确调整决定。")
        self.assessments.pop(action.issue, None)
        self.focus = action.issue
        self.supplementary.add(action.issue)

    def mismatches(self):
        return [key for key, role in self.expected.items()
                if self.rows.get(key, {}).get("delivered") != role]

    def assess(self, assessment):
        issue = assessment.issue
        if issue not in self.issues or len(assessment.reason.strip()) < 4:
            raise ValueError("争点不存在或缺少具体判断理由")
        refs = set(assessment.refs)
        checked = {ref: row for (i, ref), row in self.rows.items()
                   if i == issue and (i, ref) in self.reviewed and row["delivered"]}
        if refs - checked.keys():
            raise ValueError("只能引用本争点已核读、已确认且仍交付的材料")
        if assessment.status == "sufficient":
            required = "recommended" if self.cases else "direct"
            if not any(checked[r]["delivered"] == required for r in refs):
                raise ValueError("充分判断须有已核读的可比切块或直接条款")
        if assessment.status == "missing" and checked:
            raise ValueError("已有确认交付，请说明部分支持的边界或先排除该项")
        self.assessments[issue] = assessment.model_dump(mode="json", exclude={"issue"})

    def sufficiency(self):
        result = {}
        for issue in self.issues:
            if issue in self.assessments:
                result[issue] = self.assessments[issue]
                continue
            checked = [ref for i, ref in self.reviewed if i == issue and self.rows.get((i, ref), {}).get("delivered")]
            if checked:
                status, reason = "unassessed", "已有核读材料，尚未判断是否足够"
            elif self.coverage["coverage"][issue]["selected"]:
                status, reason = "unchecked", "只有自动交付候选，尚未确认可用性"
            else:
                status, reason = "missing", "本次无已交付依据，不代表库中不存在"
            result[issue] = {"status": status, "reason": reason, "refs": sorted(checked)}
        return result

    def select(self, action):
        valid, errors = {}, []
        for d in action.decisions:
            key = d.issue, d.ref
            row = self.rows.get(key)
            if (not row or row["review"] == "exclude" or key in valid or not d.quote.strip() or
                    not d.reason.strip() or not any(d.quote in t for t in self.read.get(key, []))):
                errors.append(f"{d.ref} 未读、重复、已排除或引文不符")
            elif self.cases and (d.role not in ("include", "exclude") or not d.difference.strip()):
                errors.append(f"{d.ref} 请填写案例差异并选择 include 或 exclude")
            elif not self.cases and d.role == "include":
                errors.append(f"{d.ref} 合同须指定依据等级")
            else:
                valid[key] = d
        if valid:
            pinned = {key for key, row in self.rows.items() if row["review"] not in (None, "exclude")}
            pinned.difference_update(valid)
            pinned.update(key for key, d in valid.items() if d.role != "exclude")
            if self.cases:
                from .case_retriever import CASE_LIMIT
                if len({ref.split("/")[0] for _, ref in pinned}) > CASE_LIMIT:
                    return ["超过全案案例上限，请在同批明确排除要替换的切块。"]
            else:
                from .clause_retriever import ISSUE_DELIVERY_LIMIT, MATTER_DELIVERY_LIMIT
                if (len({ref for _, ref in pinned}) > MATTER_DELIVERY_LIMIT or
                        any(sum(i == issue for i, _ in pinned) > ISSUE_DELIVERY_LIMIT for issue in self.issues)):
                    return ["超过条款配额，请在同批明确排除要替换的条款。"]
            if self.cases:
                result = case_update(self.reader, self.context, self.report, valid.values(), self.rows)
            else:
                task = self.task.model_copy(update={"prior_clause_detail_refs": self.current.detail_refs})
                result = self.agent.retrieve(task, review=list(valid.values()))
            if not result.detail_refs or result.status == "unavailable":
                raise ValueError("未能合并决策，保留原交付")
            previous = self.current
            self.refresh(result)
            expected = {key: {"include": "recommended", "adverse": "supporting",
                              "exclude": None}.get(d.role, d.role) for key, d in valid.items()}
            lost = [key for key, role in {**self.expected, **expected}.items()
                    if self.rows.get(key, {}).get("delivered") != role]
            if lost:
                self.refresh(previous)
                return [f"选择冲突，已回滚本批，请调整 {lost}"]
            self.expected.update(expected)
            self.reviewed.update(valid)
            for issue, _ in valid:
                self.assessments.pop(issue, None)
        seen = set()
        for assessment in action.assessments:
            try:
                if assessment.issue in seen:
                    raise ValueError("同一批次不应重复判断")
                seen.add(assessment.issue)
                self.assess(assessment)
            except ValueError as exc:
                errors.append(f"{assessment.issue}：{exc}")
                self.assessments.pop(assessment.issue, None)
        if action.finish and any(r["review"] != "exclude" for r in self.rows.values()) and not self.reviewed:
            errors.append("请核读关键候选，并至少提交一项有原文依据的复核决定。")
        return errors

    def run(self):
        source = "cases" if self.cases else "clauses"
        search, inspect, select = (op + "_" + source for op in ("search", "inspect", "select"))
        schemas = {search: (Search, "针对缺失条件用自然语言补查。"),
                   inspect: (Inspect, "refs 留空翻目录，否则按同一争点批读至多四项。offset 为目录序号或正文字符位置。"),
                   select: (Select, "批量核读后处置，未改项沿用当前结果。finish=true 完成交接。")}
        trace, steps, history = [], [], []
        feedback = None
        gap = "复核预算用完，保留当前有效材料。"
        gaps = ()
        empty_finishes = 0
        budget = 12 if self.cases else 10
        for turn in range(budget):
            visible = {k: v for k, v in schemas.items() if (turn < budget-1 or k == select)
                       and (k != search or self.searches)}
            active = [self.focus] if self.focus in self.issues else self.issues
            view = {"statement": self.task.claim.statement, "replies": [r.answer.text for r in self.task.replies],
                    "target": self.target, "goal": self.task.follow_up, "coverage": self.coverage["coverage"],
                    "sufficiency": {k: v["status"] for k, v in self.sufficiency().items()},
                    "pages": [self.page(i, limit=10 if len(active)==1 else 3) for i in active
                              if not (isinstance(feedback, dict) and feedback.get("issue") == i and "items" in feedback)],
                    "history": history, "feedback": feedback, "remaining_turns": budget-turn,
                    "remaining_searches": self.searches, "gaps": self.current.gaps[:5]}
            if self.cases:
                view["cases"] = {cid: self.library.cases[cid]["overview"][:240] for cid in self.report["candidate_order"]}
            try:
                call = self.agent.policy(tools=actions_for(visible), inputs=view)
            except AnalysisPolicyError as exc:
                gap = str(exc)
                break
            before = {k for k,v in self.rows.items() if v["delivered"]}
            entry = {"action": call.name, "input_ref": self.current.detail_refs[0]}
            trace.append(entry)
            try:
                if call.name not in visible:
                    raise ValueError("动作不可用")
                action = visible[call.name][0].model_validate_json(json.dumps(call.arguments))
                entry["arguments"] = action.model_dump(mode="json")
                if call.name == inspect:
                    if len(trace) >= 3 and all(
                            all(prev.get(k) == entry[k] for k in ("action", "input_ref", "arguments"))
                            for prev in trace[-3:-1]):
                        if len(trace) >= 4 and trace[-2].get("repeat"):
                            gap = "重复核读相同页面且无新进展，保留已确认的材料。"
                            break
                        entry["repeat"] = True
                        raise ValueError("已连续读取同页，请翻页、调整目标或提交决定。")
                    feedback = self.inspect(action)
                    history.append(entry["arguments"])
                    continue
                if call.name == search:
                    self.search(action)
                    history.append(entry["arguments"])
                    errors = []
                else:
                    errors = self.select(action)
                    gaps = tuple(dict.fromkeys((*gaps, *action.gaps)))
                    if action.finish and not action.decisions and errors:
                        empty_finishes += 1
                after = {k for k,v in self.rows.items() if v["delivered"]}
                feedback = ReviewEffect(added=tuple(sorted(after-before)), removed=tuple(sorted(before-after)),
                                        errors=tuple(errors)).model_dump(mode="json")
                entry["effect"] = feedback
                steps.append({"result_ref": self.current.detail_refs[0], **feedback})
                if call.name == select:
                    history.append({"changes": [(d.issue,d.ref,d.role) for d in action.decisions], **feedback})
                    if empty_finishes >= 2:
                        gap = "重复空提交，停止复核并标记缺口。"
                        break
                    if action.finish and not errors:
                        gap = None
                        break
            except (ValidationError, ValueError, KeyError, OSError, ToolFailure, RetrievalUnavailable) as exc:
                feedback = {"error": str(exc)[:300]}
                entry["effect"] = feedback
        if self.target:
            verified = any(key[0] == self.target and row["delivered"] and key in self.reviewed
                           for key, row in self.rows.items())
            if not verified:
                gaps = (*gaps, f"补查「{self.target}」未核读对应交付，请勿视为缺口已解决。")
        for row in self.coverage["candidates"]:
            row["verified"] = (row["issue"], row["ref"]) in self.reviewed
        self.coverage["reviewed_count"] = len(self.reviewed)
        self.coverage["decision_mismatches"] = self.mismatches()
        self.coverage["verified_selected"] = sum(role is not None and
            self.rows.get(key, {}).get("delivered") == role for key, role in self.expected.items())
        self.coverage["verified_excluded"] = sum(role is None for role in self.expected.values())
        checked = {k[0] for k in self.reviewed if self.rows.get(k, {}).get("delivered")}
        self.coverage["unchecked_issues"] = [i for i in self.issues
            if self.coverage["coverage"][i]["selected"] and i not in checked]
        if self.rows and not self.reviewed:
            gaps = (*gaps, "本轮未完成任何有原文依据的复核，保留初检候选。")
        self.coverage["displaced"] = [
            {"issue": i, "ref": ref, "original_role": role,
             "title": self.rows.get((i, ref), {}).get("title"),
             "stage": self.rows.get((i, ref), {}).get("stage", "out_of_pool")}
            for (i, ref), role in self.initial_delivery.items()
            if not self.rows.get((i, ref), {}).get("delivered")]
        self.coverage["pool_ref"] = self.pool_ref
        self.coverage["sufficiency"] = self.sufficiency()
        for issue, item in self.coverage["sufficiency"].items():
            if item["status"] != "sufficient":
                gaps = (*gaps, f"争点「{issue}」材料未充分确认：{item['reason']}")
        steps.append({"quality": self.coverage})
        return self.agent.finish(self.context, [self.current], steps, trace, gap, review_gaps=gaps)
