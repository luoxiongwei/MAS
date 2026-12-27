import json
from claims_workflow.tools.context_views import enabled, report_view
import re
from shutil import copyfile
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID

from pydantic import Field, ValidationError
from claims_workflow.analysis_contracts import Assessment, right_catalog
from claims_workflow.report_contracts import ClaimSection, ParagraphChoice
from claims_workflow.tools.report_markdown import numbered_parts

from claims_workflow.agent.analysis_agent import AnalysisPolicyError, issue_citations, validate_issue
from claims_workflow.agent.frontend_react import ToolCall
from claims_workflow.analysis_contracts import PHASES, IssueAnalysis
from claims_workflow.contracts import Contract, DraftResult, DraftTask, ReportRecheck
from claims_workflow.tools.analysis_evidence import clause_citation, collect_evidence
from claims_workflow.tools.frontend_tools import ToolContext, ToolFailure
from claims_workflow.report_contracts import ActionPlan, CaseAttachment, ClaimReport, ReportAction, ReportRequest, ReportSource
from claims_workflow.tools.case_library import CaseLibrary
from claims_workflow.tools.delivery import build_delivery
from claims_workflow.tools.report_markdown import render_markdown


# Fallback actions use only the material already identified as missing.
ACTION_TEMPLATES = (
    (r"许可|规划审批|证照", "防止再发", "项目负责人", "优先", "准备进场、复工或变更施工范围前",
     "核对证件全称、签发日期、许可范围与实际作业面。向审批资料保管人索取可核验的副本，按工段记录仍缺的手续及书面答复。",
     "许可原件或可核验副本、工段和许可范围对照表、书面确认"),
    (r"解除通知|解除送达|催告.{0,8}解除", "程序", "法务", "优先", "准备发出催告或解除通知前",
     "逐次核对停工、复工及合同适用的补救条件。确认发函权限、收件人和约定送达方式，已发函件按原日期归档并核实实际收到时间。",
     "停复工时间表、催告或解除原件及送达回执"),
    (r"签审|付款流水|付款账目|结算签收", "证据", "商务负责人", "优先", "起草付款请求或提交结算复核前",
     "把签审过的进度款、尚在审核的结算和维修异议分别建项。逐期核对审批、付款节点、实付流水与异议范围。",
     "签审申请、送审回执、付款明细及异议原件"),
    (r"缺陷|质量异议|验收检测|修复|维修通知", "减损", "质量负责人", "优先", "现场将改变或安排修复前",
     "以工段和部位固定现状，记录收到的通知与施工指令，联系对方约定查验和修复范围。对需要紧急保护的部位先记录处置及依据。",
     "缺陷部位记录、通知与响应回执、修复和复验资料"),
    (r"通知|回执|送达|收文|催告|顺延|异议", "程序", "合同管理员", "优先", "复核该事件的通知或答复期限前",
     "按单次事件查找原件及附件，登记触发事实、收件对象、实际收文和后续签认。缺少起算或送达证据时单独标记。",
     "通知原件、附件、签收凭证及逐事件时点表"),
    (r"机械|台班|撤场|退场|调迁|资源|减损|设备|人员", "减损", "项目负责人", "优先", "核实停复工与现场条件后",
     "登记受影响的人员设备与实际调配情况，记录撤场、转用、继续留场的时间和原因，并与对应事件核对。",
     "资源台账、调遣审批、租赁往来和现场记录"),
    (r"质量|验收|修复|维修|鉴定", "证据", "质量负责人", "优先", "相关现场状态改变前",
     "定位具体工序和部位，收集验收及检测原始记录。存在修复计划时，先记录现状并核对维修通知、施工过程和费用凭证。",
     "部位清单、现场记录、验收或检测材料、维修记录"),
    (r"价款|付款|账目|保函|票据|结算|工程量", "证据", "商务负责人", "常规", "核对对应计量期或结算批次时",
     "逐项对照报审、签认、到期及实付记录，分列争议项目、无争议项目和扣留依据。",
     "报审和签认原件、对账表以及收付款或担保记录"),
)

class FinishReport(Contract):
    right_notes: dict[str, str] = Field(default_factory=dict, description="按权利 ID 补充主张顺序、障碍与补救，不能改变原结论")
    paragraphs: tuple[ParagraphChoice, ...] = ()
    sections: tuple[ClaimSection, ...] = ()
    reason: str = Field(min_length=1, max_length=300)


def checked_finish(arguments, report, delivery):
    """Validate independent edits without discarding other reviewed sections."""
    raw = dict(arguments)
    warnings = []
    def rows(field, schema):
        values = raw.pop(field, [])
        if not isinstance(values, (list, tuple)):
            warnings.append(f"{field} 格式错误，已保留原稿对应内容。")
            return
        for index, value in enumerate(values, 1):
            try:
                yield schema.model_validate_json(json.dumps(value)), index
            except ValidationError:
                warnings.append(f"{field} 第 {index} 项格式错误，已跳过。")

    available = {(right.right_id, c.ref): numbered_parts(c.quote)
                 for right in delivery.litigation_rights for c in right.basis
                 if report.sources[c.ref].kind == "clause"}
    paragraphs = {}
    for choice, index in rows("paragraphs", ParagraphChoice):
        key = choice.right_id, choice.ref
        if not set(choice.numbers) <= available.get(key, {}).keys() or key in paragraphs:
            warnings.append(f"第 {index} 个引文分项定位无效或重复，已跳过本次定位。")
            continue
        paragraphs[key] = choice

    paths = {k: p.title for p in report.assessment.paths for k in p.rights} if report.assessment else {}
    remaining = {item.item_id: item for item in delivery.amounts}
    submitted = bool(raw.get("sections"))
    sections = []
    for section, index in rows("sections", ClaimSection):
        ids = set(section.ids)
        branches = {paths[k] for i in ids & remaining.keys() for k in remaining[i].right_ids if k in paths}
        if (len(ids) != len(section.ids) or not ids <= remaining.keys() or len(branches) > 1
                or not section.title.strip() or not section.reason.strip()):
            warnings.append(f"第 {index} 个索赔分组标识、内容或请求路径冲突，已跳过该组。")
            continue
        sections.append(section)
        for key in ids:
            remaining.pop(key)
    if submitted and remaining:
        warnings.append(f"{len(remaining)} 项未能有效分组，保留原计项并列为条件项待核。")
        sections.extend(ClaimSection(title=item.name, reason=item.reason or item.name,
                                     ids=(item.item_id,), conditional=True) for item in remaining.values())
    finish = FinishReport.model_validate_json(json.dumps(raw))
    valid_ids = {r.right_id for r in delivery.litigation_rights}
    if any(k not in valid_ids or not v.strip() or len(v) > 400 or "://" in v
           for k, v in finish.right_notes.items()):
        warnings.append("权利说明有无效引用或内容，保留原始条件。")
        finish = finish.model_copy(update={"right_notes": {}})
    return finish.model_copy(update={"paragraphs": tuple(paragraphs.values()), "sections": tuple(sections)}), warnings


def repair_locations(policy, arguments, report, delivery, decision, warnings):
    """One narrow retry. Keep all accepted sections and locators frozen."""
    rows = arguments.get("paragraphs", [])
    if not isinstance(rows, list):
        return decision, warnings
    accepted = {(p.right_id, p.ref) for p in decision.paragraphs}
    quotes = {(r.right_id, c.ref): c.quote for r in delivery.litigation_rights for c in r.basis
              if report.sources[c.ref].kind == "clause"}
    missing = {}
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            continue
        key = (row.get("right_id"), row.get("ref"))
        if not all(isinstance(k, str) for k in key) or key in accepted or key not in quotes:
            continue
        if numbered_parts(quotes[key]):
            missing[key] = index
    if not missing:
        return decision, warnings
    repair = [{"right_id": rid, "ref": ref, "quote": quotes[rid, ref]}
              for rid, ref in missing]
    try:
        call = policy(tools={"finish_report": {
            "description": "只修正列出的引文定位。提交 paragraphs 和 reason，省略 sections。",
            "parameters": FinishReport.model_json_schema()}},
            inputs={"repair": repair, "errors": warnings})
        if call.name != "finish_report" or call.arguments.get("sections"):
            return decision, warnings
        patch, errors = checked_finish(call.arguments, report, delivery)
        keys = {(p.right_id, p.ref) for p in patch.paragraphs}
        if errors or not keys or not keys <= missing.keys():
            return decision, warnings
    except (AnalysisPolicyError, ValueError, TypeError):
        return decision, warnings
    prefixes = tuple(f"第 {missing[k]} 个引文分项" for k in keys)
    return (decision.model_copy(update={"paragraphs": decision.paragraphs + patch.paragraphs}),
            [w for w in warnings if not w.startswith(prefixes)])


class ReviseActions(ActionPlan):
    issue_id: str = Field(min_length=1, max_length=120)
    reason: str = Field(min_length=1, max_length=300)


class ClaimGroup(Contract):
    ids: tuple[str, ...] = Field(min_length=1)
    name: str = Field(min_length=1, max_length=120)
    reason: str = Field(min_length=1, max_length=600)
    formula: str | None = Field(default=None, min_length=1, max_length=250)


class EditClaims(Contract):
    groups: tuple[ClaimGroup, ...] = Field(min_length=1)


def edit_claims(delivery, edit):
    items = {item.item_id: item for item in delivery.amounts}
    ids = [key for group in edit.groups for key in group.ids]
    if sorted(ids) != sorted(items):
        raise ValueError("each claim must occur once")
    routes = {right.right_id: right.route for right in delivery.litigation_rights}
    revised = []
    for group in edit.groups:
        rows = [items[key] for key in group.ids]
        if not group.name.strip() or not group.reason.strip():
            raise ValueError("empty draft")
        if len({routes[key] for row in rows for key in row.right_ids}) > 1:
            raise ValueError("incompatible legal routes")
        if len({row.formula for row in rows}) > 1:
            raise ValueError("incompatible formulas")
        if group.formula:
            if re.search(r"\d|https?://", group.formula) or not group.formula.strip():
                raise ValueError("only symbolic formulas are allowed")
            if rows[0].formula and rows[0].formula != group.formula:
                raise ValueError("cannot replace an existing formula")
            if not rows[0].formula:
                rows[0] = rows[0].model_copy(update={"formula": group.formula})
        merged = {field: tuple(dict.fromkeys(value for row in rows for value in getattr(row, field)))
                  for field in ("basis", "right_ids", "conditions", "variables")}
        revised.append(rows[0].model_copy(update={**merged, "name": group.name, "reason": group.reason}))
    return delivery.model_copy(update={"amounts": tuple(revised)})


def draft_view(delivery):
    # Keep verbatim clause text for paragraph selection. Other repeated evidence is addressable.
    draft = delivery.model_dump(mode="json")
    for row in draft["amounts"]:
        row.pop("variables", None)
    for row in (*draft["amounts"], *draft["options"]):
        row["basis"] = [c["ref"] for c in row["basis"]]
    for row in draft["claim_register"]:
        row.pop("conditions")
        row.pop("items")
    return draft


def review_delivery(report, delivery, role):
    expected = {r.request_id for r in report.requests
                if (r.finding.requesting_party or "承包人") == role}
    delivered = {r.right_id for r in delivery.litigation_rights}
    registered = {r.request_id for r in delivery.claim_register}
    limited = {r.request_id for r in report.requests if r.readiness in {"存在合同限制", "条件未满足"}}
    current = {key for item in delivery.amounts for key in item.right_ids}
    return {"expected": len(expected), "retained": len(expected & delivered & registered),
            "missing": sorted(expected - (delivered & registered)), "misplaced": sorted(current & limited),
            "conditional": sorted(limited & expected)}


class InspectAnalysis(Contract):
    issue_id: str


REVIEW_TOOLS = {
    "inspect_analysis": (InspectAnalysis, "输入争点 ID，在下一轮展开该争点的完整分析与引文，限一次。"),
    "edit_claims": (EditClaims, "按已有项目 ID 编排索赔项目，润色标题和原因，合并同路径同口径的重复项目。"),
    "finish_report": (FinishReport, "交付目前有用的项目和条件建议。"),
    "revise_actions": (ReviseActions, "针对一个现有争点局部改写行动策略。"),
    "request_analysis_recheck": (ReportRecheck, "报告依据与事由存在实质矛盾时，请分析复核一个争点。"),
}


@dataclass(frozen=True)
class ReportGenerator:
    data_dir: Path
    action_policy: Callable[[dict], ActionPlan] | None = None
    review_policy: Callable[..., ToolCall] | None = None

    def __call__(self, task: DraftTask) -> DraftResult:
        claim = task.analysis_task.search.claim
        folder = self.data_dir / UUID(claim.matter_id).hex
        context = ToolContext(claim, self.data_dir, folder / "artifacts")
        excerpts = {}
        report = self.build_report(task, context, excerpts=excerpts)
        delivery = build_delivery(report, claim.claimant_role)
        report, delivery, recheck = self.review(task, report, delivery)
        if recheck:
            return DraftResult(draft_ref="pending:analysis", recheck=recheck, gaps=report.gaps)
        audit = review_delivery(report, delivery, claim.claimant_role)
        if audit["missing"] or audit["misplaced"]:
            delivery = delivery.model_copy(update={"validation_issues": (*delivery.validation_issues,
                "请求交接不完整或受限项目进入当前计项，请复核。")})
        if task.analysis.incomplete:
            delivery = delivery.model_copy(update={"validation_issues": (*delivery.validation_issues,
                                             "分析或退回复核未完成，仅供核查。")})
        if len(delivery.litigation_rights) > 1 and report.assessment is None:
            delivery = delivery.model_copy(update={"validation_issues": (*delivery.validation_issues,
                "缺少全案综合判断，须核对请求之间的相容性。")})
        if delivery.options:
            report = report.model_copy(update={"gaps": (*report.gaps, "部分项目按条件列为备选。")})
        attachment_gaps = []
        attachments = self.case_attachments(delivery, report.sources, report.case_library_version, attachment_gaps)
        if attachment_gaps:
            delivery = delivery.model_copy(update={"validation_issues": (*delivery.validation_issues, *attachment_gaps)})
        if claim.claimant_role == "未确认":
            delivery = delivery.model_copy(update={
                "validation_issues": (*delivery.validation_issues, "己方合同身份未确认，权利归属不可发布。")})
        report = report.model_copy(update={"delivery": delivery, "case_attachments": attachments})
        payload = report.model_dump(mode="json")
        markdown = render_markdown(report, claim.claimant_role, excerpts=excerpts).encode("utf-8")
        report_id = sha256(report.model_dump_json().encode() + b"\n" + markdown).hexdigest()
        bundle = context.scope / "reports" / f"md-{report_id}"
        bundle.mkdir(parents=True, exist_ok=True)
        for attachment in report.case_attachments:
            for file in attachment.files:
                target = bundle / file
                target.parent.mkdir(parents=True, exist_ok=True)
                suffix = target.suffix
                origin = self.case_file(report.case_library_version, attachment.case_id, suffix)
                with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                    temp = Path(stream.name)
                try:
                    copyfile(origin, temp)
                    temp.replace(target)
                finally:
                    temp.unlink(missing_ok=True)
        document = bundle / "工程索赔工作稿.md"
        write_bytes(document, markdown)
        report_ref = context.save("claim-report", payload)
        return DraftResult(draft_ref=str(document), report_ref=report_ref, gaps=report.gaps,
                           delivery_issues=report.delivery.validation_issues, recheck=recheck)

    def review(self, task, report, delivery):
        if self.review_policy is None or not report.issues:
            return report, delivery, None
        known = {issue.issue_id for issue in report.issues}
        decisions = []
        recheck = None
        used = set()
        expanded = None
        for turn in range(3 + int(enabled("report"))):
            tools = {name: {"description": description, "parameters": schema.model_json_schema()}
                     for name, (schema, description) in REVIEW_TOOLS.items()
                     if (name != "inspect_analysis" or (enabled("report") and turn < 3))
                     and name not in used and (name != "revise_actions" or report.actions)
                     and (name != "edit_claims" or delivery.amounts)
                     and (name != "request_analysis_recheck" or task.allow_recheck)}
            try:
                call = self.review_policy(tools=tools, inputs={
                    **report_view(action_input(report.issues, report.sources, task.analysis_task), review=True),
                    "statement": task.analysis_task.search.claim.statement,
                    "assessment": report.assessment.model_dump(mode="json") if report.assessment else None,
                    "draft": draft_view(delivery) if enabled("report") else delivery.model_dump(mode="json"),
                    "review": review_delivery(report, delivery, task.analysis_task.search.claim.claimant_role),
                    "decisions": decisions,
                    **({"expanded_issue": expanded} if expanded else {}),
                })
                expanded = None
                if call.name not in tools:
                    raise ValueError("unsupported report action")
                if call.name == "finish_report":
                    decision, warnings = checked_finish(call.arguments, report, delivery)
                    if warnings and enabled("repair"):
                        before = warnings
                        decision, warnings = repair_locations(self.review_policy, call.arguments, report,
                                                              delivery, decision, warnings)
                        if before != warnings:
                            decisions.append({"action": "repair_locations", "resolved": len(before) - len(warnings)})
                    if warnings:
                        decisions.append({"action": "partial_repair", "warnings": warnings})
                        delivery = delivery.model_copy(update={
                            "validation_issues": (*delivery.validation_issues, *warnings)})
                else:
                    decision = REVIEW_TOOLS[call.name][0].model_validate_json(json.dumps(call.arguments, ensure_ascii=False))
                if isinstance(decision, InspectAnalysis):
                    used.add(call.name)
                    issue = next((i for i in report.issues if i.issue_id == decision.issue_id), None)
                    expanded = issue.model_dump(mode="json") if issue else {"error": "未知争点，请核对目录"}
                    decisions.append({"action": call.name, "issue_id": decision.issue_id})
                    continue
                if isinstance(decision, (ReviseActions, ReportRecheck)) and decision.issue_id not in known:
                    raise ValueError("unknown issue")
                if isinstance(decision, FinishReport):
                    report = report.model_copy(update={"sections": decision.sections, "paragraphs": decision.paragraphs,
                                                       "right_notes": decision.right_notes})
                if isinstance(decision, ReviseActions):
                    if not decision.actions or any(action.issue_id != decision.issue_id for action in decision.actions):
                        raise ValueError("revision must concern one issue")
                    revised = merge_actions(report.actions, decision)
                    report = report.model_copy(update={"actions": focus_actions(revised)})
                    updated = build_delivery(report, task.analysis_task.search.claim.claimant_role)
                    delivery = updated.model_copy(update={"amounts": delivery.amounts})
                elif isinstance(decision, EditClaims):
                    candidate = edit_claims(delivery, decision)
                    if report.assessment:
                        paths = {k: p.title for p in report.assessment.paths for k in p.rights}
                        if any(len({paths[k] for k in row.right_ids if k in paths}) > 1 for row in candidate.amounts):
                            raise ValueError("incompatible paths")
                    delivery = candidate
                elif isinstance(decision, ReportRecheck):
                    if not decision.conflict.strip() or not decision.impact.strip():
                        raise ValueError("missing conflict or impact")
                    recheck = decision
                decisions.append({"action": call.name, **decision.model_dump(exclude={"actions"})})
                used.add(call.name)
                if not isinstance(decision, (ReviseActions, EditClaims)):
                    break
            except (AnalysisPolicyError, ValueError):
                reason = "复核动作不可用，按当前有效草案交付。"
                decisions.append({"action": "fallback", "reason": reason})
                delivery = delivery.model_copy(update={"validation_issues": (*delivery.validation_issues, reason)})
                break
        return report.model_copy(update={"review_decisions": tuple(decisions)}), delivery, recheck

    def build_report(self, task: DraftTask, context: ToolContext, *, excerpts=None) -> ClaimReport:
        claim = task.analysis_task.search.claim
        try:
            evidence, evidence_gaps = collect_evidence(task.analysis_task, context)
        except (KeyError, TypeError, ValueError, OSError, ToolFailure):
            evidence, evidence_gaps = {}, ("来源产物结构不完整，当前无法复核引用。",)
        gaps = [*task.warnings, *task.analysis.gaps, *evidence_gaps]
        issues = []
        sources = {}
        analysis = {}
        try:
            analysis = context.load(task.analysis.analysis_ref, "analysis")
            if analysis["revision_id"] != claim.revision_id:
                raise ValueError("analysis version mismatch")
            rows = analysis["issues"]
            if not isinstance(rows, list):
                raise ValueError("invalid issue array")
        except (KeyError, TypeError, ValueError, OSError, ToolFailure):
            rows = []
            gaps.append("分析产物不可读取或版本不匹配，报告仅保留待核提示。")
        seen_issues = set()
        for row in rows:
            try:
                issue = load_issue(row)
                if issue.issue_id in seen_issues:
                    raise ValueError("duplicate issue")
                validate_issue(issue, evidence)
            except (KeyError, TypeError, ValueError, ToolFailure):
                label = row.get("issue_id", "未知") if isinstance(row, dict) else "未知"
                gaps.append(f"争点「{label}」未通过结构或原文引用复核。")
                continue
            seen_issues.add(issue.issue_id)
            issues.append(issue)
            for citation in issue_citations(issue):
                row = evidence[citation.ref]
                sources[citation.ref] = ReportSource.model_validate(row.model_dump(exclude={"text"}))
                key = (citation.ref, citation.quote)
                if excerpts is not None and row.kind == "clause" and key not in excerpts:
                    excerpts[key] = clause_citation(row.text, citation.quote)
        if not issues:
            gaps.append("没有通过复核的争点可列入索赔请求。")
        issues.sort(key=lambda issue: PHASES.index(issue.phase))
        requests = tuple(
            build_request(issue, index, finding, sources)
            for issue in issues for index, finding in enumerate(issue.rights, 1)
        )
        assessment = None
        if analysis.get("assessment") and issues:
            try:
                parsed = Assessment.model_validate_json(json.dumps(analysis["assessment"]))
                parsed.check(right_catalog(issues))
                assessment = parsed
            except ValueError:
                gaps.append("全案路径与已核验争点不符，暂停采用该路径建议。")
        actions = seed_actions(issues)
        if self.action_policy is not None and actions:
            try:
                inputs = action_input(issues, sources, task.analysis_task)
                inputs["assessment"] = assessment.model_dump(mode="json") if assessment else None
                plan = self.action_policy(report_view(inputs))
                actions = merge_actions(actions, plan)
            except (AnalysisPolicyError, ValueError):
                gaps.append("行动计划模型未返回可核验结果，已采用逐争点证据收集任务。")
        actions = focus_actions(actions)
        version = task.analysis_task.cases.library_version
        if task.warnings or task.analysis.gaps or any(r.readiness != "可按合同提出"
                                                       for r in requests):
            gaps.append("判断及待补材料见各争点和行动计划。")
        return ClaimReport(assessment=assessment, matter_id=claim.matter_id, revision_id=claim.revision_id,
                           analysis_ref=task.analysis.analysis_ref,
                           contract_snapshot_ref=task.analysis_task.search.intake.contract_snapshot_ref,
                           case_library_version=version,
                           issues=tuple(issues), requests=requests, actions=actions, sources=sources,
                           gaps=tuple(dict.fromkeys(gaps)))

    def case_file(self, version, case_id, suffix):
        if not version or not re.fullmatch(r"[0-9]{3,}", case_id):
            raise ValueError("unscoped case attachment")
        library = CaseLibrary.load(self.data_dir, version)
        if case_id not in library.cases:
            raise ValueError("case is absent from the pinned library")
        file = library.folder / "sources" / f"{case_id}{suffix}"
        if not file.is_file():
            raise OSError("local case attachment missing")
        return file

    def case_attachments(self, delivery, sources, version, gaps):
        by_case = {}
        entries = [(row.name, row.reason, row.basis) for row in delivery.amounts]
        entries.extend((row.name, row.reason, row.basis) for row in delivery.options)
        entries.extend((row.name, "；".join(row.conditions), row.basis) for row in delivery.litigation_rights)
        for title, judgment, citations in entries:
            for citation in citations:
                source = sources[citation.ref]
                if source.kind != "case":
                    continue
                if source.locator.get("version") != version:
                    gaps.append(f"类案 {source.label} 与报告所用案例库版本不一致。")
                    continue
                item = by_case.setdefault(source.locator["case_id"], (source.locator["docket"], set(), {}))
                item[1].add(citation.ref)
                item[2][(title, judgment)] = None
        result = []
        for case_id, (docket, refs, judgments) in by_case.items():
            number = len(result) + 1
            try:
                files = tuple(f"案例附件/附件{number}-{self.case_file(version, case_id, suffix).name}"
                              for suffix in (".pdf", ".md"))
            except (KeyError, ValueError, OSError):
                gaps.append(f"类案 {docket} 的本地附件缺失。")
                continue
            result.append(CaseAttachment(number=number, docket=docket, case_id=case_id,
                                         citations=tuple(sorted(refs)), judgments=tuple(judgments), files=files))
        return tuple(result)


def load_issue(row):
    if not isinstance(row, dict):
        raise ValueError("invalid issue payload")
    # Older analysis exports include a computed exception status. Rebuild it from its conditions.
    raw = dict(row)
    if not isinstance(raw["exceptions"], list) or not all(isinstance(item, dict) for item in raw["exceptions"]):
        raise ValueError("invalid exceptions payload")
    raw["exceptions"] = [{key: value for key, value in entry.items() if key != "status"}
                         for entry in raw["exceptions"]]
    return IssueAnalysis.model_validate_json(json.dumps(raw, ensure_ascii=False))


def build_request(issue, index, finding, sources):
    kinds = {sources[citation.ref].kind for citation in finding.citations}
    case_law = any((source := sources[citation.ref]).kind == "case"
                   and source.locator.get("field") == "related_laws" for citation in finding.citations)
    if case_law and finding.status == "法定主张":
        basis = "案例法条线索"
    else:
        basis = "合同依据已定位" if "clause" in kinds else "依据待核"
    confirmed = finding.conditions and all(condition.status == "已满足" for condition in finding.conditions) and any(
        sources[citation.ref].kind == "document" for condition in finding.conditions for citation in condition.citations)
    if finding.status == "受合同限制":
        readiness = "存在合同限制"
    elif any(condition.status == "未满足" for condition in finding.conditions):
        readiness = "条件未满足"
    elif confirmed and finding.status == "合同直接主张" and "clause" in kinds:
        readiness = "可按合同提出"
    else:
        readiness = "条件待核"
    return ReportRequest(request_id=f"{issue.issue_id}-{index}", issue_id=issue.issue_id, basis=basis,
                         readiness=readiness, finding=finding)


def issue_gaps(issue):
    gaps = [*issue.evidence_gaps, *(gap for exception in issue.exceptions for gap in exception.missing_evidence)]
    if any(party.party == "承包人" and party.responsibility in {"主要", "次要"} for party in issue.parties):
        gaps.append("核对承包人已识别责任对应的纠正、减损和防止再发记录。")
    return tuple(dict.fromkeys(gaps))


def seed_actions(issues):
    actions = [fallback_action(issue.issue_id, gap) for issue in issues for gap in issue_gaps(issue)
               if 0 < len(gap) <= 500]
    return tuple(sorted(actions, key=lambda action: action.priority != "优先"))


def fallback_action(issue_id, gap):
    selected = next((entry[1:] for entry in ACTION_TEMPLATES if re.search(entry[0], gap)), None)
    purpose, owner, priority, trigger, action, record = selected or (
        "证据", "项目负责人", "常规", "复核本争点时",
        "核对并收集该缺口对应的原件，登记形成时间、来源、签署及送达情况。",
        "原件或可核验副本及其来源、签署和送达记录",
    )
    return ReportAction(issue_id=issue_id, gap=gap, purpose=purpose, owner=owner, priority=priority,
                        trigger=trigger, action=action, record=record)


def action_input(issues, sources, task):
    issue_ids = {issue.issue_id for issue in issues}
    return {"issues": [issue.model_dump(mode="json") for issue in issues],
            "gaps_by_issue": {issue.issue_id: issue_gaps(issue) for issue in issues},
            "sources": {key: {"kind": row.kind, "label": row.label} for key, row in sources.items()},
            "review_history": {
                "questions": [{"issue_id": reply.answer.issue_id, "question": reply.question}
                              for reply in task.search.replies if reply.answer.issue_id in issue_ids],
                "retrievals": [{"issue_id": row.request.issue_id, "target": row.request.target,
                               "query": row.request.query, "status": row.result.status}
                               for row in task.retrieval_history if row.request.issue_id in issue_ids],
            }}


def merge_actions(defaults, plan: ActionPlan):
    known = {(action.issue_id, action.gap) for action in defaults}
    mapped = {}
    for action in plan.actions:
        key = (action.issue_id, action.gap)
        if key not in known:
            raise ValueError("report action has no matching issue and gap")
        mapped.setdefault(key, []).append(action)
    actions = [action for default in defaults for action in mapped.get((default.issue_id, default.gap), [default])]
    return tuple(sorted(actions, key=lambda action: action.priority != "优先"))


def focus_actions(actions):
    selected = {}
    for action in actions:
        identity = (action.issue_id, action.purpose, action.owner, action.trigger, action.action, action.record)
        prior = selected.get(identity)
        if prior is None:
            selected[identity] = action
        elif action.gap not in prior.gap.split("、") and len(prior.gap) + len(action.gap) < 480:
            selected[identity] = prior.model_copy(update={"gap": f"{prior.gap}、{action.gap}"})
    return tuple(selected.values())


def write_bytes(path: Path, content: bytes):
    with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
