from typing import Literal

from pydantic import Field

from .analysis_contracts import Assessment, Citation, IssueAnalysis, RightFinding
from .contracts import Contract


class ReportSource(Contract):
    kind: Literal["statement", "answer", "matter", "document", "clause", "case"]
    label: str
    locator: dict


class ReportRequest(Contract):
    request_id: str
    issue_id: str
    basis: Literal["合同依据已定位", "案例法条线索", "依据待核"]
    readiness: Literal["可按合同提出", "条件待核", "存在合同限制", "条件未满足"]
    finding: RightFinding


class ReportAction(Contract):
    issue_id: str
    purpose: Literal["程序", "减损", "证据", "防止再发"]
    priority: Literal["优先", "常规"] = "常规"
    owner: Literal["项目负责人", "合同管理员", "商务负责人", "质量负责人", "法务"]
    trigger: str = Field(min_length=1, max_length=180)
    action: str = Field(min_length=1, max_length=380)
    record: str = Field(min_length=1, max_length=180)
    gap: str = Field(min_length=1, max_length=500, description="逐字使用对应争点已有的一项证据缺口。")


class ActionPlan(Contract):
    actions: tuple[ReportAction, ...] = Field(max_length=36)


class CaseAttachment(Contract):
    number: int
    docket: str
    case_id: str
    citations: tuple[str, ...]
    judgments: tuple[tuple[str, str], ...]
    files: tuple[str, ...]


class FormulaVariable(Contract):
    name: str
    material: str


class ClaimAmount(Contract):
    item_id: str
    name: str
    reason: str
    basis: tuple[Citation, ...]
    formula: str
    variables: tuple[FormulaVariable, ...]
    right_ids: tuple[str, ...]
    conditions: tuple[str, ...] = ()


class StrategyAction(Contract):
    category: Literal["预防", "减损"]
    action_id: str
    risk: str
    owner: str
    trigger: str
    action: str
    record: str
    right_ids: tuple[str, ...] = ()


class ClaimOption(Contract):
    right_id: str = ""
    status: str = "直接依据待核"
    formula: str = ""
    name: str
    reason: str
    conditions: tuple[str, ...]
    basis: tuple[Citation, ...] = ()


class LitigationRight(Contract):
    right_id: str
    name: str
    route: Literal["合同请求", "法定请求", "合同受限的备选路径", "条件性请求", "依据待核"]
    conditions: tuple[str, ...]
    basis: tuple[Citation, ...]
    evidence: tuple[str, ...]
    action_ids: tuple[str, ...]
    obstacle: str | None = None


class RegisterEntry(Contract):
    request_id: str
    issue_id: str
    title: str
    status: str
    route: str
    items: tuple[str, ...]
    conditions: tuple[str, ...]


class ReportDelivery(Contract):
    claim_register: tuple[RegisterEntry, ...] = ()
    amounts: tuple[ClaimAmount, ...]
    actions: tuple[StrategyAction, ...]
    litigation_rights: tuple[LitigationRight, ...]
    options: tuple[ClaimOption, ...] = ()
    validation_issues: tuple[str, ...] = ()


class ClaimSection(Contract):
    title: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    ids: tuple[str, ...] = Field(min_length=1)
    conditional: bool = False


class ParagraphChoice(Contract):
    right_id: str
    ref: str
    numbers: tuple[int, ...] = Field(min_length=1)


class ClaimReport(Contract):
    right_notes: dict[str, str] = Field(default_factory=dict)
    paragraphs: tuple[ParagraphChoice, ...] = ()
    assessment: Assessment | None = None
    sections: tuple[ClaimSection, ...] = ()
    matter_id: str
    revision_id: str
    analysis_ref: str
    contract_snapshot_ref: str | None = None
    case_library_version: str | None = None
    issues: tuple[IssueAnalysis, ...]
    requests: tuple[ReportRequest, ...]
    actions: tuple[ReportAction, ...]
    sources: dict[str, ReportSource]
    gaps: tuple[str, ...]
    case_attachments: tuple[CaseAttachment, ...] = ()
    delivery: ReportDelivery | None = None
    review_decisions: tuple[dict, ...] = ()
