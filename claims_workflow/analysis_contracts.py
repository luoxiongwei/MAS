from datetime import date
from typing import Literal

from pydantic import Field

from .contracts import Contract


class LegalPath(Contract):
    title: str = Field(min_length=1)
    premise: str = Field(min_length=1)
    rights: tuple[str, ...] = Field(min_length=1)


class Assessment(Contract):
    overview: str = Field(min_length=1)
    paths: tuple[LegalPath, ...] = ()
    comparison: str = ""
    primary_path: str | None = Field(default=None, description="按最可能事实优先说明的路径原名，可留空")

    def check(self, catalog):
        ids = [key for path in self.paths for key in path.rights]
        if self.paths and (len(ids) != len(set(ids)) or set(ids) != set(catalog)):
            raise ValueError("每项权利应恰好归入一个路径，共用请求单列。")
        if len(self.paths) > 1 and not self.comparison.strip():
            raise ValueError("多路径须比较成立前提、利益及风险。")
        titles = {p.title.strip() for p in self.paths}
        if self.primary_path is not None and self.primary_path not in {p.title for p in self.paths}:
            raise ValueError("主路径须与既有路径名称一致。")
        if len(titles) != len(self.paths) or "" in titles or not self.overview.strip() or any(
                not p.premise.strip() for p in self.paths):
            raise ValueError("全案概述和路径前提须完整，路径名称不能重复。")


def right_catalog(issues):
    catalog = {}
    for issue in issues:
        for i, row in enumerate(issue.rights, 1):
            if row.requesting_party == "发包人":
                continue
            catalog[f"{issue.issue_id}-{i}"] = row.request_title or row.text
        for i, row in enumerate(issue.exceptions, 1):
            catalog[f"{issue.issue_id}-E{i}"] = row.right
    return catalog


PHASES = ("缔约背景", "施工经过", "保修运维")


class Citation(Contract):
    ref: str
    quote: str = Field(min_length=1)


class Finding(Contract):
    text: str = Field(min_length=1)
    citations: tuple[Citation, ...] = ()


class DecisionNote(Finding):
    stage: Literal["事实取舍", "义务与责任", "请求与条件", "限制与例外"]
    citations: tuple[Citation, ...] = Field(min_length=1)
    unresolved: str | None = None


class FactFinding(Finding):
    status: Literal["有材料支持", "单方陈述", "双方争议", "待核"]


class PartyFinding(Contract):
    party: Literal["发包人", "承包人"]
    obligation: Finding
    responsibility: Literal["主要", "次要", "不承担", "待核"]
    conduct_and_causation: Finding


class ClaimItem(Contract):
    name: str = Field(min_length=1)
    conditions: str = Field(min_length=1)
    reason: str | None = Field(default=None, min_length=1)
    citations: tuple[Citation, ...] = ()


class DateRelation(Contract):
    event_date: date
    deadline: date
    deadline_basis: str = Field(min_length=1)
    assumed: bool


class RightCondition(Finding):
    status: Literal["已满足", "未满足", "待核"]
    date_relation: DateRelation | None = None


class RightFinding(Finding):
    status: Literal["合同直接主张", "法定主张", "受合同限制", "条件待核"]
    items: tuple[ClaimItem, ...] = ()
    conditions: tuple[RightCondition, ...] = ()
    request_title: str | None = Field(default=None, min_length=1)
    requesting_party: Literal["发包人", "承包人"] | None = None


class ExceptionCondition(Finding):
    status: Literal["满足", "不满足", "待核"]


class ExceptionFinding(Contract):
    right: str
    contract_barrier: Finding
    legal_basis: Finding
    comparable_cases: tuple[Citation, ...] = ()
    conditions: tuple[ExceptionCondition, ...] = Field(min_length=1)
    missing_evidence: tuple[str, ...] = ()
    path: str = Field(min_length=1)
    items: tuple[ClaimItem, ...] = ()

    @property
    def status(self) -> str:
        if any(condition.status == "不满足" for condition in self.conditions):
            return "现有材料不支持"
        if (self.missing_evidence or not self.legal_basis.citations
                or any(condition.status == "待核" for condition in self.conditions)):
            return "待核"
        return "具备待复核的主张条件"


class IssueAnalysis(Contract):
    issue_id: str = Field(min_length=1, max_length=120)
    title: str = Field(min_length=1)
    phase: Literal["缔约背景", "施工经过", "保修运维"]
    most_likely: Finding | None = None
    decision_notes: tuple[DecisionNote, ...] = ()
    employer_position: Finding
    contractor_position: Finding
    facts: tuple[FactFinding, ...] = Field(min_length=1)
    parties: tuple[PartyFinding, PartyFinding]
    rights: tuple[RightFinding, ...]
    exceptions: tuple[ExceptionFinding, ...]
    exception_review: str = Field(min_length=1)
    counter_arguments: tuple[Finding, ...] = ()
    evidence_gaps: tuple[str, ...]
