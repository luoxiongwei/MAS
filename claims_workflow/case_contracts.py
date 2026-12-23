"""Wire contracts for case tools and the manual slice hierarchy."""
from typing import Literal
from pydantic import Field, model_validator
from .contracts import Contract
from .tool_contracts import Count, Text


LONG_EVENT_CHARS = 1000
EVENT_PART_CHARS = 500


class Content(Contract):
    id: Text
    text: str


class EventPart(Content):
    start: Count
    end: Count


class Event(Content):
    text: Text
    parts: tuple[EventPart, ...] = ()

    @model_validator(mode="after")
    def consistent_parts(self):
        if len(self.text) > LONG_EVENT_CHARS and not self.parts:
            raise ValueError("超长事件缺少段落")
        cursor = 0
        for index, part in enumerate(self.parts, 1):
            if (part.id != f"{self.id}:{index:02}" or len(part.text) > EVENT_PART_CHARS or not part.text.strip()
                    or not cursor <= part.start < part.end <= len(self.text)
                    or self.text[cursor:part.start].strip() or self.text[part.start:part.end] != part.text):
                raise ValueError("事件分段标识、范围或原文不一致")
            cursor = part.end
        if self.parts and self.text[cursor:].strip():
            raise ValueError("事件分段遗漏正文")
        return self


class SliceContents(Contract):
    event: Event
    warning: Content
    related_laws: Content
    summary: Content

    def check_owner(self, owner):
        for field in type(self).model_fields:
            item = getattr(self, field)
            if item.id != f"{owner}:{field}" or (field != "summary" and not item.text.strip()):
                raise ValueError("切块内容缺失或归属错误")


class ComparisonCheck(Contract):
    case_markers: tuple[str, ...]
    to_compare: Text


class CaseComparison(Contract):
    matched_condition: str
    source_field: Literal["event", "summary"]
    case_condition: str
    comparison_checks: tuple[ComparisonCheck, ...]


class Outcome(Contract):
    claimant: Literal["发包方", "承包方", "待核"]
    request: Text
    outcome: Literal["部分支持", "支持", "不支持"]
    direction: Literal["混合", "对承包方有利", "对承包方不利", "待核"]
    issue_match: bool
    field: Literal["event", "summary"]
    excerpt: Text


class Clue(Contract):
    direction: Literal["对承包方不利"]
    field: Literal["event", "summary", "warning"]
    excerpt: Text
    kind: Text
    issue_match: bool


class RankedSlice(Contract):
    slice_id: Text
    score: float = Field(allow_inf_nan=False)
    matched_terms: tuple[str, ...] = ()
    focus_phrase: str | None = None
    retrieval_basis: tuple[str, ...] = ()
    claim_outcomes: tuple[Outcome, ...] = ()
    adverse_clues: tuple[Outcome | Clue, ...] = ()
    vector_score: float | None = Field(default=None, allow_inf_nan=False)


class CaseHits(Contract):
    backend: Literal["qdrant_hybrid", "case_card_fallback"]
    case_ids: tuple[Text, ...]


class SliceHits(Contract):
    hits: tuple[RankedSlice, ...]


class ManualSlice(Contract):
    slice_id: Text
    keywords: tuple[Text, ...] = Field(min_length=1)
    responsibility: Text
    contents: SliceContents
    event: Text
    warning: Text
    related_laws: Text
    summary: str

    @model_validator(mode="after")
    def verify(self):
        self.contents.check_owner(self.slice_id)
        for field in SliceContents.model_fields:
            if getattr(self, field) != getattr(self.contents, field).text:
                raise ValueError("切块内容与人工原文不一致")
        return self


class CaseSliceMatch(RankedSlice):
    keywords: tuple[Text, ...] = ()
    responsibility: str = ""
    contents: SliceContents
    comparison: CaseComparison | None = None
    case_rank: int | None = Field(default=None, ge=1)
    basis: str | None = None

    @model_validator(mode="after")
    def verify(self):
        self.contents.check_owner(self.slice_id)
        if self.comparison and self.comparison.case_condition not in getattr(
                self.contents, self.comparison.source_field).text:
            raise ValueError("可比条件无法追溯至切块")
        return self


class CaseSource(Contract):
    pdf_name: Text
    md_name: Text
    pdf_ref: Text
    md_ref: Text
    pdf_sha256: str | None = None
    md_sha256: str | None = None


class CaseCard(Contract):
    case_id: Text
    docket: Text
    contract_chain: str
    overview: Text
    summary: str
    insights: str
    source: CaseSource


class ExpandedCard(CaseCard):
    slice_ids: tuple[Text, ...]


class CaseDetail(CaseCard):
    # Full human-authored dossier. issues only ranks the recommended passages.
    slices: dict[Text, ManualSlice] = {}
    issues: dict[Text, tuple[CaseSliceMatch, ...]]

    @model_validator(mode="after")
    def check_owner(self):
        for sid, block in self.slices.items():
            if sid != block.slice_id or not sid.startswith(self.case_id + "-"):
                raise ValueError("完整切片目录与切块归属不符")
        if self.slices:
            for hits in self.issues.values():
                for hit in hits:
                    raw = self.slices.get(hit.slice_id)
                    if not raw or (hit.contents, hit.keywords, hit.responsibility) != (
                            raw.contents, raw.keywords, raw.responsibility):
                        raise ValueError("推荐切块与完整人工切片不一致")
        if any(not hit.slice_id.startswith(self.case_id + "-") for hits in self.issues.values() for hit in hits):
            raise ValueError("切块不属于该案")
        return self
