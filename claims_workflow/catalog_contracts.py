"""Per-event contract and case evidence handed to analysis."""
import json
from typing import Literal
from pydantic import Field, RootModel, model_validator
from .contracts import Contract
from .tool_contracts import Text


class FrontHints(Contract):
    employer: str | None
    contractor: str | None


class ClauseEntry(Contract):
    ref: Text
    part: Literal["agreement", "general", "special", "attachment", "unclassified"] | None
    number: str
    title: str


class SliceRefs(Contract):
    responsibility: Text
    event: tuple[Text, ...] = Field(min_length=1)
    summary: Text | None = None
    warning: Text | None = None
    related_laws: Text | None = None


class CaseEntry(Contract):
    docket: Text
    slice_id: Text
    matched: str | None
    compare: str | None
    refs: SliceRefs


class IssueEntry(Contract):
    event_id: str | None = None
    front_hints: FrontHints | None = None
    contract_queries: tuple[str, ...] = ()
    direct: tuple[ClauseEntry, ...]
    supporting: tuple[ClauseEntry, ...]
    case_searched: bool = False
    cases: tuple[CaseEntry, ...]

    @model_validator(mode="after")
    def unique_refs(self):
        refs = [c.ref for c in (*self.direct, *self.supporting)]
        if len(refs) != len(set(refs)):
            raise ValueError("同一争点条款重复")
        return self


class IssueCatalog(RootModel[dict[Text, IssueEntry]]):
    @classmethod
    def checked(cls, data, evidence):
        catalog = cls.model_validate_json(json.dumps(data, allow_nan=False))
        for name, group in catalog.root.items():
            for clause in (*group.direct, *group.supporting):
                row = evidence.get(clause.ref)
                if not row or row.kind != "clause" or name not in row.locator["issues"]:
                    raise ValueError("合同引用与争点不符")
            for case in group.cases:
                for field, values in case.refs.model_dump(exclude_none=True).items():
                    for ref in values if field == "event" else (values,):
                        row = evidence.get(ref)
                        if not row or row.kind != "case" or any(row.locator.get(k) != v for k, v in (
                            ("issue", name), ("docket", case.docket), ("slice_id", case.slice_id), ("field", field))):
                            raise ValueError("切块引用与争点、案号或字段不符")
        return catalog.model_dump(mode="json", exclude_unset=True)
