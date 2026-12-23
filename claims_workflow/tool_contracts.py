"""Validated JSON payloads returned by local tools."""
from typing import Annotated, Literal
from pydantic import Field
from .contracts import Contract

Count = Annotated[int, Field(ge=0)]
Text = Annotated[str, Field(min_length=1)]


class Block(Contract):
    text: str
    label: str = "text"
    page: int | None = None
    bbox: tuple[float, float, float, float] | None = None


class Preview(Contract):
    id: Text
    blocks: Count
    clause_headings: Count
    preview: str


class ParsedOutput(Contract):
    ref: Text
    documents: tuple[Preview, ...]
    gaps: tuple[str, ...]


class DocumentOutput(Contract):
    blocks: tuple[Block, ...]
    total_blocks: Count


class IndexOutput(Contract):
    ref: Text
    parent_count: Count
    child_count: Count


class GeneralTerms(Contract):
    mode: Literal["default", "matched", "project", "unbound"]
    version: Text | None = None
    source_name: Text | None = None
    compared_to: Text | None = None


class Cleanup(Contract):
    excluded_attachment_lines: Count = 0
    excluded_attachment_files: Count = 0
    removed_watermark_count: Count
    suspected_watermark_count: Count


class SplitOutput(IndexOutput):
    chunks_ref: Text
    clauses: Count
    general_terms: GeneralTerms
    cleanup_summary: Cleanup
    gaps: tuple[str, ...]


class LinkOutput(Contract):
    ref: Text
    unresolved: Count


class FactOutput(Contract):
    ref: Text
    facts: Count
    event_count: Count
    keyword_count: Count
    gaps: tuple[str, ...]


class Validated(Contract):
    valid: Literal[True]


class EvidenceItem(Contract):
    ref: Text
    label: str
    preview: str


class EvidenceList(Contract):
    total: Count
    next_offset: Count | None
    items: tuple[EvidenceItem, ...]


class Accepted(Contract):
    accepted: Text


class ClauseRead(Contract):
    tool: Literal["read_clause"]
    clause_id: Text
    path: tuple[str, ...]
    offset: Count
    text: str
    next_offset: Count | None


class SliceRead(Contract):
    tool: Literal["read_case_slice"]
    case_id: Text
    slice_id: Text
    issue: Text
    field: Literal["event", "summary", "warning", "related_laws"]
    text: Text
    next_offset: Count | None


class ReadError(Contract):
    tool: Literal["read_clause", "read_case_slice"]
    error: Text
    clause_id: Text | None = None
    slice_id: Text | None = None
    field: str | None = None
