from typing import Literal

from pydantic import AliasChoices, Field

from .contracts import Contract


class ClauseSource(Contract):
    block: int
    page: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    label: str | None = None


class ClauseHit(Contract):
    clause_id: str
    document_id: str
    document_name: str
    number: str
    path: tuple[str, ...]
    text: str
    source: tuple[ClauseSource, ...] = ()
    section_kind: Literal["body", "attachment"] = "body"
    contract_part: Literal["agreement", "general", "special", "attachment", "unclassified"] = "unclassified"
    source_kind: Literal["project", "shared_general_terms"] = "project"


class ClauseApplicability(Contract):
    actor: str | None = None
    trigger_condition: str | None = None
    action: str | None = None
    deadline: str | None = None
    consequence: str | None = None
    status: Literal["待核", "触发条件不同"] = "待核"
    fact_gaps: tuple[str, ...] = ()


class ClauseEvidence(Contract):
    quote: str = Field(validation_alias=AliasChoices("quote", "text"), serialization_alias="text")
    node_id: str | None = None
    clause_number: str = ""
    path: tuple[str, ...] = ()
    source: tuple[ClauseSource, ...] = ()
    categories: tuple[str, ...] = ()
    article_number: int | None = None
    applicability: ClauseApplicability | None = None


class ClauseContext(Contract):
    matched_node_id: str
    root_node_id: str
    path: tuple[str, ...]
    nodes: tuple[ClauseEvidence, ...]


class IssueHit(Contract):
    clause_id: str
    methods: tuple[str, ...]
    child_ids: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    adverse: bool = False
    relevance: Literal["direct", "supporting"] = "supporting"
    evidence: tuple[ClauseEvidence, ...] = ()
    contexts: tuple[ClauseContext, ...] = ()


class ClauseIssueResult(Contract):
    issue: str
    query: str
    hits: tuple[IssueHit, ...]
    categories_found: tuple[str, ...]
    categories_unverified: tuple[str, ...]
    queries: tuple[str, ...] = ()
    query_evidence: dict[str, tuple[str, ...]] = {}
    candidate_count: int | None = None
    path_lookup: Literal["matched", "unmatched"] | None = None
    rerank_backend: Literal["rules", "bge-reranker-v2-m3-int8"] = "rules"


class ClauseReference(Contract):
    source_id: str
    source_ordinal: int
    mention: str
    candidates: tuple[str, ...] = ()
    status: Literal["resolved", "ambiguous", "unresolved"]


class ClauseConflict(Contract):
    clause_ids: tuple[str, str]
    reason: str
    priority_clause_ids: tuple[str, ...] = ()


class ClauseDocumentCoverage(Contract):
    document_id: str
    document_name: str
    total_pages: int | None = None
    parsed_pages: tuple[int, ...] = ()
    indexed_pages: tuple[int, ...] = ()
    missing_pages: tuple[int, ...] = ()
    low_confidence_pages: tuple[int, ...] = ()
    parser_gaps: tuple[str, ...] = ()


class ClauseCoverage(Contract):
    indexed_documents: tuple[str, ...]
    missing_documents: tuple[str, ...] = ()
    documents: tuple[ClauseDocumentCoverage, ...] = ()
    parents_scanned: int
    reference_depth: int
    stop_reason: str


class ClauseSearchReport(Contract):
    candidate_ref: str | None = None
    snapshot_ref: str
    status: Literal["ok", "partial"]
    clauses: tuple[ClauseHit, ...]
    issues: tuple[ClauseIssueResult, ...]
    references: tuple[ClauseReference, ...]
    conflicts: tuple[ClauseConflict, ...]
    coverage: ClauseCoverage
    index_version: str | None = None
    gaps: tuple[str, ...]
    general_terms: dict[str, str] = {}

    def delivery(self):
        """Publish complete clause text and hierarchy without the ranking excerpts or PDF locations."""
        context_nodes = {"__all__": {"source", "categories", "applicability", "article_number"}}
        contexts = {"__all__": {"nodes": context_nodes}}
        hits = {"__all__": {"evidence": True, "contexts": contexts}}
        return self.model_dump(mode="json", by_alias=True, exclude={
            "clauses": {"__all__": {"source"}},
            "issues": {"__all__": {"hits": hits}},
            "coverage": {"documents": {"__all__": {
                "total_pages", "parsed_pages", "indexed_pages", "missing_pages", "low_confidence_pages", "parser_gaps",
            }}},
        })
