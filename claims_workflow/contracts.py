from typing import Literal, NotRequired, Protocol, TypedDict

from pydantic import BaseModel, ConfigDict, Field


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class RunInput(Contract):
    project_id: str = Field(min_length=1)
    matter_id: str = Field(min_length=1)
    revision_id: str = Field(min_length=1)
    statement: str = Field(min_length=1)
    document_ids: tuple[str, ...] = Field(min_length=1)
    claimant_role: Literal["承包人", "发包人", "未确认"] = "承包人"

    def scope_json(self) -> str:
        excluded = {"claimant_role"} if self.claimant_role == "承包人" else set()
        return self.model_dump_json(exclude=excluded)


class IntakeResult(Contract):
    matter_ref: str | None = Field(default=None, min_length=1)
    contract_snapshot_ref: str | None = Field(default=None, min_length=1)
    parsed_ref: str | None = None
    clauses_ref: str | None = None
    chunks_ref: str | None = None
    links_ref: str | None = None
    search_terms: tuple[str, ...]
    gaps: tuple[str, ...] = ()


class HumanAnswer(Contract):
    text: str = Field(min_length=1)
    question_id: str | None = None
    issue_id: str | None = None
    revision_id: str | None = None


class ClarificationReply(Contract):
    question: str
    answer: HumanAnswer


class SearchTask(Contract):
    claim: RunInput
    intake: IntakeResult
    replies: tuple[ClarificationReply, ...] = ()
    follow_up: str | None = None
    case_library_version: str | None = None
    prior_clause_detail_refs: tuple[str, ...] = ()
    clause_follow_up_issue: str | None = None
    prior_clause_refs: tuple[str, ...] = ()
    prior_case_detail_refs: tuple[str, ...] = ()
    case_follow_up_issue: str | None = None


class SearchResult(Contract):
    status: Literal["ok", "partial", "unavailable"]
    source_refs: tuple[str, ...] = ()
    detail_refs: tuple[str, ...] = ()
    gaps: tuple[str, ...] = ()
    library_version: str | None = None
    review_refs: tuple[str, ...] = ()
    clause_delivery_consolidated: bool = False
    case_delivery_consolidated: bool = False


class RetrievalRequest(Contract):
    clause_issue: str | None = Field(default=None, min_length=1, max_length=160,
                                    description="合同补查时填写目录中的原争点名称。")
    case_issue: str | None = Field(default=None, min_length=1, max_length=160,
                                  description="补查已有案例争点时原样填写该争点名称，新争点留空。")
    target: Literal["cases", "clauses"]
    query: str = Field(min_length=1, max_length=1000)
    issue_id: str | None = Field(default=None, min_length=1, max_length=120)


class RetrievalRecord(Contract):
    request: RetrievalRequest
    result: SearchResult


class QuestionOption(Contract):
    answer: str = Field(min_length=1)
    effect: str = Field(min_length=1)


class IssueQuestion(Contract):
    issue_id: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=1, max_length=500)
    options: tuple[QuestionOption, ...] = Field(min_length=2, max_length=5)


class PendingQuestion(IssueQuestion):
    question_id: str
    revision_id: str


class ReportRecheck(Contract):
    issue_id: str = Field(min_length=1, max_length=120)
    conflict: str = Field(min_length=1, max_length=500)
    impact: str = Field(min_length=1, max_length=300)


class AnalysisTask(Contract):
    search: SearchTask
    cases: SearchResult
    clauses: SearchResult
    follow_up_used: bool
    retrieval_history: tuple[RetrievalRecord, ...] = ()
    report_recheck: ReportRecheck | None = None


class AnalysisResult(Contract):
    incomplete: bool = False
    analysis_ref: str = Field(min_length=1)
    follow_up: RetrievalRequest | None = None
    question: str | None = Field(default=None, min_length=1)
    pending_question: PendingQuestion | None = None
    gaps: tuple[str, ...] = ()


class DraftTask(Contract):
    analysis_task: AnalysisTask
    analysis: AnalysisResult
    warnings: tuple[str, ...]
    allow_recheck: bool = False


class DraftResult(Contract):
    draft_ref: str = Field(min_length=1)
    report_ref: str | None = None
    dispute_ref: str | None = None
    gaps: tuple[str, ...] = ()
    delivery_issues: tuple[str, ...] = ()
    recheck: ReportRecheck | None = None


class WorkflowState(TypedDict):
    # JSON strings keep checkpoints independent of Python class serialization.
    claim: str
    intake: NotRequired[str]
    replies: NotRequired[list[str]]
    answer_error: NotRequired[str | None]
    cases: NotRequired[str]
    clauses: NotRequired[str]
    analysis: NotRequired[str]
    follow_up_used: NotRequired[bool]
    warnings: NotRequired[list[str]]
    draft: NotRequired[str]
    outcome: NotRequired[Literal["draft_ready", "draft_with_gaps", "draft_incomplete",
                                 "analysis_ready", "analysis_with_gaps"]]
    analysis_progress: NotRequired[str | None]
    retrieval_history: NotRequired[list[str]]
    report_recheck: NotRequired[str | None]
    report_recheck_used: NotRequired[bool]


class RetrievalUnavailable(Exception):
    """Expected service failure after the adapter's retry policy is exhausted."""


class Workers(Protocol):
    def intake(self, claim: RunInput) -> IntakeResult: ...
    def retrieve_cases(self, task: SearchTask) -> SearchResult: ...
    def retrieve_clauses(self, task: SearchTask) -> SearchResult: ...
    def analyze(self, task: AnalysisTask) -> AnalysisResult: ...
    def generate(self, task: DraftTask) -> DraftResult: ...
