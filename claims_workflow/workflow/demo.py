import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from claims_workflow.contracts import (
    AnalysisResult,
    AnalysisTask,
    DraftResult,
    DraftTask,
    IntakeResult,
    RetrievalRequest,
    RunInput,
    SearchResult,
    SearchTask,
)
from claims_workflow.workflow.graph import build_workflow


class DemoWorkers:
    def intake(self, claim: RunInput) -> IntakeResult:
        return IntakeResult(
            matter_ref=f"matter:{claim.revision_id}",
            contract_snapshot_ref="demo:contract:v1",
            search_terms=("停工", "作业面交付"),
        )

    def retrieve_cases(self, task: SearchTask) -> SearchResult:
        return SearchResult(status="ok", source_refs=("demo:case:1",))

    def retrieve_clauses(self, task: SearchTask) -> SearchResult:
        ref = "demo:addendum:delivery" if task.follow_up else "demo:contract:suspension"
        return SearchResult(status="ok", source_refs=(ref,))

    def analyze(self, task: AnalysisTask) -> AnalysisResult:
        if not task.search.replies:
            return AnalysisResult(analysis_ref="demo:analysis:initial", question="请补充停工令何时解除。")
        if "demo:addendum:delivery" not in task.clauses.source_refs:
            return AnalysisResult(
                analysis_ref="demo:analysis:1",
                follow_up=RetrievalRequest(target="clauses", query="补充协议中的作业面交付条款"),
            )
        return AnalysisResult(analysis_ref="demo:analysis:2")

    def generate(self, task: DraftTask) -> DraftResult:
        return DraftResult(draft_ref="demo:draft:1")


def demo_input() -> RunInput:
    return RunInput(
        project_id="demo-project",
        matter_id="demo-matter",
        revision_id="demo-revision-1",
        statement="停工令解除后仍未移交作业面。",
        document_ids=("demo-contract", "demo-addendum"),
    )


def main():
    config = {"configurable": {"thread_id": uuid4().hex}}
    with TemporaryDirectory() as directory:
        path = str(Path(directory) / "checkpoints.sqlite3")
        with SqliteSaver.from_conn_string(path) as saver:
            graph = build_workflow(DemoWorkers(), saver)
            paused = graph.invoke({"claim": demo_input().model_dump_json()}, config)
            print(paused["__interrupt__"][0].value["question"])
        with SqliteSaver.from_conn_string(path) as saver:
            graph = build_workflow(DemoWorkers(), saver)
            final = graph.invoke(Command(resume={"text": "停工令于 11 月 6 日解除。"}), config)
    print(json.dumps({
        "outcome": final["outcome"],
        "follow_up_used": final["follow_up_used"],
        "cases": json.loads(final["cases"]),
        "clauses": json.loads(final["clauses"]),
        "draft": json.loads(final["draft"]),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
