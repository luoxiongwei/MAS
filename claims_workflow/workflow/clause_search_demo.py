import argparse
import json
from pathlib import Path
from uuid import UUID

from claims_workflow.clause_contracts import ClauseSearchReport
from claims_workflow.agent.clause_retriever import ClauseRetrievalAgent
from claims_workflow.contracts import IntakeResult, RunInput, SearchTask
from claims_workflow.tools.frontend_tools import ToolContext
from claims_workflow.paths import DATA_DIR


def main():
    cli = argparse.ArgumentParser(description="运行已发布合同快照的合同检索智能体。")
    cli.add_argument("matter_id", type=UUID)
    cli.add_argument("--data-dir", type=Path, default=DATA_DIR)
    cli.add_argument("--index-dir", type=Path)
    cli.add_argument("--model-dir", type=Path)
    cli.add_argument("--query", help="指定争点进行定向补检索")
    args = cli.parse_args()
    matter_dir = args.data_dir / args.matter_id.hex
    try:
        receipt = json.loads((matter_dir / "receipt.json").read_text(encoding="utf-8"))
        frontend = json.loads((matter_dir / "frontend.json").read_text(encoding="utf-8"))
        claim = RunInput.model_validate_json(json.dumps(receipt["run_input"]))
        intake = IntakeResult.model_validate_json(json.dumps(frontend["result"]["intake"]))
    except (KeyError, OSError, ValueError) as error:
        cli.exit(1, f"无法读取该事项的前台交付：{type(error).__name__}\n")

    agent = ClauseRetrievalAgent.local(args.data_dir, index_dir=args.index_dir, model_dir=args.model_dir)
    result = agent(SearchTask(claim=claim, intake=intake, follow_up=args.query))
    context = ToolContext(claim, args.data_dir, matter_dir / "artifacts")
    overview = {"status": result.status, "clause_count": len(result.source_refs), "gaps": result.gaps}
    if result.detail_refs:
        ref = result.detail_refs[0]
        report = ClauseSearchReport.model_validate_json(json.dumps(context.load(ref, "clause-search")))
        overview.update(report=str(context.scope / f"{ref}.json"), parents_scanned=report.coverage.parents_scanned,
                        issues=[{"name": item.issue, "hits": len(item.hits), "unverified": item.categories_unverified}
                                for item in report.issues], references=len(report.references), conflicts=len(report.conflicts))
    print(json.dumps(overview, ensure_ascii=False, indent=2))
    if result.status == "unavailable":
        cli.exit(1)


if __name__ == "__main__":
    main()
