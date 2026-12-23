import argparse
import json
from pathlib import Path
from uuid import UUID

from claims_workflow.agent.case_retriever import CaseRetrievalAgent
from claims_workflow.contracts import IntakeResult, RunInput, SearchTask
from claims_workflow.tools.frontend_tools import ToolContext
from claims_workflow.paths import DATA_DIR


def main():
    parser = argparse.ArgumentParser(description="用已受理事项检索共享案例库。")
    parser.add_argument("matter_id", type=UUID)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--query", help="定向补查一个争点")
    args = parser.parse_args()
    folder = args.data_dir / args.matter_id.hex
    try:
        receipt = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
        job = json.loads((folder / "frontend.json").read_text(encoding="utf-8"))
        claim = RunInput.model_validate_json(json.dumps(receipt["run_input"]))
        intake = IntakeResult.model_validate_json(json.dumps(job["result"]["intake"]))
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"无法读取事项或前台交付：{type(error).__name__}\n")
    agent = CaseRetrievalAgent(args.data_dir, args.model_dir)
    result = agent(SearchTask(claim=claim, intake=intake, follow_up=args.query))
    context = ToolContext(claim, args.data_dir, folder / "artifacts")
    output = {"status": result.status, "version": result.library_version, "gaps": result.gaps}
    if result.detail_refs:
        ref = result.detail_refs[0]
        report = context.load(ref, "case-search")
        output.update(
            backend=report["backend"], report=str(context.scope / f"{ref}.json"),
            cases=[{"case_id": case["case_id"], "docket": case["docket"], "issues": {
                issue: [hit["slice_id"] for hit in hits] for issue, hits in case["issues"].items() if hits
            }} for case in report["cases"]],
        )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if result.status == "unavailable":
        parser.exit(1)


if __name__ == "__main__":
    main()
