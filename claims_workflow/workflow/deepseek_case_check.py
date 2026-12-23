import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx
from langgraph.checkpoint.sqlite import SqliteSaver

from claims_workflow.contracts import IntakeResult, RunInput
from claims_workflow.agent.deepseek_frontend import DeepSeekFrontendPolicy, DeepSeekPolicyError
from claims_workflow.workflow.deepseek_smoke import load_key
from claims_workflow.tools.frontend_backends import LocalDocumentParser
from claims_workflow.agent.frontend_react import ReActBudget, build_frontend_react
from claims_workflow.tools.frontend_tools import ToolContext, build_frontend_tools


def run_case(statement: str, contract: Path, output: Path, key: str):
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "progress.jsonl"

    def log(event, **data):
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"event": event, **data}, ensure_ascii=False) + "\n")

    document_id = uuid4().hex
    claim = RunInput(project_id="local-case-check", matter_id=uuid4().hex, revision_id="1",
                     statement=statement, document_ids=(document_id,))
    config = {"configurable": {"thread_id": uuid4().hex}}
    log("started", bytes=contract.stat().st_size, contract_text_shared=False)
    with TemporaryDirectory() as directory, httpx.Client() as client:
        data_dir = Path(directory)
        matter_dir = data_dir / claim.matter_id
        matter_dir.mkdir()
        shutil.copyfile(contract, matter_dir / f"{document_id}.pdf")
        artifacts = output / "artifacts"
        context = ToolContext(claim, data_dir, artifacts)
        parsed_pages = 0
        total_pages = 0

        def on_page(page, total):
            nonlocal parsed_pages, total_pages
            parsed_pages, total_pages = page, total
            log("page_processed", page=page, pages=total)

        backend = LocalDocumentParser(progress=on_page)
        # Use the existing local fallback directly for this image-only PDF test.
        registry = build_frontend_tools(backend.pdf_without_layout)
        model = DeepSeekFrontendPolicy(client, key, contract_ids=(document_id,))
        actions = []
        observed = 0

        def policy(**inputs):
            nonlocal observed
            for item in inputs["observations"][observed:]:
                log("tool_result", tool=item["tool"], status=item["status"], code=item.get("code"))
            observed = len(inputs["observations"])
            decision = model(**inputs)
            action = getattr(decision.action, "name", "finish")
            actions.append(action)
            log("model_action", action=action, round=model.requests)
            return decision

        with SqliteSaver.from_conn_string(str(output / "state.sqlite3")) as checkpointer:
            graph = build_frontend_react(registry, policy, intake_dir=data_dir, artifact_dir=artifacts,
                                         budget=ReActBudget(seconds=1800), checkpointer=checkpointer)
            state = graph.invoke({"claim": claim.model_dump_json()}, config)

        result = IntakeResult.model_validate_json(state["intake"])
        matter = context.load(result.matter_ref, "matter") if result.matter_ref else {}
        facts, events = matter.get("facts", []), matter.get("event_responsibilities", [])
        parsed = context.load(result.parsed_ref, "parsed") if result.parsed_ref else []
        clauses = context.load(result.clauses_ref, "clauses") if result.clauses_ref else []
        links = context.load(result.links_ref, "links")["links"] if result.links_ref else []
        text_pages = {block["page"] for doc in parsed for block in doc["blocks"] if block["page"]}
        summary = {
            "model": model.reported_model, "actions": actions, "tokens": model.tokens,
            "pages_processed": parsed_pages, "document_pages": total_pages, "pages_with_text": len(text_pages),
            "pages_without_text": sorted(set(range(1, total_pages + 1)) - text_pages),
            "ocr_block_count": sum(len(doc["blocks"]) for doc in parsed),
            "ocr_warnings": sum(len(doc["gaps"]) for doc in parsed),
            "fact_count": len(facts), "fact_sections": sorted({item["section"] for item in facts}),
            "event_count": len(events), "keyword_count": len(events) * 3, "keyword_acceptance": len(events) >= 5,
            "event_responsibilities": [{key: item[key] for key in (
                "event_keyword", "employer_responsibility_keyword", "contractor_obligation_keyword", "reason"
            )} for item in events],
            "fact_quotes_verified": bool(facts) and all(statement[item["start"]:item["end"]] == item["quote"] for item in facts),
            "quality_dispute_attributed": any("质量" in item["quote"] and item["speaker"] == "承包方转述的相对方主张"
                                             for item in facts),
            "clause_blocks": len(clauses), "numbered_blocks": sum(bool(item["number"]) for item in clauses),
            "single_candidate_links": sum(len(item["candidates"]) == 1 for item in links),
            "ambiguous_links": sum(len(item["candidates"]) > 1 for item in links),
            "unresolved_links": sum(not item["candidates"] for item in links),
            "index_published": bool(result.contract_snapshot_ref), "explicit_delivery": actions[-1:] == ["finish"],
            "search_terms": result.search_terms, "gap_count": len(result.gaps),
        }
        (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        log("finished", facts=len(facts), pages_with_text=len(text_pages), explicit_delivery=summary["explicit_delivery"])
        print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="用本机 PDF 和实际事由验证前台工具链。")
    parser.add_argument("--statement-file", required=True, type=Path)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--credential-file", type=Path)
    args = parser.parse_args()
    try:
        run_case(args.statement_file.read_text(encoding="utf-8-sig").strip(),
                 args.contract, args.output, load_key(args.credential_file))
    except (DeepSeekPolicyError, OSError, ValueError) as error:
        parser.exit(1, f"前台测试失败：{error}\n")


if __name__ == "__main__":
    main()
