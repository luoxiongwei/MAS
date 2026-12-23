import argparse
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx
from docx import Document
from langgraph.checkpoint.sqlite import SqliteSaver

from claims_workflow.contracts import IntakeResult, RunInput
from claims_workflow.agent.deepseek_frontend import DeepSeekFrontendPolicy, DeepSeekPolicyError
from claims_workflow.agent.frontend_react import ReActBudget, build_frontend_react
from claims_workflow.tools.frontend_backends import LocalDocumentParser
from claims_workflow.tools.frontend_tools import ToolContext, build_frontend_tools


def load_key(path: Path | None) -> str:
    if path is None:
        return os.environ.get("DEEPSEEK_API_KEY", "")
    # Read only an API credential from the supplied configuration file.
    matches = re.findall(r"\bsk-[A-Za-z0-9_-]{12,}\b", path.read_text(encoding="utf-8-sig"))
    if len(set(matches)) != 1:
        raise ValueError("配置文件中需要有一个可识别的 DeepSeek API 密钥。")
    return matches[0]


def smoke_test(key: str):
    statement = (
        "开工前发包人尚未取得规划许可证，但承诺在施工推进中补齐，我方据此签约进场。施工期间，主管部门因缺证多次下达停工通知。"
        "我方提出解除合同并请求支付已完工程款及停工损失。发包人称施工质量有问题，拟扣减维修费和质保金。"
    )
    claim = RunInput(project_id="synthetic", matter_id=uuid4().hex, revision_id="1",
                     statement=statement, document_ids=(uuid4().hex,))
    config = {"configurable": {"thread_id": uuid4().hex}}
    with TemporaryDirectory() as folder, httpx.Client() as client:
        root = Path(folder)
        intake_dir, artifact_dir = root / "intakes", root / "artifacts"
        matter_dir = intake_dir / claim.matter_id
        matter_dir.mkdir(parents=True)
        document = Document()
        document.add_heading("建设工程施工合同", level=1)
        document.add_paragraph("第一条 发包人负责办理工程开工所需审批手续。")
        document.add_paragraph("第二条 因未取得审批而停工时，双方依第三条办理通知。")
        document.add_paragraph("第三条 须以书面形式发送停工和费用通知。")
        document.save(matter_dir / f"{claim.document_ids[0]}.docx")

        model = DeepSeekFrontendPolicy(client, key, share_document_text=True)
        selected = []
        tool_errors = {}

        def policy(**inputs):
            tool_errors.update({item["tool"]: item["code"] for item in inputs["observations"] if item["status"] == "error"})
            choice = model(**inputs)
            selected.append(choice.action.name if hasattr(choice.action, "name") else "finish")
            return choice

        with SqliteSaver.from_conn_string(str(root / "smoke.sqlite3")) as saver:
            graph = build_frontend_react(
                build_frontend_tools(LocalDocumentParser()), policy, intake_dir=intake_dir,
                artifact_dir=artifact_dir, budget=ReActBudget(tokens=32_000), checkpointer=saver,
            )
            state = graph.invoke({"claim": claim.model_dump_json()}, config)

        result = IntakeResult.model_validate_json(state["intake"])
        if not selected or selected[-1] != "finish" or not (
            result.matter_ref and result.parsed_ref and result.clauses_ref and result.links_ref
        ):
            raise DeepSeekPolicyError(f"前台未交付所需产物。动作记录：{', '.join(selected)}；工具错误：{tool_errors}")
        artifacts = ToolContext(claim, intake_dir, artifact_dir)
        matter = artifacts.load(result.matter_ref, "matter")
        facts, events = matter["facts"], matter["event_responsibilities"]
        clauses = artifacts.load(result.clauses_ref, "clauses")
        dispute_attributed = any(fact["speaker"] == "承包方转述的相对方主张" and "质量" in fact["quote"]
                                 for fact in facts)
        if not dispute_attributed or any(statement[item["start"]:item["end"]] != item["quote"] for item in facts):
            raise DeepSeekPolicyError("事实溯源或相对方主张归属校验失败。")
        if len(events) < 5:
            raise DeepSeekPolicyError("未通过五组事件、发包方责任与承包方义务关键词验收。")
        links = artifacts.load(result.links_ref, "links")["links"]
        print(json.dumps({
            "model": model.reported_model, "requests": model.requests, "tokens": model.tokens,
            "actions": selected, "facts": len(facts), "dispute_attributed": dispute_attributed,
            "event_responsibilities": [{key: item[key] for key in (
                "event_keyword", "employer_responsibility_keyword", "contractor_obligation_keyword"
            )} for item in events],
            "clause_blocks": len(clauses), "numbered_clauses": sum(bool(item["number"]) for item in clauses),
            "resolved_links": sum(bool(item["candidates"]) for item in links),
            "search_terms": result.search_terms, "gaps": result.gaps,
        }, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="用合成事项测试 DeepSeek 前台智能体。")
    parser.add_argument("--credential-file", type=Path)
    args = parser.parse_args()
    try:
        smoke_test(load_key(args.credential_file))
    except (DeepSeekPolicyError, ValueError) as error:
        parser.exit(1, f"测试失败：{error}\n")


if __name__ == "__main__":
    main()
