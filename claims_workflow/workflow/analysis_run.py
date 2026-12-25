import argparse
import json
import os
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import httpx
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from claims_workflow.agent.analysis_agent import AnalysisAgent
from claims_workflow.agent.case_retriever import CaseRetrievalAgent
from claims_workflow.agent.clause_retriever import ClauseRetrievalAgent
from claims_workflow.contracts import AnalysisResult, DraftResult, DraftTask, HumanAnswer, IntakeResult, RunInput
from claims_workflow.agent.deepseek_analysis import DeepSeekAnalysisPolicy
from claims_workflow.agent.adaptive_retrieval import AdaptiveRetrievalAgent
from claims_workflow.prompts.retrieval import CASE_INSTRUCTIONS, CLAUSE_INSTRUCTIONS
from claims_workflow.agent.deepseek_report import DeepSeekReportPolicy
from claims_workflow.prompts.report import REVIEW_INSTRUCTIONS
from claims_workflow.tools.frontend_tools import ToolContext
from claims_workflow.workflow.graph import analysis_task_from_state, build_workflow
from claims_workflow.agent.report_agent import ReportGenerator
from claims_workflow.paths import DATA_DIR
from claims_workflow.workflow.run_budget import RunBudget


@dataclass(frozen=True)
class PreparedAnalysisWorkers:
    prepared_intake: IntakeResult
    retrieve_clauses: ClauseRetrievalAgent
    retrieve_cases: CaseRetrievalAgent

    def intake(self, claim):
        return self.prepared_intake


def main():
    cli = argparse.ArgumentParser(description="用已有前台交付运行检索、索赔分析和报告生成。")
    cli.add_argument("matter_id", type=UUID)
    cli.add_argument("--data-dir", type=Path, default=DATA_DIR)
    cli.add_argument("--index-dir", type=Path)
    cli.add_argument("--model-dir", type=Path)
    cli.add_argument("--reply-file", type=Path, help="从 UTF-8 JSON 读取 text、question_id、issue_id、revision_id。")
    cli.add_argument("--run-id", default="default", help="使用新标识开始独立运行；续跑时传入原标识。")
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--analysis-only", action="store_true", help="运行到结构化分析结果为止。")
    modes.add_argument("--report-only", action="store_true", help="从已完成的分析检查点离线渲染一份报告。")
    cli.add_argument("--checkpoint", type=Path, help="指定检查点路径；如使用其他线程 ID，可同时传 --thread-id。")
    cli.add_argument("--thread-id", help="显式读取由其他运行入口保存的 LangGraph 线程。")
    cli.add_argument("--deterministic-report", action="store_true", help="生成报告时使用规则化内部行动清单。")
    args = cli.parse_args()
    if args.report_only and args.reply_file:
        cli.error("--report-only 无法提交答复。")
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key and not args.report_only:
        cli.error("请设置 DEEPSEEK_API_KEY。此命令会将事由和模型工具所读取的合同、案例及其他材料内容发送给 DeepSeek。")
    try:
        output = run_analysis(args, api_key)
    except ValueError as error:
        cli.error(str(error))
    print(json.dumps(output, ensure_ascii=False, indent=2))


def run_analysis(args, api_key, reply=None):
    folder = args.data_dir / args.matter_id.hex
    try:
        receipt = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
        front = json.loads((folder / "frontend.json").read_text(encoding="utf-8"))
        claim = RunInput.model_validate_json(json.dumps(receipt["run_input"]))
        if UUID(claim.matter_id) != args.matter_id:
            raise ValueError("matter mismatch")
        intake = IntakeResult.model_validate_json(json.dumps(front["result"]["intake"]))
        reply = HumanAnswer.model_validate_json(args.reply_file.read_text(encoding="utf-8-sig")) if args.reply_file else reply
    except (KeyError, OSError, ValueError) as error:
        raise ValueError("无法读取此事项的前台交付或回复文件。") from error
    scope = sha256(claim.scope_json().encode()).hexdigest()
    if front.get("scope", scope) != scope:
        raise ValueError("前台交付与事项版本不一致。")
    checkpoint = args.checkpoint or folder / f"analysis-{scope}.sqlite3"
    if args.report_only and not checkpoint.is_file():
        raise ValueError("指定的分析检查点不存在。")
    thread = args.thread_id or f"{scope}:{args.run_id}"
    budget = RunBudget(folder, thread, front)
    with httpx.Client(event_hooks=budget.hooks()) as client, SqliteSaver.from_conn_string(str(checkpoint)) as saver:
        index = args.index_dir or (Path(os.environ["CLAIMS_QDRANT_PATH"]) if os.getenv("CLAIMS_QDRANT_PATH") else None)
        models = args.model_dir or (Path(os.environ["CLAIMS_BGE_M3_PATH"]) if os.getenv("CLAIMS_BGE_M3_PATH") else None)
        clauses = ClauseRetrievalAgent.local(args.data_dir, index_dir=index, model_dir=models)
        cases = CaseRetrievalAgent(args.data_dir, models)
        if not args.report_only:
            clauses = AdaptiveRetrievalAgent(args.data_dir, "clause-search", clauses, DeepSeekAnalysisPolicy(
                client, api_key, instructions=CLAUSE_INSTRUCTIONS, max_tokens=512))
            cases = AdaptiveRetrievalAgent(args.data_dir, "case-search", cases, DeepSeekAnalysisPolicy(
                client, api_key, instructions=CASE_INSTRUCTIONS, max_tokens=512))
        workers = PreparedAnalysisWorkers(intake, clauses, cases)
        use_report_model = not (args.report_only or args.deterministic_report or args.analysis_only)
        generator = ReportGenerator(args.data_dir,
                                    DeepSeekReportPolicy(client, api_key) if use_report_model else None,
                                    DeepSeekAnalysisPolicy(client, api_key, instructions=REVIEW_INSTRUCTIONS,
                                                           max_tokens=2200) if use_report_model else None)
        analysis_agent = None if args.report_only else AnalysisAgent(args.data_dir, DeepSeekAnalysisPolicy(client, api_key))
        graph = build_workflow(workers, saver, analysis_only=args.analysis_only, analysis_agent=analysis_agent,
                               report_generator=generator)
        config = {"configurable": {"thread_id": thread}, "recursion_limit": 100}
        state = graph.get_state(config)
        if state.values and (RunInput.model_validate_json(state.values["claim"]) != claim or
                             ("intake" in state.values and IntakeResult.model_validate_json(state.values["intake"]) != intake)):
            raise ValueError("检查点与当前输入或受理产物不一致，请新建运行。")
        if args.report_only:
            if state.next or state.values.get("outcome") not in {
                    "analysis_with_gaps", "analysis_ready", "draft_with_gaps", "draft_ready", "draft_incomplete"}:
                raise ValueError("检查点没有已完成的分析。")
            result = state.values
        elif reply:
            if not state.interrupts:
                raise ValueError("当前运行没有待答问题。")
            pending = state.interrupts[0]
            result = graph.invoke(Command(resume={pending.id: reply.model_dump(mode="json")}), config)
        elif not state.values:
            result = graph.invoke({"claim": claim.model_dump_json()}, config)
        elif state.next and not state.interrupts:
            result = graph.invoke(None, config)
        else:
            result = {**state.values, "__interrupt__": state.interrupts}
        paused = result.get("__interrupt__")
        if paused:
            output = {"status": "awaiting_answer", **paused[0].value}
        else:
            analysis = AnalysisResult.model_validate_json(result["analysis"])
            context = ToolContext(claim, args.data_dir, folder / "artifacts")
            output = {"status": result["outcome"], "analysis_ref": analysis.analysis_ref,
                      "artifact": str(context.scope / f"{analysis.analysis_ref}.json"), "warnings": result["warnings"]}
            saved_draft = DraftResult.model_validate_json(result["draft"]) if result.get("draft") else None
            if not args.report_only and not args.analysis_only and result["outcome"].startswith("analysis_"):
                raise ValueError("此运行仅完成分析，请使用 --report-only 或新建完整运行。")
            if args.report_only or (not args.analysis_only and (
                    saved_draft is None or Path(saved_draft.draft_ref).suffix.lower() != ".md")):
                draft = ReportGenerator(args.data_dir)(DraftTask(
                    analysis_task=analysis_task_from_state(result), analysis=analysis,
                    warnings=tuple(result["warnings"]),
                ))
            elif not args.analysis_only:
                draft = saved_draft
            else:
                draft = None
            if draft:
                output.update(status="draft_incomplete" if draft.delivery_issues else
                              "draft_with_gaps" if draft.gaps else "draft_ready", warnings=list(dict.fromkeys((*result["warnings"], *draft.gaps))),
                              document=draft.draft_ref, delivery_issues=draft.delivery_issues,
                              report=str(context.scope / f"{draft.report_ref}.json") if draft.report_ref else None)
    return {**output, "usage": budget.snapshot()}


def run_web(data_dir, matter_id, run_id, api_key, reply=None):
    args = argparse.Namespace(data_dir=data_dir, matter_id=matter_id, run_id=run_id,
                              index_dir=None, model_dir=None,
                              checkpoint=None, thread_id=None, reply_file=None, report_only=False,
                              analysis_only=False, deterministic_report=False)
    return run_analysis(args, api_key, reply)


if __name__ == "__main__":
    main()
