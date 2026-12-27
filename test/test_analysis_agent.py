import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

import httpx
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from claims_workflow.analysis_agent import AnalysisAgent
from claims_workflow.contracts import AnalysisResult, DraftResult, IntakeResult, ReportRecheck, SearchResult
from claims_workflow.deepseek_analysis import INSTRUCTIONS, DeepSeekAnalysisPolicy, build_analysis_request
from claims_workflow.demo import DemoWorkers, demo_input
from claims_workflow.frontend_react import ToolCall
from claims_workflow.frontend_tools import ToolContext
from claims_workflow.graph import build_workflow


def action(name, **arguments):
    return ToolCall(name=name, arguments=arguments)


def finding(text, citations=()):
    return {"text": text, "citations": list(citations)}


QUESTION = action(
    "ask_user", issue_id="permit", text="未取得的是建设工程规划许可证还是施工许可证？",
    options=[{"answer": "规划许可证", "effect": "检查合同效力和补办节点"},
             {"answer": "施工许可证", "effect": "检查开工条件和停工原因"}],
)


def issue(issue_id, phase, text, cited):
    return action("submit_issue", issue_id=issue_id, title=text, phase=phase,
                  employer_position=finding("尚无发包方陈述。"),
                  contractor_position=finding(text, [cited]),
                  facts=[dict(finding(text, [cited]), status="单方陈述")],
                  parties=[{"party": party, "obligation": finding("需核对合同及法源"),
                            "responsibility": "待核", "conduct_and_causation": finding("待查")}
                           for party in ("发包人", "承包人")],
                  rights=[], exceptions=[], exception_review="目前未定位到合同限制，例外待核。",
                  counter_arguments=[finding("对方可能主张停工有其他原因。")], evidence_gaps=[])


class Workers(DemoWorkers):
    def intake(self, claim):
        return IntakeResult(search_terms=("证件欠缺", "停工"))

    def retrieve_cases(self, task):
        if task.follow_up:
            assert task.case_library_version == "v1"
        return SearchResult(status="ok", library_version="v1",
                            source_refs=("supplement-case" if task.follow_up else "initial-case",))

    def analyze(self, task):
        raise AssertionError("必须使用新分析智能体")


class AnalysisTests(unittest.TestCase):
    def test_catalog_and_fact_based_allocation_without_speculative_exception(self):
        from claims_workflow.contracts import AnalysisTask, SearchTask
        from claims_workflow.tools.frontend_tools import ToolFailure
        from claims_workflow.tools.analysis_evidence import collect_evidence
        from claims_workflow.agent.analysis_agent import validate_issue
        from claims_workflow.analysis_contracts import IssueAnalysis
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            claim = demo_input().model_copy(update={"matter_id": uuid4().hex, "statement": "发包人未交场，施工延误。"})
            ctx = ToolContext(claim, root, root / claim.matter_id / "artifacts")
            name = "交场延误"
            report = {"snapshot_ref": "snap", "candidate_ref": "pool", "issues": [{"issue": name,
                "queries": [name], "hits": [{"clause_id": "a", "relevance": "direct"},
                                           {"clause_id": "b", "relevance": "supporting"}]}],
                "clauses": [{"clause_id": k, "number": k, "document_name": "合同", "path": ["专用"],
                             "text": text} for k, text in (("a", "仅顺延工期。"), ("b", "书面通知。"))]}
            case = ctx.save("case-search", {"library_version": "v", "cases": [{"docket": "测试案", "case_id": "001",
                "issues": {name: [{"slice_id": "001-A", "event": "发包人延期交场。", "responsibility": "交场责任",
                                   "related_laws": "《测试法》第一条", "summary": "由发包方负责。"}]}}]})
            task = AnalysisTask(search=SearchTask(claim=claim, intake=IntakeResult(search_terms=(name,))),
                cases=SearchResult(status="ok", detail_refs=(case,)), follow_up_used=False,
                clauses=SearchResult(status="ok", detail_refs=(ctx.save("clause-search", report),)))
            evidence, _ = collect_evidence(task, ctx)
            def cite(ref):
                return {"ref": ref, "quote": evidence[ref].text}
            def policy(*, tools, inputs):
                group = inputs["issue_catalog"][name]
                self.assertEqual(len(group["supporting"]), 1)
                refs = group["cases"][0]["refs"]
                fact = cite(inputs["initial_material"][0]["ref"])
                event = cite(refs["event"][0])
                clause = cite(group["direct"][0]["ref"])
                if not inputs["observations"]:
                    return action("read_evidence_batch", refs=[event["ref"], clause["ref"], event["ref"], "invalid"])
                self.assertEqual(inputs["observations"][-1]["result"]["unavailable"], ["invalid"])
                pages = inputs["observations"][-1]["result"]["items"]
                self.assertEqual([page["text"] for page in pages], [event["quote"], clause["quote"]])
                payload = issue("handover", "施工经过", name, fact).arguments
                payload["counter_arguments"] = []
                payload["parties"][0].update(responsibility="主要", obligation=finding("交场义务", [event]),
                                            conduct_and_causation=finding("据陈述，迟延交场导致延误", [fact]))
                def validate():
                    validate_issue(IssueAnalysis.model_validate_json(json.dumps(payload)), evidence)
                validate()
                payload["exceptions"] = [{"right": "备选", "path": "条件性讨论",
                    "contract_barrier": finding("限制", [clause]), "legal_basis": finding("线索", [cite(refs["related_laws"])]),
                    "comparable_cases": [event], "conditions": [{"text": "存在延误", "status": "待核"}]}]
                with self.assertRaises(ToolFailure):
                    validate()
                payload["exceptions"][0]["conditions"][0]["citations"] = [fact]
                validate()
                payload["exceptions"][0]["comparable_cases"] = []
                with self.assertRaises(ToolFailure):
                    validate()
                return action("request_retrieval", target="clauses", issue_id="handover", clause_issue=name,
                              query="场地移交期限")
            result, _ = AnalysisAgent(root, policy).run(task, None)
            self.assertEqual(result.follow_up.clause_issue, name)
            report["issues"][0]["hits"][0]["relevance"] = "supporting"
            updated = task.model_copy(update={"clauses": SearchResult(status="ok",
                detail_refs=(ctx.save("clause-search", report),))})
            self.assertEqual(set(evidence), set(collect_evidence(updated, ctx)[0]))

    def test_report_recheck_reopens_one_issue_and_returns_to_generation(self):
        claim = demo_input().model_copy(update={"matter_id": uuid4().hex})
        calls = []

        def policy(*, tools, inputs):
            if inputs["stale_issues"]:
                self.assertEqual(inputs["stale_issues"], ["work"])
                self.assertEqual(inputs["observations"][-1]["tool"], "report_recheck")
            elif inputs["submitted_issues"]:
                self.assertIn("right_catalog", inputs)
                return action("complete_analysis", assessment={"overview": "按停工令核查实际影响。"})
            row = inputs["initial_material"][0]
            return issue("work", "施工经过", "按条件核查停工", {"ref": row["ref"], "quote": "停工令"})

        def generate(task):
            ctx = ToolContext(claim, Path(tmp), Path(tmp) / claim.matter_id / "artifacts")
            payload = ctx.load(task.analysis.analysis_ref, "analysis")
            self.assertEqual(payload["assessment"]["overview"], "按停工令核查实际影响。")
            calls.append(task.allow_recheck)
            return DraftResult(draft_ref="fixture.md", recheck=ReportRecheck(
                issue_id="work", conflict="事由只提到停工", impact="不宜给出无条件费用建议") if task.allow_recheck else None)

        with TemporaryDirectory() as tmp, SqliteSaver.from_conn_string(":memory:") as saver:
            graph = build_workflow(Workers(), saver, analysis_agent=AnalysisAgent(Path(tmp), policy, max_steps=2), report_generator=generate)
            state = graph.invoke({"claim": claim.model_dump_json()}, {"configurable": {"thread_id": claim.matter_id}})
        self.assertEqual(calls, [True, False])
        self.assertEqual(state["outcome"], "draft_ready")
        self.assertIsNone(state["report_recheck"])
    def run_branch(self, data, answer):
        claim = demo_input().model_copy(update={"matter_id": uuid4().hex, "statement": "证件未办，工程停工。"})
        config = {"configurable": {"thread_id": claim.matter_id}, "recursion_limit": 100}
        calls = []

        def policy(*, tools, inputs):
            calls.append(inputs)
            count = len(calls)
            if count == 1:
                row = inputs["initial_material"][0]
                return issue("suspension", "施工经过", "工程停工", {"ref": row["ref"], "quote": "工程停工"})
            if count == 2:
                return QUESTION
            if count == 3:
                return action("request_retrieval", issue_id="permit", target="cases", query=answer)
            if count == 4:
                return action("request_retrieval", issue_id="permit", target="clauses", query="办理开工手续")
            if count == 5:
                self.assertEqual(len(inputs["follow_up_results"]), 2)
                row = next(row for row in inputs["initial_material"] if row["kind"] == "answer")
                return issue("permit", "缔约背景", f"已答复：{answer}", {"ref": row["ref"], "quote": answer})
            return action("complete_analysis", assessment={"overview": "根据答复分别核查许可和停工。"})

        path = str(data / "checkpoints.sqlite")
        agent = AnalysisAgent(data, policy)
        with SqliteSaver.from_conn_string(path) as saver:
            graph = build_workflow(Workers(), saver, analysis_agent=agent, analysis_only=True)
            paused = graph.invoke({"claim": claim.model_dump_json()}, config)
            pending = paused["__interrupt__"][0].value
            self.assertEqual(pending["issue_id"], "permit")
            self.assertIn("suspension", paused["analysis_progress"])
        with SqliteSaver.from_conn_string(path) as saver:
            graph = build_workflow(Workers(), saver, analysis_agent=agent, analysis_only=True)
            reply = {"text": answer, **{key: pending[key] for key in ("issue_id", "question_id", "revision_id")}}
            stale = graph.invoke(Command(resume={**reply, "question_id": "another-question"}), config)
            self.assertIn("不匹配", stale["__interrupt__"][0].value["error"])
            self.assertEqual(len(calls), 2)
            state = graph.invoke(Command(resume=reply), config)
            self.assertEqual(state["outcome"], "analysis_ready")
        artifact = AnalysisResult.model_validate_json(state["analysis"])
        context = ToolContext(claim, data, data / claim.matter_id / "artifacts")
        report = context.load(artifact.analysis_ref, "analysis")
        self.assertEqual([row["issue_id"] for row in report["issues"]], ["permit", "suspension"])
        self.assertIn(answer, report["issues"][0]["title"])
        self.assertEqual(report["issues"][1]["title"], "工程停工")
        self.assertEqual(SearchResult.model_validate_json(state["cases"]).source_refs, ("initial-case", "supplement-case"))

    def test_reopen_sqlite_and_update_only_affected_issue_after_two_followups(self):
        with TemporaryDirectory() as directory:
            for answer in ("规划许可证", "施工许可证"):
                self.run_branch(Path(directory), answer)

    def test_reject_wrong_citation_and_report_budget_exhaustion(self):
        claim = demo_input().model_copy(update={"matter_id": uuid4().hex})
        with TemporaryDirectory() as directory, SqliteSaver.from_conn_string(":memory:") as saver:
            def policy(*, inputs, tools):
                if inputs["observations"]:
                    self.assertEqual(inputs["observations"][0]["error"], "invalid_citation")
                    return action("complete_analysis")
                return issue("unsupported", "施工经过", "停工", {"ref": "invented", "quote": "无"})

            graph = build_workflow(Workers(), saver,
                                   analysis_agent=AnalysisAgent(Path(directory), policy, max_steps=2),
                                   analysis_only=True)
            state = graph.invoke({"claim": claim.model_dump_json()}, {"configurable": {"thread_id": claim.matter_id}})
            self.assertEqual(state["outcome"], "analysis_with_gaps")
            self.assertTrue(any("调用上限" in gap for gap in state["warnings"]))

    def test_refreshed_issue_can_cover_event_by_id(self):
        from claims_workflow.agent.analysis_agent import AnalysisProgress
        from claims_workflow.contracts import SearchTask, AnalysisTask
        with TemporaryDirectory() as directory:
            root = Path(directory)
            claim = demo_input().model_copy(update={"matter_id": uuid4().hex})
            ctx = ToolContext(claim, root, root / claim.matter_id / "artifacts")
            ref = ctx.save("matter", {"event_responsibilities": [
                {"event_keyword": "停工", "event_id": "ev1"}]})
            task = AnalysisTask(search=SearchTask(claim=claim, intake=IntakeResult(matter_ref=ref, search_terms=())),
                                cases=SearchResult(status="ok"), clauses=SearchResult(status="ok"), follow_up_used=False)
            saved = AnalysisProgress(stale_issues=("停工",), refreshed={"停工": ()}).model_dump_json()
            def run(*, tools, inputs):
                if not inputs["observations"]:
                    return issue("work", "施工经过", "按条件停工", {"ref": inputs["initial_material"][0]["ref"], "quote": "停工令"})
                return action("complete_analysis", assessment={"overview": "停工"}, coverage={"ev1": "work"})
            result, _ = AnalysisAgent(root, run, max_steps=2).run(task, saved)
            self.assertFalse(result.incomplete)
            self.assertEqual(ctx.load(result.analysis_ref, "analysis")["event_issues"], {"ev1": "work"})

    def test_coverage_and_assessment_before_finish(self):
        from claims_workflow.contracts import SearchTask, AnalysisTask
        with TemporaryDirectory() as directory:
            root = Path(directory)
            claim = demo_input().model_copy(update={"matter_id": uuid4().hex})
            ctx = ToolContext(claim, root, root / claim.matter_id / "artifacts")
            ref = ctx.save("matter", {"event_responsibilities": [
                {"event_keyword": name} for name in ("停工", "复工")]})
            task = AnalysisTask(search=SearchTask(claim=claim, intake=IntakeResult(matter_ref=ref, search_terms=())),
                                cases=SearchResult(status="ok"), clauses=SearchResult(status="ok"), follow_up_used=False)
            def run(*, tools, inputs):
                obs = inputs["observations"]
                if not obs:
                    return issue("work", "施工经过", "停工", {"ref": inputs["initial_material"][0]["ref"], "quote": "停工令"})
                if len(obs) == 1:
                    return action("complete_analysis")
                if len(obs) == 2:
                    self.assertEqual(obs[-1]["error"], "invalid_arguments")
                    return action("complete_analysis", assessment={"overview": "停工"})
                self.assertEqual(obs[-1]["error"], "incomplete_coverage")
                return action("complete_analysis", assessment={"overview": "合并核对"}, coverage={"复工": "work"})
            result, _ = AnalysisAgent(root, run, max_steps=4).run(task, None)
            self.assertFalse(result.incomplete)
            self.assertEqual(ctx.load(result.analysis_ref, "analysis")["coverage"], {"停工":"work", "复工":"work"})

    def test_model_function_call_adapter(self):
        tools = {"read_evidence": {"description": "查切片", "parameters": {"type": "object"}}}
        inputs = {"statement": "合同事由", "replies": [{"text": "补充事由"}]}
        offline_request = build_analysis_request(tools=tools, inputs=inputs)
        self.assertEqual(offline_request["messages"][0], {"role": "system", "content": INSTRUCTIONS})
        self.assertEqual(json.loads(offline_request["messages"][1]["content"]), inputs)

        def response(request):
            self.assertEqual(request.headers["authorization"], "Bearer test")
            sent = json.loads(request.content)
            self.assertEqual({key: sent[key] for key in offline_request}, offline_request)
            return httpx.Response(200, json={"choices": [{
                "finish_reason": "tool_calls", "message": {"tool_calls": [{"function": {
                    "name": "read_evidence", "arguments": '{"ref":"case-ref"}',
                }}]},
            }]})

        with httpx.Client(transport=httpx.MockTransport(response)) as client:
            policy = DeepSeekAnalysisPolicy(client, "test")
            result = policy(tools=tools, inputs=inputs)
        self.assertEqual(result, action("read_evidence", ref="case-ref"))

    def test_generation_receives_the_saved_structured_artifact(self):
        claim = demo_input().model_copy(update={"matter_id": uuid4().hex})
        with TemporaryDirectory() as directory, SqliteSaver.from_conn_string(":memory:") as saver:
            data = Path(directory)
            received = []

            class GeneratingWorkers(Workers):
                def generate(self, task):
                    context = ToolContext(claim, data, data / claim.matter_id / "artifacts")
                    received.append(context.load(task.analysis.analysis_ref, "analysis"))
                    return super().generate(task)

            def policy(*, inputs, tools):
                if inputs["submitted_issues"]:
                    return action("complete_analysis", assessment={"overview": "按停工令核对履约情况。"})
                row = inputs["initial_material"][0]
                return issue("suspension", "施工经过", "停工", {"ref": row["ref"], "quote": "停工令"})

            graph = build_workflow(GeneratingWorkers(), saver, analysis_agent=AnalysisAgent(data, policy))
            state = graph.invoke({"claim": claim.model_dump_json()}, {"configurable": {"thread_id": claim.matter_id}})
            self.assertEqual(state["outcome"], "draft_ready")
            self.assertEqual(received[0]["issues"][0]["issue_id"], "suspension")
