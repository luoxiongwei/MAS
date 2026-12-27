import json
import unittest
from claims_workflow.tools.context_views import enabled
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx
from langgraph.checkpoint.memory import InMemorySaver

from claims_workflow.analysis_evidence import collect_evidence
from claims_workflow.analysis_agent import validate_issue
from claims_workflow.analysis_contracts import Citation
from claims_workflow.agent.frontend_react import ToolCall
from claims_workflow.contracts import AnalysisResult, AnalysisTask, DraftResult, IntakeResult, SearchResult, SearchTask
from claims_workflow.demo import DemoWorkers, demo_input
from claims_workflow.deepseek_report import DeepSeekReportPolicy, INSTRUCTIONS
from claims_workflow.frontend_tools import ToolContext, ToolFailure
from claims_workflow.graph import build_workflow
from claims_workflow.report_agent import ReportGenerator, load_issue
from claims_workflow.report_contracts import ActionPlan, ReportAction, ReportSource
from claims_workflow.tools.delivery import amount_basis


class ReportTests(unittest.TestCase):
    def test_paths_require_complete_and_disjoint_rights(self):
        from claims_workflow.analysis_contracts import Assessment, LegalPath
        one = LegalPath(title="履行", premise="能继续施工", rights=("a",))
        two = LegalPath(title="解除", premise="解除条件具备", rights=("b",))
        assessment = Assessment(overview="工程暂停", paths=(one, two), comparison="按能否复工区分。")
        assessment.check({"a", "b"})
        Assessment(overview="仅有一个争点").check({"a"})
        for invalid in ({"primary_path": "不存在"}, {"comparison": ""}, {"paths": (one,)},
                        {"paths": (one, two.model_copy(update={"rights": ("a", "b")}))}):
            with self.assertRaises(ValueError):
                assessment.model_copy(update=invalid).check({"a", "b"})

    def test_numbered_parts_do_not_cut_sentences(self):
        from claims_workflow.tools.report_markdown import numbered_parts
        self.assertEqual(numbered_parts("标题\n（1）首句。\n续句。\n(2)次项。"),
                         {1: "（1）首句。\n续句。", 2: "(2)次项。"})
        self.assertEqual(numbered_parts("按（1）及（2）执行。"), {})

    def test_claim_edit_preserves_scope_and_rejects_lost_ids_or_numbers(self):
        from claims_workflow.agent.report_agent import EditClaims, edit_claims
        from claims_workflow.report_contracts import ClaimAmount, ReportDelivery
        from claims_workflow.analysis_contracts import ClaimItem
        from claims_workflow.tools.delivery import formula_rows
        self.assertEqual(formula_rows(ClaimItem(name="人员停工窝工费", conditions="仅人员")), [])
        amount = ClaimAmount(item_id="a", name="运输改线费用", reason="路线改变", basis=(),
                             formula="", variables=(), right_ids=(), conditions=("限额外支出",))
        delivery = ReportDelivery(amounts=(amount,), actions=(), litigation_rights=())
        group = dict(ids=["a"], name=amount.name, reason=amount.reason, formula="改线支出减原路线支出")
        def apply(**change):
            return edit_claims(delivery, EditClaims.model_validate_json(json.dumps({"groups": [{**group, **change}]})))
        self.assertEqual(apply().amounts[0].formula, group["formula"])
        self.assertEqual(apply().amounts[0].conditions, amount.conditions)
        for change in (dict(ids=["a", "a"]), dict(ids=["b"]), dict(formula="支出乘以3")):
            with self.assertRaises(ValueError):
                apply(**change)

    def test_amounts_keep_case_citations_with_qualified_direct_basis(self):
        sources = {kind: ReportSource(kind=kind, label=kind, locator={}) for kind in ("case", "clause")}
        case = Citation(ref="case", quote="切片比较了相似争点。")
        contract = Citation(ref="clause", quote="按合同时间支付工程款。")
        for name, clause_quote in (("逾期付款利息", "按照约定利率计息。"),
                                ("被不当扣减的款项", "主张抵销须通知对方。")):
            with self.subTest(name=name):
                specific = Citation(ref="clause", quote=clause_quote)
                self.assertEqual(amount_basis(name, (case, contract), sources), ())
                self.assertEqual(amount_basis(name, (case, contract, specific), sources), (specific, case))

    def test_reject_standalone_law_source(self):
        from claims_workflow.tools.analysis_evidence import Evidence
        for model, extra in ((Evidence, {"text": "旧摘要"}), (ReportSource, {})):
            with self.assertRaises(ValueError):
                model(kind="law", label="旧摘要", locator={}, **extra)

    def test_action_plan_adapter_uses_scoped_prompt_and_schema(self):
        def mock(request):
            payload = json.loads(request.content)
            self.assertEqual(payload["messages"][0]["content"], INSTRUCTIONS)
            self.assertEqual(payload["tools"][0]["function"]["name"], "submit_action_plan")
            return httpx.Response(200, json={"choices": [{
                "finish_reason": "tool_calls", "message": {"tool_calls": [{"function": {
                    "name": "submit_action_plan", "arguments": '{"actions":[]}',
                }}]},
            }]})

        with httpx.Client(transport=httpx.MockTransport(mock)) as client:
            self.assertEqual(DeepSeekReportPolicy(client, "test")({"issues": []}), ActionPlan(actions=()))

    def test_graph_reports_missing_strategy_and_keeps_single_document(self):
        with TemporaryDirectory() as directory:
            data = Path(directory)
            claim = demo_input().model_copy(update={"matter_id": uuid4().hex, "statement": "承包人主张未收到进度款。"})
            context = ToolContext(claim, data, data / claim.matter_id / "artifacts")
            clause = {
                "clause_id": "clause-12", "path": ["专用条款"], "number": "12.4",
                "text": "12.4.1 支付安排\n发包人依审定的支付申请支\n付进度款。每次付款前承包人应开具发票。", "source": [{"page": 8}],
                "document_name": "合同.pdf",
            }
            detail = context.save("clause-search", {"issues": [], "clauses": [clause]})
            follow_up = context.save("clause-search", {
                "issues": [{"issue": "进度款", "hits": [{"clause_id": "clause-12"}]}], "clauses": [clause],
            })
            clauses = SearchResult(status="ok", detail_refs=(detail, follow_up))
            cases = SearchResult(status="ok")
            intake = IntakeResult(search_terms=("进度款",))
            catalog, _ = collect_evidence(AnalysisTask(search=SearchTask(claim=claim, intake=intake),
                                            cases=cases, clauses=clauses, follow_up_used=False), context)
            ref, second_ref = (key for key, value in catalog.items() if value.kind == "clause")
            citation = {"ref": ref, "quote": "依审定的支付申请"}
            second_excerpt = {"ref": second_ref, "quote": "承包人应开具发票"}
            issue = {
                "issue_id": "payment", "title": "期款", "phase": "施工经过",
                "employer_position": {"text": "暂无书面答复"},
                "contractor_position": {"text": "承包人主张到期未付"},
                "facts": [{"text": "到期日待核", "status": "待核"}],
                "parties": [{"party": party, "obligation": {"text": "付款条件待核"},
                             "responsibility": "待核", "conduct_and_causation": {"text": "待核"}}
                            for party in ("发包人", "承包人")],
                "rights": [{"text": "内部备选：审定属实再提付款", "status": "合同直接主张",
                            "citations": [citation, {"ref": second_ref, "quote": "支付进度款"}, second_excerpt],
                            "items": [{"name": "进度款及逾期付款利息", "conditions": "审定到期"}]}],
                "exceptions": [], "exception_review": "无已查明例外",
                "counter_arguments": [{"text": "内部抗辩标记"}],
                "decision_notes": [{"stage": "请求与条件", "text": "签审决定付款审查范围。", "citations": [citation]}],
                "evidence_gaps": ["进度款付款账目"],
            }
            from claims_workflow.agent.report_agent import build_request, review_delivery
            from claims_workflow.tools.delivery import build_delivery
            from claims_workflow.report_contracts import ClaimReport
            limited = load_issue({**issue, "rights": [{**issue["rights"][0], "status": "受合同限制"}]})
            sources = {key: ReportSource(kind="clause", label="进度款", locator={}) for key in (ref, second_ref)}
            request = build_request(limited, 1, limited.rights[0], sources)
            report = ClaimReport(matter_id="m", revision_id="r", analysis_ref="test", issues=(limited,),
                                 requests=(request,), actions=(), sources=sources, gaps=())
            delivery = build_delivery(report)
            self.assertFalse(delivery.amounts)
            self.assertEqual({row.right_id for row in delivery.options}, {request.request_id})
            self.assertEqual(review_delivery(report, delivery, "承包人")["retained"], 1)
            self.assertEqual(review_delivery(report, delivery.model_copy(update={"litigation_rights": ()}),
                                             "承包人")["missing"], [request.request_id])
            invalid = {**issue, "issue_id": "unsupported", "rights": [
                {**issue["rights"][0], "citations": [{**citation, "quote": "不存在的编造引文"}]}]}
            valid_original_quote = {**issue, "facts": [
                {"text": "模拟答复称款项已经审定", "status": "单方陈述", "citations": [citation]}]}
            with self.assertRaisesRegex(ToolFailure, "补充答复"):
                validate_issue(load_issue(valid_original_quote), catalog)
            date_conflict = {**issue, "rights": [{**issue["rights"][0], "conditions": [{
                "text": "10月15日申请早于假定9月29日截止日。", "status": "待核", "citations": [citation]
            }]}]}
            with self.assertRaisesRegex(ToolFailure, "月日顺序"):
                validate_issue(load_issue(date_conflict), catalog)
            analysis_ref = context.save("analysis", {"revision_id": claim.revision_id, "issues": [issue, invalid]})

            class Workers(DemoWorkers):
                def intake(self, unused):
                    return intake

                def retrieve_cases(self, unused):
                    return cases

                def retrieve_clauses(self, unused):
                    return clauses

                def analyze(self, unused):
                    return AnalysisResult(analysis_ref=analysis_ref)

                def generate(self, unused):
                    raise AssertionError("总控应使用新的报告生成节点")

            def policy(inputs):
                self.assertEqual(inputs["gaps_by_issue"], {"payment": ("进度款付款账目",)})
                self.assertEqual(inputs["issues"][0]["decision_notes"][0]["stage"], "请求与条件")
                return ActionPlan(actions=(ReportAction(
                    issue_id="payment", gap="进度款付款账目", purpose="证据", owner="商务负责人",
                    trigger="核对期款时", action="内部行动标记", record="对账单"),))

            def review(*, tools, inputs):
                self.assertNotIn("request_analysis_recheck", tools)
                self.assertEqual(inputs["draft"]["options"][0]["name"], "逾期付款利息")
                if "inspect_analysis" in tools:
                    return ToolCall(name="inspect_analysis", arguments={"issue_id": "payment"})
                edits = [d for d in inputs["decisions"] if d["action"] != "inspect_analysis"]
                if enabled("report") and not edits:
                    self.assertEqual(inputs["expanded_issue"]["issue_id"], "payment")
                else:
                    self.assertNotIn("expanded_issue", inputs)
                if len(edits) == 1:
                    amount = inputs["draft"]["amounts"][0]
                    return ToolCall(name="edit_claims", arguments={"groups": [{"ids": [amount["item_id"]],
                                    "name": amount["name"], "reason": "审定后到期未付的进度款。"}]})
                if edits:
                    return ToolCall(name="finish_report", arguments={"reason": "已补充行动建议",
                        "sections": [{"title": "审定价款争议", "reason": "审定后到期未付的进度款。",
                                      "ids": [inputs["draft"]["amounts"][0]["item_id"]]}]})
                revised = policy(inputs).actions[0].model_copy(update={"action": "先区分签审争议与拟扣款。"})
                return ToolCall(name="revise_actions", arguments={"reason": "明确处理方向", "issue_id": "payment",
                                                                 "actions": [revised.model_dump(mode="json")]})

            graph = build_workflow(Workers(), InMemorySaver(), report_generator=ReportGenerator(data, policy, review))
            state = graph.invoke({"claim": claim.model_dump_json()}, {"configurable": {"thread_id": claim.matter_id}})
            self.assertEqual(state["outcome"], "draft_incomplete")
            draft = DraftResult.model_validate_json(state["draft"])
            report = context.load(draft.report_ref, "claim-report")
            self.assertEqual(report["requests"][0]["basis"], "合同依据已定位")
            self.assertEqual(report["requests"][0]["readiness"], "条件待核")
            self.assertEqual([row["issue_id"] for row in report["issues"]], ["payment"])
            self.assertTrue(any("unsupported" in gap for gap in state["warnings"]))
            self.assertEqual(Path(draft.draft_ref).suffix, ".md")
            content = Path(draft.draft_ref).read_text(encoding="utf-8")
            for heading in ("一、索赔报告", "二、行动策略", "三、权利说明"):
                self.assertEqual(content.count(heading), 1)
            self.assertIn("依审定的支付申请", content)
            self.assertEqual(content.count("专用条款 12.4.1。发包人依审定的支付申请支付进度款。"), 1)
            self.assertEqual(content.count("每次付款前承包人应开具发票。"), 1)
            self.assertNotRegex(content, r"\b(?:B\d+\.\d+|[MQA]\d+)\b")
            self.assertIn("先区分签审争议与拟扣款", content)
            self.assertIn("审定后到期未付的进度款。", content)
            self.assertIn("### 审定价款争议", content)
            self.assertNotIn("合同无效 ·", content)
            self.assertNotIn("计算方式", content)
            self.assertIn("可进一步核查的备选项目", content)
            self.assertIn("逾期付款利息", content)
            self.assertEqual([x["action"] for x in report["review_decisions"]],
                             (["inspect_analysis"] if enabled("report") else []) + ["revise_actions", "edit_claims", "finish_report"])
            self.assertFalse(draft.dispute_ref)
            self.assertFalse(any("减损策略" in issue for issue in draft.delivery_issues))
