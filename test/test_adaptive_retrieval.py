import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx

from claims_workflow.agent.adaptive_retrieval import AdaptiveRetrievalAgent
from claims_workflow.prompts.retrieval import CASE_INSTRUCTIONS, CLAUSE_INSTRUCTIONS
from claims_workflow.agent.deepseek_analysis import DeepSeekAnalysisPolicy
from claims_workflow.agent.frontend_react import ToolCall
from claims_workflow.contracts import IntakeResult, SearchResult, SearchTask
from claims_workflow.tools.frontend_tools import ToolContext
from claims_workflow.workflow.demo import demo_input


class AdaptiveRetrievalTests(unittest.TestCase):
    def test_both_agents_read_results_before_choosing_a_targeted_search(self):
        for kind, instructions, query, version in (
            ("clause-search", CLAUSE_INSTRUCTIONS, "进度款支付申请审定后的付款期限", None),
            ("case-search", CASE_INSTRUCTIONS, "维修费不当扣减", "pinned"),
        ):
            with self.subTest(kind=kind), TemporaryDirectory() as tmp:
                root = Path(tmp)
                claim = demo_input().model_copy(update={"matter_id": uuid4().hex})
                context = ToolContext(claim, root, root / claim.matter_id / "artifacts")
                ref = context.save(kind, {
                    "issues": [{"issue": "付款", "hits": [{"clause_id": "initial", "relevance": "direct"}],
                                "queries": ["付款"], "query_evidence": {"付款": ["initial"]}}],
                    "clauses": [{"clause_id": "initial", "number": "12.4.1", "contract_part": "special",
                                 "path": ["专用合同条款", "12.4.1 付款周期"], "text": "经审定后支付进度款。"}],
                    "cases": [{"case_id": "001", "issues": {"维修": []}}],
                })
                calls = []

                def retrieve(task):
                    calls.append(task)
                    return SearchResult(status="ok", source_refs=("extra" if task.follow_up else "initial",),
                                        detail_refs=(ref,), library_version=version)

                def handler(request):
                    messages = json.loads(request.content)["messages"]
                    self.assertEqual(messages[0]["content"], instructions)
                    payload = json.loads(messages[1]["content"])
                    self.assertTrue(payload["attempts"][0]["result"]["coverage"])
                    if kind == "clause-search":
                        if not payload["observations"]:
                            candidate = payload["attempts"][0]["result"]["coverage"][0]["candidates"][0]
                            name, args = "read_clause", {"clause_id": candidate["clause_id"]}
                        elif len(payload["attempts"]) == 1:
                            self.assertIn("经审定后支付进度款", payload["observations"][0]["text"])
                            name, args = "search_again", {"query": query, "reason": "付款规则缺少起算点",
                                                         "issue": "付款", "missing_condition": "审定后的付款期限"}
                        else:
                            self.assertEqual(payload["attempts"][-1]["query"], query)
                            name, args = "finish_search", {"reason": "保留已经核对的付款规则", "covered_issues": ["付款"],
                                                           "remaining_gaps": [{"issue": "付款", "missing": "是否已审定",
                                                                               "kind": "事实或材料"}]}
                    elif len(payload["attempts"]) == 1:
                        name, args = "search_again", {"query": query, "reason": "对应证据不足"}
                    else:
                        self.assertEqual(payload["attempts"][-1]["query"], query)
                        name, args = "finish_search", {"reason": "已取得补查结果"}
                    return httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls", "message": {
                        "tool_calls": [{"function": {"name": name, "arguments": json.dumps(args)}}],
                    }}]})

                with httpx.Client(transport=httpx.MockTransport(handler)) as client:
                    policy = DeepSeekAnalysisPolicy(client, "test", instructions=instructions, max_tokens=512)
                    result = AdaptiveRetrievalAgent(root, kind, retrieve, policy)(SearchTask(
                        claim=claim, intake=IntakeResult(search_terms=("付款",))))
                self.assertEqual(result.source_refs, ("initial", "extra"))
                self.assertEqual(calls[1].case_library_version, version)
                review = context.load(result.review_refs[0], "retrieval-review")
                self.assertEqual(review["decisions"][-1]["action"], "finish_search")
                if kind == "clause-search":
                    self.assertEqual([step["action"] for step in review["decisions"]],
                                     ["read_clause", "search_again", "finish_search"])
                    self.assertEqual(calls[1].prior_clause_refs, ("initial",))
                    self.assertIn("是否已审定", result.gaps[0])
                    self.assertNotIn("text", review["observations"][0])

    def test_full_replaceable_delivery_can_still_search(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            claim = demo_input().model_copy(update={"matter_id": uuid4().hex})
            context = ToolContext(claim, root, root / claim.matter_id / "artifacts")
            refs = []
            def retrieve(task):
                if refs:
                    self.assertEqual(task.prior_clause_detail_refs, tuple(refs))
                    self.assertEqual(task.clause_follow_up_issue, "付款")
                ref = context.save("clause-search", {"issues": [{"issue": "付款", "hits": []}],
                                                     "clauses": [], "query": task.follow_up})
                refs.append(ref)
                ids = tuple(str(i) for i in range(23)) + (("new" if task.follow_up else "old"),)
                return SearchResult(status="ok", detail_refs=(ref,), source_refs=ids, clause_delivery_consolidated=True)

            def policy(*, tools, inputs):
                if len(refs) == 1:
                    self.assertIn("search_again", tools)
                    self.assertEqual(inputs["remaining_new_clauses"], 0)
                    return ToolCall(name="search_again", arguments={"issue": "付款", "query": "进度款审批期限",
                                    "reason": "确认付款条件", "missing_condition": "审批期限"})
                return ToolCall(name="finish_search", arguments={"reason": "已检查", "covered_issues": [],
                                                                 "remaining_gaps": []})

            result = AdaptiveRetrievalAgent(root, "clause-search", retrieve, policy)(
                SearchTask(claim=claim, intake=IntakeResult(search_terms=("付款",))))
            self.assertTrue(result.clause_delivery_consolidated)
            self.assertEqual(result.detail_refs, (refs[1],))
            self.assertEqual(len(result.source_refs), 24)
            self.assertNotIn("old", result.source_refs)

    def test_clause_agent_stops_for_fact_gap_when_delivery_is_full(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            claim = demo_input().model_copy(update={"matter_id": uuid4().hex})
            context = ToolContext(claim, root, root / claim.matter_id / "artifacts")
            ref = context.save("clause-search", {"issues": [{"issue": "付款", "hits": []}], "clauses": []})
            calls = []

            def retrieve(task):
                calls.append(task)
                return SearchResult(status="ok", detail_refs=(ref,), source_refs=tuple(str(i) for i in range(24)))

            def policy(*, tools, inputs):
                self.assertNotIn("search_again", tools)
                self.assertEqual(inputs["remaining_new_clauses"], 0)
                if not inputs["observations"]:
                    return ToolCall(name="read_clause", arguments={"clause_id": "另一个项目"})
                self.assertIn("不在本轮", inputs["observations"][0]["error"])
                return ToolCall(name="finish_search", arguments={
                    "reason": "缺少证据所涉及的事实材料", "covered_issues": [],
                    "remaining_gaps": [{"issue": "付款", "missing": "本期申请审定状态未知", "kind": "事实或材料"}],
                })

            result = AdaptiveRetrievalAgent(root, "clause-search", retrieve, policy)(
                SearchTask(claim=claim, intake=IntakeResult(search_terms=("付款",))))
            self.assertEqual(len(calls), 1)
            self.assertEqual(result.status, "partial")
            self.assertIn("本期申请审定状态未知", result.gaps[0])

    def test_duplicate_query_and_changed_library_preserve_initial_hits(self):
        for new_version, expected in (("old", "重复"), ("changed", "不一致")):
            with self.subTest(new_version=new_version), TemporaryDirectory() as tmp:
                claim = demo_input().model_copy(update={"matter_id": uuid4().hex})
                task = SearchTask(claim=claim, intake=IntakeResult(search_terms=("维修",)),
                                  case_library_version="old")

                def retrieve(request):
                    return SearchResult(status="ok", source_refs=("first",) if not request.follow_up else ("extra",),
                                        library_version=new_version if request.follow_up else "old")

                def policy(**_):
                    return ToolCall(name="search_again", arguments={"query": "维修费抵扣", "reason": "检查扣减"})

                result = AdaptiveRetrievalAgent(Path(tmp), "case-search", retrieve, policy)(task)
                self.assertEqual(result.status, "partial")
                self.assertIn(expected, result.gaps[-1])
                self.assertEqual(result.source_refs, ("first", "extra") if new_version == "old" else ("first",))
