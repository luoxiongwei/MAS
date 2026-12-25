import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.memory import InMemorySaver

from claims_workflow.contracts import IntakeResult, RunInput
from claims_workflow.contract_chunks import build_contract_chunks
from claims_workflow.demo import DemoWorkers
from claims_workflow.frontend_react import Decision, ReActBudget, ToolCall, build_frontend_react
from claims_workflow.frontend_tools import Block, Parsed, ToolContext, ToolFailure, build_frontend_tools
from claims_workflow.graph import build_workflow


class FrontendTests(unittest.TestCase):
    config = {"configurable": {"thread_id": "frontend-test"}}

    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.claim = RunInput(project_id="project-1", matter_id=uuid4().hex, revision_id="1",
                              statement="工程在 11 月停工。", document_ids=(uuid4().hex,))
        self.context = ToolContext(self.claim, self.root / "intake", self.root / "artifacts")
        folder = self.context.intake_dir / self.claim.matter_id
        folder.mkdir(parents=True)
        (folder / f"{self.claim.document_ids[0]}.pdf").write_bytes(b"fixture")
        self.parse_calls = 0

    def parse(self, path, document_id):
        self.parse_calls += 1
        return Parsed(document_id=document_id, blocks=(
            Block(page=1, text="第一章 履约\n第一条 按第二条约定交付。"),
            Block(page=2, text="前款跨页续接。\n第二条 作业面交付。"),
        ))

    def call(self, name, **arguments):
        return Decision(action=ToolCall(name=name, arguments=arguments), tokens_used=10)

    def policy(self, *, observations, **_):
        by_tool = {item["tool"]: item["result"] for item in observations if item["status"] == "ok"}
        if "parse_document" not in by_tool:
            return self.call("parse_document", document_ids=self.claim.document_ids)
        if "split_clauses" not in by_tool:
            return self.call("split_clauses", ref=by_tool["parse_document"]["ref"],
                             contract_document_ids=self.claim.document_ids)
        if "link_references" not in by_tool:
            return self.call("link_references", ref=by_tool["split_clauses"]["ref"])
        if "extract_facts" not in by_tool:
            return self.call("extract_facts", facts=[{
                "section": "经过", "speaker": "承包方陈述", "quote": self.claim.statement, "summary": "工程停工",
            }], event_responsibilities=[])
        if "embed_and_index" not in by_tool:
            return self.call("embed_and_index", ref=by_tool["split_clauses"]["chunks_ref"])
        return Decision(action=IntakeResult(
            matter_ref=by_tool["extract_facts"]["ref"], contract_snapshot_ref=by_tool["embed_and_index"]["ref"],
            parsed_ref=by_tool["parse_document"]["ref"], clauses_ref=by_tool["split_clauses"]["ref"],
            chunks_ref=by_tool["split_clauses"]["chunks_ref"], links_ref=by_tool["link_references"]["ref"],
            search_terms=("停工",),
        ), tokens_used=10)

    def build(self, policy, **kwargs):
        return build_frontend_react(build_frontend_tools(self.parse, lambda *_: {"key": "test-index"}), policy,
                                    intake_dir=self.context.intake_dir, artifact_dir=self.context.artifact_dir,
                                    **kwargs)

    def test_mounted_workflow_transfers_only_frontend_output(self):
        frontend = self.build(self.policy)
        graph = build_workflow(DemoWorkers(), InMemorySaver(), frontend=frontend)
        state = graph.invoke({"claim": self.claim.model_dump_json()}, self.config)
        self.assertIn("analysis", state)
        self.assertIn("__interrupt__", state)
        self.assertNotIn("observations", state)
        result = IntakeResult.model_validate_json(state["intake"])
        clauses = self.context.load(result.clauses_ref, "clauses")
        self.assertEqual([source["page"] for source in clauses[1]["source"]], [1, 2])
        self.assertEqual(clauses[1]["parent"], 1)
        links = self.context.load(result.links_ref, "links")["links"]
        self.assertIn({"source": 2, "mention": "第二条", "candidates": [3]}, links)
        chunks = self.context.load(result.chunks_ref, "chunks")
        self.assertEqual(chunks["clauses_ref"], result.clauses_ref)
        snapshot = self.context.load(result.contract_snapshot_ref, "snapshot")
        self.assertEqual(snapshot["chunks_ref"], result.chunks_ref)

    def test_long_provision_keeps_subclause_and_cross_page_context(self):
        source_a, source_b = {"block": 1, "page": 2}, {"block": 2, "page": 3}
        clause_text = "第十二条 停工费用。" + "发包人承担合理费用。" * 8
        exception = "12.1 未及时书面通知的除外。"
        clauses = [
            {"document_id": "document", "ordinal": 1, "number": "第十二条", "parent": None,
             "level": 3, "lines": [clause_text], "source": [source_a]},
            {"document_id": "document", "ordinal": 2, "number": "12.1", "parent": 1,
             "level": 4, "lines": [exception], "source": [source_b]},
        ]
        packed = build_contract_chunks(clauses)
        self.assertEqual(len(packed["parents"]), 1)
        parent = packed["parents"][0]
        self.assertEqual(parent["text"], clause_text + "\n" + exception)
        self.assertEqual(parent["source"], [source_a, source_b])
        self.assertGreater(len(packed["children"]), 1)
        self.assertEqual([child["text"] for child in packed["children"]], [clause_text, exception])
        self.assertTrue(all(child["parent_id"] == parent["id"] for child in packed["children"]))
        self.assertIn("未及时书面通知的除外", packed["children"][-1]["text"])

    def test_checkpoint_resume_does_not_reparse_completed_step(self):
        def interrupted_policy(**inputs):
            if inputs["observations"]:
                raise RuntimeError("simulated process failure")
            return self.policy(**inputs)

        checkpoint = str(self.root / "react.sqlite3")
        with SqliteSaver.from_conn_string(checkpoint) as saver:
            with self.assertRaisesRegex(RuntimeError, "simulated process failure"):
                self.build(interrupted_policy, checkpointer=saver).invoke(
                    {"claim": self.claim.model_dump_json()}, self.config)
        with SqliteSaver.from_conn_string(checkpoint) as saver:
            result = self.build(self.policy, checkpointer=saver).invoke(None, self.config)
        self.assertTrue(IntakeResult.model_validate_json(result["intake"]).contract_snapshot_ref)
        self.assertEqual(self.parse_calls, 1)

    def test_new_revision_does_not_inherit_prior_actions(self):
        def front(*, observations, **kw):
            self.assertFalse(observations)
            return Decision(action=IntakeResult(search_terms=("停工",), gaps=("缺口",)), tokens_used=1)
        graph = build_frontend_react(build_frontend_tools(None), front, intake_dir=self.root,
                                     artifact_dir=self.root / "a", checkpointer=InMemorySaver())
        for rev in ("1", "2"):
            claim = self.claim.model_copy(update={"revision_id": rev})
            graph.invoke({"claim": claim.model_dump_json()}, self.config)
            self.assertEqual(graph.get_state(self.config).values["steps"], 1)

    def test_whitelist_budget_and_document_scope(self):
        def policy(**inputs):
            if inputs["observations"]:
                self.assertEqual(inputs["observations"][0]["code"], "tool_not_allowed")
                return self.call("parse_document", document_ids=self.claim.document_ids)
            return self.call("shell")

        graph = self.build(policy, budget=ReActBudget(steps=4, tokens=15))
        result = graph.invoke({"claim": self.claim.model_dump_json()})
        self.assertTrue(IntakeResult.model_validate_json(result["intake"]).gaps)
        self.assertEqual(self.parse_calls, 0)
        with self.assertRaisesRegex(ToolFailure, "不在本事项"):
            build_frontend_tools(self.parse).invoke("parse_document", {"document_ids": [uuid4().hex]}, self.context)

    def test_event_must_have_valid_source_and_partial_result_reports_gap(self):
        tools = build_frontend_tools(self.parse)
        quote = self.claim.statement
        arguments = {
            "facts": [{"section": "经过", "speaker": "承包方陈述", "quote": quote, "summary": "工程停工"}],
            "event_responsibilities": [{"event_keyword": "工程停工",
                "employer_responsibility_keyword": "复工条件保障责任", "contractor_obligation_keyword": "减损义务",
                "quote": quote, "reason": "停工事实提示核查复工条件及损失减轻措施。"}],
        }
        result = tools.invoke("extract_facts", arguments, self.context)
        self.assertEqual((result["event_count"], result["keyword_count"]), (1, 3))
        self.assertIn("未达到五组", result["gaps"][0])
        event = self.context.load(result["ref"], "matter")["event_responsibilities"][0]
        self.assertEqual(event["status"], "待核")
        self.assertEqual(quote[event["start"]:event["end"]], quote)
        arguments["event_responsibilities"][0]["quote"] = "没有出现在原文的假引句"
        with self.assertRaisesRegex(ToolFailure, "引用必须逐字"):
            tools.invoke("extract_facts", arguments, self.context)

    def test_event_style_rejects_swapped_party_in_label_and_enforces_suffixes(self):
        tools = build_frontend_tools(self.parse)
        quote = self.claim.statement
        event = {"event_keyword": "按承包人要求施工", "employer_responsibility_keyword": "施工指令交付责任",
                 "contractor_obligation_keyword": "依约施工义务", "quote": quote, "reason": "待核双方行为。"}
        arguments = {"facts": [{"section": "经过", "speaker": "承包方陈述", "quote": quote, "summary": "工程停工"}],
                     "event_responsibilities": [event]}
        with self.assertRaisesRegex(ToolFailure, "主体由字段"):
            tools.invoke("extract_facts", arguments, self.context)

        event.update(event_keyword="施工指令履行争议", employer_responsibility_keyword="提供开工合法条件",
                     contractor_obligation_keyword="停工损失签证")
        with self.assertRaisesRegex(ToolFailure, "employer_responsibility_keyword.*contractor_obligation_keyword"):
            tools.invoke("extract_facts", arguments, self.context)

