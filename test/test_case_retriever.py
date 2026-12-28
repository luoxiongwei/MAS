import json
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver

from claims_workflow.case_library import EVENT_PART_CHARS, SCHEMA_VERSION, parse_case
from claims_workflow.case_retriever import CaseRetrievalAgent, claim_outcomes, qualify
from claims_workflow.agent.adaptive_retrieval import AdaptiveRetrievalAgent
from claims_workflow.agent.frontend_react import ToolCall
from claims_workflow.tools.analysis_evidence import collect_evidence
from claims_workflow.contracts import AnalysisResult, AnalysisTask, IntakeResult, RetrievalRequest, RunInput, SearchResult, SearchTask
from claims_workflow.demo import DemoWorkers
from claims_workflow.frontend_tools import ToolContext
from claims_workflow.graph import build_workflow


def manuscript(case_id, keyword, event, summary):
    return f"""# 【案号】（2023）最高法民终{int(case_id)}号
合同链：发包人—承包人
# 【概要】
{event}
# 【案例切片】
## 【ID：{case_id}-A】
**关键词**：{keyword}
事件描述：{event}
责任类型：工程索赔争议
切片总结：{summary}
**相关法条**：
人工整理的法条线索
警示：保留相关证据
# 【案例总结】
{summary}
# 【案例启示】
{keyword}应留存证据
"""


class CaseRetrievalTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.version = "a" * 64
        self.claim = RunInput(project_id="test", matter_id=uuid4().hex, revision_id="1",
                              statement="发包人要求停工，承包人索赔停工损失。", document_ids=("d",))
        self.intake = IntakeResult(search_terms=("停工损失",))
        cases = {}
        for key, keyword, event, summary in (
            ("001", "停工损失", "停工损失与现场人员的工资有关。", "法院对承包人主张的停工损失不予支持。"),
            ("002", "实际施工人", "当事人争议谁为实际施工人。", "法院核对付款对象。"),
        ):
            cases[key] = {**parse_case(manuscript(key, keyword, event, summary), key),
                          "source": {"pdf_name": f"{key}.pdf", "md_name": f"{key}.md"}}
        self.base = self.root / "case-library"
        folder = self.base / self.version[:24]
        folder.mkdir(parents=True)
        (self.base / "default.json").write_text(json.dumps({"version": self.version}), encoding="utf-8")
        (folder / "library.json").write_text(json.dumps({
            "version": self.version, "schema": SCHEMA_VERSION, "scope": self.claim.model_dump(mode="json"),
            "index": {}, "cases": cases,
        }), encoding="utf-8")
        self.context = ToolContext(self.claim, self.root, self.root / self.claim.matter_id / "artifacts")

    def test_markdown_fields_and_invalid_slice_id(self):
        raw = manuscript("003", "停工损失，停工损失", "合同履行。", "处理结果。")
        self.assertEqual(parse_case(raw.replace("\n", "\r\n"), "003")["tags"], ["停工损失"])
        variant = raw.replace("事件描述：", "事由描述：").replace("警示：", "争点警示：").replace("切片总结：处理结果。\n", "")
        self.assertEqual(parse_case(variant, "003")["slices"]["003-A"]["summary"], "")
        with self.assertRaisesRegex(ValueError, "归属错误"):
            parse_case(raw.replace("003-A", "004-A"), "003")

    def test_long_event_paragraphs_keep_slice_and_source_offsets(self):
        paragraphs = ["前期经过。" * 45, "施工遇到质量争议。" * 65, "甲" * 600]
        event = "\n\n".join(paragraphs)
        case = parse_case(manuscript("003", "质量争议", event, "法院检查各项证据。"), "003")
        raw = case["slices"]["003-A"]
        entry = raw["contents"]["event"]
        self.assertEqual(entry["text"], event)
        self.assertEqual(entry["parts"][0]["text"], paragraphs[0])
        self.assertTrue(all(part["id"].startswith("003-A:event:") and
                            len(part["text"]) <= EVENT_PART_CHARS and "\n" not in part["text"] and
                            part["text"] == event[part["start"]:part["end"]] for part in entry["parts"]))
        self.assertEqual("".join(part["text"] for part in entry["parts"]), "".join(paragraphs))

    def test_issue_matching_keeps_adverse_clue_and_drops_irrelevant_case(self):
        result = CaseRetrievalAgent(self.root)(SearchTask(claim=self.claim, intake=self.intake))
        self.assertEqual(result.status, "partial")
        report = self.context.load(result.detail_refs[0], "case-search")
        self.assertEqual(report["backend"], "case_card_fallback")
        self.assertEqual([case["case_id"] for case in report["cases"]], ["001"])
        hit = report["cases"][0]["issues"]["停工损失"][0]
        self.assertEqual(hit["slice_id"], "001-A")
        self.assertEqual(set(hit["contents"]), {"warning", "event", "related_laws", "summary"})
        self.assertEqual(hit["contents"]["event"]["id"], "001-A:event")
        self.assertEqual(hit["adverse_clues"][0]["field"], "summary")
        self.assertIn("不予支持", hit["adverse_clues"][0]["excerpt"])
        self.assertEqual(hit["adverse_clues"][0]["claimant"], "承包方")

    def test_slice_comparison_rejects_different_loss_or_stop_trigger(self):
        quality = {"slice_id": "003-A", "keywords": ["质保金"], "responsibility": "保修",
                   "event": "施工质量有问题，支付维修费并另请求因修理产生的损失赔偿。", "summary": "费用待核。"}
        contractor_stop = {**quality, "event": "施工资金短缺，施工方自行停工。"}
        self.assertIsNone(qualify("施工损失赔偿争议", quality))
        self.assertIsNone(qualify("行政责令停工", contractor_stop))

    def test_employer_rejection_and_distinct_loss_outcomes(self):
        employer = claim_outcomes({"event": "", "summary": "发包人关于更换组件及赔偿发电量损失的主张不予支持。"},
                                  "发电量损失")
        self.assertEqual((employer[0]["claimant"], employer[0]["direction"]), ("发包方", "对承包方有利"))
        losses = claim_outcomes({"event": "关于窝工损失：法院认为证据不足，不予支持。\n"
                                          "关于停工损失：法院酌定停工损失为100元。\n"
                                          "关于可得利益损失：承包人请求可得利益损失，不予支持。",
                                 "summary": ""}, "停工损失")
        self.assertEqual([(row["request"], row["outcome"], row["issue_match"]) for row in losses],
                         [("窝工损失", "不支持", False), ("停工损失", "部分支持", True),
                          ("可得利益损失", "不支持", False)])
        self.assertEqual(losses[0]["direction"], "待核")
        self.assertEqual(claim_outcomes({"event": "承包人请求法院酌定停工损失。", "summary": ""}, "停工损失"), [])

    def test_graph_routes_case_follow_up_to_original_library(self):
        original = self

        class Workers(DemoWorkers):
            def intake(self, claim):
                return original.intake

            def analyze(self, task):
                if not task.follow_up_used:
                    (original.base / "default.json").write_text(json.dumps({"version": "b" * 64}), encoding="utf-8")
                return AnalysisResult(analysis_ref="analysis", follow_up=None if task.follow_up_used else
                                      RetrievalRequest(target="cases", query="停工损失举证", issue_id="loss", case_issue="停工损失"))

        workflow = build_workflow(Workers(), InMemorySaver(), case_retriever=CaseRetrievalAgent(self.root))
        state = workflow.invoke({"claim": self.claim.model_dump_json()}, {"configurable": {"thread_id": "cases"}})
        result = json.loads(state["cases"])
        self.assertEqual(result["library_version"], self.version)
        self.assertEqual(len(result["detail_refs"]), 1)
        self.assertTrue(result["case_delivery_consolidated"])
        report = self.context.load(result["detail_refs"][0], "case-search")
        self.assertEqual(report["issue_queries"], {"停工损失": "停工损失举证"})

    def test_failed_prior_read_cannot_replace_case_result(self):
        result = CaseRetrievalAgent(self.root)(SearchTask(claim=self.claim, intake=self.intake,
            follow_up="停工损失举证", prior_case_detail_refs=("missing",)))
        self.assertEqual(result.status, "unavailable")
        self.assertFalse(result.case_delivery_consolidated)

    def test_targeted_follow_up_stays_in_case_card_shortlist(self):
        path = self.base / self.version[:24] / "library.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        for number in range(3, 24):
            key = f"{number:03}"
            data["cases"][key] = {**parse_case(manuscript(key, "计划", "例行工程检查。", "工程继续。"), key),
                                  "source": {"pdf_name": f"{key}.pdf", "md_name": f"{key}.md"}}
        case = data["cases"]["023"]
        case["slices"]["023-A"].update({"keywords": ["维修费不当扣减"], "event": "发包人主张维修费不当扣减。"})
        path.write_text(json.dumps(data), encoding="utf-8")
        result = CaseRetrievalAgent(self.root)(SearchTask(claim=self.claim, intake=self.intake,
                                                         follow_up="维修费不当扣减"))
        report = self.context.load(result.detail_refs[0], "case-search")
        self.assertNotIn("023", report["issue_candidates"]["维修费不当扣减"])
        self.assertEqual(report["cases"], [])
        self.assertTrue(any("未找到" in gap for gap in report["gaps"]))

    def test_complete_case_guides_without_inflating_issue_matches(self):
        from claims_workflow.agent.case_retriever import CaseSearchReport
        from claims_workflow.agent.analysis_agent import AnalysisAgent
        path = self.base / self.version[:24] / "library.json"
        library = json.loads(path.read_text(encoding="utf8"))
        card = library["cases"]["001"]
        raw = manuscript("001", "设备采购", "设备运输。" * 260, "采购协议另案审查。")
        extra = parse_case(raw.replace("001-A", "001-B"), "001")
        card["slices"].update(extra["slices"])
        path.write_text(json.dumps(library), encoding="utf8")
        search = SearchTask(claim=self.claim, intake=self.intake)
        result = CaseRetrievalAgent(self.root)(search)
        report = self.context.load(result.detail_refs[0], "case-search")
        self.assertEqual(set(report["cases"][0]["slices"]), {"001-A", "001-B"})
        task = AnalysisTask(search=search, cases=result, clauses=SearchResult(status="unavailable"),
                            follow_up_used=False)
        guide, catalog = [], {}
        evidence, gaps = collect_evidence(task, self.context, issue_catalog=catalog, case_guide=guide)
        self.assertFalse(gaps)
        self.assertEqual(set(catalog), {"停工损失"})
        self.assertEqual([h["slice_id"] for h in catalog["停工损失"]["cases"]], ["001-A"])
        blocks = guide[0]["blocks"]
        self.assertEqual(blocks["001-A"]["recommended_for"], ["停工损失"])
        self.assertEqual(blocks["001-A"]["summary"], card["slices"]["001-A"]["summary"])
        self.assertEqual(blocks["001-B"]["recommended_for"], [])
        refs = blocks["001-B"]["refs"]
        self.assertEqual("".join(evidence[k].text for k in refs["event"]), "设备运输。" * 260)
        self.assertEqual(evidence[refs["related_laws"]].text, "人工整理的法条线索")

        def policy(*, tools, inputs):
            self.assertEqual(inputs["case_guide"], guide)
            if not inputs["observations"]:
                return ToolCall(name="read_evidence_batch", arguments={"refs": [refs["summary"]]})
            self.assertEqual(inputs["observations"][-1]["result"]["items"][0]["text"], "采购协议另案审查。")
            return ToolCall(name="list_evidence", arguments={})

        AnalysisAgent(self.root, policy, max_steps=2).run(task, None)
        report["cases"][0]["slices"]["001-A"]["responsibility"] = "不同内容"
        with self.assertRaises(ValueError):
            CaseSearchReport.model_validate_json(json.dumps(report))

    def test_per_issue_rank_and_empty_review(self):
        def policy(**kwargs):
            return ToolCall(name="select_cases", arguments={"finish": True, "reason": "完成"})
        task = SearchTask(claim=self.claim, intake=IntakeResult(search_terms=("停工损失", "实际施工人")))
        result = AdaptiveRetrievalAgent(self.root, "case-search", CaseRetrievalAgent(self.root),
                                        policy, compound=True)(task)
        report = self.context.load(result.detail_refs[0], "case-search")
        self.assertEqual(report["issue_rankings"]["实际施工人"][0], "002")
        self.assertEqual(report["issue_rankings"]["停工损失"][0], "001")
        self.assertTrue(any("未完成任何" in gap for gap in result.gaps))
        review = self.context.load(result.review_refs[0], "retrieval-review")
        self.assertEqual(review["steps"][-1]["quality"]["reviewed_count"], 0)

    def test_bm25_reopens_filtered_slice_but_requires_event_and_comparison(self):
        from unittest.mock import patch
        from claims_workflow.agent.analysis_agent import search_summary
        issue = "停工损失"
        task = SearchTask(claim=self.claim, intake=self.intake)
        target = "002/002-A"
        def policy(*, tools, inputs):
            page = inputs["pages"][0]
            row = next(r for r in page["items"] if r["ref"] == target)
            self.assertEqual(row["bm25_rank"], 1)
            self.assertIsNone(row["delivered"])
            if not inputs["history"]:
                self.assertEqual(inputs["sufficiency"][issue], "unchecked")
                return ToolCall(name="inspect_cases", arguments=dict(issue=issue, refs=[target]))
            return ToolCall(name="select_cases", arguments=dict(finish=True, reason="已查明边界", decisions=[
                dict(issue=issue, ref=target, role="exclude", quote=inputs["feedback"][0]["text"][:10],
                     reason="案件处理主体争议", difference="没有停工事实")],
                assessments=[dict(issue=issue, status="partial", reason="该切块只讨论施工主体")]))
        with patch("claims_workflow.agent.case_retriever.slice_bm25", return_value=({issue: {"002-A": 1}}, "ok")):
            result = AdaptiveRetrievalAgent(self.root, "case-search", CaseRetrievalAgent(self.root),
                                            policy, compound=True)(task)
        review = self.context.load(result.review_refs[0], "retrieval-review")
        quality = review["steps"][-1]["quality"]
        self.assertEqual(quality["verified_excluded"], 1)
        self.assertTrue(quality["pool_ref"])
        summary = search_summary(result, self.context)["last_review"]
        self.assertEqual(summary["sufficiency"][issue]["status"], "partial")
        self.assertNotIn("refs", summary["sufficiency"][issue])
        self.assertEqual(result.status, "partial")

    def test_case_review_links_sufficient_assessment_to_verified_output(self):
        from claims_workflow.agent.analysis_agent import search_summary

        def policy(*, tools, inputs):
            page = inputs["pages"][0]
            ref = page["items"][0]["ref"]
            if not inputs["history"]:
                return ToolCall(name="inspect_cases", arguments=dict(issue=page["issue"], refs=[ref]))
            return ToolCall(name="select_cases", arguments=dict(finish=True, reason="对照停工事实",
                decisions=[dict(issue=page["issue"], ref=ref, quote=inputs["feedback"][0]["text"][:12],
                                role="include", reason="同为停工费用", difference="停工期限尚不清楚")],
                assessments=[dict(issue=page["issue"], refs=[ref], status="sufficient",
                                  reason="仅用于比较停工与人员费用的关系")]))
        task = SearchTask(claim=self.claim, intake=self.intake)
        result = AdaptiveRetrievalAgent(self.root, "case-search", CaseRetrievalAgent(self.root),
                                        policy, compound=True)(task)
        quality = self.context.load(result.review_refs[0], "retrieval-review")["steps"][-1]["quality"]
        self.assertEqual(quality["sufficiency"]["停工损失"]["refs"], ["001/001-A"])
        summary = search_summary(result, self.context)["last_review"]
        self.assertEqual(summary["sufficiency"]["停工损失"]["status"], "sufficient")
        self.assertTrue(self.context.load(quality["pool_ref"], "case-candidates")["retrieval_trace"])

    def test_sparse_failure_is_visible_and_preserves_label_hits(self):
        from unittest.mock import patch
        with patch("claims_workflow.agent.case_retriever.slice_bm25", return_value=({}, "unavailable")):
            result = CaseRetrievalAgent(self.root)(SearchTask(claim=self.claim, intake=self.intake))
        self.assertTrue(result.source_refs)
        self.assertTrue(any("BM25" in gap for gap in result.gaps))
        report = self.context.load(result.detail_refs[0], "case-search")
        pool = self.context.load(report["candidate_ref"], "case-candidates")
        self.assertEqual(pool["retrieval_trace"][0]["bm25"], "unavailable")

    def test_explicit_reviews_survive_auto_ranking(self):
        from claims_workflow.agent.case_retriever import select_cases
        cards = [{"case_id": str(i), "issues": {"停工": [
            {"score": score, "retrieval_basis": ["智能体核读"] if i else [], "adverse_clues": not i}]}}
            for i, score in enumerate((0.99, 1.0, 0.05, 0.04))]
        chosen = select_cases(cards, ["停工"])
        self.assertEqual({row["case_id"] for row in chosen}, {"1", "2", "3"})

    def test_repeated_identical_inspection_stops_with_gap(self):
        def policy(*, tools, inputs):
            page = inputs["pages"][0]
            return ToolCall(name="inspect_cases", arguments=dict(issue=page["issue"], refs=[page["items"][0]["ref"]]))
        task = SearchTask(claim=self.claim, intake=self.intake)
        result = AdaptiveRetrievalAgent(self.root, "case-search", CaseRetrievalAgent(self.root),
                                        policy, compound=True)(task)
        review = self.context.load(result.review_refs[0], "retrieval-review")
        self.assertEqual(len(review["decisions"]), 4)
        self.assertIn("重复核读", review["gap"])
        self.assertEqual(result.status, "partial")

    def test_compound_case_review(self):
        def policy(*, tools, inputs):
            self.assertEqual(set(tools), {"search_cases", "inspect_cases", "select_cases"})
            page = inputs["pages"][0]
            ref = page["items"][0]["ref"]
            if not inputs["history"]:
                return ToolCall(name="inspect_cases", arguments=dict(issue=page["issue"], refs=[ref]))
            return ToolCall(name="select_cases", arguments=dict(finish=True, reason="比较", decisions=[
                dict(issue=page["issue"], ref=ref, role="exclude", quote=inputs["feedback"][0]["text"][:12],
                     reason="核对事实存在差异", difference="施工阶段不同")]))
        task = SearchTask(claim=self.claim, intake=self.intake)
        result = AdaptiveRetrievalAgent(self.root, "case-search", CaseRetrievalAgent(self.root),
                                        policy, compound=True)(task)
        self.assertTrue(result.case_delivery_consolidated)
        review = self.context.load(result.review_refs[0], "retrieval-review")
        self.assertEqual(len(review["decisions"]), 2)
        self.assertEqual(review["steps"][-1]["quality"]["verified_excluded"], 1)
        self.assertFalse(review["steps"][-1]["quality"]["decision_mismatches"])
        self.assertTrue(any(c["outcome"] == "excluded" for c in review["steps"][-1]["quality"]["candidates"]))

    def test_directory_can_recover_a_slice_outside_keyword_matches(self):
        path = self.base / self.version[:24] / "library.json"
        library = json.loads(path.read_text(encoding="utf8"))
        card = library["cases"]["001"]
        raw = manuscript("001", "资源调配", "工程暂停后设备移往其他项目。", "调配减少了设备闲置。")
        extra = parse_case(raw.replace("001-A", "001-B"), "001")
        card["slices"].update(extra["slices"])
        path.write_text(json.dumps(library), encoding="utf8")
        target = dict(issue="停工损失", case_id="001", slice_id="001-B")
        def policy(*, tools, inputs):
            self.assertEqual(inputs["statement"], self.claim.statement)
            self.assertTrue(inputs["case_directory"]["001"]["insights"])
            self.assertIn("001-B", inputs["case_directory"]["001"]["slices"])
            if not inputs["observations"]:
                return ToolCall(name="read_case_slice", arguments=target)
            if len(inputs["attempts"]) == 1:
                self.assertIn("移往", inputs["observations"][0]["text"])
                return ToolCall(name="include_case_slice", arguments={**target, "reason": "核对同类停工中的减损行为"})
            return ToolCall(name="finish_search", arguments={"reason": "已比较", "remaining_gaps": []})
        task = SearchTask(claim=self.claim, intake=self.intake)
        result = AdaptiveRetrievalAgent(self.root, "case-search", CaseRetrievalAgent(self.root), policy)(task)
        report = self.context.load(result.detail_refs[0], "case-search")
        hit = report["cases"][0]["issues"]["停工损失"][0]
        self.assertEqual(hit["slice_id"], "001-B")
        self.assertIn("移往", hit["contents"]["event"]["text"])

    def test_review_can_read_and_exclude_a_returned_slice(self):
        target = {"issue": "停工损失", "case_id": "001", "slice_id": "001-A"}

        def policy(*, tools, inputs):
            if not inputs["observations"]:
                self.assertNotIn("exclude_case_slice", tools)
                return ToolCall(name="read_case_slice", arguments=target)
            self.assertIn("停工损失", inputs["observations"][0]["text"])
            if len(inputs["attempts"]) == 1:
                return ToolCall(name="exclude_case_slice", arguments={**target, "reason": "用工条件不同"})
            return ToolCall(name="finish_search", arguments={"reason": "缺少可比较切块", "remaining_gaps": []})

        task = SearchTask(claim=self.claim, intake=self.intake)
        result = AdaptiveRetrievalAgent(self.root, "case-search", CaseRetrievalAgent(self.root), policy)(task)
        self.assertEqual(result.source_refs, ())
        report = self.context.load(result.detail_refs[0], "case-search")
        self.assertEqual(report["excluded_slices"], [["001", "停工损失", "001-A"]])
        audit = self.context.load(result.review_refs[0], "retrieval-review")
        self.assertEqual([row["action"] for row in audit["decisions"]],
                         ["read_case_slice", "exclude_case_slice", "finish_search"])
        self.assertTrue(any("未找到" in gap for gap in result.gaps))

    def test_case_law_keeps_provenance_without_builtin_statutes(self):
        task = SearchTask(claim=self.claim, intake=self.intake)
        result = CaseRetrievalAgent(self.root)(task)
        evidence, gaps = collect_evidence(AnalysisTask(search=task, cases=result,
                                           clauses=SearchResult(status="unavailable"), follow_up_used=False), self.context)
        self.assertFalse(gaps)
        law_clues = [item for item in evidence.values() if item.locator.get("field") == "related_laws"]
        self.assertEqual(len(law_clues), 1)
        self.assertEqual((law_clues[0].kind, law_clues[0].locator["slice_id"]), ("case", "001-A"))
        self.assertFalse(any(item.kind == "law" for item in evidence.values()))

    def test_consolidation_keeps_unchanged_evidence_only(self):
        task = SearchTask(claim=self.claim, intake=self.intake)
        result = CaseRetrievalAgent(self.root)(task)
        report = self.context.load(result.detail_refs[0], "case-search")

        def refs():
            saved = self.context.save("case-search", report)
            active = result.model_copy(update={"detail_refs": (saved,)})
            rows, gaps = collect_evidence(AnalysisTask(search=task, cases=active,
                clauses=SearchResult(status="unavailable"), follow_up_used=False), self.context)
            self.assertFalse(gaps)
            return {key for key, row in rows.items() if row.kind == "case"}

        original = refs()
        self.assertTrue(original)
        hit = report["cases"][0]["issues"]["停工损失"][0]
        hit["comparison"]["matched_condition"] = "补检重新排序"
        self.assertEqual(original, refs())
        hit["contents"]["event"]["text"] += "不同内容"
        self.assertEqual(len(original - refs()), 1)
        report["library_version"] = "different"
        self.assertFalse(original & refs())

    def test_empty_read_does_not_unlock_exclusion(self):
        def policy(*, tools, inputs):
            self.assertNotIn("exclude_case_slice", tools)
            if inputs["observations"]:
                self.assertIn("error", inputs["observations"][0])
                return ToolCall(name="finish_search", arguments={"reason": "保留原结果", "remaining_gaps": []})
            return ToolCall(name="read_case_slice", arguments={
                "issue": "停工损失", "case_id": "001", "slice_id": "001-A", "offset": 999999})

        task = SearchTask(claim=self.claim, intake=self.intake)
        result = AdaptiveRetrievalAgent(self.root, "case-search", CaseRetrievalAgent(self.root), policy)(task)
        self.assertTrue(result.source_refs)
