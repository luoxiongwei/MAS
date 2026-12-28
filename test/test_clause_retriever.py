import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver

from claims_workflow.clause_contracts import ClauseEvidence, ClauseHit, ClauseIssueResult, ClauseSearchReport, IssueHit
from claims_workflow.clause_retriever import ClauseRecall, ClauseRetrievalAgent, DeliveryCandidate, select_delivery
from claims_workflow.contracts import AnalysisResult, IntakeResult, RetrievalRequest, RunInput, SearchTask
from claims_workflow.demo import DemoWorkers
from claims_workflow.frontend_backends import BGE_M3
from claims_workflow.frontend_tools import ToolContext, ToolFailure, build_frontend_tools
from claims_workflow.graph import build_workflow


class ClauseRetrieverTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        docs = tuple(uuid4().hex for _ in range(3))
        self.claim = RunInput(project_id="p", matter_id=uuid4().hex, revision_id="r1",
                              statement="作业面停工期间产生费用。", document_ids=docs)
        folder = self.root / self.claim.matter_id
        folder.mkdir()
        self.context = ToolContext(self.claim, self.root, folder / "artifacts")
        names = ("主合同.pdf", "专用条款.pdf", "附件一费用口径.pdf")
        (folder / "receipt.json").write_text(json.dumps({"documents": [
            {"id": key, "filename": name} for key, name in zip(docs, names, strict=True)
        ]}), encoding="utf-8")
        blocks = [
            "第一部分 通用合同条款\n第十二条 停工费用\n12.1 发包人承担费用。属于停工费用，未依约通知的除外。\n"
            "12.1.1 费用规则\n12.1.1.1 审核材料费。\n12.1.1.2 审核设备费。\n"
            "12.1.2 其他规则\n第十三条 按第 12.1 款核查，并见附件一。合同文件有冲突时以专用条款为准。",
            "第二部分 专用合同条款\n第十二条 对部分停工费用另行约定。\n第十四条 发包人承诺履行项目审批手续，并按约定期限支付合同价款。",
            "第一条 费用证明材料。\n第二条 机械设备费用记录。",
        ]
        parsed = self.context.save("parsed", [{"document_id": key, "gaps": [], "total_pages": 3, "blocks": [
            {"text": text, "label": "text", "page": page, "bbox": None},
        ]} for page, (key, text) in enumerate(zip(docs, blocks, strict=True), 1)])

        def index(context, ref, chunks):
            return {"key": f"{context.scope.name}:{ref}:test", "collection": "fixture",
                    "dense_model": BGE_M3, "dense_variant": "test"}

        tools = build_frontend_tools(None, index)
        split = tools.invoke("split_clauses", {"ref": parsed, "contract_document_ids": docs}, self.context)
        links = tools.invoke("link_references", {"ref": split["ref"]}, self.context)
        snapshot = tools.invoke("embed_and_index", {"ref": split["chunks_ref"]}, self.context)
        matter = self.context.save("matter", {"event_responsibilities": [{"event_keyword": "停工费用",
            "employer_responsibility_keyword": "费用承担责任", "contractor_obligation_keyword": "书面通知义务"}]})
        self.intake = IntakeResult(matter_ref=matter, parsed_ref=parsed, clauses_ref=split["ref"],
                                   links_ref=links["ref"], chunks_ref=split["chunks_ref"],
                                   contract_snapshot_ref=snapshot["ref"], search_terms=("停工费用",))
        self.pack = self.context.load(split["chunks_ref"], "chunks")

    def task(self, **changes):
        return SearchTask(claim=self.claim, intake=self.intake).model_copy(update=changes)

    def empty_search(self, task, manifest, queries):
        return [[] for _ in queries]

    def test_administrative_stop_checks_trigger_and_payment_checks_facts(self):
        from types import SimpleNamespace

        pollution = "因环境污染造成暂停施工，承包人应当承担相关费用。"
        order = "因主管部门责令停工，承包人应当及时发出通知。"
        payment = "发包人依照经审定的支付申请表，于次月五日前支付上月审定工程价款。"
        repository = SimpleNamespace(segments={"test": [ClauseEvidence(quote=text, source=())
                                                       for text in (pollution, order, payment)]})
        agent = ClauseRetrievalAgent(self.root, self.empty_search)
        direct, support = agent.locate_evidence(repository, "test", ("工期与停复工",), "行政责令停工", set(), ())
        self.assertEqual(direct[0].quote, order)
        self.assertEqual(next(item for item in support if item.quote == pollution).applicability.status, "触发条件不同")
        direct, _ = agent.locate_evidence(repository, "test", ("工程价款与结算",), "工程价款支付周期", set(), ())
        rule = direct[0].applicability
        self.assertEqual((rule.actor, rule.deadline, rule.status), ("发包人", "次月五日前", "待核"))
        self.assertEqual(rule.action, "支付上月审定工程价款")
        self.assertIn("审定", rule.fact_gaps[0])

    def report(self, result):
        return ClauseSearchReport.model_validate_json(json.dumps(self.context.load(result.detail_refs[0], "clause-search")))

    def test_keyword_only_recall_preserves_hits_and_reports_degradation(self):
        child = next(item["id"] for item in self.pack["children"] if item["number"] == "12.1")
        fallback = ClauseRecall([[child], [], []], ["项目合同稠密向量不可用，尝试 BM25 关键词检索。"], {child})
        result = ClauseRetrievalAgent(self.root, lambda *_: fallback)(self.task())
        hit = next(hit for hit in self.report(result).issues[0].hits if child in hit.child_ids)
        self.assertIn("BM25 子块命中", hit.methods)
        self.assertNotIn("混合检索子块命中", hit.methods)
        self.assertIn(fallback.gaps[0], result.gaps)

    def test_bm25_inverted_lookup_ranks_terms_within_the_snapshot(self):
        from contextlib import closing
        from types import SimpleNamespace

        from qdrant_client import QdrantClient, models
        from claims_workflow.tools.clause_vector_search import QdrantClauseSearch

        class Encoder:
            def query_embed(self, texts):
                self.texts = texts
                return [SimpleNamespace(indices=[1], values=[1]), SimpleNamespace(indices=[2], values=[1])]

        with closing(QdrantClient(":memory:")) as client:
            client.create_collection("clauses", sparse_vectors_config={"bm25": models.SparseVectorParams()})
            scope = {"snapshot_key": "snapshot", "matter_id": self.claim.matter_id,
                     "project_id": self.claim.project_id, "revision_id": self.claim.revision_id}
            points = [
                models.PointStruct(id=index, vector={"bm25": models.SparseVector(indices=[term], values=[weight])},
                                   payload={**scope, "child_id": child, "revision_id": revision})
                for index, (child, term, weight, revision) in enumerate([
                    ("event", 1, 2, "r1"), ("event_secondary", 1, 1, "r1"),
                    ("obligation", 2, 1, "r1"), ("foreign", 1, 20, "r2"),
                ])
            ]
            client.upsert("clauses", points)
            sparse = Encoder()
            searcher = QdrantClauseSearch(client, None, sparse)
            rows = searcher.search_keyword_postings(self.task(), {"key": "snapshot", "collection": "clauses"},
                                                    ["停工", "通知"])
        self.assertEqual(sparse.texts, ["停 工", "通 知"])
        self.assertEqual(rows, [["event", "event_secondary"], ["obligation"]])

    def test_rule_rejected_clause_requires_review_and_cannot_prove_sufficiency_as_support(self):
        from unittest.mock import patch
        from claims_workflow.agent.retrieval_review import Review, Select, Inspect
        from claims_workflow.agent.adaptive_retrieval import AdaptiveRetrievalAgent

        child = next(item["id"] for item in self.pack["children"] if item["number"] == "12.1")
        agent = ClauseRetrievalAgent(self.root, lambda task, manifest, queries: [[child] for _ in queries])
        task = self.task()
        with patch.object(agent, "locate_evidence", return_value=([], [])):
            result = agent(task)
        self.assertFalse(result.source_refs)
        wrapper = AdaptiveRetrievalAgent(self.root, "clause-search", agent, None, compound=True)
        review = Review(wrapper, task, result, self.context)
        issue = review.issues[0]
        row = review.page(issue)["items"][0]
        self.assertEqual(row["stage"], "no_rule_support")
        ref = row["ref"]
        check = dict(issue=issue, refs=[ref], status="sufficient", reason="已核对付款条件")
        def select(**kw):
            return review.select(Select.model_validate_json(json.dumps({"reason": "复核", **kw})))
        self.assertTrue(select(assessments=[check]))
        text = review.inspect(Inspect(issue=issue, refs=(ref,)))[0]["text"]
        decision = dict(issue=issue, ref=ref, quote=text[:12], role="supporting", reason="只提供范围线索")
        self.assertTrue(select(decisions=[decision], assessments=[check]))
        self.assertEqual(review.rows[issue, ref]["delivered"], "supporting")
        self.assertEqual(review.sufficiency()[issue]["status"], "unassessed")
        self.assertFalse(select(assessments=[dict(check, status="partial", reason="尚缺支付前提")]))
        self.assertEqual(review.sufficiency()[issue]["status"], "partial")
        self.assertFalse(select(decisions=[dict(decision, role="exclude")]))
        self.assertEqual(review.sufficiency()[issue]["status"], "missing")
        self.assertTrue(select(assessments=[check]))

    def test_compound_inspection_guard_and_audit(self):
        from claims_workflow.agent.adaptive_retrieval import AdaptiveRetrievalAgent
        from claims_workflow.agent.frontend_react import ToolCall
        event = next(item["id"] for item in self.pack["children"] if item["number"] == "12.1")
        agent = ClauseRetrievalAgent(self.root, lambda task, manifest, text: [[event] for _ in text])
        calls = []
        def policy(*, tools, inputs):
            self.assertEqual(set(tools), {"search_clauses", "inspect_clauses", "select_clauses"})
            calls.append(inputs)
            page = inputs["pages"][0]
            ref = page["items"][0]["ref"]
            if len(calls) == 2:
                self.assertTrue(inputs["feedback"]["errors"])
                return ToolCall(name="inspect_clauses", arguments=dict(issue=page["issue"], refs=[ref, "unknown"]))
            quote = "伪造" if len(calls) == 1 else inputs["feedback"][0]["text"][:12]
            return ToolCall(name="select_clauses", arguments=dict(reason="复核", finish=True, decisions=[
                dict(issue=page["issue"], ref=ref, role="adverse", quote=quote, reason="核实书面通知义务")]))
        output = AdaptiveRetrievalAgent(self.root, "clause-search", agent, policy, compound=True)(self.task())
        self.assertEqual(len(calls), 3)
        review = self.context.load(output.review_refs[0], "retrieval-review")
        row = review["steps"][-1]["quality"]["candidates"][0]
        self.assertEqual(row["review"], "adverse")
        self.assertTrue(row["ranks"])
        self.assertTrue(row["verified"])
        self.assertFalse(any(r["reranked"] for r in row["ranks"].values()))
        self.assertEqual(row["delivered"], "supporting")

    def test_clause_review_survives_another_recall(self):
        from claims_workflow.agent.adaptive_retrieval import AdaptiveRetrievalAgent
        from claims_workflow.agent.frontend_react import ToolCall
        event = next(item["id"] for item in self.pack["children"] if item["number"] == "12.1")
        agent = ClauseRetrievalAgent(self.root, lambda task, manifest, text: [[event] for _ in text])
        task = self.task()
        for decision in ("supporting", "exclude"):
            def policy(*, tools, inputs):
                self.assertEqual(inputs["statement"], task.claim.statement)
                if len(inputs["attempts"]) > 1:
                    self.assertIn("result", inputs["attempts"][-1])
                    return ToolCall(name="finish_search", arguments=dict(reason="已核对", covered_issues=[], remaining_gaps=[]))
                row = inputs["attempts"][-1]["result"]["coverage"][0]
                cid = row["candidates"][0]["clause_id"]
                if not inputs["observations"]:
                    return ToolCall(name="read_clause", arguments={"clause_id": cid})
                if len(inputs["attempts"]) == 1:
                    return ToolCall(name="review_clause", arguments=dict(issue=row["issue"], clause_id=cid,
                                    decision=decision, reason="触发条件不一致"))
                return ToolCall(name="finish_search", arguments=dict(reason="已核对", covered_issues=[], remaining_gaps=[]))
            output = AdaptiveRetrievalAgent(self.root, "clause-search", agent, policy)(task)
            repeated = agent(task.model_copy(update={"prior_clause_detail_refs": output.detail_refs}))
            for result in (output, repeated):
                row = self.report(result).issues[0]
                self.assertEqual([h.relevance for h in row.hits], [] if decision == "exclude" else ["supporting"])
                self.assertFalse(any(row.query_evidence.values()))

    def test_ordinary_issue_searches_each_keyword_and_returns_only_recalled_clauses(self):
        event = next(item["id"] for item in self.pack["children"] if item["number"] == "12.1")
        responsibility = next(item["id"] for item in self.pack["children"] if item["number"] == "第十二条"
                              and "另行约定" in item["text"])
        obligation = next(item["id"] for item in self.pack["children"] if item["number"] == "12.1.1.2")
        queries = []
        rerank_queries = []

        def search(task, manifest, text):
            queries.extend(text)
            return [[event, responsibility], [responsibility, event], [obligation, event]]

        class Reranker:
            def rank(self, query, candidates):
                rerank_queries.append(query)
                return list(reversed(range(len(candidates))))

        agent = ClauseRetrievalAgent(self.root, search, reranker=Reranker())
        report = self.report(agent(self.task()))
        self.assertEqual(queries, ["停工费用", "费用承担责任", "书面通知义务"])
        self.assertEqual(rerank_queries, queries)
        self.assertEqual(len(report.issues), 1)
        issue = report.issues[0]
        self.assertEqual(issue.queries, tuple(queries))
        self.assertEqual(issue.rerank_backend, "bge-reranker-v2-m3-int8")
        child_ids = {child for hit in issue.hits for child in hit.child_ids}
        self.assertIn(responsibility, child_ids)
        self.assertNotIn(obligation, child_ids)
        self.assertLessEqual(child_ids, {event, responsibility, obligation})
        self.assertTrue(all(hit.methods == ("混合检索子块命中",) for hit in issue.hits))
        self.assertFalse(report.references)

    def test_decimal_lookup_parent_context_cross_file_and_conflict_evidence(self):
        known_child = next(item["id"] for item in self.pack["children"] if item["number"] == "第十二条")
        agent = ClauseRetrievalAgent(self.root, lambda *_: [[known_child, "outside-snapshot"]])
        result = agent(self.task(follow_up="核查第１２．１款及停工费用"))
        report = self.report(result)
        self.assertEqual(report.coverage.parents_scanned, len(self.pack["parents"]))
        retrieved = {hit.clause_id: hit for hit in report.issues[0].hits}
        main = next(clause for clause in report.clauses if "未依约通知的除外" in clause.text)
        self.assertEqual(main.number, "12.1")
        self.assertEqual(main.source, ())
        self.assertIn("条款号直查", retrieved[main.clause_id].methods)
        self.assertIn("发包人承担费用", main.text)
        self.assertFalse(retrieved[main.clause_id].contexts)
        self.assertTrue(any("2 页未提取" in gap for gap in report.gaps))
        self.assertFalse(any(ref.mention == "附件一" and ref.status == "resolved" for ref in report.references))
        self.assertTrue(any(conflict.priority_clause_ids for conflict in report.conflicts))

    def test_deep_clause_delivery_does_not_expand_to_unchosen_siblings(self):
        result = ClauseRetrievalAgent(self.root, self.empty_search)(self.task(
            follow_up="通用条款第１２．１．１．１款"))
        report = self.report(result)
        clause = next(row for row in report.clauses if row.number == "12.1.1.1")
        self.assertTrue(any("12.1.1 费用规则" == part for part in clause.path))
        self.assertIn("审核材料费", clause.text)
        self.assertNotIn("审核设备费", clause.text)
        self.assertTrue(all(not hit.contexts for issue in report.issues for hit in issue.hits))

    def test_tree_unit_delivery_keeps_hierarchy_without_excerpts_or_pages(self):
        child = next(item for item in self.pack["children"] if item["number"] == "12.1")
        agent = ClauseRetrievalAgent(self.root, lambda *args: [[child["id"]], [], []])
        result = agent(self.task())
        delivery = self.context.load(result.detail_refs[0], "clause-search")
        hit = delivery["issues"][0]["hits"][0]
        self.assertNotIn("evidence", hit)
        clause = delivery["clauses"][0]
        self.assertNotIn("source", clause)
        self.assertNotIn("parsed_pages", delivery["coverage"]["documents"][0])
        self.assertIn("发包人承担费用", clause["text"])
        self.assertNotIn("审核设备费", clause["text"])
        self.assertIn("第十二条 停工费用", clause["path"])

    def test_delivery_reserves_keyword_evidence_before_fill_and_caps_matter(self):
        groups = []
        for issue_index in range(2):
            issue = ClauseIssueResult(issue=str(issue_index), query="事件", queries=("事件", "责任", "义务"),
                                      hits=(), categories_found=(), categories_unverified=())
            candidates = []
            for index in range(20):
                key = f"{issue_index}:{index}"
                queries = {17: ("事件",), 18: ("责任",), 19: ("义务",)}.get(index, ())
                candidates.append(DeliveryCandidate(ClauseHit(clause_id=key, document_id="doc", document_name="合同",
                                                              number=key, path=(), text=key),
                                                    IssueHit(clause_id=key, methods=(),
                                                             relevance="direct" if queries else "supporting"), queries))
            groups.append((issue, candidates))
        # The final issue has support only and competes for the last three slots.
        extra = groups[0][1][0]
        extra = DeliveryCandidate(extra.clause.model_copy(update={"clause_id": "support"}),
                                  extra.hit.model_copy(update={"clause_id": "support"}), ())
        limited = select_delivery([*groups, (issue, [extra])], tuple(f"prior:{i}" for i in range(21)))
        self.assertEqual([len(row) for row in limited], [1, 1, 1])
        self.assertEqual(limited[-1]["support"].hit.relevance, "supporting")
        result = select_delivery(groups, ())
        self.assertEqual([len(items) for items in result], [12, 12])
        self.assertEqual(len(set().union(*result)), 24)
        for index, items in enumerate(result):
            self.assertTrue({f"{index}:{number}" for number in (17, 18, 19)} <= items.keys())
        from claims_workflow.agent.clause_retriever import combine_candidates
        new_issue = groups[0][0].model_copy(update={"queries": ("补查付款条件",)})
        new_clause = DeliveryCandidate(ClauseHit(clause_id="new", document_id="doc", document_name="合同",
                                                 number="14.2", path=(), text="付款条件"),
                                       IssueHit(clause_id="new", methods=(), relevance="direct"), new_issue.queries)
        updated = combine_candidates([*groups, (new_issue, [new_clause]), (new_issue, [new_clause])])
        final = select_delivery(updated, ())
        self.assertEqual([len(row) for row in final], [12, 12])
        self.assertIn("new", final[0])
        removed, = result[0].keys() - final[0].keys()
        self.assertEqual(result[0][removed].hit.relevance, "supporting")
        self.assertEqual(final[1], result[1])
        self.assertEqual(updated[0][0].queries.count("补查付款条件"), 1)
        supplemental = select_delivery(groups, tuple(f"prior:{index}" for index in range(23)))
        self.assertEqual(len(set().union(*supplemental)), 1)

    def test_general_payment_or_approval_does_not_verify_specific_dispute(self):
        child = next(item["id"] for item in self.pack["children"] if item["number"] == "第十四条")
        agent = ClauseRetrievalAgent(self.root, lambda *_: [[child]])
        for query, category in (("规划许可证办理", "开工与许可"), ("工程款付款期限", "工程价款与结算")):
            with self.subTest(query=query):
                report = self.report(agent(self.task(follow_up=query)))
                result = report.issues[0]
                self.assertIn(category, result.categories_unverified)
                clause = next(entry for entry in report.clauses if entry.number == "第十四条")
                hit = next(entry for entry in result.hits if entry.clause_id == clause.clause_id)
                self.assertEqual(hit.relevance, "supporting")
                self.assertTrue(clause.text)

    def test_payment_quote_stitches_same_clause_and_never_marks_termination_direct(self):
        agent = ClauseRetrievalAgent(self.root, self.empty_search)
        key = next(item["id"] for item in self.pack["parents"] if item["number"] == "第十四条")
        from claims_workflow.clause_repository import ClauseRepository, _clause_segments

        repository = ClauseRepository(self.context, self.intake, {})
        statement = {
            "number": "12.4.1",
            "lines": ["承包人应在每月20日前提交申请。发包人依审定表于次月",
                      "五日前支付上月工程价款的85%。"],
            "line_sources": [{"block": 16, "page": 35}, {"block": 17, "page": 35}],
        }
        child = next(item for item, parent in repository.children.items() if parent == key)
        node_id = repository.child_records[child]["node_id"]
        repository.segments[key] = [segment.model_copy(update={"node_id": node_id})
                                    for segment in _clause_segments(statement, ("12.4.1 付款周期",))]
        topics = agent.catalog_categories(repository)
        payment, *_ = agent.resolve_issue(repository, topics, "工程价款支付迟延", "工程价款支付迟延", [child])
        located = next(hit for hit in payment.hits if hit.clause_id == key)
        self.assertEqual(located.relevance, "direct")
        self.assertIn("于次月\n五日前支付", located.evidence[0].quote)
        self.assertEqual([point.block for point in located.evidence[0].source], [16, 17])
        post_termination = {
            "number": "17.4", "lines": ["因不可抗力解除合同", "合同解除后，发包人应在确定款项后14天内支付。"],
            "line_sources": [{"block": 21, "page": 43}, {"block": 22, "page": 43}],
        }
        repository.segments[key].extend(segment.model_copy(update={"node_id": node_id})
                                        for segment in _clause_segments(post_termination, ("17.4 因不可抗力解除合同",)))
        termination, *_ = agent.resolve_issue(repository, topics, "施工合同解除", "施工合同解除 工程价款支付迟延", [child])
        self.assertIn("解除与终止", termination.categories_unverified)
        self.assertTrue(all(hit.relevance == "supporting" for hit in termination.hits))

    def test_hybrid_failure_degrades_to_local_and_snapshot_is_revision_scoped(self):
        def unavailable(*_):
            raise ToolFailure("test_offline", "测试索引不可用。")

        agent = ClauseRetrievalAgent(self.root, unavailable)
        result = agent(self.task(follow_up="第十二条"))
        self.assertEqual(result.status, "partial")
        self.assertIn("测试索引不可用。", result.gaps)
        self.assertTrue(any(hit.number == "第十二条" for hit in self.report(result).clauses))
        foreign = self.claim.model_copy(update={"revision_id": "r2"})
        self.assertEqual(agent(self.task(claim=foreign)).status, "unavailable")

    def test_graph_replaces_initial_delivery_but_keeps_audit_artifact(self):
        intake = self.intake
        received = []

        class WorkflowWorkers(DemoWorkers):
            def intake(self, claim):
                return intake

            def analyze(self, task):
                received.append(task.clauses.detail_refs)
                return AnalysisResult(analysis_ref="analysis", follow_up=None if task.follow_up_used else
                                      RetrievalRequest(target="clauses", query="第十二条", clause_issue="停工费用"))

        graph = build_workflow(WorkflowWorkers(), InMemorySaver(),
                               clause_retriever=ClauseRetrievalAgent(self.root, self.empty_search))
        graph.invoke({"claim": self.claim.model_dump_json()}, {"configurable": {"thread_id": "clause-test"}})
        self.assertEqual([len(refs) for refs in received], [1, 1])
        self.assertNotEqual(received[0][0], received[1][0])
        report = self.context.load(received[1][0], "clause-search")
        self.assertEqual([row["issue"] for row in report["issues"]], ["停工费用"])
        self.assertIn("第十二条", report["issues"][0]["queries"])
        for refs in received:
            self.assertTrue(self.context.load(refs[0], "clause-search")["candidate_ref"])
