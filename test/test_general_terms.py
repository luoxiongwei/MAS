import json
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from claims_workflow.clause_repository import ClauseRepository
from claims_workflow.clause_retriever import ClauseRetrievalAgent
from claims_workflow.contracts import IntakeResult, RunInput, SearchTask
from claims_workflow.frontend_tools import ToolContext, build_frontend_tools
from claims_workflow.general_terms import library_dir, version_dir, write_json


GENERAL = ["第二部分 通用合同条款", "1.1 付款", "发包人应在收到申请后14日内支付价款。"]
AGREEMENT = ["第一部分 合同协议书", "一、工程概况", "双方签署本协议。"]
SPECIAL = ["第三部分 专用合同条款", "1.1 付款", "执行通用条款。"]


class GeneralTermsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.version = "a" * 64
        context, result, pack = self.split(GENERAL, reuse=False)
        write_json(version_dir(self.root, self.version) / "library.json", {
            "version": self.version, "source_name": "通用条款.pdf", "scope": context.claim.model_dump(mode="json"),
            "text_digest": pack["general_text_digests"][0], "pack": pack,
            "clauses": context.load(result["ref"], "clauses"),
        })
        write_json(library_dir(self.root) / "default.json", {"version": self.version})

    def split(self, lines, *, reuse=True, separate_general=None):
        matter = uuid4().hex
        document = uuid4().hex
        documents = (document,) if separate_general is None else (document, uuid4().hex)
        claim = RunInput(project_id=matter, matter_id=matter, revision_id="1", statement="测试", document_ids=documents)
        context = ToolContext(claim, self.root, self.root / matter / "artifacts")
        texts = (lines,) if separate_general is None else (lines, separate_general)
        parsed = context.save("parsed", [
            {"document_id": key, "total_pages": len(text), "blocks": [
                {"text": line, "page": i, "bbox": None, "label": "text"} for i, line in enumerate(text, 1)]}
            for key, text in zip(documents, texts, strict=True)
        ])
        tools = build_frontend_tools(None, self.index, reuse_general_terms=reuse)
        result = tools.invoke("split_clauses", {"ref": parsed, "contract_document_ids": [document]}, context)
        return context, result, context.load(result["chunks_ref"], "chunks")

    @staticmethod
    def index(context, chunks_ref, pack):
        return {"key": f"{context.scope.name}:{chunks_ref}:test", "dense_variant": "test"}

    def test_matching_text_reuses_sample_but_changed_deadline_stays_project_scoped(self):
        for contents, mode in ((GENERAL[:-1] + ["发包人应在收到申请后 １４ 日内支付价款。"], "matched"),
                               (GENERAL[:-1] + ["发包人应在收到申请后28日内支付价款。"], "project")):
            with self.subTest(mode=mode):
                _, result, pack = self.split(AGREEMENT + contents + SPECIAL)
                self.assertEqual(result["general_terms"]["mode"], mode)
                local_parts = {item["contract_part"] for item in pack["parents"]}
                self.assertEqual("general" in local_parts, mode == "project")
                self.assertTrue({"agreement", "special"} <= local_parts)

    def test_default_is_pinned_and_same_number_reference_resolves_to_sample_page(self):
        context, result, pack = self.split(AGREEMENT + SPECIAL)
        tools = build_frontend_tools(None, self.index)
        published = tools.invoke("embed_and_index", {"ref": result["chunks_ref"]}, context)
        intake = IntakeResult(contract_snapshot_ref=published["ref"], chunks_ref=result["chunks_ref"],
                              clauses_ref=result["ref"], search_terms=("付款",))
        write_json(library_dir(self.root) / "default.json", {"version": "b" * 64})
        repository = ClauseRepository(context, intake, {context.claim.document_ids[0]: "项目合同.pdf"})
        shared = [item for item in repository.parents.values() if item.source_kind == "shared_general_terms"]
        self.assertEqual(repository.general_terms["version"], self.version)
        self.assertLess(len(pack["parents"]), len(repository.parents))
        link = next(item for item in repository.references if item.mention == "通用条款同编号 1.1")
        self.assertEqual(link.status, "resolved")
        reached = repository.parents[link.candidates[0]]
        self.assertIn(reached, shared)
        self.assertEqual(reached.document_name, "通用条款.pdf")
        self.assertEqual({item.page for item in reached.source}, {2, 3})

    def test_same_number_only_special_reaches_search_report(self):
        context, result, pack = self.split(AGREEMENT + SPECIAL)
        published = build_frontend_tools(None, self.index).invoke(
            "embed_and_index", {"ref": result["chunks_ref"]}, context)
        intake = IntakeResult(contract_snapshot_ref=published["ref"], chunks_ref=result["chunks_ref"],
                              clauses_ref=result["ref"], search_terms=("价款支付",))
        repository = ClauseRepository(context, intake, {})
        matching_units = [child["id"] for child in repository.child_records.values() if child["number"] == "1.1"]
        self.assertEqual(len(matching_units), 2)
        result = ClauseRetrievalAgent(self.root, lambda *_: [matching_units])(
            SearchTask(claim=context.claim, intake=intake))
        report = context.load(result.detail_refs[0], "clause-search")
        self.assertEqual(report["index_version"], pack["version"])
        self.assertEqual({row["contract_part"] for row in report["clauses"]}, {"special"})
        self.assertEqual({row["number"] for row in report["clauses"]}, {"1.1"})

    def test_broken_shared_library_preserves_usable_project_clauses(self):
        context, result, _ = self.split(AGREEMENT + SPECIAL)
        tools = build_frontend_tools(None, self.index)
        published = tools.invoke("embed_and_index", {"ref": result["chunks_ref"]}, context)
        intake = IntakeResult(contract_snapshot_ref=published["ref"], chunks_ref=result["chunks_ref"],
                              clauses_ref=result["ref"], search_terms=("专用合同条款第1.1款",))
        (version_dir(self.root, self.version) / "library.json").write_text("{", encoding="utf-8")
        _, new, pack = self.split(AGREEMENT + GENERAL + SPECIAL)
        self.assertEqual(new["general_terms"]["mode"], "project")
        self.assertTrue(new["gaps"] and any(node["number"] == "1.1" for node in pack["nodes"]))

        agent = ClauseRetrievalAgent.local(self.root)
        found = agent(SearchTask(claim=context.claim, intake=intake))
        self.assertEqual(found.status, "partial")
        self.assertTrue(any("通用条款" in gap for gap in found.gaps))
        report = context.load(found.detail_refs[0], "clause-search")
        self.assertTrue(any(clause["contract_part"] == "special" for clause in report["clauses"]))

    def test_separately_uploaded_general_terms_take_precedence_over_default(self):
        changed = GENERAL[:-1] + ["发包人应在收到申请后28日内支付价款。"]
        context, result, pack = self.split(AGREEMENT + SPECIAL, separate_general=changed)
        self.assertEqual(result["general_terms"]["mode"], "project")
        self.assertTrue(any(item["document_id"] == context.claim.document_ids[1]
                            and item["contract_part"] == "general" for item in pack["parents"]))

    def test_special_hierarchy_and_qualified_path_do_not_match_wrong_ancestor(self):
        general = GENERAL[:1] + ["1. 一般约定", "1.1 合同文件", "1.1.1 组成", "详见合同文件。"]
        special = SPECIAL[:1] + ["1. 一般约定", "1.1 合同文件", "1.1.1 组成", "双方应签署补充文件。",
                                 "3. 承包人", "3.1 一般义务", "3.1.1 报送资料", "承包人应报送资料。"]
        context, result, _ = self.split(general + special)
        published = build_frontend_tools(None, self.index).invoke("embed_and_index", {"ref": result["chunks_ref"]}, context)
        intake = IntakeResult(contract_snapshot_ref=published["ref"], chunks_ref=result["chunks_ref"],
                              clauses_ref=result["ref"], search_terms=("合同文件",))
        repository = ClauseRepository(context, intake, {})
        agent = ClauseRetrievalAgent(self.root, None)
        categories = agent.catalog_categories(repository)
        for scope in ("通用", "专用"):
            query = f"{scope}合同条款 → 第一章 → 第1.1条 → 第1.1.1款"
            report, *_ = agent.resolve_issue(repository, categories, query, query, [])
            exact = [hit for hit in report.hits if "条款路径直查" in hit.methods]
            self.assertEqual(report.path_lookup, "matched")
            self.assertEqual(len(exact), 1)
            self.assertEqual(repository.parents[exact[0].clause_id].contract_part,
                             "general" if scope == "通用" else "special")
            self.assertEqual(exact[0].evidence[0].clause_number, "1.1.1")
        wrong = "专用合同条款 → 第二章 → 第1.1条 → 第1.1.1款"
        report, *_ = agent.resolve_issue(repository, categories, wrong, wrong, [])
        self.assertEqual(report.path_lookup, "unmatched")
        self.assertFalse(any("条款号直查" in hit.methods for hit in report.hits))
        self.assertTrue(repository.exact_path_lookup("专用", ("3", "3.1", "3.1.1")))

    def test_root_article_alias_and_continuation_reference_do_not_create_duplicates(self):
        general = [GENERAL[0], "1. 一般约定", "1.1 开工条件", "由发包人负责。",
                   "1.2 通知", "依通用合同条款第1.1款办理。", "1.1 项〔开工条件〕约定办理。"]
        context, result, _ = self.split(general)
        clauses = context.load(result["ref"], "clauses")
        self.assertEqual([item["number"] for item in clauses].count("1.1"), 1)
        published = build_frontend_tools(None, self.index).invoke(
            "embed_and_index", {"ref": result["chunks_ref"]}, context)
        repository = ClauseRepository(context, IntakeResult(contract_snapshot_ref=published["ref"],
                                      chunks_ref=result["chunks_ref"], clauses_ref=result["ref"],
                                      search_terms=("通用条款第一条",)), {})
        article = repository.exact_lookup("第一条", part="通用")
        self.assertIn(repository.exact_lookup("第1.1项", part="通用")[0], article)
        self.assertGreater(len(article), 1)
        query = "通用合同条款第一条"
        agent = ClauseRetrievalAgent(self.root, None)
        result, *_ = agent.resolve_issue(repository, agent.catalog_categories(repository), query, query, [])
        heading = next(hit for hit in result.hits if hit.clause_id == article[0])
        self.assertEqual(heading.evidence[0].quote, "1. 一般约定")
