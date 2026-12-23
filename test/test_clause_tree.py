import unittest

from claims_workflow.clause_tree import build_postings, build_tree, extract_semantics, merge_trees
from claims_workflow.clause_tree_search import (
    MAX_CLAUSES, MIN_DIRECT, IssueTriple, dedupe_units, merge, search, search_issue,
)
SPAN = [{"page": 1, "block": 1, "bbox": None, "label": "text"}]


def prefix_rows(rows, prefix):
    return [dict(row, ordinal=f"{prefix}{row['ordinal']}",
                 parent=f"{prefix}{row['parent']}" if row.get("parent") is not None else None)
            for row in rows]


def fixture():
    rows = [
        {"ordinal": 1, "number": "第一部分", "level": 1, "parent": None,
         "lines": ["第一部分 合同协议书"], "source": SPAN, "document_id": "doc"},
        {"ordinal": 2, "number": "1.1", "level": 4, "parent": 1,
         "lines": ["1.1 图纸和承包人文件"], "source": SPAN, "document_id": "doc"},
        {"ordinal": 20, "number": "1.2", "level": 4, "parent": 1,
         "lines": ["1.2 其他约定"], "source": SPAN, "document_id": "doc"},
        {"ordinal": 30, "number": "1.3", "level": 4, "parent": 1,
         "lines": ["1.3 最深一级兜底"], "source": SPAN, "document_id": "doc"},
        {"ordinal": 31, "number": "1.3.1", "level": 5, "parent": 30,
         "lines": ["1.3.1 只有三级编号的条款，应作为该分支的检索单元。"], "source": SPAN, "document_id": "doc"},
    ]
    for index in range(1, 11):
        text = ("1.1.1.1 图纸会审记录应由承包人保存，图纸应符合强制性标准。"
                if index == 1 else f"1.1.1.{index} 工程款按进度支付。")
        rows.append({"ordinal": 2 + index, "number": f"1.1.1.{index}", "level": 5, "parent": 2,
                     "lines": [text], "source": SPAN, "document_id": "doc"})
    for index in range(1, 7):
        rows.append({"ordinal": 20 + index, "number": f"1.2.1.{index}", "level": 5, "parent": 20,
                     "lines": [f"1.2.1.{index} 图纸审查与通知义务。"], "source": SPAN, "document_id": "doc"})
    rows.append({"ordinal": 40, "number": "", "level": 5, "parent": 4,
                 "lines": ["未编号补充说明：资料应留存。"], "source": SPAN, "document_id": "doc"})
    return rows


class ClauseTreeTest(unittest.TestCase):
    def setUp(self):
        rows = fixture()
        self.tree = build_tree(rows, "doc")
        self.postings = build_postings(self.tree)

    def test_units_are_deepest_numeric_nodes(self):
        self.assertEqual(self.tree.unit_count, 17)
        self.assertNotIn("2", self.tree.units)
        self.assertIn("31", self.tree.units)
        self.assertEqual(self.tree.units["31"].number, "1.3.1")
        self.assertIsNone(self.tree.nodes["2"].unit_id)

    def test_unnumbered_clause_attached_to_nearest_unit(self):
        self.assertEqual(self.tree.unnumbered_count, 1)
        self.assertIn("未编号补充说明", self.tree.units["4"].text)

    def test_keyword_recall_does_not_add_unrelated_siblings(self):
        recall = search(self.tree, [IssueTriple(event_keyword="图纸会审")])[0]
        self.assertEqual(recall.hits[0].number, "1.1.1.1")
        self.assertEqual(recall.hits[0].via, ("关键词",))
        self.assertNotIn("1.1.1.2", [hit.number for hit in recall.hits])

    def test_keyword_and_semantic_routes_each_contribute_candidates(self):
        recall = search_issue(self.tree, IssueTriple(event_keyword="图纸会审"),
                              dense_scores={"31": 0.80})
        channels = {hit.unit_id: hit.via for hit in recall.hits}
        self.assertEqual(channels["3"], ("关键词",))
        self.assertEqual(channels["31"], ("语义",))

    def test_extract_semantics_for_trial_run_material_and_ip(self):
        self.assertEqual(extract_semantics("试车中的责任，因设计原因导致试车达不到验收要求"),
                         ("试车", "验收"))
        material = extract_semantics("材料或工程设备不符合要求的，承包人有权拒绝并拒收")
        self.assertEqual(material[0], "材料设备")
        self.assertIn(material[1], ("拒绝", "提供"))
        self.assertEqual(extract_semantics("关于发包人提供的图纸，著作权归发包人所有"),
                         ("著作权", "归属"))

    def test_direct_requires_object_and_action(self):
        rows = [
            {"ordinal": 1, "number": "1.9", "level": 4, "parent": None,
             "lines": ["1.9 其他"], "source": SPAN, "document_id": "doc"},
            {"ordinal": 2, "number": "1.9.1", "level": 5, "parent": 1,
             "lines": ["图纸会审记录应由承包人保存。"], "source": SPAN, "document_id": "doc"},
            {"ordinal": 3, "number": "1.9.2", "level": 5, "parent": 1,
             "lines": ["图纸著作权归发包人所有。"], "source": SPAN, "document_id": "doc"},
        ]
        tree = build_tree(rows, "doc")
        recall = search_issue(tree, IssueTriple(event_keyword="图纸会审"),
                              dense_scores={"2": 0.70, "3": 0.90})
        relevance = {hit.number: hit.relevance for hit in recall.hits}
        self.assertEqual(relevance["1.9.1"], "direct")
        self.assertEqual(relevance["1.9.2"], "supporting")
        self.assertEqual(recall.direct_count, 1)

    def test_insufficient_direct_not_padded(self):
        recall = search(self.tree, [IssueTriple(event_keyword="图纸会审")])[0]
        self.assertTrue(recall.evidence_insufficient)
        self.assertLess(recall.direct_count, MIN_DIRECT)
        self.assertTrue(any("未达" in gap for gap in recall.gaps))
        self.assertTrue(all("关键词" in hit.via for hit in recall.hits if hit.relevance == "direct"))

    def test_number_is_not_a_bypass(self):
        rows = [
            {"ordinal": 1, "number": "1.9", "level": 4, "parent": None,
             "lines": ["1.9 其他"], "source": SPAN, "document_id": "doc"},
            {"ordinal": 2, "number": "1.9.1", "level": 5, "parent": 1,
             "lines": ["工程款按进度支付。"], "source": SPAN, "document_id": "doc"},
        ]
        tree = build_tree(rows, "doc")
        recall = search_issue(tree, IssueTriple(event_keyword="1.9.1 图纸会审"))
        self.assertEqual(recall.direct_count, 0)

    def test_cross_document_same_number_dedupe(self):
        base = [{"ordinal": 1, "number": "1.9", "level": 4, "parent": None,
                 "lines": ["1.9 其他"], "source": SPAN, "document_id": "doc"}]
        project = base + [{"ordinal": 2, "number": "1.9.1", "level": 5, "parent": 1,
                           "lines": ["图纸会审记录应由承包人保存。"], "source": SPAN, "document_id": "doc"}]
        same = base + [{"ordinal": 2, "number": "1.9.1", "level": 5, "parent": 1,
                        "lines": ["图纸会审记录应由承包人保存。"], "source": SPAN, "document_id": "doc"}]
        different = base + [{"ordinal": 2, "number": "1.9.1", "level": 5, "parent": 1,
                             "lines": ["图纸会审记录由发包人保存。"], "source": SPAN, "document_id": "doc"}]
        for general, identical in ((same, 1), (different, 0)):
            tree = merge_trees([build_tree(prefix_rows(project, "P:"), "project"),
                                build_tree(prefix_rows(general, "G:"), "general")])
            recall = search_issue(tree, IssueTriple(event_keyword="图纸会审"))
            self.assertEqual(recall.suppressed_identical, identical)
            self.assertEqual(recall.overridden_count, 1 - identical)
            self.assertNotIn("G:2", [hit.unit_id for hit in recall.hits])
            self.assertIn("P:2", [hit.unit_id for hit in recall.hits])

    def test_twelve_clause_cap(self):
        recall = search(self.tree, [IssueTriple(event_keyword="图纸审查 通知 承包人 标准")])[0]
        self.assertLessEqual(len(recall.hits), MAX_CLAUSES)
        self.assertGreaterEqual(recall.candidate_count, 6)

    def test_merge_dedupes_and_keeps_issue_labels(self):
        recalls = search(self.tree, [IssueTriple(event_keyword="图纸会审"),
                                     IssueTriple(event_keyword="图纸审查")])
        merged = merge(recalls)
        ids = [item.unit_id for item in merged]
        self.assertEqual(len(ids), len(set(ids)))
        target = [item for item in merged if item.number == "1.1.1.1"][0]
        self.assertEqual(len(target.issues), 2)
        self.assertEqual(target.relevance, "direct")


if __name__ == "__main__":
    unittest.main()
