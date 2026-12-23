import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from claims_workflow.contract_structure import clean_contract_lines
from claims_workflow.contracts import RunInput
from claims_workflow.frontend_tools import ToolContext, build_frontend_tools


class ContractStructureTests(unittest.TestCase):
    def test_directory_without_agreement_heading_and_numbered_footers(self):
        blocks = [
            {"page": 1, "text": "封面\n目录\n第一条 工期……2"},
            {"page": 2, "text": "第一条 工期\n双方应按约定开工。"},
            {"page": 3, "text": "第二条 工程款\n甲方应按月支付。"},
            {"page": 4, "text": "第三条 质量\n乙方应达到约定标准。"},
        ]
        for page in range(2, 5):
            blocks.extend([
                {"page": page, "text": str(page - 1), "bbox": (20, 85, 25, 91)},
                {"page": page, "text": "夸克扫描王", "bbox": (30, 95, 44, 100)},
            ])
        lines, skipped = clean_contract_lines(blocks)
        self.assertEqual(len(lines), 6)
        self.assertEqual(skipped, {"front_matter": 3, "page_furniture": 3, "scan_watermark": 3})
        self.assertEqual(lines[0][1]["page"], 2)

    def test_cleaning_preserves_true_headings_locators_and_excludes_attachments(self):
        blocks = [
            {"page": 1, "text": "示范文本说明\n目录\n七、承诺……4"},
            {"page": 2, "text": "第一 一部分 合同协议书\n发包人：甲方\n六、合同文件构成\n（8）其他合同文件"},
            {"page": 3, "text": "七、承诺\n发包人按照约定支付价款。\n2.承包人履行保修义务。",
             "bbox": (10, 40, 100, 90)},
            {"page": 3, "text": "第3页"},
            {"page": 3, "text": "夸克扫描王"},
            {"page": 4, "text": "八、数量\n7"},
            {"page": 5, "text": "附件1：支付安排\n第一条 进度款于每月末支付。"},
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory)
            claim = RunInput(project_id="test", matter_id="matter", revision_id="1",
                             statement="示例", document_ids=("doc",))
            context = ToolContext(claim, path, path)
            parsed = context.save("parsed", [{"document_id": "doc", "blocks": blocks, "total_pages": 5,
                                              "missing_pages": [], "low_confidence_pages": [5]}])
            registry = build_frontend_tools(None)
            result = registry.invoke("split_clauses", {"ref": parsed, "contract_document_ids": ["doc"]}, context)
            chunks = context.load(result["chunks_ref"], "chunks")

        parents = chunks["parents"]
        pledge = next(parent for parent in parents if parent["number"] == "七、")
        self.assertEqual(pledge["path"][0], "第一部分 合同协议书")
        self.assertIn("2.承包人履行保修义务。", pledge["text"])
        self.assertNotIn("（8）", pledge["text"])
        self.assertEqual(pledge["source"], [{"block": 3, "page": 3, "bbox": [10, 40, 100, 90], "label": None}])
        self.assertFalse(any(parent["section_kind"] == "attachment" or "每月末" in parent["text"]
                            for parent in parents))
        self.assertTrue(any(parent["text"].endswith("\n7") for parent in parents))
        all_text = "\n".join(parent["text"] for parent in parents)
        for noise in ("目录", "示范文本说明", "第3页", "夸克扫描王"):
            self.assertNotIn(noise, all_text)
        self.assertEqual(chunks["page_coverage"][0]["low_confidence_pages"], [5])
        self.assertEqual(chunks["cleaning"]["doc"], {"attachment_lines": 2, "front_matter": 3, "page_furniture": 1, "scan_watermark": 1})

    def test_attachment_index_excludes_tail_preserving_body_on_same_page(self):
        blocks = [
            {"page": 45, "text": "人民法院起诉。\n附件\n协议书附件：\n附件1：付款计划\n专用合同条款附件："
             "\n附件2：保修条款\n附件3：索赔要求\nQ夸克扫描王"},
            {"page": 46, "text": "附件1：付款计划\n每月末支付。\n附件2：保修条款\n按期保修。"},
        ]
        lines, skipped = clean_contract_lines(blocks)
        self.assertEqual(skipped, {"scan_watermark": 1, "attachment_lines": 10})
        self.assertEqual([line for line, source, _ in lines if source["page"] == 45], ["人民法院起诉。"])
        self.assertEqual([line for line, _, section in lines if section == "attachment"],
                         [])

    def test_new_ocr_watermark_variants_preserve_sentence_and_flag_unknown(self):
        blocks = [{"page": 1, "text": "第十二条 付款\n依法办理。\nO夸克扫描王\n"
                   "０夸 克 扫 描 王\nX夸克扫描王\n乙方提交夸克扫描王生成的清晰文件。", "label": "ocr"}]
        lines, audit = clean_contract_lines(blocks)
        self.assertEqual([text for text, *_ in lines],
                         ["第十二条 付款", "依法办理。", "X夸克扫描王", "乙方提交夸克扫描王生成的清晰文件。"])
        self.assertEqual(audit, {"scan_watermark": 2, "suspected_watermark": 1})
