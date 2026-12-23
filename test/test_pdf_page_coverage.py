import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from claims_workflow.frontend_backends import LocalDocumentParser
from claims_workflow.frontend_tools import Block, Parsed


class PdfPageCoverageTests(unittest.TestCase):
    def test_low_memory_pdf_bypasses_layout_and_releases_ocr(self):
        parser = LocalDocumentParser(low_memory=True)
        parser.layout = MagicMock()
        parser._ocr = object()
        parser.pdf_without_layout = MagicMock(return_value=Parsed(document_id="contract", blocks=()))
        parser(Path("contract.pdf"), "contract")
        parser.layout.assert_not_called()
        parser.pdf_without_layout.assert_called_once_with(Path("contract.pdf"), "contract")
        self.assertIsNone(parser._ocr)

    def test_partial_layout_recovers_missing_pages_and_records_unreadable_and_low_pages(self):
        docling = Parsed(document_id="contract", parser_version="docling-test", blocks=(
            Block(text="保留原版式", page=1, bbox=(10, 10, 80, 20)),
            Block(text="原低置信文本", page=4),
        ), low_confidence_pages=(4,))
        document = MagicMock()
        document.__enter__.return_value = document
        document.__len__.return_value = 4
        pages = [MagicMock() for _ in range(4)]
        document.__getitem__.side_effect = pages.__getitem__
        for page in pages:
            page.get_textpage.return_value.get_text_range.return_value = ""

        progress = MagicMock()
        parser = LocalDocumentParser(progress=progress)
        parser.layout = MagicMock(return_value=docling)
        parser.ocr = MagicMock(side_effect=[
            ([Block(text="补回的文本", page=2)], False),
            ([], False),
            ([Block(text="仍然低置信", page=4)], True),
        ])
        pdfium = SimpleNamespace(PdfDocument=MagicMock(return_value=document), PdfiumError=OSError)
        with patch.dict(sys.modules, {"pypdfium2": pdfium}), patch(
            "claims_workflow.frontend_backends.version", return_value="test"
        ):
            result = parser(Path("contract.pdf"), "contract")
        self.assertEqual(result.total_pages, 4)
        self.assertEqual(result.missing_pages, (3,))
        self.assertEqual(result.low_confidence_pages, (4,))
        self.assertEqual([block.page for block in result.blocks], [1, 2, 4])
        self.assertEqual(result.blocks[0], docling.blocks[0])
        self.assertEqual(result.blocks[-1], docling.blocks[-1])
        self.assertEqual(parser.ocr.call_count, 3)
        self.assertIn("PDF 页码：3", " ".join(result.gaps))
