import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from fastapi.testclient import TestClient

from claims_workflow.contracts import RunInput
from claims_workflow.frontend_jobs import save_status
from claims_workflow.intake_web import create_app


class IntakeTests(unittest.TestCase):
    statement = "发包人承诺补足规划许可证，我方签约施工。\n工程多次因缺证停工，我方提出解除合同并要求支付工程款。"
    pdf = b"%PDF-1.7\nExample file for upload validation\n"
    png = b"\x89PNG\r\n\x1a\nExample file for upload validation\n"

    def test_two_fields_preserve_statement_and_all_attachments(self):
        with TemporaryDirectory() as folder, TestClient(create_app(Path(folder))) as client:
            result = client.post("/api/intakes", data={"statement": self.statement}, files=[
                ("documents", ("施工合同.pdf", self.pdf)),
                ("documents", ("现场记录.png", self.png)),
            ])
            self.assertEqual(result.status_code, 201, result.text)
            receipt = result.json()
            run_input = RunInput.model_validate_json(json.dumps(receipt["run_input"]))
            self.assertEqual(run_input.statement, self.statement)
            self.assertEqual(receipt["claimant_role"], "承包人")
            self.assertEqual([item["role"] for item in receipt["documents"]], ["unclassified"] * 2)
            self.assertEqual(run_input.document_ids, tuple(doc["id"] for doc in receipt["documents"]))
            self.assertEqual(client.get(f"/api/intakes/{run_input.matter_id}").json(), receipt)
            stored = Path(folder) / run_input.matter_id / f"{run_input.document_ids[0]}.pdf"
            self.assertEqual(stored.read_bytes(), self.pdf)

    def test_validation_leaves_no_partial_record(self):
        with TemporaryDirectory() as folder, TestClient(create_app(Path(folder))) as client:
            empty = client.post("/api/intakes", data={"statement": "   "}, files={"documents": ("合同.pdf", self.pdf)})
            self.assertEqual(empty.status_code, 422)
            missing = client.post("/api/intakes", data={"statement": self.statement})
            self.assertEqual(missing.status_code, 422)
            invalid = client.post("/api/intakes", data={"statement": self.statement}, files=[
                ("documents", ("合同.pdf", self.pdf)), ("documents", ("假文件.pdf", b"not a PDF")),
            ])
            self.assertEqual(invalid.status_code, 422)
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_existing_receipt_remains_readable(self):
        with TemporaryDirectory() as folder, TestClient(create_app(Path(folder))) as client:
            matter_id = uuid4().hex
            directory = Path(folder) / matter_id
            directory.mkdir()
            old_receipt = {"form": {"project_id": "P-017"}, "documents": [], "run_input": {"matter_id": matter_id}}
            (directory / "receipt.json").write_text(json.dumps(old_receipt), encoding="utf-8")
            self.assertEqual(client.get(f"/api/intakes/{matter_id}").json(), old_receipt)

    def test_intake_schedules_frontend_and_exposes_result(self):
        def run_job(claim, directory, key, indexer):
            self.assertEqual(claim.statement, self.statement)
            save_status(directory / claim.matter_id / "frontend.json", {"status": "partial", "actions": []})

        with TemporaryDirectory() as folder, TestClient(create_app(Path(folder), api_key="test", run_job=run_job)) as client:
            result = client.post("/api/intakes", data={"statement": self.statement},
                                 files={"documents": ("合同.pdf", self.pdf)})
            self.assertEqual(result.status_code, 201, result.text)
            matter_id = result.json()["run_input"]["matter_id"]
            self.assertEqual(client.get(f"/api/intakes/{matter_id}/frontend").json()["status"], "partial")
