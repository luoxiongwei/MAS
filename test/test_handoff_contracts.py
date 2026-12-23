import json
import unittest
from types import SimpleNamespace

from pydantic import ValidationError

from claims_workflow.case_contracts import ManualSlice
from claims_workflow.catalog_contracts import IssueCatalog
from claims_workflow.tool_contracts import LinkOutput
from claims_workflow.tools.case_library import slice_contents
from claims_workflow.tools.frontend_tools import ArtifactArgs, Tool, ToolFailure, ToolRegistry


class HandoffTests(unittest.TestCase):
    def test_registry_does_not_coerce_or_leak_invalid_outputs(self):
        for output in ({"ref": "x"}, {"ref": "x", "unresolved": "1"},
                       {"ref": "x", "unresolved": 1, "extra": "secret"}, {"ref": "x", "unresolved": -1}):
            registry = ToolRegistry({"check": Tool("test", ArtifactArgs, lambda *_: output, LinkOutput)})
            self.assertIn("unresolved", registry.output_schemas()["check"]["required"])
            with self.assertRaises(ToolFailure) as error:
                registry.invoke("check", {"ref": "sample"}, None)
            self.assertEqual(error.exception.code, "invalid_tool_output")
            self.assertNotIn("secret", str(error.exception))

    def test_segment_ownership_offsets_and_missing_summary(self):
        raw = dict(slice_id="001-A", event="段落内容" * 270, warning="注意", summary="",
                   related_laws="材料所列法条", keywords=["付款"], responsibility="付款义务")
        raw["contents"] = slice_contents(raw)
        ManualSlice.model_validate_json(json.dumps(raw))
        for change in ("id", "start", "missing", "summary"):
            broken = json.loads(json.dumps(raw))
            fields = broken["contents"]
            if change == "id":
                fields["related_laws"]["id"] = "002-A:related_laws"
            elif change == "start":
                fields["event"]["parts"][0]["start"] += 1
            elif change == "missing":
                fields["event"].pop("parts")
            else:
                fields.pop("summary")
            with self.assertRaises(ValidationError):
                ManualSlice.model_validate_json(json.dumps(broken))

    def test_catalog_checks_refs_against_real_issue_and_field(self):
        clause = dict(ref="c", part="general", number="12", title="价款")
        case = dict(docket="案甲", slice_id="001-A", matched=None, compare=None,
                    refs={"event": ["e"], "responsibility": "r"})
        data = {"付款": dict(direct=[clause], supporting=[], cases=[case])}
        rows = {"c": SimpleNamespace(kind="clause", locator={"issues": ["付款"]})}
        for ref, field in (("e", "event"), ("r", "responsibility")):
            rows[ref] = SimpleNamespace(kind="case", locator=dict(
                issue="付款", docket="案甲", slice_id="001-A", field=field))
        self.assertEqual(IssueCatalog.checked(data, rows), data)
        for key, value in (("issue", "质量"), ("field", "warning"), ("docket", "案乙"), ("slice_id", "002-A")):
            with self.subTest(key=key):
                before = rows["e"].locator[key]
                rows["e"].locator[key] = value
                with self.assertRaises(ValueError):
                    IssueCatalog.checked(data, rows)
                rows["e"].locator[key] = before
        data["付款"]["supporting"].append(clause)
        with self.assertRaises(ValueError):
            IssueCatalog.checked(data, rows)
