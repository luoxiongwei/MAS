import json
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import patch

from claims_workflow.tools.context_views import intake_view, analysis_view, attempt_view, report_view
from claims_workflow.agent.report_agent import checked_finish, repair_locations


@patch.dict("os.environ", MAS_CONTEXT="analysis,contract,cases,report,repair")
class ContextTests(unittest.TestCase):
    @patch.dict("os.environ", MAS_CONTEXT="front")
    def test_front_after_split(self):
        rows = [{"result": {"documents": [{"preview": "raw", "id": "d"}],
                            "facts": ["event"], "blocks": ["raw"], "ref": "internal"}}]
        self.assertEqual(intake_view(rows, split_ready=True),
                         [{"result": {"facts": ["event"], "documents": [{"id": "d"}]}}])
        self.assertIn("raw", json.dumps(intake_view(rows, split_ready=False)))

    def test_replay_compound_and_budget_resume(self):
        import httpx
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from claims_workflow.workflow.context_replay import replay
        from claims_workflow.workflow.run_budget import RunBudget
        from claims_workflow.agent.analysis_agent import AnalysisPolicyError

        with TemporaryDirectory() as folder, patch.dict("os.environ", MAS_MAX_CALLS="2"):
            folder = Path(folder)
            msg = {"messages":[{"content":json.dumps({"pages": [], "history": [], "feedback": None})}]}
            (folder / "cases-in-1.json").write_text(json.dumps(msg), encoding="utf-8")
            display = StringIO()
            with redirect_stdout(display):
                replay(folder)
            self.assertIn("cases 1", display.getvalue())
            budget = RunBudget(folder, "thread", {"actions":[{}]})
            budget.before(None)
            budget.after(httpx.Response(200, json={"usage":{"total_tokens":123}}))
            restored = RunBudget(folder, "thread", {})
            self.assertEqual(restored.snapshot(), {"calls":2, "tokens":123, "unreported":0})
            with self.assertRaises(AnalysisPolicyError):
                restored.before(None)

    def test_snapshot(self):
        steps = [{"query": "a", "result": {"source_count": 2}}, {"result": {"source_count": 1}}]
        for role in ("cases", "contract"):
            self.assertEqual(steps, attempt_view(steps, role, False))
            view = attempt_view(steps, role, True)
            self.assertNotIn("result", view[0])
            self.assertEqual(view[-1], steps[-1])
            self.assertIn("result", steps[0])

    def test_stale_and_read(self):
        data = dict(submitted_issues=[dict(title="许可", issue_id="i", rights=["old"])],
                    stale_issues=["i"], observations=[dict(tool="read_evidence", result=dict(ref="x", text="old")),
                    dict(tool="submit_issue"), dict(tool="ask_user")])
        self.assertNotIn("old", json.dumps(analysis_view(data)))
        self.assertIn("old", json.dumps(data))
        with patch.dict("os.environ", MAS_CONTEXT=""):
            self.assertIs(analysis_view(data), data)

    def test_focus_restore(self):
        data = dict(issue_catalog={"a": {}, "b": {"token": "other"}},
                    case_guide=[{"blocks": {"s": {"recommended_for": ["b"]}}}],
                    submitted_issues=[dict(issue_id="b", title="补款", rights=["迟延利息"])], stale_issues=[],
                    observations=[dict(tool="focus_issue", result={"issue_id": "a"})])
        self.assertNotIn("other", json.dumps(analysis_view(data)))
        self.assertNotIn("rights", analysis_view(data)["submitted_issues"][0])
        self.assertFalse(analysis_view(data)["case_guide"][0]["blocks"])
        data["observations"].append(dict(tool="focus_issue", result={"issue_id": "*"}))
        self.assertIn("rights", analysis_view(data)["submitted_issues"][0])
        self.assertEqual(analysis_view(data)["case_guide"], data["case_guide"])
        self.assertIn("other", json.dumps(analysis_view(data)))

    def test_report(self):
        data = dict(issues=[dict(decision_notes=[{"ref": "id", "quote": "text"}])])
        self.assertEqual(report_view(data, True)["issues"][0]["decision_notes"], [{"ref": "id"}])
        self.assertIn("quote", data["issues"][0]["decision_notes"][0])

    def test_repair(self):
        report = Obj(assessment=None, sources={"c": Obj(kind="clause")})
        delivery = Obj(litigation_rights=[Obj(right_id="r", basis=[Obj(ref="c", quote="（5）停工")])],
                       amounts=[Obj(item_id="a", right_ids=[])])
        args = dict(reason="核对", paragraphs=[dict(right_id="r", ref="c", numbers=[9])],
                    sections=[dict(ids=["a"], title="停工", reason="缺证")])
        decision, warnings = checked_finish(args, report, delivery)
        for number in (5, 9):
            def policy(**kwargs):
                self.assertIn("repair", kwargs["inputs"])
                return Obj(name="finish_report", arguments=dict(reason="核对",
                    paragraphs=[dict(right_id="r", ref="c", numbers=[number])]))
            updated, errors = repair_locations(policy, args, report, delivery, decision, warnings)
            self.assertEqual(updated.sections, decision.sections)
            self.assertEqual(bool(errors), number == 9)
            self.assertEqual(len(updated.paragraphs), int(number == 5))
