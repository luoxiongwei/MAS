from types import SimpleNamespace as Row
import unittest

from claims_workflow.agent.report_agent import checked_finish


class ReportRepairTests(unittest.TestCase):
    def setUp(self):
        self.report = Row(assessment=None, sources={"c": Row(kind="clause")})
        self.delivery = Row(
            litigation_rights=[Row(right_id="r", basis=[Row(ref="c", quote="（5）暂停施工。")])],
            amounts=[Row(item_id=i, right_ids=["r"], name=i, reason="原因") for i in "ab"])
        self.args = dict(reason="复核", paragraphs=[dict(right_id="r", ref="c", numbers=[5])],
                         sections=[dict(title="停工", reason="原因", ids=["a", "b"])])

    def test_single_part(self):
        result, warnings = checked_finish(self.args, self.report, self.delivery)
        self.assertFalse(warnings)
        self.assertEqual(result.paragraphs[0].numbers, (5,))

    def test_invalid_locator_keeps_group(self):
        self.args["paragraphs"][0]["numbers"] = [2]
        result, warnings = checked_finish(self.args, self.report, self.delivery)
        self.assertTrue(warnings)
        self.assertFalse(result.paragraphs)
        self.assertEqual(result.sections[0].ids, ("a", "b"))

    def test_bad_group_keeps_valid_edits_and_covers_each_item_once(self):
        self.args["sections"][0]["ids"] = ["a"]
        self.args["sections"].extend([{}, dict(title="重复", reason="重复", ids=["a", "b"])])
        result, warnings = checked_finish(self.args, self.report, self.delivery)
        self.assertTrue(warnings)
        self.assertEqual(len(result.paragraphs), 1)
        self.assertEqual(result.sections[0].title, "停工")
        self.assertTrue(result.sections[1].conditional)
        self.assertEqual([s.ids for s in result.sections], [("a",), ("b",)])
