import unittest
from claims_workflow.tools.retrieval_quality import evaluate


class EvaluationTests(unittest.TestCase):
    def test_labels_required(self):
        with self.assertRaises(ValueError):
            evaluate(["unknown"], {"x": 3}, 1)

    def test_rank_and_recall(self):
        grades = dict(a=0, b=3, c=2)
        result = evaluate("aab", grades, 2)
        self.assertEqual(result["precision"], .5)
        self.assertEqual(result["recall"], .5)
        self.assertEqual(result["reciprocal_rank"], .5)
        self.assertLess(result["ndcg"], 1)
        self.assertEqual(evaluate("bca", grades, 2)["ndcg"], 1)
