import unittest
from adaptive_rag.metrics import (
    exact_match, f1_score_text, rrf_fuse,
    calc_precision_at_k, calc_recall_at_k,
    calc_faithfulness, calc_hallucination_rate,
)


class MetricsTests(unittest.TestCase):
    def test_answer_scores(self):
        self.assertEqual(exact_match("The answer", "answer"), 1.0)
        self.assertEqual(f1_score_text("red", "blue"), 0.0)
        self.assertAlmostEqual(f1_score_text("red blue", "red"), 2 / 3)

    def test_title_relevance(self):
        chunks = [(0.9, {"title": "A"}), (0.8, {"title": "C"})]
        self.assertEqual(calc_precision_at_k(chunks, ["A", "B"]), 0.5)
        self.assertEqual(calc_recall_at_k(chunks, ["A", "B"]), 0.5)

    def test_empty_retrieval(self):
        self.assertEqual(calc_precision_at_k([], ["A"]), 0.0)
        self.assertEqual(calc_recall_at_k([], ["A"]), 0.0)

    def test_claim_labels(self):
        checks = [{"label": label} for label in ("entailment", "neutral", "contradiction")]
        self.assertAlmostEqual(calc_faithfulness(checks), 1 / 3)
        self.assertAlmostEqual(calc_hallucination_rate(checks), 1 / 3)

    def test_fusion(self):
        a, b, c = ({"chunk_id": x} for x in ("a", "b", "c"))
        results = rrf_fuse([[(1, a), (0.5, b)], [(1, c), (0.5, b)]])
        self.assertEqual(results[0][1]["chunk_id"], "b")
        self.assertEqual(len(results), 3)
        self.assertEqual(rrf_fuse([]), [])


if __name__ == "__main__":
    unittest.main()
