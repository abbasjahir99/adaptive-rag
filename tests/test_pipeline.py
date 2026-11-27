import unittest
from adaptive_rag.pipeline import choose_route, run_adaptive, REFUSAL


class PipelineTests(unittest.TestCase):
    def test_routing(self):
        self.assertEqual(choose_route("simple", 0.9, 0.2), "refuse")
        self.assertEqual(choose_route("simple", 0.9, 0.8), "direct")
        self.assertEqual(choose_route("simple", 0.4, 0.8), "standard")
        self.assertEqual(choose_route("medium", 0.4, 0.8), "multi_step")

    def test_dispatch(self):
        for route, expected in [("direct", [1]), ("standard", [5]),
                                ("multi_step", ["multi"]), ("refuse", [])]:
            with self.subTest(route=route):
                calls = []
                def retrieve(q, k_final):
                    calls.append(k_final)
                    return [(1, {"title": "A"})]
                def generate(q, evidence):
                    return "answer", evidence
                def multi(q):
                    calls.append("multi")
                    return "answer", [(1, {"title": "A"})], []
                result = run_adaptive(
                    "question", route, retrieve=retrieve, generate=generate,
                    multi_step=multi, verify=lambda a, e: [{"label": "entailment"}],
                )
                self.assertEqual(calls, expected)
                self.assertEqual(result["route"], route)
                self.assertEqual(result["answer"], REFUSAL if route == "refuse" else "answer")
                self.assertFalse(result["corrected"])

    def test_correction_is_bounded(self):
        calls = []
        def retrieve(q, k_final):
            calls.append(k_final)
            return [(1, {"title": "A"})]
        result = run_adaptive(
            "question", "direct", retrieve=retrieve,
            generate=lambda q, e: ("answer", e),
            multi_step=lambda q: self.fail("unexpected multi-step"),
            verify=lambda a, e: [{"label": "neutral"}],
        )
        self.assertEqual(calls, [1, 5])
        self.assertTrue(result["corrected"])
        self.assertEqual(result["checks"][0]["label"], "neutral")


if __name__ == "__main__":
    unittest.main()
