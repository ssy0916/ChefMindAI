import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate_answers import summarize_reviews


class AnswerEvaluationTests(unittest.TestCase):
    def test_report_summarizes_human_answer_and_citation_reviews(self) -> None:
        report = summarize_reviews(
            [
                {
                    "strategy": "hybrid",
                    "answer_correct": True,
                    "citation_correct": False,
                    "response_latency_ms": 100,
                },
                {
                    "strategy": "hybrid",
                    "answer_correct": False,
                    "citation_correct": True,
                    "response_latency_ms": 300,
                },
            ]
        )

        self.assertEqual(report["hybrid"]["answer_accuracy"], 0.5)
        self.assertEqual(report["hybrid"]["citation_accuracy"], 0.5)
        self.assertEqual(report["hybrid"]["mean_latency_ms"], 200)
        self.assertEqual(report["hybrid"]["p95_latency_ms"], 300)

    def test_report_does_not_invent_scores_for_unreviewed_answers(self) -> None:
        report = summarize_reviews(
            [
                {
                    "strategy": "vector",
                    "answer_correct": None,
                    "citation_correct": None,
                    "response_latency_ms": 150,
                }
            ]
        )

        self.assertIsNone(report["vector"]["answer_accuracy"])
        self.assertIsNone(report["vector"]["citation_accuracy"])


if __name__ == "__main__":
    unittest.main()
