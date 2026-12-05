import sys
import unittest
from pathlib import Path
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate_retrieval import score_case


class RetrievalEvaluationTests(unittest.TestCase):
    def test_curated_dataset_has_fifty_cases_with_sources(self) -> None:
        cases_path = Path(__file__).resolve().parents[1] / "evaluation" / "retrieval_cases.jsonl"
        cases = [
            json.loads(line)
            for line in cases_path.read_text(encoding="utf-8").splitlines()
        ]

        self.assertEqual(len(cases), 50)
        self.assertTrue(all(case["relevant_sources"] for case in cases))

    def test_metrics_reflect_multiple_relevant_documents_and_rank(self) -> None:
        scores = score_case(
            {"a.md", "b.md"},
            ["c.md", "a.md", "b.md"],
            (1, 3, 5),
        )

        self.assertEqual(scores["recall_at_1"], 0.0)
        self.assertEqual(scores["recall_at_3"], 1.0)
        self.assertEqual(scores["reciprocal_rank"], 0.5)

    def test_metrics_are_zero_when_nothing_relevant_is_retrieved(self) -> None:
        scores = score_case({"a.md"}, ["b.md"], (1, 3, 5))

        self.assertEqual(scores["recall_at_1"], 0.0)
        self.assertEqual(scores["reciprocal_rank"], 0.0)


if __name__ == "__main__":
    unittest.main()
