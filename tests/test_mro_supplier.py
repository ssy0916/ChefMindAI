import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_mro_dataset  # noqa: E402
import experiment_mro_supplier_recommendation as mro  # noqa: E402

DATASET = Path(__file__).resolve().parents[1] / "evaluation" / "datasets" / "inquiry_samples.csv"


def quote(**overrides) -> dict:
    base = {
        "inquiry_id": "INQ-0001",
        "category": "轴承",
        "spec": "深沟球轴承 6205-2RS",
        "quantity": 100,
        "region": "华东",
        "required_delivery_days": 5,
        "supplier_id": 101,
        "supplier_name": "供应商A",
        "price": 10.0,
        "delivery_days": 3,
        "spec_match": 0.9,
        "supplier_rating": 4.6,
        "on_time_rate": 0.95,
        "same_region": 1,
        "historical_orders": 100,
        "selected": 0,
        "relevance_grade": 0,
    }
    base.update(overrides)
    return base


class MroScoringTests(unittest.TestCase):
    def test_rule_score_orders_best_supplier_first(self) -> None:
        quotes = [
            quote(supplier_id=1, price=12.0, delivery_days=8, supplier_rating=4.0, on_time_rate=0.85, spec_match=0.7, same_region=0),
            quote(supplier_id=2, price=10.0, delivery_days=3, supplier_rating=4.8, on_time_rate=0.98, spec_match=0.95, same_region=1),
            quote(supplier_id=3, price=10.5, delivery_days=4, supplier_rating=4.3, on_time_rate=0.9, spec_match=0.8, same_region=0),
        ]
        ranked = mro.score_rule(quotes)
        self.assertEqual(ranked[0]["supplier_id"], 2)
        for item in ranked:
            # 输出契约字段
            self.assertIn("supplier_id", item)
            self.assertIn("price", item)
            self.assertIn("delivery_days", item)
            self.assertIn("match_score", item)
            self.assertIn("recommendation_score", item)
            self.assertGreaterEqual(item["recommendation_score"], 0.0)
            self.assertLessEqual(item["recommendation_score"], 1.0)

    def test_weights_change_ranking(self) -> None:
        quotes = [
            quote(supplier_id=1, price=8.0, delivery_days=12, supplier_rating=4.0, on_time_rate=0.85, spec_match=0.7, same_region=0),
            quote(supplier_id=2, price=12.0, delivery_days=2, supplier_rating=4.9, on_time_rate=0.99, spec_match=0.95, same_region=1),
        ]
        price_heavy = mro.score_rule(
            quotes,
            {"price": 0.9, "delivery": 0.02, "quality": 0.03, "spec_match": 0.03, "same_region": 0.02},
        )
        quality_heavy = mro.score_rule(
            quotes,
            {"price": 0.02, "delivery": 0.3, "quality": 0.4, "spec_match": 0.2, "same_region": 0.08},
        )
        self.assertEqual(price_heavy[0]["supplier_id"], 1)
        self.assertEqual(quality_heavy[0]["supplier_id"], 2)


class MroMetricTests(unittest.TestCase):
    def test_ndcg_with_graded_relevance(self) -> None:
        grades = {1: 3, 2: 2, 3: 1, 4: 0}
        self.assertAlmostEqual(mro.ndcg_at_k([1, 2, 3, 4], grades, 3), 1.0)
        lower = mro.ndcg_at_k([4, 3, 2, 1], grades, 3)
        self.assertLess(lower, 1.0)
        self.assertGreater(lower, 0.0)

    def test_precision_recall(self) -> None:
        self.assertAlmostEqual(mro.precision_at_k([1, 2, 3], {2, 4}, 3), 1 / 3)
        self.assertAlmostEqual(mro.recall_at_k([1, 2, 3], {2, 4}, 3), 0.5)
        self.assertEqual(mro.recall_at_k([1], set(), 3), 0.0)

    def test_dcg_formula_uses_exponential_gain(self) -> None:
        grades = {1: 3, 2: 0}
        expected = (2**3 - 1) / math.log2(2) + 0
        ideal = (2**3 - 1) / math.log2(2)
        self.assertAlmostEqual(mro.ndcg_at_k([1, 2], grades, 2), expected / ideal)


class MroDatasetTests(unittest.TestCase):
    def test_generation_is_deterministic_and_labels_are_consistent(self) -> None:
        rows_a, meta_a = build_mro_dataset.generate(8, seed=42)
        rows_b, _ = build_mro_dataset.generate(8, seed=42)
        self.assertEqual(len(rows_a), len(rows_b))
        self.assertEqual(
            [(r["inquiry_id"], r["supplier_id"], r["price"]) for r in rows_a],
            [(r["inquiry_id"], r["supplier_id"], r["price"]) for r in rows_b],
        )
        self.assertTrue(meta_a["synthetic"])
        grouped: dict[str, list[dict]] = {}
        for row in rows_a:
            grouped.setdefault(row["inquiry_id"], []).append(row)
        for quotes in grouped.values():
            self.assertEqual(sum(q["selected"] for q in quotes), 1)
            grades = sorted((q["relevance_grade"] for q in quotes), reverse=True)
            self.assertEqual(grades[0], 3)
            self.assertTrue(all(0 <= grade <= 3 for grade in grades))

    def test_repository_dataset_evaluates_all_methods(self) -> None:
        if not DATASET.exists():
            self.skipTest("MRO 数据集尚未生成，请先运行 scripts/build_mro_dataset.py")
        rows = mro.load_dataset(DATASET)
        grouped = mro.group_by_inquiry(rows)
        results = mro.evaluate(grouped)
        self.assertEqual(set(results), {"rule-weighted", "price-only", "quality-only"})
        for result in results.values():
            for value in result["metrics"].values():
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)
        # 在默认合成数据上规则加权应优于单一价格基线
        self.assertGreaterEqual(
            results["rule-weighted"]["metrics"]["ndcg_at_3"],
            results["price-only"]["metrics"]["ndcg_at_3"],
        )


if __name__ == "__main__":
    unittest.main()
