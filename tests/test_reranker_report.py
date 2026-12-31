import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import train_reranker  # noqa: E402


class RerankerDatasetTests(unittest.TestCase):
    def test_summarize_dataset_and_query_group_split(self) -> None:
        pairs = [
            {"query": "q1", "document": "d1", "label": 1, "type": "positive"},
            {"query": "q1", "document": "d2", "label": 0, "type": "hard_negative"},
            {"query": "q2", "document": "d3", "label": 1, "type": "positive"},
            {"query": "q2", "document": "d4", "label": 0, "type": "random_negative"},
            {"query": "q3", "document": "d5", "label": 1, "type": "positive"},
            {"query": "q3", "document": "d6", "label": 0, "type": "hard_negative"},
            {"query": "q4", "document": "d7", "label": 1, "type": "positive"},
            {"query": "q4", "document": "d8", "label": 0, "type": "random_negative"},
        ]
        summary = train_reranker.summarize_dataset(pairs)
        self.assertEqual(summary["positive_pairs"], 4)
        self.assertEqual(summary["negative_pairs"], 4)
        self.assertEqual(summary["hard_negative_pairs"], 2)
        self.assertEqual(summary["random_negative_pairs"], 2)
        self.assertEqual(summary["query_count"], 4)

        train, val, test = train_reranker.split_by_query(pairs, 0.25, 0.25, seed=42)
        query_sets = [
            {pair["query"] for pair in split} for split in (train, val, test)
        ]
        self.assertTrue(all(query_sets))
        # 同一 query 不会跨集合，防止数据泄漏
        self.assertFalse(query_sets[0] & query_sets[1])
        self.assertFalse(query_sets[0] & query_sets[2])
        self.assertFalse(query_sets[1] & query_sets[2])
        self.assertEqual(sum(len(split) for split in (train, val, test)), len(pairs))


class RerankerReportSchemaTests(unittest.TestCase):
    def test_repository_report_contains_required_fields(self) -> None:
        report_path = ROOT / "evaluation" / "results" / "reranker_finetuning.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual(report["experiment"], "reranker_finetuning")
        # 样本统计
        data = report["data"]
        for field in (
            "total_pairs",
            "train_pairs",
            "val_pairs",
            "test_pairs",
            "train_queries",
            "val_queries",
            "test_queries",
            "positive_pairs",
            "negative_pairs",
            "hard_negative_pairs",
            "random_negative_pairs",
        ):
            self.assertIn(field, data, f"缺少数据统计字段：{field}")
        # 超参与随机种子
        hyperparameters = report["hyperparameters"]
        for field in ("epochs", "batch_size", "learning_rate", "seed", "loss", "optimizer"):
            self.assertIn(field, hyperparameters)
        # 训练环境
        environment = report["environment"]
        self.assertIn("device", environment)
        self.assertIn("python", environment)
        self.assertIn("versions", environment)
        self.assertIn("torch", environment["versions"])
        # 局限性说明
        self.assertTrue(report.get("limitations"))
        # 微调前后对比指标
        for key in ("accuracy", "auc", "recall_at_1", "mrr", "mean_pair_latency_ms"):
            self.assertIn(key, report["baseline_on_test"])
            self.assertIn(key, report["finetuned_on_test"])
        self.assertIsNotNone(report["training"].get("training_seconds"))


if __name__ == "__main__":
    unittest.main()
