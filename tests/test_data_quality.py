import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import check_data_quality as quality  # noqa: E402
from build_mro_dataset import generate  # noqa: E402


class DataQualityTests(unittest.TestCase):
    def test_repository_datasets_pass_quality_checks(self) -> None:
        checks = quality.run_all_checks()
        self.assertTrue(checks)
        failed = [item for item in checks if item["status"] == "fail"]
        self.assertEqual(failed, [], f"数据质量检查存在失败项：{failed}")
        datasets = {item["dataset"] for item in checks}
        self.assertIn("retrieval_cases", datasets)
        self.assertIn("reranker_pairs", datasets)
        self.assertIn("recommendation", datasets)
        self.assertIn("mro_inquiry_samples", datasets)

    def test_missing_mro_file_is_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            missing = Path(temp_dir) / "missing.csv"
            checks = quality.check_mro_data(missing, Path(temp_dir) / "missing.meta.json")
        self.assertEqual(checks[0]["status"], "fail")

    def test_invalid_mro_labels_are_detected(self) -> None:
        rows, _ = generate(3, seed=7)
        fields = [
            "inquiry_id", "category", "spec", "quantity", "region",
            "required_delivery_days", "supplier_id", "supplier_name", "price",
            "delivery_days", "spec_match", "supplier_rating", "on_time_rate",
            "same_region", "historical_orders", "selected", "relevance_grade",
        ]
        # 构造异常数据：删掉一条 selected、写入越界 grade
        next(row for row in rows if int(row["selected"]) == 1)["selected"] = 0
        rows[1]["relevance_grade"] = 9
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "bad.csv"
            import csv

            with csv_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
            meta_path = Path(temp_dir) / "meta.json"
            meta_path.write_text('{"synthetic": true}', encoding="utf-8")
            checks = quality.check_mro_data(csv_path, meta_path)
        status_by_check = {item["check"]: item["status"] for item in checks}
        self.assertEqual(status_by_check["每条询价恰有一个 selected=1"], "fail")
        self.assertEqual(status_by_check["相关性等级范围 [0,3]"], "fail")

    def test_markdown_report_contains_summary(self) -> None:
        checks = quality.run_all_checks()
        markdown = quality.render_markdown(checks)
        self.assertIn("数据质量检查报告", markdown)
        self.assertIn("数据清洗与切片说明", markdown)


if __name__ == "__main__":
    unittest.main()
