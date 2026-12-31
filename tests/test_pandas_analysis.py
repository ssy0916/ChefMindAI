import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = ROOT / "evaluation" / "analysis"
sys.path.insert(0, str(ANALYSIS_DIR))

import data_cleaning  # noqa: E402
import evaluation_report  # noqa: E402
import feature_analysis  # noqa: E402


def make_row(**overrides) -> dict:
    base = {
        "inquiry_id": "INQ-0001",
        "category": "轴承",
        "spec": "深沟球轴承 6205-2RS",
        "quantity": 100,
        "region": "华东",
        "required_delivery_days": 5,
        "supplier_id": 101,
        "supplier_name": "华东精工机电",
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


class DataCleaningTests(unittest.TestCase):
    def setUp(self) -> None:
        rows = [
            make_row(supplier_id=1, price=10.0),
            make_row(supplier_id=1, price=10.0),  # 完全重复行
            make_row(supplier_id=2, price=None, region=None, spec_match=None),
            make_row(supplier_id=3, price=12.0),
            make_row(supplier_id=4, price=13.0),
            make_row(supplier_id=5, price=14.0),
            make_row(supplier_id=6, price=500.0),  # 价格异常值
        ]
        self.raw = pd.DataFrame(rows)

    def test_cleaning_removes_duplicates_imputes_missing_and_clips_outliers(self) -> None:
        cleaned, report = data_cleaning.clean_dataframe(self.raw)

        self.assertEqual(report["duplicates_removed"], 1)
        self.assertEqual(report["rows_out"], 6)
        self.assertIn("price", report["missing_before"])
        self.assertEqual(report["missing_after"], {})
        self.assertEqual(report["price_outliers_total"], 1)
        self.assertTrue(bool(cleaned.loc[cleaned["supplier_id"] == 6, "price_outlier"].iloc[0]))
        self.assertLess(cleaned["price"].max(), 100.0)
        self.assertEqual(cleaned.loc[cleaned["supplier_id"] == 2, "region"].iloc[0], "未知")
        # 缺失 price 行被品类中位数填充（供应商标记测试中无缺失 price，此处验证 spec_match）
        self.assertFalse(cleaned["spec_match"].isna().any())
        for column in ("quality_score", "delivery_gap", "on_time_feasible", "price_rank_in_inquiry"):
            self.assertIn(column, cleaned.columns)

    def test_cleaning_imputes_missing_numeric_with_category_median(self) -> None:
        rows = [make_row(supplier_id=index, price=float(10 + index)) for index in range(4)]
        rows.append(make_row(supplier_id=99, price=None, category="轴承"))
        cleaned, report = data_cleaning.clean_dataframe(pd.DataFrame(rows))
        filled = cleaned.loc[cleaned["supplier_id"] == 99, "price"].iloc[0]
        self.assertAlmostEqual(float(filled), 11.5)
        self.assertEqual(report["missing_after"], {})

    def test_cleaning_is_idempotent_on_clean_data(self) -> None:
        cleaned, _ = data_cleaning.clean_dataframe(self.raw)
        again, report = data_cleaning.clean_dataframe(cleaned.drop(columns=["price_outlier"]))
        self.assertEqual(report["duplicates_removed"], 0)
        self.assertEqual(report["missing_before"], {})
        self.assertEqual(len(again), len(cleaned))


class FeatureAnalysisTests(unittest.TestCase):
    def test_feature_summary_groups_categories_and_suppliers(self) -> None:
        cleaned, _ = data_cleaning.clean_dataframe(pd.DataFrame([
            make_row(supplier_id=1, category="轴承", selected=1, price=10.0),
            make_row(supplier_id=2, category="轴承", selected=0, price=12.0),
            make_row(supplier_id=3, category="电机", selected=1, price=1000.0, delivery_days=6),
        ]))
        summary = feature_analysis.build_feature_summary(cleaned)
        self.assertEqual(summary["row_count"], 3)
        self.assertEqual(summary["inquiry_count"], 1)
        categories = {row["category"] for row in summary["by_category"]}
        self.assertEqual(categories, {"轴承", "电机"})
        self.assertEqual(len(summary["by_supplier"]), 3)
        self.assertIn("price_distribution", summary)
        report = feature_analysis.render_feature_report(summary)
        self.assertIn("物料类别统计", report)

    def test_svg_chart_written(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "chart.svg"
            feature_analysis.write_bar_chart_svg(
                path, "测试图表", [("轴承", 66.7), ("电机", 2203.6)]
            )
            content = path.read_text(encoding="utf-8")
            self.assertIn("<svg", content)
            self.assertIn("测试图表", content)
            self.assertIn("轴承", content)


class EvaluationReportTests(unittest.TestCase):
    def test_collect_metrics_from_repository_results(self) -> None:
        results_dir = ROOT / "evaluation" / "results"
        rows, sections = evaluation_report.collect_metrics(results_dir)
        self.assertTrue(rows)
        experiments = {row["experiment"] for row in rows}
        self.assertIn("retrieval_ablation", experiments)
        self.assertIn("recipe_recommendation", experiments)
        self.assertIn("mro_supplier_recommendation", experiments)
        self.assertIn("recipe", sections)
        markdown = evaluation_report.render_summary(sections)
        self.assertIn("检索算法对比", markdown)


if __name__ == "__main__":
    unittest.main()
