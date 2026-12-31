"""Pandas 数据清洗：面向 MRO 询价报价样本（evaluation/datasets/inquiry_samples.csv）。

处理步骤：
    1. 读取 CSV，统计字段缺失与重复行
    2. 去除完全重复行（同一询价-供应商只保留一条）
    3. 缺失值处理：数值列按品类中位数填充，类别列填“未知”
    4. 异常值处理：按品类用 IQR（Q1-1.5×IQR, Q3+1.5×IQR）识别价格异常并截断（winsorize），
       交期限制在 [1, 30] 天；不直接删除样本，保留标记列便于审计
    5. 派生字段：quality_score、delivery_gap、price_rank_in_inquiry

输出：
    evaluation/analysis/output/inquiry_samples_cleaned.csv
    evaluation/analysis/output/data_cleaning_report.json

运行：
    uv run python evaluation/analysis/data_cleaning.py
    uv run python evaluation/analysis/data_cleaning.py --input evaluation/datasets/inquiry_samples.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ANALYSIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ANALYSIS_DIR.parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "evaluation" / "datasets" / "inquiry_samples.csv"
DEFAULT_OUTPUT_DIR = ANALYSIS_DIR / "output"

NUMERIC_COLUMNS = [
    "quantity",
    "required_delivery_days",
    "price",
    "delivery_days",
    "spec_match",
    "supplier_rating",
    "on_time_rate",
    "same_region",
    "historical_orders",
    "supplier_id",
    "selected",
    "relevance_grade",
]
CATEGORICAL_COLUMNS = [
    "inquiry_id",
    "category",
    "spec",
    "region",
    "supplier_name",
]


def _iqr_bounds(series: pd.Series) -> tuple[float, float]:
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def clean_dataframe(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """执行清洗并返回 (cleaned_df, report)。不修改入参。"""
    df = raw.copy()
    report: dict = {
        "rows_in": int(len(df)),
        "columns": list(df.columns),
    }

    # 1) 缺失值统计（清洗前）
    report["missing_before"] = {
        column: int(df[column].isna().sum())
        for column in df.columns
        if df[column].isna().any()
    }
    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    # 2) 重复行去除
    before = len(df)
    df = df.drop_duplicates()
    report["duplicates_removed"] = int(before - len(df))

    # 3) 缺失值处理：数值按品类中位数，类别填“未知”
    for column in NUMERIC_COLUMNS:
        if column not in df.columns or not df[column].isna().any():
            continue
        if "category" in df.columns:
            grouped_median = df.groupby("category")[column].transform("median")
            df[column] = df[column].fillna(grouped_median)
        df[column] = df[column].fillna(df[column].median())
    for column in CATEGORICAL_COLUMNS:
        if column in df.columns:
            df[column] = df[column].fillna("未知")
    if "delivery_days" in df.columns:
        df["delivery_days"] = df["delivery_days"].clip(lower=1, upper=30)

    # 4) 异常值：按品类对 price 做 IQR 截断，保留标记列
    report["outliers"] = {}
    if "price" in df.columns:
        df["price_outlier"] = False
        if "category" in df.columns:
            for category, group in df.groupby("category"):
                low, high = _iqr_bounds(group["price"])
                mask = (df["category"] == category) & (
                    (df["price"] < low) | (df["price"] > high)
                )
                count = int(mask.sum())
                if count:
                    df.loc[mask, "price_outlier"] = True
                    df.loc[mask, "price"] = df.loc[mask, "price"].clip(low, high)
                report["outliers"].setdefault("price_by_category", {})[str(category)] = {
                    "lower_bound": round(low, 4),
                    "upper_bound": round(high, 4),
                    "clipped_count": count,
                }
        else:
            low, high = _iqr_bounds(df["price"])
            mask = (df["price"] < low) | (df["price"] > high)
            df.loc[mask, "price_outlier"] = True
            df.loc[mask, "price"] = df.loc[mask, "price"].clip(low, high)
            report["outliers"]["price_overall"] = {
                "clipped_count": int(mask.sum())
            }
    report["price_outliers_total"] = int(df.get("price_outlier", pd.Series(dtype=bool)).sum())

    # 5) 派生字段
    if {"supplier_rating", "on_time_rate"} <= set(df.columns):
        df["quality_score"] = (
            0.6 * df["supplier_rating"] / 5 + 0.4 * df["on_time_rate"]
        ).round(4)
    if {"required_delivery_days", "delivery_days"} <= set(df.columns):
        df["delivery_gap"] = df["required_delivery_days"] - df["delivery_days"]
        df["on_time_feasible"] = (df["delivery_gap"] >= 0).astype(int)
    if {"inquiry_id", "price"} <= set(df.columns):
        df["price_rank_in_inquiry"] = (
            df.groupby("inquiry_id")["price"].rank(method="min").astype(int)
        )

    report["rows_out"] = int(len(df))
    report["missing_after"] = {
        column: int(df[column].isna().sum())
        for column in df.columns
        if df[column].isna().any()
    }
    report["derived_columns"] = [
        column
        for column in ("quality_score", "delivery_gap", "on_time_feasible", "price_rank_in_inquiry")
        if column in df.columns
    ]
    return df, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if not args.input.exists():
        parser.error(f"输入文件不存在：{args.input}，请先运行 scripts/build_mro_dataset.py")
    raw = pd.read_csv(args.input)
    cleaned, report = clean_dataframe(raw)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cleaned_path = args.output_dir / "inquiry_samples_cleaned.csv"
    cleaned.to_csv(cleaned_path, index=False, encoding="utf-8")
    report["input_file"] = str(args.input)
    report["output_file"] = str(cleaned_path)
    (args.output_dir / "data_cleaning_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"输入 {report['rows_in']} 行 -> 输出 {report['rows_out']} 行")
    print(f"去除重复行：{report['duplicates_removed']}，价格异常截断：{report['price_outliers_total']}")
    print(f"缺失字段（清洗前）：{report['missing_before'] or '无'}")
    print(f"已保存：{cleaned_path}")


if __name__ == "__main__":
    main()
