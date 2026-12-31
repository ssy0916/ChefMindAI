"""Pandas 特征分析：品类统计、供应商报价分布、规格匹配准确率与可视化。

输入：evaluation/analysis/output/inquiry_samples_cleaned.csv（由 data_cleaning.py 生成）
输出：
    evaluation/analysis/output/feature_summary.json
    evaluation/analysis/output/feature_report.md
    evaluation/analysis/output/price_by_category.svg
    evaluation/analysis/output/supplier_win_rate.svg

运行：
    uv run python evaluation/analysis/data_cleaning.py
    uv run python evaluation/analysis/feature_analysis.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ANALYSIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ANALYSIS_DIR.parents[1]
sys.path.insert(0, str(ANALYSIS_DIR))

from data_cleaning import clean_dataframe  # noqa: E402

DEFAULT_INPUT = ANALYSIS_DIR / "output" / "inquiry_samples_cleaned.csv"
DEFAULT_RAW = PROJECT_ROOT / "evaluation" / "datasets" / "inquiry_samples.csv"
DEFAULT_OUTPUT_DIR = ANALYSIS_DIR / "output"


def _svg_escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def write_bar_chart_svg(
    path: Path,
    title: str,
    rows: list[tuple[str, float]],
    *,
    value_format: str = "{:.2f}",
    bar_color: str = "#d97706",
    width: int = 680,
) -> None:
    """生成无外部依赖的横向条形图 SVG（可直接在 Markdown/浏览器查看）。"""
    if not rows:
        path.write_text("<svg xmlns='http://www.w3.org/2000/svg' width='1' height='1'/>", encoding="utf-8")
        return
    row_height = 34
    top = 56
    height = top + row_height * len(rows) + 24
    label_width = 130
    chart_width = width - label_width - 90
    max_value = max(value for _, value in rows) or 1.0
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="20" y="32" font-family="Microsoft YaHei, PingFang SC, sans-serif" font-size="17" font-weight="600" fill="#111827">{_svg_escape(title)}</text>',
    ]
    for index, (label, value) in enumerate(rows):
        y = top + index * row_height
        bar_width = max(2.0, chart_width * value / max_value)
        parts.append(
            f'<text x="{label_width - 10}" y="{y + 18}" text-anchor="end" '
            f'font-family="Microsoft YaHei, PingFang SC, sans-serif" font-size="13" fill="#374151">{_svg_escape(label)}</text>'
        )
        parts.append(
            f'<rect x="{label_width}" y="{y + 4}" width="{bar_width:.1f}" height="20" rx="4" fill="{bar_color}"/>'
        )
        parts.append(
            f'<text x="{label_width + bar_width + 8:.1f}" y="{y + 19}" '
            f'font-family="Microsoft YaHei, PingFang SC, sans-serif" font-size="12" fill="#111827">{_svg_escape(value_format.format(value))}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def build_feature_summary(df: pd.DataFrame) -> dict:
    """计算报告所需统计量（全部来自传入 DataFrame）。"""
    summary: dict = {"row_count": int(len(df)), "inquiry_count": int(df["inquiry_id"].nunique())}

    category_rows = []
    for category, group in df.groupby("category", sort=True):
        category_rows.append(
            {
                "category": str(category),
                "inquiry_count": int(group["inquiry_id"].nunique()),
                "quote_count": int(len(group)),
                "avg_price": round(float(group["price"].mean()), 2),
                "median_price": round(float(group["price"].median()), 2),
                "p90_price": round(float(group["price"].quantile(0.90)), 2),
                "avg_delivery_days": round(float(group["delivery_days"].mean()), 2),
                "avg_spec_match": round(float(group["spec_match"].mean()), 4),
                "spec_match_ge_085_rate": round(float((group["spec_match"] >= 0.85).mean()), 4),
                "avg_quality_score": round(float(group["quality_score"].mean()), 4)
                if "quality_score" in group
                else None,
                "on_time_feasible_rate": round(float(group["on_time_feasible"].mean()), 4)
                if "on_time_feasible" in group
                else None,
                "selected_supplier_count": int(group["selected"].sum()),
            }
        )
    summary["by_category"] = category_rows

    supplier_rows = []
    for supplier_id, group in df.groupby("supplier_id", sort=True):
        inquiries = group["inquiry_id"].nunique()
        selected = int(group["selected"].sum())
        supplier_rows.append(
            {
                "supplier_id": int(supplier_id),
                "supplier_name": str(group["supplier_name"].iloc[0]),
                "quote_count": int(len(group)),
                "inquiry_count": int(inquiries),
                "selected_count": selected,
                "win_rate": round(selected / inquiries, 4) if inquiries else 0.0,
                "avg_price_rank": round(float(group["price_rank_in_inquiry"].mean()), 2)
                if "price_rank_in_inquiry" in group
                else None,
                "avg_delivery_days": round(float(group["delivery_days"].mean()), 2),
                "avg_quality_score": round(float(group["quality_score"].mean()), 4)
                if "quality_score" in group
                else None,
            }
        )
    supplier_rows.sort(key=lambda item: (item["selected_count"], item["win_rate"]), reverse=True)
    summary["by_supplier"] = supplier_rows

    region_rows = []
    for region, group in df.groupby("region", sort=True):
        region_rows.append(
            {
                "region": str(region),
                "quote_count": int(len(group)),
                "inquiry_count": int(group["inquiry_id"].nunique()),
                "avg_price": round(float(group["price"].mean()), 2),
                "avg_delivery_days": round(float(group["delivery_days"].mean()), 2),
                "avg_quality_score": round(float(group["quality_score"].mean()), 4)
                if "quality_score" in group
                else None,
            }
        )
    summary["by_region"] = region_rows

    summary["price_distribution"] = {
        "min": round(float(df["price"].min()), 2),
        "p25": round(float(df["price"].quantile(0.25)), 2),
        "p50": round(float(df["price"].quantile(0.50)), 2),
        "p75": round(float(df["price"].quantile(0.75)), 2),
        "p90": round(float(df["price"].quantile(0.90)), 2),
        "p95": round(float(df["price"].quantile(0.95)), 2),
        "max": round(float(df["price"].max()), 2),
        "mean": round(float(df["price"].mean()), 2),
    }
    summary["overall"] = {
        "avg_spec_match": round(float(df["spec_match"].mean()), 4),
        "spec_match_ge_085_rate": round(float((df["spec_match"] >= 0.85).mean()), 4),
        "on_time_feasible_rate": round(float(df["on_time_feasible"].mean()), 4)
        if "on_time_feasible" in df
        else None,
        "avg_quality_score": round(float(df["quality_score"].mean()), 4)
        if "quality_score" in df
        else None,
    }
    return summary


def render_feature_report(summary: dict) -> str:
    lines = [
        "# MRO 询价数据特征分析报告（Pandas）",
        "",
        f"清洗后样本：{summary['row_count']} 条报价记录，覆盖 {summary['inquiry_count']} 条询价。",
        "",
        "## 1. 物料类别统计",
        "",
        "| 品类 | 询价数 | 报价数 | 均价 | 中位价 | P90价 | 平均交期(天) | 规格匹配均值 | 高匹配占比(≥0.85) | 平均质量分 | 交期可满足率 | 中标供应商数 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary["by_category"]:
        lines.append(
            f"| {row['category']} | {row['inquiry_count']} | {row['quote_count']} "
            f"| {row['avg_price']} | {row['median_price']} | {row['p90_price']} "
            f"| {row['avg_delivery_days']} | {row['avg_spec_match']:.3f} "
            f"| {row['spec_match_ge_085_rate'] * 100:.1f}% | {row['avg_quality_score']:.3f} "
            f"| {row['on_time_feasible_rate'] * 100:.1f}% | {row['selected_supplier_count']} |"
        )
    lines += [
        "",
        "> 说明：不同品类单价量纲差异极大（紧固件约 1 元、电机上千元），价格分布与异常值按品类分别处理；",
        "> `spec_match` 为可观测的规格匹配度，可作为“物料类别/规格识别准确率”的代理指标。",
        "",
        "## 2. 供应商报价与中标情况",
        "",
        "| 供应商 | 报价次数 | 覆盖询价 | 中标次数 | 中标率 | 平均价格排名 | 平均交期(天) | 平均质量分 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary["by_supplier"]:
        lines.append(
            f"| {row['supplier_name']}（{row['supplier_id']}） | {row['quote_count']} "
            f"| {row['inquiry_count']} | {row['selected_count']} | {row['win_rate'] * 100:.1f}% "
            f"| {row['avg_price_rank']} | {row['avg_delivery_days']} | {row['avg_quality_score']:.3f} |"
        )
    dist = summary["price_distribution"]
    lines += [
        "",
        "## 3. 报价分布（全量，按品类清洗截断后）",
        "",
        f"- 最小值 {dist['min']} / P25 {dist['p25']} / P50 {dist['p50']} / P75 {dist['p75']} / P90 {dist['p90']} / P95 {dist['p95']} / 最大值 {dist['max']}",
        f"- 规格匹配均值 {summary['overall']['avg_spec_match']:.3f}，高匹配占比 {summary['overall']['spec_match_ge_085_rate'] * 100:.1f}%，交期可满足率 {summary['overall']['on_time_feasible_rate'] * 100:.1f}%",
        "",
        "## 4. 地区分布",
        "",
        "| 地区 | 询价数 | 报价数 | 均价 | 平均交期(天) | 平均质量分 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary["by_region"]:
        lines.append(
            f"| {row['region']} | {row['inquiry_count']} | {row['quote_count']} "
            f"| {row['avg_price']} | {row['avg_delivery_days']} | {row['avg_quality_score']:.3f} |"
        )
    lines += [
        "",
        "## 5. 可视化",
        "",
        "![各品类均价](price_by_category.svg)",
        "",
        "![供应商中标率](supplier_win_rate.svg)",
        "",
        "> 数据声明：以上统计来自固定种子合成的 MRO 询价数据，仅用于分析流程演示，不代表真实采购数据。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if args.input.exists():
        df = pd.read_csv(args.input)
    elif args.raw.exists():
        raw = pd.read_csv(args.raw)
        df, _ = clean_dataframe(raw)
    else:
        parser.error("缺少清洗数据与原始数据，请先运行 scripts/build_mro_dataset.py 与 data_cleaning.py")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = build_feature_summary(df)
    (args.output_dir / "feature_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = render_feature_report(summary)
    (args.output_dir / "feature_report.md").write_text(report, encoding="utf-8")

    write_bar_chart_svg(
        args.output_dir / "price_by_category.svg",
        "各品类平均单价（元）",
        [(row["category"], row["avg_price"]) for row in summary["by_category"]],
        value_format="{:.1f}",
    )
    top_suppliers = summary["by_supplier"][:8]
    write_bar_chart_svg(
        args.output_dir / "supplier_win_rate.svg",
        "供应商中标率（Top 8）",
        [(row["supplier_name"], row["win_rate"] * 100) for row in top_suppliers],
        value_format="{:.1f}%",
        bar_color="#0f766e",
    )
    print(report)
    print(f"已保存：{args.output_dir}")


if __name__ == "__main__":
    main()
