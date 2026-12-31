"""Pandas 实验结果汇总：把 evaluation/results/*.json 汇总为表格、CSV 与 SVG 图。

输入：evaluation/results/ 下各实验 JSON（缺失的实验自动跳过）
输出：
    evaluation/analysis/output/experiment_metrics.csv    长表：experiment, method, metric, value
    evaluation/analysis/output/experiment_summary.md     汇总报告（表格 + 图）
    evaluation/analysis/output/retrieval_metrics.svg     检索实验 Recall@1 / MRR 对比
    evaluation/analysis/output/recommendation_ndcg.svg   菜谱推荐 NDCG@3 对比

运行：
    uv run python evaluation/analysis/evaluation_report.py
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

from feature_analysis import write_bar_chart_svg  # noqa: E402

DEFAULT_RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
DEFAULT_OUTPUT_DIR = ANALYSIS_DIR / "output"


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def collect_metrics(results_dir: Path) -> tuple[list[dict], dict]:
    """把不同实验的指标整理成统一长表，并返回渲染所需的结构化数据。"""
    rows: list[dict] = []
    sections: dict = {}

    retrieval = _load(results_dir / "retrieval_ablation.json")
    if retrieval:
        table = []
        for group in retrieval.get("groups", []):
            metrics = group["metrics"]
            method = f"{group['group']}｜{group['name']}"
            table.append(
                {
                    "method": method,
                    "Recall@1": metrics["recall_at_1"],
                    "Recall@5": metrics["recall_at_5"],
                    "MRR": metrics["mrr"],
                    "平均耗时(ms)": metrics["mean_latency_ms"],
                    "P95耗时(ms)": metrics["p95_latency_ms"],
                }
            )
            for metric in ("recall_at_1", "recall_at_5", "mrr", "mean_latency_ms", "p95_latency_ms"):
                rows.append(
                    {
                        "experiment": "retrieval_ablation",
                        "method": method,
                        "metric": metric,
                        "value": metrics[metric],
                    }
                )
        sections["retrieval"] = table

    reranker = _load(results_dir / "reranker_finetuning.json")
    if reranker:
        table = []
        for key, label in (("baseline_on_test", "微调前（预训练基线）"), ("finetuned_on_test", "微调后")):
            metrics = reranker[key]
            table.append(
                {
                    "model": label,
                    "Accuracy": metrics["accuracy"],
                    "AUC": metrics["auc"],
                    "Recall@1": metrics["recall_at_1"],
                    "MRR": metrics["mrr"],
                    "单样本延迟(ms)": metrics["mean_pair_latency_ms"],
                }
            )
            for metric in ("accuracy", "auc", "recall_at_1", "mrr", "mean_pair_latency_ms"):
                rows.append(
                    {
                        "experiment": "reranker_finetuning",
                        "method": label,
                        "metric": metric,
                        "value": metrics[metric],
                    }
                )
        sections["reranker"] = table

    embedding = _load(results_dir / "embedding_performance.json")
    if embedding:
        table = []
        for key, payload in embedding.get("results", {}).items():
            if key == "cache-stream":
                # 重复请求流实验：cached / uncached 各有一份 summary，汇总表取开缓存方案
                summary = payload["cached"]
                table.append(
                    {
                        "方案": f"重复请求流（开缓存，命中率 {payload['cache_hit_rate'] * 100:.1f}%）",
                        "总耗时(s)": summary["total_seconds"],
                        "延迟P95(ms)": summary["latency_ms"]["p95"],
                        "吞吐(条/s)": summary["throughput_texts_per_second"],
                        "错误率": summary["error_rate"],
                    }
                )
                rows.append(
                    {
                        "experiment": "embedding_performance",
                        "method": "cache-stream",
                        "metric": "total_seconds",
                        "value": summary["total_seconds"],
                    }
                )
                continue
            summary = payload.get("summary", payload)
            if key == "batch-cache":
                for sub_key, label in (("cold", "批量+缓存（冷缓存）"), ("warm", "批量+缓存（热缓存）")):
                    summary = payload[sub_key]
                    table.append(
                        {
                            "方案": label,
                            "总耗时(s)": summary["total_seconds"],
                            "延迟P95(ms)": summary["latency_ms"]["p95"],
                            "吞吐(条/s)": summary["throughput_texts_per_second"],
                            "错误率": summary["error_rate"],
                        }
                    )
            else:
                table.append(
                    {
                        "方案": key,
                        "总耗时(s)": summary["total_seconds"],
                        "延迟P95(ms)": summary["latency_ms"]["p95"],
                        "吞吐(条/s)": summary["throughput_texts_per_second"],
                        "错误率": summary["error_rate"],
                    }
                )
            for metric in ("total_seconds", "throughput_texts_per_second"):
                rows.append(
                    {
                        "experiment": "embedding_performance",
                        "method": key,
                        "metric": metric,
                        "value": summary[metric],
                    }
                )
        sections["embedding"] = table

    recipe = _load(results_dir / "recipe_recommendation.json")
    if recipe:
        table = []
        k_values = recipe.get("k_values", [3, 5])
        for key, report in recipe.get("results", {}).items():
            metrics = report["metrics"]
            item = {"method": recipe.get("methods", {}).get(key, key)}
            for k in k_values:
                item[f"Precision@{k}"] = metrics[f"precision_at_{k}"]
                item[f"Recall@{k}"] = metrics[f"recall_at_{k}"]
                item[f"NDCG@{k}"] = metrics[f"ndcg_at_{k}"]
            table.append(item)
            for k in k_values:
                for metric in ("precision", "recall", "ndcg"):
                    rows.append(
                        {
                            "experiment": "recipe_recommendation",
                            "method": item["method"],
                            "metric": f"{metric}_at_{k}",
                            "value": metrics[f"{metric}_at_{k}"],
                        }
                    )
        sections["recipe"] = table

    mro = _load(results_dir / "mro_supplier_recommendation.json")
    if mro:
        table = []
        for key, result in mro.get("results", {}).items():
            metrics = result["metrics"]
            table.append(
                {
                    "method": result.get("label", key),
                    "Precision@1": metrics["precision_at_1"],
                    "Precision@3": metrics["precision_at_3"],
                    "Recall@3": metrics["recall_at_3"],
                    "NDCG@3": metrics["ndcg_at_3"],
                    "NDCG@5": metrics["ndcg_at_5"],
                }
            )
            for metric in ("precision_at_1", "precision_at_3", "recall_at_3", "ndcg_at_3", "ndcg_at_5"):
                rows.append(
                    {
                        "experiment": "mro_supplier_recommendation",
                        "method": result.get("label", key),
                        "metric": metric,
                        "value": metrics[metric],
                    }
                )
        sections["mro"] = table

    return rows, sections


def _markdown_table(records: list[dict]) -> str:
    if not records:
        return ""
    columns = list(records[0].keys())
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for record in records:
        cells = []
        for column in columns:
            value = record[column]
            if isinstance(value, float):
                cells.append(f"{value:.3f}" if abs(value) < 1000 else f"{value:.1f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_summary(sections: dict) -> str:
    lines = ["# 实验指标汇总（Pandas）", "", "本文件由 `evaluation/analysis/evaluation_report.py` 从 `evaluation/results/*.json` 自动汇总。", ""]
    if "retrieval" in sections:
        lines += ["## 检索算法对比", "", _markdown_table(sections["retrieval"]), "",
                  "![检索指标](retrieval_metrics.svg)", ""]
    if "reranker" in sections:
        lines += ["## Reranker 微调（测试集）", "", _markdown_table(sections["reranker"]), ""]
    if "embedding" in sections:
        lines += ["## Embedding 推理性能", "", _markdown_table(sections["embedding"]), ""]
    if "recipe" in sections:
        lines += ["## 菜谱推荐（模拟数据）", "", _markdown_table(sections["recipe"]), "",
                  "![菜谱推荐 NDCG@3](recommendation_ndcg.svg)", ""]
    if "mro" in sections:
        lines += ["## MRO 供应商推荐（合成数据）", "", _markdown_table(sections["mro"]), ""]
    if not sections:
        lines.append("暂无可用实验结果。")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    rows, sections = collect_metrics(args.results_dir)
    if not rows:
        parser.error(f"{args.results_dir} 下没有可汇总的实验结果，请先运行实验脚本")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(args.output_dir / "experiment_metrics.csv", index=False, encoding="utf-8")
    (args.output_dir / "experiment_summary.md").write_text(
        render_summary(sections), encoding="utf-8"
    )

    retrieval_rows = sections.get("retrieval", [])
    if retrieval_rows:
        write_bar_chart_svg(
            args.output_dir / "retrieval_metrics.svg",
            "检索实验各方法 Recall@1 与 MRR",
            [(row["method"], row["Recall@1"] * 100) for row in retrieval_rows],
            value_format="{:.1f}%",
        )
    recipe_rows = sections.get("recipe", [])
    if recipe_rows:
        ndcg_key = next((key for key in recipe_rows[0] if key.startswith("NDCG@")), None)
        if ndcg_key:
            write_bar_chart_svg(
                args.output_dir / "recommendation_ndcg.svg",
                f"菜谱推荐 {ndcg_key} 对比（模拟数据）",
                [(row["method"], row[ndcg_key] * 100) for row in recipe_rows],
                value_format="{:.1f}%",
                bar_color="#0f766e",
            )

    print(f"已汇总 {len(metrics_df)} 条指标，输出目录：{args.output_dir}")
    print(metrics_df.groupby("experiment")["metric"].count().to_string())


if __name__ == "__main__":
    main()
