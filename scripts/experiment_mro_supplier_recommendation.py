"""MRO 工业品供应商推荐实验（规则 + 加权评分）。

业务输入（每次询价）：商品类别、规格、询价数量、客户所在地区、交期要求，
以及各候选供应商的报价、交期、规格匹配度、历史评分、按时交付率、是否同区。

输出（每个候选供应商）：
    {"supplier_id": 101, "price": 12.5, "delivery_days": 2,
     "match_score": 0.96, "recommendation_score": 0.93}

已实现方法：
    1. rule-weighted   规则 + 加权评分（价格竞争力/交期满足度/质量/规格匹配/同区加分）
    2. price-only      只按最低价排序（对照基线）
    3. quality-only    只按质量分排序（对照基线）

规划中（未实现，文档中如实标注）：
    - Learning-to-Rank（LambdaMART / ListNet）：需要真实历史询价-报价-成交日志与点击/成交反馈，
      当前仅有合成数据，因此不训练线上 LTR 模型，仅保留特征口径与离线评测框架。

评测：按询价分组排序，对比 Precision@1、Precision@3、Recall@3、NDCG@3、NDCG@5
（相关性标签 relevance_grade 由隐藏效用生成，模型只使用可观测字段）。

运行：
    uv run python scripts/build_mro_dataset.py
    uv run python scripts/experiment_mro_supplier_recommendation.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
DEFAULT_DATA = project_root / "evaluation" / "datasets" / "inquiry_samples.csv"
DEFAULT_META = project_root / "evaluation" / "datasets" / "inquiry_samples.meta.json"
DEFAULT_OUTPUT = (
    project_root / "evaluation" / "results" / "mro_supplier_recommendation.json"
)

DEFAULT_WEIGHTS = {
    "price": 0.30,
    "delivery": 0.25,
    "quality": 0.25,
    "spec_match": 0.15,
    "same_region": 0.05,
}

METHOD_LABELS = {
    "rule-weighted": "规则 + 加权评分（本实验实现）",
    "price-only": "仅按最低价排序（基线）",
    "quality-only": "仅按质量分排序（基线）",
}


def load_dataset(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        for raw in csv.DictReader(file):
            rows.append(
                {
                    "inquiry_id": raw["inquiry_id"],
                    "category": raw["category"],
                    "spec": raw["spec"],
                    "quantity": int(raw["quantity"]),
                    "region": raw["region"],
                    "required_delivery_days": int(raw["required_delivery_days"]),
                    "supplier_id": int(raw["supplier_id"]),
                    "supplier_name": raw["supplier_name"],
                    "price": float(raw["price"]),
                    "delivery_days": int(raw["delivery_days"]),
                    "spec_match": float(raw["spec_match"]),
                    "supplier_rating": float(raw["supplier_rating"]),
                    "on_time_rate": float(raw["on_time_rate"]),
                    "same_region": int(raw["same_region"]),
                    "historical_orders": int(raw["historical_orders"]),
                    "selected": int(raw["selected"]),
                    "relevance_grade": int(raw["relevance_grade"]),
                }
            )
    if not rows:
        raise ValueError(f"Empty dataset: {path}")
    return rows


def group_by_inquiry(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["inquiry_id"]].append(row)
    return dict(grouped)


def score_rule(quotes: list[dict], weights: dict[str, float] | None = None) -> list[dict]:
    """对一次询价的候选报价做规则加权打分并降序返回。

    - price_score     = 候选最低价 / 当前报价（越便宜越接近 1）
    - delivery_score  = min(1, 要求交期 / 实际交期)（能否按时交付）
    - quality_score   = 0.6 × 历史评分/5 + 0.4 × 按时交付率
    - spec_match      = 规格匹配度（可观测字段）
    - region_score    = 同区 1.0 / 跨区 0.5
    """
    active_weights = dict(weights or DEFAULT_WEIGHTS)
    min_price = min(quote["price"] for quote in quotes)
    scored = []
    for quote in quotes:
        price_score = min_price / quote["price"] if quote["price"] > 0 else 1.0
        delivery_score = min(
            1.0, quote["required_delivery_days"] / quote["delivery_days"]
        )
        quality_score = 0.6 * quote["supplier_rating"] / 5 + 0.4 * quote["on_time_rate"]
        region_score = 1.0 if quote["same_region"] else 0.5
        recommendation_score = (
            active_weights["price"] * price_score
            + active_weights["delivery"] * delivery_score
            + active_weights["quality"] * quality_score
            + active_weights["spec_match"] * quote["spec_match"]
            + active_weights["same_region"] * region_score
        )
        scored.append(
            {
                "supplier_id": quote["supplier_id"],
                "supplier_name": quote["supplier_name"],
                "price": quote["price"],
                "delivery_days": quote["delivery_days"],
                "match_score": quote["spec_match"],
                "recommendation_score": round(recommendation_score, 4),
                "components": {
                    "price_score": round(price_score, 4),
                    "delivery_score": round(delivery_score, 4),
                    "quality_score": round(quality_score, 4),
                    "spec_match": quote["spec_match"],
                    "region_score": region_score,
                },
            }
        )
    scored.sort(key=lambda item: item["recommendation_score"], reverse=True)
    return scored


def rank_variants(
    quotes: list[dict], weights: dict[str, float] | None = None
) -> dict[str, list[int]]:
    """返回各方法的供应商排名（供评测）。"""
    grouped = score_rule(quotes, weights)
    return {
        "rule-weighted": [item["supplier_id"] for item in grouped],
        "price-only": [q["supplier_id"] for q in sorted(quotes, key=lambda q: q["price"])],
        "quality-only": [
            q["supplier_id"]
            for q in sorted(
                quotes,
                key=lambda q: 0.6 * q["supplier_rating"] / 5 + 0.4 * q["on_time_rate"],
                reverse=True,
            )
        ],
    }


def precision_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / k


def recall_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def ndcg_at_k(ranked: list[int], grades: dict[int, int], k: int) -> float:
    """分级 NDCG：增益 = 2^grade - 1，grade ∈ {0,1,2,3}。"""
    dcg = sum(
        (2 ** grades.get(supplier_id, 0) - 1) / math.log2(rank + 1)
        for rank, supplier_id in enumerate(ranked[:k], start=1)
    )
    ideal_grades = sorted(grades.values(), reverse=True)[:k]
    idcg = sum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(ideal_grades, start=1)
    )
    return dcg / idcg if idcg > 0 else 0.0


def evaluate(
    grouped: dict[str, list[dict]], weights: dict[str, float] | None = None
) -> dict[str, dict]:
    metrics: dict[str, list[dict]] = defaultdict(list)
    for inquiry_id, quotes in grouped.items():
        grades = {q["supplier_id"]: q["relevance_grade"] for q in quotes}
        relevant = {sid for sid, grade in grades.items() if grade >= 2}
        selected = {q["supplier_id"] for q in quotes if q["selected"] == 1}
        for method, ranked in rank_variants(quotes, weights).items():
            metrics[method].append(
                {
                    "inquiry_id": inquiry_id,
                    "precision_at_1": precision_at_k(ranked, relevant, 1),
                    "precision_at_3": precision_at_k(ranked, relevant, 3),
                    "recall_at_3": recall_at_k(ranked, relevant, 3),
                    "ndcg_at_3": ndcg_at_k(ranked, grades, 3),
                    "ndcg_at_5": ndcg_at_k(ranked, grades, 5),
                    "selected_at_top1": 1.0 if ranked[0] in selected else 0.0,
                }
            )

    results = {}
    for method, items in metrics.items():
        keys = [
            "precision_at_1",
            "precision_at_3",
            "recall_at_3",
            "ndcg_at_3",
            "ndcg_at_5",
            "selected_at_top1",
        ]
        results[method] = {
            "label": METHOD_LABELS.get(method, method),
            "inquiry_count": len(items),
            "metrics": {
                key: round(sum(item[key] for item in items) / len(items), 4)
                for key in keys
            },
        }
    return results


def build_samples(
    grouped: dict[str, list[dict]],
    weights: dict[str, float] | None = None,
    limit: int = 2,
    top_k: int = 3,
) -> list[dict]:
    samples = []
    for inquiry_id in list(grouped)[:limit]:
        quotes = grouped[inquiry_id]
        first = quotes[0]
        ranked = score_rule(quotes, weights)[:top_k]
        samples.append(
            {
                "inquiry": {
                    "inquiry_id": inquiry_id,
                    "category": first["category"],
                    "spec": first["spec"],
                    "quantity": first["quantity"],
                    "region": first["region"],
                    "required_delivery_days": first["required_delivery_days"],
                },
                "recommendations": [
                    {
                        "supplier_id": item["supplier_id"],
                        "price": item["price"],
                        "delivery_days": item["delivery_days"],
                        "match_score": item["match_score"],
                        "recommendation_score": item["recommendation_score"],
                    }
                    for item in ranked
                ],
            }
        )
    return samples


def render_markdown(report: dict) -> str:
    lines = [
        "# MRO 供应商推荐实验（规则 + 加权评分）",
        "",
        f"> **数据声明**：{report['disclaimer']}",
        "",
        f"数据：{report['data']['inquiry_count']} 条询价，"
        f"{report['data']['row_count']} 条候选报价，"
        f"{report['data']['supplier_count']} 家合成供应商。"
        "相关性标签由隐藏效用生成，模型只使用可观测字段（报价/交期/匹配度/评分/履约/区域）。",
        "",
        "评分公式：`recommendation_score = "
        + " + ".join(f"{weight}×{name}" for name, weight in report["weights"].items())
        + "`",
        "",
        "| 方法 | Precision@1 | Precision@3 | Recall@3 | NDCG@3 | NDCG@5 | Top1 命中率 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for method, result in report["results"].items():
        m = result["metrics"]
        lines.append(
            f"| {result['label']} | {m['precision_at_1']:.3f} | {m['precision_at_3']:.3f} "
            f"| {m['recall_at_3']:.3f} | {m['ndcg_at_3']:.3f} | {m['ndcg_at_5']:.3f} "
            f"| {m['selected_at_top1']:.3f} |"
        )
    lines += [
        "",
        "## 输出示例",
        "",
        "```json",
        json.dumps(
            report["samples"][0]["recommendations"] if report["samples"] else [],
            ensure_ascii=False,
            indent=2,
        ),
        "```",
        "",
        "## 已实现与规划中",
        "",
        "- **已实现**：`rule-weighted`（规则 + 加权评分）及 `price-only` / `quality-only` 对照基线。",
        "- **规划中（未实现）**：Learning-to-Rank（LambdaMART / ListNet）。需要真实历史询价、"
        "报价、成交与履约日志，当前数据集为合成数据，不训练线上排序模型，也不将规则打分称为 LTR。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--price-weight", type=float, default=DEFAULT_WEIGHTS["price"])
    parser.add_argument("--delivery-weight", type=float, default=DEFAULT_WEIGHTS["delivery"])
    parser.add_argument("--quality-weight", type=float, default=DEFAULT_WEIGHTS["quality"])
    parser.add_argument("--match-weight", type=float, default=DEFAULT_WEIGHTS["spec_match"])
    parser.add_argument("--region-weight", type=float, default=DEFAULT_WEIGHTS["same_region"])
    args = parser.parse_args()

    if not args.data.exists():
        parser.error(
            f"缺少数据文件 {args.data}，请先运行 scripts/build_mro_dataset.py"
        )
    weights = {
        "price": args.price_weight,
        "delivery": args.delivery_weight,
        "quality": args.quality_weight,
        "spec_match": args.match_weight,
        "same_region": args.region_weight,
    }

    rows = load_dataset(args.data)
    grouped = group_by_inquiry(rows)
    meta = (
        json.loads(DEFAULT_META.read_text(encoding="utf-8"))
        if DEFAULT_META.exists()
        else {"synthetic": True, "disclaimer": "合成数据"}
    )
    if not meta.get("synthetic"):
        parser.error("MRO 数据必须显式标注 synthetic=true")

    results = evaluate(grouped, weights)
    report = {
        "experiment": "mro_supplier_recommendation",
        "data_source": "synthetic",
        "disclaimer": meta.get(
            "disclaimer", "本数据集为合成数据，不代表真实成交记录或线上效果。"
        ),
        "data": {
            "inquiry_count": len(grouped),
            "row_count": len(rows),
            "supplier_count": len({row["supplier_id"] for row in rows}),
            "category_count": len({row["category"] for row in rows}),
        },
        "weights": weights,
        "methods_implemented": ["rule-weighted", "price-only", "quality-only"],
        "methods_planned": [
            {
                "name": "learning-to-rank",
                "status": "planned_not_implemented",
                "reason": "需要真实历史询价-报价-成交日志；当前为合成数据，不训练线上 LTR 模型",
            }
        ],
        "results": results,
        "samples": build_samples(grouped, weights, limit=2, top_k=3),
        "note": (
            "规则打分权重与数据生成隐藏效用相互独立配置，便于调整实验；"
            "指标仅说明规则实现在该合成数据上的排序合理性，不代表真实业务收益。"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    markdown = render_markdown(report)
    args.output.with_suffix(".md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"\n结果已保存：{args.output}")


if __name__ == "__main__":
    main()
