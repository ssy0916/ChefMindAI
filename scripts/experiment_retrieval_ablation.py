"""检索算法对比实验（消融实验）。

实验分组（对应实验设计文档）：
    A bm25          关键词检索基线
    B vector        向量语义检索
    C hybrid-score  BM25 + Dense 分数加权融合（min-max 归一化 + 加权求和）
    D hybrid        BM25 + Dense + RRF 排名融合
    E hybrid-rerank 混合检索 + Cross-Encoder Reranker 二阶段排序

统一使用 evaluation/retrieval_cases.jsonl 的 50 道人工标注题评测，
每组独立计时并记录：Recall@1、Recall@5、MRR、平均检索耗时、P95 检索耗时。
每组实验结果单独保存，不混合不同实验组的指标。

运行：
    uv run python scripts/experiment_retrieval_ablation.py
    uv run python scripts/experiment_retrieval_ablation.py --groups A,B,C,D  # 不装 rerank 依赖时跳过 E
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from dotenv import load_dotenv

load_dotenv(project_root / ".env")

from services.knowledge_base import knowledge_store

# 实验组定义：编号 -> (展示名称, 检索策略, 是否启用 Reranker)
EXPERIMENT_GROUPS: dict[str, dict[str, Any]] = {
    "A": {"name": "BM25", "strategy": "bm25", "rerank": False},
    "B": {"name": "向量检索", "strategy": "vector", "rerank": False},
    "C": {"name": "混合检索（分数融合）", "strategy": "hybrid-score", "rerank": False},
    "D": {"name": "混合检索（RRF）", "strategy": "hybrid", "rerank": False},
    "E": {"name": "混合+Reranker", "strategy": "hybrid", "rerank": True},
}


def score_case(
    relevant_sources: set[str], ranked_sources: list[str], k_values: tuple[int, ...]
) -> dict[str, float]:
    relevant_ranks = [
        rank
        for rank, source in enumerate(ranked_sources, start=1)
        if source in relevant_sources
    ]
    return {
        **{
            f"recall_at_{k}": len(set(ranked_sources[:k]) & relevant_sources)
            / len(relevant_sources)
            for k in k_values
        },
        "reciprocal_rank": 1 / relevant_ranks[0] if relevant_ranks else 0.0,
    }


def p95(latencies: list[float]) -> float:
    return sorted(latencies)[min(len(latencies) - 1, int(len(latencies) * 0.95))]


def run_group(
    group_id: str, cases: list[dict[str, Any]], top_k: int
) -> dict[str, Any]:
    group = EXPERIMENT_GROUPS[group_id]
    per_case = []
    latencies: list[float] = []
    for case in cases:
        started = time.perf_counter()
        results = knowledge_store.search(
            case["question"],
            limit=top_k,
            strategy=group["strategy"],
            rerank=group["rerank"],
        )
        latencies.append(time.perf_counter() - started)
        ranked_sources = [str(result["source"]) for result in results]
        relevant_sources = set(case["relevant_sources"])
        per_case.append(
            {
                "question": case["question"],
                "expected_sources": sorted(relevant_sources),
                "retrieved_sources": ranked_sources,
                **score_case(relevant_sources, ranked_sources, (1, 5)),
            }
        )

    metrics = {
        "recall_at_1": statistics.mean(item["recall_at_1"] for item in per_case),
        "recall_at_5": statistics.mean(item["recall_at_5"] for item in per_case),
        "mrr": statistics.mean(item["reciprocal_rank"] for item in per_case),
        "mean_latency_ms": statistics.mean(latencies) * 1000,
        "p95_latency_ms": p95(latencies) * 1000,
    }
    return {
        "group": group_id,
        "name": group["name"],
        "strategy": group["strategy"],
        "rerank": group["rerank"],
        "metrics": metrics,
        "cases": per_case,
    }


def render_markdown_table(reports: list[dict[str, Any]]) -> str:
    lines = [
        "| 实验组 | 方法 | Recall@1 | Recall@5 | MRR | 平均耗时(ms) | P95耗时(ms) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for report in reports:
        m = report["metrics"]
        lines.append(
            f"| {report['group']} | {report['name']} "
            f"| {m['recall_at_1']:.3f} | {m['recall_at_5']:.3f} | {m['mrr']:.3f} "
            f"| {m['mean_latency_ms']:.1f} | {m['p95_latency_ms']:.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        type=Path,
        default=project_root / "evaluation" / "retrieval_cases.jsonl",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--groups",
        default="A,B,C,D,E",
        help="逗号分隔的实验组编号，可选 A-E。E 需要安装 rerank 可选依赖。",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "evaluation" / "results" / "retrieval_ablation.json",
    )
    args = parser.parse_args()
    if args.top_k < 5:
        parser.error("--top-k must be >= 5 to report Recall@5")

    cases = [
        json.loads(line)
        for line in args.cases.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not cases:
        parser.error("The evaluation set must contain at least one case")
    if any(not case.get("relevant_sources") for case in cases):
        parser.error("Each case must include at least one relevant source")

    group_ids = [value.strip().upper() for value in args.groups.split(",") if value.strip()]
    unknown = set(group_ids) - set(EXPERIMENT_GROUPS)
    if not group_ids or unknown:
        parser.error(f"--groups must be selected from {sorted(EXPERIMENT_GROUPS)}, got {sorted(unknown)}")

    reports = []
    for group_id in group_ids:
        print(f"[实验组 {group_id}] {EXPERIMENT_GROUPS[group_id]['name']} 评测中...", flush=True)
        try:
            reports.append(run_group(group_id, cases, args.top_k))
        except RuntimeError as error:
            if group_id == "E":
                print(f"[实验组 E] 跳过：{error}", flush=True)
                continue
            raise
        m = reports[-1]["metrics"]
        print(
            f"  Recall@1={m['recall_at_1']:.3f} Recall@5={m['recall_at_5']:.3f} "
            f"MRR={m['mrr']:.3f} 平均={m['mean_latency_ms']:.1f}ms P95={m['p95_latency_ms']:.1f}ms",
            flush=True,
        )

    result = {
        "experiment": "retrieval_ablation",
        "case_count": len(cases),
        "top_k": args.top_k,
        "note": "每组实验独立测量，指标不可跨组混用；E 组依赖可选 Reranker。",
        "groups": reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    table = render_markdown_table(reports)
    table_path = args.output.with_suffix(".md")
    table_path.write_text(
        "# 检索算法对比实验结果\n\n"
        f"评测集：{args.cases.name}（{len(cases)} 题），top_k={args.top_k}\n\n"
        + table
        + "\n",
        encoding="utf-8",
    )
    print("\n" + table)
    print(f"\n结果已保存：{args.output} / {table_path}")


if __name__ == "__main__":
    main()
