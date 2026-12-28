"""Evaluate retrieval against a JSONL set of questions and relevant sources.

Run with:
    uv run python scripts/evaluate_retrieval.py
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
        "precision_at_1": (
            1.0 if ranked_sources and ranked_sources[0] in relevant_sources else 0.0
        ),
        "reciprocal_rank": 1 / relevant_ranks[0] if relevant_ranks else 0.0,
    }


def evaluate(
    cases: list[dict[str, Any]], top_k: int, strategies: list[str]
) -> dict[str, Any]:
    k_values = tuple(sorted({1, 3, top_k}))
    reports = {}
    for strategy in strategies:
        rerank = strategy == "hybrid-rerank"
        retrieval_strategy = "hybrid" if rerank else strategy
        per_case = []
        latencies = []
        for case in cases:
            started = time.perf_counter()
            results = knowledge_store.search(
                case["question"],
                limit=top_k,
                strategy=retrieval_strategy,
                rerank=rerank,
            )
            latencies.append(time.perf_counter() - started)
            ranked_sources = [str(result["source"]) for result in results]
            relevant_sources = set(case["relevant_sources"])
            per_case.append(
                {
                    "question": case["question"],
                    "expected_sources": sorted(relevant_sources),
                    "retrieved_sources": ranked_sources,
                    **score_case(relevant_sources, ranked_sources, k_values),
                }
            )

        metric_names = [
            *(f"recall_at_{k}" for k in k_values),
            "precision_at_1",
            "reciprocal_rank",
        ]
        metrics: dict[str, float] = {
            key: statistics.mean(item[key] for item in per_case)
            for key in metric_names
        }
        metrics["mean_latency_ms"] = statistics.mean(latencies) * 1000
        metrics["p95_latency_ms"] = sorted(latencies)[
            min(len(latencies) - 1, int(len(latencies) * 0.95))
        ] * 1000
        reports[strategy] = {"metrics": metrics, "cases": per_case}
    return {
        "case_count": len(cases),
        "top_k": top_k,
        "strategies": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        type=Path,
        default=project_root / "evaluation" / "retrieval_cases.jsonl",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--strategies",
        default="vector,bm25,hybrid",
        help="Comma-separated retrieval strategies to compare.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    cases = [
        json.loads(line)
        for line in args.cases.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not cases:
        parser.error("The evaluation set must contain at least one case")
    if any(not case.get("relevant_sources") for case in cases):
        parser.error("Each case must include at least one relevant source")

    strategies = [value.strip() for value in args.strategies.split(",") if value.strip()]
    valid_strategies = {"vector", "bm25", "hybrid", "hybrid-score", "hybrid-rerank"}
    if not strategies or set(strategies) - valid_strategies:
        parser.error(f"--strategies must be selected from {sorted(valid_strategies)}")
    report = evaluate(cases, args.top_k, strategies)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
