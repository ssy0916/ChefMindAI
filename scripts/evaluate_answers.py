"""Generate answer samples and summarize human-reviewed answer/citation quality.

Generate samples with configured model credentials:
    uv run python scripts/evaluate_answers.py --mode generate --output evaluation/answer-results.jsonl
After manually setting answer_correct and citation_correct, report:
    uv run python scripts/evaluate_answers.py --mode report --input evaluation/answer-results.jsonl
"""

import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from dotenv import load_dotenv

load_dotenv(project_root / ".env")

_citation_pattern = re.compile(r"\[\s*来源\s*[:：]\s*([^\]\n]+)\]")
_strategies = {"vector", "bm25", "hybrid", "hybrid-rerank"}


def _reviewed_value(value: object) -> bool | None:
    if value is None:
        return None
    if value in (True, 1):
        return True
    if value in (False, 0):
        return False
    raise ValueError("Review values must be true, false, 1, 0, or null.")


def summarize_reviews(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["strategy"]), []).append(row)

    report: dict[str, Any] = {}
    for strategy, cases in grouped.items():
        answer_scores = [
            score
            for case in cases
            if (score := _reviewed_value(case.get("answer_correct"))) is not None
        ]
        citation_scores = [
            score
            for case in cases
            if (score := _reviewed_value(case.get("citation_correct"))) is not None
        ]
        latencies = [float(case["response_latency_ms"]) for case in cases]
        report[strategy] = {
            "case_count": len(cases),
            "reviewed_answer_count": len(answer_scores),
            "answer_accuracy": statistics.mean(answer_scores) if answer_scores else None,
            "reviewed_citation_count": len(citation_scores),
            "citation_accuracy": (
                statistics.mean(citation_scores) if citation_scores else None
            ),
            "mean_latency_ms": statistics.mean(latencies) if latencies else None,
            "p95_latency_ms": (
                sorted(latencies)[min(len(latencies) - 1, int(len(latencies) * 0.95))]
                if latencies
                else None
            ),
        }
    return report


def _generate_samples(
    cases: list[dict[str, Any]],
    strategies: list[str],
    knowledge_base_id: int | None,
    output: Path,
    *,
    overwrite: bool,
) -> None:
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"{output} already exists; choose another path or pass --overwrite."
        )

    from agents.personal_chef import knowledge_store, search_recipes

    selected_kb = knowledge_base_id or knowledge_store.default_knowledge_base_id
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        for strategy in strategies:
            rerank = strategy == "hybrid-rerank"
            os.environ["RETRIEVAL_STRATEGY"] = "hybrid" if rerank else strategy
            os.environ["RERANKER_ENABLED"] = str(rerank).lower()
            for index, case in enumerate(cases, start=1):
                started = time.perf_counter()
                chunks = search_recipes(
                    case["question"],
                    None,
                    thread_id=f"answer-eval-{uuid4()}",
                    knowledge_base_id=selected_kb,
                )
                answer = "".join(
                    chunk if isinstance(chunk, str) else str(chunk) for chunk in chunks
                )
                row = {
                    "strategy": strategy,
                    "question": case["question"],
                    "expected_sources": case["relevant_sources"],
                    "cited_sources": _citation_pattern.findall(answer),
                    "answer": answer,
                    "answer_correct": None,
                    "citation_correct": None,
                    "response_latency_ms": round(
                        (time.perf_counter() - started) * 1000, 2
                    ),
                }
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()
                print(
                    f"{strategy}: completed {index}/{len(cases)}",
                    file=sys.stderr,
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["generate", "report"], required=True)
    parser.add_argument(
        "--cases",
        type=Path,
        default=project_root / "evaluation" / "retrieval_cases.jsonl",
    )
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--strategies",
        default="vector,hybrid",
        help="Comma-separated answer-generation strategies.",
    )
    parser.add_argument("--knowledge-base-id", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing output file.",
    )
    args = parser.parse_args()

    if args.mode == "generate":
        if args.output is None:
            parser.error("--output is required in generate mode")
        strategies = [value.strip() for value in args.strategies.split(",") if value.strip()]
        if not strategies or set(strategies) - _strategies:
            parser.error(f"--strategies must be selected from {sorted(_strategies)}")
        cases = [
            json.loads(line)
            for line in args.cases.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if args.limit is not None:
            if args.limit < 1:
                parser.error("--limit must be positive")
            cases = cases[: args.limit]
        if not cases:
            parser.error("The evaluation set must contain at least one case")
        try:
            _generate_samples(
                cases,
                strategies,
                args.knowledge_base_id,
                args.output,
                overwrite=args.overwrite,
            )
        except Exception as error:
            parser.exit(1, f"Answer evaluation failed: {error}\n")
    else:
        if args.input is None:
            parser.error("--input is required in report mode")
        rows = [
            json.loads(line)
            for line in args.input.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        print(json.dumps(summarize_reviews(rows), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
