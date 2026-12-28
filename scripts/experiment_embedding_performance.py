"""Embedding 推理性能优化对照实验。

实验方案（使用知识库真实切片文本作为负载）：
    1 single       单条推理：每条文本单独一次 API 调用（基线）
    2 batch        批量推理：按 batch_size 分批调用
    3 batch-cache  批量 + 缓存：先冷启动跑一遍，再统计缓存预热后的第二轮
    4 batch-async  批量 + 异步并发：信号量限制并发数的异步调用

指标：总耗时、平均每条耗时、P95 每条耗时、吞吐量（条/秒）。
批量/异步方案的每条耗时 = 批次耗时 / 批次大小（近似值，报告中已注明）。

运行：
    uv run python scripts/experiment_embedding_performance.py
    uv run python scripts/experiment_embedding_performance.py --sample 100 --batch-size 10
"""

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from dotenv import load_dotenv

load_dotenv(project_root / ".env")

from sqlalchemy import select

from services.database import rag_chunks, rag_documents
from services.embedding_cache import CachedEmbeddingClient
from services.knowledge_base import knowledge_store


def build_client():
    from langchain_openai import OpenAIEmbeddings

    api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set DASHSCOPE_API_KEY before running this experiment.")
    return OpenAIEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "text-embedding-v4"),
        api_key=api_key,
        base_url=os.getenv("DASHSCOPE_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or "https://dashscope.aliyuncs.com/compatible-mode/v1",
        check_embedding_ctx_length=False,
    )


def load_sample_texts(limit: int) -> list[str]:
    source_join = rag_chunks.join(
        rag_documents, rag_documents.c.id == rag_chunks.c.document_id
    )
    statement = (
        select(rag_chunks.c.content)
        .select_from(source_join)
        .where(
            rag_chunks.c.knowledge_base_id
            == knowledge_store.default_knowledge_base_id,
            rag_documents.c.status == "completed",
        )
        .limit(limit)
    )
    with knowledge_store.engine.connect() as connection:
        texts = [str(row["content"]) for row in connection.execute(statement).mappings()]
    if not texts:
        raise RuntimeError("知识库为空，请先导入文档。")

    # 切片不足时用评测集问题补齐负载（查询向量化是线上同样存在的工作负载）
    if len(texts) < limit:
        cases_path = project_root / "evaluation" / "retrieval_cases.jsonl"
        if cases_path.exists():
            for line in cases_path.read_text(encoding="utf-8").splitlines():
                if line.strip() and len(texts) < limit:
                    texts.append(json.loads(line)["question"])
    return texts[:limit]


def summarize(latencies: list[float], total_seconds: float, count: int) -> dict:
    return {
        "total_seconds": round(total_seconds, 2),
        "mean_per_text_ms": round(statistics.mean(latencies) * 1000, 2),
        "p95_per_text_ms": round(
            sorted(latencies)[min(len(latencies) - 1, int(len(latencies) * 0.95))]
            * 1000,
            2,
        ),
        "throughput_per_second": round(count / total_seconds, 2),
        "text_count": count,
    }


def run_single(client, texts: list[str]) -> dict:
    latencies = []
    started = time.perf_counter()
    for text in texts:
        call_started = time.perf_counter()
        client.embed_documents([text])
        latencies.append(time.perf_counter() - call_started)
    return summarize(latencies, time.perf_counter() - started, len(texts))


def run_batch(client, texts: list[str], batch_size: int) -> dict:
    latencies = []  # 批次内每条文本的近似耗时 = 批次耗时 / 批次大小
    started = time.perf_counter()
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        call_started = time.perf_counter()
        client.embed_documents(batch)
        per_text = (time.perf_counter() - call_started) / len(batch)
        latencies.extend([per_text] * len(batch))
    return summarize(latencies, time.perf_counter() - started, len(texts))


def run_batch_with_cache(client, texts: list[str], batch_size: int) -> dict:
    cached = CachedEmbeddingClient(client, batch_size=batch_size)
    cold_started = time.perf_counter()
    cached.embed_documents(texts)  # 冷启动：全部未命中
    cold_seconds = time.perf_counter() - cold_started

    warm_started = time.perf_counter()
    cached.embed_documents(texts)  # 预热后：全部命中
    warm_seconds = time.perf_counter() - warm_started
    warm_latencies = [warm_seconds / len(texts)] * len(texts)
    report = summarize(warm_latencies, warm_seconds, len(texts))
    report["cold_total_seconds"] = round(cold_seconds, 2)
    report["cache_hit_rate"] = round(cached.hit_rate, 4)
    return report


def run_batch_async(client, texts: list[str], batch_size: int, concurrency: int) -> dict:
    batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
    semaphore = asyncio.Semaphore(concurrency)
    latencies: list[float] = []

    async def embed_batch(batch: list[str]) -> None:
        async with semaphore:
            started = time.perf_counter()
            await client.aembed_documents(batch)
            per_text = (time.perf_counter() - started) / len(batch)
            latencies.extend([per_text] * len(batch))

    async def run_all() -> float:
        started = time.perf_counter()
        await asyncio.gather(*(embed_batch(batch) for batch in batches))
        return time.perf_counter() - started

    total_seconds = asyncio.run(run_all())
    return summarize(latencies, total_seconds, len(texts))


def render_markdown_table(results: dict[str, dict]) -> str:
    names = {
        "single": "单条推理",
        "batch": "批量推理",
        "batch-cache": "批量+缓存（预热后）",
        "batch-async": "批量+异步并发",
    }
    lines = [
        "| 方案 | 总耗时(s) | 平均每条(ms) | P95每条(ms) | 吞吐量(条/s) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for key, metrics in results.items():
        lines.append(
            f"| {names.get(key, key)} | {metrics['total_seconds']} "
            f"| {metrics['mean_per_text_ms']} | {metrics['p95_per_text_ms']} "
            f"| {metrics['throughput_per_second']} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=60, help="采样文本条数")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=4, help="异步方案的最大并发数")
    parser.add_argument(
        "--groups", default="single,batch,batch-cache,batch-async"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root
        / "evaluation"
        / "results"
        / "embedding_performance.json",
    )
    args = parser.parse_args()

    texts = load_sample_texts(args.sample)
    print(f"负载：知识库切片文本 {len(texts)} 条，batch_size={args.batch_size}")

    client = build_client()
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    results: dict[str, dict] = {}
    runners = {
        "single": lambda: run_single(client, texts),
        "batch": lambda: run_batch(client, texts, args.batch_size),
        "batch-cache": lambda: run_batch_with_cache(client, texts, args.batch_size),
        "batch-async": lambda: run_batch_async(
            client, texts, args.batch_size, args.concurrency
        ),
    }
    for group in groups:
        if group not in runners:
            parser.error(f"未知实验组：{group}，可选 {sorted(runners)}")
        print(f"[{group}] 运行中...", flush=True)
        results[group] = runners[group]()
        print(f"  {results[group]}", flush=True)

    report = {
        "experiment": "embedding_inference_performance",
        "model": os.getenv("EMBEDDING_MODEL", "text-embedding-v4"),
        "batch_size": args.batch_size,
        "concurrency": args.concurrency,
        "note": "批量/异步方案的每条耗时为 批次耗时/批次大小 的近似值。",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    table = render_markdown_table(results)
    args.output.with_suffix(".md").write_text(
        "# Embedding 推理性能对照实验\n\n"
        f"模型：{report['model']}，样本 {len(texts)} 条，"
        f"batch_size={args.batch_size}，并发={args.concurrency}\n\n"
        + table
        + "\n",
        encoding="utf-8",
    )
    print("\n" + table)
    print(f"\n结果已保存：{args.output}")


if __name__ == "__main__":
    main()
