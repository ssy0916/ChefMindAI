"""Embedding 推理性能优化对照实验（真实 API 测量，统计口径可复核）。

实验方案（负载为知识库真实切片 + 评测集问题补齐）：
    1 single        单条推理：每条文本一次 API 调用（基线）
    2 batch         批量推理：按 batch_size 分批调用
    3 batch-cache   批量 + 缓存：分别统计冷缓存（首次未命中）与热缓存（全部命中）
    4 batch-async   批量 + 异步并发：asyncio.Semaphore 限制最大在途请求数
另附：
    - cache-stream  重复请求流实验：模拟热点请求，统计缓存命中率与节省的 API 调用次数
    - sweeps        batch_size / 并发度扫描：观察延迟与吞吐的权衡

指标口径（重要）：
    - latency_ms（单请求端到端延迟）= queue_ms（排队等待）+ exec_ms（执行）
      * 异步并发：queue = 取得 Semaphore 之前的等待时间；exec = 该批 API 调用耗时
      * 批量推理：同一批内每个“文本请求”共享该批耗时，因此 P95 反映的是批级延迟；
        另单独报告 batch_ms（批次耗时分布）与 amortized_ms（批次耗时 / 批大小，均摊成本）
      * 缓存热请求：exec 为进程内哈希查找耗时，不代表 API 延迟
    - P50 / P95 采用 nearest-rank 方法：排序后取第 ceil(p/100 * N) 个样本
    - 吞吐量 = 成功文本数 / 端到端墙钟总耗时（条/秒）
    - 每轮重复测量，汇总时合并各轮请求样本；同时保存每轮墙钟耗时
    - 冷/热缓存分开报告，不把热缓存耗时当成远程调用性能

运行：
    uv run python scripts/experiment_embedding_performance.py --sample 40 --rounds 2
    uv run python scripts/experiment_embedding_performance.py --groups single,batch --no-sweeps
    uv run python scripts/experiment_embedding_performance.py --sample 60 --batch-size 10 --concurrency 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from dotenv import load_dotenv

load_dotenv(project_root / ".env")

from sqlalchemy import select

from services.database import rag_chunks, rag_documents
from services.embedding_cache import CachedEmbeddingClient

DEFAULT_GROUPS = "single,batch,batch-cache,batch-async,cache-stream"
_ASYNC_LOOP: asyncio.AbstractEventLoop | None = None


def _get_async_loop() -> asyncio.AbstractEventLoop:
    """所有异步实验复用同一个事件循环，避免 httpx 连接池绑定到已关闭的循环。"""
    global _ASYNC_LOOP
    if _ASYNC_LOOP is None or _ASYNC_LOOP.is_closed():
        _ASYNC_LOOP = asyncio.new_event_loop()
    return _ASYNC_LOOP
NAME_MAP = {
    "single": "单条推理",
    "batch": "批量推理",
    "batch-cache": "批量+缓存",
    "batch-async": "批量+异步并发",
    "cache-stream": "重复请求流 + 缓存",
}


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
    from services.knowledge_base import knowledge_store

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


# ---------------------------------------------------------------------------
# 统计工具（不依赖第三方库，便于单元测试）
# ---------------------------------------------------------------------------


def percentile(values: list[float], percent: float) -> float:
    """nearest-rank 百分位数：排序后取第 ceil(percent/100 * N) 个样本。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(percent / 100 * len(ordered)))
    return ordered[min(len(ordered) - 1, rank - 1)]


def _stat_block(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "mean": round(statistics.mean(values), 3),
        "p50": round(percentile(values, 50), 3),
        "p95": round(percentile(values, 95), 3),
        "max": round(max(values), 3),
    }


def make_observation(
    *,
    scheme: str,
    round_index: int,
    request_id: int,
    text_index: int,
    batch_id: int,
    batch_size: int,
    submit_at: float,
    start_at: float,
    finish_at: float,
    batch_ms: float,
    ok: bool = True,
    error: str | None = None,
) -> dict:
    """记录单条“文本请求”的排队、执行与端到端延迟（单位 ms）。"""
    queue_ms = max(0.0, (start_at - submit_at) * 1000)
    exec_ms = max(0.0, (finish_at - start_at) * 1000)
    latency_ms = max(0.0, (finish_at - submit_at) * 1000)
    return {
        "scheme": scheme,
        "round": round_index,
        "request_id": request_id,
        "text_index": text_index,
        "batch_id": batch_id,
        "batch_size": batch_size,
        "queue_ms": queue_ms,
        "exec_ms": exec_ms,
        "amortized_ms": (batch_ms * 1000 / batch_size) if batch_size else 0.0,
        "latency_ms": latency_ms,
        "batch_ms": batch_ms * 1000,
        "ok": ok,
        "error": error,
    }


def summarize(observations: list[dict], total_seconds: float, text_count: int) -> dict:
    """汇总一批请求样本：延迟分位数、排队/执行拆分、吞吐与错误率。"""
    ok_obs = [item for item in observations if item["ok"]]
    error_count = len(observations) - len(ok_obs)
    total_requests = len(observations)
    latencies = [item["latency_ms"] for item in ok_obs]
    queue = [item["queue_ms"] for item in ok_obs]
    execs = [item["exec_ms"] for item in ok_obs]
    amortized = [item["amortized_ms"] for item in ok_obs]
    batch_ms = [item["batch_ms"] for item in ok_obs]
    summary = {
        "text_count": len(ok_obs),
        "expected_text_count": text_count,
        "request_count": total_requests,
        "ok_count": len(ok_obs),
        "error_count": error_count,
        "error_rate": round(error_count / total_requests, 4) if total_requests else 0.0,
        "total_seconds": round(total_seconds, 4),
        "throughput_texts_per_second": round(len(ok_obs) / total_seconds, 2)
        if total_seconds > 0
        else 0.0,
        "latency_ms": _stat_block(latencies),
        "queue_ms": _stat_block(queue),
        "exec_ms": _stat_block(execs),
        "amortized_ms": _stat_block(amortized),
        "batch_ms": _stat_block(batch_ms),
        "batch_count": len({(item["round"], item["batch_id"]) for item in ok_obs}),
    }
    return summary


# ---------------------------------------------------------------------------
# 各实验方案（均可注入伪客户端做无网络单测）
# ---------------------------------------------------------------------------


def run_single(client, texts: list[str], rounds: int) -> dict:
    """单条推理：每条文本独立 API 调用，无排队。"""
    observations: list[dict] = []
    round_walls: list[float] = []
    request_id = 0
    for round_index in range(rounds):
        round_started = time.perf_counter()
        for index, text in enumerate(texts):
            submit_at = time.perf_counter()
            try:
                client.embed_documents([text])
                finish_at = time.perf_counter()
                ok, error = True, None
            except Exception as exc:  # 记录错误率，不中断整轮实验
                finish_at = time.perf_counter()
                ok, error = False, f"{type(exc).__name__}: {exc}"
            request_id += 1
            observations.append(
                make_observation(
                    scheme="single",
                    round_index=round_index,
                    request_id=request_id,
                    text_index=index,
                    batch_id=index,
                    batch_size=1,
                    submit_at=submit_at,
                    start_at=submit_at,
                    finish_at=finish_at,
                    batch_ms=finish_at - submit_at,
                    ok=ok,
                    error=error,
                )
            )
        round_walls.append(time.perf_counter() - round_started)
    return {
        "summary": summarize(observations, sum(round_walls), len(texts) * rounds),
        "round_wall_seconds": [round(item, 4) for item in round_walls],
        "observations": observations,
    }


def _batches(texts: list[str], batch_size: int) -> list[list[str]]:
    return [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]


def run_batch(client, texts: list[str], batch_size: int, rounds: int) -> dict:
    """批量推理：串行发送批次；同批文本共享批次耗时（另给均摊耗时）。"""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    batches = _batches(texts, batch_size)
    observations: list[dict] = []
    round_walls: list[float] = []
    request_id = 0
    for round_index in range(rounds):
        round_started = time.perf_counter()
        for batch_id, batch in enumerate(batches):
            started = time.perf_counter()
            try:
                client.embed_documents(batch)
                finish_at = time.perf_counter()
                ok, error = True, None
            except Exception as exc:
                finish_at = time.perf_counter()
                ok, error = False, f"{type(exc).__name__}: {exc}"
            batch_seconds = finish_at - started
            for offset, index in enumerate(range(batch_id * batch_size, batch_id * batch_size + len(batch))):
                request_id += 1
                observations.append(
                    make_observation(
                        scheme="batch",
                        round_index=round_index,
                        request_id=request_id,
                        text_index=index,
                        batch_id=batch_id,
                        batch_size=len(batch),
                        submit_at=started,
                        start_at=started,
                        finish_at=finish_at,
                        batch_ms=batch_seconds,
                        ok=ok,
                        error=error,
                    )
                )
        round_walls.append(time.perf_counter() - round_started)
    return {
        "summary": summarize(observations, sum(round_walls), len(texts) * rounds),
        "round_wall_seconds": [round(item, 4) for item in round_walls],
        "observations": observations,
    }


def run_batch_async(
    client, texts: list[str], batch_size: int, concurrency: int, rounds: int
) -> dict:
    """批量 + 异步并发：Semaphore(concurrency) 控制最大在途批次数。

    排队时间 = 拿到 Semaphore 许可的时间 - 任务提交时间；
    执行时间 = 该批 API 调用耗时；端到端延迟 = 排队 + 执行。
    """
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    batches = _batches(texts, batch_size)

    async def embed_batch(batch: list[str]) -> None:
        if hasattr(client, "aembed_documents"):
            await client.aembed_documents(batch)
        else:  # 兼容只有同步接口的客户端
            await asyncio.to_thread(client.embed_documents, batch)

    async def run_round(round_index: int) -> tuple[float, list[dict]]:
        semaphore = asyncio.Semaphore(concurrency)
        observations: list[dict] = []
        submitted_at = time.perf_counter()

        async def worker(batch_id: int, batch: list[str]) -> None:
            async with semaphore:
                start_at = time.perf_counter()
                try:
                    await embed_batch(batch)
                    finish_at = time.perf_counter()
                    ok, error = True, None
                except Exception as exc:
                    finish_at = time.perf_counter()
                    ok, error = False, f"{type(exc).__name__}: {exc}"
            batch_seconds = finish_at - start_at
            for offset, index in enumerate(
                range(batch_id * batch_size, batch_id * batch_size + len(batch))
            ):
                with_obs = make_observation(
                    scheme="batch-async",
                    round_index=round_index,
                    request_id=0,  # 汇总后统一编号
                    text_index=index,
                    batch_id=batch_id,
                    batch_size=len(batch),
                    submit_at=submitted_at,
                    start_at=start_at,
                    finish_at=finish_at,
                    batch_ms=batch_seconds,
                    ok=ok,
                    error=error,
                )
                observations.append(with_obs)

        wall_started = time.perf_counter()
        await asyncio.gather(
            *(worker(batch_id, batch) for batch_id, batch in enumerate(batches))
        )
        wall = time.perf_counter() - wall_started
        observations.sort(key=lambda item: (item["round"], item["text_index"]))
        return wall, observations

    # 跨轮共享同一个运行循环，保持事件循环开销一致
    observations: list[dict] = []
    round_walls: list[float] = []

    async def run_all() -> None:
        try:
            for round_index in range(rounds):
                wall, round_observations = await run_round(round_index)
                round_walls.append(wall)
                observations.extend(round_observations)
        finally:
            # 关闭 httpx 异步连接池，避免事件循环关闭后析构产生噪声堆栈
            async_client = getattr(client, "async_client", None)
            close = getattr(async_client, "close", None)
            if close is not None:
                await close()

    _get_async_loop().run_until_complete(run_all())
    for request_id, item in enumerate(observations, start=1):
        item["request_id"] = request_id
    return {
        "summary": summarize(observations, sum(round_walls), len(texts) * rounds),
        "round_wall_seconds": [round(item, 4) for item in round_walls],
        "observations": observations,
    }


def _run_cached_pass(
    cached: CachedEmbeddingClient,
    texts: list[str],
    batch_size: int,
    rounds: int,
    scheme: str,
) -> tuple[list[dict], list[float]]:
    """按批串行调用带缓存的客户端，记录每批耗时并分摊给批内文本。"""
    batches = _batches(texts, batch_size)
    observations: list[dict] = []
    round_walls: list[float] = []
    request_id = 0
    for round_index in range(rounds):
        round_started = time.perf_counter()
        for batch_id, batch in enumerate(batches):
            started = time.perf_counter()
            try:
                cached.embed_documents(batch)
                finish_at = time.perf_counter()
                ok, error = True, None
            except Exception as exc:
                finish_at = time.perf_counter()
                ok, error = False, f"{type(exc).__name__}: {exc}"
            batch_seconds = finish_at - started
            for index in range(batch_id * batch_size, batch_id * batch_size + len(batch)):
                request_id += 1
                observations.append(
                    make_observation(
                        scheme=scheme,
                        round_index=round_index,
                        request_id=request_id,
                        text_index=index,
                        batch_id=batch_id,
                        batch_size=len(batch),
                        submit_at=started,
                        start_at=started,
                        finish_at=finish_at,
                        batch_ms=batch_seconds,
                        ok=ok,
                        error=error,
                    )
                )
        round_walls.append(time.perf_counter() - round_started)
    return observations, round_walls


def run_batch_with_cache(client_factory, texts: list[str], batch_size: int, rounds: int) -> dict:
    """批量 + 文本级缓存：冷缓存（未命中）与热缓存（全部命中）分开统计。

    client_factory 用于每轮创建全新的底层客户端，避免跨事件循环/缓存状态污染。
    第一遍全部未命中（等同批量推理 + 少量缓存开销），第二遍相同文本全部命中。
    """
    cold_observations: list[dict] = []
    warm_observations: list[dict] = []
    cold_walls: list[float] = []
    warm_walls: list[float] = []
    warm_hit_rates: list[float] = []
    for round_index in range(rounds):
        # 每轮新建缓存客户端与底层客户端：避免跨事件循环/跨轮缓存状态污染
        cached = CachedEmbeddingClient(client_factory(), batch_size=batch_size)
        # 冷缓存：新建缓存客户端后的首次全量调用
        cold_obs, cold_round_walls = _run_cached_pass(
            cached, texts, batch_size, rounds=1, scheme="batch-cache-cold"
        )
        for item in cold_obs:
            item["round"] = round_index
        cold_observations.extend(cold_obs)
        cold_walls.extend(cold_round_walls)
        cold_hits, cold_misses = cached.hits, cached.misses

        # 热缓存：同一批文本再次调用，预期全部命中（进程内哈希查找）
        warm_obs, warm_round_walls = _run_cached_pass(
            cached, texts, batch_size, rounds=1, scheme="batch-cache-warm"
        )
        for item in warm_obs:
            item["round"] = round_index
        warm_observations.extend(warm_obs)
        warm_walls.extend(warm_round_walls)
        warm_hits = cached.hits - cold_hits
        warm_misses = cached.misses - cold_misses
        warm_total = warm_hits + warm_misses
        warm_hit_rates.append(warm_hits / warm_total if warm_total else 0.0)

    return {
        "summary": summarize(warm_observations, sum(warm_walls), len(texts) * rounds),
        "cold": summarize(cold_observations, sum(cold_walls), len(texts) * rounds),
        "warm": summarize(warm_observations, sum(warm_walls), len(texts) * rounds),
        "cold_round_wall_seconds": [round(item, 4) for item in cold_walls],
        "warm_round_wall_seconds": [round(item, 4) for item in warm_walls],
        "warm_cache_hit_rate": round(statistics.mean(warm_hit_rates), 4)
        if warm_hit_rates
        else 0.0,
        "note": "热缓存耗时来自进程内哈希查找，不代表远程 Embedding API 延迟。",
    }


def run_cache_stream(
    client,
    texts: list[str],
    batch_size: int,
    *,
    hot_ratio: float = 0.7,
    seed: int = 42,
) -> dict:
    """重复请求流实验：70% 热点文本重复请求 + 30% 新文本，比较开/关缓存的 API 调用次数与耗时。"""
    if len(texts) < 4:
        raise ValueError("Need at least 4 texts for cache stream experiment")
    hot_count = max(1, int(len(texts) * hot_ratio))
    hot = texts[:hot_count]
    fresh = texts[hot_count:]
    # 第 1 轮：热点文本首次到达（全部未命中）；之后两轮：热点重复 + 新文本到达
    stream = [*hot, *hot, *fresh, *hot, *fresh]

    observations: list[dict] = []
    request_id = 0
    for batch_id, start in enumerate(range(0, len(stream), batch_size)):
        batch = stream[start : start + batch_size]
        started = time.perf_counter()
        try:
            client.embed_documents(batch)
            finish_at = time.perf_counter()
            ok, error = True, None
        except Exception as exc:
            finish_at = time.perf_counter()
            ok, error = False, f"{type(exc).__name__}: {exc}"
        batch_seconds = finish_at - started
        for index in range(start, start + len(batch)):
            request_id += 1
            observations.append(
                make_observation(
                    scheme="cache-stream-uncached",
                    round_index=0,
                    request_id=request_id,
                    text_index=index,
                    batch_id=batch_id,
                    batch_size=len(batch),
                    submit_at=started,
                    start_at=started,
                    finish_at=finish_at,
                    batch_ms=batch_seconds,
                    ok=ok,
                    error=error,
                )
            )
    # 按批次事件重建无缓存方案的墙钟总耗时
    batch_events: dict[int, float] = {}
    for item in observations:
        batch_events[item["batch_id"]] = item["batch_ms"]
    uncached_wall = sum(batch_events.values()) / 1000

    cached = CachedEmbeddingClient(client, batch_size=batch_size)
    cached_observations: list[dict] = []
    cached_wall = 0.0
    request_id = 0
    for batch_id, start in enumerate(range(0, len(stream), batch_size)):
        batch = stream[start : start + batch_size]
        started = time.perf_counter()
        try:
            cached.embed_documents(batch)
            finish_at = time.perf_counter()
            ok, error = True, None
        except Exception as exc:
            finish_at = time.perf_counter()
            ok, error = False, f"{type(exc).__name__}: {exc}"
        batch_seconds = finish_at - started
        cached_wall += batch_seconds
        for index in range(start, start + len(batch)):
            request_id += 1
            cached_observations.append(
                make_observation(
                    scheme="cache-stream-cached",
                    round_index=0,
                    request_id=request_id,
                    text_index=index,
                    batch_id=batch_id,
                    batch_size=len(batch),
                    submit_at=started,
                    start_at=started,
                    finish_at=finish_at,
                    batch_ms=batch_seconds,
                    ok=ok,
                    error=error,
                )
            )
    return {
        "stream_text_count": len(stream),
        "unique_text_count": len(set(stream)),
        "batch_size": batch_size,
        "hot_ratio": hot_ratio,
        "cold_requests": len(hot),
        "cache_hits": cached.hits,
        "cache_misses": cached.misses,
        "cache_hit_rate": round(cached.hit_rate, 4),
        "api_calls_saved_ratio": round(1 - cached.misses / len(stream), 4),
        "uncached": summarize(observations, uncached_wall, len(stream)),
        "cached": summarize(cached_observations, cached_wall, len(stream)),
        "speedup": round(uncached_wall / cached_wall, 3) if cached_wall > 0 else 0.0,
    }


def run_batch_sweep(client, texts: list[str], sizes: list[int]) -> list[dict]:
    rows = []
    for size in sizes:
        report = run_batch(client, texts, size, rounds=1)
        summary = report["summary"]
        rows.append(
            {
                "batch_size": size,
                "total_seconds": summary["total_seconds"],
                "throughput_texts_per_second": summary["throughput_texts_per_second"],
                "latency_p50_ms": summary["latency_ms"]["p50"],
                "latency_p95_ms": summary["latency_ms"]["p95"],
                "batch_p95_ms": summary["batch_ms"]["p95"],
                "amortized_p95_ms": summary["amortized_ms"]["p95"],
                "error_rate": summary["error_rate"],
            }
        )
    return rows


def run_concurrency_sweep(
    client_factory, texts: list[str], batch_size: int, levels: list[int]
) -> list[dict]:
    rows = []
    for level in levels:
        # 每个并发档位使用独立的异步客户端，避免 httpx 连接池绑定到已关闭的事件循环
        report = run_batch_async(client_factory(), texts, batch_size, level, rounds=1)
        summary = report["summary"]
        rows.append(
            {
                "concurrency": level,
                "effective_batches": min(level, math.ceil(len(texts) / batch_size)),
                "total_seconds": summary["total_seconds"],
                "throughput_texts_per_second": summary["throughput_texts_per_second"],
                "latency_p50_ms": summary["latency_ms"]["p50"],
                "latency_p95_ms": summary["latency_ms"]["p95"],
                "queue_p95_ms": summary["queue_ms"]["p95"],
                "error_rate": summary["error_rate"],
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 渲染与入口
# ---------------------------------------------------------------------------


def _row(name: str, summary: dict) -> str:
    return (
        f"| {name} | {summary['total_seconds']} "
        f"| {summary['latency_ms']['mean']} | {summary['latency_ms']['p50']} "
        f"| {summary['latency_ms']['p95']} | {summary['queue_ms']['p95']} "
        f"| {summary['batch_ms']['p95']} | {summary['throughput_texts_per_second']} "
        f"| {summary['error_rate'] * 100:.1f}% |"
    )


def render_markdown(report: dict) -> str:
    results = report["results"]
    lines = [
        "# Embedding 推理性能对照实验",
        "",
        f"模型：{report['model']}；样本 {report['config']['sample']} 条"
        f"（每轮），重复 {report['config']['rounds']} 轮；"
        f"batch_size={report['config']['batch_size']}，并发={report['config']['concurrency']}。",
        "",
        "> 口径：latency = queue（排队）+ exec（执行）。批量方案同批文本共享批次耗时，"
        "因此其 P95 为批级延迟；`batch_ms` 单列批次耗时分布，均摊成本见 JSON 中 `amortized_ms`。"
        "P50/P95 为 nearest-rank 分位数；吞吐量 = 成功文本数 / 墙钟总耗时。",
        "",
        "| 方案 | 总耗时(s) | 平均延迟(ms) | P50(ms) | P95(ms) | 排队P95(ms) | 批次P95(ms) | 吞吐(条/s) | 错误率 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    if "single" in results:
        lines.append(_row(NAME_MAP["single"], results["single"]["summary"]))
    if "batch" in results:
        lines.append(_row(NAME_MAP["batch"], results["batch"]["summary"]))
    if "batch-cache" in results:
        lines.append(_row("批量+缓存（冷缓存）", results["batch-cache"]["cold"]))
        lines.append(_row("批量+缓存（热缓存）", results["batch-cache"]["warm"]))
    if "batch-async" in results:
        lines.append(_row(NAME_MAP["batch-async"], results["batch-async"]["summary"]))
    lines.append("")

    if "batch-cache" in results:
        cache = results["batch-cache"]
        lines += [
            f"缓存组热缓存命中率：{cache['warm_cache_hit_rate'] * 100:.0f}%"
            f"（冷缓存 {cache['cold']['total_seconds']}s → 热缓存 "
            f"{cache['warm']['total_seconds']}s，热缓存为进程内查找，不代表 API 延迟）。",
            "",
        ]

    if "cache-stream" in results:
        stream = results["cache-stream"]
        lines += [
            "## 重复请求流缓存实验",
            "",
            f"模拟 {stream['stream_text_count']} 次请求（热点比例 {stream['hot_ratio']:.0%}，"
            f"唯一文本 {stream['unique_text_count']} 条）：缓存命中率 {stream['cache_hit_rate'] * 100:.1f}%，"
            f"节省 API 文本调用比例 {stream['api_calls_saved_ratio'] * 100:.1f}%，"
            f"总耗时 {stream['uncached']['total_seconds']}s → {stream['cached']['total_seconds']}s"
            f"（{stream['speedup']}x）。",
            "",
        ]

    sweeps = report.get("sweeps") or {}
    if sweeps.get("batch_size"):
        lines += [
            "## Batch Size 扫描（单轮）",
            "",
            "| batch_size | 总耗时(s) | 吞吐(条/s) | 延迟P50(ms) | 延迟P95(ms) | 批次P95(ms) | 均摊P95(ms) | 错误率 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for row in sweeps["batch_size"]:
            lines.append(
                f"| {row['batch_size']} | {row['total_seconds']} | {row['throughput_texts_per_second']} "
                f"| {row['latency_p50_ms']} | {row['latency_p95_ms']} | {row['batch_p95_ms']} "
                f"| {row['amortized_p95_ms']} | {row['error_rate'] * 100:.1f}% |"
            )
        lines.append("")
    if sweeps.get("concurrency"):
        lines += [
            "## 并发度扫描（单轮）",
            "",
            "| 并发度 | 有效并发批数 | 总耗时(s) | 吞吐(条/s) | 延迟P50(ms) | 延迟P95(ms) | 排队P95(ms) | 错误率 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for row in sweeps["concurrency"]:
            lines.append(
                f"| {row['concurrency']} | {row['effective_batches']} | {row['total_seconds']} "
                f"| {row['throughput_texts_per_second']} | {row['latency_p50_ms']} "
                f"| {row['latency_p95_ms']} | {row['queue_p95_ms']} | {row['error_rate'] * 100:.1f}% |"
            )
        lines.append("")

    lines += [
        "## 结果解读",
        "",
        "- **批量推理**：把 N 次 HTTP 往返合并为 1 次，吞吐显著提升；但单请求要等整批完成，"
        "批级延迟随 batch_size 增大而上升，适合离线入库/批量重排，不适合低延迟单条查询。",
        "- **缓存**：相同文本的重复查询（热点问题、重复切片）直接命中进程内缓存，"
        "命中时零远程调用；命中率取决于请求重复度，冷缓存无收益。",
        "- **异步并发**：Semaphore 限制最大在途请求数，避免瞬时打满 API 限流；"
        "并发超过有效批次数后吞吐不再提升，只会增加排队时间与 429 风险。",
        "- **瓶颈**：远程 Embedding 服务受 API 限流、连接池与模型服务吞吐约束，"
        "并发并非越高越好，需要结合错误率与 P95 选择工作点。",
        "",
    ]
    return "\n".join(lines)


def _strip_observations(payload: dict) -> dict:
    """落盘前移除逐条观测明细，控制结果文件体积（明细可由脚本重跑复现）。"""
    cleaned = {key: value for key, value in payload.items() if key != "observations"}
    for key in ("cold", "warm", "summary"):
        if isinstance(cleaned.get(key), dict):
            cleaned[key] = {k: v for k, v in cleaned[key].items() if k != "observations"}
    return cleaned


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=40, help="采样文本条数")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=4, help="异步方案的最大并发数")
    parser.add_argument("--rounds", type=int, default=2, help="每个方案重复轮数")
    parser.add_argument("--groups", default=DEFAULT_GROUPS)
    parser.add_argument("--sweep-batch-sizes", default="1,2,4,8,10")
    parser.add_argument("--sweep-concurrency", default="1,2,4,8")
    parser.add_argument("--no-sweeps", action="store_true")
    parser.add_argument(
        "--provider-max-batch",
        type=int,
        default=10,
        help="Embedding 服务单次请求最大文本数（DashScope text-embedding-v4 为 10）",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root
        / "evaluation"
        / "results"
        / "embedding_performance.json",
    )
    args = parser.parse_args()

    groups = [group.strip() for group in args.groups.split(",") if group.strip()]
    valid = {"single", "batch", "batch-cache", "batch-async", "cache-stream"}
    unknown = set(groups) - valid
    if unknown:
        parser.error(f"未知实验组：{sorted(unknown)}，可选 {sorted(valid)}")
    if args.rounds < 1:
        parser.error("--rounds 必须 >= 1")
    if args.batch_size > args.provider_max_batch:
        parser.error(
            f"--batch-size={args.batch_size} 超过服务上限 {args.provider_max_batch}"
        )

    texts = load_sample_texts(args.sample)
    print(
        f"负载：{len(texts)} 条文本，batch_size={args.batch_size}，"
        f"rounds={args.rounds}，并发={args.concurrency}",
        flush=True,
    )
    client = build_client()
    results: dict[str, dict] = {}
    started_at = datetime.now(timezone.utc).isoformat()
    run_started = time.perf_counter()

    if "single" in groups:
        print("[single] 单条推理...", flush=True)
        results["single"] = _strip_observations(run_single(client, texts, args.rounds))
    if "batch" in groups:
        print("[batch] 批量推理...", flush=True)
        results["batch"] = _strip_observations(
            run_batch(client, texts, args.batch_size, args.rounds)
        )
    if "batch-cache" in groups:
        print("[batch-cache] 批量+缓存...", flush=True)
        results["batch-cache"] = _strip_observations(
            run_batch_with_cache(build_client, texts, args.batch_size, args.rounds)
        )
    if "batch-async" in groups:
        print("[batch-async] 批量+异步并发...", flush=True)
        results["batch-async"] = _strip_observations(
            run_batch_async(client, texts, args.batch_size, args.concurrency, args.rounds)
        )
    if "cache-stream" in groups:
        print("[cache-stream] 重复请求流+缓存...", flush=True)
        results["cache-stream"] = _strip_observations(
            run_cache_stream(client, texts, args.batch_size, seed=args.seed)
        )

    sweeps: dict[str, list[dict]] = {}
    if not args.no_sweeps:
        batch_sizes = sorted(
            {
                int(value)
                for value in args.sweep_batch_sizes.split(",")
                if value.strip()
            }
        )
        if any(size < 1 or size > args.provider_max_batch for size in batch_sizes):
            parser.error(
                f"--sweep-batch-sizes 必须介于 1 与 {args.provider_max_batch} 之间"
            )
        if "batch" in groups and batch_sizes:
            print(f"[sweep] batch_size ∈ {batch_sizes} ...", flush=True)
            sweeps["batch_size"] = run_batch_sweep(client, texts, batch_sizes)
        levels = sorted(
            {int(value) for value in args.sweep_concurrency.split(",") if value.strip()}
        )
        if "batch-async" in groups and levels:
            print(f"[sweep] concurrency ∈ {levels} ...", flush=True)
            sweeps["concurrency"] = run_concurrency_sweep(
                build_client, texts, args.batch_size, levels
            )

    report = {
        "experiment": "embedding_inference_performance",
        "generated_at": started_at,
        "model": os.getenv("EMBEDDING_MODEL", "text-embedding-v4"),
        "config": {
            "sample": len(texts),
            "batch_size": args.batch_size,
            "concurrency": args.concurrency,
            "rounds": args.rounds,
            "groups": groups,
            "provider_max_batch": args.provider_max_batch,
            "sweep_batch_sizes": sweeps.get("batch_size") and [
                row["batch_size"] for row in sweeps["batch_size"]
            ],
            "sweep_concurrency": sweeps.get("concurrency") and [
                row["concurrency"] for row in sweeps["concurrency"]
            ],
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "measurement_seconds": round(time.perf_counter() - run_started, 2),
        },
        "methodology": {
            "latency": "end-to-end per text request = queue_ms + exec_ms",
            "queue": "time waiting for semaphore (async) or 0 (sync/batch)",
            "exec": "API call duration; texts within a batch share the same batch duration",
            "batch_ms": "per-batch wall-clock duration distribution",
            "amortized_ms": "batch_ms / batch_size (throughput cost view)",
            "percentile": "nearest-rank: sorted[ceil(p/100*N)-1]",
            "throughput": "successful texts / total wall-clock seconds",
            "rounds": "each scheme repeated; observations pooled across rounds",
            "cache": "cold = first pass after client creation; warm = second pass (in-process hits only)",
        },
        "results": results,
        "sweeps": sweeps,
        "note": (
            "所有数值为脚本在本机真实调用 Embedding API 的测量结果，可重跑复核；"
            "批量/异步每请求延迟包含等待整批完成的时间，均摊耗时见 amortized_ms。"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    markdown = render_markdown(report)
    args.output.with_suffix(".md").write_text(markdown, encoding="utf-8")
    print("\n" + markdown)
    print(f"\n结果已保存：{args.output}")


if __name__ == "__main__":
    main()
