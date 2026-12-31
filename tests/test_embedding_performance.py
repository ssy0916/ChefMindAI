import asyncio
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import experiment_embedding_performance as perf  # noqa: E402


class FakeSyncClient:
    def __init__(self, delay: float = 0.004, fail: bool = False) -> None:
        self.delay = delay
        self.fail = fail
        self.calls = 0
        self.batch_sizes: list[int] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        self.batch_sizes.append(len(texts))
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("provider unavailable")
        return [[1.0, float(len(item))] for item in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class FakeAsyncClient(FakeSyncClient):
    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        self.batch_sizes.append(len(texts))
        await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("provider unavailable")
        return [[1.0, float(len(item))] for item in texts]


class StatisticsTests(unittest.TestCase):
    def test_percentile_nearest_rank(self) -> None:
        values = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
        self.assertEqual(perf.percentile(values, 50), 50.0)
        self.assertEqual(perf.percentile(values, 95), 100.0)
        self.assertEqual(perf.percentile([5.0], 95), 5.0)
        self.assertEqual(perf.percentile([], 95), 0.0)

    def test_observation_splits_queue_and_exec(self) -> None:
        obs = perf.make_observation(
            scheme="batch-async",
            round_index=0,
            request_id=1,
            text_index=0,
            batch_id=0,
            batch_size=4,
            submit_at=100.0,
            start_at=100.05,
            finish_at=100.25,
            batch_ms=0.2,
        )
        self.assertAlmostEqual(obs["queue_ms"], 50.0, places=3)
        self.assertAlmostEqual(obs["exec_ms"], 200.0, places=3)
        self.assertAlmostEqual(obs["latency_ms"], 250.0, places=3)
        self.assertAlmostEqual(obs["amortized_ms"], 50.0, places=3)
        self.assertAlmostEqual(obs["batch_ms"], 200.0, places=3)

    def test_summarize_reports_error_rate_and_throughput(self) -> None:
        observations = [
            {"latency_ms": 10.0, "queue_ms": 1.0, "exec_ms": 9.0, "amortized_ms": 4.5, "batch_ms": 9.0, "ok": True, "round": 0, "batch_id": 0},
            {"latency_ms": 20.0, "queue_ms": 2.0, "exec_ms": 18.0, "amortized_ms": 9.0, "batch_ms": 18.0, "ok": True, "round": 0, "batch_id": 1},
            {"latency_ms": 5.0, "queue_ms": 0.0, "exec_ms": 5.0, "amortized_ms": 5.0, "batch_ms": 5.0, "ok": False, "round": 0, "batch_id": 2},
        ]
        summary = perf.summarize(observations, 2.0, 3)
        self.assertEqual(summary["ok_count"], 2)
        self.assertEqual(summary["error_count"], 1)
        self.assertAlmostEqual(summary["error_rate"], 0.3333, places=4)
        self.assertAlmostEqual(summary["throughput_texts_per_second"], 1.0, places=2)
        self.assertEqual(summary["latency_ms"]["p50"], 10.0)
        self.assertEqual(summary["latency_ms"]["p95"], 20.0)
        self.assertEqual(summary["queue_ms"]["p95"], 2.0)


class SchemeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.texts = [f"文本-{index}" for index in range(8)]

    def test_single_and_batch_split_boundaries(self) -> None:
        single = perf.run_single(FakeSyncClient(delay=0.002), self.texts, rounds=1)
        self.assertEqual(single["summary"]["ok_count"], 8)
        self.assertEqual(single["summary"]["error_rate"], 0.0)
        self.assertEqual(single["summary"]["queue_ms"]["p95"], 0.0)

        client = FakeSyncClient(delay=0.005)
        batch = perf.run_batch(client, self.texts, batch_size=4, rounds=1)
        self.assertEqual(client.batch_sizes, [4, 4])
        summary = batch["summary"]
        self.assertEqual(summary["batch_count"], 2)
        # 批内每条请求共享批次耗时，均摊耗时 = 批次耗时 / 4
        self.assertAlmostEqual(
            summary["latency_ms"]["mean"], summary["batch_ms"]["mean"], places=3
        )
        self.assertAlmostEqual(
            summary["amortized_ms"]["mean"] * 4, summary["batch_ms"]["mean"], places=2
        )

    def test_batch_records_errors_without_aborting(self) -> None:
        report = perf.run_batch(FakeSyncClient(delay=0.001, fail=True), self.texts, 4, 1)
        self.assertEqual(report["summary"]["error_rate"], 1.0)
        self.assertEqual(report["summary"]["ok_count"], 0)

    def test_async_semaphore_creates_queueing(self) -> None:
        client = FakeAsyncClient(delay=0.02)
        report = perf.run_batch_async(client, self.texts, batch_size=2, concurrency=1, rounds=1)
        summary = report["summary"]
        self.assertEqual(summary["ok_count"], 8)
        self.assertEqual(summary["error_rate"], 0.0)
        # 并发度为 1 时，除第一批外其余批次必须排队等待
        self.assertGreater(summary["queue_ms"]["p95"], 3.0)
        self.assertGreater(
            summary["latency_ms"]["p95"], summary["exec_ms"]["p50"]
        )
        self.assertEqual(client.batch_sizes, [2, 2, 2, 2])

    def test_async_concurrency_limits_inflight_batches(self) -> None:
        fast = perf.run_batch_async(
            FakeAsyncClient(delay=0.02), self.texts, batch_size=4, concurrency=2, rounds=1
        )
        serial = perf.run_batch_async(
            FakeAsyncClient(delay=0.02), self.texts, batch_size=4, concurrency=1, rounds=1
        )
        self.assertLess(
            fast["summary"]["total_seconds"], serial["summary"]["total_seconds"]
        )

    def test_cache_cold_misses_and_warm_hits(self) -> None:
        client = FakeSyncClient(delay=0.003)
        report = perf.run_batch_with_cache(lambda: client, self.texts, batch_size=4, rounds=1)
        self.assertEqual(report["cold"]["error_rate"], 0.0)
        self.assertEqual(report["cold"]["ok_count"], 8)
        self.assertAlmostEqual(report["warm_cache_hit_rate"], 1.0)
        self.assertLess(report["warm"]["total_seconds"], report["cold"]["total_seconds"])
        # 冷缓存 2 次 API 调用，热缓存 0 次
        self.assertEqual(client.calls, 2)

    def test_cache_stream_reports_hits_and_saves_calls(self) -> None:
        texts = [f"查询-{index}" for index in range(10)]
        client = FakeSyncClient(delay=0.002)
        report = perf.run_cache_stream(client, texts, batch_size=4)
        self.assertEqual(
            report["cache_hits"] + report["cache_misses"], report["stream_text_count"]
        )
        self.assertGreater(report["cache_hit_rate"], 0.5)
        self.assertLess(report["cache_hit_rate"], 1.0)
        self.assertGreater(report["api_calls_saved_ratio"], 0.5)
        self.assertLess(report["cached"]["total_seconds"], report["uncached"]["total_seconds"])

    def test_sweeps_return_expected_rows(self) -> None:
        batch_rows = perf.run_batch_sweep(FakeSyncClient(delay=0.001), self.texts, [1, 4])
        self.assertEqual([row["batch_size"] for row in batch_rows], [1, 4])
        concurrency_rows = perf.run_concurrency_sweep(
            lambda: FakeAsyncClient(delay=0.005), self.texts, 4, [1, 2]
        )
        self.assertEqual([row["concurrency"] for row in concurrency_rows], [1, 2])
        self.assertEqual(concurrency_rows[1]["effective_batches"], 2)


if __name__ == "__main__":
    unittest.main()


def tearDownModule() -> None:
    loop = getattr(perf, "_ASYNC_LOOP", None)
    if loop is not None and not loop.is_closed():
        loop.close()
