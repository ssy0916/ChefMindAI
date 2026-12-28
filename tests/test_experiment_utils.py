import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services.embedding_cache import CachedEmbeddingClient
from services.knowledge_base import weighted_score_fusion


class WeightedScoreFusionTests(unittest.TestCase):
    def test_merges_lists_with_normalized_weighted_scores(self) -> None:
        vector = [
            {"id": 1, "source": "a", "content": "x", "score": 0.9},
            {"id": 2, "source": "b", "content": "y", "score": 0.1},
        ]
        bm25 = [
            {"id": 2, "source": "b", "content": "y", "score": 10.0},
            {"id": 3, "source": "c", "content": "z", "score": 1.0},
        ]
        # 提高 BM25 路权重，使两路均出现的 id=2 胜出
        fused = weighted_score_fusion([vector, bm25], limit=3, weights=[0.4, 0.6])
        ids = [int(item["id"]) for item in fused]
        # id=2 在两路都出现且 BM25 侧归一化得分最高，应排第一
        self.assertEqual(ids[0], 2)
        self.assertEqual(len(ids), 3)

    def test_weights_shift_ranking(self) -> None:
        vector = [{"id": 1, "source": "a", "content": "x", "score": 1.0}]
        bm25 = [{"id": 2, "source": "b", "content": "y", "score": 1.0}]
        vector_first = weighted_score_fusion([vector, bm25], limit=2, weights=[1.0, 0.1])
        bm25_first = weighted_score_fusion([vector, bm25], limit=2, weights=[0.1, 1.0])
        self.assertEqual(int(vector_first[0]["id"]), 1)
        self.assertEqual(int(bm25_first[0]["id"]), 2)

    def test_weights_length_must_match(self) -> None:
        with self.assertRaises(ValueError):
            weighted_score_fusion(
                [[{"id": 1, "source": "a", "content": "x", "score": 1.0}]],
                limit=1,
                weights=[1.0, 2.0],
            )

    def test_empty_input(self) -> None:
        self.assertEqual(weighted_score_fusion([], limit=5), [])
        self.assertEqual(
            weighted_score_fusion(
                [[{"id": 1, "source": "a", "content": "x", "score": 1.0}]], limit=0
            ),
            [],
        )


class FakeEmbeddingClient:
    def __init__(self) -> None:
        self.document_calls = 0
        self.query_calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return [float(len(text)), 1.0]


class CachedEmbeddingClientTests(unittest.TestCase):
    def test_duplicate_texts_hit_cache(self) -> None:
        fake = FakeEmbeddingClient()
        client = CachedEmbeddingClient(fake, batch_size=10)
        first = client.embed_documents(["番茄", "鸡蛋", "番茄"])
        second = client.embed_documents(["番茄", "鸡蛋", "番茄"])
        self.assertEqual(first, second)
        # 去重后只有 2 条唯一文本，底层只调用一次
        self.assertEqual(fake.document_calls, 1)
        self.assertEqual(client.cache_size, 2)
        # 第一轮 3 条全部未命中（冷缓存），第二轮 3 条全部命中
        self.assertEqual(client.hits, 3)
        self.assertEqual(client.misses, 3)

    def test_embed_query_uses_cache(self) -> None:
        fake = FakeEmbeddingClient()
        client = CachedEmbeddingClient(fake)
        client.embed_query("番茄炒蛋")
        client.embed_query("番茄炒蛋")
        self.assertEqual(fake.query_calls, 1)
        self.assertEqual(client.hits, 1)

    def test_results_keep_original_order(self) -> None:
        fake = FakeEmbeddingClient()
        client = CachedEmbeddingClient(fake, batch_size=2)
        client.embed_documents(["长文本一二三", "短"])
        vectors = client.embed_documents(["短", "长文本一二三", "新文本"])
        self.assertEqual(vectors[0], [1.0, 1.0])
        self.assertEqual(vectors[1], [6.0, 1.0])
        self.assertEqual(vectors[2], [3.0, 1.0])


if __name__ == "__main__":
    unittest.main()
