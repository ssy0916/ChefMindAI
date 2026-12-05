import tempfile
import sys
import unittest
from pathlib import Path
from datetime import datetime, timezone
from unittest.mock import patch
from sqlalchemy import insert

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services.knowledge_base import (
    KnowledgeStore,
    reciprocal_rank_fusion,
    split_text,
)
from services.database import knowledge_bases, knowledge_base_members, users


class FakeEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        if "鸡蛋" in text:
            return [1.0, 0.0]
        if "牛肉" in text:
            return [0.0, 1.0]
        return [0.2, 0.2]


class ReverseReranker:
    def rerank(
        self, query: str, candidates: list[dict[str, str | float]]
    ) -> list[dict[str, str | float]]:
        return list(reversed(candidates))


class KnowledgeBaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = KnowledgeStore(
            Path(self.temp_dir.name) / "knowledge.db",
            embeddings=FakeEmbeddings(),
        )

    def tearDown(self) -> None:
        self.store.engine.dispose()
        self.temp_dir.cleanup()

    def test_split_text_creates_overlapping_chunks(self) -> None:
        chunks = split_text("abcdefghijklmnop", chunk_size=10, overlap=3)

        self.assertEqual(chunks, ["abcdefghij", "hijklmnop"])

    def test_dashscope_embeddings_send_text_instead_of_token_ids(self) -> None:
        with (
            patch.dict("os.environ", {"DASHSCOPE_API_KEY": "test-key"}, clear=True),
            patch("services.knowledge_base.OpenAIEmbeddings") as embeddings_factory,
        ):
            KnowledgeStore()._embedding_client()

        self.assertFalse(embeddings_factory.call_args.kwargs["check_embedding_ctx_length"])

    def test_ingest_and_search_returns_best_vector_match_and_source(self) -> None:
        self.store.ingest("eggs.md", "鸡蛋可以炒制或煮熟。")
        self.store.ingest("beef.md", "牛肉适合炖煮。")

        matches = self.store.search("鸡蛋怎么做？", limit=1)

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["source"], "eggs.md")
        self.assertIn("鸡蛋", str(matches[0]["content"]))
        self.assertAlmostEqual(float(matches[0]["score"]), 1.0)

    def test_ingesting_same_source_replaces_existing_chunks(self) -> None:
        self.store.ingest("recipe.md", "鸡蛋炒番茄。")
        self.store.ingest("recipe.md", "鸡蛋蒸熟。")

        matches = self.store.search("鸡蛋", limit=10)

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["content"], "鸡蛋蒸熟。")

    def test_bm25_retrieves_exact_chinese_terms_without_embeddings(self) -> None:
        self.store.ingest("eggs.md", "鸡蛋可以炒制或煮熟。")
        self.store.ingest("beef.md", "牛肉适合炖煮。")

        matches = self.store.search("牛肉炖煮", limit=1, strategy="bm25")

        self.assertEqual(matches[0]["source"], "beef.md")

    def test_hybrid_search_retrieves_matching_source(self) -> None:
        self.store.ingest("eggs.md", "鸡蛋可以炒制或煮熟。")
        self.store.ingest("beef.md", "牛肉适合炖煮。")

        matches = self.store.search("牛肉炖煮", limit=1, strategy="hybrid")

        self.assertEqual(matches[0]["source"], "beef.md")

    def test_reranker_can_promote_a_lower_ranked_candidate(self) -> None:
        self.store._reranker = ReverseReranker()
        self.store.ingest("eggs.md", "鸡蛋可以炒制或煮熟。")
        self.store.ingest("beef.md", "牛肉适合炖煮。")

        matches = self.store.search("鸡蛋", limit=1, rerank=True)

        self.assertEqual(matches[0]["source"], "beef.md")

    def test_reciprocal_rank_fusion_rewards_consensus(self) -> None:
        eggs = {"id": 1, "source": "eggs.md", "content": "鸡蛋"}
        beef = {"id": 2, "source": "beef.md", "content": "牛肉"}

        matches = reciprocal_rank_fusion([[eggs, beef], [beef]], limit=2)

        self.assertEqual(matches[0]["source"], "beef.md")

    def test_retrieval_is_scoped_to_the_requested_knowledge_base(self) -> None:
        with self.store.engine.begin() as connection:
            user_id = int(
                connection.execute(
                    insert(users).values(
                        email="private@example.test",
                        password_hash="unused",
                        created_at=datetime.now(timezone.utc),
                    )
                ).inserted_primary_key[0]
            )
            private_base_id = int(
                connection.execute(
                    insert(knowledge_bases).values(
                        name="Private",
                        owner_id=user_id,
                        is_public=False,
                        created_at=datetime.now(timezone.utc),
                    )
                ).inserted_primary_key[0]
            )
            connection.execute(
                insert(knowledge_base_members).values(
                    knowledge_base_id=private_base_id,
                    user_id=user_id,
                    role="owner",
                )
            )
        self.store.ingest("private.md", "牛肉需要炖煮。", private_base_id)

        self.assertEqual(self.store.search("牛肉", strategy="bm25"), [])
        self.assertEqual(
            self.store.search(
                "牛肉", strategy="bm25", knowledge_base_id=private_base_id
            )[0]["source"],
            "private.md",
        )

    def test_has_source_reports_ingested_documents(self) -> None:
        self.assertFalse(self.store.has_source("recipe.md"))
        self.store.ingest("recipe.md", "鸡蛋炒番茄。")
        self.assertTrue(self.store.has_source("recipe.md"))

    def test_retrieval_evaluation_cases_return_expected_sources_at_rank_one(self) -> None:
        self.store.ingest("eggs.md", "鸡蛋可以炒制或煮熟。")
        self.store.ingest("beef.md", "牛肉适合炖煮。")
        evaluation_cases = [
            ("鸡蛋有哪些做法？", "eggs.md"),
            ("牛肉怎么做？", "beef.md"),
        ]

        hits = 0
        for query, expected_source in evaluation_cases:
            results = self.store.search(query, limit=1)
            hits += bool(results and results[0]["source"] == expected_source)

        self.assertEqual(hits, len(evaluation_cases))

    def test_search_returns_no_results_for_empty_store_or_blank_query(self) -> None:
        self.assertEqual(self.store.search("鸡蛋"), [])
        self.store.ingest("eggs.md", "鸡蛋可以炒制。")
        self.assertEqual(self.store.search("   "), [])


if __name__ == "__main__":
    unittest.main()
