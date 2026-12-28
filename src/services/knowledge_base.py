import hashlib
import math
import os
import re
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from langchain_openai import OpenAIEmbeddings
from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.engine import Engine

from services.database import (
    ensure_public_recipe_knowledge_base,
    get_engine,
    get_database_url,
    initialize_database,
    rag_chunk_terms,
    rag_chunks,
    rag_documents,
)

_project_root = Path(__file__).resolve().parents[2]
_default_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"


class EmbeddingClient(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def rerank(
        self, query: str, candidates: list[dict[str, str | float]]
    ) -> list[dict[str, str | float]]: ...


def split_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap smaller than chunk_size")

    def fixed_chunks(value: str, size: int, shared: int) -> list[str]:
        chunks = []
        step = size - shared
        for start in range(0, len(value), step):
            chunk = value[start : start + size].strip()
            if chunk:
                chunks.append(chunk)
            if start + size >= len(value):
                break
        return chunks

    headings = list(re.finditer(r"(?m)^(#{1,6}\s+.+)$", text))
    if not headings:
        return fixed_chunks(text, chunk_size, overlap)

    chunks: list[str] = []
    for index, heading in enumerate(headings):
        body_end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        title = heading.group(1).strip()
        body = text[heading.end() : body_end].strip()
        available = chunk_size - len(title) - 1
        if available < 1:
            chunks.extend(fixed_chunks(f"{title}\n{body}", chunk_size, overlap))
            continue
        body_chunks = fixed_chunks(body, available, min(overlap, available - 1))
        chunks.extend(f"{title}\n{part}" for part in body_chunks)
    if chunks:
        return chunks
    return fixed_chunks(text, chunk_size, overlap)


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Stored and query embedding dimensions do not match")
    denominator = math.sqrt(sum(value * value for value in left)) * math.sqrt(
        sum(value * value for value in right)
    )
    if denominator == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right, strict=True)) / denominator


def _tokenize(text: str) -> list[str]:
    terms: list[str] = []
    for token in re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", text.lower()):
        if token[0] < "\u3400" or token[0] > "\u9fff":
            terms.append(token)
            continue
        terms.extend(token)
        terms.extend(token[index : index + 2] for index in range(len(token) - 1))
    return terms


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, str | float]]],
    limit: int,
    rank_constant: int = 60,
) -> list[dict[str, str | float]]:
    fused: dict[int, tuple[dict[str, str | float], float]] = {}
    for ranked_list in ranked_lists:
        for rank, match in enumerate(ranked_list, start=1):
            chunk_id = int(match["id"])
            current = fused.get(chunk_id)
            score = 1 / (rank_constant + rank)
            if current is None:
                fused[chunk_id] = (match, score)
            else:
                fused[chunk_id] = (current[0], current[1] + score)
    return [
        {**match, "score": score}
        for match, score in sorted(
            fused.values(), key=lambda item: item[1], reverse=True
        )[:limit]
    ]


def weighted_score_fusion(
    ranked_lists: list[list[dict[str, str | float]]],
    limit: int,
    weights: list[float] | None = None,
) -> list[dict[str, str | float]]:
    """Min-max 归一化加权分数融合。

    与 RRF 的"秩融合"不同，这里使用各路检索的原始分数：
    每一路先按 min-max 归一化到 [0, 1]，再按权重加权求和。
    用于检索对照实验中区分"分数融合"与"排名融合"两种混合策略。
    """
    if not ranked_lists:
        return []
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights must match ranked_lists length")
    if limit <= 0:
        return []

    fused: dict[int, tuple[dict[str, str | float], float]] = {}
    for ranked_list, weight in zip(ranked_lists, weights, strict=True):
        if weight <= 0 or not ranked_list:
            continue
        scores = [float(match["score"]) for match in ranked_list]
        low, high = min(scores), max(scores)
        span = high - low
        for match, raw_score in zip(ranked_list, scores, strict=True):
            normalized = (raw_score - low) / span if span > 0 else 1.0
            chunk_id = int(match["id"])
            current = fused.get(chunk_id)
            contribution = weight * normalized
            if current is None:
                fused[chunk_id] = (match, contribution)
            else:
                fused[chunk_id] = (current[0], current[1] + contribution)
    return [
        {**match, "score": score}
        for match, score in sorted(
            fused.values(), key=lambda item: item[1], reverse=True
        )[:limit]
    ]


class KnowledgeStore:
    def __init__(
        self,
        database_path: Path | None = None,
        embeddings: EmbeddingClient | None = None,
        *,
        database_url: str | None = None,
        engine: Engine | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        if engine is not None:
            self.engine = engine
        elif database_url is not None:
            self.engine = get_engine(database_url)
        elif database_path is not None:
            self.engine = get_engine(f"sqlite:///{Path(database_path).resolve().as_posix()}")
        else:
            self.engine = get_engine(get_database_url())
        self._embeddings = embeddings
        self._reranker = reranker
        initialize_database(self.engine)
        self.default_knowledge_base_id = ensure_public_recipe_knowledge_base(self.engine)

    def _embedding_client(self) -> EmbeddingClient:
        if self._embeddings is None:
            api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "Set DASHSCOPE_API_KEY before importing or searching knowledge documents."
                )
            self._embeddings = OpenAIEmbeddings(
                model=os.getenv("EMBEDDING_MODEL", "text-embedding-v4"),
                api_key=api_key,
                base_url=os.getenv("DASHSCOPE_BASE_URL")
                or os.getenv("OPENAI_BASE_URL")
                or _default_base_url,
                check_embedding_ctx_length=False,
            )
        return self._embeddings

    def _embed_documents(self, chunks: list[str]) -> list[list[float]]:
        vectors = self._embedding_client().embed_documents(chunks)
        if len(vectors) != len(chunks):
            raise RuntimeError("Embedding provider returned an unexpected number of vectors")
        for vector in vectors:
            if not vector or any(not math.isfinite(value) for value in vector):
                raise RuntimeError("Embedding provider returned an invalid vector")
        return vectors

    def ingest(
        self,
        source: str,
        content: str,
        knowledge_base_id: int | None = None,
        *,
        document_id: str | None = None,
        filename: str | None = None,
        upload_path: str | None = None,
    ) -> int:
        chunks = split_text(content)
        if not chunks:
            raise ValueError("Document content must contain non-whitespace text")
        vectors = self._embed_documents(chunks)
        kb_id = knowledge_base_id or self.default_knowledge_base_id
        now = datetime.now(timezone.utc)
        target_document_id = document_id or str(uuid4())
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        tokenized_chunks = [_tokenize(chunk) for chunk in chunks]

        with self.engine.begin() as connection:
            old_document_id = connection.execute(
                select(rag_documents.c.id).where(
                    rag_documents.c.knowledge_base_id == kb_id,
                    rag_documents.c.source == source,
                )
            ).scalar_one_or_none()
            if old_document_id is not None and old_document_id != target_document_id:
                connection.execute(
                    delete(rag_chunk_terms).where(
                        rag_chunk_terms.c.chunk_id.in_(
                            select(rag_chunks.c.id).where(
                                rag_chunks.c.document_id == old_document_id
                            )
                        )
                    )
                )
                connection.execute(
                    delete(rag_chunks).where(
                        rag_chunks.c.document_id == old_document_id
                    )
                )
                connection.execute(
                    delete(rag_documents).where(rag_documents.c.id == old_document_id)
                )
            existing_target = connection.execute(
                select(rag_documents.c.id).where(
                    rag_documents.c.id == target_document_id
                )
            ).scalar_one_or_none()
            if existing_target is not None:
                connection.execute(
                    delete(rag_chunk_terms).where(
                        rag_chunk_terms.c.chunk_id.in_(
                            select(rag_chunks.c.id).where(
                                rag_chunks.c.document_id == target_document_id
                            )
                        )
                    )
                )
                connection.execute(
                    delete(rag_chunks).where(
                        rag_chunks.c.document_id == target_document_id
                    )
                )
                connection.execute(
                    update(rag_documents)
                    .where(rag_documents.c.id == target_document_id)
                    .values(
                        source=source,
                        filename=filename,
                        upload_path=upload_path,
                        content_hash=content_hash,
                        status="completed",
                        error=None,
                        updated_at=now,
                    )
                )
            else:
                connection.execute(
                    insert(rag_documents).values(
                        id=target_document_id,
                        knowledge_base_id=kb_id,
                        source=source,
                        filename=filename,
                        upload_path=upload_path,
                        content_hash=content_hash,
                        status="completed",
                        error=None,
                        created_at=now,
                        updated_at=now,
                    )
                )
            for index, (chunk, vector, tokens) in enumerate(
                zip(chunks, vectors, tokenized_chunks, strict=True)
            ):
                chunk_id = int(
                    connection.execute(
                        insert(rag_chunks).values(
                            document_id=target_document_id,
                            knowledge_base_id=kb_id,
                            chunk_index=index,
                            content=chunk,
                            embedding=vector,
                            token_count=len(tokens),
                        )
                    ).inserted_primary_key[0]
                )
                frequencies = Counter(tokens)
                if frequencies:
                    connection.execute(
                        insert(rag_chunk_terms),
                        [
                            {
                                "chunk_id": chunk_id,
                                "term": term[:100],
                                "frequency": frequency,
                            }
                            for term, frequency in frequencies.items()
                        ],
                    )
        return len(chunks)

    def has_source(
        self, source: str, knowledge_base_id: int | None = None
    ) -> bool:
        kb_id = knowledge_base_id or self.default_knowledge_base_id
        with self.engine.connect() as connection:
            return (
                connection.execute(
                    select(rag_documents.c.id).where(
                        rag_documents.c.knowledge_base_id == kb_id,
                        rag_documents.c.source == source,
                        rag_documents.c.status == "completed",
                    )
                ).first()
                is not None
            )

    def _vector_search(
        self, query_vector: list[float], knowledge_base_id: int, limit: int
    ) -> list[dict[str, str | float]]:
        source_join = rag_chunks.join(
            rag_documents, rag_documents.c.id == rag_chunks.c.document_id
        )
        if self.engine.dialect.name == "postgresql":
            distance = rag_chunks.c.embedding.cosine_distance(query_vector)
            statement = (
                select(
                    rag_chunks.c.id,
                    rag_documents.c.source,
                    rag_chunks.c.content,
                    (1 - distance).label("score"),
                )
                .select_from(source_join)
                .where(
                    rag_chunks.c.knowledge_base_id == knowledge_base_id,
                    rag_documents.c.status == "completed",
                )
                .order_by(distance)
                .limit(limit)
            )
            with self.engine.connect() as connection:
                rows = connection.execute(statement).mappings().all()
            return [
                {
                    "id": int(row["id"]),
                    "source": str(row["source"]),
                    "content": str(row["content"]),
                    "score": float(row["score"]),
                }
                for row in rows
            ]

        statement = (
            select(
                rag_chunks.c.id,
                rag_chunks.c.embedding,
                rag_documents.c.source,
                rag_chunks.c.content,
            )
            .select_from(source_join)
            .where(
                rag_chunks.c.knowledge_base_id == knowledge_base_id,
                rag_documents.c.status == "completed",
            )
        )
        with self.engine.connect() as connection:
            rows = connection.execute(statement).mappings().all()
        matches = [
            {
                "id": int(row["id"]),
                "source": str(row["source"]),
                "content": str(row["content"]),
                "score": _cosine_similarity(row["embedding"], query_vector),
            }
            for row in rows
        ]
        return sorted(matches, key=lambda match: float(match["score"]), reverse=True)[
            :limit
        ]

    def _bm25_search(
        self, query: str, knowledge_base_id: int, limit: int
    ) -> list[dict[str, str | float]]:
        terms = list(dict.fromkeys(_tokenize(query)))
        if not terms:
            return []

        with self.engine.connect() as connection:
            document_count = int(
                connection.execute(
                    select(func.count())
                    .select_from(rag_chunks)
                    .where(rag_chunks.c.knowledge_base_id == knowledge_base_id)
                ).scalar_one()
            )
            if not document_count:
                return []
            average_length = float(
                connection.execute(
                    select(func.avg(rag_chunks.c.token_count)).where(
                        rag_chunks.c.knowledge_base_id == knowledge_base_id
                    )
                ).scalar_one()
                or 1
            )
            term_statistics = connection.execute(
                select(
                    rag_chunk_terms.c.term,
                    func.count(rag_chunk_terms.c.chunk_id).label("document_frequency"),
                )
                .select_from(
                    rag_chunk_terms.join(
                        rag_chunks, rag_chunks.c.id == rag_chunk_terms.c.chunk_id
                    )
                )
                .where(
                    rag_chunks.c.knowledge_base_id == knowledge_base_id,
                    rag_chunk_terms.c.term.in_(terms),
                )
                .group_by(rag_chunk_terms.c.term)
            ).all()
            document_frequencies = {
                str(row.term): int(row.document_frequency) for row in term_statistics
            }
            if not document_frequencies:
                return []

            source_join = (
                rag_chunk_terms.join(
                    rag_chunks, rag_chunks.c.id == rag_chunk_terms.c.chunk_id
                )
                .join(rag_documents, rag_documents.c.id == rag_chunks.c.document_id)
            )
            rows = connection.execute(
                select(
                    rag_chunks.c.id,
                    rag_chunks.c.content,
                    rag_chunks.c.token_count,
                    rag_documents.c.source,
                    rag_chunk_terms.c.term,
                    rag_chunk_terms.c.frequency,
                )
                .select_from(source_join)
                .where(
                    rag_chunks.c.knowledge_base_id == knowledge_base_id,
                    rag_documents.c.status == "completed",
                    rag_chunk_terms.c.term.in_(list(document_frequencies)),
                )
            ).mappings().all()

        k1 = 1.5
        b = 0.75
        scores: dict[int, dict[str, str | float]] = {}
        for row in rows:
            term = str(row["term"])
            frequency = int(row["frequency"])
            document_frequency = document_frequencies[term]
            inverse_document_frequency = math.log(
                1 + (document_count - document_frequency + 0.5) / (document_frequency + 0.5)
            )
            length = int(row["token_count"])
            score = inverse_document_frequency * (
                frequency * (k1 + 1)
                / (frequency + k1 * (1 - b + b * length / average_length))
            )
            chunk_id = int(row["id"])
            if chunk_id not in scores:
                scores[chunk_id] = {
                    "id": chunk_id,
                    "source": str(row["source"]),
                    "content": str(row["content"]),
                    "score": 0.0,
                }
            scores[chunk_id]["score"] = float(scores[chunk_id]["score"]) + score
        return sorted(
            scores.values(), key=lambda match: float(match["score"]), reverse=True
        )[:limit]

    def search(
        self,
        query: str,
        limit: int = 4,
        *,
        knowledge_base_id: int | None = None,
        strategy: str = "vector",
        rerank: bool = False,
    ) -> list[dict[str, str | float]]:
        if not query.strip() or limit <= 0:
            return []
        if strategy not in {"vector", "bm25", "hybrid", "hybrid-score"}:
            raise ValueError(
                "strategy must be vector, bm25, hybrid, or hybrid-score"
            )

        kb_id = knowledge_base_id or self.default_knowledge_base_id
        candidate_limit = max(limit * 4, limit) if rerank else limit
        if strategy == "bm25":
            results = self._bm25_search(query, kb_id, candidate_limit)
        else:
            vector_matches: list[dict[str, str | float]] = []
            bm25_matches: list[dict[str, str | float]] = []
            if strategy in {"vector", "hybrid", "hybrid-score"}:
                with self.engine.connect() as connection:
                    has_chunks = connection.execute(
                        select(rag_chunks.c.id)
                        .where(rag_chunks.c.knowledge_base_id == kb_id)
                        .limit(1)
                    ).first()
                if has_chunks:
                    query_vector = self._embedding_client().embed_query(query)
                    vector_matches = self._vector_search(
                        query_vector, kb_id, max(candidate_limit * 4, candidate_limit)
                    )
            if strategy in {"hybrid", "hybrid-score"}:
                bm25_matches = self._bm25_search(
                    query, kb_id, max(candidate_limit * 4, candidate_limit)
                )
            if strategy == "vector":
                results = vector_matches[:candidate_limit]
            elif strategy == "hybrid-score":
                results = weighted_score_fusion(
                    [vector_matches, bm25_matches], candidate_limit
                )
            else:
                results = reciprocal_rank_fusion(
                    [vector_matches, bm25_matches], candidate_limit
                )

        if rerank and results:
            reranker = self._reranker or self._load_reranker(
                os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
            )
            self._reranker = reranker
            results = reranker.rerank(query, results)[:limit]
        return results

    @staticmethod
    @lru_cache(maxsize=2)
    def _load_reranker(model_name: str) -> Reranker:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as error:
            raise RuntimeError(
                "Install the optional reranker dependency with "
                "`uv sync --extra rerank` before enabling reranking."
            ) from error

        class SentenceTransformersReranker:
            def __init__(self) -> None:
                self.model = CrossEncoder(model_name)

            def rerank(
                self, query: str, candidates: list[dict[str, str | float]]
            ) -> list[dict[str, str | float]]:
                pairs = [(query, str(item["content"])) for item in candidates]
                scores = self.model.predict(pairs)
                reranked = [
                    {**item, "score": float(score)}
                    for item, score in zip(candidates, scores, strict=True)
                ]
                return sorted(
                    reranked, key=lambda item: float(item["score"]), reverse=True
                )

        return SentenceTransformersReranker()


knowledge_store = KnowledgeStore()
