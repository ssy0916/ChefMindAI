"""带缓存的 Embedding 客户端封装。

用于推理性能优化实验：对相同文本的 Embedding 结果做进程内缓存，
避免重复调用远程 Embedding API。缓存键为文本的 SHA-256，
命中时直接返回，不消耗 API 配额。

可作为 KnowledgeStore 的 embeddings 参数注入：

    from services.embedding_cache import CachedEmbeddingClient

    store = KnowledgeStore(embeddings=CachedEmbeddingClient(base_client))
"""

import hashlib
from typing import Protocol


class EmbeddingClient(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class CachedEmbeddingClient:
    """为任意 EmbeddingClient 增加文本级缓存与命中统计。"""

    def __init__(self, wrapped: EmbeddingClient, batch_size: int = 10) -> None:
        self._wrapped = wrapped
        self._batch_size = batch_size
        self._cache: dict[str, list[float]] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def embed_query(self, text: str) -> list[float]:
        key = self._key(text)
        cached = self._cache.get(key)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        vector = self._wrapped.embed_query(text)
        self._cache[key] = vector
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """只对缓存未命中的文本调用底层客户端，结果按原顺序合并。"""
        results: list[list[float] | None] = []
        pending_indexes: list[int] = []
        pending_texts: list[str] = []
        for index, text in enumerate(texts):
            cached = self._cache.get(self._key(text))
            if cached is not None:
                self.hits += 1
                results.append(cached)
            else:
                results.append(None)
                pending_indexes.append(index)
                pending_texts.append(text)
        self.misses += len(pending_texts)

        # 去重：同一批文本中重复出现的未命中文本只调用一次
        unique_texts = list(dict.fromkeys(pending_texts))
        for start in range(0, len(unique_texts), self._batch_size):
            batch = unique_texts[start : start + self._batch_size]
            vectors = self._wrapped.embed_documents(batch)
            if len(vectors) != len(batch):
                raise RuntimeError(
                    "Embedding provider returned an unexpected number of vectors"
                )
            for text, vector in zip(batch, vectors, strict=True):
                self._cache[self._key(text)] = vector

        for index, text in zip(pending_indexes, pending_texts, strict=True):
            results[index] = self._cache[self._key(text)]
        return [vector for vector in results if vector is not None]
