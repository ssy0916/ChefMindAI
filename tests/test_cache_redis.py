import os
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import update

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault(
    "JWT_SECRET_KEY", "test-secret-key-with-at-least-thirty-two-characters"
)
os.environ.setdefault("DASHSCOPE_API_KEY", "test-api-key")
os.environ.setdefault("DASHSCOPE_BASE_URL", "https://example.invalid/v1")
os.environ.setdefault("TAVILY_API_KEY", "test-tavily-key")
os.environ.setdefault("KNOWLEDGE_INGEST_API_KEY", "test-knowledge-key")

from main import app  # noqa: E402
from services import cache as cache_service  # noqa: E402
from services.auth import create_access_token, register_user  # noqa: E402
from services.database import get_engine, rag_documents  # noqa: E402


class BrokenPrimary:
    """模拟 Redis 故障：所有操作都抛出连接异常。"""

    def get(self, key):
        raise ConnectionError("redis down")

    def set(self, key, value, ttl=None, nx=False):
        raise ConnectionError("redis down")

    def delete(self, *keys):
        raise ConnectionError("redis down")

    def exists(self, key):
        raise ConnectionError("redis down")

    def ping(self):
        raise ConnectionError("redis down")

    def close(self):
        return None


class CacheBackendTests(unittest.TestCase):
    def test_memory_cache_supports_ttl_nx_and_delete(self) -> None:
        cache = cache_service.MemoryCache()
        self.assertTrue(cache.set("k", "v", ttl=30))
        self.assertEqual(cache.get("k"), "v")
        self.assertFalse(cache.set("k", "other", ttl=30, nx=True))
        self.assertEqual(cache.get("k"), "v")
        self.assertEqual(cache.delete("k", "missing"), 1)
        self.assertIsNone(cache.get("k"))

        self.assertTrue(cache.set("expiring", "v", ttl=0.05))
        time.sleep(0.08)
        self.assertIsNone(cache.get("expiring"))

    def test_resilient_cache_degrades_and_honours_required(self) -> None:
        fallback = cache_service.MemoryCache()
        cache = cache_service.ResilientCache(
            BrokenPrimary(), fallback, required=False, retry_after_seconds=60
        )
        self.assertTrue(cache.set("key", "value", ttl=30))
        self.assertEqual(cache.get("key"), "value")
        self.assertTrue(cache.using_fallback)

        required_cache = cache_service.ResilientCache(
            BrokenPrimary(), cache_service.MemoryCache(), required=True
        )
        with self.assertRaises(cache_service.CacheUnavailableError):
            required_cache.get("key")

    def test_build_cache_memory_backend_and_required_flag(self) -> None:
        cache = cache_service.build_cache(backend="memory", redis_url="", required=False)
        self.assertTrue(cache.set("k", "v", ttl=10))
        self.assertEqual(cache.get("k"), "v")
        with self.assertRaises(cache_service.CacheUnavailableError):
            cache_service.build_cache(backend="auto", redis_url="", required=True)

    def test_redis_cache_prefixes_keys_and_sets_ttl(self) -> None:
        class FakeRedisClient:
            def __init__(self) -> None:
                self.store: dict[str, str] = {}
                self.expires: dict[str, int | None] = {}
                self.set_calls: list[tuple[str, str, int | None, bool]] = []

            def get(self, key):
                return self.store.get(key)

            def set(self, key, value, ex=None, nx=False):
                self.set_calls.append((key, value, ex, nx))
                if nx and key in self.store:
                    return False
                self.store[key] = value
                self.expires[key] = ex
                return True

            def delete(self, *keys):
                removed = 0
                for key in keys:
                    if self.store.pop(key, None) is not None:
                        removed += 1
                return removed

            def exists(self, key):
                return int(key in self.store)

            def ping(self):
                return True

            def close(self):
                return None

        fake_client = FakeRedisClient()
        with patch("redis.Redis.from_url", return_value=fake_client) as from_url:
            cache = cache_service.RedisCache(
                "redis://:secret@localhost:6379/0", prefix="chefmind"
            )
            self.assertTrue(cache.set("doc:status:abc", "pending", ttl=60, nx=True))
            self.assertFalse(cache.set("doc:status:abc", "other", ttl=60, nx=True))
            self.assertEqual(cache.get("doc:status:abc"), "pending")
            self.assertTrue(cache.exists("doc:status:abc"))
            self.assertEqual(cache.delete("doc:status:abc"), 1)
            self.assertIsNone(cache.get("doc:status:abc"))
            self.assertTrue(cache.ping())

        self.assertTrue(from_url.called)
        self.assertEqual(
            fake_client.set_calls[0], ("chefmind:doc:status:abc", "pending", 60, True)
        )

    def test_cache_status_reports_memory_backend(self) -> None:
        cache_service.reset_cache()
        with patch.dict(
            os.environ,
            {"CACHE_BACKEND": "memory", "REDIS_URL": "", "REDIS_REQUIRED": "false"},
        ):
            cache_service.reset_cache()
            status = cache_service.cache_status()
            cache_service.reset_cache()
        self.assertEqual(status["backend"], "memory")
        self.assertTrue(status["healthy"])
        self.assertFalse(status["degraded"])


class CacheIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)
        self._env_patch = patch.dict(
            os.environ,
            {"CACHE_BACKEND": "memory", "REDIS_URL": "", "REDIS_REQUIRED": "false"},
        )
        self._env_patch.start()
        cache_service.reset_cache()
        self.addCleanup(cache_service.reset_cache)
        self.addCleanup(self._env_patch.stop)

    def create_account(self) -> dict[str, object]:
        return register_user(
            f"{uuid.uuid4().hex}@example.test",
            "correct horse battery staple",
        )

    @staticmethod
    def headers(account: dict[str, object]) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {create_access_token(int(account['id']))}"
        }

    def test_logout_revokes_token_and_new_token_still_works(self) -> None:
        account = self.create_account()
        user_id = int(account["id"])
        headers = {"Authorization": f"Bearer {create_access_token(user_id)}"}

        self.assertEqual(
            self.client.get("/api/v1/auth/me", headers=headers).status_code, 200
        )
        logout = self.client.post("/api/v1/auth/logout", headers=headers)
        self.assertEqual(logout.status_code, 200)
        self.assertEqual(logout.json(), {"status": "logged_out"})

        revoked = self.client.get("/api/v1/auth/me", headers=headers)
        self.assertEqual(revoked.status_code, 401)
        self.assertIn("revoked", revoked.json()["detail"].lower())
        # 重复登出保持幂等
        self.assertEqual(
            self.client.post("/api/v1/auth/logout", headers=headers).status_code, 200
        )
        # 重新登录获得的新 Token 不受影响
        fresh_headers = {
            "Authorization": f"Bearer {create_access_token(user_id)}"
        }
        self.assertEqual(
            self.client.get("/api/v1/auth/me", headers=fresh_headers).status_code, 200
        )

    def test_logout_requires_bearer_token(self) -> None:
        response = self.client.post("/api/v1/auth/logout")
        self.assertEqual(response.status_code, 401)

    def test_upload_idempotency_key_replays_same_response(self) -> None:
        account = self.create_account()
        user_id = int(account["id"])
        knowledge_base_id = int(account["default_kb_id"])
        headers = self.headers(account)
        with tempfile.TemporaryDirectory() as directory:
            with patch("api.v1.knowledge.upload_directory", return_value=Path(directory)):
                first = self.client.post(
                    f"/api/v1/knowledge/bases/{knowledge_base_id}/documents",
                    headers={**headers, "Idempotency-Key": "upload-key-001"},
                    files={"file": ("guide.txt", b"hello", "text/plain")},
                )
                second = self.client.post(
                    f"/api/v1/knowledge/bases/{knowledge_base_id}/documents",
                    headers={**headers, "Idempotency-Key": "upload-key-001"},
                    files={"file": ("guide.txt", b"hello", "text/plain")},
                )
                self.assertEqual(first.status_code, 202)
                self.assertEqual(second.status_code, 202)
                self.assertEqual(first.json(), second.json())

                documents = self.client.get(
                    f"/api/v1/knowledge/bases/{knowledge_base_id}/documents",
                    headers=headers,
                ).json()["documents"]
                matching = [item for item in documents if item["source"] == "guide.txt"]
                self.assertEqual(len(matching), 1)

                # 任务状态已写入缓存
                document_id = first.json()["document_id"]
                cached = cache_service.cache_get_document_status(document_id)
                self.assertIsNotNone(cached)
                self.assertEqual(cached["status"], "pending")

                status = self.client.get(
                    f"/api/v1/knowledge/documents/{document_id}", headers=headers
                )
                self.assertEqual(status.json()["status"], "pending")

                # 模拟 Worker 完成：数据库更新 + 缓存失效后，轮询接口读到最新状态并回填缓存
                with get_engine().begin() as connection:
                    connection.execute(
                        update(rag_documents)
                        .where(rag_documents.c.id == document_id)
                        .values(status="completed", error=None)
                    )
                cache_service.invalidate_document_status(document_id)
                completed = self.client.get(
                    f"/api/v1/knowledge/documents/{document_id}", headers=headers
                )
                self.assertEqual(completed.status_code, 200)
                self.assertEqual(completed.json()["status"], "completed")
                self.assertEqual(
                    cache_service.cache_get_document_status(document_id)["status"],
                    "completed",
                )
                Path(directory, f"{document_id}.txt").unlink(missing_ok=True)

    def test_idempotency_lock_prevents_concurrent_duplicate(self) -> None:
        account = self.create_account()
        user_id = int(account["id"])
        knowledge_base_id = int(account["default_kb_id"])
        headers = {**self.headers(account), "Idempotency-Key": "busy-key-001"}
        self.assertTrue(
            cache_service.acquire_idempotency_lock(
                "upload-document", user_id, "busy-key-001"
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            with patch("api.v1.knowledge.upload_directory", return_value=Path(directory)):
                response = self.client.post(
                    f"/api/v1/knowledge/bases/{knowledge_base_id}/documents",
                    headers=headers,
                    files={"file": ("guide.txt", b"hello", "text/plain")},
                )
        cache_service.release_idempotency_lock("upload-document", user_id, "busy-key-001")
        self.assertEqual(response.status_code, 409)
        self.assertIn("Idempotency-Key", response.json()["detail"])

    def test_idempotency_key_validation(self) -> None:
        account = self.create_account()
        knowledge_base_id = int(account["default_kb_id"])
        response = self.client.post(
            f"/api/v1/knowledge/bases/{knowledge_base_id}/documents",
            headers={
                **self.headers(account),
                "Idempotency-Key": "x" * 129,
            },
            files={"file": ("guide.txt", b"hello", "text/plain")},
        )
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
