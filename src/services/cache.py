"""Redis 缓存服务：Token 撤销、文档任务状态与幂等键。

缓存后端选择（环境变量）：
    - REDIS_URL：配置后使用 Redis；未配置时使用进程内内存缓存。
    - CACHE_BACKEND：auto（默认，有 REDIS_URL 用 Redis，否则内存）/ memory（强制内存）。
    - REDIS_REQUIRED：true 时 Redis 不可用直接抛出 CacheUnavailableError，不静默降级；
      默认 false，Redis 故障时降级到内存缓存并在 30 秒后重试 Redis。
    - CACHE_KEY_PREFIX：键前缀，默认 chefmind。
    - DOCUMENT_STATUS_TTL_SECONDS：任务状态缓存过期时间，默认 3600。
    - IDEMPOTENCY_TTL_SECONDS：幂等响应缓存过期时间，默认 86400。
    - IDEMPOTENCY_LOCK_TTL_SECONDS：幂等请求处理中的互斥锁过期时间，默认 30。

重要：多实例部署（多个 app / worker 容器）必须配置 REDIS_URL，
否则 Token 撤销、任务状态和幂等键只在单个进程内生效。
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime
from typing import Any

logger = logging.getLogger("cache")

_DEFAULT_DOCUMENT_STATUS_TTL = 3600
_DEFAULT_IDEMPOTENCY_TTL = 86400
_DEFAULT_IDEMPOTENCY_LOCK_TTL = 30
_DEFAULT_RETRY_AFTER_SECONDS = 30.0


class CacheUnavailableError(RuntimeError):
    """REDIS_REQUIRED=true 且 Redis 不可用时抛出，用于在生产环境快速失败。"""


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        logger.warning("环境变量 %s=%r 不是合法整数，使用默认值 %s", name, raw, default)
        return default


def _env_truthy(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


class MemoryCache:
    """进程内缓存（线程安全，带 TTL 与 SET NX 语义），用于本地/测试或降级。"""

    def __init__(self) -> None:
        self._data: dict[str, tuple[str, float | None]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _expired(expires_at: float | None) -> bool:
        return expires_at is not None and expires_at <= time.monotonic()

    def get(self, key: str) -> str | None:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            value, expires_at = item
            if self._expired(expires_at):
                self._data.pop(key, None)
                return None
            return value

    def set(
        self,
        key: str,
        value: str,
        ttl: int | None = None,
        nx: bool = False,
    ) -> bool:
        expires_at = time.monotonic() + ttl if ttl else None
        with self._lock:
            current = self._data.get(key)
            if current is not None and self._expired(current[1]):
                self._data.pop(key, None)
                current = None
            if nx and current is not None:
                return False
            self._data[key] = (value, expires_at)
            return True

    def delete(self, *keys: str) -> int:
        removed = 0
        with self._lock:
            for key in keys:
                if self._data.pop(key, None) is not None:
                    removed += 1
        return removed

    def exists(self, key: str) -> bool:
        return self.get(key) is not None

    def ping(self) -> bool:
        return True

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def close(self) -> None:
        return None


class RedisCache:
    """Redis 后端封装：键统一加前缀，值以字符串存储（JSON 在业务层序列化）。"""

    def __init__(self, url: str, prefix: str = "chefmind") -> None:
        import redis

        self._prefix = prefix
        self._client = redis.Redis.from_url(
            url,
            decode_responses=True,
            socket_connect_timeout=1.0,
            socket_timeout=2.0,
            health_check_interval=30,
        )

    def _key(self, key: str) -> str:
        return f"{self._prefix}:{key}"

    def get(self, key: str) -> str | None:
        value = self._client.get(self._key(key))
        return str(value) if value is not None else None

    def set(
        self,
        key: str,
        value: str,
        ttl: int | None = None,
        nx: bool = False,
    ) -> bool:
        return bool(
            self._client.set(
                self._key(key),
                value,
                ex=max(1, int(ttl)) if ttl else None,
                nx=nx,
            )
        )

    def delete(self, *keys: str) -> int:
        if not keys:
            return 0
        return int(self._client.delete(*(self._key(key) for key in keys)))

    def exists(self, key: str) -> bool:
        return bool(self._client.exists(self._key(key)))

    def ping(self) -> bool:
        return bool(self._client.ping())

    def close(self) -> None:
        close = getattr(self._client, "close", None)
        if close is not None:
            close()


class ResilientCache:
    """优先访问主缓存（Redis），失败时按配置降级到内存缓存或抛出异常。"""

    def __init__(
        self,
        primary: Any | None,
        fallback: MemoryCache,
        *,
        required: bool = False,
        retry_after_seconds: float = _DEFAULT_RETRY_AFTER_SECONDS,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._required = required
        self._retry_after_seconds = retry_after_seconds
        self._degraded_until = 0.0
        self._lock = threading.Lock()

    @property
    def using_fallback(self) -> bool:
        return self._primary is None or time.monotonic() < self._degraded_until

    def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        if self._primary is not None and time.monotonic() >= self._degraded_until:
            try:
                return getattr(self._primary, method)(*args, **kwargs)
            except Exception as error:  # redis.RedisError / OSError / 连接超时
                if self._required:
                    raise CacheUnavailableError(f"Redis 不可用：{error}") from error
                with self._lock:
                    should_log = time.monotonic() >= self._degraded_until
                    self._degraded_until = time.monotonic() + self._retry_after_seconds
                if should_log:
                    logger.warning(
                        "Redis 访问失败（%s），%.0fs 内降级到进程内缓存：%s",
                        method,
                        self._retry_after_seconds,
                        error,
                    )
                return getattr(self._fallback, method)(*args, **kwargs)
        if self._primary is not None and self._required:
            raise CacheUnavailableError("Redis 不可用（REDIS_REQUIRED=true）")
        return getattr(self._fallback, method)(*args, **kwargs)

    def get(self, key: str) -> str | None:
        return self._call("get", key)

    def set(
        self,
        key: str,
        value: str,
        ttl: int | None = None,
        nx: bool = False,
    ) -> bool:
        return bool(self._call("set", key, value, ttl, nx))

    def delete(self, *keys: str) -> int:
        return int(self._call("delete", *keys))

    def exists(self, key: str) -> bool:
        return bool(self._call("exists", key))

    def ping(self) -> bool:
        try:
            return bool(self._call("ping"))
        except CacheUnavailableError:
            return False

    def close(self) -> None:
        for backend in (self._primary, self._fallback):
            close = getattr(backend, "close", None)
            if close is not None:
                close()


_cache_instance: Any | None = None
_cache_instance_lock = threading.Lock()


def build_cache(
    *,
    backend: str | None = None,
    redis_url: str | None = None,
    prefix: str | None = None,
    required: bool | None = None,
) -> Any:
    """按参数/环境变量构建缓存实例（测试可显式传入 backend 与 redis_url）。"""
    backend = (backend or os.getenv("CACHE_BACKEND", "auto")).strip().lower()
    redis_url = (redis_url if redis_url is not None else os.getenv("REDIS_URL", "")).strip()
    prefix = (prefix or os.getenv("CACHE_KEY_PREFIX", "chefmind")).strip() or "chefmind"
    required = _env_truthy("REDIS_REQUIRED") if required is None else required

    if backend == "memory" or not redis_url:
        if required:
            raise CacheUnavailableError("REDIS_REQUIRED=true 但未配置 REDIS_URL")
        if backend == "redis":
            raise CacheUnavailableError("CACHE_BACKEND=redis 但未配置 REDIS_URL")
        return ResilientCache(None, MemoryCache(), required=False)

    try:
        primary: Any = RedisCache(redis_url, prefix=prefix)
    except Exception as error:  # redis 包缺失或 URL 非法
        if required:
            raise CacheUnavailableError(f"无法初始化 Redis：{error}") from error
        logger.warning("无法初始化 Redis，使用进程内缓存：%s", error)
        return ResilientCache(None, MemoryCache(), required=False)

    fallback = MemoryCache()
    return ResilientCache(primary, fallback, required=required)


def get_cache() -> Any:
    global _cache_instance
    if _cache_instance is None:
        with _cache_instance_lock:
            if _cache_instance is None:
                _cache_instance = build_cache()
    return _cache_instance


def reset_cache() -> None:
    """关闭并清空全局缓存实例（测试或配置热更新时使用）。"""
    global _cache_instance
    with _cache_instance_lock:
        instance = _cache_instance
        _cache_instance = None
    if instance is not None:
        close = getattr(instance, "close", None)
        if close is not None:
            close()


def cache_status() -> dict[str, Any]:
    """返回缓存后端与可用性摘要，供健康检查与排查使用。"""
    cache = get_cache()
    fallback_used = bool(getattr(cache, "using_fallback", False))
    backend = "memory" if fallback_used else "redis"
    healthy = True
    if not fallback_used:
        try:
            healthy = bool(cache.ping())
        except Exception:
            healthy = False
    return {
        "backend": backend,
        "degraded": backend == "memory" and bool(os.getenv("REDIS_URL", "").strip()),
        "healthy": healthy,
    }


# ---------------------------------------------------------------------------
# Token 撤销
# ---------------------------------------------------------------------------


def token_revocation_key(identifier: str) -> str:
    return f"auth:revoked:{identifier}"


def revoke_token_identifier(identifier: str, ttl_seconds: int) -> None:
    """把 Token 标识（jti）写入黑名单，TTL 与 Token 剩余有效期一致。"""
    ttl = max(1, int(ttl_seconds))
    get_cache().set(token_revocation_key(identifier), "1", ttl=ttl)
    logger.info("Token 已撤销，jti=%s，剩余有效期 %ss", identifier[:12], ttl)


def is_token_revoked(identifier: str) -> bool:
    return bool(get_cache().exists(token_revocation_key(identifier)))


# ---------------------------------------------------------------------------
# 文档导入任务状态缓存
# ---------------------------------------------------------------------------

DOCUMENT_STATUS_FIELDS = (
    "id",
    "knowledge_base_id",
    "source",
    "status",
    "error",
    "created_at",
    "updated_at",
)


def _json_default(value: Any) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def document_status_key(document_id: str) -> str:
    return f"doc:status:{document_id}"


def cache_set_document_status(
    document_id: str,
    payload: dict[str, Any],
    ttl: int | None = None,
) -> None:
    ttl = ttl or _env_int("DOCUMENT_STATUS_TTL_SECONDS", _DEFAULT_DOCUMENT_STATUS_TTL)
    snapshot = {
        field: payload.get(field)
        for field in DOCUMENT_STATUS_FIELDS
        if field in payload
    }
    get_cache().set(
        document_status_key(document_id),
        json.dumps(snapshot, ensure_ascii=False, default=_json_default),
        ttl=ttl,
    )


def cache_get_document_status(document_id: str) -> dict[str, Any] | None:
    raw = get_cache().get(document_status_key(document_id))
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        logger.warning("任务状态缓存内容损坏，已删除：document_id=%s", document_id)
        get_cache().delete(document_status_key(document_id))
        return None
    return payload if isinstance(payload, dict) else None


def invalidate_document_status(document_id: str) -> None:
    get_cache().delete(document_status_key(document_id))


# ---------------------------------------------------------------------------
# 幂等键
# ---------------------------------------------------------------------------


def _idempotency_base(scope: str, owner_id: int | str, key: str) -> str:
    return f"idem:{scope}:{owner_id}:{key}"


def get_idempotent_response(
    scope: str, owner_id: int | str, key: str
) -> dict[str, Any] | None:
    raw = get_cache().get(f"{_idempotency_base(scope, owner_id, key)}:response")
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def save_idempotent_response(
    scope: str,
    owner_id: int | str,
    key: str,
    response: dict[str, Any],
    ttl: int | None = None,
) -> None:
    ttl = ttl or _env_int("IDEMPOTENCY_TTL_SECONDS", _DEFAULT_IDEMPOTENCY_TTL)
    get_cache().set(
        f"{_idempotency_base(scope, owner_id, key)}:response",
        json.dumps(response, ensure_ascii=False, default=_json_default),
        ttl=ttl,
    )


def acquire_idempotency_lock(
    scope: str,
    owner_id: int | str,
    key: str,
    ttl: int | None = None,
) -> bool:
    """SET NX 抢占幂等键的处理锁，防止同一幂等键的并发请求重复创建资源。"""
    ttl = ttl or _env_int("IDEMPOTENCY_LOCK_TTL_SECONDS", _DEFAULT_IDEMPOTENCY_LOCK_TTL)
    return bool(
        get_cache().set(
            f"{_idempotency_base(scope, owner_id, key)}:lock",
            "1",
            ttl=ttl,
            nx=True,
        )
    )


def release_idempotency_lock(scope: str, owner_id: int | str, key: str) -> None:
    get_cache().delete(f"{_idempotency_base(scope, owner_id, key)}:lock")
