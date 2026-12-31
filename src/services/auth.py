import hashlib
import os
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pwdlib import PasswordHash
from sqlalchemy import insert, select

from services.cache import is_token_revoked, revoke_token_identifier
from services.database import (
    chat_threads,
    get_engine,
    knowledge_bases,
    knowledge_base_members,
    users,
)

_password_hash = PasswordHash.recommended()
_bearer_scheme = HTTPBearer(auto_error=False)
_token_lifetime = timedelta(hours=8)


def _jwt_secret() -> str:
    secret = os.getenv("JWT_SECRET_KEY", "").strip()
    if len(secret) < 32:
        raise RuntimeError("JWT_SECRET_KEY must contain at least 32 characters.")
    return secret


def hash_password(password: str) -> str:
    return _password_hash.hash(password)


def verify_password(password: str, stored_hash: str) -> bool:
    return _password_hash.verify(password, stored_hash)


def create_access_token(user_id: int) -> str:
    now = datetime.now(timezone.utc)
    return jwt.encode(
        {
            "sub": str(user_id),
            "iat": now,
            "exp": now + _token_lifetime,
            "jti": uuid4().hex,
        },
        _jwt_secret(),
        algorithm="HS256",
    )


def _decode_access_token(token: str) -> dict[str, Any]:
    try:
        payload = jwt.decode(
            token,
            _jwt_secret(),
            algorithms=["HS256"],
            options={"require": ["sub", "exp"]},
        )
        int(payload["sub"])
    except (jwt.InvalidTokenError, KeyError, TypeError, ValueError) as error:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from error
    return payload


def _token_identifier(payload: dict[str, Any], raw_token: str) -> str:
    """优先使用 jti 作为撤销标识；兼容历史无 jti 的 Token，回退为 Token 哈希。"""
    jti = payload.get("jti")
    if jti:
        return str(jti)
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def revoke_access_token(token: str) -> int:
    """撤销当前访问 Token（写入 Redis 黑名单），返回剩余有效期秒数。"""
    payload = _decode_access_token(token)
    identifier = _token_identifier(payload, token)
    expires_at = int(payload["exp"])
    remaining = max(0, expires_at - int(datetime.now(timezone.utc).timestamp()))
    if remaining > 0:
        revoke_token_identifier(identifier, remaining)
    return remaining


def is_access_token_revoked(token: str) -> bool:
    payload = _decode_access_token(token)
    return is_token_revoked(_token_identifier(payload, token))


def register_user(email: str, password: str) -> dict[str, Any]:
    _jwt_secret()
    normalized_email = email.strip().lower()
    now = datetime.now(timezone.utc)
    engine = get_engine()
    try:
        with engine.begin() as connection:
            if connection.execute(
                select(users.c.id).where(users.c.email == normalized_email)
            ).first():
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="An account with this email already exists.",
                )
            user_id = int(
                connection.execute(
                    insert(users).values(
                        email=normalized_email,
                        password_hash=hash_password(password),
                        created_at=now,
                    )
                ).inserted_primary_key[0]
            )
            kb_id = int(
                connection.execute(
                    insert(knowledge_bases).values(
                        name="我的知识库",
                        owner_id=user_id,
                        is_public=False,
                        created_at=now,
                    )
                ).inserted_primary_key[0]
            )
            connection.execute(
                insert(knowledge_base_members).values(
                    knowledge_base_id=kb_id,
                    user_id=user_id,
                    role="owner",
                )
            )
        return {"id": user_id, "email": normalized_email, "default_kb_id": kb_id}
    except HTTPException:
        raise
    except Exception as error:
        if "unique" in str(error).lower() or "duplicate" in str(error).lower():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists.",
            ) from error
        raise


def get_default_account_credentials() -> dict[str, str] | None:
    username = os.getenv("DEFAULT_ACCOUNT_USERNAME", "").strip()
    password = os.getenv("DEFAULT_ACCOUNT_PASSWORD", "")
    if not username and not password:
        return None
    if not username or not password:
        raise RuntimeError(
            "Set both DEFAULT_ACCOUNT_USERNAME and DEFAULT_ACCOUNT_PASSWORD."
        )
    return {"username": username, "password": password}


def ensure_default_account() -> None:
    credentials = get_default_account_credentials()
    if credentials is None:
        return
    username = credentials["username"]
    with get_engine().connect() as connection:
        existing = connection.execute(
            select(users.c.id).where(users.c.email == username)
        ).first()
    if existing is not None:
        return

    try:
        register_user(username, credentials["password"])
    except HTTPException as error:
        if error.status_code != status.HTTP_409_CONFLICT:
            raise


def authenticate_user(email: str, password: str) -> dict[str, Any]:
    normalized_email = email.strip().lower()
    with get_engine().connect() as connection:
        row = connection.execute(
            select(users.c.id, users.c.email, users.c.password_hash).where(
                users.c.email == normalized_email
            )
        ).mappings().first()
    if row is None or not verify_password(password, str(row["password_hash"])):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return {"id": int(row["id"]), "email": str(row["email"])}


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> dict[str, Any]:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    payload = _decode_access_token(credentials.credentials)
    # Token 撤销检查优先于数据库查询：已登出的 Token 立即失效
    if is_token_revoked(_token_identifier(payload, credentials.credentials)):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Access token has been revoked.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    user_id = int(payload["sub"])
    with get_engine().connect() as connection:
        row = connection.execute(
            select(users.c.id, users.c.email).where(users.c.id == user_id)
        ).mappings().first()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="The account for this token no longer exists.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return {"id": int(row["id"]), "email": str(row["email"])}


def authorize_knowledge_base(
    user_id: int, knowledge_base_id: int, *, write: bool = False
) -> dict[str, Any]:
    with get_engine().connect() as connection:
        row = connection.execute(
            select(
                knowledge_bases.c.id,
                knowledge_bases.c.name,
                knowledge_bases.c.is_public,
                knowledge_base_members.c.role,
            )
            .select_from(
                knowledge_bases.outerjoin(
                    knowledge_base_members,
                    (
                        knowledge_base_members.c.knowledge_base_id
                        == knowledge_bases.c.id
                    )
                    & (knowledge_base_members.c.user_id == user_id),
                )
            )
            .where(knowledge_bases.c.id == knowledge_base_id)
        ).mappings().first()
    if row is None or (row["role"] is None and not row["is_public"]):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge base not found.",
        )
    if write and row["role"] not in {"owner", "editor"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to modify this knowledge base.",
        )
    return dict(row)


def list_user_knowledge_bases(user_id: int) -> list[dict[str, Any]]:
    with get_engine().connect() as connection:
        rows = connection.execute(
            select(
                knowledge_bases.c.id,
                knowledge_bases.c.name,
                knowledge_bases.c.is_public,
                knowledge_base_members.c.role,
            )
            .select_from(
                knowledge_bases.outerjoin(
                    knowledge_base_members,
                    (
                        knowledge_base_members.c.knowledge_base_id
                        == knowledge_bases.c.id
                    )
                    & (knowledge_base_members.c.user_id == user_id),
                )
            )
            .where(
                knowledge_bases.c.is_public.is_(True)
                | (knowledge_base_members.c.user_id == user_id)
            )
            .order_by(knowledge_bases.c.id)
        ).mappings().all()
    return [dict(row) for row in rows]


def resolve_chat_thread(
    user_id: int, public_id: str, requested_knowledge_base_id: int | None
) -> dict[str, Any]:
    with get_engine().begin() as connection:
        existing = connection.execute(
            select(chat_threads).where(chat_threads.c.public_id == public_id)
        ).mappings().first()
        if existing is not None:
            if int(existing["user_id"]) != user_id:
                raise HTTPException(status_code=404, detail="Conversation not found.")
            if (
                requested_knowledge_base_id is not None
                and int(existing["knowledge_base_id"]) != requested_knowledge_base_id
            ):
                raise HTTPException(
                    status_code=409,
                    detail="A conversation cannot switch knowledge bases.",
                )
            result = dict(existing)
        else:
            available = list_user_knowledge_bases(user_id)
            if requested_knowledge_base_id is not None:
                base_id = requested_knowledge_base_id
            else:
                default_base = next(
                    (base for base in available if base.get("role") == "owner"),
                    available[0] if available else None,
                )
                if default_base is None:
                    raise HTTPException(
                        status_code=403,
                        detail="Create or join a knowledge base before chatting.",
                    )
                base_id = int(default_base["id"])
            authorize_knowledge_base(user_id, base_id)
            graph_thread_id = str(uuid4())
            connection.execute(
                insert(chat_threads).values(
                    public_id=public_id,
                    graph_thread_id=graph_thread_id,
                    user_id=user_id,
                    knowledge_base_id=base_id,
                    created_at=datetime.now(timezone.utc),
                )
            )
            result = {
                "public_id": public_id,
                "graph_thread_id": graph_thread_id,
                "user_id": user_id,
                "knowledge_base_id": base_id,
            }
    authorize_knowledge_base(user_id, int(result["knowledge_base_id"]))
    return result


def get_chat_thread(user_id: int, public_id: str) -> dict[str, Any] | None:
    with get_engine().connect() as connection:
        row = connection.execute(
            select(chat_threads).where(
                chat_threads.c.public_id == public_id,
                chat_threads.c.user_id == user_id,
            )
        ).mappings().first()
    if row is None:
        return None
    result = dict(row)
    authorize_knowledge_base(user_id, int(result["knowledge_base_id"]))
    return result
