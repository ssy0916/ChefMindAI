from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Header, HTTPException, status
from sqlalchemy import insert

from models.schemas import (
    KnowledgeBaseCreateRequest,
    LoginRequest,
    RegisterRequest,
)
from services.auth import (
    authenticate_user,
    create_access_token,
    get_current_user,
    get_default_account_credentials,
    list_user_knowledge_bases,
    register_user,
    revoke_access_token,
)
from services.database import get_engine, knowledge_bases, knowledge_base_members

router = APIRouter()


@router.get("/auth/default-account")
def default_account() -> dict[str, object]:
    credentials = get_default_account_credentials()
    if credentials is None:
        return {"enabled": False}
    return {"enabled": True, **credentials}


@router.post("/auth/register", status_code=status.HTTP_201_CREATED)
def register(request: RegisterRequest) -> dict[str, object]:
    user = register_user(request.email, request.password)
    return {
        "access_token": create_access_token(int(user["id"])),
        "token_type": "bearer",
        "user": {"id": user["id"], "email": user["email"]},
        "default_knowledge_base_id": user["default_kb_id"],
    }


@router.post("/auth/login")
def login(request: LoginRequest) -> dict[str, object]:
    user = authenticate_user(request.email, request.password)
    knowledge_bases_for_user = list_user_knowledge_bases(int(user["id"]))
    personal = next(
        (kb for kb in knowledge_bases_for_user if kb.get("role") == "owner"),
        None,
    )
    return {
        "access_token": create_access_token(int(user["id"])),
        "token_type": "bearer",
        "user": user,
        "default_knowledge_base_id": personal["id"] if personal else None,
    }


@router.get("/auth/me")
def me(user: dict[str, object] = Depends(get_current_user)) -> dict[str, object]:
    return user


@router.post("/auth/logout")
def logout(authorization: str | None = Header(default=None)) -> dict[str, str]:
    """登出：把当前 Token 的 jti 写入 Redis 黑名单，TTL 为 Token 剩余有效期。"""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = authorization.split(" ", 1)[1].strip()
    revoke_access_token(token)
    return {"status": "logged_out"}


@router.get("/knowledge/bases")
def list_knowledge_bases(
    user: dict[str, object] = Depends(get_current_user),
) -> dict[str, list[dict[str, object]]]:
    return {
        "knowledge_bases": list_user_knowledge_bases(int(user["id"]))
    }


@router.post("/knowledge/bases", status_code=status.HTTP_201_CREATED)
def create_knowledge_base(
    request: KnowledgeBaseCreateRequest,
    user: dict[str, object] = Depends(get_current_user),
) -> dict[str, object]:
    now = datetime.now(timezone.utc)
    with get_engine().begin() as connection:
        knowledge_base_id = int(
            connection.execute(
                insert(knowledge_bases).values(
                    name=request.name,
                    owner_id=int(user["id"]),
                    is_public=False,
                    created_at=now,
                )
            ).inserted_primary_key[0]
        )
        connection.execute(
            insert(knowledge_base_members).values(
                knowledge_base_id=knowledge_base_id,
                user_id=int(user["id"]),
                role="owner",
            )
        )
    return {"id": knowledge_base_id, "name": request.name, "role": "owner"}


@router.post("/knowledge/bases/{knowledge_base_id}/members")
def add_knowledge_base_member(
    knowledge_base_id: int,
    email: str,
    role: str = "viewer",
    user: dict[str, object] = Depends(get_current_user),
) -> dict[str, object]:
    if role not in {"editor", "viewer"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Role must be editor or viewer.",
        )
    from sqlalchemy import select

    from services.database import users

    with get_engine().begin() as connection:
        base = connection.execute(
            select(knowledge_bases.c.owner_id).where(
                knowledge_bases.c.id == knowledge_base_id
            )
        ).scalar_one_or_none()
        if base is None:
            raise HTTPException(status_code=404, detail="Knowledge base not found.")
        if int(base) != int(user["id"]):
            raise HTTPException(
                status_code=403,
                detail="Only the knowledge base owner can add members.",
            )
        member_id = connection.execute(
            select(users.c.id).where(users.c.email == email.strip().lower())
        ).scalar_one_or_none()
        if member_id is None:
            raise HTTPException(status_code=404, detail="User not found.")
        connection.execute(
            knowledge_base_members.delete().where(
                knowledge_base_members.c.knowledge_base_id == knowledge_base_id,
                knowledge_base_members.c.user_id == member_id,
            )
        )
        connection.execute(
            insert(knowledge_base_members).values(
                knowledge_base_id=knowledge_base_id,
                user_id=member_id,
                role=role,
            )
        )
    return {"knowledge_base_id": knowledge_base_id, "user_id": member_id, "role": role}
