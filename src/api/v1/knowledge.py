import os
import secrets
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import (
    APIRouter,
    Depends,
    File,
    Header,
    HTTPException,
    UploadFile,
    status,
)
from sqlalchemy import insert, select
from sqlalchemy.exc import IntegrityError

from models.schemas import KnowledgeDocumentRequest
from services.auth import authorize_knowledge_base, get_current_user
from services.cache import (
    acquire_idempotency_lock,
    cache_get_document_status,
    cache_set_document_status,
    get_idempotent_response,
    release_idempotency_lock,
    save_idempotent_response,
)
from services.database import get_engine, rag_documents
from services.document_ingestion import upload_directory
from services.knowledge_base import knowledge_store

router = APIRouter()
_maximum_upload_bytes = 15 * 1024 * 1024
_supported_extensions = {".pdf", ".docx", ".txt", ".md"}


def require_ingest_api_key(
    api_key: str | None = Header(default=None, alias="X-Knowledge-API-Key"),
) -> None:
    # 未配置导入密钥时默认关闭接口，避免无意中开放知识写入。
    expected = os.getenv("KNOWLEDGE_INGEST_API_KEY", "").strip()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Knowledge document ingestion is disabled until an API key is configured.",
        )
    # 使用恒定时间比较，避免比较耗时泄露密钥前缀信息。
    if api_key is None or not secrets.compare_digest(
        api_key.encode("utf-8"), expected.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing knowledge API key.")


@router.post("/knowledge/documents")
def ingest_knowledge_document(
    request: KnowledgeDocumentRequest,
    _: None = Depends(require_ingest_api_key),
) -> dict[str, int | str]:
    # 切分、向量化和 SQLite 写入由 KnowledgeStore 统一处理。
    chunk_count = knowledge_store.ingest(request.source, request.content)
    return {"source": request.source, "chunks_indexed": chunk_count}


@router.post(
    "/knowledge/bases/{knowledge_base_id}/documents",
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_knowledge_document(
    knowledge_base_id: int,
    file: UploadFile = File(...),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user: dict[str, object] = Depends(get_current_user),
) -> dict[str, str]:
    user_id = int(user["id"])
    authorize_knowledge_base(user_id, knowledge_base_id, write=True)
    normalized_key = (idempotency_key or "").strip() or None
    if normalized_key is not None and len(normalized_key) > 128:
        raise HTTPException(
            status_code=422, detail="Idempotency-Key must not exceed 128 characters."
        )

    # 幂等键：同一用户 + 同一知识库 + 同一 Idempotency-Key 的重复上传直接返回首次结果
    idempotency_scope = "upload-document"
    if normalized_key is not None:
        cached_response = get_idempotent_response(
            idempotency_scope, user_id, normalized_key
        )
        if cached_response is not None:
            return cached_response  # type: ignore[return-value]
        if not acquire_idempotency_lock(idempotency_scope, user_id, normalized_key):
            # 并发请求可能恰好在首次请求完成时到达，再查一次响应缓存
            cached_response = get_idempotent_response(
                idempotency_scope, user_id, normalized_key
            )
            if cached_response is not None:
                return cached_response  # type: ignore[return-value]
            raise HTTPException(
                status_code=409,
                detail="A request with this Idempotency-Key is already being processed.",
            )

    try:
        if not file.filename:
            raise HTTPException(status_code=422, detail="A filename is required.")
        filename = Path(file.filename.replace("\\", "/")).name
        if len(filename) > 255:
            raise HTTPException(
                status_code=422, detail="Filename must not exceed 255 characters."
            )
        extension = Path(filename).suffix.lower()
        if extension not in _supported_extensions:
            raise HTTPException(
                status_code=415,
                detail="Supported formats are PDF, DOCX, TXT, and Markdown.",
            )
        payload = await file.read(_maximum_upload_bytes + 1)
        await file.close()
        if len(payload) > _maximum_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail="Document size must not exceed 15 MiB.",
            )

        with get_engine().connect() as connection:
            duplicate = connection.execute(
                select(rag_documents.c.id).where(
                    rag_documents.c.knowledge_base_id == knowledge_base_id,
                    rag_documents.c.source == filename,
                )
            ).first()
        if duplicate:
            raise HTTPException(
                status_code=409,
                detail="A document with this filename already exists in the knowledge base.",
            )

        document_id = str(uuid4())
        target_path = upload_directory() / f"{document_id}{extension}"
        target_path.write_bytes(payload)
        now = datetime.now(timezone.utc)
        try:
            with get_engine().begin() as connection:
                connection.execute(
                    insert(rag_documents).values(
                        id=document_id,
                        knowledge_base_id=knowledge_base_id,
                        source=filename,
                        filename=filename,
                        upload_path=str(target_path),
                        content_hash=None,
                        status="pending",
                        error=None,
                        created_at=now,
                        updated_at=now,
                    )
                )
        except IntegrityError as error:
            target_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=409,
                detail="A document with this filename already exists in the knowledge base.",
            ) from error
        except Exception:
            target_path.unlink(missing_ok=True)
            raise

        response = {"document_id": document_id, "status": "pending", "source": filename}
        # 任务状态缓存：上传成功后立即写入 pending，轮询接口优先读缓存
        cache_set_document_status(
            document_id,
            {
                "id": document_id,
                "knowledge_base_id": knowledge_base_id,
                "source": filename,
                "status": "pending",
                "error": None,
                "created_at": now,
                "updated_at": now,
            },
        )
        if normalized_key is not None:
            save_idempotent_response(
                idempotency_scope, user_id, normalized_key, response
            )
        return response
    finally:
        if normalized_key is not None:
            release_idempotency_lock(idempotency_scope, user_id, normalized_key)


@router.post("/knowledge/bases/{knowledge_base_id}/documents/text")
def ingest_text_document(
    knowledge_base_id: int,
    request: KnowledgeDocumentRequest,
    user: dict[str, object] = Depends(get_current_user),
) -> dict[str, int | str]:
    authorize_knowledge_base(int(user["id"]), knowledge_base_id, write=True)
    chunk_count = knowledge_store.ingest(
        request.source,
        request.content,
        knowledge_base_id=knowledge_base_id,
    )
    return {"source": request.source, "chunks_indexed": chunk_count}


@router.get("/knowledge/bases/{knowledge_base_id}/documents")
def list_knowledge_documents(
    knowledge_base_id: int,
    user: dict[str, object] = Depends(get_current_user),
) -> dict[str, list[dict[str, object]]]:
    authorize_knowledge_base(int(user["id"]), knowledge_base_id)
    with get_engine().connect() as connection:
        rows = connection.execute(
            select(
                rag_documents.c.id,
                rag_documents.c.source,
                rag_documents.c.status,
                rag_documents.c.error,
                rag_documents.c.created_at,
                rag_documents.c.updated_at,
            )
            .where(rag_documents.c.knowledge_base_id == knowledge_base_id)
            .order_by(rag_documents.c.created_at.desc())
        ).mappings().all()
    return {"documents": [dict(row) for row in rows]}


@router.get("/knowledge/documents/{document_id}")
def get_knowledge_document_status(
    document_id: str,
    user: dict[str, object] = Depends(get_current_user),
) -> dict[str, object]:
    # 先读任务状态缓存（短 TTL）；命中后仍必须做知识库权限校验
    cached = cache_get_document_status(document_id)
    if cached is not None and cached.get("knowledge_base_id") is not None:
        authorize_knowledge_base(int(user["id"]), int(cached["knowledge_base_id"]))
        return cached

    with get_engine().connect() as connection:
        document = connection.execute(
            select(
                rag_documents.c.id,
                rag_documents.c.knowledge_base_id,
                rag_documents.c.source,
                rag_documents.c.status,
                rag_documents.c.error,
                rag_documents.c.created_at,
                rag_documents.c.updated_at,
            ).where(rag_documents.c.id == document_id)
        ).mappings().first()
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    authorize_knowledge_base(int(user["id"]), int(document["knowledge_base_id"]))
    payload = dict(document)
    cache_set_document_status(document_id, payload)
    return payload
