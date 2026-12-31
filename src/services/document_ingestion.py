import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from docx import Document
from pypdf import PdfReader
from sqlalchemy import select, update

from services.cache import cache_set_document_status, invalidate_document_status
from services.database import get_engine, rag_documents
from services.knowledge_base import knowledge_store

logger = logging.getLogger("document_ingestion")
_project_root = Path(__file__).resolve().parents[2]


def upload_directory() -> Path:
    directory = Path(os.getenv("UPLOAD_DIR", str(_project_root / "resources" / "uploads")))
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def parse_document(path: Path) -> str:
    extension = path.suffix.lower()
    if extension == ".pdf":
        pages = [page.extract_text() or "" for page in PdfReader(path).pages]
        content = "\n\n".join(f"## 第 {index} 页\n{text}" for index, text in enumerate(pages, 1))
    elif extension == ".docx":
        document = Document(path)
        parts: list[str] = []
        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue
            style = paragraph.style.name.lower()
            if style.startswith("heading"):
                try:
                    level = min(6, max(1, int(style.removeprefix("heading").strip())))
                except ValueError:
                    level = 2
                parts.append(f"{'#' * level} {text}")
            else:
                parts.append(text)
        for table in document.tables:
            rows = [
                [cell.text.strip().replace("\n", " ") for cell in row.cells]
                for row in table.rows
            ]
            if rows:
                parts.extend(
                    [
                        "| " + " | ".join(rows[0]) + " |",
                        "| " + " | ".join("---" for _ in rows[0]) + " |",
                    ]
                )
                parts.extend("| " + " | ".join(row) + " |" for row in rows[1:])
        content = "\n\n".join(parts)
    elif extension in {".txt", ".md"}:
        content = path.read_text(encoding="utf-8")
    else:
        raise ValueError("Only PDF, DOCX, TXT, and Markdown files are supported.")

    if not content.strip():
        raise ValueError("No readable text was found in the uploaded document.")
    return content


def claim_next_document() -> dict[str, Any] | None:
    now = datetime.now(timezone.utc)
    with get_engine().begin() as connection:
        statement = (
            select(rag_documents)
            .where(rag_documents.c.status == "pending")
            .order_by(rag_documents.c.created_at)
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        row = connection.execute(statement).mappings().first()
        if row is None:
            return None
        claimed = connection.execute(
            update(rag_documents)
            .where(
                rag_documents.c.id == row["id"],
                rag_documents.c.status == "pending",
            )
            .values(status="processing", error=None, updated_at=now)
            .returning(rag_documents)
        ).mappings().first()
        if not claimed:
            return None
        payload = dict(claimed)
        # 任务状态缓存：领取后立即刷新为 processing，减少前端轮询读到的旧状态
        cache_set_document_status(str(payload["id"]), payload)
        return payload


def recover_stale_documents(stale_after_seconds: int = 600) -> int:
    cutoff = datetime.now(timezone.utc).timestamp() - stale_after_seconds
    with get_engine().begin() as connection:
        rows = connection.execute(
            select(rag_documents.c.id, rag_documents.c.updated_at).where(
                rag_documents.c.status == "processing"
            )
        ).all()
        stale_ids = [
            row.id
            for row in rows
            if row.updated_at is None or row.updated_at.timestamp() < cutoff
        ]
        if not stale_ids:
            return 0
        result = connection.execute(
            update(rag_documents)
            .where(rag_documents.c.id.in_(stale_ids))
            .values(
                status="pending",
                error="Import was interrupted and has been requeued.",
                updated_at=datetime.now(timezone.utc),
            )
        )
    # 状态已回退为 pending，清掉缓存让轮询接口从数据库重新加载
    for document_id in stale_ids:
        invalidate_document_status(str(document_id))
    return int(result.rowcount or 0)


def process_next_document() -> bool:
    document = claim_next_document()
    if document is None:
        return False
    upload_path = Path(str(document["upload_path"]))
    try:
        content = parse_document(upload_path)
        knowledge_store.ingest(
            source=str(document["source"]),
            content=content,
            knowledge_base_id=int(document["knowledge_base_id"]),
            document_id=str(document["id"]),
            filename=document["filename"],
            upload_path=None,
        )
        upload_path.unlink(missing_ok=True)
        invalidate_document_status(str(document["id"]))
        logger.info(
            "Indexed document %s in knowledge base %s",
            document["id"],
            document["knowledge_base_id"],
        )
    except Exception as error:
        with get_engine().begin() as connection:
            connection.execute(
                update(rag_documents)
                .where(rag_documents.c.id == document["id"])
                .values(
                    status="failed",
                    error=str(error)[:2000],
                    updated_at=datetime.now(timezone.utc),
                )
            )
        invalidate_document_status(str(document["id"]))
        logger.exception("Document import failed (document_id=%s)", document["id"])
    return True


def run_worker(poll_interval: float = 1.0) -> None:
    recovered = recover_stale_documents()
    if recovered:
        logger.warning("Requeued %s interrupted document imports", recovered)
    logger.info("Document ingestion worker started")
    while True:
        if not process_next_document():
            time.sleep(poll_interval)
