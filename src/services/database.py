import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    text,
)
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.types import TypeDecorator

project_root = Path(__file__).resolve().parents[2]
default_database_path = project_root / "resources" / "chef_mind.db"
embedding_dimensions = int(os.getenv("EMBEDDING_DIMENSIONS", "1024"))


class EmbeddingVector(TypeDecorator[list[float]]):
    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect: Any) -> Any:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(Vector(embedding_dimensions))
        return dialect.type_descriptor(JSON())


metadata = MetaData()

users = Table(
    "users",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("email", String(320), nullable=False, unique=True),
    Column("password_hash", String(512), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

knowledge_bases = Table(
    "knowledge_bases",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("name", String(200), nullable=False),
    Column("owner_id", ForeignKey("users.id", ondelete="CASCADE"), nullable=True),
    Column("is_public", Boolean, nullable=False, default=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

knowledge_base_members = Table(
    "knowledge_base_members",
    metadata,
    Column(
        "knowledge_base_id",
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column("user_id", ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
    Column("role", String(20), nullable=False),
)

rag_documents = Table(
    "rag_documents",
    metadata,
    Column("id", String(36), primary_key=True),
    Column(
        "knowledge_base_id",
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("source", String(500), nullable=False),
    Column("filename", String(255), nullable=True),
    Column("upload_path", Text, nullable=True),
    Column("content_hash", String(64), nullable=True),
    Column("status", String(20), nullable=False, default="completed"),
    Column("error", Text, nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    UniqueConstraint("knowledge_base_id", "source", name="uq_rag_document_source"),
)

rag_chunks = Table(
    "rag_chunks",
    metadata,
    Column("id", Integer, primary_key=True),
    Column(
        "document_id",
        ForeignKey("rag_documents.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column(
        "knowledge_base_id",
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("chunk_index", Integer, nullable=False),
    Column("content", Text, nullable=False),
    Column("embedding", EmbeddingVector(), nullable=False),
    Column("token_count", Integer, nullable=False),
    UniqueConstraint("document_id", "chunk_index", name="uq_rag_chunk_index"),
)
Index("ix_rag_chunks_knowledge_base", rag_chunks.c.knowledge_base_id)

rag_chunk_terms = Table(
    "rag_chunk_terms",
    metadata,
    Column(
        "chunk_id",
        ForeignKey("rag_chunks.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column("term", String(100), primary_key=True),
    Column("frequency", Integer, nullable=False),
)
Index("ix_rag_chunk_terms_term", rag_chunk_terms.c.term)

chat_threads = Table(
    "chat_threads",
    metadata,
    Column("public_id", String(200), primary_key=True),
    Column("graph_thread_id", String(36), nullable=False, unique=True),
    Column("user_id", ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column(
        "knowledge_base_id",
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("created_at", DateTime(timezone=True), nullable=False),
)


def get_database_url() -> str:
    configured = os.getenv("DATABASE_URL")
    if configured:
        return configured
    return f"sqlite:///{default_database_path.as_posix()}"


@lru_cache(maxsize=8)
def get_engine(database_url: str | None = None) -> Engine:
    url = database_url or get_database_url()
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+psycopg://", 1)
    elif url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)

    if url.startswith("sqlite"):
        sqlite_path = make_url(url).database
        if (
            sqlite_path
            and sqlite_path != ":memory:"
            and not sqlite_path.startswith("file:")
        ):
            Path(sqlite_path).expanduser().resolve().parent.mkdir(
                parents=True, exist_ok=True
            )

    engine = create_engine(
        url,
        pool_pre_ping=True,
        connect_args={"check_same_thread": False} if url.startswith("sqlite") else {},
    )
    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def enable_sqlite_foreign_keys(dbapi_connection: Any, _: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
    return engine


def initialize_database(engine: Engine | None = None) -> None:
    selected_engine = engine or get_engine()
    if selected_engine.dialect.name == "postgresql":
        with selected_engine.begin() as connection:
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    metadata.create_all(selected_engine)
    if selected_engine.dialect.name == "postgresql":
        with selected_engine.begin() as connection:
            connection.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_rag_chunks_embedding_hnsw "
                    "ON rag_chunks USING hnsw (embedding vector_cosine_ops)"
                )
            )


def ensure_public_recipe_knowledge_base(engine: Engine | None = None) -> int:
    from datetime import datetime, timezone

    from sqlalchemy import insert, select

    selected_engine = engine or get_engine()
    with selected_engine.begin() as connection:
        if selected_engine.dialect.name == "postgresql":
            connection.execute(text("SELECT pg_advisory_xact_lock(712345678901)"))
        existing = connection.execute(
            select(knowledge_bases.c.id).where(
                knowledge_bases.c.is_public.is_(True),
                knowledge_bases.c.name == "ChefMind 示例知识库",
            )
        ).scalar_one_or_none()
        if existing is not None:
            return int(existing)
        return int(
            connection.execute(
                insert(knowledge_bases).values(
                    name="ChefMind 示例知识库",
                    owner_id=None,
                    is_public=True,
                    created_at=datetime.now(timezone.utc),
                )
            ).inserted_primary_key[0]
        )
