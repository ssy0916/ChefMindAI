"""把 examples/industrial 下的工业品文档导入独立的示例知识库（可选演示）。

与菜谱示例库隔离，用于展示同一套 RAG / 权限 / 检索能力在“工业品/文档理解”场景的复用。
不会在应用启动时自动执行，避免对 Embedding API 产生额外调用费用。

运行：
    uv run python scripts/seed_industrial_knowledge.py
    uv run python scripts/seed_industrial_knowledge.py --list   # 仅列出待导入文件

导入后可在前端“知识库”下拉框中看到“工业品文档理解示例”，或通过 API 指定该知识库 ID 检索。
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from dotenv import load_dotenv

load_dotenv(project_root / ".env")

from sqlalchemy import insert, select

from services.database import get_engine, knowledge_bases
from services.knowledge_base import knowledge_store

INDUSTRIAL_DIR = project_root / "examples" / "industrial"
KNOWLEDGE_BASE_NAME = "工业品文档理解示例"


def ensure_industrial_knowledge_base() -> int:
    """创建（或复用）公开的工业品示例知识库，返回知识库 ID。"""
    engine = get_engine()
    with engine.begin() as connection:
        existing = connection.execute(
            select(knowledge_bases.c.id).where(
                knowledge_bases.c.is_public.is_(True),
                knowledge_bases.c.name == KNOWLEDGE_BASE_NAME,
            )
        ).scalar_one_or_none()
        if existing is not None:
            return int(existing)
        return int(
            connection.execute(
                insert(knowledge_bases).values(
                    name=KNOWLEDGE_BASE_NAME,
                    owner_id=None,
                    is_public=True,
                    created_at=datetime.now(timezone.utc),
                )
            ).inserted_primary_key[0]
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="仅列出待导入的工业品文档")
    args = parser.parse_args()

    files = sorted(INDUSTRIAL_DIR.glob("*.md"))
    if not files:
        parser.error(f"未找到工业品示例文档：{INDUSTRIAL_DIR}")

    if args.list:
        for path in files:
            print(f"- {path.name}（{len(path.read_text(encoding='utf-8'))} 字符）")
        return

    knowledge_base_id = ensure_industrial_knowledge_base()
    total_chunks = 0
    for path in files:
        if knowledge_store.has_source(path.name, knowledge_base_id):
            print(f"跳过已导入：{path.name}")
            continue
        chunks = knowledge_store.ingest(
            source=path.name,
            content=path.read_text(encoding="utf-8"),
            knowledge_base_id=knowledge_base_id,
        )
        total_chunks += chunks
        print(f"已导入 {path.name}：{chunks} 个切片")
    print(
        f"完成。知识库「{KNOWLEDGE_BASE_NAME}」ID={knowledge_base_id}，"
        f"本次新增 {total_chunks} 个切片。"
    )


if __name__ == "__main__":
    main()
