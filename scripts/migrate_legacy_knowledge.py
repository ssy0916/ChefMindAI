import argparse
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from dotenv import load_dotenv

load_dotenv(project_root / ".env")

from services.knowledge_base import knowledge_store


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Re-index documents from the legacy SQLite knowledge store."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=project_root / "resources" / "recipe_knowledge.db",
    )
    parser.add_argument("--knowledge-base-id", type=int)
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error(f"Legacy database does not exist: {args.source}")

    documents: dict[str, list[str]] = defaultdict(list)
    with sqlite3.connect(f"{args.source.resolve().as_uri()}?mode=ro", uri=True) as db:
        rows = db.execute(
            """
            SELECT source, content
            FROM knowledge_chunks
            ORDER BY source, chunk_index
            """
        ).fetchall()
    for source, content in rows:
        documents[str(source)].append(str(content))
    if not documents:
        print("No legacy knowledge chunks found.")
        return

    for source, chunks in documents.items():
        count = knowledge_store.ingest(
            source,
            "\n\n".join(chunks),
            knowledge_base_id=args.knowledge_base_id,
        )
        print(f"Re-indexed {source}: {count} chunks")
    print(f"Completed {len(documents)} documents; the legacy database was not modified.")


if __name__ == "__main__":
    main()
