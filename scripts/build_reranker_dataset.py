"""构建 Reranker 微调的 Query-Document 正负样本。

样本来源：
- 正样本（label=1）：问题对应 relevant_sources 文档的切片。
- 难负样本（hard negative，label=0）：混合检索召回但来源不相关的切片，
  这些样本与查询表面相似，是 Reranker 最需要学会区分的。
- 随机负样本（label=0）：其他来源的随机切片，补充样本多样性。

输出 JSONL，每行：{"query", "document", "label", "source", "type"}

注意：50 道检索问题未必足以支撑可靠的模型微调。本脚本生成的数据集
用于探索性实验；如需正式结论，应扩充独立标注样本。

运行：
    uv run python scripts/build_reranker_dataset.py
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from dotenv import load_dotenv

load_dotenv(project_root / ".env")

from sqlalchemy import select

from services.database import rag_chunks, rag_documents
from services.knowledge_base import knowledge_store


def load_chunks_by_source() -> dict[str, list[str]]:
    source_join = rag_chunks.join(
        rag_documents, rag_documents.c.id == rag_chunks.c.document_id
    )
    statement = (
        select(rag_documents.c.source, rag_chunks.c.content)
        .select_from(source_join)
        .where(
            rag_chunks.c.knowledge_base_id
            == knowledge_store.default_knowledge_base_id,
            rag_documents.c.status == "completed",
        )
    )
    chunks: dict[str, list[str]] = defaultdict(list)
    with knowledge_store.engine.connect() as connection:
        for row in connection.execute(statement).mappings():
            chunks[str(row["source"])].append(str(row["content"]))
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        type=Path,
        default=project_root / "evaluation" / "retrieval_cases.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "evaluation" / "reranker_pairs.jsonl",
    )
    parser.add_argument(
        "--max-positives", type=int, default=2, help="每个问题最多取的正样本切片数"
    )
    parser.add_argument(
        "--hard-negatives", type=int, default=2, help="每个问题的难负样本数"
    )
    parser.add_argument(
        "--random-negatives", type=int, default=1, help="每个问题的随机负样本数"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    cases = [
        json.loads(line)
        for line in args.cases.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    chunks_by_source = load_chunks_by_source()
    all_sources = sorted(chunks_by_source)
    if len(all_sources) < 2:
        parser.error("知识库文档不足，无法构建负样本")

    pairs: list[dict[str, object]] = []
    for case in cases:
        query = case["question"]
        relevant = set(case["relevant_sources"])
        irrelevant_sources = [s for s in all_sources if s not in relevant]

        # 正样本
        for source in sorted(relevant):
            for content in chunks_by_source.get(source, [])[: args.max_positives]:
                pairs.append(
                    {
                        "query": query,
                        "document": content,
                        "label": 1,
                        "source": source,
                        "type": "positive",
                    }
                )

        # 难负样本：混合检索召回但来源不相关
        recalled = knowledge_store.search(query, limit=10, strategy="hybrid")
        hard = [
            item
            for item in recalled
            if str(item["source"]) not in relevant
        ][: args.hard_negatives]
        for item in hard:
            pairs.append(
                {
                    "query": query,
                    "document": str(item["content"]),
                    "label": 0,
                    "source": str(item["source"]),
                    "type": "hard_negative",
                }
            )

        # 随机负样本
        if irrelevant_sources and args.random_negatives > 0:
            for source in rng.sample(
                irrelevant_sources, min(args.random_negatives, len(irrelevant_sources))
            ):
                pairs.append(
                    {
                        "query": query,
                        "document": rng.choice(chunks_by_source[source]),
                        "label": 0,
                        "source": source,
                        "type": "random_negative",
                    }
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for pair in pairs:
            file.write(json.dumps(pair, ensure_ascii=False) + "\n")

    positives = sum(1 for pair in pairs if pair["label"] == 1)
    negatives = len(pairs) - positives
    print(f"共生成 {len(pairs)} 条样本：正样本 {positives}，负样本 {negatives}")
    print(
        f"其中难负样本 {sum(1 for p in pairs if p['type'] == 'hard_negative')}，"
        f"随机负样本 {sum(1 for p in pairs if p['type'] == 'random_negative')}"
    )
    print(f"输出：{args.output}")
    if len(pairs) < 300:
        print(
            "警告：样本量较小，微调结果仅适合作为探索性实验结论；"
            "正式结论请扩充独立标注样本。"
        )


if __name__ == "__main__":
    main()
