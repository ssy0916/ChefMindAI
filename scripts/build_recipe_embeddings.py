"""构建菜谱语义向量（Embedding），供语义推荐与混合推荐使用。

调用 Embedding 模型（默认 DashScope text-embedding-v4）对 28 道菜谱的结构化文本
（菜名、菜系、食材、口味、简介）编码，结果保存到
`evaluation/recommendation/recipe_embeddings.json`，随仓库提交。
线上推荐与离线对比实验共用该文件，推理时无需再次调用 Embedding API。

运行：
    uv run python scripts/build_recipe_embeddings.py
    uv run python scripts/build_recipe_embeddings.py --model text-embedding-v4 --output evaluation/recommendation/recipe_embeddings.json

未配置 DASHSCOPE_API_KEY 时会给出明确报错，不会生成伪造向量。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from dotenv import load_dotenv

load_dotenv(project_root / ".env")

from services.recipe_recommendation import DEFAULT_CATALOG_PATH, DEFAULT_EMBEDDINGS_PATH


def recipe_embedding_text(recipe: dict) -> str:
    """把菜谱元数据拼成自然语言文本，保留语义可理解的字段。"""
    return (
        f"菜名：{recipe['name']}；菜系：{recipe['cuisine']}；"
        f"食材：{'、'.join(recipe['ingredients'])}；"
        f"口味：{'、'.join(recipe['flavors'])}；简介：{recipe.get('description', '')}"
    )


def build_embeddings(model: str | None = None, catalog_path: Path | None = None) -> dict:
    from langchain_openai import OpenAIEmbeddings

    api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set DASHSCOPE_API_KEY before building recipe embeddings; "
            "the committed recipe_embeddings.json can be reused when no key is available."
        )
    model_name = model or os.getenv("EMBEDDING_MODEL", "text-embedding-v4")
    client = OpenAIEmbeddings(
        model=model_name,
        api_key=api_key,
        base_url=os.getenv("DASHSCOPE_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or "https://dashscope.aliyuncs.com/compatible-mode/v1",
        check_embedding_ctx_length=False,
    )
    catalog = json.loads(
        Path(catalog_path or DEFAULT_CATALOG_PATH).read_text(encoding="utf-8")
    )
    recipes = catalog["recipes"]
    texts = [recipe_embedding_text(recipe) for recipe in recipes]
    # DashScope text-embedding-v4 单次请求最多 10 条，按批调用以兼容接口限制。
    vectors: list[list[float]] = []
    for start in range(0, len(texts), 10):
        vectors.extend(client.embed_documents(texts[start : start + 10]))
    if len(vectors) != len(recipes):
        raise RuntimeError("Embedding provider returned an unexpected number of vectors")
    dimensions = len(vectors[0])
    if any(len(vector) != dimensions for vector in vectors):
        raise RuntimeError("Embedding dimensions are inconsistent")
    return {
        "model": model_name,
        "dimensions": dimensions,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "text_template": "菜名：{name}；菜系：{cuisine}；食材：{ingredients}；口味：{flavors}；简介：{description}",
        "note": (
            "由 scripts/build_recipe_embeddings.py 调用 Embedding 模型生成；"
            "实验与线上推荐共用，避免离线编码保证结果可复现。"
        ),
        "embeddings": {
            recipe["id"]: [round(float(value), 6) for value in vector]
            for recipe, vector in zip(recipes, vectors, strict=True)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog", type=Path, default=DEFAULT_CATALOG_PATH, help="菜谱目录 JSON"
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_EMBEDDINGS_PATH, help="向量输出路径"
    )
    parser.add_argument(
        "--model", default=os.getenv("EMBEDDING_MODEL", "text-embedding-v4")
    )
    args = parser.parse_args()

    payload = build_embeddings(args.model, args.catalog)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"已生成 {len(payload['embeddings'])} 条菜谱向量，"
        f"模型={payload['model']}，维度={payload['dimensions']}，输出：{args.output}"
    )


if __name__ == "__main__":
    main()
