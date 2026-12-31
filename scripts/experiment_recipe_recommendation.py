"""菜谱个性化推荐算法对比实验（模拟数据，仅验证算法实现）。

四个版本（统一由 src/services/recipe_recommendation.py 提供，与线上接口一致）：
    1. content-based       基于内容推荐：TF-IDF + 余弦相似度
    2. item-cf             基于物品的协同过滤：收藏共现计算物品相似度
    3. semantic-embedding  基于 Embedding 的语义推荐：菜谱向量与兴趣向量余弦
    4. hybrid              混合推荐：内容 + 语义 + 协同过滤归一化加权融合

评估：留出法（每名用户最后 2 道收藏作为测试集），
      Precision@K、Recall@K、NDCG@K（K=3, 5）。

重要声明：
    评测使用 scripts/build_recommendation_dataset.py 生成的【模拟】用户行为，
    指标仅用于验证算法实现与评测流程，不代表真实线上用户效果。
    菜谱语义向量由 scripts/build_recipe_embeddings.py 调用 Embedding 模型生成。

运行：
    uv run python scripts/build_recommendation_dataset.py
    uv run python scripts/build_recipe_embeddings.py    # 向量文件已随仓库提供，仅需重建时运行
    uv run python scripts/experiment_recipe_recommendation.py
"""

import argparse
import json
import math
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from services.recipe_recommendation import (  # noqa: E402
    ContentBasedRecommender,
    HybridRecommender,
    ItemBasedCFRecommender,
    SemanticEmbeddingRecommender,
)

REC_DIR = project_root / "evaluation" / "recommendation"
DEFAULT_OUTPUT = project_root / "evaluation" / "results" / "recipe_recommendation.json"

DISCLAIMER = (
    "本实验使用明确标注的模拟用户行为数据，仅用于验证推荐算法实现与评测方法，"
    "不得将指标表述为真实线上用户效果。"
)

STRATEGY_NAMES = {
    "content-based": "基于内容推荐（TF-IDF）",
    "item-cf": "基于物品协同过滤",
    "semantic-embedding": "语义向量推荐（Embedding）",
    "hybrid": "混合推荐（内容+语义+协同过滤）",
}


def precision_at_k(recommended: list[str], truth: set[str], k: int) -> float:
    return len(set(recommended[:k]) & truth) / k


def recall_at_k(recommended: list[str], truth: set[str], k: int) -> float:
    return len(set(recommended[:k]) & truth) / len(truth) if truth else 0.0


def ndcg_at_k(recommended: list[str], truth: set[str], k: int) -> float:
    dcg = sum(
        1 / math.log2(rank + 1)
        for rank, item in enumerate(recommended[:k], start=1)
        if item in truth
    )
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(truth)) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate_recommender(
    recommender,
    users: list[dict],
    catalog: list[dict],
    *,
    holdout: int,
    k_values: tuple[int, ...],
    filter_dislikes: bool,
) -> dict:
    by_id = {recipe["id"]: recipe for recipe in catalog}
    per_user = []
    for user in users:
        favorites = user["favorites"]
        train_favorites = favorites[:-holdout]
        truth = set(favorites[-holdout:])
        dislikes = set(user["dislikes_ingredients"])
        candidates = [
            recipe["id"]
            for recipe in catalog
            if recipe["id"] not in train_favorites
            and (not filter_dislikes or not (set(by_id[recipe["id"]]["ingredients"]) & dislikes))
        ]
        ranked = recommender.rank(user, train_favorites, candidates)
        per_user.append(
            {
                "user_id": user["user_id"],
                "truth": sorted(truth),
                "top_5": ranked[:5],
                **{
                    f"precision_at_{k}": precision_at_k(ranked, truth, k)
                    for k in k_values
                },
                **{f"recall_at_{k}": recall_at_k(ranked, truth, k) for k in k_values},
                **{f"ndcg_at_{k}": ndcg_at_k(ranked, truth, k) for k in k_values},
            }
        )

    metric_names = [
        f"{metric}_{name}"
        for metric in ("precision", "recall", "ndcg")
        for name in (f"at_{k}" for k in k_values)
    ]
    metrics = {
        key: sum(item[key] for item in per_user) / len(per_user)
        for key in metric_names
    }
    return {"metrics": metrics, "per_user": per_user}


def render_markdown_table(results: dict[str, dict], k_values: tuple[int, ...]) -> str:
    lines = [
        "| 算法 | " + " | ".join(
            f"Precision@{k} | Recall@{k} | NDCG@{k}" for k in k_values
        ) + " |",
        "| --- | " + " | ".join(["---"] * (3 * len(k_values))) + " |",
    ]
    for key, report in results.items():
        m = report["metrics"]
        cells = [
            f"{m[f'precision_at_{k}']:.3f} | {m[f'recall_at_{k}']:.3f} | {m[f'ndcg_at_{k}']:.3f}"
            for k in k_values
        ]
        lines.append(f"| {STRATEGY_NAMES.get(key, key)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=REC_DIR / "recipes_catalog.json")
    parser.add_argument(
        "--users", type=Path, default=REC_DIR / "synthetic_user_behavior.json"
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=REC_DIR / "recipe_embeddings.json",
        help="菜谱语义向量文件（scripts/build_recipe_embeddings.py 生成）",
    )
    parser.add_argument("--holdout", type=int, default=2)
    parser.add_argument("--k-values", default="3,5")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))["recipes"]
    behavior = json.loads(args.users.read_text(encoding="utf-8"))
    if not behavior.get("synthetic"):
        parser.error("用户行为数据必须显式标注 synthetic=true，并说明数据来源")
    if not args.embeddings.exists():
        parser.error(
            f"缺少菜谱向量文件 {args.embeddings}，请先运行 scripts/build_recipe_embeddings.py"
        )
    embeddings_payload = json.loads(args.embeddings.read_text(encoding="utf-8"))
    embeddings = embeddings_payload["embeddings"]

    users = behavior["users"]
    holdout = args.holdout
    k_values = tuple(sorted(int(v) for v in args.k_values.split(",") if v.strip()))
    if holdout < 1 or any(k < 1 for k in k_values):
        parser.error("--holdout 与 --k-values 必须为正整数")

    user_favorites = {
        user["user_id"]: user["favorites"][:-holdout] for user in users
    }
    recommenders = {
        "content-based": ContentBasedRecommender(catalog),
        "item-cf": ItemBasedCFRecommender(catalog, user_favorites),
        "semantic-embedding": SemanticEmbeddingRecommender(catalog, embeddings),
        "hybrid": HybridRecommender(catalog, embeddings, user_favorites),
    }
    results = {
        key: evaluate_recommender(
            recommender,
            users,
            catalog,
            holdout=holdout,
            k_values=k_values,
            filter_dislikes=True,
        )
        for key, recommender in recommenders.items()
    }

    by_id = {recipe["id"]: recipe["name"] for recipe in catalog}
    samples = []
    for index in range(min(3, len(users))):
        user = users[index]
        samples.append(
            {
                "user_id": user["user_id"],
                "likes_cuisines": user["likes_cuisines"],
                "likes_ingredients": user["likes_ingredients"],
                "held_out_favorites": [by_id[rid] for rid in user["favorites"][-holdout:]],
                **{
                    f"{key}_top5": [
                        by_id[rid]
                        for rid in results[key]["per_user"][index]["top_5"]
                    ]
                    for key in results
                },
            }
        )

    report = {
        "experiment": "recipe_recommendation",
        "data_source": "synthetic",
        "disclaimer": DISCLAIMER,
        "catalog_size": len(catalog),
        "user_count": len(users),
        "holdout_per_user": holdout,
        "k_values": list(k_values),
        "filter_dislikes": True,
        "embedding_model": embeddings_payload.get("model"),
        "embedding_dimensions": embeddings_payload.get("dimensions"),
        "methods": STRATEGY_NAMES,
        "results": results,
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    table = render_markdown_table(results, k_values)
    markdown = (
        "# 菜谱个性化推荐算法对比实验\n\n"
        f"> **数据声明**：{DISCLAIMER}\n\n"
        f"菜谱 {len(catalog)} 道，模拟用户 {len(users)} 名，"
        f"留出法（每人最后 {holdout} 道收藏为测试集），统一过滤不喜欢食材。"
        f"语义向量模型：{embeddings_payload.get('model')}"
        f"（{embeddings_payload.get('dimensions')} 维）。\n\n"
        + table
        + "\n"
    )
    args.output.with_suffix(".md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"结果已保存：{args.output}")


if __name__ == "__main__":
    main()
