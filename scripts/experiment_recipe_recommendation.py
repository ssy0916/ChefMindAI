"""菜谱个性化推荐算法对比实验（模拟数据，仅验证算法实现）。

两个版本：
    1. content-based      基于内容推荐：TF-IDF + 余弦相似度，
                          用户画像由喜欢的菜系/食材 + 浏览/训练期收藏构建。
    2. item-cf            基于物品的协同过滤：由用户收藏共现计算物品相似度，
                          用已收藏物品对候选菜谱加权打分。

评估：留出法（每名用户最后 2 道收藏作为测试集），
      Precision@K、Recall@K、NDCG@K（K=3, 5）。

重要声明：
    评测使用 scripts/build_recommendation_dataset.py 生成的【模拟】用户行为，
    指标仅用于验证算法实现与评测流程，不代表真实线上用户效果。

运行：
    uv run python scripts/build_recommendation_dataset.py
    uv run python scripts/experiment_recipe_recommendation.py
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
REC_DIR = project_root / "evaluation" / "recommendation"
DEFAULT_OUTPUT = project_root / "evaluation" / "results" / "recipe_recommendation.json"

DISCLAIMER = (
    "本实验使用明确标注的模拟用户行为数据，仅用于验证推荐算法实现与评测方法，"
    "不得将指标表述为真实线上用户效果。"
)


def recipe_tokens(recipe: dict) -> list[str]:
    """把菜谱结构化为 TF-IDF 词项：菜系、食材、口味、菜名字符 unigram。"""
    tokens = [f"菜系:{recipe['cuisine']}"]
    tokens.extend(f"食材:{item}" for item in recipe["ingredients"])
    tokens.extend(f"口味:{flavor}" for flavor in recipe["flavors"])
    tokens.extend(f"菜名:{char}" for char in recipe["name"])
    return tokens


def l2_normalize(vector: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(value * value for value in vector.values()))
    if norm == 0:
        return {}
    return {key: value / norm for key, value in vector.items()}


class ContentBasedRecommender:
    """基于内容的推荐：TF-IDF 向量化菜谱与用户兴趣，余弦相似度打分。"""

    def __init__(self, recipes: list[dict]) -> None:
        self.recipes = recipes
        self.token_lists = {r["id"]: recipe_tokens(r) for r in recipes}
        total = len(recipes)
        document_frequency: Counter[str] = Counter()
        for tokens in self.token_lists.values():
            document_frequency.update(set(tokens))
        self.idf = {
            token: math.log((1 + total) / (1 + df)) + 1
            for token, df in document_frequency.items()
        }
        self.recipe_vectors = {
            recipe["id"]: self._vectorize(self.token_lists[recipe["id"]])
            for recipe in recipes
        }

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        tf = Counter(tokens)
        length = len(tokens) or 1
        return l2_normalize(
            {
                token: (count / length) * self.idf.get(token, math.log(1 + len(self.recipes)) + 1)
                for token, count in tf.items()
            }
        )

    def build_user_profile(self, user: dict, train_favorites: list[str]) -> dict[str, float]:
        tokens: list[str] = []
        tokens.extend([f"菜系:{c}" for c in user["likes_cuisines"]] * 3)
        tokens.extend([f"食材:{item}" for item in user["likes_ingredients"]] * 3)
        for recipe_id in user["browse_history"]:
            tokens.extend(self.token_lists[recipe_id])
        for recipe_id in train_favorites:
            tokens.extend(self.token_lists[recipe_id] * 2)
        return self._vectorize(tokens)

    def rank(self, user: dict, train_favorites: list[str], candidates: list[str]) -> list[str]:
        profile = self.build_user_profile(user, train_favorites)
        return sorted(
            candidates,
            key=lambda rid: sum(
                weight * self.recipe_vectors[rid].get(token, 0.0)
                for token, weight in profile.items()
            ),
            reverse=True,
        )


class ItemBasedCFRecommender:
    """基于物品的协同过滤：收藏共现 -> 物品相似度 -> 加权打分。"""

    def __init__(self, recipes: list[dict], user_favorites: dict[str, list[str]]) -> None:
        self.recipe_ids = [r["id"] for r in recipes]
        item_users: dict[str, set[str]] = defaultdict(set)
        for user_id, favorites in user_favorites.items():
            for recipe_id in favorites:
                item_users[recipe_id].add(user_id)
        self.item_users = item_users

        cooccurrence: Counter[tuple[str, str]] = Counter()
        for favorites in user_favorites.values():
            for index, left in enumerate(favorites):
                for right in favorites[index + 1 :]:
                    cooccurrence[(left, right)] += 1
                    cooccurrence[(right, left)] += 1

        self.similarity: dict[tuple[str, str], float] = {}
        for (left, right), count in cooccurrence.items():
            denominator = math.sqrt(len(item_users[left]) * len(item_users[right]))
            if denominator:
                self.similarity[(left, right)] = count / denominator

    def rank(self, user: dict, train_favorites: list[str], candidates: list[str]) -> list[str]:
        def score(recipe_id: str) -> float:
            return sum(
                self.similarity.get((favorite, recipe_id), 0.0)
                for favorite in train_favorites
                if favorite != recipe_id
            )

        return sorted(candidates, key=score, reverse=True)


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
    names = {"content-based": "基于内容推荐（TF-IDF）", "item-cf": "基于物品协同过滤"}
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
        lines.append(f"| {names.get(key, key)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=REC_DIR / "recipes_catalog.json")
    parser.add_argument(
        "--users", type=Path, default=REC_DIR / "synthetic_user_behavior.json"
    )
    parser.add_argument("--holdout", type=int, default=2)
    parser.add_argument("--k-values", default="3,5")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))["recipes"]
    behavior = json.loads(args.users.read_text(encoding="utf-8"))
    if not behavior.get("synthetic"):
        parser.error("用户行为数据必须显式标注 synthetic=true，并说明数据来源")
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
                "content_based_top5": [
                    by_id[rid]
                    for rid in results["content-based"]["per_user"][index]["top_5"]
                ],
                "item_cf_top5": [
                    by_id[rid] for rid in results["item-cf"]["per_user"][index]["top_5"]
                ],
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
        f"留出法（每人最后 {holdout} 道收藏为测试集），统一过滤不喜欢食材。\n\n"
        + table
        + "\n"
    )
    args.output.with_suffix(".md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"结果已保存：{args.output}")


if __name__ == "__main__":
    main()
