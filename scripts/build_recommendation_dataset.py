"""生成菜谱个性化推荐实验用的【模拟】用户画像与行为数据。

重要声明：
    本脚本生成的数据完全由固定随机种子合成，仅用于验证推荐算法实现与
    评测流程，不代表真实线上用户行为，也不能把指标包装为真实线上效果。

每个模拟用户包含：
    - likes_cuisines / likes_ingredients：喜欢的菜系与食材
    - dislikes_ingredients：不喜欢的食材（推荐时过滤）
    - browse_history：历史浏览菜谱（按时间顺序）
    - favorites：收藏菜谱（按时间顺序，最后 2 道留作测试集）

运行：
    uv run python scripts/build_recommendation_dataset.py
"""

import argparse
import json
import random
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
CATALOG_PATH = project_root / "evaluation" / "recommendation" / "recipes_catalog.json"
DEFAULT_OUTPUT = (
    project_root / "evaluation" / "recommendation" / "synthetic_user_behavior.json"
)

DISCLAIMER = (
    "本文件为脚本生成的模拟用户画像与行为数据，仅用于验证基于内容推荐与"
    "协同过滤算法的实现和评测流程，不代表真实线上用户数据或线上效果。"
)


def recipe_preference_score(recipe: dict, user: dict) -> float:
    score = 0.0
    if recipe["cuisine"] in user["likes_cuisines"]:
        score += 2.0
    score += sum(
        1.0 for ingredient in recipe["ingredients"] if ingredient in user["likes_ingredients"]
    )
    return score


def sample_weighted_without_replacement(
    rng: random.Random, recipes: list[dict], user: dict, count: int, noise_ratio: float
) -> list[str]:
    """按偏好加权抽样，并混入少量随机噪声模拟真实行为的多样性。"""
    noise_count = int(round(count * noise_ratio))
    preferred_count = count - noise_count
    remaining = list(recipes)
    chosen: list[str] = []

    for _ in range(preferred_count):
        if not remaining:
            break
        weights = [0.1 + recipe_preference_score(r, user) ** 2 for r in remaining]
        picked = rng.choices(remaining, weights=weights, k=1)[0]
        chosen.append(picked["id"])
        remaining.remove(picked)

    if noise_count > 0 and remaining:
        for item in rng.sample(remaining, min(noise_count, len(remaining))):
            chosen.append(item["id"])
    rng.shuffle(chosen)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=CATALOG_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--users", type=int, default=40)
    parser.add_argument("--holdout", type=int, default=2, help="每名用户留出的测试收藏数")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))["recipes"]
    rng = random.Random(args.seed)
    cuisines = sorted({r["cuisine"] for r in catalog})
    ingredients = sorted({item for r in catalog for item in r["ingredients"]})

    users = []
    for index in range(1, args.users + 1):
        likes_cuisines = rng.sample(cuisines, k=rng.choice([1, 2]))
        likes_ingredients = rng.sample(ingredients, k=rng.choice([2, 3]))
        dislikes_ingredients = rng.sample(ingredients, k=rng.choice([0, 0, 1]))
        profile = {
            "likes_cuisines": likes_cuisines,
            "likes_ingredients": likes_ingredients,
            "dislikes_ingredients": dislikes_ingredients,
        }
        allowed = [
            r
            for r in catalog
            if not set(r["ingredients"]) & set(dislikes_ingredients)
        ]
        if len(allowed) < args.holdout + 6:
            allowed = catalog

        browse_history = sample_weighted_without_replacement(
            rng, allowed, profile, count=rng.randint(3, 5), noise_ratio=0.2
        )
        favorites = sample_weighted_without_replacement(
            rng, allowed, profile, count=rng.randint(6, 8), noise_ratio=0.2
        )
        users.append(
            {
                "user_id": f"u{index:03d}",
                **profile,
                "browse_history": browse_history,
                "favorites": favorites,
            }
        )

    output = {
        "synthetic": True,
        "disclaimer": DISCLAIMER,
        "seed": args.seed,
        "user_count": len(users),
        "holdout_favorites_per_user": args.holdout,
        "generation_rule": (
            "偏好菜系 +2、偏好食材各 +1 加权抽样，并混入 20% 随机噪声；"
            "收藏序列按时间排序，最后 2 道作为测试集（留出法）。"
        ),
        "users": users,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"已生成 {len(users)} 名模拟用户，输出：{args.output}")
    print(DISCLAIMER)


if __name__ == "__main__":
    main()
