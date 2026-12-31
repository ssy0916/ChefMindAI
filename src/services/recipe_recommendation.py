"""菜谱个性化推荐核心服务。

四种推荐方法（评测脚本与线上接口共用同一套实现，避免实验与线上逻辑漂移）：
    1. content     基于内容（TF-IDF + 余弦相似度）
    2. semantic    基于 Embedding 的语义推荐（菜谱向量与用户兴趣向量余弦）
    3. item-cf     基于物品的协同过滤（收藏共现）
    4. hybrid      内容 + 语义（+ 协同过滤）的归一化加权融合

数据说明：
    - 菜谱目录 `evaluation/recommendation/recipes_catalog.json` 为人工整理的 28 道菜元数据。
    - 菜谱语义向量 `evaluation/recommendation/recipe_embeddings.json` 由
      `scripts/build_recipe_embeddings.py` 调用 Embedding 模型离线生成并随仓库保存，
      线上推理不需要再次调用 Embedding API。
    - 协同过滤所需的用户收藏来自 `synthetic_user_behavior.json`（显式标注 synthetic），
      仅用于算法演示与实验，不代表真实线上用户行为。
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RECOMMENDATION_DIR = PROJECT_ROOT / "evaluation" / "recommendation"
DEFAULT_CATALOG_PATH = RECOMMENDATION_DIR / "recipes_catalog.json"
DEFAULT_EMBEDDINGS_PATH = RECOMMENDATION_DIR / "recipe_embeddings.json"
DEFAULT_BEHAVIOR_PATH = RECOMMENDATION_DIR / "synthetic_user_behavior.json"

# 混合推荐权重：内容（可解释的显式偏好）+ 语义（隐式近义关联）+ 协同过滤（群体行为）
DEFAULT_HYBRID_WEIGHTS = {"content": 0.45, "semantic": 0.35, "item_cf": 0.20}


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


def vector_l2_normalize(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0:
        return [0.0] * len(values)
    return [value / norm for value in values]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding dimensions do not match")
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def _min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    low, high = min(scores.values()), max(scores.values())
    span = high - low
    if span <= 0:
        return {key: 0.0 for key in scores}
    return {key: (value - low) / span for key, value in scores.items()}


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
        tokens.extend([f"菜系:{c}" for c in user.get("likes_cuisines", [])] * 3)
        tokens.extend([f"食材:{item}" for item in user.get("likes_ingredients", [])] * 3)
        for recipe_id in user.get("browse_history", []):
            if recipe_id in self.token_lists:
                tokens.extend(self.token_lists[recipe_id])
        for recipe_id in train_favorites:
            if recipe_id in self.token_lists:
                tokens.extend(self.token_lists[recipe_id] * 2)
        return self._vectorize(tokens)

    def score(
        self, user: dict, train_favorites: list[str], candidates: list[str]
    ) -> dict[str, float]:
        profile = self.build_user_profile(user, train_favorites)
        return {
            rid: sum(
                weight * self.recipe_vectors[rid].get(token, 0.0)
                for token, weight in profile.items()
            )
            for rid in candidates
        }

    def rank(self, user: dict, train_favorites: list[str], candidates: list[str]) -> list[str]:
        scores = self.score(user, train_favorites, candidates)
        return sorted(candidates, key=lambda rid: scores[rid], reverse=True)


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

    def score(
        self, user: dict, train_favorites: list[str], candidates: list[str]
    ) -> dict[str, float]:
        return {
            recipe_id: sum(
                self.similarity.get((favorite, recipe_id), 0.0)
                for favorite in train_favorites
                if favorite != recipe_id
            )
            for recipe_id in candidates
        }

    def rank(self, user: dict, train_favorites: list[str], candidates: list[str]) -> list[str]:
        scores = self.score(user, train_favorites, candidates)
        return sorted(candidates, key=lambda rid: scores[rid], reverse=True)


class SemanticEmbeddingRecommender:
    """基于 Embedding 的语义推荐。

    菜谱向量由文本 Embedding 模型离线编码；用户兴趣向量为“偏好命中的菜谱向量 +
    浏览/收藏菜谱向量”的加权平均，再与候选菜谱计算余弦相似度。
    相比 TF-IDF 只匹配字面词项，语义向量能捕捉近义表达（如“清淡”与“粤菜/蒸制”）。
    """

    def __init__(
        self,
        recipes: list[dict],
        embeddings: dict[str, list[float]],
    ) -> None:
        missing = [recipe["id"] for recipe in recipes if recipe["id"] not in embeddings]
        if missing:
            raise ValueError(f"Missing recipe embeddings for: {', '.join(missing)}")
        self.recipes = recipes
        self.by_id = {recipe["id"]: recipe for recipe in recipes}
        self.vectors = {
            recipe["id"]: vector_l2_normalize(
                [float(value) for value in embeddings[recipe["id"]]]
            )
            for recipe in recipes
        }
        dimensions = {len(vector) for vector in self.vectors.values()}
        if len(dimensions) != 1:
            raise ValueError("Recipe embeddings must share the same dimension")
        self.dimension = dimensions.pop()

    def build_profile_vector(
        self, user: dict, train_favorites: list[str]
    ) -> list[float]:
        likes_cuisines = set(user.get("likes_cuisines", []))
        likes_ingredients = set(user.get("likes_ingredients", []))
        profile = [0.0] * self.dimension
        weights: list[tuple[str, float]] = []

        for recipe in self.recipes:
            recipe_id = recipe["id"]
            matched = False
            if recipe["cuisine"] in likes_cuisines:
                weights.append((recipe_id, 3.0))
                matched = True
            if likes_ingredients and set(recipe["ingredients"]) & likes_ingredients:
                weights.append((recipe_id, 1.5))
                matched = True
            if not matched and recipe_id in user.get("browse_history", []):
                weights.append((recipe_id, 0.5))
        for recipe_id in train_favorites:
            if recipe_id in self.vectors:
                weights.append((recipe_id, 2.0))

        for recipe_id, weight in weights:
            vector = self.vectors[recipe_id]
            for index, value in enumerate(vector):
                profile[index] += weight * value
        return vector_l2_normalize(profile)

    def score(
        self, user: dict, train_favorites: list[str], candidates: list[str]
    ) -> dict[str, float]:
        profile = self.build_profile_vector(user, train_favorites)
        if not any(profile):
            return {rid: 0.0 for rid in candidates}
        return {
            rid: max(0.0, cosine_similarity(profile, self.vectors[rid]))
            for rid in candidates
        }

    def rank(self, user: dict, train_favorites: list[str], candidates: list[str]) -> list[str]:
        scores = self.score(user, train_favorites, candidates)
        return sorted(candidates, key=lambda rid: scores[rid], reverse=True)


class HybridRecommender:
    """多路推荐归一化加权融合：content + semantic (+ item-cf)。

    每一路得分先 min-max 归一化到 [0, 1]，再按权重求和；缺少协同过滤信号时
    自动把 item-cf 权重重分配给内容与语义两路。
    """

    def __init__(
        self,
        recipes: list[dict],
        embeddings: dict[str, list[float]],
        user_favorites: dict[str, list[str]] | None = None,
        weights: dict[str, float] | None = None,
    ) -> None:
        self.content = ContentBasedRecommender(recipes)
        self.semantic = SemanticEmbeddingRecommender(recipes, embeddings)
        self.item_cf = (
            ItemBasedCFRecommender(recipes, user_favorites) if user_favorites else None
        )
        self.weights = dict(weights or DEFAULT_HYBRID_WEIGHTS)
        if self.item_cf is None:
            content_weight = self.weights.get("content", 0.45)
            semantic_weight = self.weights.get("semantic", 0.35)
            total = content_weight + semantic_weight or 1.0
            self.weights = {
                "content": content_weight / total,
                "semantic": semantic_weight / total,
            }

    def score(
        self, user: dict, train_favorites: list[str], candidates: list[str]
    ) -> dict[str, float]:
        parts = {
            "content": _min_max_normalize(
                self.content.score(user, train_favorites, candidates)
            ),
            "semantic": _min_max_normalize(
                self.semantic.score(user, train_favorites, candidates)
            ),
        }
        if self.item_cf is not None:
            parts["item_cf"] = _min_max_normalize(
                self.item_cf.score(user, train_favorites, candidates)
            )
        return {
            rid: sum(
                self.weights.get(name, 0.0) * part[rid] for name, part in parts.items()
            )
            for rid in candidates
        }

    def rank(self, user: dict, train_favorites: list[str], candidates: list[str]) -> list[str]:
        scores = self.score(user, train_favorites, candidates)
        return sorted(candidates, key=lambda rid: scores[rid], reverse=True)


def load_recipe_catalog(path: Path = DEFAULT_CATALOG_PATH) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["recipes"]


def load_recipe_embeddings(path: Path = DEFAULT_EMBEDDINGS_PATH) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if "embeddings" not in payload:
        raise ValueError(f"Invalid recipe embeddings file: {path}")
    return payload


@dataclass
class TasteProfile:
    """用户口味画像（显式偏好 + 历史行为）。"""

    likes_cuisines: list[str] = field(default_factory=list)
    likes_ingredients: list[str] = field(default_factory=list)
    dislikes_ingredients: list[str] = field(default_factory=list)
    favorites: list[str] = field(default_factory=list)
    browse_history: list[str] = field(default_factory=list)

    def has_signal(self) -> bool:
        return bool(
            self.likes_cuisines
            or self.likes_ingredients
            or self.favorites
            or self.browse_history
        )


STRATEGY_LABELS = {
    "content": "基于内容（TF-IDF）",
    "semantic": "语义向量（Embedding）",
    "item-cf": "物品协同过滤",
    "hybrid": "混合推荐（内容 + 语义）",
}


class RecipeRecommendationService:
    """面向 Agent / API 的推荐服务：读取菜谱与离线向量，按偏好实时排序。"""

    def __init__(
        self,
        catalog_path: Path = DEFAULT_CATALOG_PATH,
        embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
        behavior_path: Path = DEFAULT_BEHAVIOR_PATH,
    ) -> None:
        self.catalog = load_recipe_catalog(catalog_path)
        self.by_id = {recipe["id"]: recipe for recipe in self.catalog}
        self.by_name = {recipe["name"]: recipe["id"] for recipe in self.catalog}
        embeddings_payload = load_recipe_embeddings(embeddings_path)
        self.embeddings_meta = {
            "model": embeddings_payload.get("model", "unknown"),
            "dimensions": embeddings_payload.get("dimensions"),
        }
        self.embeddings = embeddings_payload["embeddings"]
        self.content = ContentBasedRecommender(self.catalog)
        self.semantic = SemanticEmbeddingRecommender(self.catalog, self.embeddings)

        # 协同过滤依赖收藏共现；数据文件标注 synthetic，仅用于演示 Item-CF 路径。
        user_favorites: dict[str, list[str]] | None = None
        behavior = Path(behavior_path)
        if behavior.exists():
            payload = json.loads(behavior.read_text(encoding="utf-8"))
            if payload.get("synthetic"):
                user_favorites = {
                    str(user["user_id"]): list(user.get("favorites", []))
                    for user in payload.get("users", [])
                }
        self.item_cf = (
            ItemBasedCFRecommender(self.catalog, user_favorites)
            if user_favorites
            else None
        )

    def _resolve_recipe_ids(self, values: list[str]) -> list[str]:
        resolved: list[str] = []
        for value in values:
            key = str(value).strip()
            if key in self.by_id:
                resolved.append(key)
            elif key in self.by_name:
                resolved.append(self.by_name[key])
        return list(dict.fromkeys(resolved))

    def _reason(
        self, recipe: dict, profile: TasteProfile, matched_cuisines: set[str],
        matched_ingredients: set[str], strategy: str,
    ) -> str:
        parts = []
        cuisine_hit = recipe["cuisine"] in matched_cuisines
        ingredient_hits = [item for item in recipe["ingredients"] if item in matched_ingredients]
        if cuisine_hit:
            parts.append(f"符合喜欢的菜系「{recipe['cuisine']}」")
        if ingredient_hits:
            parts.append(f"包含喜欢的食材「{'、'.join(ingredient_hits)}」")
        if not parts:
            if profile.favorites:
                parts.append("与你收藏过的菜谱在口味/食材上相近")
            elif profile.browse_history:
                parts.append("与你最近浏览过的菜谱风格相近")
            else:
                parts.append("与你的口味偏好语义相近")
        if strategy == "item-cf":
            parts.append("收藏过相似菜谱的用户也常选它")
        if profile.dislikes_ingredients:
            parts.append(f"已避开忌口食材「{'、'.join(profile.dislikes_ingredients)}」")
        return "；".join(parts)

    def recommend(
        self, profile: TasteProfile, *, top_k: int = 3, strategy: str = "hybrid"
    ) -> dict:
        if strategy not in {"content", "semantic", "item-cf", "hybrid"}:
            raise ValueError(f"Unsupported recommendation strategy: {strategy}")
        if top_k < 1:
            raise ValueError("top_k must be positive")

        favorites = self._resolve_recipe_ids(profile.favorites)
        browse_history = self._resolve_recipe_ids(profile.browse_history)
        disliked = {str(item).strip() for item in profile.dislikes_ingredients if str(item).strip()}
        user = {
            "likes_cuisines": [item.strip() for item in profile.likes_cuisines if item.strip()],
            "likes_ingredients": [
                item.strip() for item in profile.likes_ingredients if item.strip()
            ],
            "dislikes_ingredients": sorted(disliked),
            "browse_history": browse_history,
        }

        candidates = [
            recipe["id"]
            for recipe in self.catalog
            if recipe["id"] not in favorites
            and not (set(recipe["ingredients"]) & disliked)
        ]
        if not candidates:
            return {
                "strategy": strategy,
                "strategy_label": STRATEGY_LABELS[strategy],
                "profile": {
                    "likes_cuisines": user["likes_cuisines"],
                    "likes_ingredients": user["likes_ingredients"],
                    "dislikes_ingredients": sorted(disliked),
                    "favorites": [self.by_id[rid]["name"] for rid in favorites],
                },
                "recommendations": [],
            }

        if strategy == "content":
            scores = self.content.score(user, favorites, candidates)
        elif strategy == "semantic":
            scores = self.semantic.score(user, favorites, candidates)
        elif strategy == "item-cf":
            if self.item_cf is None:
                raise RuntimeError("Item-CF requires user behavior data.")
            cf_scores = self.item_cf.score(user, favorites, candidates)
            # 无收藏历史时协同过滤没有可用信号，回退到混合（内容+语义）
            scores = cf_scores if favorites else self._hybrid_scores(user, favorites, candidates)
        else:
            scores = self._hybrid_scores(user, favorites, candidates)

        ranked = sorted(candidates, key=lambda rid: scores[rid], reverse=True)[:top_k]
        matched_cuisines = set(user["likes_cuisines"])
        matched_ingredients = set(user["likes_ingredients"])
        recommendations = []
        for recipe_id in ranked:
            recipe = self.by_id[recipe_id]
            recommendations.append(
                {
                    "recipe_id": recipe_id,
                    "name": recipe["name"],
                    "cuisine": recipe["cuisine"],
                    "ingredients": recipe["ingredients"],
                    "flavors": recipe["flavors"],
                    "description": recipe["description"],
                    "score": round(float(scores[recipe_id]), 4),
                    "reason": self._reason(
                        recipe, profile, matched_cuisines, matched_ingredients,
                        strategy,
                    ),
                }
            )
        return {
            "strategy": strategy,
            "strategy_label": STRATEGY_LABELS[strategy],
            "profile": {
                "likes_cuisines": user["likes_cuisines"],
                "likes_ingredients": user["likes_ingredients"],
                "dislikes_ingredients": sorted(disliked),
                "favorites": [self.by_id[rid]["name"] for rid in favorites],
            },
            "recommendations": recommendations,
        }

    def _hybrid_scores(
        self, user: dict, favorites: list[str], candidates: list[str]
    ) -> dict[str, float]:
        content_raw = self.content.score(user, favorites, candidates)
        semantic_raw = self.semantic.score(user, favorites, candidates)
        has_favorites = bool(favorites)
        if has_favorites and self.item_cf is not None:
            content_scores = _min_max_normalize(content_raw)
            semantic_scores = _min_max_normalize(semantic_raw)
            cf_scores = _min_max_normalize(
                self.item_cf.score(user, favorites, candidates)
            )
            return {
                rid: 0.45 * content_scores[rid]
                + 0.35 * semantic_scores[rid]
                + 0.20 * cf_scores[rid]
                for rid in candidates
            }
        # 无收藏历史时直接对两路余弦分数加权，保留“匹配度”的绝对含义
        # （避免 min-max 把弱匹配也拉伸成 1.0）。
        return {
            rid: 0.55 * content_raw[rid] + 0.45 * semantic_raw[rid]
            for rid in candidates
        }

    def recommend_for_preferences(
        self,
        *,
        likes_cuisines: list[str] | None = None,
        likes_ingredients: list[str] | None = None,
        dislikes_ingredients: list[str] | None = None,
        favorites: list[str] | None = None,
        browse_history: list[str] | None = None,
        top_k: int = 3,
        strategy: str = "hybrid",
    ) -> dict:
        profile = TasteProfile(
            likes_cuisines=list(likes_cuisines or []),
            likes_ingredients=list(likes_ingredients or []),
            dislikes_ingredients=list(dislikes_ingredients or []),
            favorites=list(favorites or []),
            browse_history=list(browse_history or []),
        )
        return self.recommend(profile, top_k=top_k, strategy=strategy)

    def format_for_agent(self, result: dict) -> str:
        """把推荐结果格式化为适合 LLM 引用的文本（不虚构来源）。"""
        recommendations = result.get("recommendations") or []
        if not recommendations:
            return "没有找到符合当前偏好的菜谱，请尝试放宽忌口条件或减少已收藏菜品。"
        lines = [f"以下推荐基于「{result['strategy_label']}」策略（非知识库来源，仅供参考）："]
        for index, item in enumerate(recommendations, start=1):
            lines.append(
                f"{index}. {item['name']}（{item['cuisine']}，匹配度 {item['score']:.2f}）\n"
                f"   食材：{'、'.join(item['ingredients'])}；口味：{'、'.join(item['flavors'])}\n"
                f"   推荐理由：{item['reason']}\n"
                f"   做法简介：{item['description']}"
            )
        return "\n".join(lines)


@lru_cache(maxsize=1)
def get_recommendation_service() -> RecipeRecommendationService:
    return RecipeRecommendationService()


def recommend_recipes_text(
    *,
    likes_cuisines: list[str] | None = None,
    likes_ingredients: list[str] | None = None,
    dislikes_ingredients: list[str] | None = None,
    favorites: list[str] | None = None,
    top_k: int = 3,
    strategy: str = "hybrid",
) -> str:
    """Agent 工具使用的轻量封装：缺少偏好时明确提示先询问用户。"""
    service = get_recommendation_service()
    profile = TasteProfile(
        likes_cuisines=list(likes_cuisines or []),
        likes_ingredients=list(likes_ingredients or []),
        dislikes_ingredients=list(dislikes_ingredients or []),
        favorites=list(favorites or []),
    )
    if not profile.has_signal():
        return (
            "用户尚未提供口味偏好，无法做个性化推荐。"
            "请先询问用户喜欢的菜系、喜欢的食材或忌口食材，再调用本工具。"
        )
    result = service.recommend(profile, top_k=max(1, min(int(top_k), 10)), strategy=strategy)
    return service.format_for_agent(result)
