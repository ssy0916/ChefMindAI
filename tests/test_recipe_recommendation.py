import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from experiment_recipe_recommendation import (
    ContentBasedRecommender,
    ItemBasedCFRecommender,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


class RankingMetricTests(unittest.TestCase):
    def test_precision_recall_ndcg(self) -> None:
        recommended = ["a", "b", "c", "d"]
        truth = {"a", "c"}
        self.assertAlmostEqual(precision_at_k(recommended, truth, 3), 2 / 3)
        self.assertAlmostEqual(recall_at_k(recommended, truth, 3), 1.0)
        # 理想排序为 a,c（折扣 1/log2(2)、1/log2(3)），实际为 a,b,c（第二命中在 rank=3）
        import math

        ideal = 1 + 1 / math.log2(3)
        actual = 1 + 1 / math.log2(4)
        self.assertAlmostEqual(ndcg_at_k(recommended, truth, 3), actual / ideal)

    def test_empty_truth(self) -> None:
        self.assertEqual(recall_at_k(["a"], set(), 3), 0.0)
        self.assertEqual(ndcg_at_k(["a"], set(), 3), 0.0)


class RecommenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = [
            {
                "id": "r1",
                "name": "宫保鸡丁",
                "cuisine": "川菜",
                "ingredients": ["鸡肉", "花生"],
                "flavors": ["麻辣"],
                "description": "",
            },
            {
                "id": "r2",
                "name": "辣子鸡",
                "cuisine": "川菜",
                "ingredients": ["鸡肉", "干辣椒"],
                "flavors": ["香辣"],
                "description": "",
            },
            {
                "id": "r3",
                "name": "清蒸鲈鱼",
                "cuisine": "粤菜",
                "ingredients": ["鲈鱼", "姜"],
                "flavors": ["清淡"],
                "description": "",
            },
            {
                "id": "r4",
                "name": "番茄炒蛋",
                "cuisine": "家常菜",
                "ingredients": ["番茄", "鸡蛋"],
                "flavors": ["酸甜"],
                "description": "",
            },
        ]
        self.user = {
            "user_id": "u1",
            "likes_cuisines": ["川菜"],
            "likes_ingredients": ["鸡肉"],
            "dislikes_ingredients": [],
            "browse_history": ["r1"],
            "favorites": ["r1", "r2"],
        }

    def test_content_based_prefers_similar_cuisine(self) -> None:
        recommender = ContentBasedRecommender(self.catalog)
        ranked = recommender.rank(self.user, ["r1"], ["r2", "r3", "r4"])
        self.assertEqual(ranked[0], "r2")

    def test_item_cf_uses_cooccurrence(self) -> None:
        user_favorites = {"u1": ["r1", "r2"], "u2": ["r1", "r2"], "u3": ["r1", "r3"]}
        recommender = ItemBasedCFRecommender(self.catalog, user_favorites)
        ranked = recommender.rank(self.user, ["r1"], ["r2", "r3", "r4"])
        # r2 与 r1 共现 2 次，r3 与 r1 共现 1 次
        self.assertEqual(ranked[0], "r2")
        self.assertGreater(ranked.index("r3"), ranked.index("r2"))


if __name__ == "__main__":
    unittest.main()
