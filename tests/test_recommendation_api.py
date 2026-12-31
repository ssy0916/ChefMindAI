import os
import sys
import unittest
import uuid
from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.utils.function_calling import convert_to_openai_tool

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("DASHSCOPE_API_KEY", "test-api-key")
os.environ.setdefault("DASHSCOPE_BASE_URL", "https://example.invalid/v1")
os.environ.setdefault("TAVILY_API_KEY", "test-tavily-key")
os.environ.setdefault("KNOWLEDGE_INGEST_API_KEY", "test-knowledge-key")
os.environ.setdefault(
    "JWT_SECRET_KEY", "test-secret-key-with-at-least-thirty-two-characters"
)
os.environ.setdefault("LANGSMITH_TRACING", "false")
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")

from agents import personal_chef  # noqa: E402
from main import app  # noqa: E402
from services.auth import create_access_token, register_user  # noqa: E402


class RecommendationApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)
        account = register_user(
            f"{uuid.uuid4().hex}@example.test",
            "correct horse battery staple",
        )
        self.headers = {
            "Authorization": f"Bearer {create_access_token(int(account['id']))}"
        }

    def test_recommendation_endpoint_returns_filtered_results(self) -> None:
        response = self.client.post(
            "/api/v1/recommendations/recipes",
            headers=self.headers,
            json={
                "likes_cuisines": ["川菜"],
                "likes_ingredients": ["鸡肉"],
                "dislikes_ingredients": ["花生"],
                "top_k": 3,
                "strategy": "hybrid",
            },
        )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["strategy"], "hybrid")
        self.assertIn("strategy_label", result)
        recommendations = result["recommendations"]
        self.assertTrue(recommendations)
        self.assertLessEqual(len(recommendations), 3)
        for item in recommendations:
            self.assertNotIn("花生", item["ingredients"])
            self.assertIn("reason", item)
            self.assertIn("score", item)

    def test_recommendation_endpoint_supports_semantic_strategy(self) -> None:
        response = self.client.post(
            "/api/v1/recommendations/recipes",
            headers=self.headers,
            json={
                "likes_ingredients": ["虾仁"],
                "top_k": 2,
                "strategy": "semantic",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["recommendations"]), 2)

    def test_recommendation_endpoint_requires_preference_signal(self) -> None:
        response = self.client.post(
            "/api/v1/recommendations/recipes",
            headers=self.headers,
            json={"dislikes_ingredients": ["花生"]},
        )

        self.assertEqual(response.status_code, 422)

    def test_recommendation_endpoint_requires_authentication(self) -> None:
        response = self.client.post(
            "/api/v1/recommendations/recipes",
            json={"likes_cuisines": ["川菜"]},
        )

        self.assertEqual(response.status_code, 401)

    def test_recommendation_endpoint_rejects_invalid_top_k(self) -> None:
        response = self.client.post(
            "/api/v1/recommendations/recipes",
            headers=self.headers,
            json={"likes_cuisines": ["川菜"], "top_k": 50},
        )

        self.assertEqual(response.status_code, 422)

    def test_health_endpoint(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_agent_recommend_tool_schema_and_output(self) -> None:
        schema = convert_to_openai_tool(personal_chef.recommend_recipes)
        properties = schema["function"]["parameters"]["properties"]
        self.assertIn("likes_cuisines", properties)
        self.assertIn("likes_ingredients", properties)
        self.assertIn("top_k", properties)

        result = personal_chef.recommend_recipes.func(
            likes_cuisines=["川菜"],
            likes_ingredients=["鸡肉"],
            dislikes_ingredients=["花生"],
            top_k=3,
        )
        self.assertIn("推荐理由", result)
        self.assertIn("辣子鸡", result)
        self.assertNotIn("宫保鸡丁", result)  # 含花生，被忌口过滤

    def test_agent_recommend_tool_asks_for_preferences_when_empty(self) -> None:
        result = personal_chef.recommend_recipes.func()
        self.assertIn("尚未提供口味偏好", result)

    def test_agent_tools_include_recommender(self) -> None:
        tool_names = {tool.name for tool in personal_chef.tools}
        self.assertIn("recommend_recipes", tool_names)


if __name__ == "__main__":
    unittest.main()
