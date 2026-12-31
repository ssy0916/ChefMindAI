from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    image_url: str | None = None
    thread_id: str = Field(min_length=1, max_length=200)
    knowledge_base_id: int | None = Field(default=None, gt=0)

    @field_validator("message", "thread_id", mode="before")
    @classmethod
    def trim_required_text(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


class KnowledgeDocumentRequest(BaseModel):
    source: str = Field(min_length=1, max_length=500)
    content: str = Field(min_length=1, max_length=100_000)

    @field_validator("source", "content", mode="before")
    @classmethod
    def trim_required_text(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


class RegisterRequest(BaseModel):
    email: str = Field(min_length=5, max_length=320)
    password: str = Field(min_length=10, max_length=128)

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, value: object) -> object:
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized.count("@") != 1 or "." not in normalized.rsplit("@", 1)[-1]:
                raise ValueError("A valid email address is required")
            return normalized
        return value


class LoginRequest(BaseModel):
    email: str = Field(min_length=5, max_length=320)
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value


class KnowledgeBaseCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)

    @field_validator("name", mode="before")
    @classmethod
    def trim_name(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


class RecipeRecommendationRequest(BaseModel):
    """个性化菜谱推荐请求：偏好均可选，但至少提供一项兴趣信号。"""

    likes_cuisines: list[str] = Field(default_factory=list, max_length=20)
    likes_ingredients: list[str] = Field(default_factory=list, max_length=50)
    dislikes_ingredients: list[str] = Field(default_factory=list, max_length=50)
    favorites: list[str] = Field(default_factory=list, max_length=50)
    browse_history: list[str] = Field(default_factory=list, max_length=50)
    top_k: int = Field(default=3, ge=1, le=10)
    strategy: Literal["hybrid", "content", "semantic", "item-cf"] = "hybrid"

    @field_validator(
        "likes_cuisines",
        "likes_ingredients",
        "dislikes_ingredients",
        "favorites",
        "browse_history",
        mode="before",
    )
    @classmethod
    def clean_string_list(cls, value: object) -> object:
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        return value

    def has_preference_signal(self) -> bool:
        return bool(
            self.likes_cuisines
            or self.likes_ingredients
            or self.favorites
            or self.browse_history
        )