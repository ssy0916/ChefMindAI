"""个性化菜谱推荐 API。

与 Agent 工具、离线对比实验共用 services.recipe_recommendation，
保证线上返回与实验结论一致。
"""

from fastapi import APIRouter, Depends, HTTPException

from models.schemas import RecipeRecommendationRequest
from services.auth import get_current_user
from services.recipe_recommendation import (
    RecipeRecommendationService,
    get_recommendation_service,
)

router = APIRouter()


@router.post("/recommendations/recipes")
def recommend_recipes_endpoint(
    request: RecipeRecommendationRequest,
    _: dict[str, object] = Depends(get_current_user),
) -> dict:
    """根据用户显式口味偏好与历史收藏返回 Top-K 菜谱及推荐理由。"""
    if not request.has_preference_signal():
        raise HTTPException(
            status_code=422,
            detail="请至少提供喜欢的菜系、喜欢的食材、收藏菜谱或浏览记录之一。",
        )
    try:
        service: RecipeRecommendationService = get_recommendation_service()
        return service.recommend_for_preferences(
            likes_cuisines=request.likes_cuisines,
            likes_ingredients=request.likes_ingredients,
            dislikes_ingredients=request.dislikes_ingredients,
            favorites=request.favorites,
            browse_history=request.browse_history,
            top_k=request.top_k,
            strategy=request.strategy,
        )
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
