import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# .env 在项目根目录（src 的上一级），需先于路由模块加载
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_project_root, ".env"))

from common.logger import setup_logging, logger

# 初始化日志配置
setup_logging()

from services.auth import ensure_default_account  # noqa: E402
from services.knowledge_base import knowledge_store  # noqa: E402


def _seed_missing_example_recipes() -> None:
    recipes_dir = Path(_project_root) / "examples" / "recipes"
    for path in sorted(recipes_dir.glob("*.md")):
        if knowledge_store.has_source(path.name):
            continue
        chunks = knowledge_store.ingest(
            source=path.name,
            content=path.read_text(encoding="utf-8"),
        )
        logger.info(f"已自动导入示例菜谱 {path.name}（{chunks} 个切片）")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    ensure_default_account()
    _seed_missing_example_recipes()
    yield


app = FastAPI(
    title="ChefMind AI",
    description="A multi-user RAG and Agent knowledge platform.",
    version="0.3.0",
    lifespan=lifespan,
)

# 1. 配置跨域资源共享 (CORS)
# 插件开发中，由于请求来自浏览器扩展环境，必须正确配置 CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境建议指定插件的 ID 或具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. 挂载路由
from api.v1 import auth, chat, knowledge, recommendations  # noqa: E402

app.include_router(auth.router, prefix="/api/v1", tags=["认证与知识库"])
app.include_router(chat.router, prefix="/api/v1", tags=["对话"])
app.include_router(knowledge.router, prefix="/api/v1", tags=["知识库"])
app.include_router(recommendations.router, prefix="/api/v1", tags=["个性化推荐"])

# OSS 配置缺失时只跳过图片上传能力，聊天和知识库路由仍可启动。
try:
    from api.v1 import oss  # noqa: E402

    app.include_router(oss.router, prefix="/api/v1", tags=["申请上传签名url"])
except Exception as e:
    logger.warning(f"oss 路由未挂载，请先在 .env 中配置 OSS 凭证: {e}")

# 健康检查：Docker / Nginx / 负载均衡探活使用，不访问外部依赖，避免误报。
@app.get("/health", tags=["运维"])
def health_check() -> dict[str, str]:
    return {"status": "ok"}


# 3. 挂载前端资源
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    # 将前端资源挂载到根路径，由 StaticFiles 返回页面及静态文件。
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

# 前端 fallback 路由 - 只处理非 API 请求
@app.get("/{path:path}", include_in_schema=False)
async def serve_frontend(path: str):
    # 排除 API 路径
    if path.startswith("api/"):
        from fastapi.responses import JSONResponse
        return JSONResponse({"error": "Not Found"}, status_code=404)
    # 如果请求的是静态文件，直接返回
    file_path = os.path.join(static_dir, path)
    if os.path.isfile(file_path):
        return FileResponse(file_path)
    # 否则返回 index.html (SPA fallback)
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "你的独家私厨上线了~", "status": "ok"}


if __name__ == "__main__":
    import uvicorn
    # 启动命令：在 src 目录下运行 python main.py
    uvicorn.run("main:app", host="127.0.0.1", port=8001, reload=True)
