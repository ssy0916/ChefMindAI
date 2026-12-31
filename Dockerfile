FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
ENV UV_LINK_MODE=copy
ENV PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY src ./src
COPY examples ./examples
COPY scripts ./scripts
# 推荐接口运行时需要菜谱目录、离线向量与模拟行为文件（不依赖外部 Embedding 调用）
COPY evaluation/recommendation ./evaluation/recommendation

CMD ["uv", "run", "uvicorn", "main:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8001"]
