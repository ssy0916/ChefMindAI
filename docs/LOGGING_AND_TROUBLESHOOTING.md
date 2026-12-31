# 日志与异常排查指南

本文补充 [README](../README.md) 中的部署与安全说明，覆盖日志来源、常用检查项、关键错误场景的排查路径与修复建议。适用于开发环境（`docker-compose.yml`）与生产环境（`docker-compose.prod.yml`）；生产环境命令请带上 `-f docker-compose.prod.yml`。

## 1. 日志来源与查看方式

所有容器日志统一输出到 `stdout` / `stderr`，由 Docker 收集，不依赖容器内日志文件。

| 来源 | 输出内容 | 日志前缀 / logger | 查看命令 |
| --- | --- | --- | --- |
| `app`（FastAPI / Uvicorn） | 访问日志、启动日志、Chat / 检索 / 缓存 / Token 撤销日志 | `uvicorn.access`、`uvicorn.error`、`personal_chef`、`cache` | `docker compose logs -f --tail=200 app` |
| `document-worker` | 文档解析与索引进度、失败堆栈、超时任务重排 | `document_ingestion`、`personal_chef` | `docker compose logs -f --tail=200 document-worker` |
| `nginx` | 访问日志（combined）、代理错误、上游超时 | 无应用前缀 | `docker compose logs -f --tail=200 nginx` |
| `postgres` | 启动、连接、SQL 错误 | PostgreSQL 内置格式 | `docker compose logs -f --tail=200 postgres` |
| `redis` | 启动、持久化（AOF）、认证失败 | Redis 内置格式 | `docker compose logs -f --tail=200 redis` |

应用日志格式（`src/common/logger.py`）：

```text
2026-12-31 23:20:01,123 - INFO - document_ingestion - Indexed document <id> in knowledge base <kb_id>
2026-12-31 23:20:01,123 - WARNING - cache - Redis 访问失败（get），30s 内降级到进程内缓存：...
2026-12-31 23:20:01,123 - ERROR - personal_chef - Chat stream failed (thread_id=...)
```

- 日志级别由环境变量 `LOG_LEVEL` 控制，默认 `INFO`；临时排查可设为 `DEBUG` 后重启对应服务。
- 本地 SQLite 模式（`uv run uvicorn main:app --app-dir src ...`）与 Worker（`uv run python scripts/document_worker.py`）的日志直接输出到当前终端。
- Worker 已调用 `setup_logging()`，与 `app` 使用同一格式。

## 2. 常用检查项（先看这 8 条）

```bash
# 1) 服务状态与重启次数（注意 prod 文件）
docker compose ps
docker compose -f docker-compose.prod.yml ps

# 2) 健康检查：Nginx -> app；app 不直接暴露时通过 Nginx 访问
curl -fsS http://127.0.0.1:80/health          # 开发环境默认 8080
curl -fsS http://127.0.0.1:8080/health

# 3) 环境变量与 Compose 配置校验（不会打印密钥）
./scripts/deploy_linux.sh --config

# 4) 最近 200 行日志（按服务）
docker compose logs --tail=200 app nginx
docker compose logs --tail=200 document-worker
docker compose logs --tail=200 redis postgres

# 5) 端口暴露检查：生产环境只应看到 nginx 的 80 端口，postgres/redis/app 应为内部 expose
docker compose -f docker-compose.prod.yml ps

# 6) 资源与磁盘（模型目录 models/reranker-finetuned 约 2.2 GB，注意磁盘余量）
docker stats --no-stream
df -h

# 7) 缓存后端状态（app 容器内）
docker compose exec app uv run python -c "import sys; sys.path.insert(0, 'src'); from services.cache import cache_status; print(cache_status())"

# 8) Redis 连通性（使用容器内环境变量，避免在命令行留下密码）
docker compose exec redis sh -c 'REDISCLI_AUTH="$REDIS_PASSWORD" redis-cli ping'
```

缓存健康时 `cache_status()` 返回 `{"backend": "redis", "degraded": false, "healthy": true}`。若返回 `backend: memory` 且 `degraded: true`，说明已配置 `REDIS_URL` 但访问失败并降级到了进程内缓存。

## 3. 关键错误场景与排查路径

### 3.1 Nginx 返回 502 / 504

- **现象**：浏览器或 `curl /health` 返回 502 Bad Gateway / 504 Gateway Timeout。
- **第一步**：`docker compose ps` 看 `app` 是否 `healthy`、是否频繁重启；再 `docker compose logs --tail=200 app nginx`。
- **常见原因**：
  - `app` 启动失败（数据库/Redis 未就绪、`.env` 缺 `JWT_SECRET_KEY` 或 `POSTGRES_PASSWORD`）。日志会显示异常栈或 `Application startup failed`。
  - 上游地址错误：`deploy/nginx/nginx.conf` 中 upstream 固定为 `app:8001`，请确认服务名与端口未被改动。
  - SSE 长连接超过 Nginx 超时：`/api/v1/chat/stream` 单独配置 `proxy_read_timeout 300s` 且 `proxy_buffering off`；若回答超过 5 分钟，需要调整该 location 超时。
  - 404 / 413 不是 502：路径前缀或上传体超过 `client_max_body_size 16m`。
- **验证**：`docker compose exec app python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=3).read())"`，成功则问题在 Nginx 层。

### 3.2 401：Token 过期、无效或已撤销

- **日志/响应**：
  - `detail="Invalid or expired access token."`：签名错误、Token 过期或格式错误。JWT 默认有效期 8 小时；修改 `JWT_SECRET_KEY` 会使所有旧 Token 立即失效，需要重新登录。
  - `detail="Access token has been revoked."`：该 Token 已通过 `POST /api/v1/auth/logout` 登出，jti 在 Redis 黑名单中（TTL 为 Token 剩余有效期）。重新登录获取新 Token 即可。
- **排查**：
  - 确认 `Authorization: Bearer <token>` 格式正确、请求头未被代理丢弃。
  - 看 `app` 日志是否有 `Token 已撤销，jti=...`。
  - Redis 查看黑名单键：`docker compose exec redis sh -c 'REDISCLI_AUTH="$REDIS_PASSWORD" redis-cli --scan --pattern "chefmind:auth:revoked:*"'`。
  - 多实例部署必须配置 `REDIS_URL`；如果 Redis 不可用且 `REDIS_REQUIRED=false`，请求会降级到进程内缓存，Token 撤销只在单个进程生效——生产环境请设置 `REDIS_REQUIRED=true`。
- **注意**：`/api/v1/auth/logout` 需要携带 Bearer Token，缺失时返回 401。

### 3.3 409 / 422：幂等键与重复上传

- `409 A request with an Idempotency-Key is already being processed.`：同一个 `Idempotency-Key` 的首个请求尚未完成（互斥锁 TTL 默认 30 秒）。稍后重试；若首个请求失败，锁会释放，不会缓存错误响应。
- 同一个用户、同一知识库、同一个 `Idempotency-Key` 的重复请求会直接返回首次响应（包括相同的 `document_id`），不会重复创建文档。幂等响应默认缓存 24 小时（`IDEMPOTENCY_TTL_SECONDS`）。
- `409 A document with this filename already exists in the knowledge base.`：文件名在知识库内已存在；换文件名或删除旧文档后重试（本版本未提供删除文档接口，可在数据库中按 `source` 清理后重建）。
- `422 Idempotency-Key must not exceed 128 characters.`：缩短幂等键；空字符串按未传处理。
- 幂等键作用域为 `upload-document` + 用户 ID，不同用户使用相同键互不影响。

### 3.4 文档一直处于 pending / processing

- **日志**：`document-worker` 应出现 `Document ingestion worker started` 与 `Indexed document ...`；失败时出现 `Document import failed (document_id=...)` 及堆栈。
- **排查步骤**：
  1. `docker compose ps` 确认 `document-worker` 在运行；未启动则 `docker compose logs --tail=200 document-worker` 查看原因。
  2. 查询数据库：
     ```bash
     docker compose exec postgres psql -U chefmind -d chefmind -c \
       "SELECT id, status, left(coalesce(error,''), 120) AS error, updated_at FROM rag_documents ORDER BY updated_at DESC LIMIT 20;"
     ```
     （默认用户/库为 `chefmind` / `chefmind`，以 `.env` 中 `POSTGRES_USER` / `POSTGRES_DB` 为准。）
  3. 任务状态接口优先读缓存（TTL 默认 1 小时，`DOCUMENT_STATUS_TTL_SECONDS`）。Worker 在领取、完成、失败、超时重排时会更新或失效缓存；若手工改库或缓存异常，可等待 TTL，或删除对应键：
     ```bash
     docker compose exec redis sh -c 'REDISCLI_AUTH="$REDIS_PASSWORD" redis-cli DEL chefmind:doc:status:<document_id>'
     ```
  4. `processing` 超过 10 分钟会在 Worker 启动时自动重排为 `pending`（`recover_stale_documents`），日志出现 `Requeued N interrupted document imports`；确认 Worker 未频繁重启。
  5. 解析失败常见原因：扫描版 PDF 没有文本层（`No readable text was found`）、DOCX 损坏、上传文件扩展名与实际内容不符、`UPLOAD_DIR` 无写权限或磁盘已满。错误详情会写入 `rag_documents.error` 并在状态接口返回。
  6. 若 Embedding API 失败（401/429/超时），Worker 会把文档标记为 `failed`，需检查 `DASHSCOPE_API_KEY`、余额/限流与网络后重新上传。

### 3.5 Redis 不可用 / 降级

- **日志关键词**：`Redis 访问失败`、`无法初始化 Redis`、`redis.exceptions.ConnectionError`、`NOAUTH`、`WRONGPASS`。
- **默认行为**：
  - `REDIS_REQUIRED=false`（开发默认）：首次访问失败后降级到进程内缓存 30 秒再重试，日志打印 WARNING；单进程功能可用，但多实例下 Token 撤销、任务状态、幂等键不一致。
  - `REDIS_REQUIRED=true`（生产 compose 默认）：相关请求会抛出 `CacheUnavailableError` 而失败，需尽快恢复 Redis；不会静默降级。
- **排查**：
  1. `docker compose ps redis` 是否为 `healthy`；`docker compose logs --tail=100 redis`。
  2. 密码一致性：`REDIS_PASSWORD` 在 `.env`、`redis` 服务与 `REDIS_URL` 中必须一致；密码不要包含 `@ : / ? #` 等 URL 特殊字符（`deploy_linux.sh --config` 会提前拒绝）。
  3. 开发环境 Redis 仅绑定 `127.0.0.1`（`${REDIS_PORT:-6379}:6379`），生产 compose 不发布端口，只允许容器网络访问；不要为排查而把生产 Redis 端口映射到公网。
  4. Redis 连接超时配置为连接 1s / 读写 2s；若网络抖动导致偶发 `TimeoutError`，会按降级策略处理，同时应检查宿主机负载。
  5. 不要使用 `FLUSHALL` 清库；只删除明确前缀的键（`chefmind:*`），Redis 只存缓存数据，清空后可通过重新上传/登出重建，但正在处理中的幂等锁会丢失。

### 3.6 数据库连接失败

- **日志关键词**：`connection refused`、`password authentication failed`、`database "chefmind" does not exist`、`psycopg.OperationalError`。
- **排查**：
  1. `docker compose ps postgres` 是否 `healthy`；`docker compose logs --tail=100 postgres`。
  2. 确认 `.env` 中 `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` 与 `DATABASE_URL` 构造一致；`app` 与 `document-worker` 的 `DATABASE_URL` 由 Compose 注入，不要在 `.env` 里再写死冲突的值。
  3. PostgreSQL 数据卷在首次初始化时写入用户名/密码。**初始化后再修改 `POSTGRES_PASSWORD` 不会自动更新数据库内密码**，会导致认证失败；需先在数据库内执行 `ALTER USER` 修改密码，或备份数据后重建数据卷（删除 `postgres_data` 会丢失数据，操作前务必备份）。
  4. 本地 SQLite 模式请确认 `DATABASE_URL` 为空或合法 SQLite 路径，且 `resources/` 目录可写。
  5. 向量维度不一致（`expected 1024 dimensions`）通常发生在切换 Embedding 模型后，需要重新导入文档，不能直接复用旧向量表。

### 3.7 Embedding / 大模型 / 搜索外部服务异常

- **日志关键词**：`401` / `InvalidApiKey`、`429` / `rate limit`、`timeout`、`DashScope`、`Tavily`。
- 检查 `.env` 中 `DASHSCOPE_API_KEY`、`DASHSCOPE_BASE_URL`、`EMBEDDING_MODEL`、`TAVILY_API_KEY` 是否有效；日志不会打印密钥，只显示错误信息。
- Embedding 失败会影响文档导入（任务变为 `failed`）、检索与推荐语义策略；对话中的 Tavily 失败会由 Agent 返回工具错误信息，不影响纯知识库问答。
- 429/超时频繁时降低批量与并发度（参考 `scripts/experiment_embedding_performance.py` 的并发扫描），不要在故障期间盲目提高 `concurrency`。

### 3.8 SSE 对话流中断或回答卡住

- 浏览器端出现中断先看 `docker compose logs --tail=200 app nginx`，应用日志会记录 `Chat stream failed (thread_id=...)`。
- Nginx 必须对 `/api/v1/chat/stream` 关闭缓冲；修改 `deploy/nginx/nginx.conf` 后需重启 nginx 容器。反向代理链路中间如有其它网关，也要关闭响应缓冲并延长超时。
- 400/404：会话不属于当前用户（`Conversation not found.`）或一个会话尝试切换知识库（409）；确认前端传入的 `thread_id` 来自当前账号。
- 503/超时：检查上游 LLM 配额与网络；不要直接查看或打印请求中的完整 Token。

### 3.9 Reranker 加载 / 微调失败

- **启用后启动变慢或失败**：`RERANKER_ENABLED=true` 时首次会下载 `BAAI/bge-reranker-v2-m3`（约 2.2 GB），需磁盘与内存余量；国内可设 `HF_ENDPOINT=https://hf-mirror.com`。缺少依赖会报 `sentence-transformers` / `torch` 导入错误，执行 `uv sync --extra rerank`。内存不足时可关闭 Reranker（`RERANKER_ENABLED=false`）恢复服务。
- **微调失败**：
  - `CUDA out of memory` 或无 GPU：本仓库默认在 CPU 上也可运行，减小 `--batch-size`（如 8 或 4），关闭其它占内存进程；无 GPU 不需要 CUDA。
  - 模型下载失败/离线：先确认缓存存在（`~/.cache/huggingface/hub/models--BAAI--bge-reranker-v2-m3`），或设置 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`。
  - `样本太少`：先运行 `scripts/build_reranker_dataset.py` 生成 `evaluation/reranker_pairs.jsonl`。
  - 训练输出 `evaluation/results/reranker_finetuning.json` 含 `environment`（设备、torch 版本、CPU/GPU）、`data`（样本与 query 划分统计）、`hyperparameters`（含 `seed`）、`limitations`。复现命令见 README 与下方速查。

### 3.10 上传失败（413 / 415 / 422）

- `413 Document size must not exceed 15 MiB.`：超过应用限制；Nginx 的 `client_max_body_size` 为 16m（略大于应用限制，便于应用返回明确的 413）。
- `415 Supported formats are PDF, DOCX, TXT, and Markdown.`：扩展名仅支持 `.pdf` / `.docx` / `.txt` / `.md`。
- `422 A filename is required.` / `Filename must not exceed 255 characters.`：检查前端或脚本传入的文件名。
- 上传成功返回 `202` 与 `document_id`，后续轮询 `GET /api/v1/knowledge/documents/{id}`；也可带 `Idempotency-Key` 防止重试产生重复文档。

### 3.11 磁盘 / 内存不足

- 常见占用：`models/reranker-finetuned`（约 2.2 GB）、Hugging Face 模型缓存（约 2.2 GB）、Docker 镜像与卷、上传文件卷 `chef_uploads`。
- `No space left on device` 会导致数据库写入失败、上传失败或训练中断。先 `df -h` / `docker system df` 确认，不要直接删除数据卷；清理无用的旧镜像（`docker image prune`）前确认不会影响回滚。

## 4. 常用命令速查

```bash
# 实时跟踪应用与 Worker 日志，并过滤错误
docker compose logs -f app document-worker | grep -Ei "error|exception|failed|warning"

# 查看某个文档的数据库状态与错误
docker compose exec postgres psql -U chefmind -d chefmind -c \
  "SELECT id, source, status, error, updated_at FROM rag_documents WHERE id = '<document_id>';"

# 查看缓存键（只读；不要在生产环境使用 KEYS *）
docker compose exec redis sh -c 'REDISCLI_AUTH="$REDIS_PASSWORD" redis-cli --scan --pattern "chefmind:doc:status:*" | head'
docker compose exec redis sh -c 'REDISCLI_AUTH="$REDIS_PASSWORD" redis-cli --scan --pattern "chefmind:idem:*" | head'

# 重启单个服务（生产 compose）
docker compose -f docker-compose.prod.yml restart app document-worker

# 查看部署日志/停止（保留数据卷）
./scripts/deploy_linux.sh --logs
./scripts/deploy_linux.sh --down

# 本地验证（无 Docker 时使用内存缓存，不依赖 Redis）
uv run python -m unittest discover -s tests -v
uv run uvicorn main:app --app-dir src --reload --host 127.0.0.1 --port 8001
```

Reranker 复现命令（无 GPU 环境同样适用）：

```bash
uv sync --extra rerank
uv run python scripts/build_reranker_dataset.py
uv run python scripts/train_reranker.py --epochs 3
# 依赖已安装后可一行刷新：uv sync --extra rerank && uv run python scripts/train_reranker.py --epochs 3
```

## 5. 日志安全与提交前检查

- 禁止在日志、截图、Issue 或提交记录中输出 `.env`、`DASHSCOPE_API_KEY`、`TAVILY_API_KEY`、`POSTGRES_PASSWORD`、`REDIS_PASSWORD`、JWT 原文；应用只记录 jti 前 12 位用于审计。
- 公开部署前确认：`./scripts/deploy_linux.sh --config` 通过、演示账号未启用或已改为强密码、Redis/PostgreSQL 未映射到宿主机、`docker compose -f docker-compose.prod.yml ps` 仅 Nginx 发布端口。
- 备份：`postgres_data`、`chef_uploads`、`redis_data`（缓存可重建，但建议保留 AOF 卷以保留撤销名单）与 `models/`（可从脚本重训，体积较大）。
- 排查完成后将 `LOG_LEVEL` 调回 `INFO`，避免长期 DEBUG 日志放大磁盘与性能开销。

## 6. 相关文档

- [README](../README.md)：能力概览、环境变量、部署与安全说明、API 与实验复现。
- [evaluation/DATA_PIPELINE.md](../evaluation/DATA_PIPELINE.md)：数据切片、评测集与合成数据声明。
- [evaluation/EXPERIMENT_REPORT.md](../evaluation/EXPERIMENT_REPORT.md)：实验指标与局限性。
