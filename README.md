# ChefMind AI

**基于 RAG 与 Agent 的智能知识库平台**，从菜谱知识库场景起步，支持流式问答、来源引用、混合检索、多用户知识库权限和 PDF/Word 文档导入。

## 项目技术能力概览

| 能力模块 | 实现内容 | 代码/产物位置 |
| --- | --- | --- |
| 混合检索与 Reranker | pgvector 向量召回 + 中文 unigram/bigram BM25，RRF（k=60）与 min-max 加权融合（`hybrid-score`）两种融合策略；可选 Cross-Encoder 重排（`hybrid-rerank`） | `src/services/`、`scripts/evaluate_retrieval.py` |
| 检索消融评测 | 50 题人工标注集，A–E 五组对照（BM25 / Vector / 分数加权 / RRF / Hybrid+Rerank），Recall@K、Precision@1、MRR、平均与 P95 延迟 | `scripts/experiment_retrieval_ablation.py` |
| 推荐算法与实验 | 菜谱推荐四种方法：TF-IDF 内容、Embedding 语义（离线预计算 `recipe_embeddings.json`，未训练在线两塔模型）、Item-CF 协同过滤、归一化加权混合（权重为演示配置）；留出法评估 Precision@K / Recall@K / NDCG@K；推荐已接入 Agent 工具、REST API 与前端 | `src/services/recipe_recommendation.py`、`src/api/v1/recommendations.py`、`scripts/experiment_recipe_recommendation.py` |
| MRO 供应商推荐 | 输入品类/规格/数量/地区/历史报价与交付记录，规则 + 加权评分输出 `supplier_id/price/delivery_days/match_score/recommendation_score`；与最低价、质量分基线对照；Learning-to-Rank 标注为规划中 | `scripts/experiment_mro_supplier_recommendation.py` |
| Reranker 微调 | 正样本 + 难负样本 + 随机负样本，按 query 分组划分防泄漏，BCEWithLogitsLoss + AdamW + 早停，微调前后 Accuracy / Recall@1 / MRR / 延迟对比 | `scripts/build_reranker_dataset.py`、`scripts/train_reranker.py` |
| Embedding 性能优化 | 单条 / 批量 / 批量+缓存（冷/热分开）/ 批量+异步并发（Semaphore 限流），统计 P50/P95、排队与执行拆分、吞吐、错误率、缓存命中率，附 batch_size 与并发度扫描，全部为真实 API 测量 | `scripts/experiment_embedding_performance.py` |
| 数据工程与 Pandas 分析 | 合成询价数据集、去重/缺失填补/异常值截断、品类与供应商报价分布、准确率统计、SQL 无关的结果汇总 CSV/Markdown/SVG 可视化 | `evaluation/analysis/`、`evaluation/datasets/inquiry_samples.csv` |
| 数据质量与切片说明 | 26 项只读质量检查（字段完整、重复、标签约束、引用完整性、synthetic 声明），输出质量报告；切片与评测集说明文档 | `scripts/check_data_quality.py`、`evaluation/DATA_PIPELINE.md` |
| 统一评测闭环 | 一键运行推荐/MRO/Pandas/数据质量并生成统一实验报告；可选重跑 Embedding、检索消融 | `scripts/run_evaluation.py`、`evaluation/EXPERIMENT_REPORT.md` |
| 工业品示例库 | 3 篇工业品文档（阀门采购规范、MRO 供应商准入办法、轴承选型与交期）导入独立示例知识库，演示同一套 RAG 能力跨场景复用 | `examples/industrial/`、`scripts/seed_industrial_knowledge.py` |
| 缓存与安全 | Redis 缓存 Token 撤销黑名单（jti，TTL=Token 剩余有效期）、文档任务状态与上传幂等键（`Idempotency-Key` + SET NX 互斥锁）；未配置 Redis 时回退进程内缓存，生产环境强制 Redis | `src/services/cache.py`、`src/services/auth.py`、`src/api/v1/knowledge.py` |
| 部署与运维 | Nginx 统一入口（反向代理 `/api`、SSE 关闭缓冲、前端静态托管）、生产 compose 仅暴露 Nginx、PostgreSQL/Redis 仅内部网络、容器健康检查、Linux 部署脚本与密钥强校验、独立日志与异常排查文档 | `deploy/nginx/nginx.conf`、`docker-compose.prod.yml`、`scripts/deploy_linux.sh`、`docs/LOGGING_AND_TROUBLESHOOTING.md` |

## 项目能力

- **Agent 对话**：LangGraph Agent 按需调用知识库检索或 Tavily 搜索，支持 SSE 流式输出和图片输入。
- **RAG 检索**：PostgreSQL + pgvector HNSW 向量召回；基于中文字符 unigram/bigram 倒排表计算 BM25；以 RRF 融合向量与关键词排序；可选 Cross-Encoder Reranker。
- **可评测**：提供 50 条带目标来源的问题集，对比 Vector、BM25、Hybrid 的 Recall@K、Precision@1、MRR 和查询延迟；另有 Reranker 微调、Embedding 性能、菜谱推荐、MRO 供应商推荐四组实验与统一报告。
- **个性化推荐**：用户提问“根据我的喜好推荐菜谱”时，Agent 会调用推荐工具；支持内容、语义向量、协同过滤与混合四种策略，过滤忌口食材与已收藏菜谱。
- **用户与权限**：JWT 登录（含 `jti` 与登出撤销）；知识库成员角色为 owner、editor、viewer；文档、聊天会话和检索都按知识库权限隔离。
- **文档导入**：PDF、DOCX、TXT、Markdown；DOCX 提取标题、段落和表格；数据库任务队列保存导入状态，由独立 Worker 解析和索引；任务状态缓存在 Redis，上传接口支持 `Idempotency-Key` 幂等键。
- **工程化**：FastAPI、SQLAlchemy、Redis 缓存、Docker Compose（开发/生产两套，含 Redis 服务）、Nginx 统一入口、容器健康检查、Linux 部署脚本、110 个单元/API 测试。LangGraph 对话状态仍由 SqliteSaver 持久化。

## 架构

```mermaid
flowchart LR
    Browser["浏览器<br/>登录 / 知识库 / SSE 对话"]
    API["FastAPI<br/>JWT + 知识库权限"]
    Agent["LangGraph Agent"]
    Search["Hybrid Retriever<br/>pgvector + BM25 + RRF"]
    Reranker["可选 Cross-Encoder"]
    PG["PostgreSQL<br/>用户 / 知识库 / 文档 / 向量"]
    Cache["Redis 缓存<br/>Token 撤销 / 任务状态 / 幂等键"]
    Worker["Document Worker<br/>PDF / DOCX 解析与索引"]
    OSS["阿里云 OSS<br/>图片上传"]
    Web["Tavily Search"]

    Browser <-->|HTTP / SSE| API
    API --> Agent
    Agent --> Search
    Search --> Reranker
    Search <--> PG
    API --> PG
    API --> Cache
    API -->|持久化导入任务| PG
    Worker -->|领取任务 / 写入切片| PG
    Worker --> Cache
    Agent --> Web
    Browser --> OSS
```

向量和关键词分别生成候选排名，使用 Reciprocal Rank Fusion 合并；Reranker 是可选的二阶段排序，不会替代候选召回。文档导入任务写入数据库，Worker 可在进程重启后重新领取超时任务。

## 界面示例

![ChefMind AI 对话与食材识别](docs/images/image-recipe-response.png)

![带来源引用的菜谱回答](docs/images/recipe-answer-citation.png)

![知识库介绍](docs/images/knowledge-base-overview.png)

### 应用与 API 截图

![登录页面（密码已隐藏）](docs/images/app-login.png)

![ChefMind AI 知识库对话](docs/images/app-chat-knowledge.png)

![知识库使用说明](docs/images/app-chat-guide.png)

![图片食材识别与菜谱回答](docs/images/app-image-recipe.png)

![认证与知识库 API](docs/images/api-auth-knowledge.png)

![知识库文档与上传 API](docs/images/api-documents.png)

## 环境与启动

需要 Python 3.13+、[uv](https://docs.astral.sh/uv/)。Docker Compose 用于启动 PostgreSQL；仅本地测试时可省略 `DATABASE_URL`，项目会使用 SQLite。

### 1. 安装依赖并配置环境

```powershell
uv sync
Copy-Item .env.example .env
```

编辑 `.env`，填入模型和安全配置。不要提交实际密钥。

```dotenv
DASHSCOPE_API_KEY=你的DashScope密钥
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
TAVILY_API_KEY=你的Tavily密钥
EMBEDDING_MODEL=text-embedding-v4
EMBEDDING_DIMENSIONS=1024
JWT_SECRET_KEY=至少32个字符的随机强密钥
DEFAULT_ACCOUNT_USERNAME=kitchen
DEFAULT_ACCOUNT_PASSWORD=请在本机设置演示密码
POSTGRES_PASSWORD=本地数据库强密码
POSTGRES_USER=chefmind
POSTGRES_DB=chefmind
POSTGRES_PORT=5432
APP_PORT=8001
# Redis：Token 撤销 / 文档任务状态 / 幂等键缓存（Compose 会自动注入 REDIS_URL）
REDIS_PASSWORD=本地Redis强密码
REDIS_PORT=6379
# 本地非容器运行可留空，使用进程内缓存；容器内由 Compose 注入
REDIS_URL=
REDIS_REQUIRED=false
KNOWLEDGE_INGEST_API_KEY=可选的服务端导入密钥

# 仅启用 OSS 图片上传时需要
OSS_ACCESS_KEY_ID=你的阿里云AccessKeyId
OSS_ACCESS_KEY_SECRET=你的阿里云AccessKeySecret
OSS_BUCKET=你的Bucket名称
OSS_ENDPOINT=oss-cn-beijing.aliyuncs.com

# 可选：启用本地 Reranker
RERANKER_ENABLED=false
RERANKER_MODEL=BAAI/bge-reranker-v2-m3
```

### 2. 启动 PostgreSQL、API 和文档 Worker

```powershell
docker compose up --build -d
```

设置 `DEFAULT_ACCOUNT_USERNAME` 和 `DEFAULT_ACCOUNT_PASSWORD` 后，应用会在首次启动时创建演示账号，并在登录页面显示配置的凭据；不需要演示账号时可将这两个变量留空。请勿在公开部署中启用或复用演示账号密码，也不要提交 `.env`。Docker Compose 会启动 PostgreSQL、Redis、FastAPI、独立文档 Worker 与 Nginx；启动前请确保 `.env` 中已设置 `POSTGRES_PASSWORD` 和 `REDIS_PASSWORD`。开发环境推荐经 Nginx 访问 `http://localhost:8080`，也可直连 `http://localhost:8001`；`http://localhost:8001/docs` 查看 API。服务使用的向量维度必须与 Embedding 模型实际输出相同；默认配置为 1024。

若只使用本地 SQLite：

```powershell
uv run uvicorn main:app --app-dir src --reload --host 127.0.0.1 --port 8001
```

本地模式下，PDF/Word 上传任务仍需另开终端启动 Worker：

```powershell
uv run python scripts/document_worker.py
```

本地运行未设置 `REDIS_URL` 时自动使用进程内缓存（单进程可用；重启后 Token 撤销名单、幂等响应与任务状态缓存会清空）。需要验证 Redis 时，可设置 `REDIS_URL=redis://localhost:6379/0` 并启动本地 Redis（如 `docker run --rm -p 127.0.0.1:6379:6379 redis:7-alpine`）。

### 可选：启用 Reranker（无 GPU 环境同样可用）

Reranker 会下载本地 Cross-Encoder 模型（默认 `BAAI/bge-reranker-v2-m3`，约 2.2 GB），首次启动需要额外时间、内存和磁盘空间。无 GPU 环境使用 CPU 推理/微调即可，只是速度较慢：

```powershell
uv sync --extra rerank
```

如 Linux 环境希望强制使用 CPU 版 torch、避免下载 CUDA 依赖，可先安装 CPU wheel 再同步 extras：

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv sync --extra rerank
```

在 `.env` 中设置 `RERANKER_ENABLED=true`，然后以 `hybrid-rerank` 策略运行评测。国内下载模型可设 `HF_ENDPOINT=https://hf-mirror.com`；模型已在本地缓存或离线环境可设 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`。内存不足时可将微调 `--batch-size` 调小（如 8 或 4）或临时关闭 Reranker。

## 部署（Docker / Nginx / Linux）

开发环境使用根目录 `docker-compose.yml`，生产环境使用 `docker-compose.prod.yml`：

- **Nginx 统一入口**：`deploy/nginx/nginx.conf` 反向代理 `/api/` 与前端静态资源到 `app:8001`；`/api/v1/chat/stream` 单独关闭 `proxy_buffering` 并将超时设为 300s，保证 SSE 流式输出；`/health` 直通应用健康检查；上传限制 16m。
- **生产 compose**：`postgres`、`redis`、`app`、`document-worker` 只使用 `expose` 不向宿主机发布端口，仅 Nginx 暴露 `${HTTP_PORT:-80}`；Redis 通过 `--requirepass ${REDIS_PASSWORD}` 启用认证，`app` 与 `document-worker` 强制 `REDIS_REQUIRED=true`；所有服务 `restart: unless-stopped`；`app` 内置 Python `urllib` 健康检查（不额外安装 curl），Nginx 依赖 `app` 健康后启动。
- **开发 compose**：包含 PostgreSQL、Redis、FastAPI、文档 Worker 与 Nginx；Redis 仅绑定 `127.0.0.1:${REDIS_PORT:-6379}`，Nginx 映射 `${NGINX_PORT:-8080}:80`，`app` 同样带健康检查。

```powershell
# 开发：PostgreSQL / Redis / FastAPI / Worker / Nginx
docker compose up --build -d
# 访问 http://localhost:8080（经 Nginx）或 http://localhost:8001（直连 FastAPI）
```

Linux 服务器一键部署（校验配置 → 构建 → 启动 → 轮询 `/health`，最长等待 120 秒）：

```bash
cp .env.example .env && vim .env
chmod +x scripts/deploy_linux.sh
./scripts/deploy_linux.sh            # 部署
./scripts/deploy_linux.sh --config   # 仅校验配置
./scripts/deploy_linux.sh --logs     # 查看日志
./scripts/deploy_linux.sh --down     # 停止并保留数据卷
```

### Redis 缓存（Token 撤销 / 任务状态 / 幂等键）

`src/services/cache.py` 提供统一缓存层，Redis 键统一带 `CACHE_KEY_PREFIX` 前缀（默认 `chefmind:`）：

| 用途 | 键格式 | 写入/失效时机 | TTL |
| --- | --- | --- | --- |
| Token 撤销 | `auth:revoked:{jti}` | `POST /api/v1/auth/logout` 写入；`get_current_user` 每次鉴权校验，命中返回 401 `Access token has been revoked.` | Token 剩余有效期（默认最长 8 小时） |
| 文档任务状态 | `doc:status:{document_id}` | 上传后写入 `pending`；Worker 领取时更新 `processing`，完成/失败/超时重排时失效，状态接口缓存未命中再查数据库并回填 | `DOCUMENT_STATUS_TTL_SECONDS`，默认 3600 秒 |
| 上传幂等键 | `idem:upload-document:{user_id}:{key}:response/lock` | 上传接口请求头 `Idempotency-Key`（≤128 字符）；首次请求用 `SET NX` 加锁并在成功后保存响应，重复请求直接返回相同响应；并发重复请求返回 409 | 响应 `IDEMPOTENCY_TTL_SECONDS` 默认 86400 秒；处理锁 30 秒 |

- **后端选择**：按 `CACHE_BACKEND`（默认 `auto`）与 `REDIS_URL` 决定。配置 `REDIS_URL` 时使用 Redis；未配置或 `CACHE_BACKEND=memory` 时使用进程内缓存（线程安全，带 TTL 与 SET NX 语义，适合本地单进程与单元测试）。
- **故障降级**：`REDIS_REQUIRED=false`（开发默认）时，Redis 访问失败会记录 WARNING 并降级到内存缓存，30 秒后重试；`REDIS_REQUIRED=true`（生产 compose 默认）时抛出 `CacheUnavailableError` 快速失败，不静默降级。多实例部署必须配置 `REDIS_URL` 并设为 `REDIS_REQUIRED=true`，否则撤销名单/任务状态/幂等键只在单个进程内生效。
- **缓存一致性**：任务状态属于缓存读穿（cache-aside），Worker 在所有状态迁移点显式更新或失效缓存；幂等键以“用户 + 幂等键”为作用域，不同用户互不干扰。`GET /api/v1/knowledge/documents/{id}` 命中缓存后仍会执行知识库权限校验。
- **排查**：可用 `cache_status()` 查看后端与是否降级；Redis 键、密码一致性与日志排查见 [docs/LOGGING_AND_TROUBLESHOOTING.md](docs/LOGGING_AND_TROUBLESHOOTING.md)。

**安全注意事项**：脚本会拒绝 `.env.example` 中的占位符、弱 `POSTGRES_PASSWORD`、弱或长度不足的 `REDIS_PASSWORD`（至少 8 字符，且不能包含 `@ : /` 等破坏 `REDIS_URL` 的字符）、短于 32 字符的 `JWT_SECRET_KEY`；生产环境请设置 `DEFAULT_ACCOUNT_USERNAME` / `DEFAULT_ACCOUNT_PASSWORD` 为空或替换为强密码，禁止使用默认演示账号与默认密钥公开部署；`.env` 已被 `.gitignore` 与 `.dockerignore` 排除，不要提交到版本库。如需外网 HTTPS，请在 Nginx 前再挂一层 TLS 终止（或为 Nginx 增加 443 证书配置）。

日志来源、关键错误场景、排查路径与常用检查命令见独立的 [日志与异常排查指南](docs/LOGGING_AND_TROUBLESHOOTING.md)。

## API 概览

API 路由前缀为 `/api/v1`（健康检查为根路径 `GET /health`）。除旧的服务端导入接口外，以下接口都需要 `Authorization: Bearer <token>`。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/auth/register` | 注册并创建个人知识库。 |
| `POST` | `/auth/login` | 登录并取得 JWT（含 `jti`）。 |
| `POST` | `/auth/logout` | 登出并将当前 Token 写入 Redis 撤销黑名单（需 Bearer Token）。 |
| `GET` | `/auth/me` | 查询当前用户；已撤销 Token 返回 401。 |
| `GET` / `POST` | `/knowledge/bases` | 列出可访问知识库 / 创建知识库。 |
| `POST` | `/knowledge/bases/{id}/members` | 知识库所有者添加 editor 或 viewer。 |
| `POST` | `/knowledge/bases/{id}/documents` | 上传文档并返回异步任务 ID；支持可选 `Idempotency-Key` 请求头（≤128 字符）实现幂等重试。 |
| `GET` | `/knowledge/documents/{id}` | 查询文档导入状态（优先读 Redis 任务状态缓存，命中仍校验知识库权限）。 |
| `POST` | `/knowledge/bases/{id}/documents/text` | 导入文本内容。 |
| `POST` | `/chat/stream` | SSE 流式问答；会话绑定用户和知识库。 |
| `GET` / `DELETE` | `/chat/messages?thread_id=...` | 查询或清空当前用户的会话。 |
| `POST` | `/recommendations/recipes` | 基于口味/菜系/忌口/收藏的菜谱推荐，支持 `content` / `semantic` / `item-cf` / `hybrid`。 |
| `GET` | `/oss/presign?filename=...` | 获取用户命名空间内的图片上传签名。 |
| `GET` | `/health`（根路径） | 容器与 Nginx 健康检查，返回 `{"status":"ok"}`。 |

上传文档支持 `.pdf`、`.docx`、`.txt` 和 `.md`，单文件上限 15 MiB。PDF 提取文本，不包含 OCR；DOCX 提取标题、段落和表格。导入状态包括 `pending`、`processing`、`completed`、`failed`。

幂等上传示例（相同 `Idempotency-Key` 重试会返回首次响应，不会创建重复文档；同一幂等键并发处理中返回 409）：

```bash
curl -X POST http://localhost:8080/api/v1/knowledge/bases/1/documents   -H "Authorization: Bearer $TOKEN"   -H "Idempotency-Key: upload-20261231-001"   -F "file=@recipes/番茄炒蛋.docx"
```

登出示例（之后该 Token 调用任意鉴权接口均返回 401，重新登录获取新 Token 即可）：

```bash
curl -X POST http://localhost:8080/api/v1/auth/logout -H "Authorization: Bearer $TOKEN"
```

知识库权限在 API 和检索查询两侧检查；viewer 只读，editor 可导入，owner 可管理成员。会话使用服务端生成的 LangGraph thread ID，客户端 thread ID 只用于查找当前用户拥有的会话。

推荐接口示例（无任何偏好信号时返回 422，避免返回无依据的推荐）：

```bash
curl -X POST http://localhost:8001/api/v1/recommendations/recipes \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"likes_cuisines":["川菜"],"likes_ingredients":["牛肉"],"dislikes_ingredients":["香菜"],"top_k":3}'
```

## RAG 评测

示例菜谱在应用启动时导入（首次导入需要 Embedding API Key）。评测集位于 [`evaluation/retrieval_cases.jsonl`](./evaluation/retrieval_cases.jsonl)，包含 50 个问题及相关来源标签。

```powershell
uv run python scripts/evaluate_retrieval.py --strategies vector,bm25,hybrid
```

可选择性运行 Reranker 对照：

```powershell
uv run python scripts/evaluate_retrieval.py --strategies hybrid,hybrid-rerank --output evaluation/results/rerank.json
```

报告包括 Recall@1/3/5、Precision@1、MRR、平均和 P95 检索耗时，并列出每题排名。评测需要实际知识库和 Embedding 服务；数据集来源标签是可维护的人工标注，不是模型回答正确率的自动证明。正式对外展示前，应结合目标语料人工复核，并单独评估生成答案和引用忠实度。

可用生成模型对照 Vector、Hybrid 和 Hybrid + Reranker 的回答质量。每个问题、每种策略都会实际调用 Agent；50 题跑三种策略会产生 150 次回答请求，可能产生模型费用。建议先用少量问题试跑：

```powershell
uv run python scripts/evaluate_answers.py --mode generate --limit 5 --strategies vector,hybrid --output evaluation/answer-results.jsonl
```

人工检查生成内容后，在 JSONL 每行填写 `answer_correct` 与 `citation_correct`（`true` / `false`），再汇总准确率、引用正确率和平均 / P95 响应延迟：

```powershell
uv run python scripts/evaluate_answers.py --mode report --input evaluation/answer-results.jsonl
```

确认评分规则一致后，去掉 `--limit` 运行完整数据集。安装可选依赖后，可通过 `--strategies vector,hybrid,hybrid-rerank` 加入 Reranker 对照；此流程保留人工标注，不会把未评审的答案默认为正确。

## 算法实验

项目实验结果统一写入 `evaluation/results/`，由 `scripts/analyze_experiments.py` 汇总为
[`evaluation/EXPERIMENT_REPORT.md`](./evaluation/EXPERIMENT_REPORT.md)。报告覆盖实验矩阵、RRF 与分数融合的区别、Reranker 微调设计、Embedding 指标口径、推荐与 MRO 对比、数据质量和局限性；下文数字均为最近一次真实运行的记录。

### 1. 检索算法对比实验（消融实验）

五组对照：A=BM25 关键词基线、B=向量语义检索、C=BM25+Dense 分数加权融合
（min-max 归一化 + 加权求和）、D=BM25+Dense+RRF 排名融合、E=混合+Cross-Encoder Reranker。
统一使用 50 道人工标注题，每组独立测量 Recall@1、Recall@5、MRR、平均与 P95 检索耗时。
之所以不直接相加 BM25 分数与向量相似度，是因为两者量纲与分布不同（BM25 是无界分值、余弦相似度在 [-1,1]），
故 C 组先 min-max 归一化再加权，D 组使用只依赖排名的 RRF：`RRF(d) = Σ_r 1 / (k + rank_r(d))`（k=60）。

```powershell
uv run python scripts/experiment_retrieval_ablation.py                # A-E 全部
uv run python scripts/experiment_retrieval_ablation.py --groups A,B,C,D  # 不装 rerank 依赖时跳过 E
```

其中 C 组使用的分数融合实现在 `weighted_score_fusion`，对应检索策略 `hybrid-score`，与 D 组的 RRF 秩融合区分开。
E 组需要 `uv sync --extra rerank` 并下载 Reranker 模型（国内可设 `HF_ENDPOINT=https://hf-mirror.com`）。

### 2. Reranker 微调实验（探索性，约 50 题）

从知识库切片构建 Query-Document 正负样本（正样本 + 难负样本 + 随机负样本），按 query 分组划分 train/val/test 防止同一问题的正负样本跨集合泄漏；损失函数 BCEWithLogitsLoss，AdamW 优化，验证集早停，测试集只用于最终评估。报告 `evaluation/results/reranker_finetuning.json` 包含数据量、训练耗时、超参数、随机种子、硬件环境（device / CPU / torch 版本）、微调前后指标与局限性；Accuracy 依赖判定阈值（在验证集上调优），AUC 不依赖阈值，同时报告 Recall@1 与 MRR。50 题仅构建约 256 条样本，定位为探索性实验，不构成大规模生产验证。

```powershell
uv sync --extra rerank
uv run python scripts/build_reranker_dataset.py     # 生成 evaluation/reranker_pairs.jsonl
uv run python scripts/train_reranker.py --epochs 3  # 微调并输出对比报告（含 environment 字段）
```

依赖安装后刷新仓库结果的一行命令（Linux / macOS；Windows PowerShell 分两行执行）：

```bash
uv sync --extra rerank && uv run python scripts/train_reranker.py --epochs 3
```

**无 GPU 环境说明**：本仓库已在本机 CPU（Windows 11，Intel64，`torch 2.15.0+cpu`，`sentence-transformers 6.3.0`，`transformers 5.26.0`）上完成 3 轮训练，耗时约 759 秒，可直接复现；无需 CUDA。Linux 如希望避免 CUDA 依赖，先执行 `uv pip install torch --index-url https://download.pytorch.org/whl/cpu` 再 `uv sync --extra rerank`；内存有限可加 `--batch-size 8`；模型缓存后可加 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` 离线运行。

最近一次真实训练结果（`evaluation/results/reranker_finetuning.json`，seed=42，数据 256 条：正样本 106、难负样本 100、随机负样本 50；按 query 分组 train=184 条/36 题、val=35 条/7 题、test=37 条/7 题）：

| 指标（测试集，37 条 / 7 题） | 微调前基线 | 微调后 |
| --- | --- | --- |
| Accuracy（阈值 0.5 / 验证集调优阈值 0.5392） | 0.432 | 0.838 |
| AUC（不依赖阈值） | 0.839 | 1.000 |
| Recall@1 / MRR | 1.000 / 1.000 | 1.000 / 1.000 |
| 平均单对推理延迟（CPU） | 133.5 ms | 240.9 ms |

结论应谨慎解读：Accuracy 提升明显、AUC 从 0.839 到 1.000，但测试集仅 7 个问题、37 条样本，Recall@1/MRR 已饱和，AUC=1.0 很可能是小样本与同分布难负样本导致，不能表述为大规模生产验证；微调后 CPU 单次推理更慢（240.9ms vs 133.5ms），线上应结合延迟预算与真实标注扩充结果决定是否启用。

### 3. Embedding 推理性能优化对照实验（真实 API）

对比单条推理、批量推理、批量+缓存（冷缓存/热缓存分开）、批量+异步并发（`asyncio.Semaphore` 限流），并附 `cache-stream` 重复请求流实验与 `batch_size` / 并发度扫描。
统计口径：`latency_ms = queue_ms + exec_ms`；批量推理同批文本共享批级耗时，另报 `batch_ms`（批次耗时分布）与 `amortized_ms = batch_ms / batch_size`；P50/P95 采用 nearest-rank；多轮重复；吞吐 = 成功文本数 / 墙钟总耗时；同时记录错误率。所有数字均在运行时实际测量，不预填。

```powershell
uv run python scripts/experiment_embedding_performance.py --sample 40 --rounds 2
uv run python scripts/experiment_embedding_performance.py --groups single,batch --no-sweeps
uv run python scripts/experiment_embedding_performance.py --sweep-batch-sizes 1,2,4,8,10 --sweep-concurrency 1,2,4,8
```

最近一次结果（40 条 × 2 轮，`text-embedding-v4`）：单条 9.44s / P95 175.77ms / 8.48 条/s；批量（batch=10）0.97s / P95 155.57ms / 82.74 条/s；冷缓存 1.30s、热缓存 0.0001s（进程内命中 100%）；异步并发（concurrency=4）0.63s / P95 322.35ms / 127.23 条/s，排队 P95 12.09ms；重复请求流命中率 63.0%，耗时 1.55s→0.68s（2.28×）。报告解释了 Batch Size 对吞吐与单请求延迟的权衡、Semaphore 排队、缓存对重复请求的收益，以及并发并非越高越好（受 API 限流、连接池与模型服务瓶颈约束）。

### 4. 菜谱个性化推荐算法对比实验（模拟数据）

实现四种策略并对比：

- **基于内容推荐**：TF-IDF 向量化菜谱（菜系/食材/口味/菜名）与用户兴趣画像余弦相似度排序，过滤忌口食材与已收藏。
- **语义向量推荐（Embedding）**：离线调用 `text-embedding-v4` 为 28 道菜谱生成 1024 维向量（`evaluation/recommendation/recipe_embeddings.json`），将用户偏好兴趣（菜系权重 3.0、食材 1.5、浏览 0.5、收藏 2.0）加权合成画像向量后做余弦检索。
- **基于物品协同过滤**：由用户收藏共现计算物品相似度，用已收藏菜谱加权打分。
- **混合推荐**：内容、语义、协同过滤三路归一化加权（有收藏且 CF 可用时 0.45/0.35/0.20；冷启动无收藏时对内容与语义原始余弦加权 0.55/0.45）。

使用留出法（每名用户最后 2 道收藏为测试集），对比 Precision@K、Recall@K、NDCG@K（K=3, 5）。用户画像、浏览与收藏行为由固定种子脚本合成，文件内显式标注 `synthetic: true`，**仅用于验证算法实现与评测流程，不代表真实线上用户效果**。同一套服务层 `src/services/recipe_recommendation.py` 同时供实验、REST API、Agent 工具和前端使用。

> **实现范围与配置声明**
>
> - 语义推荐当前使用 `scripts/build_recipe_embeddings.py` 离线调用 Embedding API 预计算好的菜谱向量 [`evaluation/recommendation/recipe_embeddings.json`](./evaluation/recommendation/recipe_embeddings.json)（28 道菜谱、1024 维）；在线请求只把用户偏好加权合成为画像向量并做余弦检索，**并未训练在线两塔（Two-Tower）模型**。两塔模型需要真实用户交互日志与特征工程，属于后续方向，本仓库不将其包装为已实现能力。
> - 混合权重（有收藏且 CF 可用时 0.45 / 0.35 / 0.20，冷启动无收藏时 0.55 / 0.45）是**演示配置**，未做超参搜索或线上 A/B 验证。
> - 下表及所有推荐结论均基于 `synthetic: true` 的模拟行为数据，仅用于验证算法实现与评测流程，不代表真实线上用户效果。

```powershell
uv run python scripts/build_recommendation_dataset.py
uv run python scripts/build_recipe_embeddings.py        # 生成菜谱语义向量（真实调用 Embedding API）
uv run python scripts/experiment_recipe_recommendation.py
```

| 算法（模拟数据） | Precision@3 | Recall@3 | NDCG@3 | Precision@5 | Recall@5 | NDCG@5 |
| --- | --- | --- | --- | --- | --- | --- |
| 基于内容推荐（TF-IDF） | 0.258 | 0.388 | 0.375 | 0.195 | 0.487 | 0.425 |
| 基于物品协同过滤 | 0.175 | 0.263 | 0.236 | 0.165 | 0.412 | 0.311 |
| 语义向量推荐（Embedding） | 0.267 | 0.400 | 0.403 | 0.210 | 0.525 | 0.466 |
| 混合推荐（内容+语义+协同过滤） | 0.308 | 0.463 | 0.442 | 0.225 | 0.562 | 0.492 |

### 5. MRO 工业品供应商推荐实验（规则 + 加权评分，合成数据）

输入物料品类、规格、询价数量、地区、要求交期与供应商历史报价/交付记录，输出每条候选推荐：
`{"supplier_id": ..., "price": ..., "delivery_days": ..., "match_score": ..., "recommendation_score": ...}`。
评分公式：`0.30×价格分 + 0.25×交期满足度 + 0.25×质量分 + 0.15×规格匹配 + 0.05×同区`，价格分 = 候选最低价 / 当前报价。
数据集由 `scripts/build_mro_dataset.py` 固定种子生成（60 条询价、241 条报价、12 家供应商、6 个品类），标签来自隐藏效用，CSV 中不包含隐藏效用列并显式标注 `synthetic: true`。

```powershell
uv run python scripts/build_mro_dataset.py --inquiries 60 --seed 42
uv run python scripts/experiment_mro_supplier_recommendation.py
uv run python scripts/experiment_mro_supplier_recommendation.py --price-weight 0.4 --delivery-weight 0.2
```

结果：规则加权 P@1 0.883 / NDCG@3 0.860 / NDCG@5 0.911 / Top1 命中率 0.717，优于仅按最低价（NDCG@3 0.596）和仅按质量分（NDCG@3 0.712）的基线。**已实现的是规则加权评分；Learning-to-Rank（LambdaMART/ListNet）为规划中方向，尚未实现也未训练任何线上模型**，需要真实历史询价-报价-成交-履约日志。

### 6. Pandas 数据分析与数据质量

```powershell
uv run python evaluation/analysis/data_cleaning.py      # 去重、品类中位数填补、按品类 IQR 截断异常价格、派生字段
uv run python evaluation/analysis/feature_analysis.py   # 品类/供应商/地区统计、报价分布、SVG 图表
uv run python evaluation/analysis/evaluation_report.py  # 汇总各实验结果指标为 CSV/Markdown/SVG
uv run python scripts/check_data_quality.py --strict    # 26 项数据质量检查（只读）
```

- 数据清洗输出：`evaluation/analysis/output/inquiry_samples_cleaned.csv`、`data_cleaning_report.json`（记录清洗前后行数、缺失字段、重复行数、截断数量）。
- 特征分析输出：`feature_summary.json`、`feature_report.md`、`price_by_category.svg`、`supplier_win_rate.svg`，包含各物料类别询价数/中标率、供应商报价与中标率、报价分位数分布。
- 数据质量检查输出：`evaluation/DATA_QUALITY_REPORT.md`、`evaluation/results/data_quality.json`；切片规则、评测集与样本构建说明见 [`evaluation/DATA_PIPELINE.md`](./evaluation/DATA_PIPELINE.md)。

### 7. 一键评测与统一报告

```powershell
uv run python scripts/run_evaluation.py                  # 本地快速模式（不调用外部 API）
uv run python scripts/run_evaluation.py --with-embedding # 额外重跑真实 Embedding 性能实验
uv run python scripts/run_evaluation.py --all            # 再包含检索消融与微调 Reranker E 组
uv run python scripts/analyze_experiments.py             # 仅重新生成 EXPERIMENT_REPORT.md
```

`run_evaluation.py` 默认依次执行：生成 MRO 合成数据 → 菜谱推荐对比 → MRO 供应商推荐 → Pandas 清洗/特征/汇总 → 数据质量检查 → 生成 `evaluation/EXPERIMENT_REPORT.md`。任一步骤失败会立即终止并给出退出码。

### 8. 工业品示例知识库（可选）

```powershell
uv run python scripts/seed_industrial_knowledge.py --list  # 查看待导入文件
uv run python scripts/seed_industrial_knowledge.py         # 导入“工业品文档理解示例”知识库
```

`examples/industrial/` 包含工业阀门采购技术规范、MRO 供应商准入与评估办法、轴承选型与交期管理三篇文档，导入后可在前端知识库下拉框选择，用于演示同一套检索、权限与问答能力在工业品文档场景的复用。该脚本不会在应用启动时自动执行，避免额外 Embedding 费用。

## 数据迁移

PostgreSQL 是 Docker Compose 的默认数据库。本地 SQLite 模式用于快速试跑和单元测试；切换后旧 `resources/recipe_knowledge.db` 不会被自动删除或覆盖。迁移已有文档前请备份数据库，并配置 Embedding API Key：

```powershell
uv run python scripts/migrate_legacy_knowledge.py
```

脚本从旧 SQLite 库读取来源和切片，重新向量化后写入当前 `DATABASE_URL` 指向的数据库，旧库保持不变。LangGraph 的历史 Checkpoint 仍保存在 `resources/personal_chef.db`。

## 项目结构

```text
.
├── Dockerfile
├── docker-compose.yml / docker-compose.prod.yml
├── deploy/nginx/nginx.conf
├── docs/LOGGING_AND_TROUBLESHOOTING.md  # 日志来源与异常排查指南
├── examples/industrial/                 # 工业品示例文档
├── evaluation/
│   ├── EXPERIMENT_REPORT.md             # 统一实验报告（自动生成）
│   ├── DATA_PIPELINE.md / DATA_QUALITY_REPORT.md
│   ├── retrieval_cases.jsonl / reranker_pairs.jsonl
│   ├── datasets/inquiry_samples.csv(+.meta.json)
│   ├── recommendation/                  # 菜谱目录、模拟行为、预计算菜谱向量
│   ├── analysis/                        # Pandas 清洗 / 特征分析 / 结果汇总
│   └── results/                         # 各实验 JSON / Markdown 结果
├── scripts/
│   ├── analyze_experiments.py
│   ├── build_mro_dataset.py
│   ├── build_recipe_embeddings.py
│   ├── build_recommendation_dataset.py
│   ├── build_reranker_dataset.py
│   ├── check_data_quality.py
│   ├── deploy_linux.sh
│   ├── document_worker.py
│   ├── evaluate_answers.py
│   ├── evaluate_retrieval.py
│   ├── experiment_embedding_performance.py
│   ├── experiment_mro_supplier_recommendation.py
│   ├── experiment_recipe_recommendation.py
│   ├── experiment_retrieval_ablation.py
│   ├── migrate_legacy_knowledge.py
│   ├── run_evaluation.py
│   ├── seed_industrial_knowledge.py
│   ├── seed_knowledge.py
│   └── train_reranker.py
└── src/
    ├── agents/personal_chef.py
    ├── api/v1/
    │   ├── auth.py
    │   ├── chat.py
    │   ├── knowledge.py
    │   ├── oss.py
    │   └── recommendations.py
    ├── models/schemas.py
    ├── services/
    │   ├── auth.py
    │   ├── cache.py                     # Redis / 内存缓存：Token 撤销、任务状态、幂等键
    │   ├── database.py
    │   ├── document_ingestion.py
    │   ├── embedding_cache.py
    │   ├── knowledge_base.py
    │   └── recipe_recommendation.py
    └── static/
```

## 测试

```powershell
uv run python -m unittest discover -s tests -v
```

当前共 110 个单元/API 测试，覆盖检索融合、Reranker 数据集与微调报告、推荐服务与推荐 API、Agent 推荐工具 schema、MRO 供应商评分与评估指标、Embedding 性能统计口径（伪客户端注入校验排队/执行拆分、缓存冷热、并发限流与两种扫描）、Pandas 清洗/特征/汇总、数据质量检查、Redis/内存缓存降级与 TTL/NX 语义、Token 登出撤销、上传幂等键与任务状态缓存，以及部署相关路径。

单元测试不需要真实模型 API；PostgreSQL HNSW 的端到端检索验证需要 Docker Compose 数据库。运行前确认 `.env`、数据库健康检查和文档 Worker 已配置。
