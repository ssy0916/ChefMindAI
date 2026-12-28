# ChefMind AI

**基于 RAG 与 Agent 的智能知识库平台**，从菜谱知识库场景起步，支持流式问答、来源引用、混合检索、多用户知识库权限和 PDF/Word 文档导入。

## 项目能力

- **Agent 对话**：LangGraph Agent 按需调用知识库检索或 Tavily 搜索，支持 SSE 流式输出和图片输入。
- **RAG 检索**：PostgreSQL + pgvector HNSW 向量召回；基于中文字符 unigram/bigram 倒排表计算 BM25；以 RRF 融合向量与关键词排序；可选 Cross-Encoder Reranker。
- **可评测**：提供 50 条带目标来源的问题集，对比 Vector、BM25、Hybrid 的 Recall@K、Precision@1、MRR 和查询延迟。
- **用户与权限**：JWT 登录；知识库成员角色为 owner、editor、viewer；文档、聊天会话和检索都按知识库权限隔离。
- **文档导入**：PDF、DOCX、TXT、Markdown；DOCX 提取标题、段落和表格；数据库任务队列保存导入状态，由独立 Worker 解析和索引。
- **工程化**：FastAPI、SQLAlchemy、Docker Compose、单元/API 测试。LangGraph 对话状态仍由 SqliteSaver 持久化。

## 架构

```mermaid
flowchart LR
    Browser["浏览器<br/>登录 / 知识库 / SSE 对话"]
    API["FastAPI<br/>JWT + 知识库权限"]
    Agent["LangGraph Agent"]
    Search["Hybrid Retriever<br/>pgvector + BM25 + RRF"]
    Reranker["可选 Cross-Encoder"]
    PG["PostgreSQL<br/>用户 / 知识库 / 文档 / 向量"]
    Worker["Document Worker<br/>PDF / DOCX 解析与索引"]
    OSS["阿里云 OSS<br/>图片上传"]
    Web["Tavily Search"]

    Browser <-->|HTTP / SSE| API
    API --> Agent
    Agent --> Search
    Search --> Reranker
    Search <--> PG
    API --> PG
    API -->|持久化导入任务| PG
    Worker -->|领取任务 / 写入切片| PG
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

设置 `DEFAULT_ACCOUNT_USERNAME` 和 `DEFAULT_ACCOUNT_PASSWORD` 后，应用会在首次启动时创建演示账号，并在登录页面显示配置的凭据；不需要演示账号时可将这两个变量留空。请勿在公开部署中启用或复用演示账号密码，也不要提交 `.env`。打开 `http://localhost:8001` 登录，`http://localhost:8001/docs` 查看 API。Docker Compose 会启动 PostgreSQL、FastAPI 和独立文档 Worker；启动前请确保 `.env` 中已设置 `POSTGRES_PASSWORD`。服务使用的向量维度必须与 Embedding 模型实际输出相同；默认配置为 1024。

若只使用本地 SQLite：

```powershell
uv run uvicorn main:app --app-dir src --reload --host 127.0.0.1 --port 8001
```

本地模式下，PDF/Word 上传任务仍需另开终端启动 Worker：

```powershell
uv run python scripts/document_worker.py
```

### 可选：启用 Reranker

Reranker 会下载本地 Cross-Encoder 模型，首次启动需要额外时间和磁盘空间：

```powershell
uv sync --extra rerank
```

在 `.env` 中设置 `RERANKER_ENABLED=true`，然后以 `hybrid-rerank` 策略运行评测。

## API 概览

API 路由前缀为 `/api/v1`。除旧的服务端导入接口外，以下接口都需要 `Authorization: Bearer <token>`。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/auth/register` | 注册并创建个人知识库。 |
| `POST` | `/auth/login` | 登录并取得 JWT。 |
| `GET` | `/auth/me` | 查询当前用户。 |
| `GET` / `POST` | `/knowledge/bases` | 列出可访问知识库 / 创建知识库。 |
| `POST` | `/knowledge/bases/{id}/members` | 知识库所有者添加 editor 或 viewer。 |
| `POST` | `/knowledge/bases/{id}/documents` | 上传文档并返回异步任务 ID。 |
| `GET` | `/knowledge/documents/{id}` | 查询文档导入状态。 |
| `POST` | `/knowledge/bases/{id}/documents/text` | 导入文本内容。 |
| `POST` | `/chat/stream` | SSE 流式问答；会话绑定用户和知识库。 |
| `GET` / `DELETE` | `/chat/messages?thread_id=...` | 查询或清空当前用户的会话。 |
| `GET` | `/oss/presign?filename=...` | 获取用户命名空间内的图片上传签名。 |

上传文档支持 `.pdf`、`.docx`、`.txt` 和 `.md`，单文件上限 15 MiB。PDF 提取文本，不包含 OCR；DOCX 提取标题、段落和表格。导入状态包括 `pending`、`processing`、`completed`、`failed`。

知识库权限在 API 和检索查询两侧检查；viewer 只读，editor 可导入，owner 可管理成员。会话使用服务端生成的 LangGraph thread ID，客户端 thread ID 只用于查找当前用户拥有的会话。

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

项目包含三组对照实验，结果统一写入 `evaluation/results/`，
由 `scripts/analyze_experiments.py` 汇总生成 `evaluation/EXPERIMENT_REPORT.md`。

### 1. 检索算法对比实验（消融实验）

五组对照：A=BM25 关键词基线、B=向量语义检索、C=BM25+Dense 分数加权融合
（min-max 归一化 + 加权求和）、D=BM25+Dense+RRF 排名融合、E=混合+Cross-Encoder Reranker。
统一使用 50 道人工标注题，每组独立测量 Recall@1、Recall@5、MRR、平均与 P95 检索耗时。

```powershell
uv run python scripts/experiment_retrieval_ablation.py                # A-E 全部
uv run python scripts/experiment_retrieval_ablation.py --groups A,B,C,D  # 不装 rerank 依赖时跳过 E
```

其中 C 组使用的分数融合实现在 `weighted_score_fusion`，
对应检索策略 `hybrid-score`，与 D 组的 RRF 秩融合区分开。
E 组需要 `uv sync --extra rerank` 并下载 Reranker 模型
（国内可设 `HF_ENDPOINT=https://hf-mirror.com`）。

### 2. Reranker 微调实验（探索性）

从知识库切片构建 Query-Document 正负样本（正样本 + 难负样本 + 随机负样本），
按 query 分组划分 train/val/test 防止数据泄漏，微调 Cross-Encoder 并对比微调前后的
Accuracy、Recall@1、MRR 与推理延迟；损失函数 BCEWithLogitsLoss，AdamW 优化，
验证集早停防过拟合，测试集只用于最终评估。

```powershell
uv sync --extra rerank
uv run python scripts/build_reranker_dataset.py     # 生成 evaluation/reranker_pairs.jsonl
uv run python scripts/train_reranker.py --epochs 3  # 微调并输出对比报告
```

50 道题构建的样本量有限（约数百条），本实验定位为探索性实验；
正式结论需要扩充独立标注样本，且不应使用测试集反复调参。

### 3. Embedding 推理性能优化对照实验

对比四种推理方案：单条推理、批量推理、批量+缓存（`CachedEmbeddingClient`）、
批量+异步并发（信号量限流），记录总耗时、平均每条耗时、P95 与吞吐量。

```powershell
uv run python scripts/experiment_embedding_performance.py --sample 60 --batch-size 10
```

### 4. 菜谱个性化推荐算法对比实验（模拟数据）

结合美食知识库业务场景，实现两个推荐版本并对比：

- **基于内容推荐**：TF-IDF 向量化菜谱（菜系/食材/口味/菜名）与用户兴趣画像，余弦相似度排序，过滤不喜欢食材。
- **基于物品协同过滤**：由用户收藏共现计算物品相似度，用已收藏菜谱加权打分。

使用留出法（每名用户最后 2 道收藏为测试集），对比 Precision@K、Recall@K、NDCG@K（K=3, 5）。
用户画像、浏览与收藏行为由固定种子脚本合成，文件内显式标注 `synthetic: true`，
**仅用于验证算法实现与评测流程，不代表真实线上用户效果**。

```powershell
uv run python scripts/build_recommendation_dataset.py
uv run python scripts/experiment_recipe_recommendation.py
```

### 实验报告汇总

```powershell
uv run python scripts/analyze_experiments.py
```

生成 `evaluation/EXPERIMENT_REPORT.md`，包含各实验对比表格与分析模板。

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
├── docker-compose.yml
├── evaluation/
│   └── retrieval_cases.jsonl
├── scripts/
│   ├── analyze_experiments.py
│   ├── build_recommendation_dataset.py
│   ├── build_reranker_dataset.py
│   ├── document_worker.py
│   ├── evaluate_answers.py
│   ├── evaluate_retrieval.py
│   ├── experiment_embedding_performance.py
│   ├── experiment_recipe_recommendation.py
│   ├── experiment_retrieval_ablation.py
│   ├── migrate_legacy_knowledge.py
│   ├── seed_knowledge.py
│   └── train_reranker.py
└── src/
    ├── agents/personal_chef.py
    ├── api/v1/
    │   ├── auth.py
    │   ├── chat.py
    │   ├── knowledge.py
    │   └── oss.py
    ├── models/schemas.py
    ├── services/
    │   ├── auth.py
    │   ├── database.py
    │   ├── document_ingestion.py
    │   ├── embedding_cache.py
    │   └── knowledge_base.py
    └── static/
```

## 测试

```powershell
uv run python -m unittest discover -s tests -v
```

单元测试不需要真实模型 API；PostgreSQL HNSW 的端到端检索验证需要 Docker Compose 数据库。运行前确认 `.env`、数据库健康检查和文档 Worker 已配置。
