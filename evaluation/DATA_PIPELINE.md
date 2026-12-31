# 数据管道、切片与清洗说明

本文件说明 ChefMind AI 各实验数据的来源、切片/清洗规则与质量检查方式。所有合成数据均在文件或元数据中显式标注 `synthetic: true`，仅用于验证算法实现与评测流程。

## 1. 知识库文档切片与索引

实现位置：`src/services/knowledge_base.py`

- **标题感知切片 `split_text(text, chunk_size=500, overlap=80)`**
  - 先匹配 Markdown 标题行（`^#{1,6}\s+`），把文档按标题分段；
  - 每段正文扣除标题长度后按固定窗口切分，窗口步长 `chunk_size - overlap`，相邻切片保留 80 字符重叠，避免关键句被切断；
  - 无标题文档直接按 500/80 固定窗口切分；空切片丢弃；
  - 每个切片的 `token_count` 记录词项数量，用于 BM25 文档长度归一化。
- **BM25 词项 `_tokenize`**
  - 中文连续文本生成字符 unigram + bigram（覆盖未分词场景下的精确词与短语匹配）；
  - 英文/数字按 `[a-z0-9]+` 切词并转小写；
  - 词项写入 `rag_chunk_terms`（term 截断到 100 字符）并记录词频。
- **向量索引**
  - `text-embedding-v4`（默认 1024 维），PostgreSQL + pgvector HNSW 余弦索引；本地 SQLite 模式使用余弦相似度兜底。
- **PDF / DOCX**
  - PDF 使用 pypdf 提取文本（不含 OCR）；DOCX 使用 python-docx 提取标题、段落与表格，再由同一套 `split_text` 切片。
- **样例文档**
  - `examples/recipes/*.md` 为菜谱示例；`examples/industrial/*.md` 为工业品/采购文档理解示例（需手动运行导入脚本，不随启动自动向量化）。

## 2. 检索评测集 `evaluation/retrieval_cases.jsonl`

- 50 道人工标注问题，每题包含 `question` 与 `relevant_sources`（来源文件名列表）。
- 指标：Recall@1、Recall@5、MRR、平均 / P95 检索耗时；每组策略独立测量、不跨组混用。
- 标签为来源级相关性标注，不等同于生成答案正确率；答案质量由 `scripts/evaluate_answers.py` 人工标注流程单独评估。

## 3. Reranker 训练样本 `evaluation/reranker_pairs.jsonl`

由 `scripts/build_reranker_dataset.py` 生成：

| 样本类型 | label | 构造规则 |
| --- | --- | --- |
| 正样本 `positive` | 1 | 问题对应 `relevant_sources` 文档的前 2 个切片 |
| 难负样本 `hard_negative` | 0 | 混合检索 top-10 中来源不相关的切片（前 2 条） |
| 随机负样本 `random_negative` | 0 | 从其他来源随机抽取 1 个切片 |

- 训练/验证/测试按 **query 分组** 划分（`split_by_query`），同一问题的正负样本不会跨集合，避免数据泄漏；
- 验证集用于早停与分类阈值选择；测试集只在最终评估使用一次；
- 当前约 256 条样本、测试集 7 个问题，结论定位为探索性实验。

## 4. 推荐实验数据 `evaluation/recommendation/`

| 文件 | 说明 |
| --- | --- |
| `recipes_catalog.json` | 28 道菜的人工整理元数据（菜系、食材、口味、简介） |
| `synthetic_user_behavior.json` | 固定种子生成的 40 名模拟用户（显式 `synthetic: true`） |
| `recipe_embeddings.json` | `scripts/build_recipe_embeddings.py` 调用 Embedding 模型生成的菜谱向量（1024 维） |

- 留出法：每名用户按时间顺序的最后 2 道收藏作为测试集，其余收藏与浏览历史用于构建画像；
- 评价时统一过滤用户忌口食材与已收藏菜谱；
- 指标：Precision@K、Recall@K、NDCG@K（K=3, 5）。

## 5. MRO 询价数据 `evaluation/datasets/inquiry_samples.csv`

由 `scripts/build_mro_dataset.py` 以固定种子（默认 42）合成，元数据见 `inquiry_samples.meta.json`：

- 12 家合成供应商覆盖 6 个品类（轴承、电机、阀门、紧固件、密封件、液压油），每个品类 4 家候选；
- 60 条询价，每条询价包含 4 家左右候选报价，共约 240 条记录；
- 可观测字段：品类、规格、数量、地区、要求交期、报价、交期、规格匹配度、供应商评分、按时交付率、是否同区、历史订单数；
- 标签字段：`selected`（隐藏效用 top-1）、`relevance_grade`（3/2/1/0 分级）。隐藏效用权重记录在 meta 文件中，**不写入 CSV**，防止模型侧泄漏；
- 已实现方法为规则加权评分；Learning-to-Rank 为规划中方向，未训练任何线上 LTR 模型。

## 6. 数据清洗与特征分析（Pandas）

目录 `evaluation/analysis/`：

1. `data_cleaning.py`
   - 去除完全重复行；
   - 缺失值：数值列按品类中位数填补，类别列填“未知”；
   - 异常值：按品类计算价格 IQR（Q1−1.5×IQR, Q3+1.5×IQR），超界值截断（winsorize）并标记 `price_outlier`；交期限制在 1–30 天；
   - 派生字段：`quality_score`、`delivery_gap`、`on_time_feasible`、`price_rank_in_inquiry`；
   - 输出 `output/inquiry_samples_cleaned.csv` 与 `output/data_cleaning_report.json`。
2. `feature_analysis.py`
   - 品类统计（均价/中位价/P90、交期、规格匹配度、交期可满足率）、供应商报价与中标率、地区分布、报价分位数；
   - 输出 `feature_report.md`、`feature_summary.json` 与 SVG 图表（各品类均价、供应商中标率）。
3. `evaluation_report.py`
   - 汇总 `evaluation/results/*.json` 为 `experiment_metrics.csv`、`experiment_summary.md` 与对比 SVG。

## 7. 数据质量检查

```powershell
uv run python scripts/check_data_quality.py --strict
```

覆盖：必填字段、空值、重复问题/Query-Document/询价-供应商、标签分布与范围、每条询价恰有一个 `selected=1`、引用完整性（收藏 ID、菜谱向量覆盖）、合成数据声明与标签泄漏字段检查。报告写入 `evaluation/DATA_QUALITY_REPORT.md` 与 `evaluation/results/data_quality.json`。
