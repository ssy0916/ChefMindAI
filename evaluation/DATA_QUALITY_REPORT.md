# 数据质量检查报告

本报告由 `scripts/check_data_quality.py` 生成，仅做只读检查，不修改原始数据。

检查项共 26 项：通过 24，警告 2，失败 0。

| 数据集 | 检查项 | 结果 | 说明 |
| --- | --- | --- | --- |
| retrieval_cases | 样本量 | pass | 50 条问题 |
| retrieval_cases | 必填字段（question / relevant_sources） | pass | 全部非空 |
| retrieval_cases | 问题去重 | pass | 无重复问题 |
| retrieval_cases | 来源标签分布 | pass | 涉及 3 个来源；平均每题 1.06 个相关来源 |
| reranker_pairs | 样本量 | pass | 256 条 Query-Document 样本 |
| reranker_pairs | 正负样本 | pass | 正样本 106，负样本 150 |
| reranker_pairs | 样本类型 | pass | {'positive': 106, 'hard_negative': 100, 'random_negative': 50} |
| reranker_pairs | 空文本 | pass | 无空文本 |
| reranker_pairs | Query-Document 去重 | warn | 15 条重复 |
| reranker_pairs | 数据量提示 | warn | 256 条，微调结论仅定位探索性实验 |
| recommendation | 菜谱目录 | pass | 28 道菜 |
| recommendation | 菜谱 ID 唯一性 | pass | 全部唯一 |
| recommendation | 模拟数据声明 | pass | synthetic=True |
| recommendation | 收藏/浏览引用完整性 | pass | 全部引用有效菜谱 |
| recommendation | 用户收藏去重 | pass | 无重复收藏 |
| recommendation | 菜谱向量覆盖与维度 | pass | 模型 text-embedding-v4，缺失 0 道；维度 [1024] |
| mro_inquiry_samples | 样本量 | pass | 241 条报价记录 |
| mro_inquiry_samples | 合成数据声明 | pass | meta.synthetic=True |
| mro_inquiry_samples | 字段完整性 | pass | 所需字段齐全 |
| mro_inquiry_samples | 空值 | pass | 无空值 |
| mro_inquiry_samples | 询价-供应商唯一性 | pass | 无重复记录 |
| mro_inquiry_samples | 每条询价恰有一个 selected=1 | pass | 60 条询价均满足 |
| mro_inquiry_samples | 相关性等级范围 [0,3] | pass | 全部在范围内 |
| mro_inquiry_samples | 价格为正 | pass | 全部为正 |
| mro_inquiry_samples | 标签泄漏字段检查 | pass | CSV 不含 hidden_utility 列 |
| cleaned_inquiry_samples | 清洗输出存在 | pass | 241 行 |

## 数据清洗与切片说明

- **文档切片**：`services.knowledge_base.split_text` 按 Markdown 标题切段，段落超长时固定窗口 500 字符、80 字符重叠；无标题文本直接固定窗口切分。
- **词项**：中文连续文本同时生成 unigram 与 bigram，英文/数字按词切分，用于 BM25 倒排索引。
- **MRO 数据清洗**：见 `evaluation/analysis/data_cleaning.py`（去重、分层中位数填补、按品类 IQR 截断价格异常）。
- **评测数据**：`retrieval_cases.jsonl` 为人工标注题；`reranker_pairs.jsonl` 由脚本从知识库切片构建。
- **合成数据声明**：推荐行为数据与 MRO 询价数据均显式标注 `synthetic: true`，不可表述为真实线上数据。
