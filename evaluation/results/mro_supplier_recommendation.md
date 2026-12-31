# MRO 供应商推荐实验（规则 + 加权评分）

> **数据声明**：本数据集由固定种子脚本合成，仅用于 MRO 供应商推荐算法与评测流程演示，不代表任何真实企业、真实供应商或真实成交记录。

数据：60 条询价，241 条候选报价，12 家合成供应商。相关性标签由隐藏效用生成，模型只使用可观测字段（报价/交期/匹配度/评分/履约/区域）。

评分公式：`recommendation_score = 0.3×price + 0.25×delivery + 0.25×quality + 0.15×spec_match + 0.05×same_region`

| 方法 | Precision@1 | Precision@3 | Recall@3 | NDCG@3 | NDCG@5 | Top1 命中率 |
| --- | --- | --- | --- | --- | --- | --- |
| 规则 + 加权评分（本实验实现） | 0.883 | 0.589 | 0.883 | 0.860 | 0.911 | 0.717 |
| 仅按最低价排序（基线） | 0.483 | 0.444 | 0.667 | 0.596 | 0.745 | 0.317 |
| 仅按质量分排序（基线） | 0.683 | 0.561 | 0.842 | 0.712 | 0.799 | 0.283 |

## 输出示例

```json
[
  {
    "supplier_id": 112,
    "price": 167.65,
    "delivery_days": 6,
    "match_score": 0.798,
    "recommendation_score": 0.9163
  },
  {
    "supplier_id": 111,
    "price": 173.3,
    "delivery_days": 7,
    "match_score": 0.888,
    "recommendation_score": 0.9112
  },
  {
    "supplier_id": 108,
    "price": 163.5,
    "delivery_days": 8,
    "match_score": 0.766,
    "recommendation_score": 0.8827
  }
]
```

## 已实现与规划中

- **已实现**：`rule-weighted`（规则 + 加权评分）及 `price-only` / `quality-only` 对照基线。
- **规划中（未实现）**：Learning-to-Rank（LambdaMART / ListNet）。需要真实历史询价、报价、成交与履约日志，当前数据集为合成数据，不训练线上排序模型，也不将规则打分称为 LTR。
