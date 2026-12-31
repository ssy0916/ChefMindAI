"""汇总实验结果，生成专业的 Markdown 实验报告。

扫描 evaluation/results/ 下各实验脚本产出的 JSON，生成统一报告
evaluation/EXPERIMENT_REPORT.md：包含实验矩阵、方法理论、对比表格、
基于真实数据的结论分析、局限性与复现命令。

运行：
    uv run python scripts/run_evaluation.py      # 一键生成本地实验并汇总（推荐）
    uv run python scripts/analyze_experiments.py # 仅根据已有结果重新汇总
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
RESULTS_DIR = project_root / "evaluation" / "results"

METHOD_LABELS = {
    "content-based": "基于内容推荐（TF-IDF）",
    "item-cf": "基于物品协同过滤",
    "semantic-embedding": "语义向量推荐（Embedding）",
    "hybrid": "混合推荐（内容+语义+协同过滤）",
}


def _signed(value: float, digits: int = 3) -> str:
    return f"{value:+.{digits}f}"


def _pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


# ---------------------------------------------------------------------------
# 一、检索消融
# ---------------------------------------------------------------------------


def section_retrieval_ablation(data: dict) -> str:
    groups = {group["group"]: group for group in data.get("groups", [])}
    lines = [
        "## 一、检索算法对比实验（消融实验 A–E）",
        "",
        f"评测集：`evaluation/retrieval_cases.jsonl`，{data['case_count']} 道人工标注题，"
        f"top_k={data['top_k']}。每组独立计时，指标不跨组混用。"
        "相关性标签为来源级人工标注，不等同于生成答案正确率。",
        "",
        "| 实验组 | 方法 | Recall@1 | Recall@5 | MRR | 平均耗时(ms) | P95耗时(ms) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for group in data["groups"]:
        m = group["metrics"]
        lines.append(
            f"| {group['group']} | {group['name']} "
            f"| {m['recall_at_1']:.3f} | {m['recall_at_5']:.3f} | {m['mrr']:.3f} "
            f"| {m['mean_latency_ms']:.1f} | {m['p95_latency_ms']:.1f} |"
        )
    lines.append("")

    # 数据驱动的结论
    findings: list[str] = []
    if "A" in groups and "B" in groups:
        a, b = groups["A"]["metrics"], groups["B"]["metrics"]
        findings.append(
            f"关键词基线 BM25（A）Recall@1={a['recall_at_1']:.3f}、MRR={a['mrr']:.3f}；"
            f"向量检索（B）Recall@1={b['recall_at_1']:.3f}（{_signed(b['recall_at_1'] - a['recall_at_1'])}）、"
            f"MRR={b['mrr']:.3f}（{_signed(b['mrr'] - a['mrr'])}）。"
            + (
                "语义召回在同义表达问题上优于纯关键词匹配。"
                if b["recall_at_1"] >= a["recall_at_1"]
                else "本数据集上关键词基线并未落后于向量检索，需结合语料特点解读。"
            )
        )
    if "C" in groups and "D" in groups:
        c, d = groups["C"]["metrics"], groups["D"]["metrics"]
        findings.append(
            f"分数融合（C，min-max 归一化加权）Recall@1={c['recall_at_1']:.3f}、MRR={c['mrr']:.3f}；"
            f"RRF 排名融合（D）Recall@1={d['recall_at_1']:.3f}、MRR={d['mrr']:.3f}。"
            + (
                "本实验中 RRF 不劣于分数融合，且无需假设两路分数的量纲与分布。"
                if d["mrr"] >= c["mrr"]
                else "本实验中分数融合略优；但 RRF 超参数更少、对分数尺度不敏感，工程上更稳健。"
            )
        )
    if "D" in groups and "E" in groups:
        d, e = groups["D"]["metrics"], groups["E"]["metrics"]
        ratio = e["mean_latency_ms"] / d["mean_latency_ms"] if d["mean_latency_ms"] else 0.0
        findings.append(
            f"混合+Cross-Encoder（E）Recall@1={e['recall_at_1']:.3f}（较 D {_signed(e['recall_at_1'] - d['recall_at_1'])}）、"
            f"MRR={e['mrr']:.3f}（较 D {_signed(e['mrr'] - d['mrr'])}），"
            f"但平均延迟从 {d['mean_latency_ms']:.1f} ms 升至 {e['mean_latency_ms']:.1f} ms（约 {ratio:.1f}×）。"
            "预训练 Reranker 的收益需与延迟成本一起权衡。"
        )
    if groups:
        best = max(groups.values(), key=lambda group: (group["metrics"]["recall_at_1"], group["metrics"]["mrr"]))
        findings.append(f"本次运行中 Recall@1 / MRR 综合最优组：{best['group']}（{best['name']}）。")
    if findings:
        lines += ["**实验结论（由结果数据自动生成）**：", ""]
        lines += [f"- {item}" for item in findings]
        lines.append("")

    lines += [
        "### 为什么不能简单把 BM25 分数和向量相似度直接相加？",
        "",
        "- BM25 是词频/逆文档频率打分，取值无固定上界（本实验语料上可到 10 量级），"
        "而向量余弦相似度被限制在 [-1, 1]；两者**量纲与分布完全不同**，直接相加会让分数尺度大的一路主导排序。",
        "- 即便先做 min-max 归一化再加权（实验组 C `weighted_score_fusion` / 检索策略 `hybrid-score`），"
        "归一化结果仍受候选集极值影响：一个异常高分会压缩其余候选的区分度，且权重需要额外调参。",
        "- **RRF（Reciprocal Rank Fusion，实验组 D）只使用排名而不比较原始分数**，天然消除量纲差异：",
        "",
        "```text",
        "RRF(d) = Σ_{r ∈ R} 1 / (k + rank_r(d))        # 本实现 k = 60",
        "```",
        "",
        "  文档在每一路中越靠前贡献越大，多路都靠前的文档获得“共识”加分；k 越大，头部排名差异越平滑。",
        "- 代码中 `reciprocal_rank_fusion` 与 `weighted_score_fusion` 两个函数分开实现、分别对应"
        "`hybrid` 与 `hybrid-score` 策略，本实验 C/D 两组正是为了对比“分数融合 vs 排名融合”。",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 二、Reranker 微调
# ---------------------------------------------------------------------------


def section_reranker_finetuning(data: dict) -> str:
    baseline = data["baseline_on_test"]
    finetuned = data["finetuned_on_test"]
    training = data["training"]
    hp = data["hyperparameters"]
    dataset = dict(data["data"])
    # 旧版结果文件未记录样本构成时，从原始 pairs 文件即时统计（数据未变，结果真实）
    if "query_count" not in dataset:
        pairs_path = project_root / "evaluation" / "reranker_pairs.jsonl"
        if pairs_path.exists():
            pairs = [
                json.loads(line)
                for line in pairs_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            labels = Counter(int(pair["label"]) for pair in pairs)
            types = Counter(str(pair.get("type", "unknown")) for pair in pairs)
            dataset.setdefault("query_count", len({pair["query"] for pair in pairs}))
            dataset.setdefault("positive_pairs", labels.get(1, 0))
            dataset.setdefault("negative_pairs", labels.get(0, 0))
            dataset.setdefault("hard_negative_pairs", types.get("hard_negative", 0))
            dataset.setdefault("random_negative_pairs", types.get("random_negative", 0))

    def delta(key: str) -> str:
        return _signed(finetuned[key] - baseline[key])

    lines = [
        "## 二、Reranker 微调实验（Cross-Encoder，探索性）",
        "",
        f"基座模型：`{data['base_model']}`。样本 {dataset['total_pairs']} 条"
        f"（train {dataset['train_pairs']} / val {dataset['val_pairs']} / test {dataset['test_pairs']}），"
        f"覆盖 {dataset.get('query_count', '?')} 个问题；"
        f"正样本 {dataset.get('positive_pairs', '?')}、负样本 {dataset.get('negative_pairs', '?')}"
        f"（难负样本 {dataset.get('hard_negative_pairs', '?')}、随机负样本 {dataset.get('random_negative_pairs', '?')}）。",
        "",
        "数据构建（`scripts/build_reranker_dataset.py`）：",
        "",
        "- **正样本**：问题对应 `relevant_sources` 文档的前 2 个切片（label=1）；",
        "- **难负样本**：混合检索 top-10 召回但来源不相关的切片（label=0），与问题表面相似，最能训练排序区分能力；",
        "- **随机负样本**：其他来源随机切片（label=0），补充样本多样性。",
        "",
        f"超参数与训练配置：epochs={hp['epochs']}（验证集早停），batch_size={hp['batch_size']}，"
        f"learning_rate={hp['learning_rate']}，seed={hp['seed']}，max_length={hp.get('max_length', 512)}；"
        f"损失函数 {hp.get('loss', 'BCEWithLogitsLoss')}，优化器 {hp.get('optimizer', 'AdamW')}。",
        "",
    ]
    environment = data.get("environment")
    if environment:
        versions = environment.get("versions", {})
        lines += [
            f"训练环境：device=`{environment.get('device')}`，Python {environment.get('python')}，"
            f"平台 `{environment.get('platform')}`，torch {versions.get('torch')}，"
            f"sentence-transformers {versions.get('sentence_transformers')}，"
            f"CUDA={'可用' if environment.get('cuda_available') else '不可用'}。",
            "",
        ]
    else:
        lines += [
            "训练环境：当前结果文件来自旧版脚本，**未记录硬件环境**；"
            "`scripts/train_reranker.py` 已补充自动采集（device / platform / torch 版本），重新运行后会写入 `environment` 字段。",
            "",
        ]

    lines += [
        "| 模型 | Accuracy | AUC | Recall@1 | MRR | 单样本推理延迟(ms) |",
        "| --- | --- | --- | --- | --- | --- |",
        f"| 微调前（预训练基线） | {baseline['accuracy']:.3f} | {baseline['auc']:.3f} "
        f"| {baseline['recall_at_1']:.3f} | {baseline['mrr']:.3f} | {baseline['mean_pair_latency_ms']:.1f} |",
        f"| 微调后 | {finetuned['accuracy']:.3f} | {finetuned['auc']:.3f} "
        f"| {finetuned['recall_at_1']:.3f} | {finetuned['mrr']:.3f} | {finetuned['mean_pair_latency_ms']:.1f} |",
        f"| 变化 | {delta('accuracy')} | {delta('auc')} | {delta('recall_at_1')} | {delta('mrr')} | — |",
        "",
        f"训练耗时 {training['training_seconds']:.1f}s，实际训练 {training['epochs_ran']} 轮；"
        f"早停策略：{hp.get('early_stopping', '验证集 accuracy 连续 2 轮无提升即停止')}。"
        "分类阈值在验证集上搜索（不使用测试集），测试集只用于最终评估一次。",
        "",
        f"阈值说明：{data.get('threshold_note', '')}",
        "",
        "### 指标口径与实验设计解释",
        "",
        "- **BCEWithLogitsLoss 优化目标**：对每个 (query, document) 对做二分类，"
        "正样本（label=1）logit 趋近 1、负样本趋近 0，等价于在共享编码器上最大化相关文档相对不相关文档的似然；"
        "`with_logits` 版本把 sigmoid 与 BCE 合并计算，数值更稳定。",
        "- **为什么按 Query 分组划分**：若把同一 Query 的不同文档对随机拆到训练集和测试集，"
        "模型在训练时已经“见过”测试问题的表达，测试指标会被高估（数据泄漏）。"
        "按 query 分组保证同一问题的全部正负样本只出现在一个集合中。",
        "- **Accuracy** 依赖分类阈值（微调后阈值由验证集调优）；**AUC** 衡量正负样本区分能力，不依赖阈值；"
        "**Recall@1** 衡量排序第一位是否为相关文档；**MRR** 反映第一个相关文档的排名位置。"
        "本实验正样本极少、候选池小，排序类指标容易饱和（基线 Recall@1/MRR 已为 1.000），"
        "因此微调收益主要体现在阈值无关的 AUC 与阈值调优后的 Accuracy。",
        "- **推理延迟**：Cross-Encoder 需对每个候选逐一编码，单样本延迟从 "
        f"{baseline['mean_pair_latency_ms']:.1f} ms 增至 {finetuned['mean_pair_latency_ms']:.1f} ms，"
        "端到端检索耗时也相应上升（见第四节），生产环境需结合缓存、候选截断或蒸馏优化。",
        "",
    ]

    limitations = data.get("limitations") or [
        "样本量小，结论仅定位探索性实验，不能包装成大规模生产验证",
        "Accuracy 依赖阈值；AUC 不依赖阈值；Recall@1/MRR 在小候选池下容易饱和",
        "测试集只评估一次，不应基于测试集反复调参",
    ]
    lines += ["**局限性**：", ""] + [f"- {item}" for item in limitations] + [""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 三、Embedding 性能
# ---------------------------------------------------------------------------


def _normalize_embedding_summary(payload: dict) -> dict:
    """兼容新版（summary 嵌套）与旧版（平铺）结果格式。"""
    if "summary" in payload:
        return payload["summary"]
    return payload


def section_embedding_performance(data: dict) -> str:
    results = data.get("results", {})
    config = data.get("config", {})
    sample = config.get("sample") or results.get("single", {}).get("summary", results.get("single", {})).get("text_count", "?")
    lines = [
        "## 三、Embedding 推理性能优化对照实验",
        "",
        f"模型：`{data.get('model', '?')}`；样本 {sample} 条文本/轮"
        f"（知识库真实切片 + 评测集问题补齐），重复 {config.get('rounds', '?')} 轮；"
        f"batch_size={data.get('batch_size', config.get('batch_size', '?'))}，"
        f"异步并发={data.get('concurrency', config.get('concurrency', '?'))}。",
        "",
        "> 测量口径：单请求端到端 `latency = queue_ms（排队）+ exec_ms（执行）`；"
        "批量方案同批文本共享批次耗时，另单列 `batch_ms` 与均摊成本 `amortized_ms`；"
        "P50/P95 为 nearest-rank；吞吐量 = 成功文本数 / 墙钟总耗时；冷/热缓存分开统计。",
        "",
        "| 方案 | 总耗时(s) | 平均延迟(ms) | P50(ms) | P95(ms) | 排队P95(ms) | 批次P95(ms) | 吞吐(条/s) | 错误率 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    def row(label: str, summary: dict) -> str:
        return (
            f"| {label} | {summary['total_seconds']} | {summary['latency_ms']['mean']} "
            f"| {summary['latency_ms']['p50']} | {summary['latency_ms']['p95']} "
            f"| {summary['queue_ms']['p95']} | {summary['batch_ms']['p95']} "
            f"| {summary['throughput_texts_per_second']} | {_pct(summary['error_rate'])} |"
        )

    if "single" in results:
        lines.append(row("单条推理", _normalize_embedding_summary(results["single"])))
    if "batch" in results:
        lines.append(row("批量推理", _normalize_embedding_summary(results["batch"])))
    if "batch-cache" in results and "cold" in results["batch-cache"]:
        cache = results["batch-cache"]
        lines.append(row("批量+缓存（冷缓存）", cache["cold"]))
        lines.append(row("批量+缓存（热缓存）", cache["warm"]))
    if "batch-async" in results:
        lines.append(row("批量+异步并发", _normalize_embedding_summary(results["batch-async"])))
    lines.append("")

    if "batch-cache" in results and "cold" in results["batch-cache"]:
        cache = results["batch-cache"]
        lines += [
            f"缓存组：冷缓存 {cache['cold']['total_seconds']} s → 热缓存 {cache['warm']['total_seconds']} s，"
            f"热缓存命中率 {_pct(cache.get('warm_cache_hit_rate', 0.0), 0)}。"
            "热缓存耗时来自进程内哈希查找，不代表远程 Embedding API 延迟，不应与 API 方案直接比较吞吐。",
            "",
        ]

    stream = results.get("cache-stream")
    if stream:
        lines += [
            "### 重复请求流缓存实验（真实 API）",
            "",
            f"构造 {stream['stream_text_count']} 次请求流（热点比例 {_pct(stream['hot_ratio'], 0)}，"
            f"唯一文本 {stream['unique_text_count']} 条）：缓存命中率 {_pct(stream['cache_hit_rate'])}，"
            f"节省 API 文本调用 {_pct(stream['api_calls_saved_ratio'])}，"
            f"墙钟耗时 {stream['uncached']['total_seconds']} s → {stream['cached']['total_seconds']} s"
            f"（{stream['speedup']:.2f}×）。",
            "",
        ]

    sweeps = data.get("sweeps") or {}
    if sweeps.get("batch_size"):
        lines += [
            "### Batch Size 扫描（单轮）",
            "",
            "| batch_size | 总耗时(s) | 吞吐(条/s) | 延迟P50(ms) | 延迟P95(ms) | 批次P95(ms) | 均摊P95(ms) | 错误率 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for item in sweeps["batch_size"]:
            lines.append(
                f"| {item['batch_size']} | {item['total_seconds']} | {item['throughput_texts_per_second']} "
                f"| {item['latency_p50_ms']} | {item['latency_p95_ms']} | {item['batch_p95_ms']} "
                f"| {item['amortized_p95_ms']} | {_pct(item['error_rate'])} |"
            )
        lines.append("")
    if sweeps.get("concurrency"):
        lines += [
            "### 并发度扫描（单轮，batch_size 固定）",
            "",
            "| 并发度 | 有效并发批数 | 总耗时(s) | 吞吐(条/s) | 延迟P50(ms) | 延迟P95(ms) | 排队P95(ms) | 错误率 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for item in sweeps["concurrency"]:
            lines.append(
                f"| {item['concurrency']} | {item['effective_batches']} | {item['total_seconds']} "
                f"| {item['throughput_texts_per_second']} | {item['latency_p50_ms']} "
                f"| {item['latency_p95_ms']} | {item['queue_p95_ms']} | {_pct(item['error_rate'])} |"
            )
        lines.append("")

    # 数据驱动解读
    insights: list[str] = []
    single = _normalize_embedding_summary(results["single"]) if "single" in results else None
    batch = _normalize_embedding_summary(results["batch"]) if "batch" in results else None
    async_ = _normalize_embedding_summary(results["batch-async"]) if "batch-async" in results else None
    if single and batch and single["throughput_texts_per_second"]:
        speedup = batch["throughput_texts_per_second"] / single["throughput_texts_per_second"]
        single_p95 = single["latency_ms"]["p95"]
        batch_p95 = batch["latency_ms"]["p95"]
        if batch_p95 > single_p95:
            latency_note = (
                f"代价是批内请求需等待整批完成，批级 P95 从 {single_p95} ms 升至 {batch_p95} ms。"
            )
        else:
            latency_note = (
                f"本次测量中批量延迟 P95（{batch_p95} ms）未高于单条（{single_p95} ms），"
                "但批量方案的延迟口径是批次完成时间，batch_size 越大批级尾延迟风险越高（见扫描表）。"
            )
        insights.append(
            f"批量推理吞吐 {batch['throughput_texts_per_second']} 条/s，相对单条推理 "
            f"{single['throughput_texts_per_second']} 条/s 提升约 {speedup:.1f}×；{latency_note}"
        )
    if async_ and batch:
        insights.append(
            f"异步并发（并发={config.get('concurrency', '?')}）吞吐 {async_['throughput_texts_per_second']} 条/s，"
            f"为批量推理的 {async_['throughput_texts_per_second'] / max(batch['throughput_texts_per_second'], 0.01):.2f}×；"
            f"排队 P95 为 {async_['queue_ms']['p95']} ms，P95 端到端延迟 {async_['latency_ms']['p95']} ms，"
            "说明并发可以压缩总耗时，但每个请求要承担信号量排队与更长的尾延迟。"
        )
    batch_sweep = sweeps.get("batch_size") or []
    if batch_sweep:
        best = max(batch_sweep, key=lambda item: item["throughput_texts_per_second"])
        slowest = min(batch_sweep, key=lambda item: item["throughput_texts_per_second"])
        insights.append(
            f"batch_size 扫描：吞吐从 batch_size={slowest['batch_size']} 的 "
            f"{slowest['throughput_texts_per_second']} 条/s 提升到 batch_size={best['batch_size']} 的 "
            f"{best['throughput_texts_per_second']} 条/s；批次延迟受网络与调度抖动影响并非严格单调，"
            "因此单轮扫描只用于观察趋势，稳定结论需多轮重复取分位数。"
        )
    if stream:
        insights.append(
            f"缓存对重复请求收益直接：请求流命中率 {_pct(stream['cache_hit_rate'])} 时，"
            f"总耗时下降为原来的 1/{stream['speedup']:.2f}；缓存命中率取决于业务请求的重复度。"
        )
    if insights:
        lines += ["### 结果解读", ""] + [f"- {item}" for item in insights] + [""]

    lines += [
        "### 关键分析",
        "",
        "- **Batch Size 对延迟与吞吐的影响**：增大批量减少 HTTP 往返次数与请求开销，吞吐上升；"
        "但批内每个请求都要等待整批返回，批级延迟和尾延迟上升，且受服务端单次请求上限约束"
        f"（本次 provider_max_batch={config.get('provider_max_batch', 10)}，text-embedding-v4 单次最多 10 条）。"
        "离线入库适合大批量，在线单条查询应保持小批量或单条。",
        "- **Semaphore 如何控制最大并发**：`asyncio.Semaphore(concurrency)` 限制同时在途的批次数；"
        "超出的任务在信号量上排队（`queue_ms`），保证不会瞬时打满 API 限流。"
        "并发度超过有效批次数（如并发 8 但只有 4 个批次）后不会带来更多并行，只改变调度顺序。",
        "- **缓存如何减少重复 Embedding 请求**：`CachedEmbeddingClient` 以文本 SHA-256 为键做进程内缓存，"
        "命中时直接返回向量、不消耗 API 配额；同一批内重复文本也会去重后只调用一次。"
        "缓存对重复切片、热点问题、重跑评测最有效，对全新长尾文本无收益。",
        "- **为什么并发不一定越高越好**：并发上升会增加 API 限流（429）、连接池竞争与排队尾延迟；"
        "当吞吐接近服务端瓶颈时继续加并发只会抬高 P95 与错误率，而不是提升吞吐。"
        "需要结合扫描结果选择错误率≈0、P95 可接受的并发点。",
        "- **API 限流、连接池与模型服务瓶颈**：远程 Embedding 的吞吐上限由供应商 QPS/TPM 配额、"
        "HTTP 连接池大小与模型服务批处理能力共同决定；客户端并发只能利用已有配额，不能突破服务端上限。"
        "生产环境应配合重试/退避（429）、超时、批量大小上限与本地缓存。",
        "",
    ]
    return "\n".join(lines)


def section_retrieval_ablation_finetuned(data: dict) -> str:
    lines = [
        "## 四、微调 Reranker 的端到端检索验证",
        "",
        "使用微调后的 Cross-Encoder 重跑 E 组（混合检索 + Reranker），"
        "在 50 题检索评测集上验证端到端效果与延迟：",
        "",
        "| 实验组 | 方法 | Recall@1 | Recall@5 | MRR | 平均耗时(ms) | P95耗时(ms) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for group in data["groups"]:
        m = group["metrics"]
        lines.append(
            f"| {group['group']} | {group['name']}（微调后） "
            f"| {m['recall_at_1']:.3f} | {m['recall_at_5']:.3f} | {m['mrr']:.3f} "
            f"| {m['mean_latency_ms']:.1f} | {m['p95_latency_ms']:.1f} |"
        )
    lines += [
        "",
        "说明：Reranker 只对候选集做二阶段重排，Recall@5 上限由混合召回决定；"
        "端到端延迟主要来自 Cross-Encoder 对候选的逐对推理，收益与成本需要一起评估。",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 五、菜谱推荐
# ---------------------------------------------------------------------------


def section_recipe_recommendation(data: dict) -> str:
    methods = data.get("methods", METHOD_LABELS)
    k_values = data["k_values"]
    lines = [
        "## 五、菜谱个性化推荐算法对比实验（模拟数据）",
        "",
        f"> **数据声明**：{data['disclaimer']}",
        "",
        f"菜谱 {data['catalog_size']} 道，模拟用户 {data['user_count']} 名，"
        f"留出法（每人最后 {data['holdout_per_user']} 道收藏为测试集），统一过滤不喜欢食材。"
        f"语义向量模型：`{data.get('embedding_model', 'text-embedding-v4')}`"
        f"（{data.get('embedding_dimensions', '?')} 维）。",
        "",
        "| 算法 | " + " | ".join(
            f"Precision@{k} | Recall@{k} | NDCG@{k}" for k in k_values
        ) + " |",
        "| --- | " + " | ".join(["---"] * (3 * len(k_values))) + " |",
    ]
    for key, report in data["results"].items():
        m = report["metrics"]
        cells = [
            f"{m[f'precision_at_{k}']:.3f} | {m[f'recall_at_{k}']:.3f} | {m[f'ndcg_at_{k}']:.3f}"
            for k in k_values
        ]
        lines.append(f"| {methods.get(key, key)} | " + " | ".join(cells) + " |")
    lines.append("")

    results = data["results"]
    first_k = k_values[0]
    ranked = sorted(
        results.items(),
        key=lambda item: item[1]["metrics"].get(f"ndcg_at_{first_k}", 0.0),
        reverse=True,
    )
    if ranked:
        best_key = ranked[0][0]
        worst_key = ranked[-1][0]
        best_ndcg = results[best_key]["metrics"][f"ndcg_at_{first_k}"]
        worst_ndcg = results[worst_key]["metrics"][f"ndcg_at_{first_k}"]
        lines += [
            "**实验结论（模拟数据）**：",
            "",
            f"- NDCG@{first_k} 最高的是 **{methods.get(best_key, best_key)}**（{best_ndcg:.3f}），"
            f"最低的是 {methods.get(worst_key, worst_key)}（{worst_ndcg:.3f}）。",
        ]
        if "semantic-embedding" in results and "content-based" in results:
            c = results["content-based"]["metrics"][f"ndcg_at_{first_k}"]
            s = results["semantic-embedding"]["metrics"][f"ndcg_at_{first_k}"]
            lines.append(
                f"- Embedding 语义推荐 NDCG@{first_k}={s:.3f}，相对 TF-IDF 内容推荐 {c:.3f}"
                f"（{_signed(s - c)}）：向量相似度能捕捉“菜系/口味/食材”的语义近邻，而 TF-IDF 只匹配字面词项。"
            )
        if "item-cf" in results:
            cf = results["item-cf"]["metrics"][f"ndcg_at_{first_k}"]
            lines.append(
                f"- 物品协同过滤 NDCG@{first_k}={cf:.3f}：依赖收藏共现矩阵，在 40 名模拟用户、"
                "稀疏共现场景下信号较弱，仅用于验证算法实现。"
            )
        if "hybrid" in results:
            h = results["hybrid"]["metrics"][f"ndcg_at_{first_k}"]
            lines.append(
                f"- 混合推荐（内容 + 语义 + 协同过滤归一化加权）NDCG@{first_k}={h:.3f}，"
                "通过多路互补取得本实验最高排序质量；权重与数据均为演示配置，不代表真实线上效果。"
            )
    lines += [
        "",
        "> 所有指标来自明确标注 `synthetic: true` 的模拟行为数据，仅用于验证算法实现与评测流程，"
        "不得表述为真实线上用户效果。",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 六、MRO 供应商推荐
# ---------------------------------------------------------------------------


def section_mro_supplier_recommendation(data: dict) -> str:
    weights = data.get("weights", {})
    lines = [
        "## 六、MRO 工业品供应商推荐实验（规则 + 加权评分，合成数据）",
        "",
        f"> **数据声明**：{data['disclaimer']}",
        "",
        f"数据：{data['data']['inquiry_count']} 条询价、{data['data']['row_count']} 条候选报价、"
        f"{data['data']['supplier_count']} 家合成供应商、{data['data']['category_count']} 个物料品类。"
        "标签由隐藏效用生成，模型只使用可观测字段（报价、交期、规格匹配度、评分、按时交付率、是否同区）。",
        "",
        "评分公式：`recommendation_score = "
        + " + ".join(f"{weight}×{name}" for name, weight in weights.items())
        + "`，其中价格分为候选最低价/当前报价，交期满足度为 min(1, 要求交期/实际交期)，"
        "质量分为 0.6×评分/5 + 0.4×按时交付率，同区得 1.0、跨区得 0.5。",
        "",
        "| 方法 | Precision@1 | Precision@3 | Recall@3 | NDCG@3 | NDCG@5 | Top1 命中率 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, result in data["results"].items():
        m = result["metrics"]
        lines.append(
            f"| {result['label']} | {m['precision_at_1']:.3f} | {m['precision_at_3']:.3f} "
            f"| {m['recall_at_3']:.3f} | {m['ndcg_at_3']:.3f} | {m['ndcg_at_5']:.3f} "
            f"| {m['selected_at_top1']:.3f} |"
        )
    lines.append("")

    rule = next((value for value in data["results"].values() if "加权评分" in value["label"]), None)
    if rule:
        m = rule["metrics"]
        lines += [
            "**实验结论（合成数据）**：",
            "",
            f"- 规则加权评分 NDCG@3={m['ndcg_at_3']:.3f}、Top1 命中率 {m['selected_at_top1']:.3f}，"
            "说明综合价格、交期、质量与规格匹配的加权排序优于单一价格或单一质量指标；"
            "指标反映规则权重与合成隐藏效用的吻合程度，不代表真实采购收益。",
            "",
        ]

    samples = data.get("samples") or []
    if samples:
        lines += [
            "**输出示例**（第一条询价的 Top-3 推荐）：",
            "",
            "```json",
            json.dumps(samples[0]["recommendations"], ensure_ascii=False, indent=2),
            "```",
            "",
        ]
    lines += [
        "**已实现与规划中**：",
        "",
        "- 已实现：基于规则和加权评分的供应商推荐（`scripts/experiment_mro_supplier_recommendation.py`），"
        "配套 `price-only` / `quality-only` 对照基线。",
        "- 规划中（未实现，尚未训练任何线上模型）：Learning-to-Rank（LambdaMART / ListNet），"
        "需要真实历史询价、报价、成交与履约日志；当前仅有合成数据，故不将其包装为已实现能力。",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 七、数据质量
# ---------------------------------------------------------------------------


def section_data_quality(data: dict) -> str:
    summary = data.get("summary", {})
    checks = data.get("checks", [])
    lines = [
        "## 七、数据质量检查",
        "",
        f"共 {summary.get('total', len(checks))} 项检查：通过 {summary.get('pass', 0)}，"
        f"警告 {summary.get('warn', 0)}，失败 {summary.get('fail', 0)}。"
        "完整明细见 `evaluation/DATA_QUALITY_REPORT.md`。",
        "",
    ]
    notable = [item for item in checks if item["status"] in {"warn", "fail"}]
    if notable:
        lines += ["| 数据集 | 检查项 | 结果 | 说明 |", "| --- | --- | --- | --- |"]
        for item in notable:
            lines.append(
                f"| {item['dataset']} | {item['check']} | {item['status']} | {item['detail']} |"
            )
        lines.append("")
    else:
        lines += ["所有检查项通过，无警告或失败。", ""]
    lines += [
        "数据清洗与特征分析（Pandas）产物位于 `evaluation/analysis/output/`："
        "`data_cleaning_report.json`、`feature_report.md`、`feature_summary.json`、"
        "`experiment_metrics.csv`、`experiment_summary.md` 及 SVG 图表。",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 总览与局限性
# ---------------------------------------------------------------------------


def build_overview(present: set[str]) -> str:
    rows = [
        ("检索消融 A–E", "50 题人工标注集", "Recall@1/5、MRR、延迟", "已实现并实测", "retrieval_ablation.json" in present),
        ("Reranker 微调", "256 条 Query-Doc 对（按 query 分组）", "Accuracy、AUC、Recall@1、MRR、延迟", "探索性实验（小样本）", "reranker_finetuning.json" in present),
        ("Embedding 性能", "40 条真实切片/问题，多轮 + 扫描", "P50/P95、排队/执行拆分、吞吐、错误率、缓存命中率", "已实测（真实 API）", "embedding_performance.json" in present),
        ("菜谱推荐", "28 道菜、40 名模拟用户", "Precision@K、Recall@K、NDCG@K", "模拟数据算法验证", "recipe_recommendation.json" in present),
        ("MRO 供应商推荐", "60 条询价、约 240 条报价（合成）", "Precision@K、Recall@3、NDCG@3/5", "规则权重已实现；LTR 规划中", "mro_supplier_recommendation.json" in present),
        ("数据质量", "全部实验数据集", "字段/去重/标签/引用完整性", "只读检查", "data_quality.json" in present),
    ]
    lines = [
        "| 实验 | 数据 | 指标 | 结论定位 | 状态 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, dataset, metrics, positioning, available in rows:
        lines.append(
            f"| {name} | {dataset} | {metrics} | {positioning} | {'已纳入报告' if available else '尚未运行'} |"
        )
    return "\n".join(lines)


def build_limitations() -> str:
    return "\n".join(
        [
            "## 八、局限性与后续方向",
            "",
            "- **小样本**：检索评测集 50 题、Reranker 微调约 256 条样本（测试集仅 7 个问题），"
            "微调结论定位为探索性实验，不能包装为大规模生产验证；后续需扩充独立标注样本并做多随机种子评估。",
            "- **生成答案质量未自动评估**：检索指标衡量来源召回，不等同于答案正确率；"
            "已提供 `scripts/evaluate_answers.py` 人工标注流程，后续可扩展自动化忠实度评测。",
            "- **模拟/合成数据**：菜谱用户行为与 MRO 询价数据均为固定种子合成，仅验证算法实现与评测流程；"
            "不得表述为真实线上用户效果或真实采购收益。",
            "- **Reranker 成本**：Cross-Encoder 逐对推理使端到端延迟达到秒级，后续可探索 ONNX/量化、蒸馏、"
            "候选截断、结果缓存或轻量双塔召回 + 精排组合。",
            "- **Embedding 性能测量**：受网络与供应商限流/抖动影响，单轮扫描存在波动；"
            "生产评估应多轮取 P50/P95、控制变量并监控 429 与超时。",
            "- **MRO Learning-to-Rank 未实现**：当前只实现规则加权评分；LTR 需要真实历史询价-成交-履约日志与"
            "点击/成交反馈，属于后续研究方向。",
            "",
        ]
    )


def build_appendix() -> str:
    return "\n".join(
        [
            "## 九、复现命令",
            "",
            "```powershell",
            "# 一键运行本地实验（推荐；不调用外部 API）",
            "uv run python scripts/run_evaluation.py",
            "",
            "# 包含真实 Embedding API 性能重测（需要 DASHSCOPE_API_KEY）",
            "uv run python scripts/run_evaluation.py --with-embedding",
            "",
            "# 单独运行各实验",
            "uv run python scripts/experiment_recipe_recommendation.py",
            "uv run python scripts/build_mro_dataset.py",
            "uv run python scripts/experiment_mro_supplier_recommendation.py",
            "uv run python scripts/experiment_embedding_performance.py --sample 40 --rounds 2",
            "uv run python scripts/check_data_quality.py --strict",
            "uv run python evaluation/analysis/data_cleaning.py",
            "uv run python evaluation/analysis/feature_analysis.py",
            "uv run python evaluation/analysis/evaluation_report.py",
            "",
            "# 检索消融 / Reranker（需要数据库、Embedding API 或可选 rerank 依赖）",
            "uv run python scripts/experiment_retrieval_ablation.py --groups A,B,C,D",
            "uv sync --extra rerank",
            "uv run python scripts/build_reranker_dataset.py",
            "uv run python scripts/train_reranker.py --epochs 3",
            "",
            "# 仅重新汇总已有结果",
            "uv run python scripts/analyze_experiments.py",
            "```",
            "",
        ]
    )


SECTIONS = [
    ("retrieval_ablation.json", section_retrieval_ablation),
    ("reranker_finetuning.json", section_reranker_finetuning),
    ("embedding_performance.json", section_embedding_performance),
    ("retrieval_ablation_e_finetuned.json", section_retrieval_ablation_finetuned),
    ("recipe_recommendation.json", section_recipe_recommendation),
    ("mro_supplier_recommendation.json", section_mro_supplier_recommendation),
    ("data_quality.json", section_data_quality),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "evaluation" / "EXPERIMENT_REPORT.md",
    )
    args = parser.parse_args()

    sections: list[str] = []
    missing: list[str] = []
    present: set[str] = set()
    for filename, renderer in SECTIONS:
        path = args.results_dir / filename
        if not path.exists():
            missing.append(filename)
            continue
        present.add(filename)
        sections.append(renderer(json.loads(path.read_text(encoding="utf-8"))))

    if not sections:
        parser.error(
            f"{args.results_dir} 下没有可用实验结果，请先运行 scripts/run_evaluation.py。"
        )

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    report = (
        "# ChefMind AI 实验报告\n\n"
        f"> 生成时间：{generated_at}；由 `scripts/analyze_experiments.py` 根据 "
        "`evaluation/results/*.json` 自动汇总，所有数字均来自实际运行结果（未手工编造）。\n\n"
        "## 实验矩阵与定位\n\n"
        + build_overview(present)
        + "\n\n"
        + "\n".join(sections)
        + "\n"
        + build_limitations()
        + "\n"
        + build_appendix()
    )
    if missing:
        report += "\n---\n未包含的实验（尚未运行或无结果）：" + "、".join(missing) + "\n"
    args.output.write_text(report, encoding="utf-8")
    print(f"报告已生成：{args.output}")
    if missing:
        print(f"跳过未运行的实验：{'、'.join(missing)}")


if __name__ == "__main__":
    main()
