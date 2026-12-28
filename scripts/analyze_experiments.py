"""汇总实验结果，生成 Markdown 分析报告。

扫描 evaluation/results/ 下各实验脚本产出的 JSON，生成统一的分析报告
evaluation/EXPERIMENT_REPORT.md，包含对比表格与结论模板。

运行：
    uv run python scripts/analyze_experiments.py
"""

import argparse
import json
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
RESULTS_DIR = project_root / "evaluation" / "results"


def section_retrieval_ablation(data: dict) -> str:
    lines = [
        "## 一、检索算法对比实验",
        "",
        f"评测集：{data['case_count']} 道人工标注题，top_k={data['top_k']}。"
        "每组实验独立测量，指标不跨组混用。",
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
    lines += [
        "",
        "**分析模板**（根据实际数据填写）：",
        "",
        "- BM25 关键词基线的 Recall@1 明显低于向量检索，说明纯关键词匹配在同义表达上的局限。",
        "- 混合检索相比单向量检索的提升 / 持平情况，以及分数融合与 RRF 排名融合的差异。",
        "- Reranker 二阶段排序对 Recall@1 / MRR 的贡献，及其引入的额外延迟是否可接受。",
        "- BM25 延迟最低（毫秒级），向量与混合检索的延迟主要来自 Embedding API 调用。",
        "",
    ]
    return "\n".join(lines)


def section_reranker_finetuning(data: dict) -> str:
    baseline = data["baseline_on_test"]
    finetuned = data["finetuned_on_test"]
    training = data["training"]
    hp = data["hyperparameters"]

    def delta(key: str) -> str:
        change = finetuned[key] - baseline[key]
        return f"{change:+.3f}"

    lines = [
        "## 二、Reranker 微调实验",
        "",
        f"基座模型：`{data['base_model']}`；样本 {data['data']['total_pairs']} 条"
        f"（train {data['data']['train_pairs']} / val {data['data']['val_pairs']} "
        f"/ test {data['data']['test_pairs']}），按 query 分组划分防止数据泄漏。",
        "",
        f"超参数：epochs={hp['epochs']}（早停），batch_size={hp['batch_size']}，"
        f"lr={hp['learning_rate']}；损失函数 BCEWithLogitsLoss，优化器 AdamW。",
        "",
        "| 模型 | Accuracy | AUC | Recall@1 | MRR | 单样本推理延迟(ms) |",
        "| --- | --- | --- | --- | --- | --- |",
        f"| 微调前（预训练基线） | {baseline['accuracy']:.3f} "
        f"| {baseline['auc']:.3f} "
        f"| {baseline['recall_at_1']:.3f} | {baseline['mrr']:.3f} "
        f"| {baseline['mean_pair_latency_ms']:.1f} |",
        f"| 微调后 | {finetuned['accuracy']:.3f} "
        f"| {finetuned['auc']:.3f} "
        f"| {finetuned['recall_at_1']:.3f} | {finetuned['mrr']:.3f} "
        f"| {finetuned['mean_pair_latency_ms']:.1f} |",
        f"| 变化 | {delta('accuracy')} | {delta('auc')} | {delta('recall_at_1')} | {delta('mrr')} | — |",
        "",
        f"训练耗时 {training['training_seconds']:.1f}s，实际训练 "
        f"{training['epochs_ran']} 轮（早停策略：验证集 accuracy 连续 2 轮无提升即停止）。",
        "测试集仅用于最终评估，未参与调参。",
        "",
        "**分析模板**：",
        "",
        "- 微调后 Accuracy / MRR 的变化幅度，是否符合探索性实验的预期。",
        "- 样本量较小（<300），结论定位为探索性实验；正式结论需扩充独立标注样本。",
        "- 过拟合控制手段：按 query 分组划分、验证集早停、测试集只评估一次。",
        "",
    ]
    return "\n".join(lines)


def section_embedding_performance(data: dict) -> str:
    names = {
        "single": "单条推理",
        "batch": "批量推理",
        "batch-cache": "批量+缓存（预热后）",
        "batch-async": "批量+异步并发",
    }
    lines = [
        "## 三、Embedding 推理性能优化对照实验",
        "",
        f"模型：{data['model']}；样本 {data['results'].get('single', {}).get('text_count', '?')} 条知识库切片；"
        f"batch_size={data['batch_size']}，异步并发={data['concurrency']}。",
        "",
        "| 方案 | 总耗时(s) | 平均每条(ms) | P95每条(ms) | 吞吐量(条/s) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for key, metrics in data["results"].items():
        lines.append(
            f"| {names.get(key, key)} | {metrics['total_seconds']} "
            f"| {metrics['mean_per_text_ms']} | {metrics['p95_per_text_ms']} "
            f"| {metrics['throughput_per_second']} |"
        )
    if "single" in data["results"] and "batch" in data["results"]:
        speedup = (
            data["results"]["batch"]["throughput_per_second"]
            / data["results"]["single"]["throughput_per_second"]
        )
        lines += ["", f"批量推理相对单条推理的吞吐量提升约 **{speedup:.1f}x**。"]
    lines += [
        "",
        "**分析模板**：",
        "",
        "- 批量推理通过减少 HTTP 往返次数降低总开销，吞吐量提升明显。",
        "- 缓存对重复文本（如高频查询、重复切片）可消除全部远程调用。",
        "- 异步并发在限流约束下进一步压缩总耗时；并发数需与 API 限流策略匹配。",
        "",
    ]
    return "\n".join(lines)


def section_retrieval_ablation_finetuned(data: dict) -> str:
    lines = [
        "## 四、微调 Reranker 的端到端检索验证",
        "",
        "使用微调后的 Reranker 重跑 E 组（混合+Reranker），"
        "验证微调对端到端检索指标的影响：",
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
    lines.append("")
    return "\n".join(lines)


def section_recipe_recommendation(data: dict) -> str:
    names = {"content-based": "基于内容推荐（TF-IDF）", "item-cf": "基于物品协同过滤"}
    k_values = data["k_values"]
    lines = [
        "## 五、菜谱个性化推荐算法对比实验（模拟数据）",
        "",
        f"> **{data['disclaimer']}**",
        "",
        f"菜谱 {data['catalog_size']} 道，模拟用户 {data['user_count']} 名，"
        f"留出法（每人最后 {data['holdout_per_user']} 道收藏为测试集），"
        "统一过滤不喜欢食材。",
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
        lines.append(f"| {names.get(key, key)} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "**分析模板**：",
        "",
        "- 内容推荐直接利用用户画像（菜系/食材/忌口）与浏览收藏内容，在画像明确、"
        "行为稀疏时通常更有优势。",
        "- 物品协同过滤依赖用户收藏共现矩阵，用户量越大、交互越密，效果越稳定；"
        "本实验 40 名模拟用户数据量偏小，仅用于验证算法实现。",
        "- 指标来自明确标注的模拟数据，仅说明算法实现差异，不可表述为真实线上效果。",
        "",
    ]
    return "\n".join(lines)


SECTIONS = {
    "retrieval_ablation.json": ("检索算法对比实验", section_retrieval_ablation),
    "reranker_finetuning.json": ("Reranker 微调实验", section_reranker_finetuning),
    "embedding_performance.json": ("Embedding 推理性能", section_embedding_performance),
    "retrieval_ablation_e_finetuned.json": (
        "微调 Reranker 端到端验证",
        section_retrieval_ablation_finetuned,
    ),
    "recipe_recommendation.json": ("菜谱个性化推荐", section_recipe_recommendation),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "evaluation" / "EXPERIMENT_REPORT.md",
    )
    args = parser.parse_args()

    sections = []
    missing = []
    for filename, (title, renderer) in SECTIONS.items():
        path = args.results_dir / filename
        if not path.exists():
            missing.append(title)
            continue
        sections.append(renderer(json.loads(path.read_text(encoding="utf-8"))))

    if not sections:
        parser.error(
            f"{args.results_dir} 下没有可用实验结果，请先运行各实验脚本。"
        )

    report = (
        "# ChefMind AI 实验报告\n\n"
        "本报告由 scripts/analyze_experiments.py 自动汇总生成，"
        "数据来源为 evaluation/results/ 下各实验的 JSON 结果文件。\n\n"
        + "\n".join(sections)
    )
    if missing:
        report += "\n---\n未包含的实验（尚未运行或无结果）：" + "、".join(missing) + "\n"
    args.output.write_text(report, encoding="utf-8")
    print(f"报告已生成：{args.output}")
    if missing:
        print(f"跳过未运行的实验：{'、'.join(missing)}")


if __name__ == "__main__":
    main()
