"""一键运行实验与评测流程，生成统一实验报告。

默认（本地快速模式，不调用外部 API）：
    1. 生成合成 MRO 询价数据集
    2. 菜谱推荐对比实验（使用仓库内已生成的菜谱向量）
    3. MRO 供应商推荐实验
    4. Pandas 数据清洗 + 特征分析 + 实验结果汇总
    5. 数据质量检查
    6. 汇总生成 evaluation/EXPERIMENT_REPORT.md

可选（需要额外环境/API Key）：
    --with-embedding   重新运行 Embedding 推理性能实验（真实 API，默认 40 条 × 2 轮 + 扫描）
    --with-retrieval   重新运行检索消融 A–D（需要已初始化知识库与 Embedding API Key）
    --with-rerank-e    重新运行 E 组（需 `uv sync --extra rerank` 与本地微调模型）
    --all              包含以上全部重跑项

运行：
    uv run python scripts/run_evaluation.py
    uv run python scripts/run_evaluation.py --with-embedding --embedding-sample 40 --embedding-rounds 2
    uv run python scripts/run_evaluation.py --all
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
python = sys.executable


def run_step(name: str, args: list[str], *, env_extra: dict[str, str] | None = None) -> None:
    print(f"\n=== [{name}] {' '.join(args)}", flush=True)
    started = time.perf_counter()
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    result = subprocess.run([python, *args], cwd=project_root, env=env)
    elapsed = time.perf_counter() - started
    if result.returncode != 0:
        raise SystemExit(f"[{name}] 失败（退出码 {result.returncode}），已终止后续步骤。")
    print(f"=== [{name}] 完成，用时 {elapsed:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-embedding", action="store_true", help="重跑 Embedding 性能实验（真实 API）")
    parser.add_argument("--with-retrieval", action="store_true", help="重跑检索消融 A–D（需要知识库与 API Key）")
    parser.add_argument("--with-rerank-e", action="store_true", help="重跑微调 Reranker 的 E 组检索验证")
    parser.add_argument("--all", action="store_true", help="等价于同时开启三个 with-* 选项")
    parser.add_argument("--embedding-sample", type=int, default=40)
    parser.add_argument("--embedding-rounds", type=int, default=2)
    parser.add_argument("--embedding-batch-size", type=int, default=10)
    parser.add_argument("--embedding-concurrency", type=int, default=4)
    args = parser.parse_args()

    with_embedding = args.with_embedding or args.all
    with_retrieval = args.with_retrieval or args.all
    with_rerank_e = args.with_rerank_e or args.all

    # 菜谱语义向量缺失时尝试调用 API 构建（已随仓库提供，一般不会触发）
    embeddings_path = project_root / "evaluation" / "recommendation" / "recipe_embeddings.json"
    if not embeddings_path.exists():
        run_step("构建菜谱向量", ["scripts/build_recipe_embeddings.py"])

    run_step("生成 MRO 合成数据集", ["scripts/build_mro_dataset.py"])
    run_step("菜谱推荐对比实验", ["scripts/experiment_recipe_recommendation.py"])
    run_step("MRO 供应商推荐实验", ["scripts/experiment_mro_supplier_recommendation.py"])

    if with_embedding:
        run_step(
            "Embedding 性能实验（真实 API）",
            [
                "scripts/experiment_embedding_performance.py",
                "--sample", str(args.embedding_sample),
                "--rounds", str(args.embedding_rounds),
                "--batch-size", str(args.embedding_batch_size),
                "--concurrency", str(args.embedding_concurrency),
            ],
        )

    if with_retrieval:
        run_step(
            "检索消融 A–D",
            [
                "scripts/experiment_retrieval_ablation.py",
                "--groups", "A,B,C,D",
                "--output", "evaluation/results/retrieval_ablation.json",
            ],
        )
    if with_rerank_e:
        finetuned_model = project_root / "models" / "reranker-finetuned"
        if not finetuned_model.exists():
            raise SystemExit(
                "未找到 models/reranker-finetuned，请先运行 scripts/train_reranker.py 生成微调模型。"
            )
        run_step(
            "微调 Reranker 端到端 E 组",
            [
                "scripts/experiment_retrieval_ablation.py",
                "--groups", "E",
                "--output", "evaluation/results/retrieval_ablation_e_finetuned.json",
            ],
            env_extra={"RERANKER_MODEL": str(finetuned_model), "RERANKER_ENABLED": "true"},
        )

    run_step("Pandas 数据清洗", ["evaluation/analysis/data_cleaning.py"])
    run_step("Pandas 特征分析", ["evaluation/analysis/feature_analysis.py"])
    run_step("数据质量检查", ["scripts/check_data_quality.py"])
    run_step("Pandas 实验结果汇总", ["evaluation/analysis/evaluation_report.py"])
    run_step("生成统一实验报告", ["scripts/analyze_experiments.py"])

    print("\n全部步骤完成：")
    print(f"- 统一实验报告：{project_root / 'evaluation' / 'EXPERIMENT_REPORT.md'}")
    print(f"- 数据质量报告：{project_root / 'evaluation' / 'DATA_QUALITY_REPORT.md'}")
    print(f"- Pandas 分析产物：{project_root / 'evaluation' / 'analysis' / 'output'}")


if __name__ == "__main__":
    main()
