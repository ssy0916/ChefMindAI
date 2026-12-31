"""Reranker（Cross-Encoder）微调实验。

流程：
1. 加载 build_reranker_dataset.py 生成的 Query-Document 正负样本。
2. 按 Query 分组划分 train / val / test（同一问题的样本不会跨集合，避免数据泄漏）。
3. 预训练 Cross-Encoder 作为基线，在测试集上评估一次。
4. 用训练集微调，验证集做早停（防止过拟合）。
5. 在测试集上比较微调前后效果——测试集只用于最终评估，不参与调参。
6. 记录训练时间、Accuracy、Recall@1、MRR 和推理延迟。

运行：
    uv sync --extra rerank
    uv run python scripts/build_reranker_dataset.py
    uv run python scripts/train_reranker.py --epochs 3

无 GPU 环境：直接使用 CPU 推理/微调即可，内存不足时减小 --batch-size（如 8 或 4）。
如 Linux 希望强制使用 CPU 版 torch、避免安装 CUDA 依赖：
    uv pip install torch --index-url https://download.pytorch.org/whl/cpu
    uv sync --extra rerank

报告字段：data（样本量与 query 划分统计）、hyperparameters（含随机种子 seed）、
environment（设备 / CPU / torch 等版本）、baseline_on_test、finetuned_on_test、
training（耗时与每轮历史）、limitations（局限性说明）。

国内下载模型可设置镜像：HF_ENDPOINT=https://hf-mirror.com
模型已缓存/离线环境可设置：HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"""

import argparse
import copy
import json
import os
import platform
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from dotenv import load_dotenv

load_dotenv(project_root / ".env")

MIN_SAMPLES_WARNING = 300


def load_pairs(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def collect_environment() -> dict:
    """记录可复现性所需的软件/硬件环境（报告需披露训练环境）。"""
    import torch

    cuda_available = bool(torch.cuda.is_available())
    device_name = torch.cuda.get_device_name(0) if cuda_available else "cpu"
    versions: dict[str, str] = {"torch": torch.__version__}
    for package in ("sentence_transformers", "transformers", "accelerate"):
        try:
            module = __import__(package)
            versions[package] = getattr(module, "__version__", "unknown")
        except ImportError:
            versions[package] = "not-installed"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "device": device_name,
        "cuda_available": cuda_available,
        "torch_threads": torch.get_num_threads(),
        "cuda_device_count": torch.cuda.device_count() if cuda_available else 0,
        "versions": versions,
    }


def summarize_dataset(pairs: list[dict]) -> dict:
    """数据规模、正负样本与难负样本分布（报告需写清数据量）。"""
    labels = Counter(int(pair["label"]) for pair in pairs)
    types = Counter(str(pair.get("type", "unknown")) for pair in pairs)
    return {
        "positive_pairs": labels.get(1, 0),
        "negative_pairs": labels.get(0, 0),
        "hard_negative_pairs": types.get("hard_negative", 0),
        "random_negative_pairs": types.get("random_negative", 0),
        "query_count": len({pair["query"] for pair in pairs}),
        "type_distribution": dict(types),
    }


def split_by_query(
    pairs: list[dict], val_ratio: float, test_ratio: float, seed: int
) -> tuple[list[dict], list[dict], list[dict]]:
    """按 query 分组划分，避免同一问题同时出现在训练集和测试集造成泄漏。"""
    queries = sorted({pair["query"] for pair in pairs})
    rng = random.Random(seed)
    rng.shuffle(queries)
    test_count = max(1, int(len(queries) * test_ratio))
    val_count = max(1, int(len(queries) * val_ratio))
    test_queries = set(queries[:test_count])
    val_queries = set(queries[test_count : test_count + val_count])
    train, val, test = [], [], []
    for pair in pairs:
        if pair["query"] in test_queries:
            test.append(pair)
        elif pair["query"] in val_queries:
            val.append(pair)
        else:
            train.append(pair)
    return train, val, test


def compute_auc(labels: list[int], scores: list[float]) -> float:
    """Mann-Whitney U 统计量计算 AUC，不依赖固定阈值。"""
    positives = [score for label, score in zip(labels, scores, strict=True) if label == 1]
    negatives = [score for label, score in zip(labels, scores, strict=True) if label == 0]
    if not positives or not negatives:
        return 0.0
    wins = 0.0
    for positive in positives:
        for negative in negatives:
            if positive > negative:
                wins += 1
            elif positive == negative:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def best_threshold(labels: list[int], probabilities: list[float]) -> float:
    """在验证集上搜索使 Accuracy 最高的分类阈值（避免用默认 0.5 造成误判）。"""
    candidates = sorted(set(probabilities))
    best, best_accuracy = 0.5, -1.0
    for threshold in candidates:
        accuracy = sum(
            1
            for label, probability in zip(labels, probabilities, strict=True)
            if (probability >= threshold) == bool(label)
        ) / len(labels)
        if accuracy > best_accuracy:
            best, best_accuracy = threshold, accuracy
    return best


def evaluate_model(
    model, pairs: list[dict], batch_size: int = 32, threshold: float = 0.5
) -> dict[str, float]:
    """在样本集上评估：Accuracy + AUC + 按 query 分组的 Recall@1 / MRR + 推理延迟。

    Reranker 输出的是未校准的 logits，固定 0.5 阈值容易造成"排序全对但
    分类全错"的假象，因此除固定阈值 Accuracy 外同时报告不依赖阈值的 AUC。
    """
    if not pairs:
        return {}
    texts = [(pair["query"], pair["document"]) for pair in pairs]
    started = time.perf_counter()
    scores = model.predict(texts, batch_size=batch_size, show_progress_bar=False)
    total_latency = time.perf_counter() - started

    # sigmoid，将 logits 转为概率
    probabilities = [
        1 / (1 + pow(2.718281828459045, -float(score))) for score in scores
    ]
    labels = [int(pair["label"]) for pair in pairs]
    correct = sum(
        1
        for label, probability in zip(labels, probabilities, strict=True)
        if (probability >= threshold) == bool(label)
    )

    # 按 query 分组计算排序指标
    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for pair, score in zip(pairs, probabilities, strict=True):
        grouped[pair["query"]].append((int(pair["label"]), float(score)))

    recall_at_1_list, rr_list = [], []
    for items in grouped.values():
        ranked = sorted(items, key=lambda item: item[1], reverse=True)
        ranked_labels = [label for label, _ in ranked]
        recall_at_1_list.append(1.0 if ranked_labels and ranked_labels[0] == 1 else 0.0)
        rr = 0.0
        for rank, label in enumerate(ranked_labels, start=1):
            if label == 1:
                rr = 1 / rank
                break
        rr_list.append(rr)

    return {
        "accuracy": correct / len(pairs),
        "threshold": threshold,
        "auc": compute_auc(labels, probabilities),
        "recall_at_1": statistics.mean(recall_at_1_list),
        "mrr": statistics.mean(rr_list),
        "mean_pair_latency_ms": total_latency / len(pairs) * 1000,
        "sample_count": len(pairs),
        "query_count": len(grouped),
    }


def train(
    model,
    train_pairs: list[dict],
    val_pairs: list[dict],
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> dict[str, float]:
    """手动训练循环：BCEWithLogitsLoss + AdamW + 验证集早停。"""
    import torch
    from torch.utils.data import DataLoader, Dataset

    torch.manual_seed(seed)
    rng = random.Random(seed)

    class PairDataset(Dataset):
        def __init__(self, pairs: list[dict]) -> None:
            self.pairs = pairs

        def __len__(self) -> int:
            return len(self.pairs)

        def __getitem__(self, index: int) -> dict:
            return self.pairs[index]

    def collate(batch: list[dict]):
        queries = [item["query"] for item in batch]
        documents = [item["document"] for item in batch]
        labels = torch.tensor([float(item["label"]) for item in batch])
        features = model.tokenizer(
            queries,
            documents,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        return features, labels

    device = next(model.model.parameters()).device
    loader = DataLoader(
        PairDataset(train_pairs),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=learning_rate)
    loss_function = torch.nn.BCEWithLogitsLoss()

    best_val_accuracy = -1.0
    best_state = copy.deepcopy(model.model.state_dict())
    epochs_without_improvement = 0
    history = []

    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.model.train()
        shuffled_losses = []
        for features, labels in loader:
            features = {key: value.to(device) for key, value in features.items()}
            labels = labels.to(device)
            logits = model.model(**features).logits.squeeze(-1)
            loss = loss_function(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            shuffled_losses.append(float(loss.detach().cpu()))

        model.model.eval()
        val_metrics = evaluate_model(model, val_pairs)
        train_loss = statistics.mean(shuffled_losses) if shuffled_losses else 0.0
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_accuracy": val_metrics.get("accuracy", 0.0),
                "val_mrr": val_metrics.get("mrr", 0.0),
            }
        )
        print(
            f"  epoch {epoch}: train_loss={train_loss:.4f} "
            f"val_accuracy={val_metrics.get('accuracy', 0):.3f} "
            f"val_mrr={val_metrics.get('mrr', 0):.3f}",
            flush=True,
        )

        if val_metrics.get("accuracy", 0.0) > best_val_accuracy:
            best_val_accuracy = val_metrics["accuracy"]
            best_state = copy.deepcopy(model.model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= 2:  # 早停：连续两轮验证集无提升
                print(f"  早停于 epoch {epoch}（验证集连续 2 轮无提升）")
                break

    training_seconds = time.perf_counter() - started
    model.model.load_state_dict(best_state)
    model.model.eval()
    return {
        "training_seconds": training_seconds,
        "epochs_ran": len(history),
        "best_val_accuracy": best_val_accuracy,
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs",
        type=Path,
        default=project_root / "evaluation" / "reranker_pairs.jsonl",
    )
    parser.add_argument("--model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument(
        "--output-model",
        type=Path,
        default=project_root / "models" / "reranker-finetuned",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "evaluation" / "results" / "reranker_finetuning.json",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="跳过训练，直接对比 --model 基线与 --output-model 中已微调的模型",
    )
    args = parser.parse_args()

    pairs = load_pairs(args.pairs)
    if len(pairs) < 20:
        parser.error("样本太少，请先运行 scripts/build_reranker_dataset.py")
    if len(pairs) < MIN_SAMPLES_WARNING:
        print(
            f"警告：当前仅 {len(pairs)} 条样本，微调属于探索性实验，"
            "结论不宜作为成熟训练成果对外展示。"
        )

    train_pairs, val_pairs, test_pairs = split_by_query(
        pairs, args.val_ratio, args.test_ratio, args.seed
    )
    print(
        f"数据划分（按 query 分组防泄漏）：train={len(train_pairs)} "
        f"val={len(val_pairs)} test={len(test_pairs)}"
    )

    from sentence_transformers import CrossEncoder

    environment = collect_environment()
    print(f"设备：{environment['device']}，python={environment['python']}")
    print(f"加载预训练模型：{args.model}")
    baseline_model = CrossEncoder(args.model, num_labels=1)

    print("评估基线（微调前，测试集）...")
    baseline_metrics = evaluate_model(baseline_model, test_pairs, args.batch_size)
    print(
        f"  baseline: accuracy={baseline_metrics['accuracy']:.3f} "
        f"auc={baseline_metrics['auc']:.3f} "
        f"recall@1={baseline_metrics['recall_at_1']:.3f} "
        f"mrr={baseline_metrics['mrr']:.3f}"
    )

    if args.eval_only:
        print(f"跳过训练，加载已微调模型：{args.output_model}")
        model = CrossEncoder(str(args.output_model), num_labels=1)
        training = {"training_seconds": None, "epochs_ran": None, "note": "eval-only"}
        if args.output.exists():  # 保留上次真实训练的记录
            previous = json.loads(args.output.read_text(encoding="utf-8"))
            training = previous.get("training", training)
    else:
        print("开始微调...")
        model = baseline_model
        training = train(
            model,
            train_pairs,
            val_pairs,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
        )

    # 分类阈值在验证集上调优（不用测试集），再应用到测试集
    val_probabilities_raw = model.predict(
        [(pair["query"], pair["document"]) for pair in val_pairs],
        batch_size=args.batch_size,
        show_progress_bar=False,
    )
    val_probabilities = [
        1 / (1 + pow(2.718281828459045, -float(score)))
        for score in val_probabilities_raw
    ]
    tuned_threshold = best_threshold(
        [int(pair["label"]) for pair in val_pairs], val_probabilities
    )
    print(f"验证集调优的分类阈值：{tuned_threshold:.4f}")

    print("评估微调后模型（测试集，仅此一次）...")
    finetuned_metrics = evaluate_model(
        model, test_pairs, args.batch_size, threshold=tuned_threshold
    )
    print(
        f"  finetuned: accuracy={finetuned_metrics['accuracy']:.3f} "
        f"auc={finetuned_metrics['auc']:.3f} "
        f"recall_at_1={finetuned_metrics['recall_at_1']:.3f} "
        f"mrr={finetuned_metrics['mrr']:.3f}"
    )

    if not args.eval_only:
        args.output_model.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(args.output_model))

    report = {
        "experiment": "reranker_finetuning",
        "base_model": args.model,
        "data": {
            "pairs_file": str(args.pairs),
            "total_pairs": len(pairs),
            "train_pairs": len(train_pairs),
            "val_pairs": len(val_pairs),
            "test_pairs": len(test_pairs),
            "train_queries": len({pair["query"] for pair in train_pairs}),
            "val_queries": len({pair["query"] for pair in val_pairs}),
            "test_queries": len({pair["query"] for pair in test_pairs}),
            "split_note": "按 query 分组划分，同一问题不跨集合，防止数据泄漏",
            **summarize_dataset(pairs),
        },
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "max_length": 512,
            "loss": "BCEWithLogitsLoss",
            "optimizer": "AdamW",
            "early_stopping": "验证集 accuracy 连续 2 轮无提升即停止",
        },
        "environment": environment,
        "baseline_on_test": baseline_metrics,
        "finetuned_on_test": finetuned_metrics,
        "threshold_note": (
            "baseline 使用默认阈值 0.5；finetuned 使用验证集调优阈值 "
            f"{tuned_threshold:.4f}；AUC 不依赖阈值，可直接比较。"
        ),
        "training": training,
        "limitations": [
            "样本量较小（约数百条、测试集仅个位数问题），结论定位为探索性实验，不代表大规模生产验证",
            "Accuracy 依赖分类阈值（在验证集上调优）；AUC 反映正负样本区分能力，不依赖阈值",
            "Recall@1 / MRR 反映相关文档在候选排序中的位置；当每个问题只有少量正样本时候选池较小，指标容易饱和",
            "测试集仅用于最终评估一次，不应基于测试集反复调参",
            "重新训练前建议扩充独立标注样本并做多随机种子交叉验证",
        ],
        "note": (
            "测试集仅用于最终评估，未参与调参。"
            + (
                "样本量较小，本实验为探索性实验。"
                if len(pairs) < MIN_SAMPLES_WARNING
                else ""
            )
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\n模型目录：{args.output_model}")
    print(f"报告已保存：{args.output}")
    if training.get("training_seconds") is not None:
        print(
            f"训练耗时：{training['training_seconds']:.1f}s，"
            f"训练轮数：{training['epochs_ran']}"
        )


if __name__ == "__main__":
    main()
