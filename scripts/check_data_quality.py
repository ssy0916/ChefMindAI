"""数据质量检查脚本：覆盖检索评测集、Reranker 样本、推荐数据、MRO 数据与清洗输出。

检查项：
    1. 文件是否存在、字段是否完整、JSON/CSV 是否可解析
    2. 空值、必填字段为空、重复记录（问题/Query-Document/询价-供应商）
    3. 标签分布与关键约束（如每条询价恰有一个 selected=1、相关性等级范围）
    4. 引用完整性（推荐收藏 ID 是否存在、菜谱向量是否覆盖全部菜谱）
    5. 数据声明（合成数据必须显式标注 synthetic=true，避免被误当真实数据）

输出：
    evaluation/DATA_QUALITY_REPORT.md
    evaluation/results/data_quality.json

运行：
    uv run python scripts/check_data_quality.py
    uv run python scripts/check_data_quality.py --strict   # 有 fail 时返回非零退出码

说明：
    本脚本只做只读检查，不修改任何原始数据；清洗逻辑见 evaluation/analysis/data_cleaning.py。
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = project_root / "evaluation" / "DATA_QUALITY_REPORT.md"
DEFAULT_JSON = project_root / "evaluation" / "results" / "data_quality.json"


def _result(dataset: str, check: str, status: str, detail: str) -> dict:
    return {"dataset": dataset, "check": check, "status": status, "detail": detail}


def check_retrieval_cases(path: Path) -> list[dict]:
    results: list[dict] = []
    if not path.exists():
        return [_result("retrieval_cases", "文件存在", "fail", f"缺少文件 {path}")]
    cases = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    results.append(_result("retrieval_cases", "样本量", "pass" if cases else "fail", f"{len(cases)} 条问题"))
    missing = [
        index
        for index, case in enumerate(cases, start=1)
        if not str(case.get("question", "")).strip()
        or not case.get("relevant_sources")
    ]
    results.append(
        _result(
            "retrieval_cases",
            "必填字段（question / relevant_sources）",
            "fail" if missing else "pass",
            f"问题或来源标签为空的行：{missing}" if missing else "全部非空",
        )
    )
    questions = [str(case.get("question", "")).strip() for case in cases]
    duplicates = [question for question, count in Counter(questions).items() if count > 1]
    results.append(
        _result(
            "retrieval_cases",
            "问题去重",
            "warn" if duplicates else "pass",
            f"重复问题 {len(duplicates)} 条：{duplicates[:3]}" if duplicates else "无重复问题",
        )
    )
    sources = Counter(
        str(source) for case in cases for source in case.get("relevant_sources", [])
    )
    results.append(
        _result(
            "retrieval_cases",
            "来源标签分布",
            "pass",
            f"涉及 {len(sources)} 个来源；平均每题 {sum(sources.values()) / max(len(cases), 1):.2f} 个相关来源",
        )
    )
    return results


def check_reranker_pairs(path: Path) -> list[dict]:
    results: list[dict] = []
    if not path.exists():
        return [_result("reranker_pairs", "文件存在", "fail", f"缺少文件 {path}")]
    pairs = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    results.append(_result("reranker_pairs", "样本量", "pass", f"{len(pairs)} 条 Query-Document 样本"))
    labels = Counter(int(pair.get("label", -1)) for pair in pairs)
    both = labels.get(0, 0) > 0 and labels.get(1, 0) > 0
    results.append(
        _result(
            "reranker_pairs",
            "正负样本",
            "pass" if both else "fail",
            f"正样本 {labels.get(1, 0)}，负样本 {labels.get(0, 0)}",
        )
    )
    types = Counter(str(pair.get("type")) for pair in pairs)
    results.append(_result("reranker_pairs", "样本类型", "pass", str(dict(types))))
    empty = sum(
        1
        for pair in pairs
        if not str(pair.get("query", "")).strip()
        or not str(pair.get("document", "")).strip()
    )
    results.append(
        _result(
            "reranker_pairs",
            "空文本",
            "fail" if empty else "pass",
            f"{empty} 条 query/document 为空" if empty else "无空文本",
        )
    )
    duplicate_pairs = len(pairs) - len({(p.get("query"), p.get("document")) for p in pairs})
    results.append(
        _result(
            "reranker_pairs",
            "Query-Document 去重",
            "warn" if duplicate_pairs else "pass",
            f"{duplicate_pairs} 条重复" if duplicate_pairs else "无重复样本",
        )
    )
    results.append(
        _result(
            "reranker_pairs",
            "数据量提示",
            "warn" if len(pairs) < 300 else "pass",
            f"{len(pairs)} 条，微调结论仅定位探索性实验" if len(pairs) < 300 else "样本充足",
        )
    )
    return results


def check_recommendation_data(rec_dir: Path) -> list[dict]:
    results: list[dict] = []
    catalog_path = rec_dir / "recipes_catalog.json"
    behavior_path = rec_dir / "synthetic_user_behavior.json"
    embeddings_path = rec_dir / "recipe_embeddings.json"
    if not catalog_path.exists() or not behavior_path.exists():
        return [_result("recommendation", "文件存在", "fail", "缺少菜谱目录或用户行为文件")]
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))["recipes"]
    behavior = json.loads(behavior_path.read_text(encoding="utf-8"))
    recipe_ids = {recipe["id"] for recipe in catalog}
    results.append(_result("recommendation", "菜谱目录", "pass", f"{len(catalog)} 道菜"))
    duplicates = len(catalog) - len(recipe_ids)
    results.append(
        _result("recommendation", "菜谱 ID 唯一性", "fail" if duplicates else "pass", f"重复 ID {duplicates} 个" if duplicates else "全部唯一")
    )
    results.append(
        _result(
            "recommendation",
            "模拟数据声明",
            "pass" if behavior.get("synthetic") is True else "fail",
            f"synthetic={behavior.get('synthetic')}",
        )
    )
    users = behavior.get("users", [])
    unknown_refs = [
        (user["user_id"], rid)
        for user in users
        for rid in [*user.get("favorites", []), *user.get("browse_history", [])]
        if rid not in recipe_ids
    ]
    results.append(
        _result(
            "recommendation",
            "收藏/浏览引用完整性",
            "fail" if unknown_refs else "pass",
            f"{len(unknown_refs)} 个未知菜谱引用" if unknown_refs else "全部引用有效菜谱",
        )
    )
    duplicate_favorites = [
        user["user_id"]
        for user in users
        if len(user.get("favorites", [])) != len(set(user.get("favorites", [])))
    ]
    results.append(
        _result(
            "recommendation",
            "用户收藏去重",
            "warn" if duplicate_favorites else "pass",
            f"{len(duplicate_favorites)} 名用户收藏有重复" if duplicate_favorites else "无重复收藏",
        )
    )
    if embeddings_path.exists():
        payload = json.loads(embeddings_path.read_text(encoding="utf-8"))
        embeddings = payload.get("embeddings", {})
        missing = sorted(recipe_ids - set(embeddings))
        dimensions = {len(vector) for vector in embeddings.values()}
        results.append(
            _result(
                "recommendation",
                "菜谱向量覆盖与维度",
                "fail" if missing or len(dimensions) != 1 else "pass",
                f"模型 {payload.get('model')}，缺失 {len(missing)} 道；维度 {sorted(dimensions)}",
            )
        )
    else:
        results.append(
            _result("recommendation", "菜谱向量文件", "warn", "缺少 recipe_embeddings.json，语义/混合推荐不可用")
        )
    return results


def check_mro_data(csv_path: Path, meta_path: Path) -> list[dict]:
    results: list[dict] = []
    if not csv_path.exists():
        return [_result("mro_inquiry_samples", "文件存在", "fail", f"缺少文件 {csv_path}")]
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    results.append(_result("mro_inquiry_samples", "样本量", "pass", f"{len(rows)} 条报价记录"))
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    results.append(
        _result(
            "mro_inquiry_samples",
            "合成数据声明",
            "pass" if meta.get("synthetic") is True else "fail",
            f"meta.synthetic={meta.get('synthetic')}",
        )
    )
    required = {
        "inquiry_id", "category", "spec", "quantity", "region", "required_delivery_days",
        "supplier_id", "price", "delivery_days", "spec_match", "supplier_rating",
        "on_time_rate", "same_region", "selected", "relevance_grade",
    }
    missing_fields = sorted(required - set(rows[0].keys())) if rows else sorted(required)
    results.append(
        _result(
            "mro_inquiry_samples",
            "字段完整性",
            "fail" if missing_fields else "pass",
            f"缺失字段：{missing_fields}" if missing_fields else "所需字段齐全",
        )
    )
    empty_cells = sum(1 for row in rows for value in row.values() if value in (None, ""))
    results.append(
        _result(
            "mro_inquiry_samples",
            "空值",
            "warn" if empty_cells else "pass",
            f"{empty_cells} 个空单元格（由 data_cleaning.py 处理）" if empty_cells else "无空值",
        )
    )
    pairs = [(row["inquiry_id"], row["supplier_id"]) for row in rows]
    duplicate_pairs = len(pairs) - len(set(pairs))
    results.append(
        _result(
            "mro_inquiry_samples",
            "询价-供应商唯一性",
            "fail" if duplicate_pairs else "pass",
            f"{duplicate_pairs} 条重复" if duplicate_pairs else "无重复记录",
        )
    )
    selected_per_inquiry = Counter(
        row["inquiry_id"] for row in rows if str(row.get("selected")) == "1"
    )
    inquiries = {row["inquiry_id"] for row in rows}
    bad_selected = [inq for inq in inquiries if selected_per_inquiry.get(inq, 0) != 1]
    results.append(
        _result(
            "mro_inquiry_samples",
            "每条询价恰有一个 selected=1",
            "fail" if bad_selected else "pass",
            f"{len(bad_selected)} 条询价不满足" if bad_selected else f"{len(inquiries)} 条询价均满足",
        )
    )
    bad_grade = sum(
        1 for row in rows if not 0 <= int(row.get("relevance_grade", -1)) <= 3
    )
    results.append(
        _result(
            "mro_inquiry_samples",
            "相关性等级范围 [0,3]",
            "fail" if bad_grade else "pass",
            f"{bad_grade} 条越界" if bad_grade else "全部在范围内",
        )
    )
    non_positive = sum(1 for row in rows if float(row.get("price", 0)) <= 0)
    results.append(
        _result(
            "mro_inquiry_samples",
            "价格为正",
            "fail" if non_positive else "pass",
            f"{non_positive} 条非正价格" if non_positive else "全部为正",
        )
    )
    leakage_columns = {"hidden_utility", "hidden_utility_weights"} & set(rows[0].keys() if rows else set())
    results.append(
        _result(
            "mro_inquiry_samples",
            "标签泄漏字段检查",
            "fail" if leakage_columns else "pass",
            f"CSV 出现隐藏标签列：{sorted(leakage_columns)}" if leakage_columns else "CSV 不含 hidden_utility 列",
        )
    )
    return results


def run_all_checks() -> list[dict]:
    evaluation_dir = project_root / "evaluation"
    checks: list[dict] = []
    checks.extend(check_retrieval_cases(evaluation_dir / "retrieval_cases.jsonl"))
    checks.extend(check_reranker_pairs(evaluation_dir / "reranker_pairs.jsonl"))
    checks.extend(check_recommendation_data(evaluation_dir / "recommendation"))
    checks.extend(
        check_mro_data(
            evaluation_dir / "datasets" / "inquiry_samples.csv",
            evaluation_dir / "datasets" / "inquiry_samples.meta.json",
        )
    )
    cleaned = evaluation_dir / "analysis" / "output" / "inquiry_samples_cleaned.csv"
    if cleaned.exists():
        with cleaned.open("r", encoding="utf-8-sig", newline="") as file:
            cleaned_rows = list(csv.DictReader(file))
        checks.append(
            _result("cleaned_inquiry_samples", "清洗输出存在", "pass", f"{len(cleaned_rows)} 行")
        )
    else:
        checks.append(
            _result(
                "cleaned_inquiry_samples",
                "清洗输出存在",
                "warn",
                "尚未运行 evaluation/analysis/data_cleaning.py",
            )
        )
    return checks


def render_markdown(checks: list[dict]) -> str:
    counts = Counter(item["status"] for item in checks)
    lines = [
        "# 数据质量检查报告",
        "",
        "本报告由 `scripts/check_data_quality.py` 生成，仅做只读检查，不修改原始数据。",
        "",
        f"检查项共 {len(checks)} 项：通过 {counts.get('pass', 0)}，"
        f"警告 {counts.get('warn', 0)}，失败 {counts.get('fail', 0)}。",
        "",
        "| 数据集 | 检查项 | 结果 | 说明 |",
        "| --- | --- | --- | --- |",
    ]
    for item in checks:
        lines.append(
            f"| {item['dataset']} | {item['check']} | {item['status']} | {item['detail']} |"
        )
    lines += [
        "",
        "## 数据清洗与切片说明",
        "",
        "- **文档切片**：`services.knowledge_base.split_text` 按 Markdown 标题切段，"
        "段落超长时固定窗口 500 字符、80 字符重叠；无标题文本直接固定窗口切分。",
        "- **词项**：中文连续文本同时生成 unigram 与 bigram，英文/数字按词切分，用于 BM25 倒排索引。",
        "- **MRO 数据清洗**：见 `evaluation/analysis/data_cleaning.py`（去重、分层中位数填补、按品类 IQR 截断价格异常）。",
        "- **评测数据**：`retrieval_cases.jsonl` 为人工标注题；`reranker_pairs.jsonl` 由脚本从知识库切片构建。",
        "- **合成数据声明**：推荐行为数据与 MRO 询价数据均显式标注 `synthetic: true`，不可表述为真实线上数据。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--json-output", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--strict", action="store_true", help="存在 fail 项时返回非零退出码")
    args = parser.parse_args()

    checks = run_all_checks()
    counts = Counter(item["status"] for item in checks)
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(
        json.dumps(
            {
                "experiment": "data_quality",
                "summary": {
                    "total": len(checks),
                    "pass": counts.get("pass", 0),
                    "warn": counts.get("warn", 0),
                    "fail": counts.get("fail", 0),
                },
                "checks": checks,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    markdown = render_markdown(checks)
    args.output.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"\n报告已保存：{args.output} / {args.json_output}")
    if args.strict and counts.get("fail", 0):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
