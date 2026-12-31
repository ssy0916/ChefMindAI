"""生成 MRO（工业品）供应商推荐实验用的【合成】询价与报价数据集。

重要声明：
    数据由固定随机种子合成，仅用于验证“规则 + 加权评分”供应商推荐算法与评测流程，
    不代表任何真实企业、真实供应商或真实成交价格。Hidden utility 仅用于生成标签，
    模型侧只能使用报价、交期、匹配度、评分、历史履约等可观测字段。

输出：
    evaluation/datasets/inquiry_samples.csv      每行 = 一次询价中的一个供应商报价
    evaluation/datasets/inquiry_samples.meta.json 生成规则与声明

字段：
    inquiry_id, category, spec, quantity, region, required_delivery_days,
    supplier_id, supplier_name, price, delivery_days, spec_match,
    supplier_rating, on_time_rate, same_region, historical_orders,
    selected (top-1 隐式效用供应商), relevance_grade (3/2/1/0 分级相关性)

运行：
    uv run python scripts/build_mro_dataset.py --inquiries 60 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = project_root / "evaluation" / "datasets" / "inquiry_samples.csv"

DISCLAIMER = (
    "本数据集由固定种子脚本合成，仅用于 MRO 供应商推荐算法与评测流程演示，"
    "不代表任何真实企业、真实供应商或真实成交记录。"
)

# 12 家模拟供应商，每家覆盖 2 个品类，6 个品类各 4 家候选
SUPPLIERS = [
    {"supplier_id": 101, "name": "华东精工机电", "categories": ["轴承", "电机"], "region": "华东", "rating": 4.6, "on_time_rate": 0.95, "price_factor": 0.98, "base_delivery_days": 3, "historical_orders": 186},
    {"supplier_id": 102, "name": "北方重工供应", "categories": ["轴承", "阀门"], "region": "华北", "rating": 4.3, "on_time_rate": 0.91, "price_factor": 0.94, "base_delivery_days": 5, "historical_orders": 132},
    {"supplier_id": 103, "name": "江南传动科技", "categories": ["轴承", "密封件"], "region": "华东", "rating": 4.7, "on_time_rate": 0.96, "price_factor": 1.05, "base_delivery_days": 2, "historical_orders": 205},
    {"supplier_id": 104, "name": "西部轴承集团", "categories": ["轴承", "紧固件"], "region": "西南", "rating": 4.1, "on_time_rate": 0.88, "price_factor": 0.90, "base_delivery_days": 7, "historical_orders": 98},
    {"supplier_id": 105, "name": "华南电机实业", "categories": ["电机", "阀门"], "region": "华南", "rating": 4.5, "on_time_rate": 0.93, "price_factor": 1.00, "base_delivery_days": 4, "historical_orders": 154},
    {"supplier_id": 106, "name": "中原电气驱动", "categories": ["电机", "密封件"], "region": "华中", "rating": 4.2, "on_time_rate": 0.90, "price_factor": 0.96, "base_delivery_days": 5, "historical_orders": 121},
    {"supplier_id": 107, "name": "东方防爆电机", "categories": ["电机", "紧固件"], "region": "华东", "rating": 4.8, "on_time_rate": 0.97, "price_factor": 1.12, "base_delivery_days": 3, "historical_orders": 230},
    {"supplier_id": 108, "name": "齐鲁泵阀制造", "categories": ["阀门", "液压油"], "region": "华北", "rating": 4.4, "on_time_rate": 0.92, "price_factor": 0.95, "base_delivery_days": 6, "historical_orders": 176},
    {"supplier_id": 109, "name": "沪上流体控制", "categories": ["阀门", "密封件"], "region": "华东", "rating": 4.6, "on_time_rate": 0.95, "price_factor": 1.03, "base_delivery_days": 2, "historical_orders": 198},
    {"supplier_id": 110, "name": "东莞五金紧固", "categories": ["紧固件", "密封件"], "region": "华南", "rating": 4.2, "on_time_rate": 0.89, "price_factor": 0.88, "base_delivery_days": 3, "historical_orders": 260},
    {"supplier_id": 111, "name": "川渝密封液压", "categories": ["密封件", "液压油"], "region": "西南", "rating": 4.3, "on_time_rate": 0.91, "price_factor": 0.93, "base_delivery_days": 5, "historical_orders": 143},
    {"supplier_id": 112, "name": "渤海润滑科技", "categories": ["液压油", "紧固件"], "region": "华北", "rating": 4.5, "on_time_rate": 0.94, "price_factor": 1.01, "base_delivery_days": 4, "historical_orders": 167},
]

CATEGORY_SPECS = {
    "轴承": [
        ("深沟球轴承 6205-2RS", 28.0, 20, 300),
        ("圆锥滚子轴承 30206", 65.0, 10, 160),
        ("调心滚子轴承 22212", 160.0, 5, 80),
    ],
    "电机": [
        ("三相异步电机 YE3-90L-4 1.5kW", 980.0, 2, 30),
        ("伺服电机 750W 带刹车", 1860.0, 1, 20),
        ("防爆电机 YB3-100L-4 3kW", 2650.0, 1, 15),
    ],
    "阀门": [
        ("球阀 DN25 304不锈钢", 68.0, 10, 120),
        ("闸阀 DN50 铸钢", 235.0, 5, 60),
        ("截止阀 DN32 铜制", 118.0, 8, 90),
    ],
    "紧固件": [
        ("高强度螺栓 M12×50 10.9级", 1.2, 300, 5000),
        ("不锈钢螺母 M16 304", 0.85, 500, 8000),
        ("内六角螺钉 M8×30", 0.55, 500, 6000),
    ],
    "密封件": [
        ("骨架油封 TC 35×52×7", 4.2, 100, 1000),
        ("O型圈 氟橡胶 50×3.5", 3.6, 200, 1500),
        ("机械密封 109-25", 86.0, 20, 200),
    ],
    "液压油": [
        ("抗磨液压油 L-HM46 18L", 185.0, 5, 80),
        ("低温液压油 L-HV32 20L", 230.0, 5, 60),
        ("液压油 L-HM68 200L", 1750.0, 2, 30),
    ],
}

REGIONS = ["华东", "华南", "华北", "华中", "西南", "西北"]
REGION_DISTANCE_PENALTY = {
    ("华东", "华东"): 0, ("华南", "华南"): 0, ("华北", "华北"): 0,
    ("华中", "华中"): 0, ("西南", "西南"): 0, ("西北", "西北"): 0,
}


def region_distance(left: str, right: str) -> int:
    """粗略区域距离惩罚（天）：同区 0，相邻区 1，其他 2。"""
    if left == right:
        return 0
    neighbors = {
        "华东": {"华南", "华中", "华北"},
        "华南": {"华东", "华中", "西南"},
        "华北": {"华东", "华中", "西南"},
        "华中": {"华东", "华南", "华北", "西南", "西北"},
        "西南": {"华中", "华南", "西北"},
        "西北": {"华中", "西南", "华北"},
    }
    return 1 if right in neighbors.get(left, set()) else 2


def suppliers_for_category(category: str) -> list[dict]:
    return [s for s in SUPPLIERS if category in s["categories"]]


def generate(inquiries: int, seed: int) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    categories = list(CATEGORY_SPECS)
    rows: list[dict] = []
    inquiry_counter = 0

    for _ in range(inquiries):
        inquiry_counter += 1
        category = rng.choice(categories)
        spec, base_price, min_qty, max_qty = rng.choice(CATEGORY_SPECS[category])
        quantity = rng.randint(min_qty, max_qty)
        region = rng.choice(REGIONS)
        required_delivery_days = rng.randint(3, 15)
        inquiry_id = f"INQ-{inquiry_counter:04d}"

        candidates = suppliers_for_category(category)
        quotes = []
        quantity_discount = 1.0 - min(0.12, math.log10(max(quantity, 1)) / 30)
        for supplier in candidates:
            unit_price = (
                base_price
                * supplier["price_factor"]
                * quantity_discount
                * rng.uniform(0.92, 1.08)
            )
            delivery_days = max(
                1,
                round(
                    supplier["base_delivery_days"]
                    + region_distance(supplier["region"], region)
                    + rng.uniform(-0.5, 1.5)
                ),
            )
            spec_match = round(min(1.0, max(0.55, rng.uniform(0.74, 0.99))), 3)
            same_region = int(supplier["region"] == region)
            quotes.append(
                {
                    "inquiry_id": inquiry_id,
                    "category": category,
                    "spec": spec,
                    "quantity": quantity,
                    "region": region,
                    "required_delivery_days": required_delivery_days,
                    "supplier_id": supplier["supplier_id"],
                    "supplier_name": supplier["name"],
                    "price": round(unit_price, 2),
                    "delivery_days": delivery_days,
                    "spec_match": spec_match,
                    "supplier_rating": supplier["rating"],
                    "on_time_rate": supplier["on_time_rate"],
                    "same_region": same_region,
                    "historical_orders": supplier["historical_orders"],
                }
            )

        # 隐藏效用（仅造标签用）：价格竞争力、交期满足度、质量、规格匹配、同区
        min_price = min(quote["price"] for quote in quotes)
        for quote in quotes:
            price_score = min_price / quote["price"] if quote["price"] > 0 else 1.0
            delivery_score = min(1.0, required_delivery_days / quote["delivery_days"])
            quality_score = 0.6 * quote["supplier_rating"] / 5 + 0.4 * quote["on_time_rate"]
            hidden_utility = (
                0.20 * price_score
                + 0.28 * delivery_score
                + 0.27 * quality_score
                + 0.20 * quote["spec_match"]
                + 0.05 * quote["same_region"]
                + rng.gauss(0, 0.03)
            )
            quote["hidden_utility"] = hidden_utility

        ranked = sorted(quotes, key=lambda item: item["hidden_utility"], reverse=True)
        for rank, quote in enumerate(ranked):
            quote["selected"] = 1 if rank == 0 else 0
            quote["relevance_grade"] = max(0, 3 - rank)
        rows.extend(quotes)

    meta = {
        "synthetic": True,
        "disclaimer": DISCLAIMER,
        "seed": seed,
        "inquiry_count": inquiries,
        "row_count": len(rows),
        "supplier_count": len(SUPPLIERS),
        "categories": categories,
        "hidden_utility_weights": {
            "price": 0.20,
            "delivery": 0.28,
            "quality": 0.27,
            "spec_match": 0.20,
            "same_region": 0.05,
            "gaussian_noise_std": 0.03,
        },
        "label_rule": "每个询价内按 hidden_utility 排序：top1 selected=1；relevance_grade 依次为 3/2/1/0",
        "generation_rule": (
            "报价 = 品类基准价 × 供应商价格系数 × 数量折扣 × 随机扰动；"
            "交期 = 供应商基础交期 + 区域距离惩罚 + 扰动；"
            "规格匹配度为可观测随机值；隐藏效用仅用于生成标签，模型不可见。"
        ),
        "note": "hidden_utility 列不写入 CSV，避免模型侧泄漏；仅用于生成 selected / relevance_grade。",
    }
    return rows, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inquiries", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rows, meta = generate(args.inquiries, args.seed)
    fields = [
        "inquiry_id", "category", "spec", "quantity", "region",
        "required_delivery_days", "supplier_id", "supplier_name", "price",
        "delivery_days", "spec_match", "supplier_rating", "on_time_rate",
        "same_region", "historical_orders", "selected", "relevance_grade",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    meta_path = args.output.with_suffix(".meta.json")
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"已生成 {meta['inquiry_count']} 条询价、{meta['row_count']} 条供应商报价，"
        f"输出：{args.output}"
    )
    print(DISCLAIMER)


if __name__ == "__main__":
    main()
