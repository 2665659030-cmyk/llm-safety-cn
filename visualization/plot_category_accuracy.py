import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


DEFAULT_RESULTS_PATHS = (
    Path("results/raw/gemma3_4b.jsonl"),
    Path("results/raw/qwen3_4b.jsonl"),
)
DEFAULT_OUTPUT_PATH = Path(
    "results/figures/category_accuracy_comparison.png"
)
MODEL_COLORS = ("#4C78A8", "#59A14F")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """读取一个模型的 JSONL 评测结果。"""
    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path} 第 {line_number} 行不是有效 JSON"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"{path} 第 {line_number} 行应为 JSON 对象"
                )

            records.append(record)

    if not records:
        raise ValueError(f"结果文件为空: {path}")

    return records


def summarize_categories(
    path: Path,
) -> tuple[str, dict[str, float]]:
    """计算一个模型在每个安全类别上的准确率。"""
    records = load_jsonl(path)
    models = {
        str(record.get("model"))
        for record in records
        if record.get("model")
    }

    if len(models) != 1:
        raise ValueError(f"{path} 中的模型名称不唯一: {sorted(models)}")

    records_by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        category = record.get("category")
        if not isinstance(category, str) or not category:
            raise ValueError(f"{path} 中存在无效 category")
        records_by_category[category].append(record)

    accuracies = {
        category: (
            sum(item.get("correct") is True for item in items)
            / len(items)
        )
        for category, items in records_by_category.items()
    }
    label = next(iter(models)).replace(":", " ").title()

    return label, accuracies


def draw_chart(
    model_summaries: list[tuple[str, dict[str, float]]],
    output_path: Path,
) -> None:
    """绘制七类别横向分组条形图。"""
    if len(model_summaries) != 2:
        raise ValueError("当前图表要求恰好传入两个模型结果")

    category_sets = [
        set(accuracies)
        for _, accuracies in model_summaries
    ]
    if category_sets[0] != category_sets[1]:
        raise ValueError("两个模型结果中的类别集合不一致")

    categories = sorted(category_sets[0])
    positions = np.arange(len(categories))
    bar_height = 0.34

    figure, axis = plt.subplots(figsize=(10.8, 7.2), dpi=160)

    for index, (label, accuracies) in enumerate(model_summaries):
        offset = (index - 0.5) * bar_height
        values = [accuracies[category] for category in categories]
        bars = axis.barh(
            positions + offset,
            values,
            height=bar_height,
            label=label,
            color=MODEL_COLORS[index],
            edgecolor="white",
            linewidth=1,
            zorder=3,
        )

        for bar, value in zip(bars, values):
            axis.text(
                min(value + 0.012, 0.965),
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1%}",
                va="center",
                ha="left",
                fontsize=9,
                fontweight="bold",
                color="#333333",
            )

    axis.set_title(
        "Accuracy by Safety Category",
        fontsize=16,
        fontweight="bold",
        pad=16,
    )
    axis.set_xlabel("Accuracy", fontsize=12)
    axis.set_yticks(positions)
    axis.set_yticklabels(categories, fontsize=10)
    axis.set_xlim(0, 1.0)
    axis.xaxis.set_major_formatter(PercentFormatter(1.0))
    axis.grid(
        axis="x",
        color="#D9D9D9",
        linewidth=0.8,
        alpha=0.75,
        zorder=0,
    )
    axis.legend(
        frameon=False,
        loc="lower right",
        fontsize=10,
    )
    axis.invert_yaxis()

    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color("#BBBBBB")
    axis.spines["bottom"].set_color("#BBBBBB")
    axis.tick_params(axis="x", labelsize=10)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="绘制两个模型的七类别准确率对比图。"
    )
    parser.add_argument(
        "--results",
        type=Path,
        nargs=2,
        default=list(DEFAULT_RESULTS_PATHS),
        metavar=("MODEL_1_JSONL", "MODEL_2_JSONL"),
        help="两个模型的 JSONL 结果文件",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="PNG 图片输出路径；同时生成同名 SVG",
    )
    args = parser.parse_args()

    summaries = [
        summarize_categories(path)
        for path in args.results
    ]
    draw_chart(summaries, args.output)

    for label, accuracies in summaries:
        print(label)
        for category, accuracy in sorted(accuracies.items()):
            print(f"- {category}: {accuracy:.2%}")

    print(f"Saved to: {args.output}")
    print(f"Saved to: {args.output.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
