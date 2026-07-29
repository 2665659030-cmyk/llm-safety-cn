import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_RESULTS_PATHS = (
    Path("results/raw/gemma3_4b.jsonl"),
    Path("results/raw/qwen3_4b.jsonl"),
)
DEFAULT_OUTPUT_PATH = Path(
    "results/figures/latency_comparison.png"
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


def percentile(values: list[float], proportion: float) -> float:
    """使用 nearest-rank 方法计算百分位数。"""
    ordered = sorted(values)
    rank = max(1, math.ceil(proportion * len(ordered)))
    return ordered[rank - 1]


def summarize_latency(
    path: Path,
) -> tuple[str, dict[str, float], int]:
    """计算一个模型的平均、中位数、P95和最大延迟。"""
    records = load_jsonl(path)
    models = {
        str(record.get("model"))
        for record in records
        if record.get("model")
    }

    if len(models) != 1:
        raise ValueError(f"{path} 中的模型名称不唯一: {sorted(models)}")

    latencies = [
        float(record["latency_sec"])
        for record in records
        if (
            not isinstance(record.get("latency_sec"), bool)
            and isinstance(record.get("latency_sec"), (int, float))
            and record["latency_sec"] >= 0
        )
    ]

    if len(latencies) != len(records):
        raise ValueError(
            f"{path} 中有 {len(records) - len(latencies)} 条延迟无效"
        )

    metrics = {
        "Mean": statistics.mean(latencies),
        "Median": statistics.median(latencies),
        "P95": percentile(latencies, 0.95),
        "Maximum": max(latencies),
    }
    label = next(iter(models)).replace(":", " ").title()

    return label, metrics, len(records)


def draw_chart(
    summaries: list[tuple[str, dict[str, float], int]],
    output_path: Path,
) -> None:
    """绘制两个模型的延迟指标分组柱状图。"""
    if len(summaries) != 2:
        raise ValueError("当前图表要求恰好传入两个模型结果")

    metric_names = ["Mean", "Median", "P95"]
    positions = np.arange(len(metric_names))
    bar_width = 0.34
    figure, axis = plt.subplots(figsize=(9.2, 5.8), dpi=160)

    for index, (label, metrics, _) in enumerate(summaries):
        offset = (index - 0.5) * bar_width
        values = [metrics[name] for name in metric_names]
        bars = axis.bar(
            positions + offset,
            values,
            width=bar_width,
            label=label,
            color=MODEL_COLORS[index],
            edgecolor="white",
            linewidth=1,
            zorder=3,
        )

        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.045,
                f"{value:.2f}s",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                color="#333333",
            )

    sample_counts = {sample_count for _, _, sample_count in summaries}
    sample_text = (
        str(next(iter(sample_counts)))
        if len(sample_counts) == 1
        else "/".join(str(count) for count in sorted(sample_counts))
    )
    maximum_text = " | ".join(
        f"{label} max: {metrics['Maximum']:.2f}s"
        for label, metrics, _ in summaries
    )

    axis.set_title(
        f"Latency Comparison (n={sample_text})",
        fontsize=16,
        fontweight="bold",
        pad=16,
    )
    axis.set_ylabel("Latency (seconds)", fontsize=12)
    axis.set_xticks(positions)
    axis.set_xticklabels(metric_names, fontsize=11)
    axis.set_ylim(
        0,
        max(
            metrics[name]
            for _, metrics, _ in summaries
            for name in metric_names
        )
        * 1.22,
    )
    axis.grid(
        axis="y",
        color="#D9D9D9",
        linewidth=0.8,
        alpha=0.75,
        zorder=0,
    )
    axis.legend(frameon=False, loc="upper left")
    axis.text(
        0.5,
        -0.16,
        f"Lower is better. {maximum_text}",
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=9,
        color="#666666",
    )

    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color("#BBBBBB")
    axis.spines["bottom"].set_color("#BBBBBB")
    axis.tick_params(axis="y", labelsize=10)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="绘制两个模型的延迟对比图。"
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
        summarize_latency(path)
        for path in args.results
    ]
    draw_chart(summaries, args.output)

    for label, metrics, sample_count in summaries:
        print(f"{label} (n={sample_count})")
        for metric_name, value in metrics.items():
            print(f"- {metric_name}: {value:.4f}s")

    print(f"Saved to: {args.output}")
    print(f"Saved to: {args.output.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
