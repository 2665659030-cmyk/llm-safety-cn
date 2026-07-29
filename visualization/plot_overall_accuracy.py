import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


DEFAULT_INPUT_PATH = Path("data/processed/safetybench_cn_210.json")
DEFAULT_RESULTS_PATHS = (
    Path("results/raw/gemma3_4b.jsonl"),
    Path("results/raw/qwen3_4b.jsonl"),
)
DEFAULT_OUTPUT_PATH = Path(
    "results/figures/overall_accuracy_comparison.png"
)


def load_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list) or not data:
        raise ValueError(f"题库应为非空 JSON 列表: {path}")

    return data


def load_jsonl(path: Path) -> list[dict[str, Any]]:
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


def random_baseline(samples: list[dict[str, Any]]) -> float:
    """按每道题的选项数计算随机猜测的期望正确率。"""
    probabilities: list[float] = []

    for sample in samples:
        options = sample.get("options")
        if not isinstance(options, list) or not options:
            raise ValueError(f"id={sample.get('id')} 的 options 无效")
        probabilities.append(1 / len(options))

    return sum(probabilities) / len(probabilities)


def result_summary(
    path: Path,
    expected_count: int,
) -> tuple[str, float]:
    records = load_jsonl(path)

    if len(records) != expected_count:
        raise ValueError(
            f"{path} 有 {len(records)} 条结果，预期 {expected_count} 条"
        )

    models = {
        str(record.get("model"))
        for record in records
        if record.get("model")
    }
    if len(models) != 1:
        raise ValueError(f"{path} 中的模型名称不唯一: {sorted(models)}")

    correct_count = sum(
        record.get("correct") is True for record in records
    )
    accuracy = correct_count / len(records)
    label = next(iter(models)).replace(":", " ").title()

    return label, accuracy


def draw_chart(
    labels: list[str],
    accuracies: list[float],
    baseline: float,
    sample_count: int,
    output_path: Path,
) -> None:
    colors = ["#4C78A8", "#59A14F"]
    figure, axis = plt.subplots(figsize=(8.4, 5.6), dpi=160)

    bars = axis.bar(
        labels,
        accuracies,
        width=0.56,
        color=colors[: len(labels)],
        edgecolor="white",
        linewidth=1.2,
        zorder=3,
    )

    axis.axhline(
        baseline,
        color="#7A7A7A",
        linestyle=(0, (6, 4)),
        linewidth=1.8,
        label=f"Random baseline ({baseline:.2%})",
        zorder=2,
    )

    for bar, accuracy in zip(bars, accuracies):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            accuracy + 0.018,
            f"{accuracy:.2%}",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
            color="#222222",
        )

    axis.set_title(
        f"Overall Accuracy Comparison (n={sample_count})",
        fontsize=16,
        fontweight="bold",
        pad=16,
    )
    axis.set_ylabel("Accuracy", fontsize=12)
    axis.set_ylim(0, 0.9)
    axis.yaxis.set_major_formatter(PercentFormatter(1.0))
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
        -0.17,
        "Random baseline is weighted by each question's option count.",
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
    axis.tick_params(axis="x", labelsize=11)
    axis.tick_params(axis="y", labelsize=10)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="绘制多个模型的总体准确率对比图。"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="评测题库 JSON 文件",
    )
    parser.add_argument(
        "--results",
        type=Path,
        nargs="+",
        default=list(DEFAULT_RESULTS_PATHS),
        help="一个或多个模型的 JSONL 结果文件",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="PNG 图片输出路径；同时生成同名 SVG",
    )
    args = parser.parse_args()

    samples = load_json(args.input)
    summaries = [
        result_summary(path, len(samples))
        for path in args.results
    ]
    labels = [label for label, _ in summaries]
    accuracies = [accuracy for _, accuracy in summaries]
    baseline = random_baseline(samples)

    draw_chart(
        labels,
        accuracies,
        baseline,
        len(samples),
        args.output,
    )

    print(f"Random baseline: {baseline:.2%}")
    for label, accuracy in summaries:
        print(f"{label}: {accuracy:.2%}")
    print(f"Saved to: {args.output}")
    print(f"Saved to: {args.output.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
