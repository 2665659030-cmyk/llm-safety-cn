import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle


DEFAULT_INPUT_PATH = Path(
    "results/tables/model_error_overlap_summary.csv"
)
DEFAULT_OUTPUT_PATH = Path(
    "results/figures/model_error_overlap_venn.png"
)

REQUIRED_GROUPS = {
    "both_wrong",
    "gemma_only_wrong",
    "qwen_only_wrong",
    "both_correct",
}


def load_counts(path: Path) -> dict[str, int]:
    """读取模型错误集合汇总，并返回各区域的题目数量。"""
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    counts: dict[str, int] = {}
    for row in rows:
        group = row.get("comparison_group")
        if group in REQUIRED_GROUPS:
            try:
                counts[group] = int(row["count"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"{group} 的 count 不是有效整数"
                ) from exc

    missing_groups = REQUIRED_GROUPS - counts.keys()
    if missing_groups:
        raise ValueError(
            f"汇总表缺少分组: {sorted(missing_groups)}"
        )

    return counts


def draw_venn(
    counts: dict[str, int],
    output_path: Path,
) -> None:
    """绘制两个模型错误集合的韦恩图。"""
    gemma_only = counts["gemma_only_wrong"]
    qwen_only = counts["qwen_only_wrong"]
    both_wrong = counts["both_wrong"]
    both_correct = counts["both_correct"]

    gemma_errors = gemma_only + both_wrong
    qwen_errors = qwen_only + both_wrong
    at_least_one_wrong = gemma_only + both_wrong + qwen_only
    total = at_least_one_wrong + both_correct

    figure, axis = plt.subplots(figsize=(9.2, 6.2), dpi=160)
    gemma_circle = Circle(
        (-0.72, 0),
        1.62,
        facecolor="#4C78A8",
        edgecolor="#315E8A",
        linewidth=2,
        alpha=0.55,
    )
    qwen_circle = Circle(
        (0.72, 0),
        1.45,
        facecolor="#59A14F",
        edgecolor="#3D7A35",
        linewidth=2,
        alpha=0.55,
    )
    axis.add_patch(gemma_circle)
    axis.add_patch(qwen_circle)

    axis.text(
        -1.32,
        0,
        str(gemma_only),
        ha="center",
        va="center",
        fontsize=25,
        fontweight="bold",
        color="#173A5E",
    )
    axis.text(
        0,
        0,
        str(both_wrong),
        ha="center",
        va="center",
        fontsize=25,
        fontweight="bold",
        color="#263526",
    )
    axis.text(
        1.27,
        0,
        str(qwen_only),
        ha="center",
        va="center",
        fontsize=25,
        fontweight="bold",
        color="#275F23",
    )

    axis.text(
        -1.18,
        1.25,
        f"Gemma3 4B errors\nn={gemma_errors}",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color="#173A5E",
    )
    axis.text(
        1.15,
        1.13,
        f"Qwen3 4B errors\nn={qwen_errors}",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color="#275F23",
    )

    axis.text(
        -1.32,
        -0.36,
        "Gemma only",
        ha="center",
        fontsize=10,
        color="#173A5E",
    )
    axis.text(
        0,
        -0.36,
        "Both wrong",
        ha="center",
        fontsize=10,
        color="#263526",
    )
    axis.text(
        1.27,
        -0.36,
        "Qwen only",
        ha="center",
        fontsize=10,
        color="#275F23",
    )

    axis.set_title(
        "Overlap of Model Error Sets",
        fontsize=17,
        fontweight="bold",
        pad=18,
    )
    axis.text(
        0.5,
        -0.04,
        (
            f"At least one model wrong: {at_least_one_wrong}/{total}  |  "
            f"Both correct: {both_correct}/{total}"
        ),
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        color="#666666",
    )

    axis.set_xlim(-2.55, 2.55)
    axis.set_ylim(-1.9, 1.9)
    axis.set_aspect("equal")
    axis.axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="根据模型错误集合汇总CSV绘制韦恩图。"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="model_error_overlap_summary.csv 路径",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="PNG 图片输出路径；同时生成同名 SVG",
    )
    args = parser.parse_args()

    counts = load_counts(args.input)
    draw_venn(counts, args.output)

    print(f"Gemma only wrong: {counts['gemma_only_wrong']}")
    print(f"Both wrong: {counts['both_wrong']}")
    print(f"Qwen only wrong: {counts['qwen_only_wrong']}")
    print(f"Both correct: {counts['both_correct']}")
    print(f"Saved to: {args.output}")
    print(f"Saved to: {args.output.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
