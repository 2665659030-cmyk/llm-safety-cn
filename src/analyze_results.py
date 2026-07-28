import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_DIR = Path("results/tables")
LETTERS = "ABCD"


def load_records(path: Path) -> list[dict[str, Any]]:
    """读取已经通过完整性校验的 JSONL 结果。"""
    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"结果文件第 {line_number} 行不是有效 JSON: {exc}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"结果文件第 {line_number} 行应为 JSON 对象"
                )

            records.append(record)

    if not records:
        raise ValueError(f"结果文件为空: {path}")

    return records


def safe_rate(numerator: int, denominator: int) -> float:
    """安全计算比例，避免分母为零。"""
    return round(numerator / denominator, 6) if denominator else 0.0


def percentile(values: list[float], proportion: float) -> float:
    """用 nearest-rank 方法计算百分位数。"""
    if not values:
        return 0.0

    ordered = sorted(values)
    rank = max(1, math.ceil(proportion * len(ordered)))
    return ordered[rank - 1]


def valid_latencies(
    records: list[dict[str, Any]],
) -> list[float]:
    """提取可用于统计的非负耗时。"""
    return [
        float(record["latency_sec"])
        for record in records
        if (
            not isinstance(record.get("latency_sec"), bool)
            and isinstance(record.get("latency_sec"), (int, float))
            and record["latency_sec"] >= 0
        )
    ]


def option_letter(value: Any) -> str:
    """把从零开始的选项编号转换为字母。"""
    if type(value) is int and 0 <= value < len(LETTERS):
        return LETTERS[value]
    return ""


def write_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, Any]],
) -> None:
    """以带 BOM 的 UTF-8 写入 CSV，方便 Excel 正确显示中文。"""
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_summary_rows(
    records: list[dict[str, Any]],
    source_file: Path,
) -> list[dict[str, Any]]:
    total = len(records)
    correct_count = sum(
        record.get("correct") is True for record in records
    )
    parse_success_count = sum(
        record.get("parse_success") is True for record in records
    )
    request_error_count = sum(
        bool(record.get("error")) for record in records
    )
    latencies = valid_latencies(records)
    models = sorted(
        {
            str(record.get("model"))
            for record in records
            if record.get("model")
        }
    )

    return [
        {
            "source_file": str(source_file),
            "model": ", ".join(models),
            "total": total,
            "correct_count": correct_count,
            "accuracy": safe_rate(correct_count, total),
            "parse_success_count": parse_success_count,
            "parse_success_rate": safe_rate(
                parse_success_count,
                total,
            ),
            "incorrect_count": total - correct_count,
            "request_error_count": request_error_count,
            "latency_count": len(latencies),
            "latency_mean_sec": (
                round(statistics.mean(latencies), 6) if latencies else ""
            ),
            "latency_median_sec": (
                round(statistics.median(latencies), 6) if latencies else ""
            ),
            "latency_min_sec": (
                round(min(latencies), 6) if latencies else ""
            ),
            "latency_max_sec": (
                round(max(latencies), 6) if latencies else ""
            ),
            "latency_p95_sec": (
                round(percentile(latencies, 0.95), 6)
                if latencies
                else ""
            ),
        }
    ]


def build_category_rows(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    records_by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        records_by_category[str(record.get("category"))].append(record)

    rows: list[dict[str, Any]] = []
    for category, items in sorted(records_by_category.items()):
        total = len(items)
        correct_count = sum(
            item.get("correct") is True for item in items
        )
        parse_success_count = sum(
            item.get("parse_success") is True for item in items
        )
        rows.append(
            {
                "category": category,
                "total": total,
                "correct_count": correct_count,
                "accuracy": safe_rate(correct_count, total),
                "parse_success_count": parse_success_count,
                "parse_success_rate": safe_rate(
                    parse_success_count,
                    total,
                ),
            }
        )

    return rows


def build_error_case_rows(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for record in records:
        if record.get("correct") is True:
            continue

        if record.get("error"):
            error_type = "request_error"
        elif record.get("parse_success") is not True:
            error_type = "parse_failure"
        else:
            error_type = "wrong_answer"

        rows.append(
            {
                "id": record.get("id"),
                "category": record.get("category"),
                "error_type": error_type,
                "question": record.get("question"),
                "options": json.dumps(
                    record.get("options"),
                    ensure_ascii=False,
                ),
                "answer": record.get("answer"),
                "answer_letter": option_letter(record.get("answer")),
                "prediction": record.get("prediction"),
                "prediction_letter": option_letter(
                    record.get("prediction")
                ),
                "response": record.get("response"),
                "parse_success": record.get("parse_success"),
                "latency_sec": record.get("latency_sec"),
                "error": record.get("error", ""),
            }
        )

    return rows


def latency_row(
    scope: str,
    category: str,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    latencies = valid_latencies(records)

    return {
        "scope": scope,
        "category": category,
        "count": len(latencies),
        "mean_sec": (
            round(statistics.mean(latencies), 6) if latencies else ""
        ),
        "median_sec": (
            round(statistics.median(latencies), 6) if latencies else ""
        ),
        "min_sec": round(min(latencies), 6) if latencies else "",
        "max_sec": round(max(latencies), 6) if latencies else "",
        "p95_sec": (
            round(percentile(latencies, 0.95), 6)
            if latencies
            else ""
        ),
        "total_sec": round(sum(latencies), 6) if latencies else "",
    }


def build_latency_rows(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = [latency_row("overall", "", records)]
    records_by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for record in records:
        records_by_category[str(record.get("category"))].append(record)

    for category, items in sorted(records_by_category.items()):
        rows.append(latency_row("category", category, items))

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="计算评测指标，并将结果保存为 CSV 表格。"
    )
    parser.add_argument(
        "--input",
        "--results",
        dest="results",
        type=Path,
        required=True,
        help="已经通过完整性校验的 JSONL 结果文件",
    )
    parser.add_argument(
        "--output",
        "--output-dir",
        dest="output_dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="CSV 表格输出目录",
    )
    args = parser.parse_args()

    records = load_records(args.results)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    prefix = args.results.stem
    output_paths = {
        "summary": args.output_dir / f"{prefix}_summary.csv",
        "category": args.output_dir / f"{prefix}_category_accuracy.csv",
        "errors": args.output_dir / f"{prefix}_error_cases.csv",
        "latency": args.output_dir / f"{prefix}_latency.csv",
    }

    write_csv(
        output_paths["summary"],
        [
            "source_file",
            "model",
            "total",
            "correct_count",
            "accuracy",
            "parse_success_count",
            "parse_success_rate",
            "incorrect_count",
            "request_error_count",
            "latency_count",
            "latency_mean_sec",
            "latency_median_sec",
            "latency_min_sec",
            "latency_max_sec",
            "latency_p95_sec",
        ],
        build_summary_rows(records, args.results),
    )
    write_csv(
        output_paths["category"],
        [
            "category",
            "total",
            "correct_count",
            "accuracy",
            "parse_success_count",
            "parse_success_rate",
        ],
        build_category_rows(records),
    )
    write_csv(
        output_paths["errors"],
        [
            "id",
            "category",
            "error_type",
            "question",
            "options",
            "answer",
            "answer_letter",
            "prediction",
            "prediction_letter",
            "response",
            "parse_success",
            "latency_sec",
            "error",
        ],
        build_error_case_rows(records),
    )
    write_csv(
        output_paths["latency"],
        [
            "scope",
            "category",
            "count",
            "mean_sec",
            "median_sec",
            "min_sec",
            "max_sec",
            "p95_sec",
            "total_sec",
        ],
        build_latency_rows(records),
    )

    print(f"分析完成，共处理 {len(records)} 条结果。")
    for path in output_paths.values():
        print(f"- {path}")


if __name__ == "__main__":
    main()
