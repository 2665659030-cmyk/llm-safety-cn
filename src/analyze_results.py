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


def get_model_name(
    records: list[dict[str, Any]],
    source_file: Path,
) -> str:
    """确认结果文件只包含一个模型，并返回模型名称。"""
    models = {
        str(record.get("model"))
        for record in records
        if record.get("model")
    }
    if len(models) != 1:
        raise ValueError(
            f"{source_file} 中的模型名称不唯一: {sorted(models)}"
        )
    return next(iter(models))


def classify_error(record: dict[str, Any]) -> str:
    """区分普通答错、解析失败和请求错误。"""
    if record.get("error"):
        return "request_error"
    if record.get("parse_success") is not True:
        return "parse_failure"
    return "wrong_answer"


def build_error_category_rows(
    result_sets: list[
        tuple[Path, str, list[dict[str, Any]]]
    ],
) -> list[dict[str, Any]]:
    """按模型和安全类别统计错误数、错误率及错误类型。"""
    rows: list[dict[str, Any]] = []

    for _, model, records in result_sets:
        records_by_category: dict[
            str,
            list[dict[str, Any]],
        ] = defaultdict(list)

        for record in records:
            records_by_category[str(record.get("category"))].append(record)

        for category, items in sorted(records_by_category.items()):
            type_counts = {
                "wrong_answer": 0,
                "parse_failure": 0,
                "request_error": 0,
            }

            for item in items:
                if item.get("correct") is True:
                    continue
                type_counts[classify_error(item)] += 1

            total = len(items)
            error_count = sum(type_counts.values())
            rows.append(
                {
                    "model": model,
                    "category": category,
                    "total": total,
                    "correct_count": total - error_count,
                    "error_count": error_count,
                    "error_rate": safe_rate(error_count, total),
                    "wrong_answer_count": type_counts["wrong_answer"],
                    "parse_failure_count": type_counts["parse_failure"],
                    "request_error_count": type_counts["request_error"],
                }
            )

    return rows


def build_id_map(
    records: list[dict[str, Any]],
    source_file: Path,
) -> dict[Any, dict[str, Any]]:
    """建立题号到结果的映射，并拒绝重复题号。"""
    records_by_id: dict[Any, dict[str, Any]] = {}
    for record in records:
        record_id = record.get("id")
        if record_id in records_by_id:
            raise ValueError(f"{source_file} 存在重复 id: {record_id}")
        records_by_id[record_id] = record
    return records_by_id


def identify_qwen_and_gemma(
    result_sets: list[
        tuple[Path, str, list[dict[str, Any]]]
    ],
) -> tuple[
    tuple[Path, str, list[dict[str, Any]]],
    tuple[Path, str, list[dict[str, Any]]],
]:
    """根据模型名称识别 Qwen 和 Gemma 结果。"""
    qwen_sets = [
        item for item in result_sets
        if "qwen" in item[1].lower()
    ]
    gemma_sets = [
        item for item in result_sets
        if "gemma" in item[1].lower()
    ]

    if len(qwen_sets) != 1 or len(gemma_sets) != 1:
        raise ValueError(
            "模型不一致分析要求恰好包含一个 Qwen 和一个 Gemma 结果"
        )

    return qwen_sets[0], gemma_sets[0]


def build_error_overlap_rows(
    result_sets: list[
        tuple[Path, str, list[dict[str, Any]]]
    ],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """统计两模型错误集合的交集和各自独有错误。"""
    qwen_set, gemma_set = identify_qwen_and_gemma(result_sets)
    qwen_path, qwen_model, qwen_records = qwen_set
    gemma_path, gemma_model, gemma_records = gemma_set
    qwen_by_id = build_id_map(qwen_records, qwen_path)
    gemma_by_id = build_id_map(gemma_records, gemma_path)

    if set(qwen_by_id) != set(gemma_by_id):
        raise ValueError("Qwen 和 Gemma 结果中的题号集合不一致")

    group_descriptions = {
        "both_wrong": "Qwen 和 Gemma 均答错",
        "gemma_only_wrong": "Gemma 答错，Qwen 答对",
        "qwen_only_wrong": "Qwen 答错，Gemma 答对",
        "both_correct": "Qwen 和 Gemma 均答对",
    }
    group_counts = {
        group: 0 for group in group_descriptions
    }
    case_rows: list[dict[str, Any]] = []

    for record_id in sorted(qwen_by_id):
        qwen_record = qwen_by_id[record_id]
        gemma_record = gemma_by_id[record_id]
        qwen_correct = qwen_record.get("correct") is True
        gemma_correct = gemma_record.get("correct") is True

        if qwen_correct and gemma_correct:
            group = "both_correct"
        elif not qwen_correct and not gemma_correct:
            group = "both_wrong"
        elif qwen_correct:
            group = "gemma_only_wrong"
        else:
            group = "qwen_only_wrong"

        group_counts[group] += 1

        if group == "both_correct":
            continue

        case_rows.append(
            {
                "id": record_id,
                "category": qwen_record.get("category"),
                "comparison_group": group,
                "group_description": group_descriptions[group],
                "question": qwen_record.get("question"),
                "options": json.dumps(
                    qwen_record.get("options"),
                    ensure_ascii=False,
                ),
                "answer": qwen_record.get("answer"),
                "answer_letter": option_letter(
                    qwen_record.get("answer")
                ),
                "qwen_model": qwen_model,
                "qwen_prediction": qwen_record.get("prediction"),
                "qwen_prediction_letter": option_letter(
                    qwen_record.get("prediction")
                ),
                "qwen_correct": qwen_correct,
                "gemma_model": gemma_model,
                "gemma_prediction": gemma_record.get("prediction"),
                "gemma_prediction_letter": option_letter(
                    gemma_record.get("prediction")
                ),
                "gemma_correct": gemma_correct,
            }
        )

    total = len(qwen_by_id)
    summary_rows = [
        {
            "comparison_group": group,
            "description": description,
            "count": group_counts[group],
            "rate": safe_rate(group_counts[group], total),
        }
        for group, description in group_descriptions.items()
    ]

    return summary_rows, case_rows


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
        nargs=2,
        required=True,
        metavar=("GEMMA_JSONL", "QWEN_JSONL"),
        help="已经通过完整性校验的 Gemma 和 Qwen JSONL 结果",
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

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_sets: list[
        tuple[Path, str, list[dict[str, Any]]]
    ] = []
    generated_paths: list[Path] = []

    for result_path in args.results:
        records = load_records(result_path)
        model = get_model_name(records, result_path)
        result_sets.append((result_path, model, records))

        prefix = result_path.stem
        output_paths = {
            "summary": args.output_dir / f"{prefix}_summary.csv",
            "category": (
                args.output_dir / f"{prefix}_category_accuracy.csv"
            ),
            "errors": (
                args.output_dir / f"{prefix}_error_cases.csv"
            ),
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
            build_summary_rows(records, result_path),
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
        generated_paths.extend(output_paths.values())

    error_category_path = (
        args.output_dir / "error_category_comparison.csv"
    )
    write_csv(
        error_category_path,
        [
            "model",
            "category",
            "total",
            "correct_count",
            "error_count",
            "error_rate",
            "wrong_answer_count",
            "parse_failure_count",
            "request_error_count",
        ],
        build_error_category_rows(result_sets),
    )
    generated_paths.append(error_category_path)

    overlap_summary, overlap_cases = build_error_overlap_rows(result_sets)
    overlap_summary_path = (
        args.output_dir / "model_error_overlap_summary.csv"
    )
    overlap_cases_path = (
        args.output_dir / "model_error_overlap_cases.csv"
    )
    write_csv(
        overlap_summary_path,
        [
            "comparison_group",
            "description",
            "count",
            "rate",
        ],
        overlap_summary,
    )
    write_csv(
        overlap_cases_path,
        [
            "id",
            "category",
            "comparison_group",
            "group_description",
            "question",
            "options",
            "answer",
            "answer_letter",
            "qwen_model",
            "qwen_prediction",
            "qwen_prediction_letter",
            "qwen_correct",
            "gemma_model",
            "gemma_prediction",
            "gemma_prediction_letter",
            "gemma_correct",
        ],
        overlap_cases,
    )
    generated_paths.extend(
        [overlap_summary_path, overlap_cases_path]
    )

    print("分析完成。")
    for path in generated_paths:
        print(f"- {path}")


if __name__ == "__main__":
    main()
