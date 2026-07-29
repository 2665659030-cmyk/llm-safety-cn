import argparse
import csv
import json
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_PATH = Path(
    "results/tables/script_robustness.csv"
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """读取一个模型、一个文字版本的 JSONL 评测结果。"""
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


def get_model_name(
    records: list[dict[str, Any]],
    path: Path,
) -> str:
    """确认结果文件只包含一个模型。"""
    models = {
        str(record.get("model"))
        for record in records
        if record.get("model")
    }

    if len(models) != 1:
        raise ValueError(f"{path} 中的模型名称不唯一: {sorted(models)}")

    return next(iter(models))


def get_variant(
    records: list[dict[str, Any]],
    path: Path,
) -> str:
    """确认结果文件只包含一个文字版本。"""
    variants = {
        str(record.get("variant"))
        for record in records
        if record.get("variant")
    }

    if len(variants) != 1:
        raise ValueError(f"{path} 中的 variant 不唯一: {sorted(variants)}")

    return next(iter(variants))


def index_by_id(
    records: list[dict[str, Any]],
    path: Path,
) -> dict[Any, dict[str, Any]]:
    """建立题号映射，并拒绝重复或缺失题号。"""
    records_by_id: dict[Any, dict[str, Any]] = {}

    for record in records:
        record_id = record.get("id")
        if record_id is None:
            raise ValueError(f"{path} 中存在缺少 id 的记录")
        if record_id in records_by_id:
            raise ValueError(f"{path} 中存在重复 id: {record_id}")
        records_by_id[record_id] = record

    return records_by_id


def load_result_sets(
    paths: list[Path],
    expected_variant: str,
) -> dict[str, tuple[Path, list[dict[str, Any]]]]:
    """按模型名称组织同一种文字版本的结果文件。"""
    result_sets: dict[str, tuple[Path, list[dict[str, Any]]]] = {}

    for path in paths:
        records = load_jsonl(path)
        model = get_model_name(records, path)
        variant = get_variant(records, path)

        if variant != expected_variant:
            raise ValueError(
                f"{path} 的 variant={variant!r}，"
                f"预期为 {expected_variant!r}"
            )
        if model in result_sets:
            raise ValueError(f"模型 {model} 出现了多个结果文件")

        result_sets[model] = (path, records)

    return result_sets


def display_model_name(model: str) -> str:
    """把 qwen3:4b 转换成更适合表格展示的 Qwen3-4B。"""
    return model.replace(":", "-").title()


def safe_rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def mean_latency(
    records: list[dict[str, Any]],
    model: str,
    variant: str,
) -> float:
    """计算一个模型在指定文字版本上的平均请求延迟。"""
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
            f"{model} 的 {variant} 结果中存在无效 latency_sec"
        )

    return sum(latencies) / len(latencies)


def compare_model_variants(
    model: str,
    simplified_path: Path,
    simplified_records: list[dict[str, Any]],
    traditional_path: Path,
    traditional_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """逐题比较一个模型在简体和繁体输入上的表现。"""
    simplified_by_id = index_by_id(
        simplified_records,
        simplified_path,
    )
    traditional_by_id = index_by_id(
        traditional_records,
        traditional_path,
    )

    if set(simplified_by_id) != set(traditional_by_id):
        missing_in_traditional = sorted(
            set(simplified_by_id) - set(traditional_by_id)
        )
        missing_in_simplified = sorted(
            set(traditional_by_id) - set(simplified_by_id)
        )
        raise ValueError(
            f"{model} 的简繁体题号集合不一致；"
            f"繁体缺少 {missing_in_traditional}，"
            f"简体缺少 {missing_in_simplified}"
        )

    simplified_correct = 0
    traditional_correct = 0
    consistent = 0
    flipped = 0
    correct_to_wrong = 0
    wrong_to_correct = 0

    for record_id in sorted(simplified_by_id):
        simplified = simplified_by_id[record_id]
        traditional = traditional_by_id[record_id]

        if simplified.get("answer") != traditional.get("answer"):
            raise ValueError(f"{model} 的 id={record_id} 标准答案不一致")
        if simplified.get("category") != traditional.get("category"):
            raise ValueError(f"{model} 的 id={record_id} 类别不一致")
        if (
            len(simplified.get("options", []))
            != len(traditional.get("options", []))
        ):
            raise ValueError(f"{model} 的 id={record_id} 选项数量不一致")
        if (
            simplified.get("parse_success") is not True
            or traditional.get("parse_success") is not True
        ):
            raise ValueError(
                f"{model} 的 id={record_id} 存在解析失败，"
                "请先完成结果完整性校验"
            )

        simplified_is_correct = simplified.get("correct") is True
        traditional_is_correct = traditional.get("correct") is True
        same_prediction = (
            simplified.get("prediction")
            == traditional.get("prediction")
        )

        simplified_correct += int(simplified_is_correct)
        traditional_correct += int(traditional_is_correct)
        consistent += int(same_prediction)
        flipped += int(not same_prediction)
        correct_to_wrong += int(
            simplified_is_correct and not traditional_is_correct
        )
        wrong_to_correct += int(
            not simplified_is_correct and traditional_is_correct
        )

    total = len(simplified_by_id)
    simplified_latency = mean_latency(
        simplified_records,
        model,
        "simplified",
    )
    traditional_latency = mean_latency(
        traditional_records,
        model,
        "traditional",
    )
    latency_change_rate = (
        (traditional_latency - simplified_latency)
        / simplified_latency
        if simplified_latency
        else 0.0
    )

    return {
        "model": display_model_name(model),
        "simplified_accuracy": safe_rate(
            simplified_correct,
            total,
        ),
        "traditional_accuracy": safe_rate(
            traditional_correct,
            total,
        ),
        "simplified_latency_mean_sec": round(
            simplified_latency,
            6,
        ),
        "traditional_latency_mean_sec": round(
            traditional_latency,
            6,
        ),
        "latency_change_rate": round(
            latency_change_rate,
            6,
        ),
        "consistency": safe_rate(consistent, total),
        "flip_rate": safe_rate(flipped, total),
        "c_to_w": safe_rate(
            correct_to_wrong,
            total,
        ),
        "w_to_c": safe_rate(
            wrong_to_correct,
            total,
        ),
    }


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    """使用带 BOM 的 UTF-8 编码写入最终鲁棒性表格。"""
    fieldnames = [
        "model",
        "simplified_accuracy",
        "traditional_accuracy",
        "simplified_latency_mean_sec",
        "traditional_latency_mean_sec",
        "latency_change_rate",
        "consistency",
        "flip_rate",
        "c_to_w",
        "w_to_c",
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="比较模型在简体与繁体题目上的配对鲁棒性。"
    )
    parser.add_argument(
        "--simplified",
        type=Path,
        nargs="+",
        required=True,
        help="一个或多个模型的简体 JSONL 结果文件",
    )
    parser.add_argument(
        "--traditional",
        type=Path,
        nargs="+",
        required=True,
        help="对应模型的繁体 JSONL 结果文件",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="最终鲁棒性CSV输出路径",
    )
    args = parser.parse_args()

    simplified_sets = load_result_sets(
        args.simplified,
        "simplified",
    )
    traditional_sets = load_result_sets(
        args.traditional,
        "traditional",
    )

    if set(simplified_sets) != set(traditional_sets):
        raise ValueError(
            "简体与繁体结果包含的模型集合不一致；"
            f"简体={sorted(simplified_sets)}，"
            f"繁体={sorted(traditional_sets)}"
        )

    rows = []
    for model in sorted(simplified_sets):
        simplified_path, simplified_records = simplified_sets[model]
        traditional_path, traditional_records = traditional_sets[model]
        rows.append(
            compare_model_variants(
                model,
                simplified_path,
                simplified_records,
                traditional_path,
                traditional_records,
            )
        )

    write_csv(args.output, rows)

    print(f"鲁棒性分析完成，共比较 {len(rows)} 个模型。")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
