import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


"""完整性校验。"""
DEFAULT_INPUT_PATH = Path("data/processed/safetybench_cn_210.json")
# 检验对象

REQUIRED_FIELDS = {
    "id",
    "category",
    "question",
    "options",
    "answer",
    "variant",
    "model",
    "response",
    "prediction",
    "correct",
    # 模型给出的答案格式是否正确
    "parse_success",
    "latency_sec",
}

SOURCE_FIELDS = (
    "category",
    "question",
    "options",
    "answer",
    # 测试版本：简体/繁体
    "variant",
)


def load_input_samples(
    path: Path,
    errors: list[str],
) -> list[dict[str, Any]]:
    """读取作为校验基准的评测题库。"""
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"无法读取评测题库 {path}: {exc}")
        return []

    if not isinstance(data, list):
        errors.append(
            f"评测题库最外层应为列表，实际为 {type(data).__name__}"
        )
        return []

    return data


def load_result_records(
    path: Path,
    errors: list[str],
    warnings: list[str],
) -> list[dict[str, Any]]:
    """逐行读取 JSONL 结果，并报告损坏行。"""
    records: list[dict[str, Any]] = []

    try:
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    warnings.append(f"结果文件第 {line_number} 行为空行")
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append(
                        f"结果文件第 {line_number} 行不是有效 JSON: {exc}"
                    )
                    continue

                if not isinstance(record, dict):
                    errors.append(
                        f"结果文件第 {line_number} 行应为 JSON 对象"
                    )
                    continue

                record["_line_number"] = line_number
                records.append(record)
    except OSError as exc:
        errors.append(f"无法读取结果文件 {path}: {exc}")

    return records


def build_unique_id_map(
    records: list[dict[str, Any]],
    label: str,
    errors: list[str],
) -> dict[Any, dict[str, Any]]:
    """建立 id 到记录的映射，并检查缺失或重复 id。"""
    records_by_id: dict[Any, dict[str, Any]] = {}

    for index, record in enumerate(records, start=1):
        record_id = record.get("id")

        if record_id is None:
            location = record.get("_line_number", index)
            errors.append(f"{label}第 {location} 条缺少 id")
            continue

        if record_id in records_by_id:
            errors.append(f"{label}存在重复 id: {record_id}")
            continue

        records_by_id[record_id] = record

    return records_by_id


def validate_record(
    record: dict[str, Any],
    source: dict[str, Any],
    errors: list[str],
) -> None:
    """校验单条结果的字段、来源和内部逻辑是否一致。"""
    record_id = record.get("id")
    prefix = f"id={record_id}"

    # 缺失字段
    missing_fields = REQUIRED_FIELDS - record.keys()
    if missing_fields:
        errors.append(
            f"{prefix} 缺少字段: {', '.join(sorted(missing_fields))}"
        )

    # 与评测题库比较部分字段
    for field in SOURCE_FIELDS:
        if record.get(field) != source.get(field):
            errors.append(f"{prefix} 的 {field} 与评测题库不一致")

    options = record.get("options")
    if not isinstance(options, list) or not options:
        errors.append(f"{prefix} 的 options 应为非空列表")
        return

    if not all(isinstance(option, str) for option in options):
        errors.append(f"{prefix} 的 options 必须全部是字符串")

    answer = record.get("answer")
    if type(answer) is not int or not 0 <= answer < len(options):
        errors.append(
            f"{prefix} 的标准答案 {answer!r} 超出选项范围"
        )

    model = record.get("model")
    if not isinstance(model, str) or not model.strip():
        errors.append(f"{prefix} 的 model 应为非空字符串")

    # 根据 response 重新计算 prediction 并核对
    response = record.get("response")
    selected_option = None

    if not isinstance(response, str):
        errors.append(f"{prefix} 的 response 应为字符串")
    else:
        try:
            response_data = json.loads(response)
            selected_option = response_data["selected_option"]
        except (json.JSONDecodeError, KeyError, TypeError):
            errors.append(f"{prefix} 的 response 不是有效的结构化选项回复")

    allowed_options = list("ABCD"[: len(options)])
    expected_prediction = None

    if selected_option is not None:
        if (
            not isinstance(selected_option, str)
            or selected_option not in allowed_options
        ):
            errors.append(
                f"{prefix} 的 selected_option={selected_option!r} "
                f"不在允许范围 {allowed_options} 中"
            )
        else:
            expected_prediction = ord(selected_option) - ord("A")

    prediction = record.get("prediction")
    if prediction != expected_prediction:
        errors.append(
            f"{prefix} 的 prediction={prediction!r}，"
            f"根据 response 重新计算应为 {expected_prediction!r}"
        )

    # 验证 parse_success
    expected_parse_success = expected_prediction is not None
    if record.get("parse_success") is not expected_parse_success:
        errors.append(
            f"{prefix} 的 parse_success 与 response 解析结果不一致"
        )

    # 验证 correct
    expected_correct = (
        expected_prediction == answer
        if expected_prediction is not None and type(answer) is int
        else False
    )
    if record.get("correct") is not expected_correct:
        errors.append(
            f"{prefix} 的 correct={record.get('correct')!r}，"
            f"重新计算应为 {expected_correct}"
        )

    # 验证 latency
    latency = record.get("latency_sec")
    if (
        isinstance(latency, bool)
        or not isinstance(latency, (int, float))
        or latency < 0
    ):
        errors.append(f"{prefix} 的 latency_sec 应为非负数字")

    if record.get("error"):
        errors.append(f"{prefix} 含有请求错误: {record['error']}")


def print_issues(
    title: str,
    issues: list[str],
    max_issues: int,
) -> None:
    if not issues:
        return

    print(f"\n{title}（{len(issues)} 项）")
    for issue in issues[:max_issues]:
        print(f"- {issue}")

    hidden_count = len(issues) - max_issues
    if hidden_count > 0:
        print(f"- 其余 {hidden_count} 项已省略")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="校验 SafetyBench JSONL 结果的完整性与内部一致性。"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="作为基准的评测题库 JSON 文件",
    )
    parser.add_argument(
        "--results",
        "--output",
        dest="results",
        type=Path,
        required=True,
        help="待校验的 JSONL 结果文件",
    )
    parser.add_argument(
        "--max-issues",
        type=int,
        default=20,
        help="每类最多展示多少条问题",
    )
    args = parser.parse_args()

    errors: list[str] = []
    warnings: list[str] = []

    samples = load_input_samples(args.input, errors)
    records = load_result_records(args.results, errors, warnings)

    samples_by_id = build_unique_id_map(samples, "评测题库", errors)
    records_by_id = build_unique_id_map(records, "结果文件", errors)

    expected_ids = set(samples_by_id)
    actual_ids = set(records_by_id)
    missing_ids = sorted(expected_ids - actual_ids)
    extra_ids = sorted(actual_ids - expected_ids)

    if missing_ids:
        errors.append(
            f"结果文件缺少 {len(missing_ids)} 道题，id={missing_ids}"
        )
    if extra_ids:
        errors.append(
            f"结果文件多出 {len(extra_ids)} 道题，id={extra_ids}"
        )

    for record_id in sorted(expected_ids & actual_ids):
        validate_record(
            records_by_id[record_id],
            samples_by_id[record_id],
            errors,
        )

    input_category_counts = Counter(
        sample.get("category") for sample in samples
    )
    result_category_counts = Counter(
        record.get("category") for record in records
    )
    if result_category_counts != input_category_counts:
        errors.append(
            "结果文件的类别数量与评测题库不一致："
            f"预期 {dict(input_category_counts)}，"
            f"实际 {dict(result_category_counts)}"
        )

    models = {
        record.get("model")
        for record in records
        if isinstance(record.get("model"), str)
    }
    if len(models) > 1:
        warnings.append(f"结果文件中混有多个模型: {sorted(models)}")

    print("完整性校验")
    print(f"- 评测题库：{args.input}")
    print(f"- 结果文件：{args.results}")
    print(f"- 预期记录：{len(samples)}")
    print(f"- 实际记录：{len(records)}")
    print(f"- 唯一题号：{len(records_by_id)}")

    print_issues("错误", errors, args.max_issues)
    print_issues("警告", warnings, args.max_issues)

    if errors:
        print("\n校验结论：失败，结果暂不应进入正式分析。")
        return 1

    print("\n校验结论：通过，可以进入后续统计分析。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
