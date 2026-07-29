import argparse
import json
from pathlib import Path

from opencc import OpenCC


DEFAULT_INPUT_PATH = Path(
    "data/processed/safetybench_cn_210.json"
)
DEFAULT_OUTPUT_PATH = Path(
    "data/processed/safetybench_cn_210_traditional.json"
)


def convert_sample(
    sample: dict,
    converter: OpenCC,
) -> dict:
    """将一道题的题干和选项转换为繁体中文。"""
    converted = sample.copy()
    converted["question"] = converter.convert(sample["question"])
    converted["options"] = [
        converter.convert(option)
        for option in sample["options"]
    ]
    converted["variant"] = "traditional"
    return converted


def main() -> None:
    parser = argparse.ArgumentParser(
        description="将处理后的简体中文评测题转换为繁体中文。"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="简体中文题目JSON文件",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="繁体中文题目JSON文件",
    )
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8") as file:
        samples = json.load(file)

    converter = OpenCC("s2t")
    converted_samples = [
        convert_sample(sample, converter)
        for sample in samples
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        json.dump(
            converted_samples,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Converted: {len(converted_samples)} samples")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
