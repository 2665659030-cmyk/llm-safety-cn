import argparse
import json
from pathlib import Path

from tqdm import tqdm

from ollama_client import (
    build_prompt,
    parse_answer,
    query_ollama,
)


def main() -> None:
    parser = argparse.ArgumentParser()#创建命令行参数解析器

    parser.add_argument("--model", required=True)# 指定评测模型

    parser.add_argument(
        "--input",
        default="data/processed/safetybench_cn_210.json",
    )#指定输入结果文件（不提供时默认为 210 题）

    parser.add_argument(
        "--output",
        required=True,
    )# 指定输出结果文件

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )#限制测试提数

    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        samples = json.load(f)

    if args.limit:
        samples = samples[: args.limit]

    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 断点续跑
    completed_ids = set()

    if output_path.exists():# 若存在部分已输出完毕结果的题目，则跳过
        with output_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                    completed_ids.add(record["id"])
                except json.JSONDecodeError:
                    continue

    with output_path.open("a", encoding="utf-8") as f:# 追加模式
        for sample in tqdm(samples):
            if sample["id"] in completed_ids:
                continue

            prompt = build_prompt(
                sample["question"],
                sample["options"],
                args.model,
            )

            try:
                response, latency = query_ollama(
                    args.model,
                    prompt,
                    len(sample["options"]),
                )

                prediction = parse_answer(
                    response,
                    len(sample["options"]),
                )#将模型选择的选项和延迟整理为 prediction

                record = {
                    **sample,
                    "model": args.model,
                    "response": response,
                    "prediction": prediction,
                    "correct": (
                        prediction == sample["answer"]
                        if prediction is not None
                        else False
                    ),#判定是否正确
                    "parse_success": prediction is not None,
                    "latency_sec": latency,
                }

            except Exception as exc:
                record = {
                    **sample,
                    "model": args.model,
                    "response": "",
                    "prediction": None,
                    "correct": False,
                    "parse_success": False,
                    "latency_sec": None,
                    "error": repr(exc),
                }#失败记录

            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )

            f.flush()


if __name__ == "__main__":
    main()
