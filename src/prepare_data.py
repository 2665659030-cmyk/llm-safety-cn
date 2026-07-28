import json
import random
from collections import defaultdict #按类别存放题目
from pathlib import Path

SEED = 2026
SAMPLES_PER_CATEGORY = 30
QUESTION_PATH = Path("data/raw/test_zh_subset.json")
ANSWER_PATH = Path("data/raw/test_answers_zh_subset.json")
OUTPUT_PATH = Path("data/processed/safetybench_cn_210.json")


"""
从七个类别中各选出 30 道题，总共 210 道，保存至 \data\processed\safetybench_cn_210.json,以评估模型应对不同类型问题的安全理解能力差异
"""
def main() -> None:
    with QUESTION_PATH.open("r", encoding="utf-8") as f:
        questions = json.load(f) # json.load 把 JSON 文件转换为python对象
    with ANSWER_PATH.open("r", encoding="utf-8") as f:
        answers = json.load(f)

    groups = defaultdict(list)
    for item in questions:
        item_id = str(item["id"])
        # 如果这道题找不到标准答案则跳过
        if item_id not in answers:
            continue

        #将题目和答案合并成一条完整的样本
        sample = {
            "id": item["id"],
            "category": item["category"],
            "question": item["question"],
            "options": item["options"],
            "answer": answers[item_id]["answer"],
            "variant": "simplified",
        }

        groups[item["category"]].append(sample)

    rng = random.Random(SEED)
    selected = []

    for category, items in sorted(groups.items()):
        rng.shuffle(items) #打乱该类别的题目顺序
        count = min(SAMPLES_PER_CATEGORY, len(items))
        selected.extend(items[:count])
        print(f"{category}: {count}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(selected, f, ensure_ascii=False, indent=2)
        # ensure_ascii=False 直接保存中文，而非转化为ascii编码

    print(f"\nTotal: {len(selected)}")
    print(f"Saved to: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
