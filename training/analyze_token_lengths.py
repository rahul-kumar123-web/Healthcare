
import os
import json
import numpy as np
from transformers import AutoTokenizer

# Offline mode
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

MODEL_PATH = "models/qwen2.5-0.5b"

print("Loading local tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

print("Tokenizer loaded successfully!")

report = {}

for split in ["train", "validation"]:

    path = f"datasets/sft/{split}.jsonl"

    lengths = []

    with open(path, "r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            record = json.loads(line)

            text = tokenizer.apply_chat_template(
                record["messages"],
                tokenize=False,
                add_generation_prompt=False
            )

            tokens = tokenizer(
                text,
                add_special_tokens=False,
                truncation=False
            )["input_ids"]

            lengths.append(len(tokens))

    lengths = np.array(lengths)

    print("\n" + "=" * 45)
    print(split.upper(), "TOKEN LENGTH ANALYSIS")
    print("=" * 45)

    print("Total examples:", len(lengths))
    print("Minimum tokens:", int(lengths.min()))
    print("Maximum tokens:", int(lengths.max()))
    print("Average tokens:", round(lengths.mean(), 2))
    print("Median tokens:", np.median(lengths))

    print("\nPercentiles:")

    for p in [90, 95, 99]:

        print(
            f"P{p}:",
            round(np.percentile(lengths, p), 2)
        )

    coverage = {}

    print("\nToken limit coverage:")

    for limit in [256, 384, 512, 768, 1024]:

        valid = int(np.sum(lengths <= limit))

        excluded = len(lengths) - valid

        percentage = valid / len(lengths) * 100

        print(
            f"{limit} tokens: "
            f"{valid}/{len(lengths)} "
            f"({percentage:.2f}%) | "
            f"Excluded: {excluded}"
        )

        coverage[str(limit)] = {
            "usable": valid,
            "excluded": excluded,
            "percentage": round(percentage, 2)
        }

    report[split] = {
        "total_examples": len(lengths),
        "minimum_tokens": int(lengths.min()),
        "maximum_tokens": int(lengths.max()),
        "average_tokens": round(float(lengths.mean()), 2),
        "coverage": coverage
    }

output_file = "evaluation/token_length_report.json"

with open(output_file, "w", encoding="utf-8") as file:

    json.dump(report, file, indent=4)

print("\nToken length analysis completed!")
print("Report saved to:", output_file)
