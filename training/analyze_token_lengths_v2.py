
import os

# Offline configuration
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import json
import numpy as np

from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer

# Configuration
MODEL_PATH = "models/qwen2.5-0.5b"

DATA_DIR = Path("datasets/sft_v2")

REPORT_PATH = Path(
    "evaluation/token_length_v2_report.json"
)

TOKEN_LIMITS = [
    256,
    384,
    512,
    768,
    1024
]

# Keep test dataset untouched
SPLITS = [
    "train",
    "validation"
]

print("=" * 50)
print("MEDAL V2 TOKEN LENGTH ANALYSIS")
print("=" * 50)

# Load local tokenizer
print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

print("Tokenizer loaded successfully!")

report = {}

for split in SPLITS:

    input_path = DATA_DIR / f"{split}.jsonl"

    print(f"\nAnalyzing {split} dataset...")

    with open(
        input_path,
        "r",
        encoding="utf-8"
    ) as file:

        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    lengths = []

    prompt_lengths = []

    answer_lengths = []

    for record in tqdm(
        records,
        desc=f"Tokenizing {split}"
    ):

        messages = record["messages"]

        # Input prompt without answer
        prompt = tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True
        )

        # Complete training sequence
        full_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )

        prompt_ids = tokenizer(
            prompt,
            add_special_tokens=False,
            truncation=False
        )["input_ids"]

        full_ids = tokenizer(
            full_text,
            add_special_tokens=False,
            truncation=False
        )["input_ids"]

        # Verify token alignment
        if full_ids[:len(prompt_ids)] != prompt_ids:

            raise RuntimeError(
                "Prompt token mismatch"
            )

        if len(full_ids) <= len(prompt_ids):

            raise RuntimeError(
                "Missing assistant tokens"
            )

        lengths.append(len(full_ids))

        prompt_lengths.append(len(prompt_ids))

        answer_lengths.append(
            len(full_ids) - len(prompt_ids)
        )

    if not lengths:

        raise RuntimeError(
            f"{split} dataset is empty"
        )

    lengths = np.array(lengths)

    total = len(lengths)

    statistics = {
        "total_examples": total,
        "minimum_tokens": int(lengths.min()),
        "maximum_tokens": int(lengths.max()),
        "average_tokens": round(
            float(lengths.mean()), 2
        ),
        "median_tokens": round(
            float(np.median(lengths)), 2
        ),
        "p90_tokens": round(
            float(np.percentile(lengths, 90)), 2
        ),
        "p95_tokens": round(
            float(np.percentile(lengths, 95)), 2
        ),
        "p99_tokens": round(
            float(np.percentile(lengths, 99)), 2
        ),
        "average_prompt_tokens": round(
            float(np.mean(prompt_lengths)), 2
        ),
        "average_answer_tokens": round(
            float(np.mean(answer_lengths)), 2
        )
    }

    print("\n" + "=" * 50)

    print(f"{split.upper()} TOKEN STATISTICS")

    print("=" * 50)

    for key, value in statistics.items():

        print(
            key.replace("_", " ").title(),
            ":",
            value
        )

    coverage = {}

    print("\nTOKEN LIMIT COVERAGE")

    for limit in TOKEN_LIMITS:

        usable = int(
            np.sum(lengths <= limit)
        )

        excluded = total - usable

        percentage = (
            usable / total * 100
        )

        coverage[str(limit)] = {
            "usable_examples": usable,
            "excluded_examples": excluded,
            "coverage_percentage": round(
                percentage, 2
            )
        }

        print(
            f"{limit} tokens: "
            f"{usable}/{total} usable "
            f"({percentage:.2f}%) | "
            f"Excluded: {excluded}"
        )

    report[split] = {
        "statistics": statistics,
        "coverage": coverage
    }

# Save analysis report
with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )

print("\n" + "=" * 50)
print("V2 TOKEN LENGTH ANALYSIS COMPLETED!")
print("=" * 50)

print("Report saved to:", REPORT_PATH)

print("Test dataset untouched.")

print("No model or dataset files modified.")
