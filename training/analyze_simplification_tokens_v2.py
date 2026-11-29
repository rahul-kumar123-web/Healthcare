
import os
import json
import numpy as np

from pathlib import Path
from transformers import AutoTokenizer


# Offline mode

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models/qwen2.5-1.5b"

DATA_DIR = ROOT / "datasets/simplification_sft_v2"

REPORT_PATH = (
    ROOT / "evaluation/simplification_token_length_v2.json"
)


def load_jsonl(path):

    with path.open("r", encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def calculate_statistics(lengths):

    return {
        "examples": len(lengths),
        "minimum": int(min(lengths)),
        "maximum": int(max(lengths)),
        "mean": round(float(np.mean(lengths)), 2),
        "median": round(float(np.median(lengths)), 2),
        "p90": round(float(np.percentile(lengths, 90)), 2),
        "p95": round(float(np.percentile(lengths, 95)), 2),
        "p99": round(float(np.percentile(lengths, 99)), 2)
    }


print("=" * 60)
print("SIMPLIFICATION V2 TOKEN LENGTH ANALYSIS")
print("=" * 60)


# 1. Load local tokenizer

print("\nLoading local Qwen 1.5B tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

print("Tokenizer loaded successfully.")
print("Vocabulary size:", len(tokenizer))


# 2. Analyze training and validation only

statistics = {}

all_lengths = []

masking_errors = []

for split in ["train", "validation"]:

    records = load_jsonl(
        DATA_DIR / f"{split}.jsonl"
    )

    full_lengths = []
    prompt_lengths = []
    response_lengths = []

    language_lengths = {
        "english": [],
        "hindi": []
    }

    for row in records:

        messages = row["messages"]

        # Full conversation tokens

        full_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=False
        )

        # System + user + assistant generation prefix

        prompt_ids = tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False
        )

        full_length = len(full_ids)

        prompt_length = len(prompt_ids)

        # Verify prompt masking compatibility

        if full_ids[:prompt_length] != prompt_ids:

            masking_errors.append({
                "id": row["id"],
                "language": row["language"],
                "split": split
            })

        response_length = full_length - prompt_length

        if response_length <= 0:

            raise RuntimeError(
                f"Empty assistant target: {row['id']}"
            )

        full_lengths.append(full_length)

        prompt_lengths.append(prompt_length)

        response_lengths.append(response_length)

        language_lengths[
            row["language"]
        ].append(full_length)

    all_lengths.extend(full_lengths)

    statistics[split] = {
        "full_sequence": calculate_statistics(
            full_lengths
        ),
        "prompt": calculate_statistics(
            prompt_lengths
        ),
        "assistant_response": calculate_statistics(
            response_lengths
        ),
        "english": calculate_statistics(
            language_lengths["english"]
        ),
        "hindi": calculate_statistics(
            language_lengths["hindi"]
        )
    }

    print("\n" + "=" * 60)
    print(f"{split.upper()} TOKEN STATISTICS")
    print("=" * 60)

    for key, value in (
        statistics[split]["full_sequence"].items()
    ):

        print(f"{key}: {value}")

    print(
        "\nEnglish average tokens:",
        statistics[split]["english"]["mean"]
    )

    print(
        "Hindi average tokens:",
        statistics[split]["hindi"]["mean"]
    )

    print(
        "Average assistant target tokens:",
        statistics[split]["assistant_response"]["mean"]
    )


# 3. Evaluate candidate sequence lengths

candidate_lengths = [
    128,
    192,
    256,
    384,
    512,
    768,
    1024
]

coverage = {}

recommended_length = None

print("\n" + "=" * 60)
print("SEQUENCE LENGTH COVERAGE")
print("=" * 60)

for limit in candidate_lengths:

    fitting = sum(
        length <= limit
        for length in all_lengths
    )

    exceeding = len(all_lengths) - fitting

    percentage = round(
        fitting / len(all_lengths) * 100,
        2
    )

    coverage[str(limit)] = {
        "fitting_examples": fitting,
        "exceeding_examples": exceeding,
        "coverage_percentage": percentage
    }

    print(
        f"Max length {limit}: "
        f"{fitting}/{len(all_lengths)} fit "
        f"({percentage}%)"
    )

    if exceeding == 0 and recommended_length is None:

        recommended_length = limit


# 4. Verify masking compatibility

print("\nPrompt masking errors:", len(masking_errors))

if masking_errors:

    print("Prompt masking requires correction.")


# 5. Generate report

report = {
    "model": "Qwen2.5-1.5B-Instruct",
    "tokenizer_path": str(MODEL_PATH),
    "analyzed_examples": len(all_lengths),
    "maximum_observed_tokens": max(all_lengths),
    "split_statistics": statistics,
    "sequence_length_coverage": coverage,
    "recommended_max_seq_length": recommended_length,
    "prompt_masking_errors": len(masking_errors),
    "masking_error_details": masking_errors,
    "test_dataset_analyzed": False,
    "gpu_memory_benchmark": "pending",
    "clinical_review": "pending"
}

with REPORT_PATH.open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )


# 6. Final summary

print("\n" + "=" * 60)
print("FINAL TOKEN LENGTH SUMMARY")
print("=" * 60)

print("Analyzed examples:", len(all_lengths))

print("Maximum observed tokens:", max(all_lengths))

print(
    "Recommended max sequence length:",
    recommended_length
)

print("Prompt masking errors:", len(masking_errors))

print("Test dataset: Untouched")

print("Report saved to:", REPORT_PATH)

print("GPU memory benchmark: Pending")
print("Clinical review: Pending")

if masking_errors or recommended_length is None:

    print("\nTOKEN VALIDATION REQUIRES REVIEW")

    raise SystemExit(1)

print("\nTOKEN LENGTH ANALYSIS COMPLETED")
