
import json

from pathlib import Path
from collections import Counter


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "datasets/instructions_v2/splits"

OUTPUT_DIR = ROOT / "datasets/simplification_sft_v2"

SPLIT_REPORT = (
    ROOT / "evaluation/instruction_v2_split_report.json"
)

REPORT_PATH = (
    ROOT / "evaluation/simplification_sft_v2_report.json"
)


SYSTEM_PROMPT = (
    "You are a clinical documentation assistant. "
    "Rewrite clinical instructions in simple language. "
    "Preserve all original medical information, "
    "including dosage, frequency, duration, "
    "conditions and warnings. "
    "Do not add medical advice. "
    "Do not guess unclear information. "
    "If an instruction is ambiguous, "
    "flag it for clinician review. "
    "Return only the simplified instruction "
    "or a clarification request."
)


EXPECTED_COUNTS = {
    "train": 1382,
    "validation": 192,
    "test": 212
}


def load_jsonl(path):

    with path.open("r", encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def save_jsonl(path, records):

    with path.open("w", encoding="utf-8") as file:

        for row in records:

            file.write(
                json.dumps(row, ensure_ascii=False)
                + "\n"
            )


print("=" * 60)
print("SIMPLIFICATION V2 SFT DATA PREPARATION")
print("=" * 60)


# 1. Verify previous split report

with SPLIT_REPORT.open(
    "r", encoding="utf-8"
) as file:

    split_report = json.load(file)


for field in [
    "group_overlap",
    "id_overlap",
    "exact_original_overlap",
    "quarantine_id_overlap"
]:

    if split_report[field] != 0:

        raise RuntimeError(
            f"Dataset leakage detected: {field}"
        )


# 2. Create output directory

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# Protect existing files

for name in EXPECTED_COUNTS:

    path = OUTPUT_DIR / f"{name}.jsonl"

    if path.exists():

        raise RuntimeError(
            f"Existing file preserved: {path}"
        )


# 3. Convert dataset to SFT format

statistics = {}

converted_splits = {}

split_ids = {}

split_groups = {}


for name, expected_count in EXPECTED_COUNTS.items():

    records = load_jsonl(
        DATA_DIR / f"{name}.jsonl"
    )

    if len(records) != expected_count:

        raise RuntimeError(
            f"{name}: unexpected record count"
        )

    converted = []

    seen_pairs = set()

    for row in records:

        language = row["language"]

        if language not in ["english", "hindi"]:

            raise ValueError(
                f"Invalid language: {language}"
            )

        pair_key = (
            row["id"],
            language
        )

        if pair_key in seen_pairs:

            raise ValueError(
                f"Duplicate record: {pair_key}"
            )

        seen_pairs.add(pair_key)

        original = row["original"].strip()

        simplified = row["simplified"].strip()

        if not original or not simplified:

            raise ValueError(
                f"Empty instruction: {row['id']}"
            )

        user_prompt = (
            f"Language: {language.title()}\n"
            f"Clinical instruction: {original}"
        )

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user_prompt
            },
            {
                "role": "assistant",
                "content": simplified
            }
        ]

        converted.append({
            "id": row["id"],
            "language": language,
            "category": row["category"],
            "template_group": row["template_group"],
            "consolidated_group": row[
                "consolidated_group"
            ],
            "source": row["source"],
            "review_status": row["review_status"],
            "messages": messages
        })


    # 4. Validate converted records

    language_counts = Counter(
        row["language"]
        for row in converted
    )

    category_counts = Counter(
        row["category"]
        for row in converted
    )

    assert (
        language_counts["english"]
        == language_counts["hindi"]
    )

    split_ids[name] = {
        row["id"]
        for row in converted
    }

    split_groups[name] = {
        row["consolidated_group"]
        for row in converted
    }

    for record_id in split_ids[name]:

        assert (record_id, "english") in seen_pairs

        assert (record_id, "hindi") in seen_pairs

    converted_splits[name] = converted

    statistics[name] = {
        "total_examples": len(converted),
        "english_examples": language_counts["english"],
        "hindi_examples": language_counts["hindi"],
        "instruction_pairs": len(split_ids[name]),
        "consolidated_groups": len(split_groups[name]),
        "category_distribution": dict(category_counts)
    }

    print(f"\n{name.upper()} DATASET")

    print("Total examples:", len(converted))

    print(
        "English:",
        language_counts["english"]
    )

    print(
        "Hindi:",
        language_counts["hindi"]
    )

    print(
        "Consolidated groups:",
        len(split_groups[name])
    )


# 5. Verify split separation

for first, second in [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test")
]:

    assert not (
        split_ids[first] & split_ids[second]
    )

    assert not (
        split_groups[first] & split_groups[second]
    )


# 6. Save converted datasets

for name, records in converted_splits.items():

    save_jsonl(
        OUTPUT_DIR / f"{name}.jsonl",
        records
    )


# 7. Generate preparation report

total_examples = sum(
    len(records)
    for records in converted_splits.values()
)

report = {
    "base_model": "Qwen2.5-1.5B-Instruct",
    "training_method": "LoRA SFT",
    "format": "chat_messages",
    "system_prompt": SYSTEM_PROMPT,
    "total_examples": total_examples,
    "split_statistics": statistics,
    "id_overlap": 0,
    "group_overlap": 0,
    "quarantine_id_overlap": 0,
    "source": "synthetic",
    "clinical_review": "pending",
    "manual_semantic_review": "pending",
    "token_length_validation": "pending",
    "training_readiness": "pending_token_and_memory_checks"
}

with REPORT_PATH.open(
    "w", encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )


# 8. Display training sample only

print("\n" + "=" * 60)
print("SAMPLE SFT TRAINING RECORD")
print("=" * 60)

print(
    json.dumps(
        converted_splits["train"][0],
        indent=4,
        ensure_ascii=False
    )
)


print("\n" + "=" * 60)
print("FINAL SFT DATASET SUMMARY")
print("=" * 60)

print("Training examples:", len(
    converted_splits["train"]
))

print("Validation examples:", len(
    converted_splits["validation"]
))

print("Testing examples:", len(
    converted_splits["test"]
))

print("Total examples:", total_examples)

print("ID overlap: 0")
print("Group overlap: 0")
print("Quarantine ID overlap: 0")

print("\nDataset saved to:", OUTPUT_DIR)

print("Report saved to:", REPORT_PATH)

print("Clinical review: Pending")

print("Token length validation: Pending")

print("\nSFT DATA PREPARATION COMPLETED")
