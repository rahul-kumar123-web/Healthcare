
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "datasets/instructions_v2"

OUTPUT_DIR = ROOT / "datasets/instructions_v2/clean"

REPORT_PATH = (
    ROOT / "evaluation/instruction_v2_validation.json"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_jsonl(path):

    with path.open("r", encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


with REPORT_PATH.open("r", encoding="utf-8") as file:

    report = json.load(file)


if report["total_errors"] != 0:

    raise RuntimeError("Dataset validation failed.")


if not report["v1_test_overlap_checked"]:

    raise RuntimeError("V1 test overlap not verified.")


excluded_ids = {
    row["id"]
    for row in report["v1_overlap_details"]
}

excluded_ids.update(
    report["v1_test_overlap_ids"]
)


english = load_jsonl(
    INPUT_DIR / "english_instructions.jsonl"
)

hindi = load_jsonl(
    INPUT_DIR / "hindi_instructions.jsonl"
)


clean_english = [
    row for row in english
    if row["id"] not in excluded_ids
]

clean_hindi = [
    row for row in hindi
    if row["id"] not in excluded_ids
]


assert len(clean_english) == len(clean_hindi)

assert {
    row["id"] for row in clean_english
} == {
    row["id"] for row in clean_hindi
}


for filename, records in [
    ("english_instructions.jsonl", clean_english),
    ("hindi_instructions.jsonl", clean_hindi)
]:

    if (OUTPUT_DIR / filename).exists():

        raise RuntimeError("Clean dataset already exists.")


for filename, records in [
    ("english_instructions.jsonl", clean_english),
    ("hindi_instructions.jsonl", clean_hindi)
]:

    with (OUTPUT_DIR / filename).open(
        "w", encoding="utf-8"
    ) as file:

        for row in records:

            file.write(
                json.dumps(row, ensure_ascii=False)
                + "\n"
            )


print("=" * 60)
print("V2 DATASET CLEANING COMPLETED")
print("=" * 60)

print("Original instruction pairs:", len(english))
print("Excluded instruction pairs:", len(excluded_ids))

print("Clean English examples:", len(clean_english))
print("Clean Hindi examples:", len(clean_hindi))

print(
    "Total clean bilingual examples:",
    len(clean_english) + len(clean_hindi)
)

print("\nClean category distribution:")

for category, count in Counter(
    row["category"] for row in clean_english
).items():

    print(category, ":", count)


print("\nDataset saved to:", OUTPUT_DIR)
print("Original V1 and V2 datasets unchanged.")
print("Semantic overlap review: Pending")
print("Clinical review: Pending")
