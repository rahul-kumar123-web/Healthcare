
import json
import re

from pathlib import Path
from collections import Counter


ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "datasets/instructions_v2"

V1_DIR = ROOT / "datasets/instructions"

REPORT_PATH = (
    ROOT / "evaluation/instruction_v2_validation.json"
)


REQUIRED_FIELDS = [
    "id",
    "original",
    "simplified",
    "language",
    "category",
    "template_group",
    "source",
    "review_status"
]


errors = []
warnings = []


def normalize(text):

    return " ".join(text.lower().strip().split())


def extract_numbers(text):

    return Counter(re.findall(r"\d+(?:\.\d+)?", text))


def load_dataset(path):

    records = []

    with path.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:

                record = json.loads(line)

                if not isinstance(record, dict):
                    raise ValueError("Expected JSON object")

                records.append(record)

            except (json.JSONDecodeError, ValueError) as error:

                errors.append(
                    f"{path.name}:{line_number}: {error}"
                )

    return records


def validate_language(records, language):

    ids = set()
    originals = set()
    valid_records = []

    for record in records:

        missing = [
            field
            for field in REQUIRED_FIELDS
            if not isinstance(record.get(field), str)
            or not record[field].strip()
        ]

        if missing:

            errors.append(
                f"Missing or invalid fields: {missing}"
            )

            continue

        record_id = record["id"]

        original = normalize(record["original"])

        if record_id in ids:

            errors.append(
                f"{language}: Duplicate ID {record_id}"
            )

        if original in originals:

            errors.append(
                f"{language}: Duplicate instruction {record_id}"
            )

        ids.add(record_id)
        originals.add(original)

        if record["language"] != language:

            errors.append(
                f"{record_id}: Incorrect language label"
            )

        if record["source"] != "synthetic":

            errors.append(
                f"{record_id}: Unexpected source"
            )

        if record["review_status"] != "pending_clinician_review":

            errors.append(
                f"{record_id}: Unexpected review status"
            )

        # Check Hindi script
        if language == "hindi":

            if not re.search(
                r"[\u0900-\u097F]",
                record["simplified"]
            ):

                errors.append(
                    f"{record_id}: Hindi script missing"
                )

        # Basic numerical preservation check
        original_numbers = extract_numbers(
            record["original"]
        )

        output_numbers = extract_numbers(
            record["simplified"]
        )

        if original_numbers != output_numbers:

            warnings.append(
                f"{record_id} ({language}): "
                "Numerical information requires review"
            )

        # Check ambiguity examples
        if record["category"] == "ambiguity":

            expected_marker = (
                "Clinician review required"
                if language == "english"
                else "डॉक्टर से पुष्टि आवश्यक है"
            )

            if expected_marker not in record["simplified"]:

                errors.append(
                    f"{record_id}: Clarification marker missing"
                )

        valid_records.append(record)

    return {
        row["id"]: row
        for row in valid_records
    }


print("=" * 60)
print("SIMPLIFICATION V2 DATASET VALIDATION")
print("=" * 60)


english = load_dataset(
    DATASET_DIR / "english_instructions.jsonl"
)

hindi = load_dataset(
    DATASET_DIR / "hindi_instructions.jsonl"
)


english_map = validate_language(
    english,
    "english"
)

hindi_map = validate_language(
    hindi,
    "hindi"
)


# Verify English-Hindi pairing
if set(english_map) != set(hindi_map):

    errors.append(
        "English and Hindi IDs do not match"
    )


for record_id in set(english_map) & set(hindi_map):

    en = english_map[record_id]
    hi = hindi_map[record_id]

    for field in [
        "original",
        "category",
        "template_group"
    ]:

        if en[field] != hi[field]:

            errors.append(
                f"{record_id}: Pair mismatch in {field}"
            )


# Check overlap with V1 dataset
v1_path = V1_DIR / "english_instructions.jsonl"

v1_overlap = []
v1_checked = False

if v1_path.exists():

    v1_records = load_dataset(v1_path)

    v1_originals = {
        normalize(row["original"])
        for row in v1_records
        if isinstance(row.get("original"), str)
    }

    for row in english_map.values():

        if normalize(row["original"]) in v1_originals:

            v1_overlap.append({
                "id": row["id"],
                "original": row["original"]
            })

    v1_checked = True

else:

    warnings.append("V1 dataset not found")


# Check overlap with V1 formal test split
v1_test_path = V1_DIR / "splits/test.jsonl"

v1_test_overlap = []
v1_test_checked = False

if v1_test_path.exists():

    test_records = load_dataset(v1_test_path)

    test_originals = {
        normalize(row["original"])
        for row in test_records
        if isinstance(row.get("original"), str)
    }

    if test_originals:

        v1_test_checked = True

        for row in english_map.values():

            if normalize(row["original"]) in test_originals:

                v1_test_overlap.append(row["id"])

    else:

        warnings.append(
            "Could not extract V1 test originals"
        )

else:

    warnings.append("V1 test split not found")


# Dataset statistics
category_counts = Counter(
    row["category"]
    for row in english_map.values()
)

template_groups = {
    row["template_group"]
    for row in english_map.values()
}


report = {
    "english_examples": len(english),
    "hindi_examples": len(hindi),
    "total_examples": len(english) + len(hindi),
    "paired_ids": len(set(english_map) & set(hindi_map)),
    "unique_template_groups": len(template_groups),
    "category_distribution": dict(category_counts),
    "v1_overlap_checked": v1_checked,
    "v1_overlap_count": len(v1_overlap),
    "v1_overlap_details": v1_overlap,
    "v1_test_overlap_checked": v1_test_checked,
    "v1_test_overlap_count": len(v1_test_overlap),
    "v1_test_overlap_ids": v1_test_overlap,
    "total_errors": len(errors),
    "total_warnings": len(warnings),
    "errors": errors,
    "warnings": warnings,
    "clinical_review": "pending"
}


REPORT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with REPORT_PATH.open("w", encoding="utf-8") as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )


print("\nEnglish examples:", len(english))
print("Hindi examples:", len(hindi))
print("Total examples:", len(english) + len(hindi))

print("Paired IDs:", report["paired_ids"])
print("Unique template groups:", len(template_groups))

print("\nCategory distribution:")

for category, count in category_counts.items():

    print(category, ":", count)


print("\nV1 overlap checked:", v1_checked)
print("V1 exact overlap:", len(v1_overlap))

print("V1 test overlap checked:", v1_test_checked)
print("V1 test exact overlap:", len(v1_test_overlap))

print("\nTotal errors:", len(errors))
print("Total warnings:", len(warnings))


for error in errors:

    print("ERROR:", error)


for warning in warnings:

    print("WARNING:", warning)


print("\nReport saved to:", REPORT_PATH)

if errors:

    print("STRUCTURAL VALIDATION FAILED")

    raise SystemExit(1)

else:

    print("STRUCTURAL VALIDATION PASSED")


print("Clinical review: Pending")
print("Dataset files unchanged.")
