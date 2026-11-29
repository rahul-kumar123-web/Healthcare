
import json
import re
import unicodedata

from pathlib import Path
from collections import Counter, defaultdict


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "datasets/instructions_v2/expanded"

REPORT_PATH = (
    ROOT / "evaluation/instruction_v2_quality_report.json"
)

V1_DIR = ROOT / "datasets/instructions"


def load_jsonl(path):

    with path.open("r", encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def normalize(text):

    text = unicodedata.normalize("NFKC", text)

    return " ".join(text.casefold().split())


def extract_numbers(text):

    return Counter(
        re.findall(r"\d+(?:\.\d+)?", text)
    )


def template_signature(text):

    text = normalize(text)

    text = re.sub(
        r"\d+(?:\.\d+)?",
        " NUMBER ",
        text
    )

    text = re.sub(r"[^\w\s]", " ", text)

    return " ".join(text.split())


print("=" * 60)
print("FINAL V2 DATASET QUALITY VALIDATION")
print("=" * 60)


english = load_jsonl(
    DATA_DIR / "english_instructions.jsonl"
)

hindi = load_jsonl(
    DATA_DIR / "hindi_instructions.jsonl"
)

errors = []
warnings = []

required_fields = [
    "id",
    "original",
    "simplified",
    "language",
    "category",
    "template_group",
    "source",
    "review_status"
]


# 1. Dataset size validation

if len(english) != 1000:

    errors.append("Unexpected English dataset size.")

if len(hindi) != 1000:

    errors.append("Unexpected Hindi dataset size.")


# 2. Record validation

for language, records in [
    ("english", english),
    ("hindi", hindi)
]:

    seen_ids = set()
    seen_originals = set()

    for row in records:

        invalid_fields = [
            field
            for field in required_fields
            if not isinstance(row.get(field), str)
            or not row[field].strip()
        ]

        if invalid_fields:

            errors.append({
                "id": row.get("id"),
                "invalid_fields": invalid_fields
            })

            continue

        record_id = row["id"]

        original = normalize(row["original"])

        if record_id in seen_ids:

            errors.append(
                f"Duplicate ID: {language} {record_id}"
            )

        if original in seen_originals:

            errors.append(
                f"Duplicate original: {language} {record_id}"
            )

        seen_ids.add(record_id)
        seen_originals.add(original)

        if row["language"] != language:

            errors.append(
                f"Language mismatch: {record_id}"
            )

        if row["source"] != "synthetic":

            errors.append(
                f"Unexpected source: {record_id}"
            )

        if row["review_status"] != "pending_clinician_review":

            errors.append(
                f"Unexpected review status: {record_id}"
            )

        # Numerical preservation screening

        if extract_numbers(row["original"]) != extract_numbers(
            row["simplified"]
        ):

            warnings.append({
                "id": record_id,
                "language": language,
                "reason": "Numerical mismatch"
            })

        # Hindi script screening

        if language == "hindi":

            if not re.search(
                r"[\u0900-\u097F]",
                row["simplified"]
            ):

                errors.append(
                    f"Hindi script missing: {record_id}"
                )

        # Ambiguity marker validation

        if row["category"] == "ambiguity":

            prefix = (
                "Clinician review required:"
                if language == "english"
                else "डॉक्टर से पुष्टि आवश्यक है:"
            )

            if not row["simplified"].startswith(prefix):

                errors.append(
                    f"Missing ambiguity marker: {record_id}"
                )


# 3. English-Hindi pair validation

english_map = {
    row["id"]: row
    for row in english
}

hindi_map = {
    row["id"]: row
    for row in hindi
}

if set(english_map) != set(hindi_map):

    errors.append("English-Hindi ID mismatch.")

paired_ids = set(english_map) & set(hindi_map)

for record_id in paired_ids:

    en = english_map[record_id]
    hi = hindi_map[record_id]

    for field in [
        "original",
        "category",
        "template_group",
        "source",
        "review_status"
    ]:

        if en[field] != hi[field]:

            errors.append(
                f"Pair mismatch: {record_id} {field}"
            )


# 4. Category distribution

expected_categories = {
    "medication": 200,
    "follow_up": 100,
    "diet": 100,
    "physical_activity": 100,
    "wound_care": 100,
    "health_monitoring": 100,
    "laboratory": 100,
    "precautions": 100,
    "ambiguity": 100
}

category_counts = Counter(
    row["category"]
    for row in english
)

if dict(category_counts) != expected_categories:

    errors.append("Unexpected category distribution.")


# 5. V1 exact overlap screening

v1_records = load_jsonl(
    V1_DIR / "english_instructions.jsonl"
)

v1_test = load_jsonl(
    V1_DIR / "splits/test.jsonl"
)

v1_originals = {
    normalize(row["original"])
    for row in v1_records + v1_test
}

v2_originals = {
    normalize(row["original"])
    for row in english
}

exact_overlap = v1_originals & v2_originals

if exact_overlap:

    errors.append("V1 exact overlap detected.")


# 6. Cross-template similarity screening

signature_groups = defaultdict(set)

for row in english:

    signature = template_signature(
        row["original"]
    )

    signature_groups[signature].add(
        row["template_group"]
    )

cross_group_matches = []

for signature, groups in signature_groups.items():

    if len(groups) > 1:

        cross_group_matches.append({
            "signature": signature,
            "template_groups": sorted(groups)
        })


# 7. V1 held-out template overlap screening

v1_test_signatures = {
    template_signature(row["original"])
    for row in v1_test
}

heldout_matches = []

for row in english:

    if template_signature(
        row["original"]
    ) in v1_test_signatures:

        heldout_matches.append({
            "id": row["id"],
            "original": row["original"],
            "template_group": row["template_group"]
        })


# 8. Template group statistics

template_counts = Counter(
    row["template_group"]
    for row in english
)

review_counts = Counter(
    row["review_status"]
    for row in english + hindi
)


# 9. Generate quality report

report = {
    "english_examples": len(english),
    "hindi_examples": len(hindi),
    "total_examples": len(english) + len(hindi),
    "paired_ids": len(paired_ids),
    "unique_template_groups": len(template_counts),
    "category_distribution": dict(category_counts),
    "template_distribution": dict(template_counts),
    "v1_exact_overlap": len(exact_overlap),
    "cross_group_signature_matches": len(
        cross_group_matches
    ),
    "cross_group_details": cross_group_matches,
    "v1_test_signature_matches": len(
        heldout_matches
    ),
    "v1_test_signature_details": heldout_matches,
    "total_errors": len(errors),
    "total_warnings": len(warnings),
    "errors": errors,
    "warnings": warnings,
    "review_status_distribution": dict(review_counts),
    "semantic_overlap_review": "pending",
    "clinical_review": "pending",
    "structural_validation": (
        "passed" if not errors else "failed"
    ),
    "training_readiness": "pending_overlap_review"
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


# 10. Display results

print("\nEnglish examples:", len(english))
print("Hindi examples:", len(hindi))
print("Total examples:", len(english) + len(hindi))
print("Paired IDs:", len(paired_ids))
print("Unique template groups:", len(template_counts))

print("\nCategory distribution:")

for category, count in category_counts.items():

    print(f"{category}: {count}")

print("\nQuality checks:")

print("V1 exact overlap:", len(exact_overlap))

print(
    "Cross-group signature matches:",
    len(cross_group_matches)
)

print(
    "V1 test signature matches:",
    len(heldout_matches)
)

print("Total errors:", len(errors))
print("Total warnings:", len(warnings))

print("\nReview status:")

for status, count in review_counts.items():

    print(f"{status}: {count}")

print("\nReport saved to:", REPORT_PATH)

print("Semantic overlap review: Pending")
print("Clinical review: Pending")

if errors:

    print("\nSTRUCTURAL VALIDATION FAILED")

    for error in errors[:10]:

        print(error)

    raise SystemExit(1)

else:

    print("\nSTRUCTURAL VALIDATION PASSED")
    print("Training readiness: Pending overlap review")
