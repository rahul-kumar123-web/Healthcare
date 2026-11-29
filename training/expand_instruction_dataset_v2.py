
import json
import re
from pathlib import Path
from collections import Counter

from instruction_generators.medication import generate_medication
from instruction_generators.follow_up import generate_follow_up
from instruction_generators.diet import generate_diet
from instruction_generators.activity import generate_activity
from instruction_generators.wound_care import generate_wound_care
from instruction_generators.monitoring import generate_monitoring
from instruction_generators.laboratory import generate_laboratory
from instruction_generators.precautions import generate_precautions
from instruction_generators.ambiguity import generate_ambiguity


ROOT = Path(__file__).resolve().parents[1]

CLEAN_DIR = ROOT / "datasets/instructions_v2/clean"
OUTPUT_DIR = ROOT / "datasets/instructions_v2/expanded"
V1_DIR = ROOT / "datasets/instructions"

REPORT_PATH = ROOT / "evaluation/instruction_v2_expansion_report.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ENGLISH_PATH = OUTPUT_DIR / "english_instructions.jsonl"
HINDI_PATH = OUTPUT_DIR / "hindi_instructions.jsonl"

if ENGLISH_PATH.exists() or HINDI_PATH.exists():
    raise RuntimeError("Expanded dataset already exists.")


def load_jsonl(path):

    with path.open("r", encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def normalize(text):

    return " ".join(text.lower().strip().split())


def extract_numbers(text):

    return Counter(re.findall(r"\d+(?:\.\d+)?", text))


print("=" * 60)
print("SIMPLIFICATION V2 DATASET EXPANSION")
print("=" * 60)


# Load clean pilot dataset

english = load_jsonl(
    CLEAN_DIR / "english_instructions.jsonl"
)

hindi = load_jsonl(
    CLEAN_DIR / "hindi_instructions.jsonl"
)

hindi_map = {
    row["id"]: row
    for row in hindi
}

assert len(english) == 89
assert len(hindi) == 89

assert {
    row["id"] for row in english
} == set(hindi_map)

records = []

for row in english:

    hi = hindi_map[row["id"]]

    assert row["original"] == hi["original"]
    assert row["category"] == hi["category"]
    assert row["template_group"] == hi["template_group"]

    records.append({
        "id": row["id"],
        "original": row["original"],
        "english": row["simplified"],
        "hindi": hi["simplified"],
        "category": row["category"],
        "template_group": row["template_group"],
        "source": "synthetic",
        "review_status": "pending_clinician_review"
    })


print("\nClean pilot pairs:", len(records))


# Protect existing V1 instructions and formal test

v1_records = load_jsonl(
    V1_DIR / "english_instructions.jsonl"
)

v1_test_records = load_jsonl(
    V1_DIR / "splits/test.jsonl"
)

protected_originals = {
    normalize(row["original"])
    for row in v1_records + v1_test_records
}

seen_originals = {
    normalize(row["original"])
    for row in records
}

assert len(seen_originals) == len(records)

if seen_originals & protected_originals:
    raise RuntimeError("Pilot dataset contains V1 overlap.")


# Load all generator modules

generators = [
    ("Medication", generate_medication, 180),
    ("Follow-up", generate_follow_up, 90),
    ("Diet", generate_diet, 97),
    ("Physical activity", generate_activity, 90),
    ("Wound care", generate_wound_care, 90),
    ("Health monitoring", generate_monitoring, 90),
    ("Laboratory", generate_laboratory, 94),
    ("Precautions", generate_precautions, 90),
    ("Ambiguity", generate_ambiguity, 90)
]

excluded = []
warnings = []
generator_counts = {}

next_id = 101


for name, generator, expected_count in generators:

    generated = generator()

    if len(generated) != expected_count:

        raise RuntimeError(
            f"{name}: Expected {expected_count}, "
            f"received {len(generated)}"
        )

    accepted = 0

    for row in generated:

        original = normalize(row["original"])

        if original in protected_originals:

            excluded.append({
                "generator": name,
                "original": row["original"],
                "reason": "V1 exact overlap"
            })

            continue

        if original in seen_originals:

            excluded.append({
                "generator": name,
                "original": row["original"],
                "reason": "V2 exact duplicate"
            })

            continue

        for field in [
            "original",
            "english",
            "hindi",
            "category",
            "template_group"
        ]:

            if not isinstance(row.get(field), str):
                raise ValueError(f"Invalid field: {field}")

            if not row[field].strip():
                raise ValueError(f"Empty field: {field}")

        if not re.search(r"[\u0900-\u097F]", row["hindi"]):

            raise ValueError("Hindi script missing.")

        if row["category"] == "ambiguity":

            assert row["english"].startswith(
                "Clinician review required:"
            )

            assert row["hindi"].startswith(
                "डॉक्टर से पुष्टि आवश्यक है:"
            )

        record = dict(row)

        record["id"] = f"INST-V2-{next_id:04d}"

        record["source"] = "synthetic"

        record["review_status"] = (
            "pending_clinician_review"
        )

        next_id += 1

        records.append(record)

        seen_originals.add(original)

        accepted += 1

    generator_counts[name] = {
        "generated": len(generated),
        "accepted": accepted,
        "excluded": len(generated) - accepted
    }

    print(
        f"{name}: generated={len(generated)}, "
        f"accepted={accepted}"
    )


# Final dataset checks

assert len({
    row["id"] for row in records
}) == len(records)

assert len({
    normalize(row["original"])
    for row in records
}) == len(records)

assert not (
    seen_originals & protected_originals
)


# Numerical preservation screening

for row in records:

    original_numbers = extract_numbers(
        row["original"]
    )

    for language in ["english", "hindi"]:

        output_numbers = extract_numbers(
            row[language]
        )

        if original_numbers != output_numbers:

            warnings.append({
                "id": row["id"],
                "language": language,
                "reason": "Numerical information requires review"
            })


# Save final bilingual datasets

for language, path in [
    ("english", ENGLISH_PATH),
    ("hindi", HINDI_PATH)
]:

    with path.open("w", encoding="utf-8") as file:

        for row in records:

            output = {
                "id": row["id"],
                "original": row["original"],
                "simplified": row[language],
                "language": language,
                "category": row["category"],
                "template_group": row["template_group"],
                "source": row["source"],
                "review_status": row["review_status"]
            }

            file.write(
                json.dumps(output, ensure_ascii=False)
                + "\n"
            )


# Generate expansion report

category_counts = Counter(
    row["category"]
    for row in records
)

template_groups = {
    row["template_group"]
    for row in records
}

report = {
    "target_pairs": 1000,
    "clean_pilot_pairs": len(english),
    "generated_additional_pairs": sum(
        item["generated"]
        for item in generator_counts.values()
    ),
    "final_instruction_pairs": len(records),
    "english_examples": len(records),
    "hindi_examples": len(records),
    "total_bilingual_examples": len(records) * 2,
    "unique_template_groups": len(template_groups),
    "excluded_pairs": len(excluded),
    "excluded_details": excluded,
    "v1_exact_overlap": 0,
    "internal_exact_duplicates": 0,
    "numerical_warnings": len(warnings),
    "warning_details": warnings,
    "category_distribution": dict(category_counts),
    "generator_statistics": generator_counts,
    "semantic_overlap_review": "pending",
    "clinical_review": "pending",
    "source": "synthetic"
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


print("\n" + "=" * 60)
print("V2 DATASET EXPANSION COMPLETED")
print("=" * 60)

print("Original instruction pairs:", len(records))
print("English examples:", len(records))
print("Hindi examples:", len(records))
print("Total bilingual examples:", len(records) * 2)
print("Unique template groups:", len(template_groups))

print("\nExcluded pairs:", len(excluded))
print("Internal exact duplicates: 0")
print("V1 exact overlap: 0")
print("Numerical warnings:", len(warnings))

print("\nCategory distribution:")

for category, count in category_counts.items():

    print(category, ":", count)

print("\nDataset saved to:", OUTPUT_DIR)
print("Report saved to:", REPORT_PATH)

print("Semantic overlap review: Pending")
print("Clinical review: Pending")
print("Original datasets unchanged.")

if len(records) == 1000:

    print("DATASET SIZE TARGET ACHIEVED!")

else:

    print("Remaining pairs:", 1000 - len(records))
