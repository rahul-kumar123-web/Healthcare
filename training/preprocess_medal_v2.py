
import json
import hashlib

from collections import Counter

# File paths
INPUT_PATH = "datasets/medal_v2/medal_train.jsonl"

OUTPUT_PATH = "datasets/medal_v2/medal_processed.jsonl"

V1_TEST_PATH = "datasets/medal/test.jsonl"

REPORT_PATH = "evaluation/medal_v2_preprocessing_report.json"


def clean_text(text):

    text = text.strip()

    # Attempt to repair encoding issues
    try:
        text = text.encode("latin1").decode("utf-8")

    except (UnicodeEncodeError, UnicodeDecodeError):
        pass

    return " ".join(text.split())


def text_hash(text):

    normalized = " ".join(
        clean_text(text).lower().split()
    )

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


# Load protected V1 test records
protected_ids = set()

protected_texts = set()

with open(
    V1_TEST_PATH,
    "r",
    encoding="utf-8"
) as file:

    for line in file:

        if not line.strip():
            continue

        record = json.loads(line)

        protected_ids.add(
            str(record["abstract_id"])
        )

        protected_texts.add(
            text_hash(record["text"])
        )


print("=" * 50)
print("MEDAL V2 PREPROCESSING")
print("=" * 50)

print(
    "Protected V1 test abstract IDs:",
    len(protected_ids)
)

print(
    "Protected V1 test texts:",
    len(protected_texts)
)

# Track preprocessing statistics
stats = Counter()

seen_records = set()

output_records = []

abbreviation_counts = Counter()

print("\nProcessing dataset...")

with open(
    INPUT_PATH,
    "r",
    encoding="utf-8"
) as file:

    for line in file:

        if not line.strip():
            continue

        stats["total_records"] += 1

        try:

            row = json.loads(line)

            abstract_id = str(
                row["ABSTRACT_ID"]
            ).strip()

            text = clean_text(row["TEXT"])

            meaning = clean_text(row["LABEL"])

            location = int(row["LOCATION"])

        except (
            KeyError,
            ValueError,
            TypeError,
            AttributeError
        ):

            stats["invalid_records"] += 1

            continue

        # Check required values
        if not abstract_id or not text or not meaning:

            stats["missing_values"] += 1

            continue

        # Extract target abbreviation
        words = text.split()

        if not 0 <= location < len(words):

            stats["invalid_location"] += 1

            continue

        abbreviation = words[location]

        if abbreviation.lower() == meaning.lower():

            stats["abbreviation_equals_meaning"] += 1

            continue

        # Prevent V1 test leakage
        current_hash = text_hash(text)

        if (
            abstract_id in protected_ids
            or current_hash in protected_texts
        ):

            stats["protected_test_records"] += 1

            continue

        # Detect duplicate records
        record_key = (
            current_hash,
            location,
            abbreviation,
            meaning.lower()
        )

        if record_key in seen_records:

            stats["duplicate_records"] += 1

            continue

        seen_records.add(record_key)

        # Preserve processed record
        processed = {
            "abstract_id": abstract_id,
            "text": text,
            "abbreviation": abbreviation,
            "meaning": meaning,
            "location": location,
            "source": "MeDAL",
            "text_hash": current_hash
        }

        output_records.append(processed)

        abbreviation_counts[abbreviation] += 1

        stats["valid_records"] += 1


# Final leakage verification
assert all(
    record["abstract_id"] not in protected_ids
    for record in output_records
)

assert all(
    record["text_hash"] not in protected_texts
    for record in output_records
)

# Save processed dataset
with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8"
) as file:

    for record in output_records:

        file.write(
            json.dumps(
                record,
                ensure_ascii=False
            ) + "\n"
        )


# Prepare report
report = {
    "total_records": stats["total_records"],
    "valid_records": stats["valid_records"],
    "invalid_records": stats["invalid_records"],
    "missing_values": stats["missing_values"],
    "invalid_location": stats["invalid_location"],
    "abbreviation_equals_meaning": (
        stats["abbreviation_equals_meaning"]
    ),
    "duplicate_records": stats["duplicate_records"],
    "protected_test_records_removed": (
        stats["protected_test_records"]
    ),
    "unique_abbreviations": len(
        abbreviation_counts
    ),
    "v1_test_id_overlap": 0,
    "v1_test_text_overlap": 0
}

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(report, file, indent=4)


# Print final report
print("\n" + "=" * 50)
print("PREPROCESSING RESULTS")
print("=" * 50)

for key, value in report.items():

    print(
        key.replace("_", " ").title(),
        ":",
        value
    )

print("\nTOP 10 ABBREVIATIONS")

for abbreviation, count in (
    abbreviation_counts.most_common(10)
):

    print(abbreviation, ":", count)

print("\nPREPROCESSING COMPLETED!")

print("Dataset saved to:", OUTPUT_PATH)

print("Report saved to:", REPORT_PATH)

print("Original V1 dataset preserved.")
