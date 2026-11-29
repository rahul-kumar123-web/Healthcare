
import json

from pathlib import Path

# Configuration
INPUT_DIR = Path("datasets/medal_v2")

OUTPUT_DIR = Path("datasets/sft_v2")

REPORT_PATH = Path(
    "evaluation/sft_v2_preparation_report.json"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Same system prompt as V1
SYSTEM_PROMPT = (
    "You are a clinical documentation assistant. "
    "Resolve medical abbreviations using context. "
    "Return only the full form. "
    "If context is insufficient, return Insufficient context. "
    "Do not provide medical advice."
)

SPLITS = [
    "train",
    "validation",
    "test"
]


def convert_record(record):

    text = record["text"]

    abbreviation = record["abbreviation"]

    meaning = record["meaning"]

    location = int(record["location"])

    words = text.split()

    # Validate abbreviation position
    if not 0 <= location < len(words):

        raise ValueError(
            "Invalid abbreviation location"
        )

    if words[location] != abbreviation:

        raise ValueError(
            "Abbreviation location mismatch"
        )

    if not meaning.strip():

        raise ValueError(
            "Empty abbreviation meaning"
        )

    # Mark the target abbreviation
    words[location] = (
        f"[TARGET] {abbreviation} [/TARGET]"
    )

    marked_text = " ".join(words)

    # Prepare SFT messages
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": (
                f"Clinical text: {marked_text}\n"
                f"Abbreviation: {abbreviation}"
            )
        },
        {
            "role": "assistant",
            "content": meaning
        }
    ]

    return {
        "abstract_id": record["abstract_id"],
        "source": "MeDAL",
        "messages": messages
    }


print("=" * 50)
print("MEDAL V2 SFT DATA PREPARATION")
print("=" * 50)

report = {}

total_records = 0

total_converted = 0

total_errors = 0

# Process each dataset split
for split in SPLITS:

    input_path = INPUT_DIR / f"{split}.jsonl"

    output_path = OUTPUT_DIR / f"{split}.jsonl"

    print(f"\nProcessing {split} dataset...")

    records = 0

    converted = 0

    errors = 0

    converted_records = []

    with open(
        input_path,
        "r",
        encoding="utf-8"
    ) as input_file:

        for line in input_file:

            if not line.strip():
                continue

            records += 1

            try:

                record = json.loads(line)

                sft_record = convert_record(
                    record
                )

                converted_records.append(
                    sft_record
                )

                converted += 1

            except (
                ValueError,
                KeyError,
                TypeError
            ) as error:

                errors += 1

                print(
                    f"Error in record {records}:",
                    error
                )

    # Stop if any conversion fails
    if errors > 0:

        raise RuntimeError(
            f"{split} contains {errors} errors"
        )

    # Save converted dataset
    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as output_file:

        for record in converted_records:

            output_file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    assert records == converted

    report[split] = {
        "input_records": records,
        "converted_records": converted,
        "errors": errors
    }

    total_records += records

    total_converted += converted

    total_errors += errors

    print("Input records:", records)

    print("Converted records:", converted)

    print("Errors:", errors)

    print("Saved to:", output_path)


# Final dataset verification
assert total_records == total_converted

assert total_errors == 0

report["summary"] = {
    "total_input_records": total_records,
    "total_converted_records": total_converted,
    "total_errors": total_errors
}

# Save preparation report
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
print("FINAL SFT DATASET REPORT")
print("=" * 50)

print(
    "Training examples:",
    report["train"]["converted_records"]
)

print(
    "Validation examples:",
    report["validation"]["converted_records"]
)

print(
    "Testing examples:",
    report["test"]["converted_records"]
)

print("Total examples:", total_converted)

print("Total errors:", total_errors)

print("\nSFT DATA PREPARATION COMPLETED!")

print("Report saved to:", REPORT_PATH)

print("Original V1 SFT dataset preserved.")
