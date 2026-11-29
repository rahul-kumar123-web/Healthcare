
import json
import re
from collections import Counter

report = {}

for language in ["english", "hindi"]:

    path = f"datasets/instructions/{language}_instructions.jsonl"

    with open(path, "r", encoding="utf-8") as file:

        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    total = len(records)

    categories = Counter(
        record.get("category", "Starter examples")
        for record in records
    )

    templates = Counter(
        record.get("template_group", record["id"])
        for record in records
    )

    review_status = Counter(
        record["review_status"]
        for record in records
    )

    originals = [
        record["original"].strip().lower()
        for record in records
    ]

    duplicates = total - len(set(originals))

    number_mismatches = []

    for record in records:

        original_numbers = Counter(
            re.findall(r"\d+", record["original"])
        )

        simplified_numbers = Counter(
            re.findall(r"\d+", record["simplified"])
        )

        if original_numbers != simplified_numbers:

            number_mismatches.append(record["id"])

    print("\n" + "=" * 45)
    print(language.upper(), "DATASET ANALYSIS")
    print("=" * 45)

    print("Total records:", total)
    print("Duplicate originals:", duplicates)
    print("Template groups:", len(templates))
    print("Numeric mismatches:", len(number_mismatches))

    print("\nCategory distribution:")

    for category, count in categories.items():
        print(f"{category}: {count}")

    print("\nReview status:")

    for status, count in review_status.items():
        print(f"{status}: {count}")

    report[language] = {
        "total_records": total,
        "duplicate_originals": duplicates,
        "template_groups": len(templates),
        "categories": dict(categories),
        "review_status": dict(review_status),
        "numeric_mismatches": number_mismatches
    }

output_file = "evaluation/instruction_dataset_report.json"

with open(output_file, "w", encoding="utf-8") as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\nDataset quality analysis completed!")
print("Report saved to:", output_file)
