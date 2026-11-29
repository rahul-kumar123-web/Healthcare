
import json
import csv
from pathlib import Path

output_dir = Path("datasets/review")
output_dir.mkdir(parents=True, exist_ok=True)


def load_dataset(language):

    path = (
        f"datasets/instructions/"
        f"{language}_instructions.jsonl"
    )

    with open(path, "r", encoding="utf-8") as file:

        return {
            record["id"]: record
            for record in map(json.loads, file)
        }


english = load_dataset("english")
hindi = load_dataset("hindi")

assert set(english) == set(hindi)

output_file = output_dir / "instruction_review.csv"

fields = [
    "id",
    "category",
    "original_instruction",
    "simple_english",
    "simple_hindi",
    "medical_accuracy",
    "information_preserved",
    "english_quality",
    "hindi_quality",
    "additional_advice_added",
    "corrected_english",
    "corrected_hindi",
    "reviewer_notes",
    "reviewer_name",
    "review_date",
    "review_status"
]

with open(
    output_file,
    "w",
    encoding="utf-8-sig",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fields
    )

    writer.writeheader()

    for record_id in sorted(english):

        en = english[record_id]
        hi = hindi[record_id]

        assert en["original"] == hi["original"]

        writer.writerow({
            "id": record_id,
            "category": en.get(
                "category",
                "Starter examples"
            ),
            "original_instruction": en["original"],
            "simple_english": en["simplified"],
            "simple_hindi": hi["simplified"],
            "medical_accuracy": "",
            "information_preserved": "",
            "english_quality": "",
            "hindi_quality": "",
            "additional_advice_added": "",
            "corrected_english": "",
            "corrected_hindi": "",
            "reviewer_notes": "",
            "reviewer_name": "",
            "review_date": "",
            "review_status": "pending_clinician_review"
        })

print("Clinician review file created successfully!")
print("Original instructions:", len(english))
print("Bilingual records:", len(english) * 2)
print("Saved to:", output_file)
print("Review status: Pending")
