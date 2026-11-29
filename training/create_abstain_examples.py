
import json
import os

output_file = "datasets/indian_clinical/abstain_examples.jsonl"

examples = [
    {
        "text": "Patient advised OD.",
        "abbreviation": "OD",
        "meaning": "Insufficient context",
        "context": "Unspecified",
        "action": "abstain"
    },
    {
        "text": "Ophthalmology: prescribed drops to OD.",
        "abbreviation": "OD",
        "meaning": "Right eye",
        "context": "Ophthalmology",
        "action": "resolve"
    },
    {
        "text": "Prescription: Take one tablet OD.",
        "abbreviation": "OD",
        "meaning": "Once daily",
        "context": "Medication prescription",
        "action": "resolve"
    },
    {
        "text": "Patient record mentions CP.",
        "abbreviation": "CP",
        "meaning": "Insufficient context",
        "context": "Unspecified",
        "action": "abstain"
    },
    {
        "text": "Patient reports CP radiating to the left arm.",
        "abbreviation": "CP",
        "meaning": "Chest pain",
        "context": "Presenting complaint",
        "action": "resolve"
    },
    {
        "text": "Clinical note mentions MS.",
        "abbreviation": "MS",
        "meaning": "Insufficient context",
        "context": "Unspecified",
        "action": "abstain"
    }
]

os.makedirs(os.path.dirname(output_file), exist_ok=True)

with open(output_file, "w", encoding="utf-8") as file:
    for example in examples:
        example["review_status"] = "pending_clinician_review"

        file.write(
            json.dumps(example, ensure_ascii=False) + "\n"
        )

print("Abstain dataset created successfully!")
print("Total examples:", len(examples))

print("Resolve examples:", sum(
    e["action"] == "resolve" for e in examples
))

print("Abstain examples:", sum(
    e["action"] == "abstain" for e in examples
))

print("Saved to:", output_file)
