import json
import os

output_file = "datasets/indian_clinical/context_examples.jsonl"

examples = [
    {
        "text": "Patient has h/o DM.",
        "abbreviation": "DM",
        "meaning": "Diabetes mellitus",
        "context": "Past medical history",
        "ambiguity_status": "meaning_verification_required"
    },
    {
        "text": "Patient complains of SOB during physical activity.",
        "abbreviation": "SOB",
        "meaning": "Shortness of breath",
        "context": "Respiratory symptoms",
        "ambiguity_status": "meaning_verification_required"
    },
    {
        "text": "Patient presented with CP since morning.",
        "abbreviation": "CP",
        "meaning": "Chest pain",
        "context": "Presenting complaint",
        "ambiguity_status": "context_review_required"
    },
    {
        "text": "Patient has a family history of HTN.",
        "abbreviation": "HTN",
        "meaning": "Hypertension",
        "context": "Family history",
        "ambiguity_status": "meaning_verification_required"
    },
    {
        "text": "Ophthalmology examination: apply prescribed drops to OD.",
        "abbreviation": "OD",
        "meaning": "Right eye",
        "context": "Ophthalmology",
        "ambiguity_status": "context_review_required"
    }
]

os.makedirs(os.path.dirname(output_file), exist_ok=True)

with open(output_file, "w", encoding="utf-8") as file:
    for example in examples:
        example["review_status"] = "pending_clinician_review"
        file.write(json.dumps(example, ensure_ascii=False) + "\n")

print("Context dataset updated successfully!")
print("Total examples:", len(examples))