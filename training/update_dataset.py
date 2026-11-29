
import json

file_path = "datasets/indian_clinical/abbreviation_examples.jsonl"

updated_examples = []

# Ambiguous abbreviations
ambiguous_abbreviations = ["OD", "SOS", "PRN", "HS"]

with open(file_path, "r", encoding="utf-8") as file:
    for line in file:
        if not line.strip():
            continue

        data = json.loads(line)

        # Add review status to every example
        data["review_status"] = "pending_clinician_review"

        # Mark whether context needs special review
        if data["abbreviation"] in ambiguous_abbreviations:
            data["ambiguity_status"] = "context_review_required"
        else:
            data["ambiguity_status"] = "meaning_verification_required"

        updated_examples.append(data)

# Save updated dataset
with open(file_path, "w", encoding="utf-8") as file:
    for example in updated_examples:
        file.write(json.dumps(example, ensure_ascii=False) + "\n")

print("Dataset updated successfully!")
print("Total examples:", len(updated_examples))
print("All examples marked for clinician review.")
