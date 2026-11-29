
import json
from collections import Counter

file_path = "datasets/indian_clinical/abbreviation_examples.jsonl"

examples = []

with open(file_path, "r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            examples.append(json.loads(line))

# Count abbreviation frequency
counts = Counter(
    item["abbreviation"] for item in examples
)

print("Total examples:", len(examples))
print("Unique abbreviations:", len(counts))

print("\nAbbreviation frequency:")

for abbreviation, count in sorted(counts.items()):
    print(abbreviation, ":", count)

# Check review status
pending = sum(
    item.get("review_status") == "pending_clinician_review"
    for item in examples
)

print("\nPending clinician review:", pending)
