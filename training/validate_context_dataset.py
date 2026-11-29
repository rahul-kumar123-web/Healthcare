
import json
import re

file_path = "datasets/indian_clinical/context_examples.jsonl"

required_fields = [
    "text",
    "abbreviation",
    "meaning",
    "context",
    "ambiguity_status",
    "review_status"
]

total = 0
valid = 0
errors = []

with open(file_path, "r", encoding="utf-8") as file:

    for line_number, line in enumerate(file, start=1):

        if not line.strip():
            continue

        total += 1

        try:
            data = json.loads(line)

            # Check required fields
            missing = [
                field for field in required_fields
                if not data.get(field)
            ]

            if missing:
                errors.append(
                    f"Line {line_number}: Missing fields {missing}"
                )
                continue

            # Check abbreviation in text
            abbreviation = data["abbreviation"]

            pattern = r"(?<!\w)" + re.escape(abbreviation) + r"(?!\w)"

            if not re.search(pattern, data["text"], re.IGNORECASE):
                errors.append(
                    f"Line {line_number}: Abbreviation not found"
                )
                continue

            # Check review status
            if data["review_status"] != "pending_clinician_review":
                errors.append(
                    f"Line {line_number}: Invalid review status"
                )
                continue

            valid += 1

        except json.JSONDecodeError:
            errors.append(
                f"Line {line_number}: Invalid JSON"
            )

print("Total examples:", total)
print("Valid examples:", valid)
print("Errors:", len(errors))

for error in errors:
    print(error)
