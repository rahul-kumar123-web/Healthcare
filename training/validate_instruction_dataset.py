
import json

required_fields = [
    "id",
    "original",
    "simplified",
    "language",
    "source",
    "review_status"
]

datasets = {}
total_errors = 0

for language in ["english", "hindi"]:

    path = f"datasets/instructions/{language}_instructions.jsonl"

    total = 0
    valid = 0
    errors = 0
    records = {}

    print(f"\nValidating {language} dataset...")

    with open(path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            total += 1

            try:
                data = json.loads(line)

                # Check required fields
                for field in required_fields:

                    if field not in data:
                        raise ValueError(f"Missing field: {field}")

                    if not isinstance(data[field], str):
                        raise ValueError(f"Invalid field: {field}")

                    if not data[field].strip():
                        raise ValueError(f"Empty field: {field}")

                # Check language
                if data["language"] != language:
                    raise ValueError("Language mismatch")

                # Check duplicate IDs
                if data["id"] in records:
                    raise ValueError("Duplicate ID")

                # Check review status
                if data["review_status"] != "pending_clinician_review":
                    raise ValueError("Unexpected review status")

                # Check Hindi characters
                if language == "hindi":

                    if not any(
                        "\u0900" <= char <= "\u097F"
                        for char in data["simplified"]
                    ):
                        raise ValueError("Hindi characters not found")

                records[data["id"]] = data
                valid += 1

            except (ValueError, TypeError) as error:

                errors += 1
                print(f"Line {line_number}: {error}")

    datasets[language] = records
    total_errors += errors

    print("Total examples:", total)
    print("Valid examples:", valid)
    print("Errors:", errors)


# Check English-Hindi pairing
print("\nChecking bilingual pairs...")

english = datasets["english"]
hindi = datasets["hindi"]

pair_errors = 0

for record_id in set(english) | set(hindi):

    if record_id not in english or record_id not in hindi:

        print("Missing pair:", record_id)
        pair_errors += 1

    elif english[record_id]["original"] != hindi[record_id]["original"]:

        print("Original instruction mismatch:", record_id)
        pair_errors += 1

total_errors += pair_errors

print("Pairing errors:", pair_errors)
print("Total errors:", total_errors)

if total_errors == 0:

    print("\nDataset structural validation successful!")

else:

    print("\nDataset requires correction!")

print("Clinical review: Pending")
