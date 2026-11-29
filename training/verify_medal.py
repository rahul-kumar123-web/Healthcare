import json

with open("datasets/medal/medal_processed.jsonl", encoding="utf-8") as file:
    for i, line in enumerate(file):
        if i == 10:
            break

        data = json.loads(line)

        print("Example:", i + 1)
        print("Abbreviation:", data["abbreviation"])
        print("Meaning:", data["meaning"])
        print("Location:", data["location"])
        print("-" * 40)