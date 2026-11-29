
import json
import os

input_file = "datasets/medal/medal_train.jsonl"
output_file = "datasets/medal/medal_processed.jsonl"

processed = []
skipped = 0

with open(input_file, "r", encoding="utf-8") as file:

    for line in file:

        try:
            data = json.loads(line)

            abstract_id = data["ABSTRACT_ID"]
            text = data["TEXT"].strip()
            location = int(data["LOCATION"])
            meaning = data["LABEL"].strip()

            # Repair possible encoding issues
            try:
                text = text.encode("latin1").decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                pass

            # Split text into words
            words = text.split()

            # Validate token position
            if location < 0 or location >= len(words):
                skipped += 1
                continue

            abbreviation = words[location]

            if not text or not meaning:
                skipped += 1
                continue

            example = {
                "abstract_id": abstract_id,
                "text": text,
                "abbreviation": abbreviation,
                "meaning": meaning,
                "location": location,
                "source": "MeDAL"
            }

            processed.append(example)

        except (json.JSONDecodeError, KeyError, ValueError, TypeError):
            skipped += 1

os.makedirs(os.path.dirname(output_file), exist_ok=True)

with open(output_file, "w", encoding="utf-8") as file:

    for example in processed:

        file.write(
            json.dumps(example, ensure_ascii=False) + "\n"
        )

print("MeDAL preprocessing completed!")
print("Processed examples:", len(processed))
print("Skipped examples:", skipped)
print("Saved to:", output_file)

if processed:
    print("\nFirst processed example:")
    print("Abbreviation:", processed[0]["abbreviation"])
    print("Meaning:", processed[0]["meaning"])
    print("Location:", processed[0]["location"])
