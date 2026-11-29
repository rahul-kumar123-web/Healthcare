
import json
import os

input_dir = "datasets/medal"
output_dir = "datasets/sft"

os.makedirs(output_dir, exist_ok=True)

system_prompt = (
    "You are a clinical documentation assistant. "
    "Resolve medical abbreviations using context. "
    "Return only the full form. "
    "If context is insufficient, return "
    "Insufficient context. "
    "Do not provide medical advice."
)


def prepare_dataset(split):

    input_file = f"{input_dir}/{split}.jsonl"
    output_file = f"{output_dir}/{split}.jsonl"

    count = 0

    with open(input_file, "r", encoding="utf-8") as source:
        with open(output_file, "w", encoding="utf-8") as target:

            for line in source:

                if not line.strip():
                    continue

                data = json.loads(line)

                # Mark the exact target abbreviation
                words = data["text"].split()
                location = int(data["location"])

                if words[location] != data["abbreviation"]:
                    raise ValueError("Target abbreviation mismatch")

                words[location] = (
                    "[TARGET] "
                    + words[location]
                    + " [/TARGET]"
                )

                marked_text = " ".join(words)

                example = {
                    "abstract_id": data["abstract_id"],
                    "source": "MeDAL",
                    "messages": [
                        {
                            "role": "system",
                            "content": system_prompt
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Clinical text: {marked_text}\n"
                                f"Abbreviation: {data['abbreviation']}"
                            )
                        },
                        {
                            "role": "assistant",
                            "content": data["meaning"]
                        }
                    ]
                }

                target.write(
                    json.dumps(example, ensure_ascii=False) + "\n"
                )

                count += 1

    print(f"{split}: {count} examples prepared")

    return count


total = 0

for split in ["train", "validation", "test"]:
    total += prepare_dataset(split)

print("\nSFT dataset preparation completed!")
print("Total examples:", total)
print("Saved to:", output_dir)
