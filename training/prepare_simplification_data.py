
import json
from pathlib import Path

input_dir = Path("datasets/instructions/splits")

output_dir = Path("datasets/simplification_sft")

output_dir.mkdir(parents=True, exist_ok=True)

system_prompt = (
    "You are a clinical documentation assistant. "
    "Rewrite clinical instructions in simple language. "
    "Preserve all original medical information, "
    "including dosage, frequency, duration, "
    "conditions and warnings. "
    "Do not add medical advice. "
    "Do not guess unclear information. "
    "If an instruction is ambiguous, flag it "
    "for clinician review. "
    "Return only the simplified instruction "
    "or a clarification request."
)


def prepare_dataset(split):

    input_file = input_dir / f"{split}.jsonl"

    output_file = output_dir / f"{split}.jsonl"

    count = 0

    with open(
        input_file, "r", encoding="utf-8"
    ) as source:

        with open(
            output_file, "w", encoding="utf-8"
        ) as target:

            for line in source:

                if not line.strip():
                    continue

                data = json.loads(line)

                language = data["language"]

                if language not in ["english", "hindi"]:
                    raise ValueError("Unsupported language")

                example = {
                    "id": data["id"],
                    "language": language,
                    "source": data["source"],
                    "template_group": data.get(
                        "template_group",
                        data["id"]
                    ),
                    "review_status": data["review_status"],
                    "messages": [
                        {
                            "role": "system",
                            "content": system_prompt
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Language: {language.title()}\n"
                                f"Clinical instruction: "
                                f"{data['original']}"
                            )
                        },
                        {
                            "role": "assistant",
                            "content": data["simplified"]
                        }
                    ]
                }

                target.write(
                    json.dumps(
                        example,
                        ensure_ascii=False
                    ) + "\n"
                )

                count += 1

    print(f"{split}: {count} examples prepared")

    return count


total = 0

for split in ["train", "validation", "test"]:

    total += prepare_dataset(split)

print("\nSimplification SFT preparation completed!")
print("Total records:", total)
print("Saved to:", output_dir)
print("Clinical review: Pending")
print("Dataset status: Provisional")
