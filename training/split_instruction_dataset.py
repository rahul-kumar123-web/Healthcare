
import json
from pathlib import Path
from collections import defaultdict
from sklearn.model_selection import GroupShuffleSplit

input_dir = Path("datasets/instructions")

output_dir = input_dir / "splits"

output_dir.mkdir(parents=True, exist_ok=True)

records = []

# Load English and Hindi datasets
for language in ["english", "hindi"]:

    path = input_dir / f"{language}_instructions.jsonl"

    with open(path, "r", encoding="utf-8") as file:

        for line in file:

            if line.strip():
                records.append(json.loads(line))


# Group bilingual records by ID
pairs = defaultdict(list)

for record in records:
    pairs[record["id"]].append(record)

pair_ids = sorted(pairs)

groups = []

for record_id in pair_ids:

    pair = pairs[record_id]

    assert len(pair) == 2

    assert {r["language"] for r in pair} == {
        "english", "hindi"
    }

    assert pair[0]["original"] == pair[1]["original"]

    group = pair[0].get(
        "template_group",
        record_id
    )

    assert pair[1].get(
        "template_group",
        record_id
    ) == group

    groups.append(group)


# First split: training and temporary
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, temp_idx = next(
    splitter.split(pair_ids, groups=groups)
)

temp_ids = [pair_ids[i] for i in temp_idx]

temp_groups = [groups[i] for i in temp_idx]


# Second split: validation and testing
splitter2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.5,
    random_state=42
)

val_idx, test_idx = next(
    splitter2.split(
        temp_ids,
        groups=temp_groups
    )
)

splits = {
    "train": [pair_ids[i] for i in train_idx],
    "validation": [temp_ids[i] for i in val_idx],
    "test": [temp_ids[i] for i in test_idx]
}


# Verify group separation
split_groups = {}

for split, ids in splits.items():

    split_groups[split] = {
        pairs[record_id][0].get(
            "template_group",
            record_id
        )
        for record_id in ids
    }

assert not (
    split_groups["train"]
    & split_groups["validation"]
)

assert not (
    split_groups["train"]
    & split_groups["test"]
)

assert not (
    split_groups["validation"]
    & split_groups["test"]
)

assert sum(
    len(ids) for ids in splits.values()
) == len(pair_ids)


# Save datasets
total_records = 0

for split, ids in splits.items():

    output_file = output_dir / f"{split}.jsonl"

    count = 0

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        for record_id in ids:

            for record in pairs[record_id]:

                file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

                count += 1

    total_records += count

    print(f"\n{split.upper()}")

    print("Original instructions:", len(ids))
    print("Bilingual records:", count)
    print("Template groups:", len(split_groups[split]))
    print("Saved to:", output_file)


print("\nDataset splitting completed!")
print("Total original instructions:", len(pair_ids))
print("Total bilingual records:", total_records)
print("Template group overlap: 0")
print("Clinical review: Pending")
