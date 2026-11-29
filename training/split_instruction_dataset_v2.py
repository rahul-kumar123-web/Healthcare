
import json
import numpy as np

from pathlib import Path
from collections import Counter
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "datasets/instructions_v2/consolidated"

OUTPUT_DIR = ROOT / "datasets/instructions_v2/splits"

REPORT_PATH = (
    ROOT / "evaluation/instruction_v2_split_report.json"
)

SEED = 42

TARGET_RATIOS = {
    "train": 0.80,
    "validation": 0.10,
    "test": 0.10
}


def load_jsonl(path):

    with path.open("r", encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def save_jsonl(path, records):

    with path.open("w", encoding="utf-8") as file:

        for row in records:

            file.write(
                json.dumps(row, ensure_ascii=False)
                + "\n"
            )


print("=" * 60)
print("SIMPLIFICATION V2 GROUPED DATASET SPLIT")
print("=" * 60)


# 1. Load consolidated dataset

english = load_jsonl(
    DATA_DIR / "english_instructions.jsonl"
)

hindi = load_jsonl(
    DATA_DIR / "hindi_instructions.jsonl"
)

quarantine = load_jsonl(
    DATA_DIR / "quarantine_english.jsonl"
)

hindi_map = {
    row["id"]: row
    for row in hindi
}

assert len(english) == len(hindi)

assert len(english) == len({
    row["id"] for row in english
})

assert len(hindi) == len(hindi_map)

assert {
    row["id"] for row in english
} == set(hindi_map)

quarantine_ids = {
    row["id"] for row in quarantine
}

assert not (
    quarantine_ids & set(hindi_map)
)


# 2. Validate bilingual pairs

for row in english:

    hi = hindi_map[row["id"]]

    for field in [
        "original",
        "category",
        "template_group",
        "consolidated_group"
    ]:

        assert row[field] == hi[field]


# 3. Extract group information

groups = np.array([
    row["consolidated_group"]
    for row in english
])

indices = np.arange(len(english))

categories = Counter(
    row["category"]
    for row in english
)

total_pairs = len(english)

print("\nAvailable instruction pairs:", total_pairs)

print("Available bilingual examples:", total_pairs * 2)

print("Consolidated groups:", len(set(groups)))

print("Quarantined pairs:", len(quarantine_ids))


# 4. Search for a balanced grouped split
# Only dataset metadata is used, not model predictions.

best_split = None
best_score = float("inf")

outer_splitter = GroupShuffleSplit(
    n_splits=200,
    test_size=0.20,
    random_state=SEED
)

for attempt, (train_idx, temp_idx) in enumerate(
    outer_splitter.split(indices, groups=groups)
):

    temp_groups = groups[temp_idx]

    if len(set(temp_groups)) < 2:
        continue

    inner_splitter = GroupShuffleSplit(
        n_splits=5,
        test_size=0.50,
        random_state=SEED + attempt
    )

    for val_local, test_local in inner_splitter.split(
        temp_idx,
        groups=temp_groups
    ):

        candidate = {
            "train": train_idx,
            "validation": temp_idx[val_local],
            "test": temp_idx[test_local]
        }

        score = 0.0

        for name, split_idx in candidate.items():

            target = TARGET_RATIOS[name]

            actual = len(split_idx) / total_pairs

            score += abs(actual - target)

            split_categories = Counter(
                english[int(i)]["category"]
                for i in split_idx
            )

            for category, count in categories.items():

                category_ratio = (
                    split_categories[category] / count
                )

                score += (
                    abs(category_ratio - target)
                    / len(categories)
                )

                # Penalize missing categories

                if split_categories[category] == 0:

                    score += 1.0

        if score < best_score:

            best_score = score

            best_split = {
                name: idx.copy()
                for name, idx in candidate.items()
            }


if best_split is None:

    raise RuntimeError(
        "Unable to create a valid grouped split."
    )


# 5. Prepare bilingual split records

splits = {}

for name, split_idx in best_split.items():

    records = []

    for index in sorted(split_idx):

        en = english[int(index)]

        hi = hindi_map[en["id"]]

        records.append(en)
        records.append(hi)

    splits[name] = records


# 6. Verify no group or ID leakage

split_ids = {}

split_groups = {}

split_originals = {}

for name, records in splits.items():

    split_ids[name] = {
        row["id"]
        for row in records
    }

    split_groups[name] = {
        row["consolidated_group"]
        for row in records
    }

    split_originals[name] = {
        " ".join(
            row["original"].lower().split()
        )
        for row in records
    }

    assert len(records) == len(
        split_ids[name]
    ) * 2

    assert not (
        split_ids[name] & quarantine_ids
    )


comparisons = [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test")
]

for first, second in comparisons:

    assert not (
        split_ids[first] & split_ids[second]
    )

    assert not (
        split_groups[first] & split_groups[second]
    )

    assert not (
        split_originals[first] & split_originals[second]
    )


assert sum(
    len(records)
    for records in splits.values()
) == total_pairs * 2


# 7. Protect existing split files

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

for name in splits:

    if (OUTPUT_DIR / f"{name}.jsonl").exists():

        raise RuntimeError(
            f"{name}.jsonl already exists. "
            "Existing split preserved."
        )


# 8. Save split datasets

for name, records in splits.items():

    save_jsonl(
        OUTPUT_DIR / f"{name}.jsonl",
        records
    )


# 9. Prepare split statistics

statistics = {}

for name, records in splits.items():

    language_counts = Counter(
        row["language"]
        for row in records
    )

    category_counts = Counter(
        row["category"]
        for row in records
        if row["language"] == "english"
    )

    missing_categories = sorted(
        set(categories) - set(category_counts)
    )

    statistics[name] = {
        "instruction_pairs": len(split_ids[name]),
        "total_examples": len(records),
        "english_examples": language_counts["english"],
        "hindi_examples": language_counts["hindi"],
        "consolidated_groups": len(split_groups[name]),
        "percentage": round(
            len(split_ids[name]) / total_pairs * 100,
            2
        ),
        "category_distribution": dict(category_counts),
        "missing_categories": missing_categories
    }


# 10. Save split report

report = {
    "random_seed": SEED,
    "method": "Balanced GroupShuffleSplit",
    "total_instruction_pairs": total_pairs,
    "total_bilingual_examples": total_pairs * 2,
    "quarantined_pairs": len(quarantine_ids),
    "target_ratios": TARGET_RATIOS,
    "split_statistics": statistics,
    "group_overlap": 0,
    "id_overlap": 0,
    "exact_original_overlap": 0,
    "quarantine_id_overlap": 0,
    "manual_semantic_review": "pending",
    "clinical_review": "pending",
    "evaluation_type": "synthetic_grouped_holdout"
}

with REPORT_PATH.open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )


# 11. Display final results

print("\n" + "=" * 60)
print("FINAL DATASET SPLIT")
print("=" * 60)

for name, stats in statistics.items():

    print(f"\n{name.upper()} DATASET")

    print(
        "Instruction pairs:",
        stats["instruction_pairs"]
    )

    print(
        "English examples:",
        stats["english_examples"]
    )

    print(
        "Hindi examples:",
        stats["hindi_examples"]
    )

    print(
        "Total examples:",
        stats["total_examples"]
    )

    print(
        "Consolidated groups:",
        stats["consolidated_groups"]
    )

    print(
        "Percentage:",
        stats["percentage"]
    )

    print("Category distribution:")

    for category, count in (
        stats["category_distribution"].items()
    ):

        print(f"  {category}: {count}")

    print(
        "Missing categories:",
        stats["missing_categories"]
    )


print("\n" + "=" * 60)
print("DATA LEAKAGE CHECK")
print("=" * 60)

print("Group overlap: 0")
print("ID overlap: 0")
print("Exact original overlap: 0")
print("Quarantine ID overlap: 0")

print("\nTotal bilingual examples:", total_pairs * 2)

print("Dataset saved to:", OUTPUT_DIR)

print("Report saved to:", REPORT_PATH)

print("Manual semantic review: Pending")
print("Clinical review: Pending")

print("\nGROUPED DATASET SPLIT COMPLETED")
