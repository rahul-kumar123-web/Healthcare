
import json

from pathlib import Path
from collections import Counter, defaultdict


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "datasets/instructions_v2/expanded"

OUTPUT_DIR = ROOT / "datasets/instructions_v2/consolidated"

REPORT_PATH = (
    ROOT / "evaluation/instruction_v2_semantic_report.json"
)

OUTPUT_REPORT = (
    ROOT / "evaluation/instruction_v2_consolidation_report.json"
)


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
print("V2 TEMPLATE GROUP CONSOLIDATION")
print("=" * 60)


# 1. Load datasets

english = load_jsonl(
    DATA_DIR / "english_instructions.jsonl"
)

hindi = load_jsonl(
    DATA_DIR / "hindi_instructions.jsonl"
)

with REPORT_PATH.open("r", encoding="utf-8") as file:

    report = json.load(file)


assert len(english) == len(hindi)

assert {
    row["id"] for row in english
} == {
    row["id"] for row in hindi
}


# 2. Collect template groups

groups = sorted({
    row["template_group"]
    for row in english
})

parent = {
    group: group
    for group in groups
}


# 3. Union-Find algorithm

def find(group):

    if parent[group] != group:

        parent[group] = find(parent[group])

    return parent[group]


def union(group_a, group_b):

    root_a = find(group_a)
    root_b = find(group_b)

    if root_a != root_b:

        first, second = sorted([
            root_a,
            root_b
        ])

        parent[second] = first


# 4. Merge related template groups

for item in report["related_group_details"]:

    union(
        item["group_a"],
        item["group_b"]
    )


# 5. Merge matching template signatures

for item in report["cross_group_signature_details"]:

    matched_groups = item["template_groups"]

    for group in matched_groups[1:]:

        union(
            matched_groups[0],
            group
        )


# 6. Build consolidated groups

components = defaultdict(list)

for group in groups:

    components[find(group)].append(group)


group_mapping = {}

for index, root in enumerate(
    sorted(components),
    start=1
):

    consolidated_id = f"GROUP-V2-{index:03d}"

    for group in components[root]:

        group_mapping[group] = consolidated_id


# 7. Identify quarantine groups

flagged_groups = set(
    report["flagged_template_groups"]
)

flagged_components = {
    find(group)
    for group in flagged_groups
}

quarantine_groups = {
    group
    for group in groups
    if find(group) in flagged_components
}


# 8. Separate retained and quarantined records

retained_english = []
retained_hindi = []

quarantine_english = []
quarantine_hindi = []


for records, retained, quarantine in [

    (
        english,
        retained_english,
        quarantine_english
    ),

    (
        hindi,
        retained_hindi,
        quarantine_hindi
    )

]:

    for row in records:

        record = dict(row)

        original_group = row["template_group"]

        record["consolidated_group"] = (
            group_mapping[original_group]
        )

        if original_group in quarantine_groups:

            record["quarantine_reason"] = (
                "Potential V1 held-out overlap"
            )

            quarantine.append(record)

        else:

            retained.append(record)


# 9. Validate bilingual pair integrity

assert {
    row["id"] for row in retained_english
} == {
    row["id"] for row in retained_hindi
}

assert {
    row["id"] for row in quarantine_english
} == {
    row["id"] for row in quarantine_hindi
}

assert len(retained_english) + len(
    quarantine_english
) == len(english)

assert len(retained_hindi) + len(
    quarantine_hindi
) == len(hindi)


retained_groups = {
    row["consolidated_group"]
    for row in retained_english
}

quarantined_groups = {
    row["consolidated_group"]
    for row in quarantine_english
}

assert not (
    retained_groups & quarantined_groups
)


# 10. Save datasets

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

save_jsonl(
    OUTPUT_DIR / "english_instructions.jsonl",
    retained_english
)

save_jsonl(
    OUTPUT_DIR / "hindi_instructions.jsonl",
    retained_hindi
)

save_jsonl(
    OUTPUT_DIR / "quarantine_english.jsonl",
    quarantine_english
)

save_jsonl(
    OUTPUT_DIR / "quarantine_hindi.jsonl",
    quarantine_hindi
)


# 11. Generate report

category_counts = Counter(
    row["category"]
    for row in retained_english
)

group_counts = Counter(
    row["consolidated_group"]
    for row in retained_english
)

result = {
    "original_instruction_pairs": len(english),
    "original_template_groups": len(groups),
    "consolidated_groups": len(components),
    "retained_consolidated_groups": len(
        retained_groups
    ),
    "directly_flagged_groups": sorted(
        flagged_groups
    ),
    "quarantined_template_groups": sorted(
        quarantine_groups
    ),
    "retained_instruction_pairs": len(
        retained_english
    ),
    "quarantined_instruction_pairs": len(
        quarantine_english
    ),
    "retained_bilingual_examples": (
        len(retained_english) * 2
    ),
    "quarantined_bilingual_examples": (
        len(quarantine_english) * 2
    ),
    "category_distribution": dict(
        category_counts
    ),
    "group_distribution": dict(
        group_counts
    ),
    "group_mapping": group_mapping,
    "retained_quarantine_group_overlap": 0,
    "manual_semantic_review": "pending",
    "clinical_review": "pending",
    "original_dataset_modified": False
}

with OUTPUT_REPORT.open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        result,
        file,
        indent=4,
        ensure_ascii=False
    )


# 12. Display results

print("\nOriginal instruction pairs:", len(english))

print("Original template groups:", len(groups))

print("Consolidated groups:", len(components))

print(
    "Retained consolidated groups:",
    len(retained_groups)
)

print("\nDirectly flagged groups:", len(flagged_groups))

print(
    "Quarantined template groups:",
    len(quarantine_groups)
)

print(
    "Quarantined instruction pairs:",
    len(quarantine_english)
)

print(
    "Retained instruction pairs:",
    len(retained_english)
)

print(
    "Retained bilingual examples:",
    len(retained_english) * 2
)

print("\nCategory distribution:")

for category, count in category_counts.items():

    print(f"{category}: {count}")


print("\nLargest consolidated groups:")

for group, count in group_counts.most_common(5):

    print(f"{group}: {count} pairs")


print("\nRetained-quarantine group overlap: 0")

print("Original dataset unchanged.")

print("Manual semantic review: Pending")

print("Clinical review: Pending")

print("\nDataset saved to:", OUTPUT_DIR)

print("Report saved to:", OUTPUT_REPORT)

print("\nTEMPLATE CONSOLIDATION COMPLETED")
