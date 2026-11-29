
import json
import hashlib

from pathlib import Path
from collections import defaultdict
from sklearn.model_selection import GroupShuffleSplit

# Configuration
DATA_PATH = Path(
    "datasets/medal_v2/medal_processed.jsonl"
)

V1_PATH = Path(
    "datasets/medal/medal_processed.jsonl"
)

V1_TEST_PATH = Path(
    "datasets/medal/test.jsonl"
)

OUTPUT_DIR = Path("datasets/medal_v2")

REPORT_PATH = Path(
    "evaluation/medal_v2_split_report.json"
)

SEED = 42


def load_jsonl(path):

    with open(path, "r", encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def text_hash(text):

    try:
        text = text.encode("latin1").decode("utf-8")

    except (UnicodeEncodeError, UnicodeDecodeError):
        pass

    normalized = " ".join(
        text.lower().split()
    )

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def save_jsonl(path, records):

    with open(path, "w", encoding="utf-8") as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )


# Load datasets
records = load_jsonl(DATA_PATH)

v1_records = load_jsonl(V1_PATH)

v1_test = load_jsonl(V1_TEST_PATH)

v1_ids = {
    str(record["abstract_id"])
    for record in v1_records
}

v1_hashes = {
    text_hash(record["text"])
    for record in v1_records
}

protected_ids = {
    str(record["abstract_id"])
    for record in v1_test
}

protected_hashes = {
    text_hash(record["text"])
    for record in v1_test
}

print("=" * 50)
print("MEDAL V2 DATASET SPLITTING")
print("=" * 50)

print("Total V2 records:", len(records))

print("Previously used V1 records:", len(v1_records))

# Verify V1 test protection
for record in records:

    assert str(
        record["abstract_id"]
    ) not in protected_ids

    assert text_hash(
        record["text"]
    ) not in protected_hashes


# Group records by connected abstract IDs
# and identical normalized texts
parent = list(range(len(records)))


def find(index):

    while parent[index] != index:

        parent[index] = parent[parent[index]]

        index = parent[index]

    return index


def union(first, second):

    first_root = find(first)

    second_root = find(second)

    if first_root != second_root:

        parent[second_root] = first_root


seen_ids = {}

seen_hashes = {}

for index, record in enumerate(records):

    abstract_id = str(record["abstract_id"])

    current_hash = text_hash(record["text"])

    if abstract_id in seen_ids:

        union(index, seen_ids[abstract_id])

    else:

        seen_ids[abstract_id] = index

    if current_hash in seen_hashes:

        union(index, seen_hashes[current_hash])

    else:

        seen_hashes[current_hash] = index


# Collect connected groups
groups = defaultdict(list)

for index in range(len(records)):

    groups[find(index)].append(index)


# Keep previously used V1 groups in training only
old_indices = []

fresh_indices = []

for group_indices in groups.values():

    previously_used = any(

        str(records[index]["abstract_id"]) in v1_ids

        or text_hash(
            records[index]["text"]
        ) in v1_hashes

        for index in group_indices
    )

    if previously_used:

        old_indices.extend(group_indices)

    else:

        fresh_indices.extend(group_indices)


print("V1-related training records:", len(old_indices))

print("Fresh records:", len(fresh_indices))

# Reserve approximately 20% of total records
# from fresh records for validation and testing
holdout_fraction = (
    0.20 * len(records)
    / len(fresh_indices)
)

if not 0 < holdout_fraction < 1:

    raise RuntimeError(
        "Not enough fresh records for independent splitting"
    )

fresh_groups = [
    find(index)
    for index in fresh_indices
]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=holdout_fraction,
    random_state=SEED
)

train_positions, holdout_positions = next(
    splitter.split(
        fresh_indices,
        groups=fresh_groups
    )
)

train_indices = old_indices + [
    fresh_indices[position]
    for position in train_positions
]

holdout_indices = [
    fresh_indices[position]
    for position in holdout_positions
]

# Split holdout into validation and test
holdout_groups = [
    find(index)
    for index in holdout_indices
]

second_splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.5,
    random_state=SEED
)

val_positions, test_positions = next(
    second_splitter.split(
        holdout_indices,
        groups=holdout_groups
    )
)

validation_indices = [
    holdout_indices[position]
    for position in val_positions
]

test_indices = [
    holdout_indices[position]
    for position in test_positions
]

# Create final datasets
splits = {
    "train": [
        records[index]
        for index in train_indices
    ],
    "validation": [
        records[index]
        for index in validation_indices
    ],
    "test": [
        records[index]
        for index in test_indices
    ]
}


# Data leakage verification
def get_ids(data):

    return {
        str(record["abstract_id"])
        for record in data
    }


def get_hashes(data):

    return {
        text_hash(record["text"])
        for record in data
    }


pairs = [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test")
]

for first, second in pairs:

    assert not (
        get_ids(splits[first])
        & get_ids(splits[second])
    ), "Abstract ID leakage detected"

    assert not (
        get_hashes(splits[first])
        & get_hashes(splits[second])
    ), "Text leakage detected"


# Ensure validation and test are fresh
for name in ["validation", "test"]:

    assert not (
        get_ids(splits[name]) & v1_ids
    )

    assert not (
        get_hashes(splits[name]) & v1_hashes
    )


# Verify every record is assigned exactly once
all_indices = (
    train_indices
    + validation_indices
    + test_indices
)

assert len(all_indices) == len(records)

assert len(set(all_indices)) == len(records)

assert set(all_indices) == set(range(len(records)))

# Save datasets
for name, data in splits.items():

    output_path = OUTPUT_DIR / f"{name}.jsonl"

    save_jsonl(output_path, data)


# Generate report
report = {
    "total_records": len(records),
    "train_records": len(splits["train"]),
    "validation_records": len(splits["validation"]),
    "test_records": len(splits["test"]),
    "v1_related_training_records": len(old_indices),
    "fresh_records": len(fresh_indices),
    "connected_groups": len(groups),
    "abstract_id_overlap": 0,
    "text_overlap": 0,
    "v1_test_overlap": 0,
    "v1_validation_and_test_overlap": 0,
    "random_seed": SEED
}

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(report, file, indent=4)


print("\n" + "=" * 50)
print("DATASET SPLITTING RESULTS")
print("=" * 50)

for key, value in report.items():

    print(
        key.replace("_", " ").title(),
        ":",
        value
    )

print("\nALL LEAKAGE CHECKS PASSED!")

print("\nFiles saved:")

for name in splits:

    print(OUTPUT_DIR / f"{name}.jsonl")

print("\nReport saved to:", REPORT_PATH)

print("\nV2 DATASET SPLITTING COMPLETED!")
