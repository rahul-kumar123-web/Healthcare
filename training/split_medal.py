
import json
from sklearn.model_selection import GroupShuffleSplit

input_file = "datasets/medal/medal_processed.jsonl"

# Load dataset
with open(input_file, "r", encoding="utf-8") as file:
    data = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

# Group records by abstract ID
groups = [item["abstract_id"] for item in data]

# Split into training and temporary datasets
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_indices, temp_indices = next(
    splitter.split(data, groups=groups)
)

train_data = [data[i] for i in train_indices]
temp_data = [data[i] for i in temp_indices]

# Split temporary dataset into validation and test
temp_groups = [
    item["abstract_id"] for item in temp_data
]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.5,
    random_state=42
)

val_indices, test_indices = next(
    splitter.split(temp_data, groups=temp_groups)
)

val_data = [temp_data[i] for i in val_indices]
test_data = [temp_data[i] for i in test_indices]

# Function to save datasets
def save_dataset(filename, records):
    with open(filename, "w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

# Save all three datasets
save_dataset("datasets/medal/train.jsonl", train_data)
save_dataset("datasets/medal/validation.jsonl", val_data)
save_dataset("datasets/medal/test.jsonl", test_data)

# Verify no abstract ID overlap
train_ids = {item["abstract_id"] for item in train_data}
val_ids = {item["abstract_id"] for item in val_data}
test_ids = {item["abstract_id"] for item in test_data}

assert not train_ids.intersection(val_ids)
assert not train_ids.intersection(test_ids)
assert not val_ids.intersection(test_ids)

print("Dataset splitting completed!")
print("Total examples:", len(data))
print("Training examples:", len(train_data))
print("Validation examples:", len(val_data))
print("Testing examples:", len(test_data))
print("Abstract ID overlap: 0")
