
import csv
import json
import requests
import os

from itertools import islice
from tqdm import tqdm

URL = (
    "https://zenodo.org/records/"
    "4482922/files/train.csv"
)

OUTPUT_PATH = "datasets/medal_v2/medal_train.jsonl"

TEMP_PATH = OUTPUT_PATH + ".tmp"

LIMIT = 6000

os.makedirs("datasets/medal_v2", exist_ok=True)

if os.path.exists(OUTPUT_PATH):
    raise FileExistsError(
        "V2 dataset already exists."
    )

csv.field_size_limit(10_000_000)

print("=" * 50)
print("MEDAL V2 DATASET DOWNLOAD")
print("=" * 50)

print("Target records:", LIMIT)
print("Connecting to MeDAL dataset...")

count = 0

with requests.get(
    URL,
    stream=True,
    timeout=(30, 120)
) as response:

    response.raise_for_status()

    response.encoding = "utf-8"

    lines = response.iter_lines(
        decode_unicode=True
    )

    reader = csv.DictReader(lines)

    required_fields = {
        "ABSTRACT_ID",
        "TEXT",
        "LOCATION",
        "LABEL"
    }

    if not required_fields.issubset(
        reader.fieldnames or []
    ):
        raise RuntimeError(
            "Unexpected MeDAL dataset schema"
        )

    print("Dataset connected successfully!")
    print("Downloading records...\n")

    with open(
        TEMP_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        for row in tqdm(
            islice(reader, LIMIT),
            total=LIMIT,
            desc="Downloading"
        ):

            file.write(
                json.dumps(
                    row,
                    ensure_ascii=False
                ) + "\n"
            )

            count += 1

if count != LIMIT:

    raise RuntimeError(
        f"Expected {LIMIT} records, got {count}"
    )

os.replace(TEMP_PATH, OUTPUT_PATH)

print("\n" + "=" * 50)
print("DOWNLOAD COMPLETED!")
print("=" * 50)

print("Total records:", count)

print("Saved to:", OUTPUT_PATH)

print(
    "File size:",
    round(
        os.path.getsize(OUTPUT_PATH)
        / 1024**2,
        2
    ),
    "MB"
)

print("Original V1 dataset preserved.")
