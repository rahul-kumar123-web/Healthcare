
import requests
import csv
import json
import os
from itertools import islice

url = "https://zenodo.org/records/4482922/files/train.csv"

output_file = "datasets/medal/medal_train.jsonl"

os.makedirs(os.path.dirname(output_file), exist_ok=True)

print("Connecting to MeDAL dataset...", flush=True)

with requests.get(
    url,
    stream=True,
    timeout=(30, 120)
) as response:

    response.raise_for_status()
    response.encoding = "utf-8"

    print("Connection successful!", flush=True)

    reader = csv.DictReader(
        response.iter_lines(decode_unicode=True)
    )

    count = 0

    with open(output_file, "w", encoding="utf-8") as file:

        for row in islice(reader, 1000):

            file.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )

            count += 1

            if count % 100 == 0:
                print(
                    f"Downloaded {count} examples",
                    flush=True
                )

print("\nDownload finished!")
print("Total examples:", count)
print("Saved to:", output_file)
