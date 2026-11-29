
import json
import re

from collections import Counter, defaultdict

DATA_PATH = "datasets/medal/medal_processed.jsonl"

OUTPUT_PATH = "evaluation/medal_quality_report.json"

records = []

with open(DATA_PATH, "r", encoding="utf-8") as file:

    for line in file:

        if line.strip():
            records.append(json.loads(line))

abbreviation_counts = Counter()

meaning_counts = Counter()

abbreviation_meanings = defaultdict(set)

text_counts = Counter()

record_counts = Counter()

issues = []

for index, record in enumerate(records, start=1):

    text = record["text"]

    abbreviation = record["abbreviation"].strip()

    meaning = record["meaning"].strip()

    location = int(record["location"])

    words = text.split()

    abbreviation_counts[abbreviation] += 1

    meaning_counts[meaning.lower()] += 1

    abbreviation_meanings[abbreviation].add(
        meaning.lower()
    )

    normalized_text = " ".join(
        text.lower().split()
    )

    text_counts[normalized_text] += 1

    record_counts[
        (
            normalized_text,
            location,
            abbreviation,
            meaning.lower()
        )
    ] += 1

    record_issues = []

    if not abbreviation:
        record_issues.append("empty_abbreviation")

    if not meaning:
        record_issues.append("empty_meaning")

    if not 0 <= location < len(words):

        record_issues.append("invalid_location")

    elif words[location] != abbreviation:

        record_issues.append("location_mismatch")

    if abbreviation.lower() == meaning.lower():

        record_issues.append(
            "abbreviation_equals_meaning"
        )

    if re.search(r"[�ÃÂÎ]", text + meaning):

        record_issues.append(
            "possible_encoding_issue"
        )

    if record_issues:

        issues.append({
            "record": index,
            "abstract_id": record.get("abstract_id"),
            "abbreviation": abbreviation,
            "meaning": meaning,
            "issues": record_issues
        })


ambiguous = {
    abbreviation: sorted(meanings)
    for abbreviation, meanings
    in abbreviation_meanings.items()
    if len(meanings) > 1
}

duplicate_texts = sum(
    count - 1
    for count in text_counts.values()
    if count > 1
)

duplicate_records = sum(
    count - 1
    for count in record_counts.values()
    if count > 1
)

issue_counts = Counter(
    issue
    for record in issues
    for issue in record["issues"]
)

print("=" * 50)
print("MEDAL DATASET QUALITY AUDIT")
print("=" * 50)

print("Total records:", len(records))

print(
    "Unique abbreviations:",
    len(abbreviation_counts)
)

print(
    "Unique meanings:",
    len(meaning_counts)
)

print(
    "Abbreviations with multiple meanings:",
    len(ambiguous)
)

print(
    "Repeated abstract texts:",
    duplicate_texts
)

print(
    "Duplicate records:",
    duplicate_records
)

print(
    "Records flagged for review:",
    len(issues)
)

print("\nISSUE COUNTS")

for issue, count in issue_counts.items():

    print(f"{issue}: {count}")

print("\nTOP 15 ABBREVIATIONS")

for abbreviation, count in (
    abbreviation_counts.most_common(15)
):

    print(abbreviation, ":", count)

print("\nAMBIGUOUS ABBREVIATION EXAMPLES")

for abbreviation, meanings in list(
    ambiguous.items()
)[:15]:

    print(f"\n{abbreviation}")

    for meaning in meanings:

        print(" -", meaning)

print("\nFLAGGED RECORD EXAMPLES")

for issue in issues[:10]:

    print(issue)

report = {
    "total_records": len(records),
    "unique_abbreviations": len(
        abbreviation_counts
    ),
    "unique_meanings": len(meaning_counts),
    "ambiguous_abbreviations_count": len(
        ambiguous
    ),
    "repeated_abstract_texts": duplicate_texts,
    "duplicate_records": duplicate_records,
    "flagged_records": len(issues),
    "issue_counts": dict(issue_counts),
    "ambiguous_abbreviations": ambiguous,
    "issues": issues
}

with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\nDATASET AUDIT COMPLETED!")

print("Report saved to:", OUTPUT_PATH)
