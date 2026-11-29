
import json
import re

from pathlib import Path
from collections import defaultdict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "datasets/instructions_v2/expanded/english_instructions.jsonl"
)

V1_TEST_PATH = (
    ROOT / "datasets/instructions/splits/test.jsonl"
)

QUALITY_PATH = (
    ROOT / "evaluation/instruction_v2_quality_report.json"
)

REPORT_PATH = (
    ROOT / "evaluation/instruction_v2_semantic_report.json"
)

SIMILARITY_THRESHOLD = 0.65


def load_jsonl(path):

    with path.open("r", encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def normalize(text):

    text = text.lower()

    text = re.sub(
        r"\d+(?:\.\d+)?",
        " NUMBER ",
        text
    )

    text = re.sub(r"[^\w\s]", " ", text)

    return " ".join(text.split())


print("=" * 60)
print("V2 SEMANTIC OVERLAP ANALYSIS")
print("=" * 60)


# 1. Verify previous quality validation

with QUALITY_PATH.open(
    "r",
    encoding="utf-8"
) as file:

    quality = json.load(file)

if quality["total_errors"] != 0:

    raise RuntimeError(
        "Resolve structural validation errors first."
    )


# 2. Load datasets

records = load_jsonl(DATA_PATH)

v1_test = load_jsonl(V1_TEST_PATH)

print("\nV2 instruction pairs:", len(records))
print("V1 test records:", len(v1_test))


# 3. Collect template groups

groups = defaultdict(list)

for row in records:

    groups[row["template_group"]].append(row)

print("Original template groups:", len(groups))


# 4. Normalize clinical instructions

v2_texts = [
    normalize(row["original"])
    for row in records
]

v1_texts = [
    normalize(row["original"])
    for row in v1_test
]

all_texts = v2_texts + v1_texts


# 5. TF-IDF feature extraction

vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    sublinear_tf=True
)

vectors = vectorizer.fit_transform(all_texts)

v2_vectors = vectors[:len(records)]

v1_vectors = vectors[len(records):]

print("\nTF-IDF feature extraction completed.")


# 6. Calculate cosine similarity

internal_similarity = cosine_similarity(
    v2_vectors,
    v2_vectors
)

external_similarity = cosine_similarity(
    v2_vectors,
    v1_vectors
)

print("Similarity matrices calculated.")


# 7. Identify related template groups

related_groups = {}

for i in range(len(records)):

    for j in range(i + 1, len(records)):

        first = records[i]
        second = records[j]

        group_a = first["template_group"]
        group_b = second["template_group"]

        if group_a == group_b:

            continue

        score = float(
            internal_similarity[i, j]
        )

        if score < SIMILARITY_THRESHOLD:

            continue

        key = tuple(sorted([
            group_a,
            group_b
        ]))

        previous = related_groups.get(key)

        if previous is None or score > previous["similarity"]:

            related_groups[key] = {
                "group_a": key[0],
                "group_b": key[1],
                "similarity": round(score, 6),
                "example_a": first["original"],
                "example_b": second["original"]
            }


# 8. Identify V1 held-out overlap candidates

heldout_matches = []

flagged_groups = set()

for i, row in enumerate(records):

    best_index = int(
        external_similarity[i].argmax()
    )

    best_score = float(
        external_similarity[i, best_index]
    )

    if best_score >= SIMILARITY_THRESHOLD:

        flagged_groups.add(
            row["template_group"]
        )

        heldout_matches.append({
            "id": row["id"],
            "template_group": row["template_group"],
            "v2_original": row["original"],
            "v1_test_original": (
                v1_test[best_index]["original"]
            ),
            "similarity": round(best_score, 6)
        })


# 9. Sort overlap candidates

related_group_list = sorted(
    related_groups.values(),
    key=lambda item: item["similarity"],
    reverse=True
)

heldout_matches.sort(
    key=lambda item: item["similarity"],
    reverse=True
)


# 10. Include exact template signature findings

signature_matches = quality.get(
    "cross_group_details",
    []
)

heldout_signature_matches = quality.get(
    "v1_test_signature_details",
    []
)

for item in heldout_signature_matches:

    flagged_groups.add(
        item["template_group"]
    )


# 11. Count potentially affected records

affected_records = [
    row for row in records
    if row["template_group"] in flagged_groups
]


# 12. Generate report

report = {
    "method": "Character TF-IDF cosine similarity",
    "similarity_threshold": SIMILARITY_THRESHOLD,
    "total_instruction_pairs": len(records),
    "total_bilingual_examples": len(records) * 2,
    "original_template_groups": len(groups),
    "related_group_pairs": len(related_group_list),
    "related_group_details": related_group_list,
    "cross_group_signature_details": signature_matches,
    "v1_heldout_similarity_matches": len(
        heldout_matches
    ),
    "v1_heldout_details": heldout_matches,
    "v1_heldout_signature_details": (
        heldout_signature_matches
    ),
    "flagged_template_groups": sorted(
        flagged_groups
    ),
    "flagged_template_group_count": len(
        flagged_groups
    ),
    "potentially_affected_pairs": len(
        affected_records
    ),
    "manual_semantic_review": "pending",
    "clinical_review": "pending",
    "dataset_modified": False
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


# 13. Display results

print("\n" + "=" * 60)
print("SEMANTIC OVERLAP SCREENING RESULTS")
print("=" * 60)

print("Similarity threshold:", SIMILARITY_THRESHOLD)

print(
    "Related template group pairs:",
    len(related_group_list)
)

print(
    "V1 held-out similarity matches:",
    len(heldout_matches)
)

print(
    "Flagged template groups:",
    len(flagged_groups)
)

print(
    "Potentially affected instruction pairs:",
    len(affected_records)
)

print("\nTop 5 related template groups:")

for item in related_group_list[:5]:

    print("-" * 60)

    print("Group A:", item["group_a"])
    print("Group B:", item["group_b"])
    print("Similarity:", item["similarity"])
    print("Example A:", item["example_a"])
    print("Example B:", item["example_b"])


print("\nTop 5 V1 held-out overlap candidates:")

for item in heldout_matches[:5]:

    print("-" * 60)

    print("V2:", item["v2_original"])
    print("V1:", item["v1_test_original"])
    print("Similarity:", item["similarity"])


print("\nReport saved to:", REPORT_PATH)

print("Original dataset unchanged.")
print("Manual semantic review: Pending")
print("Clinical review: Pending")

print("\nOVERLAP SCREENING COMPLETED")
