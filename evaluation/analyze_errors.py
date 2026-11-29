
import json
import re

from collections import Counter
from difflib import SequenceMatcher

BASELINE_PATH = "evaluation/baseline_results.jsonl"

FINETUNED_PATH = "evaluation/finetuned_results.jsonl"

OUTPUT_PATH = "evaluation/error_analysis.json"


def load_jsonl(path):

    with open(path, "r", encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def normalize(text):

    return " ".join(
        text.lower().strip().split()
    )


def normalize_punctuation(text):

    text = normalize(text)

    text = re.sub(r"[^\w\s]", " ", text)

    return " ".join(text.split())


def classify_error(expected, prediction):

    expected = normalize(expected)

    prediction = normalize(prediction)

    if expected == prediction:
        return "exact_match"

    if not prediction:
        return "empty_prediction"

    if prediction == "insufficient context":
        return "abstention"

    if (
        normalize_punctuation(expected)
        == normalize_punctuation(prediction)
    ):
        return "punctuation_difference"

    if expected in prediction:
        return "expected_answer_with_extra_text"

    if prediction in expected:
        return "partial_answer"

    similarity = SequenceMatcher(
        None,
        expected,
        prediction
    ).ratio()

    if similarity >= 0.75:
        return "high_text_similarity"

    return "other_mismatch"


baseline = load_jsonl(BASELINE_PATH)

finetuned = load_jsonl(FINETUNED_PATH)

if len(baseline) != len(finetuned):

    raise RuntimeError(
        "Evaluation dataset size mismatch"
    )

counts = Counter()

transitions = Counter()

details = []

for index, (old, new) in enumerate(
    zip(baseline, finetuned),
    start=1
):

    if (
        old["abstract_id"] != new["abstract_id"]
        or old["expected"] != new["expected"]
    ):

        raise RuntimeError(
            f"Record mismatch at example {index}"
        )

    expected = new["expected"]

    prediction = new["prediction"]

    category = classify_error(
        expected,
        prediction
    )

    counts[category] += 1

    if old["correct"] and new["correct"]:

        transition = "both_correct"

    elif not old["correct"] and new["correct"]:

        transition = "improved"

    elif old["correct"] and not new["correct"]:

        transition = "regressed"

    else:

        transition = "both_incorrect"

    transitions[transition] += 1

    details.append({
        "example": index,
        "abstract_id": new["abstract_id"],
        "expected": expected,
        "baseline_prediction": old["prediction"],
        "finetuned_prediction": prediction,
        "category": category,
        "transition": transition
    })


print("=" * 50)
print("MODEL ERROR ANALYSIS")
print("=" * 50)

print("Total examples:", len(finetuned))

print("\nERROR CATEGORIES")

for category, count in counts.most_common():

    print(f"{category}: {count}")


print("\nBASELINE VS FINE-TUNED TRANSITIONS")

for category, count in transitions.items():

    print(f"{category}: {count}")


print("\nSAMPLE INCORRECT PREDICTIONS")

shown = 0

for record in details:

    if record["category"] == "exact_match":
        continue

    print("\n" + "-" * 45)

    print("Example:", record["example"])

    print("Expected:", record["expected"])

    print(
        "Baseline:",
        record["baseline_prediction"]
    )

    print(
        "Fine-tuned:",
        record["finetuned_prediction"]
    )

    print("Category:", record["category"])

    shown += 1

    if shown >= 15:
        break


report = {
    "total_examples": len(finetuned),
    "error_categories": dict(counts),
    "prediction_transitions": dict(transitions),
    "details": details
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

print("\nError analysis completed!")

print("Report saved to:", OUTPUT_PATH)
