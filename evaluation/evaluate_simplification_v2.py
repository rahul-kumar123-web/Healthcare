
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import csv
import re
import time
import torch
import unicodedata

from pathlib import Path
from collections import Counter
from difflib import SequenceMatcher
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from tqdm import tqdm


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

BASE_MODEL = ROOT / "models/qwen2.5-1.5b"

ADAPTER_PATH = ROOT / "models/simplification-lora-v2"

TEST_PATH = (
    ROOT / "datasets/simplification_sft_v2/test.jsonl"
)

RESULTS_PATH = (
    ROOT / "evaluation/simplification_v2_test_results.jsonl"
)

METRICS_PATH = (
    ROOT / "evaluation/simplification_v2_test_metrics.json"
)

REVIEW_PATH = (
    ROOT / "evaluation/simplification_v2_clinical_review.csv"
)

DEVICE = (
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

torch.manual_seed(42)

print("=" * 60)
print("SIMPLIFICATION V2 - FORMAL TEST EVALUATION")
print("=" * 60)

print("Device:", DEVICE)


# ==========================================
# 2. PROTECT EXISTING RESULTS
# ==========================================

for path in [
    RESULTS_PATH,
    METRICS_PATH,
    REVIEW_PATH
]:

    if path.exists():

        raise RuntimeError(
            f"Existing evaluation file found: {path}\n"
            "Move it to a backup before rerunning."
        )


# ==========================================
# 3. LOAD TEST DATASET
# ==========================================

with TEST_PATH.open("r", encoding="utf-8") as file:

    records = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

assert len(records) == 212

language_counts = Counter(
    row["language"].lower()
    for row in records
)

assert language_counts["english"] == 106
assert language_counts["hindi"] == 106

print("\nTotal test examples:", len(records))
print("English examples:", language_counts["english"])
print("Hindi examples:", language_counts["hindi"])


# ==========================================
# 4. VERIFY DATASET SEPARATION
# ==========================================

def load_jsonl(path):

    with path.open("r", encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


train_records = load_jsonl(
    TEST_PATH.parent / "train.jsonl"
)

validation_records = load_jsonl(
    TEST_PATH.parent / "validation.jsonl"
)

test_groups = {
    row["consolidated_group"]
    for row in records
}

train_groups = {
    row["consolidated_group"]
    for row in train_records
}

validation_groups = {
    row["consolidated_group"]
    for row in validation_records
}

assert not test_groups.intersection(train_groups)

assert not test_groups.intersection(validation_groups)

test_ids = {row["id"] for row in records}

development_ids = {
    row["id"]
    for row in train_records + validation_records
}

assert not test_ids.intersection(development_ids)

print("Test group overlap: 0")
print("Test ID overlap: 0")


# ==========================================
# 5. LOAD LOCAL MODEL
# ==========================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    str(BASE_MODEL),
    local_files_only=True
)

if tokenizer.pad_token is None:

    tokenizer.pad_token = tokenizer.eos_token


print("\nLoading base model...")

base_model = AutoModelForCausalLM.from_pretrained(
    str(BASE_MODEL),
    dtype=torch.float32,
    local_files_only=True
)

print("\nLoading trained LoRA adapter...")

model = PeftModel.from_pretrained(
    base_model,
    str(ADAPTER_PATH),
    local_files_only=True,
    is_trainable=False
)

model = model.to(DEVICE)

model.config.use_cache = True

model.eval()

print("Model loaded successfully!")


# ==========================================
# 6. TEXT NORMALIZATION
# ==========================================

def normalize(text):

    text = unicodedata.normalize("NFKC", text)

    text = text.casefold().strip()

    return " ".join(text.split())


def normalize_digits(text):

    characters = []

    for character in text:

        try:

            characters.append(
                str(unicodedata.decimal(character))
            )

        except (ValueError, TypeError):

            characters.append(character)

    return "".join(characters)


def extract_numbers(text):

    text = normalize_digits(text)

    return Counter(
        re.findall(
            r"\d+(?:\.\d+)?",
            text
        )
    )


# ==========================================
# 7. AUTOMATED EVALUATION FUNCTIONS
# ==========================================

def exact_match(prediction, reference):

    return normalize(prediction) == normalize(reference)


def character_similarity(prediction, reference):

    return SequenceMatcher(
        None,
        normalize(prediction),
        normalize(reference),
        autojunk=False
    ).ratio()


def token_f1(prediction, reference):

    predicted_tokens = normalize(prediction).split()

    reference_tokens = normalize(reference).split()

    if not predicted_tokens or not reference_tokens:

        return 0.0

    common = (
        Counter(predicted_tokens)
        & Counter(reference_tokens)
    )

    overlap = sum(common.values())

    if overlap == 0:

        return 0.0

    precision = overlap / len(predicted_tokens)

    recall = overlap / len(reference_tokens)

    return (
        2 * precision * recall
        / (precision + recall)
    )


def numeric_match(prediction, reference):

    return (
        extract_numbers(prediction)
        == extract_numbers(reference)
    )


def language_screen(prediction, language):

    if not prediction.strip():

        return False

    letters = [
        character
        for character in prediction
        if character.isalpha()
    ]

    if not letters:

        return False

    devanagari = sum(
        "\u0900" <= character <= "\u097F"
        for character in letters
    )

    ratio = devanagari / len(letters)

    if language.lower() == "hindi":

        return ratio >= 0.50

    if language.lower() == "english":

        return ratio <= 0.05

    return False


def has_review_flag(text):

    normalized = normalize(text)

    prefixes = [
        "clinician review required",
        "डॉक्टर से पुष्टि आवश्यक है",
        "चिकित्सक से पुष्टि आवश्यक है"
    ]

    return any(
        normalized.startswith(normalize(prefix))
        for prefix in prefixes
    )


# ==========================================
# 8. GENERATE MODEL PREDICTION
# ==========================================

def generate_prediction(messages):

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False
    ).to(DEVICE)

    if DEVICE == "mps":

        torch.mps.synchronize()

    start = time.perf_counter()

    with torch.inference_mode():

        output = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id
        )

    if DEVICE == "mps":

        torch.mps.synchronize()

    elapsed = time.perf_counter() - start

    generated = output[
        0,
        inputs["input_ids"].shape[1]:
    ]

    prediction = tokenizer.decode(
        generated,
        skip_special_tokens=True
    ).strip()

    return prediction, elapsed


# ==========================================
# 9. RUN FORMAL TEST EVALUATION
# ==========================================

results = []

evaluation_start = time.perf_counter()

print("\nStarting formal test evaluation...\n")

with RESULTS_PATH.open(
    "x",
    encoding="utf-8"
) as output_file:

    for row in tqdm(
        records,
        desc="Evaluating"
    ):

        messages = row["messages"]

        assert messages[-1]["role"] == "assistant"

        reference = messages[-1]["content"]

        user_message = messages[-2]["content"]

        instruction = user_message.split(
            "Clinical instruction: ",
            1
        )[-1]

        language = row["language"]

        prediction, elapsed = generate_prediction(
            messages[:-1]
        )

        expected_review = has_review_flag(reference)

        predicted_review = has_review_flag(prediction)

        result = {

            "id": row["id"],

            "language": language,

            "category": row["category"],

            "consolidated_group": row[
                "consolidated_group"
            ],

            "instruction": instruction,

            "reference": reference,

            "prediction": prediction,

            "exact_match": exact_match(
                prediction,
                reference
            ),

            "character_similarity": round(
                character_similarity(
                    prediction,
                    reference
                ),
                6
            ),

            "token_f1": round(
                token_f1(
                    prediction,
                    reference
                ),
                6
            ),

            "reference_numeric_match": numeric_match(
                prediction,
                reference
            ),

            "input_numeric_match": numeric_match(
                prediction,
                instruction
            ),

            "reference_has_digits": bool(
                extract_numbers(reference)
            ),

            "language_screen_pass": language_screen(
                prediction,
                language
            ),

            "expected_review_flag": expected_review,

            "predicted_review_flag": predicted_review,

            "review_flag_match": (
                expected_review == predicted_review
            ),

            "inference_seconds": round(elapsed, 4),

            "clinical_review": "pending"
        }

        results.append(result)

        output_file.write(
            json.dumps(
                result,
                ensure_ascii=False
            ) + "\n"
        )

        output_file.flush()


# ==========================================
# 10. CALCULATE METRICS
# ==========================================

def percentage(count, total):

    if total == 0:

        return None

    return round(
        100 * count / total,
        2
    )


def calculate_metrics(rows):

    total = len(rows)

    if total == 0:

        return {}

    ambiguity_rows = [
        row for row in rows
        if row["expected_review_flag"]
    ]

    non_ambiguity_rows = [
        row for row in rows
        if not row["expected_review_flag"]
    ]

    numeric_rows = [
        row for row in rows
        if row["reference_has_digits"]
    ]

    return {

        "total_examples": total,

        "exact_matches": sum(
            row["exact_match"]
            for row in rows
        ),

        "exact_match_percent": percentage(
            sum(row["exact_match"] for row in rows),
            total
        ),

        "mean_character_similarity_percent": round(
            100 * sum(
                row["character_similarity"]
                for row in rows
            ) / total,
            2
        ),

        "mean_token_f1_percent": round(
            100 * sum(
                row["token_f1"]
                for row in rows
            ) / total,
            2
        ),

        "numeric_reference_match_percent": percentage(
            sum(
                row["reference_numeric_match"]
                for row in rows
            ),
            total
        ),

        "numeric_input_match_percent": percentage(
            sum(
                row["input_numeric_match"]
                for row in rows
            ),
            total
        ),

        "numeric_examples": len(numeric_rows),

        "numeric_match_on_numeric_examples_percent":
            percentage(
                sum(
                    row["reference_numeric_match"]
                    for row in numeric_rows
                ),
                len(numeric_rows)
            ),

        "language_screen_pass_percent": percentage(
            sum(
                row["language_screen_pass"]
                for row in rows
            ),
            total
        ),

        "review_flag_match_percent": percentage(
            sum(
                row["review_flag_match"]
                for row in rows
            ),
            total
        ),

        "expected_review_examples": len(
            ambiguity_rows
        ),

        "ambiguity_flag_recall_percent": percentage(
            sum(
                row["predicted_review_flag"]
                for row in ambiguity_rows
            ),
            len(ambiguity_rows)
        ),

        "unnecessary_review_flag_percent": percentage(
            sum(
                row["predicted_review_flag"]
                for row in non_ambiguity_rows
            ),
            len(non_ambiguity_rows)
        ),

        "average_inference_seconds": round(
            sum(
                row["inference_seconds"]
                for row in rows
            ) / total,
            3
        )
    }


english_results = [
    row for row in results
    if row["language"].lower() == "english"
]

hindi_results = [
    row for row in results
    if row["language"].lower() == "hindi"
]

overall_metrics = calculate_metrics(results)

english_metrics = calculate_metrics(english_results)

hindi_metrics = calculate_metrics(hindi_results)

category_metrics = {}

for category in sorted({
    row["category"]
    for row in results
}):

    category_metrics[category] = calculate_metrics([
        row for row in results
        if row["category"] == category
    ])


# ==========================================
# 11. CREATE CLINICAL REVIEW CSV
# ==========================================

review_fields = [

    "id",
    "language",
    "category",
    "instruction",
    "reference",
    "prediction",
    "medical_accuracy",
    "information_preserved",
    "dosage_frequency_preserved",
    "duration_preserved",
    "language_quality",
    "additional_advice_added",
    "ambiguity_handled_correctly",
    "overall_pass",
    "corrected_output",
    "reviewer_notes",
    "reviewer_name",
    "review_date",
    "review_status"
]

with REVIEW_PATH.open(
    "x",
    encoding="utf-8-sig",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=review_fields
    )

    writer.writeheader()

    for row in results:

        review_row = {
            field: ""
            for field in review_fields
        }

        for field in [
            "id",
            "language",
            "category",
            "instruction",
            "reference",
            "prediction"
        ]:

            review_row[field] = row[field]

        review_row["review_status"] = "pending"

        writer.writerow(review_row)


# ==========================================
# 12. MEMORY INFORMATION
# ==========================================

memory = {}

if DEVICE == "mps":

    memory = {

        "allocated_gib": round(
            torch.mps.current_allocated_memory()
            / 1024**3,
            3
        ),

        "driver_gib": round(
            torch.mps.driver_allocated_memory()
            / 1024**3,
            3
        )
    }


# ==========================================
# 13. SAVE FINAL METRICS
# ==========================================

total_runtime = (
    time.perf_counter() - evaluation_start
)

report = {

    "model": "Qwen2.5-1.5B-Instruct",

    "adapter": "simplification-lora-v2",

    "evaluation_type": "synthetic_grouped_holdout",

    "device": DEVICE,

    "precision": "float32",

    "total_test_examples": len(results),

    "overall": overall_metrics,

    "english": english_metrics,

    "hindi": hindi_metrics,

    "by_category": category_metrics,

    "runtime_seconds": round(total_runtime, 2),

    "memory": memory,

    "clinical_review": "pending",

    "clinical_accuracy": None,

    "information_preservation_verified": False,

    "additional_advice_verified": False,

    "clinical_deployment_ready": False,

    "evaluation_status": "completed"
}

with METRICS_PATH.open(
    "x",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )


# ==========================================
# 14. PRINT FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("FORMAL EVALUATION SUMMARY")
print("=" * 60)

for name, metrics in [

    ("OVERALL", overall_metrics),

    ("ENGLISH", english_metrics),

    ("HINDI", hindi_metrics)

]:

    print("\n" + name)

    print("-" * 40)

    for key, value in metrics.items():

        print(f"{key}: {value}")


print("\nTotal runtime:")

print(
    round(total_runtime / 60, 2),
    "minutes"
)

print("\nMemory:", memory)

print("\nResults saved:", RESULTS_PATH)

print("Metrics saved:", METRICS_PATH)

print("Clinical review CSV:", REVIEW_PATH)

print("Clinical review: Pending")

print("\nFORMAL EVALUATION COMPLETED")
