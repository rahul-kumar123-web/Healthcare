
import os
import json
import time
import re
import csv
import unicodedata

from pathlib import Path
from collections import Counter
from difflib import SequenceMatcher

# ==========================================
# 1. OFFLINE CONFIGURATION
# ==========================================

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import mlx.core as mx

from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

# ==========================================
# 2. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "models/quantized/simplification-v2-4bit"
)

TEST_PATH = (
    ROOT / "datasets/simplification_sft_v2/test.jsonl"
)

RESULTS_PATH = (
    ROOT /
    "evaluation/quantized_simplification_v2_final_results.jsonl"
)

METRICS_PATH = (
    ROOT /
    "evaluation/quantized_simplification_v2_final_metrics.json"
)

REVIEW_PATH = (
    ROOT /
    "evaluation/quantized_simplification_v2_clinical_review.csv"
)

# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def normalize(text):

    text = unicodedata.normalize("NFKC", text)

    return " ".join(text.casefold().split())


def read_jsonl(path):

    with open(path, encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def extract_numbers(text):

    text = "".join(

        str(unicodedata.decimal(char))

        if char.isdecimal()

        else char

        for char in text
    )

    return Counter(re.findall(r"\d+", text))


def token_f1(reference, prediction):

    reference_tokens = Counter(
        normalize(reference).split()
    )

    prediction_tokens = Counter(
        normalize(prediction).split()
    )

    overlap = sum(

        (reference_tokens & prediction_tokens).values()
    )

    if not overlap:
        return 0.0

    precision = overlap / sum(
        prediction_tokens.values()
    )

    recall = overlap / sum(
        reference_tokens.values()
    )

    return (

        2 * precision * recall
        / (precision + recall)
    )


def has_review_flag(text):

    text = normalize(text)

    prefixes = [

        "clinician review required",

        "insufficient context",

        "डॉक्टर से पुष्टि आवश्यक है",

        "चिकित्सक से पुष्टि आवश्यक है"
    ]

    return any(

        text.startswith(prefix)

        for prefix in prefixes
    )


def language_script_match(text, language):

    letters = [

        char for char in text

        if char.isalpha()
    ]

    if not letters:
        return False

    devanagari = sum(

        "\u0900" <= char <= "\u097f"

        for char in letters
    )

    ratio = devanagari / len(letters)

    if language.lower() == "hindi":

        return ratio >= 0.5

    return ratio <= 0.05


# ==========================================
# 4. CALCULATE METRICS
# ==========================================

def calculate_metrics(results):

    total = len(results)

    if not total:
        raise ValueError("Empty evaluation subset.")

    def average_percent(key):

        return round(

            sum(row[key] for row in results)
            / total * 100,

            2
        )

    expected_flags = [

        row for row in results

        if row["expected_review_flag"]
    ]

    non_flags = [

        row for row in results

        if not row["expected_review_flag"]
    ]

    correct_flags = sum(

        row["predicted_review_flag"]

        for row in expected_flags
    )

    unnecessary_flags = sum(

        row["predicted_review_flag"]

        for row in non_flags
    )

    return {

        "total_examples": total,

        "exact_match_count": sum(
            row["exact_match"]
            for row in results
        ),

        "exact_match_percent":
            average_percent("exact_match"),

        "character_similarity_percent":
            average_percent("character_similarity"),

        "token_f1_percent":
            average_percent("token_f1"),

        "numeric_match_percent":
            average_percent("numeric_match"),

        "input_numeric_match_percent":
            average_percent("input_numeric_match"),

        "language_script_match_percent":
            average_percent("language_script_match"),

        "review_flag_match_percent":
            average_percent("review_flag_match"),

        "expected_review_examples":
            len(expected_flags),

        "correct_review_flags":
            correct_flags,

        "ambiguity_flag_recall_percent": (

            round(
                correct_flags
                / len(expected_flags) * 100,
                2
            )

            if expected_flags else None
        ),

        "unnecessary_review_flag_percent": (

            round(
                unnecessary_flags
                / len(non_flags) * 100,
                2
            )

            if non_flags else None
        ),

        "average_inference_seconds": round(

            sum(
                row["inference_seconds"]
                for row in results
            ) / total,

            4
        )
    }


# ==========================================
# 5. MAIN EVALUATION
# ==========================================

def main():

    print("=" * 60)

    print("QUANTIZED SIMPLIFICATION FINAL EVALUATION")

    print("=" * 60)

    print("Device:", mx.default_device())

    cases = read_jsonl(TEST_PATH)

    print("Total Test Examples:", len(cases))

    if len(cases) != 212:

        raise ValueError(
            "Expected 212 test examples."
        )

    languages = Counter(

        row["language"].strip().title()

        for row in cases
    )

    print("Language Distribution:", languages)

    if languages != {"English": 106, "Hindi": 106}:

        raise ValueError(
            "Unexpected language distribution."
        )

    if REVIEW_PATH.exists():

        raise FileExistsError(

            "Clinical review CSV already exists. "
            "Back it up before rerunning."
        )

    print("\nLoading quantized model...")

    model, tokenizer = load(
        str(MODEL_PATH)
    )

    mx.eval(model.parameters())

    mx.synchronize()

    sampler = make_sampler(temp=0.0)

    print("Model loaded successfully.")

    results = []

    start_evaluation = time.perf_counter()

    RESULTS_PATH.parent.mkdir(

        parents=True,

        exist_ok=True
    )

    # ======================================
    # 6. INFERENCE
    # ======================================

    with open(

        RESULTS_PATH,

        "w",

        encoding="utf-8"

    ) as output_file:

        for index, row in enumerate(
            cases, start=1
        ):

            language = row["language"].strip().title()

            messages = row["messages"]

            reference = next(

                message["content"]

                for message in messages

                if message["role"] == "assistant"
            )

            user_content = next(

                message["content"]

                for message in messages

                if message["role"] == "user"
            )

            if "Clinical instruction:" not in user_content:

                raise ValueError(
                    "Unexpected instruction format."
                )

            instruction = user_content.split(

                "Clinical instruction:", 1

            )[1].strip()

            prompt_messages = [

                message

                for message in messages

                if message["role"] != "assistant"
            ]

            prompt = tokenizer.apply_chat_template(

                prompt_messages,

                tokenize=False,

                add_generation_prompt=True
            )

            mx.synchronize()

            start = time.perf_counter()

            prediction = generate(

                model,

                tokenizer,

                prompt=prompt,

                max_tokens=128,

                sampler=sampler,

                verbose=False

            ).strip()

            mx.synchronize()

            elapsed = (
                time.perf_counter() - start
            )

            expected_flag = has_review_flag(
                reference
            )

            predicted_flag = has_review_flag(
                prediction
            )

            result = {

                "id": row.get("id", index),

                "language": language,

                "category": row.get(
                    "category", "unknown"
                ),

                "instruction": instruction,

                "reference": reference,

                "prediction": prediction,

                "exact_match": (

                    normalize(reference)

                    == normalize(prediction)
                ),

                "character_similarity":

                    SequenceMatcher(

                        None,

                        normalize(reference),

                        normalize(prediction)

                    ).ratio(),

                "token_f1":

                    token_f1(reference, prediction),

                "numeric_match": (

                    extract_numbers(reference)

                    == extract_numbers(prediction)
                ),

                "input_numeric_match": (

                    extract_numbers(instruction)

                    == extract_numbers(prediction)
                ),

                "language_script_match":

                    language_script_match(
                        prediction, language
                    ),

                "expected_review_flag":
                    expected_flag,

                "predicted_review_flag":
                    predicted_flag,

                "review_flag_match": (
                    expected_flag == predicted_flag
                ),

                "inference_seconds": round(
                    elapsed, 4
                ),

                "clinical_review_required": True,

                "clinical_accuracy_verified": False
            }

            results.append(result)

            output_file.write(

                json.dumps(

                    result,

                    ensure_ascii=False

                ) + "\n"
            )

            output_file.flush()

            if index % 10 == 0 or index == len(cases):

                print(

                    f"Progress: {index}/{len(cases)}"
                )

    # ======================================
    # 7. LANGUAGE-WISE METRICS
    # ======================================

    language_metrics = {}

    for language in ["English", "Hindi"]:

        subset = [

            row for row in results

            if row["language"] == language
        ]

        language_metrics[language] = (
            calculate_metrics(subset)
        )

    runtime = (

        time.perf_counter() - start_evaluation
    )

    # ======================================
    # 8. FINAL REPORT
    # ======================================

    report = {

        "model": "Simplification V2 MLX 4-bit",

        "base_model": "Qwen2.5-1.5B-Instruct",

        "quantization_bits": 4,

        "group_size": 64,

        "quantization_mode": "affine",

        "device": str(mx.default_device()),

        "overall_metrics":
            calculate_metrics(results),

        "language_metrics":
            language_metrics,

        "evaluation_runtime_seconds":
            round(runtime, 2),

        "mlx_active_memory_gib": round(

            mx.get_active_memory()
            / (1024 ** 3),

            4
        ),

        "mlx_peak_memory_gib": round(

            mx.get_peak_memory()
            / (1024 ** 3),

            4
        ),

        "evaluation_completed": True,

        "clinical_validation": "Pending",

        "clinical_accuracy_verified": False,

        "approved_for_patient_use": False
    }

    with open(

        METRICS_PATH,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            report,

            file,

            indent=4,

            ensure_ascii=False
        )

    # ======================================
    # 9. CLINICIAN REVIEW CSV
    # ======================================

    fields = [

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
        "reviewer_date",
        "review_status"
    ]

    with open(

        REVIEW_PATH,

        "x",

        encoding="utf-8-sig",

        newline=""

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=fields
        )

        writer.writeheader()

        for result in results:

            review_row = {

                field: result.get(field, "")

                for field in fields
            }

            review_row["review_status"] = "Pending"

            writer.writerow(review_row)

    # ======================================
    # 10. FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 60)

    print("FINAL SIMPLIFICATION EVALUATION COMPLETED")

    print("=" * 60)

    print("\nOverall Metrics:")

    for key, value in report["overall_metrics"].items():

        print(f"{key}: {value}")

    for language, metrics in language_metrics.items():

        print(f"\nLanguage: {language}")

        for key, value in metrics.items():

            print(f"{key}: {value}")

    print(f"\nRuntime: {runtime / 60:.2f} minutes")

    print(

        "MLX Peak Memory:",

        report["mlx_peak_memory_gib"],

        "GiB"
    )

    print("Results:", RESULTS_PATH)

    print("Metrics:", METRICS_PATH)

    print("Clinical Review CSV:", REVIEW_PATH)

    print("Clinical Validation: Pending")


if __name__ == "__main__":

    main()
