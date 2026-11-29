
import os
import json
import time
import re
import unicodedata

from pathlib import Path
from collections import Counter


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

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT_DIR /
    "models/quantized/simplification-v2-4bit"
)

MERGED_PATH = (
    ROOT_DIR /
    "models/merged/simplification-v2"
)

PREVIOUS_REPORT = (
    ROOT_DIR /
    "evaluation/merged_simplification_v2_test.json"
)

REPORT_PATH = (
    ROOT_DIR /
    "evaluation/quantized_simplification_v2_test.json"
)


# ==========================================
# 3. SYSTEM PROMPT
# ==========================================

SYSTEM_PROMPT = (
    "You are a clinical documentation assistant. "
    "Rewrite clinical instructions in simple language. "
    "Preserve all original medical information, "
    "including dosage, frequency, duration, "
    "conditions and warnings. "
    "Do not add medical advice. "
    "Do not guess unclear information. "
    "If an instruction is ambiguous, "
    "flag it for clinician review. "
    "Return only the simplified instruction "
    "or a clarification request."
)


# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================

def normalize(text):

    text = unicodedata.normalize("NFKC", text)

    return " ".join(text.casefold().split())


def directory_size_mib(directory):

    return sum(

        file.stat().st_size

        for file in directory.rglob("*")

        if file.is_file()

    ) / (1024 ** 2)


def extract_numbers(text):

    normalized = "".join(

        str(unicodedata.decimal(char))

        if char.isdecimal()

        else char

        for char in text
    )

    return Counter(

        re.findall(r"\d+(?:\.\d+)?", normalized)
    )


def numeric_match(original, prediction):

    return (

        extract_numbers(original)

        == extract_numbers(prediction)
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


# ==========================================
# 5. MAIN FUNCTION
# ==========================================

def main():

    print("=" * 60)
    print("QUANTIZED SIMPLIFICATION V2 TEST")
    print("=" * 60)

    print("Device:", mx.default_device())

    print("Metal Available:", mx.metal.is_available())


    # ======================================
    # 6. LOAD PREVIOUS TEST CASES
    # ======================================

    with open(
        PREVIOUS_REPORT,
        encoding="utf-8"
    ) as file:

        previous = json.load(file)

    test_cases = previous["results"]

    if not test_cases:

        raise ValueError("No test cases found.")

    print("Total Tests:", len(test_cases))


    # ======================================
    # 7. LOAD QUANTIZED MODEL
    # ======================================

    print("\nLoading quantized model...")

    load_start = time.perf_counter()

    model, tokenizer = load(
        str(MODEL_PATH)
    )

    mx.eval(model.parameters())

    mx.synchronize()

    load_time = (
        time.perf_counter() - load_start
    )

    print("Quantized model loaded successfully.")

    print(f"Loading Time: {load_time:.3f} sec")

    sampler = make_sampler(temp=0.0)

    results = []


    # ======================================
    # 8. BILINGUAL INFERENCE TEST
    # ======================================

    for index, case in enumerate(
        test_cases, start=1
    ):

        instruction = case["instruction"]

        language = case["language"]

        messages = [

            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },

            {
                "role": "user",

                "content": (
                    f"Language: {language}\n"
                    f"Clinical instruction: {instruction}"
                )
            }
        ]

        prompt = tokenizer.apply_chat_template(

            messages,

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

        agreement = (

            normalize(prediction)

            == normalize(case["prediction"])
        )

        numbers_preserved = numeric_match(

            instruction,

            prediction
        )

        merged_numbers_preserved = numeric_match(

            instruction,

            case["prediction"]
        )

        results.append({

            "test_id": index,

            "language": language,

            "instruction": instruction,

            "merged_prediction": case["prediction"],

            "quantized_prediction": prediction,

            "prediction_preserved": agreement,

            "numeric_match": numbers_preserved,

            "merged_numeric_match":
                merged_numbers_preserved,

            "merged_review_flag":
                has_review_flag(case["prediction"]),

            "quantized_review_flag":
                has_review_flag(prediction),

            "inference_seconds": round(elapsed, 4),

            "clinical_review_required": True,

            "clinical_accuracy_verified": False
        })

        print("\n" + "-" * 60)

        print(f"Test {index}/{len(test_cases)}")

        print("Language:", language)

        print("Instruction:", instruction)

        print("Merged Prediction:", case["prediction"])

        print("Quantized Prediction:", prediction)

        print("Prediction Preserved:", agreement)

        print("Numeric Match:", numbers_preserved)

        print(f"Inference Time: {elapsed:.3f} sec")


    # ======================================
    # 9. CALCULATE METRICS
    # ======================================

    total = len(results)

    preserved = sum(

        item["prediction_preserved"]

        for item in results
    )

    numeric_correct = sum(

        item["numeric_match"]

        for item in results
    )

    average_time = sum(

        item["inference_seconds"]

        for item in results

    ) / total

    prediction_agreement = (
        preserved / total * 100
    )

    numeric_match_percent = (
        numeric_correct / total * 100
    )


    # ======================================
    # 10. LANGUAGE-WISE METRICS
    # ======================================

    language_metrics = {}

    for language in ["English", "Hindi"]:

        subset = [

            item for item in results

            if item["language"] == language
        ]

        if not subset:

            continue

        count = len(subset)

        language_metrics[language] = {

            "total_tests": count,

            "prediction_agreement_percent": round(

                sum(
                    item["prediction_preserved"]
                    for item in subset
                ) / count * 100,

                2
            ),

            "numeric_match_percent": round(

                sum(
                    item["numeric_match"]
                    for item in subset
                ) / count * 100,

                2
            ),

            "average_inference_seconds": round(

                sum(
                    item["inference_seconds"]
                    for item in subset
                ) / count,

                4
            )
        }


    # ======================================
    # 11. STORAGE COMPARISON
    # ======================================

    merged_size = directory_size_mib(
        MERGED_PATH
    )

    quantized_size = directory_size_mib(
        MODEL_PATH
    )

    storage_reduction = (

        1 - quantized_size / merged_size

    ) * 100


    # ======================================
    # 12. MEMORY STATISTICS
    # ======================================

    active_memory = (

        mx.get_active_memory()

        / (1024 ** 3)
    )

    peak_memory = (

        mx.get_peak_memory()

        / (1024 ** 3)
    )


    # ======================================
    # 13. GENERATE FINAL REPORT
    # ======================================

    report = {

        "model": "Simplification V2 MLX 4-bit",

        "base_model": "Qwen2.5-1.5B-Instruct",

        "device": str(mx.default_device()),

        "quantization_bits": 4,

        "group_size": 64,

        "quantization_mode": "affine",

        "total_tests": total,

        "prediction_agreement_percent": round(
            prediction_agreement, 2
        ),

        "numeric_match_percent": round(
            numeric_match_percent, 2
        ),

        "average_inference_seconds": round(
            average_time, 4
        ),

        "merged_average_inference_seconds":
            previous["average_inference_seconds"],

        "model_loading_seconds": round(
            load_time, 4
        ),

        "merged_size_mib": round(
            merged_size, 2
        ),

        "quantized_size_mib": round(
            quantized_size, 2
        ),

        "storage_reduction_percent": round(
            storage_reduction, 2
        ),

        "mlx_active_memory_gib": round(
            active_memory, 4
        ),

        "mlx_peak_memory_gib": round(
            peak_memory, 4
        ),

        "language_metrics": language_metrics,

        "inference_completed": True,

        "test_type": "Synthetic paired bilingual smoke test",

        "clinical_validation": "Pending",

        "clinical_accuracy_verified": False,

        "approved_for_patient_use": False,

        "results": results
    }

    REPORT_PATH.parent.mkdir(

        parents=True,

        exist_ok=True
    )

    with open(

        REPORT_PATH,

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
    # 14. FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 60)

    print("QUANTIZED SIMPLIFICATION TEST COMPLETED")

    print("=" * 60)

    print("Total Tests:", total)

    print(
        f"Prediction Agreement: "
        f"{prediction_agreement:.2f}%"
    )

    print(
        f"Numeric Match: "
        f"{numeric_match_percent:.2f}%"
    )

    print(
        f"Average Inference: "
        f"{average_time:.3f} sec"
    )

    print("\nLanguage Metrics:")

    for language, metrics in language_metrics.items():

        print(language, metrics)

    print(f"\nMerged Size: {merged_size:.2f} MiB")

    print(f"Quantized Size: {quantized_size:.2f} MiB")

    print(f"Storage Reduction: {storage_reduction:.2f}%")

    print(f"MLX Active Memory: {active_memory:.4f} GiB")

    print(f"MLX Peak Memory: {peak_memory:.4f} GiB")

    print("Report:", REPORT_PATH)

    print("Clinical Validation: Pending")


if __name__ == "__main__":

    main()
