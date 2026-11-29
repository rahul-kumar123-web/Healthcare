
import os
import json
import time
from pathlib import Path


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
    "models/quantized/abbreviation-v2-4bit"
)

MERGED_PATH = (
    ROOT_DIR /
    "models/merged/abbreviation-v2"
)

REPORT_PATH = (
    ROOT_DIR /
    "evaluation/quantized_abbreviation_v2_test.json"
)

PREVIOUS_REPORT = (
    ROOT_DIR /
    "evaluation/merged_abbreviation_v2_test.json"
)


# ==========================================
# 3. SYSTEM PROMPT
# ==========================================

SYSTEM_PROMPT = (
    "You are a clinical documentation assistant. "
    "Resolve medical abbreviations using context. "
    "Return only the full form. "
    "If context is insufficient, return Insufficient context. "
    "Do not provide medical advice."
)


# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================

def normalize(text):

    return " ".join(
        text.casefold().split()
    )


def directory_size_mib(directory):

    return sum(

        file.stat().st_size

        for file in directory.rglob("*")

        if file.is_file()

    ) / (1024 ** 2)


# ==========================================
# 5. MAIN FUNCTION
# ==========================================

def main():

    print("=" * 60)
    print("QUANTIZED ABBREVIATION V2 INFERENCE TEST")
    print("=" * 60)

    print("Device:", mx.default_device())

    print("Metal Available:", mx.metal.is_available())

    # Reuse the exact previous test cases

    with open(
        PREVIOUS_REPORT,
        encoding="utf-8"
    ) as file:

        previous = json.load(file)

    test_cases = previous["results"]

    if not test_cases:

        raise ValueError("No previous test cases found.")


    # ======================================
    # 6. LOAD QUANTIZED MODEL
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
    # 7. INFERENCE TEST
    # ======================================

    for index, case in enumerate(
        test_cases, start=1
    ):

        messages = [

            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },

            {
                "role": "user",

                "content": (
                    f"Clinical text: {case['text']}\n"
                    f"Abbreviation: {case['abbreviation']}"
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

            max_tokens=40,

            sampler=sampler,

            verbose=False

        ).strip()

        mx.synchronize()

        elapsed = (
            time.perf_counter() - start
        )

        exact_match = (

            normalize(prediction)

            == normalize(case["expected"])
        )

        prediction_preserved = (

            normalize(prediction)

            == normalize(case["prediction"])
        )

        results.append({

            "abbreviation": case["abbreviation"],

            "text": case["text"],

            "expected": case["expected"],

            "merged_prediction": case["prediction"],

            "quantized_prediction": prediction,

            "exact_match": exact_match,

            "prediction_preserved": prediction_preserved,

            "inference_seconds": round(elapsed, 4),

            "clinical_review_required": True
        })

        print("\n" + "-" * 60)

        print(f"Test {index}/{len(test_cases)}")

        print("Abbreviation:", case["abbreviation"])

        print("Expected:", case["expected"])

        print("Merged Prediction:", case["prediction"])

        print("Quantized Prediction:", prediction)

        print("Exact Match:", exact_match)

        print("Prediction Preserved:", prediction_preserved)

        print(f"Inference Time: {elapsed:.3f} sec")


    # ======================================
    # 8. ACCURACY CALCULATION
    # ======================================

    total = len(results)

    correct = sum(

        item["exact_match"]

        for item in results
    )

    preserved = sum(

        item["prediction_preserved"]

        for item in results
    )

    accuracy = correct / total * 100

    agreement = preserved / total * 100

    average_time = sum(

        item["inference_seconds"]

        for item in results

    ) / total


    # ======================================
    # 9. MODEL SIZE COMPARISON
    # ======================================

    merged_size = directory_size_mib(
        MERGED_PATH
    )

    quantized_size = directory_size_mib(
        MODEL_PATH
    )

    reduction = (

        1 - quantized_size / merged_size

    ) * 100


    # ======================================
    # 10. MLX MEMORY INFORMATION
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
    # 11. FINAL REPORT
    # ======================================

    report = {

        "model": "Abbreviation V2 MLX 4-bit",

        "device": str(mx.default_device()),

        "quantization_bits": 4,

        "group_size": 64,

        "quantization_mode": "affine",

        "total_tests": total,

        "correct_predictions": correct,

        "exact_match_percent": round(
            accuracy, 2
        ),

        "merged_exact_match_percent":
            previous["exact_match_percent"],

        "prediction_agreement_percent": round(
            agreement, 2
        ),

        "average_inference_seconds": round(
            average_time, 4
        ),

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
            reduction, 2
        ),

        "mlx_active_memory_gib": round(
            active_memory, 4
        ),

        "mlx_peak_memory_gib": round(
            peak_memory, 4
        ),

        "test_type": "Synthetic paired smoke test",

        "clinical_validation": "Pending",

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
    # 12. FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 60)

    print("QUANTIZED MODEL TEST COMPLETED")

    print("=" * 60)

    print(f"Correct Predictions: {correct}/{total}")

    print(f"Exact Match: {accuracy:.2f}%")

    print(f"Prediction Agreement: {agreement:.2f}%")

    print(f"Average Inference: {average_time:.3f} sec")

    print(f"Merged Size: {merged_size:.2f} MiB")

    print(f"Quantized Size: {quantized_size:.2f} MiB")

    print(f"Storage Reduction: {reduction:.2f}%")

    print(f"MLX Active Memory: {active_memory:.4f} GiB")

    print(f"MLX Peak Memory: {peak_memory:.4f} GiB")

    print("Report:", REPORT_PATH)

    print("Clinical Validation: Pending")


if __name__ == "__main__":

    main()
