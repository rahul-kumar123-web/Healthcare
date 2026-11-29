
import os
import json
import time
import re

from pathlib import Path
from collections import defaultdict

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
    ROOT / "models/quantized/abbreviation-v2-4bit"
)

MEDAL_PATH = (
    ROOT / "datasets/sft_v2/test.jsonl"
)

INDIAN_DIR = (
    ROOT / "datasets/indian_clinical"
)

RESULTS_PATH = (
    ROOT /
    "evaluation/quantized_abbreviation_v2_final_results.jsonl"
)

METRICS_PATH = (
    ROOT /
    "evaluation/quantized_abbreviation_v2_final_metrics.json"
)

SYSTEM_PROMPT = (
    "You are a clinical documentation assistant. "
    "Resolve medical abbreviations using context. "
    "Return only the full form. "
    "If context is insufficient, return Insufficient context. "
    "Do not provide medical advice."
)

# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def normalize(text):

    return " ".join(text.casefold().split())


def read_jsonl(path):

    with open(path, encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def mark_abbreviation(text, abbreviation):

    pattern = (
        r"(?<!\w)"
        + re.escape(abbreviation)
        + r"(?!\w)"
    )

    matches = list(
        re.finditer(pattern, text, re.IGNORECASE)
    )

    if len(matches) != 1:

        raise ValueError(
            f"Expected one target: {abbreviation}"
        )

    match = matches[0]

    return (
        text[:match.start()]
        + "[TARGET] "
        + match.group()
        + " [/TARGET]"
        + text[match.end():]
    )


# ==========================================
# 4. LOAD TEST DATASETS
# ==========================================

def load_test_cases():

    cases = []

    # MeDAL test dataset

    for index, row in enumerate(
        read_jsonl(MEDAL_PATH), start=1
    ):

        messages = row["messages"]

        reference = next(
            message["content"]
            for message in messages
            if message["role"] == "assistant"
        )

        prompt_messages = [
            message
            for message in messages
            if message["role"] != "assistant"
        ]

        cases.append({

            "id": f"MEDAL-{index:04d}",

            "dataset": "MeDAL",

            "messages": prompt_messages,

            "reference": reference
        })

    # Indian clinical datasets

    sources = {

        "Indian Clinical":
            "abbreviation_examples.jsonl",

        "Context":
            "context_examples.jsonl",

        "Abstention":
            "abstain_examples.jsonl"
    }

    for dataset, filename in sources.items():

        rows = read_jsonl(
            INDIAN_DIR / filename
        )

        for index, row in enumerate(
            rows, start=1
        ):

            abbreviation = row["abbreviation"]

            marked_text = mark_abbreviation(
                row["text"],
                abbreviation
            )

            messages = [

                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },

                {
                    "role": "user",
                    "content": (
                        f"Clinical text: {marked_text}\n"
                        f"Abbreviation: {abbreviation}"
                    )
                }
            ]

            cases.append({

                "id": f"{dataset}-{index:04d}",

                "dataset": dataset,

                "messages": messages,

                "reference": row["meaning"]
            })

    return cases


# ==========================================
# 5. METRIC CALCULATION
# ==========================================

def calculate_metrics(results):

    total = len(results)

    correct = sum(
        row["exact_match"]
        for row in results
    )

    expected_abstain = [
        row for row in results
        if row["expected_abstain"]
    ]

    correct_abstain = sum(
        row["predicted_abstain"]
        for row in expected_abstain
    )

    non_abstain = [
        row for row in results
        if not row["expected_abstain"]
    ]

    false_abstain = sum(
        row["predicted_abstain"]
        for row in non_abstain
    )

    return {

        "total_examples": total,

        "correct_predictions": correct,

        "exact_match_percent": round(
            correct / total * 100, 2
        ),

        "average_inference_seconds": round(

            sum(
                row["inference_seconds"]
                for row in results
            ) / total,

            4
        ),

        "expected_abstention_examples":
            len(expected_abstain),

        "correct_abstentions": correct_abstain,

        "abstention_recall_percent": (

            round(
                correct_abstain
                / len(expected_abstain) * 100,
                2
            )

            if expected_abstain else None
        ),

        "false_abstention_percent": (

            round(
                false_abstain
                / len(non_abstain) * 100,
                2
            )

            if non_abstain else None
        )
    }


# ==========================================
# 6. MAIN EVALUATION
# ==========================================

def main():

    print("=" * 60)
    print("QUANTIZED ABBREVIATION V2 FINAL EVALUATION")
    print("=" * 60)

    print("Device:", mx.default_device())

    cases = load_test_cases()

    print("Total Test Examples:", len(cases))

    if len(cases) != 701:

        raise ValueError(
            "Expected exactly 701 test examples."
        )

    print("\nLoading quantized model...")

    model, tokenizer = load(
        str(MODEL_PATH)
    )

    mx.eval(model.parameters())

    mx.synchronize()

    sampler = make_sampler(temp=0.0)

    print("Model loaded successfully.")

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    grouped_results = defaultdict(list)

    evaluation_start = time.perf_counter()

    # ======================================
    # 7. RUN INFERENCE
    # ======================================

    with open(
        RESULTS_PATH,
        "w",
        encoding="utf-8"
    ) as output_file:

        for index, case in enumerate(
            cases, start=1
        ):

            prompt = tokenizer.apply_chat_template(

                case["messages"],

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

            reference = case["reference"]

            exact_match = (

                normalize(prediction)

                == normalize(reference)
            )

            result = {

                "id": case["id"],

                "dataset": case["dataset"],

                "messages": case["messages"],

                "reference": reference,

                "prediction": prediction,

                "exact_match": exact_match,

                "expected_abstain": (
                    normalize(reference)
                    == "insufficient context"
                ),

                "predicted_abstain": (
                    normalize(prediction)
                    == "insufficient context"
                ),

                "inference_seconds": round(
                    elapsed, 4
                ),

                "clinical_review_required": True,

                "clinical_accuracy_verified": False
            }

            results.append(result)

            grouped_results[
                case["dataset"]
            ].append(result)

            output_file.write(

                json.dumps(
                    result,
                    ensure_ascii=False
                ) + "\n"
            )

            output_file.flush()

            if index % 25 == 0 or index == len(cases):

                correct = sum(
                    row["exact_match"]
                    for row in results
                )

                print(

                    f"Progress: {index}/{len(cases)} | "

                    f"Exact Match: "
                    f"{correct / index * 100:.2f}%"
                )

    # ======================================
    # 8. DATASET-WISE METRICS
    # ======================================

    dataset_metrics = {

        name: calculate_metrics(rows)

        for name, rows in grouped_results.items()
    }

    indian_combined = [

        row for row in results

        if row["dataset"] != "MeDAL"
    ]

    dataset_metrics["Indian Combined"] = (
        calculate_metrics(indian_combined)
    )

    runtime = (
        time.perf_counter() - evaluation_start
    )

    # ======================================
    # 9. FINAL REPORT
    # ======================================

    report = {

        "model": "Abbreviation V2 MLX 4-bit",

        "quantization_bits": 4,

        "group_size": 64,

        "quantization_mode": "affine",

        "device": str(mx.default_device()),

        "overall_metrics":
            calculate_metrics(results),

        "dataset_metrics": dataset_metrics,

        "evaluation_runtime_seconds": round(
            runtime, 2
        ),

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
    # 10. FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 60)

    print("FINAL EVALUATION COMPLETED")

    print("=" * 60)

    for dataset, metrics in dataset_metrics.items():

        print(f"\nDataset: {dataset}")

        for key, value in metrics.items():

            print(f"{key}: {value}")

    print(
        f"\nRuntime: {runtime / 60:.2f} minutes"
    )

    print(
        "MLX Peak Memory:",
        report["mlx_peak_memory_gib"],
        "GiB"
    )

    print("Results:", RESULTS_PATH)

    print("Metrics:", METRICS_PATH)

    print("Clinical Validation: Pending")


if __name__ == "__main__":

    main()
