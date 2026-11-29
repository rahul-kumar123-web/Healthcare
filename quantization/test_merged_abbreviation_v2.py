
import os
import time
import json
from pathlib import Path

# Offline configuration
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT_DIR / "models/merged/abbreviation-v2"
)

REPORT_PATH = (
    ROOT_DIR /
    "evaluation/merged_abbreviation_v2_test.json"
)

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


# ==========================================
# 2. SYSTEM PROMPT
# ==========================================

SYSTEM_PROMPT = (
    "You are a clinical documentation assistant. "
    "Resolve medical abbreviations using context. "
    "Return only the full form. "
    "If context is insufficient, return Insufficient context. "
    "Do not provide medical advice."
)


# ==========================================
# 3. SYNTHETIC TEST CASES
# ==========================================

TEST_CASES = [

    {
        "text": "The patient has a history of [TARGET] DM [/TARGET].",
        "abbreviation": "DM",
        "expected": "Diabetes mellitus"
    },

    {
        "text": "The patient has a history of [TARGET] HTN [/TARGET].",
        "abbreviation": "HTN",
        "expected": "Hypertension"
    },

    {
        "text": "The patient complains of [TARGET] SOB [/TARGET].",
        "abbreviation": "SOB",
        "expected": "Shortness of breath"
    },

    {
        "text": "Ophthalmology examination of [TARGET] OD [/TARGET].",
        "abbreviation": "OD",
        "expected": "Right eye"
    },

    {
        "text": "The clinical record mentions [TARGET] OD [/TARGET].",
        "abbreviation": "OD",
        "expected": "Insufficient context"
    }
]


def normalize(text):

    return " ".join(
        text.casefold().split()
    )


# ==========================================
# 4. LOAD MERGED MODEL
# ==========================================

def main():

    print("=" * 60)
    print("MERGED ABBREVIATION V2 INFERENCE TEST")
    print("=" * 60)

    print("Device:", DEVICE)

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(

        str(MODEL_PATH),

        local_files_only=True,

        trust_remote_code=False
    )

    print("Loading merged model...")

    model = AutoModelForCausalLM.from_pretrained(

        str(MODEL_PATH),

        dtype=torch.float32,

        local_files_only=True,

        trust_remote_code=False
    )

    model = model.to(DEVICE)

    model.eval()

    print("Merged model loaded successfully.")

    results = []


    # ======================================
    # 5. RUN INFERENCE
    # ======================================

    for index, case in enumerate(
        TEST_CASES, start=1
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

                max_new_tokens=40,

                do_sample=False,

                pad_token_id=tokenizer.eos_token_id
            )

        if DEVICE == "mps":

            torch.mps.synchronize()

        elapsed = time.perf_counter() - start

        generated_tokens = output[
            0, inputs["input_ids"].shape[1]:
        ]

        prediction = tokenizer.decode(

            generated_tokens,

            skip_special_tokens=True

        ).strip()

        matched = (

            normalize(prediction)

            == normalize(case["expected"])
        )

        results.append({

            "abbreviation": case["abbreviation"],

            "text": case["text"],

            "expected": case["expected"],

            "prediction": prediction,

            "exact_match": matched,

            "inference_seconds": round(elapsed, 4),

            "clinical_review_required": True
        })

        print("\n" + "-" * 60)

        print(f"Test {index}/{len(TEST_CASES)}")

        print("Abbreviation:", case["abbreviation"])

        print("Expected:", case["expected"])

        print("Prediction:", prediction)

        print("Exact Match:", matched)

        print(f"Inference Time: {elapsed:.3f} sec")


    # ======================================
    # 6. FINAL RESULTS
    # ======================================

    total = len(results)

    correct = sum(
        result["exact_match"]
        for result in results
    )

    accuracy = correct / total * 100

    average_time = sum(

        result["inference_seconds"]

        for result in results

    ) / total

    report = {

        "model": "Merged Abbreviation V2",

        "device": DEVICE,

        "inference_precision": "float32",

        "total_tests": total,

        "correct_predictions": correct,

        "exact_match_percent": round(accuracy, 2),

        "average_inference_seconds": round(
            average_time, 4
        ),

        "inference_completed": True,

        "test_type": "Synthetic smoke test",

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

    print("\n" + "=" * 60)

    print("MERGED MODEL INFERENCE TEST COMPLETED")

    print("=" * 60)

    print(f"Correct Predictions: {correct}/{total}")

    print(f"Exact Match: {accuracy:.2f}%")

    print(f"Average Inference: {average_time:.3f} sec")

    print("Report:", REPORT_PATH)

    print("Clinical validation: Pending")


if __name__ == "__main__":

    main()
