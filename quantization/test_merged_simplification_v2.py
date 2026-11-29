
import os
import json
import time
import gc
from pathlib import Path

# ==========================================
# 1. OFFLINE CONFIGURATION
# ==========================================

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

# ==========================================
# 2. PROJECT PATHS
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT_DIR / "models/merged/simplification-v2"
)

REPORT_PATH = (
    ROOT_DIR /
    "evaluation/merged_simplification_v2_test.json"
)

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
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
# 4. SYNTHETIC TEST CASES
# ==========================================

TEST_CASES = [

    "Follow up in OPD after 7 days.",

    "Monitor blood pressure daily for 5 days.",

    "Avoid strenuous physical activity for 2 weeks.",

    "Take the prescribed medication BD for 5 days.",

    "Take the prescribed medication OD."
]

LANGUAGES = ["English", "Hindi"]

# ==========================================
# 5. HELPER FUNCTIONS
# ==========================================

def synchronize():

    if DEVICE == "mps":

        torch.mps.synchronize()


def get_memory_info():

    if DEVICE != "mps":

        return {}

    return {

        "allocated_gib": round(
            torch.mps.current_allocated_memory()
            / (1024 ** 3),
            4
        ),

        "driver_gib": round(
            torch.mps.driver_allocated_memory()
            / (1024 ** 3),
            4
        )
    }


# ==========================================
# 6. MAIN FUNCTION
# ==========================================

def main():

    print("=" * 60)
    print("MERGED SIMPLIFICATION V2 INFERENCE TEST")
    print("=" * 60)

    print("Device:", DEVICE)

    print("Inference Precision: Float32")

    # ======================================
    # 7. LOAD TOKENIZER AND MODEL
    # ======================================

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(

        str(MODEL_PATH),

        local_files_only=True,

        trust_remote_code=False
    )

    print("Loading merged model...")

    load_start = time.perf_counter()

    model = AutoModelForCausalLM.from_pretrained(

        str(MODEL_PATH),

        dtype=torch.float32,

        local_files_only=True,

        low_cpu_mem_usage=True,

        trust_remote_code=False,

        attn_implementation="eager"
    )

    model = model.to(DEVICE)

    model.eval()

    model.config.use_cache = True

    synchronize()

    load_time = (
        time.perf_counter() - load_start
    )

    print("Merged model loaded successfully.")

    print(f"Model Loading Time: {load_time:.3f} sec")

    results = []

    total_tests = (
        len(TEST_CASES) * len(LANGUAGES)
    )

    test_number = 0

    # ======================================
    # 8. BILINGUAL INFERENCE TEST
    # ======================================

    for instruction in TEST_CASES:

        for language in LANGUAGES:

            test_number += 1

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

            inputs = tokenizer(

                prompt,

                return_tensors="pt",

                add_special_tokens=False

            ).to(DEVICE)

            synchronize()

            start = time.perf_counter()

            with torch.inference_mode():

                outputs = model.generate(

                    **inputs,

                    max_new_tokens=128,

                    do_sample=False,

                    pad_token_id=tokenizer.eos_token_id
                )

            synchronize()

            elapsed = (
                time.perf_counter() - start
            )

            input_length = (
                inputs["input_ids"].shape[1]
            )

            generated_tokens = outputs[
                0, input_length:
            ]

            prediction = tokenizer.decode(

                generated_tokens,

                skip_special_tokens=True

            ).strip()

            results.append({

                "test_id": test_number,

                "instruction": instruction,

                "language": language,

                "prediction": prediction,

                "inference_seconds": round(
                    elapsed, 4
                ),

                "output_tokens": len(
                    generated_tokens
                ),

                "generation_limit_reached": (
                    len(generated_tokens) >= 128
                ),

                "clinical_review_required": True,

                "clinical_accuracy_verified": False
            })

            print("\n" + "-" * 60)

            print(f"Test {test_number}/{total_tests}")

            print("Language:", language)

            print("Instruction:", instruction)

            print("Prediction:", prediction)

            print(f"Inference Time: {elapsed:.3f} sec")

            del inputs
            del outputs
            del generated_tokens

    # ======================================
    # 9. CALCULATE INFERENCE STATISTICS
    # ======================================

    average_time = sum(

        item["inference_seconds"]

        for item in results

    ) / len(results)

    language_metrics = {}

    for language in LANGUAGES:

        language_results = [

            item for item in results

            if item["language"] == language
        ]

        language_metrics[language] = {

            "total_tests": len(language_results),

            "average_inference_seconds": round(

                sum(
                    item["inference_seconds"]
                    for item in language_results
                ) / len(language_results),

                4
            )
        }

    memory = get_memory_info()

    # ======================================
    # 10. SAVE REPORT
    # ======================================

    report = {

        "model": "Merged Simplification V2",

        "base_model": "Qwen2.5-1.5B-Instruct",

        "device": DEVICE,

        "stored_precision": "float16",

        "inference_precision": "float32",

        "total_tests": len(results),

        "languages": LANGUAGES,

        "average_inference_seconds": round(
            average_time, 4
        ),

        "model_loading_seconds": round(
            load_time, 4
        ),

        "language_metrics": language_metrics,

        "memory_snapshot": memory,

        "inference_completed": True,

        "test_type": "Synthetic bilingual smoke test",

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
    # 11. FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 60)

    print("MERGED SIMPLIFICATION TEST COMPLETED")

    print("=" * 60)

    print("Total Tests:", len(results))

    print("English Tests:", 5)

    print("Hindi Tests:", 5)

    print(f"Average Inference: {average_time:.3f} sec")

    for language, metrics in language_metrics.items():

        print(
            f"{language} Average:",
            metrics["average_inference_seconds"],
            "sec"
        )

    print("Memory Snapshot:", memory)

    print("Report:", REPORT_PATH)

    print("Clinical Validation: Pending")

    # ======================================
    # 12. RELEASE MEMORY
    # ======================================

    del model
    del tokenizer

    gc.collect()

    if DEVICE == "mps":

        torch.mps.empty_cache()


if __name__ == "__main__":

    main()
