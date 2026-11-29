
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import json
import time
import torch

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

BASE_MODEL = ROOT / "models/qwen2.5-1.5b"

ADAPTER_PATH = ROOT / "models/simplification-lora-v2"

REPORT_PATH = (
    ROOT / "evaluation/simplification_v2_smoke_results.json"
)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

print("=" * 60)
print("HEALTHCARE SLM - SIMPLIFICATION V2 TEST")
print("=" * 60)

print("Device:", DEVICE)


# ==========================================
# 2. LOAD TOKENIZER
# ==========================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    str(BASE_MODEL),
    local_files_only=True
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# ==========================================
# 3. LOAD BASE MODEL
# ==========================================

print("\nLoading Qwen 2.5 1.5B...")

base_model = AutoModelForCausalLM.from_pretrained(
    str(BASE_MODEL),
    dtype=torch.float32,
    local_files_only=True
)


# ==========================================
# 4. LOAD TRAINED LORA ADAPTER
# ==========================================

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
# 5. SYSTEM PROMPT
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
# 6. SIMPLIFICATION FUNCTION
# ==========================================

def simplify_instruction(instruction, language):

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": (
                f"Language: {language.title()}\n"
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

    if DEVICE == "mps":
        torch.mps.synchronize()

    start_time = time.perf_counter()

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id
        )

    if DEVICE == "mps":
        torch.mps.synchronize()

    elapsed = time.perf_counter() - start_time

    generated_tokens = outputs[
        0, inputs["input_ids"].shape[1]:
    ]

    prediction = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    return prediction, round(elapsed, 3)


# ==========================================
# 7. SMOKE TEST EXAMPLES
# ==========================================

test_cases = [

    {
        "id": "TEST-01",
        "instruction": (
            "Follow up in OPD after 7 days."
        )
    },

    {
        "id": "TEST-02",
        "instruction": (
            "Monitor blood pressure daily for 5 days."
        )
    },

    {
        "id": "TEST-03",
        "instruction": (
            "Avoid strenuous physical activity for 2 weeks."
        )
    },

    {
        "id": "TEST-04",
        "instruction": (
            "Take the prescribed medication BD for 5 days."
        )
    },

    {
        "id": "TEST-05",
        "instruction": (
            "Take the prescribed medication OD."
        )
    }
]

languages = ["English", "Hindi"]

results = []


# ==========================================
# 8. RUN BILINGUAL TEST
# ==========================================

for case in test_cases:

    print("\n" + "=" * 60)

    print("Test ID:", case["id"])

    print("Clinical input:", case["instruction"])

    for language in languages:

        prediction, elapsed = simplify_instruction(
            case["instruction"],
            language
        )

        print(f"\nLanguage: {language}")

        print("Output:", prediction)

        print("Inference time:", elapsed, "seconds")

        results.append({

            "test_id": case["id"],

            "instruction": case["instruction"],

            "language": language,

            "prediction": prediction,

            "inference_time": elapsed,

            "review_status": "pending_clinician_review"
        })


# ==========================================
# 9. MEMORY INFORMATION
# ==========================================

memory = {}

if DEVICE == "mps":

    memory = {

        "allocated_gib": round(
            torch.mps.current_allocated_memory() / 1024**3,
            3
        ),

        "driver_gib": round(
            torch.mps.driver_allocated_memory() / 1024**3,
            3
        )
    }


# ==========================================
# 10. SAVE EVALUATION REPORT
# ==========================================

average_time = sum(
    row["inference_time"]
    for row in results
) / len(results)

report = {

    "model": "Qwen2.5-1.5B-Instruct",

    "adapter": "simplification-lora-v2",

    "evaluation_type": "synthetic_smoke_test",

    "device": DEVICE,

    "precision": "float32",

    "total_test_cases": len(test_cases),

    "total_predictions": len(results),

    "average_inference_seconds": round(
        average_time, 3
    ),

    "memory": memory,

    "formal_test_dataset_used": False,

    "clinical_validation": "pending",

    "results": results
}

with REPORT_PATH.open("w", encoding="utf-8") as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )


# ==========================================
# 11. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("SIMPLIFICATION V2 TEST SUMMARY")
print("=" * 60)

print("Total clinical inputs:", len(test_cases))

print("English predictions:", len(test_cases))

print("Hindi predictions:", len(test_cases))

print("Total predictions:", len(results))

print(
    "Average inference time:",
    round(average_time, 3),
    "seconds"
)

print("Memory:", memory)

print("Report saved:", REPORT_PATH)

print("Clinical review: Pending")

print("\nSMOKE TEST COMPLETED")
