
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import json
import time
import torch

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models/qwen2.5-1.5b"

OUTPUT_PATH = (
    ROOT / "evaluation/baseline_simplification_v2.json"
)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


print("=" * 60)
print("QWEN 1.5B - BILINGUAL BASELINE TEST")
print("=" * 60)

print("Device:", DEVICE)


# Load tokenizer
print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)


# Load model
print("Loading Qwen2.5-1.5B model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.float32,
    local_files_only=True
)

model = model.to(DEVICE)
model.eval()

print("Model loaded successfully!")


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


def simplify_instruction(instruction, language):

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

    start = time.perf_counter()

    with torch.inference_mode():

        output = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    if DEVICE == "mps":
        torch.mps.synchronize()

    generated = output[
        0,
        inputs["input_ids"].shape[1]:
    ]

    prediction = tokenizer.decode(
        generated,
        skip_special_tokens=True
    ).strip()

    elapsed = time.perf_counter() - start

    return prediction, round(elapsed, 3)


# Same examples used in V1 comparison
TEST_INSTRUCTIONS = [

    "Follow up in OPD after 7 days.",

    "Monitor blood pressure daily for 5 days.",

    "Avoid strenuous physical activity for 2 weeks.",

    "Take the prescribed medication BD for 5 days.",

    "Take the prescribed medication OD."
]


results = []

for index, instruction in enumerate(
    TEST_INSTRUCTIONS,
    start=1
):

    print("\n" + "=" * 60)
    print("TEST", index)
    print("Original:", instruction)

    for language in ["English", "Hindi"]:

        prediction, elapsed = simplify_instruction(
            instruction,
            language
        )

        print(f"\n{language} Output:")
        print(prediction)

        print("Inference time:", elapsed, "sec")

        results.append({
            "test_id": index,
            "instruction": instruction,
            "language": language,
            "prediction": prediction,
            "inference_time": elapsed,
            "review_status": "pending"
        })


# Memory usage
if DEVICE == "mps":

    allocated = (
        torch.mps.current_allocated_memory()
        / 1024**3
    )

    driver = (
        torch.mps.driver_allocated_memory()
        / 1024**3
    )

    print("\nMPS allocated:", round(allocated, 2), "GiB")
    print("MPS driver memory:", round(driver, 2), "GiB")


# Save results
report = {
    "model": "Qwen2.5-1.5B-Instruct",
    "evaluation_type": "synthetic_smoke_test",
    "device": DEVICE,
    "total_predictions": len(results),
    "clinical_validation": "pending",
    "results": results
}

with OUTPUT_PATH.open("w", encoding="utf-8") as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )


print("\n" + "=" * 60)
print("QWEN 1.5B BASELINE TEST COMPLETED!")
print("=" * 60)

print("Total predictions:", len(results))
print("Results saved to:", OUTPUT_PATH)
print("Formal test dataset untouched.")
print("Clinician review required.")
