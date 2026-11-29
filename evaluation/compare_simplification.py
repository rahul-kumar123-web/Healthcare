
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import gc
import json
import time
import torch

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


ROOT = Path(__file__).resolve().parents[1]

BASE_PATH = ROOT / "models/qwen2.5-0.5b"

ADAPTER_PATH = ROOT / "models/simplification-lora"

OUTPUT_PATH = (
    ROOT / "evaluation/simplification_comparison.json"
)

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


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


TEST_INSTRUCTIONS = [
    "Follow up in OPD after 7 days.",
    "Monitor blood pressure daily for 5 days.",
    "Avoid strenuous physical activity for 2 weeks.",
    "Take the prescribed medication BD for 5 days.",
    "Take the prescribed medication OD."
]


tokenizer = AutoTokenizer.from_pretrained(
    BASE_PATH,
    local_files_only=True
)


def load_model(use_adapter=False):

    model = AutoModelForCausalLM.from_pretrained(
        BASE_PATH,
        dtype=torch.float32,
        local_files_only=True
    )

    if use_adapter:

        model = PeftModel.from_pretrained(
            model,
            ADAPTER_PATH,
            local_files_only=True,
            is_trainable=False
        )

    model = model.to(DEVICE)

    model.eval()

    return model


def generate_output(model, instruction, language):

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


def evaluate_model(model, model_name):

    results = []

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    for index, instruction in enumerate(
        TEST_INSTRUCTIONS,
        start=1
    ):

        print(f"\nTEST {index}")
        print("Original:", instruction)

        for language in ["English", "Hindi"]:

            prediction, elapsed = generate_output(
                model,
                instruction,
                language
            )

            print(f"\n{language} Output:")
            print(prediction)
            print(f"Time: {elapsed} sec")

            results.append({
                "test_id": index,
                "model": model_name,
                "instruction": instruction,
                "language": language,
                "prediction": prediction,
                "inference_time": elapsed,
                "review_status": "pending"
            })

    return results


print("SIMPLIFICATION MODEL COMPARISON")
print("Device:", DEVICE)

# Evaluate base model
base_model = load_model(use_adapter=False)

base_results = evaluate_model(
    base_model,
    "Base Qwen2.5-0.5B"
)

# Release memory before loading second model
del base_model

gc.collect()

if DEVICE == "mps":
    torch.mps.synchronize()
    torch.mps.empty_cache()


# Evaluate fine-tuned model
finetuned_model = load_model(use_adapter=True)

finetuned_results = evaluate_model(
    finetuned_model,
    "Simplification LoRA V1"
)

del finetuned_model

gc.collect()

if DEVICE == "mps":
    torch.mps.synchronize()
    torch.mps.empty_cache()


# Save comparison results
report = {
    "device": DEVICE,
    "evaluation_type": "synthetic_smoke_test",
    "total_instructions": len(TEST_INSTRUCTIONS),
    "total_predictions": (
        len(base_results) + len(finetuned_results)
    ),
    "clinical_validation": "pending",
    "base_model_results": base_results,
    "finetuned_model_results": finetuned_results
}

with OUTPUT_PATH.open("w", encoding="utf-8") as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )


print("\n" + "=" * 60)
print("MODEL COMPARISON COMPLETED!")
print("=" * 60)

print("Total predictions:", report["total_predictions"])
print("Results saved to:", OUTPUT_PATH)
print("Formal test dataset untouched.")
print("Clinical review required.")
