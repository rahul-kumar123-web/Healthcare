
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import time
import torch

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# Project paths
ROOT = Path(__file__).resolve().parents[1]

BASE_MODEL = ROOT / "models/qwen2.5-0.5b"

ADAPTER_PATH = ROOT / "models/simplification-lora"


# Processing device
DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print("=" * 60)
print("BILINGUAL SIMPLIFICATION - INFERENCE TEST")
print("=" * 60)

print("Device:", DEVICE)


# Load tokenizer
print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL,
    local_files_only=True
)


# Load base model
print("Loading base model...")

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    dtype=torch.float32,
    local_files_only=True
)


# Load trained LoRA adapter
print("Loading simplification adapter...")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH,
    local_files_only=True,
    is_trainable=False
)

model = model.to(DEVICE)
model.eval()

print("Model loaded successfully!")


# Same system prompt used during training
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


# Simplification function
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

    start_time = time.perf_counter()

    with torch.inference_mode():

        output = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    if DEVICE == "mps":
        torch.mps.synchronize()

    generated_tokens = output[
        0,
        inputs["input_ids"].shape[1]:
    ]

    result = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    elapsed = time.perf_counter() - start_time

    return result, elapsed


# Synthetic smoke-test examples
test_instructions = [

    "Follow up in OPD after 7 days.",

    "Monitor blood pressure daily for 5 days.",

    "Avoid strenuous physical activity for 2 weeks.",

    "Take the prescribed medication BD for 5 days.",

    "Take the prescribed medication OD."
]


# Test both languages
for index, instruction in enumerate(
    test_instructions,
    start=1
):

    print("\n" + "=" * 60)

    print(f"TEST {index}")

    print("Original:", instruction)

    for language in ["English", "Hindi"]:

        result, elapsed = simplify_instruction(
            instruction,
            language
        )

        print(f"\n{language} Output:")

        print(result)

        print(f"Inference time: {elapsed:.3f} sec")

    print("\nStatus: Unverified AI output")


print("\n" + "=" * 60)

print("INFERENCE TEST COMPLETED!")

print("Formal test dataset not loaded.")

print("Clinician review is required for all outputs.")
