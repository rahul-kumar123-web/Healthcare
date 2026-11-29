
import os

# Enable offline mode
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = "models/qwen2.5-0.5b"

# Select device
device = "mps" if torch.backends.mps.is_available() else "cpu"

print("Using device:", device)
print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    local_files_only=True
)

print("Loading model...")

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    local_files_only=True
)

model = model.to(device)
model.eval()

print("Model loaded successfully!")


def resolve_abbreviation(text, abbreviation):

    messages = [
        {
            "role": "system",
            "content": (
                "You are a clinical documentation assistant. "
                "Resolve medical abbreviations using context. "
                "Return only the full form. "
                "If context is insufficient, return "
                "Insufficient context. "
                "Do not provide medical advice."
            )
        },
        {
            "role": "user",
            "content": (
                f"Clinical text: {text}\n"
                f"Abbreviation: {abbreviation}"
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
    ).to(device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=40,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_tokens = outputs[
        0, inputs["input_ids"].shape[1]:
    ]

    answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return answer.strip()


test_examples = [
    ("Patient has h/o DM.", "DM"),
    ("Patient complains of SOB.", "SOB"),
    ("Prescription: Take one tablet OD.", "OD"),
    ("Ophthalmology: Apply drops to OD.", "OD"),
    ("Patient advised OD.", "OD")
]

print("\nStarting baseline inference...\n")

for text, abbreviation in test_examples:

    answer = resolve_abbreviation(text, abbreviation)

    print("Clinical text:", text)
    print("Abbreviation:", abbreviation)
    print("Model prediction:", answer)
    print("-" * 50)
