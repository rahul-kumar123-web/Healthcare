
import os

# Offline mode
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import re
import time
from pathlib import Path
from threading import Lock

import torch
import streamlit as st

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

from peft import PeftModel


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]

BASE_MODEL_PATH = ROOT_DIR / "models/qwen2.5-0.5b"

ADAPTER_PATH = ROOT_DIR / "models/abbreviation-lora-v2"


# Device configuration
DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

INFERENCE_LOCK = Lock()

MAX_INPUT_TOKENS = 1024


# System prompt
ABBREVIATION_SYSTEM_PROMPT = (
    "You are a clinical documentation assistant. "
    "Resolve medical abbreviations using context. "
    "Return only the full form. "
    "If context is insufficient, return Insufficient context. "
    "Do not provide medical advice."
)


# Load model only once
@st.cache_resource(show_spinner=False)
def load_abbreviation_model():

    if not (BASE_MODEL_PATH / "model.safetensors").exists():
        raise FileNotFoundError("Base model not found.")

    if not (ADAPTER_PATH / "adapter_model.safetensors").exists():
        raise FileNotFoundError("LoRA V2 adapter not found.")

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_PATH,
        local_files_only=True
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        dtype=torch.float32,
        local_files_only=True
    )

    model = PeftModel.from_pretrained(
        base_model,
        ADAPTER_PATH,
        local_files_only=True,
        is_trainable=False
    )

    model = model.to(DEVICE)
    model.eval()

    return tokenizer, model


# Resolve medical abbreviation
def resolve_abbreviation(clinical_text, abbreviation):

    clinical_text = clinical_text.strip()
    abbreviation = abbreviation.strip()

    if not clinical_text:
        raise ValueError("Clinical context is required.")

    if not abbreviation:
        raise ValueError("Abbreviation is required.")

    if len(clinical_text) > 4000:
        raise ValueError("Clinical context is too long.")

    if len(abbreviation) > 30:
        raise ValueError("Abbreviation is too long.")

    if any(
        marker in clinical_text
        for marker in ("[TARGET]", "[/TARGET]")
    ):
        raise ValueError("Reserved target markers are not allowed.")

    # Find target abbreviation
    pattern = (
        r"(?<!\w)"
        + re.escape(abbreviation)
        + r"(?!\w)"
    )

    matches = list(
        re.finditer(
            pattern,
            clinical_text,
            flags=re.IGNORECASE
        )
    )

    if not matches:
        raise ValueError(
            "Abbreviation not found in clinical context."
        )

    # Avoid selecting the wrong occurrence
    if len(matches) > 1:
        raise ValueError(
            "Multiple occurrences found. "
            "Provide context containing one target occurrence."
        )

    match = matches[0]

    actual_abbreviation = match.group()

    marked_text = (
        clinical_text[:match.start()]
        + "[TARGET] "
        + actual_abbreviation
        + " [/TARGET]"
        + clinical_text[match.end():]
    )

    # Load cached model
    tokenizer, model = load_abbreviation_model()

    messages = [
        {
            "role": "system",
            "content": ABBREVIATION_SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": (
                f"Clinical text: {marked_text}\n"
                f"Abbreviation: {actual_abbreviation}"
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
    )

    input_length = inputs["input_ids"].shape[1]

    if input_length > MAX_INPUT_TOKENS:
        raise ValueError(
            "Input exceeds token limit. "
            "Please provide shorter clinical context."
        )

    # Generate prediction
    with INFERENCE_LOCK:

        inputs = inputs.to(DEVICE)

        start_time = time.perf_counter()

        with torch.inference_mode():

            outputs = model.generate(
                **inputs,
                max_new_tokens=40,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        if DEVICE == "mps":
            torch.mps.synchronize()

        generated_tokens = outputs[
            0, input_length:
        ]

        prediction = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        ).strip()

        elapsed = time.perf_counter() - start_time

    if not prediction:
        prediction = "Insufficient context"

    return {
        "abbreviation": actual_abbreviation,
        "prediction": prediction,
        "inference_time": round(elapsed, 3),
        "model": "Qwen2.5-0.5B-Instruct + LoRA V2",
        "device": DEVICE,
        "review_required": True,
        "status": "Unverified AI prediction"
    }


# Model information
def get_model_info():

    return {
        "base_model": "Qwen2.5-0.5B-Instruct",
        "adapter": "LoRA V2",
        "device": DEVICE,
        "validation_accuracy": 20.1695,
        "test_accuracy": 20.5085,
        "offline_mode": True,
        "clinical_validation": "Pending",
        "deployment_status": "Research prototype"
    }
