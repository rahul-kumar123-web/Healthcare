
import os

# Offline model loading
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import json
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


ROOT = Path(__file__).resolve().parents[1]

BASE_MODEL = ROOT / "models/qwen2.5-0.5b"
ADAPTER_PATH = ROOT / "models/abbreviation-lora-v2"

DATASET_PATH = ROOT / "datasets/sft_v2/validation.jsonl"

RESULT_PATH = ROOT / "evaluation/finetuned_v2_validation.jsonl"
METRICS_PATH = ROOT / "evaluation/finetuned_v2_validation_metrics.json"

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def normalize(text):
    return " ".join(text.lower().strip().split())


print("=" * 60)
print("HEALTHCARE SLM - V2 VALIDATION EVALUATION")
print("=" * 60)

print("Device:", DEVICE)

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL,
    local_files_only=True
)

print("Loading base model...")

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float32,
    local_files_only=True
)

print("Loading LoRA V2 adapter...")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH,
    local_files_only=True,
    is_trainable=False
)

model = model.to(DEVICE)
model.eval()

print("Model loaded successfully!")

with DATASET_PATH.open("r", encoding="utf-8") as file:
    dataset = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

assert len(dataset) == 590, "Unexpected validation dataset size."

print("\nValidation examples:", len(dataset))

correct = 0
results = []

start_time = time.perf_counter()

for record in tqdm(dataset, desc="Evaluating LoRA V2"):

    messages = record["messages"]

    assert messages[-1]["role"] == "assistant"

    expected = messages[-1]["content"]

    input_messages = messages[:-1]

    prompt = tokenizer.apply_chat_template(
        input_messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False
    ).to(DEVICE)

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

    prediction = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    is_correct = normalize(prediction) == normalize(expected)

    if is_correct:
        correct += 1

    results.append({
        "abstract_id": record.get("abstract_id"),
        "expected": expected,
        "prediction": prediction,
        "correct": is_correct
    })

if DEVICE == "mps":
    torch.mps.synchronize()

elapsed = time.perf_counter() - start_time

total = len(dataset)
accuracy = correct / total * 100

metrics = {
    "model": "Qwen2.5-0.5B-Instruct + LoRA V2",
    "dataset": "MeDAL V2 validation",
    "total_examples": total,
    "correct_predictions": correct,
    "incorrect_predictions": total - correct,
    "exact_match_accuracy": round(accuracy, 4),
    "evaluation_time_seconds": round(elapsed, 2),
    "device": DEVICE
}

with RESULT_PATH.open("w", encoding="utf-8") as file:
    for result in results:
        file.write(
            json.dumps(result, ensure_ascii=False) + "\n"
        )

with METRICS_PATH.open("w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

print("\n" + "=" * 60)
print("V2 VALIDATION EVALUATION COMPLETED")
print("=" * 60)

print("Total examples:", total)
print("Correct predictions:", correct)
print("Incorrect predictions:", total - correct)
print(f"Exact-match accuracy: {accuracy:.2f}%")
print(f"Evaluation time: {elapsed:.2f} seconds")

print("\nMODEL COMPARISON")
print("Base Model: 2.71%")
print("LoRA V1: 11.19%")
print(f"LoRA V2: {accuracy:.2f}%")

print(f"Improvement over Base: {accuracy - 16 / 590 * 100:+.2f} pp")
print(f"Improvement over V1: {accuracy - 66 / 590 * 100:+.2f} pp")

print("\nResults saved to:", RESULT_PATH)
print("Metrics saved to:", METRICS_PATH)

print("\nFinal test dataset untouched.")
print("Clinical validation is still required.")
