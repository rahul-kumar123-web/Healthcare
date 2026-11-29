
import os

# Offline configuration
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import json
import time
import torch

from tqdm import tqdm

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

from peft import PeftModel

# File paths
MODEL_PATH = "models/qwen2.5-0.5b"

ADAPTER_PATH = "models/abbreviation-lora-optimized"

TEST_PATH = "datasets/sft/test.jsonl"

RESULT_PATH = "evaluation/finetuned_results.jsonl"

METRICS_PATH = "evaluation/finetuned_metrics.json"

BASELINE_PATH = "evaluation/baseline_metrics.json"

# Device selection
device = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print("=" * 50)
print("FINE-TUNED MODEL EVALUATION")
print("=" * 50)

print("Device:", device)

# Load tokenizer
print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

# Load base model
print("Loading base model...")

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
    dtype=torch.float32
)

# Load trained LoRA adapter
print("Loading fine-tuned LoRA adapter...")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH,
    local_files_only=True,
    is_trainable=False
)

model = model.to(device)

model.eval()

print("Fine-tuned model loaded successfully!")

# Normalize text for exact-match comparison
def normalize(text):

    return " ".join(
        text.lower().strip().split()
    )


# Generate abbreviation expansion
def predict(messages):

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

    input_length = inputs["input_ids"].shape[1]

    generated_tokens = outputs[0][input_length:]

    prediction = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return prediction.strip()


# Load test dataset
with open(
    TEST_PATH,
    "r",
    encoding="utf-8"
) as file:

    records = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

total = len(records)

if total == 0:
    raise RuntimeError("Test dataset is empty")

correct = 0

results = []

print("\nTotal test examples:", total)

print("\nStarting evaluation...")

start_time = time.perf_counter()

for record in tqdm(
    records,
    desc="Evaluating"
):

    messages = record["messages"]

    # Ground truth answer
    expected = messages[-1]["content"]

    # Remove correct answer before inference
    input_messages = messages[:-1]

    prediction = predict(input_messages)

    is_correct = (
        normalize(prediction)
        == normalize(expected)
    )

    if is_correct:
        correct += 1

    results.append({
        "abstract_id": record.get("abstract_id"),
        "expected": expected,
        "prediction": prediction,
        "correct": is_correct
    })

elapsed = time.perf_counter() - start_time

incorrect = total - correct

accuracy = correct / total * 100

# Save individual predictions
with open(
    RESULT_PATH,
    "w",
    encoding="utf-8"
) as file:

    for result in results:

        file.write(
            json.dumps(
                result,
                ensure_ascii=False
            ) + "\n"
        )

# Evaluation metrics
metrics = {
    "model": "Qwen2.5-0.5B-Instruct + LoRA",
    "dataset": "MeDAL development test split",
    "total_examples": total,
    "correct": correct,
    "incorrect": incorrect,
    "exact_match_accuracy": round(accuracy, 2),
    "evaluation_time_seconds": round(elapsed, 2)
}

# Compare against baseline
if os.path.exists(BASELINE_PATH):

    with open(
        BASELINE_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        baseline = json.load(file)

    baseline_accuracy = baseline.get(
        "exact_match_accuracy"
    )

    if isinstance(baseline_accuracy, (int, float)):

        metrics["baseline_accuracy"] = baseline_accuracy

        metrics["improvement_percentage_points"] = round(
            accuracy - baseline_accuracy,
            2
        )

# Save metrics
with open(
    METRICS_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(metrics, file, indent=4)

# Print final report
print("\n" + "=" * 50)
print("FINE-TUNED EVALUATION RESULTS")
print("=" * 50)

print("Total examples:", total)

print("Correct predictions:", correct)

print("Incorrect predictions:", incorrect)

print(f"Exact-match accuracy: {accuracy:.2f}%")

print(
    "Evaluation time:",
    round(elapsed, 2),
    "seconds"
)

if "baseline_accuracy" in metrics:

    print(
        "Baseline accuracy:",
        metrics["baseline_accuracy"],
        "%"
    )

    print(
        "Improvement:",
        metrics["improvement_percentage_points"],
        "percentage points"
    )

print("\nResults saved to:", RESULT_PATH)

print("Metrics saved to:", METRICS_PATH)

print("\nEVALUATION COMPLETED!")
