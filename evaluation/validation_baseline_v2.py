
import os

# Offline configuration
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import json
import time
import gc
import torch

from tqdm import tqdm

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

from peft import PeftModel

# Configuration
MODEL_PATH = "models/qwen2.5-0.5b"

V1_ADAPTER_PATH = (
    "models/abbreviation-lora-optimized"
)

VALIDATION_PATH = (
    "datasets/sft_v2/validation.jsonl"
)

REPORT_PATH = (
    "evaluation/validation_baseline_v2_metrics.json"
)

device = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print("=" * 50)
print("V2 VALIDATION BASELINE EVALUATION")
print("=" * 50)

print("Device:", device)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

# Load validation dataset
with open(
    VALIDATION_PATH,
    "r",
    encoding="utf-8"
) as file:

    records = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

if not records:
    raise RuntimeError("Validation dataset is empty")

print("Validation examples:", len(records))


# Normalize predictions
def normalize(text):

    return " ".join(
        text.lower().strip().split()
    )


# Generate prediction
def predict(model, messages):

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


# Evaluate a model
def evaluate_model(model_name, adapter_path=None):

    print("\n" + "=" * 50)
    print("Evaluating:", model_name)
    print("=" * 50)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        dtype=torch.float32
    )

    # Load adapter if provided
    if adapter_path is not None:

        print("Loading LoRA adapter...")

        model = PeftModel.from_pretrained(
            model,
            adapter_path,
            local_files_only=True,
            is_trainable=False
        )

    model = model.to(device)

    model.eval()

    correct = 0

    results = []

    start_time = time.perf_counter()

    for record in tqdm(
        records,
        desc=model_name
    ):

        messages = record["messages"]

        expected = messages[-1]["content"]

        prediction = predict(
            model,
            messages[:-1]
        )

        is_correct = (
            normalize(prediction)
            == normalize(expected)
        )

        if is_correct:
            correct += 1

        results.append({
            "abstract_id": record["abstract_id"],
            "expected": expected,
            "prediction": prediction,
            "correct": is_correct
        })

    elapsed = time.perf_counter() - start_time

    total = len(records)

    accuracy = correct / total * 100

    metrics = {
        "model": model_name,
        "dataset": "MeDAL V2 validation split",
        "total_examples": total,
        "correct": correct,
        "incorrect": total - correct,
        "exact_match_accuracy": round(accuracy, 2),
        "evaluation_time_seconds": round(elapsed, 2)
    }

    result_path = (
        f"evaluation/{model_name}_v2_validation.jsonl"
    )

    with open(
        result_path,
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

    print("\nCorrect predictions:", correct)

    print("Incorrect predictions:", total - correct)

    print(f"Exact-match accuracy: {accuracy:.2f}%")

    print(
        "Evaluation time:",
        round(elapsed, 2),
        "seconds"
    )

    print("Results saved to:", result_path)

    # Release model memory
    del model

    gc.collect()

    if device.type == "mps":

        torch.mps.synchronize()

        torch.mps.empty_cache()

    return metrics


# Evaluate original base model
base_metrics = evaluate_model(
    "base_model"
)

# Evaluate V1 fine-tuned model
v1_metrics = evaluate_model(
    "finetuned_v1",
    adapter_path=V1_ADAPTER_PATH
)

improvement = (
    v1_metrics["exact_match_accuracy"]
    - base_metrics["exact_match_accuracy"]
)

# Prepare comparison report
report = {
    "dataset": "MeDAL V2 validation split",
    "total_examples": len(records),
    "base_model": base_metrics,
    "finetuned_v1": v1_metrics,
    "improvement_percentage_points": round(
        improvement, 2
    )
}

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )

print("\n" + "=" * 50)
print("FINAL VALIDATION COMPARISON")
print("=" * 50)

print("Total examples:", len(records))

print(
    "Base model accuracy:",
    base_metrics["exact_match_accuracy"],
    "%"
)

print(
    "V1 fine-tuned accuracy:",
    v1_metrics["exact_match_accuracy"],
    "%"
)

print(
    "Improvement:",
    round(improvement, 2),
    "percentage points"
)

print("\nReport saved to:", REPORT_PATH)

print("Final test dataset untouched.")

print("\nVALIDATION EVALUATION COMPLETED!")
