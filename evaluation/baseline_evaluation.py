
import os
import json

# Enable offline mode
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = "models/qwen2.5-0.5b"
test_file = "datasets/sft/test.jsonl"
output_file = "evaluation/baseline_results.jsonl"

# Select device
device = "mps" if torch.backends.mps.is_available() else "cpu"

print("Using device:", device)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    local_files_only=True
)

# Load model
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    local_files_only=True
)

model = model.to(device)
model.eval()

print("Model loaded successfully!")

# Load test dataset
with open(test_file, "r", encoding="utf-8") as file:
    test_data = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

print("Total test examples:", len(test_data))


# Normalize answers
def normalize(text):
    return " ".join(text.lower().strip().split())


# Generate prediction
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

    generated_tokens = outputs[
        0, inputs["input_ids"].shape[1]:
    ]

    prediction = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return prediction.strip()


correct = 0
total = len(test_data)

print("\nStarting baseline evaluation...\n")

with open(output_file, "w", encoding="utf-8") as file:

    for example in tqdm(test_data):

        # Remove expected answer from model input
        messages = example["messages"][:-1]

        expected = example["messages"][-1]["content"]

        prediction = predict(messages)

        is_correct = (
            normalize(prediction) == normalize(expected)
        )

        if is_correct:
            correct += 1

        result = {
            "abstract_id": example["abstract_id"],
            "expected": expected,
            "prediction": prediction,
            "correct": is_correct
        }

        file.write(
            json.dumps(result, ensure_ascii=False) + "\n"
        )

accuracy = (correct / total) * 100 if total else 0

print("\nBaseline evaluation completed!")
print("Total examples:", total)
print("Correct predictions:", correct)
print("Incorrect predictions:", total - correct)
print(f"Exact-match accuracy: {accuracy:.2f}%")
print("Results saved to:", output_file)

# Save evaluation summary
summary = {
    "model": "Qwen2.5-0.5B-Instruct",
    "dataset": "MeDAL development test split",
    "total_examples": total,
    "correct_predictions": correct,
    "incorrect_predictions": total - correct,
    "exact_match_accuracy": accuracy
}

with open(
    "evaluation/baseline_metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

print("Metrics saved successfully!")
