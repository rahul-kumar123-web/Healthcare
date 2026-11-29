
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import json
import time
import gc
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


ROOT = Path(__file__).resolve().parents[1]

BASE_MODEL = ROOT / "models/qwen2.5-0.5b"

TEST_DATASET = ROOT / "datasets/sft_v2/test.jsonl"

OUTPUT_DIR = ROOT / "evaluation"

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

MODELS = [
    {
        "name": "Base Model",
        "key": "base",
        "adapter": None
    },
    {
        "name": "LoRA V1",
        "key": "v1",
        "adapter": ROOT / "models/abbreviation-lora-optimized"
    },
    {
        "name": "LoRA V2",
        "key": "v2",
        "adapter": ROOT / "models/abbreviation-lora-v2"
    }
]


def normalize(text):
    return " ".join(text.lower().strip().split())


def clear_memory():
    gc.collect()

    if DEVICE == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()


def evaluate_model(config, tokenizer, dataset):

    print("\n" + "=" * 60)
    print("Evaluating:", config["name"])
    print("=" * 60)

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
        local_files_only=True
    )

    if config["adapter"] is not None:
        model = PeftModel.from_pretrained(
            model,
            config["adapter"],
            local_files_only=True,
            is_trainable=False
        )

    model = model.to(DEVICE)
    model.eval()

    correct = 0
    results = []

    start_time = time.perf_counter()

    for index, record in enumerate(
        tqdm(dataset, desc=config["name"])
    ):

        messages = record["messages"]

        assert messages[-1]["role"] == "assistant"

        expected = messages[-1]["content"]

        prompt = tokenizer.apply_chat_template(
            messages[:-1],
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

        generated = outputs[
            0, inputs["input_ids"].shape[1]:
        ]

        prediction = tokenizer.decode(
            generated,
            skip_special_tokens=True
        ).strip()

        is_correct = (
            normalize(prediction) == normalize(expected)
        )

        correct += int(is_correct)

        results.append({
            "example_index": index,
            "abstract_id": record.get("abstract_id"),
            "expected": expected,
            "prediction": prediction,
            "correct": is_correct
        })

        del inputs, outputs, generated

    if DEVICE == "mps":
        torch.mps.synchronize()

    elapsed = time.perf_counter() - start_time

    total = len(dataset)
    accuracy = correct / total * 100

    metrics = {
        "model": config["name"],
        "dataset": "MeDAL V2 development test split",
        "total_examples": total,
        "correct_predictions": correct,
        "incorrect_predictions": total - correct,
        "exact_match_accuracy": round(accuracy, 4),
        "evaluation_time_seconds": round(elapsed, 2),
        "device": DEVICE
    }

    result_path = OUTPUT_DIR / (
        f"final_test_{config['key']}_results.jsonl"
    )

    with result_path.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

    print("\nCorrect:", correct)
    print("Incorrect:", total - correct)
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Time: {elapsed:.2f} seconds")

    del model
    clear_memory()

    return metrics


def main():

    print("=" * 60)
    print("HEALTHCARE SLM - FINAL TEST EVALUATION")
    print("=" * 60)

    print("Device:", DEVICE)

    metrics_path = OUTPUT_DIR / "final_test_metrics.json"

    existing_outputs = [metrics_path]

    for config in MODELS:
        existing_outputs.append(
            OUTPUT_DIR /
            f"final_test_{config['key']}_results.jsonl"
        )

    if any(path.exists() for path in existing_outputs):
        raise SystemExit(
            "Existing test results found. "
            "Do not overwrite final test results."
        )

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        local_files_only=True
    )

    with TEST_DATASET.open("r", encoding="utf-8") as file:
        dataset = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    assert len(dataset) == 590, "Unexpected test size."

    print("Test examples:", len(dataset))
    print("Models to evaluate:", len(MODELS))
    print("Total predictions:", len(dataset) * len(MODELS))

    all_metrics = []

    for config in MODELS:
        metrics = evaluate_model(
            config,
            tokenizer,
            dataset
        )

        all_metrics.append(metrics)

    base = all_metrics[0]["exact_match_accuracy"]
    v1 = all_metrics[1]["exact_match_accuracy"]
    v2 = all_metrics[2]["exact_match_accuracy"]

    report = {
        "dataset": "MeDAL V2 development test split",
        "total_examples_per_model": len(dataset),
        "metric": "Normalized exact-match accuracy",
        "models": all_metrics,
        "improvement_percentage_points": {
            "v1_over_base": round(v1 - base, 4),
            "v2_over_base": round(v2 - base, 4),
            "v2_over_v1": round(v2 - v1, 4)
        },
        "clinical_validation": "Pending"
    }

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 60)
    print("FINAL TEST EVALUATION COMPLETED")
    print("=" * 60)

    for metrics in all_metrics:
        print(
            f"{metrics['model']}: "
            f"{metrics['exact_match_accuracy']:.2f}%"
        )

    print(f"\nV2 improvement over Base: {v2-base:+.2f} pp")
    print(f"V2 improvement over V1: {v2-v1:+.2f} pp")

    print("\nMetrics saved to:", metrics_path)
    print("Clinical validation is still required.")


if __name__ == "__main__":
    main()
