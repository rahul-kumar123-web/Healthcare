
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import json
import time
import torch

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models/qwen2.5-1.5b"

DATA_PATH = (
    ROOT / "datasets/simplification_sft_v2/train.jsonl"
)

TOKEN_REPORT = (
    ROOT / "evaluation/simplification_token_length_v2.json"
)

REPORT_PATH = (
    ROOT / "evaluation/simplification_memory_benchmark_v2.json"
)

BENCHMARK_STEPS = 5
GRADIENT_ACCUMULATION = 8
LEARNING_RATE = 2e-4

torch.manual_seed(42)


def memory_stats():

    torch.mps.synchronize()

    return {
        "allocated_gib": round(
            torch.mps.current_allocated_memory() / 1024**3,
            3
        ),
        "driver_gib": round(
            torch.mps.driver_allocated_memory() / 1024**3,
            3
        ),
        "recommended_gib": round(
            torch.mps.recommended_max_memory() / 1024**3,
            3
        )
    }


def print_memory(stage):

    stats = memory_stats()

    print(f"\nMemory after {stage}:")

    for key, value in stats.items():

        print(f"  {key}: {value}")

    return stats


print("=" * 60)
print("QWEN 1.5B LORA MEMORY BENCHMARK")
print("=" * 60)


# 1. Check Apple GPU

if not torch.backends.mps.is_available():

    raise RuntimeError("Apple MPS is unavailable.")

device = torch.device("mps")

print("\nDevice:", device)
print("PyTorch version:", torch.__version__)


# 2. Load token analysis report

with TOKEN_REPORT.open("r", encoding="utf-8") as file:

    token_report = json.load(file)

MAX_LENGTH = token_report["recommended_max_seq_length"]

if MAX_LENGTH is None:

    raise RuntimeError("Sequence length is not available.")

if token_report["prompt_masking_errors"] != 0:

    raise RuntimeError("Prompt masking validation failed.")

print("Maximum sequence length:", MAX_LENGTH)

initial_memory = print_memory("initialization")


# 3. Load local tokenizer

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

if tokenizer.pad_token is None:

    tokenizer.pad_token = tokenizer.eos_token


# 4. Load local model

print("\nLoading Qwen 2.5 1.5B model...")

model = AutoModelForCausalLM.from_pretrained(
    str(MODEL_PATH),
    dtype=torch.float32,
    local_files_only=True,
    attn_implementation="eager"
)

model = model.to(device)

model.config.use_cache = False

model_memory = print_memory("model loading")


# 5. Configure LoRA

print("\nConfiguring LoRA...")

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=[
        "q_proj",
        "v_proj"
    ],
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(
    model,
    lora_config
)

model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={
        "use_reentrant": False
    }
)

model.enable_input_require_grads()

model.train()

model.print_trainable_parameters()

lora_memory = print_memory("LoRA configuration")


# 6. Load training examples

with DATA_PATH.open("r", encoding="utf-8") as file:

    records = [
        json.loads(line)
        for line in file
        if line.strip()
    ]


# 7. Prepare tokenized examples

prepared = []

for row in records:

    messages = row["messages"]

    full_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=False
    )

    prompt_ids = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False
    )

    if len(full_ids) > MAX_LENGTH:

        raise RuntimeError(
            f"Sequence exceeds limit: {row['id']}"
        )

    if full_ids[:len(prompt_ids)] != prompt_ids:

        raise RuntimeError(
            f"Prompt masking failed: {row['id']}"
        )

    labels = (
        [-100] * len(prompt_ids)
        + full_ids[len(prompt_ids):]
    )

    prepared.append({
        "id": row["id"],
        "language": row["language"],
        "input_ids": full_ids,
        "labels": labels,
        "length": len(full_ids)
    })


# Select longest examples for a demanding benchmark

prepared.sort(
    key=lambda row: row["length"],
    reverse=True
)

required_examples = (
    BENCHMARK_STEPS * GRADIENT_ACCUMULATION
)

samples = prepared[:required_examples]

assert len(samples) == required_examples

print("\nTraining examples available:", len(records))

print("Benchmark examples:", len(samples))

print("Longest sequence:", samples[0]["length"])


# 8. Configure optimizer

optimizer = torch.optim.AdamW(
    [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ],
    lr=LEARNING_RATE,
    foreach=False
)

optimizer.zero_grad(set_to_none=True)


# 9. Run benchmark

results = []

peak_driver_memory = lora_memory["driver_gib"]

benchmark_start = time.perf_counter()

print("\nStarting benchmark...")
print("Optimizer steps:", BENCHMARK_STEPS)
print("Gradient accumulation:", GRADIENT_ACCUMULATION)

for step in range(BENCHMARK_STEPS):

    torch.mps.synchronize()

    step_start = time.perf_counter()

    total_loss = 0.0

    for micro_step in range(GRADIENT_ACCUMULATION):

        index = (
            step * GRADIENT_ACCUMULATION
            + micro_step
        )

        sample = samples[index]

        input_ids = torch.tensor(
            [sample["input_ids"]],
            dtype=torch.long,
            device=device
        )

        labels = torch.tensor(
            [sample["labels"]],
            dtype=torch.long,
            device=device
        )

        attention_mask = torch.ones_like(
            input_ids
        )

        # Forward pass

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        raw_loss = outputs.loss

        if not torch.isfinite(raw_loss).item():

            raise RuntimeError("Non-finite loss detected.")

        total_loss += raw_loss.item()

        loss = raw_loss / GRADIENT_ACCUMULATION

        # Backward pass

        loss.backward()

        stats = memory_stats()

        peak_driver_memory = max(
            peak_driver_memory,
            stats["driver_gib"]
        )

        del outputs
        del raw_loss
        del loss
        del input_ids
        del labels
        del attention_mask

    # Gradient clipping

    gradient_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0,
        error_if_nonfinite=True
    )

    # Optimizer update

    optimizer.step()

    optimizer.zero_grad(set_to_none=True)

    torch.mps.synchronize()

    elapsed = time.perf_counter() - step_start

    average_loss = (
        total_loss / GRADIENT_ACCUMULATION
    )

    stats = memory_stats()

    peak_driver_memory = max(
        peak_driver_memory,
        stats["driver_gib"]
    )

    result = {
        "step": step + 1,
        "loss": round(average_loss, 6),
        "seconds": round(elapsed, 3),
        "gradient_norm": float(gradient_norm.item()),
        "memory": stats
    }

    results.append(result)

    print(
        f"\nStep {step + 1}/{BENCHMARK_STEPS}"
    )

    print("Loss:", round(average_loss, 6))
    print("Time:", round(elapsed, 2), "seconds")

    print(
        "MPS allocated:",
        stats["allocated_gib"],
        "GiB"
    )

    print(
        "MPS driver memory:",
        stats["driver_gib"],
        "GiB"
    )


# 10. Calculate estimated training time

total_time = time.perf_counter() - benchmark_start

average_step_time = total_time / BENCHMARK_STEPS

steps_per_epoch = (
    len(records) + GRADIENT_ACCUMULATION - 1
) // GRADIENT_ACCUMULATION

estimated_hours = (
    steps_per_epoch
    * 2
    * average_step_time
    / 3600
)


# 11. Save benchmark report

report = {
    "model": "Qwen2.5-1.5B-Instruct",
    "device": "mps",
    "precision": "float32",
    "max_sequence_length": MAX_LENGTH,
    "lora_rank": 8,
    "lora_alpha": 16,
    "batch_size": 1,
    "gradient_accumulation": GRADIENT_ACCUMULATION,
    "benchmark_steps": BENCHMARK_STEPS,
    "benchmark_examples": len(samples),
    "initial_memory": initial_memory,
    "model_memory": model_memory,
    "lora_memory": lora_memory,
    "peak_sampled_driver_memory_gib": peak_driver_memory,
    "average_step_seconds": round(
        average_step_time, 3
    ),
    "estimated_two_epoch_hours": round(
        estimated_hours, 2
    ),
    "step_results": results,
    "benchmark_status": "passed",
    "model_weights_saved": False,
    "test_dataset_used": False,
    "clinical_review": "pending"
}

with REPORT_PATH.open("w", encoding="utf-8") as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )


# 12. Final summary

print("\n" + "=" * 60)
print("FINAL BENCHMARK SUMMARY")
print("=" * 60)

print("Completed optimizer steps:", BENCHMARK_STEPS)

print("Processed examples:", len(samples))

print(
    "Peak sampled MPS driver memory:",
    peak_driver_memory,
    "GiB"
)

print(
    "Average step time:",
    round(average_step_time, 2),
    "seconds"
)

print(
    "Estimated steps per epoch:",
    steps_per_epoch
)

print(
    "Estimated training time for 2 epochs:",
    round(estimated_hours, 2),
    "hours"
)

print("\nModel weights saved: No")
print("Test dataset used: No")

print("Report saved to:", REPORT_PATH)

print("\nGPU BENCHMARK PASSED")
