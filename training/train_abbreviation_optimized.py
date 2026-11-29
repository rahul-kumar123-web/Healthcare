
import os

# Offline configuration
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import argparse
import time
import torch

from datasets import load_dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    TrainerCallback,
    set_seed
)

from peft import (
    LoraConfig,
    get_peft_model,
    TaskType
)

# Command-line arguments
parser = argparse.ArgumentParser()

parser.add_argument(
    "--benchmark",
    action="store_true"
)

parser.add_argument(
    "--resume",
    action="store_true"
)

args = parser.parse_args()

if args.benchmark and args.resume:
    raise ValueError(
        "Benchmark and resume cannot be combined"
    )

set_seed(42)

# Configuration
MODEL_PATH = "models/qwen2.5-0.5b"

OUTPUT_PATH = (
    "models/abbreviation-benchmark"
    if args.benchmark
    else "models/abbreviation-lora-optimized"
)

MAX_LENGTH = 512

# Device check
if not torch.backends.mps.is_available():
    raise RuntimeError("MPS is not available")

device = torch.device("mps")

print("=" * 50)
print("OPTIMIZED ABBREVIATION LORA TRAINING")
print("=" * 50)

print("Device:", device)

print(
    "Mode:",
    "Benchmark" if args.benchmark else "Full training"
)

# Load tokenizer
print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"

# Load base model
print("Loading base model in Float16...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
    dtype=torch.float16
)

model.config.use_cache = False

# LoRA configuration
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    bias="none"
)

model = get_peft_model(model, lora_config)

model = model.to(device)

model.print_trainable_parameters()

print("Base model dtype:", model.dtype)

# Load datasets
print("\nLoading datasets...")

dataset = load_dataset(
    "json",
    data_files={
        "train": "datasets/sft/train.jsonl",
        "validation": "datasets/sft/validation.jsonl"
    }
)

# Tokenization
def tokenize_example(example):

    messages = example["messages"]

    prompt = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True
    )

    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )

    prompt_ids = tokenizer(
        prompt,
        add_special_tokens=False
    )["input_ids"]

    full_ids = tokenizer(
        full_text,
        add_special_tokens=False
    )["input_ids"]

    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("Prompt token mismatch")

    if len(prompt_ids) >= len(full_ids):
        raise ValueError("Missing assistant tokens")

    labels = (
        [-100] * len(prompt_ids)
        + full_ids[len(prompt_ids):]
    )

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
        "length": len(full_ids)
    }


print("\nTokenizing datasets...")

tokenized = dataset.map(
    tokenize_example,
    remove_columns=dataset["train"].column_names
)

# Exclude long examples without truncation
tokenized = tokenized.filter(
    lambda example: example["length"] <= MAX_LENGTH
)

tokenized = tokenized.remove_columns(["length"])

print("Usable training examples:", len(tokenized["train"]))

print(
    "Usable validation examples:",
    len(tokenized["validation"])
)

# Dynamic padding
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    padding=True,
    label_pad_token_id=-100,
    return_tensors="pt"
)

# Monitor GPU memory and training loss
class MemoryMonitor(TrainerCallback):

    def on_log(
        self,
        args,
        state,
        control,
        logs=None,
        **kwargs
    ):

        logs = logs or {}

        loss = logs.get("loss")

        if loss is not None:

            if not torch.isfinite(
                torch.tensor(loss)
            ).item():

                raise RuntimeError(
                    "Non-finite training loss"
                )

        if "grad_norm" in logs:

            if not torch.isfinite(
                torch.tensor(logs["grad_norm"])
            ).item():

                raise RuntimeError(
                    "Non-finite gradient norm"
                )

        allocated = (
            torch.mps.current_allocated_memory()
            / 1024**3
        )

        driver = (
            torch.mps.driver_allocated_memory()
            / 1024**3
        )

        print(
            f"\nMPS Memory: "
            f"{allocated:.2f} GB allocated | "
            f"{driver:.2f} GB driver"
        )


# Training configuration
training_args = TrainingArguments(

    output_dir=OUTPUT_PATH,

    num_train_epochs=1,

    max_steps=5 if args.benchmark else -1,

    per_device_train_batch_size=1,

    per_device_eval_batch_size=1,

    gradient_accumulation_steps=8,

    learning_rate=2e-4,

    max_grad_norm=1.0,

    logging_steps=1 if args.benchmark else 5,

    logging_nan_inf_filter=False,

    eval_strategy=(
        "no" if args.benchmark else "epoch"
    ),

    save_strategy=(
        "no" if args.benchmark else "steps"
    ),

    save_steps=20,

    save_total_limit=2,

    gradient_checkpointing=True,

    gradient_checkpointing_kwargs={
        "use_reentrant": False
    },

    fp16=False,

    bf16=False,

    optim="adamw_torch",

    dataloader_pin_memory=False,

    dataloader_num_workers=0,

    prediction_loss_only=True,

    report_to="none",

    seed=42
)

# Create trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    data_collator=data_collator,
    callbacks=[MemoryMonitor()]
)

print("\nStarting training...")

start_time = time.perf_counter()

# Start or resume training
trainer.train(
    resume_from_checkpoint=True
    if args.resume
    else None
)

torch.mps.synchronize()

elapsed = time.perf_counter() - start_time

# Verify final adapter weights
for param in model.parameters():

    if param.requires_grad:

        if not torch.isfinite(param).all().item():

            raise RuntimeError(
                "Invalid adapter weights detected"
            )

print("\nTraining time:", round(elapsed, 2), "seconds")

if args.benchmark:

    print("\nBENCHMARK COMPLETED!")

    print(
        "Average time per optimizer step:",
        round(elapsed / 5, 2),
        "seconds"
    )

    print("Benchmark adapter will not be saved.")

else:

    print("\nSaving optimized LoRA adapter...")

    trainer.save_model(OUTPUT_PATH)

    tokenizer.save_pretrained(OUTPUT_PATH)

    trainer.save_state()

    print("\nFINE-TUNING COMPLETED!")

    print("LoRA adapter saved to:", OUTPUT_PATH)
