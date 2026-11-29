
import os

# Offline configuration
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import argparse
import math
import torch

from pathlib import Path

from datasets import load_dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    DataCollatorForSeq2Seq,
    set_seed
)

from peft import (
    LoraConfig,
    TaskType,
    get_peft_model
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
        "Cannot combine benchmark and resume"
    )

# Configuration
MODEL_PATH = "models/qwen2.5-0.5b"

TRAIN_PATH = "datasets/sft_v2/train.jsonl"

VALIDATION_PATH = (
    "datasets/sft_v2/validation.jsonl"
)

OUTPUT_PATH = (
    "models/abbreviation-benchmark-v2"
    if args.benchmark
    else "models/abbreviation-lora-v2"
)

MAX_LENGTH = 512

SEED = 42

set_seed(SEED)

if not torch.backends.mps.is_available():

    raise RuntimeError(
        "MPS device is not available"
    )

device = torch.device("mps")

# Prevent accidental overwrite
output_dir = Path(OUTPUT_PATH)

if not args.benchmark and not args.resume:

    if output_dir.exists() and any(
        output_dir.iterdir()
    ):

        raise RuntimeError(
            "Output directory is not empty. "
            "Use --resume for an interrupted run."
        )

print("=" * 50)
print("MEDAL V2 LORA TRAINING")
print("=" * 50)

print("Device:", device)

print(
    "Mode:",
    "Benchmark" if args.benchmark else "Full training"
)

print("Precision: Float16")

print("Maximum tokens:", MAX_LENGTH)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

if tokenizer.pad_token is None:

    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"

# Load fresh base model
print("\nLoading base model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
    dtype=torch.float16
)

model.config.use_cache = False

# LoRA configuration
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=[
        "q_proj",
        "v_proj"
    ],
    bias="none"
)

model = get_peft_model(
    model,
    lora_config
)

model = model.to(device)

print("\nTrainable parameters:")

model.print_trainable_parameters()

# Load train and validation only
print("\nLoading datasets...")

dataset = load_dataset(
    "json",
    data_files={
        "train": TRAIN_PATH,
        "validation": VALIDATION_PATH
    }
)

# Tokenization and answer-only masking
def tokenize_record(example):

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
        add_special_tokens=False,
        truncation=False
    )["input_ids"]

    full_ids = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=False
    )["input_ids"]

    if full_ids[:len(prompt_ids)] != prompt_ids:

        raise RuntimeError(
            "Prompt token alignment failed"
        )

    answer_ids = full_ids[len(prompt_ids):]

    if not answer_ids:

        raise RuntimeError(
            "Assistant answer is empty"
        )

    # Ignore system and user tokens in loss
    labels = (
        [-100] * len(prompt_ids)
        + answer_ids
    )

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
        "length": len(full_ids)
    }


print("\nTokenizing datasets...")

tokenized = dataset.map(
    tokenize_record,
    remove_columns=dataset["train"].column_names
)

# Filter long examples without truncation
tokenized = tokenized.filter(
    lambda example: example["length"] <= MAX_LENGTH
)

tokenized = tokenized.remove_columns(
    ["length"]
)

train_dataset = tokenized["train"]

validation_dataset = tokenized["validation"]

print("\nUsable training examples:", len(train_dataset))

print(
    "Usable validation examples:",
    len(validation_dataset)
)

assert len(train_dataset) == 4559

assert len(validation_dataset) == 576

# Dynamic padding
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    padding=True,
    label_pad_token_id=-100
)

# Monitor training loss and memory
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

        for key in [
            "loss",
            "grad_norm",
            "eval_loss"
        ]:

            if key in logs:

                if not math.isfinite(
                    float(logs[key])
                ):

                    raise RuntimeError(
                        f"Non-finite {key} detected"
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
            f"\nStep: {state.global_step} | "
            f"MPS allocated: {allocated:.2f} GiB | "
            f"Driver memory: {driver:.2f} GiB"
        )


# Training configuration
training_args = TrainingArguments(
    output_dir=OUTPUT_PATH,

    num_train_epochs=3,

    max_steps=10 if args.benchmark else -1,

    per_device_train_batch_size=1,

    per_device_eval_batch_size=1,

    gradient_accumulation_steps=8,

    learning_rate=2e-4,

    max_grad_norm=1.0,

    logging_steps=1 if args.benchmark else 10,

    logging_nan_inf_filter=False,

    eval_strategy=(
        "no" if args.benchmark else "steps"
    ),

    eval_steps=100,

    save_strategy=(
        "no" if args.benchmark else "steps"
    ),

    save_steps=100,

    save_total_limit=2,

    load_best_model_at_end=not args.benchmark,

    metric_for_best_model="eval_loss",

    greater_is_better=False,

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

    seed=SEED
)

# Initialize trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=validation_dataset,
    data_collator=data_collator,
    processing_class=tokenizer,
    callbacks=[
        MemoryMonitor()
    ]
)

print("\n" + "=" * 50)
print("STARTING TRAINING")
print("=" * 50)

# Start or resume training
trainer.train(
    resume_from_checkpoint=(
        True if args.resume else None
    )
)

# Verify trainable adapter weights
for name, parameter in model.named_parameters():

    if parameter.requires_grad:

        if not torch.isfinite(parameter).all().item():

            raise RuntimeError(
                f"Invalid adapter weights: {name}"
            )

print("\nAll trainable weights are finite.")

if args.benchmark:

    print("\nBENCHMARK COMPLETED!")

    print("No final model saved.")

else:

    # Evaluate selected model
    metrics = trainer.evaluate()

    trainer.log_metrics(
        "eval",
        metrics
    )

    trainer.save_metrics(
        "eval",
        metrics
    )

    # Save final selected adapter
    trainer.save_model(OUTPUT_PATH)

    tokenizer.save_pretrained(OUTPUT_PATH)

    trainer.save_state()

    print("\nV2 TRAINING COMPLETED!")

    print("Model saved to:", OUTPUT_PATH)

print("Final test dataset untouched.")
