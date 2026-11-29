
import os

# Offline training configuration
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import json
from pathlib import Path

import torch

from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    DataCollatorForSeq2Seq,
    set_seed
)

from peft import LoraConfig, get_peft_model


# Project configuration
ROOT = Path(__file__).resolve().parents[1]

BASE_MODEL = ROOT / "models/qwen2.5-0.5b"

DATASET_DIR = ROOT / "datasets/simplification_sft"

OUTPUT_DIR = ROOT / "models/simplification-lora"

MAX_LENGTH = 256
SEED = 42

set_seed(SEED)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

if DEVICE != "mps":
    raise RuntimeError("Apple MPS accelerator is unavailable.")

if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
    raise RuntimeError(
        "Output directory is not empty. "
        "Existing model will not be overwritten."
    )


print("=" * 60)
print("HEALTHCARE SLM - SIMPLIFICATION TRAINING")
print("=" * 60)

print("Device:", DEVICE)
print("Maximum token length:", MAX_LENGTH)
print("Training mode: Experimental academic prototype")
print("Clinical review: Pending")


# Load tokenizer
print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL,
    local_files_only=True
)

tokenizer.padding_side = "right"

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# Prepare training data
def prepare_dataset(split):

    path = DATASET_DIR / f"{split}.jsonl"

    with path.open("r", encoding="utf-8") as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    examples = []

    for record in records:

        messages = record["messages"]

        assert record["source"] == "synthetic"
        assert messages[-1]["role"] == "assistant"

        # Prompt without expected answer
        prompt = tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True
        )

        # Complete conversation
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

        if len(full_ids) > MAX_LENGTH:
            raise ValueError(
                f"Token limit exceeded: {record['id']}"
            )

        prompt_length = len(prompt_ids)

        if full_ids[:prompt_length] != prompt_ids:
            raise ValueError(
                f"Prompt mismatch: {record['id']}"
            )

        # Train only on assistant response
        labels = (
            [-100] * prompt_length
            + full_ids[prompt_length:]
        )

        if not any(label != -100 for label in labels):
            raise ValueError("Empty assistant response.")

        examples.append({
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels
        })

    print(f"{split}: {len(examples)} examples prepared")

    return Dataset.from_list(examples)


print("\nPreparing datasets...")

train_dataset = prepare_dataset("train")
validation_dataset = prepare_dataset("validation")

assert len(train_dataset) == 164
assert len(validation_dataset) == 22


# Load base model
print("\nLoading base model...")

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    dtype=torch.float16,
    local_files_only=True
)

model.config.use_cache = False


# LoRA configuration
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(
    model,
    lora_config
)

model = model.to(DEVICE)

model.print_trainable_parameters()


# Dynamic padding
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    padding=True,
    label_pad_token_id=-100,
    return_tensors="pt"
)


# Memory and numerical stability monitor
class MemoryMonitor(TrainerCallback):

    def on_log(
        self,
        args,
        state,
        control,
        logs=None,
        **kwargs
    ):

        import math

        logs = logs or {}

        for key in ["loss", "eval_loss", "grad_norm"]:

            if key in logs:

                if not math.isfinite(float(logs[key])):
                    raise RuntimeError(
                        f"Non-finite value detected: {key}"
                    )

        allocated = (
            torch.mps.current_allocated_memory()
            / (1024 ** 3)
        )

        driver = (
            torch.mps.driver_allocated_memory()
            / (1024 ** 3)
        )

        print(
            f"\nStep: {state.global_step} | "
            f"MPS allocated: {allocated:.2f} GiB | "
            f"Driver memory: {driver:.2f} GiB"
        )


# Training arguments
training_args = TrainingArguments(

    output_dir=str(OUTPUT_DIR),

    num_train_epochs=3,

    per_device_train_batch_size=1,

    per_device_eval_batch_size=1,

    gradient_accumulation_steps=4,

    learning_rate=2e-4,

    max_grad_norm=1.0,

    logging_steps=5,

    logging_nan_inf_filter=False,

    eval_strategy="epoch",

    save_strategy="epoch",

    save_total_limit=2,

    load_best_model_at_end=True,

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


# Trainer
trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=validation_dataset,

    processing_class=tokenizer,

    data_collator=data_collator,

    callbacks=[MemoryMonitor()]
)


# Start training
print("\nStarting bilingual simplification training...")

train_result = trainer.train()


# Verify trained weights
for name, parameter in model.named_parameters():

    if parameter.requires_grad:

        if not torch.isfinite(parameter).all().item():
            raise RuntimeError(
                f"Invalid model weights: {name}"
            )

print("\nAll trainable weights are finite.")


# Final validation evaluation
metrics = trainer.evaluate()

trainer.log_metrics("eval", metrics)
trainer.save_metrics("eval", metrics)

trainer.save_metrics(
    "train",
    train_result.metrics
)


# Save trained model
trainer.save_model(str(OUTPUT_DIR))

tokenizer.save_pretrained(str(OUTPUT_DIR))

trainer.save_state()


# Save experimental status
metadata = {
    "model": "Qwen2.5-0.5B-Instruct + Simplification LoRA",
    "languages": ["English", "Hindi"],
    "training_examples": 164,
    "validation_examples": 22,
    "dataset_source": "synthetic",
    "clinical_review": "pending",
    "deployment_status": "research_prototype",
    "device": DEVICE,
    "max_length": MAX_LENGTH
}

with (OUTPUT_DIR / "experiment_metadata.json").open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(metadata, file, indent=4)


print("\n" + "=" * 60)
print("SIMPLIFICATION TRAINING COMPLETED!")
print("=" * 60)

print("Model saved to:", OUTPUT_DIR)
print("Languages: English and Hindi")
print("Final test dataset untouched.")
print("Clinical validation is still required.")
