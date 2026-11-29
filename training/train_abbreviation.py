
import os
import json

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch

from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)

from peft import (
    LoraConfig,
    get_peft_model,
    TaskType
)

MODEL_PATH = "models/qwen2.5-0.5b"
OUTPUT_PATH = "models/abbreviation-lora"

MAX_LENGTH = 1024

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print("Using device:", device)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"

# Load base model
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
    dtype=torch.float32
)

model.config.use_cache = False

print("Base model loaded successfully!")

# LoRA configuration
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=[
        "q_proj",
        "v_proj"
    ],
    bias="none"
)

# Attach LoRA adapters
model = get_peft_model(model, lora_config)

model = model.to(device)

print("\nModel parameter details:")
model.print_trainable_parameters()


# Load JSONL dataset
def load_jsonl(path):

    with open(path, "r", encoding="utf-8") as file:

        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    return Dataset.from_list(records)


train_dataset = load_jsonl(
    "datasets/sft/train.jsonl"
)

validation_dataset = load_jsonl(
    "datasets/sft/validation.jsonl"
)

print("\nTraining examples:", len(train_dataset))
print("Validation examples:", len(validation_dataset))


# Tokenize training examples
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

    prompt_length = len(prompt_ids)

    if full_ids[:prompt_length] != prompt_ids:
        raise ValueError("Prompt token mismatch")

    answer_ids = full_ids[prompt_length:]

    # Ignore system and user tokens in training loss
    labels = (
        [-100] * prompt_length
        + answer_ids
    )

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
        "length": len(full_ids)
    }


print("\nTokenizing datasets...")

train_dataset = train_dataset.map(
    tokenize_example,
    remove_columns=train_dataset.column_names
)

validation_dataset = validation_dataset.map(
    tokenize_example,
    remove_columns=validation_dataset.column_names
)

# Skip oversized examples rather than cutting answers
train_dataset = train_dataset.filter(
    lambda x: x["length"] <= MAX_LENGTH
)

validation_dataset = validation_dataset.filter(
    lambda x: x["length"] <= MAX_LENGTH
)

train_dataset = train_dataset.remove_columns(
    ["length"]
)

validation_dataset = validation_dataset.remove_columns(
    ["length"]
)

print("Usable training examples:", len(train_dataset))
print("Usable validation examples:", len(validation_dataset))

if not len(train_dataset) or not len(validation_dataset):
    raise ValueError("Dataset is empty after filtering")


# Dynamic padding
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    padding=True,
    label_pad_token_id=-100
)


# Training configuration
training_args = TrainingArguments(
    output_dir=OUTPUT_PATH,

    num_train_epochs=3,

    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,

    gradient_accumulation_steps=8,

    learning_rate=2e-4,

    logging_steps=10,

    eval_strategy="epoch",
    save_strategy="epoch",

    save_total_limit=2,

    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,

    fp16=False,
    bf16=False,

    optim="adamw_torch",

    dataloader_pin_memory=False,

    prediction_loss_only=True,

    report_to="none",

    seed=42
)


# Create Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=validation_dataset,
    data_collator=data_collator
)

print("\nStarting LoRA fine-tuning...\n")

trainer.train()

# Save trained LoRA adapter
trainer.save_model(OUTPUT_PATH)

tokenizer.save_pretrained(OUTPUT_PATH)

trainer.save_state()

print("\nFine-tuning completed successfully!")
print("LoRA adapter saved to:", OUTPUT_PATH)
