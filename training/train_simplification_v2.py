
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import torch

from pathlib import Path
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


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models/qwen2.5-1.5b"

DATA_PATH = ROOT / "datasets/simplification_sft_v2"

OUTPUT_PATH = ROOT / "models/simplification-lora-v2"

BENCHMARK_PATH = (
    ROOT / "evaluation/simplification_memory_benchmark_v2.json"
)

REPORT_PATH = (
    ROOT / "evaluation/simplification_training_v2_report.json"
)

MAX_LENGTH = 256
EPOCHS = 2
BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 8
LEARNING_RATE = 2e-4

set_seed(42)

print("=" * 60)
print("HEALTHCARE SLM - SIMPLIFICATION V2")
print("=" * 60)


# ==========================================
# 2. VERIFY BENCHMARK
# ==========================================

with BENCHMARK_PATH.open("r") as file:
    benchmark = json.load(file)

if benchmark["benchmark_status"] != "passed":
    raise RuntimeError("GPU benchmark has not passed.")

if benchmark["precision"] != "float32":
    raise RuntimeError("Benchmark precision mismatch.")

if benchmark["max_sequence_length"] != MAX_LENGTH:
    raise RuntimeError("Sequence length mismatch.")

if not torch.backends.mps.is_available():
    raise RuntimeError("Apple MPS is unavailable.")

if OUTPUT_PATH.exists() and any(OUTPUT_PATH.iterdir()):
    raise RuntimeError(
        "Output directory is not empty. "
        "Existing checkpoints will not be overwritten."
    )

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

print("GPU benchmark: PASSED")
print("Device: Apple MPS")
print("Precision: Float32")


# ==========================================
# 3. LOAD TOKENIZER
# ==========================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"


# ==========================================
# 4. LOAD BASE MODEL
# ==========================================

print("\nLoading Qwen 2.5 1.5B...")

model = AutoModelForCausalLM.from_pretrained(
    str(MODEL_PATH),
    dtype=torch.float32,
    local_files_only=True,
    attn_implementation="eager"
)

model.config.use_cache = False

model = model.to("mps")


# ==========================================
# 5. CONFIGURE LORA
# ==========================================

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

model.enable_input_require_grads()

model.print_trainable_parameters()


# ==========================================
# 6. LOAD DATASETS
# ==========================================

def load_jsonl(path):

    with path.open("r", encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


train_records = load_jsonl(
    DATA_PATH / "train.jsonl"
)

validation_records = load_jsonl(
    DATA_PATH / "validation.jsonl"
)

assert len(train_records) == 1382
assert len(validation_records) == 192

print("\nTraining examples:", len(train_records))
print("Validation examples:", len(validation_records))

# Verify group separation

train_groups = {
    row["consolidated_group"]
    for row in train_records
}

validation_groups = {
    row["consolidated_group"]
    for row in validation_records
}

assert not train_groups.intersection(validation_groups)

print("Train-validation group overlap: 0")


# ==========================================
# 7. TOKENIZATION AND PROMPT MASKING
# ==========================================

def prepare_dataset(records):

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
                f"Sequence too long: {row['id']}"
            )

        if full_ids[:len(prompt_ids)] != prompt_ids:

            raise RuntimeError(
                f"Prompt masking error: {row['id']}"
            )

        if len(full_ids) <= len(prompt_ids):

            raise RuntimeError(
                f"Empty assistant target: {row['id']}"
            )

        labels = (
            [-100] * len(prompt_ids)
            + full_ids[len(prompt_ids):]
        )

        prepared.append({
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels
        })

    return Dataset.from_list(prepared)


print("\nPreparing training dataset...")

train_dataset = prepare_dataset(train_records)

print("Preparing validation dataset...")

validation_dataset = prepare_dataset(
    validation_records
)

print("Dataset preparation completed.")
print("Prompt masking: PASSED")


# ==========================================
# 8. DATA COLLATOR
# ==========================================

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    padding=True,
    label_pad_token_id=-100,
    return_tensors="pt"
)


# ==========================================
# 9. MEMORY MONITORING
# ==========================================

class MemoryMonitorCallback(TrainerCallback):

    def on_log(
        self,
        args,
        state,
        control,
        logs=None,
        **kwargs
    ):

        if logs and "loss" in logs:

            torch.mps.synchronize()

            allocated = (
                torch.mps.current_allocated_memory()
                / 1024**3
            )

            driver = (
                torch.mps.driver_allocated_memory()
                / 1024**3
            )

            print(
                f"\nMPS allocated: {allocated:.2f} GiB"
            )

            print(
                f"MPS driver memory: {driver:.2f} GiB"
            )


# ==========================================
# 10. TRAINING CONFIGURATION
# ==========================================

training_args = TrainingArguments(

    output_dir=str(OUTPUT_PATH),

    num_train_epochs=EPOCHS,

    per_device_train_batch_size=BATCH_SIZE,

    per_device_eval_batch_size=1,

    gradient_accumulation_steps=GRADIENT_ACCUMULATION,

    learning_rate=LEARNING_RATE,

    optim="adamw_torch",

    lr_scheduler_type="linear",

    warmup_steps=11,

    weight_decay=0.01,

    max_grad_norm=1.0,

    fp16=False,

    bf16=False,

    gradient_checkpointing=True,

    gradient_checkpointing_kwargs={
        "use_reentrant": False
    },

    logging_steps=10,

    logging_nan_inf_filter=False,

    eval_strategy="epoch",

    save_strategy="epoch",

    save_total_limit=2,

    load_best_model_at_end=True,

    metric_for_best_model="eval_loss",

    greater_is_better=False,

    prediction_loss_only=True,

    eval_accumulation_steps=1,

    dataloader_num_workers=0,

    dataloader_pin_memory=False,

    report_to="none",

    seed=42
)


# ==========================================
# 11. CREATE TRAINER
# ==========================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=validation_dataset,

    processing_class=tokenizer,

    data_collator=data_collator,

    callbacks=[
        MemoryMonitorCallback()
    ]
)


# ==========================================
# 12. START TRAINING
# ==========================================

print("\n" + "=" * 60)
print("STARTING SIMPLIFICATION V2 TRAINING")
print("=" * 60)

print("Model: Qwen2.5-1.5B-Instruct")
print("Method: LoRA")
print("Precision: Float32")
print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Gradient accumulation:", GRADIENT_ACCUMULATION)
print("Maximum sequence length:", MAX_LENGTH)
print("Test dataset used: No")

train_result = trainer.train()


# ==========================================
# 13. SAVE BEST MODEL
# ==========================================

print("\nSaving best LoRA adapter...")

trainer.save_model(str(OUTPUT_PATH))

tokenizer.save_pretrained(
    str(OUTPUT_PATH)
)

trainer.save_state()


# ==========================================
# 14. FINAL VALIDATION
# ==========================================

print("\nEvaluating best model...")

validation_metrics = trainer.evaluate()


# ==========================================
# 15. SAVE TRAINING REPORT
# ==========================================

report = {

    "model": "Qwen2.5-1.5B-Instruct",

    "training_method": "LoRA",

    "device": "mps",

    "precision": "float32",

    "epochs": EPOCHS,

    "lora_rank": 8,

    "lora_alpha": 16,

    "max_sequence_length": MAX_LENGTH,

    "batch_size": BATCH_SIZE,

    "gradient_accumulation": GRADIENT_ACCUMULATION,

    "learning_rate": LEARNING_RATE,

    "training_examples": len(train_dataset),

    "validation_examples": len(validation_dataset),

    "training_metrics": train_result.metrics,

    "validation_metrics": validation_metrics,

    "best_checkpoint": trainer.state.best_model_checkpoint,

    "best_validation_loss": trainer.state.best_metric,

    "global_steps": trainer.state.global_step,

    "test_dataset_used": False,

    "clinical_review": "pending",

    "training_status": "completed"
}

with REPORT_PATH.open("w", encoding="utf-8") as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )


# ==========================================
# 16. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("SIMPLIFICATION V2 TRAINING COMPLETED")
print("=" * 60)

print("Training loss:", train_result.training_loss)

print(
    "Best validation loss:",
    trainer.state.best_metric
)

print(
    "Best checkpoint:",
    trainer.state.best_model_checkpoint
)

print(
    "Total optimizer steps:",
    trainer.state.global_step
)

print("Model saved:", OUTPUT_PATH)

print("Report saved:", REPORT_PATH)

print("Clinical review: Pending")

print("Test dataset used: No")

print("\nTRAINING COMPLETED SUCCESSFULLY")
