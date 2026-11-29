
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import time
import json

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

from peft import (
    LoraConfig,
    get_peft_model,
    TaskType
)

MODEL_PATH = "models/qwen2.5-0.5b"

if not torch.backends.mps.is_available():
    raise RuntimeError("MPS is not available")

device = torch.device("mps")

print("Device:", device)
print("PyTorch version:", torch.__version__)
print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

print("Loading model in Float16...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
    dtype=torch.float16
)

model.config.use_cache = False

print("Base model loaded successfully!")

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

model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={
        "use_reentrant": False
    }
)

model = model.to(device)

model.train()

model.print_trainable_parameters()

print("Base model dtype:", model.dtype)

# Select one training example close to 512 tokens
selected = None
selected_length = 0

with open(
    "datasets/sft/train.jsonl",
    "r",
    encoding="utf-8"
) as file:

    for line in file:

        record = json.loads(line)

        prompt = tokenizer.apply_chat_template(
            record["messages"][:-1],
            tokenize=False,
            add_generation_prompt=True
        )

        full_text = tokenizer.apply_chat_template(
            record["messages"],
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
            continue

        if len(prompt_ids) >= len(full_ids):
            continue

        if selected_length < len(full_ids) <= 512:

            selected = {
                "input_ids": full_ids,
                "labels": (
                    [-100] * len(prompt_ids)
                    + full_ids[len(prompt_ids):]
                )
            }

            selected_length = len(full_ids)

if selected is None:
    raise RuntimeError("No suitable example found")

input_ids = torch.tensor(
    [selected["input_ids"]],
    device=device
)

labels = torch.tensor(
    [selected["labels"]],
    device=device
)

attention_mask = torch.ones_like(input_ids)

print("\nInput tokens:", selected_length)

optimizer = torch.optim.AdamW(
    filter(
        lambda p: p.requires_grad,
        model.parameters()
    ),
    lr=2e-4
)

# Synchronize before measuring time
torch.mps.synchronize()

start = time.perf_counter()

print("\nTesting forward pass...")

outputs = model(
    input_ids=input_ids,
    attention_mask=attention_mask,
    labels=labels
)

loss = outputs.loss

torch.mps.synchronize()

print("Loss:", loss.item())

if not torch.isfinite(loss).item():
    raise RuntimeError("Loss is NaN or Inf")

print("Forward pass successful!")

print("\nTesting backward pass...")

loss.backward()

torch.mps.synchronize()

print("Backward pass successful!")

# Check gradients
gradients = [
    p.grad
    for p in model.parameters()
    if p.requires_grad and p.grad is not None
]

if not gradients:
    raise RuntimeError("No trainable gradients found")

for grad in gradients:

    if not torch.isfinite(grad).all().item():
        raise RuntimeError("Invalid gradients detected")

print("Gradients are finite!")

optimizer.step()
optimizer.zero_grad(set_to_none=True)

torch.mps.synchronize()

elapsed = time.perf_counter() - start

for param in model.parameters():

    if param.requires_grad:

        if not torch.isfinite(param).all().item():
            raise RuntimeError(
                "Invalid adapter weights detected"
            )

print("Optimizer step successful!")

print("\n" + "=" * 45)
print("FLOAT16 MPS TEST PASSED")
print("=" * 45)

print("Total test time:", round(elapsed, 2), "seconds")

print(
    "MPS allocated memory:",
    round(
        torch.mps.current_allocated_memory()
        / 1024**3,
        2
    ),
    "GB"
)

print(
    "MPS driver memory:",
    round(
        torch.mps.driver_allocated_memory()
        / 1024**3,
        2
    ),
    "GB"
)

print("No model files were overwritten.")
