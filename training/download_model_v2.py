
import os
from pathlib import Path
from huggingface_hub import snapshot_download

# Enable internet access for model download
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)

ROOT = Path(__file__).resolve().parents[1]

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

MODEL_PATH = ROOT / "models/qwen2.5-1.5b"

MODEL_PATH.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("QWEN 2.5 - 1.5B MODEL DOWNLOAD")
print("=" * 60)

print("Model:", MODEL_ID)
print("Save location:", MODEL_PATH)

snapshot_download(
    repo_id=MODEL_ID,
    local_dir=str(MODEL_PATH),
    allow_patterns=[
        "*.safetensors",
        "*.json",
        "*.jinja",
        "*.txt",
        "*.md",
        "LICENSE"
    ]
)

print("\nVerifying downloaded files...")

weights = list(MODEL_PATH.glob("*.safetensors"))

if not weights:
    raise RuntimeError("Model weights not found.")

if not (MODEL_PATH / "config.json").exists():
    raise RuntimeError("Model configuration missing.")

total_size = sum(
    file.stat().st_size for file in weights
)

print("Weight files:", len(weights))
print("Weights size:", round(total_size / 1024**3, 2), "GiB")

print("\n" + "=" * 60)
print("MODEL DOWNLOAD COMPLETED!")
print("=" * 60)

print("Model saved to:", MODEL_PATH)
print("Existing 0.5B model unchanged.")
