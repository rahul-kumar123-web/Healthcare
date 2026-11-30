
import os
from pathlib import Path

# Enable downloads before importing Hugging Face
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

HF_TOKEN = os.environ.get("HF_TOKEN")

MODELS = {
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",

    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",

    "abbreviation-lora-optimized":
        "rahul-cse2027/healthcare-abbreviation-v1",

    "abbreviation-lora-v2":
        "rahul-cse2027/healthcare-abbreviation-v2",

    "simplification-lora-v2":
        "rahul-cse2027/healthcare-simplification-v2"
}


def download_models():

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("HEALTHCARE SLM CLOUD MODEL SETUP")
    print("=" * 60)

    for folder, repo_id in MODELS.items():

        destination = MODELS_DIR / folder

        print(f"\nDownloading: {repo_id}")

        snapshot_download(
            repo_id=repo_id,
            local_dir=str(destination),
            token=HF_TOKEN,
            allow_patterns=[
                "*.json",
                "*.safetensors",
                "*.txt",
                "*.model",
                "*.jinja",
                "*.tiktoken"
            ]
        )

        print(f"READY: {folder}")

    print("\nALL CLOUD MODELS READY")


if __name__ == "__main__":
    download_models()
