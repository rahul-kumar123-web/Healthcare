
import os
import time
import gc
import json
from pathlib import Path


# ==========================================
# 1. OFFLINE CONFIGURATION
# ==========================================

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

from peft import PeftModel


# ==========================================
# 2. PROJECT PATHS
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

BASE_MODEL = (
    ROOT_DIR / "models/qwen2.5-0.5b"
)

ADAPTER_MODEL = (
    ROOT_DIR / "models/abbreviation-lora-v2"
)

OUTPUT_DIR = (
    ROOT_DIR / "models/merged/abbreviation-v2"
)

REPORT_PATH = (
    ROOT_DIR /
    "evaluation/abbreviation_v2_merge_report.json"
)


# ==========================================
# 3. DIRECTORY SIZE
# ==========================================

def directory_size_mb(directory):

    total = sum(

        file.stat().st_size

        for file in directory.rglob("*")

        if file.is_file()
    )

    return total / (1024 ** 2)


# ==========================================
# 4. MERGE MODEL
# ==========================================

def main():

    start_time = time.time()

    print("=" * 60)

    print("Healthcare SLM - Abbreviation V2 Merge")

    print("=" * 60)


    # Verify source files

    if not (BASE_MODEL / "config.json").is_file():

        raise FileNotFoundError(
            "Base model configuration not found."
        )

    for filename in [

        "adapter_config.json",

        "adapter_model.safetensors"
    ]:

        if not (ADAPTER_MODEL / filename).is_file():

            raise FileNotFoundError(
                f"Missing adapter file: {filename}"
            )


    # Prevent accidental overwrite

    if OUTPUT_DIR.exists() and any(
        OUTPUT_DIR.iterdir()
    ):

        raise FileExistsError(
            f"Output directory is not empty: {OUTPUT_DIR}"
        )


    print("\nBase Model:", BASE_MODEL)

    print("LoRA Adapter:", ADAPTER_MODEL)

    print("Output Directory:", OUTPUT_DIR)

    print("Merge Device: CPU")

    print("Merge Precision: Float32")

    print("Output Precision: Float16")


    # ======================================
    # 5. LOAD TOKENIZER
    # ======================================

    print("\n[1/6] Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(

        str(BASE_MODEL),

        local_files_only=True,

        trust_remote_code=False
    )

    print("Tokenizer loaded successfully.")


    # ======================================
    # 6. LOAD BASE MODEL
    # ======================================

    print("\n[2/6] Loading base model...")

    base_model = AutoModelForCausalLM.from_pretrained(

        str(BASE_MODEL),

        dtype=torch.float32,

        local_files_only=True,

        low_cpu_mem_usage=True,

        trust_remote_code=False
    )

    base_model.eval()

    print("Base model loaded successfully.")


    # ======================================
    # 7. LOAD LORA ADAPTER
    # ======================================

    print("\n[3/6] Loading LoRA adapter...")

    model = PeftModel.from_pretrained(

        base_model,

        str(ADAPTER_MODEL),

        is_trainable=False,

        local_files_only=True
    )

    model.eval()

    print("LoRA adapter loaded successfully.")


    # ======================================
    # 8. MERGE LORA WEIGHTS
    # ======================================

    print("\n[4/6] Merging LoRA weights...")

    with torch.no_grad():

        merged_model = model.merge_and_unload(

            safe_merge=True
        )

    merged_model.eval()

    print("LoRA merging completed.")


    # ======================================
    # 9. SAVE MERGED MODEL
    # ======================================

    print("\n[5/6] Saving merged model...")

    merged_model = merged_model.to(

        dtype=torch.float16
    )

    OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    merged_model.save_pretrained(

        str(OUTPUT_DIR),

        safe_serialization=True
    )

    tokenizer.save_pretrained(

        str(OUTPUT_DIR)
    )

    print("Merged model saved successfully.")


    # ======================================
    # 10. VERIFY OUTPUT FILES
    # ======================================

    print("\n[6/6] Verifying output files...")

    required_files = [

        "config.json",

        "tokenizer.json"
    ]

    for filename in required_files:

        if not (OUTPUT_DIR / filename).is_file():

            raise FileNotFoundError(

                f"Missing output file: {filename}"
            )

    weight_files = list(

        OUTPUT_DIR.glob("model*.safetensors")
    )

    if not weight_files:

        raise FileNotFoundError(

            "Merged model weights not found."
        )

    print("Basic output file checks passed.")


    # ======================================
    # 11. MODEL SIZE REPORT
    # ======================================

    base_size = directory_size_mb(BASE_MODEL)

    merged_size = directory_size_mb(OUTPUT_DIR)

    adapter_size = (

        ADAPTER_MODEL /
        "adapter_model.safetensors"

    ).stat().st_size / (1024 ** 2)

    elapsed = time.time() - start_time

    report = {

        "model": "Abbreviation V2",

        "base_model": "Qwen2.5-0.5B-Instruct",

        "merge_device": "CPU",

        "merge_precision": "float32",

        "output_precision": "float16",

        "base_directory_size_mib": round(
            base_size, 2
        ),

        "adapter_weight_size_mib": round(
            adapter_size, 2
        ),

        "merged_directory_size_mib": round(
            merged_size, 2
        ),

        "merge_time_seconds": round(
            elapsed, 2
        ),

        "merge_completed": True,

        "basic_file_checks_passed": True,

        "inference_verified": False,

        "quantized": False,

        "clinical_validation": "Pending",

        "approved_for_patient_use": False
    }

    REPORT_PATH.parent.mkdir(

        parents=True,

        exist_ok=True
    )

    with open(

        REPORT_PATH,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            report,

            file,

            indent=4
        )


    # ======================================
    # 12. RELEASE MEMORY
    # ======================================

    del merged_model
    del model
    del base_model
    del tokenizer

    gc.collect()


    # ======================================
    # 13. FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 60)

    print("MERGE COMPLETED SUCCESSFULLY")

    print("=" * 60)

    print(f"Base Directory: {base_size:.2f} MiB")

    print(f"Adapter Weights: {adapter_size:.2f} MiB")

    print(f"Merged Directory: {merged_size:.2f} MiB")

    print(f"Merge Time: {elapsed:.2f} seconds")

    print(f"Output: {OUTPUT_DIR}")

    print(f"Report: {REPORT_PATH}")

    print("Inference verification: Pending")

    print("4-bit quantization: Pending")

    print("Clinical validation: Pending")


if __name__ == "__main__":

    main()
