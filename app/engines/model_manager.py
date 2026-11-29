
import os

# Offline model configuration

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import time
import torch

from pathlib import Path
from threading import RLock
from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM
from peft import PeftModel


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

PRECISION = torch.float32


# ==========================================
# 2. MODEL CONFIGURATION
# ==========================================

MODEL_CONFIG = {

    "abbreviation_v1": {

        "name": "Abbreviation Resolver V1",

        "base": ROOT / "models/qwen2.5-0.5b",

        "adapter": (
            ROOT / "models/abbreviation-lora-optimized"
        ),

        "max_new_tokens": 40
    },

    "abbreviation_v2": {

        "name": "Abbreviation Resolver V2",

        "base": ROOT / "models/qwen2.5-0.5b",

        "adapter": (
            ROOT / "models/abbreviation-lora-v2"
        ),

        "max_new_tokens": 40
    },

    "simplification_v2": {

        "name": "Instruction Simplifier V2",

        "base": ROOT / "models/qwen2.5-1.5b",

        "adapter": (
            ROOT / "models/simplification-lora-v2"
        ),

        "max_new_tokens": 128
    }
}


# ==========================================
# 3. MODEL MANAGER CLASS
# ==========================================

class ModelManager:

    def __init__(self):

        self.device = DEVICE

        self.model = None

        self.tokenizer = None

        self.active_model = None

        self.load_time = None

        self.lock = RLock()


    # ======================================
    # 4. VERIFY MODEL FILES
    # ======================================

    def verify_model_files(self, model_key):

        if model_key not in MODEL_CONFIG:

            raise ValueError(
                f"Unknown model: {model_key}"
            )

        config = MODEL_CONFIG[model_key]

        required_files = [

            config["base"] / "config.json",

            config["adapter"] / "adapter_config.json",

            config["adapter"] / "adapter_model.safetensors"
        ]

        missing_files = [

            str(path)

            for path in required_files

            if not path.is_file()
        ]

        if missing_files:

            raise FileNotFoundError(
                "Required model files missing:\n"
                + "\n".join(missing_files)
            )

        return config


    # ======================================
    # 5. RELEASE MODEL MEMORY
    # ======================================

    def unload_model(self):

        with self.lock:

            if self.device == "mps":

                torch.mps.synchronize()

            self.model = None

            self.tokenizer = None

            self.active_model = None

            self.load_time = None

            gc.collect()

            if self.device == "mps":

                torch.mps.empty_cache()


    # ======================================
    # 6. LOAD LOCAL MODEL
    # ======================================

    def load_model(self, model_key):

        with self.lock:

            if (

                self.active_model == model_key

                and self.model is not None

                and self.tokenizer is not None
            ):

                return

            config = self.verify_model_files(
                model_key
            )

            # Release previous model

            self.unload_model()

            start = time.perf_counter()

            print(
                f"\nLoading {config['name']}..."
            )

            try:

                self.tokenizer = (
                    AutoTokenizer.from_pretrained(

                        str(config["base"]),

                        local_files_only=True
                    )
                )

                if self.tokenizer.pad_token is None:

                    self.tokenizer.pad_token = (
                        self.tokenizer.eos_token
                    )

                self.model = (
                    AutoModelForCausalLM.from_pretrained(

                        str(config["base"]),

                        dtype=PRECISION,

                        local_files_only=True
                    )
                )

                self.model = PeftModel.from_pretrained(

                    self.model,

                    str(config["adapter"]),

                    local_files_only=True,

                    is_trainable=False
                )

                self.model = self.model.to(
                    self.device
                )

                self.model.config.use_cache = True

                self.model.eval()

                if self.device == "mps":

                    torch.mps.synchronize()

                self.active_model = model_key

                self.load_time = round(

                    time.perf_counter() - start,

                    3
                )

                print("Model loaded successfully!")

                print("Device:", self.device)

                print(
                    "Loading time:",
                    self.load_time,
                    "seconds"
                )

            except Exception:

                self.unload_model()

                raise


    # ======================================
    # 7. GENERATE MODEL RESPONSE
    # ======================================

    def generate(self, model_key, messages):

        with self.lock:

            self.load_model(model_key)

            config = MODEL_CONFIG[model_key]

            prompt = self.tokenizer.apply_chat_template(

                messages,

                tokenize=False,

                add_generation_prompt=True
            )

            inputs = self.tokenizer(

                prompt,

                return_tensors="pt",

                add_special_tokens=False
            )

            input_length = inputs[
                "input_ids"
            ].shape[1]

            max_input_tokens = (

                512

                if model_key.startswith("abbreviation")

                else 256
            )

            if input_length > max_input_tokens:

                raise ValueError(

                    f"Input contains {input_length} tokens. "

                    f"Maximum supported input: "

                    f"{max_input_tokens} tokens."
                )

            inputs = inputs.to(self.device)

            if self.device == "mps":

                torch.mps.synchronize()

            start = time.perf_counter()

            with torch.inference_mode():

                outputs = self.model.generate(

                    **inputs,

                    max_new_tokens=config[
                        "max_new_tokens"
                    ],

                    do_sample=False,

                    pad_token_id=(
                        self.tokenizer.pad_token_id
                    )
                )

            if self.device == "mps":

                torch.mps.synchronize()

            elapsed = time.perf_counter() - start

            generated_tokens = outputs[
                0,
                input_length:
            ]

            prediction = self.tokenizer.decode(

                generated_tokens,

                skip_special_tokens=True

            ).strip()

            return {

                "prediction": prediction,

                "model": config["name"],

                "model_key": model_key,

                "device": self.device,

                "precision": "float32",

                "inference_seconds": round(
                    elapsed,
                    3
                ),

                "input_tokens": input_length,

                "output_tokens": int(
                    generated_tokens.numel()
                ),

                "generation_limit_reached": (
                    generated_tokens.numel()
                    >= config["max_new_tokens"]
                ),

                "review_required": True,

                "clinical_accuracy_verified": False,

                "approved_for_patient_use": False
            }


    # ======================================
    # 8. MEMORY INFORMATION
    # ======================================

    def get_memory_info(self):

        with self.lock:

            if self.device == "mps":

                return {

                    "allocated_gib": round(

                        torch.mps.current_allocated_memory()

                        / 1024**3,

                        3
                    ),

                    "driver_gib": round(

                        torch.mps.driver_allocated_memory()

                        / 1024**3,

                        3
                    ),

                    "recommended_gib": round(

                        torch.mps.recommended_max_memory()

                        / 1024**3,

                        3
                    )
                }

            return {

                "device": "cpu",

                "mps_available": False
            }


    # ======================================
    # 9. MODEL STATUS
    # ======================================

    def get_status(self):

        with self.lock:

            return {

                "active_model": self.active_model,

                "model_loaded": (
                    self.model is not None
                ),

                "device": self.device,

                "precision": "float32",

                "load_time_seconds": self.load_time,

                "offline_loading_configured": True,

                "memory": self.get_memory_info(),

                "clinical_review_required": True
            }


# ==========================================
# 10. SHARED MODEL MANAGER
# ==========================================

model_manager = ModelManager()


def get_model_manager():

    return model_manager


# ==========================================
# 11. SELF TEST
# ==========================================

if __name__ == "__main__":

    import json

    manager = get_model_manager()

    print("=" * 60)

    print("HEALTHCARE SLM MODEL MANAGER TEST")

    print("=" * 60)

    try:

        # Test model files

        for key in MODEL_CONFIG:

            manager.verify_model_files(key)

            print(
                f"Model files verified: {key}"
            )

        # Test abbreviation V1 loading

        manager.load_model(
            "abbreviation_v1"
        )

        assert (
            manager.active_model
            == "abbreviation_v1"
        )

        print("\nAbbreviation V1 status:")

        print(
            json.dumps(
                manager.get_status(),
                indent=4
            )
        )

        # Test abbreviation V2 loading

        manager.load_model(
            "abbreviation_v2"
        )

        assert (
            manager.active_model
            == "abbreviation_v2"
        )

        print("\nAbbreviation V2 status:")

        print(
            json.dumps(
                manager.get_status(),
                indent=4
            )
        )

        # Test model switching

        manager.load_model(
            "simplification_v2"
        )

        assert (
            manager.active_model
            == "simplification_v2"
        )

        print("\nSimplification V2 status:")

        print(
            json.dumps(
                manager.get_status(),
                indent=4
            )
        )

    finally:

        manager.unload_model()

    assert manager.model is None

    assert manager.tokenizer is None

    assert manager.active_model is None

    print("\nFinal memory status:")

    print(
        json.dumps(
            manager.get_status(),
            indent=4
        )
    )

    print("\n" + "=" * 60)

    print("MODEL MANAGER TEST SUMMARY")

    print("=" * 60)

    print("Abbreviation V1 loading: PASS")

    print("Abbreviation V2 loading: PASS")

    print("Simplification V2 loading: PASS")

    print("Model switching: PASS")

    print("Model reference release: PASS")

    print("Offline loading configured: Yes")

    print("Clinical review required: Yes")

    print("\nMODEL MANAGER TEST COMPLETED")
