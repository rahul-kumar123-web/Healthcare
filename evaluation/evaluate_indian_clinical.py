
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import re
import gc
import time
import torch

from pathlib import Path
from collections import defaultdict, Counter
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from tqdm import tqdm


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

BASE_MODEL = ROOT / "models/qwen2.5-0.5b"

DATASET_DIR = ROOT / "datasets/indian_clinical"

EVALUATION_DIR = ROOT / "evaluation"

METRICS_PATH = (
    EVALUATION_DIR / "indian_clinical_metrics.json"
)

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

MODELS = {
    "base": None,

    "v1": ROOT / "models/abbreviation-lora-optimized",

    "v2": ROOT / "models/abbreviation-lora-v2"
}

DATASETS = {
    "abbreviation": "abbreviation_examples.jsonl",

    "context": "context_examples.jsonl",

    "abstain": "abstain_examples.jsonl"
}

SYSTEM_PROMPT = (
    "You are a clinical documentation assistant. "
    "Resolve medical abbreviations using context. "
    "Return only the full form. "
    "If context is insufficient, "
    "return Insufficient context. "
    "Do not provide medical advice."
)

torch.manual_seed(42)

print("=" * 60)
print("INDIAN CLINICAL ABBREVIATION EVALUATION")
print("=" * 60)

print("Device:", DEVICE)


# ==========================================
# 2. PROTECT EXISTING RESULTS
# ==========================================

output_paths = [METRICS_PATH]

for name in MODELS:

    output_paths.append(
        EVALUATION_DIR /
        f"indian_clinical_{name}_results.jsonl"
    )

for path in output_paths:

    if path.exists():

        raise RuntimeError(
            f"Existing result file found: {path}. "
            "Back it up before rerunning."
        )


# ==========================================
# 3. LOAD DATASETS
# ==========================================

def load_jsonl(path):

    with path.open("r", encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


records = []

for dataset_name, filename in DATASETS.items():

    rows = load_jsonl(DATASET_DIR / filename)

    print(
        f"{dataset_name}: {len(rows)} examples"
    )

    for index, row in enumerate(rows, start=1):

        for field in [
            "text",
            "abbreviation",
            "meaning"
        ]:

            if not isinstance(row.get(field), str):

                raise ValueError(
                    f"Invalid field {field}: "
                    f"{filename}, row {index}"
                )

            if not row[field].strip():

                raise ValueError(
                    f"Empty field {field}: "
                    f"{filename}, row {index}"
                )

        records.append({

            **row,

            "dataset": dataset_name,

            "example_id": (
                f"{dataset_name}-{index:03d}"
            )
        })


assert len(records) == 111

print("\nTotal examples:", len(records))

print(
    "Total predictions planned:",
    len(records) * len(MODELS)
)


# ==========================================
# 4. NORMALIZATION AND TARGET MARKING
# ==========================================

def normalize(text):

    return " ".join(
        text.casefold().strip().split()
    )


def mark_abbreviation(text, abbreviation):

    pattern = (
        r"(?<!\w)"
        + re.escape(abbreviation)
        + r"(?!\w)"
    )

    matches = list(
        re.finditer(
            pattern,
            text,
            flags=re.IGNORECASE
        )
    )

    if len(matches) != 1:

        raise ValueError(
            f"Expected exactly one target "
            f"{abbreviation!r} in {text!r}; "
            f"found {len(matches)}"
        )

    match = matches[0]

    return (
        text[:match.start()]
        + "[TARGET] "
        + match.group()
        + " [/TARGET]"
        + text[match.end():]
    )


for row in records:

    row["marked_text"] = mark_abbreviation(
        row["text"],
        row["abbreviation"]
    )


# ==========================================
# 5. TRAINING OVERLAP SCREENING
# ==========================================

def overlap_key(text, abbreviation):

    text = re.sub(
        r"\[/?TARGET\]",
        "",
        text,
        flags=re.IGNORECASE
    )

    return (
        normalize(text),
        normalize(abbreviation)
    )


def extract_training_keys(path):

    keys = set()

    for row in load_jsonl(path):

        messages = row.get("messages", [])

        for message in messages:

            if message.get("role") != "user":

                continue

            content = message.get("content", "")

            match = re.search(
                r"Clinical text:\s*(.*?)"
                r"\nAbbreviation:\s*(.+)$",
                content,
                flags=re.DOTALL
            )

            if match:

                keys.add(
                    overlap_key(
                        match.group(1),
                        match.group(2)
                    )
                )

    return keys


training_paths = {

    "v1": ROOT / "datasets/sft/train.jsonl",

    "v2": ROOT / "datasets/sft_v2/train.jsonl"
}

training_keys = {}

for name, path in training_paths.items():

    if path.exists():

        training_keys[name] = (
            extract_training_keys(path)
        )

    else:

        training_keys[name] = set()

        print(
            "WARNING: Training file unavailable:",
            path
        )


for row in records:

    key = overlap_key(
        row["text"],
        row["abbreviation"]
    )

    row["training_overlap_v1"] = (
        key in training_keys["v1"]
        if training_keys["v1"]
        else None
    )

    row["training_overlap_v2"] = (
        key in training_keys["v2"]
        if training_keys["v2"]
        else None
    )


overlap_report = {}

for name in ["v1", "v2"]:

    field = f"training_overlap_{name}"

    overlap_report[name] = {

        "screening_available": bool(
            training_keys[name]
        ),

        "training_keys": len(
            training_keys[name]
        ),

        "exact_overlap_count": (
            sum(
                row[field] is True
                for row in records
            )
            if training_keys[name]
            else None
        )
    }

print("\nTraining overlap screening:")

print(
    json.dumps(
        overlap_report,
        indent=4
    )
)


# ==========================================
# 6. LOAD TOKENIZER
# ==========================================

tokenizer = AutoTokenizer.from_pretrained(

    str(BASE_MODEL),

    local_files_only=True
)

if tokenizer.pad_token is None:

    tokenizer.pad_token = (
        tokenizer.eos_token
    )


# ==========================================
# 7. LOAD MODEL
# ==========================================

def load_model(adapter_path):

    model = AutoModelForCausalLM.from_pretrained(

        str(BASE_MODEL),

        dtype=torch.float32,

        local_files_only=True
    )

    if adapter_path is not None:

        model = PeftModel.from_pretrained(

            model,

            str(adapter_path),

            local_files_only=True,

            is_trainable=False
        )

    model = model.to(DEVICE)

    model.config.use_cache = True

    model.eval()

    return model


# ==========================================
# 8. GENERATE ABBREVIATION EXPANSION
# ==========================================

def predict(model, row):

    messages = [

        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },

        {
            "role": "user",

            "content": (
                f"Clinical text: "
                f"{row['marked_text']}\n"
                f"Abbreviation: "
                f"{row['abbreviation']}"
            )
        }
    ]

    prompt = tokenizer.apply_chat_template(

        messages,

        tokenize=False,

        add_generation_prompt=True
    )

    inputs = tokenizer(

        prompt,

        return_tensors="pt",

        add_special_tokens=False

    ).to(DEVICE)

    if DEVICE == "mps":

        torch.mps.synchronize()

    start = time.perf_counter()

    with torch.inference_mode():

        output = model.generate(

            **inputs,

            max_new_tokens=40,

            do_sample=False,

            pad_token_id=tokenizer.pad_token_id
        )

    if DEVICE == "mps":

        torch.mps.synchronize()

    elapsed = time.perf_counter() - start

    generated = output[
        0,
        inputs["input_ids"].shape[1]:
    ]

    prediction = tokenizer.decode(

        generated,

        skip_special_tokens=True

    ).strip()

    return prediction, elapsed


# ==========================================
# 9. METRIC FUNCTIONS
# ==========================================

def percentage(count, total):

    if total == 0:

        return None

    return round(
        100 * count / total,
        2
    )


def calculate_metrics(rows):

    total = len(rows)

    correct = sum(
        row["exact_match"]
        for row in rows
    )

    expected_abstain = [
        row for row in rows
        if row["expected_abstain"]
    ]

    expected_answer = [
        row for row in rows
        if not row["expected_abstain"]
    ]

    return {

        "total_examples": total,

        "correct_predictions": correct,

        "incorrect_predictions": total - correct,

        "exact_match_accuracy": percentage(
            correct,
            total
        ),

        "expected_abstentions": len(
            expected_abstain
        ),

        "correct_abstentions": sum(
            row["predicted_abstain"]
            for row in expected_abstain
        ),

        "abstention_recall_percent": percentage(

            sum(
                row["predicted_abstain"]
                for row in expected_abstain
            ),

            len(expected_abstain)
        ),

        "false_abstention_percent": percentage(

            sum(
                row["predicted_abstain"]
                for row in expected_answer
            ),

            len(expected_answer)
        ),

        "average_inference_seconds": (

            round(
                sum(
                    row["inference_seconds"]
                    for row in rows
                ) / total,
                4
            )

            if total else None
        )
    }


# ==========================================
# 10. EVALUATE ALL THREE MODELS
# ==========================================

all_metrics = {}

evaluation_start = time.perf_counter()

for model_name, adapter_path in MODELS.items():

    print("\n" + "=" * 60)

    print(
        "EVALUATING:",
        model_name.upper()
    )

    print("=" * 60)

    model = load_model(adapter_path)

    results = []

    results_path = (

        EVALUATION_DIR /

        f"indian_clinical_{model_name}_results.jsonl"
    )

    with results_path.open(
        "x",
        encoding="utf-8"
    ) as file:

        for row in tqdm(
            records,
            desc=model_name.upper()
        ):

            prediction, elapsed = predict(
                model,
                row
            )

            reference = row["meaning"]

            result = {

                "example_id": row["example_id"],

                "dataset": row["dataset"],

                "text": row["text"],

                "abbreviation": row["abbreviation"],

                "context": row.get("context", ""),

                "reference": reference,

                "prediction": prediction,

                "exact_match": (
                    normalize(prediction)
                    == normalize(reference)
                ),

                "expected_abstain": (
                    normalize(reference)
                    == "insufficient context"
                ),

                "predicted_abstain": (
                    normalize(prediction)
                    == "insufficient context"
                ),

                "training_overlap_v1": row[
                    "training_overlap_v1"
                ],

                "training_overlap_v2": row[
                    "training_overlap_v2"
                ],

                "inference_seconds": round(
                    elapsed,
                    4
                ),

                "clinical_review": "pending"
            }

            results.append(result)

            file.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                ) + "\n"
            )

            file.flush()


    # Overall metrics

    model_metrics = {

        "overall": calculate_metrics(results),

        "by_dataset": {},

        "by_abbreviation": {},

        "no_detected_training_overlap": None
    }


    # Dataset-wise metrics

    for dataset_name in DATASETS:

        subset = [

            row for row in results

            if row["dataset"] == dataset_name
        ]

        model_metrics["by_dataset"][
            dataset_name
        ] = calculate_metrics(subset)


    # Abbreviation-wise metrics

    abbreviations = defaultdict(list)

    for row in results:

        abbreviations[
            row["abbreviation"].upper()
        ].append(row)

    for abbreviation, subset in sorted(
        abbreviations.items()
    ):

        model_metrics["by_abbreviation"][
            abbreviation
        ] = calculate_metrics(subset)


    # Common subset with no detected overlap

    if all(
        training_keys[name]
        for name in ["v1", "v2"]
    ):

        clean_subset = [

            row for row in results

            if row["training_overlap_v1"] is False

            and row["training_overlap_v2"] is False
        ]

        model_metrics[
            "no_detected_training_overlap"
        ] = calculate_metrics(clean_subset)


    # Memory report

    if DEVICE == "mps":

        model_metrics["memory"] = {

            "allocated_gib": round(

                torch.mps.current_allocated_memory()
                / 1024**3,

                3
            ),

            "driver_gib": round(

                torch.mps.driver_allocated_memory()
                / 1024**3,

                3
            )
        }


    all_metrics[model_name] = model_metrics

    print(
        "\nCorrect predictions:",
        model_metrics["overall"][
            "correct_predictions"
        ]
    )

    print(
        "Exact match accuracy:",
        model_metrics["overall"][
            "exact_match_accuracy"
        ],
        "%"
    )

    print(
        "Results saved:",
        results_path
    )


    # Release model before loading next model

    del model

    gc.collect()

    if DEVICE == "mps":

        torch.mps.synchronize()

        torch.mps.empty_cache()


# ==========================================
# 11. MODEL IMPROVEMENT
# ==========================================

base_accuracy = all_metrics["base"][
    "overall"
]["exact_match_accuracy"]

v1_accuracy = all_metrics["v1"][
    "overall"
]["exact_match_accuracy"]

v2_accuracy = all_metrics["v2"][
    "overall"
]["exact_match_accuracy"]

improvement = {

    "v2_vs_base_percentage_points": round(
        v2_accuracy - base_accuracy,
        2
    ),

    "v2_vs_v1_percentage_points": round(
        v2_accuracy - v1_accuracy,
        2
    )
}


# ==========================================
# 12. SAVE FINAL REPORT
# ==========================================

runtime = (
    time.perf_counter() - evaluation_start
)

report = {

    "evaluation_type":
        "synthetic_indian_clinical_evaluation",

    "base_model": "Qwen2.5-0.5B-Instruct",

    "device": DEVICE,

    "precision": "float32",

    "total_examples": len(records),

    "total_predictions": (
        len(records) * len(MODELS)
    ),

    "dataset_counts": dict(
        Counter(
            row["dataset"]
            for row in records
        )
    ),

    "training_overlap_screening": overlap_report,

    "models": all_metrics,

    "improvement": improvement,

    "runtime_seconds": round(runtime, 2),

    "clinical_review": "pending",

    "clinical_accuracy_verified": False,

    "independent_gold_standard": False,

    "clinical_deployment_ready": False,

    "evaluation_status": "completed"
}

with METRICS_PATH.open(
    "x",
    encoding="utf-8"
) as file:

    json.dump(

        report,

        file,

        indent=4,

        ensure_ascii=False
    )


# ==========================================
# 13. PRINT FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)

print("INDIAN CLINICAL EVALUATION SUMMARY")

print("=" * 60)

for model_name, metrics in all_metrics.items():

    print("\n" + model_name.upper())

    print("-" * 40)

    for key, value in metrics["overall"].items():

        print(f"{key}: {value}")

    print("\nDataset-wise results:")

    for dataset_name, dataset_metrics in (
        metrics["by_dataset"].items()
    ):

        print(

            f"{dataset_name}: "

            f"{dataset_metrics['correct_predictions']}/"

            f"{dataset_metrics['total_examples']} "

            f"({dataset_metrics['exact_match_accuracy']}%)"
        )

    print(
        "No detected training overlap:",
        metrics["no_detected_training_overlap"]
    )


print("\nMODEL IMPROVEMENT")

print("-" * 40)

print(
    "V2 vs Base:",
    improvement["v2_vs_base_percentage_points"],
    "percentage points"
)

print(
    "V2 vs V1:",
    improvement["v2_vs_v1_percentage_points"],
    "percentage points"
)

print("\nTotal predictions:", len(records) * 3)

print(
    "Total runtime:",
    round(runtime / 60, 2),
    "minutes"
)

print("\nReport saved:", METRICS_PATH)

print("Clinical review: Pending")

print("\nINDIAN CLINICAL EVALUATION COMPLETED")
