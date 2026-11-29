
import json

from pathlib import Path
from datetime import datetime

# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

EVALUATION = ROOT / "evaluation"

JSON_REPORT = (
    EVALUATION / "final_quantization_report.json"
)

MARKDOWN_REPORT = (
    EVALUATION / "final_quantization_report.md"
)

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def load_json(filename):

    path = EVALUATION / filename

    if not path.exists():
        raise FileNotFoundError(path)

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def directory_size_mib(path):

    if not path.is_dir():
        raise FileNotFoundError(path)

    return sum(
        file.stat().st_size
        for file in path.rglob("*")
        if file.is_file()
    ) / (1024 ** 2)


def storage_metrics(merged, quantized):

    before = directory_size_mib(ROOT / merged)

    after = directory_size_mib(ROOT / quantized)

    return {
        "merged_size_mib": round(before, 2),
        "quantized_size_mib": round(after, 2),
        "storage_saved_mib": round(before - after, 2),
        "storage_reduction_percent": round(
            (1 - after / before) * 100, 2
        )
    }


# ==========================================
# 3. LOAD EVALUATION REPORTS
# ==========================================

def main():

    print("=" * 60)
    print("FINAL HEALTHCARE SLM QUANTIZATION REPORT")
    print("=" * 60)

    abbreviation = load_json(
        "quantized_abbreviation_v2_final_metrics.json"
    )

    simplification = load_json(
        "quantized_simplification_v2_final_metrics.json"
    )

    original_abbreviation = load_json(
        "final_test_metrics.json"
    )

    original_indian = load_json(
        "indian_clinical_metrics.json"
    )

    original_simplification = load_json(
        "simplification_v2_test_metrics.json"
    )

    abbr_metrics = abbreviation["dataset_metrics"]

    simp_metrics = simplification["overall_metrics"]

    language_metrics = simplification["language_metrics"]

    # ======================================
    # 4. STORAGE METRICS
    # ======================================

    abbr_storage = storage_metrics(
        "models/merged/abbreviation-v2",
        "models/quantized/abbreviation-v2-4bit"
    )

    simp_storage = storage_metrics(
        "models/merged/simplification-v2",
        "models/quantized/simplification-v2-4bit"
    )

    total_before = (
        abbr_storage["merged_size_mib"]
        + simp_storage["merged_size_mib"]
    )

    total_after = (
        abbr_storage["quantized_size_mib"]
        + simp_storage["quantized_size_mib"]
    )

    reduction = (
        1 - total_after / total_before
    ) * 100

    total_examples = (
        abbreviation["overall_metrics"]["total_examples"]
        + simp_metrics["total_examples"]
    )

    # ======================================
    # 5. FINAL REPORT
    # ======================================

    report = {

        "project": "Healthcare Small Language Model",

        "generated_at": datetime.now().astimezone().isoformat(),

        "deployment_status": "Academic research prototype",

        "hardware": {
            "processor": "Apple M4",
            "unified_memory_gb": 16,
            "quantization_framework": "MLX",
            "dedicated_8gb_gpu_verified": False
        },

        "quantization": {
            "bits": 4,
            "group_size": 64,
            "mode": "affine"
        },

        "abbreviation_model": {

            "base_model": "Qwen2.5-0.5B-Instruct",

            "storage": abbr_storage,

            "original_medal_report": original_abbreviation,

            "original_indian_report": original_indian,

            "quantized_evaluation": abbreviation
        },

        "simplification_model": {

            "base_model": "Qwen2.5-1.5B-Instruct",

            "languages": ["English", "Hindi"],

            "storage": simp_storage,

            "original_evaluation": original_simplification,

            "quantized_evaluation": simplification
        },

        "combined_results": {

            "total_test_examples": total_examples,

            "merged_size_mib": round(total_before, 2),

            "quantized_size_mib": round(total_after, 2),

            "storage_saved_mib": round(
                total_before - total_after, 2
            ),

            "storage_reduction_percent": round(
                reduction, 2
            ),

            "evaluation_runtime_seconds": round(
                abbreviation["evaluation_runtime_seconds"]
                + simplification["evaluation_runtime_seconds"],
                2
            )
        },

        "deployment": {

            "frontend_model": "Original LoRA models",

            "quantized_models": "Experimental",

            "offline_loading_configured": True,

            "offline_network_test_verified": False,

            "clinical_review_required": True,

            "clinical_validation": "Pending",

            "approved_for_patient_use": False
        },

        "limitations": [

            "Low medical abbreviation exact-match accuracy.",

            "Abbreviation abstention recall is zero.",

            "Hindi simplification quality remains insufficient.",

            "Quantized simplification ambiguity recall is zero.",

            "Automated text metrics do not establish clinical accuracy.",

            "Indian clinical and instruction datasets require clinician review.",

            "PyTorch and MLX runtime differences affect comparisons.",

            "MLX memory measurements are not total system memory.",

            "Dedicated 8 GB GPU compatibility is unverified."
        ]
    }

    # ======================================
    # 6. SAVE JSON REPORT
    # ======================================

    with open(
        JSON_REPORT,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    # ======================================
    # 7. GENERATE MARKDOWN REPORT
    # ======================================

    markdown = f"""# Healthcare SLM - Final Quantization Report

## Project Overview

An academic research prototype for medical abbreviation
resolution and bilingual clinical instruction simplification.

## Hardware and Optimization

- Processor: Apple M4
- Unified memory: 16 GB
- Framework: MLX
- Quantization: 4-bit affine
- Group size: 64

## Model Storage Comparison

| Model | Merged MiB | Quantized MiB | Reduction |
|---|---:|---:|---:|
| Abbreviation V2 | {abbr_storage['merged_size_mib']} | {abbr_storage['quantized_size_mib']} | {abbr_storage['storage_reduction_percent']}% |
| Simplification V2 | {simp_storage['merged_size_mib']} | {simp_storage['quantized_size_mib']} | {simp_storage['storage_reduction_percent']}% |
| Combined | {total_before:.2f} | {total_after:.2f} | {reduction:.2f}% |

## Abbreviation Evaluation

| Dataset | Examples | Exact Match |
|---|---:|---:|
"""

    for name, metrics in abbr_metrics.items():

        markdown += (
            f"| {name} | "
            f"{metrics['total_examples']} | "
            f"{metrics['exact_match_percent']}% |\n"
        )

    markdown += f"""

## Simplification Evaluation

| Metric | Overall | English | Hindi |
|---|---:|---:|---:|
"""

    metric_names = {

        "exact_match_percent": "Exact Match (%)",

        "character_similarity_percent": "Character Similarity (%)",

        "token_f1_percent": "Token F1 (%)",

        "numeric_match_percent": "Numeric Match (%)",

        "language_script_match_percent": "Script Match (%)",

        "ambiguity_flag_recall_percent": "Ambiguity Recall (%)",

        "average_inference_seconds": "Average Inference (sec)"
    }

    for key, label in metric_names.items():

        markdown += (
            f"| {label} | "
            f"{simp_metrics[key]} | "
            f"{language_metrics['English'][key]} | "
            f"{language_metrics['Hindi'][key]} |\n"
        )

    markdown += f"""

## Runtime and Memory

- Total quantized test examples: {total_examples}
- Abbreviation MLX peak memory: {abbreviation['mlx_peak_memory_gib']} GiB
- Simplification MLX peak memory: {simplification['mlx_peak_memory_gib']} GiB
- Combined evaluation runtime: {report['combined_results']['evaluation_runtime_seconds']} seconds

## Deployment Decision

The original LoRA models remain integrated into the
Streamlit application with safety screening.

The quantized models are retained for experimental
storage and inference optimization.

## Limitations

"""

    for limitation in report["limitations"]:

        markdown += f"- {limitation}\n"

    markdown += """

## Clinical Safety Notice

Clinical validation is pending.

This project is an academic research prototype and
is not approved for patient use. All generated outputs
require qualified clinician review.

## Conclusion

Both models were successfully converted to 4-bit MLX
format and evaluated on the existing test datasets.

Quantization substantially reduced model storage.
However, abbreviation accuracy, Hindi language quality
and ambiguity handling remain important limitations.

The reported results do not establish clinical readiness
or dedicated 8 GB GPU compatibility.
"""

    with open(
        MARKDOWN_REPORT,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(markdown)

    # ======================================
    # 8. FINAL SUMMARY
    # ======================================

    print("\nTotal Test Examples:", total_examples)

    print(f"Merged Size: {total_before:.2f} MiB")

    print(f"Quantized Size: {total_after:.2f} MiB")

    print(f"Storage Reduction: {reduction:.2f}%")

    print("\nJSON Report:", JSON_REPORT)

    print("Markdown Report:", MARKDOWN_REPORT)

    print("Clinical Validation: Pending")

    print("\n" + "=" * 60)

    print("FINAL QUANTIZATION REPORT GENERATED")

    print("=" * 60)


if __name__ == "__main__":

    main()
