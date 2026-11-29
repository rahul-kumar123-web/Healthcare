
import json
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]

REPORT_PATH = ROOT / "evaluation" / "offline_verification_report.json"

print("=" * 60)
print("HEALTHCARE SLM - OFFLINE VERIFICATION")
print("=" * 60)

confirmation = input(
    "Were all tests performed without internet? (yes/no/unsure): "
).strip().lower()

offline_verified = confirmation == "yes"

report = {
    "project": "Healthcare Small Language Model",

    "verification_date": datetime.now().astimezone().isoformat(),

    "hardware": {
        "processor": "Apple M4",
        "unified_memory_gb": 16,
        "processing_device": "MPS"
    },

    "offline_configuration": {
        "HF_HUB_OFFLINE": True,
        "TRANSFORMERS_OFFLINE": True,
        "HF_HUB_DISABLE_TELEMETRY": True,
        "HF_DATASETS_OFFLINE": True,
        "streamlit_telemetry_disabled": True
    },

    "network_verification": {
        "user_confirmation": confirmation,
        "offline_functionality_confirmed": offline_verified,
        "network_traffic_audit_performed": False
    },

    "test_results": {

        "abbreviation_resolution": {
            "input_abbreviation": "DM",
            "prediction": "diabetes mellitus",
            "inference_seconds": 0.514,
            "device": "MPS",
            "status": "Passed"
        },

        "english_simplification": {
            "input": "Monitor blood pressure daily for 5 days.",
            "prediction": "Check your blood pressure every day for 5 days.",
            "status": "Passed"
        },

        "hindi_simplification": {
            "input": "Monitor blood pressure daily for 5 days.",
            "prediction": "5 दिनों तक हर दिन बैड प्रेशर की मापन्स के रनब लें।",
            "inference_status": "Passed",
            "numeric_screening": "Passed",
            "translation_quality": "Failed"
        },

        "abbreviation_safety": {
            "target": "OD",
            "prediction_blocked": True,
            "clinician_review_required": True,
            "inference_performed": False,
            "status": "Passed"
        },

        "simplification_safety": {
            "input": "Take the prescribed medication OD.",
            "prediction_blocked": True,
            "clinician_review_required": True,
            "status": "Passed"
        }
    },

    "deployment_status": {
        "application_functionality_tested": True,
        "offline_functionality_confirmed": offline_verified,
        "clinical_validation": "Pending",
        "clinical_accuracy_verified": False,
        "approved_for_patient_use": False,
        "dedicated_8gb_gpu_verified": False,
        "deployment_type": "Academic research prototype"
    },

    "limitations": [
        "Hindi translation quality requires improvement.",
        "Rule-based screening does not guarantee medical correctness.",
        "Ambiguous abbreviations are conservatively blocked.",
        "Clinical validation is pending.",
        "Dedicated 8 GB GPU compatibility is unverified.",
        "Network traffic was not independently audited."
    ]
}

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\nAbbreviation Inference: PASSED")
print("English Simplification: PASSED")
print("Hindi Inference: PASSED")
print("Hindi Translation Quality: FAILED")
print("Abbreviation Safety: PASSED")
print("Simplification Safety: PASSED")

print("\nOffline Functionality:", offline_verified)
print("Clinical Validation: Pending")

print("\nReport Saved:", REPORT_PATH)

print("=" * 60)
print("OFFLINE VERIFICATION REPORT GENERATED")
print("=" * 60)
