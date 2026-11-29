
import re

from engines.model_manager import get_model_manager

from safety.validator import (
    validate_abbreviation_input,
    detect_ambiguous_abbreviations,
    screen_abbreviation
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

SYSTEM_PROMPT = (
    "You are a clinical documentation assistant. "
    "Resolve medical abbreviations using context. "
    "Return only the full form. "
    "If context is insufficient, "
    "return Insufficient context. "
    "Do not provide medical advice."
)

SUPPORTED_MODELS = {

    "v1": "abbreviation_v1",

    "v2": "abbreviation_v2"
}


# ==========================================
# 2. MARK TARGET ABBREVIATION
# ==========================================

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
            "Abbreviation must appear exactly once."
        )

    match = matches[0]

    return (

        text[:match.start()]

        + "[TARGET] "

        + match.group()

        + " [/TARGET]"

        + text[match.end():]
    )


# ==========================================
# 3. BUILD MODEL PROMPT
# ==========================================

def build_messages(text, abbreviation):

    marked_text = mark_abbreviation(
        text,
        abbreviation
    )

    return [

        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },

        {
            "role": "user",

            "content": (

                f"Clinical text: {marked_text}\n"

                f"Abbreviation: {abbreviation}"
            )
        }
    ]


# ==========================================
# 4. ABBREVIATION RESOLVER
# ==========================================

def resolve_abbreviation(
    text,
    abbreviation,
    model_version="v2"
):

    validation = validate_abbreviation_input(
        text,
        abbreviation
    )

    if not validation["valid"]:

        raise ValueError(
            "\n".join(validation["errors"])
        )

    if model_version not in SUPPORTED_MODELS:

        raise ValueError(
            "Supported model versions: v1 and v2."
        )

    text = text.strip()

    abbreviation = abbreviation.strip()

    model_key = SUPPORTED_MODELS[
        model_version
    ]


    # ======================================
    # 5. PRE-INFERENCE SAFETY GATE
    # ======================================

    ambiguous = detect_ambiguous_abbreviations(
        text
    )

    if abbreviation.upper() in ambiguous:

        return {

            "abbreviation": abbreviation,

            "clinical_text": text,

            "prediction": None,

            "status": "Clinician clarification required",

            "message": (
                "The requested abbreviation may have "
                "multiple clinical meanings. "
                "Confirm its intended meaning "
                "with a clinician."
            ),

            "model_version": model_version,

            "model_key": model_key,

            "inference_performed": False,

            "inference_seconds": 0.0,

            "blocked": True,

            "safety": {

                "screening_passed": False,

                "ambiguous_abbreviations": ambiguous,

                "warnings": [
                    "Potentially ambiguous abbreviation."
                ],

                "review_required": True,

                "clinical_accuracy_verified": False,

                "approved_for_patient_use": False
            },

            "review_required": True,

            "clinical_accuracy_verified": False,

            "approved_for_patient_use": False
        }


    # ======================================
    # 6. MODEL INFERENCE
    # ======================================

    messages = build_messages(
        text,
        abbreviation
    )

    manager = get_model_manager()

    result = manager.generate(
        model_key,
        messages
    )

    prediction = result["prediction"]


    # ======================================
    # 7. OUTPUT SAFETY SCREENING
    # ======================================

    safety = screen_abbreviation(

        text,

        abbreviation,

        prediction
    )

    if result["generation_limit_reached"]:

        safety["warnings"].append(
            "Generation limit reached. "
            "The output may be incomplete."
        )

        safety["screening_passed"] = False

        safety["status"] = (
            "Flagged for clinician review"
        )

    blocked = not safety["screening_passed"]


    # ======================================
    # 8. RETURN STRUCTURED RESULT
    # ======================================

    return {

        **result,

        "abbreviation": abbreviation,

        "clinical_text": text,

        "prediction": (
            None if blocked else prediction
        ),

        "model_version": model_version,

        "inference_performed": True,

        "status": safety["status"],

        "blocked": blocked,

        "safety": safety,

        "message": (
            "Output withheld pending clinician review."
            if blocked
            else "Unverified AI-generated research draft."
        ),

        "review_required": True,

        "clinical_accuracy_verified": False,

        "approved_for_patient_use": False
    }


# ==========================================
# 9. MODEL PERFORMANCE INFORMATION
# ==========================================

def get_abbreviation_model_info():

    return {

        "base_model": "Qwen2.5-0.5B-Instruct",

        "training_method": "LoRA",

        "default_model": "v2",

        "models": {

            "v1": {

                "medal_accuracy": 12.20,

                "indian_clinical_accuracy": 39.64
            },

            "v2": {

                "medal_accuracy": 20.51,

                "indian_clinical_accuracy": 34.23
            }
        },

        "medal_test_examples": 590,

        "indian_test_examples": 111,

        "raw_model_abstention_recall": 0.0,

        "safety_gate_enabled": True,

        "offline_loading_configured": True,

        "clinical_validation": "Pending",

        "deployment_status": "Research prototype"
    }


# ==========================================
# 10. SELF TEST
# ==========================================

if __name__ == "__main__":

    import json

    manager = get_model_manager()

    print("=" * 60)

    print("ABBREVIATION ENGINE TEST")

    print("=" * 60)

    passed = 0

    try:

        # Test 1: Normal abbreviation

        result = resolve_abbreviation(

            "Patient has a history of DM.",

            "DM",

            "v2"
        )

        print("\nTEST 1: Normal abbreviation")

        print(
            json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            )
        )

        assert result["inference_performed"]

        assert result["review_required"]

        assert not result["approved_for_patient_use"]

        passed += 1

        print("Result: PASS")


        # Test 2: Ambiguous abbreviation

        result = resolve_abbreviation(

            "Patient advised OD.",

            "OD",

            "v2"
        )

        print("\nTEST 2: Ambiguous abbreviation")

        print(
            json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            )
        )

        assert result["blocked"]

        assert not result["inference_performed"]

        assert result["prediction"] is None

        passed += 1

        print("Result: PASS")


        # Test 3: Missing abbreviation

        print("\nTEST 3: Missing abbreviation")

        try:

            resolve_abbreviation(

                "Patient has diabetes.",

                "OD"
            )

        except ValueError as error:

            print("Validation:", error)

            passed += 1

            print("Result: PASS")

        else:

            raise AssertionError(
                "Invalid input was accepted."
            )


        # Test 4: Empty clinical input

        print("\nTEST 4: Empty clinical input")

        try:

            resolve_abbreviation("", "DM")

        except ValueError as error:

            print("Validation:", error)

            passed += 1

            print("Result: PASS")

        else:

            raise AssertionError(
                "Empty input was accepted."
            )


        # Test 5: V1 model switching

        result = resolve_abbreviation(

            "Patient has a history of DM.",

            "DM",

            "v1"
        )

        print("\nTEST 5: V1 model switching")

        print(
            json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            )
        )

        assert result["model_key"] == "abbreviation_v1"

        assert result["inference_performed"]

        assert result["review_required"]

        passed += 1

        print("Result: PASS")


    finally:

        manager.unload_model()


    print("\n" + "=" * 60)

    print("ABBREVIATION ENGINE TEST SUMMARY")

    print("=" * 60)

    print("Total tests: 5")

    print("Passed:", passed)

    print("Failed:", 5 - passed)

    print("Ambiguity safety gate: Enabled")

    print("Model switching: Enabled")

    print("Clinical review required: Yes")

    print("Clinical deployment approved: No")

    assert passed == 5

    print("\nABBREVIATION ENGINE TEST COMPLETED")
