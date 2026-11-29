
from engines.model_manager import get_model_manager

from safety.validator import (
    validate_input,
    detect_ambiguous_abbreviations,
    screen_simplification
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_KEY = "simplification_v2"

SUPPORTED_LANGUAGES = {
    "english",
    "hindi"
}

SYSTEM_PROMPT = (
    "You are a clinical documentation assistant. "
    "Rewrite clinical instructions in simple language. "
    "Preserve all original medical information, "
    "including dosage, frequency, duration, "
    "conditions and warnings. "
    "Do not add medical advice. "
    "Do not guess unclear information. "
    "If an instruction is ambiguous, "
    "flag it for clinician review. "
    "Return only the simplified instruction "
    "or a clarification request."
)


# ==========================================
# 2. BUILD MODEL PROMPT
# ==========================================

def build_messages(instruction, language):

    return [

        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },

        {
            "role": "user",

            "content": (
                f"Language: {language.title()}\n"
                f"Clinical instruction: {instruction}"
            )
        }
    ]


# ==========================================
# 3. SIMPLIFICATION ENGINE
# ==========================================

def simplify_instruction(
    instruction,
    language="English"
):

    validation = validate_input(
        instruction,
        language
    )

    if not validation["valid"]:

        raise ValueError(
            "\n".join(validation["errors"])
        )

    instruction = instruction.strip()

    language = language.lower()

    if language not in SUPPORTED_LANGUAGES:

        raise ValueError(
            "Only English and Hindi are supported."
        )


    # ======================================
    # 4. PRE-INFERENCE SAFETY GATE
    # ======================================

    ambiguous = detect_ambiguous_abbreviations(
        instruction
    )

    if ambiguous:

        return {

            "original_instruction": instruction,

            "language": language.title(),

            "prediction": None,

            "model_key": MODEL_KEY,

            "status": "Clinician clarification required",

            "message": (
                "Potentially ambiguous abbreviations "
                "were detected. Confirm their intended "
                "meaning with a clinician."
            ),

            "inference_performed": False,

            "inference_seconds": 0.0,

            "blocked": True,

            "safety": {

                "screening_passed": False,

                "ambiguous_abbreviations": ambiguous,

                "warnings": [

                    "Potentially ambiguous abbreviations: "
                    + ", ".join(ambiguous)
                ],

                "numeric_validation": None,

                "language_screen_pass": None,

                "review_required": True,

                "clinical_accuracy_verified": False,

                "approved_for_patient_use": False
            },

            "review_required": True,

            "clinical_accuracy_verified": False,

            "approved_for_patient_use": False
        }


    # ======================================
    # 5. MODEL INFERENCE
    # ======================================

    messages = build_messages(
        instruction,
        language
    )

    manager = get_model_manager()

    result = manager.generate(
        MODEL_KEY,
        messages
    )

    prediction = result["prediction"]


    # ======================================
    # 6. OUTPUT SAFETY SCREENING
    # ======================================

    safety = screen_simplification(

        instruction,

        prediction,

        language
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
    # 7. STRUCTURED RESPONSE
    # ======================================

    return {

        **result,

        "original_instruction": instruction,

        "language": language.title(),

        "prediction": (
            None if blocked else prediction
        ),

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
# 8. MODEL PERFORMANCE INFORMATION
# ==========================================

def get_simplification_model_info():

    return {

        "base_model": "Qwen2.5-1.5B-Instruct",

        "adapter": "simplification-lora-v2",

        "training_method": "LoRA",

        "precision": "float32",

        "supported_languages": [
            "English",
            "Hindi"
        ],

        "training_examples": 1382,

        "validation_examples": 192,

        "test_examples": 212,

        "best_checkpoint": "checkpoint-173",

        "best_validation_loss": 0.5530955791,

        "overall_metrics": {

            "exact_match_percent": 5.19,

            "character_similarity_percent": 59.99,

            "token_f1_percent": 52.92,

            "numeric_match_percent": 99.06
        },

        "english_metrics": {

            "exact_match_percent": 10.38,

            "token_f1_percent": 66.35,

            "numeric_match_percent": 100.0,

            "ambiguity_flag_recall_percent": 0.0
        },

        "hindi_metrics": {

            "exact_match_percent": 0.0,

            "token_f1_percent": 39.49,

            "numeric_match_percent": 98.11,

            "ambiguity_flag_recall_percent": 100.0
        },

        "safety_gate_enabled": True,

        "offline_loading_configured": True,

        "clinical_validation": "Pending",

        "deployment_status": "Research prototype",

        "approved_for_patient_use": False
    }


# ==========================================
# 9. SELF TEST
# ==========================================

if __name__ == "__main__":

    import json

    from engines.abbreviation_engine import (
        resolve_abbreviation
    )

    manager = get_model_manager()

    passed = 0

    print("=" * 60)

    print("SIMPLIFICATION ENGINE TEST")

    print("=" * 60)

    try:

        # TEST 1: English simplification

        print("\nTEST 1: English simplification")

        result = simplify_instruction(

            "Monitor blood pressure daily for 5 days.",

            "English"
        )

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

        assert not result["clinical_accuracy_verified"]

        if result["blocked"]:

            assert result["prediction"] is None

        passed += 1

        print("Result: PASS")


        # TEST 2: Hindi simplification

        print("\nTEST 2: Hindi simplification")

        result = simplify_instruction(

            "Monitor blood pressure daily for 5 days.",

            "Hindi"
        )

        print(
            json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            )
        )

        assert result["inference_performed"]

        assert result["language"] == "Hindi"

        assert result["review_required"]

        assert not result["approved_for_patient_use"]

        if result["blocked"]:

            assert result["prediction"] is None

        passed += 1

        print("Result: PASS")


        # TEST 3: Ambiguous instruction

        print("\nTEST 3: Ambiguous instruction")

        result = simplify_instruction(

            "Take the prescribed medication OD.",

            "English"
        )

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

        assert "OD" in result[
            "safety"
        ]["ambiguous_abbreviations"]

        passed += 1

        print("Result: PASS")


        # TEST 4: Empty input

        print("\nTEST 4: Empty input")

        try:

            simplify_instruction(
                "",
                "English"
            )

        except ValueError as error:

            print("Validation:", error)

            passed += 1

            print("Result: PASS")

        else:

            raise AssertionError(
                "Empty input was accepted."
            )


        # TEST 5: Unsupported language

        print("\nTEST 5: Unsupported language")

        try:

            simplify_instruction(

                "Follow up after 7 days.",

                "French"
            )

        except ValueError as error:

            print("Validation:", error)

            passed += 1

            print("Result: PASS")

        else:

            raise AssertionError(
                "Unsupported language was accepted."
            )


        # TEST 6: Cross-engine model switching

        print("\nTEST 6: Cross-engine model switching")

        result = resolve_abbreviation(

            "Patient has a history of DM.",

            "DM",

            "v2"
        )

        assert result["inference_performed"]

        assert manager.active_model == "abbreviation_v2"

        result = simplify_instruction(

            "Avoid strenuous physical activity for 2 weeks.",

            "English"
        )

        assert result["inference_performed"]

        assert manager.active_model == "simplification_v2"

        assert not result["approved_for_patient_use"]

        passed += 1

        print("Result: PASS")


    finally:

        manager.unload_model()


    print("\n" + "=" * 60)

    print("SIMPLIFICATION ENGINE TEST SUMMARY")

    print("=" * 60)

    print("Total tests: 6")

    print("Passed:", passed)

    print("Failed:", 6 - passed)

    print("English inference: Enabled")

    print("Hindi inference: Enabled")

    print("Ambiguity safety gate: Enabled")

    print("Cross-engine model switching: Enabled")

    print("Clinical review required: Yes")

    print("Clinical deployment approved: No")

    assert passed == 6

    print("\nSIMPLIFICATION ENGINE TEST COMPLETED")
