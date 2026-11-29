
import re
import unicodedata

from collections import Counter


# ==========================================
# 1. SAFETY CONFIGURATION
# ==========================================

MAX_INPUT_LENGTH = 4000

MAX_OUTPUT_LENGTH = 4000

SUPPORTED_LANGUAGES = {
    "english",
    "hindi"
}

AMBIGUOUS_ABBREVIATIONS = {

    "OD", "BD", "TDS", "QID",

    "HS", "SOS", "PRN",

    "MS", "CP", "RA",

    "PT", "OT", "D/C",

    "AC", "PC", "SC",

    "IU", "U", "QD", "QOD"
}

REVIEW_PREFIXES = [

    "clinician review required",

    "insufficient context",

    "डॉक्टर से पुष्टि आवश्यक है",

    "चिकित्सक से पुष्टि आवश्यक है"
]


# ==========================================
# 2. TEXT NORMALIZATION
# ==========================================

def normalize_text(text):

    text = unicodedata.normalize(
        "NFKC",
        text
    )

    return " ".join(
        text.casefold().strip().split()
    )


# ==========================================
# 3. INPUT VALIDATION
# ==========================================

def validate_input(text, language=None):

    errors = []

    if not isinstance(text, str):

        return {
            "valid": False,
            "errors": ["Input must be text."]
        }

    text = text.strip()

    if not text:

        errors.append(
            "Clinical input cannot be empty."
        )

    if len(text) > MAX_INPUT_LENGTH:

        errors.append(
            "Clinical input exceeds 4000 characters."
        )

    if text and not any(
        char.isalpha() for char in text
    ):

        errors.append(
            "Clinical input must contain readable text."
        )

    reserved_tokens = [

        "[TARGET]",
        "[/TARGET]",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>"
    ]

    if any(
        token.casefold() in text.casefold()
        for token in reserved_tokens
    ):

        errors.append(
            "Reserved model tokens are not allowed."
        )

    if language is not None:

        if (
            not isinstance(language, str)
            or language.lower() not in SUPPORTED_LANGUAGES
        ):

            errors.append(
                "Only English and Hindi are supported."
            )

    return {

        "valid": len(errors) == 0,

        "errors": errors
    }


# ==========================================
# 4. AMBIGUOUS ABBREVIATION DETECTION
# ==========================================

def detect_ambiguous_abbreviations(text):

    detected = []

    for abbreviation in sorted(
        AMBIGUOUS_ABBREVIATIONS
    ):

        pattern = (

            r"(?<!\w)"

            + re.escape(abbreviation)

            + r"(?!\w)"
        )

        if re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        ):

            detected.append(abbreviation)

    return detected


# ==========================================
# 5. ABBREVIATION INPUT VALIDATION
# ==========================================

def validate_abbreviation_input(
    text,
    abbreviation
):

    result = validate_input(text)

    errors = result["errors"]

    if not isinstance(abbreviation, str):

        errors.append(
            "Abbreviation must be text."
        )

    else:

        abbreviation = abbreviation.strip()

        if not abbreviation:

            errors.append(
                "Enter an abbreviation."
            )

        elif len(abbreviation) > 30:

            errors.append(
                "Abbreviation is too long."
            )

        elif isinstance(text, str):

            pattern = (

                r"(?<!\w)"

                + re.escape(abbreviation)

                + r"(?!\w)"
            )

            matches = re.findall(

                pattern,

                text,

                flags=re.IGNORECASE
            )

            if len(matches) != 1:

                errors.append(
                    "The abbreviation must appear "
                    "exactly once in the clinical text."
                )

    return {

        "valid": len(errors) == 0,

        "errors": errors
    }


# ==========================================
# 6. NUMBER EXTRACTION
# ==========================================

def normalize_digits(text):

    characters = []

    for character in text:

        try:

            characters.append(
                str(
                    unicodedata.decimal(character)
                )
            )

        except (ValueError, TypeError):

            characters.append(character)

    return "".join(characters)


def extract_numbers(text):

    text = normalize_digits(text)

    numbers = re.findall(

        r"\d+(?:\.\d+)?",

        text
    )

    return Counter(numbers)


# ==========================================
# 7. NUMERIC INFORMATION SCREENING
# ==========================================

def validate_numeric_information(
    original,
    prediction
):

    original_numbers = extract_numbers(
        original
    )

    predicted_numbers = extract_numbers(
        prediction
    )

    missing = (
        original_numbers - predicted_numbers
    )

    added = (
        predicted_numbers - original_numbers
    )

    return {

        "passed": (
            original_numbers == predicted_numbers
        ),

        "original_numbers": dict(
            original_numbers
        ),

        "predicted_numbers": dict(
            predicted_numbers
        ),

        "missing_numbers": dict(missing),

        "added_numbers": dict(added)
    }


# ==========================================
# 8. LANGUAGE SCREENING
# ==========================================

def validate_language(
    prediction,
    language
):

    letters = [

        character

        for character in prediction

        if character.isalpha()
    ]

    if not letters:

        return False

    devanagari_count = sum(

        "\u0900" <= character <= "\u097F"

        for character in letters
    )

    latin_count = sum(

        "LATIN" in unicodedata.name(
            character,
            ""
        )

        for character in letters
    )

    devanagari_ratio = (
        devanagari_count / len(letters)
    )

    latin_ratio = (
        latin_count / len(letters)
    )

    language = language.lower()

    if language == "hindi":

        return devanagari_ratio >= 0.50

    if language == "english":

        return latin_ratio >= 0.90

    return False


# ==========================================
# 9. CLINICIAN REVIEW DETECTION
# ==========================================

def has_review_flag(prediction):

    normalized = normalize_text(
        prediction
    )

    return any(

        normalized.startswith(
            normalize_text(prefix)
        )

        for prefix in REVIEW_PREFIXES
    )


# ==========================================
# 10. BASIC OUTPUT VALIDATION
# ==========================================

def validate_output(prediction):

    warnings = []

    if not isinstance(prediction, str):

        return {

            "valid": False,

            "warnings": [
                "Model returned an invalid output."
            ]
        }

    if not prediction.strip():

        warnings.append(
            "Model returned an empty output."
        )

    if len(prediction) > MAX_OUTPUT_LENGTH:

        warnings.append(
            "Model output exceeds the allowed length."
        )

    if any(

        token in prediction

        for token in [
            "<|im_start|>",
            "<|im_end|>",
            "[TARGET]",
            "[/TARGET]"
        ]

    ):

        warnings.append(
            "Unexpected model tokens detected."
        )

    return {

        "valid": len(warnings) == 0,

        "warnings": warnings
    }


# ==========================================
# 11. SIMPLIFICATION SAFETY SCREENING
# ==========================================

def screen_simplification(
    original,
    prediction,
    language
):

    input_result = validate_input(
        original,
        language
    )

    output_result = validate_output(
        prediction
    )

    warnings = (

        input_result["errors"]

        + output_result["warnings"]
    )

    numeric_result = None

    language_pass = False

    ambiguous = []

    review_flag = False

    if input_result["valid"]:

        ambiguous = (
            detect_ambiguous_abbreviations(
                original
            )
        )

    if (
        input_result["valid"]
        and output_result["valid"]
    ):

        numeric_result = (
            validate_numeric_information(
                original,
                prediction
            )
        )

        if not numeric_result["passed"]:

            warnings.append(
                "Numerical information may have "
                "been changed, omitted or added."
            )

        language_pass = validate_language(
            prediction,
            language
        )

        if not language_pass:

            warnings.append(
                "Output language screening failed."
            )

        review_flag = has_review_flag(
            prediction
        )

        if review_flag:

            warnings.append(
                "Model requested clinician clarification."
            )

    if ambiguous:

        warnings.append(

            "Potentially ambiguous abbreviations: "

            + ", ".join(ambiguous)

            + ". Confirm their meaning with a clinician."
        )

    return {

        "status": (
            "Flagged for clinician review"
            if warnings
            else "Unverified AI draft"
        ),

        "screening_passed": len(warnings) == 0,

        "warnings": warnings,

        "ambiguous_abbreviations": ambiguous,

        "numeric_validation": numeric_result,

        "language_screen_pass": language_pass,

        "model_review_flag": review_flag,

        "review_required": True,

        "clinical_accuracy_verified": False,

        "approved_for_patient_use": False
    }


# ==========================================
# 12. ABBREVIATION SAFETY SCREENING
# ==========================================

def screen_abbreviation(
    text,
    abbreviation,
    prediction
):

    input_result = validate_abbreviation_input(
        text,
        abbreviation
    )

    output_result = validate_output(
        prediction
    )

    warnings = (

        input_result["errors"]

        + output_result["warnings"]
    )

    ambiguous = []

    if input_result["valid"]:

        ambiguous = (
            detect_ambiguous_abbreviations(
                text
            )
        )

        if abbreviation.upper().strip() in ambiguous:

            warnings.append(
                "The requested abbreviation may have "
                "multiple clinical meanings."
            )

    if output_result["valid"]:

        if has_review_flag(prediction):

            warnings.append(
                "Model requested additional context."
            )

    return {

        "status": (
            "Flagged for clinician review"
            if warnings
            else "Unverified AI draft"
        ),

        "screening_passed": len(warnings) == 0,

        "warnings": warnings,

        "ambiguous_abbreviations": ambiguous,

        "review_required": True,

        "clinical_accuracy_verified": False,

        "approved_for_patient_use": False
    }


# ==========================================
# 13. SELF TEST
# ==========================================

if __name__ == "__main__":

    import json

    print("=" * 60)
    print("HEALTHCARE SLM SAFETY VALIDATOR TEST")
    print("=" * 60)

    test_cases = [

        {
            "name": "Correct numeric information",

            "original":
                "Monitor blood pressure daily for 5 days.",

            "prediction":
                "Check your blood pressure every day for 5 days.",

            "language": "English",

            "expected": True
        },

        {
            "name": "Incorrect duration",

            "original":
                "Monitor blood pressure daily for 5 days.",

            "prediction":
                "Check your blood pressure daily for 10 days.",

            "language": "English",

            "expected": False
        },

        {
            "name": "Ambiguous medication instruction",

            "original":
                "Take the prescribed medication OD.",

            "prediction":
                "Take your prescribed medicine at night.",

            "language": "English",

            "expected": False
        },

        {
            "name": "Hindi language screening",

            "original":
                "Monitor blood pressure daily for 5 days.",

            "prediction":
                "5 दिनों तक हर दिन अपना ब्लड प्रेशर जांचें।",

            "language": "Hindi",

            "expected": True
        },

        {
            "name": "Wrong output language",

            "original":
                "Monitor blood pressure daily for 5 days.",

            "prediction":
                "Check blood pressure daily for 5 days.",

            "language": "Hindi",

            "expected": False
        },

        {
            "name": "Empty model output",

            "original":
                "Follow up after 7 days.",

            "prediction": "",

            "language": "English",

            "expected": False
        }
    ]

    passed_tests = 0

    for case in test_cases:

        result = screen_simplification(

            case["original"],

            case["prediction"],

            case["language"]
        )

        passed = (

            result["screening_passed"]
            == case["expected"]

            and result["review_required"]

            and not result["approved_for_patient_use"]
        )

        passed_tests += int(passed)

        print("\nTest:", case["name"])

        print(
            "Result:",
            "PASS" if passed else "FAIL"
        )

        print(
            json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            )
        )

    abbreviation_result = screen_abbreviation(

        "Patient advised OD.",

        "OD",

        "Once daily"
    )

    abbreviation_pass = (

        not abbreviation_result["screening_passed"]

        and abbreviation_result["review_required"]

        and not abbreviation_result[
            "approved_for_patient_use"
        ]
    )

    passed_tests += int(abbreviation_pass)

    print("\nTest: Ambiguous abbreviation")

    print(
        "Result:",
        "PASS" if abbreviation_pass else "FAIL"
    )

    total_tests = len(test_cases) + 1

    print("\n" + "=" * 60)

    print("SAFETY VALIDATOR TEST SUMMARY")

    print("=" * 60)

    print("Total tests:", total_tests)

    print("Passed:", passed_tests)

    print("Failed:", total_tests - passed_tests)

    print("Mandatory clinician review: Enabled")

    print("Clinical deployment approved: No")

    if passed_tests != total_tests:

        raise SystemExit(
            "SAFETY VALIDATOR TEST FAILED"
        )

    print("\nSAFETY VALIDATOR TEST COMPLETED")
