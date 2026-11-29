
from textwrap import dedent

import streamlit as st

from engines.simplification_engine import (
    simplify_instruction,
    get_simplification_model_info
)

from engines.model_manager import (
    get_model_manager
)


# ==========================================
# 1. CLEAR PREVIOUS RESULT
# ==========================================

def clear_result():

    st.session_state.pop(
        "simplification_result",
        None
    )


# ==========================================
# 2. LOAD SAMPLE INSTRUCTION
# ==========================================

def load_instruction(instruction):

    st.session_state[
        "clinical_instruction"
    ] = instruction

    clear_result()


# ==========================================
# 3. RENDER SIMPLIFICATION RESULT
# ==========================================

def render_result(result):

    st.divider()

    st.subheader("AI Simplification Result")

    st.caption("Original Instruction")

    st.text(
        result["original_instruction"]
    )

    st.caption("Selected Output Language")

    st.write(result["language"])

    # Output handling

    if result["blocked"]:

        st.warning(
            "Output Blocked — Clinician Review Required"
        )

        st.write(result["message"])

    else:

        st.caption(
            "Unverified AI Simplified Instruction"
        )

        st.text(result["prediction"])

        st.warning(
            "This is an unverified research draft. "
            "Do not use it for patient care."
        )


    # ======================================
    # 4. SAFETY SCREENING RESULTS
    # ======================================

    safety = result["safety"]

    st.subheader("Safety Screening")

    if safety["screening_passed"]:

        st.info(
            "Basic rule-based screening passed. "
            "Medical correctness is not verified."
        )

    else:

        st.warning(
            "Safety screening flagged this request."
        )

    for warning in safety.get("warnings", []):

        st.warning(warning)

    ambiguous = safety.get(
        "ambiguous_abbreviations",
        []
    )

    if ambiguous:

        st.write(

            "**Potentially ambiguous abbreviations:**",

            ", ".join(ambiguous)
        )


    # Numeric validation

    numeric = safety.get(
        "numeric_validation"
    )

    if numeric is not None:

        if numeric["passed"]:

            st.write(
                "Numeric screening: Passed"
            )

        else:

            st.warning(
                "Numeric screening failed."
            )

        with st.expander(
            "Numeric Validation Details"
        ):

            st.write(
                "Original numbers:",
                numeric["original_numbers"]
            )

            st.write(
                "Predicted numbers:",
                numeric["predicted_numbers"]
            )

            st.write(
                "Missing numbers:",
                numeric["missing_numbers"]
            )

            st.write(
                "Added numbers:",
                numeric["added_numbers"]
            )

        st.caption(
            "Matching numbers does not verify dosage, "
            "frequency, units or medical meaning."
        )

    else:

        st.caption(
            "Numeric screening: Not performed"
        )


    # Language validation

    language_pass = safety.get(
        "language_screen_pass"
    )

    if not result["inference_performed"]:

        st.caption(
            "Language screening: Not performed"
        )

    elif language_pass:

        st.write(
            "Language script screening: Passed"
        )

    else:

        st.warning(
            "Language script screening failed."
        )

    st.caption(
        "Script screening does not verify "
        "grammar or translation accuracy."
    )


    # ======================================
    # 5. INFERENCE METRICS
    # ======================================

    metric1, metric2 = st.columns(2)

    with metric1:

        st.metric(

            "Inference Time",

            (
                f"{result['inference_seconds']:.3f} sec"

                if result["inference_performed"]

                else "Not performed"
            )
        )

    with metric2:

        st.metric(

            "Processing Device",

            result.get(
                "device",
                "Not used"
            ).upper()
        )


    # ======================================
    # 6. PREDICTION DETAILS
    # ======================================

    with st.expander("Prediction Details"):

        st.write(
            "**Model:**",
            result.get(
                "model",
                result["model_key"]
            )
        )

        st.write(
            "**Output Language:**",
            result["language"]
        )

        st.write(
            "**Status:**",
            result["status"]
        )

        st.write(
            "**Inference Performed:**",
            "Yes"
            if result["inference_performed"]
            else "No"
        )

        st.write(
            "**Input Tokens:**",
            result.get("input_tokens", "N/A")
        )

        st.write(
            "**Output Tokens:**",
            result.get("output_tokens", "N/A")
        )

        st.write(
            "**Precision:**",
            result.get("precision", "N/A")
        )

        st.write(
            "**Clinician Review Required:** Yes"
        )

        st.write(
            "**Clinical Accuracy Verified:** No"
        )

        st.write(
            "**Approved for Patient Use:** No"
        )

        st.write(
            "**Inference Mode:** Local research prototype"
        )


# ==========================================
# 7. MAIN SIMPLIFICATION PAGE
# ==========================================

def render_simplification():

    # Page heading

    st.html(dedent("""
        <div class="page-title">
            Clinical Instruction Simplifier
        </div>

        <div class="page-subtitle">
            Simplify complex clinical instructions
            into English and Hindi using a locally
            trained language model.
        </div>
    """).strip())

    st.info(
        "Research demonstration only. "
        "Use synthetic clinical instructions. "
        "Do not enter real patient information."
    )

    left, right = st.columns([2, 1])


    # ======================================
    # 8. CLINICAL INPUT SECTION
    # ======================================

    with left:

        st.subheader("Clinical Instruction")

        clinical_instruction = st.text_area(

            "Original Instruction",

            placeholder=(
                "Enter a synthetic clinical instruction..."
            ),

            height=200,

            max_chars=4000,

            key="clinical_instruction",

            on_change=clear_result
        )

        language = st.selectbox(

            "Select Output Language",

            ["English", "Hindi"],

            key="output_language",

            on_change=clear_result
        )

        if language == "Hindi":

            st.warning(
                "Hindi model quality is limited. "
                "Generated text may contain incorrect "
                "translations or medical information."
            )

        synthetic_confirmed = st.checkbox(

            "I confirm that this input is synthetic "
            "and contains no real patient information.",

            key="simplification_synthetic_confirmed",

            on_change=clear_result
        )

        simplify_button = st.button(

            "✨ Simplify Instruction",

            width="stretch",

            key="simplify_instruction",

            type="primary",

            disabled=not synthetic_confirmed
        )

        if not synthetic_confirmed:

            st.caption(
                "Confirm synthetic research input "
                "to enable inference."
            )


        # ==================================
        # 9. LIVE MODEL INFERENCE
        # ==================================

        if simplify_button:

            clear_result()

            try:

                with st.spinner(
                    "Validating instruction and "
                    "running the local AI model..."
                ):

                    result = simplify_instruction(

                        clinical_instruction,

                        language
                    )

                st.session_state[
                    "simplification_result"
                ] = result

            except ValueError as error:

                st.warning(str(error))

            except FileNotFoundError:

                st.error(
                    "Required local model files "
                    "could not be found."
                )

            except Exception as error:

                st.error(
                    "Model inference failed. "
                    "Please check the local model configuration."
                )

                st.caption(
                    f"Error type: {type(error).__name__}"
                )


        # Render stored result

        if (
            synthetic_confirmed

            and "simplification_result"
            in st.session_state
        ):

            render_result(

                st.session_state[
                    "simplification_result"
                ]
            )


    # ======================================
    # 10. MODEL INFORMATION
    # ======================================

    with right:

        st.subheader("Model Information")

        model_info = (
            get_simplification_model_info()
        )

        st.html(dedent("""
            <div class="feature-card">

                <div class="feature-icon">🌐</div>

                <h3>Bilingual Simplifier V2</h3>

                <p>
                    Base Model: Qwen2.5-1.5B-Instruct
                </p>

                <p>Fine-tuning: LoRA V2</p>

                <p>Languages: English and Hindi</p>

                <p>Precision: Float32</p>

                <p class="status-online">
                    Local Inference Configured
                </p>

            </div>
        """).strip())


        # ==================================
        # 11. MODEL PERFORMANCE
        # ==================================

        st.subheader("Model Performance")

        if language == "English":

            metrics = model_info[
                "english_metrics"
            ]

        else:

            metrics = model_info[
                "hindi_metrics"
            ]

        st.metric(

            f"{language} Exact Match",

            f"{metrics['exact_match_percent']:.2f}%"
        )

        st.metric(

            f"{language} Token F1",

            f"{metrics['token_f1_percent']:.2f}%"
        )

        st.metric(

            "Numeric Match",

            f"{metrics['numeric_match_percent']:.2f}%"
        )

        st.metric(

            "Raw Ambiguity Flag Recall",

            f"{metrics['ambiguity_flag_recall_percent']:.2f}%"
        )

        st.caption(
            "Results from 106 held-out synthetic "
            f"{language} examples, before the "
            "rule-based safety gate."
        )

        st.warning(
            "These automated metrics do not "
            "represent verified clinical accuracy."
        )


        # ==================================
        # 12. DATASET INFORMATION
        # ==================================

        st.subheader("Dataset Information")

        st.metric(
            "Training Examples",
            f"{model_info['training_examples']:,}"
        )

        st.metric(
            "Validation Examples",
            model_info["validation_examples"]
        )

        st.metric(
            "Test Examples",
            model_info["test_examples"]
        )

        st.caption(
            "Bilingual synthetic dataset. "
            "Clinical review pending."
        )


        # ==================================
        # 13. RUNTIME INFORMATION
        # ==================================

        manager = get_model_manager()

        status = manager.get_status()

        with st.expander("Runtime Status"):

            st.write(
                "**Device:**",
                status["device"].upper()
            )

            st.write(
                "**Active Model:**",
                status["active_model"]
                or "No model loaded"
            )

            st.write(
                "**Precision:**",
                status["precision"]
            )

            st.write(
                "**Best Checkpoint:**",
                model_info["best_checkpoint"]
            )

            st.write(
                "**Best Validation Loss:**",
                round(
                    model_info["best_validation_loss"],
                    4
                )
            )

            st.write(
                "**Offline Loading Configured:** Yes"
            )

            memory = status.get("memory", {})

            if "allocated_gib" in memory:

                st.metric(

                    "MPS Allocated Memory",

                    f"{memory['allocated_gib']:.2f} GiB"
                )

            if "driver_gib" in memory:

                st.metric(

                    "MPS Driver Memory",

                    f"{memory['driver_gib']:.2f} GiB"
                )


    # ======================================
    # 14. SYNTHETIC SAMPLE INSTRUCTIONS
    # ======================================

    st.divider()

    st.subheader("Try Sample Instructions")

    st.caption(
        "Select a synthetic instruction to "
        "populate the input field."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.button(

            "💊 Medication",

            width="stretch",

            key="simplify_sample_medication",

            on_click=load_instruction,

            args=(
                "Take prescribed medication BD after meals.",
            )
        )

        st.button(

            "⚠ Ambiguous Instruction",

            width="stretch",

            key="simplify_sample_ambiguous",

            on_click=load_instruction,

            args=(
                "Take the prescribed medication OD.",
            )
        )

    with col2:

        st.button(

            "🏥 Follow-up",

            width="stretch",

            key="simplify_sample_followup",

            on_click=load_instruction,

            args=(
                "Follow up in OPD after 7 days.",
            )
        )

        st.button(

            "🚶 Physical Activity",

            width="stretch",

            key="simplify_sample_activity",

            on_click=load_instruction,

            args=(
                "Avoid strenuous physical activity for 2 weeks.",
            )
        )

    with col3:

        st.button(

            "❤️ Health Monitoring",

            width="stretch",

            key="simplify_sample_monitoring",

            on_click=load_instruction,

            args=(
                "Monitor blood pressure daily for 5 days.",
            )
        )

        st.button(

            "🩹 Wound Care",

            width="stretch",

            key="simplify_sample_wound",

            on_click=load_instruction,

            args=(
                "Keep the wound clean and dry.",
            )
        )


    # ======================================
    # 15. ILLUSTRATIVE BILINGUAL EXAMPLE
    # ======================================

    st.divider()

    st.subheader(
        "Example of Bilingual Simplification"
    )

    st.caption(
        "Manually written illustrative example. "
        "Not a live model prediction."
    )

    st.markdown("**Original Instruction**")

    st.info(
        "Monitor blood pressure daily."
    )

    english_col, hindi_col = st.columns(2)

    with english_col:

        st.markdown("### English")

        st.html(dedent("""
            <div class="result-card">
                Check your blood pressure every day.
            </div>
        """).strip())

    with hindi_col:

        st.markdown("### Hindi")

        st.html(dedent("""
            <div class="result-card">
                हर दिन अपना ब्लड प्रेशर जाँचें।
            </div>
        """).strip())


    # ======================================
    # 16. CLINICAL SAFETY REQUIREMENTS
    # ======================================

    st.divider()

    st.subheader("Clinical Safety Requirements")

    st.markdown("""
        - Preserve original medical information.
        - Preserve dosage and frequency.
        - Preserve treatment duration.
        - Preserve conditions and warnings.
        - Do not add new medical advice.
        - Flag ambiguous instructions for clinician review.
    """)

    st.caption(
        "These are design requirements. "
        "Complete compliance has not been verified."
    )

    st.html(dedent("""
        <div class="safety-warning">

            <strong>⚠ Clinical Safety Notice</strong>

            <br><br>

            This application is a research prototype.

            Do not enter real patient information.

            AI-generated instructions may contain errors.

            Rule-based screening does not guarantee
            medical correctness.

            All generated drafts require qualified
            clinician review.

            This application is not approved for
            clinical deployment or patient use.

        </div>
    """).strip())


    # ======================================
    # 17. FOOTER
    # ======================================

    st.html(dedent("""
        <div class="app-footer">

            Healthcare SLM v2.0 |

            Clinical Instruction Simplifier |

            English and Hindi |

            Local AI Inference |

            Research Only

        </div>
    """).strip())
