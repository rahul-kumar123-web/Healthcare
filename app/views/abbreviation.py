
from textwrap import dedent

import streamlit as st

from engines.abbreviation_engine import (
    resolve_abbreviation,
    get_abbreviation_model_info
)

from engines.model_manager import (
    get_model_manager
)


# ==========================================
# 1. MODEL OPTIONS
# ==========================================

MODEL_OPTIONS = {

    "V2 — MeDAL Optimized": "v2",

    "V1 — Indian Clinical Benchmark": "v1"
}


# ==========================================
# 2. LOAD SAMPLE EXAMPLES
# ==========================================

def load_example(text, abbreviation):

    st.session_state["clinical_context"] = text

    st.session_state["target_abbreviation"] = (
        abbreviation
    )

    st.session_state.pop(
        "abbreviation_result",
        None
    )


# ==========================================
# 3. CLEAR PREVIOUS RESULT
# ==========================================

def clear_result():

    st.session_state.pop(
        "abbreviation_result",
        None
    )


# ==========================================
# 4. RENDER PREDICTION RESULT
# ==========================================

def render_result(result):

    st.divider()

    st.subheader("AI Resolution Result")

    st.caption("Target Abbreviation")

    st.write(result["abbreviation"])

    # Safety gate result

    if result["blocked"]:

        st.warning(
            "Output Blocked — Clinician Review Required"
        )

        st.write(result["message"])

    else:

        st.caption("Unverified AI Predicted Full Form")

        st.text(result["prediction"])

        st.warning(
            "This is an unverified research prediction. "
            "Do not use it for patient care."
        )

    # Safety screening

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

    # Inference metrics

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

    # Prediction details

    with st.expander("Prediction Details"):

        st.write(

            "**Clinical Context:**",

            result["clinical_text"]
        )

        st.write(

            "**Model Version:**",

            result["model_version"].upper()
        )

        st.write(

            "**Model:**",

            result.get(
                "model",
                result["model_key"]
            )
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

            result.get(
                "input_tokens",
                "N/A"
            )
        )

        st.write(

            "**Output Tokens:**",

            result.get(
                "output_tokens",
                "N/A"
            )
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
# 5. MAIN ABBREVIATION PAGE
# ==========================================

def render_abbreviation():

    # Page heading

    st.html(dedent("""
        <div class="page-title">
            Medical Abbreviation Resolver
        </div>

        <div class="page-subtitle">
            Resolve medical abbreviations using
            locally trained language models.
        </div>
    """).strip())

    st.info(
        "Research demonstration only. "
        "Use synthetic clinical sentences. "
        "Do not enter real patient information."
    )

    left, right = st.columns([2, 1])

    # ======================================
    # 6. CLINICAL INPUT SECTION
    # ======================================

    with left:

        st.subheader("Clinical Input")

        selected_model = st.selectbox(

            "Select Abbreviation Model",

            options=list(MODEL_OPTIONS.keys()),

            key="abbreviation_model_selection",

            on_change=clear_result
        )

        model_version = MODEL_OPTIONS[
            selected_model
        ]

        if model_version == "v2":

            st.caption(
                "V2 achieved higher exact-match accuracy "
                "on the MeDAL test dataset."
            )

        else:

            st.caption(
                "V1 achieved higher exact-match accuracy "
                "on the synthetic Indian clinical dataset."
            )

        clinical_text = st.text_area(

            "Clinical Context",

            placeholder="Enter synthetic clinical text...",

            height=200,

            max_chars=4000,

            key="clinical_context",

            on_change=clear_result
        )

        abbreviation = st.text_input(

            "Target Abbreviation",

            placeholder="Example: DM, HTN, SOB, OD",

            max_chars=30,

            key="target_abbreviation",

            on_change=clear_result
        )

        synthetic_confirmed = st.checkbox(

            "I confirm that this input is synthetic "
            "and contains no real patient information.",

            key="abbreviation_synthetic_confirmed",

            on_change=clear_result
        )

        resolve_button = st.button(

            "🔍 Resolve Abbreviation",

            width="stretch",

            key="resolve_abbreviation",

            type="primary",

            disabled=not synthetic_confirmed
        )

        if not synthetic_confirmed:

            st.caption(
                "Confirm synthetic research input "
                "to enable inference."
            )

        # ==================================
        # 7. MODEL INFERENCE
        # ==================================

        if resolve_button:

            clear_result()

            try:

                with st.spinner(
                    "Validating input and running "
                    "the local AI model..."
                ):

                    result = resolve_abbreviation(

                        clinical_text,

                        abbreviation,

                        model_version=model_version
                    )

                st.session_state[
                    "abbreviation_result"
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

                    f"Error type: "
                    f"{type(error).__name__}"
                )

        # Render stored result

        if (
            synthetic_confirmed

            and "abbreviation_result"
            in st.session_state
        ):

            render_result(

                st.session_state[
                    "abbreviation_result"
                ]
            )

    # ======================================
    # 8. MODEL INFORMATION SECTION
    # ======================================

    with right:

        st.subheader("Model Information")

        model_info = get_abbreviation_model_info()

        selected_metrics = model_info["models"][
            model_version
        ]

        st.html(dedent(f"""
            <div class="feature-card">

                <div class="feature-icon">🧠</div>

                <h3>Healthcare SLM</h3>

                <p>Base Model: Qwen2.5-0.5B-Instruct</p>

                <p>Fine-tuning: LoRA {model_version.upper()}</p>

                <p>Dataset: MeDAL</p>

                <p class="status-online">
                    Local Inference Configured
                </p>

            </div>
        """).strip())

        st.metric(

            "MeDAL Test Accuracy",

            f"{selected_metrics['medal_accuracy']:.2f}%"
        )

        st.caption(
            "Exact match on 590 held-out MeDAL examples."
        )

        st.metric(

            "Indian Clinical Accuracy",

            f"{selected_metrics['indian_clinical_accuracy']:.2f}%"
        )

        st.caption(
            "Exact match on 111 synthetic examples. "
            "Clinician validation is pending."
        )

        st.metric(

            "Raw Model Abstention Recall",

            f"{model_info['raw_model_abstention_recall']:.1f}%"
        )

        st.caption(
            "Neither model correctly abstained on "
            "the 3 insufficient-context test examples."
        )

        # Current model manager status

        manager = get_model_manager()

        status = manager.get_status()

        with st.expander("Runtime Status"):

            st.write(

                "**Device:**",

                status["device"].upper()
            )

            st.write(

                "**Precision:**",

                status["precision"]
            )

            st.write(

                "**Active Model:**",

                status["active_model"]
                or "No model loaded"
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

        st.warning(
            "Research prototype. Neither model is "
            "validated for clinical deployment."
        )

        # ==================================
        # 9. COMMON ABBREVIATIONS
        # ==================================

        st.subheader("Common Abbreviations")

        st.table({

            "Abbreviation": [

                "DM", "HTN", "SOB",

                "OD", "BD", "TDS",

                "QID", "HS", "PRN"
            ],

            "Possible Meaning": [

                "Diabetes mellitus",

                "Hypertension",

                "Shortness of breath",

                "Once daily / Right eye",

                "Twice daily",

                "Three times daily",

                "Four times daily",

                "At bedtime",

                "As needed"
            ],

            "Safety Gate": [

                "Screen",

                "Screen",

                "Screen",

                "Blocked",

                "Blocked",

                "Blocked",

                "Blocked",

                "Blocked",

                "Blocked"
            ]
        })

        st.caption(
            "Illustrative meanings only. "
            "Unlisted ambiguities may not be detected."
        )

    # ======================================
    # 10. SYNTHETIC DEMONSTRATION EXAMPLES
    # ======================================

    st.divider()

    st.subheader("Try Sample Examples")

    st.caption(
        "Select a synthetic example to populate "
        "the clinical input fields."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.button(

            "Diabetes Example",

            width="stretch",

            key="sample_diabetes",

            on_click=load_example,

            args=(

                "Patient has a history of DM.",

                "DM"
            )
        )

        st.button(

            "Hypertension Example",

            width="stretch",

            key="sample_hypertension",

            on_click=load_example,

            args=(

                "Patient has a history of HTN.",

                "HTN"
            )
        )

        st.button(

            "Prescription Example",

            width="stretch",

            key="sample_prescription",

            on_click=load_example,

            args=(

                "Prescription: Take the prescribed tablet OD.",

                "OD"
            )
        )

    with col2:

        st.button(

            "Respiratory Example",

            width="stretch",

            key="sample_respiratory",

            on_click=load_example,

            args=(

                "Patient reports SOB during physical activity.",

                "SOB"
            )
        )

        st.button(

            "Ophthalmology Example",

            width="stretch",

            key="sample_ophthalmology",

            on_click=load_example,

            args=(

                "Ophthalmology: Apply prescribed eye drops to OD.",

                "OD"
            )
        )

        st.button(

            "Ambiguous Example",

            width="stretch",

            key="sample_ambiguous",

            on_click=load_example,

            args=(

                "Patient record mentions OD.",

                "OD"
            )
        )

    # ======================================
    # 11. CLINICAL SAFETY NOTICE
    # ======================================

    st.html(dedent("""
        <div class="safety-warning">

            <strong>⚠ Clinical Safety Notice</strong>

            <br><br>

            Medical abbreviations can have multiple meanings.

            AI-generated predictions may be incorrect.

            Rule-based screening does not guarantee
            medical correctness.

            All predictions require qualified clinician review.

            Do not enter real patient information.

            Do not use predictions for diagnosis,
            treatment or medication decisions.

            This application is a research prototype
            and is not approved for clinical deployment.

        </div>
    """).strip())

    # ======================================
    # 12. FOOTER
    # ======================================

    st.html(dedent("""
        <div class="app-footer">

            Healthcare SLM v2.0 |

            Medical Abbreviation Resolver |

            Local AI Inference |

            Research Only

        </div>
    """).strip())
