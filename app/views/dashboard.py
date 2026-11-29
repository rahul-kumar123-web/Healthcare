
from textwrap import dedent

import pandas as pd
import streamlit as st

from engines.model_manager import get_model_manager

from engines.abbreviation_engine import (
    get_abbreviation_model_info
)

from engines.simplification_engine import (
    get_simplification_model_info
)


# ==========================================
# 1. PAGE NAVIGATION
# ==========================================

def navigate_to(page):

    st.session_state["navigation"] = page


# ==========================================
# 2. HTML RENDERING HELPER
# ==========================================

def render_html(content):

    st.html(dedent(content).strip())


# ==========================================
# 3. MAIN DASHBOARD
# ==========================================

def render_dashboard():

    abbreviation_info = (
        get_abbreviation_model_info()
    )

    simplification_info = (
        get_simplification_model_info()
    )

    manager = get_model_manager()

    status = manager.get_status()

    v1 = abbreviation_info["models"]["v1"]

    v2 = abbreviation_info["models"]["v2"]

    english = simplification_info["english_metrics"]

    hindi = simplification_info["hindi_metrics"]


    # ======================================
    # 4. PAGE HEADING
    # ======================================

    render_html("""
        <div class="page-title">
            Dashboard
        </div>

        <div class="page-subtitle">
            Healthcare SLM Clinical Documentation Assistant
        </div>
    """)


    # ======================================
    # 5. HERO SECTION
    # ======================================

    with st.container(border=True):

        st.caption(
            "AI-POWERED HEALTHCARE RESEARCH"
        )

        st.title(
            "Smarter Clinical Documentation"
        )

        st.write(
            "Resolve medical abbreviations using clinical "
            "context and simplify complex discharge "
            "instructions into English and Hindi."
        )

        st.caption(
            "Local language models | LoRA fine-tuning | "
            "Privacy-focused architecture"
        )

        st.warning(
            "Research prototype only. "
            "Not approved for clinical deployment."
        )


    # ======================================
    # 6. PROJECT OVERVIEW
    # ======================================

    st.subheader("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Base Models",
            "2"
        )

        st.caption("0.5B and 1.5B")

    with col2:

        st.metric(
            "MeDAL Records",
            "5,900"
        )

    with col3:

        st.metric(
            "Indian Examples",
            "111"
        )

        st.caption("100 primary + 11 additional")

    with col4:

        st.metric(
            "Languages",
            "2"
        )

        st.caption("English and Hindi")

    st.divider()


    # ======================================
    # 7. CLINICAL AI TOOLS
    # ======================================

    st.subheader("Clinical AI Tools")

    left, right = st.columns(2)

    with left:

        render_html("""
            <div class="feature-card">

                <div class="feature-icon">
                    🩺
                </div>

                <h3>
                    Medical Abbreviation Resolver
                </h3>

                <p>
                    Context-based medical abbreviation
                    resolution using Qwen2.5-0.5B.
                </p>

                <p>Selectable LoRA V1 and V2 models.</p>

                <p>Ambiguity safety gate enabled.</p>

                <p class="status-online">
                    Local Model Integrated
                </p>

            </div>
        """)

        st.button(
            "Open Abbreviation Resolver",

            key="open_abbreviation",

            width="stretch",

            on_click=navigate_to,

            args=("🩺 Abbreviation Resolver",)
        )

    with right:

        render_html("""
            <div class="feature-card">

                <div class="feature-icon">
                    🌐
                </div>

                <h3>
                    Clinical Instruction Simplifier
                </h3>

                <p>
                    Bilingual instruction simplification
                    using Qwen2.5-1.5B.
                </p>

                <p>English and Hindi inference.</p>

                <p>Numeric and language screening.</p>

                <p class="status-online">
                    Local Model Integrated
                </p>

            </div>
        """)

        st.button(
            "Open Instruction Simplifier",

            key="open_simplification",

            width="stretch",

            on_click=navigate_to,

            args=("🌐 Instruction Simplifier",)
        )

    st.divider()


    # ======================================
    # 8. ABBREVIATION MODEL PERFORMANCE
    # ======================================

    st.subheader(
        "Abbreviation Model Performance"
    )

    st.caption(
        "MeDAL held-out test dataset — 590 examples"
    )

    base_accuracy = 2.37

    v1_accuracy = v1["medal_accuracy"]

    v2_accuracy = v2["medal_accuracy"]

    m1, m2, m3 = st.columns(3)

    with m1:

        st.metric(
            "Base Model",
            f"{base_accuracy:.2f}%"
        )

    with m2:

        st.metric(
            "LoRA V1",

            f"{v1_accuracy:.2f}%",

            f"+{v1_accuracy - base_accuracy:.2f} pp"
        )

    with m3:

        st.metric(
            "LoRA V2",

            f"{v2_accuracy:.2f}%",

            f"+{v2_accuracy - base_accuracy:.2f} pp"
        )

    medal_chart = pd.DataFrame({

        "Model": [
            "Base Model",
            "LoRA V1",
            "LoRA V2"
        ],

        "Exact Match (%)": [

            base_accuracy,

            v1_accuracy,

            v2_accuracy
        ]
    })

    st.bar_chart(

        medal_chart,

        x="Model",

        y="Exact Match (%)",

        color="#0891B2",

        height=300
    )

    st.caption(
        "Percentage-point improvements are relative "
        "to the base model. These results are from "
        "raw model predictions before safety screening."
    )


    # ======================================
    # 9. INDIAN CLINICAL PERFORMANCE
    # ======================================

    st.subheader(
        "Indian Clinical Dataset Performance"
    )

    st.caption(
        "111 synthetic examples, including context "
        "and abstention examples."
    )

    i1, i2, i3 = st.columns(3)

    with i1:

        st.metric(
            "Base Model",
            "10.81%"
        )

    with i2:

        st.metric(

            "LoRA V1",

            f"{v1['indian_clinical_accuracy']:.2f}%"
        )

    with i3:

        st.metric(

            "LoRA V2",

            f"{v2['indian_clinical_accuracy']:.2f}%"
        )

    indian_chart = pd.DataFrame({

        "Model": [

            "Base Model",

            "LoRA V1",

            "LoRA V2"
        ],

        "Exact Match (%)": [

            10.81,

            v1["indian_clinical_accuracy"],

            v2["indian_clinical_accuracy"]
        ]
    })

    st.bar_chart(

        indian_chart,

        x="Model",

        y="Exact Match (%)",

        color="#0891B2",

        height=300
    )

    with st.expander(
        "Primary Indian Clinical Dataset — 100 Examples"
    ):

        st.table({

            "Model": [

                "Base Model",

                "LoRA V1",

                "LoRA V2"
            ],

            "Correct Predictions": [

                11,

                41,

                35
            ],

            "Exact Match": [

                "11.00%",

                "41.00%",

                "35.00%"
            ]
        })

    st.info(
        "V2 performed better on MeDAL, while V1 "
        "performed better on the synthetic Indian "
        "clinical dataset."
    )

    st.warning(
        "Raw model abstention recall: 0%. "
        "Neither fine-tuned abbreviation model "
        "correctly abstained on the 3 "
        "insufficient-context examples. "
        "The rule-based ambiguity gate is separate "
        "from raw model performance."
    )

    st.divider()


    # ======================================
    # 10. SIMPLIFICATION PERFORMANCE
    # ======================================

    st.subheader(
        "Bilingual Simplification Performance"
    )

    st.caption(
        "Qwen2.5-1.5B + LoRA V2 — "
        "212 held-out synthetic examples"
    )

    overall = simplification_info[
        "overall_metrics"
    ]

    p1, p2, p3 = st.columns(3)

    with p1:

        st.metric(

            "Overall Exact Match",

            f"{overall['exact_match_percent']:.2f}%"
        )

    with p2:

        st.metric(

            "Overall Token F1",

            f"{overall['token_f1_percent']:.2f}%"
        )

    with p3:

        st.metric(

            "Overall Numeric Match",

            f"{overall['numeric_match_percent']:.2f}%"
        )

    language_metrics = pd.DataFrame({

        "Metric": [

            "Test Examples",

            "Exact Match",

            "Token F1",

            "Numeric Match",

            "Raw Ambiguity Flag Recall"
        ],

        "English": [

            "106",

            f"{english['exact_match_percent']:.2f}%",

            f"{english['token_f1_percent']:.2f}%",

            f"{english['numeric_match_percent']:.2f}%",

            f"{english['ambiguity_flag_recall_percent']:.2f}%"
        ],

        "Hindi": [

            "106",

            f"{hindi['exact_match_percent']:.2f}%",

            f"{hindi['token_f1_percent']:.2f}%",

            f"{hindi['numeric_match_percent']:.2f}%",

            f"{hindi['ambiguity_flag_recall_percent']:.2f}%"
        ]
    })

    st.dataframe(

        language_metrics,

        hide_index=True,

        width="stretch"
    )

    bilingual_chart = pd.DataFrame({

        "Metric": [

            "Exact Match",

            "Token F1",

            "Numeric Match"
        ],

        "English": [

            english["exact_match_percent"],

            english["token_f1_percent"],

            english["numeric_match_percent"]
        ],

        "Hindi": [

            hindi["exact_match_percent"],

            hindi["token_f1_percent"],

            hindi["numeric_match_percent"]
        ]
    })

    st.bar_chart(

        bilingual_chart,

        x="Metric",

        y=["English", "Hindi"],

        color=["#0891B2", "#6366F1"],

        stack=False,

        height=320
    )

    st.warning(
        "Hindi generation quality remains limited. "
        "Numeric matching, token F1 and script "
        "screening do not establish clinical accuracy."
    )

    st.button(

        "View Detailed Model Performance",

        key="open_performance",

        width="stretch",

        on_click=navigate_to,

        args=("📊 Model Performance",)
    )

    st.divider()


    # ======================================
    # 11. DATASET OVERVIEW
    # ======================================

    st.subheader("Dataset Overview")

    d1, d2, d3 = st.columns(3)

    with d1:

        render_html("""
            <div class="feature-card">

                <div class="feature-icon">
                    📚
                </div>

                <h3>MeDAL Dataset</h3>

                <p>Processed Records: 5,900</p>

                <p>Training: 4,720</p>

                <p>Validation: 590</p>

                <p>Testing: 590</p>

            </div>
        """)

    with d2:

        render_html("""
            <div class="feature-card">

                <div class="feature-icon">
                    🇮🇳
                </div>

                <h3>Indian Clinical Dataset</h3>

                <p>Primary Examples: 100</p>

                <p>Context Examples: 5</p>

                <p>Abstention Examples: 6</p>

                <p>Total Examples: 111</p>

                <p>Primary Unique Abbreviations: 39</p>

                <p class="status-pending">
                    Clinician Review Pending
                </p>

            </div>
        """)

    with d3:

        render_html("""
            <div class="feature-card">

                <div class="feature-icon">
                    📝
                </div>

                <h3>Instruction Dataset V2</h3>

                <p>English Instructions: 893</p>

                <p>Hindi Instructions: 893</p>

                <p>Total Records: 1,786</p>

                <p>Training: 1,382</p>

                <p>Validation: 192</p>

                <p>Testing: 212</p>

                <p class="status-pending">
                    Clinician Review Pending
                </p>

            </div>
        """)

    st.caption(
        "Dataset counts are before training token-length "
        "filtering. Instruction V2 counts exclude "
        "quarantined examples."
    )

    st.divider()


    # ======================================
    # 12. MODEL TRAINING STATUS
    # ======================================

    st.subheader("Model Training Status")

    st.dataframe(

        pd.DataFrame({

            "Model": [

                "Abbreviation V1",

                "Abbreviation V2",

                "Simplification V2"
            ],

            "Base Model": [

                "Qwen2.5-0.5B",

                "Qwen2.5-0.5B",

                "Qwen2.5-1.5B"
            ],

            "Method": [

                "LoRA",

                "LoRA",

                "LoRA"
            ],

            "Training Status": [

                "Completed",

                "Completed",

                "Completed"
            ],

            "Integration": [

                "Integrated",

                "Integrated",

                "Integrated"
            ]
        }),

        hide_index=True,

        width="stretch"
    )

    st.divider()


    # ======================================
    # 13. SYSTEM CAPABILITIES
    # ======================================

    st.subheader("System Capabilities")

    s1, s2, s3 = st.columns(3)

    with s1:

        render_html("""
            <div class="feature-card">

                <div class="feature-icon">
                    🔒
                </div>

                <h3>Privacy Focused</h3>

                <p>
                    Local model and dataset storage.
                    On-premise deployment target.
                </p>

            </div>
        """)

    with s2:

        render_html("""
            <div class="feature-card">

                <div class="feature-icon">
                    ⚡
                </div>

                <h3>Lightweight AI</h3>

                <p>
                    Qwen2.5 models with
                    parameter-efficient LoRA
                    fine-tuning.
                </p>

                <p>
                    Sequential model loading
                    and switching.
                </p>

            </div>
        """)

    with s3:

        render_html("""
            <div class="feature-card">

                <div class="feature-icon">
                    🛡️
                </div>

                <h3>Safety Screening</h3>

                <p>
                    Input validation,
                    ambiguity detection,
                    numeric and language screening.
                </p>

                <p>
                    Mandatory clinician review.
                </p>

            </div>
        """)

    st.divider()


    # ======================================
    # 14. DEVELOPMENT ENVIRONMENT
    # ======================================

    st.subheader("Development Environment")

    h1, h2, h3 = st.columns(3)

    with h1:

        st.metric(
            "Development Processor",
            "Apple M4"
        )

    with h2:

        st.metric(
            "Unified Memory",
            "16 GB"
        )

    with h3:

        st.metric(

            "Runtime Device",

            status["device"].upper()
        )


    # ======================================
    # 15. LIVE MODEL MANAGER STATUS
    # ======================================

    st.subheader("Live Runtime Status")

    r1, r2, r3 = st.columns(3)

    with r1:

        st.metric(

            "Model Loaded",

            "Yes"
            if status["model_loaded"]
            else "No"
        )

    with r2:

        st.metric(

            "Precision",

            status["precision"]
        )

    with r3:

        st.metric(

            "Offline Configuration",

            "Enabled"

            if status["offline_loading_configured"]

            else "Disabled"
        )

    st.write(

        "**Active Model:**",

        status["active_model"]

        or "No model currently loaded"
    )

    memory = status.get("memory", {})

    if "allocated_gib" in memory:

        g1, g2, g3 = st.columns(3)

        with g1:

            st.metric(

                "MPS Allocated Memory",

                f"{memory['allocated_gib']:.2f} GiB"
            )

        with g2:

            st.metric(

                "MPS Driver Memory",

                f"{memory['driver_gib']:.2f} GiB"
            )

        with g3:

            if "recommended_gib" in memory:

                st.metric(

                    "Recommended Working Set",

                    f"{memory['recommended_gib']:.2f} GiB"
                )

    st.caption(
        "Runtime memory is a current snapshot, "
        "not peak memory usage. Apple MPS unified "
        "memory is different from dedicated CUDA VRAM."
    )

    st.button(

        "View System Information",

        key="open_system_info",

        width="stretch",

        on_click=navigate_to,

        args=("⚙️ System Information",)
    )

    st.divider()


    # ======================================
    # 16. PROJECT IMPLEMENTATION STATUS
    # ======================================

    st.subheader(
        "Project Implementation Status"
    )

    st.dataframe(

        pd.DataFrame({

            "Component": [

                "Dataset Preparation",

                "Model Training",

                "Automated Evaluation",

                "Medical Safety Validator",

                "Model Manager",

                "Abbreviation Engine",

                "Simplification Engine",

                "Streamlit Integration",

                "Frontend Testing",

                "Model Quantization",

                "Independent Offline Verification",

                "8 GB Target GPU Verification",

                "Final Documentation",

                "Clinical Validation"
            ],

            "Status": [

                "Completed",

                "Completed",

                "Completed",

                "Tests Passed",

                "Tests Passed",

                "Tests Passed",

                "Tests Passed",

                "Integrated",

                "Partially Tested",

                "Pending",

                "Pending",

                "Pending",

                "Pending",

                "Pending"
            ]
        }),

        hide_index=True,

        width="stretch"
    )

    st.divider()


    # ======================================
    # 17. CLINICAL SAFETY NOTICE
    # ======================================

    render_html("""
        <div class="safety-warning">

            <strong>
                ⚠ Clinical Safety Notice
            </strong>

            <br><br>

            Healthcare SLM is a research prototype.

            Do not enter real patient information.

            AI-generated predictions may be incorrect.

            Automated evaluation and rule-based
            screening do not establish clinical accuracy.

            All generated outputs require
            qualified clinician review.

            This system is not approved for
            diagnosis, treatment, medication decisions,
            or clinical deployment.

        </div>
    """)


    # ======================================
    # 18. FOOTER
    # ======================================

    render_html("""
        <div class="app-footer">

            Healthcare SLM v2.0 |

            Clinical Documentation Assistant |

            English and Hindi |

            Research Prototype © 2026

        </div>
    """)
