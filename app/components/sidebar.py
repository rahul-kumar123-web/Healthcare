
from textwrap import dedent

import streamlit as st

from engines.model_manager import get_model_manager


# ==========================================
# 1. SIDEBAR
# ==========================================

def render_sidebar():

    manager = get_model_manager()

    status = manager.get_status()

    with st.sidebar:

        # ==================================
        # 2. APPLICATION BRANDING
        # ==================================

        st.html(dedent("""
            <div style="text-align:center; padding:20px 0;">

                <div style="font-size:48px;">
                    🏥
                </div>

                <h2 style="margin-bottom:5px;">
                    Healthcare SLM
                </h2>

                <p style="font-size:12px; color:#b9cddd;">
                    CLINICAL AI ASSISTANT
                </p>

            </div>
        """).strip())

        st.divider()


        # ==================================
        # 3. NAVIGATION MENU
        # ==================================

        st.markdown("### Navigation")

        selected_page = st.radio(

            "Select Page",

            [
                "🏠 Dashboard",

                "🩺 Abbreviation Resolver",

                "🌐 Instruction Simplifier",

                "📊 Model Performance",

                "⚙️ System Information"
            ],

            label_visibility="collapsed",

            key="navigation"
        )

        st.divider()


        # ==================================
        # 4. SYSTEM STATUS
        # ==================================

        st.markdown("### System Status")

        st.html(dedent("""
            <div style="font-size:13px; line-height:2.2;">

                🟢 Frontend Active<br>

                🟢 Models Integrated<br>

                🟢 Safety Screening Enabled<br>

                🔵 Local Inference Configured<br>

                🟡 Clinical Validation Pending

            </div>
        """).strip())

        st.divider()


        # ==================================
        # 5. MODEL DETAILS
        # ==================================

        st.markdown("### Model Details")

        st.caption("Abbreviation Resolver")

        st.write("Qwen2.5-0.5B-Instruct")

        st.caption("LoRA V1 and V2")

        st.caption("Instruction Simplifier")

        st.write("Qwen2.5-1.5B-Instruct")

        st.caption("LoRA V2")

        st.caption("Languages: English and Hindi")

        st.caption("Fine-tuning: LoRA")

        st.divider()


        # ==================================
        # 6. HARDWARE INFORMATION
        # ==================================

        st.markdown("### Hardware")

        st.caption("Development Hardware: Apple M4")

        st.caption("Unified Memory: 16 GB")

        st.caption(
            f"Runtime Device: {status['device'].upper()}"
        )

        st.caption(
            f"Precision: {status['precision']}"
        )

        st.divider()


        # ==================================
        # 7. LIVE MODEL STATUS
        # ==================================

        st.markdown("### Runtime Status")

        if status["model_loaded"]:

            st.success("Model Loaded")

            model_names = {

                "abbreviation_v1":
                    "Abbreviation Resolver V1",

                "abbreviation_v2":
                    "Abbreviation Resolver V2",

                "simplification_v2":
                    "Instruction Simplifier V2"
            }

            active_model = status["active_model"]

            st.caption(
                model_names.get(
                    active_model,
                    active_model
                )
            )

        else:

            st.info("No model currently loaded")

            st.caption(
                "Models load automatically "
                "when inference is requested."
            )


        # ==================================
        # 8. MEMORY INFORMATION
        # ==================================

        memory = status.get("memory", {})

        if "allocated_gib" in memory:

            st.metric(

                "MPS Allocated Memory",

                f"{memory['allocated_gib']:.2f} GiB"
            )

        if "driver_gib" in memory:

            st.caption(
                "MPS Driver Memory: "
                f"{memory['driver_gib']:.2f} GiB"
            )

        if status["offline_loading_configured"]:

            st.caption(
                "🔒 Offline Loading Configured"
            )

        else:

            st.warning(
                "Offline loading not configured."
            )

        st.caption(
            "Independent offline verification pending."
        )

        st.divider()


        # ==================================
        # 9. CLINICAL SAFETY
        # ==================================

        st.markdown("### Clinical Safety")

        st.warning(
            "Research prototype only. "
            "All AI outputs require clinician review."
        )

        st.caption(
            "Do not enter real patient information."
        )

        st.caption(
            "Not approved for patient use."
        )

        st.divider()


        # ==================================
        # 10. FOOTER
        # ==================================

        st.html(dedent("""
            <div style="
                text-align:center;
                font-size:11px;
                color:#b9cddd;
                padding:10px;
            ">

                Healthcare SLM v2.0<br>

                Research Prototype<br>

                English and Hindi<br>

                © 2026 Healthcare SLM

            </div>
        """).strip())

    return selected_page
