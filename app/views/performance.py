
from textwrap import dedent
from pathlib import Path

import json
import pandas as pd
import streamlit as st

from engines.abbreviation_engine import (
    get_abbreviation_model_info
)

from engines.simplification_engine import (
    get_simplification_model_info
)


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT_DIR / "models"

EVALUATION_DIR = ROOT_DIR / "evaluation"


TRAINING_MODELS = {

    "Abbreviation V2": {

        "directory": "abbreviation-lora-v2",

        "base_model": "Qwen2.5-0.5B-Instruct",

        "epochs": 3,

        "steps": 1710,

        "rank": 16,

        "alpha": 32,

        "max_length": 512,

        "precision": "Float16",

        "best_checkpoint": "checkpoint-1500",

        "best_loss": 1.0983392
    },

    "Simplification V2": {

        "directory": "simplification-lora-v2",

        "base_model": "Qwen2.5-1.5B-Instruct",

        "epochs": 2,

        "steps": 346,

        "rank": 8,

        "alpha": 16,

        "max_length": 256,

        "precision": "Float32",

        "best_checkpoint": "checkpoint-173",

        "best_loss": 0.5530955791
    }
}


# ==========================================
# 2. HTML HELPER
# ==========================================

def render_html(content):

    st.html(
        dedent(content).strip()
    )


# ==========================================
# 3. LOAD JSON FILE
# ==========================================

def load_json(path):

    try:

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    except (
        OSError,
        json.JSONDecodeError
    ):

        return None


# ==========================================
# 4. LOAD LATEST TRAINING STATE
# ==========================================

def load_training_state(model_directory):

    directory = MODEL_DIR / model_directory

    state_files = [
        directory / "trainer_state.json"
    ]

    checkpoints = [

        path

        for path in directory.glob("checkpoint-*")

        if path.name.split("-")[-1].isdigit()
    ]

    checkpoints.sort(

        key=lambda path: int(
            path.name.split("-")[-1]
        ),

        reverse=True
    )

    state_files.extend(

        checkpoint / "trainer_state.json"

        for checkpoint in checkpoints
    )

    available_states = []

    for state_file in state_files:

        state = load_json(state_file)

        if isinstance(state, dict):

            available_states.append(state)

    if not available_states:

        return None

    # Select the state with the highest saved step

    return max(

        available_states,

        key=lambda state: (
            state.get("global_step", 0) or 0
        )
    )


# ==========================================
# 5. ABBREVIATION PERFORMANCE
# ==========================================

def render_abbreviation_performance():

    st.subheader(
        "MeDAL Model Accuracy Comparison"
    )

    model_info = (
        get_abbreviation_model_info()
    )

    v1 = model_info["models"]["v1"]

    v2 = model_info["models"]["v2"]

    dataset_type = st.radio(

        "Evaluation Dataset",

        ["Final Test", "Validation"],

        horizontal=True,

        key="performance_medal_dataset"
    )

    if dataset_type == "Final Test":

        scores = [

            2.37,

            v1["medal_accuracy"],

            v2["medal_accuracy"]
        ]

        correct = [14, 72, 121]

    else:

        scores = [
            2.71,
            11.19,
            20.17
        ]

        correct = [16, 66, 119]

    st.caption(
        f"MeDAL {dataset_type} dataset — "
        "590 examples. Raw model exact-match results."
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(

            "Base Model",

            f"{scores[0]:.2f}%"
        )

    with c2:

        st.metric(

            "LoRA V1",

            f"{scores[1]:.2f}%",

            f"+{scores[1] - scores[0]:.2f} pp"
        )

    with c3:

        st.metric(

            "LoRA V2",

            f"{scores[2]:.2f}%",

            f"+{scores[2] - scores[0]:.2f} pp"
        )

    accuracy_df = pd.DataFrame({

        "Model": [

            "Base Model",

            "LoRA V1",

            "LoRA V2"
        ],

        "Exact Match (%)": scores
    })

    st.bar_chart(

        accuracy_df,

        x="Model",

        y="Exact Match (%)",

        color="#0891B2",

        height=320
    )

    comparison_df = pd.DataFrame({

        "Model": [

            "Base Model",

            "LoRA V1",

            "LoRA V2"
        ],

        "Correct Predictions": correct,

        "Total Examples": [590] * 3,

        "Exact Match (%)": scores
    })

    st.dataframe(

        comparison_df,

        hide_index=True,

        width="stretch"
    )

    st.caption(
        "Validation and test results are reported "
        "separately. Percentage-point improvements "
        "are relative to the base model."
    )

    st.divider()


    # ======================================
    # 6. INDIAN CLINICAL EVALUATION
    # ======================================

    st.subheader(
        "Indian Clinical Dataset Evaluation"
    )

    indian_df = pd.DataFrame({

        "Model": [

            "Base Model",

            "LoRA V1",

            "LoRA V2"
        ],

        "Primary 100 Examples": [

            11.00,

            41.00,

            35.00
        ],

        "Combined 111 Examples": [

            10.81,

            v1["indian_clinical_accuracy"],

            v2["indian_clinical_accuracy"]
        ]
    })

    st.bar_chart(

        indian_df,

        x="Model",

        y=[

            "Primary 100 Examples",

            "Combined 111 Examples"
        ],

        color=["#0891B2", "#6366F1"],

        stack=False,

        height=320
    )

    st.dataframe(

        indian_df,

        hide_index=True,

        width="stretch"
    )

    st.caption(
        "Values represent exact-match percentages. "
        "All Indian clinical examples are synthetic "
        "and pending clinician review."
    )

    st.info(
        "LoRA V2 performed better on MeDAL. "
        "LoRA V1 performed better on the "
        "Indian clinical dataset."
    )

    st.subheader(
        "Context and Abstention Evaluation"
    )

    context_df = pd.DataFrame({

        "Model": [

            "Base Model",

            "LoRA V1",

            "LoRA V2"
        ],

        "Context Examples Correct": [

            "1/5",

            "3/5",

            "3/5"
        ],

        "Abstention Dataset Correct": [

            "0/6",

            "0/6",

            "0/6"
        ],

        "Insufficient Context Recall": [

            "0/3",

            "0/3",

            "0/3"
        ]
    })

    st.dataframe(

        context_df,

        hide_index=True,

        width="stretch"
    )

    st.warning(
        "Raw model abstention recall is 0%. "
        "The application uses a separate conservative "
        "rule-based ambiguity safety gate."
    )


# ==========================================
# 7. SIMPLIFICATION PERFORMANCE
# ==========================================

def render_simplification_performance():

    st.subheader(
        "Bilingual Simplification Evaluation"
    )

    info = get_simplification_model_info()

    overall = info["overall_metrics"]

    english = info["english_metrics"]

    hindi = info["hindi_metrics"]

    st.caption(
        "Qwen2.5-1.5B-Instruct + LoRA V2. "
        "212 held-out synthetic examples."
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(

            "Exact Match",

            f"{overall['exact_match_percent']:.2f}%"
        )

    with c2:

        st.metric(

            "Token F1",

            f"{overall['token_f1_percent']:.2f}%"
        )

    with c3:

        st.metric(

            "Numeric Match",

            f"{overall['numeric_match_percent']:.2f}%"
        )

    c4, c5, c6 = st.columns(3)

    with c4:

        st.metric(

            "Character Similarity",

            f"{overall['character_similarity_percent']:.2f}%"
        )

    with c5:

        st.metric(
            "Script Screening",
            "100.00%"
        )

    with c6:

        st.metric(
            "Mean Inference Time",
            "2.529 sec"
        )

    bilingual_df = pd.DataFrame({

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

        bilingual_df,

        x="Metric",

        y=["English", "Hindi"],

        color=["#0891B2", "#6366F1"],

        stack=False,

        height=350
    )

    st.subheader(
        "Detailed Language Comparison"
    )

    details_df = pd.DataFrame({

        "Metric": [

            "Test Examples",

            "Exact Matches",

            "Exact Match",

            "Character Similarity",

            "Token F1",

            "Numeric Match",

            "Script Screening",

            "Ambiguity Flag Recall",

            "Mean Inference Time"
        ],

        "English": [

            "106",

            "11",

            "10.38%",

            "68.93%",

            "66.35%",

            "100.00%",

            "100.00%",

            "0.00%",

            "1.185 sec"
        ],

        "Hindi": [

            "106",

            "0",

            "0.00%",

            "51.04%",

            "39.49%",

            "98.11%",

            "100.00%",

            "100.00%",

            "3.873 sec"
        ],

        "Overall": [

            "212",

            "11",

            "5.19%",

            "59.99%",

            "52.92%",

            "99.06%",

            "100.00%",

            "50.00%",

            "2.529 sec"
        ]
    })

    st.dataframe(

        details_df,

        hide_index=True,

        width="stretch"
    )

    st.divider()

    st.subheader(
        "Ambiguity Handling Performance"
    )

    a1, a2, a3 = st.columns(3)

    with a1:

        st.metric(
            "Expected Review Flags",
            "20"
        )

    with a2:

        st.metric(
            "Detected Review Flags",
            "10/20"
        )

    with a3:

        st.metric(
            "Unnecessary Flags",
            "23/192"
        )

    st.caption(
        "Review flag recall measures detection of "
        "the expected review prefix, not the correctness "
        "of the clarification."
    )

    st.warning(
        "The Hindi model achieved zero exact matches. "
        "Script matching does not establish translation "
        "quality. Numeric matching does not establish "
        "preservation of dosage, frequency or units."
    )

    st.info(
        "These metrics describe raw model outputs "
        "before application safety screening."
    )


# ==========================================
# 8. TRAINING HISTORY
# ==========================================

def render_training_history():

    st.subheader(
        "Model Training History"
    )

    selected_model = st.selectbox(

        "Select Trained Model",

        list(TRAINING_MODELS.keys()),

        key="training_history_model"
    )

    config = TRAINING_MODELS[
        selected_model
    ]

    st.button(

        "Refresh Training Statistics",

        key="refresh_training"
    )

    state = load_training_state(

        config["directory"]
    )

    if state is None:

        st.warning(
            "No readable training state found. "
            "Check the local checkpoint directory."
        )

        return

    current_step = (
        state.get("global_step", 0) or 0
    )

    total_steps = (
        state.get("max_steps")
        or config["steps"]
    )

    epoch = state.get("epoch", 0) or 0

    progress = min(

        current_step / max(total_steps, 1),

        1.0
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(

            "Saved Steps",

            f"{current_step}/{total_steps}"
        )

    with c2:

        st.metric(

            "Training Progress",

            f"{progress * 100:.2f}%"
        )

    with c3:

        st.metric(

            "Epoch",

            f"{epoch:.2f}/{config['epochs']}"
        )

    st.progress(progress)

    st.caption(
        "Progress is based on the latest saved "
        "trainer state, not live terminal output."
    )

    history = state.get(
        "log_history",
        []
    )

    training_records = [

        {

            "Step": item["step"],

            "Training Loss": item["loss"]
        }

        for item in history

        if "loss" in item and "step" in item
    ]

    validation_records = [

        {

            "Step": item["step"],

            "Validation Loss": item["eval_loss"]
        }

        for item in history

        if "eval_loss" in item and "step" in item
    ]

    st.subheader("Training Loss")

    if training_records:

        training_df = pd.DataFrame(
            training_records
        ).sort_values("Step")

        st.line_chart(

            training_df,

            x="Step",

            y="Training Loss",

            color="#0891B2",

            height=300
        )

    else:

        st.info(
            "Training loss history unavailable."
        )

    st.subheader("Validation Loss")

    if validation_records:

        validation_df = pd.DataFrame(
            validation_records
        ).sort_values("Step")

        st.line_chart(

            validation_df,

            x="Step",

            y="Validation Loss",

            color="#6366F1",

            height=300
        )

        best_loss = validation_df[
            "Validation Loss"
        ].min()

        latest_loss = validation_df[
            "Validation Loss"
        ].iloc[-1]

        v1, v2 = st.columns(2)

        with v1:

            st.metric(

                "Best Recorded Validation Loss",

                f"{best_loss:.4f}"
            )

        with v2:

            st.metric(

                "Latest Validation Loss",

                f"{latest_loss:.4f}"
            )

        with st.expander(
            "Validation History"
        ):

            st.dataframe(

                validation_df,

                hide_index=True,

                width="stretch"
            )

    else:

        st.info(
            "Validation loss history unavailable."
        )

    st.subheader("Best Model Checkpoint")

    best_checkpoint = state.get(
        "best_model_checkpoint"
    )

    if best_checkpoint:

        st.success(
            Path(best_checkpoint).name
        )

    else:

        st.info(
            "Best checkpoint information "
            "not present in saved trainer state."
        )

    st.caption(
        "Best checkpoint selection is based on "
        "validation loss, not test-set performance."
    )

    if selected_model == "Simplification V2":

        st.warning(
            "Validation loss increased during the "
            "second epoch. The best checkpoint "
            "was selected from the first epoch."
        )

    st.divider()

    st.subheader("Training Configuration")

    st.table({

        "Parameter": [

            "Base Model",

            "Fine-tuning Method",

            "LoRA Rank",

            "LoRA Alpha",

            "Learning Rate",

            "Epochs",

            "Batch Size",

            "Gradient Accumulation",

            "Maximum Token Length",

            "Training Precision",

            "Accelerator"
        ],

        "Value": [

            config["base_model"],

            "LoRA",

            str(config["rank"]),

            str(config["alpha"]),

            "0.0002",

            str(config["epochs"]),

            "1",

            "8",

            str(config["max_length"]),

            config["precision"],

            "Apple MPS"
        ]
    })


# ==========================================
# 9. DATASET STATISTICS
# ==========================================

def render_dataset_statistics():

    st.subheader(
        "Dataset Distribution"
    )

    dataset_df = pd.DataFrame({

        "Split": [

            "Training",

            "Validation",

            "Testing"
        ],

        "MeDAL V2": [

            4720,

            590,

            590
        ],

        "Simplification V2": [

            1382,

            192,

            212
        ]
    })

    st.bar_chart(

        dataset_df,

        x="Split",

        y=[

            "MeDAL V2",

            "Simplification V2"
        ],

        color=["#0891B2", "#6366F1"],

        stack=False,

        height=320
    )

    st.dataframe(

        dataset_df,

        hide_index=True,

        width="stretch"
    )

    st.caption(
        "MeDAL V2 training uses 4,559 examples "
        "and validation loss uses 576 examples "
        "after token-length filtering. Final test "
        "evaluation includes all 590 test examples."
    )

    st.caption(
        "Simplification V2 contains 1,786 records "
        "after quarantine exclusions, with English "
        "and Hindi examples grouped during splitting."
    )

    st.divider()

    st.subheader(
        "Dataset Quality and Review Status"
    )

    st.table({

        "Dataset": [

            "MeDAL V2",

            "Indian Clinical",

            "Simplification V2"
        ],

        "Records": [

            "5,900",

            "111",

            "1,786"
        ],

        "Source": [

            "Public research dataset subset",

            "Synthetic clinical examples",

            "Synthetic bilingual examples"
        ],

        "Project Clinical Review": [

            "Not performed",

            "Pending",

            "Pending"
        ]
    })

    st.warning(
        "Exact duplicate and group-overlap checks "
        "do not guarantee complete independence "
        "or absence of semantic overlap."
    )


# ==========================================
# 10. EVALUATION REPORTS
# ==========================================

def render_evaluation_reports():

    st.subheader(
        "Saved Evaluation Reports"
    )

    report_files = {

        "MeDAL Final Test Metrics":
            "final_test_metrics.json",

        "Indian Clinical Metrics":
            "indian_clinical_metrics.json",

        "Simplification V2 Test Metrics":
            "simplification_v2_test_metrics.json",

        "Simplification V2 Training Report":
            "simplification_training_v2_report.json"
    }

    for title, filename in report_files.items():

        path = EVALUATION_DIR / filename

        report = load_json(path)

        with st.expander(title):

            if report is not None:

                st.json(report)

                st.download_button(

                    "Download JSON Report",

                    data=json.dumps(

                        report,

                        indent=4,

                        ensure_ascii=False
                    ),

                    file_name=filename,

                    mime="application/json",

                    key=f"download_{filename}"
                )

            else:

                st.warning(
                    f"Report unavailable: {filename}"
                )

    st.caption(
        "The reports are read directly from "
        "local evaluation files."
    )


# ==========================================
# 11. MAIN PERFORMANCE PAGE
# ==========================================

def render_performance():

    render_html("""
        <div class="page-title">
            Model Performance Dashboard
        </div>

        <div class="page-subtitle">
            Training history, model evaluation,
            dataset statistics and research limitations.
        </div>
    """)

    st.info(
        "Automated research evaluation only. "
        "These results are not verified clinical accuracy."
    )

    tabs = st.tabs([

        "Abbreviation",

        "Simplification",

        "Training History",

        "Datasets",

        "Reports"
    ])

    with tabs[0]:

        render_abbreviation_performance()

    with tabs[1]:

        render_simplification_performance()

    with tabs[2]:

        render_training_history()

    with tabs[3]:

        render_dataset_statistics()

    with tabs[4]:

        render_evaluation_reports()

    st.divider()

    render_html("""
        <div class="safety-warning">

            <strong>⚠ Evaluation and Safety Notice</strong>

            <br><br>

            Lower validation loss does not guarantee
            medical correctness.

            Exact match, token F1, numeric matching
            and language script screening are
            automated research metrics.

            Qualified clinician review is pending.

            Dedicated 8 GB GPU verification and
            independent offline testing are pending.

            This application is not approved for
            clinical deployment or patient use.

        </div>
    """)

    render_html("""
        <div class="app-footer">

            Healthcare SLM v2.0 |

            Model Performance Dashboard |

            Research Only

        </div>
    """)
