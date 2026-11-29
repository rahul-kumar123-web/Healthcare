
from textwrap import dedent
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

import platform
import sys
import os
import shutil

import torch
import pandas as pd
import streamlit as st

from engines.model_manager import get_model_manager


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT_DIR / "models"


# ==========================================
# 2. HTML HELPER
# ==========================================

def render_html(content):

    st.html(dedent(content).strip())


# ==========================================
# 3. SOFTWARE VERSION
# ==========================================

def get_package_version(package):

    try:

        return version(package)

    except PackageNotFoundError:

        return "Not installed"


# ==========================================
# 4. DIRECTORY SIZE
# ==========================================

def get_directory_size(directory):

    total_size = 0

    if not directory.exists():

        return 0.0

    for file in directory.rglob("*"):

        if file.is_file():

            try:

                total_size += file.stat().st_size

            except OSError:

                continue

    return total_size / (1024 ** 3)


# ==========================================
# 5. MODEL FILE VERIFICATION
# ==========================================

def verify_base_model(directory):

    config_available = (
        directory / "config.json"
    ).is_file()

    tokenizer_available = any(

        (directory / filename).is_file()

        for filename in [

            "tokenizer.json",

            "tokenizer.model",

            "vocab.json"
        ]
    )

    weights_available = any(

        directory.glob("model*.safetensors")
    )

    return (

        config_available

        and tokenizer_available

        and weights_available
    )


def verify_adapter(directory):

    required_files = [

        "adapter_config.json",

        "adapter_model.safetensors"
    ]

    return all(

        (directory / filename).is_file()

        for filename in required_files
    )


# ==========================================
# 6. MAIN SYSTEM INFORMATION PAGE
# ==========================================

def render_system_info():

    manager = get_model_manager()

    status = manager.get_status()

    memory = status.get("memory", {})


    # ======================================
    # 7. PAGE HEADING
    # ======================================

    render_html("""
        <div class="page-title">
            System Information
        </div>

        <div class="page-subtitle">
            Hardware, software, model architecture,
            runtime monitoring and deployment configuration.
        </div>
    """)


    # ======================================
    # 8. SYSTEM OVERVIEW
    # ======================================

    st.subheader("System Overview")

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        st.metric(
            "Development Hardware",
            "Apple M4"
        )

    with c2:

        st.metric(
            "Unified Memory",
            "16 GB"
        )

    with c3:

        st.metric(

            "Runtime Device",

            status["device"].upper()
        )

    with c4:

        st.metric(
            "Integrated Adapters",
            "3"
        )

    st.divider()


    # ======================================
    # 9. HARDWARE CONFIGURATION
    # ======================================

    st.subheader("Hardware Configuration")

    disk = shutil.disk_usage(ROOT_DIR)

    st.table({

        "Component": [

            "Operating System",

            "OS Version",

            "Architecture",

            "Development Processor",

            "Development Unified Memory",

            "Logical CPU Count",

            "MPS Available",

            "CUDA Available",

            "Current Runtime Device",

            "Available Disk Space"
        ],

        "Configuration": [

            platform.system(),

            platform.mac_ver()[0]
            or platform.release(),

            platform.machine(),

            "Apple M4",

            "16 GB",

            str(os.cpu_count()),

            "Yes"
            if torch.backends.mps.is_available()
            else "No",

            "Yes"
            if torch.cuda.is_available()
            else "No",

            status["device"].upper(),

            f"{disk.free / (1024 ** 3):.2f} GiB"
        ]
    })

    st.caption(
        "Apple M4 and 16 GB describe the development "
        "machine. Other hardware values are detected "
        "from the current runtime."
    )

    st.divider()


    # ======================================
    # 10. SOFTWARE ENVIRONMENT
    # ======================================

    st.subheader("Software Environment")

    packages = [

        "torch",

        "transformers",

        "peft",

        "accelerate",

        "datasets",

        "streamlit",

        "pandas",

        "numpy",

        "scikit-learn",

        "sentencepiece",

        "safetensors"
    ]

    software_df = pd.DataFrame({

        "Software": ["Python"] + packages,

        "Version": [

            sys.version.split()[0]

        ] + [

            get_package_version(package)

            for package in packages
        ]
    })

    st.dataframe(

        software_df,

        hide_index=True,

        width="stretch"
    )

    st.divider()


    # ======================================
    # 11. MODEL ARCHITECTURE
    # ======================================

    st.subheader("Model Architecture")

    left, right = st.columns(2)

    with left:

        render_html("""
            <div class="feature-card">

                <div class="feature-icon">🧠</div>

                <h3>Abbreviation Resolver</h3>

                <p>Base: Qwen2.5-0.5B-Instruct</p>

                <p>Architecture: Decoder-only Transformer</p>

                <p>Parameters: Approximately 0.5B</p>

                <p>Adapters: LoRA V1 and V2</p>

                <p>Task: Medical abbreviation resolution</p>

                <p class="status-online">
                    Integrated
                </p>

            </div>
        """)

    with right:

        render_html("""
            <div class="feature-card">

                <div class="feature-icon">🌐</div>

                <h3>Instruction Simplifier</h3>

                <p>Base: Qwen2.5-1.5B-Instruct</p>

                <p>Architecture: Decoder-only Transformer</p>

                <p>Parameters: Approximately 1.5B</p>

                <p>Adapter: LoRA V2</p>

                <p>Languages: English and Hindi</p>

                <p class="status-online">
                    Integrated
                </p>

            </div>
        """)

    st.divider()


    # ======================================
    # 12. FINE-TUNING CONFIGURATION
    # ======================================

    st.subheader("Fine-Tuning Configuration")

    training_df = pd.DataFrame({

        "Parameter": [

            "Base Model",

            "Fine-tuning Method",

            "LoRA Rank",

            "LoRA Alpha",

            "Target Modules",

            "Learning Rate",

            "Epochs",

            "Batch Size",

            "Gradient Accumulation",

            "Training Token Limit",

            "Training Precision",

            "Training Backend"
        ],

        "Abbreviation V1": [

            "Qwen2.5-0.5B",

            "LoRA",

            "8",

            "16",

            "q_proj, v_proj",

            "0.0002",

            "1",

            "1",

            "8",

            "512",

            "Float16",

            "Apple MPS"
        ],

        "Abbreviation V2": [

            "Qwen2.5-0.5B",

            "LoRA",

            "16",

            "32",

            "q_proj, v_proj",

            "0.0002",

            "3",

            "1",

            "8",

            "512",

            "Float16",

            "Apple MPS"
        ],

        "Simplification V2": [

            "Qwen2.5-1.5B",

            "LoRA",

            "8",

            "16",

            "q_proj, v_proj",

            "0.0002",

            "2",

            "1",

            "8",

            "256",

            "Float32",

            "Apple MPS"
        ]
    })

    st.dataframe(

        training_df,

        hide_index=True,

        width="stretch"
    )

    st.caption(
        "Training precision and current inference "
        "precision are separate configurations."
    )

    st.divider()


    # ======================================
    # 13. LOCAL MODEL AVAILABILITY
    # ======================================

    st.subheader("Local Model Availability")

    model_directories = [

        (

            "Qwen2.5-0.5B Base",

            MODEL_DIR / "qwen2.5-0.5b",

            "base"
        ),

        (

            "Qwen2.5-1.5B Base",

            MODEL_DIR / "qwen2.5-1.5b",

            "base"
        ),

        (

            "Abbreviation LoRA V1",

            MODEL_DIR / "abbreviation-lora-optimized",

            "adapter"
        ),

        (

            "Abbreviation LoRA V2",

            MODEL_DIR / "abbreviation-lora-v2",

            "adapter"
        ),

        (

            "Simplification LoRA V2",

            MODEL_DIR / "simplification-lora-v2",

            "adapter"
        )
    ]

    available_count = 0

    for model_name, directory, model_type in model_directories:

        if model_type == "base":

            available = verify_base_model(directory)

        else:

            available = verify_adapter(directory)

        if available:

            available_count += 1

            st.success(

                f"{model_name}: Required file types found"
            )

        else:

            st.warning(

                f"{model_name}: Missing required files"
            )

    st.metric(

        "Model Directories Passing File Checks",

        f"{available_count}/5"
    )

    st.caption(
        "These checks confirm basic file presence only. "
        "They do not verify weight integrity, complete "
        "shard availability or clinical accuracy."
    )

    st.divider()


    # ======================================
    # 14. LOCAL MODEL STORAGE
    # ======================================

    st.subheader("Local Model Storage")

    storage_records = []

    for model_name, directory, _ in model_directories:

        storage_records.append({

            "Model": model_name,

            "Directory": directory.name,

            "Size (GiB)": round(

                get_directory_size(directory),

                4
            )
        })

    storage_df = pd.DataFrame(
        storage_records
    )

    st.dataframe(

        storage_df,

        hide_index=True,

        width="stretch"
    )

    st.metric(

        "Total Models Directory Size",

        f"{get_directory_size(MODEL_DIR):.2f} GiB"
    )

    st.caption(
        "Directory sizes may include training checkpoints "
        "and optimizer states. Disk storage is different "
        "from runtime GPU memory."
    )

    st.divider()


    # ======================================
    # 15. LIVE RUNTIME INFORMATION
    # ======================================

    st.subheader("Live Runtime Information")

    st.button(

        "Refresh Runtime Information",

        key="refresh_system_runtime"
    )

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

            "Runtime Device",

            status["device"].upper()
        )

    with r3:

        st.metric(

            "Inference Precision",

            status["precision"]
        )

    st.write(

        "**Active Model:**",

        status["active_model"]
        or "No model currently loaded"
    )

    load_time = status.get(
        "load_time_seconds"
    )

    if load_time is not None:

        st.write(

            f"**Model Loading Time:** {load_time:.3f} seconds"
        )

    if not status["model_loaded"]:

        st.info(
            "Models are loaded automatically when "
            "an inference request requires them."
        )

    st.divider()


    # ======================================
    # 16. GPU MEMORY INFORMATION
    # ======================================

    st.subheader("GPU Memory Information")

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

            recommended = memory.get(
                "recommended_gib",
                0
            )

            st.metric(

                "Recommended Working Set",

                f"{recommended:.2f} GiB"
            )

        if recommended > 0:

            usage = (

                memory["driver_gib"]

                / recommended
            )

            st.progress(

                min(max(usage, 0.0), 1.0)
            )

            st.caption(

                f"MPS driver allocation relative to "
                f"recommended working set: {usage * 100:.2f}%"
            )

    else:

        st.info(
            "MPS memory statistics are not available "
            "for the current runtime device."
        )

    st.caption(
        "Memory values are snapshots refreshed on "
        "Streamlit reruns. They are not peak memory "
        "measurements or total system memory usage."
    )

    st.warning(
        "Apple MPS uses unified memory. These values "
        "do not establish compatibility with a dedicated "
        "8 GB NVIDIA CUDA GPU."
    )

    st.divider()


    # ======================================
    # 17. INFERENCE ARCHITECTURE
    # ======================================

    st.subheader("Inference Architecture")

    st.code("""
Synthetic Clinical Input
          |
          v
Input Validation
          |
          v
Ambiguity Safety Gate
          |
          +---- Flagged ----> Output Blocked
          |
          v
Local Model Manager
          |
          v
Qwen Base Model + LoRA Adapter
          |
          v
MPS / CPU Inference
          |
          v
Rule-Based Output Screening
          |
          +---- Flagged ----> Output Blocked
          |
          v
Unverified Research Output
          |
          v
Qualified Clinician Review Required
    """, language="text")

    st.caption(
        "Clinician review is a required external step. "
        "A verified clinical approval workflow is not "
        "implemented in the current prototype."
    )

    st.divider()


    # ======================================
    # 18. OFFLINE CONFIGURATION
    # ======================================

    st.subheader("Offline Configuration")

    offline_variables = [

        "HF_HUB_OFFLINE",

        "TRANSFORMERS_OFFLINE",

        "HF_HUB_DISABLE_TELEMETRY",

        "TOKENIZERS_PARALLELISM"
    ]

    offline_df = pd.DataFrame({

        "Environment Variable": offline_variables,

        "Current Value": [

            os.environ.get(variable, "Not set")

            for variable in offline_variables
        ]
    })

    st.dataframe(

        offline_df,

        hide_index=True,

        width="stretch"
    )

    if status["offline_loading_configured"]:

        st.success(
            "Local-only model loading configured."
        )

    else:

        st.warning(
            "Offline model loading is not configured."
        )

    st.info(
        "Offline environment variables and local model "
        "loading do not independently prove that the "
        "application makes no network requests. "
        "Disconnected-network testing remains pending."
    )

    st.divider()


    # ======================================
    # 19. DEPLOYMENT CONFIGURATION
    # ======================================

    st.subheader("Deployment Configuration")

    deployment_df = pd.DataFrame({

        "Requirement": [

            "Deployment Type",

            "Local Model Storage",

            "Model Integration",

            "External Clinical API Integration",

            "Local-Only Model Loading",

            "Independent Offline Testing",

            "Model Quantization",

            "Dedicated 8 GB GPU Testing",

            "Rule-Based Safety Screening",

            "Hindi Generation Quality",

            "Qualified Clinician Review",

            "Clinical Deployment Approval"
        ],

        "Status": [

            "On-Premise Target",

            "Implemented",

            "Implemented",

            "Not implemented",

            "Configured",

            "Pending",

            "Pending",

            "Pending",

            "Implemented",

            "Needs improvement",

            "Pending",

            "Not approved"
        ]
    })

    st.dataframe(

        deployment_df,

        hide_index=True,

        width="stretch"
    )

    st.divider()


    # ======================================
    # 20. PRIVACY AND CLINICAL SAFETY
    # ======================================

    st.subheader("Privacy and Clinical Safety")

    st.markdown("""
        - Local model and dataset storage.
        - Synthetic clinical input for prototype testing.
        - Input validation before inference.
        - Conservative abbreviation ambiguity blocking.
        - Numeric and language screening.
        - Unverified AI output warnings.
        - Mandatory qualified clinician review.
        - No approval for patient-facing clinical use.
    """)

    render_html("""
        <div class="safety-warning">

            <strong>⚠ Deployment and Clinical Safety Notice</strong>

            <br><br>

            Healthcare SLM is a research prototype.

            Do not enter real patient information.

            Automated safety screening does not establish
            medical correctness or translation accuracy.

            Clinical validation, independent offline testing,
            quantization and target GPU verification remain
            pending.

            This system is not approved for clinical
            deployment or patient care.

        </div>
    """)


    # ======================================
    # 21. FOOTER
    # ======================================

    render_html("""
        <div class="app-footer">

            Healthcare SLM v2.0 |

            System Information |

            English and Hindi |

            Research Prototype © 2026

        </div>
    """)
