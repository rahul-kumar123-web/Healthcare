
# Healthcare SLM
## On-Premise Clinical Documentation Assistant

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-MPS-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-red)
![LoRA](https://img.shields.io/badge/Fine--Tuning-LoRA-green)
![MLX](https://img.shields.io/badge/Quantization-4bit-purple)
![Status](https://img.shields.io/badge/Status-Research_Prototype-yellow)

---

## 1. Project Overview

Healthcare SLM is an on-premise clinical documentation
assistant designed to explore the use of Small Language
Models (SLMs) in healthcare documentation.

The system focuses on two major tasks:

- Medical abbreviation resolution using clinical context.
- Clinical instruction simplification in English and Hindi.

The application uses locally stored language models,
parameter-efficient fine-tuning, rule-based safety screening,
and 4-bit model quantization.

The system is an academic research prototype and is not
approved for clinical deployment or patient care.

---

## 2. Problem Statement

Clinical documents frequently contain medical abbreviations,
technical terminology, and complex discharge instructions.

These may create challenges such as:

- Ambiguous medical abbreviations.
- Difficulty understanding clinical instructions.
- Language barriers for Hindi-speaking patients.
- Privacy concerns associated with cloud-based AI systems.
- High computational requirements of large language models.

This project investigates lightweight, locally hosted language
models as a potential approach to these challenges.

---

## 3. Project Objectives

- Develop a medical abbreviation resolution system.
- Explore context-aware abbreviation disambiguation.
- Simplify clinical instructions into English and Hindi.
- Preserve original numerical and medical information.
- Reduce model storage requirements using quantization.
- Support local inference without external AI APIs.
- Implement conservative clinical safety screening.
- Evaluate model performance on held-out datasets.
- Require clinician review of generated outputs.

---

## 4. Key Features

### Medical Abbreviation Resolver

- Clinical context input.
- Target abbreviation selection.
- LoRA V1 and V2 model selection.
- Local model inference.
- Ambiguous abbreviation detection.
- Clinician review warnings.

### Clinical Instruction Simplifier

- English and Hindi output options.
- Local bilingual instruction generation.
- Numeric information screening.
- Language script screening.
- Ambiguity detection.
- Mandatory clinician review notice.

### Interactive Dashboard

- Model performance statistics.
- Dataset information.
- Training history.
- Evaluation reports.
- Hardware and memory information.
- Runtime model status.

### Model Optimization

- LoRA fine-tuning.
- Gradient checkpointing.
- Model adapter merging.
- MLX 4-bit affine quantization.
- Local inference benchmarking.

---

## 5. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Frontend | Streamlit |
| Inference Backend | Python |
| Deep Learning | PyTorch |
| Language Models | Qwen2.5 |
| Fine-tuning | PEFT / LoRA |
| Model Management | Hugging Face Transformers |
| Dataset Processing | Hugging Face Datasets |
| Data Analysis | Pandas, NumPy |
| Evaluation | Scikit-learn and custom metrics |
| GPU Acceleration | Apple Metal / MPS |
| Quantization | Apple MLX |
| Data Storage | JSON, JSONL, CSV |
| Development Environment | Visual Studio Code |
| Version Control | Git and GitHub |

---

## 6. System Architecture

```mermaid
flowchart TD
    A[User Interface - Streamlit] --> B[Input Validation]
    B --> C[Ambiguity Screening]
    C --> D{Ambiguous Input?}
    D -->|Yes| E[Clinician Clarification Required]
    D -->|No| F[Local Model Manager]
    F --> G[Abbreviation Resolver]
    F --> H[Instruction Simplifier]
    G --> I[Output Safety Screening]
    H --> I
    I --> J[Unverified AI Draft or Warning]
    J --> K[External Clinician Review]
```

The application loads locally stored models and performs
inference using PyTorch with MPS acceleration when available.

The quantized MLX models are maintained separately for
experimental evaluation and optimization.

---

## 7. Project Folder Structure

```text
Healthcare-SLM/
│
├── app/
│   ├── app.py
│   ├── utils.py
│   ├── assets/
│   │   └── style.css
│   ├── components/
│   │   └── sidebar.py
│   ├── engines/
│   │   ├── model_manager.py
│   │   ├── abbreviation_engine.py
│   │   └── simplification_engine.py
│   ├── safety/
│   │   └── validator.py
│   └── views/
│       ├── dashboard.py
│       ├── abbreviation.py
│       ├── simplification.py
│       ├── performance.py
│       └── system_info.py
│
├── datasets/
│   ├── medal/
│   ├── medal_v2/
│   ├── indian_clinical/
│   ├── instructions/
│   ├── instructions_v2/
│   ├── sft/
│   ├── sft_v2/
│   └── simplification_sft_v2/
│
├── models/
│   ├── qwen2.5-0.5b/
│   ├── qwen2.5-1.5b/
│   ├── abbreviation-lora-optimized/
│   ├── abbreviation-lora-v2/
│   ├── simplification-lora/
│   ├── simplification-lora-v2/
│   ├── merged/
│   └── quantized/
│
├── training/
│   ├── train_abbreviation_optimized.py
│   ├── train_abbreviation_v2.py
│   ├── train_simplification.py
│   ├── train_simplification_v2.py
│   └── instruction_generators/
│
├── evaluation/
│   ├── final_test_metrics.json
│   ├── indian_clinical_metrics.json
│   ├── simplification_v2_test_metrics.json
│   ├── final_quantization_report.json
│   ├── final_quantization_report.md
│   └── offline_verification_report.json
│
├── quantization/
│   ├── merge_abbreviation_v2.py
│   ├── merge_simplification_v2.py
│   └── generate_final_report.py
│
├── .streamlit/
│   └── config.toml
│
├── config.py
├── requirements.txt
└── README.md
```

This is a simplified representation of the local project
structure. Model weights and datasets may not be included
in the public repository.

---

## 8. Dataset Preparation

### 8.1 MeDAL Dataset

MeDAL is a medical abbreviation disambiguation dataset
used for training and evaluation.

Dataset source:

https://zenodo.org/records/4482922

A subset of 6,000 raw examples was collected.
After preprocessing and exclusion of previous test records,
5,900 examples were retained.

| Dataset Split | Examples |
|---|---:|
| Training | 4,720 |
| Validation | 590 |
| Testing | 590 |
| Total | 5,900 |

Training additionally applies token-length filtering.

The split is grouped by abstract identifiers and normalized
text to reduce exact overlap between partitions.

This is a custom subset evaluation, not the official
full-dataset benchmark.

### 8.2 Indian Clinical Dataset

A synthetic dataset was prepared to explore abbreviations
commonly encountered in Indian clinical documentation.

Examples include:

| Abbreviation | Possible Meaning |
|---|---|
| DM | Diabetes mellitus |
| HTN | Hypertension |
| SOB | Shortness of breath |
| BD | Twice daily |
| TDS | Three times daily |
| QID | Four times daily |
| OD | Once daily or right eye |
| PRN | As needed |
| HS | At bedtime |

Actual meanings depend on clinical context.

| Dataset | Examples |
|---|---:|
| Main Indian clinical dataset | 100 |
| Context examples | 5 |
| Abstention examples | 6 |
| Total | 111 |

These examples are synthetic and require clinician review.
They are not an independently validated clinical gold standard.

### 8.3 Clinical Instruction Dataset

The bilingual instruction dataset covers:

- Medication instructions
- Follow-up instructions
- Dietary instructions
- Physical activity
- Wound care
- Health monitoring
- Laboratory instructions
- Precautions
- Ambiguous instructions

The V2 dataset was expanded to 1,000 bilingual instruction
pairs before overlap screening and consolidation.

After quarantine and consolidation, 893 bilingual pairs
were retained.

| Dataset Split | English | Hindi | Total |
|---|---:|---:|---:|
| Training | 691 | 691 | 1,382 |
| Validation | 96 | 96 | 192 |
| Testing | 106 | 106 | 212 |
| Total | 893 | 893 | 1,786 |

The dataset is synthetic and template-based.
Clinician validation remains pending.

---

## 9. Model Training and Fine-Tuning

### 9.1 Abbreviation Resolution Model

- Base model: Qwen2.5-0.5B-Instruct
- Fine-tuning technique: LoRA
- Training device: Apple MPS
- Maximum sequence length: 512
- LoRA rank: 16
- LoRA alpha: 32
- Learning rate: 0.0002
- Training epochs: 3
- Batch size: 1
- Gradient accumulation: 8
- Training precision: Float16

### Training Results

| Parameter | Result |
|---|---|
| Total training steps | 1,710 |
| Completed training steps | 1,710 |
| Training loss | 1.059 |
| Best validation loss | 1.0983 |
| Best checkpoint | checkpoint-1500 |
| Training status | Completed |

### 9.2 Clinical Instruction Simplification Model

- Base model: Qwen2.5-1.5B-Instruct
- Fine-tuning technique: LoRA
- Supported languages: English and Hindi
- Maximum sequence length: 256
- LoRA rank: 8
- LoRA alpha: 16
- Learning rate: 0.0002
- Training epochs: 2
- Batch size: 1
- Gradient accumulation: 8
- Training precision: Float32

Float32 training was selected after Float16 benchmarking
produced non-finite loss values.

### Training Results

| Parameter | Result |
|---|---|
| Total training steps | 346 |
| Completed training steps | 346 |
| Training loss | 0.3676 |
| Best validation loss | 0.5531 |
| Best checkpoint | checkpoint-173 |
| Training duration | Approximately 43 minutes |
| Training status | Completed |

---

## 10. Model Evaluation Results

### 10.1 MeDAL Abbreviation Evaluation

Evaluation was performed on 590 held-out examples.

| Model | Correct Predictions | Exact Match |
|---|---:|---:|
| Base Model | 14 | 2.37% |
| LoRA V1 | 72 | 12.20% |
| LoRA V2 | 121 | 20.51% |
| Quantized V2 | 99 | 16.78% |

LoRA V2 improved exact-match accuracy by approximately
18.14 percentage points compared with the base model.

Despite this improvement, absolute accuracy remains low.

### 10.2 Indian Clinical Evaluation

Main dataset containing 100 examples:

| Model | Exact Match |
|---|---:|
| Base Model | 11% |
| LoRA V1 | 41% |
| LoRA V2 | 35% |
| Quantized V2 | 31% |

Combined dataset containing 111 examples:

| Model | Exact Match |
|---|---:|
| Base Model | 10.81% |
| LoRA V1 | 39.64% |
| LoRA V2 | 34.23% |
| Quantized V2 | 29.73% |

The V1 model performed better on the synthetic Indian
clinical dataset, while V2 performed better on MeDAL.

Raw model abstention recall was 0% on the three
insufficient-context test examples.

### 10.3 Clinical Instruction Simplification

Evaluation was performed on 212 bilingual test examples.

| Metric | Original LoRA V2 | Quantized V2 |
|---|---:|---:|
| Exact Match | 5.19% | 13.68% |
| Character Similarity | 59.99% | 62.45% |
| Token F1 | 52.92% | 53.33% |
| Numeric Match | 99.06% | 98.11% |
| Language Script Match | 100% | 100% |
| Ambiguity Flag Recall | 50% | 0% |
| Average Inference | 2.529 sec | 0.4954 sec |

### 10.4 Quantized Language-wise Evaluation

| Metric | English | Hindi |
|---|---:|---:|
| Test Examples | 106 | 106 |
| Exact Match | 27.36% | 0% |
| Character Similarity | 76.22% | 48.68% |
| Token F1 | 70.20% | 36.47% |
| Numeric Match | 100% | 96.23% |
| Ambiguity Flag Recall | 0% | 0% |
| Average Inference | 0.2901 sec | 0.7008 sec |

Automated text similarity, numeric matching, and script
matching do not establish clinical correctness.

Hindi generation quality and ambiguity handling remain
major limitations.

---

## 11. Model Quantization

Both V2 models were merged with their LoRA adapters and
converted into MLX 4-bit quantized models.

### Quantization Configuration

| Parameter | Value |
|---|---|
| Framework | Apple MLX |
| Quantization Bits | 4 |
| Group Size | 64 |
| Quantization Mode | Affine |
| Hardware | Apple Silicon |

### Model Storage Comparison

| Model | Merged Size | Quantized Size | Reduction |
|---|---:|---:|---:|
| Abbreviation V2 | 953.22 MiB | 276.12 MiB | 71.03% |
| Simplification V2 | 2955.34 MiB | 839.34 MiB | 71.60% |
| Combined | 3908.56 MiB | 1115.46 MiB | 71.46% |

### Quantization Evaluation Summary

- Total evaluated examples: 913
- Combined storage saved: 2793.10 MiB
- Observed simplification inference speedup: 5.10x
- Abbreviation MLX peak memory: 0.9904 GiB
- Simplification MLX peak memory: 1.0251 GiB
- Combined evaluation duration: Approximately 3.10 minutes

The speed comparison includes differences between PyTorch
and MLX execution, model merging, and inference precision.

MLX allocator memory is not equivalent to total system
memory or dedicated GPU memory.

The quantized models remain experimental because of
accuracy degradation and inadequate ambiguity handling.

The application continues to use the original LoRA models.

---

## 12. Hardware Configuration

| Component | Specification |
|---|---|
| Device | MacBook Air |
| Processor | Apple M4 |
| Unified Memory | 16 GB |
| Architecture | ARM64 |
| Operating System | macOS |
| GPU Acceleration | Apple Metal / MPS |
| Quantization Runtime | MLX |

The project was developed on Apple Silicon hardware.

Dedicated 8 GB GPU compatibility has not been independently
verified. Apple unified memory is not equivalent to dedicated
NVIDIA GPU memory.

---

## 13. Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Python virtual environment
- Locally available model files
- Apple Silicon for MLX experiments

### Step 1: Open the Project Directory

```bash
cd "Healthcare SLM project"
```

### Step 2: Create a Virtual Environment

```bash
python3.11 -m venv venv
```

### Step 3: Activate the Environment

macOS or Linux:

```bash
source venv/bin/activate
```

Windows:

```bash
venv\Scripts\activate
```

The Windows activation command is provided for convenience.
Windows deployment has not been tested.

### Step 4: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Internet access may be required for initial dependency
installation and model downloads.

### Step 5: Prepare Local Models

The application requires the following model directories:

```text
models/
├── qwen2.5-0.5b/
├── qwen2.5-1.5b/
├── abbreviation-lora-optimized/
├── abbreviation-lora-v2/
└── simplification-lora-v2/
```

Base model files and trained adapters must be prepared
separately before starting the application.

The repository source code alone is not sufficient for
inference without these files.

Base models:

- https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
- https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct

Existing training scripts can be used to reproduce the
adapters after preparing the required datasets.

### Step 6: Run the Application

```bash
streamlit run app/app.py
```

Open the application in a browser:

```text
http://localhost:8501
```

---

## 14. Application Usage

### Dashboard

View project statistics, model performance, dataset
information, and runtime status.

### Abbreviation Resolver

Synthetic clinical input:

```text
The patient has a history of DM.
```

Target abbreviation:

```text
DM
```

Example prediction:

```text
Diabetes mellitus
```

The prediction remains an unverified AI-generated result.

### Instruction Simplifier

Synthetic clinical input:

```text
Monitor blood pressure daily for 5 days.
```

Select English as the output language.

Example generated output:

```text
Check your blood pressure every day for 5 days.
```

Hindi output is also supported experimentally, but its
quality is currently insufficient for patient use.

### Model Performance

View:

- MeDAL evaluation results
- Indian clinical evaluation results
- Bilingual simplification metrics
- Training loss history
- Dataset statistics
- Evaluation reports

### System Information

View hardware configuration, model file availability,
memory usage, and local inference configuration.

---

## 15. Offline Inference

The system is configured to load models from local storage
rather than external AI services.

Configure offline environment variables:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export HF_DATASETS_OFFLINE=1
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
```

Start the application:

```bash
streamlit run app/app.py
```

Abbreviation inference was demonstrated with Wi-Fi disabled.

English and Hindi inference and both ambiguity-blocking
mechanisms were also tested.

The recorded network confirmation and detailed results
are available in:

```text
evaluation/offline_verification_report.json
```

Network traffic was not independently audited.
Offline functionality does not establish complete network
isolation, security, or regulatory compliance.

---

## 16. Clinical Safety Mechanism

The application implements conservative rule-based
screening to reduce certain categories of unsafe output.

Safety features include:

- Input validation.
- Ambiguous abbreviation detection.
- Prediction blocking.
- Numeric information screening.
- Language script screening.
- Clinician review warnings.
- Unverified output labeling.
- Synthetic input confirmation.

### Example Safety Test

Input:

```text
Take the prescribed medication OD.
```

System response:

```text
Output Blocked — Clinician Review Required
```

The system detects OD as a potentially ambiguous
abbreviation and requests clinician clarification.

This is rule-based blocking, not successful contextual
disambiguation.

Safety screening cannot guarantee medical correctness.

---

## 17. Project Testing Summary

| Test | Result |
|---|---|
| Abbreviation Model Loading | Passed |
| English Simplification Inference | Passed |
| Hindi Simplification Inference | Passed |
| Hindi Translation Quality | Failed |
| Abbreviation Safety Screening | Passed |
| Simplification Safety Screening | Passed |
| Model Adapter Merging | Passed |
| 4-bit Quantization | Passed |
| Quantized Model Evaluation | Completed |
| Offline Report Generation | Completed |
| Clinical Validation | Pending |
| Dedicated 8 GB GPU Testing | Pending |

These results describe academic prototype tests and
do not constitute clinical certification.

---

## 18. Evaluation Reports

The project includes the following evaluation reports:

```text
evaluation/
├── final_test_metrics.json
├── indian_clinical_metrics.json
├── simplification_v2_test_metrics.json
├── simplification_training_v2_report.json
├── quantized_abbreviation_v2_final_metrics.json
├── quantized_simplification_v2_final_metrics.json
├── final_quantization_report.json
├── final_quantization_report.md
└── offline_verification_report.json
```

These reports document model evaluation, training,
quantization, and application testing.

---

## 19. Current Limitations

- Medical abbreviation exact-match accuracy remains low.
- Raw abbreviation models have inadequate abstention ability.
- Hindi simplification quality is insufficient.
- Quantized simplification failed to flag all 20 expected
  ambiguity-review examples.
- Numeric preservation does not guarantee dosage or
  clinical meaning preservation.
- Language script matching does not establish grammatical
  or translation quality.
- Synthetic datasets require clinician validation.
- Rule-based screening may block valid clinical inputs.
- Contextual ambiguity resolution remains incomplete.
- Independent network traffic auditing has not been performed.
- Dedicated 8 GB GPU compatibility remains unverified.
- A formal clinician approval workflow is not implemented.

---

## 20. Future Enhancements

- Expand clinically reviewed abbreviation datasets.
- Improve contextual abbreviation disambiguation.
- Improve Hindi medical instruction generation.
- Introduce additional Indian languages.
- Improve model abstention and uncertainty handling.
- Explore continued pretraining on medical text.
- Investigate knowledge distillation.
- Evaluate QLoRA on compatible GPU hardware.
- Perform independent network and security testing.
- Implement a clinician approval workflow.
- Conduct evaluation on new, independently reviewed data.

---

## 21. Conclusion

Healthcare SLM demonstrates an academic implementation
of locally hosted Small Language Models for clinical
documentation assistance.

The project integrates dataset preparation, LoRA fine-tuning,
model evaluation, bilingual instruction generation, safety
screening, a Streamlit interface, and MLX quantization.

LoRA fine-tuning improved abbreviation exact-match accuracy
over the base model on the selected MeDAL subset.

MLX 4-bit quantization reduced combined model storage
requirements by approximately 71.46%.

However, clinical accuracy, Hindi language quality, and
ambiguity handling require substantial improvement before
any clinical deployment can be considered.

---

## 22. References

1. MeDAL Dataset
   https://zenodo.org/records/4482922

2. Qwen2.5-0.5B-Instruct
   https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct

3. Qwen2.5-1.5B-Instruct
   https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct

4. LoRA: Low-Rank Adaptation of Large Language Models
   https://arxiv.org/abs/2106.09685

5. Hugging Face Transformers
   https://huggingface.co/docs/transformers

6. PEFT Documentation
   https://huggingface.co/docs/peft

7. PyTorch
   https://pytorch.org/

8. Streamlit
   https://streamlit.io/

9. Apple MLX
   https://github.com/ml-explore/mlx

10. MLX LM
    https://github.com/ml-explore/mlx-lm

---

## 23. Developer

**Rahul Kumar**

B.Tech - Computer Science and Engineering

Budge Budge Institute of Technology, Kolkata

Maulana Abul Kalam Azad University of Technology

Academic Session: 2023-2027

GitHub:
https://github.com/rahul-kumar123-web

---

## 24. Disclaimer

This project is developed for academic research and
educational purposes only.

It is not a medical device, diagnostic system, or substitute
for professional medical advice.

All generated outputs require qualified clinician review.

Do not enter real patient information into this prototype.

Clinical validation is pending, and the system is not
approved for patient care.

Third-party datasets and model weights remain subject to
their respective licenses and distribution conditions.
