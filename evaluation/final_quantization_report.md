# Healthcare SLM - Final Quantization Report

## Project Overview

An academic research prototype for medical abbreviation
resolution and bilingual clinical instruction simplification.

## Hardware and Optimization

- Processor: Apple M4
- Unified memory: 16 GB
- Framework: MLX
- Quantization: 4-bit affine
- Group size: 64

## Model Storage Comparison

| Model | Merged MiB | Quantized MiB | Reduction |
|---|---:|---:|---:|
| Abbreviation V2 | 953.22 | 276.12 | 71.03% |
| Simplification V2 | 2955.34 | 839.34 | 71.6% |
| Combined | 3908.56 | 1115.46 | 71.46% |

## Abbreviation Evaluation

| Dataset | Examples | Exact Match |
|---|---:|---:|
| MeDAL | 590 | 16.78% |
| Indian Clinical | 100 | 31.0% |
| Context | 5 | 40.0% |
| Abstention | 6 | 0.0% |
| Indian Combined | 111 | 29.73% |


## Simplification Evaluation

| Metric | Overall | English | Hindi |
|---|---:|---:|---:|
| Exact Match (%) | 13.68 | 27.36 | 0.0 |
| Character Similarity (%) | 62.45 | 76.22 | 48.68 |
| Token F1 (%) | 53.33 | 70.2 | 36.47 |
| Numeric Match (%) | 98.11 | 100.0 | 96.23 |
| Script Match (%) | 100.0 | 100.0 | 100.0 |
| Ambiguity Recall (%) | 0.0 | 0.0 | 0.0 |
| Average Inference (sec) | 0.4954 | 0.2901 | 0.7008 |


## Runtime and Memory

- Total quantized test examples: 913
- Abbreviation MLX peak memory: 0.9904 GiB
- Simplification MLX peak memory: 1.0251 GiB
- Combined evaluation runtime: 186.33 seconds

## Deployment Decision

The original LoRA models remain integrated into the
Streamlit application with safety screening.

The quantized models are retained for experimental
storage and inference optimization.

## Limitations

- Low medical abbreviation exact-match accuracy.
- Abbreviation abstention recall is zero.
- Hindi simplification quality remains insufficient.
- Quantized simplification ambiguity recall is zero.
- Automated text metrics do not establish clinical accuracy.
- Indian clinical and instruction datasets require clinician review.
- PyTorch and MLX runtime differences affect comparisons.
- MLX memory measurements are not total system memory.
- Dedicated 8 GB GPU compatibility is unverified.


## Clinical Safety Notice

Clinical validation is pending.

This project is an academic research prototype and
is not approved for patient use. All generated outputs
require qualified clinician review.

## Conclusion

Both models were successfully converted to 4-bit MLX
format and evaluated on the existing test datasets.

Quantization substantially reduced model storage.
However, abbreviation accuracy, Hindi language quality
and ambiguity handling remain important limitations.

The reported results do not establish clinical readiness
or dedicated 8 GB GPU compatibility.
