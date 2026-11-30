import os
import platform

APP_NAME = "Healthcare SLM"
APP_VERSION = "2.0.0"

DEPLOYMENT_MODE = os.getenv(
    "DEPLOYMENT_MODE", "local"
).lower()

IS_CLOUD = DEPLOYMENT_MODE == "cloud"

DEVELOPMENT_HARDWARE = "Apple M4"
DEVELOPMENT_MEMORY = "16 GB"

RUNTIME_PLATFORM = platform.system()
RUNTIME_ARCHITECTURE = platform.machine()

DEPLOYMENT_LABEL = (
    "Hugging Face Cloud Demo"
    if IS_CLOUD
    else "Local On-Premise Prototype"
)

CLINICAL_REVIEW_REQUIRED = True
APPROVED_FOR_PATIENT_USE = False
