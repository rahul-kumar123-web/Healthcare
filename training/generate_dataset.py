
import json
from pathlib import Path

OUTPUT_FILE = Path(
    "datasets/indian_clinical/abbreviation_examples.jsonl"
)

# Additional candidate abbreviations.
# All meanings require qualified clinical review.

seeds = [
    ("SOB", "Shortness of breath", "Clinical history"),
    ("DOE", "Dyspnea on exertion", "Clinical history"),
    ("CP", "Chest pain", "Clinical symptoms"),
    ("N/V", "Nausea and vomiting", "Clinical symptoms"),
    ("F/H", "Family history", "Patient history"),
    ("PMH", "Past medical history", "Patient history"),
    ("PSH", "Past surgical history", "Patient history"),
    ("ROS", "Review of systems", "Clinical assessment"),
    ("O/E", "On examination", "Clinical examination"),
    ("GCS", "Glasgow Coma Scale", "Clinical examination"),
    ("BP", "Blood pressure", "Vital signs"),
    ("HR", "Heart rate", "Vital signs"),
    ("RR", "Respiratory rate", "Vital signs"),
    ("SpO2", "Peripheral oxygen saturation", "Vital signs"),
    ("Temp", "Temperature", "Vital signs"),
    ("DM", "Diabetes mellitus", "Medical history"),
    ("HTN", "Hypertension", "Medical history"),
    ("CAD", "Coronary artery disease", "Medical history"),
    ("CKD", "Chronic kidney disease", "Medical history"),
    ("COPD", "Chronic obstructive pulmonary disease", "Medical history"),
    ("CVA", "Cerebrovascular accident", "Medical history"),
    ("MI", "Myocardial infarction", "Medical history"),
    ("ECG", "Electrocardiogram", "Investigation"),
    ("CBC", "Complete blood count", "Investigation"),
    ("LFT", "Liver function tests", "Investigation"),
    ("RFT", "Renal function tests", "Investigation"),
    ("Hb", "Hemoglobin", "Investigation"),
    ("TLC", "Total leukocyte count", "Investigation"),
    ("DLC", "Differential leukocyte count", "Investigation"),
    ("ESR", "Erythrocyte sedimentation rate", "Investigation"),
]

templates = [
    "The clinical record mentions {abbr}.",
    "The doctor documented {abbr} in the patient record.",
    "The patient's report includes {abbr}.",
]

# Load existing examples
examples = []

if OUTPUT_FILE.exists():
    with open(OUTPUT_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                examples.append(json.loads(line))

print("Existing examples:", len(examples))

# Generate 3 variations for each abbreviation
for abbr, meaning, context in seeds:
    for template in templates:
        examples.append({
            "text": template.format(abbr=abbr),
            "abbreviation": abbr,
            "meaning": meaning,
            "context": context,
            "review_status": "pending_clinician_review"
        })

# Save all examples
with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    for example in examples:
        file.write(json.dumps(example, ensure_ascii=False) + "\n")

print("Total generated examples:", len(examples))
print("Saved to:", OUTPUT_FILE)
