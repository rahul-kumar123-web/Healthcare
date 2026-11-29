
import json
from pathlib import Path

output_dir = Path("datasets/instructions")
backup_dir = output_dir / "backup"

datasets = {}

# Load original datasets from backup
for language in ["english", "hindi"]:

    path = backup_dir / f"{language}_instructions.jsonl"

    with open(path, "r", encoding="utf-8") as file:
        datasets[language] = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

# Synthetic instruction templates
templates = [

    # Medication
    (
        "Medication",
        "Continue prescribed medication for {n} days.",
        "Keep taking your prescribed medicine for {n} days.",
        "निर्धारित दवा {n} दिनों तक लेते रहें।",
        [3, 5, 7, 10, 14]
    ),
    (
        "Medication",
        "Review medication schedule after {n} days.",
        "Review your medicine schedule after {n} days.",
        "{n} दिन बाद दवा लेने के समय की समीक्षा करें।",
        [2, 4, 6, 8, 15]
    ),

    # Follow-up
    (
        "Follow-up",
        "Attend outpatient follow-up after {n} days.",
        "Visit the outpatient clinic again after {n} days.",
        "{n} दिन बाद ओपीडी में दोबारा दिखाएँ।",
        [3, 5, 10, 14, 21]
    ),
    (
        "Follow-up",
        "Schedule a clinical review after {n} weeks.",
        "Arrange a check-up after {n} weeks.",
        "{n} सप्ताह बाद जाँच के लिए समय लें।",
        [1, 2, 3, 4, 6]
    ),

    # Diet
    (
        "Diet",
        "Maintain a dietary record for {n} days.",
        "Write down what you eat for {n} days.",
        "{n} दिनों तक अपने खाने का विवरण लिखें।",
        [3, 5, 7, 10, 14]
    ),
    (
        "Diet",
        "Follow the prescribed dietary plan for {n} days.",
        "Follow your prescribed food plan for {n} days.",
        "{n} दिनों तक बताए गए खान-पान के निर्देशों का पालन करें।",
        [5, 7, 10, 14, 21]
    ),

    # Physical activity
    (
        "Physical activity",
        "Avoid strenuous activity for {n} days.",
        "Avoid heavy physical activity for {n} days.",
        "{n} दिनों तक भारी शारीरिक गतिविधि से बचें।",
        [3, 5, 7, 10, 14]
    ),
    (
        "Physical activity",
        "Maintain an activity diary for {n} days.",
        "Write down your physical activities for {n} days.",
        "{n} दिनों तक अपनी शारीरिक गतिविधियों का विवरण लिखें।",
        [5, 7, 10, 14, 21]
    ),

    # Wound care
    (
        "Wound care",
        "Attend wound assessment after {n} days.",
        "Get your wound checked after {n} days.",
        "{n} दिन बाद अपने घाव की जाँच करवाएँ।",
        [2, 3, 5, 7, 10]
    ),
    (
        "Wound care",
        "Maintain a wound observation record for {n} days.",
        "Write down your wound observations for {n} days.",
        "{n} दिनों तक घाव की स्थिति लिखकर रखें।",
        [3, 5, 7, 10, 14]
    ),

    # Health monitoring
    (
        "Health monitoring",
        "Record blood pressure readings daily for {n} days.",
        "Write down your blood pressure every day for {n} days.",
        "{n} दिनों तक हर दिन अपना ब्लड प्रेशर लिखें।",
        [3, 5, 7, 10, 14]
    ),
    (
        "Health monitoring",
        "Maintain a temperature chart for {n} days.",
        "Keep a record of your body temperature for {n} days.",
        "{n} दिनों तक अपने शरीर के तापमान का रिकॉर्ड रखें।",
        [2, 3, 5, 7, 10]
    ),

    # Laboratory investigations
    (
        "Laboratory investigations",
        "Complete the prescribed laboratory tests after {n} days.",
        "Get the prescribed lab tests done after {n} days.",
        "{n} दिन बाद बताई गई लैब जाँच करवाएँ।",
        [3, 5, 7, 10, 14]
    ),
    (
        "Laboratory investigations",
        "Bring investigation reports for review after {n} days.",
        "Bring your test reports for review after {n} days.",
        "{n} दिन बाद अपनी जाँच रिपोर्ट समीक्षा के लिए लाएँ।",
        [5, 7, 10, 14, 21]
    ),

    # Symptom monitoring
    (
        "Symptom monitoring",
        "Maintain a symptom diary for {n} days.",
        "Write down your symptoms for {n} days.",
        "{n} दिनों तक अपने लक्षण लिखकर रखें।",
        [3, 5, 7, 10, 14]
    ),
    (
        "Symptom monitoring",
        "Record episodes of discomfort for {n} days.",
        "Write down when you feel discomfort for {n} days.",
        "{n} दिनों तक जब भी तकलीफ हो, उसे लिखें।",
        [2, 4, 6, 8, 12]
    ),

    # Post-operative care
    (
        "Post-operative care",
        "Attend post-operative review after {n} days.",
        "Visit your doctor for a check-up after surgery in {n} days.",
        "{n} दिन बाद ऑपरेशन के बाद की जाँच करवाएँ।",
        [3, 5, 7, 10, 14]
    ),

    # General discharge instructions
    (
        "General discharge",
        "Maintain the discharge care record for {n} days.",
        "Keep a record of your discharge care for {n} days.",
        "{n} दिनों तक अस्पताल से छुट्टी के बाद की देखभाल का रिकॉर्ड रखें।",
        [5, 7, 10, 14, 21]
    )
]

# Generate additional records
next_id = 11
added = 0

for category, original, english, hindi, values in templates:

    for n in values:

        record_id = f"INST-{next_id:03d}"

        translations = {
            "english": english.format(n=n),
            "hindi": hindi.format(n=n)
        }

        for language in ["english", "hindi"]:

            record = {
                "id": record_id,
                "category": category,
                "original": original.format(n=n),
                "simplified": translations[language],
                "language": language,
                "source": "synthetic",
                "template_group": f"template-{templates.index((category, original, english, hindi, values)) + 1:02d}",
                "review_status": "pending_clinician_review"
            }

            datasets[language].append(record)

        next_id += 1
        added += 1

# Verify record counts
assert added == 90

for language in ["english", "hindi"]:

    assert len(datasets[language]) == 100

    ids = [record["id"] for record in datasets[language]]

    assert len(ids) == len(set(ids))

# Save expanded datasets
for language in ["english", "hindi"]:

    output_file = (
        output_dir / f"{language}_instructions.jsonl"
    )

    with open(output_file, "w", encoding="utf-8") as file:

        for record in datasets[language]:

            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    print(f"{language}: {len(datasets[language])} records")
    print("Saved to:", output_file)

print("\nDataset expansion completed!")
print("Additional original instructions:", added)
print("Total original instructions: 100")
print("Total bilingual records: 200")
print("Clinical review: Pending")
