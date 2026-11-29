
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "datasets/instructions_v2"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

records = []

ENGLISH_PATH = OUTPUT_DIR / "english_instructions.jsonl"
HINDI_PATH = OUTPUT_DIR / "hindi_instructions.jsonl"

if ENGLISH_PATH.exists() or HINDI_PATH.exists():
    raise RuntimeError("Dataset already exists. Back up before replacing.")


def add_example(category, group, original, english, hindi):

    records.append({
        "id": f"INST-V2-{len(records) + 1:04d}",
        "category": category,
        "template_group": group,
        "original": original,
        "english": english,
        "hindi": hindi,
        "source": "synthetic",
        "review_status": "pending_clinician_review"
    })


# 1. Medication instructions
for days in [3, 5, 7, 10, 14]:

    add_example(
        "medication",
        "medication-01",
        f"Take the prescribed medication twice daily for {days} days.",
        f"Take the prescribed medicine two times a day for {days} days.",
        f"डॉक्टर की बताई गई दवा {days} दिनों तक दिन में दो बार लें।"
    )

    add_example(
        "medication",
        "medication-02",
        f"Take the prescribed medication once daily for {days} days.",
        f"Take the prescribed medicine one time a day for {days} days.",
        f"डॉक्टर की बताई गई दवा {days} दिनों तक दिन में एक बार लें।"
    )

    add_example(
        "medication",
        "medication-03",
        f"Continue the prescribed medication after meals for {days} days.",
        f"Keep taking the prescribed medicine after meals for {days} days.",
        f"डॉक्टर की बताई गई दवा {days} दिनों तक भोजन के बाद लेते रहें।"
    )

    add_example(
        "medication",
        "medication-04",
        f"Take the prescribed medication at bedtime for {days} days.",
        f"Take the prescribed medicine before going to sleep for {days} days.",
        f"डॉक्टर की बताई गई दवा {days} दिनों तक सोने से पहले लें।"
    )


# 2. Follow-up instructions
for days in [3, 5, 7, 14, 30]:

    add_example(
        "follow_up",
        "follow-up-01",
        f"Attend the outpatient clinic for review after {days} days.",
        f"Visit the outpatient clinic for a check-up after {days} days.",
        f"{days} दिन बाद ओपीडी में दोबारा जाँच करवाएँ।"
    )

    add_example(
        "follow_up",
        "follow-up-02",
        f"Bring previous medical reports to the follow-up visit after {days} days.",
        f"Bring your earlier medical reports when you return after {days} days.",
        f"{days} दिन बाद दोबारा दिखाने आएँ तो अपनी पुरानी मेडिकल रिपोर्ट साथ लाएँ।"
    )


# 3. Diet and nutrition
for days in [2, 3, 5, 7, 10]:

    add_example(
        "diet",
        "diet-01",
        f"Maintain a dietary record for {days} days.",
        f"Write down what you eat for {days} days.",
        f"{days} दिनों तक आप जो भी खाते हैं, उसे लिखकर रखें।"
    )

    add_example(
        "diet",
        "diet-02",
        f"Follow the prescribed dietary plan for {days} days.",
        f"Follow the recommended food plan for {days} days.",
        f"{days} दिनों तक बताया गया खान-पान का प्लान अपनाएँ।"
    )


# 4. Physical activity
for weeks in [1, 2, 3, 4, 6]:

    add_example(
        "physical_activity",
        "activity-01",
        f"Avoid strenuous physical activity for {weeks} week(s).",
        f"Avoid heavy physical activity for {weeks} week(s).",
        f"{weeks} सप्ताह तक अधिक मेहनत वाले शारीरिक काम न करें।"
    )

    add_example(
        "physical_activity",
        "activity-02",
        f"Maintain a physical activity diary for {weeks} week(s).",
        f"Write down your physical activities for {weeks} week(s).",
        f"{weeks} सप्ताह तक अपनी शारीरिक गतिविधियों को लिखकर रखें।"
    )


# 5. Wound care
for days in [2, 4, 6, 8, 10]:

    add_example(
        "wound_care",
        "wound-01",
        f"Keep the wound dressing dry for {days} days.",
        f"Keep the bandage covering your wound dry for {days} days.",
        f"{days} दिनों तक घाव की पट्टी सूखी रखें।"
    )

    add_example(
        "wound_care",
        "wound-02",
        f"Record any wound discharge daily for {days} days.",
        f"For {days} days, write down each day if any fluid comes out of the wound.",
        f"{days} दिनों तक हर दिन लिखें कि घाव से कोई तरल पदार्थ निकल रहा है या नहीं।"
    )


# 6. Health monitoring
for days in [3, 5, 7, 10, 14]:

    add_example(
        "health_monitoring",
        "monitor-01",
        f"Monitor blood pressure daily for {days} days.",
        f"Check your blood pressure every day for {days} days.",
        f"{days} दिनों तक हर दिन अपना ब्लड प्रेशर जाँचें।"
    )

    add_example(
        "health_monitoring",
        "monitor-02",
        f"Record body temperature every morning for {days} days.",
        f"Check and write down your body temperature every morning for {days} days.",
        f"{days} दिनों तक हर सुबह अपने शरीर का तापमान जाँचकर लिखें।"
    )


# 7. Laboratory tests
for days in [3, 5, 7, 14, 30]:

    add_example(
        "laboratory",
        "lab-01",
        f"Complete the prescribed laboratory tests after {days} days.",
        f"Get the recommended lab tests done after {days} days.",
        f"{days} दिन बाद बताई गई लैब जाँच करवाएँ।"
    )

    add_example(
        "laboratory",
        "lab-02",
        f"Submit the laboratory reports for clinical review after {days} days.",
        f"Submit your lab reports for medical review after {days} days.",
        f"{days} दिन बाद अपनी लैब रिपोर्ट मेडिकल जाँच के लिए जमा करें।"
    )


# 8. Warnings and precautions
for days in [2, 3, 5, 7, 14]:

    add_example(
        "precautions",
        "warning-01",
        f"Avoid driving for {days} days.",
        f"Do not drive for {days} days.",
        f"{days} दिनों तक वाहन न चलाएँ।"
    )

    add_example(
        "precautions",
        "warning-02",
        f"Avoid lifting heavy objects for {days} days.",
        f"Do not lift heavy things for {days} days.",
        f"{days} दिनों तक भारी सामान न उठाएँ।"
    )


# 9. Ambiguous instructions
ambiguous_examples = [

    (
        "Take the prescribed medication OD.",
        "Clinician review required: Please clarify the meaning of OD.",
        "डॉक्टर से पुष्टि आवश्यक है: कृपया OD का अर्थ स्पष्ट करें।"
    ),

    (
        "Continue medication as previously advised.",
        "Clinician review required: Please provide the previous medication instructions.",
        "डॉक्टर से पुष्टि आवश्यक है: कृपया दवा लेने के पुराने निर्देश बताएँ।"
    ),

    (
        "Take the medication regularly.",
        "Clinician review required: Please specify how often the medicine should be taken.",
        "डॉक्टर से पुष्टि आवश्यक है: कृपया बताएँ कि दवा कितनी बार लेनी है।"
    ),

    (
        "Increase the medication dose.",
        "Clinician review required: Please specify the new dose.",
        "डॉक्टर से पुष्टि आवश्यक है: कृपया दवा की नई खुराक बताएँ।"
    ),

    (
        "Repeat the treatment when necessary.",
        "Clinician review required: Please clarify when the treatment should be repeated.",
        "डॉक्टर से पुष्टि आवश्यक है: कृपया बताएँ कि उपचार कब दोहराना है।"
    ),

    (
        "Take two tablets.",
        "Clinician review required: Please specify the medicine and dosing schedule.",
        "डॉक्टर से पुष्टि आवश्यक है: कृपया दवा का नाम और उसे लेने का समय बताएँ।"
    ),

    (
        "Apply the medication to the affected area.",
        "Clinician review required: Please identify the affected area and medication.",
        "डॉक्टर से पुष्टि आवश्यक है: कृपया प्रभावित स्थान और दवा का नाम बताएँ।"
    ),

    (
        "Stop the medication after improvement.",
        "Clinician review required: Please clarify the medication and stopping criteria.",
        "डॉक्टर से पुष्टि आवश्यक है: कृपया दवा का नाम और उसे बंद करने की शर्त स्पष्ट करें।"
    ),

    (
        "Follow up soon.",
        "Clinician review required: Please specify the follow-up date or interval.",
        "डॉक्टर से पुष्टि आवश्यक है: कृपया दोबारा दिखाने की तारीख या समय अवधि बताएँ।"
    ),

    (
        "Take medication HS.",
        "Clinician review required: Please clarify the meaning of HS.",
        "डॉक्टर से पुष्टि आवश्यक है: कृपया HS का अर्थ स्पष्ट करें।"
    )
]

for index, (original, english, hindi) in enumerate(
    ambiguous_examples,
    start=1
):

    add_example(
        "ambiguity",
        f"ambiguity-{index:02d}",
        original,
        english,
        hindi
    )


# Verify dataset before saving
assert len(records) == 100

originals = {
    row["original"].strip().lower()
    for row in records
}

assert len(originals) == len(records)


# Save English and Hindi datasets
for language, path in [
    ("english", ENGLISH_PATH),
    ("hindi", HINDI_PATH)
]:

    with path.open("w", encoding="utf-8") as file:

        for record in records:

            output = {
                "id": record["id"],
                "original": record["original"],
                "simplified": record[language],
                "language": language,
                "category": record["category"],
                "template_group": record["template_group"],
                "source": record["source"],
                "review_status": record["review_status"]
            }

            file.write(
                json.dumps(output, ensure_ascii=False)
                + "\n"
            )


# Dataset report
print("=" * 60)
print("SIMPLIFICATION V2 PILOT DATASET CREATED")
print("=" * 60)

print("Original instructions:", len(records))
print("English examples:", len(records))
print("Hindi examples:", len(records))
print("Total bilingual examples:", len(records) * 2)

print("\nCategory distribution:")

for category, count in Counter(
    row["category"] for row in records
).items():

    print(category, ":", count)

print("\nDataset saved to:", OUTPUT_DIR)
print("Clinical review: Pending")
print("Existing V1 dataset unchanged.")
