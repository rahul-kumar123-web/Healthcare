
import json
import os

output_dir = "datasets/instructions"

os.makedirs(output_dir, exist_ok=True)

examples = [
    {
        "original": "Take prescribed medication BD after meals.",
        "english": "Take your prescribed medicine twice a day after meals.",
        "hindi": "निर्धारित दवा दिन में दो बार खाना खाने के बाद लें।"
    },
    {
        "original": "Follow up in OPD after 7 days.",
        "english": "Visit the outpatient clinic after 7 days.",
        "hindi": "7 दिन बाद अस्पताल की ओपीडी में दोबारा दिखाएँ।"
    },
    {
        "original": "Monitor blood pressure daily.",
        "english": "Check your blood pressure every day.",
        "hindi": "हर दिन अपना ब्लड प्रेशर जाँचें।"
    },
    {
        "original": "Avoid strenuous physical activity for 2 weeks.",
        "english": "Avoid heavy physical activity for 2 weeks.",
        "hindi": "2 सप्ताह तक भारी शारीरिक गतिविधि करने से बचें।"
    },
    {
        "original": "Keep the surgical wound clean and dry.",
        "english": "Keep the area where you had surgery clean and dry.",
        "hindi": "ऑपरेशन वाली जगह को साफ और सूखा रखें।"
    },
    {
        "original": "Maintain a record of daily blood glucose readings.",
        "english": "Write down your blood sugar readings every day.",
        "hindi": "हर दिन अपनी ब्लड शुगर की रीडिंग लिखकर रखें।"
    },
    {
        "original": "Bring previous investigation reports during follow-up.",
        "english": "Bring your previous test reports to your next visit.",
        "hindi": "अगली बार डॉक्टर के पास अपनी पुरानी जाँच रिपोर्ट लेकर आएँ।"
    },
    {
        "original": "Continue medication as prescribed.",
        "english": "Keep taking your medicine as prescribed.",
        "hindi": "निर्देश के अनुसार अपनी दवा लेते रहें।"
    },
    {
        "original": "Report persistent fever to the treating physician.",
        "english": "Tell your treating doctor if your fever continues.",
        "hindi": "अगर बुखार बना रहे तो अपने इलाज करने वाले डॉक्टर को बताएँ।"
    },
    {
        "original": "Restrict dietary sodium as advised.",
        "english": "Limit the amount of sodium in your food as advised.",
        "hindi": "दिए गए निर्देश के अनुसार खाने में सोडियम की मात्रा कम रखें।"
    }
]

for language in ["english", "hindi"]:

    output_file = (
        f"{output_dir}/{language}_instructions.jsonl"
    )

    with open(output_file, "w", encoding="utf-8") as file:

        for index, example in enumerate(examples, start=1):

            record = {
                "id": f"INST-{index:03d}",
                "original": example["original"],
                "simplified": example[language],
                "language": language,
                "source": "synthetic",
                "review_status": "pending_clinician_review"
            }

            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    print(f"{language}: {len(examples)} examples created")
    print("Saved to:", output_file)

print("\nDataset creation completed!")
print("Total records:", len(examples) * 2)
