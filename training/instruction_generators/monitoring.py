
def generate_monitoring():

    records = []

    def add(group, original, english, hindi):

        records.append({
            "category": "health_monitoring",
            "template_group": group,
            "original": original,
            "english": english,
            "hindi": hindi,
            "source": "synthetic",
            "review_status": "pending_clinician_review"
        })

    # 9 template groups × 10 variations = 90 pairs

    for days in [2, 3, 4, 5, 6, 7, 10, 14, 21, 30]:

        # 1. Blood pressure monitoring
        add(
            "monitor-v2-01",
            f"Measure and record blood pressure every morning for {days} days.",
            f"Check and write down your blood pressure every morning for {days} days.",
            f"{days} दिनों तक हर सुबह अपना ब्लड प्रेशर जाँचकर लिखें।"
        )

        # 2. Blood glucose monitoring
        add(
            "monitor-v2-02",
            f"Monitor blood glucose according to the prescribed schedule for {days} days.",
            f"Check your blood sugar according to the given schedule for {days} days.",
            f"{days} दिनों तक बताए गए समय के अनुसार अपना ब्लड शुगर जाँचें।"
        )

        # 3. Body temperature
        add(
            "monitor-v2-03",
            f"Measure and document body temperature every evening for {days} days.",
            f"Check and write down your body temperature every evening for {days} days.",
            f"{days} दिनों तक हर शाम अपने शरीर का तापमान जाँचकर लिखें।"
        )

        # 4. Heart rate monitoring
        add(
            "monitor-v2-04",
            f"Record resting heart rate daily for {days} days.",
            f"Write down your heart rate while resting every day for {days} days.",
            f"{days} दिनों तक हर दिन आराम करते समय अपनी हृदय गति लिखें।"
        )

        # 5. Body weight monitoring
        add(
            "monitor-v2-05",
            f"Measure and record body weight every morning for {days} days.",
            f"Check and write down your weight every morning for {days} days.",
            f"{days} दिनों तक हर सुबह अपना वजन जाँचकर लिखें।"
        )

        # 6. Oxygen saturation monitoring
        add(
            "monitor-v2-06",
            f"Monitor oxygen saturation according to the clinician's instructions for {days} days.",
            f"Check your blood oxygen level as instructed by your clinician for {days} days.",
            f"{days} दिनों तक डॉक्टर के निर्देशों के अनुसार खून में ऑक्सीजन का स्तर जाँचें।"
        )

        # 7. Sleep monitoring
        add(
            "monitor-v2-07",
            f"Document the duration of sleep each night for {days} days.",
            f"Write down how long you sleep each night for {days} days.",
            f"{days} दिनों तक हर रात कितनी देर सोए, यह लिखें।"
        )

        # 8. Symptom monitoring
        add(
            "monitor-v2-08",
            f"Maintain a daily record of changes in symptoms for {days} days.",
            f"Write down any changes in your symptoms every day for {days} days.",
            f"{days} दिनों तक हर दिन अपने लक्षणों में होने वाले बदलाव लिखें।"
        )

        # 9. Monitoring report review
        add(
            "monitor-v2-09",
            f"Present the home health monitoring records at the clinical review after {days} days.",
            f"Bring your home health monitoring records to your check-up after {days} days.",
            f"{days} दिन बाद जाँच के समय घर पर दर्ज किए गए स्वास्थ्य संबंधी रिकॉर्ड साथ लाएँ।"
        )

    return records


if __name__ == "__main__":

    from collections import Counter

    records = generate_monitoring()

    assert len(records) == 90

    originals = {
        " ".join(row["original"].lower().split())
        for row in records
    }

    assert len(originals) == 90

    print("=" * 60)
    print("HEALTH MONITORING GENERATOR TEST")
    print("=" * 60)

    print("Original instructions:", len(records))
    print("English examples:", len(records))
    print("Hindi examples:", len(records))
    print("Total bilingual examples:", len(records) * 2)

    groups = Counter(
        row["template_group"]
        for row in records
    )

    print("Template groups:", len(groups))

    sample = records[0]

    print("\nSample record:")
    print("Original:", sample["original"])
    print("English:", sample["english"])
    print("Hindi:", sample["hindi"])

    print("\nDuplicate instructions: 0")
    print("Clinical review: Pending")
    print("GENERATOR TEST PASSED")

