
def generate_follow_up():

    records = []

    def add(group, original, english, hindi):

        records.append({
            "category": "follow_up",
            "template_group": group,
            "original": original,
            "english": english,
            "hindi": hindi,
            "source": "synthetic",
            "review_status": "pending_clinician_review"
        })

    # 9 template groups × 10 variations = 90 pairs

    for days in [2, 3, 4, 5, 7, 10, 14, 21, 28, 30]:

        # 1. Outpatient follow-up
        add(
            "follow-v2-01",
            f"Return to the outpatient department for reassessment after {days} days.",
            f"Visit the outpatient clinic again for a check-up after {days} days.",
            f"{days} दिन बाद दोबारा जाँच के लिए ओपीडी में आएँ।"
        )

        # 2. Discharge summary
        add(
            "follow-v2-02",
            f"Present the discharge summary at the follow-up appointment after {days} days.",
            f"Bring your hospital discharge summary to your appointment after {days} days.",
            f"{days} दिन बाद मुलाकात के समय अस्पताल से छुट्टी के कागजात साथ लाएँ।"
        )

        # 3. Symptom review
        add(
            "follow-v2-03",
            f"Attend a clinical appointment for symptom reassessment after {days} days.",
            f"Visit your clinician after {days} days to review your symptoms.",
            f"{days} दिन बाद अपने लक्षणों की दोबारा जाँच के लिए डॉक्टर से मिलें।"
        )

        # 4. Treatment review
        add(
            "follow-v2-04",
            f"Return for evaluation of treatment progress after {days} days.",
            f"Come back after {days} days to check how your treatment is progressing.",
            f"{days} दिन बाद उपचार की प्रगति की जाँच के लिए दोबारा आएँ।"
        )

        # 5. Appointment confirmation
        add(
            "follow-v2-05",
            f"Contact the hospital to confirm the follow-up appointment scheduled after {days} days.",
            f"Contact the hospital to confirm your appointment scheduled for {days} days from now.",
            f"{days} दिन बाद तय मुलाकात की पुष्टि के लिए अस्पताल से संपर्क करें।"
        )

        # 6. Monitoring records
        add(
            "follow-v2-06",
            f"Bring your home blood pressure records to the clinical appointment after {days} days.",
            f"Bring your home blood pressure readings to your appointment after {days} days.",
            f"{days} दिन बाद मुलाकात के समय घर पर दर्ज किए गए ब्लड प्रेशर का रिकॉर्ड साथ लाएँ।"
        )

        # 7. Postoperative follow-up
        add(
            "follow-v2-07",
            f"Attend the scheduled postoperative assessment after {days} days.",
            f"Attend your planned check-up after surgery in {days} days.",
            f"{days} दिन बाद ऑपरेशन के बाद की तय जाँच के लिए आएँ।"
        )

        # 8. Specialist consultation
        add(
            "follow-v2-08",
            f"Attend the scheduled specialist consultation after {days} days.",
            f"Meet the specialist doctor at your planned appointment after {days} days.",
            f"{days} दिन बाद तय मुलाकात में विशेषज्ञ डॉक्टर से मिलें।"
        )

        # 9. Conditional follow-up
        add(
            "follow-v2-09",
            f"Attend the scheduled review after {days} days, or earlier if symptoms worsen.",
            f"Return for your planned check-up after {days} days, or sooner if your symptoms get worse.",
            f"{days} दिन बाद तय जाँच के लिए आएँ। यदि लक्षण बढ़ जाएँ, तो उससे पहले आएँ।"
        )

    return records


if __name__ == "__main__":

    from collections import Counter

    records = generate_follow_up()

    assert len(records) == 90

    originals = {
        row["original"].strip().lower()
        for row in records
    }

    assert len(originals) == 90

    print("=" * 60)
    print("FOLLOW-UP GENERATOR TEST")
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
