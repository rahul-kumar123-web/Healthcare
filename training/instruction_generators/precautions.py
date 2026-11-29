
def generate_precautions():

    records = []

    def add(group, original, english, hindi):

        records.append({
            "category": "precautions",
            "template_group": group,
            "original": original,
            "english": english,
            "hindi": hindi,
            "source": "synthetic",
            "review_status": "pending_clinician_review"
        })

    # 9 template groups × 10 variations = 90 pairs

    for days in [2, 3, 4, 5, 6, 7, 10, 14, 21, 30]:

        # 1. Driving restriction
        add(
            "precaution-v2-01",
            f"Refrain from operating a motor vehicle for {days} days.",
            f"Do not drive a motor vehicle for {days} days.",
            f"{days} दिनों तक मोटर वाहन न चलाएँ।"
        )

        # 2. Heavy lifting restriction
        add(
            "precaution-v2-02",
            f"Refrain from lifting heavy objects for {days} days.",
            f"Do not lift heavy things for {days} days.",
            f"{days} दिनों तक भारी सामान न उठाएँ।"
        )

        # 3. Alcohol restriction
        add(
            "precaution-v2-03",
            f"Avoid consumption of alcoholic beverages for {days} days.",
            f"Do not drink alcohol for {days} days.",
            f"{days} दिनों तक शराब न पिएँ।"
        )

        # 4. Smoking restriction
        add(
            "precaution-v2-04",
            f"Refrain from smoking during the next {days} days.",
            f"Do not smoke for the next {days} days.",
            f"अगले {days} दिनों तक धूम्रपान न करें।"
        )

        # 5. Medication safety
        add(
            "precaution-v2-05",
            f"During the next {days} days, do not start additional medication without consulting the treating clinician.",
            f"For the next {days} days, do not start any additional medicine without consulting your treating clinician.",
            f"अगले {days} दिनों तक अपने इलाज करने वाले डॉक्टर से सलाह लिए बिना कोई अतिरिक्त दवा शुरू न करें।"
        )

        # 6. Conditional emergency warning
        add(
            "precaution-v2-06",
            f"During the next {days} days, seek immediate medical attention if severe breathing difficulty develops.",
            f"For the next {days} days, get medical help immediately if you develop severe difficulty breathing.",
            f"अगले {days} दिनों के दौरान यदि साँस लेने में बहुत अधिक परेशानी हो, तो तुरंत चिकित्सा सहायता लें।"
        )

        # 7. Machinery restriction
        add(
            "precaution-v2-07",
            f"Do not operate heavy machinery during the next {days} days.",
            f"Do not use heavy machinery for the next {days} days.",
            f"अगले {days} दिनों तक भारी मशीनें न चलाएँ।"
        )

        # 8. Conditional symptom warning
        add(
            "precaution-v2-08",
            f"During the next {days} days, contact the treating clinician if dizziness persists.",
            f"For the next {days} days, contact your treating clinician if dizziness continues.",
            f"अगले {days} दिनों के दौरान यदि चक्कर आना जारी रहे, तो अपने इलाज करने वाले डॉक्टर से संपर्क करें।"
        )

        # 9. Discharge precautions
        add(
            "precaution-v2-09",
            f"Adhere to the precautions specified in the discharge summary for {days} days.",
            f"Follow the precautions written in your hospital discharge summary for {days} days.",
            f"{days} दिनों तक अस्पताल से छुट्टी के कागजात में लिखी सावधानियों का पालन करें।"
        )

    return records


if __name__ == "__main__":

    from collections import Counter

    records = generate_precautions()

    assert len(records) == 90

    originals = {
        " ".join(row["original"].lower().split())
        for row in records
    }

    assert len(originals) == 90

    print("=" * 60)
    print("PRECAUTIONS GENERATOR TEST")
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
