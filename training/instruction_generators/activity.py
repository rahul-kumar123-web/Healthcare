
def generate_activity():

    records = []

    def add(group, original, english, hindi):

        records.append({
            "category": "physical_activity",
            "template_group": group,
            "original": original,
            "english": english,
            "hindi": hindi,
            "source": "synthetic",
            "review_status": "pending_clinician_review"
        })

    # 9 template groups × 10 variations = 90 pairs

    for days in [2, 3, 4, 5, 7, 10, 14, 21, 28, 30]:

        # 1. Activity restriction
        add(
            "activity-v2-01",
            f"Refrain from strenuous exercise for {days} days.",
            f"Avoid hard exercise for {days} days.",
            f"{days} दिनों तक अधिक मेहनत वाली कसरत न करें।"
        )

        # 2. Physiotherapy schedule
        add(
            "activity-v2-02",
            f"Follow the prescribed physiotherapy schedule for {days} days.",
            f"Follow the given physiotherapy schedule for {days} days.",
            f"{days} दिनों तक फिजियोथेरेपी के बताए गए समय का पालन करें।"
        )

        # 3. Walking record
        add(
            "activity-v2-03",
            f"Document the duration of each walking session for {days} days.",
            f"Write down how long you walk each time for {days} days.",
            f"{days} दिनों तक हर बार टहलने की समय अवधि लिखें।"
        )

        # 4. Activity-related symptoms
        add(
            "activity-v2-04",
            f"Record any discomfort experienced during physical activity for {days} days.",
            f"For {days} days, write down any discomfort you feel during physical activity.",
            f"{days} दिनों तक शारीरिक गतिविधि के दौरान होने वाली किसी भी परेशानी को लिखें।"
        )

        # 5. Activity modification warning
        add(
            "activity-v2-05",
            f"Do not increase the prescribed exercise intensity for {days} days without clinician approval.",
            f"Do not make your prescribed exercises harder for {days} days without your clinician's approval.",
            f"{days} दिनों तक डॉक्टर की अनुमति के बिना बताई गई कसरत की कठिनाई न बढ़ाएँ।"
        )

        # 6. Mobility assistance
        add(
            "activity-v2-06",
            f"Use the prescribed mobility aid while walking for {days} days.",
            f"Use the recommended walking aid whenever you walk for {days} days.",
            f"{days} दिनों तक चलते समय बताए गए सहायक उपकरण का उपयोग करें।"
        )

        # 7. Physiotherapy follow-up
        add(
            "activity-v2-07",
            f"Attend the scheduled physiotherapy reassessment after {days} days.",
            f"Return for your planned physiotherapy check-up after {days} days.",
            f"{days} दिन बाद फिजियोथेरेपी की तय दोबारा जाँच के लिए आएँ।"
        )

        # 8. Exercise duration
        add(
            "activity-v2-08",
            f"Adhere to the prescribed exercise duration for {days} days.",
            f"For {days} days, exercise for the amount of time you have been advised.",
            f"{days} दिनों तक बताई गई समय अवधि के अनुसार कसरत करें।"
        )

        # 9. Conditional activity warning
        add(
            "activity-v2-09",
            f"During the next {days} days, discontinue the prescribed exercise if pain increases and inform the treating clinician.",
            f"For the next {days} days, stop the prescribed exercise if your pain increases and tell your treating clinician.",
            f"अगले {days} दिनों के दौरान यदि दर्द बढ़े, तो बताई गई कसरत रोक दें और अपने इलाज करने वाले डॉक्टर को बताएँ।"
        )

    return records


if __name__ == "__main__":

    from collections import Counter

    records = generate_activity()

    assert len(records) == 90

    originals = {
        " ".join(row["original"].lower().split())
        for row in records
    }

    assert len(originals) == 90

    print("=" * 60)
    print("PHYSICAL ACTIVITY GENERATOR TEST")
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
