
def generate_wound_care():

    records = []

    def add(group, original, english, hindi):

        records.append({
            "category": "wound_care",
            "template_group": group,
            "original": original,
            "english": english,
            "hindi": hindi,
            "source": "synthetic",
            "review_status": "pending_clinician_review"
        })

    # 9 template groups × 10 variations = 90 pairs

    for days in [2, 3, 4, 5, 6, 7, 8, 10, 12, 14]:

        # 1. Dressing protection
        add(
            "wound-v2-01",
            f"Protect the wound dressing from moisture for {days} days.",
            f"Keep the wound bandage from getting wet for {days} days.",
            f"{days} दिनों तक घाव की पट्टी को गीला होने से बचाएँ।"
        )

        # 2. Dressing schedule
        add(
            "wound-v2-02",
            f"Follow the prescribed wound dressing schedule for {days} days.",
            f"Follow the given schedule for changing the wound dressing for {days} days.",
            f"{days} दिनों तक घाव की पट्टी बदलने के बताए गए समय का पालन करें।"
        )

        # 3. Wound observation
        add(
            "wound-v2-03",
            f"Observe the wound daily for changes in appearance for {days} days.",
            f"For {days} days, check every day whether the wound looks different.",
            f"{days} दिनों तक हर दिन देखें कि घाव के दिखने में कोई बदलाव हुआ है या नहीं।"
        )

        # 4. Wound assessment
        add(
            "wound-v2-04",
            f"Attend the scheduled wound assessment after {days} days.",
            f"Come for your planned wound check-up after {days} days.",
            f"{days} दिन बाद घाव की तय जाँच के लिए आएँ।"
        )

        # 5. Pain monitoring
        add(
            "wound-v2-05",
            f"Document changes in wound pain each day for {days} days.",
            f"Write down any changes in wound pain every day for {days} days.",
            f"{days} दिनों तक हर दिन घाव के दर्द में होने वाले बदलाव लिखें।"
        )

        # 6. Wound redness monitoring
        add(
            "wound-v2-06",
            f"Record any increase in redness around the wound for {days} days.",
            f"For {days} days, write down if redness around the wound increases.",
            f"{days} दिनों तक घाव के आसपास लालिमा बढ़ने पर उसे लिखें।"
        )

        # 7. Wound care instructions
        add(
            "wound-v2-07",
            f"Adhere to the wound care instructions provided by the clinician for {days} days.",
            f"Follow your clinician's wound care instructions for {days} days.",
            f"{days} दिनों तक डॉक्टर द्वारा बताए गए घाव की देखभाल के निर्देशों का पालन करें।"
        )

        # 8. Conditional warning
        add(
            "wound-v2-08",
            f"During the next {days} days, contact the treating clinician if wound swelling increases.",
            f"For the next {days} days, contact your treating clinician if swelling around the wound increases.",
            f"अगले {days} दिनों के दौरान यदि घाव के आसपास सूजन बढ़े, तो अपने इलाज करने वाले डॉक्टर से संपर्क करें।"
        )

        # 9. Wound monitoring records
        add(
            "wound-v2-09",
            f"Bring the wound monitoring records to the follow-up appointment after {days} days.",
            f"Bring your wound monitoring notes to your appointment after {days} days.",
            f"{days} दिन बाद मुलाकात के समय घाव की निगरानी का रिकॉर्ड साथ लाएँ।"
        )

    return records


if __name__ == "__main__":

    from collections import Counter

    records = generate_wound_care()

    assert len(records) == 90

    originals = {
        " ".join(row["original"].lower().split())
        for row in records
    }

    assert len(originals) == 90

    print("=" * 60)
    print("WOUND CARE GENERATOR TEST")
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
