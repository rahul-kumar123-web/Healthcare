
def generate_ambiguity():

    records = []

    def add(group, original, english, hindi):

        records.append({
            "category": "ambiguity",
            "template_group": group,
            "original": original,
            "english": (
                "Clinician review required: " + english
            ),
            "hindi": (
                "डॉक्टर से पुष्टि आवश्यक है: " + hindi
            ),
            "source": "synthetic",
            "review_status": "pending_clinician_review"
        })

    # 9 template groups × 10 variations = 90 pairs

    for days in [2, 3, 4, 5, 6, 7, 10, 14, 21, 30]:

        # 1. Ambiguous OD
        add(
            "ambiguity-v2-01",
            f"Use the prescribed medication OD for {days} days.",
            f"Please clarify the meaning of OD in this instruction for {days} days.",
            f"{days} दिनों के इस निर्देश में OD का अर्थ स्पष्ट करें।"
        )

        # 2. Ambiguous HS
        add(
            "ambiguity-v2-02",
            f"Use the prescribed medication HS for {days} days.",
            f"Please clarify the meaning of HS in this instruction for {days} days.",
            f"{days} दिनों के इस निर्देश में HS का अर्थ स्पष्ट करें।"
        )

        # 3. Missing dose
        add(
            "ambiguity-v2-03",
            f"Increase the medication dose for {days} days.",
            f"Please specify the medicine and the new dose to be used for {days} days.",
            f"{days} दिनों के लिए दवा का नाम और नई खुराक स्पष्ट करें।"
        )

        # 4. Missing frequency
        add(
            "ambiguity-v2-04",
            f"Take the prescribed medicine regularly for {days} days.",
            f"Please specify how often the medicine should be taken during these {days} days.",
            f"कृपया बताएँ कि इन {days} दिनों के दौरान दवा कितनी बार लेनी है।"
        )

        # 5. Missing application details
        add(
            "ambiguity-v2-05",
            f"Apply the treatment as directed for {days} days.",
            f"Please provide the treatment name and application instructions for {days} days.",
            f"{days} दिनों के लिए उपचार का नाम और उसे लगाने के निर्देश स्पष्ट करें।"
        )

        # 6. Unclear monitoring
        add(
            "ambiguity-v2-06",
            f"Monitor the relevant health parameter for {days} days.",
            f"Please specify what should be monitored and how often during these {days} days.",
            f"इन {days} दिनों के दौरान क्या जाँचना है और कितनी बार जाँचना है, यह स्पष्ट करें।"
        )

        # 7. Missing dietary details
        add(
            "ambiguity-v2-07",
            f"Follow the modified dietary plan for {days} days.",
            f"Please provide the modified dietary plan for {days} days.",
            f"{days} दिनों के लिए बदले हुए खान-पान के निर्देश उपलब्ध कराएँ।"
        )

        # 8. Missing treatment instructions
        add(
            "ambiguity-v2-08",
            f"Continue the revised treatment regimen for {days} days.",
            f"Please provide the revised treatment instructions for {days} days.",
            f"{days} दिनों के लिए बदले हुए उपचार के निर्देश उपलब्ध कराएँ।"
        )

        # 9. Conflicting instructions
        add(
            "ambiguity-v2-09",
            f"Take the same prescribed medicine once daily and twice daily for {days} days.",
            f"The frequencies conflict. Please confirm the correct frequency for {days} days.",
            f"दवा लेने की आवृत्ति के निर्देश आपस में मेल नहीं खाते। कृपया {days} दिनों के लिए सही आवृत्ति की पुष्टि करें।"
        )

    return records


if __name__ == "__main__":

    from collections import Counter

    records = generate_ambiguity()

    assert len(records) == 90

    originals = {
        " ".join(row["original"].lower().split())
        for row in records
    }

    assert len(originals) == 90

    for row in records:

        assert row["english"].startswith(
            "Clinician review required:"
        )

        assert row["hindi"].startswith(
            "डॉक्टर से पुष्टि आवश्यक है:"
        )

    print("=" * 60)
    print("AMBIGUITY HANDLING GENERATOR TEST")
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
    print("Clarification marker check: Passed")
    print("Clinical review: Pending")
    print("GENERATOR TEST PASSED")
