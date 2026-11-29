
def generate_laboratory():

    records = []

    def add(group, original, english, hindi):

        records.append({
            "category": "laboratory",
            "template_group": group,
            "original": original,
            "english": english,
            "hindi": hindi,
            "source": "synthetic",
            "review_status": "pending_clinician_review"
        })

    # 9 template groups × 10 variations = 90 pairs

    for days in [2, 3, 4, 5, 7, 10, 14, 21, 28, 30]:

        # 1. Blood test
        add(
            "lab-v2-01",
            f"Complete the prescribed blood investigations after {days} days.",
            f"Get the prescribed blood tests done after {days} days.",
            f"{days} दिन बाद बताई गई खून की जाँच करवाएँ।"
        )

        # 2. Urine test
        add(
            "lab-v2-02",
            f"Undergo the prescribed urine examination after {days} days.",
            f"Get the prescribed urine test done after {days} days.",
            f"{days} दिन बाद बताई गई पेशाब की जाँच करवाएँ।"
        )

        # 3. CBC test
        add(
            "lab-v2-03",
            f"Repeat the complete blood count (CBC) test after {days} days.",
            f"Get your complete blood count (CBC) test done again after {days} days.",
            f"{days} दिन बाद खून की कोशिकाओं की गिनती वाली CBC जाँच दोबारा करवाएँ।"
        )

        # 4. Liver function test
        add(
            "lab-v2-04",
            f"Complete the prescribed liver function tests after {days} days.",
            f"Get the prescribed tests to check liver function done after {days} days.",
            f"{days} दिन बाद लिवर के कामकाज की बताई गई जाँच करवाएँ।"
        )

        # 5. Kidney function test
        add(
            "lab-v2-05",
            f"Complete the prescribed kidney function tests after {days} days.",
            f"Get the prescribed tests to check kidney function done after {days} days.",
            f"{days} दिन बाद किडनी के कामकाज की बताई गई जाँच करवाएँ।"
        )

        # 6. Blood glucose test
        add(
            "lab-v2-06",
            f"Undergo the prescribed blood glucose test after {days} days.",
            f"Get the prescribed blood sugar test done after {days} days.",
            f"{days} दिन बाद बताई गई ब्लड शुगर की जाँच करवाएँ।"
        )

        # 7. Laboratory appointment
        add(
            "lab-v2-07",
            f"Attend the scheduled laboratory appointment after {days} days.",
            f"Go to the laboratory for your planned appointment after {days} days.",
            f"{days} दिन बाद तय मुलाकात के लिए लैब जाएँ।"
        )

        # 8. Previous reports
        add(
            "lab-v2-08",
            f"Bring previous laboratory reports to the clinical review after {days} days.",
            f"Bring your earlier lab reports to your check-up after {days} days.",
            f"{days} दिन बाद जाँच के समय अपनी पुरानी लैब रिपोर्ट साथ लाएँ।"
        )

        # 9. Report collection
        add(
            "lab-v2-09",
            f"Collect the laboratory investigation reports after {days} days.",
            f"Collect your lab test reports after {days} days.",
            f"{days} दिन बाद अपनी लैब जाँच की रिपोर्ट प्राप्त करें।"
        )

    # 4 additional instruction templates

    add(
        "lab-v2-10",
        "Follow the laboratory's instructions for sample collection.",
        "Follow the instructions given by the lab for collecting your sample.",
        "जाँच का सैंपल लेने के लिए लैब द्वारा बताए गए निर्देशों का पालन करें।"
    )

    add(
        "lab-v2-11",
        "Confirm the fasting requirements with the laboratory before the scheduled test.",
        "Ask the lab whether you need to fast before your planned test.",
        "तय जाँच से पहले लैब से पुष्टि करें कि खाली पेट रहना जरूरी है या नहीं।"
    )

    add(
        "lab-v2-12",
        "Present the laboratory reports to the treating clinician for interpretation.",
        "Show your lab reports to your treating clinician to understand the results.",
        "जाँच के नतीजे समझने के लिए अपनी लैब रिपोर्ट इलाज करने वाले डॉक्टर को दिखाएँ।"
    )

    add(
        "lab-v2-13",
        "Contact the laboratory if the scheduled sample collection instructions are unclear.",
        "Contact the lab if you do not understand the instructions for your planned sample collection.",
        "यदि तय सैंपल लेने के निर्देश समझ में नहीं आएँ, तो लैब से संपर्क करें।"
    )

    return records


if __name__ == "__main__":

    from collections import Counter

    records = generate_laboratory()

    assert len(records) == 94

    originals = {
        " ".join(row["original"].lower().split())
        for row in records
    }

    assert len(originals) == 94

    print("=" * 60)
    print("LABORATORY GENERATOR TEST")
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
