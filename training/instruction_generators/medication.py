
def generate_medication():

    records = []

    def add(group, original, english, hindi):

        records.append({
            "category": "medication",
            "template_group": group,
            "original": original,
            "english": english,
            "hindi": hindi,
            "source": "synthetic",
            "review_status": "pending_clinician_review"
        })

    # 18 template groups × 10 variations = 180 pairs

    for days in [2, 3, 4, 5, 6, 7, 8, 10, 12, 14]:

        # 1. Once daily
        add(
            "med-v2-01",
            f"Administer the prescribed medicine once daily for {days} days.",
            f"Take the prescribed medicine once a day for {days} days.",
            f"बताई गई दवा {days} दिनों तक दिन में एक बार लें।"
        )

        # 2. Twice daily
        add(
            "med-v2-02",
            f"Administer the prescribed medicine twice daily for {days} days.",
            f"Take the prescribed medicine two times a day for {days} days.",
            f"बताई गई दवा {days} दिनों तक दिन में दो बार लें।"
        )

        # 3. Three times daily
        add(
            "med-v2-03",
            f"Take the prescribed medicine three times daily for {days} days.",
            f"Take the prescribed medicine three times a day for {days} days.",
            f"बताई गई दवा {days} दिनों तक दिन में तीन बार लें।"
        )

        # 4. Four times daily
        add(
            "med-v2-04",
            f"Take the prescribed medicine four times daily for {days} days.",
            f"Take the prescribed medicine four times a day for {days} days.",
            f"बताई गई दवा {days} दिनों तक दिन में चार बार लें।"
        )

        # 5. Before breakfast
        add(
            "med-v2-05",
            f"Take the prescribed medicine before breakfast for {days} days.",
            f"Take the prescribed medicine before your morning meal for {days} days.",
            f"बताई गई दवा {days} दिनों तक सुबह के नाश्ते से पहले लें।"
        )

        # 6. After breakfast
        add(
            "med-v2-06",
            f"Take the prescribed medicine after breakfast for {days} days.",
            f"Take the prescribed medicine after your morning meal for {days} days.",
            f"बताई गई दवा {days} दिनों तक सुबह के नाश्ते के बाद लें।"
        )

        # 7. Before dinner
        add(
            "med-v2-07",
            f"Take the prescribed medicine before dinner for {days} days.",
            f"Take the prescribed medicine before your evening meal for {days} days.",
            f"बताई गई दवा {days} दिनों तक रात के खाने से पहले लें।"
        )

        # 8. After dinner
        add(
            "med-v2-08",
            f"Take the prescribed medicine after dinner for {days} days.",
            f"Take the prescribed medicine after your evening meal for {days} days.",
            f"बताई गई दवा {days} दिनों तक रात के खाने के बाद लें।"
        )

        # 9. Morning administration
        add(
            "med-v2-09",
            f"Administer the prescribed medicine every morning for {days} days.",
            f"Take the prescribed medicine every morning for {days} days.",
            f"बताई गई दवा {days} दिनों तक हर सुबह लें।"
        )

        # 10. Evening administration
        add(
            "med-v2-10",
            f"Administer the prescribed medicine every evening for {days} days.",
            f"Take the prescribed medicine every evening for {days} days.",
            f"बताई गई दवा {days} दिनों तक हर शाम लें।"
        )

        # 11. Medication diary
        add(
            "med-v2-11",
            f"Maintain a record of medication intake for {days} days.",
            f"Write down when you take your medicines for {days} days.",
            f"{days} दिनों तक दवा लेने का रिकॉर्ड लिखकर रखें।"
        )

        # 12. Medication schedule
        add(
            "med-v2-12",
            f"Adhere to the prescribed medication schedule for {days} days.",
            f"Follow the given medicine schedule for {days} days.",
            f"{days} दिनों तक दवा लेने के बताए गए समय का पालन करें।"
        )

        # 13. Dose modification warning
        add(
            "med-v2-13",
            f"Do not modify the prescribed dose during the next {days} days without clinician approval.",
            f"Do not change your prescribed dose during the next {days} days without your clinician's approval.",
            f"अगले {days} दिनों तक डॉक्टर की अनुमति के बिना दवा की खुराक न बदलें।"
        )

        # 14. Medication review
        add(
            "med-v2-14",
            f"Attend a medication review appointment after {days} days.",
            f"Visit your clinician after {days} days to review your medicines.",
            f"{days} दिन बाद अपनी दवाओं की समीक्षा के लिए डॉक्टर से मिलें।"
        )

        # 15. Medication list
        add(
            "med-v2-15",
            f"Bring the current medication list to the appointment after {days} days.",
            f"Bring a list of your current medicines to your appointment after {days} days.",
            f"{days} दिन बाद मुलाकात के समय अपनी वर्तमान दवाओं की सूची साथ लाएँ।"
        )

        # 16. Explicit OD meaning
        add(
            "med-v2-16",
            f"Take the prescribed medicine OD (once daily) for {days} days.",
            f"Take the prescribed medicine once a day for {days} days.",
            f"बताई गई दवा {days} दिनों तक दिन में एक बार लें।"
        )

        # 17. Explicit BD meaning
        add(
            "med-v2-17",
            f"Take the prescribed medicine BD (twice daily) for {days} days.",
            f"Take the prescribed medicine twice a day for {days} days.",
            f"बताई गई दवा {days} दिनों तक दिन में दो बार लें।"
        )

        # 18. Explicit TDS meaning
        add(
            "med-v2-18",
            f"Take the prescribed medicine TDS (three times daily) for {days} days.",
            f"Take the prescribed medicine three times a day for {days} days.",
            f"बताई गई दवा {days} दिनों तक दिन में तीन बार लें।"
        )

    return records


if __name__ == "__main__":

    from collections import Counter

    records = generate_medication()

    assert len(records) == 180

    originals = {
        row["original"].strip().lower()
        for row in records
    }

    assert len(originals) == 180

    print("=" * 60)
    print("MEDICATION GENERATOR TEST")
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

    print("\nSample record:")

    sample = records[0]

    print("Original:", sample["original"])
    print("English:", sample["english"])
    print("Hindi:", sample["hindi"])

    print("\nDuplicate instructions: 0")
    print("Clinical review: Pending")
    print("GENERATOR TEST PASSED")
