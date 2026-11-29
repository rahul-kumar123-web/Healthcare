
def generate_diet():

    records = []

    def add(group, original, english, hindi):

        records.append({
            "category": "diet",
            "template_group": group,
            "original": original,
            "english": english,
            "hindi": hindi,
            "source": "synthetic",
            "review_status": "pending_clinician_review"
        })

    # 9 template groups × 10 variations = 90 pairs

    for days in [2, 3, 4, 5, 7, 10, 14, 21, 28, 30]:

        # 1. Dietary monitoring
        add(
            "diet-v2-01",
            f"Document all meals and snacks consumed over the next {days} days.",
            f"Write down all the meals and snacks you eat for the next {days} days.",
            f"अगले {days} दिनों तक अपने सभी भोजन और नाश्ते का रिकॉर्ड लिखें।"
        )

        # 2. Fluid intake monitoring
        add(
            "diet-v2-02",
            f"Maintain a daily record of fluid intake for {days} days.",
            f"Write down how much fluid you drink each day for {days} days.",
            f"{days} दिनों तक हर दिन पिए गए तरल पदार्थों की मात्रा लिखें।"
        )

        # 3. Prescribed meal plan
        add(
            "diet-v2-03",
            f"Adhere to the meal plan provided by the dietitian for {days} days.",
            f"Follow the food plan given by your dietitian for {days} days.",
            f"{days} दिनों तक आहार विशेषज्ञ के बताए खान-पान के प्लान का पालन करें।"
        )

        # 4. Salt restriction
        add(
            "diet-v2-04",
            f"Follow the prescribed sodium restriction for {days} days.",
            f"Follow the given limit on sodium in your food for {days} days.",
            f"{days} दिनों तक भोजन में सोडियम की बताई गई सीमा का पालन करें।"
        )

        # 5. Fluid restriction
        add(
            "diet-v2-05",
            f"Maintain the prescribed fluid intake limit for {days} days.",
            f"Follow the given limit on how much fluid you can drink for {days} days.",
            f"{days} दिनों तक तरल पदार्थ पीने की बताई गई सीमा का पालन करें।"
        )

        # 6. Appetite monitoring
        add(
            "diet-v2-06",
            f"Record any changes in appetite each day for {days} days.",
            f"Write down any changes in your appetite every day for {days} days.",
            f"{days} दिनों तक हर दिन भूख में होने वाले बदलाव लिखें।"
        )

        # 7. Dietary consultation
        add(
            "diet-v2-07",
            f"Attend the scheduled dietary consultation after {days} days.",
            f"Meet your dietitian at the planned appointment after {days} days.",
            f"{days} दिन बाद तय मुलाकात में आहार विशेषज्ञ से मिलें।"
        )

        # 8. Food tolerance
        add(
            "diet-v2-08",
            f"Document any discomfort experienced after meals for {days} days.",
            f"For {days} days, write down any discomfort you feel after eating.",
            f"{days} दिनों तक भोजन के बाद होने वाली किसी भी परेशानी को लिखें।"
        )

        # 9. Dietary modification warning
        add(
            "diet-v2-09",
            f"Do not modify the prescribed diet during the next {days} days without clinician approval.",
            f"Do not change your prescribed diet for the next {days} days without your clinician's approval.",
            f"अगले {days} दिनों तक डॉक्टर की अनुमति के बिना बताया गया आहार न बदलें।"
        )

    # 7 additional distinct instruction templates

    add(
        "diet-v2-10",
        "Bring the completed food diary to your next dietary consultation.",
        "Bring your completed food diary when you next meet your dietitian.",
        "आहार विशेषज्ञ से अगली मुलाकात में अपने खान-पान की पूरी डायरी साथ लाएँ।"
    )

    add(
        "diet-v2-11",
        "Record the quantity of food consumed at each meal.",
        "Write down how much food you eat at each meal.",
        "हर बार भोजन करते समय खाए गए भोजन की मात्रा लिखें।"
    )

    add(
        "diet-v2-12",
        "Document the time of each meal in the dietary diary.",
        "Write down the time of each meal in your food diary.",
        "अपने खान-पान की डायरी में हर बार भोजन करने का समय लिखें।"
    )

    add(
        "diet-v2-13",
        "Inform the dietitian about any known food allergies.",
        "Tell your dietitian about any food allergies you know you have.",
        "खाने की जिन चीजों से आपको एलर्जी होने की जानकारी है, उनके बारे में आहार विशेषज्ञ को बताएँ।"
    )

    add(
        "diet-v2-14",
        "Discuss persistent difficulty swallowing with the treating clinician.",
        "Tell your treating clinician if you continue to have trouble swallowing.",
        "यदि निगलने में लगातार परेशानी हो रही है, तो अपने इलाज करने वाले डॉक्टर को बताएँ।"
    )

    add(
        "diet-v2-15",
        "Follow the prescribed food consistency until the next clinical review.",
        "Follow the given instructions about food texture until your next check-up.",
        "अगली जाँच तक भोजन के गाढ़ेपन और बनावट से जुड़े बताए गए निर्देशों का पालन करें।"
    )

    add(
        "diet-v2-16",
        "Seek clarification from the dietitian if the prescribed meal plan is unclear.",
        "Ask your dietitian to explain the food plan if you do not understand it.",
        "यदि बताया गया खान-पान का प्लान समझ में नहीं आए, तो आहार विशेषज्ञ से स्पष्ट जानकारी लें।"
    )

    return records


if __name__ == "__main__":

    from collections import Counter

    records = generate_diet()

    assert len(records) == 97

    originals = {
        " ".join(row["original"].lower().split())
        for row in records
    }

    assert len(originals) == 97

    print("=" * 60)
    print("DIET AND NUTRITION GENERATOR TEST")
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

