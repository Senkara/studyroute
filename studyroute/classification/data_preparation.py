from studyroute.paths import PROJECT_ROOT

import pandas as pd
import re
from difflib import SequenceMatcher
from itertools import combinations

# Küçük yazım farklarına rağmen aynı sorulara ortak bir anahtar veriyoruz.
def normalize_question(text):
    text = text.lower().strip()
    text = re.sub(r"\s+açıkla[.!?]*$", "", text)
    text = text.rstrip(".?!")
    text = " ".join(text.split())
    return text


def main():
    df = pd.read_csv(PROJECT_ROOT / "data/training/ai_konu_dataset.csv")

    # Orijinal soru metnini koruyup fold ayrımı için grup anahtarı ekliyoruz.
    df["group_key"] = df["metin"].apply(normalize_question)

    print("Toplam soru:", len(df))
    print("Benzersiz grup:", df["group_key"].nunique())

    groups = df[df.duplicated(subset=["group_key"], keep=False)]

    print(groups.sort_values("group_key").to_string(index=False))


    questions = df["group_key"].unique()
    similar_pairs = []

    # Benzer yazılmış soru çiftlerini karakter benzerliğine göre buluyoruz.
    for q1, q2 in combinations(questions, 2):
        similarity = SequenceMatcher(None, q1, q2).ratio()

        if similarity >= 0.85:
            similar_pairs.append((q1, q2, similarity))

    similar_pairs.sort(key=lambda x: x[2], reverse=True)

    print("\nBenzer soru çifti sayısı:", len(similar_pairs))

    for q1, q2, score in similar_pairs[:20]:
        print(f"{score:.2f} | {q1} | {q2}")


        pd.DataFrame(
        similar_pairs,
        columns=["question_1", "question_2", "similarity"]
    ).to_csv(PROJECT_ROOT / "data/processed/similar_pairs.csv", index=False, encoding="utf-8-sig")



        # Burada belirlediğimiz iki yazım farkını aynı anahtarda topluyoruz.
        df["group_key"] = df["group_key"].replace({
        "learning rate schedular nedir": "learning rate scheduler nedir",
        "f1 skoru nedir": "f1 score nedir"
    })

    # Soru sonundaki kalıpları kaldırarak aynı kavrama ait soruları grupluyoruz.
    df["group_key"] = df["group_key"].str.replace(
        r"\s+(nedir|ne demek|ne işe yarar|nasıl çalışır|nasıl yapılır|nasıl uygulanır|nasıl kullanılır|neden kullanılır|neden önemlidir|ne için kullanılır|nasıl hesaplanır)$",
        "",
        regex=True
    )

    df.to_csv(PROJECT_ROOT / "data/processed/prepared_dataset.csv", index=False, encoding="utf-8-sig")

    print("\nSon soru sayısı:", len(df))
    print("Son grup sayısı:", df["group_key"].nunique())

if __name__ == "__main__":
    main()
