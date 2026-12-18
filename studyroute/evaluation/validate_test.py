from studyroute.paths import PROJECT_ROOT

import pandas as pd
from studyroute.classification.representation import create_sbert, transform_sbert

def main():
    train = pd.read_csv(PROJECT_ROOT / "data/training/ai_konu_dataset.csv")
    test = pd.read_csv(PROJECT_ROOT / "data/evaluation/test_dataset.csv")

    print("Veri boyutu:", test.shape)

    print("\nEksik değerler:")
    print(test.isna().sum())

    print("\nKonu dağılımı:")
    print(test["topic"].value_counts())

    print("\nTest setindeki tekrar eden sorular:")
    print(test.duplicated(subset=["question"]).sum())

    # Yazım farkı olarak büyük harf ve baştaki/sondaki boşlukları göz ardı ediyoruz.
    train_questions = set(train["metin"].str.lower().str.strip())
    test_questions = set(test["question"].str.lower().str.strip())

    overlap = train_questions & test_questions

    print("\nEğitim ve test arasındaki birebir ortak sorular:")
    print(len(overlap))



    sbert = create_sbert()

    train_vectors = transform_sbert(sbert, train["metin"])
    test_vectors = transform_sbert(sbert, test["question"])

    # Normalize edilmiş SBERT vektörlerinin çarpımı kosinüs benzerliğini verir.
    similarities = test_vectors @ train_vectors.T

    # Her test sorusuna en çok benzeyen eğitim sorusunu buluyoruz.
    nearest_indices = similarities.argmax(axis=1)

    review = pd.DataFrame({
        "test_question": test["question"],
        "training_question": train.iloc[nearest_indices]["metin"].to_numpy(),
        "similarity": similarities.max(axis=1)
    })

    review = review.sort_values("similarity", ascending=False)

    print("\nEn benzer 15 soru çifti:")
    print(review.head(15).to_string(index=False))

    print("\n0.80 ve üzerindeki benzerlik sayısı:")
    print((review["similarity"] >= 0.80).sum())

    review.to_csv(
        PROJECT_ROOT / "data/processed/test_similarity_review.csv",
        index=False,
        encoding="utf-8-sig"
    )

if __name__ == "__main__":
    main()
