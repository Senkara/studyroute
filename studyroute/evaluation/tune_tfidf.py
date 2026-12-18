from studyroute.paths import PROJECT_ROOT

import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from studyroute.classification.validation import create_splits
from studyroute.classification.representation import create_tfidf, create_hybrid_tfidf


def main():
    df = pd.read_csv(PROJECT_ROOT / "data/processed/prepared_dataset.csv")
    results = []

    for fold, (train_idx, val_idx) in enumerate(create_splits(df), 1):

        train = df.iloc[train_idx]
        val = df.iloc[val_idx]

        # Kelime tabanlı TF-IDF ile Hybrid TF-IDF yöntemini aynı fold üzerinde karşılaştırıyoruz.
        vectorizers = {
            "Word TF-IDF": create_tfidf(),
            "Hybrid TF-IDF": create_hybrid_tfidf()
        }

        for name, vectorizer in vectorizers.items():

            # Doğrulama verisini eğitimde öğrenilen sözlükle dönüştürüyoruz.
            X_train = vectorizer.fit_transform(train["metin"])
            X_val = vectorizer.transform(val["metin"])

            # C arttıkça Logistic Regression düzenlileştirmesi zayıflar.
            for c in [0.1, 1.0, 10.0]:

                model = LogisticRegression(C=c, max_iter=1000)

                model.fit(X_train, train["konu"])

                predictions = model.predict(X_val)

                score = f1_score(
                    val["konu"],
                    predictions,
                    average="macro"
                )

                results.append({
                    "Fold": fold,
                    "Representation": name,
                    "C": c,
                    "Macro F1": score
                })


    results_df = pd.DataFrame(results)

    summary = results_df.groupby(
        ["Representation", "C"]
    )["Macro F1"].mean().reset_index()

    summary = summary.sort_values("Macro F1", ascending=False)

    print(summary.to_string(index=False))

    summary.to_csv(PROJECT_ROOT / "results/project2/tuning_tfidf_results.csv", index=False)

if __name__ == "__main__":
    main()
