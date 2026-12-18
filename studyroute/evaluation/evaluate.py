from studyroute.paths import PROJECT_ROOT

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from studyroute.classification.validation import create_splits
from studyroute.classification.ml_model import create_models

from studyroute.classification.representation import (
    create_tfidf,
    create_fasttext,
    transform_fasttext,
    create_sbert,
    transform_sbert
)

def main():
    df = pd.read_csv(PROJECT_ROOT / "data/processed/prepared_dataset.csv")
    results = []

    # SBERT sabit bir model olduğundan vektörleri fold döngüsünden önce çıkarıyoruz.
    sbert = create_sbert()
    sbert_vectors = transform_sbert(sbert, df["metin"])


    for fold, (train_idx, val_idx) in enumerate(create_splits(df), 1):

        print(f"\nFold {fold}/5")

        train = df.iloc[train_idx]
        val = df.iloc[val_idx]

        y_train = train["konu"]
        y_val = val["konu"]

        # TF-IDF
        tfidf = create_tfidf()

        # TF-IDF sözlüğü ve ağırlıkları yalnızca bu fold'un eğitim metinlerinden öğrenilir.
        X_train_tf = tfidf.fit_transform(train["metin"])
        X_val_tf = tfidf.transform(val["metin"])

        # FastText
        fasttext = create_fasttext(train["metin"])

        X_train_ft = transform_fasttext(fasttext, train["metin"])
        X_val_ft = transform_fasttext(fasttext, val["metin"])

        # SBERT
        X_train_sb = sbert_vectors[train_idx]
        X_val_sb = sbert_vectors[val_idx]

        representations = {
            "TF-IDF": (X_train_tf, X_val_tf),
            "FastText": (X_train_ft, X_val_ft),
            "SBERT": (X_train_sb, X_val_sb)
        }

        # Her fold içinde üç temsil yöntemini beş modelle ayrı ayrı deniyoruz.
        for rep_name, (X_train, X_val) in representations.items():

            for model_name, model in create_models().items():

                model.fit(X_train, y_train)
                predictions = model.predict(X_val)

                results.append({
                    "Fold": fold,
                    "Representation": rep_name,
                    "Model": model_name,
                    "Accuracy": accuracy_score(y_val, predictions),
                    "Macro F1": f1_score(
                        y_val, predictions, average="macro"
                    )
                })

                print(f"{rep_name} - {model_name}: tamamlandı")


    results_df = pd.DataFrame(results)

    # Her kombinasyonun beş fold ortalamasını ve F1 standart sapmasını hesaplıyoruz.
    summary = results_df.groupby(
        ["Representation", "Model"]
    ).agg(
        Accuracy_mean=("Accuracy", "mean"),
        F1_mean=("Macro F1", "mean"),
        F1_std=("Macro F1", "std")
    ).reset_index()

    summary = summary.sort_values("F1_mean", ascending=False)

    print("\nORTALAMA SONUÇLAR:")
    print(summary.to_string(index=False))

    results_df.to_csv(PROJECT_ROOT / "results/project2/cv_detailed_results.csv", index=False)
    summary.to_csv(PROJECT_ROOT / "results/project2/cv_summary.csv", index=False)

if __name__ == "__main__":
    main()
