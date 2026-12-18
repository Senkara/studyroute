from studyroute.paths import PROJECT_ROOT

import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score

from studyroute.classification.validation import create_splits
from studyroute.classification.representation import create_sbert, transform_sbert


def main():
    df = pd.read_csv(PROJECT_ROOT / "data/processed/prepared_dataset.csv")

    # Hazır SBERT vektörlerini sabit tutup sınıflandırıcıların ayarlarını deniyoruz.
    sbert = create_sbert()
    vectors = transform_sbert(sbert, df["metin"])

    results = []

    for fold, (train_idx, val_idx) in enumerate(create_splits(df), 1):

        X_train = vectors[train_idx]
        X_val = vectors[val_idx]

        y_train = df.iloc[train_idx]["konu"]
        y_val = df.iloc[val_idx]["konu"]

        models = {}

        for c in [0.1, 1.0, 10.0]:

            # Kullanılan sklearn sürümünde Logistic Regression için alpha=1/C.
            models[f"Logistic Regression C={c}"] = LogisticRegression(
                alpha=1 / c,
                max_iter=1000
            )

            models[f"SVM C={c}"] = SVC(
                C=c,
                kernel="rbf"
            )

        # MLP için iki farklı en fazla iterasyon sayısını karşılaştırıyoruz.
        for iterations in [500, 1000]:

            models[f"MLP iter={iterations}"] = MLPClassifier(
                hidden_layer_sizes=(64,),
                max_iter=iterations,
                random_state=42
            )

        for name, model in models.items():

            model.fit(X_train, y_train)
            predictions = model.predict(X_val)

            results.append({
                "Fold": fold,
                "Model": name,
                "Macro F1": f1_score(
                    y_val, predictions, average="macro"
                )
            })

    summary = pd.DataFrame(results).groupby(
        "Model"
    )["Macro F1"].mean().reset_index()

    summary = summary.sort_values("Macro F1", ascending=False)

    print(summary.to_string(index=False))

    summary.to_csv(PROJECT_ROOT / "results/project2/tuning_sbert_results.csv", index=False)

if __name__ == "__main__":
    main()
