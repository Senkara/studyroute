from studyroute.paths import PROJECT_ROOT

import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

from studyroute.classification.validation import create_splits
from studyroute.classification.ml_model import create_models
from studyroute.classification.representation import create_fasttext, transform_fasttext


def main():
    df = pd.read_csv(PROJECT_ROOT / "data/processed/prepared_dataset.csv")
    results = []

    for fold, (train_idx, val_idx) in enumerate(create_splits(df), 1):

        train = df.iloc[train_idx]
        val = df.iloc[val_idx]

        # Her fold için FastText modelini yalnızca eğitim sorularından öğreniyoruz.
        fasttext = create_fasttext(train["metin"])

        X_train = transform_fasttext(fasttext, train["metin"])
        X_val = transform_fasttext(fasttext, val["metin"])

        # Ölçekleme değerlerini eğitimden öğrenip doğrulamada aynen uyguluyoruz.
        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        # Orijinal ve ölçeklenmiş vektörleri aynı modellerle karşılaştırıyoruz.
        variants = {
            "Original": (X_train, X_val),
            "Scaled": (X_train_scaled, X_val_scaled)
        }

        for variant, (X_tr, X_va) in variants.items():

            for name, model in create_models().items():

                model.fit(X_tr, train["konu"])
                predictions = model.predict(X_va)

                results.append({
                    "Fold": fold,
                    "Variant": variant,
                    "Model": name,
                    "Macro F1": f1_score(
                        val["konu"],
                        predictions,
                        average="macro"
                    )
                })

    summary = pd.DataFrame(results).groupby(
        ["Variant", "Model"]
    )["Macro F1"].mean().reset_index()

    print(
        summary.pivot(
            index="Model",
            columns="Variant",
            values="Macro F1"
        )
    )

    summary.to_csv(PROJECT_ROOT / "results/project2/tuning_fasttext_results.csv", index=False)

if __name__ == "__main__":
    main()
