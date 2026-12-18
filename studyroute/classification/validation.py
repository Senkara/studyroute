from studyroute.paths import PROJECT_ROOT

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


# Konu dağılımını dengede tutarken aynı grubu eğitim ve doğrulamaya bölmüyoruz.
def create_splits(df):
    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    return list(cv.split(
        df["metin"],
        df["konu"],
        groups=df["group_key"]
    ))


if __name__ == "__main__":
    df = pd.read_csv(PROJECT_ROOT / "data/processed/prepared_dataset.csv")

    for fold, (train_idx, val_idx) in enumerate(create_splits(df), 1):

        train = df.iloc[train_idx]
        val = df.iloc[val_idx]

        # İki tarafta ortak grup bulunup bulunmadığını kontrol ediyoruz.
        overlap = set(train["group_key"]) & set(val["group_key"])

        print(f"\nFold {fold}")
        print("Eğitim:", len(train))
        print("Doğrulama:", len(val))
        print("Ortak grup:", len(overlap))
        print("Doğrulama konu dağılımı:")
        print(val["konu"].value_counts())