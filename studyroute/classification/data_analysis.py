from studyroute.paths import PROJECT_ROOT

import pandas as pd

def main():
    df=pd.read_csv(PROJECT_ROOT / "data/training/ai_konu_dataset.csv")

    print("İlk 5 veri:")

    print(df.head())

    print("\n Veri boyutu:")
    print(df.shape)

    print("\nKonu Dağılımı:")
    print(df["konu"].value_counts())

    print("\nEksik Değerler: ")
    print(df.isna().sum())
    # Aynı metnin kaç kez tekrarlandığını sayıyoruz.
    print("\n Tekrar eden soru sayısı:")
    print(df.duplicated(subset=["metin"]).sum())

    print("\nTekrar eden sorular:")

    # İlk kayıtları da göstererek aynı sorunun etiketlerini karşılaştırabiliriz.
    duplicates = df[df.duplicated(subset=["metin"], keep=False)]

    print(duplicates.sort_values("metin").to_string(index=False))

if __name__ == "__main__":
    main()
