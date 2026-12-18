from studyroute.paths import PROJECT_ROOT

import pandas as pd
import joblib

from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from studyroute.classification.ml_model import create_final_models, create_selected_model

from studyroute.classification.representation import (
    create_tfidf,
    create_hybrid_tfidf,
    create_fasttext,
    transform_fasttext,
    create_sbert,
    transform_sbert
)

def main():
    train = pd.read_csv(PROJECT_ROOT / "data/processed/prepared_dataset.csv")
    test = pd.read_csv(PROJECT_ROOT / "data/evaluation/test_dataset.csv")

    # Eğitimdeki konu adlarını testte kullanılan İngilizce etiketlerle eşleştiriyoruz.
    label_map = {
        "derin_ogrenme": "deep_learning",
        "makine_ogrenmesi": "machine_learning",
        "optimizasyon": "optimization",
        "arama_algoritmalari": "search_algorithms",
        "nlp": "nlp"
    }

    y_train = train["konu"].map(label_map)
    y_test = test["topic"]

    labels = list(label_map.values())

    assert not y_train.isna().any()
    assert set(y_test) == set(labels)

    output_dir = PROJECT_ROOT / "results/project2"
    output_dir.mkdir(exist_ok=True)

    results = []


    def evaluate_model(rep_name, model_name, predictions):

        accuracy = accuracy_score(y_test, predictions)

        macro_f1 = f1_score(
            y_test, predictions, average="macro"
        )

        results.append({
            "Representation": rep_name,
            "Model": model_name,
            "Accuracy": accuracy,
            "Macro F1": macro_f1
        })

        # Matrisin satırları gerçek, sütunları tahmin edilen konuları gösteriyor.
        matrix = confusion_matrix(
            y_test, predictions, labels=labels
        )

        filename = f"{rep_name}_{model_name}".replace(" ", "_")

        pd.DataFrame(
            matrix, index=labels, columns=labels
        ).to_csv(output_dir / f"{filename}_cm.csv")

        print(f"{rep_name} - {model_name}: {macro_f1:.4f}")


    # TF-IDF
    tfidf = create_tfidf()

    # Test sorularını öğrenme aşamasına katmadan eğitimdeki dönüşümü kullanıyoruz.
    X_train_tf = tfidf.fit_transform(train["metin"])
    X_test_tf = tfidf.transform(test["question"])


    # FastText
    fasttext = create_fasttext(train["metin"])

    X_train_ft = transform_fasttext(fasttext, train["metin"])
    X_test_ft = transform_fasttext(fasttext, test["question"])


    # SBERT
    sbert = create_sbert()

    X_train_sb = transform_sbert(sbert, train["metin"])
    X_test_sb = transform_sbert(sbert, test["question"])


    representations = {
        "TF-IDF": (X_train_tf, X_test_tf),
        "FastText": (X_train_ft, X_test_ft),
        "SBERT": (X_train_sb, X_test_sb)
    }


    # 15 temel kombinasyon
    for rep_name, (X_train, X_test) in representations.items():

        for model_name, model in create_final_models(rep_name).items():

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            evaluate_model(rep_name, model_name, predictions)


    # Seçilen optimize edilmiş model
    # CV'de önceden seçilen temsil ve modeli tek bir Pipeline içinde birleştiriyoruz.
    selected_model = make_pipeline(
        create_hybrid_tfidf(),
        create_selected_model()
    )

    selected_model.fit(train["metin"], y_train)

    predictions = selected_model.predict(test["question"])

    evaluate_model(
        "Hybrid TF-IDF",
        "Logistic Regression",
        predictions
    )


    # Seçilen modelin detaylı raporu
    print("\nSELECTED MODEL CLASSIFICATION REPORT:")

    print(classification_report(
        y_test,
        predictions,
        labels=labels,
        zero_division=0
    ))


    # Yanlış ve doğru tahminleri kaydet
    prediction_df = test.copy()
    prediction_df["prediction"] = predictions

    prediction_df.to_csv(
        output_dir / "selected_predictions.csv",
        index=False
    )


    # Bütün sonuçları kaydet
    summary = pd.DataFrame(results).sort_values(
        "Macro F1", ascending=False
    )

    print("\nFINAL TEST RESULTS:")
    print(summary.to_string(index=False))

    summary.to_csv(
        output_dir / "final_test_results.csv",
        index=False
    )


    # Project 3 için eğitilmiş modeli kaydet
    # Eğitilmiş metin dönüşümü ve sınıflandırıcı birlikte kaydediliyor.
    joblib.dump(
        selected_model,
        PROJECT_ROOT / "models/topic_classifier.joblib"
    )

if __name__ == "__main__":
    main()
