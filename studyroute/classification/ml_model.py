from studyroute.paths import PROJECT_ROOT

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score

from studyroute.classification.validation import create_splits
from studyroute.classification.representation import create_tfidf


# Her deney için beş yeni, henüz eğitilmemiş model oluşturuyoruz.
def create_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),

        "SVM": SVC(kernel="rbf"),

        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            metric="cosine"
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ),

        "MLP": MLPClassifier(
            hidden_layer_sizes=(64,),
            max_iter=500,
            random_state=42
        )
    }
def create_final_models(representation):
    models = create_models()

    # Ölçeklemeden fayda gören FastText modellerine StandardScaler ekliyoruz.
    if representation == "FastText":
        for name in ["Logistic Regression", "SVM", "MLP"]:
            models[name] = make_pipeline(
                StandardScaler(),
                models[name]
            )

    # SBERT için çapraz doğrulamada seçilen model ayarlarını uyguluyoruz.
    elif representation == "SBERT":
        models["Logistic Regression"] = LogisticRegression(
            alpha=0.1,
            max_iter=1000
        )

        models["SVM"] = SVC(
            C=10,
            kernel="rbf"
        )

        models["MLP"] = MLPClassifier(
            hidden_layer_sizes=(64,),
            max_iter=1000,
            random_state=42
        )

    return models


# Hybrid TF-IDF ile seçilen Logistic Regression ayarı (C=10, alpha=0.1).
def create_selected_model():
    return LogisticRegression(
        alpha=0.1,
        max_iter=1000
    )


if __name__ == "__main__":
    df = pd.read_csv(PROJECT_ROOT / "data/processed/prepared_dataset.csv")

    # İlk fold ile modellerin başlangıç sonuçlarını inceliyoruz.
    train_idx, val_idx = create_splits(df)[0]

    train = df.iloc[train_idx]
    val = df.iloc[val_idx]

    vectorizer = create_tfidf()

    X_train = vectorizer.fit_transform(train["metin"])
    X_val = vectorizer.transform(val["metin"])

    y_train = train["konu"]
    y_val = val["konu"]

    for name, model in create_models().items():
        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)
        macro_f1 = f1_score(y_val, predictions, average="macro")

        print(f"\n{name}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")