from studyroute.paths import PROJECT_ROOT

import joblib
from pathlib import Path
from studyroute.performance import measure

# Modeli bu Python dosyasının bulunduğu klasörden yüklüyoruz.
model_path = PROJECT_ROOT / "models/topic_classifier.joblib"

with measure("classifier.load"):
    model = joblib.load(model_path)


def predict_topic(question):
    question = question.strip()

    if not question:
        raise ValueError("Soru boş olamaz.")

    # Pipeline soruyu vektöre çevirip beş konu için olasılık hesaplar.
    with measure("classifier.predict"):
        probabilities = model.predict_proba([question])[0]

    # En yüksek olasılığa sahip konu tahmin, olasılığı da güven skorudur.
    best_index = probabilities.argmax()

    return {
        "topic": model.classes_[best_index],
        "confidence": float(probabilities[best_index])
    }


if __name__ == "__main__":
    while True:
        question = input("\nSorunuz: ")

        if question.lower() == "exit":
            break

        if not question.strip():
            continue

        result = predict_topic(question)

        print("Konu:", result["topic"])
        print(f"Güven skoru: {result['confidence']:.2%}")
