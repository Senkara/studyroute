from studyroute.paths import PROJECT_ROOT

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from studyroute.classification.validation import create_splits
import re
import numpy as np
from gensim.models import FastText
from sentence_transformers import SentenceTransformer
from sklearn.pipeline import FeatureUnion



# Kelime ve karakter n-gram özelliklerini birleştiriyoruz.
def create_hybrid_tfidf():
    return FeatureUnion([
        ("word", create_tfidf()),

        ("char", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2
        ))
    ])


# Tek kelimeleri ve yan yana iki kelimeyi TF-IDF özelliği olarak alıyoruz.
def create_tfidf():
    return TfidfVectorizer(
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b\w+\b"
    )

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


# FastText kelime vektörlerini verilen eğitim metinlerinden öğreniyor.
def create_fasttext(texts):
    sentences = [tokenize(text) for text in texts]

    return FastText(
        sentences=sentences,
        vector_size=100,
        window=5,
        min_count=1,
        sg=1,
        epochs=30,
        bucket=50000,
        workers=1,
        seed=42
    )


def transform_fasttext(model, texts):
    vectors = []

    for text in texts:
        words = tokenize(text)

        # Kelime vektörlerinin ortalaması sorunun tek bir vektörünü oluşturuyor.
        if words:
            vector = np.mean(
                [model.wv[word] for word in words],
                axis=0
            )
        else:
            vector = np.zeros(model.vector_size)

        vectors.append(vector)

    return np.array(vectors)
# Önceden eğitilmiş çok dilli SBERT modelini yüklüyoruz.
def create_sbert():
    return SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device="cpu"
    )


# Cümle vektörlerini uzunluğu 1 olacak şekilde normalize ediyoruz.
def transform_sbert(model, texts):
    return model.encode(
        list(texts),
        normalize_embeddings=True
    )
if __name__ == "__main__":
    df = pd.read_csv(PROJECT_ROOT / "data/processed/prepared_dataset.csv")

    train_idx, val_idx = create_splits(df)[0]

    train = df.iloc[train_idx]
    val = df.iloc[val_idx]

    vectorizer = create_tfidf()

    # Sözlüğü yalnızca eğitim verisinden öğrenip doğrulamada aynı dönüşümü kullanıyoruz.
    X_train = vectorizer.fit_transform(train["metin"])
    X_val = vectorizer.transform(val["metin"])

    print("Eğitim matris boyutu:", X_train.shape)
    print("Doğrulama matris boyutu:", X_val.shape)
    print("Özellik sayısı:", len(vectorizer.get_feature_names_out()))


    fasttext = create_fasttext(train["metin"])

    X_train_ft = transform_fasttext(fasttext, train["metin"])
    X_val_ft = transform_fasttext(fasttext, val["metin"])

    print("\nFastText eğitim:", X_train_ft.shape)
    print("FastText doğrulama:", X_val_ft.shape)

    sbert = create_sbert()

    X_train_sbert = transform_sbert(sbert, train["metin"])
    X_val_sbert = transform_sbert(sbert, val["metin"])

    print("\nSBERT eğitim:", X_train_sbert.shape)
    print("SBERT doğrulama:", X_val_sbert.shape)