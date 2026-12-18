from studyroute.paths import PROJECT_ROOT

import json
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from studyroute.performance import measure


@lru_cache(maxsize=1)
def get_embedding_model():
    with measure("embedding.load"):
        return SentenceTransformer(
            "intfloat/multilingual-e5-small",
            device="cpu"
        )


def embed_passages(texts):
    model = get_embedding_model()

    return model.encode(
        ["passage: " + text for text in texts],
        normalize_embeddings=True
    )


def embed_query(question):
    model = get_embedding_model()

    with measure("embedding.encode_query"):
        return model.encode(
            ["query: " + question],
            normalize_embeddings=True
        )[0]


if __name__ == "__main__":
    with open(PROJECT_ROOT / "data/processed/chunks.json", encoding="utf-8") as f:
        chunks = json.load(f)

    model = get_embedding_model()

    vectors = embed_passages(
        [chunk["text"] for chunk in chunks[:5]]
    )

    query_vector = embed_query(
        "Backpropagation nasıl çalışır?"
    )

    print("Chunk vektörleri:", vectors.shape)
    print("Soru vektörü:", query_vector.shape)

    token_lengths = [
        len(model.tokenizer.encode("passage: " + chunk["text"]))
        for chunk in chunks
    ]

    print("Model token sınırı:", model.max_seq_length)
    print("En uzun chunk (token):", max(token_lengths))

    print("Sınırı aşan chunk sayısı:",
          sum(n > model.max_seq_length for n in token_lengths))
