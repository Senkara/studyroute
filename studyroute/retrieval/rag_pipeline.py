from studyroute.paths import PROJECT_ROOT

from pathlib import Path
import pymupdf
import json
from collections import Counter


DOCS_DIR = PROJECT_ROOT / "docs"


def load_documents():
    documents = []

    for pdf_path in sorted(DOCS_DIR.rglob("*.pdf")):

        topic = pdf_path.parent.name

        with pymupdf.open(pdf_path) as pdf:

            for page_number, page in enumerate(pdf, 1):

                text = page.get_text("text", sort=True).strip()

                documents.append({
                    "text": text,
                    "topic": topic,
                    "source": pdf_path.name,
                    "page": page_number
                })

    return documents
def create_chunks(documents, chunk_size=150, overlap=30):
    chunks = []

    for doc in documents:

        words = doc["text"].split()

        step = chunk_size - overlap

        for chunk_number, start in enumerate(
            range(0, len(words), step), 1
        ):

            end = start + chunk_size

            chunk_text = " ".join(words[start:end])

            chunk_id = (
                f"{doc['topic']}/{doc['source']}"
                f":p{doc['page']:03d}:c{chunk_number:02d}"
            )

            chunks.append({
                "chunk_id": chunk_id,
                "text": chunk_text,
                "topic": doc["topic"],
                "source": doc["source"],
                "page": doc["page"]
            })

            if end >= len(words):
                break

    return chunks
def retrieve_for_question(question, top_k=5):

    from studyroute.classification.topic_detector import predict_topic
    from studyroute.retrieval.vector_store import search_documents

    prediction = predict_topic(question)

    chunks = search_documents(
        question=question,
        topic=prediction["topic"],
        top_k=top_k
    )

    return {
        "question": question,
        "topic": prediction["topic"],
        "confidence": prediction["confidence"],
        "chunks": chunks
    }

if __name__ == "__main__":
    documents = load_documents()

    chunks = create_chunks(documents)

    print("Toplam sayfa:", len(documents))
    print("Toplam chunk:", len(chunks))

    print("\nKonu dağılımı:")

    print(Counter(chunk["topic"] for chunk in chunks))

    print("\nÖrnek chunk:")

    print(json.dumps(
        chunks[0],
        ensure_ascii=False,
        indent=2
    ))

    with open(PROJECT_ROOT / "data/processed/chunks.json", "w", encoding="utf-8") as f:
        json.dump(
            chunks,
            f,
            ensure_ascii=False,
            indent=2
        )