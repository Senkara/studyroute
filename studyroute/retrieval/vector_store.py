from studyroute.paths import PROJECT_ROOT

import atexit
import json
import chromadb

from functools import lru_cache
from pathlib import Path
from studyroute.retrieval.embeddings import embed_passages
from studyroute.retrieval.embeddings import embed_query
from studyroute.performance import measure


DB_PATH = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "studyroute_notes"


@lru_cache(maxsize=1)
def get_collection():
    # Bağlantı ve koleksiyon MCP süreci boyunca yeniden kullanılır.
    with measure("chroma.open"):
        client = chromadb.PersistentClient(path=str(DB_PATH))
        try:
            collection = client.get_or_create_collection(
                name=COLLECTION_NAME,
                embedding_function=None,
                configuration={
                    "hnsw": {
                        "space": "cosine"
                    }
                }
            )
        except Exception:
            client.close()
            raise

    atexit.register(client.close)
    return collection


def index_chunks(chunks):
    collection = get_collection()

    vectors = embed_passages(
        [chunk["text"] for chunk in chunks]
    )

    collection.upsert(
        ids=[chunk["chunk_id"] for chunk in chunks],

        documents=[chunk["text"] for chunk in chunks],

        embeddings=vectors.tolist(),

        metadatas=[
            {
                "topic": chunk["topic"],
                "source": chunk["source"],
                "page": chunk["page"],
                "chunk_id": chunk["chunk_id"]
            }
            for chunk in chunks
        ]
    )

    return collection.count()
def search_documents(question, topic, top_k=5):

    collection = get_collection()

    query_vector = embed_query(question)

    with measure("chroma.query"):
        results = collection.query(
            query_embeddings=[query_vector.tolist()],
            n_results=top_k,
            where={"topic": topic},
            include=["documents", "metadatas", "distances"]
        )

    retrieved_chunks = []

    for i, chunk_id in enumerate(results["ids"][0]):

        metadata = results["metadatas"][0][i]

        retrieved_chunks.append({
            "chunk_id": chunk_id,
            "text": results["documents"][0][i],
            "topic": metadata["topic"],
            "source": metadata["source"],
            "page": metadata["page"],
            "distance": results["distances"][0][i]
        })

    return retrieved_chunks

if __name__ == "__main__":
    with open(PROJECT_ROOT / "data/processed/chunks.json", encoding="utf-8") as f:
        chunks = json.load(f)

    count = index_chunks(chunks)

    print("ChromaDB kayıt sayısı:", count)
