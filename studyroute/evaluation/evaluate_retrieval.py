from studyroute.paths import PROJECT_ROOT

import csv
import os
from collections import defaultdict
from pathlib import Path


BASE_DIR = PROJECT_ROOT
DATASET = BASE_DIR / "data/evaluation/evaluation_dataset.csv"
RESULTS_DIR = BASE_DIR / "results/project3"
TOP_K = 5
METRICS = ("recall_at_3", "recall_at_5", "mrr_at_5")


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_question(question, search_documents):
    # Konu sınıflandırması yerine değerlendirme verisindeki doğru etiketi kullanıyoruz.
    chunks = search_documents(
        question=question["question"], topic=question["topic"], top_k=TOP_K
    )
    if len(chunks) != TOP_K:
        raise RuntimeError(f"{question['question_id']}: expected {TOP_K} retrieved chunks.")

    expected_id = question["expected_chunk_id"]
    rank = next(
        (i for i, chunk in enumerate(chunks, 1) if chunk["chunk_id"] == expected_id),
        None,
    )
    result = {
        **question,
        "expected_rank": rank,
        "recall_at_3": int(rank is not None and rank <= 3),
        "recall_at_5": int(rank is not None),
        "mrr_at_5": 1 / rank if rank is not None else 0.0,
    }
    # Her sıralama konumu için kimlik ve cosine distance birlikte saklanır.
    for i, chunk in enumerate(chunks, 1):
        result[f"rank_{i}_chunk_id"] = chunk["chunk_id"]
        result[f"rank_{i}_distance"] = chunk["distance"]
    return result


def summarize(topic, rows):
    return {
        "topic": topic,
        "question_count": len(rows),
        "misses_at_5": sum(row["recall_at_5"] == 0 for row in rows),
        **{metric: sum(row[metric] for row in rows) / len(rows) for metric in METRICS},
    }


def main():
    # Yerel önbellekteki mevcut embedding modelini kullanır.
    os.environ["HF_HUB_OFFLINE"] = "1"
    from studyroute.retrieval.vector_store import search_documents

    with DATASET.open(encoding="utf-8-sig", newline="") as dataset:
        questions = list(csv.DictReader(dataset))
    if len(questions) != 50:
        raise ValueError("Evaluation dataset must contain exactly 50 questions.")

    grouped = defaultdict(list)
    details = []
    for i, question in enumerate(questions, 1):
        result = evaluate_question(question, search_documents)
        details.append(result)
        grouped[question["topic"]].append(result)
        print(f"{i:02d}/50 {question['question_id']} - rank: {result['expected_rank'] or 'miss'}")

    summary = [summarize("overall", details)]
    summary.extend(summarize(topic, rows) for topic, rows in grouped.items())
    failures = [row for row in details if row["recall_at_5"] == 0]

    RESULTS_DIR.mkdir(exist_ok=True)
    detail_fields = list(details[0])
    write_csv(RESULTS_DIR / "retrieval_details.csv", details, detail_fields)
    write_csv(RESULTS_DIR / "retrieval_summary.csv", summary, list(summary[0]))
    write_csv(RESULTS_DIR / "retrieval_failures.csv", failures, detail_fields)

    print(f"\n{'Topic':<20} {'N':>3} {'Recall@3':>10} {'Recall@5':>10} {'MRR@5':>10} {'Miss@5':>7}")
    for row in summary:
        print(
            f"{row['topic']:<20} {row['question_count']:>3} "
            f"{row['recall_at_3']:>10.4f} {row['recall_at_5']:>10.4f} "
            f"{row['mrr_at_5']:>10.4f} {row['misses_at_5']:>7}"
        )
    print(f"\nResults saved in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
