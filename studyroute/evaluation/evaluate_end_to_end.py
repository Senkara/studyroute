"""StudyRoute end-to-end değerlendirmesi (gerçek API çağrıları açıkça çalıştırılır)."""

from studyroute.paths import PROJECT_ROOT

import argparse
import csv
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter


BASE_DIR = PROJECT_ROOT
DATASET = BASE_DIR / "data/evaluation/evaluation_dataset.csv"
RESULTS_DIR = BASE_DIR / "results/project3"
MODELS = {
    "openai": ("GPT-4o-mini", "OPENAI_MODEL"),
    "claude": ("Claude Haiku 5.5", "ANTHROPIC_MODEL"),
}
DATA_FIELDS = (
    "question_id", "question", "topic", "expected_chunk_id", "source", "page",
    "reference_answer",
)
FIELDS = (
    "provider", "model", "model_id", "question_id", "question", "correct_topic",
    "expected_chunk_id", "expected_source", "expected_page", "reference_answer",
    "answer", "predicted_topic", "confidence", "retrieved_chunk_ids",
    "retrieved_sources", "retrieved_chunks", "mcp_tool_calls",
    "successful_mcp_tool_calls", "mcp_tools", "mcp_reconnects", "response_seconds",
    "status", "error_type", "error_status", "error_message",
    "attempt_count", "started_at", "finished_at", "previous_attempts",
    "answer_score", "evaluation_note",
)
STATUSES = {"in_progress", "completed", "empty_answer", "incomplete_answer", "error", "interrupted"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def as_json(value):
    return json.dumps(value, ensure_ascii=False)


def read_dataset(path=DATASET):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not set(DATA_FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError("Evaluation dataset columns are incomplete.")
        questions = list(reader)
    ids = [q["question_id"] for q in questions]
    if len(ids) != 50 or len(set(ids)) != 50:
        raise ValueError("Evaluation dataset must contain 50 unique question IDs.")
    if any(not (q.get(field) or "").strip() for q in questions for field in DATA_FIELDS):
        raise ValueError("Evaluation dataset contains an empty required field.")
    return questions


def question_fields(question):
    return {
        "question_id": question["question_id"],
        "question": question["question"],
        "correct_topic": question["topic"],
        "expected_chunk_id": question["expected_chunk_id"],
        "expected_source": question["source"],
        "expected_page": question["page"],
        "reference_answer": question["reference_answer"],
    }


def read_checkpoint(path, provider, questions):
    if not path.exists():
        return {}
    expected = {q["question_id"]: question_fields(q) for q in questions}
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"{path.name}: unexpected result columns.")
        for row in reader:
            question_id = row["question_id"]
            if (
                question_id in rows
                or question_id not in expected
                or None in row
                or row["provider"] != provider
                or row["model"] != MODELS[provider][0]
                or row["status"] not in STATUSES
                or any(value is None for value in row.values())
                or any(row[key] != value for key, value in expected[question_id].items())
            ):
                raise ValueError(f"{path.name}: invalid or mismatched checkpoint row.")
            rows[question_id] = row
    return rows


def save_checkpoint(path, rows, questions):
    # Dosya önce aynı dizine yazılır, ardından atomik olarak değiştirilir.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8-sig", newline="", dir=path.parent,
            prefix=path.stem + "-", suffix=".tmp", delete=False,
        ) as output:
            temporary = Path(output.name)
            writer = csv.DictWriter(output, fieldnames=FIELDS)
            writer.writeheader()
            for question in questions:
                if question["question_id"] in rows:
                    writer.writerow(rows[question["question_id"]])
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def pending_questions(questions, rows, limit, retry_failed):
    selected = []
    for question in questions[:limit]:
        previous = rows.get(question["question_id"])
        if previous is None:
            selected.append(question)
        elif (
            retry_failed
            and previous["status"] != "completed"
            and not previous["answer_score"].strip()
            and not previous["evaluation_note"].strip()
        ):
            selected.append(question)
    return selected


def start_row(provider, model_id, question, previous):
    row = dict.fromkeys(FIELDS, "")
    history = []
    attempt = 1
    if previous is not None:
        history = json.loads(previous["previous_attempts"] or "[]")
        excluded = set(question_fields(question)) | {"previous_attempts", "provider", "model", "model_id"}
        history.append({
            key: previous[key] for key in FIELDS if key not in excluded
        })
        attempt = int(previous["attempt_count"]) + 1
    row.update(
        question_fields(question),
        provider=provider,
        model=MODELS[provider][0],
        model_id=model_id,
        status="in_progress",
        attempt_count=str(attempt),
        started_at=utc_now(),
        previous_attempts=as_json(history),
    )
    return row


class ObservedSession:
    """Gerçek MCP çağrılarını izler; LLM ve sunucu arasındaki veriyi değiştirmez."""

    def __init__(self, session):
        self.session = session
        self.calls = []

    async def list_tools(self):
        return await self.session.list_tools()

    async def call_tool(self, name, arguments):
        entry = {"name": name, "result": None, "successful": False}
        self.calls.append(entry)
        response = await self.session.call_tool(name, arguments)
        if not response.isError:
            try:
                result = response.structuredContent
                if result is None:
                    result = json.loads(response.content[0].text)
                entry["result"] = result
                entry["successful"] = True
            except (ValueError, IndexError, AttributeError, TypeError):
                # Asıl ayrıştırma ve hata işleme mevcut call_tool fonksiyonunda yapılır.
                pass
        return response


def collect_tools(row, calls):
    chunks = []
    for call_index, call in enumerate(calls, 1):
        result = call["result"]
        if not isinstance(result, dict):
            continue
        if call["name"] == "topic_detect":
            row["predicted_topic"] = result.get("topic") or ""
            confidence = result.get("confidence")
            row["confidence"] = confidence if confidence is not None else ""
        elif call["name"] == "doc_search":
            for rank, chunk in enumerate(result.get("chunks", []), 1):
                chunks.append({
                    "call_index": call_index,
                    "rank": rank,
                    "chunk_id": chunk["chunk_id"],
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "distance": chunk.get("distance"),
                })
    row["retrieved_chunk_ids"] = as_json([chunk["chunk_id"] for chunk in chunks])
    row["retrieved_sources"] = as_json([
        {"source": chunk["source"], "page": chunk["page"]} for chunk in chunks
    ])
    row["retrieved_chunks"] = as_json(chunks)
    row["mcp_tool_calls"] = len(calls)
    row["successful_mcp_tool_calls"] = sum(call["successful"] for call in calls)
    row["mcp_tools"] = as_json([call["name"] for call in calls])


def record_error(row, error):
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    row["error_type"] = type(error).__name__
    status = getattr(error, "status_code", None)
    row["error_status"] = status if status is not None else ""
    # SDK hata metni hassas bağlantı veya kimlik bilgileri içerebilir.
    messages = {
        400: "Provider rejected the request.",
        401: "Authentication failed.",
        403: "Provider permission denied.",
        404: "Model or resource unavailable.",
        408: "Request timed out.",
        429: "Rate or quota limit reached.",
    }
    incomplete_messages = {
        "Required search or file reading was not completed.",
        "Maximum tool rounds exceeded.",
        "Kaynak bilgisi alınamadı.",
        "Maksimum işlem sınırına ulaşıldı.",
    }
    if isinstance(error, KeyboardInterrupt):
        row.update(status="interrupted", error_message="Request interrupted.")
    elif isinstance(error, RuntimeError) and str(error) in incomplete_messages:
        row.update(status="incomplete_answer", error_message=str(error))
    else:
        row.update(
            status="error",
            error_message=messages.get(status, "Request failed; see error type and HTTP status."),
        )


def evaluate_question(row, provider_function, connection):
    timings = []
    observer = ObservedSession(connection)
    started = perf_counter()
    interrupted = False
    try:
        # Referans cevap ve beklenen etiketler yalnızca CSV'de kalır.
        result = connection.run(
            lambda session: provider_function(observer, row["question"]), timings
        )
        answer = result.get("answer")
        if isinstance(answer, str) and answer.strip():
            row.update(answer=answer, status="completed")
        else:
            row.update(status="empty_answer", error_type="EmptyAnswer",
                       error_message="No final answer was returned.")
    except KeyboardInterrupt as error:
        interrupted = True
        connection.close()
        record_error(row, error)
    except Exception as error:
        record_error(row, error)

    row["response_seconds"] = round(perf_counter() - started, 6)
    row["finished_at"] = utc_now()
    row["mcp_reconnects"] = sum(e["stage"] == "mcp.reconnect" for e in timings)
    collect_tools(row, observer.calls)
    return interrupted


def evaluate_model(provider, model_id, questions, rows, pending, path, provider_function, connection_factory):
    if any(row["model_id"] != model_id for row in rows.values()):
        raise ValueError(f"{path.name}: configured model differs from saved model_id.")
    connection = connection_factory()
    try:
        for question in pending:
            question_id = question["question_id"]
            row = start_row(provider, model_id, question, rows.get(question_id))
            rows[question_id] = row
            # İstekten önce işaretliyoruz; kesintide belirsiz bir isteği otomatik tekrarlamıyoruz.
            save_checkpoint(path, rows, questions)
            interrupted = evaluate_question(row, provider_function, connection)
            save_checkpoint(path, rows, questions)
            print(f"{provider} {question_id}: {row['status']} ({row['response_seconds']:.2f}s)", flush=True)
            if interrupted:
                raise KeyboardInterrupt
            if row["error_status"] in (401, 403, 404, 429):
                print(f"{provider}: stopped after HTTP {row['error_status']}; progress saved.", flush=True)
                break
    finally:
        connection.close()
    print(f"{provider}: {sum(r['status'] == 'completed' for r in rows.values())}/50 completed.")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("both", *MODELS), default="both")
    parser.add_argument("--limit", type=int, default=50, help="First N questions per selected model (1–50).")
    parser.add_argument("--retry-failed", action="store_true",
                        help="Retry failed, empty or interrupted rows without student notes; may incur charges.")
    parser.add_argument("--dry-run", action="store_true", help="Show pending counts without loading API configuration.")
    args = parser.parse_args()
    if not 1 <= args.limit <= 50:
        parser.error("--limit must be between 1 and 50.")
    return args


def main():
    args = parse_args()
    questions = read_dataset()
    providers = list(MODELS) if args.model == "both" else [args.model]

    if args.dry_run:
        for provider in providers:
            path = RESULTS_DIR / f"end_to_end_{provider}.csv"
            rows = read_checkpoint(path, provider, questions)
            pending = pending_questions(questions, rows, args.limit, args.retry_failed)
            print(f"{provider}: {len(pending)} pending in first {args.limit} questions; no API calls.")
        return

    from filelock import FileLock
    from studyroute.llm.llm_client import ask_openai, ask_claude
    from studyroute.mcp.session_mcp import PersistentMCP

    functions = {"openai": ask_openai, "claude": ask_claude}
    RESULTS_DIR.mkdir(exist_ok=True)
    for provider in providers:
        path = RESULTS_DIR / f"end_to_end_{provider}.csv"
        # Paralel iki çalıştırmanın aynı soruya ücretli istek göndermesini önler.
        with FileLock(str(path) + ".lock", timeout=0):
            rows = read_checkpoint(path, provider, questions)
            pending = pending_questions(questions, rows, args.limit, args.retry_failed)
            if not pending:
                print(f"{provider}: no pending questions in first {args.limit}.")
                continue
            model_id = os.environ.get(MODELS[provider][1])
            if not model_id or not model_id.strip():
                raise ValueError(f"Missing configured model for {provider}.")
            evaluate_model(provider, model_id, questions, rows, pending, path,
                           functions[provider], PersistentMCP)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Saved checkpoints are retained.", flush=True)
        raise SystemExit(130)
