import os
import re
import uuid
from html import escape
from pathlib import Path
from threading import Lock

import pymupdf
import streamlit as st
from dotenv import load_dotenv
from studyroute.performance import format_timings
from studyroute.mcp.session_mcp import PersistentMCP


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
MODELS = {"GPT-4o-mini": "OPENAI_MODEL", "Claude Haiku 5.5": "ANTHROPIC_MODEL"}
EXAMPLES = {
    "Deep learning": "How does backpropagation update the weights of a neural network?",
    "Machine learning": "What is the difference between logistic and linear regression?",
    "Optimization": "What makes an optimization problem convex?",
    "Search algorithms": "How does A* use a heuristic to choose the next node?",
    "Natural language processing": "How does Word2Vec learn word embeddings?",
}


class UploadError(ValueError):
    pass


@st.cache_resource
def pdf_lock():
    # Aynı anda gelen yüklemelerde PyMuPDF işlemlerini sırayla yapıyoruz.
    return Lock()


@st.cache_resource(
    scope="session",
    validate=lambda connection: connection.is_open(),
    on_release=lambda connection: connection.close(),
    show_spinner=False,
)
def mcp_connection():
    return PersistentMCP()


def save_pdf(upload, directory, validation_lock=None):
    data = upload.getvalue()
    # Bozuk bir PDF'nin diskte kilitli kalmaması için önce bellekte kontrol ediyoruz.
    try:
        with (validation_lock if validation_lock is not None else pdf_lock()), pymupdf.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise UploadError("This PDF is locked. Upload an unlocked copy.")
            if not pdf.is_pdf or not pdf.page_count:
                raise UploadError("Please upload a valid PDF with at least one page.")
            if not any(page.get_text().strip() for page in pdf):
                raise UploadError("No readable text found. Upload a PDF with selectable text.")
    except UploadError:
        raise
    except Exception as exc:
        raise UploadError("Cannot read this PDF. Check the file or upload another copy.") from exc
    # Orijinal dosya adı sadece arayüzde gösterilir.
    file_id = uuid.uuid4().hex
    path = Path(directory) / f"{file_id}.pdf"
    try:
        path.write_bytes(data)
    except OSError:
        path.unlink(missing_ok=True)
        raise
    return file_id


def technical_details(result, model, filename):
    # Geçmişte yalnızca gösterilecek bilgileri tutuyoruz.
    pages = {}
    confidence = None
    tools = []
    for call in result["tool_log"]:
        name = call["name"]
        tools.append(name)
        output = call["result"]
        if name == "topic_detect":
            confidence = output.get("confidence")
        elif name == "doc_search":
            for chunk in output["chunks"]:
                pages.setdefault(chunk["source"], set()).add(chunk["page"])
        elif name == "file_read":
            # pdf_reader her metin bölümünün başına sayfa numarasını ekliyor.
            numbers = re.findall(r"^\[Page (\d+)\]$", output["text"], re.MULTILINE)
            pages.setdefault(filename, set()).update(map(int, numbers))

    return {
        "topic": result["topic"],
        "confidence": confidence,
        "model": os.environ[MODELS[model]],
        "calls": result["tool_calls"],
        "tools": tools,
        "pages": pages,
    }


async def ask(question, model, upload, connection, validation_lock=None):
    # Mevcut istemci yalnızca soru gönderildiğinde yüklenir.
    from studyroute.llm.llm_client import ask_claude, ask_openai

    provider = ask_openai if model == "GPT-4o-mini" else ask_claude

    # Sunucunun oturuma özel dizininde PDF yalnızca istek bitene kadar kalır.
    file_id = None
    try:
        if upload is not None:
            file_id = save_pdf(upload, connection.upload_dir, validation_lock)
        if not os.environ.get(MODELS[model]):
            raise KeyError(MODELS[model])
        result = await provider(connection, question, file_id=file_id)
    finally:
        if file_id is not None:
            (connection.upload_dir / f"{file_id}.pdf").unlink(missing_ok=True)

    if not result["answer"] or not result["answer"].strip():
        raise RuntimeError("Empty answer")
    filename = upload.name if upload is not None else None
    return result["answer"], technical_details(result, model, filename)


def error_message(error, model, using_pdf):
    # MCP oturumu kapanırken asıl hata bir ExceptionGroup içinde gelebilir.
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    if isinstance(error, UploadError):
        return str(error)
    status = getattr(error, "status_code", None)
    kind = type(error).__name__
    if status in (401, 403) or kind in ("AuthenticationError", "OpenAIError", "AnthropicError"):
        return f"Check the API configuration and access permissions for {model}."
    if isinstance(error, KeyError) and error.args == (MODELS[model],):
        return f"Set {MODELS[model]} in the server environment before using {model}."
    if status == 429:
        return "The provider's rate or usage limit was reached. Check your quota or try again later."
    if status == 404:
        return f"The configured model is unavailable. Check the {model} deployment."
    if status in (400, 413, 422):
        if using_pdf:
            return "The provider rejected the request. Try a shorter PDF or question."
        return "The provider rejected the request. Check the model settings or shorten the question."
    if status or kind in ("APIConnectionError", "APITimeoutError") or isinstance(error, TimeoutError):
        return "The model service is unavailable. Check the connection and try again."
    if using_pdf:
        return "Could not process the PDF. Check the file and the MCP service, then try again."
    return "Could not retrieve an answer. Check the MCP service and lecture notes index, then retry."


def page_ranges(pages):
    ranges = []
    for page in sorted(pages):
        if ranges and page == ranges[-1][1] + 1:
            ranges[-1][1] = page
        else:
            ranges.append([page, page])
    return ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in ranges)


def show_details(details, timings=()):
    with st.expander("Technical details"), st.container(gap="small"):
        topic = details["topic"] or "Not classified"
        lines = [f"Topic         {topic}"]
        if details["confidence"] is not None:
            lines.append(f"Confidence    {details['confidence']:.2%}")
        lines.extend([
            f"LLM           {details['model']}",
            f"MCP calls     {details['calls']}",
            f"Tools         {' → '.join(details['tools']) or 'None'}",
        ])
        st.code("\n".join(lines), language=None, wrap_lines=True)
        st.markdown("**PDF sources · retrieved pages**")
        if not details["pages"]:
            st.caption("No PDF pages were returned.")
        for filename, pages in details["pages"].items():
            label = "p." if len(pages) == 1 else "pp."
            reference = f"{label} {page_ranges(pages)}" if pages else "Pages unavailable"
            st.text(f"{filename}   ·   {reference}")
        if timings:
            st.markdown("**Performance timings**")
            st.code(format_timings(timings), language=None, wrap_lines=True)
            st.caption("Nested timings overlap. MCP startup includes server bootstrap and classifier loading. MCP tool durations include their internal operations.")


def format_math(text):
    # Kod blokları ve zaten dolar işaretleriyle yazılmış formüller korunur.
    parts = re.split(
        r"(```.*?```|~~~.*?~~~|`+[^`\n]+`+|\$\$.*?\$\$|(?<!\\)\$[^$\n]+?(?<!\\)\$)",
        text,
        flags=re.DOTALL,
    )

    def fix_math_link(match):
        label, target = match.groups()
        math = r"\\[a-zA-Z]+|[_^][{\w]|[=∑∫∂∇√≤≥]"
        # Gerçek bağlantıların hedeflerini ve dosya referanslarını koruyoruz.
        is_link = re.match(r"(?:[a-zA-Z][a-zA-Z0-9+.-]*:|[#/]|\.{1,2}/|www\.)", target.strip())
        is_file = re.search(r"\.[a-zA-Z]{2,5}(?:[?#]|$)", target)
        is_math = re.search(math, label + target)
        math_target = re.search(math, target) or re.fullmatch(r"[a-zA-Zα-ωΑ-Ω]", target.strip())
        if is_math and math_target and not is_link and not is_file:
            return f"${match.group()}$"
        return match.group()

    for i in range(0, len(parts), 2):
        # Önce bozuk [formül](ifade) biçimleri, sonra LaTeX ayraçları.
        parts[i] = re.sub(
            r"(?<!\\)\[([^\[\]\n]+)\]\(((?:[^()\n]|\([^()\n]*\))+)\)",
            fix_math_link,
            parts[i],
        )
        parts[i] = re.sub(r"\\\[(.*?)\\\]", r"\n\n$$\n\1\n$$\n\n", parts[i], flags=re.DOTALL)
        parts[i] = re.sub(r"\\\((.*?)\\\)", r"$\1$", parts[i], flags=re.DOTALL)
    return "".join(parts)


def show_turn(turn, index):
    with st.container(border=True, gap="small", key=f"turn_{index}"):
        st.caption("QUESTION")
        st.text(turn["question"])
        st.divider()
        st.html(f'<div class="answer-label">{turn["model"]} · {escape(turn["source"])}</div>')
        if "error" in turn:
            st.error(turn["error"])
            if turn.get("timings"):
                with st.expander("Performance timings"):
                    st.code(format_timings(turn["timings"]), language=None, wrap_lines=True)
        else:
            st.markdown(format_math(turn["answer"]))
            show_details(turn["details"], turn.get("timings", ()))


def fill_question(example):
    st.session_state.question = example


def clear_chat():
    st.session_state.history = []
    st.session_state.question = ""


def main():
    st.set_page_config(page_title="StudyRoute", layout="wide")
    st.html(BASE_DIR / "workspace.css")
    if "history" not in st.session_state:
        st.session_state.history = []

    with st.sidebar:
        st.title("StudyRoute", anchor=False)
        st.divider()
        model = st.selectbox("Model", list(MODELS))
        source = st.radio("Source", ["Lecture Notes", "Uploaded PDF"])
        upload = None
        if source == "Uploaded PDF":
            upload = st.file_uploader("Upload a PDF", type=["pdf"])
        st.divider()
        st.button("Clear chat", on_click=clear_chat, width="stretch", disabled=not st.session_state.history)

    needs_file = source == "Uploaded PDF" and upload is None
    with st.bottom:
        question = st.chat_input(
            "Upload a PDF to ask a question" if needs_file else "Ask a question…",
            key="question",
            disabled=needs_file,
            submit_mode="disable",
        )
        st.caption("Each question is answered independently. Include any context you need.")

    st.title("Study workspace", anchor=False)
    for index, past_turn in enumerate(st.session_state.history):
        show_turn(past_turn, index)

    if question and question.strip() and not needs_file:
        turn = {
            "question": question.strip(),
            "model": model,
            "source": upload.name if upload is not None else source,
        }
        st.text(turn["question"])
        # Yalnızca yeni soruyu gönderiyoruz. Geçmiş, oturumda görüntüleme amaçlı.
        with st.spinner("Preparing answer…", show_time=True):
            turn["timings"] = []
            try:
                connection = mcp_connection()
                validation_lock = pdf_lock() if upload is not None else None
                turn["answer"], turn["details"] = connection.run(
                    lambda session: ask(turn["question"], model, upload, session, validation_lock),
                    turn["timings"],
                )
            except Exception as exc:
                turn["error"] = error_message(exc, model, upload is not None)
        st.session_state.history.append(turn)
        st.rerun()

    if st.session_state.history:
        return

    if source == "Lecture Notes":
        st.markdown("Select an example to edit, or enter your own question below.")
        with st.container(key="examples", gap=None):
            st.html('<div class="table-head"><span>Topic</span><span>Example question</span></div>')
            for topic, example in EXAMPLES.items():
                st.button(
                    f"**{topic}** {example}",
                    on_click=fill_question,
                    args=(example,),
                    icon=":material/south_east:",
                    icon_position="right",
                    width="stretch",
                )
    elif needs_file:
        st.markdown("Choose a PDF with selectable text in the sidebar to start.")
    else:
        st.markdown("Ask a question about the uploaded document.")
        st.text(upload.name)


if __name__ == "__main__":
    main()
