import hashlib
import io
import os
import re
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# -----------------------------
# App configuration
# -----------------------------
st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📄",
    layout="wide",
)

MODEL_NAME = "llama-3.3-70b-versatile"
EMBEDDING_MODEL_NAME = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
MAX_FILE_SIZE_MB = 25
CHUNK_SIZE_WORDS = 220
CHUNK_OVERLAP_WORDS = 45
DEFAULT_TOP_K = 5
DEFAULT_RELEVANCE_THRESHOLD = 0.25
NOT_FOUND_MESSAGE = "The answer is not available in the uploaded document."


@dataclass
class DocumentChunk:
    text: str
    page_number: int
    chunk_number: int


# -----------------------------
# Session state
# -----------------------------
def initialize_session_state() -> None:
    defaults = {
        "document_hash": None,
        "document_name": None,
        "document_pages": 0,
        "chunks": [],
        "embeddings": None,
        "messages": [],
        "document_ready": False,
        "processing_error": None,
        "manual_api_key": "",
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_session_state()


# -----------------------------
# Cached resources
# -----------------------------
@st.cache_resource(show_spinner="Loading the document search model...")
def load_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


# -----------------------------
# API key handling
# -----------------------------
def get_groq_api_key() -> str:
    """Read the key from Streamlit secrets, environment, or the sidebar input."""
    secret_key = ""

    try:
        secret_key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except Exception:
        # A local secrets.toml file is optional.
        secret_key = ""

    return (
        secret_key
        or os.getenv("GROQ_API_KEY", "").strip()
        or st.session_state.manual_api_key.strip()
    )


# -----------------------------
# PDF processing
# -----------------------------
def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_pages(pdf_bytes: bytes) -> List[Tuple[int, str]]:
    """Extract text while preserving page numbers."""
    reader = PdfReader(io.BytesIO(pdf_bytes), strict=False)

    if reader.is_encrypted:
        try:
            decrypt_result = reader.decrypt("")
        except Exception as exc:
            raise ValueError(
                "This PDF is password-protected. Upload an unlocked PDF."
            ) from exc

        if decrypt_result == 0:
            raise ValueError(
                "This PDF is password-protected. Upload an unlocked PDF."
            )

    extracted_pages: List[Tuple[int, str]] = []

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception:
            raw_text = ""

        page_text = clean_text(raw_text)

        if page_text:
            extracted_pages.append((page_number, page_text))

    return extracted_pages


def split_page_into_chunks(
    page_text: str,
    page_number: int,
    chunk_size: int = CHUNK_SIZE_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> List[DocumentChunk]:
    words = page_text.split()

    if not words:
        return []

    if overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")

    chunks: List[DocumentChunk] = []
    start = 0
    chunk_number = 1

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_text = " ".join(words[start:end]).strip()

        if chunk_text:
            chunks.append(
                DocumentChunk(
                    text=chunk_text,
                    page_number=page_number,
                    chunk_number=chunk_number,
                )
            )

        if end >= len(words):
            break

        start = end - overlap
        chunk_number += 1

    return chunks


def build_document_chunks(
    extracted_pages: List[Tuple[int, str]]
) -> List[DocumentChunk]:
    all_chunks: List[DocumentChunk] = []

    for page_number, page_text in extracted_pages:
        all_chunks.extend(
            split_page_into_chunks(
                page_text=page_text,
                page_number=page_number,
            )
        )

    return all_chunks


def create_embeddings(chunks: List[DocumentChunk]) -> np.ndarray:
    model = load_embedding_model()
    texts = [chunk.text for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    return np.asarray(embeddings, dtype=np.float32)


def process_uploaded_pdf(uploaded_file) -> None:
    pdf_bytes = uploaded_file.getvalue()

    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    file_size_mb = len(pdf_bytes) / (1024 * 1024)

    if file_size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(
            f"The PDF is {file_size_mb:.1f} MB. "
            f"Please upload a file smaller than {MAX_FILE_SIZE_MB} MB."
        )

    extracted_pages = extract_pdf_pages(pdf_bytes)

    if not extracted_pages:
        raise ValueError(
            "No readable text was found. The PDF may be scanned or image-based. "
            "Run OCR on it first, then upload the searchable PDF."
        )

    total_words = sum(len(text.split()) for _, text in extracted_pages)

    if total_words < 20:
        raise ValueError(
            "Very little readable text was extracted. "
            "The PDF may require OCR."
        )

    chunks = build_document_chunks(extracted_pages)

    if not chunks:
        raise ValueError("The document text could not be divided into searchable sections.")

    embeddings = create_embeddings(chunks)

    st.session_state.document_hash = hashlib.sha256(pdf_bytes).hexdigest()
    st.session_state.document_name = uploaded_file.name
    st.session_state.document_pages = len(extracted_pages)
    st.session_state.chunks = chunks
    st.session_state.embeddings = embeddings
    st.session_state.messages = []
    st.session_state.document_ready = True
    st.session_state.processing_error = None


def reset_document() -> None:
    st.session_state.document_hash = None
    st.session_state.document_name = None
    st.session_state.document_pages = 0
    st.session_state.chunks = []
    st.session_state.embeddings = None
    st.session_state.messages = []
    st.session_state.document_ready = False
    st.session_state.processing_error = None


# -----------------------------
# Retrieval
# -----------------------------
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "i", "in", "is", "it", "of", "on", "or", "that", "the",
    "this", "to", "was", "what", "when", "where", "which", "who",
    "why", "with", "you", "your",
}


def important_terms(text: str) -> set:
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return {
        word
        for word in words
        if len(word) > 2 and word not in STOP_WORDS
    }


def keyword_overlap_score(question: str, chunk_text: str) -> float:
    query_terms = important_terms(question)

    if not query_terms:
        return 0.0

    chunk_terms = important_terms(chunk_text)
    matched_terms = query_terms.intersection(chunk_terms)
    return len(matched_terms) / len(query_terms)


def create_retrieval_query(question: str) -> str:
    """
    Add the latest user question for better handling of follow-up questions
    such as 'What happened after that?'.
    """
    previous_user_questions = [
        message["content"]
        for message in st.session_state.messages
        if message["role"] == "user"
    ][-2:]

    if not previous_user_questions:
        return question

    return "Previous topic: " + " | ".join(previous_user_questions) + \
        "\nCurrent question: " + question


def retrieve_relevant_chunks(
    question: str,
    top_k: int,
) -> Tuple[List[Tuple[DocumentChunk, float]], float, float]:
    chunks: List[DocumentChunk] = st.session_state.chunks
    embeddings: np.ndarray = st.session_state.embeddings

    model = load_embedding_model()
    retrieval_query = create_retrieval_query(question)

    query_embedding = model.encode(
        [retrieval_query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0].astype(np.float32)

    # Because all vectors are normalized, dot product equals cosine similarity.
    semantic_scores = embeddings @ query_embedding

    combined_scores = []
    keyword_scores = []

    for index, chunk in enumerate(chunks):
        keyword_score = keyword_overlap_score(question, chunk.text)
        semantic_score = float(semantic_scores[index])

        # Semantic meaning is primary; keyword overlap is a small supporting signal.
        combined_score = (0.88 * semantic_score) + (0.12 * keyword_score)

        combined_scores.append(combined_score)
        keyword_scores.append(keyword_score)

    top_k = min(top_k, len(chunks))
    best_indices = np.argsort(np.asarray(combined_scores))[-top_k:][::-1]

    results = [
        (chunks[index], float(combined_scores[index]))
        for index in best_indices
    ]

    best_semantic_score = float(np.max(semantic_scores))
    best_keyword_score = float(np.max(keyword_scores)) if keyword_scores else 0.0

    return results, best_semantic_score, best_keyword_score


# -----------------------------
# LLM answer generation
# -----------------------------
def recent_conversation_text(max_messages: int = 6) -> str:
    recent_messages = st.session_state.messages[-max_messages:]

    if not recent_messages:
        return "No previous conversation."

    lines = []

    for message in recent_messages:
        role = "User" if message["role"] == "user" else "Assistant"
        lines.append(f"{role}: {message['content']}")

    return "\n".join(lines)


def format_context(results: List[Tuple[DocumentChunk, float]]) -> str:
    sections = []

    for chunk, score in results:
        sections.append(
            f"[Page {chunk.page_number} | relevance {score:.3f}]\n"
            f"{chunk.text}"
        )

    return "\n\n---\n\n".join(sections)


def generate_grounded_answer(
    question: str,
    results: List[Tuple[DocumentChunk, float]],
    api_key: str,
) -> str:
    context = format_context(results)
    conversation = recent_conversation_text()

    system_prompt = f"""
You are a careful document question-answering assistant.

Rules:
1. Answer only from DOCUMENT CONTEXT.
2. Conversation history may be used only to understand references in the
   current question. It is not evidence.
3. Every factual claim must be supported by DOCUMENT CONTEXT.
4. Do not use outside knowledge, assumptions, or invented details.
5. If DOCUMENT CONTEXT does not contain enough evidence, reply with exactly:
   NOT_FOUND
6. If the answer exists, begin with:
   FOUND:
7. Give a direct, clear answer.
8. When useful, mention supporting page numbers in the form "(Page 3)".
9. Do not mention relevance scores.
""".strip()

    user_prompt = f"""
CONVERSATION HISTORY:
{conversation}

DOCUMENT CONTEXT:
{context}

CURRENT QUESTION:
{question}
""".strip()

    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        max_tokens=700,
    )

    answer = (response.choices[0].message.content or "").strip()

    if not answer:
        return NOT_FOUND_MESSAGE

    normalized = answer.upper().lstrip()

    if normalized.startswith("NOT_FOUND"):
        return NOT_FOUND_MESSAGE

    if normalized.startswith("FOUND:"):
        return answer.split(":", 1)[1].strip()

    # Safe fallback: an unexpected response format is not shown as a
    # potentially ungrounded answer.
    return NOT_FOUND_MESSAGE


def answer_question(
    question: str,
    api_key: str,
    top_k: int,
    relevance_threshold: float,
) -> Tuple[str, List[int], dict]:
    results, best_semantic_score, best_keyword_score = retrieve_relevant_chunks(
        question=question,
        top_k=top_k,
    )

    diagnostics = {
        "semantic_score": best_semantic_score,
        "keyword_score": best_keyword_score,
    }

    # Fast rejection for questions that are clearly unrelated to the PDF.
    # A meaningful exact keyword match can rescue a lower semantic score.
    clearly_unrelated = (
        best_semantic_score < relevance_threshold
        and best_keyword_score < 0.20
    )

    if clearly_unrelated:
        return NOT_FOUND_MESSAGE, [], diagnostics

    answer = generate_grounded_answer(
        question=question,
        results=results,
        api_key=api_key,
    )

    if answer == NOT_FOUND_MESSAGE:
        return answer, [], diagnostics

    source_pages = sorted(
        {chunk.page_number for chunk, _ in results}
    )

    return answer, source_pages, diagnostics


# -----------------------------
# User interface
# -----------------------------
st.title("📄 AI-Powered Document Assistant")
st.caption(
    "Upload a searchable PDF and ask questions. "
    "Answers are generated only from the uploaded document."
)

with st.sidebar:
    st.header("Settings")

    api_key_available = bool(get_groq_api_key())

    if not api_key_available:
        st.session_state.manual_api_key = st.text_input(
            "Groq API key",
            type="password",
            help=(
                "For deployment, save GROQ_API_KEY in Streamlit Secrets "
                "instead of entering it here."
            ),
        )

    top_k = st.slider(
        "Retrieved document sections",
        min_value=3,
        max_value=8,
        value=DEFAULT_TOP_K,
        help="More sections provide wider context but use more LLM input tokens.",
    )

    relevance_threshold = st.slider(
        "Not-found sensitivity",
        min_value=0.15,
        max_value=0.45,
        value=DEFAULT_RELEVANCE_THRESHOLD,
        step=0.01,
        help=(
            "Higher values reject unrelated questions more aggressively. "
            "The default is suitable for most documents."
        ),
    )

    st.divider()

    if st.button(
        "Clear document and chat",
        use_container_width=True,
        disabled=not st.session_state.document_ready,
    ):
        reset_document()
        st.rerun()

    st.caption(f"LLM: {MODEL_NAME}")
    st.caption(f"Embeddings: {EMBEDDING_MODEL_NAME.split('/')[-1]}")

uploaded_file = st.file_uploader(
    "Upload a PDF document",
    type=["pdf"],
    accept_multiple_files=False,
    help=f"Maximum recommended size: {MAX_FILE_SIZE_MB} MB.",
)

if uploaded_file is not None:
    uploaded_bytes = uploaded_file.getvalue()
    current_hash = hashlib.sha256(uploaded_bytes).hexdigest()

    if current_hash != st.session_state.document_hash:
        try:
            with st.spinner("Extracting text and creating the search index..."):
                process_uploaded_pdf(uploaded_file)
        except Exception as exc:
            reset_document()
            st.session_state.processing_error = str(exc)

if st.session_state.processing_error:
    st.error(st.session_state.processing_error)

if st.session_state.document_ready:
    col1, col2, col3 = st.columns(3)
    col1.metric("Document", st.session_state.document_name)
    col2.metric("Readable pages", st.session_state.document_pages)
    col3.metric("Searchable sections", len(st.session_state.chunks))

    st.success("Document processed successfully. You can now ask questions.")
else:
    st.info("Upload a searchable PDF to begin.")

# Display the session chat history.
for message_index, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("source_pages"):
            pages = ", ".join(str(page) for page in message["source_pages"])
            st.caption(f"Retrieved source pages: {pages}")

        if (
            message["role"] == "assistant"
            and message.get("diagnostics")
            and st.session_state.get("show_diagnostics", False)
        ):
            st.json(message["diagnostics"])

api_key = get_groq_api_key()
chat_disabled = not st.session_state.document_ready or not bool(api_key)

if not api_key and st.session_state.document_ready:
    st.warning(
        "Add your Groq API key in `.streamlit/secrets.toml`, "
        "the GROQ_API_KEY environment variable, or the sidebar."
    )

question = st.chat_input(
    "Ask a question about the uploaded PDF...",
    disabled=chat_disabled,
)

if question:
    clean_question = question.strip()

    if clean_question:
        st.session_state.messages.append(
            {
                "role": "user",
                "content": clean_question,
            }
        )

        with st.chat_message("user"):
            st.markdown(clean_question)

        with st.chat_message("assistant"):
            with st.spinner("Searching the document and generating an answer..."):
                try:
                    answer, source_pages, diagnostics = answer_question(
                        question=clean_question,
                        api_key=api_key,
                        top_k=top_k,
                        relevance_threshold=relevance_threshold,
                    )
                except Exception as exc:
                    answer = (
                        "I could not generate an answer because the LLM request "
                        f"failed: {exc}"
                    )
                    source_pages = []
                    diagnostics = {}

            st.markdown(answer)

            if source_pages:
                pages = ", ".join(str(page) for page in source_pages)
                st.caption(f"Retrieved source pages: {pages}")

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "source_pages": source_pages,
                "diagnostics": diagnostics,
            }
        )
