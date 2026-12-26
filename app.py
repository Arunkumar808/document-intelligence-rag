
import streamlit as st
from pathlib import Path
import uuid
import re

from dotenv import load_dotenv

# Load environment variables before importing project modules.
load_dotenv()

from src.rag_chain import ask_question
from src.document_loader import load_pdf
from src.text_splitter import split_documents
from src.vector_store import (
    store_documents,
    delete_document,
    get_stored_documents,
    get_collection_info
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Document Intelligence RAG",
    page_icon="📄",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "selected_document" not in st.session_state:
    st.session_state.selected_document = "All documents"


# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def display_sources(sources):

    with st.expander("📚 View Source Documents"):

        if not sources:
            st.info("No source documents found.")
            return

        for index, source in enumerate(sources, start=1):

            st.markdown(f"### Source {index}")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.write("📄 Document:", source.get("source", "Unknown"))

            with col2:
                st.write("📃 PDF Page:", source.get("page", "Unknown"))

            with col3:
                st.write("🎯 Similarity:", source.get("score", "Unknown"))

            st.write(source.get("content", ""))
            st.divider()


def display_debug(sources, question_id):

    with st.expander("🔍 Debug: Retrieved Chunks"):

        if not sources:
            st.warning("No chunks retrieved.")
            return

        for index, source in enumerate(sources, start=1):

            st.markdown(f"### Chunk {index}")

            st.write("Document:", source.get("source"))
            st.write("Page:", source.get("page"))
            st.write("Similarity Score:", source.get("score"))
            st.write("Chunk ID:", source.get("chunk_id"))
            st.write("Chunk Index:", source.get("chunk_index"))

            st.text_area(
                f"Retrieved Content {index}",
                value=source.get("content", ""),
                height=200,
                key=f"debug_{question_id}_{index}"
            )

            st.divider()


def index_uploaded_pdf(uploaded_file):

    """Save, extract, split, and index one uploaded PDF."""

    original_name = Path(uploaded_file.name).name

    # Sanitize filename and give each upload a unique name.
    safe_name = re.sub(
        r"[^A-Za-z0-9._-]",
        "_",
        original_name
    )

    unique_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"

    file_path = UPLOAD_DIR / unique_name

    try:
        # Save uploaded PDF.
        with open(file_path, "wb") as file:
            file.write(uploaded_file.getbuffer())

        # Extract PDF text.
        documents = load_pdf(str(file_path))

        # Split into chunks.
        chunks = split_documents(documents)

        if not chunks:
            raise ValueError("No text chunks were generated.")

        # Store chunks and embeddings in Qdrant.
        total_chunks = store_documents(chunks)

        return {
            "filename": file_path.name,
            "pages": len(documents),
            "chunks": total_chunks
        }

    except Exception:
        if file_path.exists():
            file_path.unlink()
        raise


def refresh_documents():

    try:
        return get_stored_documents()

    except Exception as e:
        st.error(f"Unable to load documents: {e}")
        return []


# ==========================================
# 4. APPLICATION HEADER
# ==========================================

st.title("📄 Document Intelligence Assistant")

st.write(
    "Upload PDF documents and ask questions "
    "using an AI-powered RAG assistant."
)


# ==========================================
# 5. SIDEBAR
# ==========================================

st.sidebar.title("⚙️ Controls")

debug_mode = st.sidebar.checkbox(
    "Enable Debug Mode",
    value=False
)

st.sidebar.divider()


# ==========================================
# 6. MULTI-PDF UPLOAD
# ==========================================

st.sidebar.subheader("📤 Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Choose PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if st.sidebar.button(
    "Upload and Process",
    disabled=not uploaded_files,
    use_container_width=True
):

    successful_uploads = 0

    progress = st.sidebar.progress(0)

    for index, uploaded_file in enumerate(uploaded_files):

        try:
            st.sidebar.write(
                f"Processing: {uploaded_file.name}"
            )

            result = index_uploaded_pdf(uploaded_file)

            st.sidebar.success(
                f"{result['filename']}: "
                f"{result['pages']} pages, "
                f"{result['chunks']} chunks"
            )

            successful_uploads += 1

        except Exception as e:

            st.sidebar.error(
                f"Failed: {uploaded_file.name}"
            )

            with st.sidebar.expander("Error details"):
                st.exception(e)

        progress.progress(
            (index + 1) / len(uploaded_files)
        )

    if successful_uploads:
        st.sidebar.success(
            f"Successfully processed {successful_uploads} PDF(s)."
        )

    st.rerun()


# ==========================================
# 7. DOCUMENT MANAGEMENT
# ==========================================

st.sidebar.divider()
st.sidebar.subheader("📚 Manage Documents")

stored_documents = refresh_documents()

if stored_documents:

    selected_to_delete = st.sidebar.selectbox(
        "Select document to delete",
        options=stored_documents,
        key="delete_document_selection"
    )

    if st.sidebar.button(
        "🗑️ Delete Selected Document",
        use_container_width=True
    ):

        try:
            delete_document(selected_to_delete)

            file_path = UPLOAD_DIR / selected_to_delete

            if file_path.exists():
                file_path.unlink()

            st.sidebar.success(
                f"Deleted {selected_to_delete}"
            )

            if st.session_state.selected_document == selected_to_delete:
                st.session_state.selected_document = "All documents"

            st.rerun()

        except Exception as e:
            st.sidebar.error(
                f"Unable to delete document: {e}"
            )

    with st.sidebar.expander("View Uploaded Documents"):
        for document in stored_documents:
            st.write(f"📄 {document}")

else:
    st.sidebar.info("No indexed documents available.")


# ==========================================
# 8. DOCUMENT SELECTION
# ==========================================

st.sidebar.divider()
st.sidebar.subheader("🔎 Search Settings")

document_options = ["All documents"] + stored_documents

if st.session_state.selected_document not in document_options:
    st.session_state.selected_document = "All documents"

selected_document = st.sidebar.selectbox(
    "Search in",
    options=document_options,
    key="selected_document"
)


# ==========================================
# 9. COLLECTION INFORMATION
# ==========================================

try:
    collection_info = get_collection_info()

    st.sidebar.caption(
        f"Qdrant collection: {collection_info['collection']}"
    )

    st.sidebar.caption(
        f"Stored vectors: {collection_info['vectors_count']}"
    )

except Exception as e:
    st.sidebar.warning(
        f"Database information unavailable: {e}"
    )


# ==========================================
# 10. CHAT HISTORY
# ==========================================

st.sidebar.divider()
st.sidebar.subheader("💬 Chat History")

if st.sidebar.button(
    "🧹 Clear Chat History",
    use_container_width=True
):

    st.session_state.messages = []
    st.rerun()


# ==========================================
# 11. MAIN CHAT INTERFACE
# ==========================================

st.info(
    f"Currently searching: {selected_document}"
)

for message_index, message in enumerate(
    st.session_state.messages
):

    with st.chat_message(message["role"]):

        if message["role"] == "user":
            st.write(message["content"])

        else:
            st.write(message["answer"])

            display_sources(message.get("sources", []))

            if debug_mode:
                display_debug(
                    message.get("sources", []),
                    str(message_index)
                )

            if message.get("usage"):
                st.caption(
                    f"Model: {message.get('model', 'Unknown')} | "
                    f"Token usage: "
                    f"{message['usage'].get('total_tokens', 'Unknown')}"
                )


# ==========================================
# 12. USER QUESTION
# ==========================================

question = st.chat_input(
    "Ask a question about your uploaded documents...",
    disabled=not stored_documents
)

if question:

    with st.chat_message("user"):
        st.write(question)

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    source_filter = (
        None
        if selected_document == "All documents"
        else selected_document
    )

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching documents and generating answer..."
        ):

            try:
                result = ask_question(
                    question=question,
                    top_k=5,
                    source=source_filter
                )

                answer = result["answer"]
                sources = result.get("sources", [])
                usage = result.get("usage", {})
                model = result.get("model")

                st.write(answer)

                display_sources(sources)

                if debug_mode:
                    display_debug(
                        sources,
                        str(uuid.uuid4())
                    )

                if model:
                    st.caption(f"Model: {model}")

                if usage:
                    st.caption(
                        f"Token usage: "
                        f"{usage.get('total_tokens', 'Unknown')}"
                    )

                st.session_state.messages.append({
                    "role": "assistant",
                    "answer": answer,
                    "sources": sources,
                    "model": model,
                    "usage": usage
                })

            except Exception as e:

                st.error(
                    "Unable to generate an answer. "
                    "Please check your API connection and database."
                )

                with st.expander("Technical error details"):
                    st.exception(e)
