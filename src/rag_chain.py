
from src.retriever import retrieve_documents, close_vector_store
from src.llm import generate_response


SYSTEM_PROMPT = """
You are a helpful AI assistant for a Document Intelligence RAG application.

You can answer questions about Python, programming, computer science,
general knowledge, and uploaded documents.

Follow these rules:

1. If the answer is available in uploaded documents:
   Start with: 📚 Document Based Answer
   Include source filename and page number when available.

2. If the answer is not available in uploaded documents:
   Start with: 🤖 AI Generated Answer
   Mention:
   "This answer was not found in the uploaded documents
   and was generated using AI knowledge."

3. If the answer is partially available:
   Separate the answer into:
   📚 Information from Uploaded Documents
   🤖 Additional AI Generated Information

4. Never invent document references or page numbers.
5. Never claim AI-generated information came from a PDF.
6. For programming questions, provide complete working code
   with a simple explanation.
7. Always provide accurate, beginner-friendly answers.
"""


def ask_question(
    question: str,
    top_k: int = 5,
    source: str = None
) -> dict:

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    greetings = {
        "hi", "hello", "hey",
        "good morning", "good afternoon",
        "good evening", "how are you"
    }

    normalized_question = question.lower()

    # 1. Handle greetings without querying Qdrant
    if normalized_question in greetings:
        return {
            "answer": (
                "Hello! 👋 I'm your Document Intelligence Assistant. "
                "You can chat with me normally or upload a PDF "
                "to ask questions about your documents."
            ),
            "sources": [],
            "model": None,
            "usage": {}
        }

    # 2. Try retrieving documents
    documents = []

    try:
        documents = retrieve_documents(
            query=question,
            top_k=top_k
        ) or []

    except Exception as e:
        print(f"Document retrieval warning: {e}")

    # 3. No documents found: use Gemini general chat
    if not documents:

        prompt = f"""
The user has asked a question.

No relevant uploaded document context is available.

Answer using your general AI knowledge.
Do not claim that your answer came from an uploaded PDF.

USER QUESTION:
{question}
"""

        llm_result = generate_response(
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            temperature=0.2,
            max_tokens=2048
        )

        return {
            "answer": (
                "🤖 AI Generated Answer\n\n"
                "This answer was not found in the uploaded documents "
                "and was generated using AI knowledge.\n\n"
                + llm_result["answer"]
            ),
            "sources": [],
            "model": llm_result.get("model"),
            "usage": llm_result.get("usage", {})
        }

    # 4. Prepare retrieved document context
    context_parts = []

    for doc in documents:

        doc_source = doc.get("source") or "Unknown source"

        page = doc.get("page_number")

        if page is None:
            page = (
                doc["page"] + 1
                if doc.get("page") is not None
                else "Unknown"
            )

        context_parts.append(
            f"""
Source: {doc_source}
PDF Page: {page}

Content:
{doc.get("text", "")}
"""
        )

    context = "\n---\n".join(context_parts)

    # 5. Create RAG prompt
    prompt = f"""
Answer the user's question using the retrieved document context.

If the answer is not available in the context, use your general
AI knowledge and clearly label that part as AI-generated.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

Include source filename and PDF page citations when available.
Never invent citations.
"""

    # 6. Generate response
    llm_result = generate_response(
        prompt=prompt,
        system_prompt=SYSTEM_PROMPT,
        temperature=0.2,
        max_tokens=2048
    )

    # 7. Collect sources
    sources = []

    for doc in documents:

        page = doc.get("page_number")

        if page is None:
            page = (
                doc["page"] + 1
                if doc.get("page") is not None
                else "Unknown"
            )

        sources.append({
            "source": doc.get("source"),
            "page": page,
            "content": doc.get("text", ""),
            "score": doc.get("score"),
            "chunk_id": doc.get("chunk_id"),
            "chunk_index": doc.get("chunk_index")
        })

    # 8. Return result
    return {
        "answer": llm_result["answer"],
        "sources": sources,
        "model": llm_result.get("model"),
        "usage": llm_result.get("usage", {})
    }


if __name__ == "__main__":

    try:
        question = "What is Python?"

        result = ask_question(question)

        print("\n========== ANSWER ==========")
        print(result["answer"])

        print("\n========== SOURCES ==========")
        for source in result["sources"]:
            print(source)

        print("\nModel:", result["model"])
        print("Usage:", result["usage"])

    except Exception as e:
        print("Pipeline Error:", e)

    finally:
        close_vector_store()
