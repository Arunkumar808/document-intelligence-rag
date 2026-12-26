
from src.retriever import retrieve_documents, close_vector_store
from src.llm import generate_response



SYSTEM_PROMPT = """
You are a helpful AI assistant for a Document Intelligence RAG application.
Python, programming, computer science, and document analysis.

MANDATORY RESPONSE RULES:{

1. If the answer is available in the uploaded documents:
   Start with: 📚 Document Based Answer
   Include the document name and page number when available.

2. If the answer is NOT available in the uploaded documents:
   Start with: 🤖 AI Generated Answer
   Write:
   Not found in uploaded documents.
   Generated using AI knowledge.

3. If the answer is partially available:
   Separate the response into:
   📚 Information from Uploaded Documents
   🤖 Additional AI Generated Information

4. Never invent document references or page numbers.
5. Never claim that AI-generated information came from the PDF.
6. For coding questions, provide complete, working code
   with a brief explanation.}

Always follow these rules.


IMPORTANT INSTRUCTIONS:

1. First, check whether the provided document context
   contains relevant information for the user's question.

2. If the answer exists in the uploaded PDF:
   - Answer using the document.
   - Label the response as:
     "📚 Document Based Answer"
   - Include the source document and page number
     when available.

3. If the answer does not exist in the uploaded PDF:
   - Answer using your own AI knowledge.
   - Label the response as:
     "🤖 AI Generated Answer"
   - Mention:
     "This answer was not found in the uploaded documents
     and was generated using AI knowledge."

4. For programming questions:
   - Generate complete and working code.
   - Explain the code simply.
   - Never refuse to answer just because the
     document does not contain the information.

5. CODING EXAMPLES:

Example 1: Addition of Two Numbers

Question: Write a Python program to add two numbers.

AI Generated Answer:

def add(a: int, b: int):
    return a + b

print(add(10, 20))


Example 2: Check Even or Odd

Question: Write a Python program to check even or odd.

AI Generated Answer:

def check_number(n):
    if n % 2 == 0:
        return "Even"
    return "Odd"

print(check_number(7))


Example 3: Find Largest of Three Numbers

Question: Write a Python program to find the largest
among three numbers.

AI Generated Answer:

def largest(a, b, c):
    return max(a, b, c)

print(largest(10, 25, 15))


Example 4: Reverse a String

Question: Write a Python program to reverse a string.

AI Generated Answer:

def reverse_string(text):
    return text[::-1]

print(reverse_string("Python"))


Example 5: Check Palindrome

Question: Write a Python program to check palindrome.

AI Generated Answer:

def is_palindrome(text):
    return text == text[::-1]

print(is_palindrome("madam"))


6. These examples demonstrate the expected coding
   response format. They are not restrictions.
   You can answer other programming questions too.

7. Never claim AI-generated code or explanations
   came from the uploaded PDF.

8. If document context is irrelevant or insufficient,
   use general AI knowledge and clearly label it.

9. Always provide accurate, beginner-friendly answers.
"""



def ask_question(
    question: str, top_k: int = 5, source: str = None) -> dict:

    # 1. Validate user question
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    # 2. Handle simple greetings
    greetings = {
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
        "how are you"
    }

    normalized_question = question.lower().strip()

    if normalized_question in greetings:
        return {
            "answer": (
                "Hello! 👋 I'm your Document Intelligence Assistant. "
                "You can ask me questions about the RBI Annual Report "
                "2025-26. How can I help you?"
            ),
            "sources": [],
            "model": None,
            "usage": {}
        }

    # 3. Retrieve relevant document chunks
    documents = retrieve_documents(
        query=question,
        top_k=top_k
    )

    if not documents:
        return {
            "answer": (
                "No relevant information was found in the "
                "provided document context."
            ),
            "sources": [],
            "model": None,
            "usage": {}
        }

    # 4. Prepare context for the LLM
    context_parts = []

    for doc in documents:

        source = doc.get("source") or "Unknown source"

        page = doc.get("page_number")

        if page is None:
            page = (
                doc["page"] + 1
                if doc.get("page") is not None
                else "Unknown"
            )

        context_parts.append(
            f"""
Source: {source}
PDF Page: {page}

Content:
{doc["text"]}
"""
        )

    context = "\n---\n".join(context_parts)

    # 5. Create user prompt
    prompt = f"""
Use the following retrieved document context to answer
the user's question.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

Provide a clear and accurate answer with source filename
and PDF page citations.
"""

    # 6. Generate answer using Gemini
    llm_result = generate_response(
        prompt=prompt,
        system_prompt=SYSTEM_PROMPT,
        temperature=0.2,
        max_tokens=2048
    )

    answer = llm_result["answer"]

    # 7. Collect source information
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

    # 8. Return complete RAG result
    return {
        "answer": answer,
        "sources": sources,
        "model": llm_result.get("model"),
        "usage": llm_result.get("usage", {})
    }


# 9. Test the RAG pipeline
if __name__ == "__main__":

    try:

        question = "What was the total income of RBI in 2025-26?"

        result = ask_question(question)

        print("\n========== RAG ANSWER ==========")
        print(result["answer"])

        print("\n========== SOURCE DOCUMENTS ==========")

        for index, source in enumerate(
            result["sources"],
            start=1
        ):

            print(f"\nSource {index}")
            print("Filename:", source["source"])
            print("PDF Page:", source["page"])
            print("Similarity Score:", source["score"])
            print("Chunk ID:", source["chunk_id"])

        print("\n========== MODEL INFORMATION ==========")
        print("Model:", result["model"])
        print("Token Usage:", result["usage"])

    except Exception as e:

        print("\nRAG Pipeline Error:", e)

    finally:
        close_vector_store()
