
import time

from src.qdrant_db import client, close_qdrant
from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchValue
)

from src.embeddings import generate_embedding


# Configuration
COLLECTION_NAME = "python"
VECTOR_SIZE = 768
DEFAULT_TOP_K = 5




def retrieve_documents(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    source: str = None,
    page: int = None,
    score_threshold: float = None
) -> list[dict]:

    """
    Retrieve relevant document chunks from Qdrant.

    Args:
        query: User question.
        top_k: Maximum number of results.
        source: Optional PDF filename filter.
        page: Optional zero-based PDF page filter.
        score_threshold: Optional minimum similarity score.

    Returns:
        List of retrieved document dictionaries.
    """

    # Validate query
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if score_threshold is not None:
        if not 0 <= score_threshold <= 1:
            raise ValueError(
                "score_threshold must be between 0 and 1."
            )

    if page is not None and page < 0:
        raise ValueError("Page number cannot be negative.")

    # Check collection
    if not client.collection_exists(COLLECTION_NAME):
        raise RuntimeError(
            f"Qdrant collection '{COLLECTION_NAME}' does not exist."
        )

    start_time = time.perf_counter()

    try:

        # 1. Generate query embedding
        query_vector = generate_embedding(
            query,
            task_type="RETRIEVAL_QUERY"
        )

        if len(query_vector) != VECTOR_SIZE:
            raise ValueError(
                f"Expected {VECTOR_SIZE} dimensions, "
                f"received {len(query_vector)}."
            )

        # 2. Prepare metadata filters
        conditions = []

        if source:
            conditions.append(
                FieldCondition(
                    key="source",
                    match=MatchValue(value=source)
                )
            )

        if page is not None:
            conditions.append(
                FieldCondition(
                    key="page",
                    match=MatchValue(value=page)
                )
            )

        query_filter = (
            Filter(must=conditions)
            if conditions else None
        )

        # 3. Search Qdrant
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True
        ).points

        # 4. Format retrieved documents
        retrieved_documents = []

        for result in results:

            payload = result.payload or {}

            retrieved_documents.append({
                "text": payload.get("text", ""),
                "source": payload.get("source"),
                "page": payload.get("page"),
                "page_number": payload.get(
                    "page_number",
                    (
                        payload.get("page") + 1
                        if payload.get("page") is not None
                        else None
                    )
                ),
                "chunk_id": payload.get("chunk_id"),
                "chunk_index": payload.get("chunk_index"),
                "start_index": payload.get("start_index"),
                "score": round(float(result.score), 4)
            })

        elapsed_time = time.perf_counter() - start_time

        print(
            f"Retrieved {len(retrieved_documents)} chunks "
            f"in {elapsed_time:.2f} seconds."
        )

        return retrieved_documents

    except Exception as e:

        raise RuntimeError(
            f"Document retrieval failed: {e}"
        ) from e

def close_vector_store():
    close_qdrant()


# Independent testing
if __name__ == "__main__":

    try:

        question = (
            "What was the total income of RBI in 2025-26?"
        )

        documents = retrieve_documents(
            query=question,
            top_k=5
        )

        print("\nUser Question:", question)

        print("\nRetrieved Documents:")

        if not documents:
            print("No relevant documents found.")

        for index, doc in enumerate(documents, start=1):

            print(f"\n========== RESULT {index} ==========")

            print("Source:", doc["source"])

            print("PDF Page:", doc["page_number"])

            print("Similarity Score:", doc["score"])

            print("Chunk ID:", doc["chunk_id"])

            print("Content:")
            print(doc["text"][:500])

    except Exception as e:

        print("\nError:", e)

    finally:

        close_vector_store()
