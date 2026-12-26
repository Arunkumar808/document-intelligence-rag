
import uuid

from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    FilterSelector
)

from src.embeddings import generate_embedding
from src.qdrant_db import client


COLLECTION_NAME = "python"
VECTOR_SIZE = 768
BATCH_SIZE = 50


def create_collection(recreate: bool = False):
    """Create the Qdrant collection if it does not exist."""

    if client.collection_exists(COLLECTION_NAME):

        if not recreate:
            return

        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE
        )
    )


def generate_point_id(chunk):
    """Generate a deterministic ID for a chunk."""

    source = chunk.metadata.get("source", "unknown")
    page = chunk.metadata.get("page", 0)
    start_index = chunk.metadata.get("start_index", 0)

    unique_text = (
        f"{source}|{page}|{start_index}|{chunk.page_content}"
    )

    return str(
        uuid.uuid5(uuid.NAMESPACE_URL, unique_text)
    )


def store_documents(chunks):
    """Generate embeddings and store chunks in Qdrant."""

    if not chunks:
        raise ValueError("No chunks provided for storage.")

    create_collection()

    points = []
    total_stored = 0

    for index, chunk in enumerate(chunks):

        try:
            vector = generate_embedding(
                chunk.page_content,
                task_type="RETRIEVAL_DOCUMENT"
            )

            if len(vector) != VECTOR_SIZE:
                raise ValueError(
                    f"Expected {VECTOR_SIZE} dimensions, "
                    f"received {len(vector)}."
                )

            payload = {
                "text": chunk.page_content,
                "page": chunk.metadata.get("page"),
                "page_number": chunk.metadata.get("page_number"),
                "source": chunk.metadata.get("source", "unknown"),
                "file_path": chunk.metadata.get("file_path"),
                "chunk_id": chunk.metadata.get("chunk_id"),
                "chunk_index": chunk.metadata.get("chunk_index"),
                "start_index": chunk.metadata.get("start_index"),
                "chunk_size": len(chunk.page_content)
            }

            points.append(
                PointStruct(
                    id=generate_point_id(chunk),
                    vector=vector,
                    payload=payload
                )
            )

            if len(points) >= BATCH_SIZE:
                client.upsert(
                    collection_name=COLLECTION_NAME,
                    points=points,
                    wait=True
                )

                total_stored += len(points)
                print(f"Stored {total_stored} vectors.")

                points = []

        except Exception as e:
            raise RuntimeError(
                f"Failed to process chunk {index + 1}: {e}"
            ) from e

    if points:
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        total_stored += len(points)

    print("All documents stored successfully.")
    print("Total vectors:", total_stored)

    return total_stored


def get_stored_documents():
    """Return unique stored PDF filenames."""

    if not client.collection_exists(COLLECTION_NAME):
        return []

    documents = set()
    offset = None

    while True:
        results, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=1000,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )

        for point in results:
            payload = point.payload or {}
            source = payload.get("source")

            if source:
                documents.add(source)

        if next_offset is None:
            break

        offset = next_offset

    return sorted(documents)


def delete_document(source: str):
    """Delete all vectors belonging to a PDF filename."""

    if not source or not source.strip():
        raise ValueError("Source filename cannot be empty.")

    if not client.collection_exists(COLLECTION_NAME):
        raise ValueError("Qdrant collection does not exist.")

    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=FilterSelector(
            filter=Filter(
                must=[
                    FieldCondition(
                        key="source",
                        match=MatchValue(value=source)
                    )
                ]
            )
        ),
        wait=True
    )

    print(f"Deleted vectors for: {source}")


def get_collection_info():
    """Return Qdrant collection information."""

    if not client.collection_exists(COLLECTION_NAME):
        return {
            "collection": COLLECTION_NAME,
            "exists": False,
            "vectors_count": 0
        }

    info = client.get_collection(COLLECTION_NAME)

    return {
        "collection": COLLECTION_NAME,
        "exists": True,
        "vectors_count": info.points_count or 0,
        "status": str(info.status)
    }


def close_vector_store():
    """Close the Qdrant connection."""
    client.close()
