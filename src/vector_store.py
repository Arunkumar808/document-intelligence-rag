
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
from src.text_splitter import split_documents
from src.document_loader import load_pdf
from src.qdrant_db import client


# Configuration
COLLECTION_NAME = "python"
VECTOR_SIZE = 768
BATCH_SIZE = 50


def create_collection(recreate: bool = False):
    """
    Create Qdrant collection if it does not exist.
    Existing collections are preserved by default.
    """

    if client.collection_exists(COLLECTION_NAME):

        if not recreate:
            print(f"Collection '{COLLECTION_NAME}' already exists.")
            return

        print("Recreating collection...")
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE
        )
    )

    print("Collection created successfully!")


def generate_point_id(chunk):
    """
    Generate a deterministic ID for each chunk.
    """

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
    """
    Generate embeddings and store document chunks in Qdrant.
    Uses batch insertion.
    """

    if not chunks:
        raise ValueError("No chunks provided for storage.")

    create_collection()

    points = []
    total_stored = 0

    for index, chunk in enumerate(chunks):

        print(f"Embedding {index + 1}/{len(chunks)}")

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

            point_id = generate_point_id(chunk)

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
                    id=point_id,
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

    print("\nAll documents stored successfully!")
    print("Vectors processed:", total_stored)

    return total_stored


def get_stored_documents():
    """
    Retrieve unique document sources and their chunk counts.
    """

    if not client.collection_exists(COLLECTION_NAME):
        return []

    documents = {}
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

            source = payload.get("source", "unknown")

            if source not in documents:

                documents[source] = {
                    "source": source,
                    "chunks": 0
                }

            documents[source]["chunks"] += 1

        if next_offset is None:
            break

        offset = next_offset

    return list(documents.values())


def delete_document(source: str):
    """
    Delete all vectors belonging to a particular PDF filename.
    """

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
    """
    Return basic information about the Qdrant collection.
    """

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
        "vectors_count": info.points_count,
        "status": str(info.status)
    }


def close_vector_store():
    """
    Close local Qdrant connection.
    """

    client.close()


# Independent testing
if __name__ == "__main__":

    try:

        pdf_path = "data/sample_pdf.pdf"

        # 1. Load PDF
        documents = load_pdf(pdf_path)

        print("Total pages:", len(documents))

        # 2. Split documents
        chunks = split_documents(documents)

        print("Total chunks:", len(chunks))

        # 3. Store chunks
        store_documents(chunks)

        # 4. Display collection information
        print("\nCollection Information:")
        print(get_collection_info())

        # 5. Display stored documents
        print("\nStored Documents:")
        print(get_stored_documents())

    except Exception as e:

        print("\nVector Store Error:", e)

    finally:

        close_vector_store()
