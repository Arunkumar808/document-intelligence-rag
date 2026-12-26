
from langchain_text_splitters import RecursiveCharacterTextSplitter
import uuid


DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


def split_documents(
    documents: list,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
) -> list:
    """Split documents into chunks while preserving metadata."""

    if not documents:
        raise ValueError("No documents provided for splitting.")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be non-negative "
            "and smaller than chunk size."
        )

    valid_documents = [
        doc for doc in documents
        if doc.page_content and doc.page_content.strip()
    ]

    if not valid_documents:
        raise ValueError("All provided documents are empty.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
        add_start_index=True
    )

    chunks = splitter.split_documents(valid_documents)

    if not chunks:
        raise ValueError("Text splitting produced no chunks.")

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = str(uuid.uuid4())
        chunk.metadata["chunk_index"] = index
        chunk.metadata["chunk_size"] = len(chunk.page_content)

    return chunks


def get_chunk_statistics(chunks: list) -> dict:
    """Calculate chunk statistics."""

    if not chunks:
        return {
            "total_chunks": 0,
            "average_chunk_size": 0,
            "min_chunk_size": 0,
            "max_chunk_size": 0
        }

    sizes = [len(chunk.page_content) for chunk in chunks]

    return {
        "total_chunks": len(chunks),
        "average_chunk_size": round(
            sum(sizes) / len(sizes), 2
        ),
        "min_chunk_size": min(sizes),
        "max_chunk_size": max(sizes)
    }


if __name__ == "__main__":

    from src.document_loader import load_pdf

    try:
        documents = load_pdf("data/sample_pdf.pdf")

        chunks = split_documents(documents)

        print("Total pages:", len(documents))
        print("Chunk statistics:", get_chunk_statistics(chunks))

        if chunks:
            print("\nFirst chunk:")
            print(chunks[0].page_content)
            print("\nMetadata:")
            print(chunks[0].metadata)

    except Exception as e:
        print("Error:", e)
