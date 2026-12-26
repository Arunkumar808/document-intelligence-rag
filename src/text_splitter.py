
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.document_loader import load_pdf
from typing import Optional
import uuid


# Default chunking configuration
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


def split_documents(
    documents: list,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
) -> list:

    """
    Split documents into smaller chunks.

    Preserves original metadata and adds a unique chunk ID.
    """

    # Validate input
    if not documents:
        raise ValueError("No documents provided for splitting.")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("Chunk overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be smaller than chunk size."
        )

    # Configure text splitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
        add_start_index=True
    )

    # Remove empty documents
    valid_documents = [
        doc for doc in documents
        if doc.page_content and doc.page_content.strip()
    ]

    if not valid_documents:
        raise ValueError("All provided documents are empty.")

    # Split documents
    chunks = splitter.split_documents(valid_documents)

    if not chunks:
        raise ValueError("Text splitting produced no chunks.")

    # Add chunk metadata
    for index, chunk in enumerate(chunks):

        chunk.metadata["chunk_id"] = str(uuid.uuid4())
        chunk.metadata["chunk_index"] = index
        chunk.metadata["chunk_size"] = len(chunk.page_content)

    return chunks


def get_chunk_statistics(chunks: list) -> dict:

    """
    Calculate basic statistics about generated chunks.
    """

    if not chunks:
        return {
            "total_chunks": 0,
            "average_chunk_size": 0,
            "min_chunk_size": 0,
            "max_chunk_size": 0
        }

    sizes = [
        len(chunk.page_content)
        for chunk in chunks
    ]

    return {
        "total_chunks": len(chunks),
        "average_chunk_size": round(sum(sizes) / len(sizes), 2),
        "min_chunk_size": min(sizes),
        "max_chunk_size": max(sizes)
    }


# Test text splitter
if __name__ == "__main__":

    try:

        pdf_path = "data/sample_pdf.pdf"

        documents = load_pdf(pdf_path)

        chunks = split_documents(
            documents,
            chunk_size=DEFAULT_CHUNK_SIZE,
            chunk_overlap=DEFAULT_CHUNK_OVERLAP
        )

        statistics = get_chunk_statistics(chunks)

        print("\n========== CHUNK STATISTICS ==========")

        print("Total pages:", len(documents))

        for key, value in statistics.items():
            print(f"{key}: {value}")

        print("\n========== FIRST CHUNK ==========")

        print(chunks[0].page_content)

        print("\n========== CHUNK METADATA ==========")

        print(chunks[0].metadata)

    except Exception as e:

        print("Error:", e)
