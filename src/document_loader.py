
import pymupdf
from pathlib import Path
from langchain_core.documents import Document


def load_pdf(file_path: str) -> list[Document]:
    """
    Extract text from a PDF and return LangChain documents.

    Each PDF page becomes one Document with metadata.
    """

    pdf_path = Path(file_path)

    # Validate file
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    if not pdf_path.is_file():
        raise ValueError("The provided path is not a file.")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    if pdf_path.stat().st_size == 0:
        raise ValueError("PDF file is empty.")

    documents = []

    try:
        with pymupdf.open(pdf_path) as pdf:

            if pdf.is_encrypted:
                raise ValueError(
                    "Password-protected PDFs are not supported."
                )

            if len(pdf) == 0:
                raise ValueError("PDF contains no pages.")

            for page_number, page in enumerate(pdf):

                text = page.get_text("text").strip()

                # Skip empty pages
                if not text:
                    continue

                document = Document(
                    page_content=text,
                    metadata={
                        "page": page_number,
                        "page_number": page_number + 1,
                        "source": pdf_path.name,
                        "file_path": str(pdf_path),
                        "total_pages": len(pdf),
                        "file_type": "pdf"
                    }
                )

                documents.append(document)

    except (FileNotFoundError, ValueError):
        raise

    except Exception as e:
        raise RuntimeError(
            f"Failed to process PDF '{pdf_path.name}': {e}"
        ) from e

    if not documents:
        raise ValueError(
            "No extractable text found in the PDF. "
            "It may be a scanned document requiring OCR."
        )

    return documents


def load_multiple_pdfs(folder_path: str) -> list[Document]:
    """
    Load all PDFs from a folder.
    """

    folder = Path(folder_path)

    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(
            f"Folder not found: {folder_path}"
        )

    pdf_files = sorted(folder.glob("*.pdf"))

    if not pdf_files:
        raise ValueError("No PDF files found in the folder.")

    all_documents = []

    for pdf_file in pdf_files:

        print(f"Processing: {pdf_file.name}")

        try:
            documents = load_pdf(str(pdf_file))
            all_documents.extend(documents)

            print(
                f"Extracted {len(documents)} text pages."
            )

        except Exception as e:
            print(f"Failed: {pdf_file.name} - {e}")

    if not all_documents:
        raise ValueError(
            "No documents could be extracted from the folder."
        )

    return all_documents


# Test document loader
if __name__ == "__main__":

    try:

        docs = load_pdf("data/sample_pdf.pdf")

        print("\nTotal extracted pages:", len(docs))

        if docs:
            print("\nFirst page content:\n")
            print(docs[0].page_content[:2000])

            print("\nMetadata:")
            print(docs[0].metadata)

    except Exception as e:
        print("Error:", e)
