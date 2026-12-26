
from pathlib import Path
import pymupdf

from langchain_core.documents import Document

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_PAGES = 100


def load_pdf(file_path: str) -> list[Document]:
    """Extract text from a PDF. Each page becomes a Document."""

    pdf_path = Path(file_path)

    if not pdf_path.exists() or not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    if pdf_path.stat().st_size == 0:
        raise ValueError("PDF file is empty.")

    if pdf_path.stat().st_size > MAX_FILE_SIZE:
        raise ValueError("PDF must be smaller than 10 MB.")

    documents = []

    try:
        with pymupdf.open(pdf_path) as pdf:

            if pdf.is_encrypted:
                raise ValueError(
                    "Password-protected PDFs are not supported."
                )

            if len(pdf) == 0:
                raise ValueError("PDF contains no pages.")

            if len(pdf) > MAX_PAGES:
                raise ValueError(
                    f"PDF cannot contain more than {MAX_PAGES} pages."
                )

            for page_number, page in enumerate(pdf):

                text = page.get_text("text").strip()

                if not text:
                    continue

                documents.append(
                    Document(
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
                )

    except (FileNotFoundError, ValueError):
        raise

    except Exception as e:
        raise RuntimeError(
            f"Failed to process PDF '{pdf_path.name}': {e}"
        ) from e

    if not documents:
        raise ValueError(
            "No extractable text found. "
            "This may be a scanned PDF requiring OCR."
        )

    return documents


def load_multiple_pdfs(folder_path: str) -> list[Document]:
    """Load all PDFs from a folder."""

    folder = Path(folder_path)

    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(
            f"Folder not found: {folder_path}"
        )

    pdf_files = sorted(folder.glob("*.pdf"))

    if not pdf_files:
        raise ValueError("No PDF files found.")

    all_documents = []

    for pdf_file in pdf_files:
        try:
            documents = load_pdf(str(pdf_file))
            all_documents.extend(documents)

            print(
                f"Processed {pdf_file.name}: "
                f"{len(documents)} text pages."
            )

        except Exception as e:
            print(f"Failed: {pdf_file.name} - {e}")

    if not all_documents:
        raise ValueError(
            "No documents could be extracted from the folder."
        )

    return all_documents


if __name__ == "__main__":

    try:
        docs = load_pdf("data/sample_pdf.pdf")

        print("Total extracted pages:", len(docs))

        if docs:
            print("\nFirst page:\n")
            print(docs[0].page_content[:2000])
            print("\nMetadata:")
            print(docs[0].metadata)

    except Exception as e:
        print("Error:", e)
