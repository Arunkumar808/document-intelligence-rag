# Document Intelligence RAG

An AI-powered Document Intelligence Assistant that allows users to upload PDF documents and ask questions using Retrieval-Augmented Generation (RAG).

## Features

- Upload PDF documents.
- Extract and split PDF text into chunks.
- Generate vector embeddings using Google Gemini.
- Store and retrieve embeddings using Qdrant.
- Ask questions about uploaded documents.
- Generate context-aware answers using Gemini.
- Display document-based and AI-generated answers separately.

## Tech Stack

- Python
- Streamlit
- Google Gemini API
- LangChain
- Qdrant Vector Database
- PyPDF

## How It Works

1. User uploads a PDF document.
2. The application extracts text from the PDF.
3. Text is divided into smaller chunks.
4. Gemini generates embeddings for each chunk.
5. Qdrant stores the embeddings.
6. Relevant chunks are retrieved when the user asks a question.
7. Gemini generates an answer using the retrieved context.

## Installation

Clone the repository:

```bash
git clone https://github.com/Arunkumar808/document-intelligence-rag.git
cd document-intelligence-rag
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure your API keys using environment variables.

## Run the Application

```bash
streamlit run app.py
```

## Project Status

Currently under development.