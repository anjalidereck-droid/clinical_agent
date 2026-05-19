# Clinical Trial Protocol RAG Pipeline

This repository hosts a Retrieval-Augmented Generation (RAG) pipeline designed for analyzing clinical trial protocols. This framework facilitates efficient extraction, semantic search, and structured question-answering over complex clinical research documents, such as `Protocol.pdf`.

## Project Overview

Modern clinical trial protocols are extensive (typically 50-150 pages), making it challenging to extract specific information quickly. This RAG pipeline addresses this by converting unstructured PDF content into a searchable knowledge base. It allows researchers to pose natural language queries and receive precise, page-referenced answers, bridging the gap between intricate medical documents and rapid information retrieval.

## Key Components

The RAG pipeline is built upon several essential Python libraries:

1.  **PyMuPDF (`fitz`):** For high-performance PDF text extraction. It preserves layout and structural metadata, ensuring that elements like headings, tables, and section numbering common in regulatory documents are maintained.
2.  **ChromaDB (`chromadb`):** An efficient vector database for storing, indexing, and performing similarity searches on high-dimensional text embeddings. This enables sub-second retrieval of semantically relevant passages.
3.  **Sentence Transformers (`SentenceTransformer`):** Utilizes models like `all-MiniLM-L6-v2` to convert variable-length text chunks into fixed-size 384-dimensional dense vectors. These embeddings capture semantic meaning, allowing the system to understand queries even when exact keywords are not used (e.g., matching "eligibility criteria" to "inclusion requirements").
4.  **Pathlib (`Path`):** Python's standard library for cross-platform file path manipulation and validation, used to ensure the input PDF file exists before processing.

## Pipeline Architecture

The RAG pipeline operates through the following steps:

1.  **PDF Ingestion:** PyMuPDF extracts raw text and page-level metadata from `Protocol.pdf` into structured `(page_number, text)` tuples.
2.  **Text Chunking:** The extracted text is segmented into fixed-size (e.g., 800 characters) overlapping chunks with preserved page metadata. This ensures context sufficiency for embeddings while minimizing loss at chunk boundaries.
3.  **Semantic Embedding:** A Sentence Transformer model converts these text chunks into dense 384-dimensional vectors that capture their semantic meaning.
4.  **Vector Indexing:** ChromaDB stores and indexes these embeddings, creating a searchable knowledge base.
5.  **Query Execution:** When a user poses a query, it is also converted into an embedding. ChromaDB then performs an approximate nearest neighbor search to retrieve the most semantically relevant text chunks from the indexed protocol.
6.  **Answer Formatting:** The retrieved chunks are formatted into a human-readable summary, often as a table, including page numbers for traceability and automatically extracting key clinical intelligence like drug doses.

## Features

*   **Accurate Text Extraction:** Handles complex PDF layouts common in clinical protocols.
*   **Semantic Search:** Retrieves relevant information based on meaning, not just keywords, bridging vocabulary gaps.
*   **Chunking with Overlap:** Optimizes text segmentation for embedding models while preserving context.
*   **Page-Level Traceability:** All retrieved information includes original page numbers for verification and citation.
*   **Structured Output:** Presents answers in clear, decision-ready formats (e.g., tables for dosing schedules).
*   **Fallback Search:** Includes a simple keyword-based search for robustness when semantic search might be unavailable or less effective.
*   **Evaluated Performance:** The system includes an evaluation framework to measure precision and recall against a gold-standard dataset of queries and expected pages.

## Getting Started

### Prerequisites

*   Python 3.8+
*   `pip` package manager

### Installation

1.  **Clone the repository:**
    ```bash
    git clone [github.com](https://github.com/anjalidereck-droid/clinical_agent.git)
    cd clinical_agent
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    (Ensure `requirements.txt` contains `fitz`, `chromadb`, and `sentence-transformers`).

3.  **Authentication (Hugging Face Hub):**
    For faster downloads and higher rate limits for the Sentence Transformer models, set your Hugging Face token:
    ```python
    import os
    os.environ["HF_TOKEN"] = "hf_YOUR_TOKEN_HERE"
    ```
    Replace `"hf_YOUR_TOKEN_HERE"` with your actual Hugging Face token.

### Usage

1.  **Prepare your PDF:** Place your clinical trial protocol PDF file (e.g., `Protocol.pdf`) in the project directory.

2.  **Run the Clinical Agent:**
    You can use the `ClinicalAgent` class for a streamlined experience.

    ```python
    from clinical_agent import ClinicalAgent

    # Initialize the agent with your PDF file
    agent = ClinicalAgent("Protocol.pdf")

    # To process the PDF, build the index, and then query:
    # (These steps are automatically handled by the `answer` method if not done explicitly)
    # agent.extract_text()
    # agent.chunk_pages()
    # agent.load_model()
    # agent.build_index()

    # Query the agent
    query = "What is the bisoprolol dosing schedule?"
    response = agent.answer(query)
    print(response)

    # Example of a different query
    query_adverse = "what is an adverse reaction"
    response_adverse = agent.answer(query_adverse)
    print(response_adverse)
    ```

    The `answer` method automatically tries semantic search and falls back to keyword search if necessary, providing a robust retrieval mechanism.

## Evaluation

The repository includes an evaluation function (`evaluate_agent`) to assess the RAG pipeline's performance using precision and recall metrics against a predefined `gold_standard` set of queries and expected page numbers.

```python
# Example of running the evaluation (assuming `agent` is initialized and indexed)
# from clinical_agent import evaluate_agent, gold_standard # Assuming these are part of clinical_agent module or imported
# evaluation_results = agent.evaluate_agent()
# print(evaluation_results)
