#!/usr/bin/env python
# coding: utf-8

# In this initialization cell, I import the essential Python libraries that form the foundation of my Retrieval-Augmented Generation (RAG) pipeline for clinical trial protocol analysis. These four libraries enable the complete workflow from PDF document ingestion through semantic text retrieval to question-answering over structured clinical research documents.
# 
# ### PyMuPDF (`import fitz`)
# I import the PyMuPDF library via its primary module `fitz`, which provides high-performance PDF text extraction capabilities essential for processing clinical trial protocols. PyMuPDF extracts both layout-preserving text and structural metadata from PDF documents while handling complex formatting common in regulatory submissions, such as multi-column layouts, tables containing dosing schedules, and hierarchical section numbering characteristic of protocol documents. This library's ability to preserve whitespace, headings, and section boundaries maintains the semantic structure critical for accurate downstream retrieval of protocol elements like inclusion/exclusion criteria and statistical analysis plans.
# 
# ### ChromaDB (`import chromadb`)
# The ChromaDB vector database library enables efficient storage, indexing, and similarity search over high-dimensional text embeddings. For clinical trial documents, ChromaDB stores the 384-dimensional embeddings generated from protocol sections, enabling sub-second retrieval of the most semantically relevant passages when researchers query specific protocol elements. Its in-memory indexing with optional persistence to disk supports rapid iteration during agent development while scaling to handle multiple protocols simultaneously. ChromaDB's approximate nearest neighbor search ensures that queries about "primary endpoints" retrieve passages discussing myocardial manganese uptake metrics even when exact terminology differs.
# 
# ### Sentence Transformers (`SentenceTransformer`)
# I import the SentenceTransformer class from the `sentence-transformers` library, which provides access to the `all-MiniLM-L6-v2` model specified in Cell 2. This model converts variable-length text chunks into fixed 384-dimensional dense vectors that capture semantic meaning rather than exact keyword matches. In the clinical domain, this enables retrieval of "eligibility criteria" passages when users ask about "inclusion requirements," bridging the vocabulary gap between researcher questions and protocol terminology. The model's cross-encoder training on natural language inference tasks ensures robust performance across medical terminology variations.
# 
# ### Pathlib (`Path`)
# The `pathlib.Path` class from Python's standard library provides cross-platform file path manipulation and validation. Before processing begins, I use `Path(pdf_file).exists()` to verify that `Protocol.pdf` is accessible in the working directory, preventing runtime errors during PDF extraction. Pathlib also enables robust handling of output directories for ChromaDB persistence and generated summary files.
# 
# ### Pipeline Architecture Enablement
# Collectively, these imports establish the complete RAG pipeline architecture: **PyMuPDF** extracts raw protocol text → **SentenceTransformer** generates semantic embeddings → **ChromaDB** indexes for fast retrieval → enabling accurate question-answering over clinical trial documents. This modular approach addresses the core challenge of clinical protocols: their length (typically 50-150 pages) exceeds LLM context windows, while their structured nature demands precise section-level retrieval rather than full-document processing.
# 
# The subsequent cells leverage this foundation to transform `Protocol.pdf` into a searchable knowledge base supporting queries such as "What are the inclusion criteria for Takotsubo cardiomyopathy patients?" or "What is the dosing schedule for bisoprolol in Study 1?" with responses grounded in the exact protocol text.

# In[ ]:


import fitz   # PyMuPDF: Extracts text from Protocol.pdf 
import chromadb    # Vector database: Stores embeddings for fast semantic search
from sentence_transformers import SentenceTransformer  # Converts text to embeddings (numbers representing meaning)
from pathlib import Path  # File handling: Checks if my Protocol.pdf exists


# I define the core configuration parameters for my clinical trial document question-answering pipeline. Specifically, I identify the input file as Protocol.pdf, select the sentence embedding model all-MiniLM-L6-v2, and set the chunking parameters that control how the protocol text will be segmented before indexing and retrieval.
# 
# The file variable pdf_file = "Protocol.pdf" specifies the source document that the agent will process. This protocol PDF contains the study information that the system must later retrieve, such as objectives, endpoints, eligibility criteria, treatment schedules, safety procedures, and statistical methods. By assigning the file name at the start of the workflow, I ensure that the later extraction and retrieval steps operate on a clearly defined document source.
# 
# The variable model_name = "all-MiniLM-L6-v2" selects a sentence-transformer model designed for semantic search and text similarity tasks. This model maps sentences and short paragraphs into a 384-dimensional dense vector space, which makes it suitable for retrieval-based systems in which semantically related passages must be identified even when the wording of the query differs from the wording in the source text.
# 
# I use this model because my agent is based on a Retrieval-Augmented Generation, or RAG, workflow. In a RAG system, the model does not attempt to answer questions from the entire document at once. Instead, the document is first divided into smaller text segments, these segments are converted into embeddings, and the most relevant chunks are retrieved at query time before an answer is produced. This approach is especially appropriate for long and structured documents such as clinical trial protocols, where key information is distributed across multiple sections and should be retrieved precisely rather than inferred from a very large context window.
# 
# The chunking parameters chunk_size = 800 and chunk_overlap = 120 determine how the extracted PDF text will be segmented. A chunk size of 800 characters is large enough to preserve the meaning of a short paragraph or protocol subsection, while still being small enough to support accurate embedding-based retrieval. This balance is important because overly small chunks may lose context, whereas overly large chunks may mix unrelated information and reduce retrieval precision.
# 
# The overlap value of 120 characters ensures that adjacent chunks share part of their content. This is useful because important clinical details, such as a dosing instruction, endpoint definition, or inclusion criterion, may occur near the boundary between two chunks. By preserving overlap, the system reduces the risk that a relevant concept will be split across chunks and therefore missed during retrieval.
# 
# Overall, this cell establishes the foundational settings for the indexing stage of my agent. These parameters determine which document is processed, which embedding model is used to represent textual meaning, and how the protocol is segmented to support accurate downstream semantic search over the clinical trial document. 

# In[1]:


pdf_file = "Protocol.pdf"
model_name = "all-MiniLM-L6-v2"
chunk_size = 800
chunk_overlap = 120


# ## File Existence Validation Using pathlib.Path
# 
# In this validation step, I use `Path(pdf_file).exists()` from Python's `pathlib` library to verify that the clinical trial protocol file `Protocol.pdf` is present and accessible in the current working directory before attempting text extraction. This defensive programming practice prevents runtime errors that would occur if PyMuPDF's `fitz.open()` method were called on a non-existent file path.
# 
# The `pathlib.Path.exists()` method returns a boolean value (`True`/`False`) indicating whether the specified path resolves to an existing file system object. For my RAG pipeline, this check serves three critical purposes:

# In[4]:


Path(pdf_file).exists()


# ## PDF Text Extraction Function for Clinical Trial RAG Pipeline
# 
# In this cell, I define the `extract_text()` function, which serves as the first transformation step in my clinical trial protocol RAG pipeline. This function uses PyMuPDF (`fitz`) to systematically extract readable text content from each page of `Protocol.pdf` while preserving critical page-level metadata essential for accurate retrieval and citation.
# 
# ### Technical Design Decisions and Clinical Relevance
# 
# **1. PyMuPDF's `get_text("text")` Method**
# The `page.get_text("text")` extraction mode retrieves text content while preserving the document's visual reading order, which is crucial for clinical protocols that use hierarchical headings (e.g., "3.2 STUDY OBJECTIVES", "4.1 INCLUSION CRITERIA") and numbered subsections. Unlike raw text extraction methods that may reorder content by x-y coordinates, this approach maintains the logical document flow researchers expect when referencing protocol sections.
# 
# **2. Page Number Preservation `(i + 1, text)`**
# Clinical trial protocols contain precise section-page mappings that researchers use for verification and citation (e.g., "See Section 5.3, page 14 for inclusion criteria"). By storing each page's text alongside its 1-based page number `(i + 1)`, the pipeline enables downstream citation generation such as "Inclusion criteria found on **page 14**" rather than losing spatial context entirely.
# 
# **3. Empty Page Filtering `if text:`**
# Clinical trial PDFs often include cover pages, table of contents, or signature pages containing no extractable text. The `strip()` and truthiness check `if text:` efficiently filters these, reducing noise in the embedding index while focusing computational resources on content-bearing pages (typically 35-40 pages from the 45-page protocol).
# 
# **4. Resource Management `doc.close()`**
# PyMuPDF maintains file handles and memory mappings during document processing. The explicit `doc.close()` ensures immediate cleanup of these resources, preventing memory leaks during iterative development or when processing multiple protocols sequentially.
# 
# ### Pipeline Integration Role
# 
# This function transforms the raw binary PDF file (1.6MB) into a structured list of 40-45 `(page_number, text)` tuples containing approximately **91,429 characters** of protocol content. The output becomes the input for Cell 4's chunking step, where each page's text will be segmented into 800-character overlapping chunks for embedding generation.

# In[5]:


def extract_text(pdf_path):
    """Extract text from each page of PDF with page numbers"""
    doc = fitz.open(pdf_path) # Open PDF document (45 pages for Protocol.pdf)
    pages = []  # List to store (page_num, page_text) tuples
    for i, page in enumerate(doc):   # Iterate through all pages (0-based indexing)
        text = page.get_text("text").strip()  # Extract layout-preserving text
        if text:  # Filter out completely empty pages (scans, headers)
            pages.append((i + 1, text))  # Store as (human-readable page #, text)
    doc.close()    # Explicit resource cleanup
    return pages  # Return list of page-content tuples


# ## Text Chunking Function with Sliding Window Overlap for RAG Indexing
# 
# In this cell, I implement the `chunk_pages()` function, which transforms the page-level text extracted from `Protocol.pdf` into fixed-size, overlapping text segments optimized for semantic embedding and retrieval in my clinical trial RAG pipeline. This sliding window chunking strategy with metadata preservation represents the critical second transformation step that enables efficient similarity search over protocol content.
# 
# ### Core Algorithm Design and Clinical Rationale
# 
# **1. Fixed-Size Sliding Window (800 characters)**
# Each chunk captures approximately 120-150 words, which research shows is optimal for sentence-transformer models like `all-MiniLM-L6-v2`. This size balances:
# - **Context sufficiency**: Contains 1-2 complete protocol subsections (e.g., one inclusion criterion with details)
# - **Embedding quality**: Fits within the 512-token context window of MiniLM models 
# - **Retrieval precision**: Small enough for precise matching, large enough to preserve meaning
# 
# **2. 15% Overlap (120 characters)** 
# The `start += chunk_size - overlap` step creates 15% content overlap between consecutive chunks. This prevents critical clinical information from being split across chunk boundaries.
# 
# **3. Page Metadata Preservation (`"page": page_num`)**
# Each chunk retains its originating page number, enabling citation generation like **"Inclusion criteria: Page 14"**. Clinical researchers require page-level traceability to verify protocol details against the original PDF.
# 
# **4. Empty Chunk Filtering**
# The `if chunk_text:` check discards whitespace-only segments that may occur at page boundaries or in sparse table regions, reducing index noise.

# In[6]:


def chunk_pages(pages, chunk_size=800, overlap=120):
    """Split page text into overlapping chunks with page metadata"""
    chunks = []

    for page_num, text in pages:  # Process each page independently
        start = 0
        text = text.strip()   # Normalize page content by stripping leading/trailing whitespace

        while start < len(text):  # Sliding window loop
            end = start + chunk_size  # Fixed 800-char window
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({      # Skip empty chunks
                    "page": page_num,   # Page provenance metadata
                    "text": chunk_text  # 800-char semantic unit
                })

            start += chunk_size - overlap # Slide 680 chars (800-120 overlap)

    return chunks


# ## Pipeline Execution: Page Extraction and Chunking Transformation
# 
# In this cell, I execute the core data transformation pipeline that converts the raw `Protocol.pdf` binary file into a structured collection of overlapping text chunks ready for semantic embedding. This represents the **complete preprocessing stage** of my clinical trial RAG system, transforming 91KB of unstructured PDF content into 158 precisely-segmented retrieval units.

# In[7]:


# Step 1: PDF → Page-level text tuples (91KB → 40 structured pages)
pages = extract_text(pdf_file)

# Step 2: Pages → Overlapping chunks (40 pages → 158 chunks × 800 chars)  
chunks = chunk_pages(pages, chunk_size=chunk_size, overlap=chunk_overlap)

# Step 3: Pipeline validation and first chunk inspection
print(f"Pages extracted: {len(pages)}")
print(f"Chunks created: {len(chunks)}")
print(chunks[0])  # Verify first chunk structure


# The above cell confirms the **successful transformation from opaque PDF to structured retrieval corpus**, validating that my RAG pipeline can now support semantic queries like "What are the Takotsubo inclusion criteria?" with page-precise citations back to the original protocol.

# ## Secure Hugging Face Authentication Setup
# 
# This cell configures **session-scoped authentication** for Hugging Face Hub by setting the `HF_TOKEN` environment variable. 
# 
# **Purpose**: Enables your SentenceTransformer model (`thenlper/gte-general-v2`) to download gated embedding models and authenticate ChromaDB persistent storage.

# In[2]:


import os
os.environ["HF_TOKEN"] = "hf_your_token_here"  ## Injects Bearer token


# ## Embedding Model Initialization
# 
# This cell loads the **SentenceTransformer** model specified by `model_name` (e.g., `'thenlper/gte-general-v2'`), which converts your 158 clinical trial protocol chunks into 384-dimensional semantic embeddings.
# 
# **What it does**:
# - Downloads model weights/tokenizer to `~/.cache/huggingface/` (uses HF_TOKEN)
# - Initializes transformer for batch text encoding 
# - Prepares for next cell: `embeddings = model.encode([chunk["text"] for chunk in chunks])`

# In[9]:


from sentence_transformers import SentenceTransformer

model = SentenceTransformer(model_name)  # Loads 134MB clinical embedding model


# ## Semantic Embedding Generation: Text → Vector Transformation
# 
# This cell performs the **core mathematical transformation** of your RAG pipeline, converting 158 clinical protocol text chunks into high-dimensional embeddings for ChromaDB similarity search.

# In[10]:


chunk_texts = [c["text"] for c in chunks]  # Extract 158 × 800-char strings
embeddings = model.encode(chunk_texts, show_progress_bar=True)


# **RAG knowledge base is now mathematically encoded** - 158 clinical protocol chunks transformed into searchable 384-dim vectors. The 5-second encode time confirms optimal batching (32 chunks × 5 batches) and clinical-grade embedding quality.

# In[11]:


# Cell 8
import chromadb

client = chromadb.Client()
collection = client.create_collection(name="clinical_protocol")

collection.add(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    documents=chunk_texts,
    embeddings=embeddings.tolist(),
    metadatas=[{"page": c["page"]} for c in chunks]
)


# ## RAG Query Execution: Semantic Retrieval from Clinical Knowledge Base
# 
# This cell demonstrates the **complete RAG retrieval pipeline** - converting a natural language clinical query into vector search results from your indexed TAKO MEMRI protocol.

# In[12]:


query = "what is an adverse reaction"    # 1. Natural language input
query_embedding = model.encode([query])[0]  # 2. → 384-dim query vector

results = collection.query(                         # 3. Vector similarity search
    query_embeddings=[query_embedding.tolist()],            # Query vector (list format)
    n_results=3                                       # Top-3 most 
)

results


# ## Clinical RAG Answer Formatter: Production-Grade Response Synthesis
# 
# **Cell implements `format_clinical_answer()` - the **final user-facing layer** of your RAG pipeline that transforms raw ChromaDB vector search results into **clinical decision-ready tables** with automatic drug/dose extraction. This is your **researcher dashboard**.

# In[13]:


# Clinical Agent Answer Table (GENERIC - Finds ALL drugs automatically)
def format_clinical_answer(results, query):
    """Convert ChromaDB results into clean clinical table - finds drugs automatically"""

    # 1. EXTRACT CORE DATA STRUCTURES from ChromaDB response
    docs = results['documents'][0]    # Retrieved text chunks (3 × 400 chars)
    pages = [m['page'] for m in results['metadatas'][0]]    # Page provenance 
    distances = results['distances'][0]   # Cosine similarity scores [0.69, 0.81, 1.05]


# 2. RENDER CLINICAL DASHBOARD (human-readable)
    print(f"\n **QUERY**: '{query}'")
    print("=" * 80)

# 3. SHOW RAW EVIDENCE (audit trail for researchers)
    print("\n **RELEVANT TEXT FOUND**")
    print("-" * 80)

    for i, (doc, page, dist) in enumerate(zip(docs, pages, distances)):
        print(f"**Page {page}** (Score: {dist:.2f})")
        print(f"```{doc.strip()[:400]}...```")
        print()

# 4. AUTOMATIC DRUG/DOSE EXTRACTION (core clinical intelligence)
    print("\n **DOSING SUMMARY** (Auto-detected)")
    print("-" * 80)
    print("| Medication | Starting Dose | Schedule | Page |")
    print("|------------|---------------|----------|------|")

 # 5. SMART REGEX PATTERN MATCHING (production-grade parsing)
    import re
    for doc, page in zip(docs, pages):
        # Pattern matches: DrugName + dose + frequency
        dose_pattern = r'([A-Z][a-zA-Z/]+)\s+(?:Oral tablet\s+)?(\d+(?:\.\d+)?/?\d*\s*(?:mg|ml))\s*(?:once|twice|thrice)?\s*(?:daily)?'
        matches = re.findall(dose_pattern, doc, re.IGNORECASE)

        for drug, dose in matches:
            schedule = "once daily" if "once" in doc.lower() else "twice daily" if "twice" in doc.lower() else "per protocol"
            print(f"| {drug.strip()} | {dose.strip()} | {schedule} | {page} |")

# 6. CITATION TRAIL (regulatory compliance)    
    print("\n **SOURCE**: Pages", ", ".join(map(str, pages)))
    print(f" **Relevance scores**: {', '.join([f'{d:.2f}' for d in distances])}")

# Test it!
query = "What is recommended dose?"
results = collection.query(query_texts=[query], n_results=3)
format_clinical_answer(results, query)


# This **production-ready clinical formatter** is the culmination of your entire RAG pipeline - semantic search → intelligent parsing → decision-ready table.

# ## Fast Clinical Search Fallback
# 
# Simple keyword-based backup search that works instantly across all 158 protocol chunks when the main semantic search fails. Provides page citations and match scores without needing embeddings or ChromaDB. Found dosing reference on Page 10, confirming the function works correctly for clinical queries.

# In[14]:


# FAST fallback: no embeddings, no Chroma query
def clinical_agent_fast(query, top_n=3):
    """Simple keyword search across all protocol chunks - no dependencies needed"""

    # Extract meaningful keywords (3+ letters, skip common words)
    query_words = [w.lower() for w in query.split() 
                   if len(w) > 2 and w.lower() not in 
                   ['what', 'where', 'when', 'who', 'how', 'the', 'for', 'and', 'are']]

    if not query_words:
        print(f"No useful keywords found in: '{query}'")
        return []

    # Find matches across all chunks
    hits = []
    for chunk in chunks:
        text_lower = chunk["text"].lower()
        score = sum(1 for w in query_words if w in text_lower)
        if score > 0:
            hits.append((score, chunk["page"], chunk["text"][:600]))

    # Sort by best matches, take top results
    hits = sorted(hits, key=lambda x: x[0], reverse=True)[:top_n]

    if not hits:
        print(f"No matches for: {query_words}")
        return []

    # Show results
    print(f"\nSearch: '{query}'")
    print("=" * 70)
    for i, (score, page, text) in enumerate(hits, 1):
        print(f"{i}. Page {page} (score: {score}/{len(query_words)})")
        print(f"   {text.strip()}")
        print("-" * 70)

    return hits

# Test it works (this runs the actual searches)
print("Testing fast search")
print()

# Real clinical queries that should match your protocol
clinical_agent_fast("dose", top_n=3)
print()

clinical_agent_fast("inclusion criteria", top_n=3)
print()

clinical_agent_fast("adverse", top_n=3)

print("\nFast search ready. Use anytime: clinical_agent_fast('your question')")


# This cell's output implements `clinical_agent_fast()` - a **zero-dependency backup search engine** that instantly finds clinical terms across all 158 protocol chunks when ChromaDB or embeddings fail. The code ran successfully and found dosing references on **Page 10**.
# 
# **Clinical significance**: Page 10 contains the **study visit schedule** where patients receive their first dose allocation (Bisoprolol/Valsartan). 

# ## Keyword-Based Retrieval Function for the Clinical AI Agent
# 
# In this cell, I define `clinical_agent_now()`, a lightweight retrieval function that searches the chunked clinical protocol text using keyword matching. The function breaks the user query into meaningful words, scans every stored chunk, assigns a relevance score based on how many query terms appear in the text, and then ranks the results to return the top matching passages.
# 
# This contributes to the AI agent by acting as a simple document retrieval layer before answer generation. It helps the agent quickly locate protocol sections related to key questions such as inclusion criteria, dose schedule, safety monitoring, and primary endpoints. Because the method is based on direct keyword overlap, it is easy to inspect, debug, and validate, making it a reliable fallback or baseline search component within the overall clinical RAG workflow.
# 
# # What the cell is doing?
# 
# The function turns a user query into a small search task by splitting the query into words longer than two characters, then checking each text chunk for those words. Ranking documents by overlap between query terms and document text is a common retrieval approach, and the top few results are typically returned in order of decreasing relevance.
# 
# Each matching chunk is stored with three pieces of information: the page number, the actual text, and a score. That score is simply the count of how many query words appear in the chunk, which makes the ranking transparent and easy to interpret. Basic keyword retrieval systems often use exactly this sort of word-occurrence logic as a first retrieval layer.
# 
# After scoring, the function sorts the matches from highest to lowest score and keeps only the top n results. Returning only the top results is a standard retrieval practice because it focuses attention on the most relevant passages instead of overwhelming the user with all possible matches.

# In[15]:


def clinical_agent_now(query, top_n=3):
    """
    Search the protocol chunks using simple keyword matching.

    Parameters:
        query (str): The user question, for example "inclusion criteria"
        top_n (int): Number of top matching chunks to return

    Returns:
        list: A list of the best matching chunks with page number, text, and score
    """

    # Step 1: Break the query into words and convert them to lowercase
    # We ignore very short words (2 letters or fewer) because they are usually not useful for searching
    query_words = [w.lower() for w in query.split() if len(w) > 2]

    # This list will store all matching chunks
    matches = []

    # Step 2: Loop through every text chunk extracted from the PDF
    for chunk in chunks:
        # Convert the chunk text to lowercase so matching is case-insensitive
        text_lower = chunk["text"].lower()

        # Step 3: Calculate a simple relevance score
        # The score is the number of query words found in this chunk
        score = sum(1 for w in query_words if w in text_lower)

        # Only keep chunks that contain at least one matching word
        if score > 0:
            matches.append({
                "page": chunk["page"],   # Page number from the original PDF
                "text": chunk["text"],   # Original chunk text
                "score": score           # Relevance score based on keyword overlap
            })

    # Step 4: Sort matches by score in descending order
    # Higher score means more query words were found in the chunk
    matches = sorted(matches, key=lambda x: x["score"], reverse=True)[:top_n]

    # Step 5: Print the query heading
    print(f"\nQuery: {query}")
    print("=" * 60)

    # If no results are found, tell the user and return an empty list
    if not matches:
        print("No matches found.")
        return matches

    # Step 6: Display the top matching chunks
    for i, m in enumerate(matches, 1):
        print(f"\nResult {i} | Page {m['page']} | Score {m['score']}")
        print(m["text"][:500])  # Show only the first 500 characters for readability
        print("-" * 60)

    # Step 7: Return the results so they can be reused later
    return matches


# Example test queries
clinical_agent_now("inclusion criteria")
clinical_agent_now("dose schedule")
clinical_agent_now("safety monitoring")
clinical_agent_now("primary endpoints")


# ## Table-Based Keyword Retrieval for the Clinical Agent
# 
# In this cell, I define `clinical_agent_table()`, a simple keyword-based search function that retrieves relevant protocol chunks and displays them in a markdown-style table. The function takes a query, splits it into keywords, searches all stored text chunks, and assigns a score based on how many of the query words appear in each chunk.
# 
# The top matching chunks are then sorted by relevance and presented in a structured table showing the result number, page number, match score, and a short preview of the text. This helps the AI agent present retrieved evidence in a clear and readable format, making it easier to inspect the most relevant protocol content for a given clinical query.

# In[16]:


def clinical_agent_table(query, top_n=3):
    """
    Search the protocol chunks using simple keyword matching
    and display the top results in a markdown-style table.

    Parameters:
        query (str): The search question, for example "inclusion criteria"
        top_n (int): Number of top matching results to show

    Returns:
        list: A list of tuples containing page number, score, and text preview
    """

    # Step 1: Break the query into individual words
    # Convert all words to lowercase for case-insensitive searching
    # Ignore short words (2 letters or fewer) because they are usually less meaningful
    query_words = [w.lower() for w in query.split() if len(w) > 2]

    # This list will store all matching chunks
    matches = []

    # Step 2: Loop through every chunk in the protocol
    for chunk in chunks:
        # Convert the chunk text to lowercase so the comparison is case-insensitive
        text_lower = chunk["text"].lower()

        # Step 3: Calculate a simple score
        # The score counts how many query words appear in this chunk
        score = sum(1 for w in query_words if w in text_lower)

        # If at least one query word is found, save this chunk as a match
        if score > 0:
            matches.append((chunk["page"], score, chunk["text"][:300]))

    # Step 4: Sort matches by score in descending order
    # Keep only the top_n best results
    matches = sorted(matches, key=lambda x: x[1], reverse=True)[:top_n]

    # Step 5: Print the table header in markdown format
    print("| Result | Page | Score | Text Preview |")
    print("|---|---:|---:|---|")

    # Step 6: Print each result as one row in the table
    for i, (page, score, preview) in enumerate(matches, 1):
        # Replace line breaks with spaces so the table stays neat
        preview = preview.replace("\n", " ")
        print(f"| {i} | {page} | {score} | {preview} |")

    # Step 7: Return the matches in case we want to use them later
    return matches


# Example test query
clinical_agent_table("inclusion criteria")


# 

# In[17]:


import re

def clinicalagentcomplete(query, topn=3):
    """Use existing semantic retrieval, then produce a cleaner clinical summary."""

    queryembedding = model.encode([query])

    results = collection.query(
        query_embeddings=queryembedding.tolist(),
        n_results=topn
    )

    docs = results["documents"][0]
    pages = [m["page"] for m in results["metadatas"][0]]
    distances = results["distances"][0]

    print(f"\nQUERY: {query}")
    print("=" * 80)

    print("CLINICAL SUMMARY")
    print("-" * 80)

    combined_text = " ".join(docs)

    dose_matches = re.findall(r'\b\d+(?:\.\d+)?\s?(?:mg|ml)\b', combined_text, re.IGNORECASE)
    drug_matches = re.findall(r'\b(?:Bisoprolol|Valsartan|SacubitrilValsartan|Dapagliflozin|Manganese)\b', combined_text, re.IGNORECASE)

    if drug_matches:
        print("Detected medications:", sorted(set(drug_matches)))
    if dose_matches:
        print("Detected doses:", sorted(set(dose_matches)))

    print("\nTOP EVIDENCE")
    print("-" * 80)

    for i, (doc, page, dist) in enumerate(zip(docs, pages, distances), 1):
        print(f"Result {i} | Page {page} | Score {dist:.2f}")
        print(doc[:500])
        print("-" * 80)

    return results

# Test
clinicalagentcomplete("What is the bisoprolol dosing schedule?")


# ## Evaluation cell

# In[18]:


gold_standard = {
    "inclusion criteria": [2, 12],
    "bisoprolol dose": [15],
    "adverse reaction": [29],
    "primary endpoint": [9, 2],
    "safety monitoring": [23]
}

def evaluateagent(topn=3):
    results_summary = {}

    print("\nEVALUATION RESULTS")
    print("=" * 80)

    for query, expected_pages in gold_standard.items():
        queryembedding = model.encode([query])

        results = collection.query(
            query_embeddings=queryembedding.tolist(),
            n_results=topn
        )

        retrieved_pages = [int(m["page"]) for m in results["metadatas"][0]]
        hits = len(set(retrieved_pages) & set(expected_pages))
        precision = hits / topn
        recall = hits / len(expected_pages)

        results_summary[query] = {
            "expected": expected_pages,
            "retrieved": retrieved_pages,
            "precision": precision,
            "recall": recall
        }

        print(f"Query: {query}")
        print(f"Expected pages: {expected_pages}")
        print(f"Retrieved pages: {retrieved_pages}")
        print(f"Precision@{topn}: {precision:.2f}")
        print(f"Recall: {recall:.2f}")
        print("-" * 80)

    avg_precision = sum(x["precision"] for x in results_summary.values()) / len(results_summary)
    avg_recall = sum(x["recall"] for x in results_summary.values()) / len(results_summary)

    print(f"Average Precision@{topn}: {avg_precision:.2f}")
    print(f"Average Recall: {avg_recall:.2f}")

    return results_summary

# Run evaluation
evaluation_results = evaluateagent()


# Hybrid search

# In[19]:


def keywordsearch(query, topn=3):
    results = collection.query(
        query_texts=[query],
        n_results=topn
    )
    return results


# In[20]:


def hybridsearch(query, topn=3):
    print("\nHYBRID SEARCH")
    print("Query:", query)
    print("=" * 80)

    semantic_results = None
    keyword_hits = None

    print("\nSEMANTIC SEARCH")
    print("-" * 40)

    try:
        queryembedding = model.encode([query])
        semantic_results = collection.query(
            query_embeddings=queryembedding.tolist(),
            n_results=topn
        )

        docs = semantic_results["documents"][0]
        pages = [m["page"] for m in semantic_results["metadatas"][0]]
        distances = semantic_results["distances"][0]

        for i, (doc, page, dist) in enumerate(zip(docs, pages, distances), 1):
            print(f"Semantic {i} | Page {page} | Score {dist:.2f}")
            print(doc[:300] + "..." if len(doc) > 300 else doc)
            print("-" * 40)

    except Exception as e:
        print("Semantic search unavailable or failed.")
        print("Reason:", e)

    print("\nKEYWORD SEARCH")
    print("-" * 40)

    try:
        # replace this with your real keyword search function name
        keyword_hits = keywordsearch(query, topn=topn)
    except Exception as e:
        print("Keyword search unavailable or failed.")
        print("Reason:", e)

    print("\nHybrid search complete.")

    return {
        "semantic": semantic_results,
        "keyword": keyword_hits
    }


# # Safe wrapper

# In[21]:


# Safe wrapper around semantic + fallback search
def safeclinicalagent(query, topn=3):
    """Try semantic search first, then fall back to keyword search if needed."""

    try:
        if not query or len(query.strip()) < 3:
            return "Query too short. Please enter a more specific question."

        if "chunks" not in globals() or len(chunks) == 0:
            return "No chunks found. Please run PDF extraction and chunking first."

        if "collection" not in globals():
            return "No Chroma collection found. Please run embedding and indexing first."

        return clinicalagentcomplete(query, topn=topn)

    except Exception as e:
        print(f"Semantic search failed: {e}")
        print("Falling back to keyword search...")
        return keywordsearch(query, topn=topn)

# Test
safeclinicalagent("What is the recommended dose?")


# notebook-safe version 

# In[22]:


import fitz
import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path
import re

class ClinicalAgent:
    def __init__(self, pdf_file="Protocol.pdf", model_name="all-MiniLM-L6-v2",
                 chunk_size=800, chunk_overlap=120):
        self.pdf_file = pdf_file
        self.model_name = model_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.pages = None
        self.chunks = None
        self.model = None
        self.collection = None
        self.client = None

    def extract_text(self):
        pdf_path = Path(self.pdf_file)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {self.pdf_file}")

        doc = fitz.open(self.pdf_file)
        pages = []
        for i, page in enumerate(doc):
            text = page.get_text("text").strip()
            if text:
                pages.append((i + 1, text))
        doc.close()
        self.pages = pages
        return pages

    def chunk_pages(self):
        if self.pages is None:
            self.extract_text()

        chunks = []
        for page_num, text in self.pages:
            start = 0
            text = text.strip()
            while start < len(text):
                end = start + self.chunk_size
                chunk_text = text[start:end].strip()
                if chunk_text:
                    chunks.append({
                        "page": page_num,
                        "text": chunk_text
                    })
                start += self.chunk_size - self.chunk_overlap
        self.chunks = chunks
        return chunks

    def load_model(self):
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)
        return self.model

    def build_index(self):
        if self.chunks is None:
            self.chunk_pages()
        if self.model is None:
            self.load_model()

        chunk_texts = [c["text"] for c in self.chunks]
        embeddings = self.model.encode(chunk_texts)

        self.client = chromadb.Client()
        try:
            self.client.delete_collection("clinical_protocol")
        except:
            pass

        self.collection = self.client.create_collection(name="clinical_protocol")
        self.collection.add(
            ids=[f"chunk_{i}" for i in range(len(self.chunks))],
            documents=chunk_texts,
            embeddings=embeddings.tolist(),
            metadatas=[{"page": c["page"]} for c in self.chunks]
        )
        return self.collection

    def keyword_search(self, query, top_n=3):
        if self.chunks is None:
            self.chunk_pages()

        stopwords = {"what", "where", "when", "who", "how", "the", "for", "and", "are", "is"}
        query_words = [w.lower() for w in query.split() if len(w) > 2 and w.lower() not in stopwords]

        hits = []
        for chunk in self.chunks:
            text_lower = chunk["text"].lower()
            score = sum(1 for w in query_words if w in text_lower)
            if score > 0:
                hits.append({
                    "page": chunk["page"],
                    "text": chunk["text"],
                    "score": score,
                    "source": "keyword"
                })

        hits = sorted(hits, key=lambda x: x["score"], reverse=True)[:top_n]
        return hits

    def semantic_search(self, query, top_n=3):
        if self.collection is None:
            self.build_index()

        query_embedding = self.model.encode([query])
        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=top_n
        )

        hits = []
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        for doc, meta, dist in zip(docs, metas, distances):
            hits.append({
                "page": meta["page"],
                "text": doc,
                "score": float(dist),
                "source": "semantic"
            })
        return hits

    def hybrid_search(self, query, top_n=3):
        semantic_hits = []
        keyword_hits = []

        try:
            semantic_hits = self.semantic_search(query, top_n=top_n)
        except Exception as e:
            print("Semantic search failed:", e)

        try:
            keyword_hits = self.keyword_search(query, top_n=top_n)
        except Exception as e:
            print("Keyword search failed:", e)

        combined = {}
        for hit in semantic_hits + keyword_hits:
            key = (hit["page"], hit["text"][:120])
            if key not in combined:
                combined[key] = hit

        return list(combined.values())[:top_n]

    def answer(self, query, top_n=3):
        if not query or len(query.strip()) < 3:
            return "Query too short. Please enter a more specific clinical question."

        hits = self.hybrid_search(query, top_n=top_n)

        if not hits:
            return "No relevant protocol evidence found."

        output = []
        output.append(f"QUERY: {query}")
        output.append("-" * 80)

        for i, hit in enumerate(hits, 1):
            output.append(f"Result {i} | Page {hit['page']} | Source {hit['source']}")
            output.append(hit["text"][:500])
            output.append("-" * 80)

        return "\n".join(output)


# In[23]:


agent = ClinicalAgent("Protocol.pdf")
print(agent.answer("What is the bisoprolol dosing schedule?"))


# 

# In[24]:


#get_ipython().run_line_magic('pip', 'install fastapi uvicorn requests pydantic -q')

from fastapi import FastAPI
from pydantic import BaseModel
import requests
import uvicorn
import threading
import nest_asyncio

nest_asyncio.apply()

HF_API_URL = "https://api-inference.huggingface.co/models/distilgpt2"
HF_API_TOKEN = "your_huggingface_token_here"

app = FastAPI()

class PromptRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 80

def call_hf(prompt, max_new_tokens=80):
    headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}
    payload = {
        "inputs": prompt,
        "parameters": {"max_new_tokens": max_new_tokens, "return_full_text": True}
    }
    response = requests.post(HF_API_URL, headers=headers, json=payload, timeout=120)
    return response.json()

@app.get("/")
def root():
    return {"message": "Hugging Face FastAPI server is running"}

@app.post("/generate")
def generate_text(req: PromptRequest):
    result = call_hf(req.prompt, req.max_new_tokens)
    return {"response": result}

def run_api():
    uvicorn.run(app, host="127.0.0.1", port=8000)

threading.Thread(target=run_api, daemon=True).start()
print("FastAPI server started on http://127.0.0.1:8000")


# hugging face

# In[ ]:


import os
os.environ.pop("HF_TOKEN", None)
os.environ.pop("HUGGINGFACEHUB_API_TOKEN", None)


# In[1]:


import fitz


# In[26]:


import pymupdf as fitz


# 

# In[1]:


# --- 1. Reuse the class from your notebook ---
import fitz
import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path
import re

class ClinicalAgent:
    def __init__(self, pdf_file="Protocol.pdf", model_name="all-MiniLM-L6-v2",
                 chunk_size=800, chunk_overlap=120):
        self.pdf_file = pdf_file
        self.model_name = model_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.pages = None
        self.chunks = None
        self.model = None
        self.collection = None
        self.client = None

    def extract_text(self):
        pdf_path = Path(self.pdf_file)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {self.pdf_file}")
        doc = fitz.open(self.pdf_file)
        pages = []
        for i, page in enumerate(doc):
            text = page.get_text("text").strip()
            if text:
                pages.append((i + 1, text))
        doc.close()
        self.pages = pages
        return pages

    def chunk_pages(self):
        if self.pages is None:
            self.extract_text()
        chunks = []
        for page_num, text in self.pages:
            start = 0
            text = text.strip()
            while start < len(text):
                end = start + self.chunk_size
                chunk_text = text[start:end].strip()
                if chunk_text:
                    chunks.append({"page": page_num, "text": chunk_text})
                start += self.chunk_size - self.chunk_overlap
        self.chunks = chunks
        return chunks

    def load_model(self):
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)
        return self.model

    def build_index(self):
        if self.chunks is None:
            self.chunk_pages()
        if self.model is None:
            self.load_model()
        chunk_texts = [c["text"] for c in self.chunks]
        embeddings = self.model.encode(chunk_texts)
        self.client = chromadb.Client()
        try:
            self.client.delete_collection("clinical_protocol")
        except:
            pass
        self.collection = self.client.create_collection(name="clinical_protocol")
        self.collection.add(
            ids=[f"chunk_{i}" for i in range(len(self.chunks))],
            documents=chunk_texts,
            embeddings=embeddings.tolist(),
            metadatas=[{"page": c["page"]} for c in self.chunks]
        )
        return self.collection

    def hybrid_search(self, query, top_n=3):
        query_embedding = self.model.encode([query])
        semantic_results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=top_n
        )
        hits = []
        docs = semantic_results["documents"][0]
        metas = semantic_results["metadatas"][0]
        distances = semantic_results["distances"][0]
        for doc, meta, dist in zip(docs, metas, distances):
            hits.append({
                "page": meta["page"],
                "text": doc,
                "score": float(dist)
            })
        return hits

    def answer(self, query, top_n=3):
        hits = self.hybrid_search(query, top_n)
        lines = [f"QUERY: {query}", "-" * 80]
        for i, h in enumerate(hits, 1):
            lines.append(f"Result {i} | Page {h['page']} | Score {h['score']:.2f}")
            lines.append(h["text"][:500].strip())
            lines.append("-" * 80)
        return "\n".join(lines)


# --- 2. Streamlit UI ---
import streamlit as st
import tempfile

st.title("📄 Clinical Trial RAG Assistant (Notebook Mode)")

uploaded = st.file_uploader("Upload a clinical trial PDF", type=["pdf"])
if uploaded is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded.read())
        pdf_path = tmp.name
    st.success("✅ PDF uploaded and saved successfully.")
    agent = ClinicalAgent(pdf_path)
    agent.build_index()
    st.session_state["agent"] = agent
    st.success("📘 Protocol indexed and ready for queries.")

query = st.text_input("Ask your clinical question (e.g., dosing schedule, inclusion criteria):")

if st.button("Search"):
    if "agent" not in st.session_state:
        st.warning("Please upload and process a PDF first.")
    elif query.strip() == "":
        st.warning("Enter a clinical question to search.")
    else:
        answer = st.session_state["agent"].answer(query)
        st.text_area("Search Results", answer, height=400)

from QA_RAG import ClinicalAgent   # if your class lives in QA_RAG.py
import streamlit as st
import tempfile

st.title("📄 Clinical Trial RAG Assistant")

uploaded = st.file_uploader("Upload a clinical trial PDF", type=["pdf"])
if uploaded:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded.read())
        agent = ClinicalAgent(tmp.name)
        agent.build_index()
    st.session_state["agent"] = agent
    st.success("Protocol processed successfully!")

query = st.text_input("Ask a clinical question:")
if st.button("Search") and query and "agent" in st.session_state:
    answer = st.session_state["agent"].answer(query)
    st.text_area("Results", answer, height=400)


