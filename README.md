<div align="center">

<img src="assets/rag_banner.jpg" alt="Personal Document RAG Chatbot Banner" width="100%" />

# 📚 Personal Document RAG Chatbot (100% Local)

**Ask questions about your own PDF and TXT documents—completely offline—with verifiable page & chunk source citations.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Ollama](https://img.shields.io/badge/Local%20LLM-Ollama-000000?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com/)
[![Sentence Transformers](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-FFD21E?style=for-the-badge)](https://www.sbert.net/)
[![SQLite](https://img.shields.io/badge/Vector%20DB-SQLite%20%2B%20NumPy-003B57?style=for-the-badge)](https://www.sqlite.org/)
[![pypdf](https://img.shields.io/badge/PDF-pypdf-FF6B35?style=for-the-badge)](https://pypdf.readthedocs.io/)

</div>

---

## ✨ Why This Project?

Standard LLMs only know what was in their training data—they cannot read your private PDFs, company handbooks, or personal study notes.

This project builds a **complete, transparent Retrieval-Augmented Generation (RAG) pipeline from scratch in Python** with zero cloud APIs or external vector servers:
- 📄 **Upload PDF & TXT files** straight from the CLI (`/upload path/to/file.pdf`)
- 🔍 **Semantic search** using 384-dimensional embeddings + cosine similarity (finds answers even when exact keywords don't match)
- 📌 **Grounded answers with citations** showing the exact filename, page number, chunk index, and similarity score
- 🧪 **Built-in learning lab (`learn_concepts.py`)** + `/inspect` and `/compare` commands so you can *see* tokenization, chunking, embeddings, and RAG working under the hood

### Real Example: Without RAG vs. With RAG (`/compare`)

```text
Ask > /compare What is the domestic travel meal reimbursement cap at NovaPulse?

[1] WITHOUT RAG (llama3.2:1b alone):
I do not know the specific domestic travel meal reimbursement cap at NovaPulse.

[2] WITH RAG (llama3.2:1b + Vector DB):
The domestic travel meal reimbursement cap is INR 2,400 per day with itemized
receipts, or INR 1,600 per day without receipts. [Source 1]

Sources Referenced:
  [Source 1] nova_pulse_handbook.pdf | Page 2 | Chunk 2 | cosine_sim=0.709
             "2.1 Domestic Travel Meal Allowance When traveling for client demos..."
```

---

## 🏗️ How It Works

<div align="center">
  <img src="assets/rag_pipeline_diagram.jpg" alt="Local RAG Pipeline Architecture" width="95%" />
</div>

<details>
<summary><b>View Detailed Mermaid Sequence & Ingestion Diagrams</b></summary>

### 1. Document Indexing (PDF / TXT → Vector DB)
```mermaid
flowchart LR
    File["📄 PDF / TXT File"] --> Loader["document_loader.py<br/>pypdf / UTF-8"]
    Loader --> Pages["DocumentPage list<br/>(text + source + page #)"]
    Pages --> Chunker["chunker.py<br/>size=500, overlap=100"]
    Chunker --> Chunks["TextChunk list<br/>(chunk_id + metadata)"]
    Chunks --> Embed["SentenceTransformer<br/>all-MiniLM-L6-v2 (384-d)"]
    Embed --> DB[("🗄️ SQLite + NumPy<br/>vector_db/vectors.sqlite3")]
```

### 2. Query & Grounded Answer Flow
```mermaid
sequenceDiagram
    actor User
    participant CLI as rag_cli.py
    participant Store as VectorStore (SQLite+NumPy)
    participant LLM as OllamaClient (/api/chat)

    User->>CLI: Question ("What is the travel meal cap?")
    CLI->>Store: Embed question & rank top-K (cosine)
    Store-->>CLI: Top-K RetrievedChunks + similarity scores
    CLI->>LLM: System rules + [Source 1..K] context + Question
    LLM-->>CLI: Grounded answer citing [Source N]
    CLI-->>User: Answer + file, page, chunk & similarity citations
```

</details>

---

## 🚀 Quick Start (3 Steps)

### Step 1: Prerequisites
1. Install **[Python 3.10+](https://www.python.org/downloads/)**
2. Install **[Ollama](https://ollama.com/download)**, start it locally (`http://localhost:11434`), and pull a lightweight local model:
   ```bash
   ollama pull llama3.2:1b
   ```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Run the Chatbot
Start immediately with the included sample documents (`sample_docs/`):
```bash
python rag_cli.py --doc sample_docs/nova_pulse_handbook.pdf sample_docs/project_helios_notes.txt
```
Or launch an empty session and upload your own documents inside the chat:
```bash
python rag_cli.py
Ask > /upload C:\path\to\your_document.pdf
```

> **Note:** When you `/upload` a file, its extracted text chunks and 384-d vectors are persisted locally inside `vector_db/vectors.sqlite3`. Subsequent runs remember your uploaded documents automatically without re-embedding!

---

## 💻 CLI Reference

### In-Chat Commands

| Command | Description |
| :--- | :--- |
| `/upload <path>` | Extract text, chunk, embed, and index a `.pdf` or `.txt` file |
| `/docs` | List all indexed documents and their chunk counts |
| `/remove <filename>` | Delete a specific document's chunks from the Vector DB |
| `/clear-db` | Wipe all stored chunks from the Vector DB |
| `/inspect <question>` | Show subword tokens, embedding dims, and top-K cosine scores *(skips LLM)* |
| `/compare <question>` | Side-by-side comparison: **Without RAG** vs **With RAG** |
| `/topk <n>` | Change how many chunks are retrieved per question (default: `4`) |
| `/temp <value>` | Adjust LLM sampling temperature (default: `0.2` for factual grounding) |
| `/model <name>` | Switch local Ollama model live (e.g., `/model qwen2.5:0.5b`) |
| `/save [name]` | Save Q&A history and source citations to `saved_chats/` as JSON |
| `/help` | Show available commands |
| `exit` or `quit` | Exit the chatbot |

### Startup Flags

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `--doc <paths...>` | `[]` | One or more `.pdf` / `.txt` paths to index on startup |
| `--model` | `llama3.2:1b` | Local Ollama model name |
| `-t`, `--temperature` | `0.2` | LLM sampling temperature (`>= 0.0`) |
| `--top-k` | `4` | Number of top chunks retrieved per query |
| `--chunk-size` | `500` | Target maximum characters per chunk |
| `--chunk-overlap` | `100` | Overlap characters shared between consecutive chunks |

---

## 🧠 Learn the 7 Core Concepts Under the Hood

Want to see how every piece of RAG works step by step? Run the interactive concept lab:
```bash
python learn_concepts.py
```

| # | Concept | What It Does | Implementation |
| :-: | :--- | :--- | :--- |
| 1 | **Tokenization** | Splits text into subword pieces & integer IDs (`[CLS]`, `##` subwords, `[SEP]`) | [`tokenize_text()`](vector_store.py) |
| 2 | **Chunking** | Splits pages into overlapping windows along paragraph/sentence/word boundaries | [`chunk_pages()`](chunker.py) |
| 3 | **Embeddings** | Maps each chunk into a normalized 384-d vector using `all-MiniLM-L6-v2` | [`embed_texts()`](vector_store.py) |
| 4 | **Cosine Similarity** | Measures semantic closeness by vector angle (`matrix @ query_vec`) | [`cosine_similarity()`](vector_store.py) |
| 5 | **Vector DB** | Stores chunk text, page metadata, and `float32` vector blobs in SQLite | [`VectorStore`](vector_store.py) |
| 6 | **Retrieval** | Embeds the user question with the same model and selects top-K chunks | [`retrieve()`](rag_pipeline.py) |
| 7 | **RAG Grounding** | Injects numbered `[Source N]` context blocks into the LLM prompt with citations | [`ask()`](rag_pipeline.py) |

Each module can also be executed standalone to inspect its behavior:
```bash
python document_loader.py sample_docs/nova_pulse_handbook.pdf
python chunker.py
python vector_store.py
python ollama_client.py
```

---

## 📁 Project Structure

```text
RAG_chat_local/
├── assets/
│   ├── rag_banner.jpg            # Hero banner for README
│   └── rag_pipeline_diagram.jpg  # Visual indexing & query pipeline diagram
├── sample_docs/
│   ├── nova_pulse_handbook.pdf   # Sample 3-page PDF for testing citations
│   └── project_helios_notes.txt  # Sample TXT file for testing multi-doc RAG
├── tests/
│   └── test_rag_project.py       # Offline pytest suite (59 unit & CLI tests)
├── document_loader.py            # PDF (pypdf) & TXT page-level text extractor
├── chunker.py                    # Sentence/word-aware overlapping text splitter
├── vector_store.py               # SentenceTransformer embeddings + SQLite/NumPy Vector DB
├── ollama_client.py              # Lightweight HTTP client for local Ollama REST API
├── rag_pipeline.py               # End-to-end RAG orchestrator & No-RAG comparator
├── rag_cli.py                    # Interactive CLI chatbot
├── learn_concepts.py             # Live 7-concept educational walkthrough
├── requirements.txt              # Runtime dependencies
└── README.md                     # Project documentation
```

---

## 🧪 Running Tests

The repository includes an offline test suite covering document loading, chunking, vector math, SQLite persistence, RAG prompt grounding, and CLI commands (no running Ollama server or Hugging Face download required):

```bash
pip install pytest
python -B -m pytest -p no:cacheprovider -v
```

---

## 🛠️ Tech Stack & Design Notes

- **PDF Parsing (`pypdf`):** Pure-Python page-by-page extraction preserving page numbers for citations without native DLL dependencies.
- **Embeddings (`sentence-transformers`):** Local `all-MiniLM-L6-v2` model producing 384-dimensional L2-normalized vectors.
- **Vector Storage (`sqlite3` + `numpy`):** Zero-server, single-file persistent vector database (`vector_db/vectors.sqlite3`) storing `float32` binary blobs and executing vectorized cosine similarity (`matrix @ query_vec`).
- **Local LLM (`Ollama`):** Direct REST calls (`http://localhost:11434/api/chat`) via `requests`—your documents and questions never leave your machine.
