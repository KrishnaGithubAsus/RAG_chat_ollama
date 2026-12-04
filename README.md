<div align="center">

<img src="assets/rag_banner.jpg" alt="Personal Document RAG Chatbot Banner" width="100%" />

# 🧠 TalentGraph AI — Personal Document RAG Chatbot

**A modular, 100% local Retrieval-Augmented Generation (RAG) chatbot for PDF and TXT documents—built with pypdf, Sentence Transformers, SQLite + NumPy Vector DB, and Ollama.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20Inference-000000?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com/)
[![Sentence Transformers](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-FFD21E?style=for-the-badge)](https://www.sbert.net/)
[![SQLite](https://img.shields.io/badge/Vector%20DB-SQLite%20%2B%20NumPy-003B57?style=for-the-badge)](https://www.sqlite.org/)
[![pypdf](https://img.shields.io/badge/PDF-pypdf-FF6B35?style=for-the-badge)](https://pypdf.readthedocs.io/)
[![Day 2](https://img.shields.io/badge/Milestone-Day%202%20Complete-22C55E?style=for-the-badge)](#)

</div>

---

## 🎯 Project Objective

Build a clean, understandable Python application that lets a local LLM answer questions about **your own private PDF and TXT documents**—with verifiable **page & chunk source citations**—running completely offline on your machine without cloud APIs or heavy orchestration frameworks.

### What This Project Covers

| Concept | Engineering Implementation | Where It Lives |
| :--- | :--- | :--- |
| **Tokenization** | Splits text into WordPiece subword tokens & integer IDs before encoding | [`vector_store.py`](vector_store.py) (`tokenize_text`), [`learn_concepts.py`](learn_concepts.py) |
| **Chunking** | Splits pages into overlapping windows (`size=500`, `overlap=100`) along paragraph/sentence/word boundaries | [`chunker.py`](chunker.py) (`chunk_pages`) |
| **Embeddings** | Maps text into 384-dimensional L2-normalized vectors via `all-MiniLM-L6-v2` | [`vector_store.py`](vector_store.py) (`embed_texts`) |
| **Vector DB** | Persists chunk text, page metadata, and `float32` vector blobs in `vector_db/vectors.sqlite3` | [`vector_store.py`](vector_store.py) (`VectorStore`) |
| **Cosine Similarity** | Measures semantic closeness by vector angle (`matrix @ query_vec`) | [`vector_store.py`](vector_store.py) (`cosine_similarity`, `search`) |
| **Retrieval** | Embeds the question with the same model and selects the top-K relevant chunks | [`rag_pipeline.py`](rag_pipeline.py) (`retrieve`) |
| **RAG Grounding** | Injects `[Source N]` context blocks into the prompt and verifies citations | [`rag_pipeline.py`](rag_pipeline.py) (`ask`, `ask_without_rag`) |

---

## 🏗️ Architecture & Visual Flow

<div align="center">
  <img src="assets/rag_pipeline_diagram.jpg" alt="Local RAG Pipeline Architecture" width="95%" />
</div>

### 1. System Overview

```mermaid
flowchart LR
    User(["👤 User (Terminal)"])
    CLI["💬 rag_cli.py<br/>REPL + /upload + /inspect + /compare"]
    Lab["🧪 learn_concepts.py<br/>7-Concept Live Lab"]
    Pipe["⚙️ rag_pipeline.py<br/>RAGPipeline Orchestrator"]
    Load["📄 document_loader.py<br/>pypdf / UTF-8"]
    Chunk["✂️ chunker.py<br/>Overlapping Splitter"]
    Store["🗄️ vector_store.py<br/>MiniLM-L6-v2 + SQLite/NumPy"]
    DB[("💾 vector_db/vectors.sqlite3<br/>Chunks + Metadata + 384-d Vectors")]
    Client["🔌 ollama_client.py<br/>OllamaClient (requests)"]
    Server["🦙 Ollama REST Server<br/>localhost:11434/api/chat"]

    User <--> CLI
    User --> Lab
    CLI --> Pipe
    Lab --> Pipe
    Pipe --> Load
    Load --> Chunk
    Chunk --> Store
    Store <--> DB
    Pipe --> Client
    Client <-- "JSON over HTTP POST" --> Server
```

### 2. Document Ingestion Pipeline (PDF / TXT → Vector DB)

```mermaid
flowchart LR
    File["📄 PDF / TXT File"] --> Loader["document_loader.py<br/>Extract page-by-page text"]
    Loader --> Pages["DocumentPage list<br/>(source + page #)"]
    Pages --> Chunker["chunker.py<br/>size=500, overlap=100"]
    Chunker --> Chunks["TextChunk list<br/>(chunk_id + metadata)"]
    Chunks --> Embed["SentenceTransformer<br/>all-MiniLM-L6-v2 (384-d)"]
    Embed --> DB[("🗄️ SQLite + NumPy<br/>vector_db/vectors.sqlite3")]
```

### 3. How Query & Grounded Answering Works (RAG)

Because local LLMs only know their pretraining weights, `RAGPipeline` retrieves matching chunks first and injects them as numbered `[Source N]` context blocks:

```mermaid
sequenceDiagram
    actor User
    participant CLI as rag_cli.py
    participant Pipe as RAGPipeline
    participant Store as VectorStore (SQLite+NumPy)
    participant Ollama as Ollama (/api/chat)

    User->>CLI: "What is the domestic travel meal cap?"
    CLI->>Pipe: ask(question)
    Pipe->>Store: Embed question & compute cosine similarity
    Store-->>Pipe: Top-K RetrievedChunks (Page 2, Chunk 2, sim=0.709)
    Pipe->>Ollama: POST /api/chat (system rules + [Source 1..K] + question)
    Ollama-->>Pipe: Grounded reply citing [Source 1]
    Pipe-->>CLI: RAGResponse (answer + sources + token metrics)
    CLI-->>User: Answer + file, page, chunk & similarity citations
```

---

## 📁 Project Structure

```text
RAG_chat_local/
├── assets/
│   ├── rag_banner.jpg            # Hero banner visual for README
│   └── rag_pipeline_diagram.jpg  # Indexing & Q&A pipeline infographic
├── sample_docs/
│   ├── nova_pulse_handbook.pdf   # Sample 3-page PDF for testing page-level citations
│   └── project_helios_notes.txt  # Sample TXT file for testing multi-document RAG
├── tests/
│   └── test_rag_project.py       # Offline pytest suite (59 unit & CLI tests)
├── document_loader.py            # Extracts page-level text & metadata from .pdf and .txt
├── chunker.py                    # Sentence/word-aware overlapping text splitter
├── vector_store.py               # SentenceTransformer embeddings + SQLite/NumPy Vector DB
├── ollama_client.py              # Lightweight REST client wrapping Ollama's /api/chat API
├── rag_pipeline.py               # End-to-end RAG orchestrator + No-RAG comparator
├── rag_cli.py                    # Interactive CLI chatbot (/upload, /inspect, /compare, etc.)
├── learn_concepts.py             # Interactive runnable lab demonstrating all 7 RAG concepts
├── requirements.txt              # Runtime dependencies (pypdf, sentence-transformers, numpy, requests)
├── .gitignore                    # Excludes __pycache__, virtualenvs, vector_db/, saved_chats/
└── README.md                     # Project documentation
```

---

## 🚀 Getting Started

### 1. Prerequisites
1. Install **[Python 3.10+](https://www.python.org/downloads/)**.
2. Install **[Ollama](https://ollama.com/download)**, ensure the background daemon is running (`http://localhost:11434`), and pull a local model:
   ```bash
   ollama pull llama3.2:1b
   ```
3. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 💻 Usage

### 1. Run the 7-Concept Lab (`learn_concepts.py`)
See **Tokenization, Chunking, Embeddings, Cosine Similarity, Vector DB, Retrieval, and RAG** execute live step-by-step:
```bash
python learn_concepts.py
```

### 2. Start the Interactive RAG Chatbot (`rag_cli.py`)
Launch with the included sample documents pre-loaded:
```bash
python rag_cli.py --doc sample_docs/nova_pulse_handbook.pdf sample_docs/project_helios_notes.txt
```
Or start empty and upload documents inside the chat:
```bash
python rag_cli.py
Ask > /upload C:\path\to\your_document.pdf
```

**CLI Flags:**
- `--doc <paths...>`: One or more `.pdf` / `.txt` paths to index on startup.
- `--model`: Local Ollama model name (default: `llama3.2:1b`).
- `-t`, `--temperature`: Sampling temperature `>= 0.0` (default: `0.2` for factual grounding).
- `--top-k`: Number of top chunks retrieved per query (default: `4`).
- `--chunk-size`: Target maximum characters per chunk (default: `500`).
- `--chunk-overlap`: Overlap characters between consecutive chunks (default: `100`).

**In-Chat Commands:**
| Command | Action |
| :--- | :--- |
| `/upload <path>` | Extract text, chunk, embed, and store a `.pdf` or `.txt` file in the Vector DB |
| `/docs` | List all indexed documents and their chunk counts |
| `/remove <filename>` | Remove a specific document's chunks from the Vector DB |
| `/clear-db` | Clear all chunks from the Vector DB |
| `/inspect <question>` | Inspect subword tokens, embedding dims, and top-K cosine scores *(skips LLM)* |
| `/compare <question>` | Side-by-side comparison: **Without RAG** vs **With RAG** |
| `/topk <n>` | Change how many chunks are retrieved per query (default: `4`) |
| `/temp <value>` | Change LLM sampling temperature live (e.g., `/temp 0.0` vs `/temp 0.7`) |
| `/model <name>` | Switch local Ollama model live (e.g., `/model qwen2.5:0.5b`) |
| `/save [name]` | Save Q&A history and source citations to `saved_chats/` as JSON |
| `/help` | Show available commands |
| `exit` or `quit` | Exit the chatbot cleanly |

**Example Output (`/compare`):**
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

### 3. Run Standalone Module Demos
Each core stage can also be tested individually:
```bash
python document_loader.py sample_docs/nova_pulse_handbook.pdf
python chunker.py
python vector_store.py
python ollama_client.py
```

---

## 🧪 Running Tests

Install `pytest` and run the offline test suite (59 unit & CLI tests, no live Ollama server required):
```bash
pip install pytest
python -B -m pytest -p no:cacheprovider -v
```

---

## 🛠️ Tech Stack

- **Local LLM Runtime:** [Ollama](https://ollama.com/) (`requests` over `http://localhost:11434/api/chat`)
- **Embeddings:** [Sentence Transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`, 384-d normalized vectors)
- **Vector DB:** Python `sqlite3` + `numpy` (`float32` binary blobs & vectorized cosine similarity)
- **PDF Extraction:** [pypdf](https://pypdf.readthedocs.io/) (pure-Python page-level text extraction)
- **Language:** Python 3.10+ (`argparse`, `dataclasses`, `json`, `pathlib`, `sqlite3`, `typing`)
