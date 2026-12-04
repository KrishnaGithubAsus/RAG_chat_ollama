<div align="center">

# 📚 TalentGraph AI — Personal Document RAG Chatbot

**A modular, 100% local Retrieval-Augmented Generation (RAG) chatbot for PDF and TXT documents—built with pypdf, Sentence Transformers, SQLite + NumPy Vector DB, and Ollama.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![pypdf](https://img.shields.io/badge/pypdf-PDF%20Extraction-FF6B35?style=for-the-badge)](https://pypdf.readthedocs.io/)
[![Sentence Transformers](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-FFD21E?style=for-the-badge)](https://www.sbert.net/)
[![SQLite](https://img.shields.io/badge/Vector%20DB-SQLite%20%2B%20NumPy-003B57?style=for-the-badge)](https://www.sqlite.org/)
[![Ollama](https://img.shields.io/badge/Local%20LLM-Ollama-000000?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com/)

</div>

---

## 🎯 Project Objective

Make a local LLM answer questions accurately about **your own private PDF and TXT documents**—with verifiable **page & chunk source citations**—running completely offline on your machine.

### Concepts Covered

| Concept | What It Means | Where It Lives in Code |
| :--- | :--- | :--- |
| **Tokenization** | Splitting text into subword tokens & integer IDs before an embedding model or LLM processes it | `vector_store.py` (`tokenize_text`), `learn_concepts.py` |
| **Chunking** | Splitting long documents into overlapping windows so facts aren't truncated or diluted | `chunker.py` (`chunk_pages`) |
| **Embeddings** | Mapping text into 384-dimensional dense vectors where semantic meaning = geometry | `vector_store.py` (`all-MiniLM-L6-v2`) |
| **Vector DB** | Persisting vectors, text, and metadata (`source`, `page`, `chunk_index`) on disk | `vector_store.py` (`sqlite3` + `numpy`) |
| **Cosine Similarity** | Measuring the angle between query and chunk vectors (`matrix @ query_vec`) | `vector_store.py` (`cosine_similarity`, `search`) |
| **Retrieval** | Selecting the top-K highest-scoring chunks for a question | `rag_pipeline.py` (`retrieve`) |
| **RAG** | Injecting retrieved chunks into the prompt to ground the LLM and cite sources | `rag_pipeline.py` (`ask`, `ask_without_rag`) |

---

## 🏗️ Architecture & Flow

### 1. Document Ingestion Pipeline (PDF/TXT → Vector DB)

```mermaid
flowchart LR
    File["📄 PDF / TXT File"] --> Loader["document_loader.py<br/>pypdf / UTF-8"]
    Loader --> Pages["DocumentPage list<br/>(text + source + page #)"]
    Pages --> Chunker["chunker.py<br/>size=500, overlap=100"]
    Chunker --> Chunks["TextChunk list<br/>(chunk_id + metadata)"]
    Chunks --> Embed["SentenceTransformer<br/>all-MiniLM-L6-v2 (384-d)"]
    Embed --> DB[("🗄️ SQLite + NumPy<br/>vector_db/vectors.sqlite3")]
```

### 2. Query & Grounded Answer Flow (RAG)

```mermaid
sequenceDiagram
    actor User
    participant CLI as rag_cli.py
    participant Store as VectorStore (SQLite+NumPy)
    participant LLM as OllamaClient (/api/chat)

    User->>CLI: Question ("What is the travel meal cap?")
    CLI->>Store: Embed question & search top-K (cosine)
    Store-->>CLI: Top-K RetrievedChunks + similarity scores
    CLI->>LLM: System prompt + [Source 1..K] context + Question
    LLM-->>CLI: Grounded answer citing [Source N]
    CLI-->>User: Answer + file, page, chunk & similarity citations
```

---

## 📁 Project Structure

```text
RAG_chat_local/
├── ollama_client.py      # Lightweight HTTP client for local Ollama (/api/chat, /api/tags)
├── document_loader.py    # Extracts page-level text & metadata from .pdf (pypdf) and .txt
├── chunker.py            # Sentence/word-aware overlapping text splitter
├── vector_store.py       # SentenceTransformer embeddings + persistent SQLite/NumPy Vector DB
├── rag_pipeline.py       # End-to-end RAG orchestrator + No-RAG baseline comparison
├── rag_cli.py            # Interactive CLI chatbot (/upload, /inspect, /compare, /docs, etc.)
├── learn_concepts.py     # Hands-on runnable lab demonstrating all 7 RAG concepts live
├── sample_docs/          # Fictional internal PDF & TXT documents for testing Milestone 2
├── tests/
│   └── test_rag_project.py  # Offline automated pytest suite
├── requirements.txt      # pypdf, sentence-transformers, numpy, requests
└── README.md             # Project documentation
```

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10+
- **[Ollama](https://ollama.com/download)** running locally (`http://localhost:11434`) with a model pulled:
  ```bash
  ollama pull llama3.2:1b
  ```
- Install Python dependencies:
  ```bash
  pip install -r requirements.txt
  ```

### 2. Run the Interactive Concept Lab (Optional Learning Step)
See **Tokenization, Chunking, Embeddings, Cosine Similarity, Vector DB, Retrieval, and RAG** execute step-by-step:
```bash
python learn_concepts.py
```

### 3. Start the Personal Document RAG Chatbot
```bash
python rag_cli.py --doc sample_docs/nova_pulse_handbook.pdf sample_docs/project_helios_notes.txt
```
Or launch empty and upload inside the chat:
```bash
python rag_cli.py
Ask > /upload sample_docs/nova_pulse_handbook.pdf
```

---

## 💻 CLI Commands

| Command | Action |
| :--- | :--- |
| `/upload <path>` | Extract, chunk, embed, and store a `.pdf` or `.txt` file in the Vector DB |
| `/docs` | List all indexed documents and their chunk counts |
| `/remove <filename>` | Remove a specific document's chunks from the Vector DB |
| `/clear-db` | Clear the entire Vector DB collection |
| `/inspect <question>` | Inspect subword tokens, embedding dims, and top-K cosine scores without calling the LLM |
| `/compare <question>` | Side-by-side comparison: **Without RAG** vs **With RAG** (proves Milestone 2) |
| `/topk <n>` | Change how many chunks are retrieved per query (default: `4`) |
| `/temp <value>` | Change LLM sampling temperature (default: `0.2`) |
| `/model <name>` | Switch local Ollama model live (e.g., `/model qwen2.5:0.5b`) |
| `/save [name]` | Export Q&A history and source citations to `saved_chats/` |
| `exit` or `quit` | Exit the chatbot |

---

## 🧪 Running Tests

Install `pytest` (kept separate from runtime dependencies in `requirements.txt`) and run the test suite:

```bash
pip install pytest
python -B -m pytest -p no:cacheprovider -v
```
