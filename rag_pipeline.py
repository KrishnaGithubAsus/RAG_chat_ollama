"""
rag_pipeline.py
---------------
Connects document loading, chunking, vector retrieval, and local LLM generation
into a complete Retrieval-Augmented Generation (RAG) pipeline with source citations.
"""

from dataclasses import dataclass
import math
import time
from typing import Dict, List, Optional

from chunker import chunk_pages
from document_loader import load_document
from ollama_client import OllamaClient
from vector_store import RetrievedChunk, VectorStore


RAG_SYSTEM_PROMPT = (
    "You are a helpful Personal Document Assistant.\n"
    "Answer the user's question directly and concisely using the facts in the Context Sources below.\n"
    "Rules:\n"
    "1. Base your answer strictly on the Context Sources. Do not invent outside facts.\n"
    "2. Cite the matching source tag(s) inline, e.g. [Source 1] or [Source 2].\n"
    "3. Only say the information is not in the documents if none of the sources contain the answer."
)

NO_RAG_SYSTEM_PROMPT = (
    "You are a helpful, honest AI assistant. "
    "If you do not know a specific private or internal fact, say that you do not know."
)


@dataclass
class IngestResult:
    """Summary returned after ingesting a PDF or TXT file."""

    filename: str
    file_type: str
    pages_loaded: int
    total_pages: int
    chunks_added: int
    total_chars: int


@dataclass
class RAGResponse:
    """Full result of one RAG query, including retrieved sources and LLM stats."""

    question: str
    answer: str
    sources: List[RetrievedChunk]
    model: str
    prompt_tokens: int
    eval_tokens: int
    elapsed_sec: float


def format_context_block(chunks: List[RetrievedChunk]) -> str:
    """Formats retrieved chunks into numbered source blocks for the LLM prompt."""
    sections = []
    for idx, ch in enumerate(chunks, start=1):
        header = f"[Source {idx}: {ch.source}, Page {ch.page}, Chunk {ch.chunk_index}]"
        sections.append(f"{header}\n{ch.text}")
    return "\n\n---\n\n".join(sections)


def _extract_chat_content(result: object) -> str:
    """Validates Ollama /api/chat response shape and returns stripped message.content."""
    if not isinstance(result, dict):
        raise RuntimeError(
            "Unexpected response format from Ollama /api/chat (missing message.content)."
        )
    message = result.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise RuntimeError(
            "Unexpected response format from Ollama /api/chat (missing message.content)."
        )
    return content.strip()


class RAGPipeline:
    """End-to-end local RAG engine: PDF/TXT -> Chunks -> Vector DB (SQLite + NumPy) -> Ollama."""

    def __init__(
        self,
        model: str = "llama3.2:1b",
        persist_dir: Optional[str] = "vector_db",
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        top_k: int = 4,
        temperature: float = 0.2,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be a finite number >= 0.0")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.temperature = temperature

        self.store = VectorStore(persist_dir=persist_dir)
        self.llm = OllamaClient(model=model)

    def ingest_file(self, file_path: str) -> IngestResult:
        """Extracts, chunks, embeds, and indexes a PDF or TXT file into the Vector DB."""
        pages = load_document(file_path)
        chunks = chunk_pages(
            pages,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        added = self.store.add_chunks(chunks)
        total_chars = sum(len(p.text) for p in pages)
        return IngestResult(
            filename=pages[0].source,
            file_type=pages[0].file_type,
            pages_loaded=len(pages),
            total_pages=pages[0].total_pages,
            chunks_added=added,
            total_chars=total_chars,
        )

    def retrieve(self, question: str, top_k: Optional[int] = None) -> List[RetrievedChunk]:
        """Retrieves the most relevant chunks for a question without calling the LLM."""
        k = top_k if top_k is not None else self.top_k
        return self.store.search(query=question, top_k=k)

    def ask(
        self,
        question: str,
        top_k: Optional[int] = None,
        min_similarity: float = 0.15,
    ) -> RAGResponse:
        """
        Runs the full RAG loop:
        1. Retrieve top-K chunks via cosine similarity.
        2. Build a grounded prompt containing only those chunks.
        3. Ask the local Ollama LLM to answer with source citations.
        """
        retrieved = self.retrieve(question, top_k=top_k)
        relevant = [c for c in retrieved if c.similarity >= min_similarity]

        if not retrieved:
            return RAGResponse(
                question=question,
                answer="No documents are indexed yet. Upload a PDF or TXT file first using /upload <path>.",
                sources=[],
                model=self.llm.model,
                prompt_tokens=0,
                eval_tokens=0,
                elapsed_sec=0.0,
            )

        # Even if similarities are low, pass top retrieved chunks if relevant filter emptied it,
        # unless the user's DB was empty — let the LLM see the best available matches and decide.
        chosen_chunks = relevant if relevant else retrieved[:2]
        context_block = format_context_block(chosen_chunks)

        user_prompt = (
            f"Context Sources:\n{context_block}\n\n"
            f"Question: {question}\n\n"
            "Answer clearly and cite the matching [Source N] reference(s):"
        )

        messages = [
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        start = time.perf_counter()
        result = self.llm.chat(messages=messages, temperature=self.temperature)
        elapsed = time.perf_counter() - start
        answer = _extract_chat_content(result)

        return RAGResponse(
            question=question,
            answer=answer,
            sources=chosen_chunks,
            model=self.llm.model,
            prompt_tokens=int(result.get("prompt_eval_count") or 0),
            eval_tokens=int(result.get("eval_count") or 0),
            elapsed_sec=elapsed,
        )

    def ask_without_rag(self, question: str) -> Dict[str, object]:
        """Asks the local LLM directly WITHOUT any retrieved document context (baseline)."""
        messages = [
            {"role": "system", "content": NO_RAG_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        start = time.perf_counter()
        result = self.llm.chat(messages=messages, temperature=self.temperature)
        elapsed = time.perf_counter() - start
        answer = _extract_chat_content(result)
        return {
            "answer": answer,
            "prompt_tokens": int(result.get("prompt_eval_count") or 0),
            "eval_tokens": int(result.get("eval_count") or 0),
            "elapsed_sec": elapsed,
        }
