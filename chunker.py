"""
chunker.py
----------
Splits extracted DocumentPage objects into smaller overlapping TextChunks.

Why chunking matters:
1. Embedding models have a fixed token limit (e.g., 256 tokens for all-MiniLM-L6-v2).
2. Smaller chunks improve retrieval precision: a single vector represents one focused
   topic instead of averaging an entire 20-page document into one blurry vector.
3. Overlap preserves context across boundaries so facts split near an edge are
   still captured whole in at least one chunk.
"""

from dataclasses import dataclass
from typing import List
from document_loader import DocumentPage


@dataclass
class TextChunk:
    """A single chunk ready for embedding and storage in a Vector DB."""

    chunk_id: str      # Unique deterministic ID: "<source>::p<page>::c<index>"
    text: str          # Chunk content
    source: str        # Original filename
    page: int          # 1-based page number
    chunk_index: int   # Sequential chunk number within the document
    char_count: int
    word_count: int


def _find_split_point(text: str, start: int, target_end: int) -> int:
    """
    Finds a clean boundary near target_end (preferring paragraph, sentence, then space)
    so we do not slice words in half.
    """
    if target_end >= len(text):
        return len(text)

    search_floor = start + max(1, (target_end - start) // 2)
    window = text[search_floor:target_end]

    for sep in ("\n\n", ". ", "? ", "! ", "\n", " "):
        idx = window.rfind(sep)
        if idx != -1:
            return search_floor + idx + len(sep)

    return target_end


def chunk_pages(
    pages: List[DocumentPage],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[TextChunk]:
    """
    Splits DocumentPage objects into overlapping TextChunk objects.

    Parameters:
        pages:         List of DocumentPage objects from document_loader.py.
        chunk_size:    Target maximum characters per chunk (default: 500, ~80-110 tokens).
        chunk_overlap: Characters repeated between consecutive chunks (default: 100).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    chunks: List[TextChunk] = []
    global_index = 0

    for page in pages:
        text = page.text
        text_len = len(text)
        start = 0

        while start < text_len:
            raw_end = min(start + chunk_size, text_len)
            end = _find_split_point(text, start, raw_end)
            piece = text[start:end].strip()

            if piece:
                chunk_id = f"{page.source}::p{page.page}::c{global_index}"
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        text=piece,
                        source=page.source,
                        page=page.page,
                        chunk_index=global_index,
                        char_count=len(piece),
                        word_count=len(piece.split()),
                    )
                )
                global_index += 1

            if end >= text_len:
                break

            # Step back by chunk_overlap, advancing start at least 1 char to avoid infinite loops
            next_start = max(start + 1, end - chunk_overlap)
            # Snap forward to next whitespace if we landed mid-word
            if next_start < text_len and not text[next_start - 1].isspace():
                space_idx = text.find(" ", next_start, end)
                if space_idx != -1:
                    next_start = space_idx + 1
            start = next_start

    return chunks


if __name__ == "__main__":
    sample_page = DocumentPage(
        text=(
            "Retrieval-Augmented Generation (RAG) combines information retrieval with text generation. "
            "First, documents are split into smaller chunks so each vector represents a focused idea. "
            "Second, an embedding model converts each chunk into a dense numerical vector. "
            "Third, those vectors are saved in a vector database. "
            "When a user asks a question, the query is also embedded and matched via cosine similarity."
        ),
        source="demo.txt",
        file_path="demo.txt",
        page=1,
        total_pages=1,
        file_type="txt",
    )

    demo_chunks = chunk_pages([sample_page], chunk_size=160, chunk_overlap=40)
    print(f"Split 1 page ({len(sample_page.text)} chars) into {len(demo_chunks)} overlapping chunks:\n")
    for ch in demo_chunks:
        print(f"[{ch.chunk_id}] ({ch.char_count} chars, {ch.word_count} words)")
        print(f"  {ch.text}\n")
