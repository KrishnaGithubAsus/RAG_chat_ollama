"""
vector_store.py
---------------
Converts text chunks into dense embedding vectors using Sentence Transformers
and stores/queries them in a local persistent SQLite + NumPy Vector Database
using cosine similarity.

(Note: Uses Python's built-in sqlite3 + NumPy instead of ChromaDB because
Windows Application Control blocks ChromaDB's native grpc/cygrpc extension.)
"""

from dataclasses import dataclass
import math
from pathlib import Path
import sqlite3
from typing import Dict, List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from chunker import TextChunk


DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"
DEFAULT_DB_DIR = "vector_db"
DEFAULT_COLLECTION = "personal_docs"


@dataclass
class RetrievedChunk:
    """A retrieved chunk paired with its citation metadata and cosine similarity score."""

    chunk_id: str
    text: str
    source: str
    page: int
    chunk_index: int
    distance: float    # Cosine distance = 1 - cosine_similarity
    similarity: float  # Cosine similarity in [-1, 1] (higher = more similar)


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """
    Pure-Python cosine similarity between two equal-length vectors:
        cos(theta) = (A . B) / (||A|| * ||B||)
    """
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class VectorStore:
    """Manages local embeddings (SentenceTransformers) + persistent SQLite/NumPy Vector DB."""

    def __init__(
        self,
        persist_dir: Optional[str] = DEFAULT_DB_DIR,
        collection_name: str = DEFAULT_COLLECTION,
        embed_model_name: str = DEFAULT_EMBED_MODEL,
    ):
        self.persist_dir = Path(persist_dir) if persist_dir else None
        self.collection_name = collection_name
        self.embed_model_name = embed_model_name

        if self.persist_dir is not None:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            db_target = str(self.persist_dir / "vectors.sqlite3")
        else:
            db_target = ":memory:"

        self.conn = sqlite3.connect(db_target)
        self._closed: bool = False
        self._init_schema()
        self._embedder: Optional[SentenceTransformer] = None

    def close(self) -> None:
        """Closes the underlying SQLite connection idempotently."""
        if not self._closed:
            self.conn.close()
            self._closed = True

    def __enter__(self) -> "VectorStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                collection_name TEXT NOT NULL,
                chunk_id TEXT NOT NULL,
                text TEXT NOT NULL,
                source TEXT NOT NULL,
                page INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                char_count INTEGER NOT NULL,
                word_count INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                PRIMARY KEY (collection_name, chunk_id)
            )
            """
        )
        self.conn.commit()

    @property
    def embedder(self) -> SentenceTransformer:
        """Lazy-loads the SentenceTransformer model on first use."""
        if self._embedder is None:
            print(f"[VectorStore] Loading embedding model '{self.embed_model_name}'...")
            self._embedder = SentenceTransformer(self.embed_model_name)
        return self._embedder

    def tokenize_text(self, text: str) -> Tuple[List[str], List[int]]:
        """
        Shows how the embedding model's tokenizer breaks text into subword tokens
        and integer token IDs before creating a vector.
        """
        tokenizer = self.embedder.tokenizer
        encoded = tokenizer(text, add_special_tokens=True)
        token_ids: List[int] = encoded["input_ids"]
        tokens: List[str] = tokenizer.convert_ids_to_tokens(token_ids)
        return tokens, token_ids

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Encodes a list of strings into L2-normalized embedding vectors."""
        if not texts:
            return []
        vectors = self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()

    def count(self) -> int:
        """Returns total stored chunks in the active collection."""
        row = self.conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE collection_name = ?",
            (self.collection_name,),
        ).fetchone()
        return int(row[0]) if row else 0

    def add_chunks(self, chunks: List[TextChunk]) -> int:
        """
        Embeds and stores TextChunks in SQLite atomically.
        Embeddings are computed before modifying SQLite; if any source file
        already exists in the collection, its old chunks are removed and new
        chunks inserted within a single transaction.
        """
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        embeddings = self.embed_texts(texts)

        sources = {c.source for c in chunks}
        rows = [
            (
                self.collection_name,
                c.chunk_id,
                c.text,
                c.source,
                c.page,
                c.chunk_index,
                c.char_count,
                c.word_count,
                np.asarray(vec, dtype=np.float32).tobytes(),
            )
            for c, vec in zip(chunks, embeddings)
        ]

        try:
            for src in sources:
                self.conn.execute(
                    "DELETE FROM chunks WHERE collection_name = ? AND source = ?",
                    (self.collection_name, src),
                )
            self.conn.executemany(
                """
                INSERT OR REPLACE INTO chunks (
                    collection_name, chunk_id, text, source, page,
                    chunk_index, char_count, word_count, embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self.conn.commit()
        except Exception:
            if not self._closed:
                self.conn.rollback()
            raise
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 4,
        source_filter: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """
        Embeds the user's question and retrieves the top-K most similar chunks
        using cosine similarity across stored vectors.
        """
        if source_filter:
            rows = self.conn.execute(
                """
                SELECT chunk_id, text, source, page, chunk_index, embedding
                FROM chunks
                WHERE collection_name = ? AND source = ?
                """,
                (self.collection_name, source_filter),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT chunk_id, text, source, page, chunk_index, embedding
                FROM chunks
                WHERE collection_name = ?
                """,
                (self.collection_name,),
            ).fetchall()

        if not rows:
            return []

        query_vec = np.asarray(self.embed_texts([query])[0], dtype=np.float32)
        matrix = np.vstack([np.frombuffer(r[5], dtype=np.float32) for r in rows])

        # Vectors are already L2-normalized, so dot product == cosine similarity
        similarities = matrix @ query_vec
        n_results = min(max(1, top_k), len(rows))
        top_indices = np.argsort(similarities)[::-1][:n_results]

        retrieved: List[RetrievedChunk] = []
        for idx in top_indices:
            cid, text, src, page, chunk_idx, _ = rows[int(idx)]
            sim = float(similarities[int(idx)])
            retrieved.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=text,
                    source=src,
                    page=int(page),
                    chunk_index=int(chunk_idx),
                    distance=1.0 - sim,
                    similarity=sim,
                )
            )
        return retrieved

    def list_documents(self) -> Dict[str, int]:
        """Returns {filename: chunk_count} for every document stored in the Vector DB."""
        rows = self.conn.execute(
            """
            SELECT source, COUNT(*)
            FROM chunks
            WHERE collection_name = ?
            GROUP BY source
            ORDER BY source ASC
            """,
            (self.collection_name,),
        ).fetchall()
        return {str(src): int(cnt) for src, cnt in rows}

    def remove_document(self, filename: str) -> int:
        """Removes all chunks belonging to a filename and returns how many were removed."""
        cur = self.conn.execute(
            "DELETE FROM chunks WHERE collection_name = ? AND source = ?",
            (self.collection_name, filename),
        )
        self.conn.commit()
        return cur.rowcount

    def clear(self) -> None:
        """Deletes all chunks in the active collection."""
        self.conn.execute(
            "DELETE FROM chunks WHERE collection_name = ?",
            (self.collection_name,),
        )
        self.conn.commit()


if __name__ == "__main__":
    with VectorStore(persist_dir=None, collection_name="vector_demo") as store:
        sentences = [
            "How do I reset my employee badge password?",
            "Steps to recover your office keycard PIN.",
            "The cafeteria serves South Indian filter coffee at 4 PM.",
        ]
        vecs = store.embed_texts(sentences)
        print(f"Embedding model: {store.embed_model_name} | Vector dimensions: {len(vecs[0])}")
        print(f"First 8 numbers of sentence 0: {[round(x, 4) for x in vecs[0][:8]]}\n")
        print(f"Cosine similarity (0 vs 1 - related):   {cosine_similarity(vecs[0], vecs[1]):.4f}")
        print(f"Cosine similarity (0 vs 2 - unrelated): {cosine_similarity(vecs[0], vecs[2]):.4f}")
