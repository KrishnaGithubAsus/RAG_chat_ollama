"""
Black-box acceptance & regression test suite for RAG_chat_local.

Isolation invariant:
- Every test passes persist_dir=None or persist_dir=str(tmp_path / ...) to
  VectorStore / RAGPipeline and monkeypatches rag_cli.SAVED_CHATS_DIR to tmp_path,
  so running pytest never creates vector_db/ or saved_chats/ in the repository root.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sqlite3
import sys
from typing import Dict, List

import numpy as np
from pypdf import PdfWriter
import pytest
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import chunker
import document_loader
import ollama_client
import rag_cli
import rag_pipeline
import vector_store


SAMPLE_DOCS_DIR = PROJECT_ROOT / "sample_docs"
SAMPLE_PDF = SAMPLE_DOCS_DIR / "nova_pulse_handbook.pdf"
SAMPLE_TXT = SAMPLE_DOCS_DIR / "project_helios_notes.txt"


class _FakeTokenizer:
    """Minimal deterministic tokenizer matching SentenceTransformer tokenizer usage."""

    def __call__(self, text: str, add_special_tokens: bool = True) -> Dict[str, List[int]]:
        words = text.lower().split()
        ids = [abs(hash(w)) % 10000 + 10 for w in words]
        if add_special_tokens:
            ids = [101] + ids + [102]
        self._last_tokens = (["[CLS]"] + words + ["[SEP]"]) if add_special_tokens else words
        self._last_ids = ids
        return {"input_ids": ids}

    def convert_ids_to_tokens(self, token_ids: List[int]) -> List[str]:
        if hasattr(self, "_last_ids") and token_ids == self._last_ids:
            return list(self._last_tokens)
        return [f"tok_{tid}" for tid in token_ids]


class FakeEmbedder:
    """
    Lightweight deterministic L2-normalized embedder for fast offline tests.
    Projects lowercase word/char features into a fixed 32-dim normalized vector
    so identical/overlapping texts yield higher cosine similarity than unrelated texts.
    """

    def __init__(self, dim: int = 32):
        self.dim = dim
        self.tokenizer = _FakeTokenizer()

    def encode(
        self,
        texts: List[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = [t.strip(".,!?;:\"'()[]{}") for t in text.lower().split()]
            for tok in tokens:
                if not tok:
                    continue
                bucket = sum((i + 1) * ord(ch) for i, ch in enumerate(tok)) % self.dim
                vecs[row_idx, bucket] += 1.0
            if np.linalg.norm(vecs[row_idx]) == 0.0:
                vecs[row_idx, 0] = 1.0
            if normalize_embeddings:
                norm = float(np.linalg.norm(vecs[row_idx]))
                if norm > 0.0:
                    vecs[row_idx] /= norm
        return vecs


def _attach_fake_embedder(store: vector_store.VectorStore) -> FakeEmbedder:
    fake = FakeEmbedder()
    store._embedder = fake  # type: ignore[assignment]
    return fake


def _make_chunk(
    source: str,
    text: str,
    page: int = 1,
    chunk_index: int = 0,
) -> chunker.TextChunk:
    return chunker.TextChunk(
        chunk_id=f"{source}::p{page}::c{chunk_index}",
        text=text,
        source=source,
        page=page,
        chunk_index=chunk_index,
        char_count=len(text),
        word_count=len(text.split()),
    )


# ---------------------------------------------------------------------------
# 1. document_loader tests
# ---------------------------------------------------------------------------


class TestDocumentLoader:
    def test_load_sample_pdf_three_pages(self):
        pages = document_loader.load_document(str(SAMPLE_PDF))
        assert len(pages) == 3
        assert [p.page for p in pages] == [1, 2, 3]
        assert all(p.total_pages == 3 for p in pages)
        assert all(p.file_type == "pdf" for p in pages)
        assert all(p.source == "nova_pulse_handbook.pdf" for p in pages)
        assert all(len(p.text.strip()) > 0 for p in pages)

    def test_load_sample_txt_one_page(self):
        pages = document_loader.load_document(str(SAMPLE_TXT))
        assert len(pages) == 1
        page = pages[0]
        assert page.page == 1
        assert page.total_pages == 1
        assert page.file_type == "txt"
        assert page.source == "project_helios_notes.txt"
        assert "9472" in page.text

    def test_load_document_strips_quotes_and_whitespace(self, tmp_path: Path):
        txt_file = tmp_path / "quoted_note.txt"
        txt_file.write_text("  Hello   world!\r\n\r\n\r\nSecond line.  ", encoding="utf-8")

        for wrapped in (f'"{txt_file}"', f"'{txt_file}'", f"  {txt_file}  "):
            pages = document_loader.load_document(wrapped)
            assert len(pages) == 1
            assert pages[0].source == "quoted_note.txt"
            assert pages[0].text == "Hello world!\n\nSecond line."

    def test_load_missing_file_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            document_loader.load_document(str(tmp_path / "does_not_exist.txt"))

    def test_load_directory_raises_file_not_found(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            document_loader.load_document(str(tmp_path))

    def test_load_unsupported_extension_raises(self, tmp_path: Path):
        md_file = tmp_path / "notes.md"
        md_file.write_text("# Heading", encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported file type"):
            document_loader.load_document(str(md_file))

    def test_load_empty_txt_raises(self, tmp_path: Path):
        empty_file = tmp_path / "empty.txt"
        empty_file.write_text("   \n\t\n  ", encoding="utf-8")
        with pytest.raises(ValueError, match="empty"):
            document_loader.load_document(str(empty_file))

    def test_load_zero_page_pdf_raises(self, tmp_path: Path):
        pdf_path = tmp_path / "zero_pages.pdf"
        writer = PdfWriter()
        with pdf_path.open("wb") as handle:
            writer.write(handle)

        with pytest.raises(ValueError, match="0 pages"):
            document_loader.load_document(str(pdf_path))

    def test_load_no_text_pdf_raises(self, tmp_path: Path):
        pdf_path = tmp_path / "blank_page.pdf"
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        with pdf_path.open("wb") as handle:
            writer.write(handle)

        with pytest.raises(ValueError, match="No extractable text"):
            document_loader.load_document(str(pdf_path))


# ---------------------------------------------------------------------------
# 2. chunker tests
# ---------------------------------------------------------------------------


class TestChunker:
    def test_single_short_page_produces_one_chunk(self):
        page = document_loader.DocumentPage(
            text="Short standalone paragraph for chunker verification.",
            source="short.txt",
            file_path="short.txt",
            page=1,
            total_pages=1,
            file_type="txt",
        )
        chunks = chunker.chunk_pages([page], chunk_size=500, chunk_overlap=100)
        assert len(chunks) == 1
        ch = chunks[0]
        assert ch.chunk_id == "short.txt::p1::c0"
        assert ch.text == page.text
        assert ch.source == "short.txt"
        assert ch.page == 1
        assert ch.chunk_index == 0
        assert ch.char_count == len(ch.text)
        assert ch.word_count == len(ch.text.split())

    def test_overlapping_chunks_and_deterministic_ids(self):
        sentences = [f"Sentence number {i} explains a distinct detail about local retrieval." for i in range(12)]
        long_text = " ".join(sentences)
        page = document_loader.DocumentPage(
            text=long_text,
            source="guide.pdf",
            file_path="guide.pdf",
            page=2,
            total_pages=5,
            file_type="pdf",
        )
        chunks = chunker.chunk_pages([page], chunk_size=180, chunk_overlap=50)
        assert len(chunks) >= 3

        for idx, ch in enumerate(chunks):
            assert ch.chunk_index == idx
            assert ch.chunk_id == f"guide.pdf::p2::c{idx}"
            assert ch.source == "guide.pdf"
            assert ch.page == 2
            assert ch.char_count == len(ch.text)
            assert ch.word_count == len(ch.text.split())

        # Verify consecutive chunks overlap (tail words of chunk i appear in chunk i+1)
        overlap_found = False
        for prev, nxt in zip(chunks, chunks[1:]):
            tail_words = prev.text.split()[-3:]
            if any(w in nxt.text for w in tail_words):
                overlap_found = True
        assert overlap_found

    def test_multipage_sequence_maintains_global_chunk_index(self):
        pages = [
            document_loader.DocumentPage(
                text="Alpha " * 30,
                source="multi.pdf",
                file_path="multi.pdf",
                page=1,
                total_pages=2,
                file_type="pdf",
            ),
            document_loader.DocumentPage(
                text="Beta " * 30,
                source="multi.pdf",
                file_path="multi.pdf",
                page=2,
                total_pages=2,
                file_type="pdf",
            ),
        ]
        chunks = chunker.chunk_pages(pages, chunk_size=100, chunk_overlap=20)
        assert len(chunks) >= 4
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
        assert any(c.page == 1 for c in chunks)
        assert any(c.page == 2 for c in chunks)
        for c in chunks:
            assert c.chunk_id == f"multi.pdf::p{c.page}::c{c.chunk_index}"

    @pytest.mark.parametrize(
        ("chunk_size", "chunk_overlap"),
        [
            (0, 0),
            (-5, 0),
            (100, -1),
            (100, 100),
            (100, 150),
        ],
    )
    def test_invalid_chunk_parameters_raise(self, chunk_size: int, chunk_overlap: int):
        page = document_loader.DocumentPage(
            text="Some text",
            source="a.txt",
            file_path="a.txt",
            page=1,
            total_pages=1,
            file_type="txt",
        )
        with pytest.raises(ValueError):
            chunker.chunk_pages([page], chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def test_empty_pages_returns_empty_list(self):
        assert chunker.chunk_pages([]) == []


# ---------------------------------------------------------------------------
# 3. vector_store tests
# ---------------------------------------------------------------------------


class TestVectorStore:
    def test_cosine_similarity_math(self):
        assert vector_store.cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)
        assert vector_store.cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
        assert vector_store.cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)
        assert vector_store.cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
        assert vector_store.cosine_similarity([1.0, 2.0], [0.0, 0.0]) == 0.0

    def test_embed_texts_empty_list_does_not_load_embedder(self):
        with vector_store.VectorStore(persist_dir=None) as store:
            assert store.embed_texts([]) == []
            assert store._embedder is None

    def test_sqlite_persistence_and_reload(self, tmp_path: Path):
        db_dir = str(tmp_path / "db")
        c1 = _make_chunk("alpha.txt", "telemetry collector listens on port 9472", page=1, chunk_index=0)
        c2 = _make_chunk("beta.txt", "cafeteria serves filter coffee at 4 pm", page=1, chunk_index=0)

        with vector_store.VectorStore(persist_dir=db_dir, collection_name="col_a") as store1:
            _attach_fake_embedder(store1)
            assert store1.add_chunks([c1, c2]) == 2
            assert store1.count() == 2

        assert (tmp_path / "db" / "vectors.sqlite3").exists()

        with vector_store.VectorStore(persist_dir=db_dir, collection_name="col_a") as store2:
            _attach_fake_embedder(store2)
            assert store2.count() == 2
            assert store2.list_documents() == {"alpha.txt": 1, "beta.txt": 1}
            hits = store2.search("port 9472 telemetry", top_k=1)
            assert len(hits) == 1
            assert hits[0].source == "alpha.txt"

    def test_add_chunks_reingestion_replaces_without_duplicates(self, tmp_path: Path):
        with vector_store.VectorStore(persist_dir=str(tmp_path / "db")) as store:
            _attach_fake_embedder(store)
            old_chunks = [
                _make_chunk("doc_a.txt", "old version chunk zero", chunk_index=0),
                _make_chunk("doc_a.txt", "old version chunk one", chunk_index=1),
                _make_chunk("doc_a.txt", "old version chunk two", chunk_index=2),
            ]
            other_chunk = _make_chunk("doc_b.txt", "other document stays intact", chunk_index=0)
            store.add_chunks(old_chunks + [other_chunk])
            assert store.list_documents() == {"doc_a.txt": 3, "doc_b.txt": 1}

            # Re-ingest doc_a.txt with only 1 chunk
            new_chunk = _make_chunk("doc_a.txt", "fresh updated content", chunk_index=0)
            store.add_chunks([new_chunk])

            assert store.count() == 2
            assert store.list_documents() == {"doc_a.txt": 1, "doc_b.txt": 1}
            hits = store.search("fresh updated content", top_k=2, source_filter="doc_a.txt")
            assert len(hits) == 1
            assert hits[0].text == "fresh updated content"

    def test_add_chunks_atomic_on_embed_failure(self, tmp_path: Path, monkeypatch):
        with vector_store.VectorStore(persist_dir=str(tmp_path / "db")) as store:
            _attach_fake_embedder(store)
            original = [
                _make_chunk("policy.txt", "original policy clause one", chunk_index=0),
                _make_chunk("policy.txt", "original policy clause two", chunk_index=1),
            ]
            store.add_chunks(original)
            assert store.count() == 2

            def failing_embed(texts: List[str]) -> List[List[float]]:
                raise RuntimeError("simulated embedding failure")

            monkeypatch.setattr(store, "embed_texts", failing_embed)
            with pytest.raises(RuntimeError, match="simulated embedding failure"):
                store.add_chunks([_make_chunk("policy.txt", "replacement that fails", chunk_index=0)])

            # Original chunks must still be present in SQLite!
            assert store.count() == 2
            assert store.list_documents() == {"policy.txt": 2}
            rows = store.conn.execute(
                "SELECT text FROM chunks WHERE source = ? ORDER BY chunk_index",
                ("policy.txt",),
            ).fetchall()
            assert [r[0] for r in rows] == [
                "original policy clause one",
                "original policy clause two",
            ]

    def test_search_ordering_topk_filter_and_empty_db(self):
        with vector_store.VectorStore(persist_dir=None) as store:
            _attach_fake_embedder(store)
            assert store.search("anything") == []

            chunks = [
                _make_chunk("a.txt", "quantum physics photon laser", chunk_index=0),
                _make_chunk("a.txt", "daily travel meal allowance reimbursement policy", chunk_index=1),
                _make_chunk("b.txt", "travel meal expense receipt reimbursement", chunk_index=0),
                _make_chunk("b.txt", "banana mango smoothie recipe", chunk_index=1),
            ]
            store.add_chunks(chunks)

            hits = store.search("daily travel meal allowance", top_k=3)
            assert len(hits) == 3
            assert hits[0].similarity >= hits[1].similarity >= hits[2].similarity
            for h in hits:
                assert h.distance == pytest.approx(1.0 - h.similarity, abs=1e-6)
            assert hits[0].source == "a.txt"
            assert hits[0].chunk_index == 1

            filtered = store.search("travel meal", top_k=5, source_filter="b.txt")
            assert len(filtered) == 2
            assert all(h.source == "b.txt" for h in filtered)

    def test_remove_document_list_and_clear(self, tmp_path: Path):
        db_dir = str(tmp_path / "db")
        with (
            vector_store.VectorStore(persist_dir=db_dir, collection_name="c1") as store1,
            vector_store.VectorStore(persist_dir=db_dir, collection_name="c2") as store2,
        ):
            _attach_fake_embedder(store1)
            _attach_fake_embedder(store2)

            store1.add_chunks(
                [
                    _make_chunk("z.txt", "z one", chunk_index=0),
                    _make_chunk("a.txt", "a one", chunk_index=0),
                    _make_chunk("a.txt", "a two", chunk_index=1),
                ]
            )
            store2.add_chunks([_make_chunk("other.txt", "keep me", chunk_index=0)])

            assert list(store1.list_documents().items()) == [("a.txt", 2), ("z.txt", 1)]
            assert store1.remove_document("a.txt") == 2
            assert store1.remove_document("missing.txt") == 0
            assert store1.list_documents() == {"z.txt": 1}

            store1.clear()
            assert store1.count() == 0
            assert store1.list_documents() == {}
            # Other collection remains untouched
            assert store2.count() == 1

    def test_close_idempotent_context_manager_and_post_close_error(self, tmp_path: Path):
        store = vector_store.VectorStore(persist_dir=str(tmp_path / "db"))
        assert store._closed is False
        assert store.conn is not None
        store.close()
        assert store._closed is True
        assert store.conn is not None
        # Idempotent second close
        store.close()
        assert store._closed is True

        with pytest.raises(sqlite3.ProgrammingError):
            store.count()

        with vector_store.VectorStore(persist_dir=str(tmp_path / "db2")) as cm_store:
            assert cm_store._closed is False
        assert cm_store._closed is True
        with pytest.raises(sqlite3.ProgrammingError):
            cm_store.list_documents()

    def test_real_minilm_tokenization_and_embeddings(self):
        with vector_store.VectorStore(persist_dir=None, collection_name="real_model_test") as store:
            tokens, token_ids = store.tokenize_text("SQLite and NumPy power Retrieval-Augmented Generation!")
            assert tokens[0] == "[CLS]"
            assert tokens[-1] == "[SEP]"
            assert len(tokens) == len(token_ids)
            assert all(isinstance(tid, int) for tid in token_ids)

            vecs = store.embed_texts(
                [
                    "How do I reset my employee badge password?",
                    "Steps to recover your office keycard PIN.",
                    "The cafeteria serves South Indian filter coffee at 4 PM.",
                ]
            )
            assert len(vecs) == 3
            assert len(vecs[0]) == 384
            norm = math.sqrt(sum(x * x for x in vecs[0]))
            assert norm == pytest.approx(1.0, abs=1e-4)

            sim_related = vector_store.cosine_similarity(vecs[0], vecs[1])
            sim_unrelated = vector_store.cosine_similarity(vecs[0], vecs[2])
            assert sim_related > sim_unrelated


# ---------------------------------------------------------------------------
# 4. ollama_client tests
# ---------------------------------------------------------------------------


class _FakeHTTPResponse:
    def __init__(self, json_data=None, http_error: Exception | None = None, json_error: Exception | None = None):
        self._json_data = json_data
        self._http_error = http_error
        self._json_error = json_error

    def raise_for_status(self) -> None:
        if self._http_error is not None:
            raise self._http_error

    def json(self):
        if self._json_error is not None:
            raise self._json_error
        return self._json_data


class TestOllamaClient:
    def test_list_models_success(self, monkeypatch):
        def fake_get(url, timeout=10):
            assert url == "http://localhost:11434/api/tags"
            return _FakeHTTPResponse(json_data={"models": [{"name": "llama3.2:1b"}, {"name": "qwen2.5:0.5b"}]})

        monkeypatch.setattr(ollama_client.requests, "get", fake_get)
        client = ollama_client.OllamaClient()
        assert client.list_models() == ["llama3.2:1b", "qwen2.5:0.5b"]

    def test_list_models_connection_error(self, monkeypatch):
        def fake_get(url, timeout=10):
            raise requests.exceptions.ConnectionError("refused")

        monkeypatch.setattr(ollama_client.requests, "get", fake_get)
        client = ollama_client.OllamaClient()
        with pytest.raises(ConnectionError, match="Could not connect to Ollama"):
            client.list_models()

    @pytest.mark.parametrize(
        "exc",
        [
            requests.exceptions.Timeout("timed out"),
            requests.exceptions.RequestException("generic transport error"),
        ],
    )
    def test_list_models_request_exceptions_raise_runtime_error(self, monkeypatch, exc):
        def fake_get(url, timeout=10):
            raise exc

        monkeypatch.setattr(ollama_client.requests, "get", fake_get)
        client = ollama_client.OllamaClient()
        with pytest.raises(RuntimeError):
            client.list_models()

    def test_list_models_http_error_and_invalid_json(self, monkeypatch):
        monkeypatch.setattr(
            ollama_client.requests,
            "get",
            lambda url, timeout=10: _FakeHTTPResponse(http_error=requests.exceptions.HTTPError("500")),
        )
        client = ollama_client.OllamaClient()
        with pytest.raises(RuntimeError):
            client.list_models()

        monkeypatch.setattr(
            ollama_client.requests,
            "get",
            lambda url, timeout=10: _FakeHTTPResponse(json_error=ValueError("bad json")),
        )
        with pytest.raises(RuntimeError):
            client.list_models()

    def test_chat_success_payload(self, monkeypatch):
        captured = {}

        def fake_post(url, json=None, timeout=120):
            captured["url"] = url
            captured["json"] = json
            captured["timeout"] = timeout
            return _FakeHTTPResponse(
                json_data={"message": {"content": "Answer"}, "prompt_eval_count": 10, "eval_count": 5}
            )

        monkeypatch.setattr(ollama_client.requests, "post", fake_post)
        client = ollama_client.OllamaClient(base_url="http://localhost:11434/", model="llama3.2:1b")
        msgs = [{"role": "user", "content": "Hi"}]
        res = client.chat(messages=msgs, temperature=0.3, stream=False)

        assert res["message"]["content"] == "Answer"
        assert captured["url"] == "http://localhost:11434/api/chat"
        assert captured["json"] == {
            "model": "llama3.2:1b",
            "messages": msgs,
            "stream": False,
            "options": {"temperature": 0.3},
        }

    def test_chat_validation_errors(self):
        client = ollama_client.OllamaClient()
        msgs = [{"role": "user", "content": "Hi"}]

        for bad_temp in (-0.1, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                client.chat(messages=msgs, temperature=bad_temp)

        with pytest.raises(ValueError, match="stream"):
            client.chat(messages=msgs, stream=True)

    def test_chat_connection_and_runtime_errors(self, monkeypatch):
        client = ollama_client.OllamaClient()
        msgs = [{"role": "user", "content": "Hi"}]

        def raise_conn(*args, **kwargs):
            raise requests.exceptions.ConnectionError("down")

        monkeypatch.setattr(ollama_client.requests, "post", raise_conn)
        with pytest.raises(ConnectionError):
            client.chat(messages=msgs)

        for exc in (
            requests.exceptions.Timeout("timeout"),
            requests.exceptions.RequestException("transport"),
        ):
            monkeypatch.setattr(ollama_client.requests, "post", lambda *a, e=exc, **kw: (_ for _ in ()).throw(e))
            with pytest.raises(RuntimeError):
                client.chat(messages=msgs)

        monkeypatch.setattr(
            ollama_client.requests,
            "post",
            lambda *a, **kw: _FakeHTTPResponse(http_error=requests.exceptions.HTTPError("404")),
        )
        with pytest.raises(RuntimeError):
            client.chat(messages=msgs)

        monkeypatch.setattr(
            ollama_client.requests,
            "post",
            lambda *a, **kw: _FakeHTTPResponse(json_error=ValueError("not json")),
        )
        with pytest.raises(RuntimeError):
            client.chat(messages=msgs)


# ---------------------------------------------------------------------------
# 5. rag_pipeline tests
# ---------------------------------------------------------------------------


class TestRAGPipeline:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"chunk_size": 0},
            {"chunk_size": -10},
            {"chunk_size": 100, "chunk_overlap": -1},
            {"chunk_size": 100, "chunk_overlap": 100},
            {"chunk_size": 100, "chunk_overlap": 120},
            {"top_k": 0},
            {"top_k": -2},
            {"temperature": -0.1},
            {"temperature": float("nan")},
            {"temperature": float("inf")},
            {"temperature": float("-inf")},
        ],
    )
    def test_init_validation(self, kwargs):
        with pytest.raises(ValueError):
            rag_pipeline.RAGPipeline(persist_dir=None, **kwargs)

    def test_ask_empty_db_returns_helpful_message_without_calling_llm(self, monkeypatch):
        pipeline = rag_pipeline.RAGPipeline(persist_dir=None)
        try:
            _attach_fake_embedder(pipeline.store)

            def should_not_run(*args, **kwargs):
                raise AssertionError("LLM should not be called on empty DB")

            monkeypatch.setattr(pipeline.llm, "chat", should_not_run)
            resp = pipeline.ask("What is the meal allowance?")
            assert "No documents are indexed yet" in resp.answer
            assert resp.sources == []
            assert resp.prompt_tokens == 0
            assert resp.eval_tokens == 0
        finally:
            pipeline.store.close()

    def test_ingest_and_ask_formats_context_and_returns_stats(self, tmp_path: Path, monkeypatch):
        pipeline = rag_pipeline.RAGPipeline(persist_dir=str(tmp_path / "db"), chunk_size=250, chunk_overlap=40, top_k=2)
        try:
            _attach_fake_embedder(pipeline.store)
            ingest = pipeline.ingest_file(str(SAMPLE_TXT))
            assert ingest.filename == "project_helios_notes.txt"
            assert ingest.file_type == "txt"
            assert ingest.pages_loaded == 1
            assert ingest.chunks_added >= 1

            captured_messages = {}

            def fake_chat(messages, temperature=0.2, stream=False):
                captured_messages["messages"] = messages
                captured_messages["temperature"] = temperature
                return {
                    "message": {"content": "  Telemetry runs on port 9472 [Source 1].  "},
                    "prompt_eval_count": 123,
                    "eval_count": 18,
                }

            monkeypatch.setattr(pipeline.llm, "chat", fake_chat)
            resp = pipeline.ask("What port does telemetry collector use?")

            assert resp.answer == "Telemetry runs on port 9472 [Source 1]."
            assert resp.prompt_tokens == 123
            assert resp.eval_tokens == 18
            assert resp.elapsed_sec >= 0.0
            assert len(resp.sources) >= 1
            assert captured_messages["messages"][0]["role"] == "system"
            assert captured_messages["messages"][0]["content"] == rag_pipeline.RAG_SYSTEM_PROMPT
            assert "[Source 1: project_helios_notes.txt, Page 1," in captured_messages["messages"][1]["content"]
        finally:
            pipeline.store.close()

    @pytest.mark.parametrize(
        "bad_payload",
        [
            "not a dict",
            ["list_instead_of_dict"],
            {},
            {"message": None},
            {"message": {}},
            {"message": {"content": 42}},
        ],
    )
    def test_malformed_llm_response_raises_runtime_error(self, monkeypatch, bad_payload):
        pipeline = rag_pipeline.RAGPipeline(persist_dir=None)
        try:
            _attach_fake_embedder(pipeline.store)
            pipeline.store.add_chunks([_make_chunk("doc.txt", "sample text for retrieval")])

            monkeypatch.setattr(pipeline.llm, "chat", lambda *a, **kw: bad_payload)
            with pytest.raises(RuntimeError, match="Unexpected response format"):
                pipeline.ask("sample?")
            with pytest.raises(RuntimeError, match="Unexpected response format"):
                pipeline.ask_without_rag("sample?")
        finally:
            pipeline.store.close()

    def test_ask_without_rag_success(self, monkeypatch):
        pipeline = rag_pipeline.RAGPipeline(persist_dir=None, temperature=0.15)
        try:
            captured = {}

            def fake_chat(messages, temperature=0.2, stream=False):
                captured["messages"] = messages
                captured["temperature"] = temperature
                return {
                    "message": {"content": "  I do not know.  "},
                    "prompt_eval_count": 40,
                    "eval_count": 8,
                }

            monkeypatch.setattr(pipeline.llm, "chat", fake_chat)
            res = pipeline.ask_without_rag("What is the Helios port?")
            assert res["answer"] == "I do not know."
            assert res["prompt_tokens"] == 40
            assert res["eval_tokens"] == 8
            assert res["elapsed_sec"] >= 0.0
            assert captured["messages"][0]["content"] == rag_pipeline.NO_RAG_SYSTEM_PROMPT
            assert captured["temperature"] == 0.15
        finally:
            pipeline.store.close()


# ---------------------------------------------------------------------------
# 6. rag_cli tests
# ---------------------------------------------------------------------------


def _run_cli_script(monkeypatch, pipeline: rag_pipeline.RAGPipeline, commands: List[str], initial_docs=None):
    it = iter(commands)
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(it))
    rag_cli.run_cli(pipeline, initial_docs or [])


class TestRAGCLI:
    def test_save_session_valid_and_invalid_names(self, tmp_path: Path, monkeypatch):
        chats_dir = tmp_path / "saved_chats"
        monkeypatch.setattr(rag_cli, "SAVED_CHATS_DIR", chats_dir)

        history = [{"question": "Q?", "answer": "A.", "sources": []}]
        out = rag_cli.save_session(history, "llama3.2:1b", "demo_session")
        assert out == chats_dir / "demo_session.json"
        assert out.exists()
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["model"] == "llama3.2:1b"
        assert data["interactions"] == history

        auto_out = rag_cli.save_session(history, "llama3.2:1b", "")
        assert auto_out.parent == chats_dir
        assert auto_out.name.startswith("rag_chat_") and auto_out.suffix == ".json"

        for bad_name in (".", "..", ".json", "/"):
            with pytest.raises(ValueError, match="Invalid filename"):
                rag_cli.save_session(history, "llama3.2:1b", bad_name)

    def test_slash_command_boundaries_and_no_arg_warnings(self, tmp_path: Path, monkeypatch, capsys):
        monkeypatch.setattr(rag_cli, "SAVED_CHATS_DIR", tmp_path / "saved_chats")
        pipeline = rag_pipeline.RAGPipeline(persist_dir=str(tmp_path / "db"))
        try:
            _attach_fake_embedder(pipeline.store)
            ingest_calls: List[str] = []
            ask_calls: List[str] = []

            orig_ingest = pipeline.ingest_file
            monkeypatch.setattr(pipeline, "ingest_file", lambda p: (ingest_calls.append(p), orig_ingest(p))[1])
            monkeypatch.setattr(pipeline, "ask", lambda q: (ask_calls.append(q), None)[1])

            _run_cli_script(
                monkeypatch,
                pipeline,
                [
                    "/uploadfoo",
                    "/unknown",
                    "/docs extra",
                    "/help extra",
                    "/clear-db extra",
                    "exit",
                ],
            )
            out = capsys.readouterr().out
            assert ingest_calls == []
            assert ask_calls == []
            assert "[Unknown command] '/uploadfoo'" in out
            assert "[Unknown command] '/unknown'" in out
            assert "[Usage] /docs takes no arguments." in out
            assert "[Usage] /help takes no arguments." in out
            assert "[Usage] /clear-db takes no arguments." in out
            assert "Goodbye!" in out
        finally:
            pipeline.store.close()

    def test_cli_settings_and_db_commands(self, tmp_path: Path, monkeypatch, capsys):
        monkeypatch.setattr(rag_cli, "SAVED_CHATS_DIR", tmp_path / "saved_chats")
        pipeline = rag_pipeline.RAGPipeline(persist_dir=str(tmp_path / "db"))
        try:
            _attach_fake_embedder(pipeline.store)

            _run_cli_script(
                monkeypatch,
                pipeline,
                [
                    "/topk",
                    "/topk 2",
                    "/topk 0",
                    "/topk abc",
                    "/temp",
                    "/temp 0.5",
                    "/temp -1",
                    "/temp nan",
                    "/temp inf",
                    "/temp -inf",
                    "/model",
                    "/model qwen2.5:0.5b",
                    f"/upload {SAMPLE_TXT}",
                    "/docs",
                    "/remove project_helios_notes.txt",
                    "/docs",
                    f"/upload {SAMPLE_TXT}",
                    "/clear-db",
                    "/docs",
                    "exit",
                ],
            )
            out = capsys.readouterr().out
            assert pipeline.top_k == 2
            assert pipeline.temperature == 0.5
            assert pipeline.llm.model == "qwen2.5:0.5b"
            assert "[Current top_k]: 4" in out
            assert "[Updated top_k]: 2" in out
            assert "[Error] Provide an integer >= 1" in out
            assert "[Current temperature]: 0.2" in out
            assert "[Updated temperature]: 0.5" in out
            assert out.count("[Error] Provide a number >= 0.0") >= 4
            assert "[Uploaded & Indexed] project_helios_notes.txt" in out
            assert "project_helios_notes.txt: " in out
            assert "[Removed] Deleted" in out
            assert "[Vector DB] All indexed chunks cleared." in out
            assert "[Vector DB] No documents currently indexed." in out
        finally:
            pipeline.store.close()

    def test_cli_inspect_compare_qa_and_save_workflow(self, tmp_path: Path, monkeypatch, capsys):
        chats_dir = tmp_path / "saved_chats"
        monkeypatch.setattr(rag_cli, "SAVED_CHATS_DIR", chats_dir)
        pipeline = rag_pipeline.RAGPipeline(persist_dir=str(tmp_path / "db"))
        try:
            _attach_fake_embedder(pipeline.store)

            def fake_chat(messages, temperature=0.2, stream=False):
                sys_prompt = messages[0]["content"]
                if sys_prompt == rag_pipeline.NO_RAG_SYSTEM_PROMPT:
                    return {"message": {"content": "No RAG answer"}, "prompt_eval_count": 10, "eval_count": 4}
                return {"message": {"content": "Port 9472 [Source 1]"}, "prompt_eval_count": 50, "eval_count": 7}

            monkeypatch.setattr(pipeline.llm, "chat", fake_chat)

            _run_cli_script(
                monkeypatch,
                pipeline,
                [
                    "/save",  # nothing to save yet
                    f"/upload {SAMPLE_TXT}",
                    "/inspect",
                    "/inspect telemetry port",
                    "/compare",
                    "/compare telemetry port",
                    "What port does Project Helios use?",
                    "/save ..",
                    "/save .",
                    "/save .json",
                    "/save cli_test_chat",
                    "exit",
                ],
            )
            out = capsys.readouterr().out
            assert "[Nothing to save yet]" in out
            assert "[Usage] /inspect <your question>" in out
            assert "=== Retrieval & Tokenization Inspection ===" in out
            assert "[Usage] /compare <your question>" in out
            assert "=== Milestone 2 Comparison: Without RAG vs With RAG ===" in out
            assert "[1] WITHOUT RAG" in out
            assert "[2] WITH RAG" in out
            assert "Assistant: Port 9472 [Source 1]" in out
            assert out.count("[Error] Invalid filename for /save.") == 3
            saved_file = chats_dir / "cli_test_chat.json"
            assert saved_file.exists()
            payload = json.loads(saved_file.read_text(encoding="utf-8"))
            assert len(payload["interactions"]) == 1
            assert payload["interactions"][0]["question"] == "What port does Project Helios use?"
            assert payload["interactions"][0]["answer"] == "Port 9472 [Source 1]"
        finally:
            pipeline.store.close()
