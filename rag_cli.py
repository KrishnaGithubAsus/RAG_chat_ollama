"""
rag_cli.py
----------
Interactive Personal Document RAG Chatbot CLI.
Upload PDF or TXT files, inspect tokenization & cosine similarity retrieval,
compare answers With RAG vs Without RAG, and get grounded answers with source citations.
"""

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from rag_pipeline import RAGPipeline


SAVED_CHATS_DIR = Path("saved_chats")


def print_help() -> None:
    print(
        "\nAvailable Commands:\n"
        "  /upload <path>       Load & index a .pdf or .txt file into the Vector DB\n"
        "  /docs                Show all indexed documents and chunk counts\n"
        "  /remove <filename>   Remove a document from the Vector DB\n"
        "  /clear-db            Wipe all chunks from the Vector DB\n"
        "  /inspect <question>  Show query tokens + top retrieved chunks & cosine scores\n"
        "  /compare <question>  Compare LLM answer WITHOUT RAG vs WITH RAG\n"
        "  /topk <n>            Set number of chunks to retrieve (current top_k)\n"
        "  /temp <value>        Set LLM temperature (>= 0.0)\n"
        "  /model <name>        Switch local Ollama model (e.g. llama3.2:1b, qwen2.5:0.5b)\n"
        "  /save [name]         Save Q&A session to saved_chats/\n"
        "  /help                Show this command list\n"
        "  exit | quit          Exit the chatbot\n"
    )


def save_session(history: List[Dict], model: str, filename: str = "") -> Path:
    """Saves Q&A history and source citations to a timestamped JSON file."""
    if filename:
        safe = Path(filename).name
        if not safe or safe in {".", "..", ".json"}:
            raise ValueError("Invalid filename for /save.")
        if not safe.endswith(".json"):
            safe += ".json"
        if not safe or safe in {".", "..", ".json"}:
            raise ValueError("Invalid filename for /save.")
        target = SAVED_CHATS_DIR / safe
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target = SAVED_CHATS_DIR / f"rag_chat_{stamp}.json"

    SAVED_CHATS_DIR.mkdir(parents=True, exist_ok=True)

    payload = {
        "model": model,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "interactions": history,
    }
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def print_sources(sources) -> None:
    """Prints formatted source references and cosine similarity scores."""
    if not sources:
        return
    print("\nSources Referenced:")
    for idx, src in enumerate(sources, start=1):
        snippet = src.text[:140].replace("\n", " ")
        print(
            f"  [Source {idx}] {src.source} | Page {src.page} | Chunk {src.chunk_index} "
            f"| cosine_sim={src.similarity:.3f}"
        )
        print(f"             \"{snippet}...\"")


def run_cli(pipeline: RAGPipeline, initial_docs: List[str]) -> None:
    print(f"\n=== Personal Document RAG Chatbot ({pipeline.llm.model}) ===")
    print(
        f"Chunking: size={pipeline.chunk_size}, overlap={pipeline.chunk_overlap} | "
        f"Retrieval: top_k={pipeline.top_k} | Temp: {pipeline.temperature}"
    )

    for doc_path in initial_docs:
        try:
            res = pipeline.ingest_file(doc_path)
            print(
                f"[Indexed] {res.filename} ({res.file_type.upper()}): "
                f"{res.pages_loaded} page(s), {res.chunks_added} chunks ({res.total_chars} chars)"
            )
        except Exception as err:
            print(f"[Upload Error] {doc_path}: {err}")

    indexed = pipeline.store.list_documents()
    if indexed:
        print("Indexed documents in Vector DB:", ", ".join(f"{k} ({v} chunks)" for k, v in indexed.items()))
    else:
        print("No documents indexed yet. Use: /upload sample_docs/nova_pulse_handbook.pdf")

    print_help()
    session_log: List[Dict] = []

    while True:
        try:
            user_input = input("Ask > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        if user_input.startswith("/"):
            parts = user_input.split(None, 1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd == "/help":
                if arg:
                    print(f"[Usage] {cmd} takes no arguments.\n")
                    continue
                print_help()
                continue

            if cmd == "/upload":
                if not arg:
                    print("[Usage] /upload <path-to-pdf-or-txt>\n")
                    continue
                try:
                    res = pipeline.ingest_file(arg)
                    print(
                        f"[Uploaded & Indexed] {res.filename} ({res.file_type.upper()})\n"
                        f"  Pages extracted: {res.pages_loaded}/{res.total_pages}\n"
                        f"  Chunks stored:   {res.chunks_added} (in Vector DB)\n"
                    )
                except Exception as err:
                    print(f"[Upload Error] {err}\n")
                continue

            if cmd == "/docs":
                if arg:
                    print(f"[Usage] {cmd} takes no arguments.\n")
                    continue
                try:
                    docs = pipeline.store.list_documents()
                    if not docs:
                        print("[Vector DB] No documents currently indexed.\n")
                    else:
                        print("[Vector DB Indexed Documents]")
                        for name, count in docs.items():
                            print(f"  - {name}: {count} chunks")
                        print()
                except Exception as err:
                    print(f"[Error] {err}\n")
                continue

            if cmd == "/remove":
                target = arg.strip('"').strip("'")
                if not target:
                    print("[Usage] /remove <filename.pdf>\n")
                    continue
                try:
                    removed = pipeline.store.remove_document(target)
                    print(f"[Removed] Deleted {removed} chunk(s) for '{target}'.\n")
                except Exception as err:
                    print(f"[Error] {err}\n")
                continue

            if cmd == "/clear-db":
                if arg:
                    print(f"[Usage] {cmd} takes no arguments.\n")
                    continue
                try:
                    pipeline.store.clear()
                    print("[Vector DB] All indexed chunks cleared.\n")
                except Exception as err:
                    print(f"[Error] {err}\n")
                continue

            if cmd == "/topk":
                if not arg:
                    print(f"[Current top_k]: {pipeline.top_k}\n")
                    continue
                try:
                    val = int(arg)
                    if val < 1:
                        raise ValueError
                    pipeline.top_k = val
                    print(f"[Updated top_k]: {pipeline.top_k}\n")
                except ValueError:
                    print("[Error] Provide an integer >= 1, e.g. /topk 4\n")
                continue

            if cmd == "/temp":
                if not arg:
                    print(f"[Current temperature]: {pipeline.temperature}\n")
                    continue
                try:
                    val = float(arg)
                    if not math.isfinite(val) or val < 0:
                        raise ValueError
                    pipeline.temperature = val
                    print(f"[Updated temperature]: {pipeline.temperature}\n")
                except ValueError:
                    print("[Error] Provide a number >= 0.0, e.g. /temp 0.2\n")
                continue

            if cmd == "/model":
                if not arg:
                    print(f"[Current model]: {pipeline.llm.model}\n")
                    continue
                pipeline.llm.model = arg
                print(f"[Switched Ollama model to]: {pipeline.llm.model}\n")
                continue

            if cmd == "/save":
                if not session_log:
                    print("[Nothing to save yet]\n")
                    continue
                try:
                    saved = save_session(session_log, pipeline.llm.model, arg)
                    print(f"[Saved session to {saved}]\n")
                except Exception as err:
                    print(f"[Error] {err}\n")
                continue

            if cmd == "/inspect":
                if not arg:
                    print("[Usage] /inspect <your question>\n")
                    continue
                try:
                    tokens, token_ids = pipeline.store.tokenize_text(arg)
                    vec = pipeline.store.embed_texts([arg])[0]
                    hits = pipeline.retrieve(arg)
                    print("\n=== Retrieval & Tokenization Inspection ===")
                    print(f"Tokens ({len(tokens)}): {tokens}")
                    print(f"Token IDs:        {token_ids}")
                    print(f"Embedding dims:   {len(vec)} | First 6 dims: {[round(v, 4) for v in vec[:6]]}")
                    if not hits:
                        print("No chunks found (Vector DB is empty).\n")
                    else:
                        print_sources(hits)
                        print()
                except Exception as err:
                    print(f"[Error] {err}\n")
                continue

            if cmd == "/compare":
                if not arg:
                    print("[Usage] /compare <your question>\n")
                    continue
                print("\n=== Milestone 2 Comparison: Without RAG vs With RAG ===")
                try:
                    no_rag = pipeline.ask_without_rag(arg)
                    print(f"\n[1] WITHOUT RAG ({pipeline.llm.model} alone):")
                    print(no_rag["answer"])

                    with_rag = pipeline.ask(arg)
                    print(f"\n[2] WITH RAG ({pipeline.llm.model} + Vector DB):")
                    print(with_rag.answer)
                    print_sources(with_rag.sources)
                    print(
                        f"\n[Metrics] prompt_tokens={with_rag.prompt_tokens} | "
                        f"eval_tokens={with_rag.eval_tokens} | time={with_rag.elapsed_sec:.2f}s\n"
                    )
                except Exception as err:
                    print(f"\n[Error] {err}\n")
                continue

            print(f"[Unknown command] '{cmd}'. Type /help for available commands.\n")
            continue

        # Standard RAG Q&A
        try:
            resp = pipeline.ask(user_input)
            print(f"\nAssistant: {resp.answer}")
            print_sources(resp.sources)
            print(
                f"[Metrics] model={resp.model} | prompt_tokens={resp.prompt_tokens} | "
                f"eval_tokens={resp.eval_tokens} | time={resp.elapsed_sec:.2f}s\n"
            )
            session_log.append(
                {
                    "question": resp.question,
                    "answer": resp.answer,
                    "sources": [
                        {
                            "source": s.source,
                            "page": s.page,
                            "chunk_index": s.chunk_index,
                            "similarity": round(s.similarity, 4),
                        }
                        for s in resp.sources
                    ],
                }
            )
        except Exception as err:
            print(f"\n[Error] {err}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Personal Document RAG Chatbot (Local)")
    parser.add_argument(
        "--doc",
        nargs="*",
        default=[],
        help="Optional PDF or TXT file path(s) to index on startup.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="llama3.2:1b",
        help="Ollama model name (default: llama3.2:1b).",
    )
    parser.add_argument(
        "-t",
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature (default: 0.2 for factual RAG).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of top chunks to retrieve per query (default: 4).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=500,
        help="Target maximum characters per chunk (default: 500).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=100,
        help="Overlap characters between consecutive chunks (default: 100).",
    )
    args = parser.parse_args()

    try:
        rag = RAGPipeline(
            model=args.model,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            top_k=args.top_k,
            temperature=args.temperature,
        )
    except (ValueError, OSError) as err:
        print(f"[Startup Error] {err}")
        sys.exit(1)

    try:
        run_cli(rag, args.doc)
    finally:
        rag.store.close()
