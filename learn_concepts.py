"""
learn_concepts.py
-----------------
Interactive Concept Lab for Mini-project 2 (Personal Document RAG Chatbot).
Run this script to see all 7 core RAG concepts executed live on your machine:
  1. Tokenization
  2. Chunking
  3. Embeddings
  4. Cosine similarity
  5. Vector DB (SQLite + NumPy)
  6. Retrieval
  7. RAG (Without RAG vs With RAG)
"""

from chunker import chunk_pages
from document_loader import DocumentPage
from rag_pipeline import RAGPipeline
from vector_store import cosine_similarity


def banner(step_num: int, title: str) -> None:
    print("\n" + "=" * 68)
    print(f"CONCEPT {step_num}: {title}")
    print("=" * 68)


def run_concept_lab() -> None:
    pipeline = RAGPipeline(
        model="llama3.2:1b",
        persist_dir=None,  # In-memory SQLite Vector DB for this lab so nothing touches disk
        chunk_size=140,
        chunk_overlap=35,
        top_k=2,
        temperature=0.1,
    )
    store = pipeline.store
    try:
        # 1. TOKENIZATION
        banner(1, "Tokenization (How text becomes tokens)")
        sample_text = "SQLite and NumPy power Retrieval-Augmented Generation!"
        tokens, token_ids = store.tokenize_text(sample_text)
        print(f"Input text : {sample_text}")
        print(f"Tokens ({len(tokens)}): {tokens}")
        print(f"Token IDs  : {token_ids}")
        print("Notice how words split into subwords (e.g. 'sql' + '##ite', 'nu' + '##mp' + '##y') and [CLS]/[SEP] wrap the sequence.")

        # 2. CHUNKING
        banner(2, "Chunking (Why documents are split into overlapping pieces)")
        doc_text = (
            "NovaPulse Engineering Onboarding Guide. "
            "Every new developer receives a hardware stipend of $1,850 during week one. "
            "VPN access requires the YubiKey hardware token issued by IT Security on Floor 4. "
            "Production deployments are frozen every Friday after 2:00 PM IST unless approved by the Release Captain."
        )
        page = DocumentPage(
            text=doc_text,
            source="onboarding_demo.txt",
            file_path="onboarding_demo.txt",
            page=1,
            total_pages=1,
            file_type="txt",
        )
        chunks = chunk_pages([page], chunk_size=140, chunk_overlap=35)
        print(f"Original length: {len(doc_text)} chars -> Split into {len(chunks)} chunks (size=140, overlap=35):\n")
        for ch in chunks:
            print(f"  [{ch.chunk_id}] ({ch.char_count} chars): {ch.text}")

        # 3. EMBEDDINGS
        banner(3, "Embeddings (Text converted into dense semantic vectors)")
        s_query = "My notebook battery drains very quickly"
        s_related = "Laptop power runs out fast"
        s_unrelated = "The office coffee machine is on the third floor"
        vecs = store.embed_texts([s_query, s_related, s_unrelated])
        print(f"Model: {store.embed_model_name} | Vector dimension: {len(vecs[0])}")
        print(f"First 8 values for '{s_query}':")
        print(f"  {[round(x, 4) for x in vecs[0][:8]]}")

        # 4. COSINE SIMILARITY
        banner(4, "Cosine Similarity (Measuring semantic closeness by angle)")
        sim_related = cosine_similarity(vecs[0], vecs[1])
        sim_unrelated = cosine_similarity(vecs[0], vecs[2])
        print(f"Query    : '{s_query}'")
        print(f"Related  : '{s_related}' -> cosine_sim = {sim_related:.4f}")
        print(f"Unrelated: '{s_unrelated}' -> cosine_sim = {sim_unrelated:.4f}")
        print("Notice: 'notebook/battery/drains' and 'laptop/power/runs out' share ZERO key words, yet score high!")

        # 5 & 6. VECTOR DB + RETRIEVAL
        banner(5, "Vector DB & Retrieval (Storing vectors & querying top-K)")
        added = store.add_chunks(chunks)
        print(f"Stored {added} chunks in Vector DB collection '{store.collection_name}'.")
        question = "How much is the new developer hardware stipend?"
        hits = store.search(question, top_k=2)
        print(f"Question: '{question}'\nTop {len(hits)} retrieved chunks:")
        for idx, h in enumerate(hits, start=1):
            print(f"  #{idx} [{h.source} p.{h.page} c.{h.chunk_index}] similarity={h.similarity:.4f} (distance={h.distance:.4f})")
            print(f"      {h.text}")

        # 7. RAG (GROUNDING LLM RESPONSES)
        banner(7, "RAG (Without RAG vs With RAG on a private fact)")
        try:
            no_rag = pipeline.ask_without_rag(question)
            print(f"[Without RAG] {no_rag['answer']}\n")
            with_rag = pipeline.ask(question)
            print(f"[With RAG]    {with_rag.answer}")
            for i, s in enumerate(with_rag.sources, start=1):
                print(f"  -> [Source {i}] {s.source}, Page {s.page}, Chunk {s.chunk_index} (sim={s.similarity:.3f})")
        except Exception as err:
            print(f"[Ollama skipped/unavailable] {err}")
    finally:
        store.close()


if __name__ == "__main__":
    run_concept_lab()
