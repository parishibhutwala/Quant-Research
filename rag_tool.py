"""
WHAT IT DOES:
1. Reads PDF papers from data/papers/
2. Splits them into overlapping chunks (500-800 tokens each)
3. Embeds each chunk using a local sentence-transformers model
4. Stores chunks + embeddings in a Chroma vector database on disk
5. Given a query, retrieves the most relevant chunks

WHY LOCAL EMBEDDINGS:
We use sentence-transformers instead of an API-based embedding
model so there are no additional API costs or rate limits.
The model downloads once (~90MB) and runs entirely on your machine.

The embedding model we use:
"all-MiniLM-L6-v2" — small, fast, good quality for semantic search.
It's the most commonly used model for this kind of task.
"""

import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__),"..")))
import config

from pypdf import PdfReader
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

print(" [rag_tool] loading embedding model (first time may download ~90MB)...")
_embedder = SentenceTransformer("all-MiniLM-L6-v2")
print(" [rag_tool] embedding model ready")

_chroma_client = None
_collection = None

def _get_collection():
    global _chroma_client, _collection
    if _collection is not None:
        return _collection
    os.makedirs(config.VECTOR_DB_DIR, exist_ok=True)
    _chroma_client = chromadb.PersistentClient(path=config.VECTOR_DB_DIR)
    _collection = _chroma_client.get_or_create_collection(
        name="quant_papers",
        metadata={"description": "Quantitative finance research papers"}
    )
    return _collection

def _extract_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text and len(text.strip()) > 50:
            pages.append(text.strip())
    return "\n\n".join(pages)

def _chunk_text(text: str, chunk_size: int = 600, overlap: int = 100) -> list:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if len(chunk.strip()) > 50:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def index_papers(papers_dir: str = None) -> int:
    if papers_dir is None:
        papers_dir = config.PAPERS_DIR
    collection = _get_collection()

    existing_count = collection.count()
    if existing_count > 0:
        print(f" [rag_tool] collection already has {existing_count} chunks - skipping re-index")
        print(f" [rag_tool] delete data/vector_db/ to force a fresh index")
        return existing_count
    
    pdf_files = [f for f in os.listdir(papers_dir) if f.endswith(".pdf")]
    if not pdf_files:
        print(f" [rag_tool] WARNING: no PDF files found in {papers_dir}")
        return 0
    total_chunks = 0
    for pdf_file in sorted(pdf_files):
        pdf_path = os.path.join(papers_dir, pdf_file)
        print(f" [rag_tool] indexing: {pdf_file}")
        try:
            text = _extract_text_from_pdf(pdf_path)
            chunks = _chunk_text(text)
            if not chunks:
                print(f" WARNING: no text extracted from {pdf_file}, skipping")
                continue
            embeddings = _embedder.encode(chunks).tolist()
            ids = [f"{pdf_file}_chunk_{i}" for i in range(len(chunks))]
            metadatas = [
                {
                    "source": pdf_file,
                    "chunk_index": i,
                    "total_chunks": len(chunks)
                }
                for i in range(len(chunks))
            ]
            batch_size = 100
            for i in range(0, len(chunks), batch_size):
                batch_end = min(i + batch_size, len(chunks))
                collection.add(
                    ids=ids[i:batch_end],
                    embeddings=embeddings[i:batch_end],
                    documents=chunks[i:batch_end],
                    metadatas=metadatas[i:batch_end],
                )
            print(f" indexed {len(chunks)} chunks")
            total_chunks += len(chunks)
        except Exception as e:
            print(f" ERROR indexing {pdf_file}: {e}")
            continue
    print(f"\n [rag_tool] total chunks indexed: {total_chunks}")
    return total_chunks

def retrieve(query: str, n_results: int = 4) -> str:
    collection = _get_collection()
    if collection.count == 0:
        return (
            "[RAG] Vector store is empty. "
            "Run scripts/build_rag.py first to index the papers."
        )
    query_embedding = _embedder.encode([query]).tolist()
    actual_count = collection.count()
    if actual_count == 0:
        return "[RAG] No chunks in store — run scripts/build_rag.py first."
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(n_results, actual_count),
        include=["documents", "metadatas", "distances"],
    )
    if not results["documents"] or not results["documents"][0]:
        return "[RAG] No relevant chunks found for this query."
    excerpts=[]
    for doc, meta, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        source = meta.get("source","unknown")
        relevance = round(1 - distance, 3) if distance <= 1 else round(1 / (1 + distance), 3)
        excerpts.append(
            f"[Source: {source} | relevance: {relevance}]\n{doc[:600]}..."
        )
    return "\n\n---\n\n".join(excerpts)

if __name__ == "__main__":
    print("Testing rag_tool.py...\n")

    print("1. Checking vector store...")
    col = _get_collection()
    count = col.count()
    print(f"   chunks in store: {count}")

    if count == 0:
        print("\n   Store is empty — run scripts/build_rag.py first")
        print("   Running index_papers() now as a test...\n")
        total = index_papers()
        print(f"\n   Indexed {total} chunks")
        count = col.count()

    print(f"\n2. Retrieving chunks for a test query...")
    test_query = "momentum strategy performance in different volatility regimes"
    result = retrieve(test_query, n_results=3)
    print(f"\nRetrieved context:\n{result[:800]}...")

    assert count > 0, "Expected chunks in the vector store"
    assert len(result) > 50, "Expected non-empty retrieval result"

    print("\nrag_tool.py works correctly.")