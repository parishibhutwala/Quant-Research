"""
ONE-TIME SCRIPT — run this once to index your PDF papers into
the Chroma vector store.

After running this, the vector store persists to data/vector_db/
and you never need to run this again unless you:
  - Add new papers to data/papers/
  - Want to rebuild from scratch (delete data/vector_db/ first)

Usage:
    python scripts/build_rag.py
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import config
from tools.rag_tool import index_papers, retrieve

print("="*60)
print("RAG CORPUS BUILDER")
print("="*60)

pdf_files = [f for f in os.listdir(config.PAPERS_DIR) if f.endswith(".pdf")]
print(f"\nFound {len(pdf_files)} PDF files in {config.PAPERS_DIR}:")
for f in sorted(pdf_files):
    size_kb = os.path.getsize(os.path.join(config.PAPERS_DIR, f)) // 1024
    print(f"  {f} ({size_kb} KB)")

if not pdf_files:
    print("\nERROR: No PDFs found. Download papers to data/papers/ first.")
    sys.exit(1)

print(f"\nIndexing papers...")
total = index_papers()

print(f"\n{'='*60}")
print(f"INDEXING COMPLETE — {total} chunks stored")
print(f"{'='*60}")

print("\nRunning a quick retrieval test...")
test_result = retrieve("momentum strategy returns volatility", n_results=2)
print(f"\nTest query result (first 400 chars):\n{test_result[:400]}...")

print("\nVector store is ready. Agent 1 will now use real RAG retrieval.")