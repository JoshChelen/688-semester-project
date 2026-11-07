"""retrieve(query, k) over the FAISS index. Shared by both RAG systems.

Usage:
    from src.retriever import retrieve
    hits = retrieve("who took over for batman when his back was broken", k=5)
    for h in hits:
        print(h["rank"], round(h["score"], 3), h["title"])

Each hit is the chunk dict from data/chunks.jsonl plus two extra keys:
    "score"  cosine similarity to the query (higher = more similar)
    "rank"   1-based position in the results

Try it from the command line (run from the project root):
    python src/retriever.py "your question here"
"""

import json
import sys
from functools import lru_cache
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

# Paths are relative to this file, so it works from the project root *and* from notebooks/.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = PROJECT_ROOT / "index"
CHUNKS_PATH = PROJECT_ROOT / "data" / "chunks.jsonl"


@lru_cache(maxsize=1)
def _load():
    """Load the model, index, and chunks once, on first use.

    lru_cache means later calls reuse the same objects instead of reloading
    (loading the model takes a few seconds; a query takes milliseconds).
    """
    meta = json.loads((INDEX_DIR / "meta.json").read_text(encoding="utf-8"))
    model = SentenceTransformer(meta["model"], device="cpu")
    index = faiss.read_index(str(INDEX_DIR / "chunks.faiss"))
    chunk_ids = json.loads((INDEX_DIR / "chunk_ids.json").read_text(encoding="utf-8"))

    with open(CHUNKS_PATH, encoding="utf-8") as f:
        chunks_by_id = {c["chunk_id"]: c for c in map(json.loads, f)}

    # Catch a stale index (e.g. chunk.py was re-run but build_index.py wasn't).
    if index.ntotal != len(chunk_ids) or set(chunk_ids) != set(chunks_by_id):
        raise RuntimeError("index/ doesn't match data/chunks.jsonl -- re-run src/build_index.py")

    return model, index, chunk_ids, chunks_by_id


def retrieve(query: str, k: int = 5) -> list[dict]:
    """Return the top-k chunks for `query`, most similar first."""
    model, index, chunk_ids, chunks_by_id = _load()

    # Embed the query the same way the chunks were embedded (normalized),
    # so the inner-product scores are cosine similarities.
    query_vec = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)
    scores, rows = index.search(query_vec.astype("float32"), k)

    hits = []
    for rank, (score, row) in enumerate(zip(scores[0], rows[0]), start=1):
        if row == -1:  # FAISS pads with -1 if k > number of chunks
            continue
        chunk = dict(chunks_by_id[chunk_ids[row]])  # copy, so callers can't modify the corpus
        chunk["score"] = float(score)
        chunk["rank"] = rank
        hits.append(chunk)
    return hits


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "who took over for batman when his back was broken"
    print(f"Query: {query}\n")
    for hit in retrieve(query, k=5):
        preview = hit["text"].split("\n", 1)[1][:120]
        print(f"{hit['rank']}. [{hit['score']:.3f}] {hit['title']} ({hit['source']})")
        print(f"   {preview}...")
