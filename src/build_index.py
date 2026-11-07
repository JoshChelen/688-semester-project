"""Embed chunks with all-MiniLM-L6-v2 and build a FAISS IndexFlatIP.

Input:
    data/chunks.jsonl
Outputs:
    index/chunks.faiss     the FAISS index (row i = embedding of chunk_ids[i])
    index/chunk_ids.json   ordered list mapping each index row to its chunk_id
    index/meta.json        model name, sizes, and truncation stats

Run from the project root:
    python src/build_index.py

Why IndexFlatIP: with normalized embeddings, inner product == cosine similarity.
"Flat" means exact brute-force search, which is fine for a few thousand chunks.
"""

import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DATA_DIR = Path("data")
INDEX_DIR = Path("index")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def count_truncated(model, texts):
    """How many texts are longer than the model's input limit (and get cut off).

    The limit counts word pieces including the [CLS] and [SEP] special tokens,
    which is exactly what the tokenizer returns here.
    """
    limit = model.max_seq_length
    lengths = [len(ids) for ids in model.tokenizer(texts)["input_ids"]]
    return sum(n > limit for n in lengths), limit, max(lengths)


def main():
    chunks = read_jsonl(DATA_DIR / "chunks.jsonl")
    texts = [c["text"] for c in chunks]
    chunk_ids = [c["chunk_id"] for c in chunks]
    print(f"Loaded {len(chunks)} chunks")

    model = SentenceTransformer(MODEL_NAME, device="cpu")

    n_truncated, limit, longest = count_truncated(model, texts)
    print(
        f"Chunks over the {limit} word-piece limit: {n_truncated} "
        f"({n_truncated / len(texts):.1%}), longest = {longest} word pieces"
    )

    print("Embedding...")
    embeddings = model.encode(
        texts,
        batch_size=64,
        normalize_embeddings=True,  # unit length, so inner product = cosine
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)  # FAISS requires float32

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    INDEX_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / "chunks.faiss"))
    with open(INDEX_DIR / "chunk_ids.json", "w", encoding="utf-8") as f:
        json.dump(chunk_ids, f)
    meta = {
        "model": MODEL_NAME,
        "dim": int(embeddings.shape[1]),
        "num_chunks": index.ntotal,
        "max_seq_length": limit,
        "chunks_truncated": n_truncated,
        "longest_chunk_word_pieces": longest,
    }
    with open(INDEX_DIR / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))

    # Sanity check: searching with a chunk's own embedding should return that chunk first.
    sample = embeddings[:200]
    _, top = index.search(sample, 1)
    self_hits = int((top[:, 0] == np.arange(len(sample))).sum())
    print(f"Self-retrieval check: {self_hits}/{len(sample)} chunks return themselves at rank 1")


if __name__ == "__main__":
    main()
