"""Chunk the source text for the sampled questions, split long chunks, and deduplicate.

Inputs (written by load_data.py):
    data/questions.jsonl
    data/raw/hotpot_contexts.jsonl
    data/raw/nq_docs.jsonl

Outputs:
    data/chunks.jsonl       the shared retrieval corpus
    data/questions.jsonl    rewritten with gold_chunk_ids filled in
    data/chunk_stats.json   counts used by the midterm demo notebook

Run from the project root:
    python src/chunk.py

Pipeline:
    1. Turn every source into "paragraphs" (HotpotQA paragraph / NQ top-level candidate).
    2. Deduplicate paragraphs by a hash of (title, text), merging their question lists.
    3. Split any paragraph over MAX_WORDS into roughly equal sub-chunks.
"""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"

# MiniLM truncates at 256 word pieces, and one word is ~1.3 word pieces on average,
# so ~200 words keeps nearly every chunk under the limit.
MAX_WORDS = 200

# NQ candidates shorter than this are mostly navigation junk or empty table cells.
MIN_NQ_WORDS = 10


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def paragraph_id(title, body):
    """Stable ID from the content, so the same paragraph always gets the same ID."""
    return hashlib.sha1(f"{title}\n{body}".encode("utf-8")).hexdigest()[:12]


def make_paragraph(source, title, body, question_id, is_gold):
    return {
        "source": source,
        "title": title,
        "body": body,
        "question_id": question_id,
        "is_gold": is_gold,
    }


# ---------------------------------------------------------------- step 1: paragraphs

def hotpot_paragraphs(contexts):
    """Each of the 10 context paragraphs becomes one paragraph."""
    paragraphs = []
    for ctx in contexts:
        gold = set(ctx["gold_titles"])
        for title, sentences in zip(ctx["titles"], ctx["sentences"]):
            # Sentences after the first already start with a space, so join with "".
            body = "".join(sentences).strip()
            paragraphs.append(
                make_paragraph("hotpotqa", title, body, ctx["question_id"], title in gold)
            )
    return paragraphs


def containing_top_level(cands, idx):
    """Map a candidate to the top-level candidate it sits inside (itself if top-level).

    11 of our NQ gold answers are nested candidates (e.g. a list inside a section).
    Since we only chunk top-level candidates, the gold chunk is the one containing it.
    """
    if cands["top_level"][idx]:
        return idx
    start, end = cands["start_token"][idx], cands["end_token"][idx]
    for i, top in enumerate(cands["top_level"]):
        if top and cands["start_token"][i] <= start and end <= cands["end_token"][i]:
            return i
    raise ValueError(f"No top-level candidate contains candidate {idx}")


def nq_paragraphs(docs, stats):
    """Each top-level long-answer candidate with >= MIN_NQ_WORDS words becomes one paragraph."""
    paragraphs = []
    for doc in docs:
        cands = doc["candidates"]
        gold = {containing_top_level(cands, g) for g in doc["gold_candidate_indices"]}

        for i, top in enumerate(cands["top_level"]):
            if not top:
                continue
            stats["nq_top_level_candidates"] += 1

            start, end = cands["start_token"][i], cands["end_token"][i]
            words = [
                tok
                for tok, is_html in zip(doc["tokens"][start:end], doc["is_html"][start:end])
                if not is_html
            ]
            is_gold = i in gold
            # Never drop a gold candidate, even if it's short.
            if len(words) < MIN_NQ_WORDS and not is_gold:
                stats["nq_dropped_short"] += 1
                continue

            paragraphs.append(
                make_paragraph("nq", doc["title"], " ".join(words), doc["question_id"], is_gold)
            )
    return paragraphs


# ---------------------------------------------------------------- step 2: dedupe

def dedupe(paragraphs):
    """Merge identical (title, body) paragraphs, keeping every question they belong to."""
    merged = {}
    for p in paragraphs:
        pid = paragraph_id(p["title"], p["body"])
        if pid not in merged:
            merged[pid] = {
                "parent_id": pid,
                "source": p["source"],
                "title": p["title"],
                "body": p["body"],
                "question_ids": [],
                "gold_for": [],
            }
        m = merged[pid]
        if p["question_id"] not in m["question_ids"]:
            m["question_ids"].append(p["question_id"])
        if p["is_gold"] and p["question_id"] not in m["gold_for"]:
            m["gold_for"].append(p["question_id"])
    return list(merged.values())


# ---------------------------------------------------------------- step 3: split

def split_words(words, max_words):
    """Split into the fewest pieces of <= max_words, with sizes as equal as possible.

    E.g. 210 words -> two pieces of 105, instead of 200 + a 10-word scrap.
    """
    n_pieces = math.ceil(len(words) / max_words)
    size = math.ceil(len(words) / n_pieces)
    return [words[i:i + size] for i in range(0, len(words), size)]


def to_chunks(paragraphs, stats):
    chunks = []
    for p in paragraphs:
        pieces = split_words(p["body"].split(), MAX_WORDS)
        if len(pieces) > 1:
            stats["paragraphs_split"][p["source"]] += 1

        for k, piece in enumerate(pieces):
            # A split piece keeps the title prefix so it still makes sense on its own.
            chunks.append({
                "chunk_id": f"{p['parent_id']}_{k}",
                "parent_id": p["parent_id"],
                "title": p["title"],
                "text": f"Title: {p['title']}\n{' '.join(piece)}",
                "source": p["source"],
                "question_ids": p["question_ids"],
                "gold_for": p["gold_for"],
            })
    return chunks


# ---------------------------------------------------------------- main

def main():
    questions = read_jsonl(DATA_DIR / "questions.jsonl")
    hp_contexts = read_jsonl(RAW_DIR / "hotpot_contexts.jsonl")
    nq_docs = read_jsonl(RAW_DIR / "nq_docs.jsonl")

    stats = {
        "nq_top_level_candidates": 0,
        "nq_dropped_short": 0,
        "paragraphs_split": Counter(),
    }

    hp = hotpot_paragraphs(hp_contexts)
    nq = nq_paragraphs(nq_docs, stats)
    paragraphs = dedupe(hp + nq)
    chunks = to_chunks(paragraphs, stats)

    # Fill gold_chunk_ids on each question from the chunks' gold_for lists.
    gold_by_question = {q["question_id"]: [] for q in questions}
    for c in chunks:
        for qid in c["gold_for"]:
            gold_by_question[qid].append(c["chunk_id"])
    for q in questions:
        q["gold_chunk_ids"] = gold_by_question[q["question_id"]]

    write_jsonl(DATA_DIR / "chunks.jsonl", chunks)
    write_jsonl(DATA_DIR / "questions.jsonl", questions)

    # ---- stats
    def count(items, source):
        return sum(1 for x in items if x["source"] == source)

    summary = {
        "hotpotqa": {
            "paragraphs_before_dedupe": len(hp),
            "paragraphs_after_dedupe": count(paragraphs, "hotpotqa"),
            "paragraphs_split": stats["paragraphs_split"]["hotpotqa"],
            "chunks": count(chunks, "hotpotqa"),
        },
        "nq": {
            "top_level_candidates": stats["nq_top_level_candidates"],
            "dropped_under_min_words": stats["nq_dropped_short"],
            "paragraphs_before_dedupe": len(nq),
            "paragraphs_after_dedupe": count(paragraphs, "nq"),
            "paragraphs_split": stats["paragraphs_split"]["nq"],
            "chunks": count(chunks, "nq"),
        },
        "total_chunks": len(chunks),
        "max_words": MAX_WORDS,
        "min_nq_words": MIN_NQ_WORDS,
    }
    with open(DATA_DIR / "chunk_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))

    # ---- sanity checks: every question should have gold chunks, and every
    # HotpotQA question should have exactly 2 distinct gold paragraphs.
    no_gold = [q["question_id"] for q in questions if not q["gold_chunk_ids"]]
    parent_of = {c["chunk_id"]: c["parent_id"] for c in chunks}
    bad_hotpot = [
        q["question_id"]
        for q in questions
        if q["group"] != "nq" and len({parent_of[c] for c in q["gold_chunk_ids"]}) != 2
    ]
    print(f"\nQuestions with no gold chunk: {len(no_gold)}")
    print(f"HotpotQA questions without exactly 2 gold paragraphs: {len(bad_hotpot)}")


if __name__ == "__main__":
    main()
