"""Grade system answers with Exact Match and token-level F1 (SQuAD-style).

Usage (from the project root, after running a system):
    python src/evaluate.py                  # summarize every results/*.jsonl file
    python src/evaluate.py no_retrieval     # summarize one system

Each results/<system>.jsonl line is one answered question:
    {"question_id": ..., "prediction": ..., "retrieved_chunk_ids": [...],
     "input_tokens": ..., "output_tokens": ..., "latency_s": ..., "llm_calls": ...}
"""

import json
import re
import string
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


# ---------------------------------------------------------------- SQuAD-style scoring

def normalize_answer(text):
    """Lowercase, drop punctuation and the articles a/an/the, collapse whitespace.

    This is the standard SQuAD normalization, so "The Beatles." and "beatles" match.
    """
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction, gold):
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1_score(prediction, gold):
    """Word-overlap F1 between prediction and one gold answer.

    precision = shared words / words in prediction
    recall    = shared words / words in gold
    """
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)

    shared = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if shared == 0:
        return 0.0
    precision = shared / len(pred_tokens)
    recall = shared / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def best_scores(prediction, golds):
    """NQ questions can have several valid answers; score against the best-matching one."""
    em = max(exact_match(prediction, g) for g in golds)
    f1 = max(f1_score(prediction, g) for g in golds)
    return em, f1


# ---------------------------------------------------------------- retrieval scoring

def gold_recall(question, retrieved_ids, parent_of):
    """Fraction of the question's gold paragraphs that were retrieved (None if no retrieval).

    Counted by paragraph (parent_id), so finding any piece of a split paragraph counts.
    HotpotQA has 2 gold paragraphs, so this is 0, 0.5, or 1.
    For NQ, finding any one gold paragraph counts as 1 (several are often equally valid).
    """
    if retrieved_ids is None:
        return None
    gold = {parent_of[c] for c in question["gold_chunk_ids"]}
    got = {parent_of[c] for c in retrieved_ids if c in parent_of}
    if question["group"] == "nq":
        return float(len(gold & got) > 0)
    return len(gold & got) / len(gold)


# ---------------------------------------------------------------- summarizing a results file

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def score_results(results, questions_by_id, parent_of):
    """Attach em / f1 / recall to each result row."""
    rows = []
    for r in results:
        q = questions_by_id[r["question_id"]]
        em, f1 = best_scores(r["prediction"], q["answers"])
        rows.append({
            **r,
            "group": q["group"],
            "answer_type": q["answer_type"],
            "em": em,
            "f1": f1,
            "recall": gold_recall(q, r.get("retrieved_chunk_ids"), parent_of),
        })
    return rows


def summarize(rows, key):
    """Average metrics for each value of `key` (e.g. group), plus an 'all' row."""
    buckets = {}
    for r in rows:
        buckets.setdefault(r[key], []).append(r)
    buckets["all"] = rows

    def mean(values):
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else None

    table = {}
    for name, rs in buckets.items():
        table[name] = {
            "n": len(rs),
            "em": mean(r["em"] for r in rs),
            "f1": mean(r["f1"] for r in rs),
            "recall": mean(r["recall"] for r in rs),
            "tokens": mean(r["input_tokens"] + r["output_tokens"] for r in rs),
            "latency_s": mean(r["latency_s"] for r in rs),
            "llm_calls": mean(r["llm_calls"] for r in rs),
        }
    return table


def print_table(title, table):
    print(f"\n{title}")
    print(f"  {'':<12} {'n':>4} {'EM':>6} {'F1':>6} {'recall':>7} {'tokens':>8} {'sec':>6} {'calls':>6}")
    for name, m in table.items():
        recall = f"{m['recall']:.3f}" if m["recall"] is not None else "-"
        print(
            f"  {name:<12} {m['n']:>4} {m['em']:>6.3f} {m['f1']:>6.3f} {recall:>7} "
            f"{m['tokens']:>8.0f} {m['latency_s']:>6.2f} {m['llm_calls']:>6.1f}"
        )


def main():
    questions_by_id = {q["question_id"]: q for q in read_jsonl(DATA_DIR / "questions.jsonl")}
    parent_of = {c["chunk_id"]: c["parent_id"] for c in read_jsonl(DATA_DIR / "chunks.jsonl")}

    names = sys.argv[1:] or sorted(p.stem for p in RESULTS_DIR.glob("*.jsonl"))
    for name in names:
        rows = score_results(read_jsonl(RESULTS_DIR / f"{name}.jsonl"), questions_by_id, parent_of)
        print(f"\n===== {name} ({len(rows)} questions) =====")
        print_table("By group", summarize(rows, "group"))
        print_table("By answer type", summarize(rows, "answer_type"))


if __name__ == "__main__":
    main()
