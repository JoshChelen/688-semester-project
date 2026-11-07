"""Sample 100 questions each from NQ, HotpotQA bridge, and HotpotQA comparison (seed 42).

Outputs:
    data/questions.jsonl         the 300 sampled questions (gold_chunk_ids is filled in later by chunk.py)
    data/raw/hotpot_contexts.jsonl   the 10 paragraphs + gold titles for each HotpotQA question
    data/raw/nq_docs.jsonl           the Wikipedia tokens + long-answer candidates for each NQ question

The raw files exist so chunk.py can work offline instead of re-downloading / re-streaming.

Run from the project root:
    python src/load_data.py
"""

import json
import random
from collections import Counter
from pathlib import Path

from datasets import load_dataset

SEED = 42
N_PER_GROUP = 100

NQ_NAME = "google-research-datasets/natural_questions"

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"

# NQ stores yes/no answers as a ClassLabel: 0 = NO, 1 = YES, -1 = NONE (no yes/no answer).
NQ_YES_NO = {0: "no", 1: "yes"}


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- HotpotQA

def load_hotpot():
    """Return (questions, raw_contexts) for 100 bridge + 100 comparison questions."""
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")

    questions, contexts = [], []
    for group in ["bridge", "comparison"]:
        # Pick row indices of this type, then sample. Sorting first makes the sample
        # depend only on the seed, not on any ordering quirk.
        indices = sorted(i for i, t in enumerate(ds["type"]) if t == group)
        rng = random.Random(SEED)
        sampled = rng.sample(indices, N_PER_GROUP)

        for i in sampled:
            ex = ds[i]
            qid = f"hotpot_{ex['id']}"
            answer = ex["answer"]
            answer_type = "yes_no" if answer.lower() in ("yes", "no") else "short"

            # supporting_facts has one entry per supporting *sentence*, so a title
            # can repeat. dict.fromkeys dedupes while keeping order.
            gold_titles = list(dict.fromkeys(ex["supporting_facts"]["title"]))

            questions.append({
                "question_id": qid,
                "group": group,
                "question": ex["question"],
                "answers": [answer],
                "answer_type": answer_type,
                "gold_chunk_ids": [],
            })
            contexts.append({
                "question_id": qid,
                "titles": ex["context"]["title"],
                "sentences": ex["context"]["sentences"],
                "gold_titles": gold_titles,
            })
    return questions, contexts


# ---------------------------------------------------------------- Natural Questions

def nq_has_short_answer(annotations):
    """Keep an example if any annotator gave a short answer or a YES/NO answer."""
    has_short = any(len(sa["text"]) > 0 for sa in annotations["short_answers"])
    has_yes_no = any(y != -1 for y in annotations["yes_no_answer"])
    return has_short or has_yes_no


def nq_answers(annotations):
    """Return (answers, answer_type) from all annotations.

    If any annotator gave short-answer spans, we use those (all of them, deduped),
    since EM/F1 later can count a match against any valid answer.
    Otherwise it's a yes/no question and we take the majority vote.
    """
    short = []
    for sa in annotations["short_answers"]:
        short.extend(sa["text"])
    short = list(dict.fromkeys(short))
    if short:
        return short, "short"

    votes = Counter(NQ_YES_NO[y] for y in annotations["yes_no_answer"] if y != -1)
    return [votes.most_common(1)[0][0]], "yes_no"


def find_eligible_nq_ids():
    """Pass 1: scan ALL of NQ validation and return the IDs that pass the filter.

    We only download the "id" and "annotations" columns here, skipping the huge
    Wikipedia pages, so this scan is ~10x faster than streaming full examples.
    """
    ds = load_dataset(NQ_NAME, split="validation", streaming=True, columns=["id", "annotations"])
    eligible, n_seen = [], 0
    for ex in ds:
        n_seen += 1
        if nq_has_short_answer(ex["annotations"]):
            eligible.append(ex["id"])
        if n_seen % 1000 == 0:
            print(f"  pass 1: scanned {n_seen}, {len(eligible)} eligible so far")
    print(f"  pass 1: scanned {n_seen} NQ examples, {len(eligible)} passed the filter")
    return eligible


def fetch_nq_examples(wanted_ids):
    """Pass 2: stream full examples and keep only the ones we sampled.

    Stops as soon as all of them are found. Returns them in the order of wanted_ids.
    """
    ds = load_dataset(NQ_NAME, split="validation", streaming=True)
    wanted = set(wanted_ids)
    found, n_seen = {}, 0
    for ex in ds:
        n_seen += 1
        if ex["id"] in wanted:
            found[ex["id"]] = slim_nq_example(ex)
            if len(found) % 10 == 0:
                print(f"  pass 2: found {len(found)}/{len(wanted)} ({n_seen} streamed)")
            if len(found) == len(wanted):
                break
    return [found[i] for i in wanted_ids]


def load_nq():
    """Return (questions, raw_docs) for 100 NQ questions sampled from all of NQ validation.

    Keeping full Wikipedia pages for every eligible example (~4k) would use several GB
    of memory, so we do two passes: find the eligible IDs, sample 100, then fetch just those.
    """
    eligible = find_eligible_nq_ids()
    rng = random.Random(SEED)
    sampled_ids = rng.sample(eligible, N_PER_GROUP)
    sampled = fetch_nq_examples(sampled_ids)

    questions, docs = [], []
    for ex in sampled:
        qid = f"nq_{ex['id']}"
        questions.append({
            "question_id": qid,
            "group": "nq",
            "question": ex["question"],
            "answers": ex["answers"],
            "answer_type": ex["answer_type"],
            "gold_chunk_ids": [],
        })
        docs.append({
            "question_id": qid,
            "title": ex["title"],
            "tokens": ex["tokens"],
            "is_html": ex["is_html"],
            "candidates": ex["candidates"],
            "gold_candidate_indices": ex["gold_candidate_indices"],
        })
    return questions, docs


def slim_nq_example(ex):
    """Keep only the fields we need for chunking and grading.

    We drop the raw HTML and byte offsets; chunk.py works from tokens + is_html.
    """
    ann = ex["annotations"]
    answers, answer_type = nq_answers(ann)

    # Which long-answer candidate(s) the annotators picked (-1 means none).
    gold = sorted({la["candidate_index"] for la in ann["long_answer"] if la["candidate_index"] != -1})

    cands = ex["long_answer_candidates"]
    return {
        "id": ex["id"],
        "question": ex["question"]["text"],
        "answers": answers,
        "answer_type": answer_type,
        "title": ex["document"]["title"],
        "tokens": ex["document"]["tokens"]["token"],
        "is_html": ex["document"]["tokens"]["is_html"],
        "candidates": {
            "start_token": cands["start_token"],
            "end_token": cands["end_token"],
            "top_level": cands["top_level"],
        },
        "gold_candidate_indices": gold,
    }


# ---------------------------------------------------------------- main

def main():
    print("Loading HotpotQA...")
    hp_questions, hp_contexts = load_hotpot()

    print("Streaming Natural Questions...")
    nq_questions, nq_docs = load_nq()

    questions = nq_questions + hp_questions
    write_jsonl(DATA_DIR / "questions.jsonl", questions)
    write_jsonl(RAW_DIR / "hotpot_contexts.jsonl", hp_contexts)
    write_jsonl(RAW_DIR / "nq_docs.jsonl", nq_docs)

    # Quick summary so we can eyeball that the sample looks right.
    print(f"\nWrote {len(questions)} questions to {DATA_DIR / 'questions.jsonl'}")
    counts = Counter((q["group"], q["answer_type"]) for q in questions)
    for (group, atype), n in sorted(counts.items()):
        print(f"  {group:<11} {atype:<7} {n}")
    no_gold = sum(1 for d in nq_docs if not d["gold_candidate_indices"])
    print(f"  NQ questions with no annotated long-answer candidate: {no_gold}")


if __name__ == "__main__":
    main()
