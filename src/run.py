"""Run one QA system over the questions and save its answers.

Usage (from the project root):
    python src/run.py no_retrieval --limit 3    # quick test: 3 questions per group -> results/no_retrieval_test.jsonl
    python src/run.py no_retrieval              # all 300 -> results/no_retrieval.jsonl

A full run appends one line per question as it goes. If it stops partway (network
error, Ctrl+C), running the same command again skips questions already answered,
so you never pay twice. Delete the results file to start over (e.g. after changing a prompt).
"""

import argparse
import json
import sys
from pathlib import Path

from systems import SYSTEMS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_PATH = PROJECT_ROOT / "data" / "questions.jsonl"
RESULTS_DIR = PROJECT_ROOT / "results"


def load_questions(limit_per_group=None):
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]
    if limit_per_group is None:
        return questions
    # Take the first N of each group, so a small test still covers all three.
    picked, counts = [], {}
    for q in questions:
        if counts.get(q["group"], 0) < limit_per_group:
            picked.append(q)
            counts[q["group"]] = counts.get(q["group"], 0) + 1
    return picked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("system", choices=sorted(SYSTEMS))
    parser.add_argument("--limit", type=int, help="test run: only N questions per group")
    args = parser.parse_args()

    # Windows consoles default to an old encoding that can't print characters like "č";
    # without this, printing a progress line crashes the run.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    system = SYSTEMS[args.system]
    questions = load_questions(args.limit)

    RESULTS_DIR.mkdir(exist_ok=True)
    if args.limit:
        out_path = RESULTS_DIR / f"{args.system}_test.jsonl"
        out_path.unlink(missing_ok=True)  # test runs always start fresh
    else:
        out_path = RESULTS_DIR / f"{args.system}.jsonl"

    done = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(line)["question_id"] for line in f}
    todo = [q for q in questions if q["question_id"] not in done]
    print(f"{args.system}: {len(todo)} to answer ({len(done)} already done) -> {out_path}")

    with open(out_path, "a", encoding="utf-8") as out:
        for i, q in enumerate(todo, start=1):
            row = system(q)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()  # save each answer immediately, so a crash loses nothing

            flag = "" if row["stop_reasons"] == ["end_turn"] * row["llm_calls"] else f"  [stop: {row['stop_reasons']}]"
            print(f"[{i}/{len(todo)}] {q['group']:<10} {q['question'][:60]!r} -> {row['prediction']!r}"
                  f"  (gold: {q['answers'][0]!r}){flag}")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
