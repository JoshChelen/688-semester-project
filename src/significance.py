"""Are the differences between systems real, or could they be luck? Paired significance tests.

Run from the project root:
    python src/significance.py

"Paired" means we compare two systems on the SAME questions, question by question,
which is much more sensitive than comparing two overall averages.

Two tests:
  - Exact Match (right/wrong per question): McNemar's exact test. It only looks at the
    questions where the two systems disagree. If system A won 20 of those and B won 8,
    how likely is a split that lopsided if both were equally good (a fair coin flip each)?
  - F1 (a score from 0 to 1 per question): paired bootstrap. Resample the questions with
    replacement 10,000 times and see how often the average difference flips sign.
    This also gives a 95% confidence interval for the difference.

A p-value below 0.05 is the usual bar for "probably not luck".
Writes the table to results/significance.txt as well as printing it.
"""

import random
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import read_jsonl, score_results

PROJECT_ROOT = Path(__file__).resolve().parent.parent
N_BOOTSTRAP = 10_000
SEED = 42

COMPARISONS = [  # (system A, system B): is A better than B?
    ("multi_hop_rag", "classic_rag"),
    ("multi_hop_rag", "classic_rag_k10"),
    ("classic_rag", "no_retrieval"),
]
GROUPS = ["nq", "bridge", "comparison", "all"]


def mcnemar_exact(a_only, b_only):
    """Two-sided exact McNemar p-value from the two disagreement counts."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    # Probability of a split at least this lopsided, if each disagreement were a coin flip.
    tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap(diffs, rng):
    """Mean difference, 95% confidence interval, and two-sided p-value."""
    n = len(diffs)
    means = []
    for _ in range(N_BOOTSTRAP):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    observed = sum(diffs) / n
    low, high = means[int(0.025 * N_BOOTSTRAP)], means[int(0.975 * N_BOOTSTRAP) - 1]
    # How often does the resampled difference land on the other side of zero?
    flipped = sum(m <= 0 for m in means) if observed > 0 else sum(m >= 0 for m in means)
    p = min(1.0, 2 * flipped / N_BOOTSTRAP)
    return observed, low, high, p


def main():
    questions = {q["question_id"]: q for q in read_jsonl(PROJECT_ROOT / "data" / "questions.jsonl")}
    parent_of = {c["chunk_id"]: c["parent_id"] for c in read_jsonl(PROJECT_ROOT / "data" / "chunks.jsonl")}

    def scored(name):
        rows = score_results(read_jsonl(PROJECT_ROOT / "results" / f"{name}.jsonl"), questions, parent_of)
        return {r["question_id"]: r for r in rows}

    rng = random.Random(SEED)
    lines = []
    header = (f"{'A vs B':<34} {'group':<11} {'EM A':>5} {'EM B':>5} {'A only':>6} {'B only':>6} "
              f"{'EM p':>7}   {'F1 diff':>7} {'95% CI':>17} {'F1 p':>7}")
    lines += [header, "-" * len(header)]

    for a_name, b_name in COMPARISONS:
        a, b = scored(a_name), scored(b_name)
        for group in GROUPS:
            ids = [qid for qid, q in questions.items() if group == "all" or q["group"] == group]
            a_only = sum(1 for q in ids if a[q]["em"] == 1 and b[q]["em"] == 0)
            b_only = sum(1 for q in ids if a[q]["em"] == 0 and b[q]["em"] == 1)
            em_a = sum(a[q]["em"] for q in ids) / len(ids)
            em_b = sum(b[q]["em"] for q in ids) / len(ids)
            p_em = mcnemar_exact(a_only, b_only)

            diff, low, high, p_f1 = paired_bootstrap([a[q]["f1"] - b[q]["f1"] for q in ids], rng)
            star = lambda p: "*" if p < 0.05 else " "
            lines.append(
                f"{a_name + ' vs ' + b_name:<34} {group:<11} {em_a:>5.2f} {em_b:>5.2f} {a_only:>6} {b_only:>6} "
                f"{p_em:>6.3f}{star(p_em)}   {diff:>+7.3f} [{low:>+6.3f}, {high:>+6.3f}] {p_f1:>6.3f}{star(p_f1)}"
            )
        lines.append("")

    lines.append("A only / B only = questions where only that system got an exact match.")
    lines.append("* = p < 0.05. EM p: McNemar exact test. F1 p and 95% CI: paired bootstrap, "
                 f"{N_BOOTSTRAP:,} resamples, seed {SEED}.")
    text = "\n".join(lines)
    print(text)
    (PROJECT_ROOT / "results" / "significance.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
