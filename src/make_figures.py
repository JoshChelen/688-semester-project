"""Make the poster figures from the saved results.

Run from the project root:
    python src/make_figures.py

Writes PNG (300 dpi, for printing) and SVG (scales cleanly in PowerPoint) to figures/:
    results.png / .svg           Exact Match and gold-paragraph recall by question type
    pipeline.png / .svg          how the corpus, index, and three systems fit together
    multihop_example.png / .svg  one bridge question: Classic RAG vs. Multi-Hop RAG
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import read_jsonl, score_results, summarize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = PROJECT_ROOT / "figures"

# ---------------------------------------------------------------- style
# Colors: a colorblind-validated categorical order, one color per system (the same
# color for a system in every figure), plus neutral inks for all text.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"          # primary text
INK_2 = "#52514e"        # secondary text
MUTED = "#898781"        # axis labels
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BOX_EDGE = "#d6d5ce"
GOOD = "#0ca30c"         # status: correct (always paired with a check mark + word)
CRITICAL = "#d03b3b"     # status: wrong (always paired with an x mark + word)

SYSTEMS = [  # (results file, label, color) in bar order
    ("no_retrieval", "No Retrieval", "#eda100"),
    ("classic_rag", "Classic RAG (k=5)", "#1baf7a"),
    ("classic_rag_k10", "Classic RAG (k=10)", "#eb6834"),
    ("multi_hop_rag", "Multi-Hop RAG", "#2a78d6"),
]
COLOR = {name: color for name, _, color in SYSTEMS}

GROUPS = [("nq", "NQ\n(single-hop)"), ("bridge", "HotpotQA\nbridge"),
          ("comparison", "HotpotQA\ncomparison"), ("all", "All 300\nquestions")]

plt.rcParams.update({
    "font.family": ["Segoe UI", "Segoe UI Symbol", "DejaVu Sans"],
    "font.size": 12,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": MUTED,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


def save(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"wrote figures/{name}.png and .svg")


# ---------------------------------------------------------------- figure 1: results

def load_tables():
    questions = {q["question_id"]: q for q in read_jsonl(PROJECT_ROOT / "data" / "questions.jsonl")}
    parent_of = {c["chunk_id"]: c["parent_id"] for c in read_jsonl(PROJECT_ROOT / "data" / "chunks.jsonl")}
    tables = {}
    for name, _, _ in SYSTEMS:
        rows = score_results(read_jsonl(PROJECT_ROOT / "results" / f"{name}.jsonl"), questions, parent_of)
        tables[name] = summarize(rows, "group")
    return tables


def rounded_bar(ax, x, width, height, color, radius_px=5):
    """A bar with rounded top corners and a square base (sits flat on the baseline)."""
    if height <= 0:
        return
    # Convert the corner radius from pixels to data units on each axis.
    to_px = ax.transData.transform
    px_per_x = abs(to_px((1, 0))[0] - to_px((0, 0))[0])
    px_per_y = abs(to_px((0, 1))[1] - to_px((0, 0))[1])
    rx = min(radius_px / px_per_x, width / 2)
    ry = rx * px_per_x / px_per_y
    ax.add_patch(FancyBboxPatch(
        (x, 0), width, height, boxstyle=f"round,pad=0,rounding_size={rx}",
        mutation_aspect=ry / rx, facecolor=color, edgecolor="none", zorder=3,
    ))
    # Square off the bottom corners.
    ax.add_patch(Rectangle((x, 0), width, min(height, ry), facecolor=color, edgecolor="none", zorder=3))


def bar_panel(ax, tables, metric, systems, title):
    n = len(systems)
    bar_w, gap = 0.17, 0.025
    group_w = n * bar_w + (n - 1) * gap
    ax.set_xlim(-0.6, len(GROUPS) - 0.4)
    ax.set_ylim(0, 1.08)

    # Recessive frame: hairline gridlines, baseline only.
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels([label for _, label in GROUPS])
    ax.axvline(len(GROUPS) - 1.5, color=GRID, linewidth=1, zorder=0)  # sets "All" apart
    ax.set_title(title, loc="left", fontsize=15, fontweight="semibold", color=INK, pad=14)

    ax.figure.canvas.draw()  # finalize layout so pixel sizes are right for rounded corners
    for gi, (group, _) in enumerate(GROUPS):
        left = gi - group_w / 2
        for si, name in enumerate(systems):
            value = tables[name][group][metric]
            x = left + si * (bar_w + gap)
            rounded_bar(ax, x, bar_w, value, COLOR[name])
            ax.text(x + bar_w / 2, value + 0.015, f"{value * 100:.0f}", ha="center", va="bottom",
                    fontsize=10, color=INK_2, zorder=4)


def figure_results(tables):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.12})
    all_systems = [name for name, _, _ in SYSTEMS]
    bar_panel(ax1, tables, "em", all_systems, "Exact Match (% of answers exactly right)")
    bar_panel(ax2, tables, "recall", all_systems[1:],
              "Gold-paragraph recall (% of gold paragraphs retrieved)")

    handles = [Rectangle((0, 0), 1, 1, facecolor=color) for _, _, color in SYSTEMS]
    fig.legend(handles, [label for _, label, _ in SYSTEMS], loc="upper center", ncol=4,
               frameon=False, bbox_to_anchor=(0.5, 1.07), fontsize=12, handlelength=1.2,
               handleheight=1.0, columnspacing=2.0, labelcolor=INK)
    fig.text(0.99, -0.04, "No Retrieval does not search, so it has no recall. "
             "Values are percentages; 300 questions, 100 per group.",
             ha="right", fontsize=10, color=MUTED)
    save(fig, "results")


# ---------------------------------------------------------------- diagram helpers

def box(ax, x, y, w, h, title, body="", accent=None, title_size=13, body_size=10.5, fill="#ffffff"):
    """A rounded box with a bold title and smaller body text, centered."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor=fill, edgecolor=BOX_EDGE, linewidth=1.2, zorder=2))
    if accent:  # a colored strip on the left edge carries the system's identity color
        ax.add_patch(FancyBboxPatch((x, y), 1.1, h, boxstyle="round,pad=0,rounding_size=0.5",
                                    facecolor=accent, edgecolor="none", zorder=3))
    cx = x + w / 2 + (0.5 if accent else 0)
    if body:
        ax.text(cx, y + h - 2.2, title, ha="center", va="top", fontsize=title_size,
                fontweight="semibold", color=INK, zorder=4)
        ax.text(cx, y + h - 2.2 - title_size * 0.33, body, ha="center", va="top",
                fontsize=body_size, color=INK_2, linespacing=1.45, zorder=4)
    else:
        ax.text(cx, y + h / 2, title, ha="center", va="center", fontsize=title_size,
                fontweight="semibold", color=INK, zorder=4)


def arrow(ax, start, end, label=None, label_offset=(0, 0), color=MUTED, rad=0.0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>,head_length=6,head_width=3.5",
                                 connectionstyle=f"arc3,rad={rad}", color=color,
                                 linewidth=1.6, shrinkA=2, shrinkB=2, zorder=1))
    if label:
        mx = (start[0] + end[0]) / 2 + label_offset[0]
        my = (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=10, color=INK_2,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5), zorder=5)


def blank_canvas(width_in, height_in, xmax=100, ymax=60):
    fig, ax = plt.subplots(figsize=(width_in, height_in))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def section_label(ax, x, y, text):
    ax.text(x, y, text, ha="left", va="center", fontsize=11, fontweight="semibold", color=MUTED)


# ---------------------------------------------------------------- figure 2: pipeline

def figure_pipeline():
    fig, ax = blank_canvas(13, 8.6, ymax=69)

    # Row 1: building the search index (the midterm work).
    # The method only: no experiment-specific numbers (those belong in the Experimental Study).
    section_label(ax, 1, 67, "1.  BUILD THE SEARCH INDEX")
    box(ax, 1, 50, 29, 14, "Questions + documents",
        "a set of questions and\nthe documents that\ncan answer them")
    box(ax, 35.5, 50, 29, 14, "Paragraph chunks",
        "split documents into paragraphs,\nremove duplicates,\nsplit paragraphs that are too long")
    box(ax, 70, 50, 29, 14, "Search index",
        "embed each chunk as a vector\n(MiniLM) and index the\nvectors for search (FAISS)")
    arrow(ax, (30, 57), (35.5, 57))
    arrow(ax, (64.5, 57), (70, 57))

    # Row 2: the three systems.
    section_label(ax, 1, 44, "2.  ANSWER EACH QUESTION THREE WAYS")
    box(ax, 1, 17, 29, 23, "No Retrieval",
        "the language model\nanswers from its\nown knowledge", accent=COLOR["no_retrieval"])
    box(ax, 35.5, 17, 29, 23, "Classic RAG",
        "search once with\nthe question\n→ top passages\n→ language model answers",
        accent=COLOR["classic_rag"])
    box(ax, 70, 17, 29, 23, "Multi-Hop RAG",
        "search the question → the model\nreads the passages and writes a\nsub-question naming what it found\n→ search again (up to 4 searches)\n→ answers from all passages",
        accent=COLOR["multi_hop_rag"])
    # The index feeds both RAG systems through the same search function.
    arrow(ax, (84.5, 50), (84.5, 40.2), "search", label_offset=(0, 0.4))
    arrow(ax, (78, 50), (55, 40.2), "search", label_offset=(-1, 0.6), rad=0.12)

    # Row 3: evaluation.
    box(ax, 1, 3, 98, 9, "Evaluate each answer against the gold set:   Exact Match  ·  F1  ·  gold-paragraph recall  ·  cost",
        title_size=13, fill="#f4f3ef")
    for cx in (15.5, 50, 84.5):
        arrow(ax, (cx, 17), (cx, 12.2))
    ax.text(50, 0.6, "All three systems share the same language model, search index, and answer instructions.",
            ha="center", va="center", fontsize=10.5, color=MUTED)
    save(fig, "pipeline")


# ---------------------------------------------------------------- figure 3: multi-hop example

def answer_box(ax, x, y, w, h, text, correct, accent):
    """A final-answer box: the answer, then a correct/wrong marker (icon + word, never color alone)."""
    box(ax, x, y, w, h, "", accent=accent)
    cx = x + w / 2 + 0.5
    ax.text(cx, y + h * 0.66, text, ha="center", va="center", fontsize=13,
            fontweight="semibold", color=INK, zorder=4)
    icon, word, color = ("✓", "correct", GOOD) if correct else ("✗", "wrong", CRITICAL)
    start = cx - (3.7 if correct else 3.1)
    ax.text(start, y + h * 0.28, icon, ha="left", va="center", fontsize=16, color=color,
            fontweight="bold", zorder=4)
    ax.text(start + 2.6, y + h * 0.28, word, ha="left", va="center", fontsize=12, color=INK_2, zorder=4)


def figure_multihop_example():
    fig, ax = blank_canvas(13, 8.4, ymax=68)

    box(ax, 1, 56, 98, 11, "“At what theater is the composer and lyricist for the musical Big Fish a residential artist?”",
        "HotpotQA bridge question  ·  gold answer: Ars Nova Theater", title_size=13.5, fill="#f4f3ef")

    # Left: Classic RAG, one search.
    section_label(ax, 1, 52, "CLASSIC RAG  (one search)")
    box(ax, 1, 35, 40, 14, "Search 1: the question as written",
        "finds the Big Fish article\n(“music and lyrics by Andrew Lippa”)\nbut not Lippa's own article",
        accent=COLOR["classic_rag"])
    arrow(ax, (21, 35), (21, 13.2), "no second search:\nHaiku guesses from\nthese passages",
          label_offset=(0, 0))
    answer_box(ax, 1, 1, 40, 12, "Answer: “Ensemble Studio Theatre”", correct=False,
               accent=COLOR["classic_rag"])

    # Right: Multi-Hop RAG, two searches.
    section_label(ax, 47, 52, "MULTI-HOP RAG  (search, read, search again)")
    box(ax, 47, 35, 52, 14, "Search 1: the question as written",
        "same passages as Classic RAG\nlearns: composer & lyricist = Andrew Lippa",
        accent=COLOR["multi_hop_rag"])
    arrow(ax, (73, 35), (73, 31.7))
    box(ax, 47, 17.5, 52, 14, "Search 2: “Where is Andrew Lippa a residential artist?”",
        "the sub-question names the hidden entity,\nso this search finds Lippa's article:\n“resident artist at the Ars Nova Theater”",
        accent=COLOR["multi_hop_rag"])
    arrow(ax, (73, 17.5), (73, 13.2))
    answer_box(ax, 47, 1, 52, 12, "Answer: “Ars Nova Theater”", correct=True,
               accent=COLOR["multi_hop_rag"])
    save(fig, "multihop_example")


def main():
    figure_results(load_tables())
    figure_pipeline()
    figure_multihop_example()


if __name__ == "__main__":
    main()
