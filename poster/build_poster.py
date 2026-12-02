"""Build the 30 x 40 in research poster from the course's UD PowerPoint template.

Run from the project root:
    python poster/build_poster.py

Reads poster/template_24x36.pptx (the template shared by the professor), resizes it to the
30 x 40 in poster boards, keeps its header, gold rule, UD logo, background, and section-box
style, and fills three columns of content. Every number comes from results/, so the poster
stays in sync with the experiments. Charts, the table, and the diagrams are native PowerPoint
objects, so they print sharp and can be edited in PowerPoint.

Output: poster/Multi-Hop_RAG_Poster_30x40.pptx
"""

import copy
import sys
from pathlib import Path

from lxml import etree
from PIL import ImageFont
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from evaluate import read_jsonl, score_results, summarize  # noqa: E402

TEMPLATE = PROJECT_ROOT / "poster" / "template_24x36.pptx"
OUTPUT = PROJECT_ROOT / "poster" / "Multi-Hop_RAG_Poster_30x40.pptx"
if len(sys.argv) > 1:  # optional output file name, e.g. when the default one is open in PowerPoint
    OUTPUT = PROJECT_ROOT / "poster" / sys.argv[1]

# ---------------------------------------------------------------- page geometry (inches)
W, H = 30.0, 40.0
MARGIN = 0.75
COL_GAP = 0.75
COL_W = (W - 2 * MARGIN - 2 * COL_GAP) / 3
HEADER_H = 4.3
BODY_TOP = HEADER_H + 1.05        # top edge of the first box (its tab sits above it)
BODY_BOTTOM = H - 0.7
SECTION_GAP = 1.0                 # between boxes in a column (room for the next tab)
PAD_X, PAD_TOP, PAD_BOTTOM = 0.38, 0.62, 0.4
INNER_W = COL_W - 2 * PAD_X
BLOCK_GAP = 0.22                  # between blocks inside a box

# ---------------------------------------------------------------- type & color
FONT = "Calibri"
BODY_PT, SMALL_PT, CAPTION_PT, REF_PT, SUBHEAD_PT = 24, 20, 19, 16, 25
UD_BLUE, UD_GOLD = "00539F", "FFD200"
INK, INK_2, MUTED = "1B1F27", "3B4250", "5B6270"
GOOD, CRITICAL = "0A8A0A", "C62F2F"
SYSTEMS = [  # (results file, label, color) - same colors as figures/
    ("no_retrieval", "No Retrieval", "EDA100"),
    ("classic_rag", "Classic RAG (5 passages)", "1BAF7A"),
    ("classic_rag_k10", "Classic RAG (10 passages)", "EB6834"),
    ("multi_hop_rag", "Multi-Hop RAG", "2A78D6"),
]
COLOR = {name: c for name, _, c in SYSTEMS}

FONT_FILES = {False: "C:/Windows/Fonts/calibri.ttf", True: "C:/Windows/Fonts/calibrib.ttf"}
_fonts = {}


def rgb(hex_):
    return RGBColor.from_string(hex_)


# ---------------------------------------------------------------- text measuring
def font_for(bold, size_pt):
    key = (bold, size_pt)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(FONT_FILES[bold], size_pt * 10)  # 10x for precision
    return _fonts[key]


def count_lines(runs, size_pt, width_in):
    """Greedy word wrap of runs [(text, bold)] into width_in inches; returns line count."""
    limit = width_in * 72 * 10 * 0.97  # in font units (pt*10), 3% slack for PowerPoint's wrapping
    lines, cur = 1, 0.0
    space = font_for(False, size_pt).getlength(" ")
    for text, bold in runs:
        f = font_for(bold, size_pt)
        for i, word in enumerate(text.split(" ")):
            if word == "":
                cur += space
                continue
            wlen = f.getlength(word)
            add = wlen if cur == 0 else wlen + space
            if cur + add > limit and cur > 0:
                lines += 1
                cur = wlen
            else:
                cur += add
    return lines


def line_h(size_pt):
    return size_pt * 1.2 / 72  # inches per line at single spacing


# ---------------------------------------------------------------- content blocks
# Each block knows its height at the column's inner width and how to draw itself.

class Text:
    """Paragraphs: each is {"runs": [(text, bold)], "bullet": bool, "size": pt, "color": hex,
    "italic": bool, "after": pt}. Write **bold** inline with the helper P()."""

    def __init__(self, paras):
        self.paras = paras

    def height(self, width):
        h = 0
        for p in self.paras:
            w = width - (0.3 if p["bullet"] else 0)
            h += count_lines(p["runs"], p["size"], w) * line_h(p["size"]) + p["after"] / 72
        return h

    def draw(self, slide, x, y, width, height):
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        for i, p in enumerate(self.paras):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.space_after = Pt(p["after"])
            para.alignment = p.get("align", PP_ALIGN.LEFT)
            for text, bold in p["runs"]:
                r = para.add_run()
                r.text = text
                r.font.name = FONT
                r.font.size = Pt(p["size"])
                r.font.bold = bold
                r.font.italic = p.get("italic", False)
                r.font.color.rgb = rgb(p.get("color", INK))
            if p["bullet"]:
                pPr = para._p.get_or_add_pPr()
                pPr.set("marL", str(Inches(0.3)))
                pPr.set("indent", str(-Inches(0.3)))
                bu_font = etree.SubElement(pPr, qn("a:buFont"))
                bu_font.set("typeface", "Arial")
                bu_char = etree.SubElement(pPr, qn("a:buChar"))
                bu_char.set("char", "•")


def P(text, bullet=True, size=BODY_PT, color=INK, italic=False, after=8, align=PP_ALIGN.LEFT):
    """A paragraph; segments between ** are bold."""
    parts = text.split("**")
    runs = [(seg, i % 2 == 1) for i, seg in enumerate(parts) if seg]
    return {"runs": runs, "bullet": bullet, "size": size, "color": color, "italic": italic,
            "after": after, "align": align}


def SUB(text):
    return P(text, bullet=False, size=SUBHEAD_PT, color=UD_BLUE, after=4)


def CAP(text):
    return P(text, bullet=False, size=CAPTION_PT, color=INK_2, italic=True, after=0)


class Fixed:
    """A block of fixed height drawn by a function f(slide, x, y, width, height)."""

    def __init__(self, h, draw_fn):
        self.h, self.draw_fn = h, draw_fn

    def height(self, width):
        return self.h

    def draw(self, slide, x, y, width, height):
        self.draw_fn(slide, x, y, width, height)


# ---------------------------------------------------------------- shape helpers

def box(slide, x, y, w, h, text="", fill="FFFFFF", line=None, line_pt=2.0, size=SMALL_PT, bold=False,
        color=INK, align=PP_ALIGN.CENTER, rounded=True, runs=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                   Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shape.adjustments[0] = min(0.12, 0.15 / min(w, h))
    shape.shadow.inherit = False
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    if line:
        shape.line.color.rgb = rgb(line)
        shape.line.width = Pt(line_pt)
    else:
        shape.line.fill.background()
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.12)
    tf.margin_top = tf.margin_bottom = Inches(0.06)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    lines = runs or [[(text, bold)]]
    for i, line_runs in enumerate(lines):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        for t, b in line_runs:
            r = para.add_run()
            r.text = t
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.bold = b
            r.font.color.rgb = rgb(color)
    return shape


def arrow(slide, x1, y1, x2, y2, color=MUTED, width_pt=3):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width_pt)
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return c


def label(slide, x, y, w, h, text, size=SMALL_PT - 2, color=MUTED, bold=True, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    para = tf.paragraphs[0]
    para.alignment = align
    r = para.add_run()
    r.text = text
    r.font.name, r.font.size, r.font.bold = FONT, Pt(size), bold
    r.font.color.rgb = rgb(color)
    return tb


# ---------------------------------------------------------------- data from results/

def load_results():
    questions = {q["question_id"]: q for q in read_jsonl(PROJECT_ROOT / "data" / "questions.jsonl")}
    parent_of = {c["chunk_id"]: c["parent_id"] for c in read_jsonl(PROJECT_ROOT / "data" / "chunks.jsonl")}
    tables = {}
    for name, _, _ in SYSTEMS:
        rows = score_results(read_jsonl(PROJECT_ROOT / "results" / f"{name}.jsonl"), questions, parent_of)
        tables[name] = summarize(rows, "group")
    return tables


GROUPS = [("nq", "Natural Questions (single-hop)"), ("bridge", "HotpotQA bridge"),
          ("comparison", "HotpotQA comparison"), ("all", "All 300")]


def bar_chart(tables, metric, systems):
    def draw(slide, x, y, w, h):
        data = CategoryChartData()
        data.categories = [label_ for _, label_ in GROUPS]
        for name in systems:
            label_ = next(lbl for n, lbl, _ in SYSTEMS if n == name)
            data.add_series(label_, [round(tables[name][g][metric] * 100, 1) for g, _ in GROUPS])
        chart = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y),
                                       Inches(w), Inches(h), data).chart
        chart.font.name = FONT
        chart.font.size = Pt(17)
        chart.has_legend = True
        chart.legend.position = XL_LEGEND_POSITION.TOP
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(17)
        plot = chart.plots[0]
        plot.gap_width = 50
        plot.overlap = -8
        plot.has_data_labels = True
        labels = plot.data_labels
        labels.number_format = "0"
        labels.number_format_is_linked = False
        labels.position = XL_LABEL_POSITION.OUTSIDE_END
        labels.font.size = Pt(15)
        labels.font.color.rgb = rgb(INK_2)
        for series, name in zip(plot.series, systems):
            series.format.fill.solid()
            series.format.fill.fore_color.rgb = rgb(COLOR[name])
            series.format.line.fill.background()
        va = chart.value_axis
        va.minimum_scale, va.maximum_scale, va.major_unit = 0, 100, 25
        va.has_major_gridlines = True
        va.major_gridlines.format.line.color.rgb = rgb("DDDDDD")
        va.tick_labels.font.size = Pt(16)
        va.tick_labels.font.color.rgb = rgb(MUTED)
        va.tick_labels.number_format = '0"%"'
        va.tick_labels.number_format_is_linked = False
        va.format.line.fill.background()
        ca = chart.category_axis
        ca.tick_labels.font.size = Pt(17)
        ca.tick_labels.font.color.rgb = rgb(INK_2)
        ca.format.line.color.rgb = rgb("BBBBBB")
    return draw


def results_table(tables):
    def draw(slide, x, y, w, h):
        header = ["System", "Exact Match", "F1", "Model calls", "Tokens", "Seconds"]
        widths = [3.0, 1.25, 0.8, 1.15, 1.0, 1.04]
        scale = w / sum(widths)
        rows = []
        for name, label_, _ in SYSTEMS:
            a = tables[name]["all"]
            rows.append([label_, f"{a['em'] * 100:.0f}%", f"{a['f1']:.2f}", f"{a['llm_calls']:.1f}",
                         f"{a['tokens']:,.0f}", f"{a['latency_s']:.1f}"])
        shape = slide.shapes.add_table(len(rows) + 1, len(header), Inches(x), Inches(y), Inches(w), Inches(h))
        table = shape.table
        for i, cw in enumerate(widths):
            table.columns[i].width = Inches(cw * scale)
        for r in range(len(rows) + 1):
            table.rows[r].height = Inches(h / (len(rows) + 1))
            for c in range(len(header)):
                cell = table.cell(r, c)
                cell.margin_left = cell.margin_right = Inches(0.08)
                cell.margin_top = cell.margin_bottom = Inches(0.03)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                text = header[c] if r == 0 else rows[r - 1][c]
                para = cell.text_frame.paragraphs[0]
                para.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
                run = para.add_run()
                run.text = text
                run.font.name = FONT
                run.font.size = Pt(16 if r == 0 else 17)
                last = r == len(rows)
                run.font.bold = r == 0 or last
                run.font.color.rgb = rgb("FFFFFF" if r == 0 else INK)
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb(UD_BLUE if r == 0 else ("EAF1F9" if last else "FFFFFF"))
    return draw


# ---------------------------------------------------------------- diagrams (native shapes)

def pipeline_diagram(slide, x, y, w, h):
    """Method only: no experiment numbers."""
    label(slide, x, y, w, 0.4, "1.  BUILD THE SEARCH INDEX", size=18)
    bw, gap = (w - 2 * 0.4) / 3, 0.4
    row1 = y + 0.48
    row1_h = 2.0
    steps = [("Documents", "questions + the documents that answer them"),
             ("Chunks", "split into paragraphs; dedupe; split long ones"),
             ("Search index", "embed each chunk (MiniLM); index the vectors (FAISS)")]
    for i, (title, body) in enumerate(steps):
        bx = x + i * (bw + gap)
        box(slide, bx, row1, bw, row1_h, line="B8C2CF", size=18,
            runs=[[(title, True)], [(body, False)]])
        if i < 2:
            arrow(slide, bx + bw + 0.03, row1 + row1_h / 2, bx + bw + gap - 0.03, row1 + row1_h / 2)
    y2 = row1 + row1_h + 0.55
    arrow(slide, x + w / 2, row1 + row1_h + 0.02, x + w / 2, y2 + 0.36)
    label(slide, x + w / 2 + 0.12, row1 + row1_h + 0.08, w / 2 - 0.12, 0.4,
          "search (both RAG systems)", size=17, bold=False, color=INK_2)
    label(slide, x, y2 + 0.42, w, 0.4, "2.  ANSWER EACH QUESTION THREE WAYS", size=18)
    systems = [
        ("no_retrieval", "No Retrieval", "The language model answers from its own knowledge."),
        ("classic_rag", "Classic RAG", "Search once with the question; the top passages go to the model, which answers."),
        ("multi_hop_rag", "Multi-Hop RAG", "Search the question; the model reads the passages and writes a sub-question naming "
                                           "what it found; search again until it has enough facts; answer from all passages."),
    ]
    sy = y2 + 0.92
    heights = [0.85, 1.15, 1.5]
    for (name, title, body), bh in zip(systems, heights):
        shape = box(slide, x, sy, w, bh, line=COLOR[name], line_pt=3.5, size=19, align=PP_ALIGN.LEFT,
                    runs=[[(title + ":  ", True), (body, False)]])
        shape.text_frame.margin_left = Inches(0.2)
        sy += bh + 0.18
    arrow(slide, x + w / 2, sy - 0.14, x + w / 2, sy + 0.34)
    box(slide, x, sy + 0.38, w, 1.1, fill="EEF2F7", line="B8C2CF", size=19,
        runs=[[("Evaluate", True), (" each answer against the gold set: Exact Match, F1, gold-paragraph recall, cost", False)]])


EXAMPLE_H = 6.6


def example_diagram(slide, x, y, w, h):
    box(slide, x, y, w, 1.45, fill="EEF2F7", line="B8C2CF", size=19,
        runs=[[("“At what theater is the composer and lyricist for the musical Big Fish a residential artist?”", True)],
              [("HotpotQA bridge question · gold answer: Ars Nova Theater", False)]])
    cw = (w - 0.35) / 2
    lx, rx = x, x + cw + 0.35
    top = y + 1.62
    label(slide, lx, top, cw, 0.4, "CLASSIC RAG (one search)", size=17)
    label(slide, rx, top, cw, 0.4, "MULTI-HOP RAG", size=17)
    r1 = top + 0.45
    c = COLOR["classic_rag"]
    m = COLOR["multi_hop_rag"]
    r1_h, r2_h, r3_h, g = 1.55, 1.35, 1.0, 0.3
    box(slide, lx, r1, cw, r1_h, line=c, line_pt=3, size=18,
        runs=[[("Search 1: the question", True)], [("finds the Big Fish article (“music and lyrics by Andrew Lippa”)", False)]])
    box(slide, rx, r1, cw, r1_h, line=m, line_pt=3, size=18,
        runs=[[("Search 1: the question", True)], [("same passages; learns the composer is Andrew Lippa", False)]])
    r2 = r1 + r1_h + g
    arrow(slide, rx + cw / 2, r1 + r1_h + 0.02, rx + cw / 2, r2 - 0.02)
    box(slide, rx, r2, cw, r2_h, line=m, line_pt=3, size=18,
        runs=[[("Search 2: “Where is Andrew Lippa a residential artist?”", True)], [("finds Lippa's article", False)]])
    r3 = r2 + r2_h + g
    arrow(slide, rx + cw / 2, r2 + r2_h + 0.02, rx + cw / 2, r3 - 0.02)
    box(slide, lx, r1 + r1_h + g, cw, r2_h, fill="F7F8FA", line="D5DAE1", size=17, color=INK_2,
        runs=[[("no second search: Lippa's own article is never retrieved", False)]])
    arrow(slide, lx + cw / 2, r1 + r1_h + g + r2_h + 0.02, lx + cw / 2, r3 - 0.02)
    arrow(slide, lx + cw / 2, r1 + r1_h + 0.02, lx + cw / 2, r1 + r1_h + g - 0.02)
    box(slide, lx, r3, cw, r3_h, line=c, line_pt=3, size=18,
        runs=[[("Answer: Ensemble Studio Theatre", True)], [("✗ ", True), ("wrong", False)]])
    box(slide, rx, r3, cw, r3_h, line=m, line_pt=3, size=18,
        runs=[[("Answer: Ars Nova Theater", True)], [("✓ ", True), ("correct", False)]])
    # color only the status marks (icon + word carry the meaning)
    for shape in list(slide.shapes)[-2:]:
        mark_run = shape.text_frame.paragraphs[1].runs[0]
        mark_run.font.color.rgb = rgb(CRITICAL if "✗" in mark_run.text else GOOD)


# ---------------------------------------------------------------- content

def content(t):
    mh, c5, c10, nr = (t[n] for n in ("multi_hop_rag", "classic_rag", "classic_rag_k10", "no_retrieval"))
    pct = lambda v: f"{v * 100:.0f}%"
    calls = mh["all"]["llm_calls"]
    tok_x = mh["all"]["tokens"] / c5["all"]["tokens"]
    time_x = mh["all"]["latency_s"] / c5["all"]["latency_s"]

    col1 = [
        ("Abstract", [Text([
            P("Retrieval-augmented generation (RAG) answers a question by first searching a document collection, "
              "but a single search often misses the second fact that a multi-hop question needs. We compare three "
              "systems built on the same language model and search index: No Retrieval, Classic RAG (one search), "
              f"and Multi-Hop RAG (step-by-step sub-question searches). On 300 questions, Multi-Hop RAG answered "
              f"the most exactly right ({pct(mh['all']['em'])} vs. {pct(c5['all']['em'])} for Classic RAG, p = 0.003), "
              f"with its largest gain on bridge questions, at about {tok_x:.0f}× the tokens.", bullet=False, after=0),
        ])]),
        ("Introduction", [Text([
            P("**Task:** answering factual questions from a large collection of documents, as search assistants "
              "and help-desk bots do."),
            P("**Why it matters:** language models answering from memory can be out of date or invent facts. "
              "Answers grounded in retrieved text are more accurate and can be checked against a source."),
            P("**Retrieval-augmented generation (RAG)** [3]: first search the documents for passages related to "
              "the question, then have the language model answer using those passages."),
            P("**Single-hop vs. multi-hop:** a single-hop question needs one fact. A multi-hop question chains "
              "facts [1]: “What is the population of the city where the Akademisches Kunstmuseum is?” needs "
              "museum → Bonn, then Bonn → population.", after=0),
        ])]),
        ("Problem Statement", [Text([
            P("A search engine can only match the words it is given. A multi-hop question never names the entity "
              "in its second step (here, “Bonn”), so one search often misses that passage."),
            P("**Our question:** does breaking a question into sub-questions and searching step by step find the "
              "missing passages and answer more questions correctly? What does it cost?", after=0),
        ])]),
        ("Methods", [
            Fixed(9.45, pipeline_diagram),
            Text([CAP("All three systems share the same language model, search index, and answer instructions, "
                      "so only the searching differs.")]),
        ]),
    ]

    col2 = [
        ("Experimental Study", [Text([
            P("**What and why:** we test whether Multi-Hop RAG answers more questions correctly than Classic RAG, "
              "especially multi-hop ones, and what the extra searching costs. Single-hop questions check that it "
              "does not hurt when one search is enough."),
            P("**Questions (300, 100 per type):** single-hop questions from Natural Questions [2] (real Google "
              "searches); bridge (A → B → answer) and comparison (two named entities) questions from HotpotQA [1]."),
            P("**Gold set:** gold answers and gold paragraphs come from the datasets' human annotations: "
              "HotpotQA's labeled supporting paragraphs (2 per question) and the passage NQ annotators marked as "
              "containing the answer."),
            P("**Documents:** the Wikipedia text supplied with these questions, split into 6,273 paragraph chunks, "
              "embedded with MiniLM [4, 5] and indexed with FAISS [6]."),
            P("**Setup:** Claude Haiku 5.5 [9] is the language model for all systems; each search returns 5 passages; "
              "Multi-Hop RAG makes at most 4 searches. **Control:** Classic RAG with 10 passages tests whether "
              "Multi-Hop RAG wins only by reading more text."),
            P("**Metrics:**", after=2),
            P("**Exact Match (EM):** % of answers identical to a gold answer, ignoring case, punctuation, and "
              "“a/an/the” [8].", size=SMALL_PT + 1, after=4),
            P("**F1:** word overlap with the gold answer (partial credit, 0 to 1) [8].", size=SMALL_PT + 1, after=4),
            P("**Gold-paragraph recall:** % of gold paragraphs the searches found.", size=SMALL_PT + 1, after=4),
            P("**p-value:** the chance of a difference this large if the two systems were equally good (paired "
              "tests on the same questions). p < 0.05 counts as significant.", size=SMALL_PT + 1, after=4),
            P("**Cost:** model calls, tokens, and seconds per question.", size=SMALL_PT + 1, after=0),
        ])]),
        ("Results", [
            Text([SUB("Exact Match by question type (% of answers exactly right)")]),
            Fixed(5.7, bar_chart(t, "em", [n for n, _, _ in SYSTEMS])),
            Text([SUB("Gold-paragraph recall (% of gold paragraphs retrieved)")]),
            Fixed(5.0, bar_chart(t, "recall", [n for n, _, _ in SYSTEMS[1:]])),
            Text([CAP("No Retrieval does not search, so it has no recall.")]),
            Text([SUB("All 300 questions, averages per question")]),
            Fixed(2.55, results_table(t)),
        ]),
    ]

    col3 = [
        ("Key Findings", [Text([
            P("**How to read:** EM (Exact Match) = % of answers identical to the gold answer; recall = % of gold "
              "paragraphs retrieved; p < 0.05 means the difference is unlikely to be chance.",
              bullet=False, size=SMALL_PT, color=INK_2, after=10),
            P(f"**Multi-Hop RAG vs. Classic RAG (5 passages), bridge questions:** EM {pct(mh['bridge']['em'])} vs. "
              f"{pct(c5['bridge']['em'])} (p = 0.039); recall {pct(mh['bridge']['recall'])} vs. {pct(c5['bridge']['recall'])}."),
            P(f"**Same comparison, all questions:** EM {pct(mh['all']['em'])} vs. {pct(c5['all']['em'])} (p = 0.003); "
              f"F1 {mh['all']['f1']:.2f} vs. {c5['all']['f1']:.2f} (p < 0.001)."),
            P(f"**Multi-Hop RAG vs. Classic RAG (10 passages):** F1 {mh['all']['f1']:.2f} vs. {c10['all']['f1']:.2f} "
              f"(p = 0.003); EM {pct(mh['all']['em'])} vs. {pct(c10['all']['em'])}, not significant (p = 0.061)."),
            P(f"**Classic RAG vs. No Retrieval:** EM {pct(c5['all']['em'])} vs. {pct(nr['all']['em'])} (p < 0.001)."),
            P(f"**Comparison questions:** no difference between the RAG systems ({pct(mh['comparison']['em'])} vs. "
              f"{pct(c5['comparison']['em'])} EM): both entities are named in the question, so one search already "
              "finds both paragraphs.", after=0),
        ])]),
        ("Discussion", [
            Text([SUB("Example: why Multi-Hop RAG helps")]),
            Fixed(EXAMPLE_H, example_diagram),
            Text([CAP("One search finds the Big Fish article, which names the composer but not his theater. "
                      "The sub-question names the composer, so the second search finds his article. "
                      "This is the pattern behind the bridge gains.")]),
            Text([
                P(f"**Better retrieval drives the gains:** sub-questions name the hidden entity, raising bridge "
                  f"recall from {pct(c5['bridge']['recall'])} to {pct(mh['bridge']['recall'])}."),
                P(f"**More text alone is not enough:** doubling Classic RAG's passages added only "
                  f"{(c10['all']['em'] - c5['all']['em']) * 100:.0f} EM point."),
                P("**Limitations:** 100 questions per type, one language model, one run per system; the bridge "
                  "result (p = 0.039) is near the threshold given the number of tests.", after=0),
            ]),
        ]),
        ("Conclusion & Future Work", [Text([
            P(f"Step-by-step query decomposition significantly improves multi-hop question answering, at about "
              f"{tok_x:.0f}× the tokens and {time_x:.1f}× the time per question ({calls:.1f} model calls vs. 1)."),
            P("**Future work:** stop after one search on single-hop questions; repeat runs and larger samples; "
              "other models and retrievers; compare with interleaved retrieval such as IRCoT [7].", after=0),
        ])]),
        ("References", [Text([P(r, bullet=False, size=REF_PT, after=3) for r in [
            "[1] Z. Yang et al., “HotpotQA: A dataset for diverse, explainable multi-hop question answering,” in Proc. EMNLP, 2018, pp. 2369–2380.",
            "[2] T. Kwiatkowski et al., “Natural Questions: A benchmark for question answering research,” Trans. ACL, vol. 7, pp. 452–466, 2019.",
            "[3] P. Lewis et al., “Retrieval-augmented generation for knowledge-intensive NLP tasks,” in Proc. NeurIPS, 2020, pp. 9459–9474.",
            "[4] N. Reimers and I. Gurevych, “Sentence-BERT: Sentence embeddings using Siamese BERT-networks,” in Proc. EMNLP-IJCNLP, 2019, pp. 3982–3992.",
            "[5] W. Wang et al., “MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers,” in Proc. NeurIPS, 2020, pp. 5776–5788.",
            "[6] J. Johnson, M. Douze, and H. Jégou, “Billion-scale similarity search with GPUs,” IEEE Trans. Big Data, vol. 7, no. 3, pp. 535–547, 2021.",
            "[7] H. Trivedi et al., “Interleaving retrieval with chain-of-thought reasoning for knowledge-intensive multi-step questions,” in Proc. ACL, 2023, pp. 10014–10037.",
            "[8] P. Rajpurkar et al., “SQuAD: 100,000+ questions for machine comprehension of text,” in Proc. EMNLP, 2016, pp. 2383–2392.",
            "[9] Anthropic, “Claude Haiku 5.5,” large language model, 2026.",
        ]])]),
    ]
    return [col1, col2, col3]


# ---------------------------------------------------------------- template handling

def set_xfrm(shape, x, y, w, h):
    shape.left, shape.top, shape.width, shape.height = Inches(x), Inches(y), Inches(w), Inches(h)


def set_text(shape, text, size, bold, font=FONT):
    """Replace a shape's text with one run, keeping its color and paragraph settings."""
    tf = shape.text_frame
    for para in tf.paragraphs[1:]:
        para._p.getparent().remove(para._p)
    para = tf.paragraphs[0]
    runs = para.runs
    for r in runs[1:]:
        r._r.getparent().remove(r._r)
    run = runs[0] if runs else para.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = font
    for tag in ("a:cs",):
        el = run._r.find(qn("a:rPr") + "/" + qn(tag))
        if el is not None:
            el.set("typeface", font)


def main():
    tables = load_results()
    prs = Presentation(TEMPLATE)
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    slide = prs.slides[0]
    by_name = {}
    for shape in slide.shapes:
        by_name.setdefault(shape.name, shape)

    # Keep the template's section-box and title-tab styling to copy for each section.
    box_xml = copy.deepcopy(by_name["Text Box 18"]._element)
    tab_xml = copy.deepcopy(by_name["Text Box 19"]._element)

    keep = {"Rectangle 11", "Rectangle 65", "TextBox 66", "Rectangle 67", "Picture 68"}
    for shape in list(slide.shapes):
        if shape.name not in keep:
            shape._element.getparent().remove(shape._element)

    # Header: resize to the 30 in width, keep the template's colors and logo.
    set_xfrm(by_name["Rectangle 11"], -0.01, -0.01, W + 0.02, HEADER_H)
    set_xfrm(by_name["Rectangle 65"], -0.01, HEADER_H - 0.17, W + 0.02, 0.17)
    logo = by_name["Picture 68"]
    logo_w = 4.21 * 1.3
    logo_h = logo_w * logo.height / logo.width
    set_xfrm(logo, W - MARGIN - logo_w, (HEADER_H - 0.17 - logo_h) / 2, logo_w, logo_h)
    title = by_name["TextBox 66"]
    set_xfrm(title, MARGIN, 0.55, W - 2 * MARGIN - logo_w - 0.8, 2.3)
    set_text(title, "Does Query Decomposition Help? Classic RAG vs. Multi-Hop RAG", 70, True)
    title.text_frame.paragraphs[0]._p.get_or_add_pPr().set("marL", "0")
    title.text_frame.paragraphs[0]._p.get_or_add_pPr().set("indent", "0")
    authors = by_name["Rectangle 67"]
    set_xfrm(authors, MARGIN - 0.1, 3.05, W - 2 * MARGIN - logo_w - 0.8, 0.7)
    set_text(authors, "Joshua Chelen, Kaycee-Marie Rigor   ·   CISC688, University of Delaware", 34, False)
    authors.text_frame.paragraphs[0]._p.get_or_add_pPr().set("marL", "0")
    authors.text_frame.paragraphs[0]._p.get_or_add_pPr().set("indent", "0")

    spTree = slide.shapes._spTree

    def add_section(x, y, w, h, title_text):
        el = copy.deepcopy(box_xml)
        spTree.append(el)
        shape = slide.shapes[-1]
        set_xfrm(shape, x, y, w, h)
        txBody = shape.text_frame._txBody
        for p in txBody.findall(qn("a:p"))[1:]:
            txBody.remove(p)
        tab = copy.deepcopy(tab_xml)
        spTree.append(tab)
        tab_shape = slide.shapes[-1]
        set_text(tab_shape, title_text, 36, True)
        tab_w = font_for(True, 36).getlength(title_text) / 10 / 72 + 0.9
        tab_h = 0.78
        set_xfrm(tab_shape, x + (w - tab_w) / 2, y - tab_h / 2, tab_w, tab_h)
        bp = tab_shape.text_frame._txBody.find(qn("a:bodyPr"))
        for child in list(bp):
            bp.remove(child)  # drop spAutoFit: fixed tab height
        bp.set("anchor", "ctr")

    report = []
    for ci, sections in enumerate(content(tables)):
        x = MARGIN + ci * (COL_W + COL_GAP)
        heights = []
        for _, blocks in sections:
            inner = sum(b.height(INNER_W) for b in blocks) + BLOCK_GAP * (len(blocks) - 1)
            heights.append(PAD_TOP + inner + PAD_BOTTOM)
        used = sum(heights) + SECTION_GAP * (len(sections) - 1)
        avail = BODY_BOTTOM - BODY_TOP
        report.append((ci + 1, used, avail))
        heights[-1] += max(0, avail - used)  # stretch the last box to the bottom edge
        y = BODY_TOP
        for (title_text, blocks), h in zip(sections, heights):
            add_section(x, y, COL_W, h, title_text)
            by = y + PAD_TOP
            for b in blocks:
                bh = b.height(INNER_W)
                b.draw(slide, x + PAD_X, by, INNER_W, bh)
                by += bh + BLOCK_GAP
            y += h + SECTION_GAP

    prs.save(OUTPUT)
    for col, used, avail in report:
        flag = "OK" if used <= avail else f"OVER by {used - avail:.2f} in"
        print(f"column {col}: content {used:.2f} in of {avail:.2f} in  {flag}")
    print(f"wrote {OUTPUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
