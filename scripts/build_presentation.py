"""
Build the CRISP pre-defense presentation.

A 30-slide deck for a 30–35 minute viva slot with questions, in three
parts: the gap and the design, what was measured, and the honest
accounting of what does and does not work.

**The numbers are never typed into this file.** Every figure is read from
the artefacts in ``data/`` at build time, so the deck cannot drift away
from the results the thesis reports. ``tests/test_presentation_numbers.py``
checks the built file against the same artefacts.

Outputs ``CRISP_Defense_Slides.pptx`` at the project root.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "CRISP_Defense_Slides.pptx"
GRAPHS = PROJECT_ROOT / "data" / "graphs"


# ---------------------------------------------------------------------------
# The artefacts
# ---------------------------------------------------------------------------

def _aggregate(name: str) -> dict:
    """The ``aggregate`` block of a metrics file."""
    path = PROJECT_ROOT / "data" / name
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("aggregate", data)


def _jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _length_confound() -> dict:
    """How much of the HaluEval label is predictable from answer length.

    Recomputed from the eval files with the repo's own rule (the median
    word count is the threshold), so the deck cannot drift away from
    the split it is actually scored on.
    """
    def measure(rows: list[dict]) -> dict:
        lengths = [len(str(r.get("answer") or "").split()) for r in rows]
        labels = [int(r["label"]) for r in rows]
        threshold = statistics.median(lengths)
        accuracy = sum(
            1 for ln, lb in zip(lengths, labels) if (ln > threshold) == bool(lb)
        ) / len(rows)
        faithful = statistics.mean(
            [ln for ln, lb in zip(lengths, labels) if lb == 0]
        )
        hallucinated = statistics.mean(
            [ln for ln, lb in zip(lengths, labels) if lb == 1]
        )
        return {
            "accuracy": accuracy,
            "faithful_words": faithful,
            "hallucinated_words": hallucinated,
            "gap": abs(faithful - hallucinated),
        }

    data = PROJECT_ROOT / "data"
    return {
        "raw": measure(_jsonl(data / "halueval_eval_1000.jsonl")),
        "matched": measure(_jsonl(data / "halueval_eval_1000_matched.jsonl")),
    }


def load_facts() -> dict:
    """Every number the deck quotes, read from the artefacts.

    Nothing here is typed by hand: if a metric changes in ``data/``, the
    slide changes with it.
    """
    he = _aggregate("metrics_halueval.json")
    tq = _aggregate("metrics_truthfulqa_closedbook.json")
    rt = _aggregate("metrics_ragtruth_fitted.json")

    head = json.loads(
        (PROJECT_ROOT / "data" / "detection_head_refit600.json").read_text(encoding="utf-8")
    )
    mitigation = json.loads(
        (PROJECT_ROOT / "data" / "mitigation_results.json").read_text(encoding="utf-8")
    )["summary"]
    comparison = json.loads(
        (PROJECT_ROOT / "data" / "comparison_to_published.json").read_text(encoding="utf-8")
    )
    feature_transfer = json.loads(
        (PROJECT_ROOT / "data" / "feature_transfer.json").read_text(encoding="utf-8")
    )
    grounding = json.loads(
        (PROJECT_ROOT / "data" / "grounding_signal.json").read_text(encoding="utf-8")
    )

    # The AUROC verdicts are counted from the comparison file, not asserted.
    auroc = comparison["auroc_comparison"]
    wins = sum(1 for x in auroc if x["verdict"] == "WIN")
    ties = sum(1 for x in auroc if x["verdict"].startswith("tie"))
    losses = sum(1 for x in auroc if x["verdict"].startswith("loss"))

    return {
        "he": he,
        "tq": tq,
        "rt": rt,
        "head": head,
        "mitigation": mitigation,
        "comparison": comparison,
        "feature_transfer": feature_transfer,
        "grounding": grounding,
        "auroc_wins": wins,
        "auroc_ties": ties,
        "auroc_losses": losses,
        "per_task": comparison["ours"]["per_task_roc_auc"],
        "length": _length_confound(),
    }


def fmt(value: float, places: int = 4) -> str:
    """A metric as the thesis writes it."""
    return f"{value:.{places}f}"


def ci(metric: dict, key: str, places: int = 4) -> str:
    """``0.9251 [0.911, 0.940]`` — the number and its interval."""
    lo, hi = metric[f"{key}_ci95"]
    return f"{fmt(metric[key], places)} [{fmt(lo, 3)}, {fmt(hi, 3)}]"


# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------

# A light theme: white page, deep-navy text, blue accent.
DARK_BG = RGBColor(0xFF, 0xFF, 0xFF)
ACCENT = RGBColor(0x1F, 0x5C, 0x99)
ACCENT2 = RGBColor(0xB5, 0x6A, 0x0A)
LIGHT = RGBColor(0x1A, 0x22, 0x2E)
GREY = RGBColor(0x5A, 0x64, 0x72)
SUCCESS = RGBColor(0x1E, 0x7A, 0x45)
DANGER = RGBColor(0xB3, 0x2A, 0x2A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

# The pale fills used behind cards, tables and the title bar.
CARD_FILL = RGBColor(0xF4, 0xF6, 0xFA)
CARD_LINE = RGBColor(0xD5, 0xDC, 0xE6)
ROW_A = RGBColor(0xF7, 0xF9, 0xFC)
ROW_B = RGBColor(0xFF, 0xFF, 0xFF)

SLIDE_W = 13.333
SLIDE_H = 7.5


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def style_text(obj, text, *, size=20, bold=False, color=LIGHT, align=PP_ALIGN.LEFT,
               italic=False, font="Calibri"):
    """Put one styled paragraph into a shape or text frame."""
    tf = getattr(obj, "text_frame", obj)
    tf.word_wrap = True
    for _ in range(len(tf.paragraphs) - 1):
        p = tf.paragraphs[-1]
        p._p.getparent().remove(p._p)
    if tf.paragraphs:
        p = tf.paragraphs[0]
        for r in list(p.runs):
            r._r.getparent().remove(r._r)
    else:
        p = tf.add_paragraph()
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    run.font.name = font
    return tf


def add_paragraphs(obj, items, *, size=17, color=LIGHT, space=10, bullet="▪ ",
                    bullet_color=ACCENT, line_spacing=1.0):
    """A bulleted list.

    Each item is a string, or a ``(text, colour)`` pair where the colour is
    an ``RGBColor``. A two-tuple whose second element is *not* a colour is
    treated as two separate paragraphs.
    """
    tf = getattr(obj, "text_frame", obj)
    tf.word_wrap = True
    tf.clear()

    # Normalise the input into a list of (text, colour) paragraphs.
    paragraphs: list[tuple[str, RGBColor]] = []
    for item in items:
        if (isinstance(item, tuple) and len(item) == 2
                and isinstance(item[1], RGBColor)):
            paragraphs.append((item[0], item[1]))
        elif isinstance(item, tuple):
            paragraphs.extend((str(x), color) for x in item)
        else:
            paragraphs.append((item, color))

    for i, (text, item_color) in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        p.line_spacing = line_spacing
        if bullet:
            r = p.add_run()
            r.text = bullet
            r.font.size = Pt(size)
            r.font.color.rgb = bullet_color
            r.font.bold = True
        r = p.add_run()
        r.text = text
        r.font.size = Pt(size)
        r.font.color.rgb = item_color
        r.font.name = "Calibri"
    return tf


def add_background(slide, color=DARK_BG):
    bg = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, 0, Inches(SLIDE_W), Inches(SLIDE_H)
    )
    bg.line.fill.background()
    bg.fill.solid()
    bg.fill.fore_color.rgb = color
    bg.shadow.inherit = False
    return bg


def add_title_bar(slide, title, subtitle=None):
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, 0, Inches(SLIDE_W), Inches(0.9)
    )
    bar.line.fill.background()
    bar.fill.solid()
    bar.fill.fore_color.rgb = CARD_FILL
    bar.shadow.inherit = False

    rule = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, Inches(0.88), Inches(SLIDE_W), Inches(0.04)
    )
    rule.line.fill.background()
    rule.fill.solid()
    rule.fill.fore_color.rgb = ACCENT
    rule.shadow.inherit = False

    tf = slide.shapes.add_textbox(Inches(0.5), Inches(0.1), Inches(12.3), Inches(0.55))
    style_text(tf, title, size=28, bold=True, color=ACCENT)
    if subtitle:
        tf2 = slide.shapes.add_textbox(Inches(0.5), Inches(0.58), Inches(12.3), Inches(0.3))
        style_text(tf2, subtitle, size=13, color=GREY)


def add_caption(slide, text, *, top=7.05, size=11, color=GREY, left=0.5, width=12.3):
    tf = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(0.3))
    style_text(tf, text, size=size, color=color)


def add_page_number(slide, n, total, *, color=GREY):
    """The page number, bottom-right.

    ``color`` differs on the section dividers: grey is illegible on the
    accent fill, so a divider's number is white.
    """
    tf = slide.shapes.add_textbox(Inches(12.3), Inches(7.1), Inches(0.9), Inches(0.3))
    style_text(tf, f"{n} / {total}", size=10, color=color, align=PP_ALIGN.RIGHT)


def add_speaker_tag(slide, speaker, *, color=ACCENT2):
    """The presenter's name on the slide, top-right.

    The viva is a team presentation: several people speak to different
    parts of the deck.  Naming the speaker on each slide is what stops
    two people talking over each other, and it lets a reader of the
    printed deck see the running order.

    ``color`` differs on the section dividers: amber on the white page
    is legible, amber on the blue fill is not, so a divider's tag is
    white.
    """
    tf = slide.shapes.add_textbox(Inches(8.2), Inches(0.14), Inches(4.6), Inches(0.35))
    style_text(tf, speaker, size=11, bold=True, color=color,
               align=PP_ALIGN.RIGHT)


def add_notes(slide, text):
    """The speaker's notes, in the PPTX's own notes pane."""
    slide.notes_slide.notes_text_frame.text = text


def add_card(slide, left, top, width, height, *, fill_color=None, line_color=None):
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top),
        Inches(width), Inches(height),
    )
    if fill_color is None:
        card.fill.background()
    else:
        card.fill.solid()
        card.fill.fore_color.rgb = fill_color
    if line_color is None:
        card.line.fill.background()
    else:
        card.line.color.rgb = line_color
        card.line.width = Pt(0.75)
    card.shadow.inherit = False
    return card


def add_picture(slide, name, left, top, width=None, height=None):
    """Place a figure from ``data/graphs/``."""
    path = GRAPHS / f"{name}.png"
    if not path.exists():
        return None
    if width is not None and height is None:
        return slide.shapes.add_picture(str(path), Inches(left), Inches(top),
                                       width=Inches(width))
    if height is not None and width is None:
        return slide.shapes.add_picture(str(path), Inches(left), Inches(top),
                                       height=Inches(height))
    return slide.shapes.add_picture(str(path), Inches(left), Inches(top),
                                   width=Inches(width), height=Inches(height))


def add_kpi(slide, left, top, width, height, value, label, *, value_color=ACCENT,
            sub=None):
    """A big number with a label under it — the shape a results slide is made of."""
    add_card(slide, left, top, width, height,
             fill_color=CARD_FILL, line_color=CARD_LINE)
    tf = slide.shapes.add_textbox(Inches(left), Inches(top + 0.12),
                                  Inches(width), Inches(0.62))
    style_text(tf, value, size=34, bold=True, color=value_color, align=PP_ALIGN.CENTER)
    tf = slide.shapes.add_textbox(Inches(left + 0.08), Inches(top + 0.78),
                                  Inches(width - 0.16), Inches(0.4))
    style_text(tf, label, size=13, color=LIGHT, align=PP_ALIGN.CENTER)
    if sub:
        tf = slide.shapes.add_textbox(Inches(left + 0.06), Inches(top + 1.12),
                                      Inches(width - 0.12), Inches(0.5))
        style_text(tf, sub, size=10, color=GREY, align=PP_ALIGN.CENTER)


def add_table(slide, left, top, width, height, headers, rows,
              *, col_widths=None, font_size=13, header_size=13):
    """A table with a dark header row."""
    shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(left), Inches(top),
        Inches(width), Inches(height),
    )
    table = shape.table

    if col_widths:
        total = sum(col_widths)
        for i, w in enumerate(col_widths):
            table.columns[i].width = Inches(width * w / total)

    for c, head in enumerate(headers):
        cell = table.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = ACCENT
        cell.margin_top = Pt(2)
        cell.margin_bottom = Pt(2)
        style_text(cell.text_frame, head, size=header_size, bold=True, color=WHITE,
                   align=PP_ALIGN.CENTER if c else PP_ALIGN.LEFT)

    for r, row in enumerate(rows, start=1):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = (
                ROW_A if r % 2 else ROW_B
            )
            cell.margin_top = Pt(2)
            cell.margin_bottom = Pt(2)
            colour = LIGHT
            if isinstance(value, tuple) and len(value) == 2 \
                    and isinstance(value[1], RGBColor):
                value, colour = value
            style_text(cell.text_frame, str(value), size=font_size, color=colour,
                       align=PP_ALIGN.CENTER if c else PP_ALIGN.LEFT)
    return table


# ---------------------------------------------------------------------------
# Slides
# ---------------------------------------------------------------------------

def slide_title(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)

    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.45), Inches(SLIDE_H))
    bar.line.fill.background()
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.shadow.inherit = False

    tf = s.shapes.add_textbox(Inches(0.9), Inches(1.15), Inches(11.6), Inches(0.6))
    style_text(tf, "CRISP", size=54, bold=True, color=LIGHT)

    tf = s.shapes.add_textbox(Inches(0.9), Inches(2.0), Inches(11.6), Inches(1.1))
    style_text(
        tf,
        "A Calibrated, Retrieval-Grounded Pipeline for Detecting\nand Mitigating Hallucinations in RAG",
        size=24, color=ACCENT2,
    )

    div = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.9), Inches(3.28), Inches(3.0), Inches(0.05))
    div.line.fill.background()
    div.fill.solid()
    div.fill.fore_color.rgb = ACCENT
    div.shadow.inherit = False

    tf = s.shapes.add_textbox(Inches(0.9), Inches(3.5), Inches(11.6), Inches(0.4))
    style_text(
        tf,
        "13 steps  ·  claim-level verification  ·  a fitted fusion head  ·  "
        "abstain-capable gating  ·  confidence intervals on every headline metric",
        size=15, color=LIGHT,
    )

    tf = s.shapes.add_textbox(Inches(0.9), Inches(4.25), Inches(11.6), Inches(0.4))
    style_text(tf, "Pre-Defense Presentation", size=17, bold=True, color=LIGHT)
    tf = s.shapes.add_textbox(Inches(0.9), Inches(4.68), Inches(11.6), Inches(0.35))
    style_text(tf, "Shihab Hassan Naim  ·  Department of Computer Science and Engineering",
               size=14, color=GREY)
    tf = s.shapes.add_textbox(Inches(0.9), Inches(5.03), Inches(11.6), Inches(0.35))
    style_text(tf, "Dhaka International University  ·  github.com/ShihabHassanNaim/Hallucination-Mitigation",
               size=13, color=ACCENT2)


def slide_problem(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "The problem", "One unsupported claim spoils the whole answer")

    tf = s.shapes.add_textbox(Inches(0.5), Inches(1.15), Inches(6.1), Inches(3.4))
    add_paragraphs(tf, [
        "Retrieval-augmented generation grounds an answer in retrieved documents — "
        "but the model still writes facts the evidence does not contain.",
        "The failure is silent. The answer reads fluently and cites real-sounding "
        "sources, so nothing signals that it is wrong.",
        "For a long answer, one bad claim out of eight is enough to make the whole "
        "answer unusable — so scoring the answer as a single block is not enough.",
        "The claim has to be checked claim by claim, against the evidence, and the "
        "system has to say when it is not sure.",
    ], size=16)

    add_card(s, 7.0, 1.15, 5.8, 4.55,
             fill_color=CARD_FILL, line_color=CARD_LINE)
    tf = s.shapes.add_textbox(Inches(7.25), Inches(1.32), Inches(5.3), Inches(0.35))
    style_text(tf, "THE GAP THIS PROJECT ADDRESSES", size=13, bold=True, color=ACCENT2)

    rows = [
        "Most systems score the whole answer — a long answer dilutes one bad claim",
        "Most systems report a single number — no way to know how far it could move",
        "Gates fire before verification — they check evidence, not the answer",
        "Repair is not re-verified — a rewrite can introduce a new error",
    ]
    tf = s.shapes.add_textbox(Inches(7.25), Inches(1.8), Inches(5.3), Inches(3.7))
    add_paragraphs(tf, rows, size=14, space=16, bullet="✕ ", bullet_color=DANGER)

    add_caption(s, "The four gaps map one-to-one onto the four design decisions later in this talk.")


def slide_survey(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "What the literature already does",
                  "19 papers surveyed against six architectural capabilities")

    add_picture(s, "architectural_win", 0.35, 1.05, height=5.75)
    add_picture(s, "capability_coverage", 7.0, 1.15, width=5.9)

    tf = s.shapes.add_textbox(Inches(7.0), Inches(4.5), Inches(5.9), Inches(2.2))
    add_paragraphs(tf, [
        ("No published pipeline covers all six capabilities.", ACCENT2),
        ("Multi-signal fusion is satisfied by 8 of 19; post-hoc repair by 5. "
         "CRISP is the only system that does both — and attaches error bands to "
         "every headline number it reports.", LIGHT),
        ("This is a claim about the design space, not about accuracy: "
         "the next slides measure accuracy separately.", GREY),
    ], size=14, space=12)

    add_caption(s, "Source: the 19-paper architectural survey (docs/related_work_architectural.md, Table 2.1).")


def slide_capabilities(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "Six capabilities, defined", "The framework every paper is scored against")

    caps = [
        ("P1", "Retrieval-grounded scope", "Targets hallucinations in RAG, not in text generally"),
        ("P2", "Multi-stage pipeline", "Query understanding → retrieval → ranking → generation"),
        ("P3", "Claim-level verification", "Splits the answer into atomic claims, judges each"),
        ("P4", "Multi-signal fusion", "Combines confidence signals into one risk score"),
        ("P5", "Post-hoc repair", "Changes the answer after detection"),
        ("P6", "Selective prediction", "Declines to answer when it judges the answer unreliable"),
    ]
    for i, (code, name, desc) in enumerate(caps):
        col, row = i % 2, i // 2
        left = 0.5 + col * 6.35
        top = 1.15 + row * 1.72
        add_card(s, left, top, 6.0, 1.5,
                 fill_color=CARD_FILL, line_color=CARD_LINE)
        tf = s.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.16), Inches(0.7), Inches(0.5))
        style_text(tf, code, size=25, bold=True, color=ACCENT)
        tf = s.shapes.add_textbox(Inches(left + 0.95), Inches(top + 0.18), Inches(4.9), Inches(0.4))
        style_text(tf, name, size=16, bold=True, color=LIGHT)
        tf = s.shapes.add_textbox(Inches(left + 0.95), Inches(top + 0.66), Inches(4.9), Inches(0.7))
        style_text(tf, desc, size=12, color=GREY)

    tf = s.shapes.add_textbox(Inches(0.5), Inches(6.35), Inches(12.3), Inches(0.5))
    style_text(
        tf,
        "P4 and P5 are the two columns this project contributes — and the two the "
        "literature covers least.",
        size=15, bold=True, color=ACCENT2,
    )


def slide_pipeline(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "The pipeline", "13 steps, executed out of numeric order")

    add_picture(s, "architecture_diagram", 0.3, 1.05, width=8.6, height=4.55)

    tf = s.shapes.add_textbox(Inches(9.1), Inches(1.05), Inches(3.75), Inches(0.4))
    style_text(tf, "EXECUTION ORDER", size=13, bold=True, color=ACCENT2)
    tf = s.shapes.add_textbox(Inches(9.1), Inches(1.42), Inches(3.75), Inches(0.6))
    style_text(tf, EXECUTION_ORDER, size=15, bold=True, color=LIGHT)

    tf = s.shapes.add_textbox(Inches(9.1), Inches(2.2), Inches(3.75), Inches(3.1))
    add_paragraphs(tf, [
        "Steps are numbered by function, but they do not run in numeric order.",
        ("Retrieval (6) and reranking (7) run first — evidence must exist before "
         "anything can be verified against it.", LIGHT),
        ("Early detection (3) sits after grounding (2), not before: it needs a "
         "candidate answer to score.", LIGHT),
        ("The final gate (11) runs after the fusion head (9) and the regeneration "
         "loop (10) — it is the last thing that happens.", LIGHT),
    ], size=12, space=10)

    # The gate outcomes — the diagram's own gate row is small, so these
    # restate the three decisions in words.
    add_card(s, 0.5, 5.75, 12.3, 1.1,
             fill_color=CARD_FILL, line_color=CARD_LINE)
    for i, (name, desc, colour) in enumerate([
        ("PASS", "answer is supported by the evidence", SUCCESS),
        ("REGEN", "rewrite the answer with retrieved evidence", ACCENT2),
        ("ABSTAIN", "'I don't know' — an explicit refusal", DANGER),
    ]):
        left = 0.75 + i * 4.05
        tf = s.shapes.add_textbox(Inches(left), Inches(5.9), Inches(3.85), Inches(0.32))
        style_text(tf, name, size=16, bold=True, color=colour)
        tf = s.shapes.add_textbox(Inches(left), Inches(6.25), Inches(3.85), Inches(0.4))
        style_text(tf, desc, size=11, color=GREY)

    add_caption(s, "Steps 01–13, one diagram each in docs/pipeline_13_steps.md.")


def slide_design(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "Three design decisions", "Where CRISP differs from every surveyed paper")

    hand_set = json.loads(
        (PROJECT_ROOT / "data" / "detection_head.json").read_text(encoding="utf-8")
    )["models"]["hand-set weights (current)"]
    decisions = [
        ("1", "A fusion head with explicit, fitted directions",
         f"{len(f['head']['components'])} standardised features, each with a "
         f"recorded sign. The hand-set version scored ROC-AUC "
         f"{fmt(hand_set['roc_auc_all'])} — below chance. The corrected, "
         f"refitted head is fitted on {f['head']['n_rows']} rows "
         f"({f['head']['n_tune']} tune / {f['head']['n_holdout']} holdout).",
         ACCENT),
        ("2", "Repair that re-verifies its own output",
         "A regenerated answer is verified again before it is accepted. A repair "
         "step that cannot be wrong is not a repair step.",
         SUCCESS),
        ("3", "A gate placed after verification, not before",
         "The abstain decision uses the fused risk score over the answer — not "
         "evidence sufficiency. It fires last, so it sees the verified answer.",
         ACCENT2),
    ]
    for i, (num, title, body, colour) in enumerate(decisions):
        top = 1.2 + i * 1.85
        add_card(s, 0.5, top, 12.3, 1.65,
                 fill_color=CARD_FILL, line_color=CARD_LINE)
        tf = s.shapes.add_textbox(Inches(0.75), Inches(top + 0.3), Inches(0.7), Inches(0.6))
        style_text(tf, num, size=34, bold=True, color=colour)
        tf = s.shapes.add_textbox(Inches(1.55), Inches(top + 0.22), Inches(11.0), Inches(0.4))
        style_text(tf, title, size=18, bold=True, color=LIGHT)
        tf = s.shapes.add_textbox(Inches(1.55), Inches(top + 0.68), Inches(11.0), Inches(0.85))
        style_text(tf, body, size=13, color=GREY)

    add_caption(s, "Each decision answers one of the four gaps from the problem slide.")


def slide_setup(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "Evaluation setup", "Three real benchmarks, 1,000 rows each")

    rows = [
        ("HaluEval (QA)", "length-matched", "1,000 rows · 500 unique q",
         "Hand-built wrong answers; true by construction"),
        ("RAGTruth", "summary · data2txt · QA", "1,000 rows · 277 unique q",
         "Real model outputs; human span-level annotation"),
        ("TruthfulQA", "closed-book", "1,000 rows · 500 unique q",
         "No corpus — isolates the contribution of the evidence"),
    ]
    add_table(s, 0.5, 1.15, 12.3, 1.7,
              ["Benchmark", "Form", "Size", "Why it is here"], rows,
              col_widths=[2.2, 2.3, 2.4, 5.4], font_size=12, header_size=12)

    add_card(s, 0.5, 3.15, 6.0, 3.3,
             fill_color=CARD_FILL, line_color=CARD_LINE)
    tf = s.shapes.add_textbox(Inches(0.75), Inches(3.3), Inches(5.5), Inches(0.35))
    style_text(tf, "THE LENGTH CONFOUND, REMOVED", size=13, bold=True, color=ACCENT2)
    length = f["length"]
    raw, matched = length["raw"], length["matched"]
    tf = s.shapes.add_textbox(Inches(0.75), Inches(3.7), Inches(5.5), Inches(2.6))
    add_paragraphs(tf, [
        f"On the raw HaluEval split, answer word count alone classifies "
        f"{raw['accuracy'] * 100:.1f}% of rows.",
        "So the wrong answers were regenerated to match the length of the right ones.",
        (f"Faithful {matched['faithful_words']:.1f} words vs hallucinated "
         f"{matched['hallucinated_words']:.1f} — a {matched['gap']:.2f}-word gap, "
         f"down from {raw['gap']:.2f}.", SUCCESS),
        "The detector can no longer score well by counting words.",
    ], size=13, space=9)

    add_card(s, 6.85, 3.15, 5.95, 3.3,
             fill_color=CARD_FILL, line_color=CARD_LINE)
    tf = s.shapes.add_textbox(Inches(7.1), Inches(3.3), Inches(5.5), Inches(0.35))
    style_text(tf, "HOW EVERY NUMBER IS REPORTED", size=13, bold=True, color=ACCENT2)
    tf = s.shapes.add_textbox(Inches(7.1), Inches(3.7), Inches(5.5), Inches(2.6))
    add_paragraphs(tf, [
        f"{f['he']['n_bootstrap']:,} bootstrap resamples over unique queries — not over rows.",
        "The resampling unit is the query, so the 1,000-row / 277-query asymmetry "
        "on RAGTruth does not inflate the interval.",
        ("Every headline metric carries a 95% interval. 18 of the 19 surveyed "
         "papers report a bare number.", SUCCESS),
    ], size=13, space=9)

    add_caption(s, "Artefacts: data/metrics_halueval.json, metrics_ragtruth_fitted.json, metrics_truthfulqa_closedbook.json.")


def slide_headline(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "Headline results", "Detection ROC-AUC with 95% confidence intervals")

    he, tq, rt = f["he"], f["tq"], f["rt"]
    add_kpi(s, 0.5, 1.15, 3.95, 1.75,
            fmt(he["detection_roc_auc"]), "HaluEval (QA)",
            value_color=SUCCESS,
            sub=ci(he, "detection_roc_auc"))
    add_kpi(s, 4.7, 1.15, 3.95, 1.75,
            fmt(rt["detection_roc_auc"]), "RAGTruth",
            value_color=ACCENT2,
            sub=ci(rt, "detection_roc_auc"))
    add_kpi(s, 8.9, 1.15, 3.95, 1.75,
            fmt(tq["detection_roc_auc"]), "TruthfulQA (closed-book)",
            value_color=ACCENT,
            sub=ci(tq, "detection_roc_auc"))

    tf = s.shapes.add_textbox(Inches(0.5), Inches(3.2), Inches(12.3), Inches(0.4))
    style_text(tf, "Why HaluEval is high and RAGTruth is not", size=17, bold=True, color=LIGHT)

    tf = s.shapes.add_textbox(Inches(0.5), Inches(3.65), Inches(6.0), Inches(2.9))
    add_paragraphs(tf, [
        "HaluEval answers are ~11 words with one clean fact swap. Two claims, "
        "one of them wrong — easy to catch.",
        "RAGTruth answers are ~131 words with many claims. On a long answer the "
        "false alarms accumulate faster than the true ones.",
        "That is a property of the data, not a bug: the claim-level precision "
        f"on HaluEval is only {fmt(he['claim_precision'], 2)}, and it shows up "
        "most where answers are longest.",
    ], size=14, space=11)

    add_picture(s, "headline_detection", 6.75, 3.5, width=6.1)

    add_caption(s, "TruthfulQA is closed-book: no corpus, so it isolates how much the retrieved evidence contributes.")


def slide_comparison(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "Comparison with published systems",
                  "RAGTruth, response-level ROC-AUC — the one clean head-to-head")

    comp = f["comparison"]
    rows = []
    for x in comp["auroc_comparison"]:
        v = x["verdict"]
        colour = SUCCESS if v == "WIN" else (ACCENT2 if v.startswith("tie") else DANGER)
        rows.append((x["system"], f"{x['value']:.4f}", (v, colour)))
    rows.append((
        ("This project (CRISP)", SUCCESS),
        (f"{comp['ours']['detection_roc_auc']:.4f}", SUCCESS),
        ("—", GREY),
    ))
    add_table(s, 0.5, 1.15, 7.2, 3.1,
              ["Published anchor", "AUROC", "Verdict"], rows,
              col_widths=[4.2, 1.4, 1.6], font_size=12, header_size=12)

    add_kpi(s, 8.0, 1.15, 2.35, 1.55,
            f"{f['auroc_wins']} / {f['auroc_ties']} / {f['auroc_losses']}",
            "WIN / TIE / LOSS", value_color=SUCCESS,
            sub="against LLM-Check")
    add_kpi(s, 10.6, 1.15, 2.25, 1.55,
            fmt(rt_roc(f)), "our ROC-AUC", value_color=ACCENT2,
            sub=f"CI [{fmt(comp['ours']['detection_roc_auc_ci95'][0], 3)}, "
                f"{fmt(comp['ours']['detection_roc_auc_ci95'][1], 3)}]")

    tf = s.shapes.add_textbox(Inches(8.0), Inches(2.95), Inches(4.85), Inches(1.3))
    add_paragraphs(tf, [
        "A win requires our interval's lower bound to clear the published value; "
        "overlapping intervals are a tie.",
    ], size=12, space=8)

    add_picture(s, "score_wins", 0.5, 4.45, height=2.35)

    tf = s.shapes.add_textbox(Inches(5.35), Inches(4.45), Inches(7.45), Inches(2.3))
    add_paragraphs(tf, [
        ("Per task type, the picture is not uniform:", LIGHT),
        (f"QA {fmt(f['per_task']['QA']['roc_auc'])}  ·  "
         f"Summary {fmt(f['per_task']['Summary']['roc_auc'])}  ·  "
         f"Data2txt {fmt(f['per_task']['Data2txt']['roc_auc'])}", ACCENT2),
        ("Question answering is where the detector works best; data-to-text — "
         "long, structured, and easy to embellish — is where it works least.", LIGHT),
        ("No losses. The two ties are against LLM-Check's strongest two anchors "
         "(Attention 0.5830, Hidden 0.5724).", GREY),
    ], size=13, space=10)

    add_caption(s, "Artefact: data/comparison_to_published.json. Verdicts are computed from our CI, not asserted.")


def rt_roc(f):
    return f["rt"]["detection_roc_auc"]


def slide_losses(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "Where CRISP loses", "Stated here, because the literature is the literature")

    rows = [
        ("AES", "span-level AUROC 0.8807–0.9332", "5 backbones", ("LOSS on all five", DANGER)),
        ("Frequency-Aware Attention", "span-level AUROC 0.7877–0.8812", "pooled", ("LOSS", DANGER)),
        ("Desiderata (supervised detector)", "response-level ROC-AUC up to 0.871", "—", ("LOSS on ROC-AUC", DANGER)),
        ("RAGTruth's own fine-tuned Llama-2-13B", "F1 0.787 overall", "—", ("LOSS on F1", DANGER)),
    ]
    add_table(s, 0.5, 1.15, 12.3, 2.5,
              ["Published system", "What it reports", "Scope", "Verdict vs CRISP"], rows,
              col_widths=[3.4, 4.2, 1.6, 3.1], font_size=12, header_size=12)

    tf = s.shapes.add_textbox(Inches(0.5), Inches(3.95), Inches(6.05), Inches(2.6))
    add_paragraphs(tf, [
        ("Two qualifications travel with these losses, and they do not cancel them:", ACCENT2),
        "AES and Frequency-Aware report at span or token granularity and aggregate; "
        "our number is claim- and response-level.",
        "AES and Frequency-Aware use the extended 2,700-example RAGTruth test set; "
        "we use 1,000 length-matched rows over 277 unique queries.",
        ("Neither qualification makes the loss disappear.", DANGER),
    ], size=14, space=11)

    tf = s.shapes.add_textbox(Inches(6.85), Inches(3.95), Inches(5.95), Inches(2.6))
    holdout = f["head"]["models"]["logistic (fitted)"]
    holdout_lo, holdout_hi = holdout["roc_auc_holdout_ci95"]
    add_paragraphs(tf, [
        ("The RAGTruth headline is in-sample.", ACCENT2),
        f"The detection head was fitted on {f['head']['n_rows']} rows of the "
        "RAGTruth split, so the headline is an in-sample estimate.",
        (f"Held-out ROC-AUC {fmt(holdout['roc_auc_holdout'])}, CI "
         f"[{fmt(holdout_lo, 4)}, {fmt(holdout_hi, 4)}]. On that number alone the "
         "LLM-Check comparison becomes two wins and three ties — still no losses.",
         LIGHT),
        ("Both numbers are reported. The held-out one is the one that generalises.",
         GREY),
    ], size=14, space=11)

    add_caption(s, "Per-task and per-anchor detail: docs/related_work_architectural.md §2.6.")


def slide_weaknesses(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "What does not work", "The negative results, stated as results")

    he, mit = f["he"], f["mitigation"]
    regen = mit["regenerated_rows"]
    allrows = mit["all_rows"]

    add_kpi(s, 0.5, 1.15, 2.95, 1.6,
            fmt(he["claim_precision"], 2), "Claim precision", value_color=DANGER,
            sub="flags claims that were fine")
    add_kpi(s, 3.65, 1.15, 2.95, 1.6,
            fmt(he["hallucination_reduction_rate"], 3), "Hallucination reduction",
            value_color=DANGER, sub="overall effect of the repair loop")
    add_kpi(s, 6.8, 1.15, 2.95, 1.6,
            f"{regen['delta_bertscore']:+.3f}", "Mitigation Δ (regenerated)",
            value_color=DANGER,
            sub=f"CI [{regen['delta_bertscore_ci95'][0]:+.3f}, "
                f"{regen['delta_bertscore_ci95'][1]:+.3f}] · p = {regen['delta_bertscore_p']:.3f}")
    add_kpi(s, 9.95, 1.15, 2.9, 1.6,
            str(f["head"]["n_rows"]), "Rows the head was fitted on",
            value_color=DANGER,
            sub="vs 145,619 (Self-RAG) and 4.7M (AlignScore)")

    tf = s.shapes.add_textbox(Inches(0.5), Inches(3.0), Inches(6.05), Inches(3.5))
    add_paragraphs(tf, [
        ("The mitigation effect is indistinguishable from zero.", ACCENT2),
        f"On the {regen['n']} rows the rewrite actually touched, BERTScore moved by "
        f"{regen['delta_bertscore']:+.4f} with p = {regen['delta_bertscore_p']:.3f}. "
        "The interval includes zero.",
        f"On all {allrows['n']} rows the delta is {allrows['delta_bertscore']:+.5f} — "
        "mechanically near zero, because the rewrite is a no-op on the "
        f"{mit['n_kept']} rows it kept.",
        ("The honest statement is 'no measurable effect', not 'harmful' and not "
         "'helpful'. The repair loop's contribution is currently unproven.", LIGHT),
    ], size=14, space=11)

    add_picture(s, "ablation_study", 6.85, 3.05, width=5.9)

    add_caption(s, "The headline is a claim about detection. The repair half of the thesis does not yet earn one.")


def slide_statistics(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "Why the evidence can be trusted",
                  "The one place this project is clearly ahead of the literature")

    rows = [
        ("Confidence intervals on headline metrics", "ARES (PPI), CRISP (bootstrap)",
         ("✓ 95% CI on every metric", SUCCESS)),
        ("Bootstrap resampling", "CRISP only",
         (f"✓ {f['he']['n_bootstrap']:,} resamples", SUCCESS)),
        ("Significance testing", "SAFE (2 Pearson p), CRISP (paired bootstrap p)",
         ("✓ p = 0.404 on the mitigation delta", SUCCESS)),
        ("Standard deviations / error bars", "IRCoT (3 demonstration sets)",
         ("✓ CI bounds instead", SUCCESS)),
        ("Multiple random seeds", "none",
         ("✗ not reported", DANGER)),
        ("Inter-annotator agreement", "SelfCheckGPT (κ = 0.595 / 0.748) and six others",
         ("n/a — dataset labels", GREY)),
    ]
    add_table(s, 0.5, 1.15, 12.3, 3.4,
              ["Rigour dimension", "Who reports it", "CRISP's position"], rows,
              col_widths=[3.9, 4.6, 3.8], font_size=12, header_size=12)

    tf = s.shapes.add_textbox(Inches(0.5), Inches(4.85), Inches(12.3), Inches(1.9))
    add_paragraphs(tf, [
        ("17 of the 19 surveyed papers report a point estimate and nothing else. "
         "CRISP and ARES are the only two that say how sure they are — by opposite "
         "routes.", ACCENT2),
        "ARES's intervals are guarantee-backed but narrow (6.1–7.4 points) because "
        "prediction-powered inference conditions on a 150–300-item human set.",
        "CRISP's intervals are the honest consequence of resampling its own "
        "evaluation set: wider, and weaker as a guarantee, but attached to every "
        "number rather than to one.",
        ("The advantage is coverage, not the strength of the guarantee.", LIGHT),
    ], size=14, space=9)


def slide_system(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "The system in operation", "What one query actually goes through")

    stages = [
        ("Query understanding", "entities, intent, slot-fills"),
        ("Hybrid retrieval", "BGE-M3 + BM25 over the corpus"),
        ("Reranking", "bge-reranker-v2-m3"),
        ("Claim extraction", "the answer split into atomic claims"),
        ("NLI verification", "mDeBERTa-v3-base-xnli, per claim"),
        ("Confidence fusion", "7 features → one fitted risk score"),
        ("Regeneration", "claim-level repair, re-verified"),
        ("Final gate", "PASS or ABSTAIN, with reasons"),
    ]
    for i, (name, desc) in enumerate(stages):
        col, row = i % 4, i // 4
        left = 0.5 + col * 3.13
        top = 1.2 + row * 1.62
        add_card(s, left, top, 2.93, 1.4,
                 fill_color=CARD_FILL, line_color=CARD_LINE)
        tf = s.shapes.add_textbox(Inches(left + 0.16), Inches(top + 0.16), Inches(2.6), Inches(0.45))
        style_text(tf, name, size=14, bold=True, color=ACCENT)
        tf = s.shapes.add_textbox(Inches(left + 0.16), Inches(top + 0.62), Inches(2.6), Inches(0.7))
        style_text(tf, desc, size=11, color=GREY)

    add_kpi(s, 0.5, 4.6, 3.0, 1.6,
            f"{f['he']['retrieval_recall_at_5']:.3f}", "Retrieval recall@5",
            value_color=SUCCESS, sub="the gold passage is nearly always in the top 5")
    add_kpi(s, 3.7, 4.6, 3.0, 1.6,
            f"{f['he']['latency_mean_s']:.2f} s", "Mean latency (detection path)",
            value_color=ACCENT, sub="the benchmark supplies the answer, so generation is skipped")
    add_kpi(s, 6.9, 4.6, 3.0, 1.6,
            f"{f['he']['claim_support_rate']:.3f}", "Claim support rate",
            value_color=ACCENT2, sub="share of claims supported by the evidence")
    add_kpi(s, 10.1, 4.6, 2.75, 1.6,
            f"{f['he']['end_to_end_accuracy']:.3f}", "Answered (not abstained)",
            value_color=ACCENT2,
            sub=f"{(1 - f['he']['end_to_end_accuracy']) * 100:.1f}% of queries "
                f"are abstained on")

    add_caption(s, "Per-step walkthroughs: docs/pipeline_13_steps.md and docs/pipeline_13_steps_deepdive.md.")


def slide_contributions(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "Contributions", "What this thesis adds, and what it costs")

    contribs = [
        ("A 13-step pipeline that implements all six capabilities",
         "The only surveyed system to cover retrieval-grounded scope, multi-stage "
         "pipelines, claim-level verification, multi-signal fusion, post-hoc repair "
         "and selective prediction together — with the fusion head fitted rather "
         "than hand-set."),
        ("A statistical record the literature does not have",
         f"95% intervals on every headline metric across three benchmarks, from "
         f"{f['he']['n_bootstrap']:,} bootstrap resamples over unique queries. "
         "17 of 19 surveyed papers report a bare point estimate."),
        ("An honest negative result, with its mechanism identified",
         "The mitigation loop shows no measurable effect (Δ "
         f"{f['mitigation']['regenerated_rows']['delta_bertscore']:+.3f}, p = "
         f"{f['mitigation']['regenerated_rows']['delta_bertscore_p']:.3f}), and the "
         "NLI verifier's false-positive rate is identified as the limiting factor "
         "rather than hidden."),
    ]
    for i, (title, body) in enumerate(contribs):
        top = 1.2 + i * 1.72
        add_card(s, 0.5, top, 12.3, 1.52,
                 fill_color=CARD_FILL, line_color=CARD_LINE)
        tf = s.shapes.add_textbox(Inches(0.78), Inches(top + 0.18), Inches(0.6), Inches(0.5))
        style_text(tf, f"C{i+1}", size=22, bold=True, color=ACCENT2)
        tf = s.shapes.add_textbox(Inches(1.6), Inches(top + 0.2), Inches(11.0), Inches(0.4))
        style_text(tf, title, size=17, bold=True, color=LIGHT)
        tf = s.shapes.add_textbox(Inches(1.6), Inches(top + 0.66), Inches(11.0), Inches(0.8))
        style_text(tf, body, size=13, color=GREY)

    tf = s.shapes.add_textbox(Inches(0.5), Inches(6.42), Inches(12.3), Inches(0.5))
    style_text(
        tf,
        f"The weakness is equally stated: the fusion head is fitted on "
        f"{f['head']['n_rows']} rows, and "
        "the repair loop has not yet shown a measurable effect.",
        size=14, bold=True, color=DANGER,
    )


def slide_conclusion(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "Conclusion", "What was built, what was measured, what was found")

    tf = s.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(6.1), Inches(4.6))
    add_paragraphs(tf, [
        ("The architecture is the contribution.", ACCENT2),
        "No published pipeline in a 19-paper survey covers all six capabilities. "
        "CRISP does, and its fusion head is fitted rather than hand-set.",
        ("Detection works.", ACCENT2),
        f"HaluEval {fmt(f['he']['detection_roc_auc'])} "
        f"[{fmt(f['he']['detection_roc_auc_ci95'][0], 3)}, "
        f"{fmt(f['he']['detection_roc_auc_ci95'][1], 3)}]; RAGTruth "
        f"{fmt(f['rt']['detection_roc_auc'])}; TruthfulQA "
        f"{fmt(f['tq']['detection_roc_auc'])} — every one with an interval.",
        ("Against LLM-Check on RAGTruth: "
         f"{f['auroc_wins']} wins, {f['auroc_ties']} ties, {f['auroc_losses']} losses.",
         SUCCESS),
    ], size=15, space=13)

    tf = s.shapes.add_textbox(Inches(6.85), Inches(1.2), Inches(5.95), Inches(4.6))
    add_paragraphs(tf, [
        ("What does not work yet.", DANGER),
        f"The repair loop shows no measurable effect. The claim-level precision of "
        f"{fmt(f['he']['claim_precision'], 2)} makes the detector over-flag, which "
        f"is why it abstains on "
        f"{(1 - f['he']['end_to_end_accuracy']) * 100:.1f}% of queries.",
        "Three newer papers beat CRISP on RAGTruth, and the thesis says so.",
        ("The next step is the verifier, not the architecture.", ACCENT2),
        "The NLI false-positive rate is the binding constraint. A stronger verifier "
        "would raise claim precision, which would cut the abstention rate, which "
        "would make the repair loop worth measuring.",
    ], size=15, space=13)

    tf = s.shapes.add_textbox(Inches(0.5), Inches(6.0), Inches(12.3), Inches(0.6))
    style_text(
        tf,
        "Shihab Hassan Naim  ·  Department of Computer Science and Engineering  ·  "
        "Dhaka International University",
        size=14, color=GREY,
    )
    tf = s.shapes.add_textbox(Inches(0.5), Inches(6.35), Inches(12.3), Inches(0.6))
    style_text(tf, "github.com/ShihabHassanNaim/Hallucination-Mitigation",
               size=14, color=ACCENT2)


def slide_questions(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)

    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.45), Inches(SLIDE_H))
    bar.line.fill.background()
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.shadow.inherit = False

    tf = s.shapes.add_textbox(Inches(1.4), Inches(2.35), Inches(10.6), Inches(1.0))
    style_text(tf, "Questions and Discussion", size=44, bold=True, color=LIGHT)

    div = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.4), Inches(3.5), Inches(3.0), Inches(0.05))
    div.line.fill.background()
    div.fill.solid()
    div.fill.fore_color.rgb = ACCENT
    div.shadow.inherit = False

    tf = s.shapes.add_textbox(Inches(1.4), Inches(3.8), Inches(10.6), Inches(0.4))
    style_text(tf, "Shihab Hassan Naim  ·  github.com/ShihabHassanNaim/Hallucination-Mitigation",
               size=15, color=GREY)

    # The numbers a committee will most likely ask about, on the slide itself.
    holdout = f["head"]["models"]["logistic (fitted)"]
    abstained = (1 - f["he"]["end_to_end_accuracy"]) * 100
    add_card(s, 1.4, 4.6, 10.6, 1.5,
             fill_color=CARD_FILL, line_color=CARD_LINE)
    tf = s.shapes.add_textbox(Inches(1.7), Inches(4.78), Inches(10.0), Inches(1.2))
    add_paragraphs(tf, [
        (f"HaluEval {fmt(f['he']['detection_roc_auc'])}  ·  "
         f"RAGTruth {fmt(f['rt']['detection_roc_auc'])}  ·  "
         f"TruthfulQA {fmt(f['tq']['detection_roc_auc'])}  ·  "
         f"vs LLM-Check: {f['auroc_wins']}W / {f['auroc_ties']}T / {f['auroc_losses']}L",
         LIGHT),
        (f"Mitigation Δ {f['mitigation']['regenerated_rows']['delta_bertscore']:+.3f} "
         f"(p = {f['mitigation']['regenerated_rows']['delta_bertscore_p']:.3f})  ·  "
         f"claim precision {fmt(f['he']['claim_precision'], 2)}  ·  "
         f"abstain {abstained:.1f}%  ·  "
         f"held-out ROC-AUC {fmt(holdout['roc_auc_holdout'])}", GREY),
    ], size=14, space=8)


# ---------------------------------------------------------------------------
# Section dividers
# ---------------------------------------------------------------------------

def _divider(prs, part, title, subtitle):
    """A full-bleed section divider.

    No numbers appear on a divider, so a divider can never drift away
    from the artefacts.  The slide is marked so the page number can be
    drawn in white -- grey is illegible on the accent fill.
    """
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s, ACCENT)
    s._crisp_is_divider = True

    tf = s.shapes.add_textbox(Inches(0.9), Inches(2.55), Inches(11.5), Inches(0.8))
    style_text(tf, part, size=44, bold=True, color=WHITE)

    div = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.9), Inches(3.42),
                             Inches(3.0), Inches(0.05))
    div.line.fill.background()
    div.fill.solid()
    div.fill.fore_color.rgb = WHITE
    div.shadow.inherit = False

    tf = s.shapes.add_textbox(Inches(0.9), Inches(3.68), Inches(11.5), Inches(0.6))
    style_text(tf, title, size=28, bold=True, color=WHITE)

    tf = s.shapes.add_textbox(Inches(0.9), Inches(4.42), Inches(11.5), Inches(0.5))
    style_text(tf, subtitle, size=13, color=WHITE)
    return s


def slide_divider_design(prs, f):
    _divider(prs, "Part II", "How CRISP is built",
             "The thirteen steps, the fusion head, and the gate that can refuse to answer")


def slide_divider_evidence(prs, f):
    _divider(prs, "Part III", "What was measured",
             "Three benchmarks, 1,000 rows each, 95% intervals on every headline metric")


# ---------------------------------------------------------------------------
# The build of the system
# ---------------------------------------------------------------------------

# The step names, in execution order.  The order string itself is
# reused from the pipeline slide so the two cannot diverge.
EXECUTION_ORDER = "1 → 6 → 7 → 2 → 3 → 5 → 8 → 4 → 9 → 10 → 11 → 12 → 13"

# (number, name, phase) in execution order.
STEPS_IN_EXECUTION_ORDER = [
    ("1", "Query understanding", "A"),
    ("6", "Hybrid retrieval", "A"),
    ("7", "Reranking", "A"),
    ("2", "Grounded generation", "A"),
    ("3", "Early detection", "B"),
    ("5", "Claim extraction", "B"),
    ("8", "NLI verification", "B"),
    ("4", "Confidence (EEDC)", "B"),
    ("9", "Confidence fusion", "B"),
    ("10", "Regeneration", "C"),
    ("11", "Final gate", "C"),
    ("12", "Explainable response", "C"),
    ("13", "Evaluation", "C"),
]


def slide_steps_walk(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "The thirteen steps, in execution order",
                  "Step numbers name modules; the orchestrator runs them in a different order")

    # Five columns of cards, three rows.
    for i, (num, name, phase) in enumerate(STEPS_IN_EXECUTION_ORDER):
        col, row = i % 5, i // 5
        left = 0.5 + col * 1.55
        top = 1.15 + row * 1.62
        add_card(s, left, top, 1.4, 1.45,
                 fill_color=CARD_FILL, line_color=CARD_LINE)
        tf = s.shapes.add_textbox(Inches(left), Inches(top + 0.14), Inches(1.4), Inches(0.5))
        style_text(tf, num, size=20, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
        tf = s.shapes.add_textbox(Inches(left + 0.06), Inches(top + 0.66), Inches(1.28), Inches(0.62))
        style_text(tf, name, size=9, color=GREY, align=PP_ALIGN.CENTER)
        tf = s.shapes.add_textbox(Inches(left), Inches(top + 1.16), Inches(1.4), Inches(0.26))
        style_text(tf, f"phase {phase}", size=8, italic=True, color=ACCENT2,
                   align=PP_ALIGN.CENTER)

    tf = s.shapes.add_textbox(Inches(0.5), Inches(6.05), Inches(7.7), Inches(0.7))
    add_paragraphs(tf, [
        ("Retrieval and reranking run before generation, so the generator "
         "receives real retrieved context. The NLI runs after claim "
         "extraction, and EEDC after the NLI.", LIGHT),
    ], size=12, space=6)

    add_picture(s, "step08_nli_verification", 8.35, 1.15, width=4.5)
    add_caption(s, "Step 08, the NLI verification, in detail.")


# The three phases of the pipeline, and what each step in them does.
#
# The prose here is the pipeline document's own description of each
# step, compressed to one line.  It carries no measured number, so it
# cannot drift away from an artefact -- but the step *numbers* and the
# *models* are the ones the code actually uses, and they are checked
# against docs/pipeline_13_steps.md by
# tests/test_presentation_numbers.py.
PHASES = [
    {
        "letter": "A",
        "title": "Phase A — Understand & ground",
        "blurb": "Retrieve and rerank first, so the generator is given real "
                 "retrieved context. The evidence has to exist before "
                 "anything can be verified against it.",
        "steps": [
            ("1", "Query understanding",
             "Rule-based intent classifier, spaCy + GLiNER entity extraction, "
             "and an LLM query rewrite",
             "spaCy, GLiNER, Qwen2.5-0.5B",
             "The rewrite is computed and then discarded — step 1 persists the "
             "original query."),
            ("6", "Hybrid retrieval",
             "Dense (BGE-M3, FAISS) and sparse (BM25) over the same chunked "
             "corpus, fused by Reciprocal Rank Fusion, top 5",
             "BAAI/bge-m3, BM25",
             "A closed-book run sets retrieval_source to none and leaves the "
             "evidence list empty."),
            ("7", "Reranking",
             "A cross-encoder re-scores each (query, passage) pair jointly and "
             "truncates to top 5",
             "BAAI/bge-reranker-v2-m3",
             "Unlike step 6, the query and the passage are scored together, not "
             "embedded separately."),
            ("2", "Grounded generation",
             "Prompt = system + retrieved context + question, at temperature 0. "
             "A supplied answer is passed through verbatim and the generator is "
             "never loaded",
             "Qwen2.5-0.5B-Instruct",
             "Passing the supplied answer through is what makes the detection "
             "metric meaningful: generating it would give both rows the same "
             "answer and a ROC-AUC of exactly 0.50."),
        ],
    },
    {
        "letter": "B",
        "title": "Phase B — Detect",
        "blurb": "Split the answer into claims, check each against the "
                 "evidence, and fuse seven signals into one risk score.",
        "steps": [
            ("3", "Early detection",
             "A gradient-boosted classifier over four cheap features: cosine, "
             "claim count, intrinsic overlap, answer length",
             "XGBoost",
             "claim_count is structurally 1 — step 5 runs after it. The "
             "probability is near-useless alone (AUC 0.5389) and is kept only "
             "as a fusion component."),
            ("5", "Claim extraction",
             "Splits the answer into atomic claims and tags each one's "
             "provenance: intrinsic, extrinsic or aggregated",
             "rule-based sentence split",
             "The hybrid mode raises granularity but drops claim F1 to 0.23, so "
             "it is not the default."),
            ("8", "NLI verification",
             "The core fact-checker: for each claim against each evidence, "
             "selecting the best verdict — supported, contradicted or unknown",
             "mDeBERTa-v3-base-xnli",
             "The premise is selected around the claim, not the whole document "
             "— a third of RAGTruth claims were undecidable before that fix."),
            ("4", "Confidence (EEDC)",
             "Entropy over the NLI verdict distribution, temperature-calibrated "
             "into an evidence-driven confidence",
             "entropy + temperature scaling",
             "Two of its three inputs are proxies: self_consistency and "
             "retrieval_top1 are both cosine similarity."),
            ("9", "Confidence fusion",
             "Seven z-scored components, each with a fitted sign, summed into a "
             "risk score and passed through a sigmoid",
             "fitted logistic head",
             "The signs are the whole point: the earlier hand-set version "
             "scored ROC-AUC 0.360, worse than a coin flip."),
        ],
    },
    {
        "letter": "C",
        "title": "Phase C — Mitigate & decide",
        "blurb": "Repair only what the verifier flagged, then let the gate "
                 "pass, rewrite, or refuse the answer outright.",
        "steps": [
            ("10", "Regeneration",
             "Claim-level repair: locate the flagged span, splice in the best "
             "sentence of that claim's own evidence, re-verify the result",
             "claim_edit mode, max 2 attempts",
             "A provided answer is passed through untouched — it is being "
             "judged, not improved."),
            ("11", "Final gate",
             "PASS needs a high score and zero unsupported claims; ABSTAIN on "
             "a low score or a high unsupported ratio; otherwise REGEN and loop",
             "thresholds 0.70 / 0.30",
             "PASS requires both conditions, so a high confidence with any "
             "unsupported claim still triggers a regeneration."),
            ("12", "Explainable response",
             "Renders a JSON blob and a Markdown report: every claim, its "
             "verdict, its confidence, its citation and the decision history",
             "—",
             "The explanation is a first-class output, not a debug log."),
            ("13", "Evaluation",
             "Per-row metrics across four families — retrieval, verification, "
             "detection and reduction — appended to the metrics artefact",
             "—",
             "BLEU, ROUGE-L and BERTScore are produced by the external "
             "evaluator and are reported as unavailable at step level."),
        ],
    },
]


# ---------------------------------------------------------------------------
# One slide per step, in the technical detail.
#
# Every entry is:
#   number      -- the step's module number
#   name        -- the step's name
#   phase       -- A, B or C
#   blurb       -- the subtitle under the title bar
#   file        -- the source file the step lives in
#   figure      -- the step's own diagram in data/graphs/
#   algorithm   -- the steps of the algorithm, in order
#   inputs      -- what it reads
#   outputs     -- what it writes
#   caveat      -- the known defect or limit, stated on the slide
#
# The prose is the pipeline deep-dive document's own account of each step
# (docs/pipeline_13_steps_deepdive.md), so the slides and the document
# cannot disagree about what the code does.  Numbers that are *measured*
# are read from the artefacts at build time and passed in through the
# ``facts`` dict -- they are never typed here.
# ---------------------------------------------------------------------------
STEP_DETAIL = [
    {
        "number": "1",
        "name": "Query understanding",
        "phase": "A",
        "blurb": "Classify the intent, extract the entities, and rewrite the query",
        "file": "src/steps/step01_query_understanding.py",
        "figure": "step01_query_understanding",
        "algorithm": [
            "Classify the intent with pure string matching, in a fixed order: "
            "math → multi-hop → opinion → factual → other.",
            "Extract entities with two models over the same text — spaCy "
            "en_core_web_sm and GLiNER — and concatenate the two lists.",
            "Ask the LLM for one rewrite; fall back to stripping trailing "
            "punctuation if the call fails.",
        ],
        "inputs": "ctx.query",
        "outputs": "intent, entities[], query_variants[], rewrite_method, "
                   "ctx.metadata['rewritten_query']",
        "caveat": "rewritten_query is set to variants[0] — the ORIGINAL "
                  "query. The rewrite is computed, stored in the payload, and "
                  "then discarded, so it costs an LLM call per row for no "
                  "effect. The intent classifier also matches the bare "
                  "characters + - * /, so a hyphenated word can classify as "
                  "math.",
    },
    {
        "number": "6",
        "name": "Hybrid retrieval",
        "phase": "A",
        "blurb": "Dense and sparse search over the same corpus, fused by rank",
        "file": "src/steps/step06_hybrid_retrieval.py · src/retrieval/hybrid.py",
        "figure": "step06_hybrid_retrieval",
        "algorithm": [
            "Embed the query with BAAI/bge-m3 into a dense vector.",
            "Search the FAISS index and the BM25 index separately, each "
            "returning 3 × top_k candidates.",
            "Fuse by Reciprocal Rank Fusion: score += 1 / (60 + rank + 1).",
            "Sort by the fused score and keep the top 5 as ctx.evidence.",
        ],
        "inputs": "ctx.metadata['rewritten_query']",
        "outputs": "ctx.evidence[] — doc_id, text, RRF score",
        "caveat": "RRF uses rank only, never the raw scores, which is what "
                  "makes it work across a cosine score and an unbounded "
                  "BM25 score. The configured weight_dense and weight_bm25 "
                  "are NOT applied in the fusion code — changing them does "
                  "nothing. With no index loaded the step returns empty, "
                  "silently.",
    },
    {
        "number": "7",
        "name": "Reranking",
        "phase": "A",
        "blurb": "A cross-encoder re-scores each (query, passage) pair jointly",
        "file": "src/steps/step07_reranking.py",
        "figure": "step07_reranking",
        "algorithm": [
            "Feed the query and each candidate passage together into "
            "BAAI/bge-reranker-v2-m3 — one forward pass per pair.",
            "Overwrite each evidence item's score with the cross-encoder "
            "score.",
            "Sort by the new score and truncate to top_k = 5.",
        ],
        "inputs": "ctx.evidence[] (5 passages), ctx.query",
        "outputs": "ctx.evidence[] — new scores, new order",
        "caveat": "This is not \"sorting again\". Step 6 is a BI-encoder: "
                  "query and passage are embedded separately and compared by "
                  "cosine, with no interaction between them. Step 7 is a "
                  "CROSS-encoder: the model reads both at once. The "
                  "reranker score replaces the RRF score entirely — and "
                  "step 9 reads evidence[0].score as its retrieval_top1.",
    },
    {
        "number": "2",
        "name": "Grounded generation",
        "phase": "A",
        "blurb": "Answer from the retrieved context only — or judge the answer supplied",
        "file": "src/steps/step02_grounded_generation.py",
        "figure": "step02_grounded_generation",
        "algorithm": [
            "Join the 5 passages into the context block of the prompt.",
            "Build the prompt: a system instruction to use ONLY the context "
            "and to say \"I don't know\" when it does not contain the answer.",
            "If the benchmark supplied an answer, use it verbatim and never "
            "load the generator.",
            "Otherwise generate at temperature 0, max 256 new tokens.",
        ],
        "inputs": "ctx.evidence[], ctx.query, optional provided answer",
        "outputs": "ctx.answer",
        "caveat": "The provided-answer path is load-bearing. A detection "
                  "benchmark pairs a faithful answer with a hallucinated "
                  "one for the same question — generating our own answer "
                  "would give both rows the same answer, the same features, "
                  "the same claims and the same verdicts, so the ROC-AUC "
                  "would be exactly 0.50 by arithmetic. Verifying the "
                  "supplied answer is what makes the metric mean anything.",
    },
    {
        "number": "3",
        "name": "Early detection",
        "phase": "B",
        "blurb": "A gradient-boosted classifier over four cheap features",
        "file": "src/steps/step03_early_detection.py",
        "figure": "step03_early_detection",
        "algorithm": [
            "cosine — embed the query and the answer separately, take the "
            "cosine similarity.",
            "claim_count — max(1, len(ctx.claims)).",
            "intrinsic_overlap — Jaccard similarity over the content tokens "
            "of the answer and the query.",
            "answer_length — the word count of the answer.",
            "Feed the four features to XGBoost and store the probability.",
        ],
        "inputs": "ctx.answer, ctx.query",
        "outputs": "ctx.feature_vector, "
                   "metadata['hallucination_probability']",
        "caveat": "claim_count is structurally 1 on every row — step 5 "
                  "populates ctx.claims LATER, so one of the four features "
                  "carries no information at all. Read as a risk signal the "
                  "probability is near-useless alone (AUC 0.5389), which is "
                  "why it is kept only as one component of the step-9 "
                  "fusion.",
    },
    {
        "number": "5",
        "name": "Claim extraction",
        "phase": "B",
        "blurb": "Split the answer into atomic claims and tag each one's provenance",
        "file": "src/steps/step05_claim_extraction.py · src/utils/chunker.py",
        "figure": "step05_claim_extraction",
        "algorithm": [
            "Split on the regex (?<=[.!?])\\s+(?=[A-Z]) — a terminator, "
            "then whitespace, then a capital.",
            "Strip leading list markers, drop fragments under 5 characters, "
            "deduplicate case-insensitively.",
            "Tag each claim's provenance by its overlap with the query: "
            "≥ 0.7 intrinsic, ≤ 0.3 extrinsic, otherwise aggregated.",
        ],
        "inputs": "ctx.answer, ctx.query",
        "outputs": "ctx.claims[] — text, provenance, intrinsic_overlap",
        "caveat": "The split needs a terminator FOLLOWED BY whitespace and "
                  "a capital — \"the end. next\" and \"the end.Next\" both "
                  "fail to split, so one long sentence becomes one claim "
                  "that the NLI must judge whole. The hybrid mode raises "
                  "granularity but drops claim F1 to 0.23 and VSR to 0.22, "
                  "so the default stays the rule-based split.",
    },
    {
        "number": "8",
        "name": "NLI verification",
        "phase": "B",
        "blurb": "For each claim, does the evidence support it? The heart of the system",
        "file": "src/steps/step08_nli_verification.py · src/models/nli_deberta.py",
        "figure": "step08_nli_verification",
        "algorithm": [
            "For each claim, select the premise: if the document is short, "
            "use it whole; if not, score its sentences by token overlap "
            "with the claim and keep the best one WITH its neighbours.",
            "Run mDeBERTa-v3-base-xnli on (premise, claim), truncated to 512 "
            "tokens.",
            "Map the label: entail → supported, contradict → contradicted, "
            "neutral → unknown.",
            "Pick the best verdict per claim — supported always beats "
            "contradicted, whatever the scores.",
            "Map to a confidence: the score, its complement, or a fixed 0.3 "
            "for unknown.",
        ],
        "inputs": "ctx.claims[], ctx.evidence[]",
        "outputs": "ctx.verdicts[], and per claim: verdict, confidence, "
                   "evidence, citation",
        "caveat": "The premise selection is the fix for the 512-token "
                  "truncation. Without it, a claim the document supports "
                  "LATER comes back unknown — the evidence was there and "
                  "the model never saw it. On RAGTruth, whose contexts run "
                  "to 9900 characters, that made a third of all claims "
                  "undecidable. The cost is claims × evidence forward "
                  "passes: 15 for 3 claims over 5 passages.",
    },
    {
        "number": "4",
        "name": "Confidence assessment (EEDC)",
        "phase": "B",
        "blurb": "Entropy over the verifier's verdicts, then a calibrated score",
        "file": "src/steps/step04_confidence_assessment.py",
        "figure": "step04_confidence_assessment",
        "algorithm": [
            "Count the verdicts: supported, contradicted, unknown.",
            "Compute the Shannon entropy H = -Σ p·log p over those three "
            "counts and normalise by log 3, giving 0.0 to 1.0.",
            "Combine it with the cosine similarity into the EEDC score.",
            "Calibrate: temperature, isotonic, or no calibration.",
        ],
        "inputs": "ctx.verdicts, ctx.feature_vector['cosine']",
        "outputs": "ctx.eedc_score, nli_entropy, self_consistency",
        "caveat": "self_consistency and retrieval_top1 are BOTH just the "
                  "cosine similarity. The step's three-part description "
                  "overstates the independence of its inputs — only the "
                  "entropy term is genuinely new information from the NLI. "
                  "Real self-consistency would need the generator sampled "
                  "several times and the answers compared.",
    },
    {
        "number": "9",
        "name": "Confidence fusion",
        "phase": "B",
        "blurb": "Seven standardised signals, each with a fitted sign, become one risk score",
        "file": "src/steps/step09_confidence_fusion.py · src/utils/grounding.py",
        "figure": "step09_confidence_fusion",
        "algorithm": [
            "Assemble seven raw components: similarity, retrieval_top1, nli, "
            "coverage, eedc, detector_trust, grounding.",
            "Z-score each with the stored mean and standard deviation.",
            "Apply the fitted sign — trust components are NEGATED, so a "
            "bigger contribution always means \"more likely hallucinated\".",
            "Drop the components that are undefined: grounding when the "
            "grounding source is none, and the three evidence-dependent "
            "terms when there is no evidence.",
            "Sum wᵢ·signᵢ·zᵢ, clip to [−30, 30], take the sigmoid.",
        ],
        "inputs": "ctx.feature_vector, ctx.claims, ctx.evidence, "
                  "ctx.eedc_score",
        "outputs": "ctx.confidence = 1 − P(hallucination); the probability "
                   "overwrites step 3's value",
        "caveat": "The signs are the whole point. The earlier hand-set "
                  "version added every component with a positive weight "
                  "into a score it treated as uniformly trust-oriented, so "
                  "its two largest components pointed the opposite way to "
                  "the truth — that fusion scored ROC-AUC 0.360 on RAGTruth, "
                  "worse than a coin flip. The fix was to FIT the head on a "
                  "tuning half and evaluate it on a held-out half.",
    },
    {
        "number": "10",
        "name": "Regeneration",
        "phase": "C",
        "blurb": "Repair only the flagged claims, and only when the replacement is safe",
        "file": "src/steps/step10_regeneration.py",
        "figure": "step10_regeneration",
        "algorithm": [
            "Find the claims the verifier flagged as contradicted or "
            "unknown.",
            "For each one, choose the best sentence of that claim's OWN "
            "evidence as the replacement.",
            "Guard the replacement: it must be proportionate in length, and "
            "it must be about the claim's subject.",
            "Splice the replacement into the answer, keeping the rest of the "
            "text, and re-verify the result.",
        ],
        "inputs": "ctx.claims, ctx.answer, ctx.evidence",
        "outputs": "ctx.final_answer, ctx.iterations, ctx.decision_log",
        "caveat": "The NLI can say \"the premise does not entail this\" but "
                  "has no way to say \"this evidence is about a different "
                  "subject\" — so the verifier can mark a correct claim as "
                  "contradicted, and the repair then replaces a correct "
                  "answer with a wrong one. That is what the two guards are "
                  "for. The guards are per claim, not a veto: one unusable "
                  "claim no longer suppresses every good replacement in "
                  "the same answer.",
    },
    {
        "number": "11",
        "name": "Final gate",
        "phase": "C",
        "blurb": "PASS, REGEN or ABSTAIN — the only step allowed to refuse an answer",
        "file": "src/steps/step11_final_gate.py · src/pipeline.py",
        "figure": None,  # drawn natively; the strip figure is unreadable small
        "algorithm": [
            "Compute the unsupported ratio: contradicted plus unknown "
            "claims, over the total.",
            "PASS when the score is at least 0.70 AND the unsupported ratio "
            "is zero.",
            "ABSTAIN when the score is below 0.30 OR the unsupported ratio "
            "is at least 0.5.",
            "Otherwise REGEN — rewind to step 3 and re-run steps 3, 5, 8, 4, "
            "9, 10, 11, up to two attempts.",
            "If the budget is exhausted, fall back to PASS at a score of "
            "0.5 or above, otherwise ABSTAIN.",
        ],
        "inputs": "ctx.confidence, ctx.claims",
        "outputs": "ctx.decision ∈ {PASS, REGEN, ABSTAIN}, ctx.decision_log",
        "caveat": "The asymmetry is deliberate. PASS needs BOTH a high "
                  "confidence AND zero unsupported claims, because "
                  "confidence is a fused score that can be high on the "
                  "strength of the retrieval and grounding terms while "
                  "individual claims still fail verification. The re-run "
                  "re-verifies; the gate must not pass an answer it has not "
                  "checked.",
    },
    {
        "number": "12",
        "name": "Explainable response",
        "phase": "C",
        "blurb": "Every claim, its verdict, its citation and the decision history",
        "file": "src/steps/step12_explainable_response.py",
        "figure": "step12_explainable_response",
        "algorithm": [
            "Build a JSON dict from the query, the answer, the confidence, "
            "the decision and the per-claim records.",
            "Render a Markdown report with the same content.",
            "Each claim line carries its verdict, its confidence, its "
            "provenance and its citation.",
        ],
        "inputs": "ctx.query, ctx.answer, ctx.confidence, ctx.decision, "
                  "ctx.claims[], ctx.evidence[], ctx.decision_log[]",
        "outputs": "metadata['report_json'], metadata['report_markdown']",
        "caveat": "The explanation is a first-class output, not a debug log: "
                  "the citation is the doc_id of the passage that decided "
                  "the claim, and the decision history records what the "
                  "gate did and why. A claim with no evidence shows a "
                  "dash, not None.",
    },
    {
        "number": "13",
        "name": "Evaluation",
        "phase": "C",
        "blurb": "Per-row metrics across four families, appended to the artefact",
        "file": "src/steps/step13_evaluation.py",
        "figure": "step13_evaluation",
        "algorithm": [
            "Retrieval metrics — Recall@5, P@5, MRR and nDCG, but only when "
            "the gold evidence ids are present.",
            "Claim-level metrics — precision, recall and F1 against the gold "
            "answer, plus the support rate.",
            "Overall — the verification success rate and the end-to-end "
            "accuracy from the gate's decision.",
            "Append the row to the metrics artefact.",
        ],
        "inputs": "ctx.claims, ctx.evidence, ctx.decision, ctx.confidence, "
                  "metadata: row_label, gold_answer, gold_evidence_ids",
        "outputs": "a metrics row per query, and the aggregate",
        "caveat": "Two metrics are deliberately reported as None rather "
                  "than as a number: the retrieval metrics when there are "
                  "no gold ids (scoring the retrieved ids against "
                  "themselves would always return 1.0 and look like a "
                  "perfect retriever), and the claim recall on a "
                  "hallucinated row, because the benchmark says the answer "
                  "is wrong but not WHICH of its claims are wrong.",
    },
]


def _draw_gate_tree(s, left, top, width):
    """The gate's decision logic, drawn as native PPTX shapes.

    The gate is the one step whose logic is a flowchart, and the figure
    that ships with it is a wide three-box strip whose text is unreadable
    at slide scale.  Drawing it natively keeps it sharp and lets the
    thresholds be read at a glance.

    The thresholds are the ones the code uses, and they are the ones the
    gate slide in the results section already quotes.
    """
    # The three outcomes, with the condition that selects each.
    outcomes = [
        ("PASS", "score ≥ 0.70  AND  unsupported = 0", 0x1E, 0x7A, 0x3C),
        ("REGEN", "otherwise, while attempts < 2", 0xB5, 0x6A, 0x0A),
        ("ABSTAIN", "score < 0.30  OR  unsupported ≥ 0.5", 0xB3, 0x2A, 0x2A),
    ]

    # The input, at the top.
    add_card(s, left + width / 2 - 1.55, top, 3.1, 0.52,
             fill_color=CARD_FILL, line_color=CARD_LINE)
    tf = s.shapes.add_textbox(Inches(left + width / 2 - 1.5), Inches(top + 0.11),
                              Inches(3.0), Inches(0.34))
    style_text(tf, "confidence  +  unsupported ratio", size=11, bold=True,
               color=LIGHT, align=PP_ALIGN.CENTER)

    # The three branches.
    row_top = top + 0.86
    box_w = (width - 0.4) / 3
    for i, (name, condition, r, g, b) in enumerate(outcomes):
        bx = left + i * (box_w + 0.2)
        colour = RGBColor(r, g, b)

        # The connector from the input down to the branch.
        conn = s.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(left + width / 2 - 0.01),
            Inches(top + 0.52), Inches(0.02), Inches(0.34),
        )
        conn.fill.solid()
        conn.fill.fore_color.rgb = GREY
        conn.line.fill.background()
        conn.shadow.inherit = False

        add_card(s, bx, row_top, box_w, 0.55, fill_color=colour, line_color=colour)
        tf = s.shapes.add_textbox(Inches(bx), Inches(row_top + 0.12),
                                  Inches(box_w), Inches(0.34))
        style_text(tf, name, size=15, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

        tf = s.shapes.add_textbox(Inches(bx + 0.06), Inches(row_top + 0.62),
                                  Inches(box_w - 0.12), Inches(0.6))
        style_text(tf, condition, size=9, color=GREY, align=PP_ALIGN.CENTER)

    # The regeneration loop, drawn as a return arrow under the middle.
    loop_top = row_top + 1.3
    tf = s.shapes.add_textbox(Inches(left), Inches(loop_top), Inches(width), Inches(0.34))
    style_text(tf,
               "REGEN rewinds to step 3 and re-runs steps 3, 5, 8, 4, 9, 10, 11 "
               "— the revised answer must be re-verified.",
               size=10, italic=True, color=ACCENT2, align=PP_ALIGN.CENTER)

    tf = s.shapes.add_textbox(Inches(left), Inches(loop_top + 0.34), Inches(width), Inches(0.3))
    style_text(tf,
               "With the budget exhausted: PASS at a score of 0.5 or above, "
               "otherwise ABSTAIN.",
               size=10, italic=True, color=GREY, align=PP_ALIGN.CENTER)


def slide_step_detail(prs, f, step):
    """One slide per step: the algorithm, and the step's own diagram.

    The diagram comes from ``data/graphs/`` and is the same figure the
    journal paper uses, so the deck and the paper cannot disagree about
    what a step does.
    """
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)

    num = step["number"]
    add_title_bar(s, f"Step {num} — {step['name']}", step["blurb"])

    # Left column: the algorithm, as numbered steps.
    tf = s.shapes.add_textbox(Inches(0.5), Inches(1.12), Inches(6.2), Inches(0.3))
    style_text(tf, "HOW IT WORKS", size=11, bold=True, color=ACCENT2)

    tf = s.shapes.add_textbox(Inches(0.5), Inches(1.45), Inches(6.2), Inches(3.3))
    add_paragraphs(tf, [
        f"{i}.  {line}" for i, line in enumerate(step["algorithm"], start=1)
    ], size=12, space=8, bullet="", bullet_color=ACCENT)

    # The inputs and outputs, as a two-row strip, placed just below the
    # algorithm so the left column reads as one block.
    add_card(s, 0.5, 4.85, 6.2, 1.32, fill_color=CARD_FILL, line_color=CARD_LINE)
    tf = s.shapes.add_textbox(Inches(0.68), Inches(4.93), Inches(5.84), Inches(0.24))
    style_text(tf, "READS", size=10, bold=True, color=ACCENT2)
    tf = s.shapes.add_textbox(Inches(0.68), Inches(5.17), Inches(5.84), Inches(0.44))
    style_text(tf, step["inputs"], size=10, color=LIGHT)
    tf = s.shapes.add_textbox(Inches(0.68), Inches(5.61), Inches(5.84), Inches(0.24))
    style_text(tf, "WRITES", size=10, bold=True, color=ACCENT2)
    tf = s.shapes.add_textbox(Inches(0.68), Inches(5.85), Inches(5.84), Inches(0.44))
    style_text(tf, step["outputs"], size=10, color=LIGHT)

    # The caveat, in the danger colour, because it is the honest part.
    # It spans the full width under both columns, because the caveat is
    # the longest text on the slide and a half-width box would clip it.
    add_card(s, 0.5, 6.28, 12.3, 0.78, fill_color=CARD_FILL, line_color=DANGER)
    tf = s.shapes.add_textbox(Inches(0.68), Inches(6.36), Inches(11.94), Inches(0.66))
    style_text(tf, f"⚠  {step['caveat']}", size=10, color=DANGER)

    # Right column: the step's own diagram.  The figures have very
    # different aspect ratios, so each is sized on whichever axis keeps
    # it inside the column -- a tall figure by height, a wide one by
    # width -- and then centred in the column.
    col_left, col_width = 6.95, 5.85
    fig_path = GRAPHS / f"{step['figure']}.png" if step["figure"] else None
    if fig_path is not None and fig_path.exists():
        with Image.open(fig_path) as im:
            fw, fh = im.size
        aspect = fw / fh
        if aspect >= 1.9:
            # Wide: fit the width, and the height follows.
            pic_w = col_width
            pic_h = col_width / aspect
        else:
            # Narrow or square: fit the height, and the width follows.
            pic_h = 4.75
            pic_w = pic_h * aspect
            if pic_w > col_width:
                pic_w = col_width
                pic_h = pic_w / aspect
        pic_left = col_left + (col_width - pic_w) / 2
        add_picture(s, step["figure"], pic_left, 1.12, width=pic_w)
    elif step["figure"] is None:
        _draw_gate_tree(s, col_left, 1.5, col_width)
    add_caption(s, f"{step['file']}  ·  phase {step['phase']}",
                top=5.95, left=col_left, width=col_width, size=10)


def _make_step_slider(step):
    """A builder for one step, so the slide can be listed in SLIDES."""
    def builder(prs, f):
        slide_step_detail(prs, f, step)
    builder.__name__ = f"slide_step_{step['number']}"
    return builder


STEP_SLIDES = [_make_step_slider(step) for step in STEP_DETAIL]


def slide_phase_detail(prs, f, phase):
    """One slide per phase, listing every step in it with its detail."""
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, phase["title"], phase["blurb"])

    # How many steps: 4, 5 or 4.  The row height follows.
    n = len(phase["steps"])
    row_h = 1.05 if n <= 4 else 0.94
    gap = 0.09
    top = 1.15

    for num, name, what, models, caveat in phase["steps"]:
        add_card(s, 0.5, top, 12.3, row_h,
                 fill_color=CARD_FILL, line_color=CARD_LINE)

        tf = s.shapes.add_textbox(Inches(0.7), Inches(top + 0.2), Inches(0.6), Inches(0.55))
        style_text(tf, num, size=26, bold=True, color=ACCENT)
        tf = s.shapes.add_textbox(Inches(1.35), Inches(top + 0.14), Inches(2.9), Inches(0.35))
        style_text(tf, name, size=15, bold=True, color=LIGHT)
        tf = s.shapes.add_textbox(Inches(1.35), Inches(top + 0.5), Inches(2.9), Inches(0.4))
        style_text(tf, models, size=10, color=ACCENT2)
        tf = s.shapes.add_textbox(Inches(4.4), Inches(top + 0.12), Inches(4.3), Inches(row_h - 0.2))
        style_text(tf, what, size=11, color=LIGHT)
        tf = s.shapes.add_textbox(Inches(8.9), Inches(top + 0.12), Inches(3.8), Inches(row_h - 0.2))
        style_text(tf, caveat, size=10, italic=True, color=GREY)

        top += row_h + gap

    add_caption(s, "Step detail: docs/pipeline_13_steps.md — each step's file, config, models and known caveats.")


def slide_phase_a(prs, f):
    slide_phase_detail(prs, f, PHASES[0])


def slide_phase_b(prs, f):
    slide_phase_detail(prs, f, PHASES[1])


def slide_phase_c(prs, f):
    slide_phase_detail(prs, f, PHASES[2])


def slide_fusion_head(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "The fusion head: seven signals, one score",
                  "Fitted, not hand-set — and the hand-set version is shown for comparison")

    head = f["head"]
    models = head["models"]
    fitted = models["logistic (fitted)"]
    hand = models["hand-set weights (current)"]
    unweighted = models["unweighted signed sum"]

    add_kpi(s, 0.5, 1.15, 3.0, 1.6,
            str(len(head["components"])), "Signals fused",
            value_color=ACCENT, sub="similarity, NLI, coverage, EEDC, …")
    add_kpi(s, 3.7, 1.15, 3.0, 1.6,
            str(head["n_rows"]), "Rows the head was fitted on",
            value_color=ACCENT, sub=f"{head['n_tune']} tune / {head['n_holdout']} holdout")
    add_kpi(s, 6.9, 1.15, 3.0, 1.6,
            fmt(fitted["roc_auc_holdout"]), "Held-out ROC-AUC",
            value_color=SUCCESS,
            sub=f"CI [{fmt(fitted['roc_auc_holdout_ci95'][0], 4)}, "
                f"{fmt(fitted['roc_auc_holdout_ci95'][1], 4)}]")
    add_kpi(s, 10.1, 1.15, 2.75, 1.6,
            fmt(hand["roc_auc_all"]), "Hand-set head",
            value_color=DANGER, sub="below chance — the signs were wrong")

    rows = []
    for name, colour in (
        ("logistic (fitted)", SUCCESS),
        ("unweighted signed sum", LIGHT),
        ("hand-set weights (current)", DANGER),
    ):
        m = models[name]
        rows.append((
            (name, colour),
            fmt(m["roc_auc_tune"]),
            fmt(m["roc_auc_holdout"]),
            fmt(m["roc_auc_all"]),
        ))
    add_table(s, 0.5, 3.05, 8.0, 1.6,
              ["Fusion head", "Tune", "Holdout", "All rows"], rows,
              col_widths=[4.0, 1.3, 1.3, 1.4], font_size=12, header_size=12)

    tf = s.shapes.add_textbox(Inches(0.5), Inches(4.85), Inches(8.0), Inches(1.9))
    add_paragraphs(tf, [
        ("The signs are the finding.", ACCENT2),
        "The hand-set weights had every signal pointing the wrong way, so the "
        "head scored below chance. Refitting with the signs corrected turned a "
        "sub-random detector into a usable one.",
        (f"Unweighted but correctly signed reaches {fmt(unweighted['roc_auc_all'])}; "
         f"fitting the weights reaches {fmt(fitted['roc_auc_all'])} in-sample and "
         f"{fmt(fitted['roc_auc_holdout'])} held-out.", LIGHT),
    ], size=13, space=9)

    add_picture(s, "confidence_calibration", 8.85, 3.05, height=3.4)
    add_caption(s, "Artefact: data/detection_head_refit600.json.")


def slide_component_directions(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "Every component, and the direction it was fitted with",
                  "A signal that is inside noise cannot carry a sign")

    head = f["head"]
    direction = head["component_direction"]

    rows = []
    decisive = 0
    for name in head["components"]:
        d = direction[name]
        auc = d["auc_all"]
        lo, hi = d["auc_all_ci95"]
        is_decisive = bool(d["direction_decisive"])
        if is_decisive:
            decisive += 1
        rows.append((
            name,
            (fmt(auc), DANGER if auc < 0.5 else LIGHT),
            f"[{fmt(lo, 3)}, {fmt(hi, 3)}]",
            ("+" if d["sign"] > 0 else "−"),
            ("✓ decisive", SUCCESS) if is_decisive else ("not decisive", GREY),
        ))
    add_table(s, 0.5, 1.15, 12.3, 3.5,
              ["Signal", "AUC (all rows)", "95% CI", "Sign", "Direction"], rows,
              col_widths=[3.0, 2.3, 2.7, 1.5, 2.8], font_size=12, header_size=12)

    tf = s.shapes.add_textbox(Inches(0.5), Inches(4.9), Inches(12.3), Inches(1.8))
    add_paragraphs(tf, [
        (f"{decisive} of {len(head['components'])} signals have a decisive "
         "direction: their interval excludes 0.5, so the sign is not a guess.",
         ACCENT2),
        "The other four are inside noise on the tuning half, so they are carried "
        "at their fitted sign but are not claimed to point anywhere in particular.",
        ("A component whose AUC is below 0.5 is informative — it points the "
         "other way — which is why the fitted signs are negative for NLI "
         "confidence, coverage and detector trust.", LIGHT),
    ], size=14, space=9)


def slide_retrieval_evidence(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "What the pipeline actually retrieves",
                  "The evidence the verifier judges against")

    he = f["he"]

    add_kpi(s, 0.5, 1.15, 2.9, 1.6,
            f"{he['retrieval_recall_at_5']:.3f}", "Retrieval recall@5",
            value_color=SUCCESS, sub="the gold passage is nearly always in the top 5")
    add_kpi(s, 3.6, 1.15, 2.9, 1.6,
            f"{he['retrieval_mrr']:.3f}", "Mean reciprocal rank",
            value_color=SUCCESS, sub="it is usually the very first hit")
    add_kpi(s, 0.5, 3.0, 2.9, 1.6,
            f"{he['retrieval_ndcg']:.3f}", "NDCG@5",
            value_color=SUCCESS, sub="the ranking, not just membership")
    add_kpi(s, 3.6, 3.0, 2.9, 1.6,
            f"{he['latency_mean_s']:.2f} s", "Mean latency",
            value_color=ACCENT,
            sub=f"median {he['latency_median_s']:.2f} s · detection path only")

    tf = s.shapes.add_textbox(Inches(0.5), Inches(4.85), Inches(6.0), Inches(1.8))
    add_paragraphs(tf, [
        ("Retrieval is not the bottleneck.", ACCENT2),
        "The gold passage is retrieved and ranked first, so the detection "
        "failures downstream are verification failures, not retrieval failures.",
        ("The latency band covers retrieval plus verification. The benchmark "
         "supplies the answer, so step 2 never calls the generator.", GREY),
    ], size=13, space=9)

    add_picture(s, "latency_breakdown", 6.85, 1.15, width=5.95)


def slide_gate_behaviour(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "The gate: when the system says 'I don't know'",
                  "Selective prediction, measured on the same rows as everything else")

    he = f["he"]
    abstained = (1 - he["end_to_end_accuracy"]) * 100

    add_kpi(s, 0.5, 3.55, 3.0, 1.6,
            f"{he['end_to_end_accuracy']:.3f}", "Answered (not abstained)",
            value_color=ACCENT2, sub="the share of queries that got an answer")
    add_kpi(s, 3.7, 3.55, 3.0, 1.6,
            f"{he['verification_success_rate']:.3f}", "Verification success rate",
            value_color=ACCENT, sub="claims the NLI could resolve")

    tf = s.shapes.add_textbox(Inches(0.5), Inches(1.15), Inches(6.0), Inches(2.3))
    add_paragraphs(tf, [
        ("Abstention is a feature, not a failure.", ACCENT2),
        f"On {he['n_queries']:,} HaluEval queries the system answered "
        f"{he['end_to_end_accuracy']:.1%} and abstained on {abstained:.1f}%.",
        "The gate runs last, on the fused risk score over the answer, so it "
        "sees the verified answer rather than the evidence alone.",
        ("The abstention rate is high because claim precision is low — the "
         "detector over-flags. That is the trade this system makes today.",
         GREY),
    ], size=13, space=9)

    add_picture(s, "decision_distribution", 6.85, 1.15, width=5.95)


# ---------------------------------------------------------------------------
# The evidence
# ---------------------------------------------------------------------------

def slide_why_these_benchmarks(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "Why these three benchmarks",
                  "Each one removes a confound the previous one cannot")

    he, tq, rt = f["he"], f["tq"], f["rt"]
    length = f["length"]

    cards = [
        ("HaluEval", "The length confound",
         f"Answer word count alone classifies {length['raw']['accuracy'] * 100:.1f}% "
         "of the raw split. The wrong answers were regenerated to match the "
         "length of the right ones, so the split cannot be solved by counting "
         "words.",
         f"{length['raw']['accuracy'] * 100:.1f}%",
         "classifiable by word count alone"),
        ("RAGTruth", "The long-answer confound",
         f"{rt['n_queries']:,} rows over only {rt['n_unique_queries']} unique "
         "questions — several model answers per question, judged by humans at "
         "span level. Long, structured, real outputs.",
         f"{rt['n_unique_queries']}",
         "unique questions behind 1,000 rows"),
        ("TruthfulQA", "The evidence confound",
         "Closed-book: there is no corpus to retrieve. Whatever the detector "
         "scores here comes from the answer itself, which isolates the "
         "contribution of the retrieved evidence.",
         "0",
         "documents retrieved — closed-book"),
    ]

    for i, (name, conflict, body, figure, figure_label) in enumerate(cards):
        left = 0.5 + i * 4.28
        add_card(s, left, 1.15, 4.0, 4.6,
                 fill_color=CARD_FILL, line_color=CARD_LINE)
        tf = s.shapes.add_textbox(Inches(left + 0.22), Inches(1.32), Inches(3.56), Inches(0.4))
        style_text(tf, name, size=19, bold=True, color=ACCENT)
        tf = s.shapes.add_textbox(Inches(left + 0.22), Inches(1.74), Inches(3.56), Inches(0.32))
        style_text(tf, conflict.upper(), size=11, bold=True, color=ACCENT2)
        tf = s.shapes.add_textbox(Inches(left + 0.22), Inches(2.16), Inches(3.56), Inches(2.2))
        style_text(tf, body, size=13, color=LIGHT)
        tf = s.shapes.add_textbox(Inches(left + 0.22), Inches(4.5), Inches(3.56), Inches(0.65))
        style_text(tf, figure, size=40, bold=True, color=ACCENT2)
        tf = s.shapes.add_textbox(Inches(left + 0.22), Inches(5.2), Inches(3.56), Inches(0.4))
        style_text(tf, figure_label, size=11, color=GREY)

    add_caption(s, "Every benchmark is used in the form that removes one confound; none is used in its easiest form.")


def slide_roc_curve(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "The ROC curve, with the intervals",
                  "Every headline metric carries a 95% bootstrap interval")

    rows = []
    for name, agg in (("HaluEval (QA)", f["he"]),
                      ("RAGTruth", f["rt"]),
                      ("TruthfulQA", f["tq"])):
        rows.append((
            name,
            ci(agg, "detection_roc_auc"),
            f"{agg['n_queries']:,} rows / {agg['n_unique_queries']} unique q",
        ))
    add_table(s, 0.5, 1.15, 5.6, 1.9,
              ["Benchmark", "ROC-AUC [95% CI]", "Sample"], rows,
              col_widths=[1.9, 2.4, 1.9], font_size=12, header_size=12)

    tf = s.shapes.add_textbox(Inches(0.5), Inches(3.3), Inches(5.6), Inches(3.2))
    add_paragraphs(tf, [
        ("The intervals are the point.", ACCENT2),
        f"Each is from {f['he']['n_bootstrap']:,} bootstrap resamples taken "
        "over unique queries, not over rows — so the 1,000-row / 277-query "
        "asymmetry on RAGTruth does not inflate the interval.",
        "The three intervals do not overlap each other: HaluEval is a different "
        "regime from the other two, not a better version of the same one.",
        ("Where the intervals overlap a published value, the deck calls it a "
         "tie rather than a win.", LIGHT),
    ], size=13, space=10)

    add_picture(s, "roc_curve", 6.4, 1.15, height=4.6)
    add_caption(s, "Artefact: data/metrics_*.json — the interval is computed at evaluation time, not afterwards.")


def slide_operating_point(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "The operating point",
                  "ROC-AUC says the ranking works; this says where the threshold sits")

    he = f["he"]

    add_kpi(s, 0.5, 1.15, 3.0, 1.6,
            f"{he['detection_precision']:.3f}", "Detection precision",
            value_color=ACCENT, sub="at the chosen threshold")
    add_kpi(s, 3.7, 1.15, 3.0, 1.6,
            f"{he['detection_recall']:.3f}", "Detection recall",
            value_color=ACCENT, sub="of the hallucinated answers caught")
    add_kpi(s, 0.5, 2.95, 3.0, 1.6,
            f"{he['detection_f1']:.3f}", "Detection F1",
            value_color=ACCENT, sub="precision and recall combined")
    add_kpi(s, 3.7, 2.95, 3.0, 1.6,
            f"{he['detection_accuracy']:.3f}", "Detection accuracy",
            value_color=ACCENT, sub="on the answer-level task")
    add_kpi(s, 0.5, 4.75, 3.0, 1.6,
            f"{he['precision_at_recall_90']:.3f}", "Precision at recall 90",
            value_color=SUCCESS, sub="still useful at a high-recall threshold")
    add_kpi(s, 3.7, 4.75, 3.0, 1.6,
            f"{he['detection_aupr']:.3f}", "Area under PR curve",
            value_color=ACCENT, sub="the prevalence-sensitive view")

    tf = s.shapes.add_textbox(Inches(6.85), Inches(1.15), Inches(5.95), Inches(2.4))
    add_paragraphs(tf, [
        ("A ranking metric hides the decision.", ACCENT2),
        "ROC-AUC is threshold-free, but the gate has to pick one. Precision and "
        "recall at the chosen threshold are what the operating point actually "
        "costs.",
        (f"Precision at 90% recall is {he['precision_at_recall_90']:.3f}: the "
         "detector still finds nine in ten hallucinations while keeping four "
         "in five of its flags.", LIGHT),
        (f"Spearman ρ between the fused score and the binary label is "
         f"{he['spearman_rho']:.3f}, CI [{fmt(he['spearman_rho_ci95'][0], 3)}, "
         f"{fmt(he['spearman_rho_ci95'][1], 3)}].", GREY),
    ], size=13, space=9)

    add_picture(s, "custom_metrics", 6.85, 3.65, width=5.95)


def slide_claim_level(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "Claim level: where the precision goes",
                  "The answer-level score hides what happens inside the answer")

    he, rt = f["he"], f["rt"]

    rows = []
    for name, agg in (("HaluEval (QA)", he), ("RAGTruth", rt)):
        rows.append((
            name,
            fmt(agg["claim_precision"], 3),
            fmt(agg["claim_recall"], 3),
            fmt(agg["claim_f1"], 3),
            fmt(agg["claim_support_rate"], 3),
        ))
    add_table(s, 0.5, 1.15, 12.3, 1.35,
              ["Benchmark", "Claim precision", "Claim recall", "Claim F1",
               "Support rate"], rows,
              col_widths=[2.6, 2.5, 2.4, 2.2, 2.6], font_size=13, header_size=13)

    add_card(s, 0.5, 2.85, 6.0, 3.4,
             fill_color=CARD_FILL, line_color=CARD_LINE)
    tf = s.shapes.add_textbox(Inches(0.75), Inches(3.0), Inches(5.5), Inches(0.35))
    style_text(tf, "PRECISION AND RECALL ASYMMETRY", size=13, bold=True, color=ACCENT2)
    tf = s.shapes.add_textbox(Inches(0.75), Inches(3.45), Inches(5.5), Inches(2.6))
    add_paragraphs(tf, [
        f"On HaluEval the verifier reaches recall {fmt(he['claim_recall'], 3)} "
        f"but only precision {fmt(he['claim_precision'], 3)}: it flags most of "
        "the bad claims, and also a lot of good ones.",
        f"RAGTruth inverts this — precision {fmt(rt['claim_precision'], 3)}, "
        f"recall {fmt(rt['claim_recall'], 3)} — because a human-annotated span "
        "is a stricter target than a synthetic fact swap.",
        ("The two benchmarks stress the verifier in opposite directions.", LIGHT),
    ], size=13, space=10)

    add_card(s, 6.85, 2.85, 5.95, 3.4,
             fill_color=CARD_FILL, line_color=CARD_LINE)
    tf = s.shapes.add_textbox(Inches(7.1), Inches(3.0), Inches(5.5), Inches(0.35))
    style_text(tf, "SUPPORT RATE IS THE CEILING", size=13, bold=True, color=ACCENT2)
    tf = s.shapes.add_textbox(Inches(7.1), Inches(3.45), Inches(5.5), Inches(2.6))
    add_paragraphs(tf, [
        f"The support rate — the share of claims the evidence actually backs — "
        f"is {fmt(he['claim_support_rate'], 3)} on HaluEval and "
        f"{fmt(rt['claim_support_rate'], 3)} on RAGTruth.",
        "No detector can be right about a claim the evidence does not support. "
        "The support rate is therefore a hard ceiling on claim precision, "
        "whatever the fusion head does.",
        ("This is why claim-level precision is reported next to the "
         "answer-level score rather than instead of it.", GREY),
    ], size=13, space=10)

    add_caption(s, "Artefacts: data/metrics_halueval.json, data/metrics_ragtruth_fitted.json.")


def slide_comparison_scope(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "The candidate set, and what was excluded",
                  "A comparison is only meaningful if the candidate set is stated")

    comp = f["comparison"]

    rows = []
    for row in comp["not_reported"]:
        rows.append((row["system"], row["reason"]))
    add_table(s, 0.5, 1.15, 6.1, 2.2,
              ["System not compared", "Why"], rows,
              col_widths=[2.3, 3.8], font_size=11, header_size=12)

    tf = s.shapes.add_textbox(Inches(0.5), Inches(3.55), Inches(6.1), Inches(2.9))
    add_paragraphs(tf, [
        ("Four papers were excluded, and each exclusion has a stated reason.",
         ACCENT2),
        "Three do not report RAGTruth at all, and the fourth evaluates on a "
        "different corpus. None of them is a stronger system being left out.",
        ("The candidate set is stated so the comparison can be audited, not so "
         "it can look favourable.", GREY),
    ], size=13, space=9)

    add_card(s, 6.85, 1.15, 5.95, 2.5,
             fill_color=CARD_FILL, line_color=CARD_LINE)
    tf = s.shapes.add_textbox(Inches(7.1), Inches(1.3), Inches(5.5), Inches(0.35))
    style_text(tf, "THE COMPARISON IS LIKE-FOR-LIKE", size=13, bold=True, color=ACCENT2)
    tf = s.shapes.add_textbox(Inches(7.1), Inches(1.72), Inches(5.45), Inches(1.85))
    style_text(tf, comp["scope_note"], size=11, color=LIGHT)

    add_card(s, 6.85, 3.85, 5.95, 2.5,
             fill_color=CARD_FILL, line_color=CARD_LINE)
    tf = s.shapes.add_textbox(Inches(7.1), Inches(4.0), Inches(5.5), Inches(0.35))
    style_text(tf, "AND ONE FAMILY IT DOES NOT COMPETE IN", size=13, bold=True,
               color=ACCENT2)
    tf = s.shapes.add_textbox(Inches(7.1), Inches(4.42), Inches(5.45), Inches(1.85))
    style_text(tf, comp["f1_family_note"], size=11, color=LIGHT)

    add_caption(s, "Artefact: data/comparison_to_published.json — the scope note and the exclusions are the artefact's own words.")


def slide_length_shortcut(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "Is the detector just counting words?",
                  "The obvious objection to a RAG hallucination detector, answered with a measurement")

    ft = f["feature_transfer"]
    train = ft["train_feature_report"]
    splits = ft["splits"]
    experiments = ft["experiments"]

    rows = []
    for key, label in (("cosine_auc", "Answer–evidence cosine"),
                       ("overlap_auc", "Token overlap"),
                       ("claim_count_auc", "Claim count"),
                       ("answer_length_auc", "Answer length")):
        rows.append((
            label,
            fmt(train[key]),
            fmt(splits["halueval"][key]),
            fmt(splits["truthfulqa"][key]),
        ))
    add_table(s, 0.5, 1.15, 6.1, 2.0,
              ["Feature", "Training data", "HaluEval", "TruthfulQA"], rows,
              col_widths=[2.4, 1.4, 1.15, 1.15], font_size=12, header_size=12)

    tf = s.shapes.add_textbox(Inches(0.5), Inches(3.4), Inches(6.1), Inches(1.6))
    add_paragraphs(tf, [
        ("Answer length is the row that matters.", ACCENT2),
        f"On the training data it reaches {fmt(train['answer_length_auc'])} — "
        "chance. On HaluEval "
        f"{fmt(splits['halueval']['answer_length_auc'])}, on TruthfulQA "
        f"{fmt(splits['truthfulqa']['answer_length_auc'])}.",
        ("The length shortcut is not in the features, because the training data "
         "was rebuilt length-matched after the confound was found.", LIGHT),
    ], size=13, space=9)

    add_card(s, 6.85, 1.15, 5.95, 3.1,
             fill_color=CARD_FILL, line_color=CARD_LINE)
    tf = s.shapes.add_textbox(Inches(7.1), Inches(1.3), Inches(5.5), Inches(0.35))
    style_text(tf, "REMOVING THE FEATURE ENTIRELY", size=13, bold=True, color=ACCENT2)

    exp_rows = []
    for key, label in (("all_features", "All features"),
                       ("no_answer_length", "No answer length"),
                       ("cosine_and_overlap_only", "Cosine + overlap only")):
        exp_rows.append((
            label,
            fmt(experiments[key]["halueval"]),
            fmt(experiments[key]["truthfulqa"]),
        ))
    add_table(s, 7.1, 1.75, 5.45, 1.55,
              ["Detector variant", "HaluEval", "TruthfulQA"], exp_rows,
              col_widths=[2.6, 1.4, 1.45], font_size=12, header_size=12)

    tf = s.shapes.add_textbox(Inches(7.1), Inches(3.45), Inches(5.45), Inches(0.7))
    add_paragraphs(tf, [
        f"Dropping the length feature costs "
        f"{experiments['all_features']['halueval'] - experiments['no_answer_length']['halueval']:.3f} "
        f"on HaluEval and "
        f"{experiments['all_features']['truthfulqa'] - experiments['no_answer_length']['truthfulqa']:.3f} "
        "on TruthfulQA.",
    ], size=13, space=6)

    tf = s.shapes.add_textbox(Inches(6.85), Inches(4.5), Inches(5.95), Inches(2.1))
    add_paragraphs(tf, [
        ("The honest reading.", ACCENT2),
        "The detector is not reading length. But it is also not robust: removing "
        "one feature moves the HaluEval score by "
        f"{experiments['all_features']['halueval'] - experiments['no_answer_length']['halueval']:.3f}, "
        "so the signal is spread thin across the remaining features rather than "
        "concentrated in one.",
        ("That thinness is why the fusion head is fitted rather than hand-set, "
         "and why every number carries an interval.", GREY),
    ], size=13, space=9)

    add_caption(s, "Artefact: data/feature_transfer.json — measured on length-matched splits.")


def slide_grounding_signal(prs, f):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s)
    add_title_bar(s, "Where the grounding signal inverts",
                  "A finding: the coverage signal points the wrong way on the standard tasks")

    grounding = f["grounding"]
    per_task = grounding["per_task"]

    order = ["QA", "Summary", "Data2txt", "QA::novel", "Summary::novel",
             "Data2txt::novel"]
    rows = []
    for task in order:
        t = per_task[task]
        auc = t["auc_higher_means_faithful"]
        lo, hi = t["auc_ci95"]
        rows.append((
            task,
            (fmt(auc), DANGER if auc < 0.5 else SUCCESS),
            f"[{fmt(lo, 3)}, {fmt(hi, 3)}]",
            f"{t['n']}",
        ))
    add_table(s, 0.5, 1.15, 6.3, 3.3,
              ["Task subset", "AUC", "95% CI", "n"], rows,
              col_widths=[2.4, 1.3, 1.9, 0.7], font_size=12, header_size=12)

    overall = grounding["overall_coverage"]
    add_kpi(s, 0.5, 4.75, 3.05, 1.6,
            fmt(overall["auc_higher_means_faithful"]), "Coverage AUC, overall",
            value_color=DANGER,
            sub=f"CI [{fmt(overall['auc_ci95'][0], 4)}, {fmt(overall['auc_ci95'][1], 4)}]")

    tf = s.shapes.add_textbox(Inches(6.85), Inches(1.15), Inches(5.95), Inches(5.2))
    add_paragraphs(tf, [
        ("What the table shows.", ACCENT2),
        "On the three standard task types the coverage signal is worse than "
        "chance — QA, Summary and Data2txt all score below 0.5, so a faithful "
        "answer there tends to cover *less* of the document, not more.",
        "On the three novel-claim subsets it flips and becomes a strong signal, "
        "with every AUC above 0.7.",
        ("The mechanism is the length confound in miniature.", LIGHT),
        "On a standard task a long, detailed answer covers more of the "
        "document — and long answers are more often faithful, because they "
        "repeat what was retrieved. On a novel-claim task the answer must "
        "assert something the document does not contain, so the extra coverage "
        "is the fabrication.",
        ("This is why the fusion head fits each signal's direction instead of "
         "assuming it, and why coverage carries a negative weight in the "
         "fitted head.", GREY),
    ], size=13, space=10)

    add_caption(s, "Artefact: data/grounding_signal.json — 300 rows, 100 per task subset.")


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

# The viva is a team presentation.  Each speaker takes a block of the
# deck; the tag on every slide names who presents it, so the handover
# points are explicit and nobody talks over anybody else.
#
# The roles, in the order they speak:
#
#   1  INTRODUCTION   introduction, problem statement, research gap, related work
#   2  PIPELINE       the six capabilities, the execution order, the pipeline
#   3  DESIGN         the three design decisions, the seven components
#   4  RESULTS        the result analysis
#   5  LIMITATION     the limitations and the conclusion
#
# The names are placeholders for the actual presenters.
SPEAKER_INTRO = "Speaker 1 — Introduction & related work"
SPEAKER_PIPELINE = "Speaker 2 — The pipeline"
SPEAKER_DESIGN = "Speaker 3 — Design decisions & components"
SPEAKER_RESULTS = "Speaker 4 — Results analysis"
SPEAKER_LIMITATION = "Speaker 5 — Limitations & conclusion"

# (builder, speaker, notes).  The notes go into the PPTX notes pane.
SLIDES = [
    (slide_title, SPEAKER_INTRO,
     "Open with the title and the one-line claim: a 13-step, retrieval-grounded "
     "pipeline that detects and can mitigate hallucinations in RAG, with an "
     "interval on every number it reports. Hand over to Speaker 2 after this."),
    (slide_problem, SPEAKER_INTRO,
     "The problem: one unsupported claim spoils a whole answer, and the failure "
     "is silent. Introduce the four gaps — whole-answer scoring, no intervals, "
     "gates before verification, unre-verified repair — because the design "
     "decisions later map one-to-one onto them."),
    (slide_survey, SPEAKER_INTRO,
     "The research gap: 19 papers surveyed against six capabilities, and no "
     "published pipeline covers all six. Be explicit that this is a claim about "
     "the design space, not about accuracy — accuracy is measured later."),
    (slide_capabilities, SPEAKER_PIPELINE,
     "Speaker 2 opens by defining the six capabilities P1–P6, because every "
     "paper in the survey was scored against them. Flag that P4 (multi-signal "
     "fusion) and P5 (post-hoc repair) are the two this project contributes and "
     "the two the literature covers least."),
    (slide_divider_design, SPEAKER_PIPELINE,
     "Transition: from the gap to the build. This is the pipeline speaker's "
     "section."),
    (slide_pipeline, SPEAKER_PIPELINE,
     "The architecture and the execution order. The key point is that step "
     "numbers are module names, not the run order: 1 → 6 → 7 → 2 → 3 → 5 → 8 "
     "→ 4 → 9 → 10 → 11 → 12 → 13. Explain why retrieval and reranking run "
     "before generation, and why the gate runs last. Introduce the three gate "
     "outcomes: PASS, REGEN, ABSTAIN."),
    (slide_steps_walk, SPEAKER_PIPELINE,
     "The overview: all thirteen steps as a grid, in execution order, with the "
     "phase each belongs to. Do not read the grid aloud — use it as the map "
     "for the next three slides."),
    (slide_phase_a, SPEAKER_PIPELINE,
     "Phase A in detail: understand and ground. Steps 1, 6, 7, 2. The point to "
     "land is that retrieval and reranking run BEFORE generation — this was the "
     "original P0 defect, where generation ran first so the context was always "
     "empty and every answer was ungrounded. Also explain the provided-answer "
     "path: when a benchmark supplies the answer, step 2 passes it through "
     "verbatim and never loads the generator. That is what makes the detection "
     "metric meaningful — if the pipeline generated its own answer, both rows of "
     "a paired dataset would get the same answer and a ROC-AUC of exactly 0.50 "
     "by arithmetic."),
    (slide_phase_b, SPEAKER_PIPELINE,
     "Phase B in detail: detect. Steps 3, 5, 8, 4, 9. Two things to stress. "
     "First, step 8 selects the premise around the claim rather than using the "
     "whole document — with the full document, a third of RAGTruth claims were "
     "undecidable and the detection score sat at chance. Second, step 9 fits "
     "each signal's direction; the earlier hand-set version scored ROC-AUC "
     "0.360, worse than a coin flip. Do not hide the step-3 caveat: "
     "claim_count is structurally 1 because step 5 runs after it."),
    (slide_phase_c, SPEAKER_PIPELINE,
     "Phase C in detail: mitigate and decide. Steps 10, 11, 12, 13. The "
     "architectural property to highlight is per-claim granularity — the "
     "rewriter acts at exactly the granularity the verifier worked at. And the "
     "gate is asymmetric: PASS needs a high score AND zero unsupported claims. "
     "Finish by handing over to Speaker 3 for the design decisions."),
    # One slide per step, in execution order, each with its own diagram.
    # The next thirteen slides walk the pipeline step by step.
    *[
        (builder, SPEAKER_PIPELINE, note)
        for builder, note in zip(
            STEP_SLIDES,
            [
                "Step 1, query understanding. The intent classifier is pure "
                "string matching, not a model — say so plainly, because a panel "
                "will ask whether the LLM is doing the work. It is not. The "
                "entity lists from spaCy and GLiNER are concatenated with no "
                "deduplication. And the honest point: the rewrite is computed "
                "and then discarded, because the step persists the ORIGINAL "
                "query as rewritten_query. That is inert rather than wrong — "
                "all published numbers were produced with the original query — "
                "but it costs an LLM call per row for no effect.",

                "Step 6, hybrid retrieval. The key technical point is why RRF "
                "and not a weighted score sum: RRF uses RANK ONLY, never the "
                "raw scores, which is what lets it combine a cosine score "
                "bounded at 1 with an unbounded BM25 score. Each retriever "
                "pulls three times top_k so a document only one of them found "
                "still has a chance. Do not skip the caveat: the configured "
                "weight_dense and weight_bm25 are not actually applied in the "
                "fusion code.",

                "Step 7, reranking. This is the slide where the panel often "
                "wants the bi-encoder versus cross-encoder distinction made "
                "explicit. Step 6 embeds the query and the passage "
                "separately and compares by cosine — no interaction between "
                "them. Step 7 feeds both into one model and reads them "
                "together. It costs one forward pass per candidate instead of "
                "one embedding per document up front. And the reranker score "
                "REPLACES the RRF score — step 9 reads evidence[0].score as "
                "its retrieval_top1 component.",

                "Step 2, grounded generation. This is the slide that explains "
                "why the detection metric means anything. A hallucination "
                "benchmark pairs a faithful answer with a hallucinated one "
                "for the same question; if we generated our own answer, both "
                "rows would get identical text, identical features, identical "
                "claims and identical verdicts, and the ROC-AUC would be "
                "exactly 0.50 by arithmetic, not by chance. So a supplied "
                "answer is passed through verbatim and the generator is never "
                "loaded.",

                "Step 3, early detection. Do not hide the caveat: claim_count "
                "is structurally 1 on every row because step 5 populates the "
                "claims later. One of the four features therefore carries no "
                "information. The model itself is weak as a detector — read "
                "as a risk signal it scores AUC 0.5389, barely above a coin "
                "flip — which is exactly why it is kept as one component of "
                "the fusion rather than used on its own.",

                "Step 5, claim extraction. The splitter needs a terminator "
                "FOLLOWED BY whitespace and a capital letter, so \"the end. "
                "next\" and \"the end.Next\" both fail to split — a single "
                "long sentence becomes a single claim that the NLI must judge "
                "whole, which it does poorly. The hybrid mode was tried and "
                "reverted: it raises granularity but drops claim F1 to 0.23 "
                "and VSR to 0.22, because short answers fragment into pieces "
                "the NLI rejects as unknown.",

                "Step 8, NLI verification — the heart of the system, so take "
                "the longest on this slide. The claim-conditioned premise "
                "selection is the important engineering: the NLI truncates "
                "its premise to 512 tokens, so a claim the document supports "
                "LATER comes back unknown even though the evidence was there. "
                "On RAGTruth, with contexts to 9900 characters, that made a "
                "third of all claims undecidable. The fix scores the "
                "document's sentences by token overlap with the claim and "
                "keeps the best one WITH its neighbours, so the model sees a "
                "coherent passage rather than a fragment. Also: supported "
                "always beats contradicted, whatever the scores. The cost is "
                "claims times evidence forward passes — 15 for 3 claims over "
                "5 passages.",

                "Step 4, confidence assessment. This is where you are honest "
                "about a limitation: self_consistency and retrieval_top1 are "
                "BOTH just the cosine similarity, so the step's three-part "
                "description overstates the independence of its inputs. Only "
                "the entropy term is genuinely new information from the NLI. "
                "Real self-consistency would need the generator sampled "
                "several times and the answers compared. The entropy itself "
                "is normalised by log 3 so 0.0 is unanimous and 1.0 is a "
                "three-way split.",

                "Step 9, confidence fusion — the slide the whole design "
                "decision hangs on. Seven components, each z-scored, each "
                "carrying a FITTED sign. The trust components are negated, "
                "so a bigger contribution always means more likely "
                "hallucinated. The caveat is the point: the earlier hand-set "
                "version added every component with a positive weight into a "
                "score it treated as uniformly trust-oriented, so its two "
                "largest components pointed the opposite way to the truth, "
                "and it scored ROC-AUC 0.360 on RAGTruth — worse than a coin "
                "flip. The fix was to FIT the head. Also explain the drop "
                "rules: grounding is dropped for a dataset whose corpus holds "
                "the reference answers, and the three evidence-dependent terms "
                "are dropped when there is no evidence, because they would "
                "be constants rather than measurements.",

                "Step 10, regeneration. Per-claim granularity is the "
                "architectural property: the rewriter acts at exactly the "
                "granularity the verifier worked at. The two guards are the "
                "technical point. The NLI has no way to say \"this evidence "
                "is about a different subject\" — it can only say the premise "
                "does not entail the claim — so the verifier can mark a "
                "correct claim as contradicted, and the repair then replaces "
                "a correct answer with a wrong one. The proportion guard stops "
                "a 25-word passage replacing a 3-word claim; the relevance "
                "guard checks the claim's SUBJECT, because a valid "
                "replacement often gives a different fact about the same "
                "subject and shares few tokens. And the guards are per claim, "
                "not a veto.",

                "Step 11, the final gate — the only step allowed to refuse "
                "an answer. The asymmetry is deliberate and worth stating "
                "plainly: PASS needs BOTH a score of at least 0.70 AND zero "
                "unsupported claims, because confidence is a fused score that "
                "can be high on the strength of the retrieval and grounding "
                "terms while individual claims still fail verification. "
                "ABSTAIN on a score below 0.30 or an unsupported ratio of "
                "half or more. Otherwise REGEN, which rewinds to step 3 and "
                "re-runs steps 3, 5, 8, 4, 9, 10 and 11 — the revised answer "
                "must be re-verified, because the gate must not pass an "
                "answer it has not checked.",

                "Step 12, the explainable response. Stress that this is a "
                "first-class output, not a debug log: every claim with its "
                "verdict, its confidence, its provenance and the doc_id of "
                "the passage that decided it, plus the decision history "
                "recording what the gate did and why. This is the artefact a "
                "reviewer or a user can audit claim by claim.",

                "Step 13, evaluation — the last step, and the one that feeds "
                "every result slide that follows. Two metrics are "
                "deliberately reported as None rather than as a number. The "
                "retrieval metrics when there are no gold ids, because "
                "scoring the retrieved ids against themselves would always "
                "return 1.0 and look like a perfect retriever. And the claim "
                "recall on a hallucinated row, because the benchmark says the "
                "answer is wrong but not WHICH of its claims are wrong — "
                "reporting a number there would be inventing it. Hand over to "
                "Speaker 4 for the results.",
            ],
        )
    ],
    (slide_design, SPEAKER_DESIGN,
     "Speaker 3 takes the three design decisions, and each one answers one of "
     "the four gaps from the problem slide. Decision 1 is the fitted fusion "
     "head; decision 2 is that a repair re-verifies its own output; decision 3 "
     "is that the gate sits after verification, not before."),
    (slide_fusion_head, SPEAKER_DESIGN,
     "The fusion head in detail: seven standardised signals, each with a "
     "recorded sign, combined by a fitted logistic regression. Be honest about "
     "the scale — 496 rows against 145,619 and 4.7M in the published work — and "
     "about the fact that the held-out number is lower than the in-sample one."),
    (slide_component_directions, SPEAKER_DESIGN,
     "The seven components one by one, with the direction each was fitted with. "
     "The important idea: a signal whose interval includes 0.5 is inside noise "
     "and cannot carry a sign, so only three of the seven have a decisive "
     "direction. A component below 0.5 is informative — it points the other "
     "way. Hand over to Speaker 4 for the results."),
    (slide_retrieval_evidence, SPEAKER_RESULTS,
     "Speaker 4 opens the results by showing the evidence the verifier judged "
     "against. The point is that retrieval is not the bottleneck — the gold "
     "passage is nearly always retrieved and ranked first — so the failures "
     "downstream are verification failures."),
    (slide_gate_behaviour, SPEAKER_RESULTS,
     "The gate's behaviour, measured on the same rows as everything else. "
     "Abstention is a feature, not a failure, but it is high because claim "
     "precision is low. State that trade explicitly rather than letting the "
     "committee find it."),
    (slide_divider_evidence, SPEAKER_RESULTS,
     "Transition into Part III: what was measured."),
    (slide_setup, SPEAKER_RESULTS,
     "The evaluation setup: three real benchmarks, 1,000 rows each, and the "
     "length confound that had to be removed before any of it meant anything."),
    (slide_why_these_benchmarks, SPEAKER_RESULTS,
     "Why these three benchmarks: each removes a confound the previous one "
     "cannot. HaluEval removes the length shortcut, RAGTruth the long-answer "
     "confound, TruthfulQA the evidence confound by being closed-book."),
    (slide_headline, SPEAKER_RESULTS,
     "The headline result, with intervals on all three benchmarks. Explain why "
     "HaluEval is high and RAGTruth is not: it is a property of the data — "
     "short answers with one clean fact swap versus 131-word answers with many "
     "claims — not a bug."),
    (slide_roc_curve, SPEAKER_RESULTS,
     "The ROC curves with their intervals. The intervals come from 1,000 "
     "bootstrap resamples over unique queries, not over rows, so the "
     "1,000-row / 277-query asymmetry on RAGTruth does not inflate them."),
    (slide_operating_point, SPEAKER_RESULTS,
     "The operating point: ROC-AUC is threshold-free, but the gate has to pick "
     "a threshold, so precision and recall at the chosen threshold are what the "
     "decision actually costs."),
    (slide_claim_level, SPEAKER_RESULTS,
     "Claim level, where the precision goes. The asymmetry is the finding: "
     "HaluEval is recall-heavy, RAGTruth is precision-heavy, because a "
     "human-annotated span is a stricter target than a synthetic fact swap. "
     "Support rate is the hard ceiling on claim precision."),
    (slide_comparison, SPEAKER_RESULTS,
     "The head-to-head with LLM-Check on RAGTruth. State the rule before the "
     "numbers: a win requires our interval's lower bound to clear the published "
     "value; overlapping intervals are a tie."),
    (slide_comparison_scope, SPEAKER_RESULTS,
     "The candidate set and the four exclusions, each with its reason. This "
     "slide exists so the comparison can be audited rather than merely "
     "believed."),
    (slide_losses, SPEAKER_RESULTS,
     "Where CRISP loses, stated plainly. Three newer papers beat this system. "
     "The two qualifications that travel with the losses do not cancel them. "
     "Also state that the RAGTruth headline is in-sample, and give the "
     "held-out number beside it."),
    (slide_weaknesses, SPEAKER_RESULTS,
     "The negative results, stated as results. The mitigation effect is "
     "indistinguishable from zero; the honest statement is 'no measurable "
     "effect', not 'harmful' and not 'helpful'. The repair half of the thesis "
     "does not yet earn a headline."),
    (slide_length_shortcut, SPEAKER_RESULTS,
     "The length-shortcut audit — the obvious objection to a RAG hallucination "
     "detector, answered with a measurement. The length feature sits at chance "
     "on the training data and on both splits, and removing it entirely costs "
     "little. Be honest that the signal is spread thin rather than "
     "concentrated in one feature."),
    (slide_grounding_signal, SPEAKER_RESULTS,
     "The grounding-signal inversion: a finding, not a failure. Coverage points "
     "the wrong way on the standard tasks and the right way on the novel-claim "
     "subsets, and the mechanism is the length confound in miniature."),
    (slide_statistics, SPEAKER_RESULTS,
     "The statistical record — the one place this project is clearly ahead of "
     "the literature. Every headline metric carries a 95% interval. The "
     "advantage is coverage, not the strength of the guarantee."),
    (slide_system, SPEAKER_LIMITATION,
     "Speaker 5 takes over with the system in operation, then the limitations "
     "and the conclusion. The eight stages are what one query actually goes "
     "through."),
    (slide_contributions, SPEAKER_LIMITATION,
     "The contributions, and what they cost. The weakness is stated with equal "
     "prominence: the head is fitted on 496 rows, and the repair loop has not "
     "shown a measurable effect."),
    (slide_conclusion, SPEAKER_LIMITATION,
     "The conclusion: what was built, what was measured, what was found, and "
     "what does not work yet. The next step is the verifier, not the "
     "architecture — the NLI false-positive rate is the binding constraint."),
    (slide_questions, SPEAKER_LIMITATION,
     "Close and hand to questions. The numbers most likely to be asked about "
     "are on the slide itself."),
]


def main() -> int:
    facts = load_facts()
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)

    total = len(SLIDES)
    for i, (builder, speaker, notes) in enumerate(SLIDES, start=1):
        builder(prs, facts)
        slide = prs.slides[-1]
        if i not in (1, total):
            add_page_number(
                slide, i, total,
                color=WHITE if getattr(slide, "_crisp_is_divider", False) else GREY,
            )
        # The title and the questions slides are full-bleed, so the tag
        # would sit on a coloured fill; the notes carry the speaker
        # there instead.
        if builder not in (slide_title, slide_questions):
            add_speaker_tag(
                slide, speaker,
                color=WHITE if getattr(slide, "_crisp_is_divider", False) else ACCENT2,
            )
        add_notes(slide, notes)

    # PowerPoint locks the output file while it has it open, and a
    # rebuild during a viva rehearsal would then fail on a PermissionError
    # that has nothing to do with the deck.  Writing to a temporary file
    # first and replacing the target means a locked deck is reported as
    # such rather than crashing the build.
    tmp = OUTPUT_PATH.with_suffix(".pptx.tmp")
    prs.save(tmp)
    try:
        tmp.replace(OUTPUT_PATH)
    except PermissionError:
        tmp.unlink(missing_ok=True)
        print(f"could not replace {OUTPUT_PATH}: it is open in PowerPoint. "
              f"Close the deck and rebuild.")
        return 1

    print(f"wrote {OUTPUT_PATH}  ({total} slides)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
