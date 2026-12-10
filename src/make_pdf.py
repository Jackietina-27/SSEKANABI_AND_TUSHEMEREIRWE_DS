"""Typeset the submitted PDF, and build the editable slide deck.

This is separate from make_report.py, which writes the argument: it reads every
saved result file and composes `reports/REPORT_DRAFT.md`, so each number in the
prose comes from the pipeline and cannot be typed by hand. This file does the
typesetting - it reads that markdown and produces the artefacts the exam marks,
a PDF in Trebuchet MS 12 pt at 1.5 spacing, justified, with IEEE references,
and a PowerPoint deck of at most 15 slides.

Keeping them apart means the draft stays reviewable as text, where a diff shows
which sentence changed, while this file never decides what the report says. If
a number is wrong the fix belongs in the module that computed it, and both
files follow.

The markdown is parsed rather than the report rebuilt from JSON because the
draft already exists and has been read and edited as prose. A second composer
emitting flowables directly would give two descriptions of the same report that
could disagree - the failure `evaluate.py` exists to catch between milestones.

How each format requirement is met:
  "Report: 8-12 pages, Trebuchet MS 12pt, 1.5 line spacing, justified
   alignment, IEEE referencing."  ->  fonts registered from the system (the
  build fails rather than substituting Helvetica, which would cost the
  formatting marks); leading fixed at 1.5x the font size; `TA_JUSTIFY` on every
  body paragraph; references with a hanging indent in order of first citation.
  The page count is measured from the built document rather than estimated from
  a word count, and the build refuses to finish outside 8-12 pages.
  "Presentation: maximum 15 slides, 15 minutes, both members must present."
  ->  the deck is built from the outline's table, one slide per row, and the
  build refuses more than 15. Presenter and timing travel in the speaker notes.

Run: python src/make_pdf.py
In:  reports/REPORT_DRAFT.md, reports/SLIDES_OUTLINE.md, reports/figures/*.png
Out: reports/{ACCESS}_report.pdf, reports/{ACCESS}_slides.pptx,
     reports/build_pdf.json
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import (TA_CENTER, TA_JUSTIFY, TA_LEFT,
                                 TA_RIGHT)
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

import config

FONT_DIR = Path("C:/Windows/Fonts")
BODY_SIZE = 12
SPACING = 1.5                      # the exam's line spacing, applied as leading
BODY_LEADING = BODY_SIZE * SPACING  # = 18 pt

# Sections of the draft that are working notes for the group, not report
# content. They are dropped here rather than deleted from the markdown so the
# checklist stays available while the report is being finished.
DROP_SECTIONS = {"figures to insert", "page budget (delete before submission)"}

# The figures the prose actually cites, in citation order. A figure nobody
# refers to by number costs space and earns nothing, which is why the draft
# lists the rest as optional and this mapping carries only two.
FIGURES = {
    "Fig. 1": ("eda_univariate.png",
               "Price distribution on the raw and log scales, a normal Q-Q "
               "plot of log price, and median relative price over time. The "
               "strict positivity and the variance growing with the mean are "
               "what make the Gamma family admissible."),
    "Fig. 2": ("stat_diagnostics.png",
               "Gamma GLM diagnostics: deviance residuals against fitted "
               "values, calibration by predicted decile, and influence by "
               "series. Dispersion is estimated freely, so deviance per "
               "degree of freedom close to phi is expected."),
}


# ---------------------------------------------------------------------------
# fonts
# ---------------------------------------------------------------------------
def register_fonts() -> str:
    """Register Trebuchet MS, or refuse to build.

    reportlab substitutes Helvetica silently. The exam names Trebuchet MS and
    awards marks for the formatting, so a substitution would produce a PDF
    that looks finished and loses those marks. Failing here is the cheaper
    error.
    """
    faces = {"Trebuchet": "trebuc.ttf",
             "Trebuchet-Bold": "trebucbd.ttf",
             "Trebuchet-Italic": "trebucit.ttf",
             "Trebuchet-BoldItalic": "trebucbi.ttf"}
    missing = [name for name, file in faces.items()
               if not (FONT_DIR / file).exists()]
    if missing:
        raise SystemExit(
            "Trebuchet MS is not installed at "
            f"{FONT_DIR} (missing {', '.join(faces[m] for m in missing)}).\n"
            "The exam specifies this typeface and marks the formatting, so the "
            "build stops rather than substituting Helvetica. Install the font, "
            "or set FONT_DIR to a directory that holds the four TTF files.")
    for name, file in faces.items():
        pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
    pdfmetrics.registerFontFamily(
        "Trebuchet", normal="Trebuchet", bold="Trebuchet-Bold",
        italic="Trebuchet-Italic", boldItalic="Trebuchet-BoldItalic")
    return "Trebuchet"


# ---------------------------------------------------------------------------
# markdown -> blocks
# ---------------------------------------------------------------------------
def parse_blocks(text: str) -> list[dict]:
    """Scan the draft into typed blocks.

    A general markdown library was rejected deliberately: it would convert to
    HTML, which reportlab does not lay out, so the HTML would then have to be
    parsed back into flowables. This draft uses six constructs - headings,
    paragraphs, pipe tables, bullet lists, rules and one leading blockquote -
    and a scanner for exactly those is shorter than the adapter would be, and
    fails loudly on anything it does not recognise.
    """
    lines = text.splitlines()
    blocks: list[dict] = []
    index = 0
    while index < len(lines):
        raw = lines[index]
        line = raw.strip()
        if not line:
            index += 1
            continue

        if line.startswith(">"):
            # The pre-submission checklist. It is addressed to the group, not
            # to the examiner, and the draft says to delete it.
            while index < len(lines) and lines[index].strip().startswith(">"):
                index += 1
            continue

        if line.startswith("### "):
            blocks.append({"kind": "h3", "text": line[4:].strip()})
            index += 1
            continue
        if line.startswith("## "):
            blocks.append({"kind": "h2", "text": line[3:].strip()})
            index += 1
            continue
        if line.startswith("# "):
            blocks.append({"kind": "h1", "text": line[2:].strip()})
            index += 1
            continue

        if set(line) <= {"-"} and len(line) >= 3:
            blocks.append({"kind": "rule"})
            index += 1
            continue

        if line.startswith("|"):
            rows: list[list[str]] = []
            align: list[str] = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                cells = [c.strip() for c in lines[index].strip().strip("|").split("|")]
                if all(c and set(c) <= set("-: ") for c in cells):
                    # The separator row carries the column alignment, which the
                    # draft uses to right-align every numeric column. Dropping
                    # it without reading it would left-align figures that
                    # should line up on their digits.
                    align = ["RIGHT" if c.endswith(":") and not c.startswith(":")
                             else "CENTER" if c.startswith(":") and c.endswith(":")
                             else "LEFT" for c in cells]
                else:
                    rows.append(cells)
                index += 1
            blocks.append({"kind": "table", "rows": rows, "align": align})
            continue

        if line.startswith("- ") or line.startswith("* "):
            items = []
            while index < len(lines) and (lines[index].strip().startswith("- ")
                                          or lines[index].strip().startswith("* ")):
                items.append(lines[index].strip()[2:].strip())
                index += 1
            blocks.append({"kind": "bullets", "items": items})
            continue

        paragraph = []
        while index < len(lines) and lines[index].strip():
            nxt = lines[index].strip()
            if nxt.startswith(("#", "|", "- ", "* ", ">")) and paragraph:
                break
            paragraph.append(nxt)
            index += 1
        blocks.append({"kind": "para", "text": " ".join(paragraph)})
    return blocks


def drop_working_sections(blocks: list[dict]) -> list[dict]:
    """Remove the sections written for the group rather than for the examiner."""
    kept: list[dict] = []
    dropping = False
    for block in blocks:
        if block["kind"] == "h2":
            dropping = block["text"].strip().lower() in DROP_SECTIONS
        if dropping:
            continue
        kept.append(block)
    # A rule immediately before a dropped section is left dangling at the end.
    while kept and kept[-1]["kind"] == "rule":
        kept.pop()
    return kept


def draft_digest(markdown: str) -> str:
    """Fingerprint the prose that gets typeset.

    make_report.py computes this over the document it has just composed, and
    make_pdf.py over the same document read back from disk with the
    page-budget section split off. Both normalise the trailing rule and
    whitespace that sits between the two, so a matching digest means the
    measured page count really does describe the prose in the file - and a
    mismatch is reported as stale rather than quietly printed as current.
    """
    body = markdown.rstrip()
    while body.endswith("-"):
        body = body.rstrip("-").rstrip()
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:12]


def inline(text: str) -> str:
    """Convert the draft's inline markup to the tags reportlab understands."""
    out = (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)
    out = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", r"<i>\1</i>", out)
    # Code spans are set in Trebuchet italic rather than a monospace face.
    # The exam specifies Trebuchet MS for the body and marks the formatting,
    # so a marker checking the typeface should not find Courier in it. Italic
    # still separates an identifier from the prose around it.
    out = re.sub(r"`([^`]+?)`", r"<i>\1</i>", out)
    out = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1", out)
    return out


# ---------------------------------------------------------------------------
# styles
# ---------------------------------------------------------------------------
def styles(font: str, reference_leading: float) -> dict:
    base = dict(fontName=font, fontSize=BODY_SIZE, leading=BODY_LEADING)
    return {
        "title": ParagraphStyle("title", fontName=font + "-Bold", fontSize=17,
                                leading=22, alignment=TA_CENTER,
                                spaceBefore=0, spaceAfter=10),
        "byline": ParagraphStyle("byline", **base, alignment=TA_CENTER,
                                 spaceAfter=2),
        "h2": ParagraphStyle("h2", fontName=font + "-Bold", fontSize=BODY_SIZE,
                             leading=BODY_LEADING, alignment=TA_CENTER,
                             spaceBefore=12, spaceAfter=6),
        "h3": ParagraphStyle("h3", fontName=font + "-Italic",
                             fontSize=BODY_SIZE, leading=BODY_LEADING,
                             alignment=TA_LEFT, spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("body", **base, alignment=TA_JUSTIFY,
                               spaceAfter=6, firstLineIndent=0),
        "abstract": ParagraphStyle("abstract", **base, alignment=TA_JUSTIFY,
                                   spaceAfter=6, leftIndent=0),
        "bullet": ParagraphStyle("bullet", **base, alignment=TA_JUSTIFY,
                                 leftIndent=16, bulletIndent=4, spaceAfter=3,
                                 bulletFontName=font, bulletFontSize=BODY_SIZE),
        "caption": ParagraphStyle("caption", fontName=font, fontSize=10,
                                  leading=13, alignment=TA_JUSTIFY,
                                  spaceBefore=4, spaceAfter=10),
        "table_head": ParagraphStyle("table_head", fontName=font + "-Bold",
                                     fontSize=9, leading=11),
        "table_cell": ParagraphStyle("table_cell", fontName=font, fontSize=9,
                                     leading=11),
        "table_cell_right": ParagraphStyle("table_cell_right", fontName=font,
                                           fontSize=9, leading=11,
                                           alignment=TA_RIGHT),
        "table_cell_centre": ParagraphStyle("table_cell_centre", fontName=font,
                                            fontSize=9, leading=11,
                                            alignment=TA_CENTER),
        "reference": ParagraphStyle("reference", fontName=font, fontSize=11,
                                    leading=reference_leading,
                                    alignment=TA_LEFT, leftIndent=24,
                                    firstLineIndent=-24, spaceAfter=3),
    }


def table_flowable(rows: list[list[str]], align: list[str], style: dict,
                   width: float) -> Table:
    columns = len(rows[0])
    align = (align + ["LEFT"] * columns)[:columns]
    cell = {"LEFT": style["table_cell"], "RIGHT": style["table_cell_right"],
            "CENTER": style["table_cell_centre"]}
    header = [Paragraph(inline(c), style["table_head"]) for c in rows[0]]
    body = [[Paragraph(inline(c), cell[align[i]]) for i, c in enumerate(row)]
            for row in rows[1:]]
    # The first column carries the label and needs the room; the rest share.
    first = width * (0.34 if columns <= 4 else 0.30)
    widths = [first] + [(width - first) / (columns - 1)] * (columns - 1)
    table = Table(header and [header] + body, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDEDED")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return table


def figure_flowable(label: str, name: str, caption: str, style: dict,
                    width: float, scale: float) -> KeepTogether:
    path = config.FIGURES / name
    if not path.exists():
        raise SystemExit(
            f"{path} is missing, and the prose cites it by number. Run the "
            f"pipeline first, or remove the citation from the draft.")
    reader = ImageReader(str(path))
    native_width, native_height = reader.getSize()
    drawn = width * scale
    image = Image(str(path), width=drawn,
                  height=drawn * native_height / native_width)
    image.hAlign = "CENTER"
    # The label is bolded after the caption text has been escaped: inline()
    # escapes angle brackets and would otherwise print the tag.
    text = f"<b>{label}.</b> " + inline(caption)
    return KeepTogether([image, Paragraph(text, style["caption"])])


# ---------------------------------------------------------------------------
# the report
# ---------------------------------------------------------------------------
def flowables(blocks: list[dict], style: dict, width: float,
              figure_scale: float) -> tuple[list, int]:
    """Turn the blocks into flowables, inserting each cited figure in place."""
    story: list = []
    placed = 0
    in_references = False
    table_number = 0
    seen_title = False

    for block in blocks:
        kind = block["kind"]

        if kind == "h1":
            story.append(Paragraph(inline(block["text"]), style["title"]))
            seen_title = True
            continue

        if kind == "h2":
            name = block["text"]
            in_references = name.strip().lower() == "references"
            # IEEE sets section headings in capitals, including REFERENCES.
            # The abstract's heading is the one exception.
            heading = name if name.lower() == "abstract" else name.upper()
            story.append(Paragraph(inline(heading), style["h2"]))
            continue

        if kind == "h3":
            story.append(Paragraph(inline(block["text"]), style["h3"]))
            continue

        if kind == "rule":
            continue

        if kind == "table":
            table_number += 1
            story.append(Spacer(1, 4))
            story.append(table_flowable(block["rows"],
                                        block.get("align", []),
                                        style, width))
            story.append(Spacer(1, 8))
            continue

        if kind == "bullets":
            for item in block["items"]:
                story.append(Paragraph(inline(item), style["bullet"],
                                       bulletText="\u2022"))
            continue

        text = block["text"]
        if in_references:
            story.append(Paragraph(inline(text), style["reference"]))
            continue

        # The two metadata lines under the title are centred, not justified.
        chosen = style["byline"] if (seen_title and len(story) <= 3
                                     and text.startswith("**")) else style["body"]
        story.append(Paragraph(inline(text), chosen))

        # A figure goes immediately after the paragraph that first cites it,
        # so the reader meets the picture where the argument needs it.
        for label, (name, caption) in FIGURES.items():
            if f"({label})" in text:
                story.append(figure_flowable(
                    label, name, caption, style, width, figure_scale))
                placed += 1
    return story, placed


def build_report(blocks: list[dict], font: str, figure_scale: float,
                 reference_leading: float) -> tuple[bytes, int, int]:
    """Build the PDF in memory and report its measured page count."""
    buffer = io.BytesIO()
    margin = inch
    document = SimpleDocTemplate(
        buffer, pagesize=A4,
        leftMargin=margin, rightMargin=margin,
        topMargin=margin, bottomMargin=0.85 * inch,
        title=f"{config.COURSE_UNIT} report {config.ACCESS}",
        author=config.ACCESS)
    width = document.width
    style = styles(font, reference_leading)
    story, placed = flowables(blocks, style, width, figure_scale)

    def furniture(canvas, doc):
        canvas.saveState()
        canvas.setFont(font, 9)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawString(margin, 0.55 * inch,
                          f"{config.ACCESS} | DSC8203 {config.COURSE_UNIT}")
        canvas.drawRightString(A4[0] - margin, 0.55 * inch, f"{doc.page}")
        canvas.restoreState()

    document.build(story, onFirstPage=furniture, onLaterPages=furniture)
    return buffer.getvalue(), document.page, placed


def fit_report(blocks: list[dict], font: str) -> dict:
    """Build at successively tighter settings until the page count is legal.

    The draft's word-count estimate put the report at about 12.0 pages -
    inside the range with nothing to spare - and that estimate cannot account
    for where a table breaks or how tall a figure renders. So the page count
    is measured, and if it is over, the levers the draft nominated are pulled
    in order: shrink the figures, then single-space the reference list. Each
    one is recorded, so the formatting can be defended rather than guessed at.
    """
    # Measured, not guessed: at full column width the report comes out at
    # exactly 12 pages - legal, but with no margin for a late edit - and at 80%
    # it comes out at 11 with the figures still readable at A4. So 80% is the
    # preferred setting rather than the first fallback, and full width is not
    # attempted at all. The remaining rungs exist for the case where the prose
    # grows.
    # The rungs trade the reference list's leading before the figures' size:
    # Fig. 1 is a four-panel plot whose axis labels stop being legible below
    # about 70% of the column, while a reference list at 14.5pt instead of
    # 16.5pt is merely tighter. Each setting below was measured on this
    # document and the comments record what it produced.
    attempts = [
        ("figures at 80% of column width, references at 1.5 spacing",
         0.80, 16.5),                                          # 12 pages
        ("figures at 75% of column width, references at 1.2 spacing",
         0.75, 14.5),                                          # 12 pages
        ("figures at 72% of column width, references at 1.2 spacing",
         0.72, 14.5),                                          # 11 pages
        ("figures at 60% of column width, references single-spaced",
         0.60, 12.5),
        ("figures at 50% of column width, references single-spaced",
         0.50, 12.5),
    ]
    # A report that lands on exactly 12 pages is legal and has no room for a
    # late correction: one added sentence makes it illegal. So a setting is
    # taken when it leaves at least a page of margin, and a bare 12 is only
    # accepted if nothing on the ladder does better.
    tried = []
    fallback = None
    for description, scale, leading in attempts:
        data, pages, placed = build_report(blocks, font, scale, leading)
        tried.append({"setting": description, "pages": pages})
        if not 8 <= pages <= 12:
            continue
        result = {"pdf": data, "pages": pages, "figures": placed,
                  "setting": description, "attempts": list(tried)}
        if pages <= 11:
            return result
        fallback = fallback or result
    if fallback is not None:
        fallback["attempts"] = tried
        return fallback
    raise SystemExit(
        "The report does not fit 8-12 pages at any of the planned settings:\n  "
        + "\n  ".join(f"{a['pages']} pages - {a['setting']}" for a in tried)
        + "\nCut prose from Section III in reports/REPORT_DRAFT.md (the draft's "
          "page budget says each figure removed buys back about 157 words), or "
          "add a section if it came out under eight.")


# ---------------------------------------------------------------------------
# the deck
# ---------------------------------------------------------------------------
def parse_outline(text: str) -> tuple[list[dict], str, list[tuple[str, str]]]:
    """Read the slide table, the presenter split and the defence questions."""
    slides = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cells) != 5 or not cells[0].isdigit():
            continue
        slides.append({"number": int(cells[0]), "title": cells[1],
                       "presenter": cells[2], "content": cells[3],
                       "time": cells[4]})

    split = next((line.strip() for line in text.splitlines()
                  if line.strip().startswith("**Split as written:")), "")

    questions = []
    pattern = re.compile(r"\*\*(Q\d+\..+?)\*\*")
    parts = pattern.split(text)
    for i in range(1, len(parts) - 1, 2):
        answer = parts[i + 1].strip().split("\n\n")[0].strip()
        questions.append((parts[i].strip(), answer))
    return slides, split, questions


def strip_markup(text: str) -> str:
    out = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    out = re.sub(r"\*(.+?)\*", r"\1", out)
    return out.replace("`", "")


def build_deck(slides: list[dict], split: str,
               questions: list[tuple[str, str]], path: Path,
               report_title: str, byline: str) -> dict:
    """Write an editable .pptx rather than a PDF of slides.

    The 15 presentation marks are individual and both members must present, so
    the deck has to survive rehearsal: moving a sentence, fixing a number,
    rewriting a line that does not read aloud comfortably. A PDF cannot be
    edited on the morning of the defence. Fonts and sizes are set on every run
    of text rather than left to the theme, since a template's own typeface
    would otherwise override the one chosen here.
    """
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.util import Emu, Inches, Pt

    if len(slides) > 15:
        raise SystemExit(
            f"The outline has {len(slides)} slides and the exam allows 15. "
            f"Merge two in reports/SLIDES_OUTLINE.md.")

    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
    blank = deck.slide_layouts[6]
    ink = RGBColor(0x1A, 0x1A, 0x1A)
    quiet = RGBColor(0x5A, 0x5A, 0x5A)
    accent = RGBColor(0x0B, 0x5F, 0x8A)

    def textbox(slide, left, top, width, height):
        box = slide.shapes.add_textbox(Inches(left), Inches(top),
                                       Inches(width), Inches(height))
        frame = box.text_frame
        frame.word_wrap = True
        return frame

    for entry in slides:
        slide = deck.slides.add_slide(blank)
        is_title = entry["number"] == 1
        if is_title:
            # The outline's first row says "project title, both access
            # numbers" - an instruction to the group, not a line to project
            # on a screen. Slide 1 therefore carries the report's own title
            # and byline, so the deck and the report cannot drift apart.
            opening = entry["content"].split(". ", 1)[-1]
            opening = re.sub(r"^One sentence:\s*", "", opening)
            entry = dict(entry, title=report_title, content=byline + " " + opening)

        # The title slide carries the report's full title, which runs to three
        # lines at this size, so it is given its own geometry rather than
        # being allowed to overrun the rule beneath it.
        head_top, head_height = (0.85, 2.1) if is_title else (0.55, 0.9)
        rule_top = head_top + head_height
        body_top = rule_top + 0.35

        rule = slide.shapes.add_shape(1, Inches(0.8), Inches(rule_top),
                                      Inches(11.7), Emu(14000))
        rule.fill.solid()
        rule.fill.fore_color.rgb = accent
        rule.line.fill.background()
        rule.shadow.inherit = False

        head = textbox(slide, 0.8, head_top, 11.7, head_height)
        run = head.paragraphs[0].add_run()
        run.text = strip_markup(entry["title"])
        run.font.name, run.font.bold = "Trebuchet MS", True
        run.font.size = Pt(32 if is_title else 28)
        run.font.color.rgb = ink

        body = textbox(slide, 0.8, body_top, 11.7, 6.4 - body_top)
        sentences = [s.strip() for s in re.split(r"(?<=[.?])\s+",
                                                 strip_markup(entry["content"]))
                     if s.strip()]
        for position, sentence in enumerate(sentences):
            paragraph = body.paragraphs[0] if position == 0 \
                else body.add_paragraph()
            paragraph.space_after = Pt(10)
            bullet = paragraph.add_run()
            bullet.text = sentence if is_title else f"\u2022  {sentence}"
            bullet.font.name = "Trebuchet MS"
            bullet.font.size = Pt(22 if is_title else 20)
            bullet.font.color.rgb = ink

        foot = textbox(slide, 0.8, 6.55, 11.7, 0.5)
        tag = foot.paragraphs[0].add_run()
        tag.text = (f"{config.ACCESS}  |  slide {entry['number']} of "
                    f"{len(slides)}  |  presenter {entry['presenter']}  |  "
                    f"{entry['time']}")
        tag.font.name, tag.font.size = "Trebuchet MS", Pt(12)
        tag.font.color.rgb = quiet

        notes = slide.notes_slide.notes_text_frame
        lines = [f"PRESENTER: {entry['presenter']}   TARGET: {entry['time']}",
                 "", strip_markup(entry["content"])]
        if is_title:
            lines += ["", split and strip_markup(split), "",
                      "DEFENCE QUESTIONS - both members answer all of them:"]
            lines += [f"{q}  {a}" for q, a in questions]
        notes.text = "\n".join(line for line in lines if line is not None)

    deck.save(str(path))
    owners: dict[str, int] = {}
    for entry in slides:
        owners[entry["presenter"]] = owners.get(entry["presenter"], 0) + 1
    return {"slides": len(slides), "owners": owners,
            "defence_questions": len(questions)}


# ---------------------------------------------------------------------------
def main() -> None:
    print(f"\nTYPESETTING THE SUBMISSION ({config.ACCESS})")
    font = register_fonts()

    draft_path = config.REPORTS / "REPORT_DRAFT.md"
    outline_path = config.REPORTS / "SLIDES_OUTLINE.md"
    for path in (draft_path, outline_path):
        if not path.exists():
            raise SystemExit(f"{path} is missing. Run: python src/make_report.py")

    draft = draft_path.read_text(encoding="utf-8")
    # Fingerprint the part of the draft that is actually typeset - everything
    # above the page-budget section, which make_report.py rewrites on every
    # run. make_report.py recomputes the same digest, so it can tell whether
    # the measured page count below still describes the prose it just wrote,
    # and say so instead of publishing a stale number beside a fresh estimate.
    stem = draft.split("## Page budget (delete before submission)")[0]
    digest = draft_digest(stem)
    blocks = drop_working_sections(parse_blocks(draft))
    fitted = fit_report(blocks, font)

    report_path = config.REPORTS / f"{config.ACCESS}_report.pdf"
    report_path.write_bytes(fitted["pdf"])
    print(f"\n  report: {report_path.relative_to(config.ROOT)}")
    print(f"  Trebuchet MS {BODY_SIZE}pt, leading {BODY_LEADING:.0f}pt "
          f"(= {SPACING} spacing), justified, IEEE references")
    print(f"  PAGES: {fitted['pages']}  (the exam requires 8-12)")
    print(f"  {fitted['figures']} cited figure(s) placed; {fitted['setting']}")
    for attempt in fitted["attempts"][:-1]:
        print(f"    rejected at {attempt['pages']} pages: {attempt['setting']}")

    slides, split, questions = parse_outline(
        outline_path.read_text(encoding="utf-8"))
    deck_path = config.REPORTS / f"{config.ACCESS}_slides.pptx"
    report_title = next((b["text"] for b in blocks if b["kind"] == "h1"),
                        config.COURSE_UNIT)
    byline = (f"Access numbers {config.ACCESS.replace('_', ', ')}  |  "
              f"{config.PROGRAM}  |  DSC8203 {config.COURSE_UNIT}.")
    deck = build_deck(slides, split, questions, deck_path, report_title, byline)
    print(f"\n  deck: {deck_path.relative_to(config.ROOT)}")
    print(f"  SLIDES: {deck['slides']}  (the exam allows at most 15)")
    for owner, count in sorted(deck["owners"].items()):
        print(f"    {owner}: {count} slides")
    print(f"  {deck['defence_questions']} rehearsal questions carried in the "
          f"notes of slide 1; the oral mark is individual")

    placeholders = sorted(set(re.findall(r"\[VERIFY[^\]]*\]", draft)))
    if placeholders:
        print(f"\n  {len(placeholders)} placeholder(s) still to resolve before "
              f"submission:")
        for item in placeholders:
            print(f"    - {item}")

    summary = {"access": config.ACCESS, "draft_digest": digest,
               "report": report_path.name, "pages": fitted["pages"],
               "font": "Trebuchet MS", "size_pt": BODY_SIZE,
               "leading_pt": BODY_LEADING, "alignment": "justified",
               "figures_placed": fitted["figures"],
               "fit_setting": fitted["setting"],
               "fit_attempts": fitted["attempts"],
               "deck": deck_path.name, "slides": deck["slides"],
               "presenter_split": deck["owners"],
               "placeholders": placeholders}
    out = config.REPORTS / "build_pdf.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n  wrote {out.relative_to(config.ROOT)}")
    print(f"\n  submission zip should be named: {config.ZIP_NAME}")


if __name__ == "__main__":
    main()
