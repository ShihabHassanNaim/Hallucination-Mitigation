"""A minimal IEEEtran-style renderer for the CRISP conference paper.

The thesis book uses its own layout (single column, 12 pt, 1.25 in left
margin) because that is what the DIU template asks for. A conference paper
in the style of the AutoHall paper (arXiv:2310.00259) needs a different
layout, and this module provides it:

  page      US Letter 8.5 x 11 in, margins 0.75 in top, 0.75 in bottom,
            0.625 in left and right -- two columns, 0.25 in gutter
  title     24 pt Times New Roman, centred, spanning both columns
  authors   11 pt centred
  abstract  9 pt bold-italic label, 9 pt body, single column, indented
  body      10 pt Times New Roman, justified, 11 pt leading
  headings  Roman numerals for sections (I, II, ...), letters for
            subsections (A, B, ...), small caps
  tables    8 pt, booktabs-style horizontal rules only
  figures   centred, 8 pt centred caption in small caps

The class below is deliberately small and separate from
``scripts/thesis/renderer.py``: the thesis renderer emits a book and
asserts nothing about columns, whereas this one has to place a wide
two-column figure correctly.
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

FONT = "Times New Roman"

SZ_TITLE = 20
SZ_AUTHOR = 11
SZ_ABSTRACT = 9
SZ_BODY = 10
SZ_TABLE = 8
SZ_CAPTION = 8
SZ_REF = 8

COL_GUTTER = Inches(0.25)
COL_W = Inches((8.5 - 0.625 * 2 - 0.25) / 2)   # 3.5 in per column
TEXT_W = Inches(8.5 - 0.625 * 2)               # 7.25 in


# ---------------------------------------------------------------------------
# low-level helpers
# ---------------------------------------------------------------------------

def set_font(run, size, bold=False, italic=False, small_caps=False,
             color=None):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    if small_caps:
        run.font.small_caps = True
    if color is not None:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), FONT)


def spacing(p, line=1.0, before=0, after=0):
    pf = p.paragraph_format
    pf.line_spacing = line
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)


def _rule(p, edge, sz=6, color="000000"):
    """Put a horizontal rule above or below a paragraph (booktabs style)."""
    ppr = p._p.get_or_add_pPr()
    borders = ppr.find(qn("w:pBdr"))
    if borders is None:
        borders = OxmlElement("w:pBdr")
        ppr.append(borders)
    el = OxmlElement(f"w:{edge}")
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), str(sz))
    el.set(qn("w:space"), "2")
    el.set(qn("w:color"), color)
    borders.append(el)


def _no_table_borders(table):
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "none")
        el.set(qn("w:sz"), "0")
        el.set(qn("w:space"), "0")
        borders.append(el)
    tbl_pr.append(borders)


def _table_rule(table, edge, sz=6):
    """A booktabs rule on one edge of a table."""
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for name in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{name}")
        if name == edge:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")
        else:
            el.set(qn("w:val"), "none")
            el.set(qn("w:sz"), "0")
            el.set(qn("w:space"), "0")
        borders.append(el)
    tbl_pr.append(borders)


def _repeat_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    tr_pr.append(el)


def _fixed_grid(table, col_inches):
    """Pin a table to a fixed layout with an explicit column grid.

    python-docx sets ``cell.width`` per cell, but Word recomputes the
    layout from the table grid unless the layout algorithm is fixed and
    the grid carries the same widths.  A table whose grid disagrees with
    its cell widths overflows the text column.
    """
    tbl_pr = table._tbl.tblPr
    layout = tbl_pr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tbl_pr.append(layout)
    layout.set(qn("w:type"), "fixed")

    twips = [int(round(w * 1440)) for w in col_inches]
    grid = table._tbl.find(qn("w:tblGrid"))
    if grid is not None:
        table._tbl.remove(grid)
    grid = OxmlElement("w:tblGrid")
    for t in twips:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(t))
        grid.append(gc)
    tbl_pr.addnext(grid)

    table.autofit = False
    for row in table.rows:
        for i, cell in enumerate(row.cells):
            if i < len(twips):
                cell.width = Inches(col_inches[i])


def _set_columns(section, num=2, space=COL_GUTTER, equal=True):
    """Put a section into `num` columns."""
    sect_pr = section._sectPr
    cols = sect_pr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sect_pr.append(cols)
    cols.set(qn("w:num"), str(num))
    cols.set(qn("w:space"), str(int(space.inches * 1440)))
    if equal:
        cols.set(qn("w:equalWidth"), "1")
    else:
        cols.set(qn("w:equalWidth"), "0")


def _parts_tuple(part):
    """Normalise one (text, style) part.

    A bare string is a part with no style; a two-element sequence is used
    as-is.  Anything longer is truncated, because a stray element in the
    content should not silently drop the rest of a sentence.
    """
    if isinstance(part, str):
        return part, ""
    seq = list(part)
    if not seq:
        return "", ""
    if len(seq) == 1:
        return str(seq[0]), ""
    return str(seq[0]), str(seq[1])


def _field(p, instr):
    """Insert a Word field (used for page numbers)."""
    run = p.add_run()
    r = run._element
    fc = OxmlElement("w:fldChar")
    fc.set(qn("w:fldCharType"), "begin")
    r.append(fc)
    run2 = p.add_run()
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = instr
    run2._element.append(it)
    run3 = p.add_run()
    fc2 = OxmlElement("w:fldChar")
    fc2.set(qn("w:fldCharType"), "end")
    run3._element.append(fc2)
    for rr in (run, run2, run3):
        set_font(rr, SZ_BODY)


# ---------------------------------------------------------------------------
# the paper
# ---------------------------------------------------------------------------

class Paper:
    def __init__(self, out_path):
        self.doc = Document()
        self.out = Path(out_path)
        self.sec_no = 0
        self.sub_no = 0
        self.sub2_no = 0
        self.fig_no = 0
        self.tab_no = 0
        self.eq_no = 0
        self.refs = []
        self._setup_styles()
        self._setup_page()
        # The title block spans both columns, so the document opens in a
        # one-column section and the body switches to two columns after the
        # abstract.
        _set_columns(self.doc.sections[0], 1)

    # -- setup ---------------------------------------------------------------

    def _setup_styles(self):
        st = self.doc.styles["Normal"]
        st.font.name = FONT
        st.font.size = Pt(SZ_BODY)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        st.element.rPr.rFonts.set(qn("w:cs"), FONT)
        pf = st.paragraph_format
        pf.line_spacing = 1.0
        pf.space_after = Pt(0)

    def _setup_page(self):
        s = self.doc.sections[0]
        s.page_width = Inches(8.5)
        s.page_height = Inches(11)
        s.left_margin = Inches(0.625)
        s.right_margin = Inches(0.625)
        s.top_margin = Inches(0.75)
        s.bottom_margin = Inches(0.75)
        _set_columns(s, 2)

    # -- front matter --------------------------------------------------------

    def title(self, text):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        spacing(p, 1.0, 0, 6)
        run = p.add_run(text)
        set_font(run, SZ_TITLE)
        return p

    def authors(self, names, affiliation):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        spacing(p, 1.0, 0, 2)
        run = p.add_run(names)
        set_font(run, SZ_AUTHOR)
        for line in affiliation.split("\n"):
            p2 = self.doc.add_paragraph()
            p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
            spacing(p2, 1.0, 0, 1)
            run2 = p2.add_run(line)
            set_font(run2, SZ_AUTHOR - 1, italic=True)
        self.doc.paragraphs[-1].paragraph_format.space_after = Pt(8)
        return p

    def abstract(self, text, index_terms):
        """The abstract and index terms, spanning the full page width."""
        p = self.doc.add_paragraph()
        spacing(p, 1.0, 6, 2)
        r = p.add_run("Abstract—")
        set_font(r, SZ_ABSTRACT, bold=True, italic=True)
        r2 = p.add_run(text)
        set_font(r2, SZ_ABSTRACT)

        p2 = self.doc.add_paragraph()
        spacing(p2, 1.0, 2, 8)
        r3 = p2.add_run("Index Terms—")
        set_font(r3, SZ_ABSTRACT, bold=True, italic=True)
        r4 = p2.add_run(index_terms)
        set_font(r4, SZ_ABSTRACT)
        return p

    def start_body(self):
        """Open the two-column section that the body lives in."""
        s = self.doc.add_section(WD_SECTION.CONTINUOUS)
        _set_columns(s, 2)
        s.left_margin = Inches(0.625)
        s.right_margin = Inches(0.625)
        s.top_margin = Inches(0.75)
        s.bottom_margin = Inches(0.75)
        return s

    # -- text ----------------------------------------------------------------

    def para(self, parts, size=SZ_BODY, align="justify", before=0, after=0,
             indent=None, first_line=None):
        """parts: a string, or a list of (text, style) pairs.

        style is one of '', 'b', 'i', 'bi', 'sc' (small caps), 'it'
        (italic small caps) or 'ref' (a citation marker).
        """
        p = self.doc.add_paragraph()
        p.alignment = {
            "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
            "left": WD_ALIGN_PARAGRAPH.LEFT,
            "center": WD_ALIGN_PARAGRAPH.CENTER,
            "right": WD_ALIGN_PARAGRAPH.RIGHT,
        }[align]
        spacing(p, 1.0, before, after)
        if indent is not None:
            p.paragraph_format.left_indent = Inches(indent)
        if first_line is not None:
            p.paragraph_format.first_line_indent = Inches(first_line)
        if isinstance(parts, str):
            parts = [(parts, "")]
        for part in parts:
            text, st = _parts_tuple(part)
            run = p.add_run(text)
            set_font(run, size,
                     bold="b" in st,
                     italic="i" in st,
                     small_caps=("sc" in st or "it" in st))
        return p

    def body(self, text, after=0):
        """A body paragraph with a first-line indent, as IEEE sets them."""
        return self.para(text, align="justify", after=after,
                         first_line=0.2)

    def bullet(self, parts, indent=0.22):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        spacing(p, 1.0, 0, 1)
        p.paragraph_format.left_indent = Inches(indent + 0.16)
        p.paragraph_format.first_line_indent = Inches(-0.16)
        if isinstance(parts, str):
            parts = [(parts, "")]
        r = p.add_run("•\t")
        set_font(r, SZ_BODY)
        for part in parts:
            text, st = _parts_tuple(part)
            run = p.add_run(text)
            set_font(run, SZ_BODY,
                     bold="b" in st, italic="i" in st,
                     small_caps=("sc" in st or "it" in st))
        return p

    # -- headings ------------------------------------------------------------

    ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX",
             "X", "XI", "XII"]

    def section(self, title, number=None):
        """A Roman-numbered section heading."""
        if number is None:
            self.sec_no += 1
            self.sub_no = 0
            self.sub2_no = 0
            number = self.sec_no
        else:
            self.sec_no = number
            self.sub_no = 0
            self.sub2_no = 0
        p = self.doc.add_paragraph()
        spacing(p, 1.0, 6, 2)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(f"{self.ROMAN[number]}. ")
        set_font(r, SZ_BODY, small_caps=True)
        r2 = p.add_run(title)
        set_font(r2, SZ_BODY, small_caps=True)
        return p

    def subsection(self, title):
        """A lettered subsection heading."""
        self.sub_no += 1
        self.sub2_no = 0
        letter = chr(ord("A") + self.sub_no - 1)
        p = self.doc.add_paragraph()
        spacing(p, 1.0, 5, 1)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(f"{letter}. ")
        set_font(r, SZ_BODY, italic=True)
        r2 = p.add_run(title)
        set_font(r2, SZ_BODY, italic=True)
        return p

    def subsubsection(self, title):
        """A run-in italic sub-subsection heading."""
        self.sub2_no += 1
        p = self.doc.add_paragraph()
        spacing(p, 1.0, 4, 1)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(f"{chr(ord('a') + self.sub2_no - 1)}) ")
        set_font(r, SZ_BODY, italic=True)
        r2 = p.add_run(title)
        set_font(r2, SZ_BODY, italic=True)
        return p

    def caption(self, kind, text, before=3, after=6):
        """A figure or table caption: 'Fig. 1.' in small caps, then text."""
        if kind == "Figure":
            self.fig_no += 1
            label = f"Fig. {self.fig_no}."
        else:
            self.tab_no += 1
            label = f"TABLE {self.tab_no}"
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if kind == "Figure" \
            else WD_ALIGN_PARAGRAPH.LEFT
        spacing(p, 1.0, before, after)
        p.paragraph_format.keep_with_next = (kind == "Table")
        r = p.add_run(f"{label} ")
        set_font(r, SZ_CAPTION, small_caps=(kind == "Figure"))
        r2 = p.add_run(text)
        set_font(r2, SZ_CAPTION)
        return p

    # -- floats --------------------------------------------------------------

    def figure(self, path, width_in, caption_text, span=False):
        """Insert a figure, optionally spanning both columns."""
        if span:
            self._start_full_width()
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        spacing(p, 1.0, 4, 0)
        run = p.add_run()
        run.add_picture(str(path), width=Inches(width_in))
        self.caption("Figure", caption_text)
        if span:
            self._end_full_width()
        return p

    def _start_full_width(self):
        """Open a one-column section so a wide figure spans the page.

        The break is continuous so that a spanning float stays on the page
        it was written on instead of pushing the text into a fresh one.
        The earlier overlap that forced a page break came from tables
        whose grid disagreed with their cell widths; ``_fixed_grid`` has
        since pinned both, so the grid no longer overflows its column.
        """
        s = self.doc.add_section(WD_SECTION.CONTINUOUS)
        _set_columns(s, 1)
        s.left_margin = Inches(0.625)
        s.right_margin = Inches(0.625)
        s.top_margin = Inches(0.75)
        s.bottom_margin = Inches(0.75)
        return s

    def _end_full_width(self):
        s = self.doc.add_section(WD_SECTION.CONTINUOUS)
        _set_columns(s, 2)
        s.left_margin = Inches(0.625)
        s.right_margin = Inches(0.625)
        s.top_margin = Inches(0.75)
        s.bottom_margin = Inches(0.75)
        return s

    def table(self, header, rows, caption_text, widths=None, align=None,
              span=False, after=6):
        """A booktabs-style table.

        header: list of column titles (or None for no header row).
        rows:   list of lists of cell strings.  A cell may be a string or a
                list of (text, style) parts.
        widths: list of relative column widths.
        align:  list of 'l' / 'c' / 'r' per column.
        """
        if span:
            self._start_full_width()
        self.caption("Table", caption_text, before=6, after=2)

        ncols = len(header) if header else len(rows[0])
        t = self.doc.add_table(rows=0, cols=ncols)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False

        # Word will not honour a fixed table layout unless the table grid
        # itself is written out and the layout algorithm is pinned to
        # "fixed"; without this the table overflows the column.
        avail = (7.25 if span else 3.4)
        total = sum(widths) if widths else ncols
        col_in = [avail * w / total for w in (widths or [1] * ncols)]
        _fixed_grid(t, col_in)

        if header:
            row = t.add_row()
            for i, cell_text in enumerate(header):
                cell = row.cells[i]
                cell.text = ""
                p = cell.paragraphs[0]
                spacing(p, 1.0, 1, 1)
                if align and align[i] == "c":
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                elif align and align[i] == "r":
                    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                r = p.add_run(cell_text)
                set_font(r, SZ_TABLE, bold=True)
            _repeat_header(row)
        _table_rule(t, "top", sz=10)

        for r_data in rows:
            row = t.add_row()
            for i, cell_text in enumerate(r_data):
                cell = row.cells[i]
                cell.text = ""
                p = cell.paragraphs[0]
                spacing(p, 1.0, 0.5, 0.5)
                if align and align[i] == "c":
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                elif align and align[i] == "r":
                    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                parts = cell_text if isinstance(cell_text, list) \
                    else [(str(cell_text), "")]
                for part in parts:
                    text, st = _parts_tuple(part)
                    run = p.add_run(text)
                    set_font(run, SZ_TABLE,
                             bold="b" in st, italic="i" in st,
                             small_caps=("sc" in st))
        _table_rule(t, "bottom", sz=6)

        if span:
            self._end_full_width()
        # A table must be followed by a paragraph or Word merges it with
        # whatever comes next.
        sp = self.doc.add_paragraph()
        spacing(sp, 1.0, 0, after)
        return t

    def equation(self, text, number=None):
        """A centred display equation with a right-aligned number."""
        if number is None:
            self.eq_no += 1
            number = self.eq_no
        t = self.doc.add_table(rows=1, cols=3)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        _no_table_borders(t)
        widths = [0.9, 2.9, 0.6]
        avail = 3.4
        col_in = [avail * w / sum(widths) for w in widths]
        _fixed_grid(t, col_in)
        for i, cell in enumerate(t.rows[0].cells):
            cell.text = ""
            p = cell.paragraphs[0]
            spacing(p, 1.0, 3, 3)
            if i == 0:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            elif i == 1:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            run = p.add_run(text if i == 1 else (f"({number})" if i == 2 else ""))
            set_font(run, SZ_BODY, italic=(i == 1))
        return t

    # -- references ----------------------------------------------------------

    def reference(self, parts):
        """One bibliography entry, hanging-indented."""
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        spacing(p, 1.0, 0, 2)
        p.paragraph_format.left_indent = Inches(0.22)
        p.paragraph_format.first_line_indent = Inches(-0.22)
        if isinstance(parts, str):
            parts = [(parts, "")]
        for part in parts:
            text, st = _parts_tuple(part)
            run = p.add_run(text)
            set_font(run, SZ_REF,
                     bold="b" in st, italic="i" in st,
                     small_caps=("sc" in st))
        self.refs.append(p)
        return p

    # -- finishing -----------------------------------------------------------

    def add_footer_page_numbers(self):
        for section in self.doc.sections:
            footer = section.footer
            footer.is_linked_to_previous = False
            p = footer.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in list(p.runs):
                r._element.getparent().remove(r._element)
            _field(p, " PAGE ")

    def save(self):
        self.doc.save(str(self.out))
