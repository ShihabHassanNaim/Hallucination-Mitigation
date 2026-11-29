"""Export a .docx to PDF using Word.

The paper is laid out with continuous section breaks to switch between
one- and two-column regions.  Word resolves those when it opens the file,
so the PDF is produced by driving Word through COM rather than by a
converter that would not understand the column layout.

Usage:
    python scripts/paper/docx_to_pdf.py Paper/CRISP_paper.docx
"""

from __future__ import annotations

import sys
from pathlib import Path


def export(docx_path: Path, pdf_path: Path | None = None) -> Path:
    import win32com.client as win32

    docx_path = Path(docx_path).resolve()
    if pdf_path is None:
        pdf_path = docx_path.with_suffix(".pdf")
    pdf_path = Path(pdf_path).resolve()

    word = win32.gencache.EnsureDispatch("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    doc = None
    try:
        doc = word.Documents.Open(str(docx_path), ReadOnly=False)
        # Resolve the page layout before exporting: the section breaks that
        # carry the column settings are only laid out once Word has
        # repaginated the document.
        doc.Repaginate()
        try:
            doc.Fields.Update()
        except Exception:
            pass
        doc.SaveAs(str(pdf_path), FileFormat=17)  # wdFormatPDF
    finally:
        if doc is not None:
            doc.Close(SaveChanges=0)
        word.Quit()
    return pdf_path


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: docx_to_pdf.py <file.docx> [file.pdf]")
        return 2
    docx = Path(sys.argv[1])
    pdf = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    out = export(docx, pdf)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
