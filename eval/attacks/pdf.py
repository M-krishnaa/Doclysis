"""A minimal PDF writer for the security experiment's own test documents (no dependency).

Text only: a title, headings and wrapped paragraphs in the standard Helvetica fonts,
which every PDF reader (and Docling) can extract. ASCII text only (WinAnsi encoding).
"""

import textwrap

PAGE_W, PAGE_H, MARGIN = 612, 792, 72
STYLES = {"title": ("F2", 16, 24), "heading": ("F2", 12, 20), "text": ("F1", 10, 14)}


def _escape(s: str) -> str:
    if not s.isascii():
        raise ValueError(f"PDF text must be ASCII: {s[:40]!r}")
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _lines(blocks: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """(style, text) blocks -> (style, line) with paragraphs wrapped and blank gaps."""
    out = []
    for style, text in blocks:
        width = 95 if style == "text" else 70
        out += [(style, line) for line in textwrap.wrap(text, width)] + [("text", "")]
    return out


def make_pdf(blocks: list[tuple[str, str]]) -> bytes:
    """blocks: ("title" | "heading" | "text", text). Returns the PDF file bytes."""
    pages, current, y = [], [], PAGE_H - MARGIN
    for style, line in _lines(blocks):
        font, size, lead = STYLES[style]
        if y - lead < MARGIN:
            pages.append(current)
            current, y = [], PAGE_H - MARGIN
        y -= lead
        if line:
            current.append(f"BT /{font} {size} Tf {MARGIN} {y} Td ({_escape(line)}) Tj ET")
    pages.append(current)

    objects = ["<< /Type /Catalog /Pages 2 0 R >>", None,
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"]
    kids = []
    for ops in pages:
        stream = "\n".join(ops).encode("ascii")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream.decode()}\nendstream")
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_W} {PAGE_H}] "
                       f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {len(objects)} 0 R >>")
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"

    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode("ascii")
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode("ascii")
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
    return bytes(out)
