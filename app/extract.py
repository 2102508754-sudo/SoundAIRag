"""Extract page text from PDFs while filtering common running noise."""
import re

import pymupdf

NOISE = re.compile(r"^(?:Reprint\s+\d{4}-\d{2}|SCIENCE|SOUND|OUND|\d{1,3})$", re.I)


def _dedupe_lines(text: str) -> str:
    """Remove empty, running-header, and immediately repeated lines."""
    out: list[str] = []
    for line in (part.strip() for part in text.splitlines()):
        if not line or NOISE.fullmatch(line):
            continue
        if out and line == out[-1]:
            continue
        out.append(line)
    return "\n".join(out)


def extract_pages(pdf_path: str) -> list[dict[str, object]]:
    """Return nonempty pages as {page, text}; reject invalid and image-only PDFs."""
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as exc:
        raise ValueError(f"Not a valid PDF: {exc}") from exc
    if doc.page_count == 0:
        raise ValueError("PDF has no pages")

    pages: list[dict[str, object]] = []
    for page_number, page in enumerate(doc, start=1):
        midpoint = page.rect.width / 2
        blocks = [block for block in page.get_text("blocks") if block[6] == 0]

        def reading_order(block: tuple) -> tuple[int, float, float]:
            column = 0 if block[0] < midpoint - 20 else 1
            return column, round(block[1]), block[0]

        blocks.sort(key=reading_order)
        text = _dedupe_lines("\n".join(block[4] for block in blocks))
        if text:
            pages.append({"page": page_number, "text": text})

    if sum(len(str(page["text"])) for page in pages) < 200:
        raise ValueError("No extractable text (scanned PDFs are not supported)")
    doc.close()
    return pages
