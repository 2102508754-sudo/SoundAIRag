"""Sentence-aware chunking with overlap and source-page metadata."""
import re

SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
HEADING = re.compile(r"^(\d{1,2}\.\d(?:\.\d)?)\s+([A-Za-z].{2,80})$")


def _word_count(text: str) -> int:
    return len(text.split())


def chunk_pages(
    pages: list[dict[str, object]], target_words: int = 140, overlap_words: int = 30
) -> list[dict[str, object]]:
    """Group sentences into bounded chunks, carrying a short sentence overlap."""
    if target_words < 1 or overlap_words < 0 or overlap_words >= target_words:
        raise ValueError("Require target_words > overlap_words >= 0")

    chunks: list[dict[str, object]] = []
    section = "Introduction"
    sentences: list[tuple[str, int]] = []

    def flush() -> None:
        nonlocal sentences
        if not sentences:
            return
        text = " ".join(sentence for sentence, _ in sentences).strip()
        if _word_count(text) >= 15:
            chunks.append({
                "id": f"c{len(chunks):03d}",
                "text": text,
                "pages": sorted({page for _, page in sentences}),
                "section": section,
            })
        tail: list[tuple[str, int]] = []
        count = 0
        for item in reversed(sentences):
            tail.insert(0, item)
            count += _word_count(item[0])
            if count >= overlap_words:
                break
        sentences = tail if overlap_words else []

    for page in pages:
        page_number = int(page["page"])
        paragraph: list[str] = []
        units: list[tuple[bool, str]] = []
        for line in str(page["text"]).splitlines():
            if HEADING.match(line.strip()):
                if paragraph:
                    units.append((False, " ".join(paragraph)))
                    paragraph = []
                units.append((True, line.strip()))
            else:
                paragraph.append(line.strip())
        if paragraph:
            units.append((False, " ".join(paragraph)))

        for is_heading, unit in units:
            if is_heading:
                flush()
                sentences = []
                section = unit
                continue
            for sentence in SENTENCE.split(unit):
                sentence = sentence.strip()
                if not sentence:
                    continue
                words = sentence.split()
                pieces = [
                    " ".join(words[start : start + target_words])
                    for start in range(0, len(words), target_words)
                ] if len(words) > target_words else [sentence]
                for piece in pieces:
                    sentences.append((piece, page_number))
                    if _word_count(" ".join(item[0] for item in sentences)) >= target_words:
                        flush()

    flush()
    return chunks
