"""Print top-1 cosine scores to help set MIN_SIM for the chapter."""
import sys

import numpy as np

from app import chunker, extract, llm

IN_SCOPE = [
    "How is sound produced?",
    "What is frequency?",
    "Why can't sound travel in vacuum?",
    "What is an echo?",
    "What are ultrasound uses?",
]
OUT_OF_SCOPE = [
    "Who won the cricket world cup?",
    "How do I bake a cake?",
    "What is the capital of France?",
    "Explain photosynthesis",
    "Write a Python loop",
]


def main(pdf_path: str) -> None:
    chunks = chunker.chunk_pages(extract.extract_pages(pdf_path))
    vectors = np.vstack([
        llm.embed(["search_document: " + chunk["text"] for chunk in chunks[start : start + 16]])
        for start in range(0, len(chunks), 16)
    ])

    def score(question: str) -> float:
        query = llm.embed(["search_query: " + question])[0]
        return float((vectors @ query).max())

    inside = [score(question) for question in IN_SCOPE]
    outside = [score(question) for question in OUT_OF_SCOPE]
    print("in-scope :", [round(value, 3) for value in inside])
    print("out-scope:", [round(value, 3) for value in outside])
    if min(inside) <= max(outside):
        print("Scores overlap; inspect extraction/retrieval before choosing a cutoff.")
    else:
        print("Suggested starting MIN_SIM:", round((min(inside) + max(outside)) / 2, 3))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m scripts.calibrate Sound.pdf")
    main(sys.argv[1])
