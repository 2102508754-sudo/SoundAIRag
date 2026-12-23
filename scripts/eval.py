"""Run a local golden-set evaluation: python -m scripts.eval Sound.pdf."""
import json
import sys

import numpy as np

from app import chunker, extract, images, llm, rag


def main(pdf_path: str) -> None:
    chunks = chunker.chunk_pages(extract.extract_pages(pdf_path))
    vectors = np.vstack([
        llm.embed(["search_document: " + chunk["text"] for chunk in chunks[start : start + 16]])
        for start in range(0, len(chunks), 16)
    ])
    diagrams = images.load_images()
    diagram_vectors = images.build_image_index(diagrams)
    with open("tests/golden.json", encoding="utf-8") as stream:
        questions = json.load(stream)

    answer_ok = image_ok = 0
    for item in questions:
        result = rag.answer(item["q"], chunks, vectors, images.relevant_descriptions(item["q"], diagrams))
        print(f"\nQ: {item['q']}")
        print(f"A: {result['answer']}")
        image = images.pick_image(item["q"], result["answer"], diagrams, diagram_vectors, result["grounded"])
        image_id = image["id"] if image else None
        expected_refusal = bool(item.get("expect_refusal"))
        answer_correct = (not result["grounded"]) if expected_refusal else (
            result["grounded"] and all(word.lower() in result["answer"].lower() for word in item.get("expect_words", []))
        )
        image_correct = image_id == item.get("expect_image")
        answer_ok += answer_correct
        image_ok += image_correct
        print(
            f"{item['q'][:52]:52} score={result['top_score']:.3f} image={image_id} "
            f"answer={'OK' if answer_correct else 'FAIL'} image_check={'OK' if image_correct else 'FAIL'}"
        )
    print(f"answer checks: {answer_ok}/{len(questions)}; image checks: {image_ok}/{len(questions)}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m scripts.eval Sound.pdf")
    main(sys.argv[1])
