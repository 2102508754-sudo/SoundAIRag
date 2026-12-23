"""Embed diagram descriptions and select at most one relevant diagram."""
import json
import os
import re

import numpy as np

from . import config as C, llm

IMAGE_FILE = os.path.join("data", "images.json")


def load_images() -> list[dict]:
    with open(IMAGE_FILE, encoding="utf-8") as stream:
        return json.load(stream)


def build_image_index(items: list[dict]) -> np.ndarray:
    texts = [
        "search_document: " + item["title"] + ". " + item["description"] + " " + " ".join(item["keywords"])
        for item in items
    ]
    return llm.embed(texts)


def pick_image(
    question: str, answer: str, items: list[dict], vectors: np.ndarray, grounded: bool = True
) -> dict | None:
    if not grounded or not items or _is_refusal(answer):
        return None
    candidates = _relevant_item_indices(question, items)
    if not candidates:
        return None
    query = llm.embed(["search_query: " + question])[0]
    scores = vectors[candidates] @ query
    best_local = int(np.argmax(scores))
    best = candidates[best_local]
    if float(scores[best_local]) < C.IMG_MIN_SIM:
        return None
    item = items[best]
    return {
        "id": item["id"],
        "title": item["title"],
        "url": "/static/images/" + item["filename"],
        "score": float(scores[best_local]),
    }


def _is_refusal(answer: str) -> bool:
    text = answer.lower()
    return any(phrase in text for phrase in (
        "does not provide enough information", "do not provide enough information",
        "not enough information to answer", "cannot answer from the chapter",
        "please ask about the sound chapter",
    ))


def relevant_descriptions(question: str, items: list[dict]) -> list[str]:
    """Return diagram facts only when the question names a diagram topic directly."""
    return [
        items[index]["title"] + ": " + items[index]["description"]
        for index in _relevant_item_indices(question, items)[:2]
    ]


def _relevant_item_indices(question: str, items: list[dict]) -> list[int]:
    normalized = re.sub(r"[^a-z0-9 ]", " ", question.lower())
    words = set(normalized.split())
    generic = {
        "sound", "wave", "waves", "vibration", "vibrations", "produce", "produces",
        "air", "page", "diagram", "figure",
        "and", "the", "of", "in", "from", "to", "a", "an",
    }
    aliases = {"reflect": "reflection", "reflected": "reflection", "reverberation": "echo"}
    words.update(aliases[word] for word in tuple(words) if word in aliases)
    matches: list[int] = []
    for index, item in enumerate(items):
        terms = {term.lower() for term in item["keywords"]}
        terms.update(item["title"].lower().split())
        terms = {
            term for term in terms
            if len(term) > 2 and term not in generic
            and any(part not in generic for part in term.split())
        }
        if any(term in normalized for term in terms) or words.intersection(terms):
            matches.append(index)
    return matches
