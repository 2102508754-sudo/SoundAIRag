"""Small per-topic JSON and NumPy persistence for uploaded chapter data."""
import json
import os

import numpy as np

from . import config as C

_cache: dict[str, tuple[list[dict], np.ndarray]] = {}


def tdir(topic_id: str) -> str:
    """Resolve an opaque alphanumeric topic ID safely under DATA_DIR."""
    if not topic_id.isalnum():
        raise ValueError("Invalid topicId")
    return os.path.join(C.DATA_DIR, topic_id)


def save(topic_id: str, chunks: list[dict], vectors: np.ndarray) -> None:
    directory = tdir(topic_id)
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "chunks.json"), "w", encoding="utf-8") as stream:
        json.dump(chunks, stream, ensure_ascii=False, indent=2)
    np.save(os.path.join(directory, "vectors.npy"), vectors)
    _cache[topic_id] = (chunks, vectors)


def load(topic_id: str) -> tuple[list[dict], np.ndarray] | None:
    if topic_id in _cache:
        return _cache[topic_id]
    directory = tdir(topic_id)
    chunks_path = os.path.join(directory, "chunks.json")
    vectors_path = os.path.join(directory, "vectors.npy")
    if not os.path.exists(chunks_path) or not os.path.exists(vectors_path):
        return None
    with open(chunks_path, encoding="utf-8") as stream:
        chunks = json.load(stream)
    vectors = np.load(vectors_path, allow_pickle=False)
    _cache[topic_id] = (chunks, vectors)
    return _cache[topic_id]
