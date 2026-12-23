"""Small shared wrappers for local Ollama chat and text embeddings."""
import hashlib
import re

import httpx
import numpy as np

from . import config as C

FAKE_DIM = 256


def _fake_embed(text: str) -> np.ndarray:
    """Deterministic keyword-hash vector for plumbing when Ollama is unavailable."""
    vector = np.zeros(FAKE_DIM, dtype="float32")
    for word in re.findall(r"[a-z]+", text.lower()):
        if len(word) >= 3:
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % FAKE_DIM] += 1.0
    return vector


def embed(texts: list[str]) -> np.ndarray:
    """Return an L2-normalized matrix; normalized dot products are cosine scores."""
    if not texts:
        return np.empty((0, FAKE_DIM if C.FAKE_MODELS else 0), dtype="float32")
    if C.FAKE_MODELS:
        matrix = np.stack([_fake_embed(text) for text in texts])
    else:
        response = httpx.post(
            f"{C.OLLAMA_URL}/api/embed",
            json={"model": C.EMBED_MODEL, "input": texts},
            timeout=120,
        )
        response.raise_for_status()
        matrix = np.asarray(response.json()["embeddings"], dtype="float32")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return matrix / norms


def chat(system: str, user: str) -> str:
    """Generate one non-streaming answer using the configured chat model."""
    if C.FAKE_MODELS:
        return "[fake-llm] " + user[-200:]
    response = httpx.post(
        f"{C.OLLAMA_URL}/api/chat",
        timeout=180,
        json={
            "model": C.CHAT_MODEL,
            "stream": False,
            "options": {"temperature": 0.2, "num_ctx": 4096},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
    )
    response.raise_for_status()
    return response.json()["message"]["content"].strip()
