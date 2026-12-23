"""FastAPI endpoints for chapter upload, grounded chat, and diagram metadata."""
import os
import tempfile
import uuid

import numpy as np
import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import chunker, config as C, extract, images, llm, rag, store

app = FastAPI(title="Sound Chapter AI Tutor")
app.mount("/static", StaticFiles(directory="static"), name="static")
IMAGE_ITEMS = images.load_images()
IMAGE_VECTORS: np.ndarray | None = None


@app.get("/")
def home() -> FileResponse:
    return FileResponse("static/index.html")


@app.post("/upload")
async def upload(file: UploadFile = File(...)) -> dict:
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are accepted")
    data = await file.read()
    if len(data) > C.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(413, f"PDF larger than {C.MAX_PDF_MB} MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a real PDF")

    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp:
            temp.write(data)
            temp_path = temp.name
        pages = extract.extract_pages(temp_path)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)

    chunks = chunker.chunk_pages(pages)
    if not chunks:
        raise HTTPException(422, "No usable text found")
    try:
        vectors = np.vstack([
            llm.embed(["search_document: " + chunk["text"] for chunk in chunks[start : start + 16]])
            for start in range(0, len(chunks), 16)
        ])
    except httpx.HTTPError as exc:
        raise HTTPException(503, f"Local embedding model unavailable or timed out: {exc}") from exc
    topic_id = uuid.uuid4().hex[:12]
    store.save(topic_id, chunks, vectors)
    return {"topicId": topic_id, "pages": len(pages), "chunks": len(chunks)}


class ChatIn(BaseModel):
    topicId: str
    question: str = Field(min_length=2, max_length=500)


@app.post("/chat")
def chat(body: ChatIn) -> dict:
    global IMAGE_VECTORS
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "Question cannot be blank")
    try:
        topic = store.load(body.topicId)
    except ValueError as exc:
        raise HTTPException(400, "Invalid topicId") from exc
    if topic is None:
        raise HTTPException(404, "Unknown topicId - upload a PDF first")

    chunks, vectors = topic
    try:
        result = rag.answer(question, chunks, vectors, images.relevant_descriptions(question, IMAGE_ITEMS))
        if IMAGE_VECTORS is None:
            IMAGE_VECTORS = images.build_image_index(IMAGE_ITEMS)
        image = images.pick_image(question, result["answer"], IMAGE_ITEMS, IMAGE_VECTORS, result["grounded"])
    except Exception as exc:
        raise HTTPException(503, f"Local model unavailable or timed out: {exc}") from exc
    return {
        "answer": result["answer"],
        "grounded": result["grounded"],
        "image": image,
        "sources": result["sources"],
        "debug": {"top_score": round(result["top_score"], 3)},
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str) -> list[dict]:
    try:
        topic = store.load(topic_id)
    except ValueError as exc:
        raise HTTPException(400, "Invalid topicId") from exc
    if topic is None:
        raise HTTPException(404, "Unknown topicId")
    return [{**item, "url": f"/static/images/{item['filename']}"} for item in IMAGE_ITEMS]
