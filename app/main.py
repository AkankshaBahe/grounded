"""HTTP layer for Grounded: sessions, uploads, and questions with citations."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .answering import AnswerComposer
from .store import DocumentStore, StoreFull, UnsupportedFile

logging.basicConfig(level=logging.INFO)

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="Grounded",
    description="Ask questions about documents you upload. Answers cite the passage they came from.",
    version="1.0.0",
)

store = DocumentStore()
composer = AnswerComposer.from_environment()


class NewSession(BaseModel):
    session_id: str


class DocumentOut(BaseModel):
    id: str
    name: str
    characters: int


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=500)


class SourceOut(BaseModel):
    number: int
    document: str
    snippet: str
    score: float


class AnswerOut(BaseModel):
    answer: str
    method: str
    sources: list[SourceOut]


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "engine": composer.engine}


@app.post("/api/sessions", response_model=NewSession)
def new_session() -> NewSession:
    return NewSession(session_id=store.create_session())


def _documents(session_id: str):
    try:
        return store.list_documents(session_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown session. Reload the page to start a new one.")


@app.get("/api/sessions/{session_id}/documents", response_model=list[DocumentOut])
def list_documents(session_id: str) -> list[DocumentOut]:
    return [
        DocumentOut(id=document.id, name=document.name, characters=len(document.text))
        for document in _documents(session_id)
    ]


@app.post("/api/sessions/{session_id}/documents", response_model=DocumentOut, status_code=201)
async def upload_document(session_id: str, file: UploadFile = File(...)) -> DocumentOut:
    _documents(session_id)
    content = await file.read()
    try:
        document = store.add_document(session_id, file.filename or "upload", content, file.content_type or "")
    except UnsupportedFile as error:
        raise HTTPException(status_code=415, detail=str(error))
    except StoreFull as error:
        raise HTTPException(status_code=409, detail=str(error))
    return DocumentOut(id=document.id, name=document.name, characters=len(document.text))


@app.delete("/api/sessions/{session_id}/documents/{document_id}", status_code=204, response_class=Response)
def delete_document(session_id: str, document_id: str) -> Response:
    _documents(session_id)
    store.remove_document(session_id, document_id)
    return Response(status_code=204)


@app.post("/api/sessions/{session_id}/chat", response_model=AnswerOut)
def chat(session_id: str, question: Question) -> AnswerOut:
    _documents(session_id)
    hits = store.index(session_id).search(question.question)
    answer = composer.answer(question.question, hits)
    return AnswerOut(
        answer=answer.text,
        method=answer.method,
        sources=[
            SourceOut(
                number=source.number,
                document=source.document,
                snippet=source.snippet[:600],
                score=source.score,
            )
            for source in answer.sources
        ],
    )


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
