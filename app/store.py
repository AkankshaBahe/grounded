"""In-memory sessions and documents.

One process, one dictionary. That is on purpose: the demo has no database to
provision, no files to leak between users, and restarting it clears everything.
A real deployment would put documents in object storage and the index in a
vector store; `DocumentStore` is the seam where that swap happens.
"""

from __future__ import annotations

import io
import uuid
from dataclasses import dataclass

from pypdf import PdfReader

from .retrieval import Bm25Index, Chunk, split_into_chunks

MAX_DOCUMENTS_PER_SESSION = 5
MAX_CHARACTERS_PER_DOCUMENT = 200_000
TEXT_TYPES = {"text/plain", "text/markdown", "application/octet-stream"}


class UnsupportedFile(Exception):
    pass


class StoreFull(Exception):
    pass


@dataclass
class Document:
    id: str
    name: str
    text: str


class DocumentStore:
    def __init__(self) -> None:
        self._sessions: dict[str, dict[str, Document]] = {}

    def create_session(self) -> str:
        session_id = uuid.uuid4().hex
        self._sessions[session_id] = {}
        return session_id

    def require_session(self, session_id: str) -> dict[str, Document]:
        if session_id not in self._sessions:
            raise KeyError(session_id)
        return self._sessions[session_id]

    def add_document(self, session_id: str, name: str, content: bytes, content_type: str) -> Document:
        documents = self.require_session(session_id)
        if len(documents) >= MAX_DOCUMENTS_PER_SESSION:
            raise StoreFull(f"this session already holds {MAX_DOCUMENTS_PER_SESSION} documents")
        text = extract_text(name, content, content_type)
        if len(text) > MAX_CHARACTERS_PER_DOCUMENT:
            text = text[:MAX_CHARACTERS_PER_DOCUMENT]
        document = Document(id=uuid.uuid4().hex[:8], name=name, text=text)
        documents[document.id] = document
        return document

    def list_documents(self, session_id: str) -> list[Document]:
        return list(self.require_session(session_id).values())

    def remove_document(self, session_id: str, document_id: str) -> None:
        self.require_session(session_id).pop(document_id, None)

    def index(self, session_id: str) -> Bm25Index:
        """Rebuild the index for a session.

        Rebuilding on every question keeps the code honest and simple; with five
        small documents it costs milliseconds. A real index would be updated
        incrementally and stored outside the process.
        """
        chunks: list[Chunk] = []
        next_id = 0
        for document in self.require_session(session_id).values():
            for piece in split_into_chunks(document.text):
                chunks.append(Chunk(id=next_id, document=document.name, text=piece))
                next_id += 1
        return Bm25Index(chunks)


def extract_text(name: str, content: bytes, content_type: str) -> str:
    lowered = name.lower()
    if lowered.endswith(".pdf") or content_type == "application/pdf":
        reader = PdfReader(io.BytesIO(content))
        return "\n".join((page.extract_text() or "") for page in reader.pages).strip()
    if lowered.endswith((".txt", ".md", ".markdown", ".csv")) or content_type in TEXT_TYPES:
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
            return content.decode("latin-1")
    raise UnsupportedFile(f"{name}: only PDF, text and markdown files are supported")
