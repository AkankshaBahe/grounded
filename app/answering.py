"""Answer composition: turn ranked chunks into an answer with citations.

Two engines again, same pattern as the summariser: an extractive answer that
quotes the best sentences from the retrieved chunks and always cites where each
one came from, and an optional LLM that is given the same chunks and told to
answer only from them. If the model fails, the extractive answer is what the
user gets, so the chat never dead-ends.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field

import httpx

from .retrieval import Chunk, tokenize

logger = logging.getLogger(__name__)

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

SYSTEM_PROMPT = (
    "You answer questions using only the numbered sources given to you. "
    "If the sources do not contain the answer, say so plainly. "
    "Cite the sources you used with their number in square brackets, like [1]. "
    "Keep the answer to a few sentences."
)


@dataclass
class Source:
    number: int
    document: str
    snippet: str
    score: float


@dataclass
class Answer:
    text: str
    sources: list[Source]
    method: str  # "extractive" | "llm" | "extractive-fallback"
    notes: list[str] = field(default_factory=list)


def best_sentences(chunk_text: str, question_terms: set[str], limit: int = 2) -> list[str]:
    """Pick the sentences of a chunk that mention the most question terms."""
    sentences = [s.strip() for s in SENTENCE_SPLIT.split(chunk_text) if s.strip()]
    ranked = sorted(
        sentences,
        key=lambda sentence: len(question_terms & set(tokenize(sentence))),
        reverse=True,
    )
    chosen = [sentence for sentence in ranked[:limit] if question_terms & set(tokenize(sentence))]
    return chosen or sentences[:1]


class AnswerComposer:
    def __init__(self, llm: "LlmChat | None" = None) -> None:
        self.llm = llm

    @classmethod
    def from_environment(cls) -> "AnswerComposer":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            return cls(None)
        return cls(
            LlmChat(
                api_key=api_key,
                model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
                base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
                timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "20")),
            )
        )

    @property
    def engine(self) -> str:
        return f"llm ({self.llm.model}) with extractive fallback" if self.llm else "extractive"

    def answer(self, question: str, hits: list[tuple[Chunk, float]]) -> Answer:
        if not hits:
            return Answer(
                text="I could not find anything about that in the documents you uploaded.",
                sources=[],
                method="extractive",
                notes=["no chunk scored above the relevance floor"],
            )

        sources = [
            Source(number=index + 1, document=chunk.document, snippet=chunk.text, score=round(score, 3))
            for index, (chunk, score) in enumerate(hits)
        ]

        if self.llm is not None:
            try:
                text = self.llm.answer(question, sources)
                return Answer(text=text, sources=sources, method="llm")
            except Exception as error:  # noqa: BLE001 - any LLM failure means fall back
                logger.warning("LLM answer failed, using extractive answer: %s", error)
                answer = self._extractive(question, sources)
                answer.method = "extractive-fallback"
                return answer

        return self._extractive(question, sources)

    def _extractive(self, question: str, sources: list[Source]) -> Answer:
        terms = set(tokenize(question))
        parts: list[str] = []
        used: list[Source] = []
        for source in sources[:3]:
            sentences = best_sentences(source.snippet, terms)
            if not sentences:
                continue
            parts.append(f"{' '.join(sentences)} [{source.number}]")
            used.append(source)
        if not parts:
            return Answer(
                text="I could not find anything about that in the documents you uploaded.",
                sources=[],
                method="extractive",
            )
        return Answer(text=" ".join(parts), sources=used, method="extractive")


class LlmChat:
    """OpenAI-compatible chat call, grounded on the retrieved sources."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 20.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def answer(self, question: str, sources: list[Source]) -> str:
        numbered = "\n\n".join(
            f"[{source.number}] ({source.document})\n{source.snippet}" for source in sources
        )
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Sources:\n{numbered}\n\nQuestion: {question}"},
            ],
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
            response.raise_for_status()
            body = response.json()
        content = body["choices"][0]["message"]["content"].strip()
        if not content:
            raise ValueError("empty answer from the model")
        return content
