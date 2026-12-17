# Grounded

Upload your own documents and ask questions about them. Every answer cites the passage it came from.

**Live demo:** https://grounded-d7yu.onrender.com

**First load:** free hosting sleeps after a quiet spell, so the first visit can take up to a minute. After that it is quick.

![Asking a question about an uploaded handbook](docs/images/chat.png)

## What it does

1. The page opens a session (an id in `localStorage`, no sign-up).
2. You upload PDF, text or markdown files, up to five per session.
3. Each file is extracted, split into overlapping chunks and indexed with BM25.
4. A question is scored against the chunks; the top few become sources.
5. The answer is composed from the best sentences of those sources, and each sentence carries the number of the source it came from. The sources panel shows the document name and the passage.

The important part is the last one: the answer is grounded. It cannot claim something the documents do not say, because in the default engine every sentence is taken from a retrieved chunk, and the citation is right next to it.

## Two engines, one contract

- **Extractive (default, no key, no network).** BM25 retrieval plus sentence selection. Deterministic, free, and honest.
- **LLM (when `OPENAI_API_KEY` is set).** The same retrieved sources are put in the prompt, numbered, and the model is told to answer only from them and cite `[1]` style. Any failure (timeout, 500, empty answer) falls back to the extractive answer and says so in the reply's badge.

That is what lets the live demo run on a free instance with no key and no spend.

## How retrieval works

- **Chunking.** About 120 words per chunk with 30 words of overlap. The overlap exists because answers straddle boundaries.
- **Ranking.** BM25 (k1 1.5, b 0.75): term frequency saturates, long chunks are normalised, and rare query words count for more through IDF. It is the ranking function behind most search engines, and every score can be explained.
- **Answering.** For each of the top three sources, the sentences that share the most query terms are kept, then each is tagged with its source number.

The code is deliberately split: `retrieval.py` knows nothing about HTTP, `answering.py` knows nothing about storage, `store.py` knows nothing about ranking. That is the seam where a vector store and an embedding model would go.

## API

| Method | Path | What it does |
| --- | --- | --- |
| `POST` | `/api/sessions` | Start a session |
| `POST` | `/api/sessions/{id}/documents` | Upload a file (multipart) |
| `GET` | `/api/sessions/{id}/documents` | List uploaded files |
| `DELETE` | `/api/sessions/{id}/documents/{docId}` | Remove a file |
| `POST` | `/api/sessions/{id}/chat` | `{"question": "..."}` → answer plus sources |
| `GET` | `/api/health` | Status and which engine is active |

## Design decisions worth knowing

**In memory, per session, thrown away.** No database and no bucket: documents live in a dict in the process and disappear on restart. It keeps the demo free and means nothing anyone uploads is kept. The cost is that a restart loses the session, which the UI handles by opening a new one.

**Rebuild the index per question.** With five small documents that is milliseconds, and it removes a whole class of stale-index bugs. A real deployment would update incrementally and store the index outside the process.

**No embeddings in the default path.** A hashing or embedding model would need a download or a key, and a free instance has neither. BM25 gets most of the retrieval quality for text documents, and the README says plainly what it does not do (synonyms, paraphrase).

**The model is optional, and its failure is visible.** The reply badge says whether the answer came from the model, from the documents, or from the documents after the model failed. Nothing silently degrades.

## Running it

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8080    # http://localhost:8080
pytest -q                                     # 14 tests
```

Environment: `OPENAI_API_KEY` (optional), `LLM_MODEL`, `LLM_BASE_URL`, `LLM_TIMEOUT_SECONDS`, `PORT`.

## Tests

14 tests, no network and no key:

- chunking, including that the overlap is real and short text stays whole;
- tokenising, and BM25 ranking the relevant chunk first;
- the full flow: create a session, upload a handbook, ask about leave, get an answer that contains the right fact and a `[1]` citation;
- a question the documents cannot answer returns no sources and says so;
- unsupported file types are refused with 415, unknown sessions with 404;
- a failing model falls back to the extractive answer.

## Deployment

`Dockerfile` runs uvicorn on `$PORT`. The live demo is a free container instance, which sleeps when idle: the first request can take up to a minute to wake, then it is quick.

## What I would add next

- Real embeddings and a vector store (pgvector) behind the same `search` contract, with BM25 kept as a hybrid first stage.
- Streaming answers, so a long model reply appears as it is written.
- Page-level citations ("page 4") rather than document-level ones.
- A per-IP rate limit before this is exposed to real traffic.
