from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

HANDBOOK = (
    "Leave policy. Every employee gets twenty days of paid leave each year, plus public holidays. "
    "Leave must be requested at least five working days in advance through the portal. "
    "Unused leave can be carried over up to five days into the next year. "
    "Sick leave is separate and does not need advance notice. "
    "Remote work. Employees may work remotely two days a week with manager approval. "
    "Expenses. Travel expenses are reimbursed within thirty days of submission with receipts."
)


def make_session() -> str:
    response = client.post("/api/sessions")
    assert response.status_code == 200
    return response.json()["session_id"]


def upload(session_id: str, name: str, content: bytes, content_type: str = "text/plain"):
    return client.post(
        f"/api/sessions/{session_id}/documents",
        files={"file": (name, content, content_type)},
    )


def test_health_reports_the_engine():
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert "extractive" in body["engine"]


def test_upload_then_list_documents():
    session_id = make_session()
    created = upload(session_id, "handbook.txt", HANDBOOK.encode())
    assert created.status_code == 201
    assert created.json()["characters"] == len(HANDBOOK)

    listed = client.get(f"/api/sessions/{session_id}/documents").json()
    assert [document["name"] for document in listed] == ["handbook.txt"]


def test_question_is_answered_with_a_citation():
    session_id = make_session()
    upload(session_id, "handbook.txt", HANDBOOK.encode())

    response = client.post(
        f"/api/sessions/{session_id}/chat",
        json={"question": "how many days of paid leave do I get"},
    )
    assert response.status_code == 200
    body = response.json()
    assert "twenty days" in body["answer"]
    assert "[1]" in body["answer"]
    assert body["sources"][0]["document"] == "handbook.txt"
    assert body["method"] == "extractive"


def test_question_outside_the_documents_is_refused():
    session_id = make_session()
    upload(session_id, "handbook.txt", HANDBOOK.encode())

    response = client.post(
        f"/api/sessions/{session_id}/chat",
        json={"question": "what is the capital of Peru"},
    )
    body = response.json()
    assert body["sources"] == []
    assert "could not find" in body["answer"].lower()


def test_empty_session_says_so():
    session_id = make_session()
    response = client.post(f"/api/sessions/{session_id}/chat", json={"question": "anything?"})
    assert response.status_code == 200
    assert response.json()["sources"] == []


def test_unsupported_file_type_is_rejected():
    session_id = make_session()
    response = upload(session_id, "photo.png", b"\x89PNG\r\n", "image/png")
    assert response.status_code == 415


def test_unknown_session_is_404():
    response = client.post("/api/sessions/nope/chat", json={"question": "hello there"})
    assert response.status_code == 404


def test_document_can_be_removed():
    session_id = make_session()
    document = upload(session_id, "handbook.txt", HANDBOOK.encode()).json()
    removed = client.delete(f"/api/sessions/{session_id}/documents/{document['id']}")
    assert removed.status_code == 204
    assert client.get(f"/api/sessions/{session_id}/documents").json() == []


def test_llm_failure_falls_back(monkeypatch):
    from app.answering import AnswerComposer
    from app.main import composer

    class Exploding:
        model = "stub"

        def answer(self, question, sources):
            raise TimeoutError("upstream timed out")

    monkeypatch.setattr(composer, "llm", Exploding())
    session_id = make_session()
    upload(session_id, "handbook.txt", HANDBOOK.encode())
    body = client.post(
        f"/api/sessions/{session_id}/chat",
        json={"question": "how many days of paid leave do I get"},
    ).json()
    assert body["method"] == "extractive-fallback"
    assert "twenty days" in body["answer"]
    assert isinstance(composer, AnswerComposer)
