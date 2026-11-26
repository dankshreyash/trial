import base64
from typing import Any

import pytest
from fastapi.testclient import TestClient

import app as chat_app


@pytest.fixture(autouse=True)
def isolate_local_knowledge_index(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(chat_app, "KNOWLEDGE_INDEX_FILE", tmp_path / "knowledge_index.json")


def install_fake_openrouter(
    monkeypatch,
    answer: str,
    reasoning_details: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    message: dict[str, Any] = {"role": "assistant", "content": answer}
    if reasoning_details is not None:
        message["reasoning_details"] = reasoning_details

    def fake_chat(messages: list[dict[str, Any]], model: str) -> dict[str, Any]:
        calls.append({"messages": messages, "model": model})
        return {"choices": [{"message": message}]}

    monkeypatch.setattr(chat_app, "_openrouter_chat", fake_chat)
    return calls


def install_fake_transcription(monkeypatch, text: str) -> list[dict[str, str]]:
    calls: list[dict[str, str]] = []

    def fake_transcribe(audio_base64: str, audio_format: str) -> dict[str, str]:
        calls.append({"audio": audio_base64, "format": audio_format})
        return {"text": text}

    monkeypatch.setattr(chat_app, "_openrouter_transcribe", fake_transcribe)
    return calls


def test_chat_sends_history_and_returns_answer(monkeypatch) -> None:
    calls = install_fake_openrouter(monkeypatch, "The exam schedule is on the portal.")
    response = TestClient(chat_app.app).post(
        "/chat",
        json={
            "message": "Where is the exam schedule?",
            "history": [
                {"role": "user", "content": "I am a new student."},
                {
                    "role": "assistant",
                    "content": "Welcome!",
                    "reasoning_details": [{"type": "reasoning.text", "text": "greet"}],
                },
            ],
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "The exam schedule is on the portal.",
        "sources": [],
        "reasoning_details": None,
    }
    assert len(calls) == 1
    assert calls[0]["model"] == chat_app.MODEL_NAME
    sent = calls[0]["messages"]
    assert sent[0] == {"role": "system", "content": chat_app.SYSTEM_INSTRUCTION}
    assert "normally under 100 words" in sent[0]["content"]
    assert sent[1] == {"role": "user", "content": "I am a new student."}
    assert sent[2]["reasoning_details"] == [{"type": "reasoning.text", "text": "greet"}]
    assert sent[-1] == {"role": "user", "content": "Where is the exam schedule?"}


def test_chat_returns_reasoning_details_for_continuation(monkeypatch) -> None:
    details = [{"type": "reasoning.text", "text": "step one"}]
    install_fake_openrouter(monkeypatch, "Yes, I am sure.", details)
    response = TestClient(chat_app.app).post(
        "/chat", json={"message": "Are you sure? Think carefully."}
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Yes, I am sure.",
        "sources": [],
        "reasoning_details": details,
    }


def test_chat_uses_local_document_context_and_returns_source(monkeypatch, tmp_path) -> None:
    index_file = tmp_path / "knowledge_index.json"
    index_file.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(chat_app, "KNOWLEDGE_INDEX_FILE", index_file)
    monkeypatch.setattr(
        chat_app,
        "retrieve_chunks",
        lambda query, api_key, model, path: [
            {"source": "guide.pdf", "page": 4, "text": "The office opens at 9."}
        ],
    )
    calls = install_fake_openrouter(monkeypatch, "It opens at 9.")
    monkeypatch.setenv("OPENROUTER_API_KEY", "configured-for-test")

    response = TestClient(chat_app.app).post("/chat", json={"message": "When does it open?"})

    assert response.status_code == 200
    assert response.json()["sources"] == ["guide.pdf"]
    assert "The office opens at 9." in calls[0]["messages"][0]["content"]


def test_empty_answer_returns_exact_fallback(monkeypatch) -> None:
    install_fake_openrouter(monkeypatch, "   ")
    response = TestClient(chat_app.app).post("/chat", json={"message": "Unrelated question"})

    assert response.status_code == 200
    assert response.json()["answer"] == "I don't have that information."
    assert response.json()["sources"] == []


def test_rejects_overlong_message() -> None:
    response = TestClient(chat_app.app).post("/chat", json={"message": "x" * 2001})

    assert response.status_code == 422


def test_chat_without_key_returns_setup_message(monkeypatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    response = TestClient(chat_app.app).post("/chat", json={"message": "Question"})

    assert response.status_code == 503
    assert "missing OPENROUTER_API_KEY" in response.json()["detail"]


def test_health_endpoint_reports_unconfigured(monkeypatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    response = TestClient(chat_app.app).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "configured": False}


def test_health_endpoint_reports_configured(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "configured-for-test")
    response = TestClient(chat_app.app).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "configured": True}


def test_widget_script_is_served() -> None:
    response = TestClient(chat_app.app).get("/widget.js")

    assert response.status_code == 200
    assert "document-chat-widget-button" in response.text
    assert 'frame.allow = "microphone"' in response.text


def test_index_serves_mic_button() -> None:
    response = TestClient(chat_app.app).get("/")

    assert response.status_code == 200
    assert 'id="mic-button"' in response.text
    assert 'aria-label="Start voice input"' in response.text


def test_transcribe_returns_text(monkeypatch) -> None:
    calls = install_fake_transcription(monkeypatch, "  What is the TLR score of 2025?  ")
    audio_b64 = base64.b64encode(b"fake-audio-bytes").decode("ascii")
    monkeypatch.setenv("OPENROUTER_API_KEY", "configured-for-test")
    response = TestClient(chat_app.app).post(
        "/transcribe",
        json={"audio": audio_b64, "mime_type": "audio/webm;codecs=opus"},
    )

    assert response.status_code == 200
    assert response.json() == {"text": "What is the TLR score of 2025?"}
    assert calls == [{"audio": audio_b64, "format": "webm"}]


def test_openrouter_transcription_request(monkeypatch) -> None:
    calls: list[dict[str, Any]] = []

    class FakeResponse:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, str]:
            return {"text": "transcribed"}

    class FakeClient:
        def __init__(self, timeout: int) -> None:
            assert timeout == chat_app.REQUEST_TIMEOUT_SECONDS

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback) -> None:
            pass

        def post(self, url: str, **kwargs: Any) -> FakeResponse:
            calls.append({"url": url, **kwargs})
            return FakeResponse()

    monkeypatch.setattr(chat_app.httpx, "Client", FakeClient)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    result = chat_app._openrouter_transcribe("audio-data", "webm")

    assert result == {"text": "transcribed"}
    assert calls[0]["url"] == chat_app.OPENROUTER_TRANSCRIPTION_API_URL
    assert calls[0]["json"] == {
        "model": chat_app.TRANSCRIPTION_MODEL_NAME,
        "input_audio": {"data": "audio-data", "format": "webm"},
    }


def test_transcribe_rejects_invalid_payload() -> None:
    response = TestClient(chat_app.app).post(
        "/transcribe",
        json={"audio": "not-valid-base64!!!", "mime_type": "audio/webm"},
    )

    assert response.status_code == 422


def test_transcribe_rejects_unsupported_mime_type() -> None:
    audio_b64 = base64.b64encode(b"fake-audio-bytes").decode("ascii")
    response = TestClient(chat_app.app).post(
        "/transcribe",
        json={"audio": audio_b64, "mime_type": "application/pdf"},
    )

    assert response.status_code == 422


def test_transcribe_without_key_returns_setup_message(monkeypatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    audio_b64 = base64.b64encode(b"fake-audio-bytes").decode("ascii")
    response = TestClient(chat_app.app).post(
        "/transcribe",
        json={"audio": audio_b64, "mime_type": "audio/webm"},
    )

    assert response.status_code == 503
    assert "missing OPENROUTER_API_KEY" in response.json()["detail"]
