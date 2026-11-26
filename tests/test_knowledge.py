import json

import knowledge


def test_retrieve_chunks_ranks_by_embedding_similarity(tmp_path, monkeypatch) -> None:
    index_file = tmp_path / "knowledge_index.json"
    index_file.write_text(
        json.dumps(
            [
                {"source": "other.txt", "text": "Other", "embedding": [1.0, 0.0]},
                {"source": "answer.txt", "text": "Answer", "embedding": [0.0, 1.0]},
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        knowledge,
        "embed_texts",
        lambda texts, api_key, model: [[0.0, 1.0]],
    )

    result = knowledge.retrieve_chunks(
        "question",
        "test-key",
        "test-model",
        index_file=index_file,
        limit=1,
    )

    assert result == [
        {"source": "answer.txt", "text": "Answer", "embedding": [0.0, 1.0]}
    ]


def test_embeddings_use_openrouter_model_and_preserve_input_order(monkeypatch) -> None:
    calls = []

    class FakeResponse:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, list[dict[str, object]]]:
            return {
                "data": [
                    {"index": 1, "embedding": [2, 0]},
                    {"index": 0, "embedding": [0, 2]},
                ]
            }

    class FakeClient:
        def __init__(self, timeout: int) -> None:
            assert timeout == 60

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback) -> None:
            pass

        def post(self, url: str, **kwargs: object) -> FakeResponse:
            calls.append({"url": url, **kwargs})
            return FakeResponse()

    monkeypatch.setattr(knowledge.httpx, "Client", FakeClient)

    result = knowledge.embed_texts(["first", "second"], "test-key", "test-model")

    assert result == [[0.0, 2.0], [2.0, 0.0]]
    assert calls[0]["url"] == knowledge.OPENROUTER_EMBEDDINGS_URL
    assert calls[0]["json"] == {"model": "test-model", "input": ["first", "second"]}
