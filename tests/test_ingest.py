import json

import ingest


def test_ingestion_skips_existing_and_indexes_new_text_files(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "already-indexed.txt").write_text("old content", encoding="utf-8")
    new_file = docs_dir / "new-notes.txt"
    new_file.write_text("new content", encoding="utf-8")
    index_file = tmp_path / "knowledge_index.json"
    index_file.write_text(
        json.dumps(
            [
                {
                    "source": "already-indexed.txt",
                    "page": None,
                    "text": "old content",
                    "embedding": [1.0, 0.0],
                }
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(ingest, "DOCS_DIR", docs_dir)
    monkeypatch.setattr(ingest, "INDEX_FILE", index_file)
    monkeypatch.setattr(
        ingest,
        "embed_texts",
        lambda texts, api_key, model: [[0.0, 1.0] for _ in texts],
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    result = ingest.ingest()

    output = capsys.readouterr().out
    records = json.loads(index_file.read_text(encoding="utf-8"))
    assert result == 0
    assert "Skipping already indexed: already-indexed.txt" in output
    assert "Indexed new-notes.txt" in output
    assert len(records) == 2
    assert records[1]["source"] == "new-notes.txt"
    assert records[1]["text"] == "new content"
    assert records[1]["embedding"] == [0.0, 1.0]
