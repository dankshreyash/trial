import json
import math
from pathlib import Path
from typing import Any

import httpx

ROOT_DIR = Path(__file__).resolve().parent
KNOWLEDGE_INDEX_FILE = ROOT_DIR / "knowledge_index.json"
OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"
DEFAULT_EMBEDDING_MODEL = "openai/text-embedding-3-small"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


def extract_document(path: Path) -> list[tuple[int | None, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        return [
            (page_number, page.extract_text() or "")
            for page_number, page in enumerate(PdfReader(path).pages, start=1)
        ]
    if suffix == ".docx":
        from docx import Document

        document = Document(path)
        text = "\n".join(paragraph.text for paragraph in document.paragraphs)
        return [(None, text)]
    if suffix in {".txt", ".md", ".csv", ".json"}:
        return [(None, path.read_text(encoding="utf-8"))]
    raise ValueError(f"Unsupported document format: {suffix or '(no extension)'}")


def chunk_text(text: str) -> list[str]:
    normalized = " ".join(text.split())
    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + CHUNK_SIZE, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start + CHUNK_SIZE // 2, end)
            if boundary > start:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(normalized):
            break
        start = max(start + 1, end - CHUNK_OVERLAP)
    return chunks


def embed_texts(texts: list[str], api_key: str, model: str) -> list[list[float]]:
    if not texts:
        return []
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=60) as client:
        response = client.post(
            OPENROUTER_EMBEDDINGS_URL,
            headers=headers,
            json={"model": model, "input": texts},
        )
        response.raise_for_status()
        payload = response.json()

    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list) or len(data) != len(texts):
        raise RuntimeError("OpenRouter returned an unexpected embeddings response.")

    embeddings: list[list[float] | None] = [None] * len(texts)
    for position, item in enumerate(data):
        if not isinstance(item, dict):
            raise RuntimeError("OpenRouter returned an invalid embedding.")
        index = item.get("index", position)
        vector = item.get("embedding")
        if (
            not isinstance(index, int)
            or index < 0
            or index >= len(texts)
            or not isinstance(vector, list)
            or not vector
        ):
            raise RuntimeError("OpenRouter returned an invalid embedding.")
        try:
            embeddings[index] = [float(value) for value in vector]
        except (TypeError, ValueError) as exc:
            raise RuntimeError("OpenRouter returned an invalid embedding.") from exc

    if any(embedding is None for embedding in embeddings):
        raise RuntimeError("OpenRouter returned incomplete embeddings.")
    return [embedding for embedding in embeddings if embedding is not None]


def load_index(index_file: Path = KNOWLEDGE_INDEX_FILE) -> list[dict[str, Any]]:
    if not index_file.exists():
        return []
    payload = json.loads(index_file.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or any(not isinstance(item, dict) for item in payload):
        raise ValueError(f"Invalid local knowledge index: {index_file}")
    return payload


def save_index(index: list[dict[str, Any]], index_file: Path = KNOWLEDGE_INDEX_FILE) -> None:
    temporary_file = index_file.with_suffix(index_file.suffix + ".tmp")
    temporary_file.write_text(
        json.dumps(index, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_file.replace(index_file)


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Stored and query embeddings have different dimensions.")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def retrieve_chunks(
    query: str,
    api_key: str,
    model: str,
    index_file: Path = KNOWLEDGE_INDEX_FILE,
    limit: int = 5,
) -> list[dict[str, Any]]:
    index = load_index(index_file)
    if not index:
        return []
    query_embedding = embed_texts([query], api_key, model)[0]
    ranked = [
        (
            _cosine_similarity(query_embedding, item["embedding"]),
            item,
        )
        for item in index
    ]
    ranked.sort(key=lambda result: result[0], reverse=True)
    return [item for _, item in ranked[:limit]]
