import argparse
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from knowledge import (
    DEFAULT_EMBEDDING_MODEL,
    KNOWLEDGE_INDEX_FILE,
    chunk_text,
    embed_texts,
    extract_document,
    load_index,
    save_index,
)

ROOT_DIR = Path(__file__).resolve().parent
DOCS_DIR = ROOT_DIR / "docs"
INDEX_FILE = KNOWLEDGE_INDEX_FILE
EMBEDDING_BATCH_SIZE = 32


def ingest(reset: bool = False) -> int:
    load_dotenv(ROOT_DIR / ".env")
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        print(
            "Error: OPENROUTER_API_KEY is missing. Add it to the local .env file.",
            file=sys.stderr,
        )
        return 1

    embedding_model = os.getenv("OPENROUTER_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    index: list[dict[str, Any]] = [] if reset else load_index(INDEX_FILE)
    existing_names = {str(item.get("source", "")) for item in index}
    files = sorted(
        path for path in DOCS_DIR.iterdir() if path.is_file() and not path.name.startswith(".")
    )
    if not files:
        print(f"No files found in {DOCS_DIR}. Add documents, then run ingest again.")
        if reset:
            save_index(index, INDEX_FILE)
        return 0

    failures = 0
    for path in files:
        if path.name in existing_names:
            print(f"Skipping already indexed: {path.name}")
            continue

        print(f"Indexing {path.name}...", flush=True)
        try:
            page_chunks = [
                (page_number, chunk)
                for page_number, text in extract_document(path)
                for chunk in chunk_text(text)
            ]
            if not page_chunks:
                raise ValueError("No readable text found.")

            file_records: list[dict[str, Any]] = []
            for offset in range(0, len(page_chunks), EMBEDDING_BATCH_SIZE):
                batch = page_chunks[offset : offset + EMBEDDING_BATCH_SIZE]
                embeddings = embed_texts(
                    [chunk for _, chunk in batch],
                    api_key,
                    embedding_model,
                )
                if len(embeddings) != len(batch):
                    raise RuntimeError("Embedding count did not match document chunk count.")
                file_records.extend(
                    {
                        "source": path.name,
                        "page": page_number,
                        "text": chunk,
                        "embedding": embedding,
                    }
                    for (page_number, chunk), embedding in zip(batch, embeddings)
                )
            index.extend(file_records)
            existing_names.add(path.name)
            print(f"Indexed {path.name} ({len(file_records)} chunk(s)).", flush=True)
        except Exception as exc:
            failures += 1
            print(f"Error indexing {path.name}: {exc}", file=sys.stderr, flush=True)

    save_index(index, INDEX_FILE)
    if failures:
        print(f"Finished with {failures} file error(s). Successful indexes are saved.")
        return 1
    print(f"Ingestion complete. Local index saved in {INDEX_FILE.name}.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a local document index using OpenRouter embeddings."
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Rebuild the local index from all files in docs/.",
    )
    args = parser.parse_args()
    return ingest(reset=args.reset)


if __name__ == "__main__":
    raise SystemExit(main())
