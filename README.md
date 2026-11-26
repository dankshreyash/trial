# digital-twin-RTMNU

## Document Chat

A small FastAPI chat app that answers questions from locally indexed documents using OpenRouter for chat, embeddings, and speech-to-text. The API key remains on the server. The document index is stored locally in an ignored JSON file.

## Requirements

- Python 3.10 or newer
- An OpenRouter API key from [OpenRouter](https://openrouter.ai/keys)
- The documents you want indexed

Keep the API key only in `.env` or your host's secret manager. Never commit it or paste it into chat.

## Run locally

1. Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   On macOS or Linux, use `python3 -m venv .venv` and `source .venv/bin/activate`.

2. Install the dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env`, then set `OPENROUTER_API_KEY`. The chat model, embedding model, and transcription model can be set with `OPENROUTER_MODEL`, `OPENROUTER_EMBEDDING_MODEL`, and `OPENROUTER_TRANSCRIPTION_MODEL`.

   ```powershell
   Copy-Item .env.example .env
   ```

4. Put PDF, DOCX, TXT, Markdown, CSV, or JSON documents in `docs/`. Local documents are ignored by Git by default.

5. Create or update the local document index:

   ```powershell
   python ingest.py
   ```

   Ingestion extracts text, creates chunks and OpenRouter embeddings, and skips filenames already indexed. To rebuild the index from all files:

   ```powershell
   python ingest.py --reset
   ```

6. Start the server:

   ```powershell
   uvicorn app:app --reload
   ```

7. Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The API is available at `POST /chat` and accepts `{"message":"...","history":[]}`. Its response is `{"answer":"...","sources":["filename.pdf"]}`. Run the local checks with `pytest -q`.

## Add documents later

Copy new files into `docs/` and run `python ingest.py` again. Existing filenames already in the local index are skipped. To replace a file under the same name, run `python ingest.py --reset` to rebuild the whole index.

Scanned/image-only PDFs need OCR before indexing because the local PDF text extractor cannot read text stored only in images.

## Embed the chat

Host this app at a stable HTTPS URL, then add this snippet to the page where the floating launcher should appear:

```html
<script
  src="https://YOUR_CHATBOT_DOMAIN/widget.js"
  data-chat-url="https://YOUR_CHATBOT_DOMAIN"
  defer
></script>
```

Replace `YOUR_CHATBOT_DOMAIN` with the deployed app's origin. The script opens the chat in a floating iframe; keep the chat app's domain available and set `ALLOWED_ORIGINS` to the permitted website origins if that website also calls the API directly.

## Deploy

Deploy to Render, Railway, or a VPS with Python installed. Use `pip install -r requirements.txt` as the build/install command and `uvicorn app:app --host 0.0.0.0 --port $PORT` as the start command (on a VPS, use a fixed port such as `8000`). Set `OPENROUTER_API_KEY`, the desired OpenRouter model names, and `ALLOWED_ORIGINS` in the host's secret/environment settings. Commit the generated `knowledge_index.json` so the deployed app can retrieve document context; regenerate it with `python ingest.py --reset` and commit the updated index whenever the source content changes. The index contains extracted document text, so only deploy it if that content is safe to publish. Source documents remain excluded from Git by default. Do not commit `.env` or API keys.

The built-in rate limiter is process-local. For multi-instance production deployments, use a shared rate-limit backend or an edge/API gateway limit.

## Troubleshooting

- **No answer from a scanned PDF:** run OCR, save a text-searchable PDF, and re-index it.
- **Confirm retrieval:** ask a question whose answer is explicit in one indexed file; a successful response should include that filename under the answer. When excerpts are present, the assistant is instructed to answer only from them.
- **401/403:** check that the OpenRouter API key is valid and set in the active environment.
- **No document context:** confirm ingestion completed and `knowledge_index.json` exists next to `app.py`. Run `python ingest.py` to add new files or `python ingest.py --reset` to rebuild.
- **429:** wait and retry. The app limits each client IP to 10 chat requests per minute, in addition to OpenRouter provider limits.
- **File processing errors:** check the printed filename/error, supported file type, and network. Successfully indexed files are retained and skipped.
- **No answer for a scanned page:** use OCR to make its text searchable, then rebuild the local index.

## API behavior

`POST /chat` accepts a message up to 2,000 characters and up to 12 short history entries. When a local document index is present, it embeds the question through OpenRouter, retrieves relevant chunks, and returns their filenames as sources. `POST /transcribe` uses OpenRouter's speech-to-text endpoint. Neither endpoint sends the API key to the browser. CORS allows `https://yourwebsite.com` by default; set `ALLOWED_ORIGINS` to a comma-separated list of exact origins for your deployment.
