# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

pyrag is a local RAG (retrieval-augmented generation) CLI + web app. It watches a documents
directory, chunks and embeds text/image files, stores them in a swappable vector store
(Postgres+pgvector or Weaviate), and answers questions via an OpenAI-compatible chat API
(configured to point at a local model server such as Ollama — see `.env`).

## Setup & commands

Install (editable):
```
pip install -e .
```

Start Postgres (default vector store):
```
docker compose up -d
```

Start Weaviate instead (opt-in profile; also requires `VECTOR_STORE=weaviate` in `.env`):
```
docker compose --profile weaviate up -d
```

Run via the `pyrag` CLI (installed as a console script) or `python -m pyrag.cli`:
```
pyrag ingest <path>      # ingest a single file
pyrag scan                # ingest everything currently in DOCUMENTS_DIR
pyrag watch                # initial scan, then watch DOCUMENTS_DIR for changes (debounced)
pyrag ask "question"       # one-shot Q&A, prints streamed answer + sources
pyrag chat                 # interactive REPL chat with history and query rewriting
pyrag serve --reload        # FastAPI web UI + API (src/pyrag/web.py), default :8000
```

There is no test suite, linter, or type-check config in this repo currently — do not assume
`pytest`/`ruff`/`mypy` are wired up unless you add them yourself.

## Configuration

All runtime config comes from `.env` (loaded via `python-dotenv` in `src/pyrag/config.py`),
never from files committed to git. Key variables: `OPENAI_BASE_URL`/`OPENAI_API_KEY` (point at
any OpenAI-compatible endpoint), `CHATGPT_MODEL`, `EMBED_MODEL`/`EMBED_DIM`, `VISION_MODEL`,
`VECTOR_STORE` (`postgres` or `weaviate`), `DOCUMENTS_DIR`/`PROCESSED_DIR`, `CHUNK_SIZE`/
`CHUNK_OVERLAP`, `TOP_K`, `SYSTEM_PROMPT_FILE`, plus `POSTGRES_*` / `WEAVIATE_*` connection
settings. `load_config()` returns a frozen `Config` dataclass — there is no runtime mutation of
config, so a changed `.env` requires restarting the process.

If `EMBED_DIM` changes, the Postgres schema's `vector(768)` column in `db/init.sql` must be
updated to match, then the volume reset (`docker compose down -v && docker compose up -d`) since
`init.sql` only runs against an empty data volume.

## Architecture

**Ingestion pipeline** (`ingest.py`): `Ingestor.ingest_file` is the single entry point for both
the CLI and the web upload endpoints. It content-hashes the file, skips re-embedding unchanged
files (`store.has_document`), and dispatches on suffix:
- Text (`.txt`, `.md`, `.markdown`) → `chunking.chunk_text` (paragraph-aware splitter with
  size/overlap) → embedded per-chunk.
- Images (`png/jpg/jpeg/gif/webp/bmp`) → described by the vision model
  (`ChatClient.describe`, via `IMAGE_DESCRIBE_PROMPT`) unless an explicit description is passed
  in (used by the web upload form) → embedded as a single chunk whose text is
  `[Image: name]\n<description>`.

After ingesting, files are moved from `DOCUMENTS_DIR` into `PROCESSED_DIR` (renamed with a
timestamp suffix on collision). `PROCESSED_DIR` is also where `web.py`'s `/files/{filename}`
route serves images back for inline display, so processed images stay reachable at query time.

`watch()` does an initial synchronous scan of `DOCUMENTS_DIR`, then uses `watchdog` with a
debounced handler (per-path timers, 0.75s) to pick up created/moved/modified files, ignoring
anything already under `PROCESSED_DIR`.

**Vector store abstraction** (`stores/`): `VectorStore` (`base.py`) is an ABC with
`has_document`, `upsert_document`, `delete_document`, `search`, `close`. `factory.make_store`
picks `PostgresStore` or `WeaviateStore` based on `Config.vector_store`. Both stores are
document-scoped: `upsert_document` replaces *all* chunks for a `source_path` atomically.

`PostgresStore.search` does hybrid retrieval in one SQL query: HNSW cosine similarity
(`chunks_embedding_hnsw` index) plus full-text search (`content_tsv` generated column +
`websearch_to_tsquery`), fused via Reciprocal Rank Fusion (RRF). Final row order is by RRF
score; the `score` field attached to each `SearchHit` is a separately computed cosine
similarity, not the RRF score, so don't assume hits come back sorted by `score`. Candidate pool
per branch is `max(20, k*4)`. This dual-signal design is significant — don't replace it with
pure vector search without noting the tradeoff.

**Query/answer flow** (`query.py`): `retrieve()` embeds the question and calls
`store.search()`. `RetrievedContext.to_prompt_block()` formats hits into the prompt, tagging
image chunks with an `Image URL: /files/<name>` line. `build_user_message` appends an
image-specific reminder only when the retrieved context actually contains an image chunk. The
system prompt (`DEFAULT_SYSTEM_PROMPT`, overridable via `SYSTEM_PROMPT_FILE`) plus
`IMAGE_INSTRUCTIONS` together enforce: never cite filenames in prose, but *do* emit markdown
`![alt](url)` image syntax when (and only when) a context chunk provides an explicit `Image
URL:` line — never invent or guess a URL. Keep this constraint intact if you touch prompting;
it's the guardrail against hallucinated image links.

`rewrite_query()` uses the chat model to turn a follow-up question into a standalone search
query using prior turns (`raw_turns`/`history`), so pronouns and implicit references resolve
before retrieval. Both `chat_cmd` (CLI) and `/api/chat` (web) keep a separate "raw" turn history
(plain Q/A) distinct from the "messages" list (which embeds retrieved context per turn) — the
rewrite step only ever sees the raw history, not context-laden messages.

**Two front ends, same abstractions**: the Typer CLI (`cli.py`) and the FastAPI app (`web.py`,
served via `pyrag serve`) both build their `Ingestor`/`ChatClient`/`VectorStore` through the same
`config.py`/`embeddings.py`/`llm.py`/`stores` code — they're separate processes, not shared
instances. Within a single `pyrag serve` process, `create_app()` builds one store/embedder/chat/
ingestor set at startup and reuses it across all requests, guarded by a `threading.Lock` around
store access and ingestion (concurrent upload/query safety). Uploads via
`/api/upload` and `/api/upload-image` delete any prior document at the same target path before
writing+ingesting, so re-uploading a same-named file replaces rather than duplicates it.
`/api/chat` streams answers back as Server-Sent Events (`rewrite` → `token`* → `sources` →
`done`, or `error`).

## Repurposing for a new instance

Per `craig.md`, this repo is written to be cloned/repurposed for a different document set or
persona: empty the Postgres data (`docker compose down -v && docker compose up -d`), replace the
contents of `documents/`, and change the system prompt (`prompts/system-prompt.txt` /
`SYSTEM_PROMPT_FILE`) — the current default prompt and documents are tuned for a mythological
creatures / folklore Q&A use case (see `DEFAULT_SYSTEM_PROMPT` in `query.py`), not a generic one.

## Working in this repo

- `documents/` is the live ingestion inbox; `documents/processed/` is where ingested files land.
  Files under `documents/` (uncommitted, working data) are expected to move/change — don't treat
  their presence/absence as a code change.
- `.env` and anything under `documents/` local state are gitignored; never commit secrets from
  `.env` or embed API keys directly in code.
- When adding a new file type to ingestion, extend `TEXT_SUFFIXES`/`IMAGE_SUFFIXES` in
  `ingest.py` and confirm both the CLI (`ingest_cmd`/`scan_cmd`) and web upload handlers
  (`_handle_upload`'s `allowed` sets) stay in sync — the web endpoint checks are separate from
  `SUPPORTED_SUFFIXES`.
- If you add a new `VectorStore` implementation, it must be registered in `stores/factory.py`
  and implement the full `VectorStore` ABC, including document-replace semantics for
  `upsert_document`.
