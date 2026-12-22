# GROK.md

Coding standards and scalability rules for My AI. The app today is a local, single-user RAG workspace. These rules keep that code coherent and define what must change before it can serve about 100,000 users.

## Current stack

| Layer | What runs today |
| --- | --- |
| Language | Python `>=3.15`, dependencies in `pyproject.toml`, lockfile `uv.lock` |
| UI | Streamlit (`app.py`) — chat, uploads, index rebuild, MCP toggle |
| CLI | `main.py` (chat only, `llama3.2`); `rag.py` (index + Q&A, `llama3.2`) |
| Tools | MCP stdio server (`mcp_server.py`): search, list files, read a local text file |
| Models | Ollama. Embeddings: `nomic-embed-text`. UI default: `hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF` |
| Retrieval | Sentence chunks (~800 chars, 150 overlap) embedded into `knowledge_base.npz`; cosine similarity in NumPy |
| Documents | `pypdf` for PDFs; UTF-8 `.txt` and `.md`. Uploads land in the project directory |

There is no database, auth, queue, object storage, or test suite. `smart_chunk` and the cosine search are copied between `app.py`, `rag.py`, and `mcp_server.py`. Each MCP call starts a new Python process.

That design is correct for one person on one machine. It is not a 100,000-user service. Do not scale it by running more Streamlit processes against one `.npz` file.

## Target shape at 100,000 users

Assume ~100,000 registered users, a few thousand concurrent, and bursts of chat plus document ingest.

- **Stateless API** in front of workers. Streamlit stays a local or admin client. User traffic hits an HTTP API that holds no index in process memory.
- **Per-user isolation.** Documents, chunks, embeddings, and chat history are keyed by user (and workspace). One user’s upload never appears in another user’s retrieval.
- **Object storage** for original files. The database stores metadata and chunk text. Do not write uploads into the application directory.
- **A vector index** (managed vector database or a partitioned index) replaces brute-force NumPy search. Brute force over a shared `.npz` does not survive multi-user corpora.
- **Background ingest.** Parsing, chunking, and embedding run on a queue with retries, idempotency keys, and progress the API can read. The request that accepts an upload returns immediately.
- **Model gateway.** Chat and embeddings go through one client with timeouts, concurrency limits, and a fallback model. Ollama on a laptop is a dev backend, not the production capacity plan.
- **Horizontal workers.** API replicas share nothing but the database, object storage, cache, and queue. MCP tools are networked services with auth, not a stdio child per question.

Capacity planning starts from measured tokens, embed latency, and index size. Do not guess GPU count from the user count alone.

## Coding standards

### Layout

- Keep entry points thin: `app.py`, `main.py`, and `mcp_server.py` parse input and call shared functions.
- Put chunking, embedding, retrieval, and prompt assembly in one module. Delete the second copy when you move a function.
- Configuration (model names, `top_k` defaults, chunk size, index path) lives in one place and can be overridden by environment variables. No new hardcoded model strings in call sites.
- Dependencies change only through `pyproject.toml` and `uv lock`. Do not vendor packages or edit `.venv`.

### Python style

- Type public functions. `search_knowledge_base(query: str, top_k: int = 5) -> str` is the bar.
- Prefer the standard library and the existing stack (NumPy, pypdf, Ollama, MCP, Streamlit). Add a library only when it removes real code.
- Small functions with one job. Chunking does not embed. Embedding does not talk to the UI.
- Raise or return a structured error the caller can show. Do not `exit()` from library code. `rag.py` may exit only from its `__main__` path.
- Close files with `with`. Open text as UTF-8. Keep `errors="ignore"` only at the document-ingest boundary, and record that the file was lossy.
- No bare `except`. Catch the exception you can handle.

### Data and prompts

- Every chunk keeps a stable source tag: file id, filename, and page when the source is a PDF.
- Prompts are constants or templates in the shared module. The system prompt states: answer from the retrieved context, cite `[Source: ...]` tags, and say you do not know when the context is unrelated.
- Cap retrieved context by token budget, not only by `top_k`. A larger `top_k` must not be able to blow the model window.
- Chat history sent to the model is a bounded window (the UI already sends a short tail). Persist the full transcript separately from the prompt.

### Files and MCP tools

- Accept only basenames. Reject paths that escape the user’s storage prefix. `os.path.basename` is necessary and not sufficient once files live in per-user prefixes: resolve the path and check it stays under that prefix.
- Allow-list extensions per tool. `read_local_file` stays on `.txt`, `.md`, and `.py` until a caller has a reason and a size cap.
- Cap read size (today 6,000 characters) and upload size. Reject empty files before embedding.
- MCP tools validate arguments and return short, plain-text errors. They do not print, read global cwd listings of other users, or shell out.

### UI

- Streamlit session state holds view state for one browser session. It is not the system of record for messages or the index.
- Long work (rebuild, embed) shows progress and can fail without freezing the rest of the page. Blocking `asyncio.run` around a new MCP process is acceptable locally and forbidden on a shared server.
- Do not inject unsanitized document text into HTML. Streamlit markdown is fine; `unsafe_allow_html` stays limited to static CSS.

### Tests and changes

- New retrieval or chunking behavior gets a unit test with a fixed embedding or a fake embedder. Do not require a live Ollama daemon for unit tests.
- A change to scoring, chunk bounds, or the `.npz` schema includes a one-line migration note in the PR. Old index files must load or rebuild cleanly.
- Do not commit `knowledge_base.npz`, uploaded documents, `.venv`, or secrets.

## Scalability rules

### Tenancy and privacy

- Scope every query by `user_id` (and `workspace_id` when workspaces exist). Retrieval filters before similarity, not after.
- Delete is complete: object, chunk rows, vectors, and queued jobs for that document.
- Logs may contain user id, document id, latency, and token counts. They do not contain raw documents, prompts, or model outputs by default.

### Ingest

- Upload API: authenticate, check quota, store the blob, enqueue ingest, return a job id.
- Ingest jobs are idempotent on `(user_id, document_id, content_hash)`. Re-uploading the same bytes does not duplicate vectors.
- Parse PDFs and text off the request path. Fail a single bad page without failing the whole user account; mark the document `failed` with a reason.
- Batch embedding calls. One HTTP request per chunk will not hold a queue of concurrent uploads.
- Bound chunk count per document and total bytes per user. Return a clear quota error instead of indexing without limit.

### Retrieval and chat

- Search is approximate nearest neighbor over that user’s vectors, with a metadata filter. Do not load another user’s embeddings into the process.
- Cache embeddings for repeated identical queries only within one user and a short TTL.
- Stream tokens to the client. Set a hard timeout on the model call and a max output length.
- Limit concurrency per user and per model backend. A retry uses exponential backoff and does not stampede a cold start.
- Conversation reads and writes are transactional per message. A crashed stream still stores the user message and a partial or failed assistant message.

### API and workers

- Replicas are stateless. No in-memory global index, no local upload directory, no “spawn `mcp_server.py` per request” on the hot path.
- Put rate limits on chat, upload, and search. 100,000 users with unlimited embeds will exhaust the model tier first.
- Health checks do not call the LLM. Readiness checks that the database, queue, and object storage are reachable.
- Timeouts, pool sizes, and worker counts come from configuration. Document the default and the saturation signal (queue age, p95 embed latency, model 429s).

### Data stores

- Relational metadata (users, documents, chunks, messages) and the vector index can be different systems. Chunk text needed for the prompt must be fetchable by id without scanning the vector store.
- Index rebuilds are online: build a new generation, then switch the user’s read alias. Do not block chat on a full rewrite of one file.
- Backups cover metadata, blobs, and vectors. Restoring one without the others is a failed restore.

### What not to do

- Do not put `knowledge_base.npz` on a shared disk and call it multi-user.
- Do not hold the full embedding matrix in a Streamlit session for a shared deployment.
- Do not run untrusted document text through `eval`, a shell, or a tool that writes outside the user’s prefix.
- Do not add a second model client beside the gateway once the gateway exists.
- Do not “scale” MCP by starting a stdio server inside each web worker.

## Local development

From the repo root, with [Ollama](https://ollama.com) running and `nomic-embed-text` pulled:

```bash
uv sync
uv run streamlit run app.py
```

Terminal chat (no documents): `uv run python main.py`.

Terminal RAG over `*.pdf`, `*.txt`, and `*.md` in this directory: `uv run python rag.py`.

MCP server, for a client that speaks stdio: `uv run python mcp_server.py`.

The UI can also spawn that server itself when “Enable MCP File & Search Bridge” is on. Build the index in the UI or via `rag.py` before calling `search_knowledge_base`; the tool only reads `knowledge_base.npz`.
