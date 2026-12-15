# Pinchain

Local Retrieval-Augmented Generation (RAG) question-answering prototype built with **React**, **Go (`net/http`)**, **Rust (`axum`)** with a from-scratch **BM25** engine, and **llama.cpp** running **Qwen3-4B-Instruct-2507 (`Q4_K_M`)**.

## Architecture

```text
+-------------------+   HTTP/SSE    +----------------------+   HTTP+JSON    +-----------------------+
|  React Frontend   | <-----------> |      Go Backend      | -------------> | Rust Retrieval (axum) |
|  localhost:5173   |  /api/ask*    |   127.0.0.1:8080     |  /search       |   127.0.0.1:8081      |
+-------------------+  /api/docs    |                      |  /documents    |  BM25 index.json      |
                                    |  - intent router     |  /health       +-----------------------+
                                    |  - query rewrite     |
                                    |  - score threshold   |   HTTP/SSE     +-----------------------+
                                    |  - citation verify   | -------------> |     llama-server      |
                                    |  - rate/conc limits  |  /v1/chat/...  |   127.0.0.1:8082      |
                                    +----------------------+  /health       | Qwen3-4B Q4_K_M CUDA  |
                                                                            +-----------------------+
```

## Setup (CachyOS / Arch Linux with CUDA)

1. **System packages & CUDA `llama.cpp`:**
   ```bash
   sudo pacman -S cuda nvidia-utils go rust nodejs npm
   yay -S llama.cpp-cuda-git
   ```

2. **Download the model (single-line command):**
   ```bash
   mkdir -p models && curl -L -o models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
   ```

3. **Install frontend dependencies & build index:**
   ```bash
   cd frontend && npm install && cd ..
   chmod +x run.sh
   ./run.sh ingest
   ```

4. **Start all services:**
   ```bash
   ./run.sh start
   ```
   Open `http://localhost:5173`. Stop everything with `./run.sh stop` (or run `./run.sh rust`, `./run.sh llm`, `./run.sh go`, `./run.sh frontend` in separate terminals).

## Environment Variables

### Go Backend (`backend/cmd/server`)

| Variable | Default | Description |
|---|---|---|
| `PINCHAIN_ADDR` | `127.0.0.1:8080` | Go HTTP listen address |
| `PINCHAIN_RETRIEVAL_URL` | `http://127.0.0.1:8081` | Rust retrieval service URL |
| `PINCHAIN_LLM_URL` | `http://127.0.0.1:8082` | `llama-server` base URL |
| `PINCHAIN_LLM_MODEL` | `qwen3-4b` | Model name sent in chat requests |
| `PINCHAIN_MIN_SCORE` | `1.5` | Minimum BM25 score required to keep a chunk |
| `PINCHAIN_CORS_ORIGIN` | `http://localhost:5173` | Allowed CORS origin |
| `PINCHAIN_LOG_LEVEL` | `info` | Log level (`debug`, `info`, `warn`, `error`) |
| `PINCHAIN_RETRIEVAL_TIMEOUT` | `5s` | Timeout for calls to Rust |
| `PINCHAIN_LLM_TIMEOUT` | `90s` | Timeout for LLM generation |
| `PINCHAIN_MAX_QUESTION_CHARS` | `500` | Max question length in characters |
| `PINCHAIN_MAX_PROMPT_CHUNKS` | `3` | Max chunks included in prompt |
| `PINCHAIN_RATE_LIMIT_RPS` | `2` | Per-IP token refill rate on `/api/ask*` (`0` disables) |
| `PINCHAIN_RATE_LIMIT_BURST` | `5` | Per-IP burst capacity on `/api/ask*` |

### Rust Retrieval (`retrieval/src/main.rs`) & `run.sh`

| Variable | Default | Description |
|---|---|---|
| `PINCHAIN_INDEX_PATH` | `index.json` | Path to persisted BM25 index |
| `PINCHAIN_RETRIEVAL_ADDR` | `127.0.0.1:8081` | Rust HTTP listen address |
| `PINCHAIN_MODEL_PATH` | `models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf` | GGUF model path for `run.sh llm` |

## Adding Documents & Re-ingesting

1. Place `.txt`, `.md`/`.markdown`, or text-based `.pdf` files in `docs/`.
2. Rebuild the BM25 index from scratch:
   ```bash
   ./run.sh ingest
   ```
3. Restart the Rust retrieval service (`./run.sh stop && ./run.sh start`, or restart `./run.sh rust`) so it loads the new `index.json`.

## Running Tests

```bash
cd backend && go test ./...
cd ../retrieval && cargo test -- --nocapture
cd ../frontend && npm run build
```

## Known Limitations

- **Lexical search only:** Retrieval uses BM25 without vector embeddings; synonyms that do not share stems with the documents may miss unless rewritten or paraphrased.
- **No OCR for scanned PDFs:** Image-only/scanned PDFs yield no extractable text and are skipped with a warning during `ingest`.
- **Single concurrent generation:** Go rejects overlapping LLM generations with `429 busy, try again` to keep a 4 GB VRAM GPU stable.
- **Ephemeral state:** Rate-limiter buckets live in memory; chat history is stored per browser in `localStorage` (up to 50 messages).
