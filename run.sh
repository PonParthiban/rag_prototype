#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="$ROOT_DIR/.run"
MODEL_PATH="${PINCHAIN_MODEL_PATH:-$ROOT_DIR/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf}"

RUST_PORT="${PINCHAIN_RUST_PORT:-8081}"
LLM_PORT="${PINCHAIN_LLM_PORT:-8082}"
GO_PORT="${PINCHAIN_GO_PORT:-8080}"
FE_PORT="${PINCHAIN_FE_PORT:-5173}"

port_in_use() {
  local port="$1"
  if command -v ss >/dev/null 2>&1; then
    ss -ltn | grep -qE "[:.]${port}[[:space:]]"
  else
    (echo >"/dev/tcp/127.0.0.1/${port}") >/dev/null 2>&1
  fi
}

require_port_free() {
  local name="$1"
  local port="$2"
  if port_in_use "$port"; then
    echo "Error: port $port is already in use (cannot start $name)." >&2
    exit 1
  fi
}

wait_for_port() {
  local name="$1"
  local port="$2"
  local log_file="$3"
  for _ in $(seq 1 30); do
    if port_in_use "$port"; then
      return 0
    fi
    sleep 0.5
  done
  echo "Error: $name failed to listen on port $port. Check $log_file" >&2
  exit 1
}

run_ingest() {
  local docs_dir="${1:-../docs}"
  echo "Ingesting documents from $docs_dir..."
  (cd "$ROOT_DIR/retrieval" && cargo run -- ingest "$docs_dir")
}

start_rust() {
  local background="${1:-false}"
  require_port_free "rust retrieval" "$RUST_PORT"
  local index_path="${PINCHAIN_INDEX_PATH:-$ROOT_DIR/retrieval/index.json}"
  if [[ ! -f "$index_path" ]]; then
    echo "Error: index not found at $index_path. Run './run.sh ingest' first." >&2
    exit 1
  fi

  if [[ "$background" == "true" ]]; then
    mkdir -p "$RUN_DIR"
    (
      cd "$ROOT_DIR/retrieval"
      PINCHAIN_INDEX_PATH="$index_path" PINCHAIN_RETRIEVAL_ADDR="127.0.0.1:$RUST_PORT" \
        cargo run -- serve >"$RUN_DIR/rust.log" 2>&1
    ) &
    echo $! >"$RUN_DIR/rust.pid"
    wait_for_port "rust retrieval" "$RUST_PORT" "$RUN_DIR/rust.log"
    echo "Rust retrieval started on :$RUST_PORT (pid $(cat "$RUN_DIR/rust.pid"))"
  else
    cd "$ROOT_DIR/retrieval"
    exec env PINCHAIN_INDEX_PATH="$index_path" PINCHAIN_RETRIEVAL_ADDR="127.0.0.1:$RUST_PORT" cargo run -- serve
  fi
}

start_llm() {
  local background="${1:-false}"
  require_port_free "llama-server" "$LLM_PORT"
  if ! command -v llama-server >/dev/null 2>&1; then
    echo "Error: 'llama-server' not found in PATH." >&2
    exit 1
  fi
  if [[ ! -f "$MODEL_PATH" ]]; then
    echo "Error: GGUF model not found at $MODEL_PATH" >&2
    exit 1
  fi

  local args=(
    -m "$MODEL_PATH"
    --host 127.0.0.1
    --port "$LLM_PORT"
    -c 4096
    -ngl 99
    -fa on
    --cache-type-k q8_0
    --cache-type-v q8_0
  )

  if [[ "$background" == "true" ]]; then
    mkdir -p "$RUN_DIR"
    llama-server "${args[@]}" >"$RUN_DIR/llm.log" 2>&1 &
    echo $! >"$RUN_DIR/llm.pid"
    wait_for_port "llama-server" "$LLM_PORT" "$RUN_DIR/llm.log"
    echo "llama-server started on :$LLM_PORT (pid $(cat "$RUN_DIR/llm.pid"))"
  else
    exec llama-server "${args[@]}"
  fi
}

start_go() {
  local background="${1:-false}"
  require_port_free "go backend" "$GO_PORT"
  if [[ "$background" == "true" ]]; then
    mkdir -p "$RUN_DIR"
    (
      cd "$ROOT_DIR/backend"
      PINCHAIN_ADDR="127.0.0.1:$GO_PORT" \
      PINCHAIN_RETRIEVAL_URL="http://127.0.0.1:$RUST_PORT" \
      PINCHAIN_LLM_URL="http://127.0.0.1:$LLM_PORT" \
        go run ./cmd/server >"$RUN_DIR/go.log" 2>&1
    ) &
    echo $! >"$RUN_DIR/go.pid"
    wait_for_port "go backend" "$GO_PORT" "$RUN_DIR/go.log"
    echo "Go backend started on :$GO_PORT (pid $(cat "$RUN_DIR/go.pid"))"
  else
    cd "$ROOT_DIR/backend"
    exec env \
      PINCHAIN_ADDR="127.0.0.1:$GO_PORT" \
      PINCHAIN_RETRIEVAL_URL="http://127.0.0.1:$RUST_PORT" \
      PINCHAIN_LLM_URL="http://127.0.0.1:$LLM_PORT" \
      go run ./cmd/server
  fi
}

start_frontend() {
  local background="${1:-false}"
  require_port_free "frontend" "$FE_PORT"
  if [[ ! -d "$ROOT_DIR/frontend/node_modules" ]]; then
    echo "Error: frontend/node_modules missing. Run 'cd frontend && npm install'." >&2
    exit 1
  fi

  if [[ "$background" == "true" ]]; then
    mkdir -p "$RUN_DIR"
    (
      cd "$ROOT_DIR/frontend"
      npm run dev -- --port "$FE_PORT" >"$RUN_DIR/frontend.log" 2>&1
    ) &
    echo $! >"$RUN_DIR/frontend.pid"
    wait_for_port "frontend" "$FE_PORT" "$RUN_DIR/frontend.log"
    echo "Frontend started on http://localhost:$FE_PORT (pid $(cat "$RUN_DIR/frontend.pid"))"
  else
    cd "$ROOT_DIR/frontend"
    exec npm run dev -- --port "$FE_PORT"
  fi
}

stop_all() {
  if [[ ! -d "$RUN_DIR" ]]; then
    echo "No running services tracked in $RUN_DIR."
    return 0
  fi

  for svc in frontend go llm rust; do
    local pid_file="$RUN_DIR/$svc.pid"
    if [[ -f "$pid_file" ]]; then
      local pid
      pid="$(cat "$pid_file")"
      if kill -0 "$pid" 2>/dev/null; then
        # Kill process group / children (cargo run / go run / vite spawn child binaries)
        pkill -P "$pid" 2>/dev/null || true
        kill "$pid" 2>/dev/null || true
        echo "Stopped $svc (pid $pid)"
      fi
      rm -f "$pid_file"
    fi
  done
}

show_status() {
  for entry in "rust:$RUST_PORT" "llm:$LLM_PORT" "go:$GO_PORT" "frontend:$FE_PORT"; do
    local name="${entry%%:*}"
    local port="${entry##*:}"
    if port_in_use "$port"; then
      echo "$name: listening on :$port"
    else
      echo "$name: stopped"
    fi
  done
}

cmd="${1:-}"
case "$cmd" in
  ingest)
    run_ingest "${2:-../docs}"
    ;;
  rust)
    start_rust false
    ;;
  llm)
    start_llm false
    ;;
  go)
    start_go false
    ;;
  frontend)
    start_frontend false
    ;;
  start)
    start_rust true
    start_llm true
    start_go true
    start_frontend true
    echo "Pinchain ready at http://localhost:$FE_PORT"
    ;;
  stop)
    stop_all
    ;;
  status)
    show_status
    ;;
  *)
    echo "Usage: $0 {ingest [docs_dir]|rust|llm|go|frontend|start|stop|status}" >&2
    exit 1
    ;;
esac
