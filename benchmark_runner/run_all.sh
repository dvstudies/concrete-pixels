#!/usr/bin/env bash
# Unattended pedestrian benchmark: 4 Qwen3.5 candidate models (local vLLM),
# then 4 GPT-5.6 Sol (High) judge passes (via Codex CLI subscription or OpenAI API).
#
# Designed to survive SSH disconnect: launched with setsid+nohup, touches nothing
# outside its own directory, and every stage is resumable. If this script is
# killed and re-run, completed ranks are skipped and it picks up where it stopped.
#
# Configuration via environment variables (all optional):
#   VLLM_BIN                  Path to `vllm` executable (default: vllm on PATH)
#   PYTHON_BIN                Path to Python interpreter (default: python3 on PATH)
#   VLLM_PORT                 Local port for vLLM candidate server (default: 8000)
#   CONCRETEPIXELS_IMAGES_DIR Directory containing Zurich street images
#   QWEN_122B_MODEL           Model ID or local snapshot path for 122B
#   QWEN_35B_MODEL            Model ID or local snapshot path for 35B
#   QWEN_9B_MODEL             Model ID or local snapshot path for 9B
#   QWEN_08B_MODEL            Model ID or local snapshot path for 0.8B
#   JUDGE_BACKEND             Judge backend: `codex` (default) or `api`
#   JUDGE_MODEL               Judge model ID (default: gpt-5.6-sol)
#   JUDGE_REASONING_EFFORT    Judge reasoning effort (default: high)
#   JUDGE_ENDPOINT            OpenAI-compatible API base URL (default: https://api.openai.com/v1)
#   CODEX_BIN                 Path to `codex` CLI binary (default: codex on PATH)
#   OPENAI_API_KEY            Required when JUDGE_BACKEND=api targeting api.openai.com

set -uo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VLLM="${VLLM_BIN:-$(command -v vllm || true)}"
PY="${PYTHON_BIN:-$(command -v python3 || command -v python || true)}"
STATUS="$DIR/STATUS.txt"
PORT="${VLLM_PORT:-8000}"
API="http://127.0.0.1:$PORT/v1"
IMAGES_DIR="${CONCRETEPIXELS_IMAGES_DIR:-}"

JUDGE_BACKEND="${JUDGE_BACKEND:-codex}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-5.6-sol}"
JUDGE_REASONING_EFFORT="${JUDGE_REASONING_EFFORT:-high}"
JUDGE_ENDPOINT="${JUDGE_ENDPOINT:-${OPENAI_BASE_URL:-https://api.openai.com/v1}}"
CODEX_BIN="${CODEX_BIN:-codex}"

SERVER_PID=""
FAILED=0
FAILED_STAGES=()

say() { echo "[$(date '+%F %T')] $*" | tee -a "$STATUS"; }

if [ -z "$VLLM" ] || [ ! -x "$VLLM" ]; then
  say "ERROR: vllm executable not found. Activate your venv or set VLLM_BIN."
  exit 1
fi
if [ -z "$PY" ] || [ ! -x "$PY" ]; then
  say "ERROR: python executable not found. Activate your venv or set PYTHON_BIN."
  exit 1
fi

# --- server lifecycle (candidates only) ------------------------------------

serving_model() {
  curl -s -m 5 "$API/models" 2>/dev/null | grep -o '"id":"[^"]*"' | head -1 | cut -d'"' -f4
}

port_in_use() {
  if command -v ss >/dev/null 2>&1; then
    ss -ltnH "sport = :$PORT" 2>/dev/null | grep -q . && return 0
  fi
  curl -sf -m 2 "$API/models" >/dev/null 2>&1
}

stop_server() {
  # Only ever stops the vLLM server launched by THIS script (SERVER_PID).
  # Never scans or kills foreign processes listening on PORT (shared-machine safety).
  if [ -n "${SERVER_PID:-}" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    say "stopping owned server pid $SERVER_PID on port $PORT"
    kill "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 120); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 2
    done
    if kill -0 "$SERVER_PID" 2>/dev/null; then
      say "force-killing owned server pid $SERVER_PID"
      kill -9 "$SERVER_PID" 2>/dev/null || true
    fi
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
    sleep 5
  else
    SERVER_PID=""
  fi
}

trap stop_server EXIT INT TERM

wait_ready() {
  local want="$1" budget="${2:-2400}" waited=0
  while [ "$waited" -lt "$budget" ]; do
    if [ -n "${SERVER_PID:-}" ] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
      say "ERROR: server process $SERVER_PID exited before becoming ready for $want"
      SERVER_PID=""
      return 1
    fi
    if [ "$(serving_model)" = "$want" ]; then
      say "server ready: $want (${waited}s)"
      return 0
    fi
    sleep 10
    waited=$((waited + 10))
  done
  say "TIMEOUT waiting for $want after ${budget}s"
  stop_server
  return 1
}

start_server() {
  local name="$1" path="$2" util="$3" maxlen="$4" extra="${5:-}" log="$6"
  stop_server
  if port_in_use; then
    say "ERROR: port $PORT is already in use by another process; refusing to kill it. Set VLLM_PORT to a free port."
    return 1
  fi
  say "launching $name ($path) on port $PORT"
  # shellcheck disable=SC2086
  VLLM_USE_FLASHINFER_MOE_FP4=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  nohup "$VLLM" serve "$path" \
    --host 127.0.0.1 --port "$PORT" --served-model-name "$name" \
    --trust-remote-code --dtype auto --max-model-len "$maxlen" \
    --gpu-memory-utilization "$util" \
    --limit-mm-per-prompt '{"image":1}' --reasoning-parser qwen3 \
    $extra > "$log" 2>&1 &
  SERVER_PID=$!
  wait_ready "$name" 2400
}

# --- model table -----------------------------------------------------------

N122="nvidia/Qwen3.5-122B-A10B-NVFP4"
N35="Qwen/Qwen3.5-35B-A3B-FP8"
N9="Qwen/Qwen3.5-9B"
N08="Qwen/Qwen3.5-0.8B"

P122="${QWEN_122B_MODEL:-$N122}"
P35="${QWEN_35B_MODEL:-$N35}"
P9="${QWEN_9B_MODEL:-$N9}"
P08="${QWEN_08B_MODEL:-$N08}"

record_failure() {
  FAILED=$((FAILED + 1))
  FAILED_STAGES+=("$1")
  say "STAGE FAILED: $1"
}

answers() {  # slug, model-name
  say "ANSWERS START $2"
  local extra_args=()
  if [ -n "$IMAGES_DIR" ]; then
    extra_args+=(--images-dir "$IMAGES_DIR")
  fi
  "$PY" "$DIR/pedestrian_answers.py" \
    --endpoint "$API" \
    --model "$2" \
    --output "$DIR/${1}_answers.jsonl" \
    --manifest "$DIR/${1}_answers_manifest.json" \
    "${extra_args[@]}" \
    >> "$DIR/${1}_answers.log" 2>&1
  local rc=$?
  say "ANSWERS DONE $2 rc=$rc lines=$(wc -l < "$DIR/${1}_answers.jsonl" 2>/dev/null || echo 0)/77"
  if [ "$rc" -ne 0 ]; then
    record_failure "answers:$1"
  fi
  return "$rc"
}

judge() {  # slug, candidate-model-name
  say "EVAL START $2 (judge=$JUDGE_MODEL effort=$JUDGE_REASONING_EFFORT backend=$JUDGE_BACKEND)"
  "$PY" "$DIR/pedestrian_evaluate.py" \
    --judge-backend "$JUDGE_BACKEND" \
    --judge-model "$JUDGE_MODEL" \
    --reasoning-effort "$JUDGE_REASONING_EFFORT" \
    --endpoint "$JUDGE_ENDPOINT" \
    --codex-bin "$CODEX_BIN" \
    --candidate "$DIR/${1}_answers.jsonl" --candidate-model "$2" \
    --output "$DIR/${1}_evaluations.jsonl" \
    --manifest "$DIR/${1}_evaluations_manifest.json" \
    >> "$DIR/${1}_evals.log" 2>&1
  local rc=$?
  say "EVAL DONE $2 rc=$rc lines=$(wc -l < "$DIR/${1}_evaluations.jsonl" 2>/dev/null || echo 0)/77"
  if [ "$rc" -ne 0 ]; then
    record_failure "judge:$1"
  fi
  return "$rc"
}

# --- run -------------------------------------------------------------------

say "=== pedestrian benchmark run starting (pid $$) on port $PORT (judge=$JUDGE_MODEL/$JUDGE_BACKEND) ==="

# Stage 1: 122B candidate
if [ "$(serving_model)" = "$N122" ]; then
  say "122B already serving on port $PORT; reusing without taking ownership"
  answers qwen122b "$N122"
elif start_server "$N122" "$P122" 0.88 8192 \
  "--kv-cache-dtype bfloat16 --max-num-seqs 4 --max-num-batched-tokens 4096 --attention-backend FLASH_ATTN" \
  "$DIR/vllm_122b.log"; then
  answers qwen122b "$N122"
else
  record_failure "server:qwen122b"
fi

# Stage 2: 0.8B candidate
if start_server "$N08" "$P08" 0.80 16384 "" "$DIR/vllm_08b.log"; then
  answers qwen08b "$N08"
else
  record_failure "server:qwen08b"
fi

# Stage 3: 9B candidate
if start_server "$N9" "$P9" 0.85 16384 "" "$DIR/vllm_9b.log"; then
  answers qwen9b "$N9"
else
  record_failure "server:qwen9b"
fi

# Stage 4: 35B candidate
if start_server "$N35" "$P35" 0.90 16384 "" "$DIR/vllm_35b.log"; then
  answers qwen35b "$N35"
else
  record_failure "server:qwen35b"
fi

# Release GPU before cross-family judging with GPT-5.6 Sol (High)
stop_server

# Stage 5: Cross-family judging (GPT-5.6 Sol High via Codex CLI or OpenAI API)
for entry in "qwen122b:$N122" "qwen35b:$N35" "qwen9b:$N9" "qwen08b:$N08"; do
  slug="${entry%%:*}"
  model_name="${entry#*:}"
  if [ -s "$DIR/${slug}_answers.jsonl" ]; then
    judge "$slug" "$model_name"
  else
    record_failure "judge:$slug(missing_answers)"
  fi
done

for slug in qwen08b qwen9b qwen35b qwen122b; do
  say "$slug: answers=$(wc -l < "$DIR/${slug}_answers.jsonl" 2>/dev/null || echo 0)/77 evaluations=$(wc -l < "$DIR/${slug}_evaluations.jsonl" 2>/dev/null || echo 0)/77"
done

if [ "$FAILED" -eq 0 ]; then
  say "=== ALL STAGES COMPLETE ==="
  exit 0
else
  say "=== RUN FINISHED WITH $FAILED FAILURE(S): ${FAILED_STAGES[*]} ==="
  exit 1
fi
