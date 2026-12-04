#!/usr/bin/env bash
# Unattended pedestrian benchmark: 4 candidate models, then 4 judge passes.
#
# Designed to survive SSH disconnect: launched with setsid+nohup, touches nothing
# outside its own directory, and every stage is resumable. If this script is
# killed and re-run, completed ranks are skipped and it picks up where it stopped.
#
# Stage order is chosen to minimise model loads: 122B runs first because it is
# already resident, then the small models, then 35B last - 35B serves both as the
# final candidate AND as the judge for all four, so it is loaded exactly once.

set -uo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VLLM="/home/rtx6000/andrea_alf/EpistemicGraph/.venv/bin/vllm"
PY="/home/rtx6000/andrea_alf/EpistemicGraph/.venv/bin/python"
STATUS="$DIR/STATUS.txt"
PORT=8000
API="http://127.0.0.1:$PORT/v1"

say() { echo "[$(date '+%F %T')] $*" | tee -a "$STATUS"; }

# --- server lifecycle ------------------------------------------------------

serving_model() {
  curl -s -m 5 "$API/models" 2>/dev/null | grep -o '"id":"[^"]*"' | head -1 | cut -d'"' -f4
}

stop_server() {
  # Only ever targets the process holding our port. Never a blanket pkill:
  # this is a shared machine and other people's jobs must not be touched.
  local pid
  pid="$(ss -lptnH "sport = :$PORT" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)"
  if [ -n "${pid:-}" ]; then
    say "stopping server pid $pid on port $PORT"
    kill "$pid" 2>/dev/null
    for _ in $(seq 1 120); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 2
    done
    kill -9 "$pid" 2>/dev/null
  fi
  sleep 10
}

wait_ready() {
  local want="$1" budget="${2:-2400}" waited=0
  while [ "$waited" -lt "$budget" ]; do
    if [ "$(serving_model)" = "$want" ]; then
      say "server ready: $want (${waited}s)"
      return 0
    fi
    sleep 10
    waited=$((waited + 10))
  done
  say "TIMEOUT waiting for $want after ${budget}s"
  return 1
}

start_server() {
  local name="$1" path="$2" util="$3" maxlen="$4" extra="${5:-}" log="$6"
  stop_server
  say "launching $name"
  # shellcheck disable=SC2086
  VLLM_USE_FLASHINFER_MOE_FP4=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  nohup "$VLLM" serve "$path" \
    --host 127.0.0.1 --port "$PORT" --served-model-name "$name" \
    --trust-remote-code --dtype auto --max-model-len "$maxlen" \
    --gpu-memory-utilization "$util" \
    --limit-mm-per-prompt '{"image":1}' --reasoning-parser qwen3 \
    $extra > "$log" 2>&1 &
  wait_ready "$name" 2400
}

# --- model table -----------------------------------------------------------

P122="/home/rtx6000/.cache/huggingface/hub/models--nvidia--Qwen3.5-122B-A10B-NVFP4/snapshots/98915d837c4e7c87ac8296d02e89de19b3207e6d"
P35="/home/rtx6000/.cache/huggingface/hub/models--Qwen--Qwen3.5-35B-A3B-FP8/snapshots/9d1823d2dee688a6b25e77009dc727688c44936e"
P9="/home/rtx6000/qwen_benchmark_hf/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
P08="/home/rtx6000/qwen_benchmark_hf/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"

N122="nvidia/Qwen3.5-122B-A10B-NVFP4"
N35="Qwen/Qwen3.5-35B-A3B-FP8"
N9="Qwen/Qwen3.5-9B"
N08="Qwen/Qwen3.5-0.8B"

answers() {  # slug, model-name
  say "ANSWERS START $2"
  "$PY" "$DIR/pedestrian_answers.py" --model "$2" \
    --output "$DIR/${1}_answers.jsonl" \
    --manifest "$DIR/${1}_answers_manifest.json" \
    >> "$DIR/${1}_answers.log" 2>&1
  local rc=$?
  say "ANSWERS DONE $2 rc=$rc lines=$(wc -l < "$DIR/${1}_answers.jsonl" 2>/dev/null || echo 0)/77"
}

judge() {  # slug, candidate-model-name
  say "EVAL START $2"
  "$PY" "$DIR/pedestrian_evaluate.py" \
    --candidate "$DIR/${1}_answers.jsonl" --candidate-model "$2" \
    --output "$DIR/${1}_evaluations.jsonl" \
    --manifest "$DIR/${1}_evaluations_manifest.json" \
    >> "$DIR/${1}_evals.log" 2>&1
  local rc=$?
  say "EVAL DONE $2 rc=$rc lines=$(wc -l < "$DIR/${1}_evaluations.jsonl" 2>/dev/null || echo 0)/77"
}

# --- run -------------------------------------------------------------------

say "=== pedestrian benchmark run starting (pid $$) ==="

# Stage 1: 122B. Reuse it if it is already resident rather than paying the load twice.
if [ "$(serving_model)" = "$N122" ]; then
  say "122B already serving; reusing"
else
  start_server "$N122" "$P122" 0.88 8192 \
    "--kv-cache-dtype bfloat16 --max-num-seqs 4 --max-num-batched-tokens 4096 --attention-backend FLASH_ATTN" \
    "$DIR/vllm_122b.log"
fi
answers qwen122b "$N122"

# Stage 2: 0.8B
start_server "$N08" "$P08" 0.80 16384 "" "$DIR/vllm_08b.log" && answers qwen08b "$N08"

# Stage 3: 9B
start_server "$N9" "$P9" 0.85 16384 "" "$DIR/vllm_9b.log" && answers qwen9b "$N9"

# Stage 4: 35B answers, then all four judge passes on the same resident server.
if start_server "$N35" "$P35" 0.90 16384 "" "$DIR/vllm_35b.log"; then
  answers qwen35b "$N35"
  judge qwen122b "$N122"
  judge qwen35b  "$N35"
  judge qwen9b   "$N9"
  judge qwen08b  "$N08"
fi

say "=== ALL STAGES COMPLETE ==="
for slug in qwen08b qwen9b qwen35b qwen122b; do
  say "$slug: answers=$(wc -l < "$DIR/${slug}_answers.jsonl" 2>/dev/null || echo 0)/77 evaluations=$(wc -l < "$DIR/${slug}_evaluations.jsonl" 2>/dev/null || echo 0)/77"
done

stop_server
say "=== GPU RELEASED, RUN FINISHED ==="
