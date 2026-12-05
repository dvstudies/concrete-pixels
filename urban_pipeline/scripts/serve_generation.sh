#!/usr/bin/env bash
# Server profile for the question-CREATION phase (thinking on, long generations).
# Large context for thinking + 8-question outputs; moderate seq slots.
set -euo pipefail
cd "$(dirname "$0")"

docker rm -f "${VLLM_CONTAINER_NAME:-city-project-vllm-api}" >/dev/null 2>&1 || true

MODEL_NAME="${MODEL_NAME:-nvidia/Qwen3.5-122B-A10B-NVFP4}" \
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}" \
GPU_MEMORY_UTIL="${GPU_MEMORY_UTIL:-0.97}" \
MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}" \
ENFORCE_EAGER=0 \
EXTRA_ARGS="-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY" \
./start_vllm_api.sh

sleep 8
docker exec "${VLLM_CONTAINER_NAME:-city-project-vllm-api}" pip install -q pytest
echo "[profile] generation: ctx=${MAX_MODEL_LEN:-32768} util=${GPU_MEMORY_UTIL:-0.97} seqs=${MAX_NUM_SEQS:-128}"
