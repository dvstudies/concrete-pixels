#!/usr/bin/env bash
set -euo pipefail

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-VL-7B-Instruct}"
SERVED_MODEL_NAME="${VLLM_SERVED_MODEL_NAME:-$MODEL_NAME}"
CONTAINER_NAME="${VLLM_CONTAINER_NAME:-city-project-vllm-api}"
IMAGE="${VLLM_DOCKER_IMAGE:-vllm/vllm-openai:cu129-nightly}"
HOST="${VLLM_HOST:-0.0.0.0}"
PORT="${VLLM_PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
GPU_MEMORY_UTIL="${GPU_MEMORY_UTIL:-0.85}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
SEED="${SEED:-42}"
ENFORCE_EAGER="${ENFORCE_EAGER:-1}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

EAGER_FLAG=""
if [ "$ENFORCE_EAGER" = "1" ]; then
  EAGER_FLAG="--enforce-eager"
fi

if docker ps -a --format '{{.Names}}' | grep -Fxq "$CONTAINER_NAME"; then
  echo "[vLLM] Container already exists: $CONTAINER_NAME"
  echo "[vLLM] Remove it with: docker rm -f $CONTAINER_NAME"
  exit 1
fi

mkdir -p \
  "$HOME/.cache/huggingface" \
  "$HOME/.cache/vllm" \
  "$HOME/.cache/flashinfer" \
  "$HOME/.cache/torch" \
  "$HOME/.triton"

docker run -d \
  --name "$CONTAINER_NAME" \
  --gpus all \
  --ipc=host \
  --network host \
  -e HF_HOME=/root/.cache/huggingface \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  -e HUGGING_FACE_HUB_TOKEN="${HUGGING_FACE_HUB_TOKEN:-}" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v "$HOME/.cache/vllm:/root/.cache/vllm" \
  -v "$HOME/.cache/flashinfer:/root/.cache/flashinfer" \
  -v "$HOME/.cache/torch:/root/.cache/torch" \
  -v "$HOME/.triton:/root/.triton" \
  "$IMAGE" \
  "$MODEL_NAME" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host "$HOST" \
  --port "$PORT" \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEMORY_UTIL" \
  --kv-cache-dtype "$KV_CACHE_DTYPE" \
  $EAGER_FLAG \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --seed "$SEED" \
  --async-scheduling \
  $EXTRA_ARGS

echo "[vLLM] Started $CONTAINER_NAME"
echo "[vLLM] API: http://127.0.0.1:$PORT/v1"
echo "[vLLM] Model: $SERVED_MODEL_NAME"
echo "[vLLM] Logs: docker logs -f $CONTAINER_NAME"

