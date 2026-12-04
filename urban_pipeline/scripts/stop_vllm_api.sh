#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="${VLLM_CONTAINER_NAME:-city-project-vllm-api}"
docker rm -f "$CONTAINER_NAME"

