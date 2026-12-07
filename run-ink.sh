#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Full 128K agent/coding server (oh-my-pi / Anthropic & OpenAI API)
# Official Inkling-2-Mini defaults: temp=1.0, top_p=1.0, min_p=0.0, presence_penalty=0.0
# Override defaults via env vars, e.g.: GPU=1 PORT=8080 CONTEXT=65536 TEMP=1.0 ./run-ink.sh
GPU="${GPU:-0}"
PORT="${PORT:-8080}"
CONTEXT="${CONTEXT:-131072}"
TEMP="${TEMP:-1.0}"
MIN_P="${MIN_P:-0.0}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-0.0}"

export CUDA_VISIBLE_DEVICES="$GPU"
export LAMQ_CUDA_GLOBAL_KV="${LAMQ_CUDA_GLOBAL_KV:-q8_0}"

exec .venv/bin/python -m runtime_cuda serve \
  models/ink-2-ablit-LookAtMyQuant-11.2GB \
  --device cuda \
  --port "$PORT" \
  --context "$CONTEXT" \
  --temp "$TEMP" \
  --min-p "$MIN_P" \
  --presence-penalty "$PRESENCE_PENALTY" \
  --prompt-cache 5 \
  --queue-timeout 120 \
  "$@"
