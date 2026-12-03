#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/mnt/1thdd/.posix_pool/envs/ltx25_site:/home/namobuddha/ComfyUI-Installs/3070/ComfyUI"
export CUDA_VISIBLE_DEVICES=""
exec /home/namobuddha/ComfyUI-Installs/3070/ComfyUI/.venv/bin/python -u \
  /mnt/1thdd/.posix_pool/ltx25_service/cpu_9001_server.py \
  --host "${HOST:-0.0.0.0}" \
  --port "${PORT:-9001}" \
  --threads "${THREADS:-22}"
