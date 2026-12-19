#!/usr/bin/env bash
set -eu
ROOT=/data/workspace
ID=20261209T130540Z-a2f37a10
BASE="$ROOT/projects/rmfat-$ID/RMFAT-main/Code/dynamic"
PROJECT="$ROOT/projects/emvd-at-20261216"
SAVE="$ROOT/results/emvd-at-20261216"
GPU=${GPU:-3}
IMAGE=rmfat-arm64:20261209t130540z-a2f37a10-ready
test -f "$SAVE/index/manifest.json"
exec docker run --rm --pull=never --runtime=runc --network none --shm-size 8g \
  --device "nvidia.com/gpu=$GPU" -e NVIDIA_VISIBLE_DEVICES=void \
  -e TORCH_HOME=/cache -e OMP_NUM_THREADS=1 \
  -v "$PROJECT:/app:ro" -v "$BASE:/data:ro" -v "$SAVE:/save" \
  -v "$ROOT/cache/rmfat-$ID/torch:/cache:ro" \
  -w /app --entrypoint python "$IMAGE" -B -u "$@"
  --shm-size 64g
