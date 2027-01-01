#!/usr/bin/env bash
# One-shot environment, data-disk symlink, dense embedding, and hybrid snapshot setup for AutoDL.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"

# 1. AutoDL data-disk protection (/root is 30GB; /root/autodl-tmp is 50-200GB NVMe)
DATA_DISK="${AUTODL_TMP:-/root/autodl-tmp}"
if [[ -d "/root/autodl-tmp" ]]; then
  echo "[AutoDL] Routing HF cache, checkpoints, and runs to ${DATA_DISK}"
else
  DATA_DISK="${PROJECT_DIR}/_workspace_storage"
  mkdir -p "${DATA_DISK}"
  echo "[Local] Routing storage to ${DATA_DISK}"
fi

mkdir -p "${DATA_DISK}/hf_cache" "${DATA_DISK}/checkpoints" "${DATA_DISK}/runs"
export HF_HOME="${DATA_DISK}/hf_cache"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

if [[ -f "/etc/network_turbo" ]]; then
  # shellcheck disable=SC1091
  source /etc/network_turbo || true
fi

if [[ ! -L "${PROJECT_DIR}/checkpoints" && ! -d "${PROJECT_DIR}/checkpoints" ]]; then
  ln -s "${DATA_DISK}/checkpoints" "${PROJECT_DIR}/checkpoints"
fi
if [[ ! -L "${PROJECT_DIR}/runs" && ! -d "${PROJECT_DIR}/runs" ]]; then
  ln -s "${DATA_DISK}/runs" "${PROJECT_DIR}/runs"
fi

# 2. Sync Python 3.10 + GPU dependencies + vLLM + compile C++17 engine
if ! command -v uv >/dev/null 2>&1; then
  pip install -U uv
fi

uv sync --extra gpu --extra dev
if ! .venv/bin/python -c "import vllm" >/dev/null 2>&1; then
  echo "[Setup] Installing vLLM into .venv for 5-8x faster online LoRA rollouts..."
  uv pip install "vllm>=0.7.2"
fi

make build
make check

# 3. Prepare corpus splits, encode bilingual dense vectors (~60s on GPU), and build hybrid .psidx
if [[ ! -f "data/processed/corpus.jsonl" ]]; then
  .venv/bin/prismsearch prepare-data
fi

if [[ ! -f "data/processed/corpus_emb_e5_small.npy" ]]; then
  .venv/bin/prismsearch embed-corpus \
    --model intfloat/multilingual-e5-small \
    --out-npy data/processed/corpus_emb_e5_small.npy \
    --batch-size 256
fi

.venv/bin/prismsearch build-index \
  --config configs/env.yaml \
  --embeddings-npy data/processed/corpus_emb_e5_small.npy

echo "[Setup Complete] Ready to run: bash scripts/run_autodl_experiments.sh"
