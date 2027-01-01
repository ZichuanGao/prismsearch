#!/usr/bin/env bash
# End-to-end RLVR + White-Box Self-Evolution experiment suite for AutoDL (1x 24GB-80GB GPU).
# Supports resumable execution: re-running automatically skips completed checkpoints/questions.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"

DATA_DISK="${AUTODL_TMP:-/root/autodl-tmp}"
if [[ -d "${DATA_DISK}/hf_cache" ]]; then
  export HF_HOME="${DATA_DISK}/hf_cache"
fi
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=1

MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
VLLM_PORT="${VLLM_PORT:-8009}"
VLLM_API="http://127.0.0.1:${VLLM_PORT}/v1"
EVAL_N="${EVAL_N:-200}"
STAGE="${STAGE:-all}"

# Auto-tune vLLM VRAM share so vLLM + PyTorch LoRA trainer co-exist safely on 1 GPU:
# 24GB (RTX 4090) -> 0.35; >=31GB (vGPU-32G / L20 48G / A100 / A800) -> 0.45
TOTAL_VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ' || echo "24000")
if [[ "${TOTAL_VRAM_MB}" -ge 31000 ]]; then
  VLLM_MEM_UTIL="${VLLM_MEM_UTIL:-0.45}"
else
  VLLM_MEM_UTIL="${VLLM_MEM_UTIL:-0.35}"
fi

VLLM_PID=""
cleanup_vllm() {
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "[vLLM] Stopping background server (PID=${VLLM_PID})..."
    kill "${VLLM_PID}" || true
    wait "${VLLM_PID}" 2>/dev/null || true
    VLLM_PID=""
  fi
}
trap cleanup_vllm EXIT

start_vllm() {
  local extra_args=("$@")
  cleanup_vllm
  mkdir -p runs/logs
  echo "[vLLM] Launching ${MODEL} on port ${VLLM_PORT} (gpu_mem_util=${VLLM_MEM_UTIL})..."
  .venv/bin/python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL}" \
    --host 127.0.0.1 \
    --port "${VLLM_PORT}" \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --gpu-memory-utilization "${VLLM_MEM_UTIL}" \
    --enable-lora \
    --max-loras 2 \
    --max-lora-rank 32 \
    "${extra_args[@]}" > runs/logs/vllm_server.log 2>&1 &
  VLLM_PID=$!

  for _ in $(seq 1 90); do
    if curl -fsS "${VLLM_API}/models" >/dev/null 2>&1; then
      echo "[vLLM] Ready at ${VLLM_API}"
      return 0
    fi
    sleep 2
  done
  echo "[vLLM] Failed to start; tailing runs/logs/vllm_server.log:" >&2
  tail -n 40 runs/logs/vllm_server.log >&2
  exit 1
}

eval_all_splits() {
  local tag="$1"
  local served_model="$2"
  local mode="$3"
  for split in test_qa ood_2wiki_qa ood_musique_qa zh_ood_qa; do
    local n_q="${EVAL_N}"
    if [[ "${split}" == "zh_ood_qa" ]]; then
      n_q=76
    fi
    local turns=6
    if [[ "${split}" == "ood_musique_qa" ]]; then
      turns=7
    fi
    OPENAI_BASE_URL="${VLLM_API}" OPENAI_API_KEY="EMPTY" MODEL_NAME="${served_model}" \
      .venv/bin/prismsearch eval \
        --config configs/env_hybrid.yaml \
        --qa "data/processed/${split}.jsonl" \
        --out-dir "runs/${tag}/${split}" \
        --num-questions "${n_q}" \
        --max-turns "${turns}" \
        --eval-mode "${mode}" \
        --concurrency 12
  done
}

# Create hybrid engine config pointing to precomputed dense embeddings if present
if [[ -f "data/processed/corpus_emb_e5_small.npy" ]]; then
  sed 's|embeddings_npy: ""|embeddings_npy: "data/processed/corpus_emb_e5_small.npy"|g' configs/env.yaml > configs/env_hybrid.yaml
  sed 's|embeddings_npy: ""|embeddings_npy: "data/processed/corpus_emb_e5_small.npy"|g' configs/grpo_3act.yaml > configs/grpo_3act_hybrid.yaml
  sed 's|embeddings_npy: ""|embeddings_npy: "data/processed/corpus_emb_e5_small.npy"|g' configs/self_evolution.yaml > configs/self_evolution_hybrid.yaml
  sed 's|embeddings_npy: ""|embeddings_npy: "data/processed/corpus_emb_e5_small.npy"|g' configs/warmup_sft.yaml > configs/warmup_sft_hybrid.yaml
else
  cp configs/env.yaml configs/env_hybrid.yaml
  cp configs/grpo_3act.yaml configs/grpo_3act_hybrid.yaml
  cp configs/self_evolution.yaml configs/self_evolution_hybrid.yaml
  cp configs/warmup_sft.yaml configs/warmup_sft_hybrid.yaml
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "baselines" ]]; then
  start_vllm
  eval_all_splits "01_direct_cot" "${MODEL}" "direct-cot"
  eval_all_splits "02_single_rag" "${MODEL}" "single-rag"
  eval_all_splits "03_zeroshot_2act" "${MODEL}" "2act"
  eval_all_splits "04_zeroshot_3act" "${MODEL}" "3act"
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "warmup_sft" ]]; then
  start_vllm
  .venv/bin/prismsearch warmup-sft \
    --config configs/warmup_sft_hybrid.yaml \
    --rollout-api-base "${VLLM_API}"
  start_vllm --lora-modules "warmup_sft=checkpoints/warmup_sft/sft_lora"
  eval_all_splits "05_warmup_rft_sft" "warmup_sft" "3act"
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "grpo_2act" ]]; then
  start_vllm
  .venv/bin/prismsearch train-grpo \
    --config configs/grpo_2act_baseline.yaml \
    --rollout-api-base "${VLLM_API}"
  start_vllm --lora-modules "grpo_2act=checkpoints/grpo_2act_baseline/best_lora"
  eval_all_splits "06_grpo_2act_searchr1" "grpo_2act" "2act"
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "grpo_3act" ]]; then
  start_vllm
  .venv/bin/prismsearch train-grpo \
    --config configs/grpo_3act_hybrid.yaml \
    --rollout-api-base "${VLLM_API}"
  start_vllm --lora-modules "grpo_3act_r1=checkpoints/grpo_3act/best_lora"
  eval_all_splits "07_grpo_3act_round1" "grpo_3act_r1" "3act"
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "evolve" ]]; then
  start_vllm
  .venv/bin/prismsearch evolve \
    --config configs/self_evolution_hybrid.yaml \
    --rollout-api-base "${VLLM_API}"
  .venv/bin/prismsearch train-grpo \
    --config configs/grpo_3act_hybrid.yaml \
    --init-lora checkpoints/self_evolution/rft_lora \
    --train-qa checkpoints/self_evolution/active_curriculum.jsonl \
    --output-dir checkpoints/grpo_3act_round2 \
    --rollout-api-base "${VLLM_API}"
  start_vllm --lora-modules "grpo_3act_r2=checkpoints/grpo_3act_round2/best_lora"
  eval_all_splits "08_prismsearch_evolved_round2" "grpo_3act_r2" "3act"
fi

cleanup_vllm
.venv/bin/python scripts/summarize_results.py
