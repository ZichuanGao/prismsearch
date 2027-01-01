# AutoDL Single-GPU Training & Evaluation Playbook (≤ ¥200 / ¥500 Budget)

This guide covers end-to-end multi-turn **LoRA-GRPO**, **White-Box Attribution Self-Evolution**, **Controlled Deadlock Unlock Ablations**, and **Sim-to-Real Live Web Transfer** on a single AutoDL GPU (`RTX 4090 24GB`, `vGPU-32GB`, `L20 48GB`, or `A800 80GB`).

## 1. Recommended AutoDL Instance & Budget Estimate

| AutoDL GPU Option | Approx. Price | Full `Qwen2.5-3B-Instruct` Suite (~18h) | Optional `7B` Scaling / Loss Ablation (~10h) | Total Spend |
| :--- | :---: | :---: | :---: | :---: |
| **vGPU-32GB** *(Recommended)* | ~¥2.5 / hr | ~¥45 | ~¥25 | **~¥70** |
| **RTX 4090 (24GB)** | ~¥2.4 / hr | ~¥48 | — | **~¥48** |
| **L20 (48GB)** | ~¥3.2 / hr | ~¥58 | ~¥32 | **~¥90** |

> **Storage Note:** AutoDL's system disk (`/root`) is 30 GB while `/root/autodl-tmp` provides 50–200 GB NVMe storage. `scripts/autodl_setup.sh` automatically symlinks `checkpoints/`, `runs/`, and `HF_HOME` onto `/root/autodl-tmp` and sets `HF_ENDPOINT=https://hf-mirror.com`.

## 2. One-Command Environment & Hybrid Snapshot Setup

Sync the repository to your AutoDL instance and run:

```bash
rsync -avz --exclude='data/raw' --exclude='*.so' --exclude='*.psidx' \
  ~/prismsearch/ root@<autodl-host>:/root/autodl-tmp/prismsearch/

cd /root/autodl-tmp/prismsearch
bash scripts/autodl_setup.sh
```

This script:
1. Installs Python 3.10 + PyTorch + `vllm` via `uv` and compiles the native C++17 `AVX2+FMA+OpenMP` engine (`make check`).
2. Encodes all 168,728 passages with `intfloat/multilingual-e5-small` (384d, ~60s on GPU) into `data/processed/corpus_emb_e5_small.npy`.
3. Builds the `PRISM003` binary snapshot (`data/processed/corpus.psidx`, ~0.8s cold-load).

## 3. Turnkey Full Experiment Suite (with Online vLLM LoRA Hot-Sync)

`scripts/run_autodl_experiments.sh` launches a co-resident `vLLM` server (`VLLM_ALLOW_RUNTIME_LORA_UPDATING=1`), dynamically hot-reloads updated PEFT LoRA weights into `vLLM` after every `optimizer.step()` (`5–8x` faster rollouts than HuggingFace `generate()`), and evaluates every stage across **HotpotQA (`test_qa`)**, **2WikiMultiHopQA (`ood_2wiki_qa`)**, **Stratified 2/3/4-hop MuSiQue (`ood_musique_qa`)**, and **Chinese Temporal/Category Filter (`zh_ood_qa`)**:

```bash
# Run the complete 8-row main table + 3-way deadlock unlock ablation + Markdown summary
bash scripts/run_autodl_experiments.sh

# Or run a specific stage (resumable across spot preemptions):
STAGE=baselines bash scripts/run_autodl_experiments.sh
STAGE=warmup_sft bash scripts/run_autodl_experiments.sh
STAGE=grpo_2act bash scripts/run_autodl_experiments.sh
STAGE=grpo_3act bash scripts/run_autodl_experiments.sh
STAGE=evolve bash scripts/run_autodl_experiments.sh
```

## 4. Additional Algorithm Ablations (DAPO vs. Dr.GRPO & Sim-to-Real Web Transfer)

```bash
# Ablation A: Unbiased constant-denominator Dr.GRPO vs. DAPO token-level normalization
.venv/bin/prismsearch train-grpo \
  --config configs/grpo_3act_hybrid.yaml \
  --loss-norm dr_grpo \
  --output-dir checkpoints/grpo_3act_drgrpo \
  --rollout-api-base http://127.0.0.1:8009/v1

# Ablation B: Sim-to-Real zero-shot transfer to live Web Search (Serper or Tavily) + C++ ReadDoc
export SERPER_API_KEY="your_serper_key"
python3 -c '
from prismsearch.config import EngineConfig
from prismsearch.eval.pilot import run_api_pilot
cfg = EngineConfig(server_url="serper://google", summary_sents=1, summary_words=22)
run_api_pilot(cfg, qa_path="data/processed/ood_musique_qa.jsonl", out_dir="runs/sim2real_web", num_questions=50)
'
```

## 5. Run Manifest Privacy & Resume Guarantees

`run_manifest.json` omits credential fields such as `rollout_api_key` and represents URLs and custom policy closures via SHA-256 identity digests so interrupted runs safely verify configuration parity before resuming.
