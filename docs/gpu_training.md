# Single-GPU Training Guide

This guide covers end-to-end LoRA-GRPO and self-evolution training on a single 24 GB–80 GB GPU (e.g., RTX 4090 or A100).

## 1. Sync Repository and Install Dependencies

```bash
rsync -avz --exclude='data/raw' --exclude='*.so' --exclude='*.psidx' \
  ./prismsearch/ <user>@<gpu-host>:~/prismsearch/

cd ~/prismsearch
uv sync --extra gpu
make check
```

If downloading Hugging Face weights from mainland China, set:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## 2. Precompute Bilingual Dense Embeddings and Snapshot

Encoding 155,002 passages with `intfloat/multilingual-e5-small` (384d, FP16, batch size 256) takes roughly 60 seconds on an RTX 4090 and consumes ~56.8 MB in quantized `uint8` form inside the C++ engine.

```bash
prismsearch embed-corpus \
  --model intfloat/multilingual-e5-small \
  --out-npy data/processed/corpus_emb_e5_small.npy \
  --batch-size 256

prismsearch build-index \
  --config configs/env.yaml \
  --embeddings-npy data/processed/corpus_emb_e5_small.npy
```

Update `engine.embeddings_npy` in your YAML config (or pass a copy of `configs/grpo_3act.yaml`) to point to `data/processed/corpus_emb_e5_small.npy`.

## 3. Multi-Turn LoRA-GRPO (Resumable & Validated)

Token log-probabilities use fused `-F.cross_entropy` rather than full-vocabulary `log_softmax`, saving ~1.8 GB of activation VRAM on `Qwen2.5` (`V = 152,064`). Checkpoints write `trainer_state.json` and `optimizer.pt` atomically so interrupted spot-GPU runs automatically resume from the last completed step when `resume: true` (the default in `configs/grpo_*.yaml`), while periodic `eval_every` validation saves the highest-EM adapter to `<output_dir>/best_lora`.

```bash
# 2-action Search-R1 style baseline (lambda_ev = 0.0)
prismsearch train-grpo --config configs/grpo_2act_baseline.yaml

# 3-action PrismSearch (bm25/hybrid/filter + read + grounded citations)
prismsearch train-grpo --config configs/grpo_3act.yaml
```

Training metrics are flushed step-by-step to `<output_dir>/train_metrics.jsonl` along with `<output_dir>/run_manifest.json`.

The manifest omits credential fields such as `rollout_api_key`. URLs and custom policy state are represented by stable digests for resume checks. A successful resume rewrites the active manifest with these protections. Older runs that have not been resumed may still contain sensitive values. Review those files before sharing them.

## 4. Attribution-Driven Self-Evolution and Masked RFT

```bash
# Pass@8 stratification -> E1..E5 attribution -> self-unlock -> hint-stripped RFT -> active curriculum
prismsearch evolve --config configs/self_evolution.yaml
```

For each deadlocked question, the pipeline selects the most frequent failure cause, then the most frequent nonempty hint recorded for that cause. Ties use lexical order so reordering the rollouts cannot change the choice. A missing hint stays empty. With no recorded cause, the report shows `UNKNOWN` and supplies no hint.

Resume a second GRPO round on the exported active curriculum starting from `checkpoints/self_evolution/rft_lora`:

```bash
python3 -c '
from prismsearch.config import GRPOTrainConfig, load_yaml_config
from prismsearch.rlvr.grpo import run_grpo_training

cfg = load_yaml_config(
    "configs/grpo_3act.yaml",
    GRPOTrainConfig,
    overrides={
        "init_lora": "checkpoints/self_evolution/rft_lora",
        "train_qa": "checkpoints/self_evolution/active_curriculum.jsonl",
        "output_dir": "checkpoints/grpo_round2",
    },
)
run_grpo_training(cfg)
'
```
