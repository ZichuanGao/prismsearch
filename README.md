<div align="center">

# PrismSearch

**High-throughput C++17 search environment, verifiable multi-hop RLVR, and trajectory-attributed self-evolution.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![C++17](https://img.shields.io/badge/C%2B%2B-17%20(AVX2%2FOpenMP)-00599C.svg)](src/prismsearch/engine/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](pyproject.toml)

English | [简体中文](README_ZH.md)

</div>

---

PrismSearch pairs a standalone C++17 retrieval engine with a multi-turn Reinforcement Learning with Verifiable Rewards (RLVR) training stack. Like an optical prism splitting white light into its component wavelengths, PrismSearch decomposes failed multi-hop search trajectories into five pipeline-level root causes (`E1`–`E5`) so an agent can diagnose why retrieval failed and break `Pass@G = 0` GRPO plateaus without external teacher distillation.

## Why PrismSearch

Multi-turn search RLVR runs into three practical bottlenecks when built on typical Python RAG tooling:

1. **Rollout environment latency.** Pure-Python BM25 retrievers run at ~5 QPS on 30k passages, turning environment I/O into the dominant cost of `G = 8` group rollouts. PrismSearch embeds an in-process C++17 engine with adaptive posting compression, AVX2+FMA `uint8` vector scoring, and OpenMP batch search, reaching **1,518.7 QPS** on 155,002 passages across 2 vCPUs.
2. **Context explosion and black-box failures.** Returning raw passages across 4–5 search turns inflates prompt length and obscures where a trajectory broke. PrismSearch compresses snippets at the engine layer (**-50.7%** character reduction), gives the policy an explicit `<read>` zoom-in action, and runs offline 5-stage funnel attribution (`E1`–`E5`) on failed training trajectories.
3. **Zero-variance GRPO deadlocks and reward hacking.** When all `G` rollouts fail on a hard multi-hop question, group advantages collapse to zero. PrismSearch uses engine-level diagnostic hints (never containing the gold answer) to self-unlock trajectories with the same base model, strips prompts and rejects any `<think>` hint leakage before masked RFT SFT, and scores trajectories with a smooth-gated verifiable reward.

## Architecture

```mermaid
flowchart TB
    subgraph Engine["C++17 Engine (src/prismsearch/engine/)"]
        Codecs["Adaptive Posting Codecs\nD-gap LEB128 / SIMD-BP128 / 64-bit Bitmap\n+ thread_local Generation-Stamped BM25"]
        Vec["AVX2+FMA uint8 Vector Index\nAlgebraic-Folded Dot + Selectivity Router\nPre-Filter Scan vs IVF"]
        Sum["Extractive Summarizer\nQuery-IDF Sentence Scoring (-50.7% chars)\n+ UTF-8 Safe Boundary Truncation"]
        Snap["CRC32 Binary Snapshot (.psidx)\n155k Cold Load in 0.67s"]
        Exp["Offline 5-Stage Attribution (E1..E5)\nBridge-Entity E4 + Hybrid Replay"]
        Codecs --> Sum
        Vec --> Sum
        Codecs -.offline.-> Exp
        Vec -.offline.-> Exp
    end

    subgraph Env["Environment & Protocol (env/ & rlvr/)"]
        Client["SearchEnvClient\nInProcessClient (pybind11) | HttpClient (FastAPI)"]
        Proto["Strict XML Protocol\n3-Action: search / read / answer(cite)\n2-Action: baseline ablation"]
        Rew["Gated Verifiable Reward\nEN+CJK EM/F1 + Observed Citation F1\n+ Duplicate Read & Jaccard Budget Penalty"]
        Sum --> Client
        Snap --> Client
        Client --> Proto
        Proto --> Rew
    end

    subgraph Train["RLVR & Self-Evolution (rlvr/ & evolution/)"]
        GRPO["LoRA-GRPO Trainer\nLockstep Batched Rollout + BatchSearch\nCumulative-Prefix Obs Masking\nClip-Higher [0.80, 1.28] + Dr.GRPO Norm"]
        Curr["Pass@G Stratification\nMastered / Frontier / Deadlocked"]
        Evo["Self-Unlock & Masked RFT\nUser Hint Strip + CoT Leak Rejection\n-> Active Frontier Curriculum"]
        Rew --> GRPO
        GRPO --> Curr
        Exp --> Curr
        Curr -->|Pass@G = 0| Evo
        Exp -->|E1..E5 Hints| Evo
        Evo --> GRPO
    end
```

### Five-Stage Offline Failure Prism (`E1`–`E5`)

When a training or evaluation trajectory ends with `EM < 1.0`, the engine replays each step offline against the gold supporting documents and classifies the earliest failing stage:

| Code | Stage | Detection Rule | Actionable Remedy |
| :--- | :--- | :--- | :--- |
| `E1_QUERY_MISS` | Recall | Gold supporting document absent from Deep-500 candidates | Decompose multi-hop query or switch to `mode="hybrid"` |
| `E2_FILTER_CUT` | Filter | Recalled unfiltered, eliminated after applying `filter="..."` | Relax or remove the offending filter expression |
| `E3_RANK_CUTOFF` | Ranking | Recalled in Deep-500 after filtering, ranked below `top_k` | Tighten entity terms or fuse lexical and dense retrieval |
| `E4_COMPRESS_LOSS` | Summarization | Returned in `top_k`, but answer or Hop-1 bridge title truncated without `<read>` | Call `<read doc_id="...">` with focused keywords |
| `E5_REASON_HALLUCINATION` | Reasoning | All required evidence present in `<obs>`, final answer still incorrect | Re-verify entity relations against retrieved quotes |

## Benchmarks

All numbers below were measured directly on a 2-vCPU cloud VM (Intel Xeon Gold 6148 @ 2.40 GHz, AVX2/FMA/BMI2, 3.6 GB RAM, Ubuntu 22.04, no GPU) over **155,002** deduplicated HotpotQA passages + Chinese temporal OOD passages. Reproduce with `make bench`.

### Index Compression & Binary Snapshot Cold-Start (155,002 passages)

| Metric | Result | Notes |
| :--- | :--- | :--- |
| Fresh index build | `8.16 s` | Ingest `0.49 s` + inverted & IVF build `7.67 s` (268,578 vocab, 6.98M postings) |
| Binary snapshot load (`.psidx`, 129.76 MB) | **`0.67 s`** | **12.1x** faster cold start; CRC32-verified (`prismsearch serve` ready in `0.74 s`) |
| Posting compression | **`2.73x`** | `26.63 MB -> 9.75 MB` (`107,836` D-gap, `10,748` SIMD-BP128, `10` Bitmap) |
| Vector quantization (128d) | **`-75.0%`** | `75.68 MB (FP32) -> 18.92 MB (uint8)` |

### Query Latency & Rollout Throughput (512 HotpotQA validation queries, 155k corpus)

| Workload | P50 | P99 | Throughput | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Single BM25 + Summary | `1.22 ms` | `3.07 ms` | — | Hop-1 Gold Hit@5: `93.2%`, context **-50.7%** chars |
| Single Hybrid + Summary | `3.56 ms` | `5.52 ms` | — | Hop-1 Gold Hit@5: `86.3%` (default hash projection; see note below) |
| OpenMP Batch-256 (BM25 + Summary) | — | — | **`1,518.7 QPS`** | `168.6 ms` wall time for 256 concurrent rollouts (2 vCPUs) |
| OpenMP Batch-256 (Hybrid + Summary) | — | — | **`547.3 QPS`** | `467.7 ms` wall time for 256 concurrent rollouts (2 vCPUs) |

### Head-to-Head vs Python `rank-bm25` (same 30,000 HotpotQA passages, 64 queries)

| Engine | Index Build | P50 Latency | QPS | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| Python `rank-bm25` (no summarization) | `2.05 s` | `197.68 ms` | `4.9` | `1.0x` |
| PrismSearch 1-thread (+ summarization) | `1.03 s` | `0.30 ms` | `3,019.2` | **`613.4x`** |
| PrismSearch OpenMP 2-thread (+ summarization) | `1.03 s` | — | `5,826.1` | **`1,183.7x`** |

> **Note on Hybrid vectors:** On CPU-only hosts, PrismSearch builds deterministic token-hash 128d vectors by default so `mode="hybrid"` works with zero GPU dependency. For production semantic recall on English + Chinese queries, encode the corpus with `intfloat/multilingual-e5-small` (384d) on a GPU (~60 s on RTX 4090, `56.8 MB` as `uint8`) using `prismsearch embed-corpus`.

## Installation & Quickstart

Requirements: Linux x86-64 with AVX2/FMA (`g++` with C++17 and OpenMP) and Python 3.10+.

```bash
# 1. Install CPU & development dependencies
pip install -r requirements-dev.txt

# 2. Compile C++17 extension (-Wall -Wextra -Werror) and install editable package
make install

# 3. Run full quality gates (ruff lint/format + C++17 unit tests + pytest unit suite)
make check
```

### Build Snapshot, Serve HTTP Sandbox & Run Benchmark

```bash
# Persist 155k binary snapshot (.psidx) for <0.7s startups
make snapshot

# Start FastAPI server (/health, /stats, /metrics, /search, /batch_search, /read, /explain)
make serve

# Reproduce all benchmark tables above
make bench
```

### Python API (Unified In-Process & HTTP Client)

`InProcessClient` and `HttpClient` expose the exact same `SearchEnvClient` interface. Switch between local zero-RTT execution and a shared remote search server via `server_url` in `configs/env.yaml`:

```python
from prismsearch.config import EngineConfig, load_yaml_config
from prismsearch.env import build_env_client

cfg = load_yaml_config("configs/env.yaml", EngineConfig)
client = build_env_client(cfg)  # InProcessClient if server_url == "", else HttpClient

rsp = client.search("Shirley Temple Chief of Protocol", mode="bm25", top_k=5)
for hit in rsp.hits:
    print(hit.doc_id, hit.title, round(hit.score, 3), hit.snippet[:80])
```

### CLI Reference

| Command | Description |
| :--- | :--- |
| `prismsearch build-index --config configs/env.yaml` | Build C++17 index (optional `--embeddings-npy`) and write `.psidx` snapshot |
| `prismsearch embed-corpus --model intfloat/multilingual-e5-small` | Encode corpus JSONL to float16 `.npy` embeddings |
| `prismsearch serve --config configs/env.yaml --port 8088` | Launch FastAPI rollout server with lifespan loading and `/metrics` |
| `prismsearch bench --config configs/env.yaml` | Run snapshot cold-start, throughput, and `rank-bm25` comparison |
| `prismsearch eval --num-questions 100 --out-dir runs/eval_3act` | Resumable API evaluation (`--baseline-2act` for 2-action ablation) |
| `prismsearch train-grpo --config configs/grpo_3act.yaml` | Run single-GPU LoRA-GRPO training |
| `prismsearch evolve --config configs/self_evolution.yaml` | Run Pass@G diagnosis, self-unlock RFT SFT, and active curriculum export |

## Configuration & Testing

All YAML configs under `configs/` are validated against strict Pydantic v2 schemas (`extra="forbid"`), rejecting misspelled keys at startup:

- `configs/env.yaml` — Corpus, `.psidx` snapshot, embedding, and summarization defaults
- `configs/grpo_3act.yaml` — 3-action PrismSearch LoRA-GRPO training setup
- `configs/grpo_2act_baseline.yaml` — 2-action baseline (`lambda_ev: 0.0`) for controlled ablation
- `configs/self_evolution.yaml` — Pass@G stratification, self-unlock attempts, and masked RFT hyperparameters

Run tests and linters:

```bash
make check             # ruff check + ruff format --check + C++17 unit tests + pytest tests/unit
make test-integration  # FastAPI HTTP parity + full 155k snapshot E2E suite
make test-all          # Complete C++ + unit + integration suite
```

## Project Structure

```text
prismsearch/
├── configs/                    # Strict Pydantic-validated YAML experiment configs
├── docs/gpu_training.md        # Single-GPU RTX 4090 / A100 training guide
├── src/prismsearch/
│   ├── cli.py                  # Unified `prismsearch` CLI
│   ├── config.py               # Pydantic v2 strict configuration schemas
│   ├── engine/                 # Clean-room C++17 engine (0 warnings under -Werror)
│   │   ├── tokenizer.hpp       # Bilingual EN+CJK tokenizer, UTF-8 safe prefix, FilterSpec, CRC32
│   │   ├── posting_codec.hpp   # Adaptive D-gap LEB128, SIMD-BP128, 64-bit Bitmap codecs
│   │   ├── simd_vector.hpp     # AVX2+FMA algebraic-folded uint8 dot product & IVF clustering
│   │   ├── summarizer.hpp      # Zero-allocation query-biased extractive summarizer
│   │   ├── explain.hpp         # Offline 5-stage failure attribution (E1..E5)
│   │   ├── search_env.hpp      # SearchEngine orchestrator & CRC32 .psidx snapshot I/O
│   │   └── bindings.cpp        # GIL-releasing pybind11 module (`prismsearch.engine._core`)
│   ├── env/                    # SearchEnvClient (InProcess / Http) & FastAPI server (/metrics)
│   ├── data/                   # HotpotQA + Chinese OOD dataset builder & bilingual embedder
│   ├── rlvr/                   # XML protocol, gated reward, cumulative-prefix masking, rollout, GRPO
│   ├── evolution/              # Pass@G stratification, dual anti-leakage guard, RFT pipeline
│   ├── eval/                   # Throughput benchmark & resumable API evaluation harness
│   └── utils/                  # Structured logging, seeding, run manifests, atomic JSONL
└── tests/
    ├── cpp/test_engine.cpp     # Standalone C++17 unit tests
    ├── unit/                   # 17 unit tests (config, engine, masking, protocol, rewards, curriculum)
    └── integration/            # HTTP client/server parity & 155k-passage E2E tests
```

## Implementation Status & Roadmap

- [x] Standalone C++17 engine (`D-gap` / `SIMD-BP128` / `Bitmap`, AVX2 `uint8` Filtered ANN, extractive summarizer, CRC32 `.psidx` snapshots, `-Wall -Wextra -Werror` clean)
- [x] Offline 5-stage attribution (`E1`–`E5` including Hop-1 bridge-entity truncation & hybrid replay)
- [x] Strict 3-action & 2-action XML protocol, smooth-gated verifiable reward, and dual anti-leakage RFT filter
- [x] Unified `InProcessClient` / `HttpClient`, FastAPI lifespan server with `/metrics`, YAML configs, CI, and full unit/integration tests
- [x] Single-GPU LoRA-GRPO and self-evolution training pipelines implemented and unit-tested (masking, truncation, curriculum)
- [ ] Empirical GPU training curves on `Qwen2.5-3B-Instruct` with `multilingual-e5-small` corpus embeddings (see [docs/gpu_training.md](docs/gpu_training.md))
- [ ] Multi-dataset evaluation expansion (2WikiMultiHopQA, MuSiQue)

## License

Licensed under the [Apache License 2.0](LICENSE).
