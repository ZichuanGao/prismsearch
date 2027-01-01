<div align="center">

# PrismSearch

**High-throughput C++17 search environment, verifiable multi-hop RLVR, and trajectory-attributed self-evolution.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![C++17](https://img.shields.io/badge/C%2B%2B-17%20(AVX2%20%7C%20NEON%20%7C%20OpenMP)-00599C.svg)](src/prismsearch/engine/)
[![Typed: mypy](https://img.shields.io/badge/typed-mypy-2A6DB2.svg)](pyproject.toml)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)

English | [简体中文](README_ZH.md)

</div>

---

PrismSearch pairs a standalone C++17 retrieval engine with a multi-turn Reinforcement Learning with Verifiable Rewards (RLVR) training stack. Like an optical prism splitting white light into its component wavelengths, PrismSearch decomposes failed multi-hop search trajectories into five pipeline-level root causes (`E1`–`E5`) so an agent can diagnose why retrieval failed and break `Pass@G = 0` GRPO plateaus without external teacher distillation.

## Why PrismSearch

Multi-turn search RLVR runs into three practical bottlenecks when built on typical Python RAG tooling:

1. **Rollout environment latency.** Pure-Python BM25 retrievers run at ~5 QPS on 30k passages, turning environment I/O into the dominant cost of `G = 8` group rollouts. PrismSearch embeds an in-process C++17 engine with adaptive posting compression, SIMD `uint8` vector scoring (`AVX2+FMA` on x86-64, `NEON` on ARM64), columnar filter metadata, zero-allocation `string_view` sentence scoring, and OpenMP batch search. The previous version reached **1,748.0 QPS** on 155,002 passages across 2 vCPUs.
2. **Context explosion and black-box failures.** Returning raw passages across 4–5 search turns inflates prompt length and obscures where a trajectory broke. PrismSearch compresses snippets at the engine layer (**50.7%** fewer bytes in the historical benchmark), gives the policy an explicit `<read>` zoom-in action, and runs offline 5-stage funnel attribution (`E1`–`E5`) on failed training trajectories.
3. **Zero-variance GRPO deadlocks and reward hacking.** When all `G` rollouts fail on a hard multi-hop question, group advantages collapse to zero. PrismSearch uses engine-level diagnostic hints (never containing the gold answer) to self-unlock trajectories with the same base model, strips prompts and rejects any `<think>` hint leakage before masked RFT SFT, and scores trajectories with a smooth-gated verifiable reward.

## Current retrieval implementation

[Ranking and configuration guide (Chinese)](docs/search-ranking.md) covers field-aware BM25F, phrase rescoring, separate hash and dense weights, CJK snippet windows and rank diagnostics. Snapshots store title and body statistics separately. When loading a legacy snapshot, the engine rebuilds those statistics in memory. The performance figures below predate field-aware scoring.

## Architecture

```mermaid
flowchart TB
    subgraph Engine["C++17 Engine (src/prismsearch/engine/)"]
        Codecs["Adaptive Posting Codecs\nD-gap LEB128 / SIMD-BP128 / 64-bit Bitmap\n+ Columnar Year/Category Postings"]
        Vec["Cross-Platform SIMD uint8 Vector Index\nAVX2+FMA / ARM NEON Algebraic-Folded Dot\n+ Selectivity Router (Pre-Filter vs IVF)"]
        Sum["Query-focused snippets\nIDF-weighted sentence selection\n+ UTF-8 Safe Boundary Truncation"]
        Snap["CRC32 Binary Snapshot (.psidx)\nReads legacy snapshots"]
        Exp["Offline 5-Stage Attribution (E1..E5)\nBridge-Entity E4 + Hybrid Replay"]
        Rank["BM25F over title and body<br/>Optional weighted RRF"]
        Rerank["Candidate rescoring<br/>Exact title, phrases and title coverage"]
        Codecs --> Rank
        Vec --> Rank
        Rank --> Rerank --> Sum
        Rerank -.replay with the original window.-> Exp
    end

    subgraph Env["Environment & Protocol (env/ & rlvr/)"]
        Client["SearchEnvClient (Context-Managed)\nInProcessClient (pybind11) | HttpClient (FastAPI)"]
        Proto["Strict XML Protocol\n3-Action: search / read / answer(cite)\n2-Action: baseline ablation"]
        Rew["Gated Verifiable Reward\nEN+CJK EM/F1 + Observed Citation F1\n+ Duplicate Read & Jaccard Budget Penalty"]
        Sum --> Client
        Snap --> Client
        Client --> Proto
        Proto --> Rew
    end

    subgraph Train["RLVR & Self-Evolution (rlvr/ & evolution/)"]
        GRPO["Resumable LoRA-GRPO Trainer\nLockstep Rollout + Fused Cross-Entropy Logprobs\nCumulative-Prefix Obs Masking\nClip-Higher [0.80, 1.28] + DAPO / Dr.GRPO Norm"]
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

### Offline attribution and evidence checks

The engine replays searches and reads after a wrong answer or invalid citations in three-action mode. Missing documents take precedence. The engine reports a reasoning failure only when the recorded text contains the expected spans.

Self-evolution records answer accuracy as `answer_pass_rate`. The grouping metric `pass_rate` and RFT positives require a correct answer, valid formatting and exactly one citation per labeled support, with every cited ID observed in this trajectory. This assumes complete support labels. Partial citation credit and two-action baseline scoring are unchanged. A correct legacy record without `citations_valid` sends the question to `needs_review`.

| Code | Stage | Detection Rule | Actionable Remedy |
| :--- | :--- | :--- | :--- |
| `E1_QUERY_MISS` | Recall | Gold supporting document absent from Deep-500 candidates | Decompose multi-hop query or switch to `mode="hybrid"` |
| `E2_FILTER_CUT` | Filter | Recalled unfiltered, eliminated after applying `filter="..."` | Relax or remove the offending filter expression |
| `E3_RANK_CUTOFF` | Ranking | Recalled in Deep-500 after filtering, ranked below `top_k` | Tighten entity terms or fuse lexical and dense retrieval |
| `E4_COMPRESS_LOSS` | Summarization | Returned in `top_k`, but search and read fragments still lack a checkable answer or bridge span | Call `<read doc_id="...">` with focused keywords |
| `E5_REASON_HALLUCINATION` | Possible reasoning error | Every support has observable spans and the answer is visible | Recheck how the passages support the conclusion |
| `UNGROUNDED_CITATIONS` | Citations | Correct answer with missing, repeated, unobserved or unrelated citations | Find evidence for each hop and cite each supporting document once |
| `NOT_IN_CORPUS` | Data | At least one supporting document is absent from the index | Check corpus coverage and document IDs |
| `INSUFFICIENT_EVIDENCE` | Evidence | Labels or observations cannot establish that the answer was visible, with no specific retrieval or truncation failure | Inspect labels and returned text |

The two data and evidence statuses carry no training hint. Questions flagged for review appear under `needs_review` in `pass_at_g_analysis.json`. These questions bypass self-unlock and active curriculum export.

## Historical retrieval benchmarks

All numbers below were measured directly on a 2-vCPU cloud VM (Intel Xeon Gold 6148 @ 2.40 GHz, AVX2/FMA/BMI2, 3.6 GB RAM, Ubuntu 22.04, no GPU) over **155,002** deduplicated HotpotQA passages + Chinese temporal OOD passages. The measurements used single-field BM25 with the title repeated twice.

### Index Compression & Binary Snapshot Cold-Start (155,002 passages)

| Metric | Result | Notes |
| :--- | :--- | :--- |
| Fresh index build | `8.20 s` | Ingest `0.42 s` + inverted, columnar filter, & IVF build `7.78 s` (268,578 vocab, 6.98M postings) |
| Binary snapshot load (`.psidx`, 129.76 MB) | **`0.64 s`** | **12.7x** faster cold start; compile-time `constexpr` CRC32 verified |
| Posting ID compression | **`2.73x`** | `26.63 MB -> 9.75 MB` (`107,836` D-gap, `10,748` SIMD-BP128, `10` Bitmap) |
| Vector quantization (128d) | **`-75.0%`** | `75.68 MB (FP32) -> 18.92 MB (uint8)` |

### Query Latency & Batch Search Throughput (512 HotpotQA validation queries, 155k corpus)

| Workload | P50 | P99 | Throughput | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Single BM25 + Summary | `1.24 ms` | `3.01 ms` | — | Any-support Hit@5: `93.2%`, **50.7%** fewer snippet bytes than full text |
| Single Hybrid + Summary | `3.46 ms` | `5.54 ms` | — | Any-support Hit@5: `86.3%` (default hash projection; see note below) |
| OpenMP Batch-256 (BM25 + Summary) | — | — | **`1,748.0 QPS`** | `146.4 ms` wall time for a batch of 256 searches (2 vCPUs) |
| OpenMP Batch-256 (Hybrid + Summary) | — | — | **`563.9 QPS`** | `454.0 ms` wall time for a batch of 256 searches (2 vCPUs) |

### Head-to-Head vs Python `rank-bm25` (same 30,000 HotpotQA passages, 64 queries)

| Engine | Index Build | P50 Latency | QPS | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| Python `rank-bm25` (no summarization) | `1.96 s` | `192.91 ms` | `5.0` | `1.0x` |
| PrismSearch 1-thread (+ summarization) | `1.03 s` | `0.27 ms` | `3,192.9` | **`638.6x`** |
| PrismSearch OpenMP 2-thread (+ summarization) | `1.03 s` | — | `6,365.5` | **`1,273.1x`** |

> The default 128d token hashes only rescore lexical candidates. For semantic recall, encode documents and queries with the same model, set `embeddings_npy` to the document matrix and pass `query_vec` with `mode="hybrid"`.

## Installation & Quickstart

Requirements: C++17 compiler (`g++` or `clang++`; auto-detects `AVX2+FMA` on x86-64, `NEON` on ARM64, and `-fopenmp`) and Python 3.10+.

```bash
# 1. Sync Python 3.10 environment, dev tools, and build C++17 extension via uv
uv sync

# 2. Run full quality gates (ruff + mypy src tests + C++17 unit tests + pytest unit suite)
make check
```

### Build Snapshot, Serve HTTP Sandbox & Run Benchmark

```bash
# Persist the current corpus as a binary snapshot (.psidx)
make snapshot

# Start FastAPI server (/health, /stats, /metrics, /metrics/prometheus, /search, /batch_search, /read, /explain)
make serve

# Benchmark the current engine on the configured corpus
make bench
```

### Python API (Unified In-Process & HTTP Client)

`InProcessClient` and `HttpClient` expose the exact same context-managed `SearchEnvClient` interface, backed by PEP 561 type annotations (`py.typed` and `_core.pyi`). Switch between local zero-RTT execution and a shared remote search server via `server_url` in `configs/env.yaml`:

```python
from prismsearch.config import EngineConfig, load_yaml_config
from prismsearch.env import build_env_client

cfg = load_yaml_config("configs/env.yaml", EngineConfig)
with build_env_client(cfg) as client:  # InProcessClient if server_url == "", else HttpClient
    rsp = client.search("Shirley Temple Chief of Protocol", mode="bm25", top_k=5)
    for hit in rsp.hits:
        print(hit.doc_id, hit.title, round(hit.score, 3), hit.snippet[:80])
```

### CLI Reference

| Command | Description |
| :--- | :--- |
| `prismsearch build-index --config configs/env.yaml` | Build C++17 index (optional `--embeddings-npy`) and write `.psidx` snapshot |
| `prismsearch embed-corpus --model intfloat/multilingual-e5-small` | Encode corpus JSONL to float16 `.npy` embeddings |
| `prismsearch serve --config configs/env.yaml --port 8088` | Launch FastAPI rollout server with tracing headers, `/metrics`, and `/metrics/prometheus` |
| `prismsearch bench --config configs/env.yaml` | Run snapshot cold-start, throughput, and `rank-bm25` comparison |
| `prismsearch eval --num-questions 100 --concurrency 8 --out-dir runs/eval_3act` | Concurrent, 429-resilient, resumable API evaluation with token usage accounting |
| `prismsearch train-grpo --config configs/grpo_3act.yaml` | Run preemption-resumable single-GPU LoRA-GRPO training |
| `prismsearch evolve --config configs/self_evolution.yaml` | Run Pass@G diagnosis, self-unlock RFT SFT, and active curriculum export |

## Configuration & Testing

All YAML configs under `configs/` are validated against strict Pydantic schemas (`extra="forbid"`), rejecting misspelled keys at startup:

- `configs/env.yaml` — Corpus, `.psidx` snapshot, embedding, and summarization defaults
- `configs/grpo_3act.yaml` — 3-action PrismSearch LoRA-GRPO training setup (with periodic `dev_qa` validation and checkpoint resume)
- `configs/grpo_2act_baseline.yaml` — 2-action baseline (`lambda_ev: 0.0`) for controlled ablation
- `configs/self_evolution.yaml` — Pass@G stratification, self-unlock attempts, and masked RFT hyperparameters

Run linters, static type checking, and tests:

```bash
make check             # ruff check/format + mypy src tests + C++17 unit tests + pytest tests/unit
make test-integration  # FastAPI HTTP parity/Prometheus/bounds + full 155k snapshot E2E suite
make test-all          # Complete C++ + unit + integration suite
```

## Project Structure

```text
prismsearch/
├── configs/                    # Strict Pydantic-validated YAML experiment configs
├── docs/gpu_training.md        # Single-GPU RTX 4090 / A100 training guide
├── setup.py                    # Cross-platform pybind11 C++17 extension build script
├── src/prismsearch/
│   ├── py.typed                # PEP 561 static typing marker
│   ├── cli.py                  # Unified `prismsearch` CLI
│   ├── config.py               # Generic Pydantic configuration loader & schemas
│   ├── engine/                 # Clean-room C++17 engine (0 warnings under -Werror)
│   │   ├── _core.pyi           # Complete static type stubs for C++ pybind11 bindings
│   │   ├── tokenizer.hpp       # Zero-alloc EN+CJK string_view tokenizer, UTF-8 prefix, constexpr CRC32
│   │   ├── posting_codec.hpp   # Adaptive D-gap LEB128, SIMD-BP128, 64-bit Bitmap codecs
│   │   ├── simd_vector.hpp     # AVX2+FMA / ARM NEON / scalar algebraic-folded uint8 dot & IVF
│   │   ├── ranking.hpp         # Title and phrase scoring, weighted RRF and rank details
│   │   ├── summarizer.hpp      # Query-focused CJK and English snippets
│   │   ├── explain.hpp         # Offline 5-stage failure attribution (E1..E5)
│   │   ├── search_env.hpp      # Columnar filter metadata, scoped OpenMP batching & .psidx I/O
│   │   └── bindings.cpp        # GIL-releasing pybind11 module (`prismsearch.engine._core`)
│   ├── env/                    # SearchEnvClient (InProcess / Http) & FastAPI server (/metrics/prometheus)
│   ├── data/                   # HotpotQA + Chinese OOD dataset builder & bilingual embedder
│   ├── rlvr/                   # XML protocol, gated reward, masking, objectives, rollout, resumable GRPO
│   ├── evolution/              # Pass@G stratification, dual anti-leakage guard, RFT pipeline
│   ├── eval/                   # Throughput benchmark & concurrent resumable API evaluation harness
│   └── utils/                  # Structured logging, seeding, run manifests, atomic JSONL
└── tests/
    ├── cpp/test_engine.cpp     # Standalone C++17 unit & concurrency tests
    ├── unit/                   # 21 unit tests (config, engine, GRPO math, masking, concurrency, protocol, rewards)
    └── integration/            # HTTP server parity/observability & 155k-passage E2E tests
```

## Implementation Status & Roadmap

- [x] Cross-platform C++17 engine (`D-gap` / `SIMD-BP128` / `Bitmap`, `AVX2+FMA` & `ARM NEON` `uint8` Filtered ANN, columnar filter postings, query-focused snippets, CRC32 `.psidx` snapshots, `-Wall -Wextra -Werror` clean)
- [x] Native `pip install -e .` compilation (`setup.py`), PEP 561 stubs (`_core.pyi`), and zero-error `mypy src tests` static typing across 38 files
- [x] Offline 5-stage attribution (`E1`–`E5` including Hop-1 bridge-entity truncation & hybrid replay)
- [x] Strict 3-action & 2-action XML protocol, smooth-gated verifiable reward, and dual anti-leakage RFT filter
- [x] Concurrent 429-resilient evaluation harness, FastAPI tracing & `/metrics/prometheus`, fused cross-entropy logprobs, and preemption-resumable LoRA-GRPO trainer
- [ ] Empirical GPU training curves on `Qwen2.5-3B-Instruct` with `multilingual-e5-small` corpus embeddings (see [docs/gpu_training.md](docs/gpu_training.md))
- [ ] Multi-dataset OOD evaluation baselines on 2WikiMultiHopQA and stratified 2/3/4-hop MuSiQue (note: single-turn `Any-support Hit@5` measures Hop-1 entry recall, whereas compositional bridge chains withhold intermediate entities from the surface question and require multi-turn `<search>` / `<read>`)

## License

Licensed under the [Apache License 2.0](LICENSE).
