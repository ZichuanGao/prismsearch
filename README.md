<div align="center">

# PrismSearch

### Zero-Bubble C++17 Search Sandbox, Verifiable Multi-Hop RLVR, and White-Box Trajectory Self-Evolution for Deep Research Agents

[![CI](https://github.com/ZichuanGao/prismsearch/actions/workflows/ci.yml/badge.svg)](https://github.com/ZichuanGao/prismsearch/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![C++17 Kernel](https://img.shields.io/badge/C%2B%2B17-AVX2%20%7C%20NEON%20%7C%20OpenMP-00599C?logo=cplusplus&logoColor=white)](src/prismsearch/engine/)
[![RLVR](https://img.shields.io/badge/RLVR-DAPO%20%26%20Dr.GRPO-7B2CBF)](src/prismsearch/rlvr/)
[![Rollout](https://img.shields.io/badge/vLLM-Online%20LoRA%20Sync-00A67E)](src/prismsearch/rlvr/modeling.py)
[![Typed](https://img.shields.io/badge/mypy-strict%20100%25-2A6DB2)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache%202.0-2EA44F)](LICENSE)

[**Why PrismSearch**](#why-prismsearch) · [**Architecture**](#systemalgorithm-co-design-architecture) · [**Core Pillars**](#core-technical-pillars) · [**Benchmarks**](#benchmarks--dataset-suite) · [**Quickstart**](#quickstart) · [**RLVR & Self-Evolution**](#end-to-end-rlvr--self-evolution) · [**Sim-to-Real Web**](#sim-to-real-live-web-transfer)

</div>

---

**PrismSearch** is a full-stack **System–Algorithm Co-Design** framework for training and evaluating multi-turn Search and Deep Research Agents via **Reinforcement Learning with Verifiable Rewards (RLVR)**.

Scaling group-based RL (such as GRPO/DAPO) from static math/code problems to multi-hop tool-integrated search runs into three fundamental walls: **(1) the Rollout Environment Bubble**, where high-throughput GPUs sit idle waiting on rate-limited web APIs or slow Python retrievers; **(2) Context Bloat & Black-Box Failures**, where raw passage concatenation overflows context budgets while hiding *where* retrieval failed; and **(3) Zero-Variance Deadlock (`Pass@G = 0`)**, where all $G$ sampled trajectories fail on hard compositional queries, collapsing group-relative advantages to zero.

Just as an optical prism refracts white light into distinct wavelengths, **PrismSearch** pairs a dependency-free, sub-millisecond **in-process C++17 hybrid search engine** with an **offline 5-stage white-box trajectory attribution engine (`E1`–`E5`)**. Failed multi-turn rollouts are deterministically decomposed into actionable retrieval diagnostics—unlocking **teacher-free self-evolution** without external frontier-model distillation, before transferring zero-shot to live Web Search APIs.

---

## Key Highlights

- **Zero-Bubble In-Process C++17 Hybrid Engine** — Adaptive 3-way inverted index compression (`D-gap` / `SIMD-BP128` / `64-bit Bitmap`, **2.75×** ratio), algebraically folded `uint8` SIMD vector scoring (`AVX2+FMA` on x86-64, `NEON` on ARM64, **-75%** vector RAM), selectivity-aware metadata routing, `Lucene CombinedFieldQuery`-style **BM25F** + weighted **RRF** + phased phrase/title reranking, and `PRISM003` CRC32 binary snapshots (**0.71 s** cold load across **168,728** passages; **525.6×** faster than Python `rank-bm25` on 2 vCPUs).
- **Realistic SERP-to-Read Hierarchy (`-73.1%` Context Bloat)** — Separates `<search>` (compact `1-sentence / 22-word` IDF-biased SERP index pointers) from `<read doc_id="...">` (`120-word` IDF-focused deep reading), teaching generalizable multi-step browsing rather than single-shot passage dumping.
- **On-Policy `vLLM` Runtime LoRA Hot-Sync & Dual RLVR Objectives** — Hot-reloads updated PEFT LoRA adapters into a co-resident `vLLM` engine after every optimizer step (**5–8×** faster rollouts), paired with ChatML/Qwen cumulative-prefix observation masking, fused cross-entropy log-probabilities, asymmetric **Clip-Higher** `[0.80, 1.28]`, and selectable **DAPO Token-Level** vs. **Dr.GRPO Unbiased Constant-Denominator** objectives.
- **White-Box `E1`–`E5` Attribution & Quadruple-Guarded Self-Evolution** — Replays failed trajectories against online candidate windows and Deep-500 pools to diagnose query misses (`E1`), filter cuts (`E2`), rank cutoffs (`E3`), bridge/answer snippet truncations (`E4`), and reasoning errors (`E5`), unlocking `Pass@G = 0` deadlocks under four strict anti-leakage and causal-provenance invariants.
- **Zero-Shot Sim-to-Real Live Web Transfer** — Unified `SearchEnvClient` switches seamlessly from in-process C++17 (`server_url: ""`) or FastAPI/Prometheus (`http://...`) to live Google/Web search (`serper://google`, `tavily://search`) backed by C++17 focused webpage extraction.

---

## Why PrismSearch?

| Axis | Live Web Search APIs<br>*(Serper / Tavily / Bing)* | Python Offline RAG<br>*(`rank-bm25` / Black-Box ANN)* | LLM Search Simulators<br>*(ZeroSearch-style)* | **PrismSearch**<br>*(C++17 White-Box + Sim-to-Real)* |
| :--- | :--- | :--- | :--- | :--- |
| **Rollout Latency & GPU Bubble** | High (`300–1,500 ms` + HTTP throttling) | Severe (`~200 ms` / `~5 QPS` in Python BM25) | Medium (requires auxiliary GPU LLM inference) | **Sub-ms to `1.8 ms` P50 (`1,080–2,500 QPS` in-process, `<1%` bubble)** |
| **Marginal Cost at $10^7$ Queries** | Prohibitive (`$5,000–$50,000`) | Zero | Extra GPU memory & FLOPs | **Zero (runs in ~150 MB CPU RAM)** |
| **Environment Stationarity** | Non-stationary (index drift, rate limits, 403s) | Deterministic | Parametric hallucination drift | **100% Deterministic & CRC32-verifiable** |
| **Browsing Action Granularity** | SERP snippet + URL page fetch | Usually flat chunk dump (2-Action) | Flat synthetic passage | **3-Action (`<search>` BM25/Hybrid/Filter + `<read>` + grounded `<answer cite>`)** |
| **`Pass@G = 0` Failure Attribution** | Opaque black box | Opaque Top-$K$ black box | None | **Deterministic 5-stage white-box replay (`E1`–`E5` + data hygiene isolation)** |
| **Deployment Generalization** | Native live web | Static corpus only | Requires domain transfer | **Local RLVR training $\rightarrow$ 1-line config switch to Live Web (`serper://` / `tavily://`)** |

---

## System–Algorithm Co-Design Architecture

```mermaid
flowchart TB
    subgraph Kernel["1. In-Process C++17 Search & Attribution Kernel (prismsearch.engine._core)"]
        Tok["Unicode Diacritic, Fullwidth & CJK Entity Folding\nZero-Allocation string_view Bilingual Tokenizer"]
        Idx["3-Way Adaptive Inverted Codecs (2.75x)\nD-gap Varint | SSE2 SIMD-BP128 | 64-bit Bitmap\n+ Columnar Year/Category Filter Postings"]
        Vec["SIMD uint8 Quantized Vector Engine (-75% RAM)\nAVX2+FMA & ARM NEON Algebraic Dot Product\n+ Selectivity Router (Exact Pre-Filter vs. IVF)"]
        Rank["Field-Aware BM25F + Weighted RRF Fusion\n+ Phased Exact-Title, Phrase & IDF Coverage Reranker"]
        Sum["IDF-Weighted Focus Summarizer\nSERP 1x22w (-73.1% chars) | Focused ReadDoc 120w"]
        Exp["White-Box 5-Stage Trajectory Attribution (E1..E5)\nOnline Window vs. Deep-500 Replay + Bridge Span Audit"]
        Tok --> Idx
        Tok --> Vec
        Idx --> Rank
        Vec --> Rank
        Rank --> Sum
        Rank -.Exact Window Replay.-> Exp
    end

    subgraph Protocol["2. Agentic Protocol & Anti-Hacking Environment (env/ & rlvr/)"]
        Env["Transport-Agnostic SearchEnvClient\nInProcess (pybind11 GIL-free) | FastAPI (/metrics/prometheus) | LiveWeb (Serper/Tavily)"]
        XML["Strict 3-Action XML Protocol\nsearch(mode, filter) | read(doc_id) | answer(cite)\n+ Per-Trajectory Read Provenance & Penultimate-Turn Notice"]
        Rew["Answer-Gated Verifiable Composite Reward\nBilingual EM/F1 + Grounded Citation F1\n+ Jaccard Redundancy & Context Budget Penalties"]
        Sum --> Env --> XML --> Rew
    end

    subgraph RL["3. Online LoRA-GRPO & Teacher-Free Self-Evolution (rlvr/ & evolution/)"]
        VLLM["Co-Resident vLLM Runtime LoRA Hot-Sync\nStep-Level /load_lora_adapter Refresh"]
        GRPO["Resumable Micro-Batched LoRA-GRPO\nChatML Cumulative-Prefix Observation Masking\nClip-Higher [0.80, 1.28] + DAPO / Dr.GRPO Objectives"]
        Strat["Pass@G Difficulty Stratification\nMastered | Frontier | Deadlocked | Needs Review"]
        Unlock["Quadruple-Guarded Self-Unlock & Masked RFT\n3-Way Unlock Ablation -> Hint Strip & CoT Leak Guard\n-> Visible Provenance Audit -> Active Frontier Curriculum"]
        Rew --> GRPO
        VLLM <-->|"LoRA Hot-Sync"| GRPO
        GRPO --> Strat
        Exp --> Strat
        Strat -->|"Pass@G = 0 + E1..E5 Hint"| Unlock
        Unlock -->|"Round-2 Policy & Curriculum"| GRPO
    end
```

---

## Core Technical Pillars

### 1. Dependency-Free C++17 Hybrid Retrieval Kernel

Implemented entirely in header-clean C++17 (`src/prismsearch/engine/`, `-Wall -Wextra -Werror`) and exposed via GIL-releasing `pybind11` bindings with complete PEP 561 type stubs (`_core.pyi`):

- **3-Way Adaptive Posting Compression (`posting_codec.hpp`)**: Dynamically partitions posting lists by length and density into **Delta-Gap LEB128 Varint** ($df < 64$), **128-Block Bit-Packing with SSE2 SIMD Prefix-Sum Decoding (`SIMD-BP128`)** ($df \ge 128$), or **64-bit Dense Bitmaps** ($\text{density} > 0.125$).
- **Algebraic `uint8` SIMD Vector Scoring (`simd_vector.hpp`)**: Maps L2-normalized embeddings into `uint8` $[0, 255]$ (-75% memory) and algebraically folds scale/zero-point offsets out of the inner loop:

$$\mathbf{q} \cdot \hat{\mathbf{d}} = \sum_{j=1}^{D} \left(\frac{2}{255} q_j\right) u_j - \sum_{j=1}^{D} q_j$$

  computed via 16-wide `AVX2+FMA` (`_mm256_cvtepu8_epi32` + `_mm256_fmadd_ps`), `ARM NEON` (`vfmaq_f32`), or 4-way unrolled scalar fallback, coupled with a selectivity-aware router (`prefilter` exact scan when filter selectivity $\le 2\%$ vs. `ivf_filter`).
- **Field-Aware `BM25F`, Weighted `RRF` & Phased Reranking (`ranking.hpp`)**: Shares a unified posting stream across title ($b_{\text{title}} = 0.30, w_{\text{title}} = 2.0$) and body ($b_{\text{body}} = 0.75$) frequencies *prior* to BM25 saturation ($k_1 = 1.2$), fuses external dense or lexical-guarded hash vectors via weighted Reciprocal Rank Fusion, and rescales the top $\max(30, 4K)$ candidates using exact-title, quoted/CJK-book-title phrase boundaries (`"..."`, `《...》`, `「...」`), and IDF-weighted title term coverage. See [`docs/search-ranking.md`](docs/search-ranking.md) for full scoring equations.

### 2. Multi-Turn RLVR, Anti-Reward-Hacking & Dual Policy Objectives

Each rollout turn enforces `<think>...</think>` reasoning followed by a single structured XML action (`<search mode="bm25|hybrid" filter="...">`, `<read doc_id="...">`, or `<answer cite="...">`), isolated from `<think>` prose mentions so chain-of-thought reflections on prior tags never corrupt action parsing:

- **Smooth Answer-Gated Verifiable Reward (`rewards.py`)**: Prevents citation stuffing, unseen `doc_id` fabrication, and degenerate redundant queries:

$$R(\tau) = R_{\text{fmt}}(\tau) + R_{\text{ans}}(\tau) + \lambda_{\text{ev}} \cdot \text{F1}_{\text{cite}}(\tau)\,\bigl(0.25 + 0.75\, R_{\text{ans}}(\tau)\bigr) - \lambda_{\text{cost}} \cdot \min\bigl(1.0,\; C_{\text{turn}} + C_{\text{dup}} + C_{\text{chars}} + C_{\text{unobs}}\bigr)$$

  where $R_{\text{ans}} = 0.6\,\text{EM} + 0.4\,\text{F1}$, $\text{F1}_{\text{cite}}$ credits only `doc_ids` grounded in the current trajectory's `<obs>` blocks, and a zero-budget penultimate-turn synthesis reminder prevents fixed-horizon truncation cliffs.
- **Selectable `DAPO` & `Dr.GRPO` Objectives (`objectives.py`, `grpo.py`)**: Combines ChatML/Qwen cumulative-prefix observation masking (`loss_mask = 0` on prompts and `<tool_response>` blocks), fused `-F.cross_entropy` token log-probabilities (saving ~1.8 GB activation VRAM on 152k-vocab models), asymmetric **Clip-Higher** $[0.80, 1.28]$, non-negative Schulman KL regularization, and a configurable normalization switch (`--loss-norm`):
  - `dapo_token` *(default)*: Group-standardized advantages $(R_i - \mu_R) / (\sigma_R + \epsilon)$ normalized by total active group output tokens $\sum_{i=1}^G |o_i|$.
  - `dr_grpo`: Unbiased mean-centered advantages $(R_i - \mu_R)$ normalized by constant budget $G \cdot L_{\max}$ to eliminate length and question-difficulty scaling biases.

### 3. White-Box `E1`–`E5` Attribution & Teacher-Free Self-Evolution

When a trajectory fails (`EM < 1.0` or incomplete grounded citations in 3-action mode), C++ `ExplainTrajectory` (`explain.hpp`) replays every step with and without metadata filters across both the online candidate window and a Deep-500 diagnostic pool:

| Code | Pipeline Stage | Deterministic Detection Rule | Actionable Strategy Remedy |
| :--- | :--- | :--- | :--- |
| `E1_QUERY_MISS` | Recall | Supporting document absent from unfiltered Deep-500 pool | Decompose bridge entity hops; drop filler words or switch to `mode="hybrid"` |
| `E2_FILTER_CUT` | Metadata Filter | Recalled without filter, eliminated after applying `filter="..."` | Relax or remove the offending temporal/category filter expression |
| `E3_RANK_CUTOFF` | Ranking | Recalled in filtered Deep-500, ranked outside online `top_k` | Tighten high-IDF entity keywords or fuse lexical + dense retrieval |
| `E4_COMPRESS_LOSS` | Summarization | Returned in `top_k`, but observed SERP/read text omits bridge entity or answer span | Invoke `<read doc_id="...">` with focused keywords before hopping/answering |
| `E5_REASON_HALLUCINATION` | Reasoning | Every required bridge and answer span is visible in `<obs>`, yet final answer is wrong | Cross-check multi-hop entity relations across visible evidence |
| `UNGROUNDED_CITATIONS` | Grounding | Answer matches gold `EM = 1.0`, but citations are missing, duplicated, unseen, or incomplete | Retrieve evidence for every hop and cite each supporting `doc_id` once |
| `NOT_IN_CORPUS` / `INSUFFICIENT_EVIDENCE` | Data Hygiene | Gold document missing from index, or boolean/non-literal span cannot be audited | Held out in `needs_review` (zero hint generated; excluded from retry & curriculum) |

To prevent reward hacking during offline self-unlock (`evolution/pipeline.py`), trajectories must pass **four sequential invariants** before entering Masked RFT:
1. **ID-Free Diagnostic Hints**: `E4` hints prescribe the *browsing strategy* without revealing any `gold_doc_id` or answer string.
2. **Per-Trajectory Runtime `<read>` Authorization**: `can_execute_action` blocks any `<read doc_id="X">` unless `X` was returned by an earlier `<search>` in the *same* rollout conversation.
3. **Prompt Hint Stripping & Bilingual CoT Leak Rejection**: `strip_diagnostic_hint_for_rft` removes `[Offline Diagnostic Hint]` from user turns and rejects any trajectory whose `<think>` or `<answer>` references hints in English or Chinese.
4. **Post-Strip Provenance & Complete Citation Audit**: `RolloutRecord.has_search_provenance` re-verifies that every `<read>` and final `cite="..."` maps to a visible hit line in the cleaned conversation and covers all labeled supporting documents (`has_complete_citations`).

---

## Benchmarks & Dataset Suite

All engine benchmarks below are **reproducible via `make bench`** and were measured on a **2-vCPU cloud VM** (Intel Xeon Gold 6148 @ 2.40 GHz, `AVX2+FMA+BMI2`, 3.6 GiB RAM, no GPU) over the unified **168,728-passage** bilingual corpus (`289,239` vocabulary terms, `7,671,594` postings) using `PRISM003` field-aware `BM25F`, phased phrase/title reranking, and `1×22w` SERP summarization.

### 1. Index Compression & Binary Snapshot Cold-Start (`168,728` Passages)

| Metric | Measured Result | Technical Breakdown |
| :--- | :---: | :--- |
| Full Index Build from JSONL | `9.80 s` | `0.47 s` ingest + `9.33 s` bilingual tokenization, codecs, columnar filters & IVF clustering |
| `.psidx` Binary Snapshot Cold Load (`148.60 MB`) | **`0.71 s`** | **`13.8×` faster cold start** with compile-time `constexpr` CRC32 integrity verification |
| Adaptive Posting List Compression | **`2.75×`** | `29.26 MB` raw $\rightarrow$ `10.66 MB` (`115,774` D-gap, `11,388` SIMD-BP128, `130` Bitmap) |
| Vector Scalar Quantization (`FP32` $\rightarrow$ `uint8`) | **`-75.0%`** | `82.39 MB` $\rightarrow$ `20.60 MB` (128d hash) / `~61.8 MB` (384d `multilingual-e5-small`) |

### 2. Query Latency, Batch Throughput & Context Compression (`512` Validation Queries, `168,728` Passages)

| Workload (2 vCPUs, In-Process) | P50 Latency | P99 Latency | Batch-256 Throughput | Retrieval & Compression Notes |
| :--- | :---: | :---: | :---: | :--- |
| `BM25F` + Phased Rerank + SERP Summary | **`1.84 ms`** | `4.18 ms` | **`1,079.9 QPS`** | Hop-1 Hit@5: **`93.4%`**; SERP snippets cut raw passage bytes by **`-73.1%`** |
| `Hybrid RRF` + Phased Rerank + SERP Summary | **`4.29 ms`** | `6.77 ms` | **`431.1 QPS`** | Hop-1 Hit@5: **`92.4%`** (default zero-GPU hash vectors; supports external dense `.npy`) |

### 3. Head-to-Head Parity vs. Python `rank-bm25` (`30,000` Passages, `64` Queries, 2 vCPUs)

| Engine | Index Build | P50 Latency | Throughput (QPS) | Relative Speedup |
| :--- | :---: | :---: | :---: | :---: |
| Python `rank-bm25` *(scoring only, no summary)* | `1.94 s` | `199.89 ms` | `4.8` | `1.0×` |
| **PrismSearch 1-Thread** *(BM25F + rerank + summary)* | **`1.25 s`** | **`0.71 ms`** | **`1,320.7`** | **`277.7×`** |
| **PrismSearch 2-Thread OpenMP** *(BM25F + rerank + summary)* | **`1.25 s`** | — | **`2,500.0`** | **`525.6×`** |

### 4. Zero-Overlap Multi-Benchmark Training & OOD Evaluation Suite

`prismsearch prepare-data` builds a deduplicated **168,728-passage** bilingual corpus and zero-overlap splits designed to stress multi-hop decomposition, SERP-to-`<read>` extraction, cross-dataset compositional generalization, and temporal/category metadata filtering:

| Split | File | Queries | Domain & Evaluation Role | Key Diagnostic Property |
| :--- | :--- | :---: | :--- | :--- |
| **Train (ID)** | `train_qa.jsonl` | `12,000` | HotpotQA multi-hop training pool (~15% temporal/category scope-enriched) | Zero question overlap with all dev/test/OOD splits |
| **Dev / Test (ID)** | `dev_qa.jsonl` / `test_qa.jsonl` | `1,000` / `1,000` | Held-out HotpotQA validation & final in-distribution test | **`31.0%`** 1-turn `E4` snippet truncation rate (drives `<read>` policy learning) |
| **2Wiki (OOD)** | `ood_2wiki_qa.jsonl` | `500` | Held-out 2WikiMultiHopQA (`compositional`, `inference`, `bridge_comparison`) | **`28.0%`** 1-turn `E4` rate; tests relational chain synthesis |
| **MuSiQue (OOD)** | `ood_musique_qa.jsonl` | `500` | Deterministically stratified & interleaved **2-hop / 3-hop / 4-hop** MuSiQue-Ans | 1-turn `All-Gold@5` drops from `13.0%` (2-hop) to `3.1%` (3-hop) and **`0.0%`** (4-hop) |
| **ZH-Filter (OOD)** | `zh_ood_qa.jsonl` | `76` (`304` ZH docs) | Causal 2–3 hop Chinese encyclopedic QA with multi-year sibling distractors | Temporal/category `filter` boosts Hop-1 `Hit@1` from **`64.5%` $\rightarrow$ `97.4%`** (`Hit@5`: **`100.0%`**) |

---

## Quickstart

### 1. Installation & Quality Gate Verification

Requires a C++17 compiler (`g++` or `clang++`; auto-detects `AVX2+FMA`, `ARM NEON`, and `-fopenmp`) and Python 3.10+.

```bash
# Sync Python 3.10 environment, compile C++17 pybind11 extension, and install CLI
uv sync --extra dev

# Run ruff lint/format + strict mypy (60 files) + native C++17 tests + 108 Python unit tests
make check
```

### 2. Build Corpus Snapshot, Benchmark, or Serve FastAPI Sandbox

```bash
# Build 168.7k deduplicated passages + QA splits (if starting from raw parquets) and write .psidx snapshot
prismsearch prepare-data
make snapshot

# Reproduce cold-start, latency, context-compression, and rank-bm25 parity benchmarks
make bench

# Optional: launch FastAPI rollout server (/health /stats /metrics /metrics/prometheus /search /batch_search /read /explain)
make serve
```

### 3. Unified Python SDK (`InProcessClient` | `HttpClient` | `LiveWebSearchClient`)

```python
from prismsearch.config import EngineConfig, load_yaml_config
from prismsearch.env import build_env_client

# server_url="" -> zero-IPC InProcessClient (C++17)
# server_url="http://127.0.0.1:8088" -> remote FastAPI HttpClient
# server_url="serper://google" or "tavily://search" -> Sim-to-Real LiveWebSearchClient
cfg = load_yaml_config("configs/env.yaml", EngineConfig)

with build_env_client(cfg) as env:
    sr = env.search('"Shirley Temple" diplomat', mode="hybrid", top_k=5)
    for hit in sr.hits:
        print(f"{hit.doc_id} | {hit.title} (score={hit.score:.3f}): {hit.snippet}")

    # Deep-read a specific hit with corpus-IDF-weighted focus window extraction
    doc = env.read_doc(sr.hits[0].doc_id, focus_query="Chief of Protocol appointment year", max_words=120)
    print(doc.content)
```

---

## End-to-End RLVR & Self-Evolution

For single-GPU (`RTX 4090 24GB`, `vGPU-32GB`, `L20 48GB`, or `A100/A800`) turnkey execution—including automatic data-disk symlinking, `intfloat/multilingual-e5-small` dense corpus encoding, co-resident `vLLM` server lifecycle management, 8-row baseline/RLVR/self-evolution evaluation across all 4 benchmarks, and Markdown table generation—see **[`docs/gpu_training.md`](docs/gpu_training.md)**:

```bash
# 1. One-shot GPU environment setup, 384d bilingual dense embedding, and hybrid .psidx build
bash scripts/autodl_setup.sh

# 2. Run full baseline + Warmup SFT + 2-Act Search-R1 GRPO + 3-Act PrismSearch GRPO + E1-E5 Self-Evolution suite
bash scripts/run_autodl_experiments.sh

# 3. Render publication-ready Markdown evaluation & deadlock-unlock ablation tables
python scripts/summarize_results.py
```

### Individual CLI Workflow

| Command | Purpose |
| :--- | :--- |
| `prismsearch prepare-data` | Construct deduplicated `168.7k` bilingual corpus and zero-overlap ID + 3 OOD QA splits |
| `prismsearch embed-corpus --model intfloat/multilingual-e5-small` | Encode corpus passages into L2-normalized `float16` `.npy` embeddings (~60 s on 1 GPU) |
| `prismsearch build-index --config configs/env.yaml` | Build C++17 index (with optional `--embeddings-npy`) and persist CRC32 `.psidx` snapshot |
| `prismsearch warmup-sft --config configs/warmup_sft.yaml` | Run diversity-guided rejection sampling and Masked SFT baseline / cold-start training |
| `prismsearch train-grpo --config configs/grpo_3act.yaml` | Train multi-turn LoRA-GRPO (`--loss-norm dapo_token\|dr_grpo`, optional `--rollout-api-base` for live `vLLM` LoRA sync) |
| `prismsearch evolve --config configs/self_evolution.yaml` | Run `Pass@G` attribution, **3-way controlled deadlock unlock ablation**, quadruple-guarded Masked RFT, and active curriculum export |
| `prismsearch eval --eval-mode {3act,2act,single-rag,direct-cot}` | Concurrent, 429-resilient, manifest-fingerprinted evaluation across any OpenAI-compatible or `vLLM` endpoint |
| `prismsearch bench --config configs/env.yaml` | Run snapshot cold-start, OpenMP batch QPS, context compression, and `rank-bm25` parity benchmarks |

---

## Sim-to-Real Live Web Transfer

Because PrismSearch trains agents on compact `1×22w` SERP snippets paired with explicit `<read doc_id="...">` focused extraction, a policy trained entirely inside the deterministic local C++17 sandbox transfers zero-shot to the live web without changing a single prompt or parser rule:

```python
from prismsearch.config import EngineConfig
from prismsearch.eval.pilot import run_api_pilot

# Requires SERPER_API_KEY (or TAVILY_API_KEY for server_url="tavily://search")
# Live webpages fetched on <read> are processed in-memory by PrismSearch's C++17 IDF focus-window extractor
web_cfg = EngineConfig(server_url="serper://google", top_k=5, summary_sents=1, summary_words=22)
summary = run_api_pilot(
    engine_cfg=web_cfg,
    qa_path="data/processed/ood_musique_qa.jsonl",
    out_dir="runs/sim2real_live_web",
    num_questions=100,
    max_turns=7,
    eval_mode="3act",
)
print(summary)
```

---

## Repository Structure

```text
prismsearch/
├── configs/                        # Strict Pydantic-validated YAML experiment configs (extra="forbid")
├── docs/
│   ├── gpu_training.md             # Single-GPU / AutoDL turnkey RLVR & self-evolution playbook
│   └── search-ranking.md           # Field-aware BM25F, RRF fusion, phased reranking & diagnostics spec
├── scripts/
│   ├── autodl_setup.sh             # One-command GPU setup, dense corpus encoding & hybrid snapshot build
│   ├── run_autodl_experiments.sh   # Co-resident vLLM LoRA hot-sync training & 4-split evaluation suite
│   └── summarize_results.py        # Markdown table generator for main results & unlock ablations
├── setup.py                        # Cross-platform pybind11 C++17 builder (AVX2/FMA, NEON, OpenMP)
├── src/prismsearch/
│   ├── cli.py                      # Unified `prismsearch` CLI entry point
│   ├── config.py                   # Strict Pydantic v2 schemas for engine, reward, SFT, GRPO & evolution
│   ├── engine/                     # Dependency-free C++17 retrieval & white-box attribution kernel
│   │   ├── tokenizer.hpp           # Unicode diacritic/fullwidth/CJK folding, UTF-8 guards & constexpr CRC32
│   │   ├── posting_codec.hpp       # 3-way adaptive inverted codecs (D-gap / SSE2 SIMD-BP128 / 64-bit Bitmap)
│   │   ├── simd_vector.hpp         # AVX2+FMA / ARM NEON uint8 dot product & IVF clustering
│   │   ├── ranking.hpp             # BM25F field scoring, weighted RRF & phased phrase/title reranking
│   │   ├── summarizer.hpp          # Zero-allocation IDF-weighted SERP & focused <read> window extractor
│   │   ├── explain.hpp             # 5-stage offline trajectory attribution replay (E1..E5)
│   │   ├── search_env.hpp          # Columnar metadata filters, GIL-safe OpenMP batching & PRISM003 snapshots
│   │   ├── bindings.cpp            # GIL-releasing pybind11 bindings (`prismsearch.engine._core`)
│   │   └── _core.pyi               # Complete PEP 561 static type stub for C++ bindings
│   ├── env/                        # SearchEnvClient (InProcess / FastAPI Prometheus / LiveWeb Serper & Tavily)
│   ├── data/                       # Multi-benchmark corpus builder (HotpotQA, 2Wiki, MuSiQue, ZH) & e5 encoder
│   ├── rlvr/                       # XML protocol, gated rewards, ChatML masking, DAPO/Dr.GRPO, Warmup SFT & GRPO
│   ├── evolution/                  # Pass@G stratification, 3-way unlock ablation, anti-leakage RFT & curriculum
│   ├── eval/                       # Engine throughput benchmark & concurrent multi-mode API evaluation harness
│   └── utils/                      # Structured logging, deterministic seeding & credential-redacted manifests
└── tests/
    ├── cpp/test_engine.cpp         # Native C++17 unit & multi-threaded concurrency suite (-Werror)
    ├── unit/                       # 108 unit tests (codecs, ranking, Unicode, masking, RL math, provenance, web)
    └── integration/                # FastAPI HTTP/Prometheus parity & 168.7k full-corpus end-to-end tests
```

## Verification & Testing

Every configuration file is validated via strict Pydantic v2 schemas (`extra="forbid"`), and all 60 Python modules + C++17 headers are gated by automated checks:

```bash
make check             # ruff lint/format + strict mypy (src, tests, scripts) + C++17 tests + 108 unit tests
make test-integration  # FastAPI HTTP/Prometheus parity + 168,728-passage snapshot & evolution integration suite
make test-all          # Full native C++17, unit, and integration test matrix (118 tests total)
```

## Citation

If you find PrismSearch useful in your research or engineering systems, please cite:

```bibtex
@software{gao2027prismsearch,
  author       = {Gao, Zichuan},
  title        = {PrismSearch: Zero-Bubble C++17 Search Sandbox, Verifiable Multi-Hop RLVR, and White-Box Trajectory Self-Evolution},
  year         = {2027},
  url          = {https://github.com/ZichuanGao/prismsearch}
}
```

## License

Released under the [Apache License 2.0](LICENSE).
