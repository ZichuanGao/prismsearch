<div align="center">

# PrismSearch

**高吞吐 C++17 检索沙盒、可验证多跳 RLVR 与轨迹归因自进化框架。**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![C++17](https://img.shields.io/badge/C%2B%2B-17%20(AVX2%20%7C%20NEON%20%7C%20OpenMP)-00599C.svg)](src/prismsearch/engine/)
[![Typed: mypy](https://img.shields.io/badge/typed-mypy-2A6DB2.svg)](pyproject.toml)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)

[English](README.md) | 简体中文

</div>

---

PrismSearch 将独立自包含的 C++17 检索引擎与多轮可验证奖励强化学习（RLVR）训练栈结合在一起。正如棱镜将白光色散为不同波段，PrismSearch 在离线阶段将失败的多跳检索轨迹拆解为五个流水线级根因（`E1`–`E5`），帮助策略模型定位检索失效环节，在不引入外部强教师蒸馏的前提下打破 GRPO 在 `Pass@G = 0` 难题上的零方差停滞。

## 设计动机

基于常规 Python RAG 工具链搭建多轮 Search Agent RLVR 通常面临三个瓶颈：

1. **Rollout 环境吞吐受限。** 纯 Python BM25 在 3 万文档上约 5 QPS，导致 `G = 8` 组采样中环境检索成为主要耗时。PrismSearch 内置进程内 C++17 引擎，结合三路自适应倒排压缩、跨平台 SIMD `uint8` 向量打分（x86-64 `AVX2+FMA` / ARM64 `NEON`）、列式过滤倒排索引、`string_view` 命中窗口摘要与 OpenMP 批检索，旧版在 2 vCPU 上对 155,002 篇文档达到 **1,748.0 QPS**。
2. **多轮上下文膨胀与黑盒失败。** 4–5 轮交互直接拼接原文会快速撑爆上下文并掩盖真实失败原因。PrismSearch 在引擎层执行查询偏向抽取式摘要（历史基准中摘要比正文少 **50.7%** 的字节），为策略提供显式 `<read>` 聚焦精读动作，并对失败训练轨迹运行离线 5 阶段白盒归因（`E1`–`E5`）。
3. **GRPO 零方差死锁与奖励作弊。** 当困难多跳题的 `G` 条采样全错时，组内优势归零、策略无法获得有效梯度。PrismSearch 通过不含标准答案的引擎级现场诊断提示引导同基座模型自解锁，在入 RFT SFT 前执行 User 提示剥离与 `<think>` 口头泄漏正则拒收，并以平滑门控确定性复合奖励消除引用堆砌、参数记忆捷径和重复检索等刷分行为。

## 当前检索实现

[检索链路与参数说明](docs/search-ranking.md) 介绍分字段 BM25F、短语重排、哈希与外部向量的独立权重、中文命中窗口和排名解释。快照分别保存标题和正文的统计信息。加载旧格式快照时，引擎会在内存中重建字段索引。文中性能数据采集于引入分字段打分之前。

## 系统架构

```mermaid
flowchart TB
    subgraph Engine["C++17 检索引擎 (src/prismsearch/engine/)"]
        Codecs["自适应倒排压缩\nD-gap LEB128 / SIMD-BP128 / 64-bit Bitmap\n+ 列式年份/类别过滤倒排表"]
        Vec["跨平台 SIMD uint8 向量引擎\nAVX2+FMA / ARM NEON 代数折叠点积\n+ 选择率自适应路由 (Pre-Filter vs IVF)"]
        Sum["查询偏向抽取式摘要器\n按查询词权重选句\n+ UTF-8 边界安全截断"]
        Snap["CRC32 二进制快照 (.psidx)\n兼容旧格式快照"]
        Exp["离线 5 阶段归因 (E1..E5)\n含 Hop-1 桥接实体 E4 + Hybrid 回放"]
        Rank["标题与正文 BM25F 召回<br/>可选加权 RRF 融合"]
        Rerank["候选重排<br/>完整标题、短语与标题词覆盖率"]
        Codecs --> Rank
        Vec --> Rank
        Rank --> Rerank --> Sum
        Rerank -.按实际窗口回放.-> Exp
    end

    subgraph Env["环境抽象与协议 (env/ & rlvr/)"]
        Client["SearchEnvClient (支持上下文管理)\nInProcessClient (pybind11) | HttpClient (FastAPI)"]
        Proto["严格 XML 动作协议\n3-Action: search / read / answer(cite)\n2-Action: 基线消融"]
        Rew["门控可验证复合奖励\n中英 EM/F1 + 观测锚定引用 F1\n+ 重复精读与 Jaccard 预算惩罚"]
        Sum --> Client
        Snap --> Client
        Client --> Proto
        Proto --> Rew
    end

    subgraph Train["RLVR 与自进化 (rlvr/ & evolution/)"]
        GRPO["可断点续训 LoRA-GRPO 训练器\n左填充批生成 + 融合交叉熵对数概率\n累积前缀 Obs Token Masking\nClip-Higher [0.80, 1.28] + DAPO / Dr.GRPO 双归一化"]
        Curr["Pass@G 难度分层\nMastered / Frontier / Deadlocked"]
        Evo["纯自解锁与掩码 RFT\nUser 提示剥离 + CoT 泄漏拒收\n-> 活跃前沿课程"]
        Rew --> GRPO
        GRPO --> Curr
        Exp --> Curr
        Curr -->|Pass@G = 0| Evo
        Exp -->|E1..E5 现场诊断提示| Evo
        Evo --> GRPO
    end
```

### 离线失败归因与证据检查

答错或三动作模式下引用不合格时，引擎回放检索与精读记录。支撑文档缺失时优先报告数据问题。只有记录中可核对的文本齐全，才会将推理错误列为排查方向。

自进化把答对比例记为 `answer_pass_rate`。用于分组的 `pass_rate` 和 RFT 正例同时要求答对、格式有效，且引用恰好覆盖所有标注支撑文档。每篇只引用一次，均须在本条轨迹中出现。此规则假设支撑文档标注完整。部分命中仍可获得分级奖励，两动作基线保留原来的答案评分。旧记录中若有答对的轨迹缺少 `citations_valid`，整题转入 `needs_review` 核查。

| 根因编码 | 对应环节 | 判定条件 | 策略修正方向 |
| :--- | :--- | :--- | :--- |
| `E1_QUERY_MISS` | 召回层 | 标准支撑文档未进入 Deep-500 候选集 | 拆解多跳桥接实体或切换 `mode="hybrid"` |
| `E2_FILTER_CUT` | 过滤层 | 无过滤可召回，施加 `filter="..."` 后被淘汰 | 放宽或移除出错的过滤表达式 |
| `E3_RANK_CUTOFF` | 排序层 | 过滤后进入 Deep-500，但排名落在 `top_k` 之外 | 细化实体关键词或融合词法与向量召回 |
| `E4_COMPRESS_LOSS` | 摘要层 | 已进入 `top_k`，但搜索与精读片段合起来仍缺答案或桥接实体 | 对该 `doc_id` 调用 `<read>` 聚焦精读 |
| `E5_REASON_HALLUCINATION` | 疑似推理错误 | 每篇支撑文档均有可核对的文本，全部必要片段和答案均可见 | 核验推理所需的实体关系 |
| `UNGROUNDED_CITATIONS` | 引用 | 答案正确，但存在漏引、重复引用、未观察或无关引用 | 找全各跳证据，每篇支撑文档仅引用一次 |
| `NOT_IN_CORPUS` | 数据 | 至少一篇支撑文档未入库 | 核对语料范围与标注 ID |
| `INSUFFICIENT_EVIDENCE` | 证据 | 标注或可见文本不足以核验答案，且没有更明确的检索或截断失败 | 核对标注和实际返回的文本 |

两种数据与证据状态均不生成训练提示。分组后需要核查的题目单列在 `pass_at_g_analysis.json` 的 `needs_review` 中，跳过自解锁重试和下一轮课程导出。[归因和分组规则](docs/search-ranking.md#如何读诊断字段)

## 历史检索基准

以下数据均实测于 2 vCPU 云主机（Intel Xeon Gold 6148 @ 2.40 GHz，支持 AVX2/FMA/BMI2，3.6 GB RAM，Ubuntu 22.04，无 GPU），语料为 **155,002** 篇去重 HotpotQA 文档 + 中文时效过滤 OOD 文档。当时使用单字段 BM25，将标题拼接两次后与正文一同打分。

### 索引压缩与二进制快照冷启动（155,002 篇文档）

| 指标 | 实测结果 | 说明 |
| :--- | :--- | :--- |
| 全量新建索引 | `8.20 s` | 读取 `0.42 s` + 倒排压缩、列式过滤表与 IVF 建库 `7.78 s`（词表 268,578，倒排 698 万条） |
| 二进制快照冷加载（`.psidx`, 129.76 MB） | **`0.64 s`** | 冷启动提速 **12.7x**，含编译期 `constexpr` CRC32 校验 |
| 倒排文档编号压缩比 | **`2.73x`** | `26.63 MB -> 9.75 MB`（`107,836` D-gap、`10,748` SIMD-BP128、`10` Bitmap） |
| 向量标量量化（128 维） | **`-75.0%`** | `75.68 MB (FP32) -> 18.92 MB (uint8)` |

### 查询延迟与批处理吞吐（512 条 HotpotQA 验证集查询，155k 全量语料）

| 负载类型 | P50 延迟 | P99 延迟 | 吞吐（QPS） | 备注 |
| :--- | :---: | :---: | :---: | :--- |
| 单查 BM25 + 摘要 | `1.24 ms` | `3.01 ms` | — | Any-support Hit@5: `93.2%`，摘要相对正文减少 **50.7%** 的字节 |
| 单查 Hybrid + 摘要 | `3.46 ms` | `5.54 ms` | — | Any-support Hit@5: `86.3%`（默认无卡哈希向量，见下注） |
| OpenMP Batch-256（BM25 + 摘要） | — | — | **`1,748.0 QPS`** | 2 vCPU 批量检索 256 条查询总耗时 `146.4 ms` |
| OpenMP Batch-256（Hybrid + 摘要） | — | — | **`563.9 QPS`** | 2 vCPU 批量检索 256 条查询总耗时 `454.0 ms` |

### 同语料对比 Python `rank-bm25`（相同 30,000 篇文档，64 条查询）

| 引擎 | 建库耗时 | P50 延迟 | QPS | 相对加速 |
| :--- | :---: | :---: | :---: | :---: |
| Python `rank-bm25`（无摘要） | `1.96 s` | `192.91 ms` | `5.0` | `1.0x` |
| PrismSearch 单线程（含摘要） | `1.03 s` | `0.27 ms` | `3,192.9` | **`638.6x`** |
| PrismSearch OpenMP 双核（含摘要） | `1.03 s` | — | `6,365.5` | **`1,273.1x`** |

> 默认的 128 维词哈希向量只参与词法候选排序。若要使用语义召回，请用同一编码器生成文档向量和查询向量。将 `embeddings_npy` 指向文档矩阵，在 `mode="hybrid"` 下传入 `query_vec`。

## 安装与快速开始

环境要求：支持 C++17 的编译器（`g++` 或 `clang++`，自动探测 x86-64 `AVX2+FMA`、ARM64 `NEON` 与 `-fopenmp`）及 Python 3.10+。

```bash
# 1. 使用 uv 同步 Python 3.10 环境、开发依赖并原生编译 C++17 扩展
uv sync

# 2. 运行全套质量门禁（ruff + mypy src tests + 原生 C++17 单测 + pytest 单元测试）
make check
```

### 生成快照、启动 HTTP 沙盒与复现基准

```bash
# 根据当前本地语料生成二进制快照（.psidx）
make snapshot

# 启动 FastAPI 服务（/health /stats /metrics /metrics/prometheus /search /batch_search /read /explain）
make serve

# 在配置的语料上测试当前引擎
make bench
```

### Python 调用示例（进程内与远程 HTTP 统一接口）

`InProcessClient` 与 `HttpClient` 实现完全一致的上下文管理 `SearchEnvClient` 接口，并提供完整 PEP 561 静态类型标注（`py.typed` 与 `_core.pyi`）。修改 `configs/env.yaml` 中的 `server_url` 即可在零延迟进程内模式与远程共享检索服务之间切换：

```python
from prismsearch.config import EngineConfig, load_yaml_config
from prismsearch.env import build_env_client

cfg = load_yaml_config("configs/env.yaml", EngineConfig)
with build_env_client(cfg) as client:  # server_url 为空走 InProcessClient，非空走 HttpClient
    rsp = client.search("Shirley Temple Chief of Protocol", mode="bm25", top_k=5)
    for hit in rsp.hits:
        print(hit.doc_id, hit.title, round(hit.score, 3), hit.snippet[:80])
```

### CLI 子命令速查

| 命令 | 说明 |
| :--- | :--- |
| `prismsearch build-index --config configs/env.yaml` | 构建 C++17 索引（可选 `--embeddings-npy`）并持久化 `.psidx` 快照 |
| `prismsearch embed-corpus --model intfloat/multilingual-e5-small` | 离线编码语料为 float16 `.npy` 向量矩阵 |
| `prismsearch serve --config configs/env.yaml --port 8088` | 启动带请求追踪头、`/metrics` 与 `/metrics/prometheus` 观测的 FastAPI 沙盒 |
| `prismsearch bench --config configs/env.yaml` | 运行快照冷启动、批吞吐与 `rank-bm25` 对比基准 |
| `prismsearch eval --num-questions 100 --concurrency 8 --out-dir runs/eval_3act` | 多线程并发、429 指数退避重试、统计 Token 用量的断点续跑 API 评测 |
| `prismsearch train-grpo --config configs/grpo_3act.yaml` | 启动支持抢占恢复与周期验证集评测的单卡 LoRA-GRPO 训练 |
| `prismsearch evolve --config configs/self_evolution.yaml` | 执行 Pass@G 诊断、死锁自解锁、掩码 RFT 与活跃课程导出 |

## 配置规范与测试体系

`configs/` 下全部配置文件由 Pydantic 强类型校验（`extra="forbid"`），拼写错误在启动阶段即直接拦截：

- `configs/env.yaml` — 语料路径、`.psidx` 快照、向量与摘要默认参数
- `configs/grpo_3act.yaml` — 3-Action PrismSearch LoRA-GRPO 训练配置（含 `dev_qa` 周期评测与 `trainer_state.json` 断点续训）
- `configs/grpo_2act_baseline.yaml` — 2-Action 对照基线配置（`lambda_ev: 0.0`）
- `configs/self_evolution.yaml` — Pass@G 分层、自解锁尝试次数与掩码 RFT 超参

运行代码规范检查、静态类型检查与分层测试：

```bash
make check             # ruff 规范与格式检查 + mypy src tests + 原生 C++17 单测 + pytest tests/unit
make test-integration  # FastAPI HTTP 一致性/Prometheus/边界校验 + 155k 全量快照集成测试
make test-all          # 运行全部 C++、单元与集成测试
```

## 目录结构

```text
prismsearch/
├── configs/                    # Pydantic 强校验 YAML 实验配置
├── docs/gpu_training.md        # 单卡 RTX 4090 / A100 训练操作手册
├── setup.py                    # 跨平台 pybind11 C++17 扩展原生构建脚本
├── src/prismsearch/
│   ├── py.typed                # PEP 561 静态类型包标记
│   ├── cli.py                  # 统一 `prismsearch` CLI 入口
│   ├── config.py               # 泛型 Pydantic 配置加载器与 Schema
│   ├── engine/                 # 独立 C++17 检索与归因内核（-Werror 零告警）
│   │   ├── _core.pyi           # C++ pybind11 扩展完整静态类型存根
│   │   ├── tokenizer.hpp       # 零分配中英双语 string_view 分词、UTF-8 截断与编译期 CRC32
│   │   ├── posting_codec.hpp   # 三路自适应倒排编码（D-gap / SIMD-BP128 / 64-bit Bitmap）
│   │   ├── simd_vector.hpp     # AVX2+FMA / ARM NEON / 标量回退 uint8 点积与 IVF 聚类
│   │   ├── ranking.hpp         # 标题匹配、短语重排、加权 RRF 与排名明细
│   │   ├── summarizer.hpp      # 根据命中位置截取中英文摘要
│   │   ├── explain.hpp         # 离线 5 阶段失败归因器（E1..E5）
│   │   ├── search_env.hpp      # 列式过滤元数据、指令级隔离 OpenMP 批处理与 .psidx 快照
│   │   └── bindings.cpp        # 释放 GIL 的 pybind11 扩展（`prismsearch.engine._core`）
│   ├── env/                    # SearchEnvClient（InProcess / Http）与 FastAPI 沙盒（/metrics/prometheus）
│   ├── data/                   # HotpotQA + 中文 OOD 构建脚本与双语向量编码器
│   ├── rlvr/                   # XML 协议、门控奖励、累积前缀掩码、目标函数、Rollout 与断点续训 GRPO
│   ├── evolution/              # Pass@G 分层、双重防泄漏卫士与 RFT 自进化管线
│   ├── eval/                   # 吞吐基准与并发断点续跑 API 评测器
│   └── utils/                  # 结构化日志、确定性种子、运行清单与原子 JSONL I/O
└── tests/
    ├── cpp/test_engine.cpp     # 原生 C++17 单元与多线程并发测试
    ├── unit/                   # 21 条单元测试（配置、引擎、GRPO 数学、掩码、并发容错、协议、奖励）
    └── integration/            # HTTP 服务端一致性/可观测性与 155k 语料端到端测试
```

## 当前进展与路线图

- [x] 跨平台 C++17 引擎（三路自适应倒排编码、`AVX2+FMA` 与 `ARM NEON` `uint8` 过滤向量检索、列式过滤倒排表、命中窗口摘要、编译期 CRC32 `.psidx` 快照、`-Wall -Wextra -Werror` 零告警）
- [x] `pip install -e .` 原生编译集成（`setup.py`）、PEP 561 类型存根（`_core.pyi`）及全仓 38 个文件 `mypy` 零错误门禁
- [x] 离线 5 阶段归因（`E1`–`E5`，含 Hop-1 桥接实体截断检测与 Hybrid 回放）
- [x] 3-Action / 2-Action XML 协议、平滑门控可验证奖励与双重防泄漏 RFT 清洗
- [x] 多线程 429 容错 API 评测器、FastAPI 追踪与 `/metrics/prometheus`、融合交叉熵显存优化及支持抢占断点续训的 LoRA-GRPO 训练器
- [ ] 基于 `Qwen2.5-3B-Instruct` 与 `multilingual-e5-small` 的单卡 GPU 实训曲线（参见 [docs/gpu_training.md](docs/gpu_training.md)）
- [ ] 扩展多跳 OOD 评测基线（2WikiMultiHopQA 与 2/3/4 跳分层抽样的 MuSiQue；注：单轮 `Any-support Hit@5` 衡量首跳入口召回，而隐去中间桥接实体的组合多跳题需通过多轮 `<search>` / `<read>` 逐步补齐证据）

## 开源协议

本项目基于 [Apache License 2.0](LICENSE) 协议开源。
