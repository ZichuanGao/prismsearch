<div align="center">

# PrismSearch

**高吞吐 C++17 检索沙盒、可验证多跳 RLVR 与轨迹归因自进化框架。**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![C++17](https://img.shields.io/badge/C%2B%2B-17%20(AVX2%2FOpenMP)-00599C.svg)](src/prismsearch/engine/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](pyproject.toml)

[English](README.md) | 简体中文

</div>

---

PrismSearch 将独立自包含的 C++17 检索引擎与多轮可验证奖励强化学习（RLVR）训练栈结合在一起。正如棱镜将白光色散为不同波段，PrismSearch 在离线阶段将失败的多跳检索轨迹拆解为五个流水线级根因（`E1`–`E5`），帮助策略模型定位检索失效环节，在不引入外部强教师蒸馏的前提下打破 GRPO 在 `Pass@G = 0` 难题上的零方差停滞。

## 设计动机

基于常规 Python RAG 工具链搭建多轮 Search Agent RLVR 通常面临三个瓶颈：

1. **Rollout 环境吞吐受限。** 纯 Python BM25 在 3 万文档上约 5 QPS，导致 `G = 8` 组采样中环境检索成为主要耗时。PrismSearch 内置进程内 C++17 引擎，结合三路自适应倒排压缩、AVX2+FMA `uint8` 向量打分与 OpenMP 批检索，在 2 vCPU 上对 155,002 篇文档达到 **1,518.7 QPS**。
2. **多轮上下文膨胀与黑盒失败。** 4–5 轮交互直接拼接原文会快速撑爆上下文并掩盖真实失败原因。PrismSearch 在引擎层执行查询偏向抽取式摘要（上下文字符数 **-50.7%**），为策略提供显式 `<read>` 聚焦精读动作，并对失败训练轨迹运行离线 5 阶段白盒归因（`E1`–`E5`）。
3. **GRPO 零方差死锁与奖励作弊。** 当困难多跳题的 `G` 条采样全错时，组内优势归零、策略无法获得有效梯度。PrismSearch 通过不含标准答案的引擎级现场诊断提示引导同基座模型自解锁，在入 RFT SFT 前执行 User 提示剥离与 `<think>` 口头泄漏正则拒收，并以平滑门控确定性复合奖励消除引用堆砌、参数记忆捷径和重复检索等刷分行为。

## 系统架构

```mermaid
flowchart TB
    subgraph Engine["C++17 检索引擎 (src/prismsearch/engine/)"]
        Codecs["自适应倒排压缩\nD-gap LEB128 / SIMD-BP128 / 64-bit Bitmap\n+ thread_local 代际时间戳 BM25"]
        Vec["AVX2+FMA uint8 向量引擎\n代数折叠点积 + 选择率自适应路由\nPre-Filter 直扫 vs IVF"]
        Sum["抽取式摘要器\nQuery-IDF 核心句打分 (-50.7% 字符)\n+ UTF-8 边界安全截断"]
        Snap["CRC32 二进制快照 (.psidx)\n155k 语料 0.67s 冷加载"]
        Exp["离线 5 阶段归因 (E1..E5)\n含 Hop-1 桥接实体 E4 + Hybrid 回放"]
        Codecs --> Sum
        Vec --> Sum
        Codecs -.离线回放.-> Exp
        Vec -.离线回放.-> Exp
    end

    subgraph Env["环境抽象与协议 (env/ & rlvr/)"]
        Client["SearchEnvClient\nInProcessClient (pybind11) | HttpClient (FastAPI)"]
        Proto["严格 XML 动作协议\n3-Action: search / read / answer(cite)\n2-Action: 基线消融"]
        Rew["门控可验证复合奖励\n中英 EM/F1 + 观测锚定引用 F1\n+ 重复精读与 Jaccard 预算惩罚"]
        Sum --> Client
        Snap --> Client
        Client --> Proto
        Proto --> Rew
    end

    subgraph Train["RLVR 与自进化 (rlvr/ & evolution/)"]
        GRPO["LoRA-GRPO 训练器\n左填充批生成 + BatchSearch 联动\n累积前缀 Obs Token Masking\nClip-Higher [0.80, 1.28] + Dr.GRPO 归一化"]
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

### 离线 5 阶段失败归因棱镜（`E1`–`E5`）

当训练或评测轨迹最终 `EM < 1.0` 时，引擎离线回放每一步检索（含 `hybrid`）与精读记录，按最早失效环节输出归因与无剧透诊断提示：

| 根因编码 | 对应环节 | 判定条件 | 策略修正方向 |
| :--- | :--- | :--- | :--- |
| `E1_QUERY_MISS` | 召回层 | 标准支撑文档未进入 Deep-500 候选集 | 拆解多跳桥接实体或切换 `mode="hybrid"` |
| `E2_FILTER_CUT` | 过滤层 | 无过滤可召回，施加 `filter="..."` 后被淘汰 | 放宽或移除出错的过滤表达式 |
| `E3_RANK_CUTOFF` | 排序层 | 过滤后进入 Deep-500，但排名落在 `top_k` 之外 | 细化实体关键词或融合词法与向量召回 |
| `E4_COMPRESS_LOSS` | 摘要层 | 已进入 `top_k`，但答案或 Hop-1 桥接实体被摘要截断且未调 `<read>` | 对该 `doc_id` 调用 `<read>` 聚焦精读 |
| `E5_REASON_HALLUCINATION` | 推理层 | 全部必要证据均已在 `<obs>` 中出现，最终答案仍错误 | 对照检索原文重新核验实体关系 |

## 实测基准

以下数据均实测于 2 vCPU 云主机（Intel Xeon Gold 6148 @ 2.40 GHz，支持 AVX2/FMA/BMI2，3.6 GB RAM，Ubuntu 22.04，无 GPU），语料为 **155,002** 篇去重 HotpotQA 文档 + 中文时效过滤 OOD 文档。运行 `make bench` 即可完整复现。

### 索引压缩与二进制快照冷启动（155,002 篇文档）

| 指标 | 实测结果 | 说明 |
| :--- | :--- | :--- |
| 全量新建索引 | `8.16 s` | 读取 `0.49 s` + 倒排压缩与 IVF 建库 `7.67 s`（词表 268,578，倒排 698 万条） |
| 二进制快照冷加载（`.psidx`, 129.76 MB） | **`0.67 s`** | 冷启动提速 **12.1x**，含 CRC32 校验（`prismsearch serve` 启动就绪 `0.74 s`） |
| 倒排压缩比 | **`2.73x`** | `26.63 MB -> 9.75 MB`（`107,836` D-gap、`10,748` SIMD-BP128、`10` Bitmap） |
| 向量标量量化（128 维） | **`-75.0%`** | `75.68 MB (FP32) -> 18.92 MB (uint8)` |

### 查询延迟与批处理吞吐（512 条 HotpotQA 验证集查询，155k 全量语料）

| 负载类型 | P50 延迟 | P99 延迟 | 吞吐（QPS） | 备注 |
| :--- | :---: | :---: | :---: | :--- |
| 单查 BM25 + 摘要 | `1.22 ms` | `3.07 ms` | — | Hop-1 Gold Hit@5: `93.2%`，上下文压缩 **-50.7%** |
| 单查 Hybrid + 摘要 | `3.56 ms` | `5.52 ms` | — | Hop-1 Gold Hit@5: `86.3%`（默认无卡哈希向量，见下注） |
| OpenMP Batch-256（BM25 + 摘要） | — | — | **`1,518.7 QPS`** | 2 vCPU 并发 256 条 Rollout 总耗时 `168.6 ms` |
| OpenMP Batch-256（Hybrid + 摘要） | — | — | **`547.3 QPS`** | 2 vCPU 并发 256 条 Rollout 总耗时 `467.7 ms` |

### 同语料对比 Python `rank-bm25`（相同 30,000 篇文档，64 条查询）

| 引擎 | 建库耗时 | P50 延迟 | QPS | 相对加速 |
| :--- | :---: | :---: | :---: | :---: |
| Python `rank-bm25`（无摘要） | `2.05 s` | `197.68 ms` | `4.9` | `1.0x` |
| PrismSearch 单线程（含摘要） | `1.03 s` | `0.30 ms` | `3,019.2` | **`613.4x`** |
| PrismSearch OpenMP 双核（含摘要） | `1.03 s` | — | `5,826.1` | **`1,183.7x`** |

> **关于 Hybrid 向量说明**：在无 GPU 环境下，引擎默认采用确定性词哈希 128 维投影保证 `mode="hybrid"` 零依赖可运行；在单卡 GPU 上可通过 `prismsearch embed-corpus` 使用 `intfloat/multilingual-e5-small`（384 维，RTX 4090 约 60 秒编码完 155k 篇，量化后占 `56.8 MB`）获得真实中英双语语义召回。

## 安装与快速开始

环境要求：Linux x86-64（支持 AVX2/FMA，具备 C++17 与 OpenMP 的 `g++`）及 Python 3.10+。

```bash
# 1. 安装 CPU 运行与开发依赖
pip install -r requirements-dev.txt

# 2. 编译 C++17 扩展（-Wall -Wextra -Werror 零告警）并安装可编辑包
make install

# 3. 运行全套质量门禁（ruff 规范检查 + 原生 C++17 单测 + pytest 单元测试）
make check
```

### 生成快照、启动 HTTP 沙盒与复现基准

```bash
# 生成 155k 二进制快照（.psidx），后续冷启动耗时 < 0.7s
make snapshot

# 启动 FastAPI 服务（/health /stats /metrics /search /batch_search /read /explain）
make serve

# 完整复现上方基准测试表
make bench
```

### Python 调用示例（进程内与远程 HTTP 统一接口）

`InProcessClient` 与 `HttpClient` 实现完全一致的 `SearchEnvClient` 接口，修改 `configs/env.yaml` 中的 `server_url` 即可在零延迟进程内模式与远程共享检索服务之间切换：

```python
from prismsearch.config import EngineConfig, load_yaml_config
from prismsearch.env import build_env_client

cfg = load_yaml_config("configs/env.yaml", EngineConfig)
client = build_env_client(cfg)  # server_url 为空走 InProcessClient，非空走 HttpClient

rsp = client.search("Shirley Temple Chief of Protocol", mode="bm25", top_k=5)
for hit in rsp.hits:
    print(hit.doc_id, hit.title, round(hit.score, 3), hit.snippet[:80])
```

### CLI 子命令速查

| 命令 | 说明 |
| :--- | :--- |
| `prismsearch build-index --config configs/env.yaml` | 构建 C++17 索引（可选 `--embeddings-npy`）并持久化 `.psidx` 快照 |
| `prismsearch embed-corpus --model intfloat/multilingual-e5-small` | 离线编码语料为 float16 `.npy` 向量矩阵 |
| `prismsearch serve --config configs/env.yaml --port 8088` | 启动带 lifespan 快照加载与 `/metrics` 观测的 FastAPI 沙盒 |
| `prismsearch bench --config configs/env.yaml` | 运行快照冷启动、批吞吐与 `rank-bm25` 对比基准 |
| `prismsearch eval --num-questions 100 --out-dir runs/eval_3act` | 断点续跑 OpenAI 兼容 API 评测（加 `--baseline-2act` 跑 2-Action 消融） |
| `prismsearch train-grpo --config configs/grpo_3act.yaml` | 按 YAML 配置启动单卡 LoRA-GRPO 训练 |
| `prismsearch evolve --config configs/self_evolution.yaml` | 执行 Pass@G 诊断、死锁自解锁、掩码 RFT 与活跃课程导出 |

## 配置规范与测试体系

`configs/` 下全部配置文件由 Pydantic v2 强类型校验（`extra="forbid"`），拼写错误在启动阶段即直接拦截：

- `configs/env.yaml` — 语料路径、`.psidx` 快照、向量与摘要默认参数
- `configs/grpo_3act.yaml` — 3-Action PrismSearch LoRA-GRPO 训练配置
- `configs/grpo_2act_baseline.yaml` — 2-Action 对照基线配置（`lambda_ev: 0.0`）
- `configs/self_evolution.yaml` — Pass@G 分层、自解锁尝试次数与掩码 RFT 超参

运行代码规范检查与分层测试：

```bash
make check             # ruff 规范与格式检查 + 原生 C++17 单测 + pytest tests/unit
make test-integration  # FastAPI HTTP 双向一致性 + 155k 全量快照集成测试
make test-all          # 运行全部 C++、单元与集成测试
```

## 目录结构

```text
prismsearch/
├── configs/                    # Pydantic 强校验 YAML 实验配置
├── docs/gpu_training.md        # 单卡 RTX 4090 / A100 训练操作手册
├── src/prismsearch/
│   ├── cli.py                  # 统一 `prismsearch` CLI 入口
│   ├── config.py               # Pydantic v2 配置 Schema
│   ├── engine/                 # 独立 C++17 检索与归因内核（-Werror 零告警）
│   │   ├── tokenizer.hpp       # 中英双语分词、UTF-8 安全截断、FilterSpec 与 CRC32
│   │   ├── posting_codec.hpp   # 三路自适应倒排编码（D-gap / SIMD-BP128 / 64-bit Bitmap）
│   │   ├── simd_vector.hpp     # AVX2+FMA 代数折叠 uint8 点积与 IVF 聚类
│   │   ├── summarizer.hpp      # 零分配查询偏向抽取式摘要器
│   │   ├── explain.hpp         # 离线 5 阶段失败归因器（E1..E5）
│   │   ├── search_env.hpp      # SearchEngine 编排器与 CRC32 .psidx 二进制快照
│   │   └── bindings.cpp        # 释放 GIL 的 pybind11 扩展（`prismsearch.engine._core`）
│   ├── env/                    # SearchEnvClient（InProcess / Http）与 FastAPI 沙盒（/metrics）
│   ├── data/                   # HotpotQA + 中文 OOD 构建脚本与双语向量编码器
│   ├── rlvr/                   # XML 协议、门控奖励、累积前缀掩码、Rollout 与 GRPO 训练器
│   ├── evolution/              # Pass@G 分层、双重防泄漏卫士与 RFT 自进化管线
│   ├── eval/                   # 吞吐基准与断点续跑 API 评测器
│   └── utils/                  # 结构化日志、确定性种子、运行清单与原子 JSONL I/O
└── tests/
    ├── cpp/test_engine.cpp     # 原生 C++17 单元测试
    ├── unit/                   # 17 条单元测试（配置、引擎、掩码、协议、奖励、课程）
    └── integration/            # HTTP 客户端/服务端一致性与 155k 语料端到端测试
```

## 当前进展与路线图

- [x] 独立 C++17 引擎（三路自适应倒排编码、AVX2 `uint8` 过滤向量检索、零分配摘要、CRC32 `.psidx` 快照、`-Wall -Wextra -Werror` 零告警）
- [x] 离线 5 阶段归因（`E1`–`E5`，含 Hop-1 桥接实体截断检测与 Hybrid 回放）
- [x] 3-Action / 2-Action XML 协议、平滑门控可验证奖励与双重防泄漏 RFT 清洗
- [x] 统一 `InProcessClient` / `HttpClient`、FastAPI lifespan + `/metrics`、强校验 YAML、CI 及全套单元与集成测试
- [x] 单卡 LoRA-GRPO 与自进化训练管线实现及核心模块单测（Token 掩码、标签截断、课程分层）
- [ ] 基于 `Qwen2.5-3B-Instruct` 与 `multilingual-e5-small` 的单卡 GPU 实训曲线（参见 [docs/gpu_training.md](docs/gpu_training.md)）
- [ ] 扩展多跳评测基准（2WikiMultiHopQA、MuSiQue）

## 开源协议

本项目基于 [Apache License 2.0](LICENSE) 协议开源。
