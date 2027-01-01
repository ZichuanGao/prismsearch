# PrismSearch 检索链路

一个问题进入引擎，先通过倒排表找候选，再按配置合并向量结果。引擎只给入围文档计算短语和标题特征，最后为返回的文档截取摘要。

```mermaid
flowchart TD
    Q["用户查询"] --> A["保留引号里的短语，提取检索词"]
    A --> L["标题和正文分别计分，按 BM25F 召回"]
    A --> V["混合模式可用的向量通道"]
    L --> F["纯词法保留原分，混合模式按名次加权"]
    V --> F
    F --> R["对入围候选计算短语匹配与标题覆盖率"]
    R --> S["取前 K 篇，截取命中附近的内容"]
    S --> O["给模型的标题、文档 ID 和摘要"]
    R --> D["供开发者查看的排名与匹配明细"]
```

## 举例

用户搜 `《雪山飞狐》作者` 时，分词器仍会提取作品名和“作者”中的词项。重排器同时把书名号里的整段文字看作一个短语。只要候选里有标题为“雪山飞狐”的文档，它就能获得完整标题匹配加分。另一篇文章即使分散出现了相同的字，也不会得到同一项加分。短语是软信号，标题没命中也能保留正文证据。

可以在 `hit.rank_features` 查看同一条结果为什么靠前。以下代码用已有的客户端读取结果，不需要大模型。

```python
from prismsearch.config import EngineConfig, load_yaml_config
from prismsearch.env import build_env_client

cfg = load_yaml_config("configs/env.yaml", EngineConfig)
with build_env_client(cfg) as client:
    result = client.search('"Shirley Temple" diplomat', mode="hybrid", top_k=5)
    for hit in result.hits:
        print(hit.title, hit.score, hit.rank_features)
```

## 从查询到结果

1. **分析查询**。中英文分词支持拉丁重音与组合音标折叠（如 `Pokémon` → `pokemon`、`Dvořák` → `dvorak`、`Běijīng` → `beijing`）、全角字母数字与符号转换（如 `ＧＰＴ－４`、`Ｃ＋＋`）以及 CJK 扩展区汉字，并保留单个数字、`C++` 和 `C#` 标识。短语匹配保留词序和英文停用词，识别英文双引号、中文双引号、书名号及直角引号（`「」`/`『』`），同时将中英文标点与间隔号（如 `：`、`·`）统一折叠为空格。
2. **分字段召回**。标题和正文共享同一条文档 ID 倒排链，分别记录词频和长度。按两个字段的并集计算文档频率。对每个词，先合并字段归一化后的词频，再做一次 BM25 饱和，避免直接重复拼接标题。两字段的词频都按 uint8 存储，上限为 255。
3. **混合召回**。仅在请求 hybrid 且向量可用时，按各自的排名加权融合。哈希向量只给已经在词法候选中的文档补分，避免无词项重叠时仅因哈希碰撞返回文档。外部向量仍可引入新文档。需要在请求中提供同一模型生成的查询向量，客户端负责选择一致的编码器。缺失、维度错误、零向量或非有限向量将回退词法检索，路由中带有 `dense_query_unavailable`。哈希索引收到外部向量也会回退。相同维度无法保证两个编码器语义兼容。
4. **窗口重排**。每路取至多 `max(30, 4 × top_k)` 篇。使用完整标题匹配、标题或正文短语、按 IDF 加权的标题词覆盖率重排候选。同分按内部文档序号排序。重排没有访问答案和支撑文档标注，也找不回首阶段漏掉的文档。
5. **摘要与精读**。搜索摘要与 `<read>` 聚焦精读均按词表 IDF 权重挑句并定位窗口（索引未构建时回退等权），避免高频泛词淹没关键实体。长中文或混排句优先选择能覆盖更多不同高权重词的窗口，在 UTF-8 字符边界截取，保留命中附近的文字。完全没有命中时沿用前缀回退。返回的片段可能不完整。

## 参数和分数

`configs/env.yaml` 用于通过此配置创建的引擎。训练端的嵌套 `engine` 可单独设置相同字段。远端 HTTP 客户端使用服务端的设置。修改排序权重后，重新创建引擎即可复用已有的分字段索引快照。

| 参数 | 默认值 | 作用 |
| --- | ---: | --- |
| `title_weight` | 2.0 | 标题字段归一化后的词频权重，必须大于零 |
| `phrase_boost` | 0.35 | 控制整个第二阶段加分，0 表示不加分 |
| `hash_rrf_weight` | 0.15 | 词哈希通道在 RRF 中的权重，0 关闭此通道 |
| `dense_rrf_weight` | 0.85 | 外部向量通道的独立权重，0 关闭此通道 |

以上均为工程默认值，范围为 0 到 10。数值没有经过效果调优。设标题与正文的长度归一化参数分别为 0.30 和 0.75。某字段没有词项时，它对合并词频贡献为零。

```text
norm(field) = 1 - b + b × length / mean_length
F = title_weight × tf_title / norm(title) + tf_body / norm(body)
lexical_score = sum(IDF × 2.2 × F / (1.2 + F))
hybrid_base = 1 / (60 + lexical_rank) + vector_weight / (60 + vector_rank)
final_score = base_score × (1 + phrase_boost × (0.8 × P + 0.2 × title_coverage))
```

RRF 缺失的通道贡献为零。纯词法或回退时 `base_score` 取词法分数。P 按优先级依次取完整标题 1、标题短语 0.75、正文短语 0.5、其余 0。单个未加引号的普通词不重复计算正文短语加分。不同路由的分数尺度不同，不适合直接比较绝对值。

## 如何读诊断字段

- `query_features` 与 `rank_features` 在进程内和 HTTP 的单查、批查结果中可用，不会拼进模型的观察文本。原始 HTTP 请求体需要带上 `"include_rank_features": true`，新版 Python 客户端已自动添加。`query_features` 记录分词去重后的 `terms`、归一化 `term_weights`、短语目标 `phrase`（及是否显式加引号 `phrase_quoted`）、过滤条件解析结果和各阶段候选数（`candidate_window`、`lexical_candidates`、`vector_candidates`、`fused_candidates`）。
- `rank_features` 中两路名次从 1 开始，0 表示未入该路窗口。`lexical_score` 和 `vector_score` 是各路原始分数；混合模式下 `rrf_lexical` 与 `rrf_vector` 之和等于 `base_score`；`final_score` 等于 `base_score × rerank_multiplier`。
- `exact_title`、`title_phrase`、`body_phrase`、`phrase_match` 是 0 或 1，`phrase_signal` 取对应的 `1 / 0.75 / 0.5 / 0`。`title_coverage` 是标题命中查询词的 IDF 权重占比，`title_matched_terms` 是标题命中的不同查询词个数。多轮 Rollout 步骤及 `records.jsonl` / `stage1_rollouts.jsonl` 会一并持久化每次检索的 `query_features`、候选数、得分与 `returned_rank_features`。
- `explain_trajectory` 中的 `best_filtered_rank` 和 `best_unfiltered_rank` 采用与实际检索一致的候选窗口和重排逻辑。前者保留过滤，后者去掉过滤。`deep_filtered_rank` 和 `deep_unfiltered_rank` 是扩大到每路最多 500 个候选后、重排前的前 500 名。-1 表示该列表里未出现。跨步骤分别保留最佳名次。回放需使用同一语料、配置、top_k 和查询向量。
- `answer_in_snippet` 表示在该文档返回的搜索或精读文本中找到了可核对的答案。桥接实体单独命中不会把该字段置为真。`doc_stage_cause` 中的 `EVIDENCE_OBSERVED` 只说明这篇文档应展示的文本均已出现，无法证明整题推理正确。

### 精读文档的来源

单条和批量轨迹各自记录本轮对话中搜索返回的文档 ID。只有先前搜索命中的文档才允许精读。其他轨迹的命中、问题文字或诊断提示都不能提供精读权限。新一轮重试要先搜索，E4 提示只说明需要补充的检索动作。移除离线提示后，系统还会核对精读和最终引用是否都有可见的搜索结果与对应的结构化记录，才允许轨迹进入 RFT。

### 何时需要核查

- 引用的标准支撑文档只要有一篇未入库，整条轨迹就标记为 `NOT_IN_CORPUS`。其他文档的排查记录仍然保留。
- 对已入库的文档，明确的召回、过滤、排序、截断问题仍按 E1–E4 处理。例如原文含有答案，实际返回了非空片段却漏掉答案，可以判断为 E4。
- 没有支撑文档标注、仅有返回 ID 而无片段、没有可直接核对的文本，或只看到了桥接实体时，若没有更明确的检索失败，就报告 `INSUFFICIENT_EVIDENCE`。这也覆盖了不能靠字面答案判定的布尔题。E5 要求所有支撑文档中可核对的关键内容均可见，且至少一篇显示了答案。

以上两种待核查状态的 `diagnostic_hint` 为空。只要一条轨迹明确报告语料缺失，或题目没有标注支撑文档，整题进入 `needs_review`。对于整组答错的题，证据不足在有效诊断中最多或并列最多时也进入该列表。其余题目照常分层。待核查题保留在分析报告中，不参与自解锁重试或课程导出。恢复旧记录时，系统会利用已有文档级诊断识别明确的语料缺失与证据不足。

## 快照兼容性

当前快照分别保存标题和正文的词频与长度。读取合并存储两个字段的旧格式快照时，引擎先校验 CRC，再从原文重建分字段索引和默认哈希向量。已经导入的外部向量与 IVF 列表会保留。

加载不会覆盖原文件。如需避免下次重复迁移，可将分字段快照另存到新路径。仅支持合并字段的程序无法读取分字段快照。升级时请同步更新原生扩展和 Python 接口。

## 设计参考

分字段合并参考 [Lucene CombinedFieldQuery](https://github.com/apache/lucene/blob/main/lucene/core/src/java/org/apache/lucene/search/CombinedFieldQuery.java) 与 [Elasticsearch combined_fields](https://www.elastic.co/docs/reference/query-languages/query-dsl/query-dsl-combined-fields-query)。候选窗口和分阶段计算参考 [Vespa Phased Ranking](https://docs.vespa.ai/en/ranking/phased-ranking.html)。融合与摘要参考 [Elasticsearch RRF](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion) 和 [Lucene UnifiedHighlighter](https://lucene.apache.org/core/10_4_0/highlighter/org/apache/lucene/search/uhighlight/UnifiedHighlighter.html)。具体权重、回退规则和字段格式由本项目定义。
