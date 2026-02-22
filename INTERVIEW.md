# AgentApp 面试技术文档

> **项目**：LangGraph + Claude 个人工作助手 with Senior-level RAG 知识库
> **技术栈**：Python 3.11 / LangGraph / ChromaDB / BM25 / Voyage AI / Claude Haiku
> **测试覆盖**：138 tests，全部通过，无需 API Key 可离线运行

---

## 目录

1. [项目一句话介绍](#1-项目一句话介绍)
2. [整体架构](#2-整体架构)
3. [LangGraph Agent 设计](#3-langgraph-agent-设计)
4. [RAG 系统全链路](#4-rag-系统全链路)
   - 4.1 文档摄取管道
   - 4.2 分块策略
   - 4.3 Contextual Retrieval
   - 4.4 Embedding 设计
   - 4.5 向量存储
   - 4.6 混合检索与 RRF 融合
   - 4.7 两阶段重排序
5. [评估体系](#5-评估体系)
6. [工程细节与设计决策](#6-工程细节与设计决策)
7. [已知局限与生产化路径](#7-已知局限与生产化路径)
8. [高频面试 QA](#8-高频面试-qa)
9. [STAR 故事模板](#9-star-故事模板)

---

## 1. 项目一句话介绍

> 基于 LangGraph 构建的 ReAct Agent，集成 16 个工具（任务/提醒/笔记/RAG），
> 核心是自研两阶段混合检索系统：密集向量 + BM25 + RRF 融合 + Voyage 交叉编码器精排，
> 同时实现了 Anthropic Contextual Retrieval 技术，将 chunk 嵌入质量系统性提升。

---

## 2. 整体架构

```
CLI / Telegram Bot
        │
        ▼
   LangGraph Agent
   ┌─────────────────────────────┐
   │  model node (Claude Sonnet) │
   │       │                     │
   │  conditional edge           │
   │       │ tool_calls?         │
   │       ▼                     │
   │  tools node (ToolNode)      │
   │       │                     │
   │  loop back to model         │
   └─────────────────────────────┘
        │
        ▼
   16 个 LangChain Tools
   ├── 任务管理 (add/list/complete/delete)
   ├── 提醒调度 (set/list/cancel)  ← APScheduler 后台
   ├── 笔记 (save/search/list/get)  ← SQLite 全文
   └── RAG 知识库 (ingest/search/list/delete)
              │
              ▼
        RAG 子系统
        ┌────────────────────────────────────┐
        │  Chunker → Contextual → Embedder   │
        │  ChromaDB (dense) + BM25 (sparse)  │
        │  RRF Fusion → Voyage Reranker      │
        └────────────────────────────────────┘
```

**持久化：**
- SQLite：任务、提醒、笔记（零配置，自动建表）
- ChromaDB PersistentClient：向量索引落盘
- MemorySaver：会话内多轮对话上下文

---

## 3. LangGraph Agent 设计

### 3.1 图结构

```python
builder = StateGraph(AgentState)
builder.add_node("model", call_model)
builder.add_node("tools", tool_node)
builder.set_entry_point("model")
builder.add_conditional_edges("model", should_use_tools, {"tools": "tools", "end": END})
builder.add_edge("tools", "model")
graph = builder.compile(checkpointer=MemorySaver())
```

**关键设计：**
- 只有两个节点，结构最简，扩展时加节点不改逻辑
- `ToolNode` 自动解析 `tool_calls`、执行工具、返回 `ToolMessage`，不用手写 dispatch
- `MemorySaver` 基于 `thread_id` 做 checkpoint，同一会话内自动保持上下文

### 3.2 为什么选 LangGraph

| 方案 | 优点 | 缺点 |
|------|------|------|
| 手写 while 循环 | 完全控制 | 无状态管理、难调试、难扩展 |
| LangChain AgentExecutor | 开箱即用 | 黑盒，难以自定义流程 |
| **LangGraph** | 显式图结构、可视化、支持 Human-in-the-loop、多 agent | 学习曲线略高 |

### 3.3 追问：MemorySaver 原理

每次 `graph.invoke(input, config={"configurable": {"thread_id": "xxx"}})` 时：
- invoke 前：从 checkpoint 加载该 thread 的完整消息历史
- invoke 后：将新的 state（含新消息）写回 checkpoint
- 实质是把对话历史序列化到内存（生产可换 SqliteSaver / PostgresSaver）

---

## 4. RAG 系统全链路

### 4.1 文档摄取管道（端到端）

```
用户调用 ingest_document(title, content, doc_type)
    │
    ▼
① detect_strategy(content, title)
    └─ "```python" 或 "def /class " 开头 → CODE_PYTHON
    └─ content.count("\n##") >= 2         → CODE_MARKDOWN
    └─ 其他                               → RECURSIVE
    │
    ▼
② chunk_text(content, strategy, chunk_size=512, chunk_overlap=64)
    └─ 512 token ≈ 2048 chars，overlap=64 token ≈ 256 chars
    │
    ▼
③ enrich_chunks_with_context(document, chunks)   [若 len(content) > 200]
    └─ asyncio.gather + Semaphore(5) 并发调用 Claude Haiku
    └─ 每 chunk 生成 1-3 句上下文前缀
    └─ 任意失败 → 优雅降级返回原始 chunk
    │
    ▼
④ source_id = SHA256(title + "::" + content)[:16]
    └─ 相同内容永远产生相同 ID → 幂等保证
    │
    ▼
⑤ store.delete_by_source(source_id)   [先清理旧 chunks]
    │
    ▼
⑥ provider.embed_documents(chunks)
    └─ Voyage AI voyage-3 (1024 dim)  若有 VOYAGE_API_KEY
    └─ ChromaDB all-MiniLM-L6-v2 (384 dim)  自动回退
    │
    ▼
⑦ collection.add(documents, embeddings, metadatas, ids)
    └─ ChromaDB PersistentClient 落盘
    │
    ▼
⑧ retriever.refresh_bm25_index()
    └─ 从 ChromaDB 全量加载，重建内存 BM25 索引
```

---

### 4.2 分块策略

#### 为什么需要 chunk_overlap？

```
chunk_1: [...上下文 A | 过渡段落]
chunk_2:           [过渡段落 | 上下文 B ...]
                    ↑ 64-token 重叠区

没有 overlap：跨 chunk 边界的内容在检索中丢失
有 overlap：边界内容在相邻两个 chunk 中各出现一次，召回率更高
```

#### 语言感知分块

```python
# Python 代码：按 def / class 边界优先分割
RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=char_size,
    chunk_overlap=char_overlap,
)

# Markdown：按标题层级分割
separators=["\n## ", "\n### ", "\n#### ", "\n\n", "\n", " "]

# 通用散文：按段落 > 句子 > 空格
separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""]
```

**关键原则：** 分隔符列表是有优先级的——优先在语义边界（段落、标题、函数定义）处分割，退而求其次才在词级别截断。避免把一个完整的函数或论证段落切成两半。

---

### 4.3 Contextual Retrieval（Anthropic 2024-09）

#### 问题根源

```
原始 chunk（单独嵌入）：
  "The return code was 429."

  ↑ 这句话在「速率限制」章节和「认证错误」章节含义完全不同，
    但嵌入后的向量不携带章节信息，检索精度低。
```

#### 解法

```
Prompt 给 Claude Haiku：
┌─────────────────────────────────┐
│ <document>文档全文...</document> │
│ <chunk>The return code...</chunk>│
│ 请用 1-3 句话描述这个 chunk      │
│ 在文档中的上下文位置             │
└─────────────────────────────────┘

输出："This chunk is from the Rate Limiting section,
       describing HTTP 429 responses when API quota exceeded."

最终嵌入内容：
  "This chunk is from the Rate Limiting section... [上下文前缀]

   The return code was 429."  [原始 chunk]
```

Anthropic 报告此方法将检索失败率降低 **49%**。

#### 并发实现细节

```python
async def _run_all() -> list[str]:
    client = anthropic.AsyncAnthropic()
    semaphore = asyncio.Semaphore(5)      # 最大 5 个并发 API 调用
    tasks = [
        _enrich_single_async(doc, chunk, client, semaphore)
        for chunk in chunks
    ]
    return list(await asyncio.gather(*tasks))   # 保序返回
```

**Semaphore(5)** 的选择：
- 太小（1-2）：接近顺序执行，20 chunks ≈ 20s
- 太大（20+）：触发 Anthropic RPM 限速，报错
- **5：20 chunks ≈ 4s，速度与限速的平衡点**

**`asyncio.gather` 保序：** 返回结果顺序与 tasks 列表顺序严格一致，chunk 序号不会乱。

**文档截断至 8000 chars：** 控制每次 API 调用的上下文窗口，避免超长文档把 Haiku 的 prompt cost 推得过高。

---

### 4.4 Embedding 设计

#### 接口设计：ABC 而非 Protocol

```python
class EmbeddingProvider(ABC):
    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]: ...

    @property
    @abstractmethod
    def dimension(self) -> int: ...   # ← 关键：强制声明维度
```

**为什么 ABC 不用 Protocol？**
Protocol 是结构化子类型，只在类型检查阶段验证签名，运行时不报错。
`dimension` 属性在 ChromaDB 集合初始化时必须正确：Voyage（1024 dim）和 MiniLM（384 dim）混用会导致运行时 `InvalidDimensionException`。
ABC 的 `@abstractproperty` 在**实例化时**就强制约束，把错误提前到创建阶段而非查询阶段。

#### 非对称语义搜索

```python
# 索引文档时
result = client.embed(batch, model="voyage-3", input_type="document")

# 检索时
result = client.embed([query], model="voyage-3", input_type="query")
```

**原理：** Voyage voyage-3 使用对比学习训练，query 和 document 在同一语义空间但嵌入方向针对各自用途优化。`input_type` 本质上是在 prompt 层面给模型不同指令，让模型在编码时分别优化"检索侧"和"文档侧"的语义表示。

#### 自动降级逻辑

```python
def get_embedding_provider() -> EmbeddingProvider:
    api_key = os.getenv("VOYAGE_API_KEY")
    if api_key:
        return VoyageEmbeddingProvider(api_key=api_key)   # 1024 dim
    return ChromaDefaultEmbeddingProvider()               # 384 dim，本地运行
```

工厂函数是系统中唯一的提供商决策点，下游模块完全与具体实现解耦。

---

### 4.5 向量存储设计

#### ChromaDB 配置选择

```python
self._collection = self._client.get_or_create_collection(
    name=collection_name,
    metadata={"hnsw:space": "cosine"},   # ← 余弦相似度
)
```

**为什么 cosine 而非 L2？**

| 相似度 | 特点 | 适用场景 |
|--------|------|---------|
| L2（欧氏距离） | 对向量模长敏感 | 向量已归一化时等价于 cosine |
| **cosine（余弦）** | 只看方向不看长度，对文档长度差异鲁棒 | 文档长度差异大的检索场景 |
| IP（内积） | 需要预归一化，速度最快 | 高性能场景且向量已归一化 |

长 chunk 和短 chunk 嵌入的模长差异大，cosine 归一化后只比较语义方向，更公平。

#### HNSW 近似最近邻

ChromaDB 底层使用 HNSW（Hierarchical Navigable Small World）：
- 暴力搜索：O(N·d)，N=文档数，d=维度
- HNSW：O(log N)，通过多层图索引加速
- 代价：近似搜索，recall@10 通常 > 95%，Stage 2 重排序可弥补精度损失

#### 元数据 Schema

```python
{
    "source_id":    "a3f8c2e1b4d6f8a2",   # SHA256[:16]，幂等 key
    "source_title": "LangGraph 入门",       # 人类可读标题
    "chunk_index":  2,                      # chunk 在文档中的序号
    "doc_type":     "article",              # note/news/article/code
    "ingested_at":  "2024-02-20T21:04:00",  # 便于按时间排序
    "strategy":     "code_markdown",        # 调试/分析用
}
```

`doc_type` 支持检索时的 metadata filtering：
```python
retriever.retrieve(query, filter_metadata={"doc_type": "news"})
```
新闻检索不会混入代码 chunk，精度更高。

---

### 4.6 混合检索与 RRF 融合

#### 为什么两种检索都需要？

```
用户 Query：查找 "GPT-4o API 的速率限制参数"

密集向量检索（bi-encoder）：
  ✅ 理解语义："速率限制" ↔ "rate limit" ↔ "API 限速"
  ❌ 弱点：精确词汇 "GPT-4o" 在语义空间可能被 "GPT-4" 混淆

BM25 稀疏检索：
  ✅ "GPT-4o" 精确命中，IDF 高（罕见词权重大）
  ❌ 无法理解 "速率限制" 和 "rate limit" 是同一概念

联合使用：互补，覆盖精确词汇 + 语义理解两个维度
```

#### RRF 公式与 k=60 的意义

```
score(doc) = Σ_ranker  1 / (k + rank_i(doc))

示例（k=60）：
  BM25  排名：doc_A=1,  doc_B=3
  Dense 排名：doc_A=3,  doc_B=1

  doc_A = 1/(60+1) + 1/(60+3) = 0.01639 + 0.01563 = 0.03202
  doc_B = 1/(60+3) + 1/(60+1) = 0.01563 + 0.01639 = 0.03202

  → 两个检索器都排名靠前的文档得到双重加分
  → k=60 使排名差异影响平滑，不会因为第1名vs第2名的微小差异产生大幅分数跳跃
```

**为什么不用分数归一化加权平均？**

| 问题 | 说明 |
|------|------|
| 量纲不兼容 | BM25 分数依赖语料 IDF 统计，余弦相似度在 [-1,1]，两者无法直接相加 |
| 需要 per-corpus 校准 | 不同语料库的 BM25 分数范围完全不同，归一化参数需要重新计算 |
| 分布漂移 | 新增大量文档后 IDF 统计变化，旧的归一化参数失效 |
| **RRF 的优势** | 只使用排名（rank），是跨系统的通用语言，零校准，k=60 是 Cormack 2009 标准值 |

#### BM25 内存索引管理

```python
def _rebuild_bm25_index(self) -> None:
    all_docs = self._store._collection.get(include=["documents", "metadatas"])
    if all_docs["documents"]:
        tokenized = [doc.lower().split() for doc in all_docs["documents"]]
        self._bm25 = BM25Okapi(tokenized)
```

- **启动时**：从 ChromaDB 全量加载重建，< 10k docs 耗时 < 100ms
- **ingest 后**：`refresh_bm25_index()` 保持与 ChromaDB 同步
- **生产化路径**：序列化 BM25 索引到磁盘（pickle），增量更新而非全量重建

#### BM25 的数学基础

```
BM25 解决了 TF-IDF 的两个问题：

① 词频饱和（避免长文档虚高分）：
   tf_bm25(t,d) = tf(t,d)·(k1+1) / (tf(t,d) + k1)
   k1=1.5 时：tf=1→0.833，tf=10→0.917，tf=100→0.998（趋近饱和）

② 文档长度归一化：
   norm = 1 - b + b·(dl/avgdl)，b=0.75（标准值）

完整公式：
   score(d,q) = Σ_t∈q  IDF(t) · tf_bm25(t,d) / (tf(t,d) + k1·norm)
```

---

### 4.7 两阶段重排序

#### 信息论视角

```
Stage 1（召回优先，广撒网）：
  candidate_count = max(top_k × 4, 20)
  目标：最大化 Recall，不遗漏相关文档
  top_k=5 → 检索 top-20 候选

Stage 2（精度优先，精排）：
  Voyage rerank-2 cross-encoder
  目标：最大化 Precision，从 20 个候选中找出最相关的 5 个
```

#### Bi-encoder vs Cross-encoder

```
Bi-encoder（Stage 1 密集向量）：
  embed(query)  → vector_q  [独立编码]
  embed(doc)    → vector_d  [独立编码，离线预计算]
  score = cosine(vector_q, vector_d)
  速度：< 10ms（向量已预计算）
  弱点：query 和 doc 互相不知道对方，交互信息在最后一步点积才发生

Cross-encoder（Stage 2 重排序）：
  input = "[CLS] query [SEP] document [SEP]"
  Transformer self-attention 在 query 和 doc 的每个 token 之间计算全局注意力
  → 模型"看到"两者所有 token 的交互，精度远高于 bi-encoder
  速度：每个候选需完整前向传播，20 候选 ≈ 100-300ms

两阶段设计：bi-encoder 快速召回 → cross-encoder 精排
总延迟控制在 ~500ms，精度接近纯 cross-encoder
```

#### 优雅降级

```python
if use_rerank and self._voyage_key:
    final = self._rerank_with_voyage(query, candidates, top_k=top_k)
    method = "reranked"
else:
    final = candidates[:top_k]        # 直接截取 RRF 排序结果
    method = "hybrid" if (dense_results and sparse_results) else "dense"
```

无 `VOYAGE_API_KEY` 时系统仍然完整可用，只是精排步骤跳过。

---

## 5. 评估体系

### LLM-as-Judge 模式

#### 为什么不用 RAGAS

> ragas 依赖 OpenAI SDK 和 HuggingFace datasets，且评估逻辑是黑盒。
> 直接调用 Claude Haiku 作为评估者，标准透明可控，也展示了对 RAG 质量指标的深层理解而非框架调用。

#### 两个核心指标

```
Context Relevance（检索质量）：0.0 - 1.0
  问题：retrieved chunks 与 query 的相关程度
  1.0 = 所有 chunks 直接回答问题
  0.0 = chunks 与问题完全无关
  → 衡量 Retriever 质量

Answer Faithfulness（生成质量）：0.0 - 1.0
  问题：答案是否严格基于 context，无幻觉
  1.0 = 每个 claim 都有 context 支撑
  0.0 = 大量编造，与 context 矛盾
  → 衡量 Generator 质量
```

**为什么分两个指标：** RAG 系统有两处独立失败点。检索召回了错误内容（Retriever 问题），或 LLM 在生成时编造了 context 里没有的信息（Generator 问题）。两个指标分离可精准定位问题阶段。

#### Prompt 工程

```
Respond with ONLY a JSON object, no other text:
{"score": <float 0.0-1.0>, "reason": "<one concise sentence>"}
```

强制 JSON 输出 + `json.loads()` 解析失败时捕获 `JSONDecodeError` 记录原始输出，避免整个 eval suite 因单条异常中断。

---

## 6. 工程细节与设计决策

### 幂等文档摄取

```python
source_id = hashlib.sha256(f"{title}::{content}".encode()).hexdigest()[:16]
deleted = store.delete_by_source(source_id)  # 先删旧 chunks
store.add_chunks(chunk_texts, metadatas)      # 再写新 chunks
```

相同内容产生相同 source_id → 重复 ingest 不产生重复向量，先删后写保证幂等。

### 单例模式

```python
_store:     Optional[KnowledgeBaseVectorStore] = None
_retriever: Optional[HybridRetriever]          = None
_model:     ChatAnthropic | None               = None
```

ChromaDB 连接、BM25 索引、LLM 实例全部进程内单例，避免重复初始化，BM25 重建只发生一次。

### 工具返回设计

所有 16 个工具均返回用户友好的字符串，不向 Agent 抛出异常：
```python
except Exception as e:
    logger.exception("Failed to ...")
    return f"❌ 操作失败：{e}"
```
防止工具异常打断 Agent 的 ReAct 循环，LLM 可根据错误信息决定重试或换方案。

### 测试隔离

```python
@pytest.fixture
def tmp_db(tmp_path):
    db_path = str(tmp_path / "test.db")
    yield db_path
    # tmp_path 自动清理
```

每个测试用例独立 SQLite 数据库，图测试注入 mock LLM 预设 tool_calls，138 个测试完全离线可运行。

---

## 7. 已知局限与生产化路径

| 局限 | 原因 | 生产修复 |
|------|------|---------|
| BM25 不支持中文分词 | `.split()` 按空格分词 | 接入 jieba：`list(jieba.cut(doc))` |
| 向量维度切换会报错 | ChromaDB 集合维度锁定 | 初始化时校验集合维度与 provider 一致 |
| BM25 双写一致性 | ingest 和 refresh 之间无事务 | 设置启动时强制重建标志 |
| Voyage 无超时设置 | `client.rerank()` 无 timeout | 包装 `asyncio.wait_for` 设 2s 超时 |
| Contextual 截断 8000 chars | 超长文档前缀质量下降 | 分段生成上下文或提高截断阈值 |

---

## 8. 高频面试 QA

**Q: 为什么用 LangGraph 而不是直接写 while 循环？**
A: LangGraph 提供显式状态图、断点恢复（Human-in-the-loop）、内置 ToolNode 和 Checkpoint 机制。手写循环在多轮状态管理、错误恢复和未来扩展多 agent 协作时会越来越难维护。

**Q: MemorySaver 能用于生产吗？**
A: MemorySaver 把 checkpoint 存在进程内存，重启后丢失。生产用 `SqliteSaver` 或 `PostgresSaver`，接口完全相同，只需换 checkpointer 参数。

**Q: RRF 的 k=60 是怎么选的？**
A: k=60 是 Cormack et al. 2009 论文中的标准值，在大量信息检索任务上实验验证的最优默认值。k 越大，排名靠后的文档贡献越趋近排名靠前的（分数更平滑）；k 越小，排名差异影响越大。60 是平衡点。

**Q: 为什么 BM25 要在内存中重建，不能持久化吗？**
A: 当前规模（< 10k docs）重建 < 100ms，重建简单可靠，避免磁盘序列化的版本兼容问题。生产环境可 pickle 序列化 BM25Okapi 对象，ingest 后增量 append tokenized doc，而非全量重建。

**Q: Contextual Retrieval 会大幅增加成本吗？**
A: 每个 chunk 一次 Haiku API 调用，max_tokens=150，单次约 $0.0001。100 个 chunk 的文档成本约 $0.01，文档截断至 8000 chars 控制 input cost。对比 Sonnet，Haiku 成本低 20 倍，足够生成 1-3 句上下文。

**Q: 为什么不用 FAISS 代替 ChromaDB？**
A: FAISS 是纯向量索引库，不内置元数据存储和过滤，需要自己维护 id → metadata 映射。ChromaDB 集成了向量索引 + 元数据 + 持久化，适合演示和中小规模生产。需要亿级向量时才考虑 FAISS / Milvus / Weaviate。

**Q: chunk_overlap 过大有什么问题？**
A: overlap 越大，相邻 chunk 内容越相似，检索时可能召回大量几乎重复的 chunk，浪费 top_k 名额。64 token 的经验值在保证边界连续性的同时，相邻 chunk 的独立信息量仍然充分。

**Q: 如何评估这套 RAG 系统的效果？**
A: 实现了 LLM-as-judge 评估框架（`eval/rag_eval.py`），两个指标：Context Relevance 衡量检索质量，Answer Faithfulness 衡量生成无幻觉程度。两个指标分离可以独立定位 Retriever 或 Generator 的问题，而不需要人工标注 ground truth。

**Q: 如果向量库里有 100 万文档，现在的方案还能用吗？**
A: 有三个瓶颈：① BM25 全量内存索引（可用 Elasticsearch 替代）② ChromaDB 单机性能（可换 Weaviate / Milvus 分布式）③ Voyage reranker 延迟（可改为本地 cross-encoder 减少网络延迟）。核心架构（两阶段 + RRF）不变，组件替换即可。

---

## 9. STAR 故事模板

### 故事一：RAG 精度问题

**Situation：** 初始版本用 naive RAG（直接向量检索），搜索"速率限制"相关问题时，召回的 chunk 经常不包含具体参数，因为 chunk 嵌入时缺少章节上下文。

**Task：** 在不改变用户交互方式的情况下，系统性提升检索精度。

**Action：**
① 调研了密集向量 + BM25 互补的学术依据，实现 RRF 融合，解决精确词汇匹配漏召问题。
② 接入 Anthropic 2024 年 9 月发布的 Contextual Retrieval，用 Claude Haiku 为每个 chunk 生成上下文前缀，解决 chunk 嵌入语义漂移问题。
③ 实现 Voyage cross-encoder 两阶段重排序，解决 bi-encoder 在精排上的精度天花板。

**Result：** 系统完整实现，138 个测试全通过，每个设计决策都有明确的文档说明和取舍理由。Contextual Retrieval 按 Anthropic 报告理论上降低 49% 检索失败率。

---

### 故事二：工程可靠性设计

**Situation：** RAG 系统依赖多个外部服务（Voyage AI、Anthropic API），测试环境没有 API Key。

**Task：** 系统需要在无 API Key 的情况下也能完整运行和测试。

**Action：**
① Embedding 层用 ABC 工厂模式：有 Voyage Key 用高质量模型，无 Key 自动降级到本地 all-MiniLM-L6-v2。
② Contextual Retrieval：失败时优雅降级返回原始 chunk，不中断 ingest。
③ Voyage reranker：失败时降级为 RRF 排序结果，检索仍然可用。
④ 所有工具捕获异常后返回错误字符串，不向 Agent 抛出异常打断对话。
⑤ 测试用 pytest-mock 注入 FakeEmbeddingProvider，图测试注入预设 tool_calls 的 mock LLM。

**Result：** 138 个测试完全离线运行，零 API Key 依赖，同时保留了有 Key 时的最优质量路径。

---

*文档生成时间：2026-02-22*
*项目版本：v0.2.0*
