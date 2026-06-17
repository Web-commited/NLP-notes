# Lecture 21: Retrieval-Augmented and Knowledge-Augmented Language Models

## 知识点总结

### 起始问题：LLM 的知识全靠参数存储，够吗？

不够。三个核心问题：
1. 知识有时效性（参数里的知识是训练时的，过时了就错）
2. 无法验证/溯源（LLM 输出的依据是什么？不知道 → hallucination）
3. 参数存储不经济（RETRO 用 25x 少的参数 + 外部数据库 ≈ GPT-3 效果）

---

## Part 1: Retrieval-Augmented Language Models (RALMs)

### 什么是 RAG

LLM + 外部数据库。推理时先检索相关文档，再把检索结果和用户 query 一起喂给 LLM 生成答案。

```
用户 query → Retriever 检索 datastore → 取 top-k 文档 → 拼接到 prompt → LLM 生成答案
```

### 为什么要 RAG

1. 不可能把所有知识塞进参数（知识随时在更新）
2. 可以追踪知识来源 → 更好的可解释性（可以附带 citations）
3. 可能缩小模型规模（用外部存储替代部分参数）

### RAG 的两条路线

**Path 1: 内置检索组件的 LM（如 RETRO）**
- 把 datastore 作为模型架构的一部分
- 检索结果通过 cross-attention 融入 Transformer 的中间层
- RETRO 细节：chunk = 64 tokens，用 frozen BERT 做 retriever，datastore 最大 2T tokens
- 技术挑战多，效果不如预期

**Path 2: 检索作为外部工具（Frozen RAG，主流方案）**
- LLM 完全冻结，不做任何 fine-tuning
- 检索器是独立的 API / 搜索引擎
- LLM 学会什么时候调用检索器、如何利用检索结果
- 开发者社区最流行的方案

### RAG Framework 设计要素

**Datastore 相关：**
- 存什么？（原始文档、chunk、句子、短语）
- 怎么索引？（sparse index like BM25, dense index like FAISS）
- 怎么搜索 top-k？（近似最近邻搜索）

**检索方式：**
- Sparse retrieval（BM25）：基于词匹配
- Dense retrieval（embedding model）：基于语义相似度
- 两者可以结合（Hybrid Search）

**集成方式：**
- 拼接到 prompt（最简单，Frozen RAG 常用）
- 通过 cross-attention 融入中间层（RETRO 的做法）
- 多轮检索（先检索一次，看答案不够再检索）

### 为什么 RAG 训练困难

- 检索器和 LLM 都是大模型，联合训练计算量巨大
- 更新索引很贵（embedding 变了整个 index 要重建）
- 梯度难以从 LLM 回传到检索器（检索是离散操作，不可微）

### 训练方式

三种独立选择：
1. 只训练 LLM（检索器和索引冻结）
2. 只训练检索器（LLM 冻结）
3. 两者联合训练（最贵但理论上最好）

---

## Part 2: Knowledge-Augmented LMs

### 知识图谱 (Knowledge Graph)

结构化知识表示：实体 + 关系 构成的有向图。

例：(Melbourne, capital_of, Victoria), (COVID-19, caused_by, SARS-CoV-2)

领域应用：医疗 KG、金融 KG、法律 KG

### LLM + Knowledge Graph

问题：直接给 LLM 一堆碎片化的知识三元组，不一定对推理有用。

解决：KG-CoT（Knowledge Graph + Chain of Thought）——用 KG 中的关系链构建推理路径，再喂给 LLM。

### Commonsense Knowledge（常识知识）

LLM 缺乏"显而易见"的常识（如"人需要睡觉"、"雨会让东西湿"）。

代表知识库：
- ConceptNet：语义网络，概念间的常识关系
- ATOMIC 2020：事件的因果/前提/结果关系图

应用：Commonsense Knowledge + VQA → 图片理解需要常识推理（UniMelb 的 ACL 2025 工作）

---

## 关键概念速记

- RAG = Retriever + Augmented prompt + Generator
- Frozen RAG：不训练 LLM，检索器当工具调用（最主流）
- RETRO：内置检索的 Transformer，cross-attention 融合
- Sparse vs Dense retrieval：BM25 (词匹配) vs Embedding (语义)
- Knowledge Graph：结构化的实体-关系网络
- Commonsense KG：ConceptNet, ATOMIC
- RAG 解决的核心问题：知识时效性、hallucination、可解释性
