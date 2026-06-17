# Lecture 12: Large Language Models (LLM)

## 知识点总结（问题→方法→局限 循环结构）

### 起始问题：Pretrained models (GPT-1, BERT) 还不够大时会怎样？Scale up 会带来什么？

L11 讲了 GPT-1 (110M) 和 BERT (340M)。这一讲追踪 GPT 系列从 GPT-1 到 ChatGPT 的演化，核心主题是：**规模的增长如何带来质变（emergent abilities）**。

---

### LLM 的定义

Large Language Model = 语言模型 + 三个"massive"：
- Massive parameters（百亿到万亿参数）
- Massive training data（TB 级文本）
- Massive compute（数千 GPU 训练数周到数月）

本质上还是 "predict next token"，只是规模爆炸了。

---

### GPT 系列演化

| | GPT-1 (2018) | GPT-2 (2019) | GPT-3 (2020) | ChatGPT (2022) |
|--|-------------|-------------|-------------|----------------|
| 参数 | 117M | 1.5B | 175B | ~175B+ |
| 层数 | 12 | 48 | 96 | 96+ |
| 隐藏维度 | 768 | 1600 | 12288 | - |
| 训练数据 | BookCorpus (4.6GB) | WebText (40GB) | CommonCrawl (600GB+) | + 人类反馈 |
| 架构 | Decoder-only | Decoder-only | Decoder-only | Decoder-only + RLHF |

---

### 1. GPT-1: Pretrain + Fine-tune

**方法：** 无监督预训练（next word prediction on BookCorpus）→ 有监督 fine-tuning（具体任务）

**和 L11 讲的一样：** 加分类层，用标注数据继续训练整个网络。

**局限：** 每个任务都需要单独 fine-tune。模型本身不能直接"做任务"。

---

### 2. GPT-2: Zero-shot Learning 涌现

**变化：** 模型更大（117M → 1.5B），数据更多（4.6GB → 40GB WebText）。

**涌现能力：Zero-shot learning**
- 不需要任何 fine-tuning，不需要任何示例
- 直接给模型一个任务描述，它就能做
- 例：直接说 "TL;DR:" 在一段文本后面，模型就会生成摘要

**解决了什么：** 不再需要为每个任务收集标注数据和 fine-tune。

**局限：** Zero-shot 效果不稳定，复杂任务做不好。

---

### 3. GPT-3: Few-shot / In-Context Learning 涌现

**变化：** 模型巨大（175B），数据海量（600GB+）。

**涌现能力：In-Context Learning (ICL)**
- 在 prompt 中给几个输入-输出示例（demonstrations），模型就能学会任务模式
- **没有梯度更新**——不是 fine-tuning，只是把示例放在输入里

```
Translate English to French:
sea otter => loutre de mer
peppermint => menthe poivree
cheese => 
```

模型输出: "fromage"

**术语：**
- Zero-shot: 只给任务描述，不给示例
- One-shot: 给1个示例
- Few-shot: 给几个示例

**关键理解：** ICL 不改变模型参数。模型只是利用了 context window 里的"模式"——它在 pretrain 时见过类似格式的文本，所以能"续写"这种模式。

**局限：**
- 复杂推理任务（多步推理）仍然做不好
- 模型不会检查自己的答案
- 可能输出事实错误（hallucination）

---

### 4. ChatGPT: RLHF (Reinforcement Learning from Human Feedback)

**问题：** GPT-3 虽然能力强，但经常：
- 不遵循指令（你问问题它可能继续补全而不是回答）
- 生成有害/有偏见的内容
- 输出格式不符合人类期望

**方法：在 GPT-3 基础上加 RLHF**

```
GPT-3 → RLHF → InstructGPT/GPT-3.5 → 更多 RLHF + Safety → ChatGPT
```

**RLHF 简要流程（详细在 L17-18）：**
1. 人类标注员给 GPT-3 的多个输出打分/排序
2. 用这些排序训练一个 reward model（学习"什么是好的回答"）
3. 用 reward model 做强化学习，让 GPT-3 的输出朝"人类偏好"方向优化

**解决了什么：**
- 模型学会遵循指令（问什么答什么）
- 减少有害输出
- 输出风格符合人类期望（有结构、有礼貌等）

**关键理解：** RLHF 不教模型新知识——知识在 pretrain 阶段已经学到了。RLHF 教的是"如何展示你知道的东西"和"什么不该说"。

---

### 5. GPT-2 架构变化（相比 GPT-1）

GPT-1:
```
Input → Masked Multi-Head Attention → Add & Norm → FFN → Add & Norm → Output
```

GPT-2 (Pre-Norm 架构):
```
Input → Layer Norm → Masked Multi-Head Attention → Add → Layer Norm → FFN → Add → Output
```

区别：Layer Norm 放在 attention/FFN **之前**（Pre-Norm）而不是之后（Post-Norm）。经验发现 Pre-Norm 训练更稳定，尤其对深层网络。

---

### Scaling Laws

更大的模型 + 更多数据 + 更多计算 → 性能持续提升（似乎没有见顶的迹象）。

这是 LLM 军备竞赛的理论基础：只要继续 scale up，模型就会继续变强。

---

### 总结

```
GPT-1: pretrain + fine-tune（每个任务单独适配）
  ↓ scale up
GPT-2: zero-shot 涌现（不需要 fine-tune 也能做一些任务）
  ↓ scale up more
GPT-3: few-shot / in-context learning 涌现（给几个例子就能做新任务）
  ↓ + RLHF
ChatGPT: 遵循指令、安全、符合人类偏好
```

每一步的"进化"都不是架构变化（都是 decoder-only Transformer），而是 **规模 + 训练策略** 的变化。

---

## 手算案例

### 案例1: Zero-shot vs Few-shot vs Fine-tuning 区分

**题目：** 以下哪种方法更新了模型参数？

| 方法 | 更新参数？ | 需要标注数据？ |
|------|-----------|-------------|
| Fine-tuning | YES | YES（大量） |
| Zero-shot prompting | NO | NO |
| Few-shot (ICL) | NO | 只需几个示例（放在prompt里） |

**关键：** In-context learning 看起来像在"学"，但模型参数完全没变。它只是利用了 context 中的模式做推理。

---

### 案例2: In-Context Learning 的 prompt 构造

**题目：** 你想让 GPT-3 做情感分类。构造 few-shot prompt。

```
Classify the sentiment:
"I love this movie" -> Positive
"This was terrible" -> Negative  
"The food was okay" -> Neutral
"Best day of my life" -> 
```

模型会输出: "Positive"

**注意：** 没有 fine-tuning。模型通过 prompt 中的模式识别出"这是分类任务，格式是 text -> label"，然后续写最后一行。

---

### 案例3: 参数量估算（GPT-3 scale）

**题目：** GPT-3 有 96 层，hidden dimension d=12288，vocabulary=50257。估算 attention 部分的参数量（单层）。

**手算：**

每层 attention:
- Q, K, V 投影: 3 x (d x d) = 3 x 12288^2 = 3 x 150,994,944 = 452,984,832
- Output 投影: d x d = 150,994,944

单层 attention 参数 = 452,984,832 + 150,994,944 = 约 **604M**

96 层: 604M x 96 = **58B**（仅 attention 部分就 58B，加上 FFN 和 embedding 总共 175B）

---

### 案例4: RLHF 前后对比

**题目：** 用户输入 "Tell me about the capital of Australia"。

**GPT-3 (pretrain only, 无 RLHF):**
可能输出:
```
"Tell me about the capital of Australia and its history. The capital of Australia is Canberra, which was..."
```
（它在"续写"这段文本，不是在回答问题）

**ChatGPT (GPT-3 + RLHF):**
```
"The capital of Australia is Canberra. It became the capital in 1927..."
```
（直接回答问题，结构清晰）

**区别：** RLHF 教会了模型"用户在问问题时期望得到直接答案"这个行为模式。知识本身（Canberra 是首都）在 pretrain 时就已经学到了。

---

### 案例5: Scaling 的效果

**题目：** 在 few-shot 设置下，模型大小对任务准确率的影响：

| 模型 | 参数量 | 翻译 (BLEU) | 算术 (accuracy) |
|------|--------|------------|----------------|
| GPT-3 Small | 125M | 11.4 | 1.2% |
| GPT-3 Medium | 1.3B | 18.6 | 3.8% |
| GPT-3 Large | 175B | 34.5 | 46.7% |

**观察：**
- 翻译随规模线性提升
- 算术在小模型几乎不工作(1.2%)，到 175B 突然跳到 46.7% → 这就是**涌现**（emergence）
- 不是所有能力都线性增长——有些能力在某个规模阈值突然出现
