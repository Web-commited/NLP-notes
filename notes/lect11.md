# Lecture 11: Pretrained Models

## 知识点总结（问题→方法→局限 循环结构）

### 起始问题：为什么只预训练 embedding 层不够？

回顾 L10：预训练 word vectors（Word2Vec）可以初始化网络的第一层 → 下游任务效果提升。

但问题是：只有第一层用了预训练参数，**其余所有层仍然是随机初始化的**。

→ 能不能**预训练整个网络**，然后用于下游任务？

这就是 **pretrain-finetune paradigm**（预训练-微调范式）。

---

### 三大架构

| 模型 | 架构 | Attention 方向 | 预训练目标 | 擅长 |
|------|------|--------------|-----------|------|
| GPT | Decoder | 单向（只看左边） | Next word prediction | 生成 |
| BERT | Encoder | 双向（看左右） | Masked word prediction | 分类/理解 |
| T5 | Encoder-Decoder | Encoder 双向 + Decoder 单向 | Span corruption | 两者兼顾 |

---

## 1. GPT（Decoder-only）

### 结构
- Transformer decoder（unidirectional/causal attention）
- GPT-1: 12 层, 110M 参数, BPE tokenization
- 预训练语料：BookCorpus（7000 本书，长篇连续文本）

### 预训练目标
和 L9 讲的一样：**predict next word**（标准语言模型目标）

### Fine-tuning（如何适配下游任务）

1. 在预训练好的 GPT 顶部加一个**随机初始化的分类层** W_y
2. 用下游任务的数据**继续训练整个网络**（所有参数都更新）

**分类任务（如情感分析）：**
```
输入: <s> I love pizza! <e>
      ↓ 过完整个 Transformer
取最后一个 token 的 contextual representation h_n
y = softmax(h_n × W_y) → [positive: 0.4, neutral: 0.1, negative: 0.5]
Loss = -log(P(positive))
```

**生成任务（如 QA）：**
```
输入: Who invented the Turing Machine?
输出: Alan Turing（逐 token 生成）
Loss = logprob(Alan) + logprob(Turing)
```

### 优点
- 能做分类和生成

### 局限
- 单向 attention → 每个词只看左边 → contextual representation 不如双向的全面
- 分类任务不如 BERT

---

## 2. BERT（Encoder-only）

### 和 GPT 的核心区别

**GPT（单向）：** 预测 "her" 时只看 [I, made]
```
I → made → her → duck
→    →     →
```

**BERT（双向）：** 预测 "her" 时看 [I, made] 和 [duck]
```
I ↔ made ↔ her ↔ duck
```

每个词同时 attend to 左右两边的所有词 → 更强的 contextual representation。

### 预训练目标：Masked Language Model (MLM)

随机遮住 k% 的 token（通常 15%），让模型预测被遮住的词：

```
输入: The cat [MASK] on the mat
预测: [MASK] → sat
```

**为什么不能用 next word prediction？** 因为双向 attention 能看到未来的词——如果目标是预测下一个词，模型直接"偷看"答案了。Masking 解决了这个问题。

### 训练细节
- Tokenization: WordPiece（类似 BPE）
- BERT-base: 12 层, 110M 参数
- BERT-large: 24 层, 340M 参数
- 语料: Wikipedia + BookCorpus

### Fine-tuning

和 GPT 类似，但用 **[CLS] token** 的表示做分类：

```
输入: [CLS] This movie is great [SEP]
      ↓ 过 BERT
取 [CLS] 的 contextual representation
y = softmax(h_CLS × W_y) → [spam: 0.1, not_spam: 0.9]
```

**为什么用 [CLS]？** 因为双向 attention 下，[CLS] 能 attend to 整个句子的所有词，它的表示聚合了全句信息。

### 优点
- 双向 → 更强的 contextual understanding → 分类任务 SOTA

### 局限
- **不能做生成**——因为它训练时看到了双向上下文，没有学过"从左到右逐步生成"
- 只能做分类/填空/抽取类任务

---

## 3. Encoder vs Decoder 总结

| | Encoder（BERT） | Decoder（GPT） |
|--|----------------|---------------|
| Attention | 双向（看全部） | 单向（只看左） |
| 预训练目标 | Masked LM | Next word prediction |
| 分类任务 | ✅ 强 | △ 可以但不如 BERT |
| 生成任务 | ❌ 不行 | ✅ 强 |
| 代表 token | [CLS] | 最后一个 token |

---

## 4. T5（Encoder-Decoder）

### 动机
想结合两者优势：encoder 的强理解力 + decoder 的生成能力。

### 结构
- **Encoder：** 双向 attention，处理输入
- **Decoder：** 单向 attention + **cross-attention**（attend to encoder 的输出），生成输出

### Cross-Attention（新概念）

Decoder 的每一层，除了 causal self-attention（看已生成的 token），还有一层 cross-attention：
- Query = decoder 当前步的表示
- Key, Value = encoder 最后一层对输入所有词的表示

这样 decoder 在生成每个 token 时，都能"回看"原始输入。

### 预训练目标：Span Corruption

随机删除输入中的若干连续 span，让模型还原：

```
输入（encoder）: Thank you <X> me to your party <Y> week
输出（decoder）: <X> for inviting <Y> last <Z>
```

`<X>`, `<Y>` 是 sentinel tokens（占位符），decoder 逐个还原被删除的内容。

### Fine-tuning：Text-to-Text

**所有任务统一框架：** 输入是文本 → 输出也是文本

```
翻译: "translate English to German: That is good" → "Das ist gut."
摘要: "summarize: [长文本]" → "[短摘要]"
分类: "sentiment: I love it" → "positive"
```

不需要为每个任务设计不同的 output head——所有任务都是"输入文本 → 生成文本"。

### 规模
- Small (60M) → Base (220M) → Large (770M) → 3B → 11B
- 最大模型在很多任务上接近人类水平

---

## 5. Pretrain-Finetune 范式总结

```
Step 1: Pretrain（大规模无标注数据，学通用语言能力）
  → 语料：整个互联网/维基百科/书籍
  → 目标：next word / masked word / span corruption
  → 成本：几百万美元，几周到几个月

Step 2: Fine-tune（小规模有标注数据，适配具体任务）
  → 语料：几千到几万条标注数据
  → 目标：具体任务的 loss
  → 成本：几小时，一块 GPU
```

**为什么这么有效：** 预训练阶段学到了语法、语义、世界知识等通用能力。Fine-tune 只需要教它"把这些能力用在具体任务上"。

---

## 手算案例

### 案例1: Masked Language Model 预测

**题目：** 输入 "[CLS] The cat [MASK] on the mat [SEP]"。BERT 对 [MASK] 位置的 softmax 输出：

| 词 | 概率 |
|----|------|
| sat | 0.45 |
| slept | 0.20 |
| is | 0.15 |
| jumped | 0.10 |
| the | 0.05 |
| dog | 0.05 |

真实答案是 "sat"。计算 loss。

**手算：**

Loss = -log(P(sat)) = -log(0.45) = **0.799**

如果模型更确信：P(sat) = 0.9 → loss = -log(0.9) = 0.105（更小 = 更好）

---

### 案例2: GPT Fine-tuning for Classification

**题目：** GPT fine-tuned for 3-class sentiment。最后一个 token 的 hidden state h = [0.5, -0.3, 0.8]（简化为3维）。分类权重 W_y = [[1,0,-1],[0,1,0],[-1,0,1]]（3×3，因为3类）。

计算预测的类别。

**手算：**

```
logits = h × W_y = [0.5, -0.3, 0.8] × [[1,0,-1],[0,1,0],[-1,0,1]]

logit_class1 = 0.5×1 + (-0.3)×0 + 0.8×(-1) = 0.5 - 0.8 = -0.3
logit_class2 = 0.5×0 + (-0.3)×1 + 0.8×0 = -0.3
logit_class3 = 0.5×(-1) + (-0.3)×0 + 0.8×1 = -0.5 + 0.8 = 0.3
```

logits = [-0.3, -0.3, 0.3]

Softmax:
```
e^(-0.3) = 0.741
e^(-0.3) = 0.741
e^(0.3) = 1.350

sum = 0.741 + 0.741 + 1.350 = 2.832

P(class1) = 0.741/2.832 = 0.262
P(class2) = 0.741/2.832 = 0.262
P(class3) = 1.350/2.832 = 0.477
```

预测：**class 3**（概率最高 0.477）

---

### 案例3: Encoder vs Decoder — 哪个能做什么

**题目：** 判断以下任务应该用 Encoder (BERT)、Decoder (GPT) 还是 Encoder-Decoder (T5)：

| 任务 | 最佳架构 | 原因 |
|------|---------|------|
| 垃圾邮件检测 | BERT (Encoder) | 分类任务，双向理解更强 |
| 写诗/续写故事 | GPT (Decoder) | 纯生成任务，需要从左到右生成 |
| 英→法翻译 | T5 (Enc-Dec) | 输入和输出都是文本，需要理解原文 + 生成译文 |
| 命名实体识别 | BERT (Encoder) | 序列标注，每个词需要双向上下文 |
| 文本摘要 | T5 (Enc-Dec) | 需要理解长文 + 生成短摘要 |
| 对话/聊天 | GPT (Decoder) | 逐步生成回复 |

---

### 案例4: [CLS] token 的作用

**题目：** 为什么 BERT 用 [CLS] 做分类而不是用句子中某个具体词？

**答案：**

[CLS] 是一个**没有自身语义**的特殊 token，放在句首。因为 BERT 是双向 attention：
- [CLS] 可以 attend to 句子中所有词
- 所有词也可以 attend to [CLS]

经过多层 Transformer 后，[CLS] 的 contextual representation 变成了整个句子的**聚合表示**——类似于一个"句子向量"。

如果用某个具体词（如 "pizza"）做分类，那个表示会偏向那个词的语义，不能代表整句。[CLS] 因为没有自己的语义负担，可以专心做"全句聚合器"。

---

### 案例5: Span Corruption（T5 预训练）

**题目：** 原始句子："I went to the store to buy some milk yesterday"。随机选择了两个 span 被 mask：

- Span 1: "to the store"
- Span 2: "some milk"

写出 encoder 输入和 decoder 目标。

**答案：**

Encoder 输入:
```
I went <X> to buy <Y> yesterday
```

Decoder 目标:
```
<X> to the store <Y> some milk <Z>
```

Decoder 的 loss = 所有还原词的 log probability 之和。
