# Lecture 9: Transformer

## 知识点总结（问题→方法→局限 循环结构）

### 起始问题：RNN 的顺序处理为什么是根本瓶颈？

RNN 必须从左到右一步步处理：要算 s3 就必须先算 s1 和 s2。即使有多个 GPU，也无法并行化。这直接限制了训练速度和模型规模的扩展。

→ 我们需要一种架构，让每个位置的计算互相独立，可以并行。

---

### 1. Transformer 的核心思想

**方法：** 去掉 recurrence，用 **attention** 捕捉词之间的依赖。

- 每个词独立地"关注"前面的所有词
- 各位置计算互不依赖 → **完全并行化**
- 不再有 state vector 在节点之间传递

---

### 2. Self-Attention（自注意力机制）

**问题：** 没有了 state transfer，怎么让一个词"看到"前面的词？

**方法：Query-Key-Value 比较**

每个词的 embedding 被线性投影成三个向量：
- **Query (Q)**：我在找什么信息？
- **Key (K)**：我能提供什么信息？
- **Value (V)**：我实际携带什么信息？

**计算过程：**

1. 对目标词的 query 与所有前文词的 key 做点积 → 得到 attention weights（相关性分数）
2. Softmax 归一化为概率分布
3. 用这些 weights 对所有 value 向量做加权求和 → 得到目标词的 **contextual representation**

```
Attention(Q, K, V) = softmax(Q × K^T / √dk) × V
```

- √dk 是 scaling factor，防止点积值过大导致 softmax 饱和

**直觉例子：** 句子 "I made her duck"，计算 "her" 的表示：
- her 的 query 和 I 的 key 比较 → weight = 0.1（不太相关）
- her 的 query 和 made 的 key 比较 → weight = 0.3（中等相关）
- her 的 query 和 her 自己的 key 比较 → weight = 0.6（最相关）
- h_her = 0.1×v_I + 0.3×v_made + 0.6×v_her

**关键：Causal Masking（因果遮罩）**
- 做语言模型时，每个词**只能看前面的词，不能看后面的词**
- 实现方式：对未来位置的 attention score 设为 -∞（softmax 后变成 0）

---

### 3. Multi-Head Attention

**问题：** 词之间有多种关系（句法、语义、指代等），一个 attention head 捕捉不全。

**方法：** 并行跑多个独立的 attention head（各有自己的 Q/K/V 投影矩阵），最后拼接 + 下投影。

- 比如 h=4 个 head，每个 head 输出维度 dv
- 拼接后维度 = h × dv
- 再用一个矩阵投射回原始维度 d

**每个 head 可以学到不同类型的关系：** 一个可能关注句法（名词-动词一致），另一个关注语义（同义词），另一个关注指代（"it" 指什么）。

---

### 4. Transformer Block（完整结构）

一个 transformer block 包含：

```
输入 X (N × d)
  │
  ▼
① Multi-Head Attention → T1
  │
  ▼
② Residual Connection: T2 = X + T1
  │
  ▼
③ Layer Normalization: T3 = LayerNorm(T2)
  │
  ▼
④ Feed-Forward Network: T4 = FF(T3)   [expand d → d_ff → compress back to d]
  │
  ▼
⑤ Residual Connection: T5 = T3 + T4
  │
  ▼
⑥ Layer Normalization: H = LayerNorm(T5)
  │
  ▼
输出 H (N × d)    ← 维度不变！可以堆叠
```

**各组件的作用：**

| 组件 | 作用 |
|------|------|
| Multi-Head Attention | 捕捉词间依赖，建立 contextual representation |
| Feed-Forward Network | 对每个位置独立做非线性变换（expand → compress），增加表达能力 |
| Residual Connection | 直接把输入加到输出，帮助梯度传播，允许深层堆叠 |
| Layer Normalization | 正则化——对向量做 z-score（减均值除标准差），防止激活值爆炸 |

**Layer Norm 公式：**
```
x̂ = (x - μ) / σ
LayerNorm = α × x̂ + β     (α, β 是可学习参数)
```

**注意：** Transformer 不用 dropout（至少在这门课的 framing 里），用 Layer Norm 做正则化。

---

### 5. 堆叠（Stacking）

- 因为输入输出维度相同（都是 N × d），可以无限堆叠
- 更多层 = 更深的 contextual representation
- GPT-3 有 96 层，现代模型可能数百层
- Residual connections 是能堆这么多层的关键（否则会 vanishing gradient）

---

### 6. Positional Embeddings

**问题：** Self-attention 的 dot product **不关心词序**。"I made her" 和 "made I her" 对 attention 来说结果一样——因为 Q·K 只看向量本身，不看位置。

**方法：** 在输入时把**位置信息**加到词嵌入上：

```
X = word_embedding + position_embedding
```

**Position embedding 怎么来：** 用正弦/余弦函数（sinusoidal）对每个位置生成一个固定向量。

- 每个维度用不同频率的 sin/cos
- 位置0、位置1、位置10 各有不同的向量
- 优点：可以外推到训练时没见过的更长序列（函数无限延伸）

---

### 7. 训练（Language Model Head）

和 RNN LM 完全一样的套路：

1. 取最后一层的 contextual representation h_i
2. 用 unembedding 矩阵 E 投射回词表空间（d → |V|）
3. Softmax 得到下一个词的概率分布
4. 计算 -log P(correct_next_word)
5. 所有位置的 loss 加起来，backprop 更新参数

**Unembedding matrix 有时和 input embedding matrix 是同一个**（weight tying），但不总是。

---

### 8. 和 N-gram 的关系

Transformer LM 本质上**也是固定上下文窗口**的模型（不像 RNN 理论上可以无限长）。

但区别：
- N-gram 窗口：2-5 个词
- Transformer 窗口：训练时 100K tokens，推理时可达 1M tokens
- 窗口大到足以放入整篇论文，固定长度的限制在实际中不再是问题

---

### Transformer vs RNN 对比

| | RNN/LSTM | Transformer |
|--|----------|-------------|
| 并行化 | 不能（顺序依赖） | 完全并行 |
| 长距离依赖 | LSTM 缓解但不根治 | Attention 直接连接任意两个位置 |
| 深层堆叠 | 困难 | Residual + LayerNorm 使深层可行 |
| 训练速度 | 慢 | 快（可用大量 GPU） |
| 位置信息 | 隐式（处理顺序） | 必须显式加入（positional embedding） |
| 扩展性 | 差 | 极好（现代 LLM 全部基于 Transformer） |

---

### 总结

Transformer = Multi-Head Attention + FFN + Residual + LayerNorm + Positional Embedding。核心创新是用 attention 替代 recurrence，实现并行化训练。这使得模型能扩展到极大规模（百亿参数、万亿 token 训练数据），直接催生了 GPT、BERT 等现代 LLM。

---

## 手算案例

### 案例1: Self-Attention 单步计算（核心考点）

**题目：** 3个词 w1, w2, w3，维度 dk = dv = 2。已知 Q、K、V 向量：

```
Q（w3 的 query）= [1, 0]

K1（w1 的 key）= [0, 1]
K2（w2 的 key）= [1, 1]
K3（w3 的 key）= [1, 0]

V1 = [1, 0]
V2 = [0, 1]
V3 = [1, 1]
```

计算 w3 的 contextual representation（即 h3）。

**手算：**

**Step 1: Query-Key 点积**
```
score(w3, w1) = Q · K1 = [1,0] · [0,1] = 0
score(w3, w2) = Q · K2 = [1,0] · [1,1] = 1
score(w3, w3) = Q · K3 = [1,0] · [1,0] = 1
```

**Step 2: Scaled（除以 √dk = √2 ≈ 1.414）**
```
0 / 1.414 = 0
1 / 1.414 = 0.707
1 / 1.414 = 0.707
```

**Step 3: Softmax**
```
e^0 = 1.0
e^0.707 = 2.028
e^0.707 = 2.028

sum = 1.0 + 2.028 + 2.028 = 5.056

α1 = 1.0 / 5.056 = 0.198
α2 = 2.028 / 5.056 = 0.401
α3 = 2.028 / 5.056 = 0.401
```

**Step 4: 加权求和 Value**
```
h3 = α1×V1 + α2×V2 + α3×V3
   = 0.198×[1,0] + 0.401×[0,1] + 0.401×[1,1]
   = [0.198, 0] + [0, 0.401] + [0.401, 0.401]
   = [0.599, 0.802]
```

**结果：** h3 = [0.599, 0.802]

这就是 w3 的 contextual representation——融合了 w1、w2、w3 的信息，其中 w2 和 w3 贡献最大（attention weight 各 0.401）。

---

### 案例2: Causal Masking

**题目：** 同样的设置，但现在计算 w2 的表示。w2 只能看 w1 和自己（不能看 w3）。

Q（w2 的 query）= [0, 1]（假设）

**手算：**

Score:
```
score(w2, w1) = [0,1] · [0,1] = 1
score(w2, w2) = [0,1] · [1,1] = 1
score(w2, w3) = MASKED → -∞
```

Scaled: 1/1.414 = 0.707, 0.707, -∞

Softmax（忽略 -∞ 项）:
```
e^0.707 = 2.028
e^0.707 = 2.028
e^(-∞) = 0

sum = 2.028 + 2.028 + 0 = 4.056

α1 = 2.028 / 4.056 = 0.5
α2 = 2.028 / 4.056 = 0.5
α3 = 0
```

h2 = 0.5×V1 + 0.5×V2 + 0×V3 = 0.5×[1,0] + 0.5×[0,1] = **[0.5, 0.5]**

w3 完全不参与计算——这就是 causal mask 的效果。

---

### 案例3: Multi-Head Attention 维度计算

**题目：** 模型维度 d = 512，4 个 head。每个 head 的 dk = dv = ?

**手算：**

每个 head 的维度 = d / h = 512 / 4 = **128**

所以 dk = dv = 128。

4 个 head 各输出 128 维 → 拼接 = 4 × 128 = 512 维 → 投射矩阵 W_O（512×512）→ 输出 512 维 ✅

---

### 案例4: Residual Connection + Layer Norm

**题目：** 输入 x = [2, 4, 6]，经过 attention 得到 T1 = [1, -1, 0]。计算 residual + layer norm。

**手算：**

**Residual:**
```
T2 = x + T1 = [2+1, 4+(-1), 6+0] = [3, 3, 6]
```

**Layer Norm（假设 α=1, β=0）:**
```
μ = (3 + 3 + 6) / 3 = 4
σ = √[((3-4)² + (3-4)² + (6-4)²) / 3] = √[(1+1+4)/3] = √2 = 1.414

x̂ = (T2 - μ) / σ = [(3-4)/1.414, (3-4)/1.414, (6-4)/1.414]
   = [-0.707, -0.707, 1.414]
```

**结果：** LayerNorm(T2) = [-0.707, -0.707, 1.414]

均值 = 0，标准差 = 1 ✅

---

### 案例5: 为什么需要 Positional Embedding

**题目：** 两个句子：
- "dog bites man" 
- "man bites dog"

如果没有 positional embedding，Self-Attention 对 "bites" 产生的 contextual representation 会有区别吗？

**答案：** **不会有区别。**

因为 attention 是做 Q·K 点积——"bites" 和 "dog" 的点积分数不取决于 "dog" 在位置1还是位置3。同样，"bites" 和 "man" 的点积也不变。

加权求和的结果完全相同，因为参与的 key 和 value 向量不变，只是物理位置不同。

**加了 positional embedding 后：**
- 位置1的 "dog" 的输入 = v(dog) + pos(1)
- 位置3的 "dog" 的输入 = v(dog) + pos(3)

这两个输入向量不同 → 投射出的 K、V 向量也不同 → attention score 就不同了。

---

### 案例6: 参数量估算

**题目：** Transformer LM：d = 768, h = 12 heads, L = 12 layers, |V| = 30000, d_ff = 3072。估算总参数量。

**手算：**

**每个 Transformer Block：**

1. Multi-Head Attention:
   - Q/K/V 投影：3 × (d × d) = 3 × 768² = **1,769,472**
   - Output 投影：d × d = 768² = **589,824**
   - 合计 attention: **2,359,296**

2. Feed-Forward:
   - 第一层：d × d_ff = 768 × 3072 = **2,359,296**
   - 第二层：d_ff × d = 3072 × 768 = **2,359,296**
   - 合计 FF: **4,718,592**

3. Layer Norm（2个）: 2 × 2 × d = 2 × 2 × 768 = **3,072**（很小，忽略不计）

每层合计 ≈ 2.36M + 4.72M ≈ **7.08M**

**12 层：** 7.08M × 12 ≈ **85M**

**Embedding 层：** |V| × d = 30000 × 768 = **23M**

**总计 ≈ 85M + 23M ≈ 108M 参数**

（这大约是 BERT-base 的规模）
