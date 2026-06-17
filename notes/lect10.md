很多维，有很多维度，然后也比较稀疏。所以我们要做奇异值分解来去把那个让它在最有特点的方向，把它拍扁。啊，这样的，然后去降维，然后我们可# Lecture 10: Word Embeddings

## 知识点总结（问题→方法→局限 循环结构）

### 起始问题：如何用向量表示一个词的"含义"？

**核心哲学（Distributional Hypothesis）：** "You shall know a word by the company it keeps" — 一个词的意思由它的上下文决定。

- 如果两个词出现在相似的上下文中，它们的意思就相似
- 例：你不认识 "tezgüino"，但看到它出现在 "A bottle of ___ is on the table" 和 "Don't have ___ before you drive" 中，你就知道它是某种酒

---

### 方法概览

两大类方法产生 word vectors：
1. **Count-based methods**（基于共现统计）
2. **Neural methods**（基于预测任务训练）

---

## Part 1: Count-Based Methods

### 1a. Document as Context（文档级共现）

**方法：Vector Space Model (VSM)**

构建 term-document 矩阵：行 = 词，列 = 文档，值 = 该词在该文档中的频率。

每个词的向量 = 它在各文档中的出现模式。如果两个词总是在相同的文档中出现，它们的向量相似。

**局限：** 原始频率被高频词主导（"the" 到处出现）。

---

### 1b. TF-IDF 加权

**问题：** 高频词（the, is, a）在所有文档中都出现，掩盖了真正有意义的词。

**方法：** 用 TF-IDF 加权代替原始频率：

```
tf-idf(w, d) = tf(w, d) × idf(w)
idf(w) = log(|D| / df_w)
```

- tf = 词 w 在文档 d 中的频率
- idf = 逆文档频率，|D| = 总文档数，df_w = 包含词 w 的文档数
- 越多文档包含这个词 → idf 越低 → 降权

**解决了什么：** 高频功能词被降权，区分性强的词被保留。

---

### 1c. Words as Context（词窗口级共现）

**方法：** 构建 word-word 共现矩阵：行和列都是词，值 = 两个词在窗口 N 内共同出现的次数。

**局限：** 同样被高频词主导——"the" 和什么词都共现。但这里不能用 tf-idf（因为不是 term-document 矩阵了）。

---

### 1d. PMI（Pointwise Mutual Information）

**问题：** 词-词共现矩阵中高频词主导。

**方法：** 用 PMI 衡量两个词的共现是否超出独立假设的预期：

```
PMI(x, y) = log2 [ P(x,y) / (P(x) × P(y)) ]
```

- P(x,y) = count(x,y) / 总共现对数
- P(x) = count(x) / 总数
- P(y) = count(y) / 总数

**直觉：**
- PMI > 0 → 这两个词共现比预期多（有关联）
- PMI = 0 → 共现频率符合独立假设（无特别关联）
- PMI < 0 → 共现比预期少（互相回避）

**实践中用 PPMI**（Positive PMI）：把负值截断为 0（因为负 PMI 不可靠且稀疏）。

---

### 1e. SVD 降维（Latent Semantic Analysis）

**问题：** 无论是 tf-idf 矩阵还是 PPMI 矩阵，都是超高维（|V| 或 |D| 维）且稀疏的。

**方法：** 对矩阵做 SVD（奇异值分解），然后只保留前 k 个维度：

```
A = U × Σ × V^T

截断到 k 维：取 U 的前 k 列 → 每个词得到一个 k 维稠密向量
```

**解决了什么：**
- 降维（从几万维 → 100~5000 维）
- 去噪（小奇异值对应噪声）
- 得到稠密向量（不再稀疏）

**这就是 LSA（Latent Semantic Analysis）。**

---

## Part 2: Neural Methods

### 2a. 回顾：作为副产品的 Word Embeddings

L7/8/9 里的 FFNN LM、RNN LM、Transformer 都会产生 word embeddings——但那些模型的目标是做语言建模/分类，embedding 只是副产品。

**问题：** 能不能设计一个模型，**唯一目标就是学好 word embeddings**？要求：无监督 + 高效。

---

### 2b. Word2Vec — Skip-gram

**核心思想：** 给定目标词，预测它周围窗口内的词。

例：句子 "... life he **rests** in peace ..."，窗口 L=2：
- 给定 "rests"，预测 "life"、"he"、"in"、"peace"

**模型：**

```
P(context_word | target_word) = exp(W_target · C_context) / Σ_u∈V exp(W_target · C_u)
```

- W = target word 的 embedding 矩阵（|V| × d）
- C = context word 的 embedding 矩阵（d × |V|）
- 两套 embedding！最终通常用 W 作为词向量

**两种变体：**
- **Skip-gram：** 给定 target word，预测 context words（一对多）
- **CBOW：** 给定 context words，预测 target word（多对一）

---

### 2c. Negative Sampling（关键加速技巧）

**问题：** Softmax 分母要对整个词表 |V| 求和（50K 次 exp + dot product），每个训练样本都这么做太慢。

**方法：** 把多分类问题简化为二分类：
- 真实 context pair (rests, life) → label = 1（正样本）
- 随机采样的 pair (rests, aardvark) → label = 0（负样本）
- 用 sigmoid 代替 softmax

```
P(+|w, c) = σ(w · c) = 1 / (1 + e^(-w·c))
P(-|w, c) = 1 - σ(w · c)
```

**Loss（每个正样本 + k 个负样本）：**

```
L = log P(+|w, c) + Σ_{i=1}^{k} log P(-|w, n_i)
```

**解决了什么：** 从 O(|V|) 降到 O(k)，k 通常 = 5~15。可以在超大语料上高效训练。

---

## Part 3: Evaluation

### Word Similarity（词相似度）
- 用 cosine similarity 衡量两个词向量的相似度
- 和人类打分对比（如 WordSim-353, SimLex-999）

### Word Analogy（词类比）
- "Man is to King as Woman is to ???"
- v(???) = v(Woman) - v(Man) + v(King)
- 找余弦距离最近的词 → 应该得到 "Queen"
- 说明 embedding 空间中有规律的线性结构

### Downstream Tasks（最终评估）
- 把 pretrained word vectors 用作下游任务的输入特征
- 或用它初始化神经网络的 embedding 层
- 实际任务表现是最好的评估方式

---

### 总结 & 历史脉络

```
Count-based (LSA/PMI+SVD) → Word2Vec/GloVe → 作为 LM 副产品的 embedding → Pretrained 整个模型（BERT/GPT）
```

- Count-based：直觉简单，但高维稀疏
- Word2Vec：高效、稠密、效果好
- 但都是**静态的**——一个词只有一个向量（"bank" 做河岸和银行时向量相同）
- → L11 会讲 pretrained models（BERT/GPT），它们产生 **contextualized embeddings**（同一个词在不同句子中有不同向量）

**General finding：** Neural embeddings ≥ Count-based embeddings。但如果 count-based 做了 PPMI + SVD 优化，差距其实不大。

---

## 手算案例

### 案例1: TF-IDF 计算

**题目：** 3 篇文档，总文档数 |D| = 3：
- Doc1: "cat dog cat"
- Doc2: "cat bird"
- Doc3: "dog bird bird"

计算 tf-idf(cat, Doc1) 和 tf-idf(bird, Doc3)。

**手算：**

**tf-idf(cat, Doc1):**
- tf(cat, Doc1) = 2（出现2次）
- df(cat) = 2（Doc1 和 Doc2 包含 cat）
- idf(cat) = log(3/2) = log(1.5) = 0.405
- tf-idf = 2 × 0.405 = **0.811**

**tf-idf(bird, Doc3):**
- tf(bird, Doc3) = 2
- df(bird) = 2（Doc2 和 Doc3 包含 bird）
- idf(bird) = log(3/2) = 0.405
- tf-idf = 2 × 0.405 = **0.811**

**对比 "the"（假设出现在所有3篇）：**
- idf(the) = log(3/3) = log(1) = 0 → tf-idf = 0，完全被消除

---

### 案例2: PMI 计算

**题目：** 词-词共现矩阵（窗口内共现次数）：

|  | cat | dog | fish | the |
|--|-----|-----|------|-----|
| **cute** | 10 | 8 | 2 | 50 |
| **big** | 5 | 15 | 12 | 80 |

总共现对数 Σ = 1000（假设）

行和：cute_total = 200, big_total = 300
列和：cat_total = 100, dog_total = 150, the_total = 500

计算 PMI(cute, cat) 和 PMI(cute, the)。

**手算：**

**PMI(cute, cat):**
```
P(cute, cat) = 10/1000 = 0.01
P(cute) = 200/1000 = 0.2
P(cat) = 100/1000 = 0.1

PMI = log2(0.01 / (0.2 × 0.1)) = log2(0.01 / 0.02) = log2(0.5) = -1.0
```

PPMI(cute, cat) = max(0, -1.0) = **0**（共现少于预期）

**PMI(cute, the):**
```
P(cute, the) = 50/1000 = 0.05
P(cute) = 0.2
P(the) = 500/1000 = 0.5

PMI = log2(0.05 / (0.2 × 0.5)) = log2(0.05 / 0.1) = log2(0.5) = -1.0
```

PPMI(cute, the) = **0**

**直觉：** "the" 和所有词共现都多，但 PMI 算出来接近 0 或负数——因为它的高频完全被 P(the) 的高值抵消了。这就是 PMI 对高频词降权的机制。

---

### 案例3: Word2Vec Skip-gram 训练直觉

**题目：** 句子 "the cat sat on the mat"，窗口 L=1。列出所有 (target, context) 正样本对。

**手算：**

| Target | Context（左1 + 右1）|
|--------|-------------------|
| the | cat |
| cat | the, sat |
| sat | cat, on |
| on | sat, the |
| the | on, mat |
| mat | the |

正样本 pairs:
(the, cat), (cat, the), (cat, sat), (sat, cat), (sat, on), (on, sat), (on, the), (the, on), (the, mat), (mat, the)

每个正样本会配 k 个随机负样本（如 k=2）：
- (the, cat) → 正
- (the, aardvark) → 负
- (the, quantum) → 负

模型训练目标：让正样本的 W·C 点积大（sigmoid 接近1），负样本的点积小（sigmoid 接近0）。

---

### 案例4: Word Analogy（向量运算）

**题目：** 已知词向量（简化为2维）：
- v(man) = [1, 1]
- v(woman) = [1, 3]
- v(king) = [3, 1]
- v(queen) = [3, 3]
- v(dog) = [5, 5]

验证 "man:king :: woman:???" = queen。

**手算：**

```
v(?) = v(woman) - v(man) + v(king)
     = [1,3] - [1,1] + [3,1]
     = [0,2] + [3,1]
     = [3, 3]
```

和词表中所有词的余弦相似度比较：
- cos([3,3], v(queen)=[3,3]) = 1.0（完美匹配）
- cos([3,3], v(dog)=[5,5]) = 1.0（方向相同但这里简化了）

实际中维度高（300维），不会这么巧合。但关键是 **v(king) - v(man) ≈ v(queen) - v(woman)**，即"royalty"的方向在 embedding 空间里是一致的。

---

### 案例5: Cosine Similarity

**题目：** v(cat) = [3, 4, 0]，v(dog) = [4, 3, 0]，v(car) = [0, 0, 5]。哪对词更相似？

**手算：**

```
cos(cat, dog) = (3×4 + 4×3 + 0×0) / (√(9+16+0) × √(16+9+0))
             = 24 / (5 × 5) = 24/25 = 0.96

cos(cat, car) = (3×0 + 4×0 + 0×5) / (5 × 5)
             = 0 / 25 = 0.0
```

cat 和 dog 相似度 0.96（很高），cat 和 car 相似度 0.0（正交，完全不相关）。

**直觉：** cat 和 dog 在前两个维度上模式相似（都有值），car 完全在不同的维度上——这就是 embedding 空间里"语义相似 = 向量方向接近"的体现。
