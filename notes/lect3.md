# Lecture 3: N-gram Language Models

## 知识点总结（问题→方法→局限 循环结构）

### 起始问题：如何判断一个词序列的"好坏"？

比如语音识别里，"recognise speech" 和 "wreck a nice beach" 听起来一样，但前者更像正常句子。我们需要一个模型给词序列打分（算概率）——这就是语言模型（Language Model）。

应用：query completion、OCR、机器翻译、摘要、对话系统，也是 ChatGPT 的基础。

---

### 1. 从联合概率到条件概率（数学起点）

**问题：** 我们要算 P(w1, w2, ..., wm)——一整个句子的概率。

**方法：** 用 chain rule 分解：

```
P(w1, w2, ..., wm) = P(w1) × P(w2|w1) × P(w3|w1,w2) × ... × P(wm|w1,...,wm-1)
```

**局限：** 完全不可行。P(w10 | w1...w9) 需要在语料中见过那个完整的9词前缀，可能的历史数量爆炸。

---

### 2. Markov 假设（关键简化）

**问题：** 条件概率依赖整个历史，太长了算不了。

**方法：** 只看前 n-1 个词：

P(wi | w1...wi-1) ≈ P(wi | wi-n+1...wi-1)

这给出 n-gram 模型：
- **Unigram (n=1)**：每个词独立 — P(w1 w2 ... wm) = ∏ P(wi)
- **Bigram (n=2)**：只看前一个词 — P(wi|wi-1)
- **Trigram (n=3)**：看前两个词 — P(wi|wi-2, wi-1)

**局限：** 捕捉不到长距离依赖。比如 "The lecture**s** that took place last week **were**..." 主语和动词隔了很多词，trigram 看不到。

---

### 3. Maximum Likelihood Estimation（怎么算概率）

**问题：** 有了 n-gram 假设，具体概率怎么估计？

**方法：** 从语料里数数：

- Unigram: P(wi) = C(wi) / M （M = 总 token 数）
- Bigram: P(wi|wi-1) = C(wi-1, wi) / C(wi-1)
- N-gram: P(wi|wi-n+1...wi-1) = C(wi-n+1...wi) / C(wi-n+1...wi-1)

用 `<s>` 和 `</s>` 标记句首句尾。

**局限：** 三个问题——
1. 长距离依赖（已说）
2. 数值下溢——连乘很多小概率 → 用 log probability 加法替代
3. 未见 n-gram 的概率 = 0，导致整句概率 = 0 → 需要 smoothing

---

### 4. Smoothing（核心迭代）

**问题：** 未见过的 n-gram 概率为 0，一个零就杀死整句。

---

#### 4a. Laplacian (Add-one) Smoothing

**方法：** 假装每个 n-gram 都多见了 1 次：

- Unigram: P_add1(wi) = (C(wi) + 1) / (M + |V|)
- Bigram: P_add1(wi|wi-1) = (C(wi-1, wi) + 1) / (C(wi-1) + |V|)

**解决了什么：** 没有零概率了。

**局限：** +1 太猛了。从已见事件偷走太多概率给未见事件，严重失真。

---

#### 4b. Add-k Smoothing (Lidstone)

**方法：** 加一个小数 k（如 0.1）而不是 1：

P_addk(wi|wi-2, wi-1) = (C(wi-2, wi-1, wi) + k) / (C(wi-2, wi-1) + k|V|)

**解决了什么：** 比 add-one 失真小。

**局限：** 要手动选 k，且对所有未见 n-gram 的重分配仍然是均匀的（不区分哪些未见事件更可能）。

---

#### 4c. Absolute Discounting

**方法：** 从每个已见 n-gram 的计数里减去一个固定值 D，把减出来的概率质量池化（pooled），再均匀分配给未见 n-gram。

**解决了什么：** 更有原则——明确从已见事件"借"概率。

**局限：** 借来的概率均匀分给所有未见 n-gram，不区分它们之间的差异。

---

#### 4d. Katz Backoff

**方法：** 遇到未见 bigram 时，退回到低阶模型（unigram）。未见 bigram 的概率 ∝ 目标词的 unigram 频率。

```
P_katz(wi|wi-1) =
  (C(wi-1,wi) - D) / C(wi-1),            if C(wi-1,wi) > 0
  α(wi-1) × P(wi) / Σ P(wj) [未见的wj],   otherwise
```

**解决了什么：** 未见 n-gram 不再均匀分配，而是按词本身的常见程度加权。

**局限（经典反例）：**
- "I can't see without my reading ___"
- C(reading, glasses) = C(reading, Francisco) = 0
- 但 C(Francisco) > C(glasses)（因为 "San Francisco" 在语料中超高频）
- Katz backoff 会给 "Francisco" 更高概率 → 明显不对

---

#### 4e. Kneser-Ney Smoothing

**问题：** Katz backoff 用 raw unigram frequency 做回退，但高频不代表能出现在新语境里。

**方法：** 用"多样性"（continuation probability）替代 unigram frequency——一个词能跟多少不同的前文共现。

- "glasses" 出现在很多不同 context 后面（men's glasses, black glasses, buy glasses, safety glasses...）→ 高多样性
- "Francisco" 几乎只出现在 "San" 后面 → 低多样性

公式：
```
P_cont(wi) = |{w'i-1 : C(w'i-1, wi) > 0}| / Σ |{wj-1 : C(wj-1, wj) > 0}|
```

分子 = wi 有多少种不同的前驱词（unique predecessors）

**解决了什么：** 回退分布反映词在新语境中出现的可能性，而不是盲目看总频率。

---

#### 4f. Interpolation

**问题：** Backoff 只在遇到零时才退回低阶，有点浪费信息。

**方法：** 始终混合所有阶的 n-gram：

```
P_IN(wi|wi-1, wi-2) = λ3 × P3(wi|wi-2, wi-1) + λ2 × P2(wi|wi-1) + λ1 × P1(wi)
```

λ1 + λ2 + λ3 = 1，在 held-out data 上学习。

**解决了什么：** 高阶有信息时用高阶，没信息时低阶兜底，两者同时贡献。

---

### 总结

N-gram 是基于计数的语言模型，无需梯度下降，可扩展到大语料。核心限制是无法捕捉长距离依赖 + 数据稀疏。Smoothing 是从"加一"到"Kneser-Ney"逐步精细化的过程，每一步都在解决上一步的"对未见事件分配不合理"的问题。现代语言模型（neural LM）从根本上解决了这些问题（Lecture 7+）。

---

## 手算案例

### 案例1: Bigram MLE（最基本的概率计算）

**题目：** 给定语料：

```
<s> the cat sat </s>
<s> the cat ate </s>
<s> the dog sat </s>
```

计算 bigram 概率 P(cat | the)、P(sat | cat)、P(ate | cat)。

**手算：**

公式：P(wi|wi-1) = C(wi-1, wi) / C(wi-1)

- P(cat | the) = C(the cat) / C(the) = 2 / 3 = **2/3**
  - "the cat" 出现2次，"the dog" 出现1次 → C(the) = 3

- P(sat | cat) = C(cat sat) / C(cat) = 1 / 2 = **1/2**
  - "cat sat" 1次，"cat ate" 1次 → C(cat) = 2

- P(ate | cat) = C(cat ate) / C(cat) = 1 / 2 = **1/2**

---

### 案例2: Trigram 完整句子概率

**题目：** 同一个语料：

```
<s> <s> the cat sat </s>
<s> <s> the cat ate </s>
<s> <s> the dog sat </s>
```

计算 P(the dog sat) 在 trigram 模型下的概率。

**手算：**

P(the dog sat) = P(the|`<s><s>`) × P(dog|`<s>`the) × P(sat|the dog) × P(`</s>`|dog sat)

逐项算：

| 条件概率 | 分子 C(trigram) | 分母 C(bigram context) | 结果 |
|---------|---------------|----------------------|------|
| P(the \| `<s><s>`) | C(`<s><s>`the) = 3 | C(`<s><s>`) = 3 | 3/3 = **1** |
| P(dog \| `<s>`the) | C(`<s>`the dog) = 1 | C(`<s>`the) = 3 | **1/3** |
| P(sat \| the dog) | C(the dog sat) = 1 | C(the dog) = 1 | **1/1** |
| P(`</s>` \| dog sat) | C(dog sat `</s>`) = 1 | C(dog sat) = 1 | **1/1** |

P(the dog sat) = 1 × 1/3 × 1 × 1 = **1/3**

---

### 案例3: Add-one Smoothing

**题目：** 同一个语料，V = {the, cat, dog, sat, ate, `</s>`}，|V| = 6。

计算 add-one smoothed bigram P(dog | cat) — 注意 "cat dog" 从未出现过。

**手算：**

公式：P_add1(wi|wi-1) = (C(wi-1, wi) + 1) / (C(wi-1) + |V|)

- C(cat dog) = 0（从未出现）
- C(cat) = 2（"cat sat" 和 "cat ate"）
- |V| = 6

P_add1(dog | cat) = (0 + 1) / (2 + 6) = **1/8 = 0.125**

**对比不 smoothing：** P(dog | cat) = 0/2 = 0 → 整句死掉

**验证归一化：** P_add1(? | cat) 对所有词求和：
- C(cat the)=0, C(cat cat)=0, C(cat dog)=0, C(cat sat)=1, C(cat ate)=1, C(cat `</s>`)=0
- 分子总和 = (0+1)+(0+1)+(0+1)+(1+1)+(1+1)+(0+1) = 1+1+1+2+2+1 = 8
- 分母 = 2+6 = 8
- 8/8 = 1 ✅

---

### 案例4: Add-k Smoothing

**题目：** 同一个设定，k = 0.5。计算 P_addk(dog | cat)。

**手算：**

P_addk(wi|wi-1) = (C(wi-1, wi) + k) / (C(wi-1) + k|V|)

= (0 + 0.5) / (2 + 0.5×6) = 0.5 / (2 + 3) = 0.5 / 5 = **0.1**

**对比 add-one 的 0.125：** add-k 给未见事件的概率更小（0.1 < 0.125），失真更少。

---

### 案例5: Absolute Discounting

**题目：** 语料同上，D = 0.5。context = "cat"。

已见 bigrams after "cat": {sat(1次), ate(1次)} → 2个已见
未见 bigrams after "cat": {the, cat, dog, `</s>`} → 4个未见

**手算：**

已见事件的概率：
- P(sat | cat) = (C(cat sat) - D) / C(cat) = (1 - 0.5) / 2 = **0.25**
- P(ate | cat) = (C(cat ate) - D) / C(cat) = (1 - 0.5) / 2 = **0.25**

被减掉的总质量 = D × (已见 bigram 种类数) / C(cat) = 0.5 × 2 / 2 = **0.5**

均匀分给4个未见 bigram：
- P(dog | cat) = P(the | cat) = P(cat | cat) = P(`</s>` | cat) = 0.5 / 4 = **0.125**

**验证：** 0.25 + 0.25 + 0.125×4 = 0.5 + 0.5 = 1.0 ✅

---

### 案例6: Katz Backoff

**题目：** 同一个语料，D = 0.5，context = "cat"。未见 bigram 中，用 unigram 回退。

先算 unigram 概率（总 token 数 M = 12，不算 `<s>`，算 `</s>`）：

```
the cat sat </s>    → 4 tokens
the cat ate </s>    → 4 tokens
the dog sat </s>    → 4 tokens
```
M = 12

- C(the)=3, C(cat)=2, C(dog)=1, C(sat)=2, C(ate)=1, C(`</s>`)=3
- P(the)=3/12, P(cat)=2/12, P(dog)=1/12, P(sat)=2/12, P(ate)=1/12, P(`</s>`)=3/12

**未见 bigrams after "cat"：** {the, cat, dog, `</s>`}

它们的 unigram 概率之和：
= P(the) + P(cat) + P(dog) + P(`</s>`) = 3/12 + 2/12 + 1/12 + 3/12 = 9/12

被减掉的质量 α(cat) = 0.5（同案例5）

Katz backoff 分配：

- P_katz(dog | cat) = α(cat) × P(dog) / Σ P(未见) = 0.5 × (1/12) / (9/12) = 0.5 × 1/9 = **0.0556**
- P_katz(the | cat) = 0.5 × (3/12) / (9/12) = 0.5 × 3/9 = **0.1667**
- P_katz(`</s>` | cat) = 0.5 × (3/12) / (9/12) = 0.5 × 3/9 = **0.1667**
- P_katz(cat | cat) = 0.5 × (2/12) / (9/12) = 0.5 × 2/9 = **0.1111**

**验证：** 0.25 + 0.25 + 0.0556 + 0.1667 + 0.1667 + 0.1111 = 1.0 ✅

**问题暴露：** P(the | cat) = 0.1667 很高，因为 "the" 全局频率高。但 "cat the" 在语义上很奇怪——Katz backoff 无法区分这种情况。

---

### 案例7: Kneser-Ney（多样性 vs 频率）

**题目：** 一个新语料：

```
<s> san francisco is nice </s>
<s> san francisco is big </s>
<s> san francisco is old </s>
<s> buy new glasses today </s>
<s> wear red glasses now </s>
```

context = "reading"，C(reading, glasses) = C(reading, francisco) = 0。比较两者在 Katz backoff vs Kneser-Ney 下的分配。

**Katz Backoff（看 unigram 频率）：**
- C(francisco) = 3（出现3次）
- C(glasses) = 2（出现2次）
- → P(francisco) > P(glasses) → Katz 给 "reading francisco" 更高概率 ❌

**Kneser-Ney（看多样性/continuation probability）：**

计算每个词的 unique predecessor 数：
- "francisco"：前面只有 "san" → |predecessors| = **1**
- "glasses"：前面有 "new", "red" → |predecessors| = **2**

P_cont(glasses) > P_cont(francisco)

→ Kneser-Ney 给 "reading glasses" 更高概率 ✅

**直觉：** "francisco" 虽然出现多次，但它几乎只在 "san francisco" 里出现，不太可能出现在新的 context（如 "reading"）后面。"glasses" 虽然总频率低一点，但跟很多不同的词搭配，更"灵活"。

---

### 案例8: Interpolation

**题目：** λ3 = 0.6, λ2 = 0.3, λ1 = 0.1。已知：
- P3(sat | the cat) = 0.5（trigram）
- P2(sat | cat) = 0.5（bigram）
- P1(sat) = 2/12 ≈ 0.167（unigram）

计算 interpolated P(sat | the cat)。

**手算：**

P_IN(sat | the cat) = λ3 × P3 + λ2 × P2 + λ1 × P1
= 0.6 × 0.5 + 0.3 × 0.5 + 0.1 × 0.167
= 0.3 + 0.15 + 0.0167
= **0.4667**

**对比纯 trigram 的 0.5：** interpolation 略微拉低了概率（因为 unigram 给的值较低），但好处是即使 trigram 计数为 0，bigram 和 unigram 仍然能给出非零概率。

---

### 案例9: Log Probability（为什么要用 log）

**题目：** 一个句子的各 bigram 概率为 0.001, 0.002, 0.0005, 0.003。计算句子概率。

**直接乘法：**
0.001 × 0.002 × 0.0005 × 0.003 = 3 × 10^(-12) → 极小，计算机可能下溢为 0

**用 log probability：**
- log(0.001) = -3
- log(0.002) = -2.699
- log(0.0005) = -3.301
- log(0.003) = -2.523

log P(sentence) = -3 + (-2.699) + (-3.301) + (-2.523) = **-11.523**

数值稳定，不会下溢。比较两个句子时，log probability 更大的那个更好。
