# Lecture 5: Part of Speech Tagging

## 知识点总结（问题→方法→局限 循环结构）

### 起始问题：如何确定每个词在句子中的语法角色（词性）？

POS（Part of Speech）= 词性，即名词、动词、形容词等。

**为什么重要：**
- 帮助 lemmatisation（要知道词性才能正确还原）
- 信息检索关注名词，情感分析关注形容词
- 词义消歧（cross 做名词 vs 动词 vs 形容词意思不同）
- 构建句法树的基础

**核心难点：歧义。** 同一个词可能有多种词性：
- "Time flies like an arrow" → Time/NN flies/VB like/IN an/DT arrow/NN
- "Fruit flies like a banana" → Fruit/NN flies/NN like/VB a/DT banana/NN

---

### POS 分类体系

#### Open Classes（开放类，能不断加入新词）

- **Nouns（名词）**：proper vs common, mass vs count
- **Verbs（动词）**：有屈折变化（add/adds/adding/added），不规则（be/have/do），及物性（wait/hit/give）
- **Adjectives（形容词）**：gradable (happy) vs non-gradable (computational)
- **Adverbs（副词）**：manner (slowly), locative (here), degree (really), temporal (today)

#### Closed Classes（封闭类，基本固定）

- Prepositions (in, on, with)
- Particles (off in "brushed off")
- Determiners (a, the, this, each)
- Pronouns (I, she, who)
- Conjunctions (and, or, if, although)
- Modal verbs (can, must, may)

---

### Tagset（标注集）

用紧凑的标签表示 POS。主要的英文 tagset：
- Penn Treebank（45 tags） — 最常用
- Brown（87 tags）
- Universal（12 tags）

**Penn Treebank 核心标签：**

| 标签 | 含义 | 例子 |
|------|------|------|
| NN | 名词单数 | wombat |
| NNS | 名词复数 | wombats |
| NNP | 专有名词 | Australia |
| VB | 动词原形 | eat |
| VBD | 过去式 | ate |
| VBG | 现在分词 | eating |
| VBN | 过去分词 | eaten |
| VBZ | 第三人称单数 | eats |
| JJ | 形容词 | nice |
| JJR | 比较级 | nicer |
| JJS | 最高级 | nicest |
| RB | 副词 | fast |
| DT | 限定词 | the, a |
| IN | 介词 | in, of, from |
| CC | 并列连词 | and, or |
| MD | 情态动词 | can, must |
| PRP | 人称代词 | I, she |
| TO | to | to |

---

### 自动标注方法迭代

#### 方法1: Rule-based Tagger

**方法：** 先给每个词列出所有可能的标签（从词典），再用规则消除不可能的标签（如"DT 后面不能是 VB"）。

**局限：** 需要大量人工规则（上千条），维护成本高，无法覆盖所有情况。

---

#### 方法2: Unigram Tagger

**方法：** 给每个词分配它在训练语料中最常见的标签。本质就是一个查找表。

**优点：** 极简单，~90% accuracy，消解约 75% 的歧义。

**局限：** 完全不看上下文。"flies" 在 "time flies" 和 "fruit flies" 中被统一标为最常见的那个词性。

---

#### 方法3: Classifier-based Tagger

**方法：** 用判别式分类器（LR、NN），特征包括：
- 目标词本身
- 周围词（lexical context）
- 前面已经预测的标签

**解决了什么：** 利用了上下文信息。

**局限：** 错误传播（error propagation）——前面预测错了会影响后面的预测。每一步只看前面"最佳"的一个预测，不考虑其他可能性。

---

#### 方法4: Hidden Markov Model (HMM)

**方法：** 序列模型，同时利用前一个标签和当前词的信息，但考虑前一个标签的**所有可能性**（不只是最佳的那个）。

**解决了什么：**
- 不会盲目依赖单一的前序预测（考虑所有路径）
- 将标签转移概率和词发射概率分开建模，减少稀疏性
- 有高效的精确解码算法（Viterbi）

**局限：** 独立性假设（发射概率不看上下文），特征表达能力有限。→ 后续用 CRF、Neural Sequence Labeling 解决（后面的 lecture）。

---

### 未知词（Unknown Words）问题

**问题：** 测试时遇到训练中没见过的词怎么办？（形态丰富的语言如土耳其语尤其严重）

**方法：**
- 用 hapax legomena（只出现一次的词）的统计特征来估计未知词的分布
  - 倾向于是名词，其次动词，不太可能是限定词
- 用子词/词缀特征（如 -ing → VBG, -tion → NN）

---

### 总结

POS tagging 是 NLP 的基础任务，方法从规则 → 查表 → 分类器 → 序列模型逐步进化。核心挑战是歧义和上下文依赖。下一讲（L6）深入 HMM 的数学细节。

---

## 手算案例

### 案例1: Unigram Tagger（查表标注）

**题目：** 训练语料中各词的标签频率统计：

| 词 | NN | VB | JJ | DT | IN |
|----|----|----|----|----|-----|
| flies | 5 | 8 | 0 | 0 | 0 |
| like | 2 | 6 | 0 | 0 | 4 |
| time | 15 | 3 | 0 | 0 | 0 |
| fruit | 10 | 0 | 0 | 0 | 0 |
| a | 0 | 0 | 0 | 20 | 0 |

用 unigram tagger 标注 "fruit flies like a banana"。

**手算：**

每个词选最高频标签：
- fruit → NN（15 > 0，只有 NN）
- flies → VB（8 > 5）
- like → VB（6 > 4 > 2）
- a → DT（唯一选择）
- banana → NN（假设只见过做 NN）

**结果：** fruit/NN flies/VB like/VB a/DT banana/NN

**正确答案应该是：** fruit/NN flies/NN like/VB a/DT banana/NN

Unigram tagger 把 "flies" 标成了 VB（因为全局更常做动词），但在这个句子里它是名词（果蝇）。这就是不看上下文的代价。

---

### 案例2: Penn Treebank 标注练习

**题目：** 标注以下句子的 POS：

"The students should read the paper carefully"

**手算：**

| 词 | POS | 理由 |
|----|-----|------|
| The | DT | 限定词 |
| students | NNS | 名词复数 |
| should | MD | 情态动词 |
| read | VB | 动词原形（should 后跟原形） |
| the | DT | 限定词 |
| paper | NN | 名词单数 |
| carefully | RB | 副词（修饰 read） |

---

### 案例3: 歧义消解——上下文的重要性

**题目：** "book" 可以是 NN（书）或 VB（预订）。以下句子中各是什么？

1. "I need to book a flight" → book/**VB**（"to" 后面跟动词原形）
2. "The book is on the table" → book/**NN**（前面有 DT "the"）
3. "Please book the hotel" → book/**VB**（祈使句开头动词）
4. "This book costs ten dollars" → book/**NN**（前面有 DT "this"）

**规则线索总结：**
- DT + ___ → 大概率 NN
- TO + ___ → 大概率 VB
- MD + ___ → 大概率 VB
- ___ + DT → 之前的词大概率不是 DT（不能两个 DT 连着）

---

### 案例4: 未知词处理——用词缀猜测

**题目：** 以下从未在训练集出现的词，根据形态特征猜测 POS：

| 未知词 | 词缀线索 | 猜测 POS |
|--------|---------|----------|
| unforgettable | un- + -able → 形容词后缀 | JJ |
| modernization | -tion → 名词后缀 | NN |
| surprisingly | -ly → 副词后缀 | RB |
| reconfigured | re- + -ed → 动词过去式 | VBD |
| smartphones | -s → 名词复数 | NNS |

**注意：** -ly 不总是副词（如 "friendly" 是 JJ），-ing 不总是 VBG（如 "meeting" 常做 NN）。所以词缀只是线索，不是确定规则。

---

### 案例5: Classifier-based Tagger 的 Error Propagation

**题目：** 句子 "The dog can flies"（假设是非标准句子）。

分类器从左往右标注，前面的标签作为特征：

| 步骤 | 当前词 | 特征（前一标签） | 预测 | 正确？ |
|------|--------|--------------|------|--------|
| 1 | The | (start) | DT | ✅ |
| 2 | dog | prev=DT | NN | ✅ |
| 3 | can | prev=NN | MD | ✅ |
| 4 | flies | prev=MD | VB | ✅ |

现在换个句子 "The can flies open"（罐头上的苍蝇飞开了）：

| 步骤 | 当前词 | 特征（前一标签） | 预测 | 正确？ |
|------|--------|--------------|------|--------|
| 1 | The | (start) | DT | ✅ |
| 2 | can | prev=DT | NN | ✅（can 做名词=罐头）|
| 3 | flies | prev=NN | VB | ❌ 应该是 NNS（苍蝇复数）|
| 4 | open | prev=VB | RB | ❌ 应该是 VB（飞开）|

**错误传播：** 第3步错了（flies 在这里是名词），导致第4步的特征也错了（prev=VB 而非 NNS），进而第4步也预测错了。一个错误像多米诺骨牌一样传递。

**HMM 如何避免：** HMM 不是只看"最佳前一标签"，而是保持所有可能标签序列的概率，最终选全局最优路径。即使某一步 VB 的局部概率高，全局路径可能更支持 NNS。
