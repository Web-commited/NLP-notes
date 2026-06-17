# Lecture 2: Text Preprocessing

## 知识点总结（问题→方法→局限 循环结构）

### 问题：计算机如何理解自然语言文本？

语言是组合性的（compositional），人类能把文档拆成词、句子等组件来理解。计算机要做同样的事，第一步就是 preprocessing。

---

### 1. Sentence Segmentation（句子切分）

**问题：** 如何把一段文本切成句子？

**方法1：** 用标点符号切分（遇到 `.?!` 就断句）

**局限：** 句号不只用于结尾——缩写词也用句号（U.S. dollar, Yahoo!）

**方法2：** 要求标点后跟大写字母 `[.?!] [A-Z]`

**局限：** "Mr. Brown" 这种缩写后面也跟大写

**方法3：** 用词典列出所有缩写

**局限：** 无法穷举所有缩写和人名

**最终方案：** 用机器学习（二分类器），对每个 `.` 判断是否是句末。特征包括前后词、词形（大小写、长度）、词性标签。

---

### 2. Word Tokenisation（词切分）

**问题：** 如何把句子切成词？

**方法1（英文）：** 用正则 `\w+` 按字母串切分

**局限：** 处理不了缩写（U.S.A.）、连字符（merry-go-round）、数字（1,000,000.01）、日期、缩略形式（n't）、网址、多词单元（New Zealand）等。

**问题（中文）：** 没有空格，词可能由多个字组成。

**方法2：MaxMatch 算法（贪心最长匹配）**
- 从左到右，每次匹配词典中最长的词，消耗掉，继续。
- 例：墨大的学生与众不同 → 墨大 / 的 / 学生 / 与众不同

**局限：** 有歧义时会选错。"去买新西兰花" 可以是"新西兰/花"也可以是"新/西兰花"，MaxMatch 无法区分。

---

### 3. Subword Tokenisation（子词切分）

**问题：** 词级别切分词表太大，且无法处理未见过的词（OOV）。

**方法：Byte-Pair Encoding (BPE)**
- 从单个字符开始
- 反复合并语料中最频繁的相邻字符对
- 直到达到目标词表大小

**解决了什么：**
- 数据驱动，不依赖人工词典
- 跨语言通用
- 未知词最坏情况退化为字母序列，不会完全 OOV

**局限：** 切分结果取决于训练语料的频率分布，不一定语义合理（纯统计，不考虑语义边界）。

---

### 4. Word Normalisation（词规范化）

**问题：** 同一个词有多种表面形式（大小写、时态、拼写错误），导致词表膨胀、数据稀疏。

**方法4a：Lemmatisation（词形还原）**
- 去掉屈折变化，还原到词典形式（lemma）
- speaking → speak, was → be

**局限：** 英语有大量不规则变化（poked → poke 而非 pok, was → be 而非 wa），需要完整词典支持。

**方法4b：Stemming（词干提取）**
- 暴力去掉所有后缀，留下词干
- automate, automatic, automation → automat
- Porter Stemmer：先去屈折后缀，再去派生后缀

**解决了什么：** 比 lemmatisation 更激进地减少词表稀疏性，信息检索中很常用。

**局限：** 词干可能不是真实的词（automat），可能过度合并不相关的词。

---

### 5. Stopword Removal（停用词去除）

**问题：** 高频功能词（the, a, of, is）对很多任务没有区分度，还占空间。

**方法：** 维护一个停用词列表，直接删除。

**解决了什么：** 减少噪音，降低特征维度，适合 bag-of-words 表示。

**局限：** 当词序重要时不能用（比如语言模型、机器翻译）。停用词的选择也依赖任务——有些任务中 "not" 很关键但它常被当停用词。

---

### 总结

整个 preprocessing pipeline 是一个逐步精炼的过程：去格式 → 切句 → 切词 → 规范化 → 去停用词。每一步都有 naive 方案和改进方案，核心 trade-off 是**覆盖率 vs. 精确度**，以及**通用性 vs. 语言/任务依赖**。这些步骤的选择直接影响下游任务的表现。

---

## Pipeline 层级关系

它们不是互斥的，而是 pipeline 里不同层级的操作，依次执行：

```
原始文本
  │
  ▼
① Sentence Segmentation → 切成句子
  │
  ▼
② Word Tokenisation (MaxMatch 属于这一层) → 切成词
  │
  ▼
③ Subword Tokenisation (BPE 属于这一层) → 把词再切成子词
```

具体关系：

1. **Sentence Segmentation** — 解决的是"哪里断句"。输入是一整段文本，输出是句子列表。

2. **Word Tokenisation**（MaxMatch 前向/反向属于这里） — 解决的是"哪里断词"。输入是一个句子，输出是词列表。MaxMatch 是专门给没有空格的语言（中文）用的方案。英文有空格，所以英文的 word tokenisation 主要处理的是边界情况（缩写、连字符等）。

3. **Subword Tokenisation**（BPE 属于这里） — 解决的是"词太多怎么办 / OOV 怎么办"。输入是词，输出是子词片段。它在 word tokenisation **之后**再做一层更细的切分。

所以实际使用中，你可能会：
- 先用 sentence segmentation 把文档切成句子
- 再用 word tokenisation 把句子切成词
- 再用 BPE 把词切成子词

但在现代 NLP 实践中（BERT、GPT 那一套），BPE 类方法通常**直接从原始文本做 subword 切分**，跳过了传统的 word tokenisation 步骤。也就是说 BPE 可以一步到位地把 sentence segmentation 之后的文本直接切成 subword tokens，不需要先切成词再切成子词。

**总结：** 它们是 pipeline 中不同粒度的切分，理论上可以叠加使用，不是"选一个"的关系。但 BPE 足够强大时可以替代 word tokenisation 那一层。

---

## 手算案例

### 案例1: Sentence Segmentation（二分类器判断句号）

**题目：** 给定文本 `"Dr. Smith went to Washington. He arrived at 3 p.m. It was sunny."`，标注每个句号是否是句末。

**手算过程：**

| 句号位置 | 前面的词 | 后面的词 | 判断依据 | 是否句末？ |
|---------|---------|---------|---------|-----------|
| `Dr.` | Dr | Smith | "Dr" 是已知缩写，后面是人名（大写） | ❌ 不是 |
| `Washington.` | Washington | He | 后面是代词、大写开头、非缩写词 | ✅ 是 |
| `p.m.` 第一个点 | p | m | "p.m." 是已知缩写 | ❌ 不是 |
| `p.m.` 第二个点 | m | It | 缩写结束，后面是新句子开头（代词、大写） | ✅ 是 |
| `sunny.` | sunny | (EOF) | 文本结尾 | ✅ 是 |

**结果：** 3个句子：
- "Dr. Smith went to Washington."
- "He arrived at 3 p.m."
- "It was sunny."

---

### 案例2: MaxMatch 前向（从左到右最长匹配）

**题目：** 词典 V = {new, news, stand, newsstand, in, inside}，对字符串 `"newsstandinside"` 做前向 MaxMatch。

**手算过程：**

| 步骤 | 剩余字符串 | 尝试（从最长到最短） | 匹配结果 |
|------|-----------|-------------------|---------|
| 1 | `newsstandinside` | newsstandinside? ❌ newsstandinsid? ❌ ... `newsstand`? ✅ | 取 **newsstand** |
| 2 | `inside` | inside? ✅ | 取 **inside** |
| 3 | (空) | 结束 | |

**结果：** `[newsstand, inside]`

**对比：** 如果词典没有 "newsstand"，第一步最长匹配是 "news"，结果变成 `[news, stand, inside]`。

---

### 案例3: MaxMatch 反向（从右往左最长匹配）

**题目：** 同样的词典 V = {new, news, stand, newsstand, in, inside}，对 `"newsstandinside"` 做反向 MaxMatch。

**手算过程（从右端开始匹配最长后缀）：**

| 步骤 | 剩余字符串 | 尝试最长后缀 | 匹配结果 |
|------|-----------|------------|---------|
| 1 | `newsstandinside` | newsstandinside? ❌ ... `inside`? ✅ | 取 **inside** |
| 2 | `newsstand` | newsstand? ✅ | 取 **newsstand** |
| 3 | (空) | 结束 | |

**结果：** `[newsstand, inside]`（这个例子前向和反向一致）

**歧义案例（经典）：** V = {去, 买, 新, 花, 西兰花, 新西兰}，字符串 `"去买新西兰花"`
- 前向：去 → 买 → 新西兰 → 花 → `[去, 买, 新西兰, 花]`
- 反向：花❌ 西兰花✅ → 新✅ → 买✅ → 去✅ → `[去, 买, 新, 西兰花]`

---

### 案例4: Byte-Pair Encoding (BPE)

**题目：** 给定语料（数字是频次）：

```
[5] a b
[3] a b c
[2] b c
```

初始词表：`{a, b, c}`。执行 3 轮 BPE merge。

**手算过程：**

**第1轮 — 统计所有相邻字符对的频次：**
- `a b`：出现在 "[5] a b" 和 "[3] a b c" → 频次 = 5 + 3 = **8**
- `b c`：出现在 "[3] a b c" 和 "[2] b c" → 频次 = 3 + 2 = **5**

最高频对：`a b` (8次) → 合并为 `ab`

语料变为：
```
[5] ab
[3] ab c
[2] b c
```
词表：`{a, b, c, ab}`

**第2轮 — 重新统计：**
- `ab c`：频次 = **3**
- `b c`：频次 = **2**

最高频对：`ab c` (3次) → 合并为 `abc`

语料变为：
```
[5] ab
[3] abc
[2] b c
```
词表：`{a, b, c, ab, abc}`

**第3轮 — 重新统计：**
- `b c`：频次 = **2**

唯一的对：`b c` (2次) → 合并为 `bc`

语料变为：
```
[5] ab
[3] abc
[2] bc
```
词表：`{a, b, c, ab, abc, bc}`

**应用 BPE 对新词编码：** 假设要编码 `"a b c b"`
- 查找已学的 merge 规则，按顺序应用：
  1. `a b` → `ab`：变成 `ab c b`
  2. `ab c` → `abc`：变成 `abc b`
  3. `b c` → 不适用（没有相邻 b c）
- 最终编码：`[abc, b]`

---

### 案例5: Lemmatisation vs Stemming

**题目：** 对以下词分别做 lemmatisation 和 stemming：

`studies, studying, studied, better, ran, computational`

**手算：**

| 原词 | Lemmatisation（还原到词典形式） | Stemming（Porter 规则砍后缀） |
|------|------|------|
| studies | study（名词复数/动词三单 → 基本形） | studi（去 -es，y→i 规则） |
| studying | study（去 -ing） | studi |
| studied | study（去 -ed） | studi |
| better | good（不规则比较级，需词典） | better（Porter 不处理这个） |
| ran | run（不规则过去式，需词典） | ran（Porter 不处理不规则） |
| computational | computational（本身就是词典形式）或 compute（如果考虑派生） | comput（去 -ational） |

**关键区别：**
- Lemmatisation 需要词典，能处理不规则变化，结果是真实的词
- Stemming 纯规则砍后缀，不需要词典，结果可能不是真实的词（studi, comput）

---

### 案例6: Stopword Removal

**题目：** 给定句子 `"The cat is sitting on the mat"`，停用词表 = {the, is, on, a, an, in, it}。执行停用词去除。

**手算：**

原始 tokens（小写化后）：`[the, cat, is, sitting, on, the, mat]`

逐个检查：
- `the` → 在停用词表 → **删除**
- `cat` → 不在 → **保留**
- `is` → 在 → **删除**
- `sitting` → 不在 → **保留**
- `on` → 在 → **删除**
- `the` → 在 → **删除**
- `mat` → 不在 → **保留**

**结果：** `[cat, sitting, mat]`

**注意：** 如果任务是情感分析，"not" 通常在停用词表里，但 "I do not like it" 去掉 "not" 变成 "I do like it"，语义完全反转。所以停用词的选择是任务相关的。
