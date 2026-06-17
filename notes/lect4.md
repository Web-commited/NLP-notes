# Lecture 4: Text Classification

## 知识点总结（问题→方法→局限 循环结构）

### 起始问题：给定一段文本，如何自动给它分配一个类别？

**输入：** 文档 d（表示为特征向量）+ 固定类别集合 C = {c1, c2, ..., ck}
**输出：** 预测类别 c ∈ C

这是 categorical 输出（不是回归的连续值，也不是排序）。

---

### 常见文本分类任务

| 任务 | 类别 | 典型特征 |
|------|------|---------|
| Topic classification | "sports", "politics" 等 | BOW, n-grams, 去停用词 |
| Sentiment analysis | positive/negative/neutral | n-grams, 情感词典 |
| Native language ID | 作者母语（如 Japanese） | 句法模式, POS, 音系特征 |
| Natural language inference | entailment/contradiction/neutral | 词重叠, 长度差, n-grams |

---

### 构建分类器的完整 Pipeline

1. 确定任务
2. 收集语料
3. 标注
4. 选择特征
5. 选择算法
6. 在 dev set 上调参
7. 按需迭代前面的步骤
8. 训练最终模型
9. 在 test set 上评估

---

### 算法选择的考量维度

- **Bias vs Variance**：bias = 模型假设强度，variance = 对训练集的敏感度
- 底层假设（如独立性）
- 复杂度
- 速度

---

### 分类算法迭代

#### 1. Naive Bayes

**问题：** 最简单的概率分类器是什么？

**方法：** 用贝叶斯定理，假设特征之间相互独立：

```
P(c | f1...fm) ∝ P(c) × ∏ P(fi | c)
```

选概率最大的类。

**优点：**
- 训练和预测都很快
- 低 variance，小数据表现好
- 如果独立性假设正确，则是最优分类器
- 实现极简单

**局限：**
- 独立性假设几乎不成立
- 准确率通常不如其他方法
- 需要 smoothing 处理未见特征

---

#### 2. Logistic Regression

**问题：** 特征之间有相关性时怎么办？

**方法：** 学习每个特征的权重，通过 softmax 得到概率：

```
P(c | f1...fm) = (1/Z) × exp(Σ wi × fi)
```

训练时最大化训练数据的概率 + 正则化。

**解决了什么：** 能处理相关特征（不像 NB 被相关特征干扰）。

**局限：**
- 训练慢
- 需要特征缩放
- 需要大量数据
- 过拟合风险大 → 正则化策略很重要

---

#### 3. Support Vector Machines (SVM)

**问题：** 大特征空间下想要又快又准？

**方法：** 找到最大间隔的超平面分隔各类。

**解决了什么：**
- 快速准确的线性分类器
- kernel trick 处理非线性
- 大特征集表现好（NLP 特征空间动辄十万维）

**局限：**
- 多分类别扭（one-vs-all 或 one-vs-one）
- 需要特征缩放
- 类别不平衡时表现差
- 不可解释

**为什么 SVM 在深度学习之前统治 NLP：** NLP 特征空间巨大且稀疏，kernel trick 能捕捉非线性，数据集通常够大。

---

#### 4. K-Nearest Neighbour (KNN)

**问题：** 有没有不需要训练的方法？

**方法：** 测试时找 k 个最近的训练样本，多数投票。

**优点：** 简单，不需训练，天然多分类，无限数据下最优。

**局限：** 推理慢（要搜索邻居），对 k 和特征选择敏感，类别不平衡时差。

---

#### 5. Decision Trees

**问题：** 想要不需要特征缩放、能处理非线性的方法？

**方法：** 贪心地按互信息最大化选特征分裂，叶子节点是类别预测。

**优点：** 构建和测试都快，不需缩放，处理非线性。

**局限：** 实际上不太可解释，冗余子树，大特征集表现差。

---

#### 6. Random Forests

**问题：** 单棵决策树太不稳定？

**方法：** 多棵决策树在不同子集上训练，最终多数投票。

**解决了什么：** 比单棵树更鲁棒准确，可并行化。

**局限：** 大特征集下慢，可解释性差。

---

#### 7. Neural Networks

**问题：** 想要最强表达能力、最少特征工程？

**方法：** 多层加权求和 + 非线性激活函数，反向传播训练。

**解决了什么：** 极其强大，NLP/CV 主流方法，几乎不需要手动特征工程。

**局限：** 不是开箱即用，超参数多难调，训练慢，容易过拟合。

---

### Hyperparameter Tuning

- 在 **dev set** 上调（不是 train，不是 test）
- 数据少时用 **k-fold cross-validation**
- **正则化** 超参数惩罚模型复杂度，防止过拟合
- 多个超参数用 **grid search**

---

### 总结

算法选择通常不如以下三者重要：
1. 标注质量
2. 数据集大小
3. 特征工程

---

## 手算案例

### 案例1: Naive Bayes 分类（核心考点）

**题目：** 训练数据：

| 文档 | 词 | 类别 |
|------|-----|------|
| d1 | "fun great fun" | positive |
| d2 | "great movie" | positive |
| d3 | "bad boring" | negative |
| d4 | "bad bad boring terrible" | negative |

新文档 d5 = "fun bad great"，预测类别。V = {fun, great, movie, bad, boring, terrible}，|V|=6。使用 add-one smoothing。

**手算：**

**Step 1: 先验概率 P(c)**
- P(pos) = 2/4 = 0.5
- P(neg) = 2/4 = 0.5

**Step 2: 各类下的词频统计**

positive 类所有词：fun, great, fun, great, movie → 总 5 个 token
- C(fun|pos) = 2, C(great|pos) = 2, C(movie|pos) = 1
- C(bad|pos) = 0, C(boring|pos) = 0, C(terrible|pos) = 0

negative 类所有词：bad, boring, bad, bad, boring, terrible → 总 6 个 token
- C(bad|neg) = 3, C(boring|neg) = 2, C(terrible|neg) = 1
- C(fun|neg) = 0, C(great|neg) = 0, C(movie|neg) = 0

**Step 3: Add-one smoothed 条件概率**

公式：P(w|c) = (C(w,c) + 1) / (总tokens_c + |V|)

positive 类（分母 = 5 + 6 = 11）：
- P(fun|pos) = (2+1)/11 = 3/11
- P(bad|pos) = (0+1)/11 = 1/11
- P(great|pos) = (2+1)/11 = 3/11

negative 类（分母 = 6 + 6 = 12）：
- P(fun|neg) = (0+1)/12 = 1/12
- P(bad|neg) = (3+1)/12 = 4/12 = 1/3
- P(great|neg) = (0+1)/12 = 1/12

**Step 4: 计算 d5 = "fun bad great" 的后验**

P(pos|d5) ∝ P(pos) × P(fun|pos) × P(bad|pos) × P(great|pos)
= 0.5 × 3/11 × 1/11 × 3/11
= 0.5 × 9/1331
= 0.5 × 0.00676
= **0.00338**

P(neg|d5) ∝ P(neg) × P(fun|neg) × P(bad|neg) × P(great|neg)
= 0.5 × 1/12 × 4/12 × 1/12
= 0.5 × 4/1728
= 0.5 × 0.00231
= **0.00116**

**结论：** P(pos|d5) > P(neg|d5) → 预测为 **positive** ✅

（"fun" 和 "great" 的贡献压过了 "bad"）

---

### 案例2: Naive Bayes 用 log probability

**题目：** 同一个题，用 log 计算避免下溢。

**手算：**

log P(pos|d5) = log P(pos) + log P(fun|pos) + log P(bad|pos) + log P(great|pos)
= log(0.5) + log(3/11) + log(1/11) + log(3/11)
= -0.693 + (-1.299) + (-2.398) + (-1.299)
= **-5.689**

log P(neg|d5) = log P(neg) + log P(fun|neg) + log P(bad|neg) + log P(great|neg)
= log(0.5) + log(1/12) + log(4/12) + log(1/12)
= -0.693 + (-2.485) + (-1.099) + (-2.485)
= **-6.762**

-5.689 > -6.762 → positive ✅（log 越大概率越高）

---

### 案例3: 特征权重解读（Logistic Regression）

**题目：** 一个二分类 LR 模型（positive vs negative），学到以下权重：

| 特征 | 权重 w |
|------|--------|
| "great" | +2.1 |
| "fun" | +1.5 |
| "bad" | -1.8 |
| "terrible" | -2.5 |
| "movie" | +0.1 |
| bias | +0.3 |

对文档 d = "great bad movie"（每个词出现1次），计算 score。

**手算：**

score = bias + w(great)×1 + w(bad)×1 + w(movie)×1
= 0.3 + 2.1 + (-1.8) + 0.1
= **0.7**

score > 0 → sigmoid(0.7) = 1/(1+e^(-0.7)) ≈ 0.668 → 预测 **positive**（66.8% 概率）

如果文档是 "terrible bad"：
score = 0.3 + (-2.5) + (-1.8) = -4.0
sigmoid(-4.0) ≈ 0.018 → 预测 **negative**（98.2% 确信）

---

### 案例4: Train/Dev/Test Split + 调参

**题目：** 你有 1000 条数据，按 70/15/15 分割。在 dev 上尝试了以下 NB alpha 值：

| alpha | dev accuracy |
|-------|-------------|
| 0.01 | 0.72 |
| 0.1 | 0.78 |
| 1.0 | 0.75 |
| 10.0 | 0.65 |

最终应该选哪个 alpha？如何得到最终 test 结果？

**答案：**

1. 选 alpha = 0.1（dev accuracy 最高 = 0.78）
2. 用 alpha = 0.1 在**训练集**上重新训练模型
3. 在**测试集**上跑一次得到最终分数
4. **不能**在 test 上调参，不能反复在 test 上评估

**为什么不用 alpha = 0.01？** 虽然 smoothing 小意味着更信任数据，但 dev accuracy 说明 0.01 可能过拟合了训练集（太依赖原始计数，没见过的事件处理不好）。

---

### 案例5: KNN 分类

**题目：** 二维特征空间中的训练数据：

| 点 | x1 | x2 | 类别 |
|----|----|----|------|
| A | 1 | 1 | pos |
| B | 2 | 2 | pos |
| C | 5 | 5 | neg |
| D | 6 | 4 | neg |
| E | 3 | 3 | pos |

新点 Q = (4, 4)，k=3，用欧氏距离分类。

**手算：**

各点到 Q 的距离：
- d(A, Q) = √((4-1)² + (4-1)²) = √(9+9) = √18 ≈ 4.24
- d(B, Q) = √((4-2)² + (4-2)²) = √(4+4) = √8 ≈ 2.83
- d(C, Q) = √((4-5)² + (4-5)²) = √(1+1) = √2 ≈ 1.41
- d(D, Q) = √((4-6)² + (4-4)²) = √(4+0) = √4 = 2.0
- d(E, Q) = √((4-3)² + (4-3)²) = √(1+1) = √2 ≈ 1.41

按距离排序：C(1.41), E(1.41), D(2.0), B(2.83), A(4.24)

k=3 最近邻：C(neg), E(pos), D(neg)

投票：neg=2, pos=1 → 预测 **negative**

**如果 k=1：** 最近的是 C 或 E（并列），取决于 tie-breaking 规则。

---

### 案例6: Evaluation — Accuracy vs Macro F1

**题目：** 测试集 100 条，3 个类别。模型预测结果：

| 类别 | 实际数量 | 正确预测 | 预测为该类总数 |
|------|---------|---------|-------------|
| A | 80 | 72 | 78 |
| B | 10 | 4 | 12 |
| C | 10 | 6 | 10 |

计算 accuracy 和 macro-averaged F1。

**手算：**

**Accuracy** = 总正确 / 总数 = (72 + 4 + 6) / 100 = 82/100 = **0.82**

**各类 Precision, Recall, F1：**

类 A：
- Precision = 72/78 = 0.923
- Recall = 72/80 = 0.900
- F1 = 2 × 0.923 × 0.900 / (0.923 + 0.900) = 2 × 0.831 / 1.823 = **0.911**

类 B：
- Precision = 4/12 = 0.333
- Recall = 4/10 = 0.400
- F1 = 2 × 0.333 × 0.400 / (0.333 + 0.400) = 2 × 0.133 / 0.733 = **0.364**

类 C：
- Precision = 6/10 = 0.600
- Recall = 6/10 = 0.600
- F1 = 2 × 0.600 × 0.600 / (0.600 + 0.600) = **0.600**

**Macro F1** = (0.911 + 0.364 + 0.600) / 3 = 1.875 / 3 = **0.625**

**关键观察：** Accuracy = 0.82 看起来不错，但 Macro F1 = 0.625 揭示了模型对少数类（B和C）表现很差。Accuracy 被多数类 A 撑起来了。这就是为什么类别不平衡时要看 Macro F1。

---

### 案例7: Bias vs Variance 直觉

**题目：** 两个模型在不同大小训练集上的 dev accuracy：

| 训练集大小 | Model A (NB) | Model B (Neural Net) |
|-----------|-------------|---------------------|
| 100 | 0.70 | 0.65 |
| 1000 | 0.73 | 0.80 |
| 10000 | 0.74 | 0.92 |

解释现象。

**答案：**

- **Model A (NB) = high bias, low variance**
  - 小数据就能达到不错水平（0.70）
  - 但天花板低，数据再多也涨不动（0.74）
  - 因为独立性假设限制了模型能学到的东西

- **Model B (Neural Net) = low bias, high variance**
  - 小数据时表现差（0.65）因为过拟合/欠拟合
  - 但数据够多时远超 NB（0.92）
  - 因为模型表达能力强，能学到复杂模式

**选择指导：** 数据少 → 用高 bias 模型（NB）；数据多 → 用高 variance 模型（NN）。
