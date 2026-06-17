# Lecture 22: Bias and Ethics in NLP

## 知识点总结

### 核心观点

"Language has to do with people and what they mean, not words and what they mean."

我们做的关于数据、方法、工具的每一个决定，都和它对人和社会的影响绑定在一起。

---

## Part 1: Ethics Motivation

### Ethics vs Laws

| | Laws | Ethics |
|--|------|--------|
| 形式 | 成文规则 | 通常不成文的准则 |
| 惩罚 | 明确法律惩罚 | 可能是社会排斥 |
| 目的 | 维持社会稳定 | 指导行为 |

关键：Legal 不等于 Ethical。合法不代表道德正确。

### 电车难题 → AI 版本

自动驾驶面临同样的道德困境：保护乘客还是保护行人？没有简单答案。

### Ethics 的特点

- 有灰色地带，通常没有简单答案
- 随时间和社会价值观变化
- 主观性强（不同文化/群体有不同标准）

### IQ Classifier 思想实验

假设训练一个从照片预测 IQ 的分类器：
- 谁受益？（也许教育者？）
- 谁受害？（被低估的群体）
- 风险是什么？（强化刻板印象，被用于歧视）
- 谁负责？（研究者？管理者？大学？社会？）

核心信息：技术开发者需要意识到 real-world impact，理解 ideas 和 consequences 的关系。

---

## Part 2: Bias and Misclassification

### 数据偏见来源

1. **训练数据反映社会偏见：** 互联网文本充满刻板印象
2. **数据集不代表多样人群：** 采样偏差（如只用白人约会网站照片）
3. **标签分布不均：** 某些类别过度/不足代表

### 数据隐私问题

- Public 不等于 publicised 不等于 consented
- 即使数据是公开的，用它做研究也可能违反社会契约
- 需要考虑：谁给了同意？数据公开的原始目的是什么？

### Word Embedding 中的偏见

经典例子：
- v(man) - v(woman) = v(king) - v(queen) ← OK，正常类比
- v(man) - v(woman) = v(programmer) - v(housekeeper) ← 性别偏见
- v(father) - v(mother) = v(doctor) - v(nurse) ← 性别偏见

Word embedding 会反映并放大训练语料中的社会刻板印象。

### Text-to-Image 中的偏见

生成图片时的刻板印象（如"CEO"总是生成白人男性）。

### Misclassification 的代价

分类错误的代价不是均匀的——社会 context 很重要：
- 把正常邮件误判为垃圾邮件 vs 把垃圾邮件放行 → 代价不同
- 误判某群体的犯罪倾向 → 后果极严重
- 需要考虑 false positive 和 false negative 对不同群体的不对称影响

---

## 考试可能的考法

这部分不会有计算题，会是论述/分析题：
- 给一个场景，让你分析 ethical implications
- 让你识别 bias 的来源和影响
- 让你讨论 mitigation strategies
- 区分 legal vs ethical

### Mitigation Strategies（缓解策略，了解）

1. **数据层面：** 平衡数据集、过滤有害内容、多样化标注员
2. **模型层面：** Debiasing word embeddings、对抗训练
3. **输出层面：** RLHF safety guard、content filtering
4. **评估层面：** 用 fairness metrics 审计模型（如不同群体的 error rate 差异）

---

## 关键概念速记

- Legal 不等于 Ethical
- 语言技术关乎人，不只关乎词
- Word embeddings 反映和放大社会偏见
- 数据偏见 → 模型偏见 → 输出偏见（garbage in, garbage out）
- Public data 不等于 consented data
- Misclassification 的代价随社会 context 变化
- 需要考虑：谁受益、谁受害、谁负责
