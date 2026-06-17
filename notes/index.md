# NLP Course Index: L2-L22 关键词速查

## [L2: Text Preprocessing](lect2.md)
- Sentence Segmentation（句子切分）：用二分类器判断句号是否句末
- Word Tokenisation（词切分）：把句子拆成词
- MaxMatch（最长匹配）：中文分词的贪心算法，前向/反向
- Byte-Pair Encoding / BPE（字节对编码）：迭代合并最频繁字符对，subword tokenisation
- Lemmatisation（词形还原）：还原到词典形式，需要词典
- Stemming（词干提取）：暴力砍后缀，Porter Stemmer
- Stopword Removal（停用词去除）：删除高频功能词

## [L3: N-gram Language Models](lect3.md)
- Language Model（语言模型）：给词序列打概率分数
- Chain Rule（链式法则）：联合概率分解为条件概率连乘
- Markov Assumption（马尔可夫假设）：只看前 n-1 个词
- Maximum Likelihood Estimation / MLE（最大似然估计）：从语料数数算概率
- Laplacian / Add-one Smoothing（加一平滑）：给所有 n-gram 加 1
- Add-k Smoothing（加 k 平滑）：加小数而非 1
- Absolute Discounting（绝对折扣）：从已见 n-gram 减固定值 D
- Katz Backoff（回退）：未见 n-gram 用低阶模型的 unigram 频率分配
- Kneser-Ney Smoothing：用 continuation probability（多样性）替代 unigram 频率
- Interpolation（插值）：始终混合多阶 n-gram，λ 加权

## [L4: Text Classification](lect4.md)
- Naive Bayes（朴素贝叶斯）：假设特征独立，P(c|f) ∝ P(c) × ∏P(fi|c)
- Logistic Regression（逻辑回归）：学习特征权重 + softmax
- SVM（支持向量机）：最大间隔超平面，kernel trick
- KNN（K近邻）：测试时找最近邻投票
- Decision Tree / Random Forest（决策树/随机森林）
- Bias vs Variance（偏差 vs 方差）
- Hyperparameter Tuning（超参数调优）：dev set, cross-validation, grid search
- Macro F1：各类 F1 平均，不受类别不平衡影响

## [L5: Part of Speech Tagging](lect5.md)
- POS Tagging（词性标注）：给每个词标注名词/动词/形容词等
- Open vs Closed Classes（开放类 vs 封闭类）
- Penn Treebank Tagset（45个标签）：NN, VB, JJ, RB, DT, IN, etc.
- Unigram Tagger（查表标注）：给每个词分配最常见标签，~90% accuracy
- Error Propagation（错误传播）：classifier-based tagger 前步错误影响后步

## [L6: Hidden Markov Models](lect6.md)
- HMM（隐马尔可夫模型）：序列标注的生成式模型
- Emission Probability（发射概率）：P(word|tag)
- Transition Probability（转移概率）：P(tag|prev_tag)
- Viterbi Algorithm（维特比算法）：动态规划找全局最优标签序列，O(T²N)
- Output Independence（输出独立性）：词只取决于自己的标签
- Generative vs Discriminative（生成式 vs 判别式）：HMM vs CRF/MEMM

## [L7: Feedforward Neural Networks](lect7.md)
- Neuron（神经元）：加权求和 + 偏置 + 非线性激活
- Activation Functions（激活函数）：ReLU, Sigmoid, Tanh
- Softmax：输出层，把 logits 转为概率分布
- Cross-Entropy Loss（交叉熵损失）：-log P(correct class)
- Backpropagation（反向传播）：链式法则算梯度
- Dropout：训练时随机置零部分神经元，正则化
- Word Embeddings（词嵌入）：把离散词映射到连续稠密向量
- FFNN Language Model（前馈神经网络语言模型）：拼接上下文词嵌入 → 隐藏层 → softmax 预测下一个词

## [L8: Recurrent Neural Networks](lect8.md)
- RNN（循环神经网络）：用 state vector 编码任意长上下文
- State Vector（状态向量）：压缩所有历史信息的向量
- Parameter Sharing（参数共享）：所有时间步共用同一组参数
- Backpropagation Through Time / BPTT（时间反向传播）
- Vanishing Gradient（梯度消失）：Simple RNN 无法记住远距离信息
- LSTM（长短期记忆网络）：引入 memory cell + 门控解决梯度消失
- Forget Gate / Input Gate / Output Gate（遗忘门/输入门/输出门）
- Bidirectional LSTM（双向LSTM）：前向+后向拼接
- Training-Decoding Mismatch / Exposure Bias（训练-解码不匹配）
- Argmax Decoding（贪心解码）：总选最高概率词 → 生成 bland 文本

## [L9: Transformer](lect9.md)
- Self-Attention（自注意力）：每个词 attend to 所有前文词
- Query / Key / Value（查询/键/值）：线性投射，Q·K 算权重，加权 V
- Scaled Dot-Product：除以 √dk 防止 softmax 饱和
- Causal Masking（因果遮罩）：不能看未来词，mask 为 -∞
- Multi-Head Attention（多头注意力）：并行多组 attention 捕捉不同关系
- Transformer Block：Multi-Head Attention + FFN + Residual + LayerNorm
- Residual Connection（残差连接）：input + output，帮助梯度传播
- Layer Normalization（层归一化）：z-score 正则化，防止数值爆炸
- Positional Embedding（位置嵌入）：sinusoidal 函数编码词序
- Parallelisation（并行化）：所有位置同时计算，突破 RNN 的顺序瓶颈

## [L10: Word Embeddings](lect10.md)
- Distributional Hypothesis（分布式假设）："You shall know a word by the company it keeps"
- TF-IDF：词频 × 逆文档频率，降权高频词
- PMI / PPMI（点互信息）：衡量两词共现是否超出独立预期
- SVD / LSA（奇异值分解/潜在语义分析）：降维去噪得到稠密向量
- Word2Vec / Skip-gram：给定 target word 预测 context words
- CBOW：给定 context words 预测 target word
- Negative Sampling（负采样）：二分类替代 softmax，O(|V|) → O(k)
- Cosine Similarity（余弦相似度）：衡量两向量方向接近程度
- Word Analogy（词类比）：v(king) - v(man) + v(woman) ≈ v(queen)
- Static Embeddings 的局限：一词一向量，无法处理多义词

## [L11: Pretrained Models](lect11.md)
- Pretrain-Finetune Paradigm（预训练-微调范式）
- GPT（Decoder-only）：单向 attention，next word prediction，能生成
- BERT（Encoder-only）：双向 attention，Masked LM，强分类但不能生成
- T5（Encoder-Decoder）：双向理解 + 单向生成，text-to-text
- Masked Language Model / MLM：随机遮词让模型预测
- [CLS] Token：BERT 用于聚合全句信息做分类
- Cross-Attention（交叉注意力）：decoder 的 Q attend to encoder 的 K/V
- Fine-tuning（微调）：在预训练模型上用标注数据继续训练
- Span Corruption（T5 预训练目标）：删除连续 span，decoder 还原

## [L12: Large Language Models](lect12.md)
- LLM（大语言模型）：massive parameters + massive data + massive compute
- GPT-1 → GPT-2 → GPT-3：规模增长带来涌现能力
- Zero-shot Learning（零样本学习）：不给示例直接做任务
- Few-shot / In-Context Learning（少样本/上下文学习）：prompt 中给几个示例
- Emergent Abilities（涌现能力）：某规模阈值后突然出现的能力
- RLHF（基于人类反馈的强化学习）：SFT → Reward Model → PPO

## [L13-14: Prompting & Instruction Tuning](lect13_14.md)
- RLHF 三步流程：SFT → Reward Model → PPO（基于人类反馈的强化学习）
- Scaling Laws（规模定律）：更大模型+更多数据=更好效果
- LLaMA：小模型+大数据+长训练 也能超过大模型
- Chain-of-Thought / CoT Prompting（思维链提示）：让模型展示中间推理步骤
- Zero-shot CoT："Let's think step by step"
- Instruction Tuning（指令微调）：在大量 (instruction, output) 对上 fine-tune
- FLAN：instruction tuning 的代表实现
- Knowledge Distillation（知识蒸馏）：用大模型输出训练小模型
- Pre-Norm vs Post-Norm：LayerNorm 放在 attention 之前更稳定
- Reward Hacking（奖励黑客）：模型钻空子最大化 reward score

## [L15-16: Parameter-Efficient Fine-Tuning](lect15_16.md)
- Catastrophic Forgetting（灾难性遗忘）：fine-tune 新任务丢失原有知识
- PLM vs LLM：预训练语言模型（小/中，fine-tune）vs 大语言模型（大，prompt）
- PEFT（参数高效微调）：只更新 <1% 参数达到接近 full fine-tuning 效果
- Parameter Composition（参数组合）：LoRA, Pruning
- LoRA（低秩适配）：冻结 W，只学 delta W = A × B，低秩分解
- QLoRA：4-bit 量化 + LoRA
- Pruning（剪枝）：删除小权重连接，压缩模型
- Input Composition（输入组合）：Prompt Tuning, Prefix Tuning
- Prompt Tuning（软提示微调）：学习可训练的连续向量拼在输入前
- Function Composition（功能组合）：Adapter Layers, IA3, MoE
- Adapter Layers（适配器层）：插入 Transformer 层间的小模块
- IA3：学习向量逐元素缩放 K/V/FFN 激活

## [L17-18: RLHF & DPO](lect17_18.md)
- Three H Principle（三 H 原则）：Helpful, Honest, Harmless
- Reward Model（奖励模型）：给 (prompt, response) 对打标量分数
- Bradley-Terry Formula：把两个 reward score 转成偏好概率
- PPO / Proximal Policy Optimization（近端策略优化）：RL 算法更新 LLM
- Probability Ratio（概率比）：新旧 policy 的 token 概率之比
- Clipping（裁剪）：限制每步更新幅度，防止 reward hacking
- Advantage（优势）：reward - baseline，衡量"比平均好多少"
- KL Divergence Penalty（KL 散度惩罚）：防止模型偏离 SFT 太远
- PPO-ptx：加 pretraining loss 防止 NLP benchmark 下降
- DPO / Direct Preference Optimization（直接偏好优化）：绕过 RM 和 RL，直接从 preference pair 优化
- Contrastive Loss（对比损失）：让 chosen 的 log-prob 高于 rejected

## [L19-20: Multimodal LLMs](lect19_20.md)
- Multimodality（多模态）：同时处理文本、图像、音频、视频等
- MLLM Architecture（多模态LLM架构）：Modality Encoder → Input Projector → LLM Backbone
- Vision Transformer / ViT：图片切 patch 当 token 过 Transformer
- Input Projector（输入投射层）：MLP / Cross-Attention / Q-Former 对齐到 LLM 空间
- Frozen LLM + Trainable Connector：冻结 LLM，只训练投射层
- Cross-Modal Alignment（跨模态对齐）：把不同模态映射到同一 embedding 空间
- LVLM Instruction Tuning：冻结 LLM+Vision Encoder，只 fine-tune projector
- Multimodal CoT：推理步骤结合视觉信息
- Knowledge Distillation（知识蒸馏）：teacher 的 soft labels 训练 student
- Temperature Scaling（温度缩放）：高温让 softmax 更平坦，暴露类间关系
- Feature / Attention Distillation：student 匹配 teacher 的中间表示/attention map

## [L21: RAG & Knowledge-Augmented LMs](lect21.md)
- RAG / Retrieval-Augmented Generation（检索增强生成）：检索 → 增强 prompt → 生成
- Frozen RAG：LLM 冻结，检索器当外部工具调用
- RETRO：内置检索的 Transformer，cross-attention 融合检索结果
- Sparse Retrieval（稀疏检索）：BM25，基于词匹配
- Dense Retrieval（稠密检索）：embedding model，基于语义相似度
- Hybrid Search（混合检索）：BM25 + Dense 结合
- Knowledge Graph / KG（知识图谱）：实体+关系的有向图
- Commonsense Knowledge（常识知识）：ConceptNet, ATOMIC 2020
- Hallucination（幻觉）：LLM 输出不存在的"事实"
- Citation Generation（引用生成）：RAG 输出附带来源

## [L22: Bias and Ethics](lect22.md)
- Legal ≠ Ethical（合法≠道德）
- Bias in Word Embeddings（词嵌入中的偏见）：v(man)-v(woman)=v(programmer)-v(housekeeper)
- Social Stereotypes in Training Data（训练数据中的社会刻板印象）
- Data Privacy（数据隐私）：public ≠ consented
- Misclassification Cost（误分类代价）：不同群体承受的后果不对称
- Fairness Metrics（公平性指标）
- Debiasing（去偏）：数据平衡、对抗训练、输出过滤
- Responsible AI（负责任AI）：谁受益、谁受害、谁负责
