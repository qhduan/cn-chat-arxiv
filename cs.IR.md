# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [When Early Offline Evaluation Rejects Better Conversion Models](https://arxiv.org/abs/2612.13650) | 论文揭示了早期离线评估因转化标签尚未成熟而会系统性拒绝实际更优的转化率模型，并提出一种仅在删失逆概率加权与标签填补两种修正方法在偏差余量外达成一致时才判定胜者的保守决策规则，将误选率从直接比较的25.0%降至2.5%。 |
| [^2] | [Noesis: Enterprise Knowledge Retrieval Without Confabulation -- Conversations, Cross-Domain Synthesis, and Numerical Reasoning at Any Model Scale](https://arxiv.org/abs/2612.13449) | Noesis 通过“确定性优先”的检索架构实现了零编造（无幻觉）的企业知识检索，即使在本地硬件上运行的 4B 小模型也能通过全部 125 项企业认证测试，并在多跳基准测试中凭借本地 35B 配置取得最佳表现。 |
| [^3] | [DoZero: Tiny Portuguese Embedding Models Trained from Scratch](https://arxiv.org/abs/2612.13444) | DoZero是一系列从零训练的超小参数量（150万至3750万）巴西葡萄牙语文本嵌入模型，通过混合专家编码器、双输出视图设计以及两阶段知识蒸馏训练，在MTEB-BR基准上以极小的模型规模取得了具有竞争力的性能。 |
| [^4] | [When the Best Items Disappear First: Availability Bias in Recommender Systems](https://arxiv.org/abs/2612.13427) | 在需求耗竭型平台上，负采样会将被抢购下架的优质物品误认为被用户拒绝的物品，产生“可得性偏差”并扭曲排序；本文证明该偏差的存在并提出活跃集估计量，通过只与仍开放的物品对比来消除偏差。 |
| [^5] | [EvoUSR: Self-Evolving Expert Teachers for Low-Resource User Simulation in Recommender Systems](https://arxiv.org/abs/2612.13269) | EvoUSR通过将有限的行为反馈转化为冻结教师LLM的可复用决策规则，并利用其在未标注场景上的标注结果训练轻量级学生模型，实现了低资源条件下的高质量用户模拟。 |
| [^6] | [Biolab at TREC 2026 RAG Track: Evidence Preparation and Generator Choice After Retrieval](https://arxiv.org/abs/2612.12984) | 通过固定检索与重排序并交叉组合不同生成器与证据输入形式的实验，本研究发现基于论断的证据准备能稳定提升答案质量，但无法弥补较弱生成器的劣势，且基于论断生成的提交系统获得了最高的 nugget 覆盖率。 |
| [^7] | [GRAM-RR: Generative Rationale Alignment for Multi-Intent Retrieval and Ranking in E-commerce Search](https://arxiv.org/abs/2612.12974) | GRAM-RR提出了一种统一的生成式推理对齐检索与排序框架，用连续潜在意图生成取代离散语义ID解码，同时解决了电商搜索多阶段级联中的目标不匹配、细粒度语义丢失和候选覆盖不足等关键问题。 |
| [^8] | [FUSE: From Discrete to Continuous Attribute Unlearning in Recommender Systems](https://arxiv.org/abs/2612.12929) | 该论文首次将推荐系统中的属性遗忘从离散类别扩展到连续属性，提出FUSE方法，指出仅消除类别可分性不足以防止连续属性泄露，并能在破坏隐式函数映射的同时保持嵌入结构和推荐性能。 |
| [^9] | [OPERA Technical Report](https://arxiv.org/abs/2612.12810) | OPERA通过统一的共享多任务模型（Overture）实现跨阶段、跨内容类型的单遍估计，并将精排与跨源混排合并为单遍服务，为服务数千万日活用户的异构推荐信息流提供了更高效的生产级架构重设计。 |
| [^10] | [Learning Distance between Mathematical Expressions](https://arxiv.org/abs/2612.12785) | 本文提出使用孪生网络这一深度学习模型来学习数学表达式之间的距离，以替代传统的字符串匹配算法，从而实现相似数学表达式的检索。 |
| [^11] | [Influence Is Not Support: Detect Disagreement, Verify Support in Retrieval-Gated Medical QA](https://arxiv.org/abs/2612.12552) | 该研究发现反事实检索门控中的答案变化只能衡量证据的“影响”而非其真实“支持”，并提出要求引用证据原文的验证机制来可靠区分有据可依的答案与无据答案。 |
| [^12] | [ChemVD: Constructing Open-world Reaction Variable Spaces via Hierarchical Contrastive Alignment](https://arxiv.org/abs/2612.12286) | ChemVD提出了一种分层开放候选检索框架，通过共享嵌入空间中的反应-类别联合条件化试剂检索、多正例对比学习以及产率感知监督与化学约束，从不断扩大的候选集中构建紧凑高价值的反应变量子空间，实现更高效的实验条件筛选。 |
| [^13] | [Inferring GNSS Spoofing Parameters from Estimator Residual Sequences](https://arxiv.org/abs/2612.12256) | 本文提出将GNSS欺骗参数估计形式化为估计器诱导的逆问题，通过协方差加权非线性最小二乘和时序神经网络从估计器残差轨迹中成功恢复阶跃偏置和斜坡速率等欺骗参数。 |
| [^14] | [Discourse Boundaries Shape Context Retrieval in Language Models](https://arxiv.org/abs/2612.12193) | 本研究揭示了话语边界（如标点和聊天模板分隔符）的放置会强化语言模型的归纳能力，且无论边界位于线索前还是目标前都能增强检索效果，机制分析将向前显著性效应定位于重复线索后首个词元的上下文表示。 |
| [^15] | [RecScale: Stack Less, Loop More for Parameter-Efficient Scaling in Sequential Recommendation](https://arxiv.org/abs/2612.12107) | RecScale通过递归参数共享与深度特定低秩特化相结合，将序列推荐模型的计算深度与独立编码器块数量解耦，在有效深度16下减少约87.5%编码器参数的同时，将性能损失控制在约1%以内。 |
| [^16] | [Not Every Workflow Helps: Discover, Verify, and Assemble Workflows for Agentic RAG](https://arxiv.org/abs/2612.11788) | 该论文揭示了RAG工作流程复用中的三种失效现象，并提出REMEDY-RAG框架，通过发现、验证和组装三个阶段确保所复用的工作流程在特定证据条件下确实有效，从而避免无效复用。 |
| [^17] | [Permission-Aware Answer Caching for the Agentic Web](https://arxiv.org/abs/2612.11779) | 本文提出一种权限感知的答案缓存机制，通过记录答案溯源信息、在服务前重新验证消费用户的实时授权，并利用紧凑权限指纹在相同有效授权的条目间共享决策，从而实现智能体Web系统中跨用户安全地缓存与复用答案。 |
| [^18] | [Let the Reranker Read the Judgment: Long Query-Focused Evidence and a Query-Adaptive Mixture of Experts for Legal Retrieval](https://arxiv.org/abs/2612.11751) | 该论文提出“长查询聚焦证据”方法，为每个候选文档智能选取最多16,000字符的证据摘录（保留文档开头、与查询最相似的段落及判决主文），无需训练即可显著提升法律检索重排序性能。 |
| [^19] | [How Much of a Retrieval Gain Is Noise?](https://arxiv.org/abs/2612.10224) | 该论文揭示图像和视频检索基准因将同一测试项的多个查询视为独立样本而低估了统计噪声（误差棒偏小约3倍），导致模型比较中的显著性被误判，并提出三种简单修正方法及配套工具。 |
| [^20] | [Evaluating Query-Encoder Updates for a Fixed Image Index: Calibration, Transfer, Update Size, and Rank Depth](https://arxiv.org/abs/2612.08575) | 该论文系统评估了在固定图像索引下仅更新查询编码器的做法，揭示出查询均值校准、跨数据集迁移能力、更新规模与排名深度这四个评估维度会显著扭曲甚至逆转更新收益的表观结论。 |
| [^21] | [A Legion of Unruly Robots! A Honeypot Audit of Generative AI Chatbot Services' Compliance with robots.txt](https://arxiv.org/abs/2612.05667) | 本研究首次对生成式AI聊天机器人服务的robots.txt合规性开展受控蜜罐审计——通过部署24个带有四种同意信号设置的合成科研人员主页并每日探测120天——揭示了各服务商在训练、索引与检索等不同管道间遵守同意信号的不一致与违规现象。 |
| [^22] | [Efficient Business-Controllable Autoregressive Re-ranking for Industrial Recommendation](https://arxiv.org/abs/2612.04447) | 该论文提出一种业务可控、掩码驱动的判别式自回归重排框架，通过动态注意力与可行性掩码编码依赖关系、统一静态服务图与跨轮缓存优化推理效率、以及非对角Transformer缓解自环主导问题，在保留显式评分以支持业务控制的同时解决了工业推荐生成式重排的延迟瓶颈。 |
| [^23] | [The Window Lever: Longer Observation Windows Outweigh the Observed Effects of Data, Capacity, and Architecture in Customer Behavior Forecasting](https://arxiv.org/abs/2611.26521) | 在长时程客户行为预测中，将观察窗口从8周延长到16周所带来的性能提升超过了增加数据量、扩大模型容量或采用新架构的效果，且匹配测试表明这一增益甚至被原始比较所低估。 |
| [^24] | [IntentGR: Enhancing Intent for End-to-End Personalized Generative Retrieval in Search](https://arxiv.org/abs/2611.22788) | 提出 IntentGR，通过在语义标识符分词和序列生成两个阶段显式引入查询意图与查询相关信息，弥补了端到端个性化生成式检索中意图引导不足的问题，使检索结果更好对齐用户即时搜索意图。 |
| [^25] | [Matryoshka Hash Representations for Model-Aware Compact Semantic Retrieval](https://arxiv.org/abs/2609.07276) | 该论文提出俄罗斯套娃式哈希表示，使同一个压缩编码的各长度前缀均可直接检索，从而让检索系统无需重新编码语料库就能灵活地在不同字节预算下切换效率与质量的权衡点。 |
| [^26] | [Token-Level Credit Assignment Optimization for Generative Document Retrieval](https://arxiv.org/abs/2608.12049) | 本文提出了一种针对生成式文档检索的细粒度强化学习框架，通过分配令牌级相关性奖励，解决了现有方法中序列级奖励导致的信用分配模糊问题，从而提升检索性能。 |
| [^27] | [Diffusion-GR2: Diffusion Generative Reasoning Re-ranker](https://arxiv.org/abs/2607.01170) | 该论文提出 Diffusion-GR2，将生成式推理重排序器 GR2 转换为块扩散模型，通过转换微调与策略内蒸馏弥合结构性和分布性差距，在保持重排序准确率的同时实现长推理轨迹的并行去噪，从而大幅加速推荐重排序。 |
| [^28] | [Semantic Trimming and Auxiliary Multi-step Prediction for Generative Recommendation](https://arxiv.org/abs/2604.05329) | 本文提出STAMP框架，通过语义修剪和辅助多步预测的双端优化策略，解决生成式推荐中语义稀释效应导致的训练开销和性能不稳定问题。 |
| [^29] | [LLM-based Embeddings: Attention Values Encode Sentence Semantics Better Than Hidden States](https://arxiv.org/abs/2602.01572) | 本文发现LLM中的注意力值向量比隐藏状态更能捕捉句子级语义，并提出了一种无需训练的值聚合方法，通过对多层词元值进行池化，其句子嵌入性能超越了现有基于LLM的方法，甚至可以匹敌基于集成的方法。 |
| [^30] | [Semantic Tokens Beat IDs in Large Ranking Models: A Scaling Law Perspective](https://arxiv.org/abs/2601.22694) | 论文提出TRM框架，从缩放定律视角证明语义词元比物品/查询ID具有更大的扩展潜力，在稀疏存储减少72%的同时AUC提升0.85%，且随模型容量增大持续超越现有最先进模型。 |

# 详细

[^1]: 当早期离线评估拒绝更优的转化模型时

    When Early Offline Evaluation Rejects Better Conversion Models

    [https://arxiv.org/abs/2612.13650](https://arxiv.org/abs/2612.13650)

    论文揭示了早期离线评估因转化标签尚未成熟而会系统性拒绝实际更优的转化率模型，并提出一种仅在删失逆概率加权与标签填补两种修正方法在偏差余量外达成一致时才判定胜者的保守决策规则，将误选率从直接比较的25.0%降至2.5%。

    

    转化率模型通常在近期发生的点击上进行离线比较，而这些点击的转化仍在陆续到达。此类比较会偏向在未决转化上平均logits更低的模型。在带有30天标签的Criteo数据上，使用延迟反馈损失训练的网络在全部8个开发和留出窗口中都取得了更低的成熟对数损失，然而在每个窗口结束一天后进行的比较却每次都拒绝了它。删失逆概率加权和标签填补可以消除大部分这种偏差，但两者在真实数据中存在的条件下都会失效，且随着流量增长，其残余误差的影响愈发重要。仅使用每次决策时可获得的信息，一种只有在两种修正方法在偏差余量之外达成一致时才宣布胜者的规则，在带7天标签的Criteo比较中仅以2.5%的比例选错，且仅发生在几乎持平的模型之间，而直接比较的错误率为25.0%。在带30天标签的21周电商回放中，它从未选错……（原文摘要在此截断）

    arXiv:2612.13650v1 Announce Type: new  Abstract: Conversion-rate models are often compared offline on recent clicks whose conversions are still arriving. Such comparisons favor the model with lower average logits on the pending conversions. On Criteo data with 30-day labels, a network trained with a delayed-feedback loss had the lower mature log loss in all 8 development and holdout windows, yet a comparison one day after each window rejected it every time. Inverse probability of censoring weighting and label imputation remove most of this bias, but each fails under conditions found in real data, and their residual error matters more as traffic grows. Using only information available at each decision, a rule that declares a winner only when both corrections agree beyond a bias margin chose wrongly in 2.5% of Criteo comparisons with 7-day labels, and only between nearly tied models, against 25.0% for direct comparison. In a 21-week e-commerce replay with 30-day labels, it never chose wr
    
[^2]: Noesis：无编造的企业知识检索——多轮对话、跨领域综合与任意模型规模下的数值推理

    Noesis: Enterprise Knowledge Retrieval Without Confabulation -- Conversations, Cross-Domain Synthesis, and Numerical Reasoning at Any Model Scale

    [https://arxiv.org/abs/2612.13449](https://arxiv.org/abs/2612.13449)

    Noesis 通过“确定性优先”的检索架构实现了零编造（无幻觉）的企业知识检索，即使在本地硬件上运行的 4B 小模型也能通过全部 125 项企业认证测试，并在多跳基准测试中凭借本地 35B 配置取得最佳表现。

    

    我们在生产环境的四种企业 RAG 实际运行场景中评估了 Noesis——一个“确定性优先”的生产级检索系统：多轮对话、跨独立维护知识库的跨领域综合、对财务文档的数值推理，以及有据可依的单轮企业任务。当前的 RAG 与 GraphRAG 系统在真实企业查询中仍会以超过 10% 的比率产生编造数值。我们的核心结果如下：(i) 一个 4B 模型在本地硬件上通过了基于三个生产语料库的企业认证测试全集（125/125），且编造值为零；(ii) 在 2B 边缘级别上，该生产系统跨领域桥接发现的数量几乎是平面检索的两倍，且其优势恰恰在本地部署所处的场景中最大；(iii) 在一个包含 1,000 道问题的公开多跳基准测试中，生产配置——代理（agentic）路径上的本地 35B 模型——是四种“路径 × 模型”组合中表现最好的一个（85……（原文摘要在此处截断）

    arXiv:2612.13449v1 Announce Type: cross  Abstract: We evaluate Noesis, a production deterministic-first retrieval system, on the four regimes where enterprise RAG actually runs: multi-turn conversations, cross-domain synthesis across separately maintained knowledge bases, numerical reasoning over financial documents, and grounded single-shot enterprise work. Current RAG and GraphRAG systems still produce confabulated values at rates exceeding 10% on real enterprise queries. Our headline results: (i) a 4B model on local hardware passes 125/125 on an enterprise certification battery over three production corpora, with zero confabulated values; (ii) the production system nearly doubles cross-domain bridge discovery over flat retrieval at the 2B edge class, with the advantage largest exactly where on-premises deployments operate; (iii) on a 1,000-question public multi-hop benchmark, the production configuration -- local 35B on the agentic path -- is the best of four path x model cells (85.
    
[^3]: DoZero：从零训练的微型葡萄牙语嵌入模型

    DoZero: Tiny Portuguese Embedding Models Trained from Scratch

    [https://arxiv.org/abs/2612.13444](https://arxiv.org/abs/2612.13444)

    DoZero是一系列从零训练的超小参数量（150万至3750万）巴西葡萄牙语文本嵌入模型，通过混合专家编码器、双输出视图设计以及两阶段知识蒸馏训练，在MTEB-BR基准上以极小的模型规模取得了具有竞争力的性能。

    

    我们提出了DoZero，这是一系列巴西葡萄牙语文本嵌入模型，参数量分别为150万、750万和3750万，全部从随机初始化开始训练。每个模型采用单一的混合专家编码器，提供两种输出视图：一种用于分类、聚类和相似度计算的平均池化单向量，以及一种用于搜索的128维逐词元向量，通过MaxSim（后期交互）机制进行评分。训练分为两个阶段：第一阶段在80万个经过去污染处理的葡萄牙语文本上，将Qwen3-Embedding-8B蒸馏到单向量中；第二阶段在多达69万个由大语言模型生成、并经教师模型往返过滤的合成查询-段落对上联合训练两种视图，同时使用挖掘的难负样本以及来自ColBERT教师模型的知识蒸馏。在MTEB-BR（一个原生巴西葡萄牙语任务基准）上，当八个搜索任务路由到MaxSim视图时，150万和750万参数模型分别达到48.6和50.0的宏平均分数（仅使用单向量时分别为46.0和48.7）。没有模型（摘要在此处被截断）

    arXiv:2612.13444v1 Announce Type: new  Abstract: We present DoZero, a family of Brazilian-Portuguese text-embedding models with 1.5M, 7.5M and 37.5M parameters, trained from random initialization. Each model is a single mixture-of-experts encoder with two output views: a mean-pooled single vector for classification, clustering and similarity, and 128-dimensional per-token vectors scored with MaxSim (late interaction) for search. Training has two stages. The first distills Qwen3-Embedding-8B into the single vector on 800k decontaminated Portuguese texts. The second trains both views jointly on up to 690k synthetic query-passage pairs written by an LLM and filtered by a teacher round trip, with mined hard negatives and knowledge distillation from a ColBERT teacher. On MTEB-BR, a benchmark of native Brazilian-Portuguese tasks, the 1.5M and 7.5M models reach 48.6 and 50.0 macro when the eight search tasks are routed to the MaxSim view (46.0 and 48.7 with the single vector alone). No model 
    
[^4]: 当最优物品最先消失：推荐系统中的可得性偏差

    When the Best Items Disappear First: Availability Bias in Recommender Systems

    [https://arxiv.org/abs/2612.13427](https://arxiv.org/abs/2612.13427)

    在需求耗竭型平台上，负采样会将被抢购下架的优质物品误认为被用户拒绝的物品，产生“可得性偏差”并扭曲排序；本文证明该偏差的存在并提出活跃集估计量，通过只与仍开放的物品对比来消除偏差。

    

    许多数字平台，如众筹、招聘和住房交易市场，都存在需求耗竭现象，即最具吸引力的物品会吸引最多的需求并最先关闭下架。推荐系统通过将每个被选中的物品与从目录中采样的物品进行对比来学习（即负采样），而这种做法将已关闭的物品当作被后续用户拒绝的物品。我们认为，当需求决定哪些物品关闭时，这种做法会惩罚最优物品，并误导模型的训练与选择。我们将这一现象称为可得性偏差。我们证明，即使拥有无限的数据，朴素估计量也无法恢复每个物品的真实效用，其极限会被一个物品特定的偏移所抵消，该偏移由物品开放的频率及其面临的竞争程度决定。这一偏移在不同物品之间存在差异，并可能扭曲模型学到的排序。为了消除这种偏差，我们提出了活跃集估计量，它仅将每个被选中的物品与其他仍然开放的物品进行对比……

    arXiv:2612.13427v1 Announce Type: cross  Abstract: Many digital platforms, such as crowdfunding, job, and housing marketplaces, are demand-depleted, in that the most attractive items draw the most demand and close first. Recommender systems learn by contrasting each chosen item with items sampled from the catalog (i.e., negative sampling), which treats the closed items as if they were rejected by later users. We argue that, when demand decides which items close, this practice penalizes the best items and misguides model training and selection. We term this phenomenon availability bias. We prove that, even with unlimited data, the naive estimator does not recover the true utility of each item. Its limit is offset by an item-specific shift determined by how often the item was open and by its competition. This shift varies across items and can distort the learned ranking. To remove this bias, we propose the active-set estimator, which contrasts each chosen item only with other items open 
    
[^5]: EvoUSR：面向推荐系统中低资源用户模拟的自我进化专家教师

    EvoUSR: Self-Evolving Expert Teachers for Low-Resource User Simulation in Recommender Systems

    [https://arxiv.org/abs/2612.13269](https://arxiv.org/abs/2612.13269)

    EvoUSR通过将有限的行为反馈转化为冻结教师LLM的可复用决策规则，并利用其在未标注场景上的标注结果训练轻量级学生模型，实现了低资源条件下的高质量用户模拟。

    

    模拟用户可以让网络平台在真实用户接触推荐变更之前对其进行测试，但前提是模拟用户的选择必须与真实用户的选择一致。由于带标签的选择数据稀缺，仅在这些数据上训练的小型模拟器只能获得很少的监督信号。通用大语言模型（LLM）虽然可以标注更多场景，但会传递其自身的行为偏差，而通过与真实选择对比来筛选其标注结果，每检查一个样本就需要消耗一个真实标签。我们提出了EvoUSR，它将有限的行为反馈用于为冻结的教师LLM构建可复用的决策规则，然后利用教师模型在未标注场景上的标注结果来训练轻量级学生模型。EvoUSR从完整的预测上下文中重写整个规则集，并通过执行每条重写规则、统计其修复和引入的错误数量来进行筛选。在包含11个领域、6,400个场景的公开基准测试UserMirrorer-eval上，所得到的专家教师模型在每个领域仅使用100个拟合标签和100个验证标签的情况下，达到了49.41%的宏平均准确率，相比对比方法（47.54%…）有所提升。

    arXiv:2612.13269v1 Announce Type: new  Abstract: Simulated users let Web platforms test recommendation changes before real users see them, but only if their choices match real choices. Because labeled choices are scarce, a small simulator trained on them alone gets little supervision. A generic LLM can label more scenarios but passes on its behavioral bias, and filtering its labels against real choices needs one real label per checked example. We introduce EvoUSR, which instead spends limited behavior feedback on reusable decision rules for a frozen teacher LLM, whose labels on unlabeled scenarios then train a lightweight student. EvoUSR rewrites whole rule sets from the full prediction context and screens each rewrite by executing it and counting the errors it repairs and introduces. On UserMirrorer-eval, a public benchmark of 6,400 scenarios in 11 domains, the resulting expert teacher reaches 49.41% macro accuracy with 100 fit and 100 validation labels per domain, compared with 47.54
    
[^6]: Biolab 在 TREC 2026 RAG 赛道：检索后的证据准备与生成器选择

    Biolab at TREC 2026 RAG Track: Evidence Preparation and Generator Choice After Retrieval

    [https://arxiv.org/abs/2612.12984](https://arxiv.org/abs/2612.12984)

    通过固定检索与重排序并交叉组合不同生成器与证据输入形式的实验，本研究发现基于论断的证据准备能稳定提升答案质量，但无法弥补较弱生成器的劣势，且基于论断生成的提交系统获得了最高的 nugget 覆盖率。

    

    TREC RAG 2026 要求针对角色设定丰富的叙事性查询，基于完整的网页文档生成长篇回答。许多流水线会在生成之前对检索到的证据进行准备，例如提取论断，但这种准备是否能弥补较弱的生成器尚不清楚。在本研究中，在检索和重排序保持固定的条件下，我们将两个生成器（GPT-5.6 Terra 和 Gemma 4 31B）与两种输入（重排序后的文档和从中提取的论断）进行交叉组合实验，并使用 LLM 评判器对答案进行成对比较。对于任一生成器，基于论断撰写的答案都更受偏好，且优势幅度相近；但论断并不能弥补较弱的生成器：在 119 个叙事中的 116 个上，基于文档的 GPT-5.6 Terra 胜过基于论断的 Gemma 4 31B。我们还发现，在两次结果相近的比较中，没有哪个被测试的评判器在两者上都表现出最高的顺序一致性。我们提交的运行系统（GPT-5.6 Terra 基于论断撰写）在带 nugget 标注的 25 个叙事上，取得了所有被评估运行中最高的 nugget 覆盖率。

    arXiv:2612.12984v1 Announce Type: new  Abstract: TREC RAG 2026 asks for long-form answers to persona-rich narratives over whole web documents. Many pipelines prepare the retrieved evidence before generation, for example by extracting claims, but whether such preparation can make up for a weaker generator is not known. Here, with retrieval and reranking fixed, we cross two generators, GPT-5.6 Terra and Gemma 4 31B, with two inputs, the reranked documents and claims extracted from them, and compare the answers pairwise with an LLM judge. With either generator the answer written from claims is preferred, by a similar margin, but claims do not make up for the weaker generator: GPT-5.6 Terra on documents beats Gemma 4 31B on claims on 116 of 119 narratives. We also find that no judge we tested is the most order-consistent on both of two close comparisons. Our submitted run, GPT-5.6 Terra writing from claims, has the highest nugget coverage of any evaluated run on the 25 narratives with nugg
    
[^7]: GRAM-RR：面向电商搜索多意图检索与排序的生成式推理对齐

    GRAM-RR: Generative Rationale Alignment for Multi-Intent Retrieval and Ranking in E-commerce Search

    [https://arxiv.org/abs/2612.12974](https://arxiv.org/abs/2612.12974)

    GRAM-RR提出了一种统一的生成式推理对齐检索与排序框架，用连续潜在意图生成取代离散语义ID解码，同时解决了电商搜索多阶段级联中的目标不匹配、细粒度语义丢失和候选覆盖不足等关键问题。

    

    电商搜索通常采用多阶段级联架构，以各阶段特定的目标分别优化查询理解、召回、相关性和排序，这导致了各阶段之间的目标不匹配和信息丢失。生成式检索通过离散语义ID提供了一种更统一的替代方案，但将连续的商品嵌入量化为有限编码可能会丢弃细粒度语义。此外，候选集检索需要多步自回归解码和束扩展，而有限的解码路径却必须覆盖多样的查询意图。这些局限性使得语义保真度、候选覆盖率以及检索与排序的高效集成难以同时实现。为解决这些挑战，我们提出了GRAM-RR，一个面向搜索广告的统一推理对齐检索与排序框架。GRAM-RR用连续潜在意图生成取代离散ID解码，并联合优化推理...（原文摘要在此处截断）

    arXiv:2612.12974v1 Announce Type: cross  Abstract: E-commerce search commonly uses multi-stage cascades that optimize query understanding, retrieval, relevance, and ranking with stage-specific objectives, creating objective mismatches and information loss across stages. Generative retrieval offers a more unified alternative through discrete Semantic IDs, but quantizing continuous item embeddings into finite codes can discard fine-grained semantics. Retrieving candidate sets also incurs multi-step autoregressive decoding and beam expansion, while a limited set of decoding paths must cover diverse query facets. These limitations make semantic fidelity, candidate coverage, and efficient retrieval-ranking integration difficult to achieve together.   To address these challenges, we propose GRAM-RR, a unified reasoning-aligned retrieval and ranking framework for search advertising. GRAM-RR replaces discrete ID decoding with continuous latent intent generation and jointly optimizes rationale 
    
[^8]: FUSE：推荐系统中从离散到连续的属性遗忘

    FUSE: From Discrete to Continuous Attribute Unlearning in Recommender Systems

    [https://arxiv.org/abs/2612.12929](https://arxiv.org/abs/2612.12929)

    该论文首次将推荐系统中的属性遗忘从离散类别扩展到连续属性，提出FUSE方法，指出仅消除类别可分性不足以防止连续属性泄露，并能在破坏隐式函数映射的同时保持嵌入结构和推荐性能。

    

    推荐系统从历史交互中学习用户表示，但这些表示可能编码敏感属性，使用户面临属性推断攻击的风险。属性遗忘提供了一种潜在的缓解策略，但现有方法主要针对离散属性，并将信息泄露表述为类别推断问题。我们的实证研究表明，这种离散视角是有限的，因为攻击者可以从用户表示中推断出连续属性。这启发了连续属性遗忘的研究，其中敏感信息表现为连续变化而非类别形式。然而，直接扩展离散遗忘方法面临两个挑战：i）仅消除类别可分性是不够的，因为连续属性可以通过隐式函数映射被恢复；ii）破坏这些映射会严重扭曲嵌入结构并损害推荐性能。

    arXiv:2612.12929v1 Announce Type: new  Abstract: Recommender systems learn user representations from historical interactions, but these representations may encode sensitive attributes and expose users to attribute inference attacks. Attribute unlearning offers a potential mitigation strategy, but existing methods mainly target discrete attributes and formulate leakage as categorical inference. Our empirical studies show that this discrete view is limited, as adversaries can infer continuous attributes from user representations. This motivates continuous attribute unlearning, where sensitive information manifests as continuous variation rather than class category. However, directly extending discrete unlearning methods faces two challenges: i) eliminating class separability is insufficient, since continuous attributes can be recovered through implicit functional mappings; and ii) disrupting these mappings severely distorts embedding structures and impairs recommendation performance. To 
    
[^9]: OPERA技术报告

    OPERA Technical Report

    [https://arxiv.org/abs/2612.12810](https://arxiv.org/abs/2612.12810)

    OPERA通过统一的共享多任务模型（Overture）实现跨阶段、跨内容类型的单遍估计，并将精排与跨源混排合并为单遍服务，为服务数千万日活用户的异构推荐信息流提供了更高效的生产级架构重设计。

    

    工业推荐信息流服务着数千万日活跃用户，在同一个页面上交织呈现异构内容（商品视频、短剧、直播和广告）。传统级联架构将精排与跨源混排解耦，在相互隔离的流水线中对保留候选进行冗余的重复打分，同时将重排限制在每次请求仅几十个物品的范围内。我们提出OPERA（One-Pass Estimation for Ranking and Allocation of Heterogeneous Content，异构内容的单遍排序与分配估计），这是一种面向生产环境的重设计方案，它在纵向上跨阶段、横向上跨内容类型统一逐点预测，同时将共享估计与业务特定的分配策略解耦。OPERA：(1) 在共享模型（Overture）中统一事件跟踪、标签和多任务打分，并采用样本类型感知的特征掩码机制；(2) 在将精排与混排合并为单遍服务之前，通过生产环境回放验证跨阶段的一致性，同时重新调整位置依赖的处理方式……

    arXiv:2612.12810v1 Announce Type: cross  Abstract: Industrial recommendation feeds serving tens of millions of daily active users interleave heterogeneous content (product videos, short dramas, live streams, and ads) on one page. Conventional cascades decouple fine ranking from cross-source blending, redundantly re-scoring retained candidates across isolated pipelines while limiting re-ranking to a few dozen items per request. We present OPERA (One-Pass Estimation for Ranking and Allocation of Heterogeneous Content), a production redesign that unifies pointwise prediction vertically across stages and horizontally across content types while decoupling shared estimation from business-specific allocation. OPERA (1) unifies event tracking, labels, and multi-task scoring in a shared model (Overture) with sample-type-aware feature masking; (2) validates cross-stage agreement via production replay before merging fine ranking and blending into one-pass serving, while relocating position-depend
    
[^10]: 学习数学表达式之间的距离

    Learning Distance between Mathematical Expressions

    [https://arxiv.org/abs/2612.12785](https://arxiv.org/abs/2612.12785)

    本文提出使用孪生网络这一深度学习模型来学习数学表达式之间的距离，以替代传统的字符串匹配算法，从而实现相似数学表达式的检索。

    

    对于给定的LaTeX格式查询，检索相似的数学表达式（MEs）包含两个步骤。第一步计算数学表达式之间的距离，第二步对这些距离进行排序并检索出前"k"个相似的表达式。为了计算距离，文献中通常使用标准的字符串匹配算法，如最长公共子序列（LCS）、Levenshtein编辑距离等。在本文中，我们提出了一种使用深度学习模型来学习距离的新方法。我们提出使用孪生网络来学习两个数学表达式之间的距离，并在我们的框架中选择了基于LCS的距离。我们使用600对数学表达式对网络进行了训练和测试，并报告了相应的实验结果。

    arXiv:2612.12785v1 Announce Type: new  Abstract: For a given query in LaTeX format, retrieval of similar Mathematical Expressions (MEs) involves two steps. In the first step, distances between MEs are computed while the distances are sorted and top 'k' similar expressions are retrieved in the second step. To compute distances, standard string matching algorithms like Longest Common Subsequence (LCS), Levenshtein edit distance etc., have been used in the literature. In this paper, we have presented a novel approach of learning the distances using a deep learning model. We have proposed to use Siamese Network to learn distance between two MEs and we have chosen LCS based distance in our framework. We have trained and tested the network using 600 ME pairs and experimental results are reported on them.
    
[^11]: 影响并非支持：在检索门控医学问答中检测分歧、验证支持

    Influence Is Not Support: Detect Disagreement, Verify Support in Retrieval-Gated Medical QA

    [https://arxiv.org/abs/2612.12552](https://arxiv.org/abs/2612.12552)

    该研究发现反事实检索门控中的答案变化只能衡量证据的“影响”而非其真实“支持”，并提出要求引用证据原文的验证机制来可靠区分有据可依的答案与无据答案。

    

    反事实检索门控在证据改变模型答案时才接纳该证据。我们证明这一信号衡量的是影响，而非支持。我们使用包含17个段落的检索池对500个PubMedQA问题进行了测试（150个探索性问题，350个保留测试问题），检索池中分别包含该问题的原始摘要、不含摘要、或结论不同的类似研究的摘要。在保留测试问题上，gpt-4.1的答案在每组中32-33%的问题上发生了改变，且配对90%置信区间排除了大于约8个百分点的组间差异。基于答案变化构建的低成本“侦察”门控以相同界限内的比率接纳证据（阈值ise事后选定）。当原始摘要在场时，答案变化有帮助；当其缺失时，变化大多有害，而该门控无法区分这两种情况。一个必须引用确立答案的段落才能通过的验证器，在存在原始摘要时接受了74%的答案，而在没有原始摘要时仅接受6-7%。当未找到支持时回退到闭卷答案的（摘要在此处截断）

    arXiv:2612.12552v1 Announce Type: cross  Abstract: Counterfactual retrieval gates admit evidence when it changes a model's answer. We show that this signal measures influence, not support. We asked 500 PubMedQA questions (150 exploratory, 350 held out) with a 17-passage retrieval pool that held the question's source abstract, no abstract, or the abstract of a similar study with a different conclusion. On the held-out questions, gpt-4.1's answer moved on 32-33% of questions in each arm, and paired 90% intervals rule out differences larger than about 8 points. A cheap-scout gate built on movement admitted evidence at rates within the same bound (margin chosen post hoc). Movements helped when the source was present and mostly hurt when it was absent, and the gate cannot tell which. A verifier that must quote the passage establishing the answer accepted 74% of answers with the source abstract and 6-7% without it. Falling back to the closed-book answer when no support is found came within a
    
[^12]: ChemVD：通过分层对比对齐构建开放世界反应变量空间

    ChemVD: Constructing Open-world Reaction Variable Spaces via Hierarchical Contrastive Alignment

    [https://arxiv.org/abs/2612.12286](https://arxiv.org/abs/2612.12286)

    ChemVD提出了一种分层开放候选检索框架，通过共享嵌入空间中的反应-类别联合条件化试剂检索、多正例对比学习以及产率感知监督与化学约束，从不断扩大的候选集中构建紧凑高价值的反应变量子空间，实现更高效的实验条件筛选。

    

    反应条件推荐应当从不断扩大的候选集中构建紧凑、高价值的变量子空间，以实现更高效的实验搜索。然而，现有的通过训练来恢复历史条件或对预定义候选进行排序的方法，在稀疏比较监督下难以泛化到未见过的试剂，也难以有效建模反应类别与试剂之间的联合依赖关系。为解决这些局限，我们提出了化学变量空间设计——一个用于构建紧凑筛选空间的分层开放候选检索框架。ChemVD在共享嵌入空间中同时以反应和类别为条件进行试剂检索；多正例对比学习从多个已标注的替代方案中学习，而产率感知监督与化学约束则引导排序趋向有效的反应条件。在HTE-OOD数据集上，在20%的筛选预算下，ChemVD实现了平均可达到的最大……（摘要原文在此处被截断）

    arXiv:2612.12286v1 Announce Type: new  Abstract: Reaction condition recommendation should construct compact, high-value variable subspaces from expanding candidate sets for more efficient experimental search. However, existing methods trained to recover historical conditions or rank predefined candidates struggle to generalize to unseen reagents under sparse comparative supervision, or to effectively model joint reaction-category-reagent dependencies. To address these limitations, we propose Chemical Variable-space Design (ChemVD), a hierarchical open-candidate retrieval framework for compact screening-space construction. ChemVD jointly conditions reagent retrieval on reactions and categories in a shared embedding space. Multi-positive contrastive learning learns from multiple annotated alternatives, while yield-aware supervision and chemical constraints guide rankings toward productive reaction conditions. On HTE-OOD, under a 20% screening budget, ChemVD achieves a mean achievable max
    
[^13]: 从估计器残差序列推断GNSS欺骗参数

    Inferring GNSS Spoofing Parameters from Estimator Residual Sequences

    [https://arxiv.org/abs/2612.12256](https://arxiv.org/abs/2612.12256)

    本文提出将GNSS欺骗参数估计形式化为估计器诱导的逆问题，通过协方差加权非线性最小二乘和时序神经网络从估计器残差轨迹中成功恢复阶跃偏置和斜坡速率等欺骗参数。

    

    估计器残差被广泛应用于自动驾驶和网联车辆定位中的全球导航卫星系统（GNSS）欺骗检测与完整性监测，然而其在支持估计底层欺骗过程相关参数方面的能力尚未被探索。本文将参数恢复形式化为一个由估计器诱导的逆问题，利用来自非线性递归估计器的有限残差轨迹。通过全局轨迹可区分性以及基于雅可比矩阵的局部可辨识性和条件数分析来检验可恢复性。欺骗参数通过两种途径进行估计：一是基于模型的直接反演，采用协方差加权的非线性最小二乘法；二是监督学习，包括传统回归方法和时序神经网络。基于KITTI数据生成的受欺骗轨迹并使用无迹卡尔曼滤波器（UKF）残差的实验，证明了阶跃偏置和斜坡速率等欺骗参数的恢复能力。时序神经网络……（摘要在此处截断）

    arXiv:2612.12256v1 Announce Type: cross  Abstract: Estimator residuals are widely used for Global Navigation Satellite Systems spoofing detection and integrity monitoring in autonomous and connected vehicle localization, yet their capacity to support estimation of the parameters governing the underlying spoofing process remains unexplored. This paper formulates parameter recovery as an estimator-induced inverse problem using finite residual trajectories from nonlinear recursive estimators. Recoverability is examined through global trajectory distinguishability and Jacobian-based local identifiability and conditioning. Spoofing parameters are estimated through direct model-based inversion using covariance-weighted nonlinear least squares and supervised learning using conventional regression and temporal neural networks. Experiments on KITTI-derived spoofed trajectories using Unscented Kalman Filter residuals demonstrate recovery of step-bias and ramp-rate parameters. Temporal neural net
    
[^14]: 话语边界塑造语言模型中的上下文检索

    Discourse Boundaries Shape Context Retrieval in Language Models

    [https://arxiv.org/abs/2612.12193](https://arxiv.org/abs/2612.12193)

    本研究揭示了话语边界（如标点和聊天模板分隔符）的放置会强化语言模型的归纳能力，且无论边界位于线索前还是目标前都能增强检索效果，机制分析将向前显著性效应定位于重复线索后首个词元的上下文表示。

    

    话语边界如何影响语言模型从上下文中检索哪些信息？我们使用受控的随机词元序列和自然语言提示，研究了标点符号和聊天模板分隔符的作用。在各项任务中，边界的放置位置会强化归纳能力，并改变相互竞争的上下文关联的相对影响力。令人惊讶的是，无论话语边界位于线索之前还是位于较早的目标之前，都会出现类似的提升，这既放大了向后检索，也增强了向前显著性。我们在 Pythia 2.8B、Qwen 2.5（1.5B、3B、7B 基础版和指令版）、Gemma 4（E2B、E2B-it、E4B、E4B-it）、SmolLM2、Falcon 3 和 OLMo 2 等多种模型中观察到了这些效应。对 GPT-2 small 的机制分析表明，大部分向前显著性效应源于紧随重复线索首次出现之后的词元的上下文化表示，并通过相对较少的一组注意力头键/值通路传递。

    arXiv:2612.12193v1 Announce Type: cross  Abstract: How do discourse boundaries influence which information language models retrieve from context? We study punctuation and chat-template delimiters using controlled random-token sequences and natural-language prompts. Across tasks, boundary placement strengthens induction and changes the relative influence of competing context associations. Rather surprisingly, a similar boost occurs whether a discourse boundary is before the cue or before the earlier target, amplifying backward retrieval as well as forward salience. We observe these effects across Pythia 2.8B, Qwen 2.5 (1.5B, 3B, 7B base and instruct), Gemma 4 (E2B, E2B-it, E4B, E4B-it), SmolLM2, Falcon 3, and OLMo 2. Mechanistic analysis in GPT-2 small localizes most of the forward salience effect to the contextualized representation of the token immediately following the first occurrence of a repeated cue, carried through a relatively small set of attention-head key/value pathways. Bou
    
[^15]: RecScale：序列推荐中“少堆叠、多循环”的参数高效扩展方法

    RecScale: Stack Less, Loop More for Parameter-Efficient Scaling in Sequential Recommendation

    [https://arxiv.org/abs/2612.12107](https://arxiv.org/abs/2612.12107)

    RecScale通过递归参数共享与深度特定低秩特化相结合，将序列推荐模型的计算深度与独立编码器块数量解耦，在有效深度16下减少约87.5%编码器参数的同时，将性能损失控制在约1%以内。

    

    通过更深的堆叠来扩展序列推荐模型会同时增加计算深度和参数数量，这就引出了一个关键问题：究竟需要多少独立参数化才能保持推荐性能。我们提出了RecScale，这是一个将递归参数共享与深度特定低秩特化相结合的框架，实现了计算深度与独立编码器块数量的解耦。我们在基于注意力的HSTU和基于状态空间的Mamba-2编码器上实例化了RecScale，从头开始联合训练共享权重和适配器。在四个Amazon数据集上的实验表明，在匹配有效深度为16的情况下，将两个编码器块在八个循环迭代中共享，可使编码器参数减少约87.5%，平均相对性能损失约为3-4%。而加入深度特定的特化后，HSTU的平均NDCG@10损失缩小至0.94%，Mamba-2更是获得了1.50%的性能提升，同时保留了……

    arXiv:2612.12107v1 Announce Type: cross  Abstract: Scaling sequential recommenders through deeper stacks increases computational depth and parameter count together, raising the question of how much independent parameterization is needed to preserve recommendation performance. We introduce RecScale, a framework that combines recursive parameter sharing with depth-specific low-rank specialization, decoupling computational depth from the number of independent encoder blocks. We instantiate RecScale on attention-based HSTU and state-space Mamba-2 encoders, jointly training shared weights and adapters from scratch. Experiments on four Amazon datasets show that, at a matched effective depth of 16, sharing two blocks across eight loop iterations reduces encoder parameters by approximately 87.5%, with average relative performance losses of approximately 3-4%. Adding depth-specific specialization narrows HSTU's average NDCG@10 loss to 0.94% and yields a 1.50% gain for Mamba-2, while retaining e
    
[^16]: 并非每个工作流程都有帮助：为代理式RAG发现、验证和组装工作流程

    Not Every Workflow Helps: Discover, Verify, and Assemble Workflows for Agentic RAG

    [https://arxiv.org/abs/2612.11788](https://arxiv.org/abs/2612.11788)

    该论文揭示了RAG工作流程复用中的三种失效现象，并提出REMEDY-RAG框架，通过发现、验证和组装三个阶段确保所复用的工作流程在特定证据条件下确实有效，从而避免无效复用。

    

    代理式检索增强生成（RAG）使用工作流程来检索和处理证据。然而，训练RAG策略的计算成本高昂，而手工设计工作流程则需要反复的案例审查与验证。复用过往的工作流程提供了一种替代方案，但此前有效的工作流程在新的条件下可能会适得其反。我们研究了RAG工作流程复用中的失败模式，并识别出三种现象：工作流程逆转、成功失配和噪声放大循环。这些发现促使我们去验证一个工作流程在其应用所处的证据条件下是否真正带来收益。为了避免无效复用，我们提出了包含三个阶段的REMEDY-RAG：发现、验证和组装。它从过去的执行中提取工作流程，通过对比无干预情况下的成对增益来学习基于证据条件的分配，并独立地验证这些分配。外部工作流程图会选择经验证的……

    arXiv:2612.11788v1 Announce Type: cross  Abstract: Agentic retrieval-augmented generation (RAG) uses workflows to retrieve and process evidence. However, training RAG policies is computationally expensive, while handcrafting workflows requires repeated case review and validation. Reusing past workflows offers an alternative, but previously effective workflows may become counterproductive under new conditions. We investigate failure modes in RAG workflow reuse and identify three phenomena: Workflow Reversal, Success Mismatch, and Noise Amplification Loop. These findings motivate verifying whether a workflow provides a benefit under the evidence conditions in which it is applied. To avoid ineffective reuse, we propose REMEDY-RAG with three stages: Discover, Verify, and Assemble. It extracts workflows from past executions, learns evidence-conditioned assignments from paired gains over no intervention, and independently verifies these assignments. An external workflow map selects a verifie
    
[^17]: 面向智能体Web的权限感知答案缓存

    Permission-Aware Answer Caching for the Agentic Web

    [https://arxiv.org/abs/2612.11779](https://arxiv.org/abs/2612.11779)

    本文提出一种权限感知的答案缓存机制，通过记录答案溯源信息、在服务前重新验证消费用户的实时授权，并利用紧凑权限指纹在相同有效授权的条目间共享决策，从而实现智能体Web系统中跨用户安全地缓存与复用答案。

    

    智能体Web系统通过从跨组织边界共享的权限化知识源中生成文本来回答问题，不同用户可以看到不同的内容。在提出相似问题的用户之间缓存并复用生成的答案，可以降低延迟和模型调用成本，但朴素的语义缓存是不安全的：由于缓存仅以问题相似性作为键，从一个用户可读取的文档生成的答案可能会被提供给另一个无权访问的用户，从而静默泄露受限内容。本文提出了一种权限感知的答案缓存，使跨用户复用变得安全。每个缓存条目记录其答案的溯源信息，缓存在提供服务之前会根据该溯源信息重新检查消费用户的实时授权；授权失败时将回退到重新生成答案，而不是泄露内容。一种紧凑的权限指纹可在具有相同有效授权的条目之间共享决策并使条目失效。

    arXiv:2612.11779v1 Announce Type: cross  Abstract: Agentic Web systems answer questions by generating text from permissioned knowledge sources shared across organizational boundaries, where users see different content. Caching and reusing generated answers across users who ask similar questions cuts latency and model-invocation cost, but naive semantic caching is unsafe: because the cache keys on question similarity alone, an answer generated from documents one user can read may be served to another who cannot, silently leaking restricted content. This paper presents a permission-aware answer cache that makes cross-user reuse safe. Each entry records the provenance of its answer, and the cache re-checks the consuming user's live authorization against that provenance before serving; authorization failures fall through to fresh generation rather than leaking. A compact permission fingerprint shares the decision across entries with identical effective authorization and invalidates entries
    
[^18]: 让重排序器阅读判决书：面向法律检索的长查询聚焦证据与查询自适应专家混合方法

    Let the Reranker Read the Judgment: Long Query-Focused Evidence and a Query-Adaptive Mixture of Experts for Legal Retrieval

    [https://arxiv.org/abs/2612.11751](https://arxiv.org/abs/2612.11751)

    该论文提出“长查询聚焦证据”方法，为每个候选文档智能选取最多16,000字符的证据摘录（保留文档开头、与查询最相似的段落及判决主文），无需训练即可显著提升法律检索重排序性能。

    

    法律检索系统使用交叉编码器对稠密检索器的候选结果进行重排序，但通常只向重排序器展示每个文档的开头部分或单个匹配段落。法律文档篇幅很长，而决定相关性的文本——例如法院对争议焦点的说理部分或许可证深处的条款——往往远离文档开头。当前的重排序器每个查询-文档对最多可读取32K token，因此其所见的证据可以被选择出来而非简单截断。我们提出长查询聚焦证据方法：为每个候选文档选取最多16,000字符的摘录，其中保留文档的开头、与查询最相似且保持原始顺序的段落，以及判决书的裁判主文部分。仅使用现成的重排序器且无需任何训练，该方法将四种语言21个法律检索数据集上的宏平均nDCG@10从79.40提升至81.30，在欧洲人权法院判决书数据集上从55.8提升至70.9。

    arXiv:2612.11751v1 Announce Type: cross  Abstract: Legal retrieval systems rerank the candidates of a dense retriever with a cross-encoder, but they usually show the reranker only the opening of each document or a single matching passage. Legal documents are long, and the text that decides relevance, such as the court's reasoning on the point at issue or a clause deep inside a licence, often lies far from the opening. Current rerankers read up to 32K tokens per query-document pair, so the evidence they see can be selected instead of truncated. We propose long query-focused evidence: for every candidate, an excerpt of up to 16,000 characters that keeps the document's opening, the passages most similar to the query in their original order, and the operative part of judgments. With an off-the-shelf reranker and no training, it raises macro nDCG@10 on 21 legal retrieval datasets in four languages from 79.40 to 81.30 and on judgments of the European Court of Human Rights from 55.8 to 70.9. 
    
[^19]: 检索性能提升中有多少是噪声？

    How Much of a Retrieval Gain Is Noise?

    [https://arxiv.org/abs/2612.10224](https://arxiv.org/abs/2612.10224)

    该论文揭示图像和视频检索基准因将同一测试项的多个查询视为独立样本而低估了统计噪声（误差棒偏小约3倍），导致模型比较中的显著性被误判，并提出三种简单修正方法及配套工具。

    

    图像和视频检索基准测试通常为每个测试项提供多个文本查询，例如每张图像配五个描述文本，或每个视频约四十个描述文本，但结果报告时却假设每个查询是相互独立的。我们测量了这种做法所掩盖的问题。当测试项拥有大量查询时，误差棒会偏小约3倍：这一现象在MSVD的人工描述文本以及基于改写文本构建的基准上都得到验证。在MSVD上，微调模型之间的10组比较中有4组仅在常规计算方式下才显得显著，而同一训练配方两次运行的结果在大约一半的情况下看起来存在显著差异。对于每张图像配五个描述的情况（COCO、Flickr30k），影响较小（1.2-1.3倍），但测试集规模较小：在Flickr30k上，两个微调模型之间需要约1.8个R@1点的差距才能被可靠检测出来（80%统计功效），因此单次运行带来的一两点提升在声称有效之前需要给出置信区间。训练随机种子又会带来大约同等程度的额外噪声。我们提出三种简单的修正方法，并发布了一个工具。

    arXiv:2612.10224v1 Announce Type: cross  Abstract: Image and video retrieval benchmarks give each test item several text queries, such as five captions per image or about forty per video, but results are reported as if every query were independent. We measure what this hides. When items have many queries, error bars are about 3x too small: on MSVD's human captions as on a benchmark built from paraphrases. On MSVD, 4 of 10 comparisons between fine-tuned models look significant only under the usual calculation, and two training runs of the same recipe look significantly different about half the time. With five captions per image (COCO, Flickr30k) the effect is smaller (1.2-1.3x), but the test sets are small: on Flickr30k, two fine-tuned models need a gap of about 1.8 R@1 points to be detected reliably (80% power), so a single-run gain of one or two points needs an interval before it is claimed. Training seeds add about as much noise again. We suggest three simple fixes and release a tool
    
[^20]: 评估固定图像索引下的查询编码器更新：校准、迁移、更新规模与排名深度

    Evaluating Query-Encoder Updates for a Fixed Image Index: Calibration, Transfer, Update Size, and Rank Depth

    [https://arxiv.org/abs/2612.08575](https://arxiv.org/abs/2612.08575)

    该论文系统评估了在固定图像索引下仅更新查询编码器的做法，揭示出查询均值校准、跨数据集迁移能力、更新规模与排名深度这四个评估维度会显著扭曲甚至逆转更新收益的表观结论。

    

    仅更新查询编码器即可在无需重新编码的情况下，保持文生图服务中已存储图像索引的有效性。我们在MS-COCO上为四个双塔编码器（两个CLIP模型、SigLIP 2和GME-2B）拟合低秩的文本侧更新，并在保留的COCO字幕以及完整的Fashion200K、VisualNews和RSICD目录上，针对冻结的图像向量进行评估。研究发现了三种会扭曲甚至逆转结论的评估选择。第一，无需任何训练，仅减去经过调优比例的源查询均值即可带来0.74至2.46个点的Recall@5提升，这相当于相对原生编码器表观增益的42%至144%，并且在两个CLIP模型上逆转了测量结果的正负号；在SigLIP 2上，经过校准的原始模型反而比更新后的模型高出0.23个点。第二，三种普通的更新使完整目录（542,246张图像）的VisualNews Recall@5下降2.1至2.4个点，其中包括在COCO上没有可测量增益的SigLIP 2。第三，在保留完整正样本且均匀分布的图库上计算的Recall@$k$……（摘要在此处被截断）

    arXiv:2612.08575v1 Announce Type: new  Abstract: Updating only the query encoder keeps a text-to-image service's stored image index valid without re-encoding. We fit low-rank text-side updates on MS-COCO for four dual encoders (two CLIP models, SigLIP 2, and GME-2B) and evaluate against frozen image vectors on held-out COCO captions and the full Fashion200K, VisualNews, and RSICD catalogs. Three evaluation choices can distort or reverse conclusions. First, subtracting a tuned fraction of the source query mean without training adds 0.74 to 2.46 Recall@5 points, accounting for 42% to 144% of apparent gains over native encoders and reversing the measured sign on both CLIP models. On SigLIP 2, the calibrated original outperforms the update by 0.23 points. Second, three ordinary updates lower full-catalog VisualNews Recall@5 (542,246 images) by 2.1 to 2.4 points, including SigLIP 2, which shows no measurable COCO gain. Third, Recall@$k$ on a uniform positive-preserving gallery retaining fra
    
[^21]: 一群不守规矩的机器人！对生成式AI聊天机器人服务遵守robots.txt情况的蜜罐审计

    A Legion of Unruly Robots! A Honeypot Audit of Generative AI Chatbot Services' Compliance with robots.txt

    [https://arxiv.org/abs/2612.05667](https://arxiv.org/abs/2612.05667)

    本研究首次对生成式AI聊天机器人服务的robots.txt合规性开展受控蜜罐审计——通过部署24个带有四种同意信号设置的合成科研人员主页并每日探测120天——揭示了各服务商在训练、索引与检索等不同管道间遵守同意信号的不一致与违规现象。

    

    生成式AI聊天机器人服务日益通过检索和综合网络内容来回答用户提问，这加剧了围绕抓取开放网络之机器人的紧张关系。在缺乏其他低门槛技术解决方案的情况下，机器人排除协议（robots.txt）仍是网站发布者授予或拒绝机器人访问其内容的主要方式。这一自愿同意体系正处于危机之中，然而此前的证据大多是观察性的，据我们所知，目前尚无针对生成式AI聊天机器人服务合规性的受控审计。此外，提供商如今为训练数据收集、搜索索引和提示时检索运行着相互独立的管道，因此在一个管道中遵守同意信号并不意味着会延续到另一个管道。我们对六家聊天机器人服务开展了受控蜜罐审计：我们发布了24个合成的科研人员主页，每个主页分别置于四种同意信号设置之一，并通过提供商API每日进行探测，持续120天，同时对结果进行比较……（原文摘要在此处截断）

    arXiv:2612.05667v1 Announce Type: new  Abstract: Generative AI chatbot services increasingly answer user prompts by retrieving and synthesising web content, intensifying tensions over the bots that scour the open web. In the absence of other low-barrier technical solutions, the Robots Exclusion Protocol (robots.txt) remains the primary way for web publishers to grant or deny bots access to their content. This voluntary consent system is in crisis, yet prior evidence is largely observational, and to our knowledge no controlled audit of GenAI chatbot services' compliance exists. Moreover, providers now run separate pipelines for training data collection, search indexing, and prompt-time retrieval, so honouring a consent signal in one pipeline need not carry over to another. We ran a controlled honeypot audit of six chatbot services: we published 24 synthetic researcher profiles, each under one of four consent-signal settings, probed them daily through provider APIs for 120 days, and comp
    
[^22]: 面向工业推荐的高效业务可控自回归重排

    Efficient Business-Controllable Autoregressive Re-ranking for Industrial Recommendation

    [https://arxiv.org/abs/2612.04447](https://arxiv.org/abs/2612.04447)

    该论文提出一种业务可控、掩码驱动的判别式自回归重排框架，通过动态注意力与可行性掩码编码依赖关系、统一静态服务图与跨轮缓存优化推理效率、以及非对角Transformer缓解自环主导问题，在保留显式评分以支持业务控制的同时解决了工业推荐生成式重排的延迟瓶颈。

    

    生成式重排将每个决策条件化于先前已选物品之上，从而实现具备上下文感知能力的列表建模。然而工业部署面临两大障碍：一是业务控制需要显式的候选级评分，二是每一轮需要对数百个候选物品进行打分，使投影和注意力计算成为延迟瓶颈。本文提出了一种业务可控的、掩码驱动的判别式自回归重排框架。该框架保留了显式评分，并将业务系数和在线控制表示为模型输入。动态注意力与可行性掩码编码了自回归依赖关系以及业务兼容的候选选择。多轮预测、规则执行与选择在统一的静态服务图中运行，从而实现图级别的优化。跨轮缓存机制可复用轮次不变的投影计算。对于更深的网络层，非对角Transformer（Off-Diagonal Transformer, ODT）通过移除候选侧的键值投影来缓解自环主导问题。

    arXiv:2612.04447v1 Announce Type: cross  Abstract: Generative re-ranking conditions each decision on previously selected items, enabling context-aware list modeling. Industrial deployment faces two barriers: business controls require explicit candidate-level scores, and scoring hundreds of candidates at every round makes projection and attention a latency bottleneck.   We propose a business-controllable, mask-driven discriminative auto-regressive (AR) re-ranking framework. It preserves explicit scores and represents business coefficients and online controls as model inputs. Dynamic attention and feasibility masks encode AR dependencies and business-compatible candidate selection. Multi-round prediction, rule execution, and selection run in a unified static serving graph, enabling graph-level optimization. Cross-round caching reuses round-invariant projections. For deeper layers, the Off-Diagonal Transformer (ODT) mitigates Self-Loop Dominance by removing candidate-side key-value projec
    
[^23]: 窗口杠杆：在客户行为预测中，更长的观察窗口的影响超过数据量、模型容量与架构的效果

    The Window Lever: Longer Observation Windows Outweigh the Observed Effects of Data, Capacity, and Architecture in Customer Behavior Forecasting

    [https://arxiv.org/abs/2611.26521](https://arxiv.org/abs/2611.26521)

    在长时程客户行为预测中，将观察窗口从8周延长到16周所带来的性能提升超过了增加数据量、扩大模型容量或采用新架构的效果，且匹配测试表明这一增益甚至被原始比较所低估。

    

    在我们关于长时程客户行为预测的实验中，更长的观察窗口所产生的效果超过了更多数据、更大模型容量和更新架构所带来的效应。所谓窗口，是指模型在预测目标周之前能观察到的历史周数。在100万客户规模下，将窗口从8周延长到16周，在所有模型族中都带来了 +0.070 到 0.107 的对数空间 R² 原始提升。匹配测试队列（在每个窗口下对相同的客户-周进行评分）表明，这种原始比较实际上低估了其涵盖的每个模型族的增益。这一方向性结论在五个公开数据集上均成立，其中四个数据集的时间跨度超过一年（岭回归和我们的transformer在全部五个数据集上进行了验证）。在我们的内部数据上，更长的窗口允许纳入最多多10%的、更“冷”（历史更少）的训练客户，而匹配方法无法消除这一效应。我们的设计并未将窗口长度与日历覆盖范围分离开，因为每个测试锚点（即进行预测的周）都落在同一个八周区间内。在训练期锚点上，每周岭回归……（原文在此处截断）

    arXiv:2611.26521v1 Announce Type: new  Abstract: In our experiments on long-horizon customer-behavior forecasting, a longer observation window outweighed the observed effects of more data, more capacity and newer architectures. The window is the weeks of history a model sees before the week it forecasts from. Going from an 8- to a 16-week window adds a raw +0.070 to 0.107 log-space $R^2$ in every family at 1M. Matched test cohorts, which score the same customer-weeks at every window, show this raw comparison understates the gain in every family they cover. The direction holds on five public datasets, four spanning over a year (ridge and our transformer on all five). On our internal data, longer windows admit up to 10% more and colder training customers, which matching does not fix. Our design does not separate window length from calendar coverage, because every test anchor (the week a forecast is made from) falls in one eight-week band. On training-period anchors, the weekly ridge prob
    
[^24]: IntentGR：增强意图以实现搜索中的端到端个性化生成式检索

    IntentGR: Enhancing Intent for End-to-End Personalized Generative Retrieval in Search

    [https://arxiv.org/abs/2611.22788](https://arxiv.org/abs/2611.22788)

    提出 IntentGR，通过在语义标识符分词和序列生成两个阶段显式引入查询意图与查询相关信息，弥补了端到端个性化生成式检索中意图引导不足的问题，使检索结果更好对齐用户即时搜索意图。

    

    搜索中的个性化生成式检索应当同时满足用户的即时搜索意图与长期偏好。近期主要在推荐场景中探索的端到端方法，将物品分词与序列生成统一在同一个模型内，使语义标识符（SIDs）能够面向下游生成目标进行优化。然而，这些方法通常仅将查询当作输入特征，未能显式地利用它来指导标识符学习或序列生成。这导致意图引导在分词阶段和生成阶段都比较薄弱，使得生成的语义标识符偏向高频词元模式，而非当前的搜索意图。在本工作中，我们发现将额外的查询相关信息融入端到端生成式检索框架十分重要。基于这一发现，我们提出了 IntentGR，一种意图增强的端到端……（原文摘要在此处截断）

    arXiv:2611.22788v1 Announce Type: new  Abstract: Personalized generative retrieval in search should jointly satisfy the user's immediate search intent and long-term preference. Recent end-to-end approaches, primarily explored in recommendation, unify item tokenization and sequence generation within a single model, allowing semantic identifiers (SIDs) to be optimized toward the downstream generation objective. However, these methods often treat the query merely as an input feature, without explicitly leveraging it to guide either identifier learning or sequence generation. This leaves intent guidance weak in both the tokenization and the generation stage, causing generated semantic identifiers to drift toward high-frequency token patterns rather than the current search intent. In this work, we find that incorporating additional query-related evidence into the framework of end-to-end generative retrieval is important. Based on this finding, we propose IntentGR, an intent-enhanced end-to-
    
[^25]: 面向模型感知紧凑语义检索的俄罗斯套娃哈希表示

    Matryoshka Hash Representations for Model-Aware Compact Semantic Retrieval

    [https://arxiv.org/abs/2609.07276](https://arxiv.org/abs/2609.07276)

    该论文提出俄罗斯套娃式哈希表示，使同一个压缩编码的各长度前缀均可直接检索，从而让检索系统无需重新编码语料库就能灵活地在不同字节预算下切换效率与质量的权衡点。

    

    检索增强生成（RAG）依赖于稠密检索：每篇文档被存储为一个学习到的向量，查询通过在该向量空间中寻找最近邻来得到回答。在语料库规模下，为每篇文档保存一个全精度向量是索引的主要开销，因此检索系统将每个向量替换为几字节的短编码——这一步称为量化。标准的量化器（如乘积量化 PQ）会选择最能重构原始向量的编码。如果一个编码能同时服务多个字节预算，它将更加有用：当它的各个短前缀均可直接检索时，部署方无需重新编码整个语料库即可设定效率与质量的工作点。但在单一目标下训练所有前缀，会使得前面的比特成为多个预算之间的折中——短编码性能提升的同时，全宽编码的性能却会下降。量化到低位表示（如二进制编码），进一步……

    arXiv:2609.07276v1 Announce Type: cross  Abstract: Retrieval-augmented generation (RAG) depends on dense retrieval: each document is stored as a learned vector, and a query is answered by finding its nearest neighbors in that vector space. Keeping one full-precision vector per document is the dominant index cost at corpus scale, so retrieval systems replace each vector with a short code of a few bytes---a step called quantization. Standard quantizers such as product quantization (PQ) pick the code that reconstructs the original vector most closely.   A single code is even more useful if it serves several byte budgets at once: when its short prefixes are each directly searchable, a deployment can set its efficiency--quality operating point without re-encoding the corpus. But training all prefixes under one objective makes the early bits a compromise across budgets---short codes improve while the full-width code degrades. Quantization to low-bit representation, such as binary codes, furt
    
[^26]: 生成式文档检索中的令牌级信用分配优化

    Token-Level Credit Assignment Optimization for Generative Document Retrieval

    [https://arxiv.org/abs/2608.12049](https://arxiv.org/abs/2608.12049)

    本文提出了一种针对生成式文档检索的细粒度强化学习框架，通过分配令牌级相关性奖励，解决了现有方法中序列级奖励导致的信用分配模糊问题，从而提升检索性能。

    

    arXiv:2608.12049v1 公告类型：新 摘要：生成式检索模型通过自回归生成文档标识符（DocIDs）来执行文档检索。该过程自然形成一个顺序决策问题，其中每个解码步骤选择一个DocID令牌，完整的令牌序列决定检索到的文档。然而，检索效果通常仅在完整DocID生成后进行评估，这导致令牌级生成与文档级相关性监督之间存在不匹配。因此，现有的生成式检索强化学习方法大多依赖序列级奖励，将相同的文档级反馈传播到所有解码步骤。这种粗粒度反馈使得难以识别哪些令牌决策对检索成功或失败负责。在本工作中，我们提出了一种基于令牌级相关性奖励的生成式检索细粒度强化学习框架，而非仅依赖文档级反馈。

    arXiv:2608.12049v1 Announce Type: new  Abstract: Generative retrieval models perform document retrieval by autoregressively generating document identifiers (DocIDs). This process naturally forms a sequential decision problem, where each decoding step selects a DocID token and the complete token sequence determines the retrieved document. However, retrieval effectiveness is typically evaluated only after the full DocID is generated, creating a mismatch between token-level generation and document-level relevance supervision. As a result, existing reinforcement learning methods for generative retrieval mostly rely on sequence-level rewards, where the same document-level feedback is propagated to all decoding steps. Such coarse-grained feedback makes it difficult to identify which token decisions are responsible for successful or failed retrieval.   In this work, we propose a fine-grained reinforcement learning framework for generative retrieval with token-level relevance rewards. Instead 
    
[^27]: Diffusion-GR2：扩散式生成推理重排序器

    Diffusion-GR2: Diffusion Generative Reasoning Re-ranker

    [https://arxiv.org/abs/2607.01170](https://arxiv.org/abs/2607.01170)

    该论文提出 Diffusion-GR2，将生成式推理重排序器 GR2 转换为块扩散模型，通过转换微调与策略内蒸馏弥合结构性和分布性差距，在保持重排序准确率的同时实现长推理轨迹的并行去噪，从而大幅加速推荐重排序。

    

    生成式推理重排序器通过在重新排序候选列表之前先生成一段推理轨迹来提升推荐准确率，但其自回归（AR）解码器每生成一个 token 都需要一次顺序前向传播，而推理轨迹又远长于最终排序结果。块扩散模型能够并行地对多个位置进行去噪，然而简单地将 AR 重排序器直接转换过来会产生两个准确率差距：一是结构性差距，因为独立预测的答案位置可能出现候选重复或遗漏；二是分布性差距，因为在固定的教师轨迹上进行微调相对于模型自身的解码而言是离策略（off-policy）的。我们提出 Diffusion-GR2，将 GR2 重排序器转换为块扩散模型。转换微调使以 AR 方式初始化的模型能够在无需外部受限解码器的情况下对格式良好的排序进行去噪。如果仍存在残余差距，策略内蒸馏则提供密集……

    arXiv:2607.01170v5 Announce Type: replace-cross  Abstract: Generative reasoning re-rankers improve recommendation accuracy by emitting a reasoning trace before re-ordering a candidate list, but their autoregressive (AR) decoder requires one sequential forward pass per token, and the trace is much longer than the final ranking. Block-diffusion models can denoise many positions in parallel, yet naively converting an AR re-ranker creates two accuracy gaps: a \emph{structural} gap, because independently predicted answer positions may duplicate or omit candidates, and a \emph{distributional} gap, because fine-tuning on fixed teacher trajectories is off-policy relative to the model's own decoding. We propose \textbf{Diffusion-GR2}, which converts the GR2 re-ranker into a block-diffusion model. \emph{Conversion fine-tuning} adapts the AR-initialized model to denoise a well-formed ranking without an external constrained decoder. If a residual gap remains, on-policy distillation provides dense 
    
[^28]: 语义修剪与辅助多步预测用于生成式推荐

    Semantic Trimming and Auxiliary Multi-step Prediction for Generative Recommendation

    [https://arxiv.org/abs/2604.05329](https://arxiv.org/abs/2604.05329)

    本文提出STAMP框架，通过语义修剪和辅助多步预测的双端优化策略，解决生成式推荐中语义稀释效应导致的训练开销和性能不稳定问题。

    

    生成式推荐（GR）最近从原子项目索引转向基于语义ID（SID）的框架，以捕捉内在项目关系并增强泛化能力。然而，采用高粒度SID带来了两个关键挑战：由于序列扩展导致的过高训练开销，以及以非单调精度波动为特征的不稳定性能可靠性。我们识别出这些看似不同的问题根本上源于语义稀释效应，其中冗余令牌浪费大量计算并稀释了推荐中本已稀疏的学习信号。为解决这一问题，我们提出STAMP（语义修剪与辅助多步预测），一个利用双端优化策略的框架。我们认为有效的SID学习需要同时解决低输入信息密度和稀疏输出监督的问题。在输入侧，我们引入语义自适应修剪机制。

    arXiv:2604.05329v2 Announce Type: replace  Abstract: Generative Recommendation (GR) has recently transitioned from atomic item-indexing to Semantic ID (SID)-based frameworks to capture intrinsic item relationships and enhance generalization. However, the adoption of high-granularity SIDs leads to two critical challenges: prohibitive training overhead due to sequence expansion and unstable performance reliability characterized by non-monotonic accuracy fluctuations. We identify that these disparate issues are fundamentally rooted in the Semantic Dilution Effect, where redundant tokens waste massive computation and dilute the already sparse learning signals in recommendation. To counteract this, we propose STAMP (Semantic Trimming and Auxiliary Multi-step Prediction), a framework utilizing a dual-end optimization strategy. We argue that effective SID learning requires simultaneously addressing low input information density and sparse output supervision. On the input side, Semantic Adapti
    
[^29]: 基于大语言模型的嵌入：注意力值比隐藏状态更好地编码句子语义

    LLM-based Embeddings: Attention Values Encode Sentence Semantics Better Than Hidden States

    [https://arxiv.org/abs/2602.01572](https://arxiv.org/abs/2602.01572)

    本文发现LLM中的注意力值向量比隐藏状态更能捕捉句子级语义，并提出了一种无需训练的值聚合方法，通过对多层词元值进行池化，其句子嵌入性能超越了现有基于LLM的方法，甚至可以匹敌基于集成的方法。

    

    句子表示是许多自然语言处理（NLP）应用的基础。虽然近期的许多方法利用大语言模型（LLM）来获取句子表示，但大多数方法依赖于最后一层的隐藏状态，而这些隐藏状态是为下一个词元预测而优化的，因此往往无法捕捉全局的句子级语义。本文引入了一个全新的视角，证明注意力值向量比隐藏状态能更有效地捕捉句子语义。我们提出了值聚合，这是一种简单的方法，可以对跨多个层和多个词元索引位置的词元值进行池化。在无需训练的设置下，VA优于其他基于LLM的嵌入方法，甚至能够匹配或超越基于集成方法的MetaEOL。此外，我们证明了当与合适的提示词配合使用时，层注意力输出可以被解释为对齐的加权值向量。具体而言，最后一个词元的注意力分数……

    arXiv:2602.01572v3 Announce Type: replace  Abstract: Sentence representations are foundational to many Natural Language Processing (NLP) applications. While recent methods leverage Large Language Models (LLMs) to derive sentence representations, most rely on final-layer hidden states, which are optimized for next-token prediction and thus often fail to capture global, sentence-level semantics. This paper introduces a novel perspective, demonstrating that attention value vectors capture sentence semantics more effectively than hidden states. We propose Value Aggregation (VA), a simple method that pools token values across multiple layers and token indices. In a training-free setting, VA outperforms other LLM-based embeddings, even matches or surpasses the ensemble-based MetaEOL. Furthermore, we demonstrate that when paired with suitable prompts, the layer attention outputs can be interpreted as aligned weighted value vectors. Specifically, the attention scores of the last token function
    
[^30]: 大型排序模型中语义词元胜过ID：从缩放定律的视角看

    Semantic Tokens Beat IDs in Large Ranking Models: A Scaling Law Perspective

    [https://arxiv.org/abs/2601.22694](https://arxiv.org/abs/2601.22694)

    论文提出TRM框架，从缩放定律视角证明语义词元比物品/查询ID具有更大的扩展潜力，在稀疏存储减少72%的同时AUC提升0.85%，且随模型容量增大持续超越现有最先进模型。

    

    近期关于扩展排序模型的研究已经为推荐系统和搜索引擎带来了显著提升。然而，大多数大规模排序系统依赖于物品和查询ID，即每个物品或查询都被视为一个独立的类别符号，并映射到一个可学习的嵌入。随着物品和查询的快速出现与消失，这些嵌入变得难以训练和维护。这种不稳定性阻碍了神经网络参数的有效学习，并限制了排序模型的可扩展性。在本文中，我们证明了语义词元相比物品和查询ID具有更大的扩展潜力。我们提出的框架TRM改进了词元的生成与应用流程，在稀疏存储减少72%的同时实现了0.85%的AUC提升。大量实验进一步表明，随着模型容量的扩展，TRM始终优于当前最先进的模型。最后，TRM已经……

    arXiv:2601.22694v2 Announce Type: replace  Abstract: Recent studies on scaling up ranking models have achieved substantial improvement for recommendation systems and search engines. However, most large-scale ranking systems rely on item and query IDs, where each item or query is treated as an independent categorical symbol and mapped to a learned embedding. As items and queries rapidly appear and disappear, these embeddings become difficult to train and maintain. This instability impedes effective learning of neural network parameters and limits the scalability of ranking models. In this paper, we show that semantic tokens possess greater scaling potential compared to item and query IDs. Our proposed framework TRM improves the token generation and application pipeline, leading to a 72% reduction in sparse storage while achieving a 0.85% increase in AUC. Extensive experiments further show that TRM consistently outperforms state-of-the-art models as model capacity scales.Finally, TRM has
    

