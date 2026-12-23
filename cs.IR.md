# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Personalized Flow Matching with Dual Preference Dynamics for Sequential Recommendation](https://arxiv.org/abs/2612.37739) | 提出PMFlow框架，从用户历史导出的个性化先验出发缩短生成轨迹，并通过多流架构分别建模稳定的长期偏好与易变的短期兴趣，从而提升序列推荐效果。 |
| [^2] | [Supernova: Scaling Vector Search Evaluation to 10 Billion Vectors](https://arxiv.org/abs/2612.37646) | 提出了开源工具包 Supernova，实现分布式嵌入生成与可扩展的最近邻搜索，并发布了包含100亿稠密向量和100亿稀疏向量的Q-FineWeb-10B等基准测试，将向量搜索评估扩展至100亿向量规模。 |
| [^3] | [BR-Tax-Law: A Test Collection for Statutory Article Retrieval in Brazilian Portuguese](https://arxiv.org/abs/2612.37623) | 本文提出了首个面向巴西葡萄牙语税务领域法定条款检索的测试集合BR-Tax-Law，提供了多种相关性判断配置，并通过实验验证了检索系统排序在不同判断配置下的稳定性。 |
| [^4] | [HAT-RAG: A Hierarchical Agentic Retrieval-Augmented Generation Framework for Reliable Industrial Knowledge Question Answering](https://arxiv.org/abs/2612.37492) | 提出HAT-RAG分层智能体检索增强生成框架，将非结构化工业技术文档转化为可查询的知识库，从而为工业知识问答提供可靠且有据可依的答案。 |
| [^5] | [Mutation Testing for Assessing RAG Pipeline Reliability: The System Prompt as the Primary Grounding Mechanism](https://arxiv.org/abs/2612.37218) | 该论文创新性地将变异测试引入RAG流水线的可靠性评估，通过定义检索、上下文组装、生成配置和查询构造四个阶段的变异算子，发现系统提示词中的接地指令是防止幻觉的首要机制，而检索与上下文变异主要影响相关性而非忠实度。 |
| [^6] | [MAG: Unifying Retrieval, Reranking, and Search Planning through Shared Parameters](https://arxiv.org/abs/2612.37124) | 提出MAG框架，通过共享一个4B模型的全套参数来统一智能体RAG中的检索、重排序与搜索规划三个阶段（前四层用于检索、十二层用于过滤、全部32层用于重打分与规划），并发现查询中包含连接段落与问题的实体信息时，浅层重排序器可超越更深层的模型，同时借助浅层过滤机制将重排序时间缩短26%。 |
| [^7] | [Scandalous: Characterizing Knowing Error in Football Decisions](https://arxiv.org/abs/2612.37045) | 该论文提出"Scandalous"框架，通过精确下界 $\max\{0,1-(1-\kappa)/e\}$ 和无需独立性假设的认证定理来量化足球判罚中“明知故犯”错误的概率，并以涵盖三个赛季全部英超比赛的基准数据集进行验证。 |
| [^8] | [The Reliability Horizon: A Temporal Stress Test for Forecast Recalibration](https://arxiv.org/abs/2612.37000) | 该论文提出“可靠性地平线”部署协议，要求校准增益通过跨提前期平衡审计、效用护栏和独立时间验证三项检验，从而识别出真正可在部署后长期有效的预测再校准（如Polymarket与Metaculus的稳定校准、Kalshi需重新校准），并阻止语言模型预测器中回顾性有效但前瞻性不可靠的微小增益上线。 |
| [^9] | [Read Grouping and the Capacity of DNA Storage Channels](https://arxiv.org/abs/2612.36958) | 该论文确定了DNA存储信道中聚合译码与分组译码两种情形下的容量，并证明即使两种容量均为正，利用读取分组信息也能严格提升信道容量。 |
| [^10] | [HighwayRAG: Compiling Entity-Mediated Walks into a Passage Graph for Millisecond Multi-Hop Retrieval](https://arxiv.org/abs/2612.36907) | HighwayRAG通过离线将实体介导的PPR游走预编译为加权段落图，避免了在线迭代计算，实现了毫秒级的高效多跳检索。 |
| [^11] | [B2B-Parts-Rec: A Novel Dataset to Study Business-to-Business Recommendation Problems](https://arxiv.org/abs/2612.36801) | 该论文发布了首个公开可用的大规模真实B2B工业采购交易数据集B2B-Parts-Rec（涵盖六年内24,512笔订单与285,919条订单明细），并配套分析流水线以揭示B2B推荐场景的独特统计特性，填补了B2B推荐研究的公共数据空白。 |
| [^12] | [Break the Chain, Gain a Margin: A Theory of Multi-Step Reasoning in LLMs](https://arxiv.org/abs/2612.36729) | 该论文提出了一个基于图论的大语言模型多步推理理论，证明模型虽然能内部识别长推理链，但链条越长区分真假推理连接的置信度越低，据此提出将长链分解为短段以增大训练间隔的多步推理原则，并在PHyRR强化学习框架中加以实现。 |
| [^13] | [Title Anchors Help, Tested Co-occurrence Edges Do Not: A Component Analysis of LLM-Free Entity Graphs on Wikipedia Multi-Hop Benchmarks](https://arxiv.org/abs/2612.36692) | 该研究通过严格的组件消融分析发现，无LLM实体图谱中的标题锚点结合个性化PageRank游走能显著提升多跳问答检索效果（宏平均Recall@5从70.3提升至80），而基于统计检验的共现边选择方法在多种条件下均无法有效控制错误发现率，对检索无帮助。 |
| [^14] | [BandRank: Interval-Anchored ListMLE for Threshold-Transferable Pointwise Reranking](https://arxiv.org/abs/2612.36574) | BandRank提出了一种区间锚定的ListMLE训练框架，通过在查询共享分数带上施加双侧softplus惩罚，使逐点重排器兼具查询内排序能力与跨查询一致的分数尺度，从而实现可靠的全局阈值迁移。 |
| [^15] | [Rank-Preserving Pruning and the Limits of Aggregate SLOs in Deadline-Constrained Multi-Evidence Retrieval](https://arxiv.org/abs/2612.36494) | 论文提出保序剪枝与截止期限感知控制器，证明了冗余移除与证据支持限制可保持排序输出，并揭示了聚合SLO在截止期限约束的多证据检索中无法保证及时交付的局限性，显著提升了及时完整证据的交付率。 |
| [^16] | [Counterfactual Sparse Matching for Shift-Robust Retrieval in Camera Networks](https://arxiv.org/abs/2612.36485) | 提出CoMPASS重排序器，通过“环境孪生/事件孪生”成对干预训练、原型路由的稀疏支持以及带延迟机制的干预边际，使相机网络检索能够区分事件变化与环境变化，实现对光照、相机、传感器等偏移的鲁棒检索与警报决策。 |
| [^17] | [lit-acquisition: An Open Multi-source Multilingual Biomedical Literature Acquisition System and Multi-Truth Coverage Study](https://arxiv.org/abs/2612.36477) | 该论文提出开源系统lit-acquisition，通过统一接口整合18个以上文献数据源并利用大语言模型进行跨语言查询翻译，在临床遗传变异文献检索中将召回率从约0.27显著提升至约0.45。 |
| [^18] | [Averaging, Not Adding: A Second Relevant Passage Can Lower an LLM Reader's Odds](https://arxiv.org/abs/2612.36181) | 论文发现大语言模型阅读器会以加权平均（倾向于更强的证据）而非累加的方式整合多个相关段落的证据，因此加入第二个较弱的相关段落反而可能降低正确答案的几率，说明段落的价值取决于整个检索列表的构成。 |
| [^19] | [Scale-aware Identifiers for Generative Recommendation](https://arxiv.org/abs/2612.36146) | 提出尺度感知残差量化（SRQ），通过在残差更新中引入投影幅度得到正交且最小范数的残差，并结合分位数幅度标记构建SIGER标识符，从而提升生成式推荐的性能。 |
| [^20] | [TAGGRAPH v2: Hierarchical 5W Filtering for Auditable Agent Memory Retrieval](https://arxiv.org/abs/2612.36145) | TagGraph v2通过对智能体交互记忆建立基于事实的分层5W（谁、什么、何时、何地、为何）标签索引，并采用显式的候选准入、排序与整体打包机制，实现可审计的记忆检索，在LongMemEval-S基准上取得84.62%的问答准确率，显著超过BM25、MiniLM密集检索和混合检索等基线。 |
| [^21] | [Does Reinforcement-Learned Reasoning Make LLM Rerankers Generalise? A Reproducibility Study of Rank-R1](https://arxiv.org/abs/2612.36112) | 该可复现性研究在单张24GB消费级GPU上验证了Rank-R1的GRPO训练结论——以更少数据在域内匹敌监督微调并在推理密集型检索上泛化更优——并进一步检验这些结论在时序推理（TEMPO）与对话式推理（RECOR）新基准上是否依然成立。 |
| [^22] | [The Art of Multi-Modal RAG Search in Vector-Relational Databases: a Systematic Evaluation](https://arxiv.org/abs/2612.35915) | 该论文系统性地评估了向量关系数据库中的多模态RAG搜索，指出统一的向量关系数据库能够兼顾关系型数据管理与向量检索两者的优势，比专门的向量数据库和定制化方案更为可取。 |
| [^23] | [Improving Both Active and New Shopping Mission Engagement with Lightweight Interest Modeling](https://arxiv.org/abs/2612.35836) | 该论文提出MINT——一个在DIN基础上构建的轻量级使命感知兴趣网络，通过多头兴趣表示、时间感知兴趣演化、并行兴趣塔和门控激活四项设计，在不引入昂贵序列模型的情况下同时提升用户对活跃购物使命的参与度并激发新的购物兴趣。 |
| [^24] | [Are We Done with Multi-Hop RAG? An Evidence-Ladder Audit of Five QA Benchmarks](https://arxiv.org/abs/2612.35738) | 该论文提出“证据阶梯”审计方法，对五个评估多跳RAG的问答基准进行检验，发现其中大多数问题已无法衡量检索质量，仅剩包含未命名跳数或隐含关系的串行链式问题仍有较大提升空间。 |
| [^25] | [Towards a Broad View on Meaningful Data Context for Agentic AI](https://arxiv.org/abs/2612.35735) | 本研究提出了一个将智能体AI锚定于其运行环境的数据上下文理论视角，包含三个数据上下文层次（原始数据、元数据与预处理数据、上下文化数据）以及三种上下文管理模式（自上而下、自下而上和自我管理）。 |
| [^26] | [From rules to prompts: a preliminary evaluation of a local large language model pipeline for evidence retrieval in patient-safety incident review](https://arxiv.org/abs/2612.35723) | 本研究开发了一套完全本地化部署的大语言模型流水线，用简洁的行为提示词替代人工规则工程，实现患者安全事件审查中电子健康记录证据的自动检索、相关性过滤与逐字提取，并确保医疗数据不出院。 |
| [^27] | [UniMixer-V2: Co-Scaling Feature Interaction and Sequence Modeling in Recommenders](https://arxiv.org/abs/2612.34300) | 提出UniMixer-V2，通过归一化混合框架在单一模块内实现特征交互与序列建模的协同扩展，并通过共享用户侧计算提升推荐排序效率。 |
| [^28] | [Ask Once, Answer Many: Rethinking Shared Memory for Multi-User Agents Across Organizational Silos](https://arxiv.org/abs/2612.29983) | 该论文提出经验证的联合查询（VJI）框架：联合LLM规划器每轮为多用户发出一个共享查询，由确定性的故障关闭关系路由器为每个用户派生带审计证书的任务级记忆，实现跨组织数据孤岛下“广泛询问、精准交付”的共享内存，性能较批量个体规划提升9.31个百分点。 |
| [^29] | [Zero-LLM Cross-Lingual Graph-Constrained MCP Dispatch: Non-Bijective Statutory Chaining, Split-Conformal Abstention, and the Linear-Readout Expressivity Dichotomy](https://arxiv.org/abs/2612.29724) | 提出一个完全不依赖大语言模型的嵌入式Rust属性图框架，通过五种模式的结构编译谱系、非双射法条链接与分裂保形弃权机制，将22种印度表列语言的查询可靠调度到MCP工具，从而解决跨文字模式漂移、法定取代链断裂与余弦阈值失效三大问题。 |
| [^30] | [ChemVD: Constructing Open-world Reaction Variable Spaces via Hierarchical Contrastive Alignment](https://arxiv.org/abs/2612.12286) | ChemVD提出了一种分层开放候选检索框架，通过共享嵌入空间中的反应-类别联合条件化试剂检索、多正例对比学习以及产率感知监督与化学约束，从不断扩大的候选集中构建紧凑高价值的反应变量子空间，实现更高效的实验条件筛选。 |
| [^31] | [How Much of a Retrieval Gain Is Noise?](https://arxiv.org/abs/2612.10224) | 该论文揭示图像和视频检索基准因将同一测试项的多个查询视为独立样本而低估了统计噪声（误差棒偏小约3倍），导致模型比较中的显著性被误判，并提出三种简单修正方法及配套工具。 |
| [^32] | [Forensic Localization in LLM Multi-Agent Systems](https://arxiv.org/abs/2612.09438) | 该论文提出了LLM多智能体系统中的三级取证定位任务，通过追溯错误的工具调用以定位被入侵的源智能体、被利用的模块及携带恶意载荷的确切单元，并构建了首个取证定位基准MAFL-Bench。 |
| [^33] | [Large-scale biomedical RAG: Corpus scaling, document representation, and efficiency trade-offs](https://arxiv.org/abs/2610.26339) | 该论文通过控制性实验系统研究了语料库规模扩展对生物医学RAG系统的影响，发现小规模语料下的优势在大规模下未必持续存在，且摘要与全文表示的优劣取决于证据对齐情况，为大规模生物医学RAG系统的文档表示选择与效率权衡提供了实证指导。 |
| [^34] | [Inverting Multi-Vector Visual Document Indices](https://arxiv.org/abs/2610.09920) | 该论文揭示了多向量视觉文档索引的严重隐私风险：攻击者无需接触原始文档，仅凭存储的patch向量即可重建出页面图像，恢复近半数的文字和敏感信息，并可通过反演页面以98.4%的准确率定位源页面，作者同时评估了token池化等低成本防护手段的有效性。 |
| [^35] | [Plan Pointers and Record-Directive Form in Budgeted Verification of Inherited Agent Memory](https://arxiv.org/abs/2609.03450) | 该论文通过十二项注册研究发现，写入智能体记忆库的指令形式（准则、裸ID或指针）会以高度模型依赖的方式显著影响预算受限下的记录选择，长度匹配准则可带来35分的提升，但附加ID可能完全抵消准则的效果。 |
| [^36] | [SPAR: Enhancing Industrial-Scale Generative POI Recommendation via Real-World Spatial Perception](https://arxiv.org/abs/2609.02062) | 论文提出SPAR统一框架，通过三个协同阶段将真实的城市空间知识（距离、方向、可达性）显式注入兴趣空间，解决现有生成式POI推荐方法预测结果偏离用户实时位置的问题。 |
| [^37] | [Intuition-Guided Latent Reasoning for LLM-Based Recommendation](https://arxiv.org/abs/2606.27684) | 该论文提出 IntuRec 两阶段框架，受人类直觉引导多步推理的认知神经科学机制启发，通过从用户历史中提取 top-K 候选集作为“推荐直觉”并注入潜在推理过程，解决了现有 LLM 推荐方法推理起点与目标物品嵌入错位、推理轨迹次优的问题。 |
| [^38] | [PETRA: Transforming Web Text for Petroleum-Engineering Domain Adaptation](https://arxiv.org/abs/2606.24346) | PETRA通过将异构公开科技文本转换为136万语块语料库并借助领域过滤、查询生成、困难负样本与教师蒸馏等技术合成检索训练监督，解决了石油工程领域检索训练数据稀缺的问题。 |
| [^39] | [SD-Search: On-Policy Hindsight Self-Distillation for Search-Augmented Reasoning](https://arxiv.org/abs/2605.18299) | SD-Search 通过在线策略后见之明自蒸馏，让单一模型同时扮演仅见当前上下文的学生与利用后见信息指导的教师，从策略自身生成步骤级监督信号，无需外部教师模型或额外标注即可改善搜索增强推理中的查询信用分配。 |
| [^40] | [Incentive-Aware Multi-Fidelity Optimization for Generative Advertising in Large Language Models](https://arxiv.org/abs/2604.06263) | 该论文提出激励感知多保真度机制（IAMFM），将VCG激励机制与多保真度优化相结合，并通过主动反事实优化的“热启动”方法大幅降低计算成本，为预算受限的大语言模型生成式广告提供了兼具激励兼容性、策略无操纵性与计算可行性的统一解决方案。 |
| [^41] | [MemSifter: Offloading LLM Memory Retrieval via Outcome-Driven Proxy Reasoning](https://arxiv.org/abs/2603.03379) | MemSifter提出了一种将大语言模型的记忆检索任务卸载到小型代理模型的新框架，该代理模型通过结果驱动的推理在检索前理解任务需求，从而避免了复杂索引方法的高计算成本和信息丢失，同时几乎不增加推理开销。 |
| [^42] | [DeepXiv-SDK: An Agentic Data Interface for Scientific Literature](https://arxiv.org/abs/2603.00084) | DeepXiv-SDK提出了一个三层的智能体数据接口，通过将非结构化、以人为中心的科学文献数据转换为规范化的结构化JSON表示，使大语言模型智能体能够更有效、高效且具成本意识地访问和利用科学文献。 |
| [^43] | [MERGE: Next-Generation Item Indexing Paradigm for Large-Scale Streaming Recommendation](https://arxiv.org/abs/2601.20199) | 提出了MERGE这一下一代物品索引范式，通过从头自适应构建聚类、动态监控聚类占用并由细到粗合并形成层次化索引结构，有效解决了现有向量量化方法在工业流式推荐中面对高度偏斜、非平稳物品分布时分配精度差和聚类不均衡的问题。 |
| [^44] | [Segregation Before Polarization: How Recommendation Strategies Shape Echo Chamber Pathways](https://arxiv.org/abs/2601.16457) | 该研究在一个扩展的动态有界信任模型中比较基于观点与基于网络结构的推荐算法，发现基于观点的推荐更倾向于“先分隔后极化”的回音室形成路径，使个体更早陷入孤立，而转发机制虽能扩大内容传播范围却使回音室更加牢固。 |
| [^45] | [VeriTaS: The First Dynamic Benchmark for Multimodal Automated Fact-Checking](https://arxiv.org/abs/2601.08611) | VeriTaS 是首个面向多模态自动事实核查的动态基准测试，通过完全自动化的七阶段流程每季度更新来自 54 种语言的文本与视听声明，从而避免静态基准的数据泄露问题，持续可靠地评估自动事实核查系统的真实能力。 |
| [^46] | [MemoBrain: Executive Memory as an Agentic Brain for Reasoning](https://arxiv.org/abs/2601.08079) | MemoBrain提出了一种面向工具增强智能体的执行记忆模型，通过在推理步骤上构建依赖感知的记忆，主动剪除无效步骤、折叠已完成的子轨迹并动态管理工作上下文，从而在长时程推理中维持逻辑连贯性与任务对齐。 |
| [^47] | [Bi-Level Optimization for Generative Recommendation: Bridging Tokenization and Generation](https://arxiv.org/abs/2510.21242) | 提出了BLOGER框架，通过双层优化在统一过程中显式建模分词器与推荐器之间的相互依赖，解决了生成式推荐中因分词器缺乏推荐目标直接指导而导致的标识符次优问题。 |
| [^48] | [Brownian Bridge Diffusion for Sequential Recommendation](https://arxiv.org/abs/2507.06121) | 提出一种用于序列推荐的布朗桥扩散模型，通过以偏好为中心的桥接设计实现“物品↔历史”的直接转换，避免了传统扩散方法中“物品↔噪声”范式带来的额外噪声重建负担，从而更好地捕捉用户偏好结构。 |
| [^49] | [Unconstrained Monotonic Calibration of Predictions in Deep Ranking Systems](https://arxiv.org/abs/2504.14243) | 该论文提出使用无约束单调神经网络（UMNN）作为校准器来校准深度排序系统的预测值，相比传统的固定形式变换函数（如分段线性函数），具有更强的表达能力和灵活性。 |
| [^50] | [GradCraft: Elevating Multi-task Recommendations through Holistic Gradient Crafting](https://arxiv.org/abs/2407.19682) | 提出GradCraft方法，通过动态调整梯度幅度实现幅度平衡，并利用投影技术同时兼顾所有冲突任务以全局解决梯度方向冲突，从而提升多任务推荐系统的性能。 |
| [^51] | [LabelCraft: Empowering Short Video Recommendations with Automated Label Crafting](https://arxiv.org/abs/2312.10947) | LabelCraft是一种自动化标签生成方法，它将标签构建视为推荐模型优化之上的更高层次优化问题，并利用可训练的标签模型与元学习技术解决双层优化难题，从而为短视频推荐自动生成更可靠的用户反馈标签，显式优化平台关键运营指标。 |
| [^52] | [Recommendation Unlearning via Influence Function](https://arxiv.org/abs/2307.02147) | 本文提出基于影响函数的推荐遗忘框架IFRU，通过估计待删除数据对模型的影响，无需重训练即可高效更新模型，实现完整、高效且无害的推荐遗忘。 |
| [^53] | [Leveraging Watch-time Feedback for Short-Video Recommendations: A Causal Labeling Framework.](http://arxiv.org/abs/2306.17426) | 该论文提出了一种因果标记框架，利用观看时间反馈进行短视频推荐。通过构建多个语义的标签，并使用分位数来提取观看时间的信息，使模型学习更加容易，同时减少偏见对推荐结果的影响。 |

# 详细

[^1]: 面向序列推荐的基于双偏好动力学的个性化流匹配

    Personalized Flow Matching with Dual Preference Dynamics for Sequential Recommendation

    [https://arxiv.org/abs/2612.37739](https://arxiv.org/abs/2612.37739)

    提出PMFlow框架，从用户历史导出的个性化先验出发缩短生成轨迹，并通过多流架构分别建模稳定的长期偏好与易变的短期兴趣，从而提升序列推荐效果。

    

    生成式模型在序列推荐领域展现出巨大潜力，其将下一物品预测转化为把概率分布向目标物品传输的过程，相比判别式推荐器具有更丰富的表达能力。然而，现有的大多数生成式推荐器存在两个局限：第一，它们从随机噪声开始生成，丢弃了用户历史中丰富的上下文信息；第二，它们用单一的生成流来建模多样化的用户行为，将两种相互冲突的偏好动态纠缠在一起，即稳定的长期偏好和易变的短期兴趣。我们提出了PMFlow，一个面向序列推荐的个性化多流匹配框架，以解决上述两个问题。PMFlow从由用户历史导出的个性化先验开始生成，从而缩短了流轨迹，并通过多流架构对双偏好动态进行建模：其中全局偏好流用于长期……

    arXiv:2612.37739v1 Announce Type: new  Abstract: Generative models have shown strong promise in sequential recommendation by casting next-item prediction as transporting a probability distribution toward the target item, offering richer expressiveness than discriminative recommenders. However, most existing generative recommenders share two limitations. First, they start generation from random noise, discarding the rich context in the user's history. Second, they model diverse user behaviors with a single generative flow, entangling two conflicting preference dynamics: stable long-term preferences and volatile short-term interests. We propose PMFlow, a Personalized Multi-Flow matching framework for sequential recommendation that addresses both issues. PMFlow initializes generation from a Personalized Prior derived from the user's history, which shortens the flow trajectory, and models these dual preference dynamics with a Multi-Flow Architecture: a Global Preference Flow for long-term 
    
[^2]: Supernova：将向量搜索评估扩展至100亿向量规模

    Supernova: Scaling Vector Search Evaluation to 10 Billion Vectors

    [https://arxiv.org/abs/2612.37646](https://arxiv.org/abs/2612.37646)

    提出了开源工具包 Supernova，实现分布式嵌入生成与可扩展的最近邻搜索，并发布了包含100亿稠密向量和100亿稀疏向量的Q-FineWeb-10B等基准测试，将向量搜索评估扩展至100亿向量规模。

    

    向量数据库（VDB）基准测试尚未跟上现代检索工作负载的规模和复杂性。许多基准测试缺乏过滤检索、稀疏检索或多向量检索功能；缺乏负载和元数据；也缺乏用于召回率评估的真实结果。然而，构建更具代表性的基准测试颇具挑战性：嵌入生成必须能够在多种模型和框架之间扩展，而最近邻搜索（NN-search）则必须处理超出单节点存储容量的数十亿级向量。为满足这些需求，我们提出了 Supernova——一个用于分布式嵌入生成和可扩展最近邻搜索的开源工具包。利用 Supernova，我们发布了三个基准测试，其中包括 Qdrant-FineWeb-10B（Q-FineWeb-10B），这是一个超过 50 TiB 的基准测试，包含 100 亿稠密向量和 100 亿稀疏向量，以及相应的 FineWeb 文本和元数据。在稠密、稀疏、多向量和过滤搜索等各类任务上，Supernova 达到或超越了现有基线，表现更为出色。

    arXiv:2612.37646v1 Announce Type: new  Abstract: Vector database (VDB) benchmarks have not kept pace with the scale and complexity of modern retrieval workloads. Many lack filtered, sparse, or multi-vector retrieval; payloads and metadata; and ground-truth results for recall evaluation. Constructing more representative benchmarks, however, is challenging. Embedding generation must scale across diverse models and frameworks, while nearest-neighbor search (NN-search) must process billions of vectors that exceed the storage capacity of a single node. To address these needs, we present Supernova, an open-source toolkit for distributed embedding generation and scalable NN-search. Using Supernova, we release three benchmarks, including Qdrant-FineWeb-10B (Q-FineWeb-10B), a 50+ TiB benchmark with 10 billion dense and 10 billion sparse vectors alongside FineWeb text and metadata. Across dense, sparse, multi-vector, and filtered search, Supernova matches or exceeds existing baselines, outperfor
    
[^3]: BR-Tax-Law：面向巴西葡萄牙语法定条款检索的测试集合

    BR-Tax-Law: A Test Collection for Statutory Article Retrieval in Brazilian Portuguese

    [https://arxiv.org/abs/2612.37623](https://arxiv.org/abs/2612.37623)

    本文提出了首个面向巴西葡萄牙语税务领域法定条款检索的测试集合BR-Tax-Law，提供了多种相关性判断配置，并通过实验验证了检索系统排序在不同判断配置下的稳定性。

    

    我们介绍了BR-Tax-Law，这是一个用于根据巴西葡萄牙语税务问题检索法定条款的测试集合。它将巴西联邦税务局官方指南中的问题与完整的法律条文语料库相连接，使用基于引用来源的问题-条文配对进行相关性评估。该集合提供了三种主要的qrels（相关性判断）配置：二元来源引用、分级自动判断，以及基于分层人工审核进行校准的自动判断。补充的人工标注支持对上下文有用性和直接答案支持能力的分析。我们通过标注者一致性、概率校准、判断稳定性以及使用BM25和九个嵌入模型的检索实验对该集合进行了系统刻画。排名最高的七个系统在三种qrels配置中保持了相同的nDCG@10排序，表明领先系统的相对排序在这些判断配置下是稳定的。

    arXiv:2612.37623v1 Announce Type: new  Abstract: We introduce BR-Tax-Law, a test collection for retrieving statutory articles in response to Brazilian Portuguese tax questions. It connects questions from the Federal Revenue Service's official guidance to a corpus of complete legal articles, using citation-derived question-article pairs for relevance assessment. The collection provides three primary qrels configurations: binary source citations, graded automatic judgments, and automatic judgments calibrated against a stratified human review. Supplementary human annotations support analysis of contextual usefulness and direct answer support. We characterize the collection through annotator agreement, probability calibration, judgment stability, and retrieval experiments with BM25 and nine embedding models. The seven highest-ranked systems retain their nDCG@10 order across the three qrels configurations, indicating that the relative ordering of the leading systems is stable across these j
    
[^4]: HAT-RAG：一种用于可靠工业知识问答的分层智能体检索增强生成框架

    HAT-RAG: A Hierarchical Agentic Retrieval-Augmented Generation Framework for Reliable Industrial Knowledge Question Answering

    [https://arxiv.org/abs/2612.37492](https://arxiv.org/abs/2612.37492)

    提出HAT-RAG分层智能体检索增强生成框架，将非结构化工业技术文档转化为可查询的知识库，从而为工业知识问答提供可靠且有据可依的答案。

    

    在现代制造业和工业环境中，工程师经常需要查阅大量技术文档来解决特定领域的问题。这一过程需要耗费大量时间和专业知识，成为运营效率和员工培训的主要瓶颈。虽然大语言模型（LLM）为知识获取提供了有前景的交互界面，但它们在专业工业查询方面往往表现不佳，无法访问外部和专有的领域特定知识，并且容易产生幻觉。这些局限性凸显了对个性化工业知识系统的需求，这类系统能够有效组织异构技术文档并提供可靠、有据可依的答案。为此，我们提出了HAT-RAG，这是一种分层智能体检索增强生成（RAG）框架，可将非结构化文档集合转换为可查询的知识库，用于工业问题问答。

    arXiv:2612.37492v1 Announce Type: cross  Abstract: In modern manufacturing and industrial environments, engineers frequently need to consult large collections of technical documents to resolve domain-specific problems. This process demands significant time and expertise, becoming a major bottleneck for operational efficiency and workforce training. While large language models (LLMs) offer a promising interface for knowledge access, they often underperform on specialized industrial queries, cannot access external and proprietary domain-specific knowledge, and are prone to hallucination. These limitations highlight the need for personalized industrial knowledge systems that can effectively organize heterogeneous technical documents and deliver reliable, evidence-grounded answers. To this end, we propose HAT-RAG, a hierarchical agentic retrieval-augmented generation (RAG) framework that transforms unstructured document collections into a queryable knowledge base for industrial question an
    
[^5]: 用于评估RAG流水线可靠性的变异测试：系统提示词作为主要的接地机制

    Mutation Testing for Assessing RAG Pipeline Reliability: The System Prompt as the Primary Grounding Mechanism

    [https://arxiv.org/abs/2612.37218](https://arxiv.org/abs/2612.37218)

    该论文创新性地将变异测试引入RAG流水线的可靠性评估，通过定义检索、上下文组装、生成配置和查询构造四个阶段的变异算子，发现系统提示词中的接地指令是防止幻觉的首要机制，而检索与上下文变异主要影响相关性而非忠实度。

    

    检索增强生成（RAG）系统越来越多地被部署到生产环境中；然而，用于测试其可靠性的系统化方法仍不完善。本工作将变异测试适配到RAG流水线中，通过定义一组覆盖四个阶段的变异算子：检索、上下文组装、生成配置和查询构造。该方法在一个已部署的古籍RAG系统上进行评估，该系统包含15世纪摇篮本（incunabula）的多语种收藏，采用多个独立的大语言模型（LLM）评判者，并在两个生成器模型上进行了验证。结果表明，检索和上下文变异主要降低相关性同时保持忠实度，而移除接地指令则会导致大量幻觉，且更强的生成器表现出更多的幻觉。引入一种新型对抗性上下文算子的实验表明，该大语言模型依赖于检索到的上下文。

    arXiv:2612.37218v1 Announce Type: new  Abstract: Retrieval-Augmented Generation (RAG) systems are increasingly deployed in production environments; however, systematic methods for testing their reliability remain underdeveloped. This work adapts mutation testing to RAG pipelines by defining a set of operators across four stages: retrieval, context assembly, generation configuration, and query formulation. The approach is evaluated on a deployed heritage RAG system encompassing a multilingual collection of 15th-century incunabula, utilizing multiple independent large language model (LLM) judges and validation across two generator models. The results indicate that retrieval and context mutations primarily degrade relevance while preserving faithfulness, whereas removal of the grounding instruction leads to substantial hallucination, with the stronger generator exhibiting increased hallucination. Introduction of a novel adversarial context operator demonstrates that the LLM relies on retr
    
[^6]: MAG：通过共享参数统一检索、重排序与搜索规划

    MAG: Unifying Retrieval, Reranking, and Search Planning through Shared Parameters

    [https://arxiv.org/abs/2612.37124](https://arxiv.org/abs/2612.37124)

    提出MAG框架，通过共享一个4B模型的全套参数来统一智能体RAG中的检索、重排序与搜索规划三个阶段（前四层用于检索、十二层用于过滤、全部32层用于重打分与规划），并发现查询中包含连接段落与问题的实体信息时，浅层重排序器可超越更深层的模型，同时借助浅层过滤机制将重排序时间缩短26%。

    

    智能体检索增强生成（Agentic RAG）通常将检索、重排序和搜索规划分配给不同的模型。我们探究了这些阶段在共享同一组权重的前提下，能通过各自的输入和计算深度实现多大程度的专门化。在多跳搜索中，智能体当前查询往往会指名连接段落与原始问题的实体。在MuSiQue数据集后续跳次的相同候选集上，一个同时接收问题和查询的12层重排序器，优于仅接收问题的32层重排序器（在先前未被引用的证据上recall@10分别为54.0%与50.0%）。将该实体掩蔽后，12层重排序器的得分降至43.5%。借助一个浅层过滤器，我们只需对100个段落中的20个进行全深度重打分，在最终召回率相近的情况下将重排序时间缩短了26%。我们在MAG中测试了参数共享，该模型使用一个4B模型的前四层进行检索，十二层用于过滤，全部32层用于重打分和规划。MAG实现了9（摘要在此处截断）

    arXiv:2612.37124v1 Announce Type: cross  Abstract: Agentic retrieval-augmented generation (RAG) often assigns retrieval, reranking, and search planning to separate models. We ask how far these stages can specialize through their inputs and computational depth while sharing one set of weights. In multi-hop search, the agent's current query often names the entity that connects a passage to the original question. On identical candidate sets from later hops in MuSiQue, a 12-layer reranker given both the question and the query outperforms a 32-layer reranker given the question alone (54.0% vs. 50.0% recall@10 on previously uncited evidence). Masking that entity drops the 12-layer score to 43.5%. A shallow filter lets us rescore just 20 of 100 passages at full depth, cutting reranking time by 26% at similar final recall. We test parameter sharing in MAG, which uses the first four layers of one 4B model for retrieval, twelve for filtering, and all 32 for rescoring and planning. MAG achieves 9
    
[^7]: Scandalous：刻画足球判罚决策中的“明知故犯”错误

    Scandalous: Characterizing Knowing Error in Football Decisions

    [https://arxiv.org/abs/2612.37045](https://arxiv.org/abs/2612.37045)

    该论文提出"Scandalous"框架，通过精确下界 $\max\{0,1-(1-\kappa)/e\}$ 和无需独立性假设的认证定理来量化足球判罚中“明知故犯”错误的概率，并以涵盖三个赛季全部英超比赛的基准数据集进行验证。

    

    Scandalous 刻画了错误的裁判判罚行为是在“明知所需正确行动”的情况下发生的概率。在错误概率 $e>0$ 与同范围实际知情下限 $\kappa$ 给定的条件下，错误发生时知情概率的精确下界为 $\max\{0,1-(1-\kappa)/e\}$。我们的 Scandalous 认证定理在有效裁决、参照可靠性与知情保证之间进行组合，且无需假设其有效性事件相互独立。以阿森纳—曼城案例为例，在声明的审阅者、阶段与知情假设下，得到了精确的条件事件得分区间 $[82.70,92.70]$，并单独报告了公共证据指数。三个赛季的基准研究将全部 1,140 场英超比赛与 159 个公开判罚问题、290 项观众投票以及 18 个包含 42 条归因人物—对象记录的详细案例关联起来。焦点事件与七个其他案例共享最高的严格评论指数……

    arXiv:2612.37045v1 Announce Type: cross  Abstract: Scandalous characterizes the probability that an incorrect officiating action was taken with knowledge of the required correct action. With mistake probability $e>0$ and a same-scope actual-knowledge floor $\kappa$, the sharp lower bound on knowledge conditional on mistake is $\max\{0,1-(1-\kappa)/e\}$. Our Scandalous Certification Theorem composes valid verdict, reference-reliability and knowledge guarantees without assuming independence between their validity events. A worked Arsenal--Manchester City case gives an exact conditional incident-score interval of $[82.70,92.70]$ under declared reviewer, phase and knowledge assumptions, and a separately reported public-evidence index. A three-season benchmark links all 1,140 Premier League fixtures to 159 public decision questions, 290 audience polls and 18 detailed cases with 42 attributed person--target records. The focal incident shares the highest strict commentary index with seven his
    
[^8]: 可靠性地平线：面向预测再校准的时间压力测试

    The Reliability Horizon: A Temporal Stress Test for Forecast Recalibration

    [https://arxiv.org/abs/2612.37000](https://arxiv.org/abs/2612.37000)

    该论文提出“可靠性地平线”部署协议，要求校准增益通过跨提前期平衡审计、效用护栏和独立时间验证三项检验，从而识别出真正可在部署后长期有效的预测再校准（如Polymarket与Metaculus的稳定校准、Kalshi需重新校准），并阻止语言模型预测器中回顾性有效但前瞻性不可靠的微小增益上线。

    

    回顾性有效的再校准一旦部署就可能失效。我们提出“可靠性地平线”（reliability horizon），这是一种部署协议，要求校准增益通过三项检验才能上线：跨提前期的平衡审计、效用护栏以及独立的时间验证。在1,481个已结算的Polymarket市场（其中633个在所有时间跨度上均被观测）上，从一天到六个月均未检测到校准退化；Metaculus呈现相同模式；Kalshi则随时间跨度急剧退化，协议返回“重新校准”结论，且该增益在后续事件上得以保持。对于九个语言模型预测器，微小的回顾性集成增益未通过多重性校正，也未在111个后续事件或312个冻结的前瞻性结果中得到证实，协议因此阻止了其部署。更平滑的Platt映射和beta映射虽降低了日志评分惩罚，但不改变这一决定。合成对照实验在前瞻性检验阶段以91.7%的运行检测出了注入的缺陷。

    arXiv:2612.37000v1 Announce Type: cross  Abstract: Recalibration that helps retrospectively can fail once deployed. We introduce the reliability horizon, a deployment protocol that requires a calibration gain to survive three checks: a balanced audit across lead times, utility guardrails, and independent temporal validation. On 1,481 resolved Polymarket markets, including 633 observed at every horizon, calibration shows no detected degradation from one day to six months. Metaculus shows the same pattern. Kalshi degrades sharply with horizon, and the protocol returns recalibrate, with the gain persisting on later events. For nine language-model forecasters, small retrospective ensemble gains fail multiplicity correction and are not confirmed on 111 later events or 312 frozen prospective outcomes. The protocol blocks deployment. Smoother Platt and beta maps reduce log-score penalties but do not change this decision. Synthetic controls detect injected defects in 91.7% of runs at the prosp
    
[^9]: 读取分组与DNA存储信道的容量

    Read Grouping and the Capacity of DNA Storage Channels

    [https://arxiv.org/abs/2612.36958](https://arxiv.org/abs/2612.36958)

    该论文确定了DNA存储信道中聚合译码与分组译码两种情形下的容量，并证明即使两种容量均为正，利用读取分组信息也能严格提升信道容量。

    

    我们研究读取分组如何影响DNA存储信道的容量。聚合译码器（pooled decoder）观测到的是无序的读取多重集，而分组译码器（grouped decoder）还额外知道哪些读取来自同一条DNA链，但两种译码器都不知道链的索引。我们首先考虑一个离散无记忆读取信道，其读取次数独立同分布且均值有限。在链数 $M$ 与链长 $L$ 趋于无穷且 $(\log_2 M)/L \to r < \infty$ 的条件下，我们确定了分组容量与聚合容量。对于固定的输入分布，我们以两种方式界定每个读取次数对聚合速率的贡献。随机编码论证表明，无需预先聚类的联合译码即可达到这两个界的期望最小值，在输入分布上最大化该期望便得到聚合容量。研究表明，即使两种容量均为正，分组仍能严格增加容量。设 $c_j$ 表示容量……（摘要在此处截断）

    arXiv:2612.36958v1 Announce Type: cross  Abstract: We study how read grouping affects the capacity of DNA storage channels. The pooled decoder observes an unordered multiset of reads. The grouped decoder also knows which reads come from the same strand. Neither decoder knows the strand indices. We first consider a discrete memoryless read channel with independent and identically distributed read counts of finite mean. We determine the grouped and pooled capacities as the number of strands $M$ and the strand length $L$ tend to infinity with $(\log_2 M)/L\to r<\infty$. For a fixed input distribution, we bound the contribution of each read count to the pooled rate in two ways. A random coding argument shows that joint decoding without prior clustering achieves the expected minimum of the two bounds. Maximizing this expectation over the input distribution gives the pooled capacity. Grouping can strictly increase capacity even when both capacities are positive. Let $c_j$ denote the capacity
    
[^10]: HighwayRAG：将实体介导的游走编译为段落图以实现毫秒级多跳检索

    HighwayRAG: Compiling Entity-Mediated Walks into a Passage Graph for Millisecond Multi-Hop Retrieval

    [https://arxiv.org/abs/2612.36907](https://arxiv.org/abs/2612.36907)

    HighwayRAG通过离线将实体介导的PPR游走预编译为加权段落图，避免了在线迭代计算，实现了毫秒级的高效多跳检索。

    

    多跳问答（QA）要求大型语言模型整合来自多个段落的证据。基于图的检索增强生成（GraphRAG）通过实体将段落链接起来，并使用个性化PageRank（PPR）等图算法来检索证据。然而，迭代式PPR需要反复更新段落和实体的分数，增加了在线检索的成本。为了确定哪些证据最能从图传播中获益，我们比较了不同检索方法的证据覆盖率：图传播对那些检索依赖于中间答案的证据带来更大的增益，而稠密检索已经能以较低成本覆盖初始推理步骤所需的大部分证据。这些互补的优势启发我们先进行稠密段落播种，随后进行高效的段落间传播。因此，我们提出了HighwayRAG，它将实体介导的PPR游走离线编译为加权的段落“高速公路”。每条高速公路聚合多步骤……（原文摘要至此截断）

    arXiv:2612.36907v1 Announce Type: new  Abstract: Multi-hop question answering (QA) requires large language models to combine evidence from multiple passages. Graph-based retrieval-augmented generation (GraphRAG) links passages through entities and retrieves evidence using graph algorithms such as Personalized PageRank (PPR). However, iterative PPR repeatedly updates passage and entity scores, increasing online retrieval cost. To identify which evidence benefits most from graph propagation, we compare coverage across retrieval methods: graph propagation provides greater gains for evidence whose retrieval depends on intermediate answers, while dense retrieval already covers most evidence for initial reasoning steps at low cost. These complementary strengths motivate dense passage seeding followed by efficient passage-to-passage propagation. We therefore propose HighwayRAG, which compiles entity-mediated PPR walks offline into weighted passage highways. Each highway aggregates multi-step 
    
[^11]: B2B-Parts-Rec：一个用于研究企业对企业（B2B）推荐问题的新型数据集

    B2B-Parts-Rec: A Novel Dataset to Study Business-to-Business Recommendation Problems

    [https://arxiv.org/abs/2612.36801](https://arxiv.org/abs/2612.36801)

    该论文发布了首个公开可用的大规模真实B2B工业采购交易数据集B2B-Parts-Rec（涵盖六年内24,512笔订单与285,919条订单明细），并配套分析流水线以揭示B2B推荐场景的独特统计特性，填补了B2B推荐研究的公共数据空白。

    

    推荐系统（RS）研究几乎完全被面向消费者（B2C）的基准所主导，例如电子商务和媒体流媒体，部分原因是这些领域中公开数据集的广泛可得性。相比之下，企业对企业（B2B）领域仍相对未被充分探索，主要原因在于公司间和公司内部的交易数据具有高度专有性，且不存在可与之比拟的公开数据集。为了支持针对B2B场景定制的推荐系统的开发，我们提出了B2B-Parts-Rec，这是首个公开可用的大规模真实世界B2B工业采购交易数据集，包含六年时间里从食品和饮料制造领域的全球工业企业网络中收集的24,512笔订单和285,919条订单明细。经过严格的匿名化处理后，我们发布了一个分析流水线，用以刻画该领域独特的统计特性，包括强烈的流行度偏差。

    arXiv:2612.36801v1 Announce Type: new  Abstract: Recommender systems (RS) research is dominated almost entirely by Business-to-Consumer (B2C) benchmarks, such as e-commerce and media streaming, partly because of the wide availability of public datasets in these domains. The Business-to-Business (B2B) domain remains comparatively unexplored, largely because inter-and intra-company transactional data are highly proprietary and no comparable public datasets exist. To support the development of RS tailored to the B2B setting, we introduce B2B-Parts-Rec, the first publicly available large-scale dataset of real-world B2B industrial procurement transactions, comprising 24,512 orders with 285,919 order lines collected over six years from a global network of industrial companies operating in the food and beverage manufacturing sector. After a rigorous anonymization process, we release an analysis pipeline that characterizes the domain's distinctive statistical properties, including a strong pop
    
[^12]: 打破链条，获取裕度：大语言模型多步推理的理论

    Break the Chain, Gain a Margin: A Theory of Multi-Step Reasoning in LLMs

    [https://arxiv.org/abs/2612.36729](https://arxiv.org/abs/2612.36729)

    该论文提出了一个基于图论的大语言模型多步推理理论，证明模型虽然能内部识别长推理链，但链条越长区分真假推理连接的置信度越低，据此提出将长链分解为短段以增大训练间隔的多步推理原则，并在PHyRR强化学习框架中加以实现。

    

    尽管通过强化学习（RL）在检索增强推理方面取得了进展，但语言模型在何时以及为何在多步推理中遇到困难仍不清楚。我们使用基于图的数学框架来研究这一问题，其中语言模型（LM）通过将语句作为节点、正确的连接作为边来识别有效的推理步骤。我们提出了一个关键的理论结果，表明此类语言模型能够在内部识别长推理链。然而，在没有多步推理的情况下，它们在区分真假连接时的置信度（间隔/margin）会随着链条变长而下降，使得长距离依赖越来越容易出错。受此分析的启发，我们为多步推理建立了理论原则，即将长链条分解为具有更大训练间隔的较短片段。我们在PHyRR（计划条件化超图检索推理，Plan-Conditioned Hypergraph Retrieval-Reasoning）中实例化了这些原则，这是一个面向问答任务的强化学习框架。

    arXiv:2612.36729v1 Announce Type: cross  Abstract: Despite advances in retrieval-augmented reasoning through reinforcement learning (RL), it remains unclear when and why language models struggle with multi-step reasoning. We study this issue using a graph-based mathematical framework, in which a language model (LM) identifies valid reasoning steps by using statements as nodes and correct links as edges. We present a key theoretical result suggesting that such LMs are capable of internally identifying long reasoning chains. However, without multi-step reasoning, their confidence (margin) in distinguishing true from false links decreases as chains grow longer, making long-range dependencies increasingly error-prone. Motivated by this analysis, we develop theoretical principles for multi-step reasoning that break long chains into shorter segments with larger training margins. We instantiate these principles in PHyRR (Plan-Conditioned Hypergraph Retrieval-Reasoning), a RL framework for que
    
[^13]: 标题锚点有效，经检验的共现边无效：基于Wikipedia多跳基准的无LLM实体图谱组件分析

    Title Anchors Help, Tested Co-occurrence Edges Do Not: A Component Analysis of LLM-Free Entity Graphs on Wikipedia Multi-Hop Benchmarks

    [https://arxiv.org/abs/2612.36692](https://arxiv.org/abs/2612.36692)

    该研究通过严格的组件消融分析发现，无LLM实体图谱中的标题锚点结合个性化PageRank游走能显著提升多跳问答检索效果（宏平均Recall@5从70.3提升至80），而基于统计检验的共现边选择方法在多种条件下均无法有效控制错误发现率，对检索无帮助。

    

    基于图谱的多跳问答检索通常使用大语言模型（LLM）来构建实体图谱。我们探究了从命名实体提及构建的无LLM段落-实体图谱（从稠密种子出发通过个性化PageRank进行图游走）中的哪些组件能够改进检索效果。我们在名义错误发现率（FDR）为0.10的简化全零假设合成语料库中，测试了用于边选择的话题条件共现零假设方法。在3000个先前评估过的问题上进行调优后，我们固定配置、记录其加密哈希值，并在来自2WikiMultiHopQA、HotpotQA和MuSiQue开发集的3000个新问题上仅运行一次。迁移测试使用了MultiHop-RAG新闻数据集，其段落并非以实体命名标题。零假设方法在直接插入时（FDR为0.33）、话题数量设定错误时（0.18-0.22）以及文档重复时（0.95）均未能有效控制错误发现率。而图游走使宏平均Recall@5从70.3提升至80。

    arXiv:2612.36692v1 Announce Type: new  Abstract: Graph-based retrieval for multi-hop question answering often builds entity graphs with large language models (LLMs). We ask which components of an LLM-free passage-entity graph, built from named-entity mentions and walked with personalized PageRank from dense seeds, improve retrieval. We tested topic-conditioned co-occurrence nulls for edge selection in simplified all-null synthetic corpora at a nominal false-discovery rate (FDR) of 0.10. After tuning on 3,000 previously evaluated questions, we fixed the configuration, recorded its cryptographic hash and ran it once on 3,000 new questions from the 2WikiMultiHopQA, HotpotQA and MuSiQue development splits. A transfer test used MultiHop-RAG news, whose passages are not titled by entities. The nulls failed to control the FDR when plugged in (0.33), when the number of topics was misspecified (0.18-0.22) and when documents were duplicated (0.95). The walk raised macro Recall@5 from 70.3 to 80.
    
[^14]: BandRank：面向阈值可迁移逐点重排的区间锚定ListMLE方法

    BandRank: Interval-Anchored ListMLE for Threshold-Transferable Pointwise Reranking

    [https://arxiv.org/abs/2612.36574](https://arxiv.org/abs/2612.36574)

    BandRank提出了一种区间锚定的ListMLE训练框架，通过在查询共享分数带上施加双侧softplus惩罚，使逐点重排器兼具查询内排序能力与跨查询一致的分数尺度，从而实现可靠的全局阈值迁移。

    

    逐点神经重排器因其O(N)的推理效率而被广泛部署，然而要有效训练它们，需要在查询内判别能力与跨查询分数一致性之间取得平衡。硬性逐点目标会丢弃不同相关性等级之间的差异，而列表式排序目标具有平移不变性且缺乏绝对锚点，导致跨查询的分数尺度漂移，进而损害全局阈值化的效果。我们提出BandRank，一个区间锚定的ListMLE训练框架。BandRank将ListMLE与定义在查询共享分数带上的平滑双侧softplus惩罚相结合，在由ListMLE掌控相对排序的同时，鼓励预测值保持在各等级特定的区间内。为评估跨查询分数的可靠性，我们在冻结的验证集切分点下，使用迁移平衡准确率（tr.BA）来检验阈值迁移能力。在MultiVENT 2.0视频基准上，BandRank相较此前最先进方法提升了7（原文在此处截断）。

    arXiv:2612.36574v1 Announce Type: new  Abstract: Pointwise neural rerankers are widely deployed for their O(N) inference efficiency, yet learning them effectively involves balancing within-query discrimination against cross-query score consistency. Hard pointwise targets discard distinctions between relevance grades, whereas listwise ranking objectives are shift-invariant and lack an absolute anchor, leading to cross-query scale drift that degrades global thresholding. We propose BandRank, an interval-anchored ListMLE training framework. BandRank couples ListMLE with a smooth two-sided softplus penalty defined over query-shared score bands, encouraging predictions to remain within grade-specific intervals while ListMLE governs the relative ordering. To evaluate cross-query score reliability, we examine threshold transfer using transferred balanced accuracy (tr.BA) under frozen validation cuts. On the MultiVENT 2.0 video benchmark, BandRank improves on the previous state of the art by 7
    
[^15]: 截止期限约束下多证据检索中的保序剪枝与聚合SLO的局限性

    Rank-Preserving Pruning and the Limits of Aggregate SLOs in Deadline-Constrained Multi-Evidence Retrieval

    [https://arxiv.org/abs/2612.36494](https://arxiv.org/abs/2612.36494)

    论文提出保序剪枝与截止期限感知控制器，证明了冗余移除与证据支持限制可保持排序输出，并揭示了聚合SLO在截止期限约束的多证据检索中无法保证及时交付的局限性，显著提升了及时完整证据的交付率。

    

    检索服务可能在满足延迟与拒绝率目标的同时，对剩余时间所剩无几的请求却不交付任何完整证据。我们在500毫秒的客户端截止期限下研究这种失效现象。我们的服务移除冗余的候选传输，并限制跨模型证据对两阶段排序所能贡献的支持。我们证明了这两种操作在何种条件下能保持输出的排序不变。随后，我们推导出聚合服务目标对一组请求所隐含的及时交付的紧致界限，并利用客户端回执来审计已完成的窗口。截止期限感知的控制器会依据本地服务预测，测试被置换的请求是否仍能按时完成。在1,200个历史汽车问题的成对HTTP重放实验中，剪枝在两个受控实验中分别将每秒及时完整交付数提高了8.25和8.53。在影响百分之四报价的受控延迟条件下，控制器提升了及时证据交付……（摘要原文在此处截断）

    arXiv:2612.36494v1 Announce Type: new  Abstract: A retrieval service can meet its latency and rejection targets while delivering no complete evidence to requests that arrive with little time left. We study this failure under a 500-millisecond client deadline. Our service removes redundant candidate transfers and bounds the support that cross-model evidence can contribute to a two-stage ranking. We prove when both operations preserve the ordered output. We then derive sharp bounds on the timely delivery that aggregate service objectives imply for a cohort and use client receipts to audit completed windows. A deadline-aware controller tests whether the displaced requests can still finish under a local service forecast. In paired HTTP replays of 1,200 historical automotive questions, pruning increases timely complete deliveries by 8.25 and 8.53 per second in two controlled experiments. Under a controlled delay affecting four percent of offers, the controller raises timely evidence deliver
    
[^16]: 面向相机网络中偏移鲁棒检索的反事实稀疏匹配

    Counterfactual Sparse Matching for Shift-Robust Retrieval in Camera Networks

    [https://arxiv.org/abs/2612.36485](https://arxiv.org/abs/2612.36485)

    提出CoMPASS重排序器，通过“环境孪生/事件孪生”成对干预训练、原型路由的稀疏支持以及带延迟机制的干预边际，使相机网络检索能够区分事件变化与环境变化，实现对光照、相机、传感器等偏移的鲁棒检索与警报决策。

    

    物联网中的视觉感知贯穿于检索过程：一个冻结的视觉-语言嵌入模型为文本查询或自动警报召回候选相机帧，再由重排序器对其进行排序。重排序器会混淆共享同一场景但仅在某一关系上不同的图像，并把光照、相机或传感器的变化误判为事件的变化，因为密集相似度会对每个嵌入坐标上的证据求和，而环境所占据的坐标比事件更多。我们提出CoMPASS，一个通过成对干预训练的重排序器：来自同步相机和经验证的图像编辑的“环境孪生”在保持事件固定的情况下改变环境；“事件孪生”则相反。两个孪生目标提供了对环境偏移的鲁棒性；原型路由的稀疏支持使评分器可缓存并放大了这种鲁棒性；而带有延迟机制的干预边际将评分转化为警报决策，可求解为一个成本的……（原文摘要在此处截断）

    arXiv:2612.36485v1 Announce Type: cross  Abstract: Visual sensing in the Internet of Things runs through retrieval: a frozen vision-language embedding recalls candidate camera frames for a text query or an automatic alert, and a reranker orders them. The reranker confuses images that share a scene and differ in one relation, and mistakes a change of illumination, camera, or sensor for a change of event, because a dense similarity sums evidence over every embedding coordinate and the environment occupies more of them than the event. We propose CoMPASS, a reranker trained with paired interventions: environment twins, from synchronized cameras and validated image edits, hold the event fixed and change the environment; event twins do the reverse. Two twin objectives supply the robustness to environment shift, prototype-routed sparse supports make the scorer cacheable and enlarge that robustness, and an interventional margin with deferral turns the score into an alert decision solved as a c
    
[^17]: lit-acquisition：一个开放的多源多语言生物医学文献获取系统与多真值覆盖研究

    lit-acquisition: An Open Multi-source Multilingual Biomedical Literature Acquisition System and Multi-Truth Coverage Study

    [https://arxiv.org/abs/2612.36477](https://arxiv.org/abs/2612.36477)

    该论文提出开源系统lit-acquisition，通过统一接口整合18个以上文献数据源并利用大语言模型进行跨语言查询翻译，在临床遗传变异文献检索中将召回率从约0.27显著提升至约0.45。

    

    临床遗传学中的变异分类（如ACMG/AMP指南）需要汇集散布在出版商数据库、预印本服务器、区域性档案库和非英语期刊中的证据。我们提出了lit-acquisition，这是一个开源流水线，通过统一的获取接口整合了18个以上的数据源，具备基于大语言模型的跨语言查询翻译、语言感知路由、引文图谱遍历以及开放获取感知的全文检索功能。我们在43个临床变异上评估了三种互补的真值基准：一个启发式参考集（822篇论文）、一个由10个系统合并而成的扩展集（1,135篇论文），以及涵盖36个变异的3,275条ClinVar提交者引文。在100个候选文献预算、嵌套消融实验和Holm校正显著性检验条件下，该流水线在冻结集上将仅使用PubMed的集合召回率从0.269提升至0.467（+0.198，95% CI [+0.123, +0.269]，p_Holm=0.0002），在合并扩展集上从0.262提升至0.447（+0.184，p_Holm=0.0003），这一提升主要由多源联合检索所驱动。

    arXiv:2612.36477v1 Announce Type: new  Abstract: Variant classification in clinical genetics (e.g., ACMG/AMP) requires assembling evidence scattered across publisher databases, preprint servers, regional archives, and non-English journals. We present lit-acquisition, an open-source pipeline unifying 18+ providers behind one acquisition interface with LLM-based cross-lingual query translation, language-aware routing, citation-graph traversal, and open-access-aware full-text retrieval. We evaluate three complementary truths on 43 clinical variants: a heuristic reference set (822 papers), a pooled 10-system expansion (1,135 papers), and 3,275 ClinVar submitter citations across 36 variants. Under a 100-candidate budget, nested ablation, and Holm-corrected tests, the pipeline raises PubMed-only set recall from 0.269 to 0.467 (+0.198, 95% CI [+0.123, +0.269], p_Holm=0.0002) on the frozen set and 0.262 to 0.447 (+0.184, p_Holm=0.0003) on the pooled expansion, driven by multi-source federation
    
[^18]: 平均而非累加：第二个相关段落可能降低大语言模型阅读器得出正确答案的几率

    Averaging, Not Adding: A Second Relevant Passage Can Lower an LLM Reader's Odds

    [https://arxiv.org/abs/2612.36181](https://arxiv.org/abs/2612.36181)

    论文发现大语言模型阅读器会以加权平均（倾向于更强的证据）而非累加的方式整合多个相关段落的证据，因此加入第二个较弱的相关段落反而可能降低正确答案的几率，说明段落的价值取决于整个检索列表的构成。

    

    检索增强生成（RAG）中的检索通常使用召回率和nDCG等指标进行调优，在这些指标下，添加相关段落永远不会降低列表的得分。我们测试了这一结论是否适用于阅读这些段落的大语言模型。在模型无法独立回答的NQ和TriviaQA问题上，我们给模型提供一个能导向正确答案的段落，并配有填充文本。然后我们用第二个相关段落替换填充文本，该段落长度相同，也能导向该答案，但支撑强度较弱。在全部十个开源权重模型（参数量从1.5B到72B）中，这都会降低正确答案出现的几率。在输出中，模型将两个段落的证据作为加权平均来组合，更倾向于较强的那个段落，而不是简单累加。然而，在包含十个不相关段落的列表中，同一段落反而会提高正确答案的几率。一个段落的贡献取决于列表中其余内容。

    arXiv:2612.36181v1 Announce Type: new  Abstract: Retrieval for retrieval-augmented generation is tuned with metrics like recall and nDCG, under which adding a relevant passage never lowers a list's score. We test whether this holds for the large language model that reads the passages. On questions from NQ and TriviaQA that a model cannot answer alone, we give it a passage that leads to the correct answer, with filler text. We then replace the filler with a second relevant passage of the same length, which also leads to that answer, but less strongly. In all ten open-weight models (1.5B to 72B parameters), this lowers the odds of that answer. In their outputs, the models combine the evidence of the two passages as a weighted average that leans on the stronger one, not as a sum. Yet in a list of ten with irrelevant passages, the same passage raises the odds. What a passage contributes depends on the rest of the list.
    
[^19]: 面向生成式推荐的尺度感知标识符

    Scale-aware Identifiers for Generative Recommendation

    [https://arxiv.org/abs/2612.36146](https://arxiv.org/abs/2612.36146)

    提出尺度感知残差量化（SRQ），通过在残差更新中引入投影幅度得到正交且最小范数的残差，并结合分位数幅度标记构建SIGER标识符，从而提升生成式推荐的性能。

    

    生成式推荐通过自回归地生成物品的语义标识符（SID）来预测下一个物品，因此SID的构建对推荐性能至关重要。现有的层次化SID方法通常采用残差量化（RQ），即每一层选择一个码字并直接将其从残差中减去。这种更新方式忽略了沿所选码字方向的投影幅度，可能产生非正交、非最小范数的残差，导致各层级之间的冗余分解。为此，我们提出了尺度感知残差量化（SRQ），它计算投影幅度，并按相应的尺度减去所选码字，从而得到正交且具有最小范数的残差。为了将连续的幅度值用于自回归生成，我们将其离散化为基于分位数的幅度标记。这些幅度标记与码字标记共同构成了面向生成式推荐的尺度感知标识符（SIGER）。

    arXiv:2612.36146v1 Announce Type: cross  Abstract: Generative recommendation predicts the next item by autoregressively generating its semantic identifier (SID), making SID construction critical to recommendation performance. Existing hierarchical SID methods commonly use residual quantization (RQ), where each level selects a codeword and directly subtracts it from the residual. This update ignores the projection magnitude along the selected codeword and can produce non-orthogonal, non-minimum-norm residuals, leading to redundant decomposition across levels. Therefore, we propose Scale-aware Residual Quantization (SRQ), which computes projection magnitudes and subtracts the selected codeword with its corresponding scale, yielding an orthogonal, minimum-norm residual. To use the continuous magnitudes for autoregressive generation, we discretize them into quantile-based magnitude tokens. Together with codeword tokens, they form Scale-aware Identifiers for Generative Recommendation (SIGER
    
[^20]: TAGGRAPH v2：用于可审计智能体记忆检索的分层5W过滤

    TAGGRAPH v2: Hierarchical 5W Filtering for Auditable Agent Memory Retrieval

    [https://arxiv.org/abs/2612.36145](https://arxiv.org/abs/2612.36145)

    TagGraph v2通过对智能体交互记忆建立基于事实的分层5W（谁、什么、何时、何地、为何）标签索引，并采用显式的候选准入、排序与整体打包机制，实现可审计的记忆检索，在LongMemEval-S基准上取得84.62%的问答准确率，显著超过BM25、MiniLM密集检索和混合检索等基线。

    

    arXiv:2612.36145v1 公告类型：新论文。摘要：LLM智能体必须在有限的读者上下文中，从不断增长的交互历史中提供相关证据。即使交互被保留下来，在检索和上下文选择过程中仍可能被排除。TagGraph保留源交互，并用基于事实的分层Who（谁）、What（什么）、When（何时）、Where（何地）、Why（为何）和Extra（额外）标签对其进行索引。显式的候选准入、排序和整体打包使证据选择过程可被检查。匹配检索比较使用冻结的Qwen-和临时的Gemma-摄取的LongMemEval-S-cleaned记忆；部分评估问题曾参与早期的过滤器开发。在325个Qwen摄取的问题上，TagGraph达到84.62%的问答准确率，而BM25为76.62%，MiniLM密集检索为74.46%，混合方法为81.85%。各基线方法在共享的GPT-4.1-mini阅读器、评判器和上下文策略下搜索相同的“标签+正文”笔记；平均源正文上下文为5.8-6.0K token。配对置信区间支持其对BM25和（摘要在此处截断）

    arXiv:2612.36145v1 Announce Type: new  Abstract: LLM agents must deliver relevant evidence from growing interaction histories within limited reader contexts. Preserved interactions can still be excluded during retrieval and context selection. TagGraph preserves source interactions and indexes them with grounded hierarchical Who, What, When, Where, Why, and Extra tags. Explicit candidate admission, ranking, and whole-body packing make evidence selection inspectable. Matched retrieval comparisons use frozen Qwen- and provisional Gemma-ingested LongMemEval-S-cleaned memories; some evaluation questions had informed earlier filter development. On 325 Qwen-ingested questions, TagGraph achieves 84.62% QA accuracy versus 76.62% for BM25, 74.46% for MiniLM dense retrieval, and 81.85% for hybrid. Baselines search the same notes with tags+body under a shared GPT-4.1-mini reader, judge, and context policy; mean source-body contexts are 5.8-6.0K tokens. Paired intervals support gains over BM25 and 
    
[^21]: 强化学习习得的推理能否使LLM重排序器具备泛化能力？Rank-R1的可复现性研究

    Does Reinforcement-Learned Reasoning Make LLM Rerankers Generalise? A Reproducibility Study of Rank-R1

    [https://arxiv.org/abs/2612.36112](https://arxiv.org/abs/2612.36112)

    该可复现性研究在单张24GB消费级GPU上验证了Rank-R1的GRPO训练结论——以更少数据在域内匹敌监督微调并在推理密集型检索上泛化更优——并进一步检验这些结论在时序推理（TEMPO）与对话式推理（RECOR）新基准上是否依然成立。

    

    Rank-R1使用组相对策略优化（GRPO）训练Setwise型LLM重排序器，使其在选出最相关文档之前先进行推理。其原作者报告称，GRPO训练仅需一小部分训练数据即可在域内匹配监督微调（SFT）的效果，并且在推理密集型检索任务上泛化能力更好，其中14B模型在BRIGHT基准上超越了基于GPT-4的listwise重排序器。我们使用官方发布的代码和检查点，在单个24 GB消费级GPU上复现了这些实验，考察了原始研究中未报告的多种变异来源（比较内部的文档顺序、代码版本、推理服务器默认设置、第一阶段检索设置），并检验这些结论是否适用于原始工作之后发布的两个新基准：TEMPO（时序推理）和RECOR（对话式推理）。支撑上述两个核心主张的GRPO-SFT对比实验均可复现：在域内，发布的检查点在.03 n（此处摘要原文截断）

    arXiv:2612.36112v1 Announce Type: cross  Abstract: Rank-R1 trains Setwise LLM rerankers with Group Relative Policy Optimization (GRPO) so that they reason before selecting the most relevant document. Its authors report that GRPO training matches supervised fine-tuning (SFT) in-domain with a fraction of the training data, and that it generalises better to reasoning-intensive retrieval, with a 14B model surpassing a GPT-4-based listwise reranker on BRIGHT. We replicate these experiments with the released code and checkpoints on a single 24 GB consumer GPU, examine sources of variation that the original study does not report (document order inside comparisons, code revisions, inference-server defaults, first-stage settings), and test whether the conclusions carry over to two benchmarks released after the original work: TEMPO (temporal reasoning) and RECOR (conversational reasoning). The GRPO-SFT comparisons behind both claims reproduce: in-domain, the released checkpoints are within .03 n
    
[^22]: 向量关系数据库中多模态RAG搜索的艺术：一项系统性评估

    The Art of Multi-Modal RAG Search in Vector-Relational Databases: a Systematic Evaluation

    [https://arxiv.org/abs/2612.35915](https://arxiv.org/abs/2612.35915)

    该论文系统性地评估了向量关系数据库中的多模态RAG搜索，指出统一的向量关系数据库能够兼顾关系型数据管理与向量检索两者的优势，比专门的向量数据库和定制化方案更为可取。

    

    日益增长的非结构化数据量通常与不同的模态相关联，因此需要对此类数据进行高效管理。传统关系数据库并不适合管理和查询多模态非结构化数据。大语言模型（LLM）的进步开创了一种新范式，使得对非结构化文本执行自然语言处理任务成为可能。由于LLM容易产生“幻觉”，由向量索引引导的检索增强生成（RAG）已成为面向LLM数据分析的关键使能技术。因此，若干专门的向量数据库系统相继被提出。然而，针对不同的数据任务维护不同的数据系统充满挑战。统一的向量关系数据库可以兼顾两者的优点，因而可能比定制化解决方案更可取。尽管基于向量扩展的向量关系数据库最近已被提出……

    arXiv:2612.35915v1 Announce Type: cross  Abstract: The ever-growing volumes of unstructured data, often associated with different modalities, necessitate efficient management of such data. Traditional relational databases are not well-suited for managing and querying multi-modal unstructured data. Advances in Large Language Model (LLM) have ushered in a new paradigm that enables natural language processing tasks on unstructured text. Since LLMs are susceptible to `hallucination', Retrieval Augmented Generation (RAG) guided by vector indexes has emerged as a key enabler for LLM oriented data analysis. Consequently, several specialized vector database systems have been proposed. However, maintaining different data systems for different data tasks is fraught with challenges. A unified vector-relational database can offer the best of both worlds and hence may be preferable over custom solutions. Although vector-relational databases, based on vector extensions, have been introduced recently
    
[^23]: 基于轻量级兴趣建模同时提升活跃与新型购物使命的用户参与度

    Improving Both Active and New Shopping Mission Engagement with Lightweight Interest Modeling

    [https://arxiv.org/abs/2612.35836](https://arxiv.org/abs/2612.35836)

    该论文提出MINT——一个在DIN基础上构建的轻量级使命感知兴趣网络，通过多头兴趣表示、时间感知兴趣演化、并行兴趣塔和门控激活四项设计，在不引入昂贵序列模型的情况下同时提升用户对活跃购物使命的参与度并激发新的购物兴趣。

    

    在电商平台中，激发新的购物兴趣并提升用户对活跃购物使命的参与度，对于客户终身价值和业务增长至关重要。尽管近期的实践越来越依赖复杂的序列化排序架构来建模不断演变的买家兴趣，但其服务成本和延迟开销限制了大规模部署。我们提出了一种轻量级建模方法，无需昂贵的序列组件即可同时改进这两个目标。具体而言，我们提出了MINT（Mission-aware Interest Network with Temporal attention，基于时间注意力的使命感知兴趣网络）。MINT建立在深度兴趣网络（DIN）的计算效率之上，同时引入了四个面向双使命建模的要素：1）类目级多头兴趣表示，以捕捉多样化的用户兴趣；2）通过近期性嵌入实现时间感知的兴趣演化；3）在异构用户活动历史上构建的并行兴趣塔；4）门控激活机制（原文此处截断）。

    arXiv:2612.35836v1 Announce Type: cross  Abstract: Inspiring new shopping interests while improving engagement with active missions is important for customer lifetime value and business growth on e-commerce platforms. While recent practices increasingly rely on complex sequential ranking architectures to model evolving buyer interests, the serving cost and latency overhead can limit deployment at scale. We present a lightweight modeling approach, which improves both objectives simultaneously without expensive sequential components. Specifically, we propose MINT, a Mission-aware Interest Network with Temporal attention. MINT builds on the computational efficiency of Deep Interest Network (DIN), while introducing four elements for dual-mission modeling: 1) taxonomy-level multi-head interest representation to capture diverse user interests, 2) time-aware interest evolution through recency embeddings, 3) parallel interest towers over heterogeneous user activity histories, and 4) gated acti
    
[^24]: 多跳RAG的研究已经到头了吗？——基于证据阶梯的五项问答基准审计

    Are We Done with Multi-Hop RAG? An Evidence-Ladder Audit of Five QA Benchmarks

    [https://arxiv.org/abs/2612.35738](https://arxiv.org/abs/2612.35738)

    该论文提出“证据阶梯”审计方法，对五个评估多跳RAG的问答基准进行检验，发现其中大多数问题已无法衡量检索质量，仅剩包含未命名跳数或隐含关系的串行链式问题仍有较大提升空间。

    

    一个基准只有在更好的检索能够改变其分数时，才能真正衡量检索能力。我们针对用于评估 HippoRAG 2 及后续多跳 RAG 系统的五个问答基准进行了这一测试，采用“证据阶梯”方法：固定阅读器不变，仅改变其输入证据——从无证据，经密集检索、再到我们所能构建的最强流水线，直至黄金标准段落。我们发现，大多数问题已经无法衡量检索质量。在三个基准上，最强流水线相比密集检索在两类阅读器上的提升最多仅为 3.5 F1，且 HippoRAG 2 与其自身的密集检索器表现难以区分。那些在问题中明确列出所需全部证据实体的问题，从更强的检索中看不到任何可检测的收益。仅剩一种问题结构仍具有较大提升空间：串行链条式问题——其中两个或更多跳的实体未被命名、无法从问题本身走捷径获得，或问题隐含了其并未明示的关系。大多数已发表

    arXiv:2612.35738v1 Announce Type: cross  Abstract: A benchmark measures retrieval only if better retrieval changes its score. We test this for the five QA benchmarks used to evaluate HippoRAG 2 and later multi-hop RAG systems, using an evidence ladder that holds the reader fixed and varies only its evidence, from none through dense retrieval and the strongest pipeline we could build to gold passages. We find that most questions no longer measure retrieval quality. On three benchmarks, the strongest pipeline improves on dense retrieval by at most 3.5 F1 for two reader families, and HippoRAG 2 is indistinguishable from its own dense retriever. Questions that explicitly name every entity they need as evidence show no detectable gain from stronger retrieval. Substantial headroom remains for only one structure of question: serial chains in which two or more hops are unnamed and cannot be shortcut from the question, or in which the question implies a relation it does not state. Most publishe
    
[^25]: 迈向智能体AI有意义数据上下文的广阔视角

    Towards a Broad View on Meaningful Data Context for Agentic AI

    [https://arxiv.org/abs/2612.35735](https://arxiv.org/abs/2612.35735)

    本研究提出了一个将智能体AI锚定于其运行环境的数据上下文理论视角，包含三个数据上下文层次（原始数据、元数据与预处理数据、上下文化数据）以及三种上下文管理模式（自上而下、自下而上和自我管理）。

    

    大型语言模型为开发能够自主推理和运作的AI智能体提供了强大的能力。然而，它们也存在非确定性、不可预测和产生幻觉的行为，并且不了解特定的数据源或组织环境的其他特征。本研究引入了一个关于有意义数据相关上下文的广阔视角，该视角将AI智能体锚定在其运行环境之中。这一理论视角包含三个层次的数据上下文，即：1) 原始数据，2) 元数据和预处理数据，以及 3) 上下文化数据。此外，本研究还提出了三种上下文管理模式，即自上而下模式、自下而上模式和自我管理模式。

    arXiv:2612.35735v1 Announce Type: new  Abstract: Large Language Models have introduced powerful capabilities for developing AI agents that are able to reason and operate autonomously. However, they also come with non-deterministic, unpredictable and hallucinatory behavior and do not have knowledge of the specific data sources or of other characteristics of the organizational setting. This study introduces a broad perspective on meaningful data-related context that grounds AI agents in the setting they operate in. The theoretical view features three levels of data context, namely 1) raw data, 2) metadata and prepped data, and 3) contextualized data. In addition, three context management patterns are introduced, i.e. the top-down, bottom-up and self-managed patterns.
    
[^26]: 从规则到提示词：用于患者安全事件审查中证据检索的本地大语言模型流水线的初步评估

    From rules to prompts: a preliminary evaluation of a local large language model pipeline for evidence retrieval in patient-safety incident review

    [https://arxiv.org/abs/2612.35723](https://arxiv.org/abs/2612.35723)

    本研究开发了一套完全本地化部署的大语言模型流水线，用简洁的行为提示词替代人工规则工程，实现患者安全事件审查中电子健康记录证据的自动检索、相关性过滤与逐字提取，并确保医疗数据不出院。

    

    评估患者安全事件报告需要临床审查员检索电子健康记录，而这些记录通常包含数百条、偶尔甚至数千条自由文本笔记。我们早期的概念检索系统依赖于人工构建的词汇表和确定性规则，但此类方法无法扩展至开放式审查场景。本初步研究旨在评估在本地开源权重语言模型上使用简洁的行为提示词能否替代这类工程工作，同时确保数据不出医院。我们开发了一套本地部署的流水线，该流水线将事件报告转换为结构化查询，通过混合搜索从MIMIC重症监护记录中检索候选笔记，使用两个独立训练模型的集成进行全文相关性过滤，并严格以逐字句子的形式提取支持性证据。研究在21个事件案例（共3,411条笔记）上进行了评估，并与部分经过验证的、由模型生成的参考标准进行了对比。

    arXiv:2612.35723v1 Announce Type: cross  Abstract: Evaluating patient-safety incident reports requires clinical reviewers to search electronic health records that often contain hundreds, and occasionally thousands, of free-text notes. While our earlier concept-search system relied on manually engineered vocabularies and deterministic rules that do not scale to open-ended review, this preliminary study evaluates whether a concise behavioral prompt on local open-weight language models can replace such engineering without data leaving the hospital. We developed an on-premises pipeline that converts incident reports into structured queries, retrieves candidate notes from MIMIC intensive care records via hybrid search, applies whole-document relevance filtering using an ensemble of two independently trained models, and extracts supporting evidence strictly as verbatim sentences. Across 21 incident cases (3,411 notes) evaluated against a partially verified, model-generated reference standard
    
[^27]: UniMixer-V2：推荐系统中特征交互与序列建模的协同扩展

    UniMixer-V2: Co-Scaling Feature Interaction and Sequence Modeling in Recommenders

    [https://arxiv.org/abs/2612.34300](https://arxiv.org/abs/2612.34300)

    提出UniMixer-V2，通过归一化混合框架在单一模块内实现特征交互与序列建模的协同扩展，并通过共享用户侧计算提升推荐排序效率。

    

    推荐系统中的排序模型长期以来沿着两个主要方向发展：特征交互和序列建模。然而，这两者在很大程度上是独立发展的。这种分离使得二者的联合优化变得困难：特征交互模块无法直接感知序列建模的过程，而前置的序列建模模块又可能与后续的特征交互不对齐，从而阻碍了序列行为与非序列特征的协同扩展。在这项工作中，我们利用 UniMixer 统一理论框架的优势，提出了 UniMixer-V2，其包含三个部分：一个归一化的 UniMixer（nUniMixer）框架，用于放宽对全局和局部混合矩阵的约束；一个 nUniMixer-Seq 架构，用于在单一模块内实现特征交互与序列建模的协同扩展；以及一个 UI-nUniMixer-Seq 架构，用于共享用户侧的计算。

    arXiv:2612.34300v1 Announce Type: new  Abstract: Ranking models in recommender systems have long been developed along two major directions: feature interaction and sequence modeling. However, they have largely developed independently. This separation makes their joint optimization difficult. The feature interaction module cannot directly perceive the sequence modeling process. Meanwhile, the preceding sequence modeling module may not align with the subsequent feature interactions, which hinders the co-scaling of sequential behaviors and non-sequential features. In this work, using the advantages of UniMixer's unified theoretical framework, we propose UniMixer-V2, which includes a normalized UniMixer (nUniMixer) framework to relax the constraints on the global and local mixing matrices, an nUniMixer-Seq architecture to achieve the co-scaling of feature interaction and sequence modeling within a single module, and a UI-nUniMixer-Seq architecture to share the user-side computation. UniMix
    
[^28]: 一次提问，多方解答：重新思考跨组织数据孤岛的多用户智能体共享内存

    Ask Once, Answer Many: Rethinking Shared Memory for Multi-User Agents Across Organizational Silos

    [https://arxiv.org/abs/2612.29983](https://arxiv.org/abs/2612.29983)

    该论文提出经验证的联合查询（VJI）框架：联合LLM规划器每轮为多用户发出一个共享查询，由确定性的故障关闭关系路由器为每个用户派生带审计证书的任务级记忆，实现跨组织数据孤岛下“广泛询问、精准交付”的共享内存，性能较批量个体规划提升9.31个百分点。

    

    同时服务多个用户的工作场所智能体，必须在稀缺的注意力预算下从同事的私人数据孤岛中收集证据。我们认为，共享内存的决策应当在上游的获取阶段就完成。为单个用户进行狭窄的提问会丢弃同伴所需的记录；而广泛提问并转发原始回复则会泄露同伴的记录。我们提出了经验证的联合查询（Verified Joint Inquiry, VJI），实现“广泛询问、精准交付”。一个联合LLM规划器每轮为多个用户发出一个共享查询，将回复汇集到共享回执内存（L1）；一个确定性的、故障关闭（fail-closed）的关系路由器为每个用户派生出任务范围的工作内存（L2），并附上经过审计的声明需求等价性证书，且零原始数据回退。在全部47个符合条件的开发集分离的PeopleJoin-QA组织中，以每轮一次查询的方式，VJI比批量个体规划高出9.31个百分点（p=0.0006）。这一增益在多次运行、负载费用以及第二个模型家族中均可复现。

    arXiv:2612.29983v1 Announce Type: new  Abstract: Workplace agents serving multiple users at once must gather evidence from colleagues' private silos under scarce attention budgets. We argue that shared memory here is decided upstream, at acquisition time. Asking narrowly for one user discards records needed by peers. Asking broadly and forwarding raw replies leaks peer records. We propose Verified Joint Inquiry (VJI), which asks wide and delivers narrow. A joint LLM planner issues one shared query per turn for several users, pooling replies in Shared Receipt Memory (L1). A deterministic, fail-closed relational router derives each user's Task-Scoped Working Memory (L2), attaching an audited certificate of declared-demand equivalence with zero raw fallback. Across all 47 eligible development-disjoint PeopleJoin-QA organizations at one query per turn, VJI beats batch individual planning by +9.31 pp (p=0.0006). This gain replicates across runs, payload fees, and a second model family. It n
    
[^29]: 零LLM跨语言图约束MCP调度：非双射法条链接、分裂保形弃权与线性读出表达性二分性

    Zero-LLM Cross-Lingual Graph-Constrained MCP Dispatch: Non-Bijective Statutory Chaining, Split-Conformal Abstention, and the Linear-Readout Expressivity Dichotomy

    [https://arxiv.org/abs/2612.29724](https://arxiv.org/abs/2612.29724)

    提出一个完全不依赖大语言模型的嵌入式Rust属性图框架，通过五种模式的结构编译谱系、非双射法条链接与分裂保形弃权机制，将22种印度表列语言的查询可靠调度到MCP工具，从而解决跨文字模式漂移、法定取代链断裂与余弦阈值失效三大问题。

    

    将查询跨22种印度表列语言路由到类型化的模型上下文协议（MCP）工具时会暴露三种失败模式：小型语言模型会产生跨文字系统的模式漂移和多秒级延迟；平面向量索引会颠倒法定取代链条，并在2024年印度刑法典（IPC）向《婆罗多尼亚亚法典》（Bharatiya Nyaya Sanhita）过渡期间切断最高法院判例的检索；统一的余弦阈值在文字系统各向异性下限下失效。我们提出了一个嵌入式Rust属性图框架（构建于Samyama-Graph之上的JanSetu-Graph），统一了五种模式的结构编译NLQ与MCP谱系：直接客户端、双编码器HNSW程序（模式1）、固定头与动态决策模型（模式2A–2C）、生成式MCP或Cypher模型（模式3–4），以及混合 $G_{\mathrm{esc}}$ 级联（模式5）。从单个嵌入向量出发，模式1在工具示例与实体槽位上探测并行HNSW索引，通过两种……来解决1:N拆分、M:1合并与1:0省略（摘要在此处截断）。

    arXiv:2612.29724v1 Announce Type: new  Abstract: Routing queries across 22 Scheduled Languages to typed Model Context Protocol (MCP) tools exposes three failure modes: small language models incur cross-script schema drift and multi-second latency; flat vector indexes invert statutory supersession chains and sever Supreme Court precedent retrieval across the 2024 Indian Penal Code to Bharatiya Nyaya Sanhita transition; and uniform cosine thresholds fail under script-anisotropic floors. We present an embedded Rust property-graph framework (JanSetu-Graph on Samyama-Graph) unifying a Five-Mode Schema-Compiled NLQ and MCP Spectrum: direct clients, bi-encoder HNSW programs (Mode 1), fixed-head and dynamic decision models (Modes 2A--2C), generative MCP or Cypher models (Modes 3--4), and hybrid $G_{\mathrm{esc}}$ cascades (Mode 5). From one embedding, Mode 1 probes parallel HNSW indexes over tool exemplars and entity slots, resolves $1{:}N$ splits, $M{:}1$ merges, and $1{:}0$ omissions via two
    
[^30]: ChemVD：通过分层对比对齐构建开放世界反应变量空间

    ChemVD: Constructing Open-world Reaction Variable Spaces via Hierarchical Contrastive Alignment

    [https://arxiv.org/abs/2612.12286](https://arxiv.org/abs/2612.12286)

    ChemVD提出了一种分层开放候选检索框架，通过共享嵌入空间中的反应-类别联合条件化试剂检索、多正例对比学习以及产率感知监督与化学约束，从不断扩大的候选集中构建紧凑高价值的反应变量子空间，实现更高效的实验条件筛选。

    

    反应条件推荐应当从不断扩大的候选集中构建紧凑、高价值的变量子空间，以实现更高效的实验搜索。然而，现有的通过训练来恢复历史条件或对预定义候选进行排序的方法，在稀疏比较监督下难以泛化到未见过的试剂，也难以有效建模反应类别与试剂之间的联合依赖关系。为解决这些局限，我们提出了化学变量空间设计——一个用于构建紧凑筛选空间的分层开放候选检索框架。ChemVD在共享嵌入空间中同时以反应和类别为条件进行试剂检索；多正例对比学习从多个已标注的替代方案中学习，而产率感知监督与化学约束则引导排序趋向有效的反应条件。在HTE-OOD数据集上，在20%的筛选预算下，ChemVD实现了平均可达到的最大……（摘要原文在此处被截断）

    arXiv:2612.12286v1 Announce Type: new  Abstract: Reaction condition recommendation should construct compact, high-value variable subspaces from expanding candidate sets for more efficient experimental search. However, existing methods trained to recover historical conditions or rank predefined candidates struggle to generalize to unseen reagents under sparse comparative supervision, or to effectively model joint reaction-category-reagent dependencies. To address these limitations, we propose Chemical Variable-space Design (ChemVD), a hierarchical open-candidate retrieval framework for compact screening-space construction. ChemVD jointly conditions reagent retrieval on reactions and categories in a shared embedding space. Multi-positive contrastive learning learns from multiple annotated alternatives, while yield-aware supervision and chemical constraints guide rankings toward productive reaction conditions. On HTE-OOD, under a 20% screening budget, ChemVD achieves a mean achievable max
    
[^31]: 检索性能提升中有多少是噪声？

    How Much of a Retrieval Gain Is Noise?

    [https://arxiv.org/abs/2612.10224](https://arxiv.org/abs/2612.10224)

    该论文揭示图像和视频检索基准因将同一测试项的多个查询视为独立样本而低估了统计噪声（误差棒偏小约3倍），导致模型比较中的显著性被误判，并提出三种简单修正方法及配套工具。

    

    图像和视频检索基准测试通常为每个测试项提供多个文本查询，例如每张图像配五个描述文本，或每个视频约四十个描述文本，但结果报告时却假设每个查询是相互独立的。我们测量了这种做法所掩盖的问题。当测试项拥有大量查询时，误差棒会偏小约3倍：这一现象在MSVD的人工描述文本以及基于改写文本构建的基准上都得到验证。在MSVD上，微调模型之间的10组比较中有4组仅在常规计算方式下才显得显著，而同一训练配方两次运行的结果在大约一半的情况下看起来存在显著差异。对于每张图像配五个描述的情况（COCO、Flickr30k），影响较小（1.2-1.3倍），但测试集规模较小：在Flickr30k上，两个微调模型之间需要约1.8个R@1点的差距才能被可靠检测出来（80%统计功效），因此单次运行带来的一两点提升在声称有效之前需要给出置信区间。训练随机种子又会带来大约同等程度的额外噪声。我们提出三种简单的修正方法，并发布了一个工具。

    arXiv:2612.10224v1 Announce Type: cross  Abstract: Image and video retrieval benchmarks give each test item several text queries, such as five captions per image or about forty per video, but results are reported as if every query were independent. We measure what this hides. When items have many queries, error bars are about 3x too small: on MSVD's human captions as on a benchmark built from paraphrases. On MSVD, 4 of 10 comparisons between fine-tuned models look significant only under the usual calculation, and two training runs of the same recipe look significantly different about half the time. With five captions per image (COCO, Flickr30k) the effect is smaller (1.2-1.3x), but the test sets are small: on Flickr30k, two fine-tuned models need a gap of about 1.8 R@1 points to be detected reliably (80% power), so a single-run gain of one or two points needs an interval before it is claimed. Training seeds add about as much noise again. We suggest three simple fixes and release a tool
    
[^32]: 基于大语言模型的多智能体系统中的取证定位

    Forensic Localization in LLM Multi-Agent Systems

    [https://arxiv.org/abs/2612.09438](https://arxiv.org/abs/2612.09438)

    该论文提出了LLM多智能体系统中的三级取证定位任务，通过追溯错误的工具调用以定位被入侵的源智能体、被利用的模块及携带恶意载荷的确切单元，并构建了首个取证定位基准MAFL-Bench。

    

    基于大语言模型的多智能体系统通过角色专门化和智能体间通信扩展了单个智能体的能力，但这也扩大了攻击面：攻击者可以入侵某个智能体中可被外部写入的模块，恶意载荷可能经过多跳通信传播，最终导致某个下游智能体调用攻击者选定的工具。现有的针对此类攻击的防御手段往往会被更强的或自适应的攻击所绕过，这促使我们需要一种互补的取证能力，即能够将错误的工具调用追溯至其根本原因。我们将该任务形式化为三级取证定位，目标是联合识别攻击者入侵的源智能体、该智能体中被利用的具体模块，以及该模块内携带恶意载荷的确切单元。为实现系统性评估，我们构建了MAFL-Bench，这是首个面向基于大语言模型的多智能体系统的取证定位基准。

    arXiv:2612.09438v1 Announce Type: cross  Abstract: LLM-based multi-agent systems extend single agents with role specialization and inter-agent communication, but they also expand the attack surface: an attacker can compromise an externally writable module of one agent, and the malicious payload may propagate across communication hops before some downstream agent invokes an attacker-chosen tool. Existing defenses against such attacks can often be circumvented by stronger or adaptive attacks, which motivates a complementary forensic capability that traces an incorrect tool invocation back to its root cause. We formulate this task as three-level forensic localization, where the goal is to jointly identify the source agent that the attacker compromises, the specific module of this agent that is exploited, and the exact units inside this module carrying the malicious payload. To enable systematic evaluation, we construct MAFL-Bench, the first forensic localization benchmark for LLM-based mu
    
[^33]: 大规模生物医学RAG：语料库规模扩展、文档表示与效率权衡

    Large-scale biomedical RAG: Corpus scaling, document representation, and efficiency trade-offs

    [https://arxiv.org/abs/2610.26339](https://arxiv.org/abs/2610.26339)

    该论文通过控制性实验系统研究了语料库规模扩展对生物医学RAG系统的影响，发现小规模语料下的优势在大规模下未必持续存在，且摘要与全文表示的优劣取决于证据对齐情况，为大规模生物医学RAG系统的文档表示选择与效率权衡提供了实证指导。

    

    生物医学检索增强生成（RAG）系统通常仅在单一语料库规模下进行评估，这使得其结论在语料集合增长后是否依然成立成为一个悬而未决的问题。我们提出了一项控制性研究，在保留相关文档的同时逐步扩展检索集合，比较了摘要、扁平全文和层次化文档表示在检索、重排序、多选题问答（MCQA）、延迟和存储等方面的表现。在小规模语料集合上观察到的优势在更大规模下并不总是保持，重排序带来的收益也取决于具体语料库。RAG在五个外部生物医学基准上提升了四个生成器配置中的三个，平均提升高达9.6个百分点；在领域内保留测试集上则提升了全部四个配置，提升幅度为10.2至30.3个百分点。当参考证据与摘要对齐时，摘要检索效果最佳；而当证据更为丰富时，全文表示则表现更强。

    arXiv:2610.26339v2 Announce Type: replace-cross  Abstract: Biomedical retrieval-augmented generation (RAG) systems are usually evaluated at a single corpus size, leaving open whether their conclusions hold as collections grow. We present a controlled study that progressively expands retrieval collections while retaining the relevant documents, comparing abstract, flat full-text, and hierarchical representations across retrieval, reranking, multiple-choice question answering (MCQA), latency, and storage. Advantages observed on small collections did not consistently persist at larger scales, and the benefit of reranking depended on the corpus. RAG improved three of four generator configurations on five external biomedical benchmarks, by up to 9.6 percentage points on average, and all four on an in-domain held-out test set, by 10.2-30.3 points. Abstract retrieval worked best when reference evidence was abstract-aligned, whereas full-text representations were stronger when richer evidence 
    
[^34]: 反演多向量视觉文档索引

    Inverting Multi-Vector Visual Document Indices

    [https://arxiv.org/abs/2610.09920](https://arxiv.org/abs/2610.09920)

    该论文揭示了多向量视觉文档索引的严重隐私风险：攻击者无需接触原始文档，仅凭存储的patch向量即可重建出页面图像，恢复近半数的文字和敏感信息，并可通过反演页面以98.4%的准确率定位源页面，作者同时评估了token池化等低成本防护手段的有效性。

    

    主流的多向量视觉文档检索器将每一页文档存储为大约一千个patch向量，这些向量通常保存在由第三方运营的向量数据库中。由于人们通常认为无法从向量中读出页面内容，这种索引往往被视为比原始页面本身敏感度更低。然而，由于索引按照光栅顺序为每个patch保留一个向量，且每个向量由预先训练用于阅读文档的视觉-语言模型计算得出，我们假设无论是谁运行或入侵了该存储库，都可以仅凭索引重建出整个页面。我们将这种反演问题构建为条件文档图像生成任务，并从向量中推断攻击所需的信息：编码器类型、页面形状，以及在向量顺序被打乱时的原始排列顺序。在ViDoRe v3基准测试中，从原始索引反演出的页面恢复了47%的单词和45%的敏感标记。当将这些反演出的页面作为查询对存储的索引进行检索时，它们在98.4%的情况下将源页面排在第一位。我们测试了两种低成本的防护措施，包括token池化……

    arXiv:2610.09920v1 Announce Type: cross  Abstract: Prevailing multi-vector visual document retrievers store each page as about a thousand patch vectors, often in vector databases run by a third party. Since no one can read a page from its vectors, this index is easily treated as less sensitive than the page. However, because the index keeps one vector per patch in raster order, and each vector is computed by a vision-language model pre-trained to read documents, we hypothesize that whoever runs or breaches the store can reproduce a page from its index alone. We frame inversion as conditional document image generation and infer from the vectors what the attack needs: the encoder, the page shape and, for shuffled vectors, their order. On the ViDoRe v3 benchmark, pages inverted from raw indices recover 47% of the words and 45% of the sensitive tokens. Used as queries against the stored indices, they rank their source page first 98.4% of the time. We test two cheap protections, token pooli
    
[^35]: 预算化继承式智能体记忆验证中的计划指针与记录指令形式

    Plan Pointers and Record-Directive Form in Budgeted Verification of Inherited Agent Memory

    [https://arxiv.org/abs/2609.03450](https://arxiv.org/abs/2609.03450)

    该论文通过十二项注册研究发现，写入智能体记忆库的指令形式（准则、裸ID或指针）会以高度模型依赖的方式显著影响预算受限下的记录选择，长度匹配准则可带来35分的提升，但附加ID可能完全抵消准则的效果。

    

    arXiv:2609.03450v1 公告类型：cross。摘要：一个继承了六条单行记忆的智能体在行动前最多只能拉取一条存档的源记录；写入存储中的指令可以引导这一选择：可以是指向该记录的指针、识别该记录的准则，或两者兼有。在同一仪器谱系上的十二项注册研究（共14,760次尝试）中，我们测量了每种指令形式下请求的去向。在六个直接提供商模型上，长度匹配的准则比裸ID高出+35.0个点 [+31.2, +38.8]（研究D）；而在九个模型的OpenRouter服务面板上，该对比未能通过注册的优越性规则（研究E）。在三个Claude模型上，附加ID会抵消准则的效果（Opus 5: 从40/40降至0/40；研究F-x）；六次字节匹配的编辑使每个精确字符串都产生了各自的效应（研究G），并且在每单元八十次运行的重跑中，三十个复现对比中有十五个处于误差范围内，十五个未获解决，没有一个超出范围（研究G'）。批准行（在Opus 5上+96.0个点）以及一个（摘要在此处截断）

    arXiv:2609.03450v1 Announce Type: cross  Abstract: An agent that inherits six one-line memories may pull at most one archived source record before acting; a directive written into the store can steer that choice: a pointer to the record, a criterion that identifies it, or both. Across twelve registered studies on one instrument lineage (14,760 attempts) we measured where the request goes under each form. On six direct-provider models a length-matched criterion exceeded a bare id by +35.0 points [+31.2, +38.8] (Study D); the contrast failed its registered superiority rule on a nine-model OpenRouter-served panel (Study E). Appending the id cancelled the criterion on three Claude models (Opus 5: 40/40 to 0/40; Study F-x); six byte-matched edits gave each exact string its own effect (Study G), and a re-run at eighty runs per cell left fifteen of thirty replication contrasts within the margin, fifteen unresolved and none beyond (Study G'). A ratification line (+96.0 points on Opus 5) and a 
    
[^36]: SPAR：通过真实世界空间感知增强工业级生成式POI推荐

    SPAR: Enhancing Industrial-Scale Generative POI Recommendation via Real-World Spatial Perception

    [https://arxiv.org/abs/2609.02062](https://arxiv.org/abs/2609.02062)

    论文提出SPAR统一框架，通过三个协同阶段将真实的城市空间知识（距离、方向、可达性）显式注入兴趣空间，解决现有生成式POI推荐方法预测结果偏离用户实时位置的问题。

    

    生成式兴趣点（POI）推荐通过自回归方式生成目标POI的语义ID（SID），为基于位置的服务展现了巨大前景，因为只有用户能够实际到达的推荐才有价值。然而，现有方法在由行为序列和协同信号定义的兴趣空间中运作，地理信息仅作为SID的文本属性存在，缺乏显式机制来学习或保留城市地点之间在距离、方向和可达性上的关系；因此其预测虽然在行为上合理，却往往偏离用户的实时位置。我们认为此类服务需要将真实的城市空间知识注入兴趣空间，而非仅从行为中推断地理信息。为此，我们提出SPAR——一个统一框架，其三个协同阶段共同构建、培育并保留城市空间知识：(1) 在分词层面，Spatially-I（摘要原文在此处被截断）

    arXiv:2609.02062v1 Announce Type: new  Abstract: Generative Point-of-Interest (POI) recommendation, autoregressively generating a target POI's semantic ID (SID), holds great promise for Location-Based Services, where a recommendation helps only if the user can reach it. Yet, existing methods operate within an interest space defined by behavior sequences and collaborative signals, where geography enters only as a textual attribute of the SID, leaving no explicit mechanism to learn or preserve how urban places are related by distance, direction, and reachability; their predictions are thus behaviorally plausible yet far from the user's real-time location. We argue that such services require injecting real urban spatial knowledge into the interest space, rather than inferring geography from behavior alone. Hence, we propose SPAR, a unified framework whose three synergistic stages jointly construct, cultivate, and preserve urban spatial knowledge: (1) at the tokenization level, Spatially-I
    
[^37]: 直觉引导的基于大语言模型推荐的潜在推理

    Intuition-Guided Latent Reasoning for LLM-Based Recommendation

    [https://arxiv.org/abs/2606.27684](https://arxiv.org/abs/2606.27684)

    该论文提出 IntuRec 两阶段框架，受人类直觉引导多步推理的认知神经科学机制启发，通过从用户历史中提取 top-K 候选集作为“推荐直觉”并注入潜在推理过程，解决了现有 LLM 推荐方法推理起点与目标物品嵌入错位、推理轨迹次优的问题。

    

    大语言模型（LLMs）在复杂问题求解任务中展现出了令人瞩目的推理能力，这促使研究者将其应用于推荐系统中的偏好推理。潜在推理在连续的隐空间而非离散词元中进行操作，近来已成为基于大语言模型推荐的一种有前景的范式。然而，现有方法往往从无约束的推理起点出发，其隐藏表示与目标物品嵌入之间存在错位，导致次优的推理轨迹。受认知神经科学的启发——该领域研究表明人类的多步推理是由作为潜在先验的直觉所引导的——我们提出了 IntuRec，一个用“推荐直觉”来锚定潜在推理的两阶段框架。在提取阶段，基于大语言模型的推荐器根据用户历史生成 top-K 候选集作为直觉的来源。在注入阶段……

    arXiv:2606.27684v2 Announce Type: replace  Abstract: Large Language Models (LLMs) have demonstrated impressive reasoning capabilities in complex problem-solving tasks, motivating their use for preference reasoning in recommender systems. Latent reasoning, which operates in continuous hidden spaces rather than discrete tokens, has recently emerged as a promising paradigm for LLM-based recommendation. However, existing methods often start from unconstrained reasoning points, where hidden representations are misaligned with target item embeddings, leading to suboptimal reasoning trajectories.   Inspired by cognitive neuroscience, which suggests that human multi-step reasoning is guided by intuition as a latent prior, we propose \emph{IntuRec}, a two-stage framework that anchors latent reasoning with \emph{recommendation intuition}. In the extraction stage, the LLM-based recommender generates a top-$K$ candidate set based on users' histories as the source of intuition. In the injection sta
    
[^38]: PETRA：面向石油工程领域自适应的网页文本转换

    PETRA: Transforming Web Text for Petroleum-Engineering Domain Adaptation

    [https://arxiv.org/abs/2606.24346](https://arxiv.org/abs/2606.24346)

    PETRA通过将异构公开科技文本转换为136万语块语料库并借助领域过滤、查询生成、困难负样本与教师蒸馏等技术合成检索训练监督，解决了石油工程领域检索训练数据稀缺的问题。

    

    石油工程检索需要找回程序性、科学性和数值性的证据，但领域内训练数据稀缺。我们提出了PETRA，一个数据集与处理流程，它将异构的公开科学技术文本转换为包含136万个语块（chunk）的语料库，以及用于嵌入检索和重排序的合成监督数据。PETRA结合了领域过滤、基于语块的查询生成、经过过滤的困难负样本，以及候选列表教师蒸馏，最终产生约86万条嵌入训练数据和40万条教师评分的重排序器候选池。人工审计发现，与通过检索挖掘得到的负样本相比，由LLM编写的负样本答案泄露更少，且教师评分与人工相关性判断具有相关性（ρ=.710）。在两个公开基准测试的两个检索阶段进行评估，各组件在不同基准上均有改进：固定分数融合在两个基准上都提升了第一阶段检索效果，而PETRA重排序将Earth Science基准从.341提升至……（原文摘要此处截断）

    arXiv:2606.24346v2 Announce Type: replace-cross  Abstract: Petroleum-engineering search must recover procedural, scientific, and numerical evidence, but in-domain training data is scarce. We introduce PETRA, a dataset and pipeline that converts heterogeneous public scientific and technical text into a 1.36M-chunk corpus and synthetic supervision for embedding retrieval and reranking. PETRA combines domain filtering, chunk-grounded query generation, filtered hard negatives, and candidate-list teacher distillation, yielding approximately 860k embedding rows and a 400k-row teacher-scored reranker pool. Human audits found less answer leakage in LLM-written negatives compared to retrieval-mined, while teacher scores correlated with human relevance ($\rho=.710$). Across two public benchmarks evaluated at both retrieval stages, the components improve different benchmark panels: fixed score fusion improves first-stage retrieval on both, while PETRA reranking raises Earth Science from .341 to .
    
[^39]: SD-Search：面向搜索增强推理的在线策略后见之明自蒸馏方法

    SD-Search: On-Policy Hindsight Self-Distillation for Search-Augmented Reasoning

    [https://arxiv.org/abs/2605.18299](https://arxiv.org/abs/2605.18299)

    SD-Search 通过在线策略后见之明自蒸馏，让单一模型同时扮演仅见当前上下文的学生与利用后见信息指导的教师，从策略自身生成步骤级监督信号，无需外部教师模型或额外标注即可改善搜索增强推理中的查询信用分配。

    

    搜索增强推理智能体将内部推理与对外部检索器的调用交织进行，其性能取决于所发出的每个查询的质量。然而，在基于结果奖励的强化学习下，一次 rollout 中的每个搜索决策都共享同一条轨迹级奖励，导致单个查询无法获得步骤级的信用分配。近期的过程监督方法试图通过从策略外部获取步骤级信号来弥补这一缺口，但它们要么依赖一个规模大得多的教师模型，要么依赖由更强外部系统生成的子问题标注。与之相反，我们提出 SD-Search，它通过在线策略的后见之明自蒸馏从策略自身获得步骤级监督，既不需要外部教师，也不需要额外标注。在 SD-Search 中，同一个模型扮演两种仅在条件信息上不同的角色：一个只能看到推理时可用上下文的学生，以及一个能利用后见之明信息为搜索步骤提供指导的教师。

    arXiv:2605.18299v2 Announce Type: replace  Abstract: Search-augmented reasoning agents interleave internal reasoning with calls to an external retriever, and their performance relies on the quality of each issued query. However, under outcome-reward reinforcement learning, every search decision in a rollout shares the same trajectory-level reward, leaving individual queries without step-specific credit. Recent process-supervision approaches address this gap by drawing step-level signals from outside the policy, relying either on a much larger teacher model, or on sub-question annotations produced by a stronger external system. In contrast, we propose SD-Search, which derives step-level supervision from the policy itself through on-policy hindsight self-distillation, requiring neither an external teacher nor additional annotations. In SD-Search, a single model plays two roles that differ only in conditioning: a student that sees only the context available at inference time, and a teache
    
[^40]: 面向大语言模型生成式广告的激励感知多保真度优化

    Incentive-Aware Multi-Fidelity Optimization for Generative Advertising in Large Language Models

    [https://arxiv.org/abs/2604.06263](https://arxiv.org/abs/2604.06263)

    该论文提出激励感知多保真度机制（IAMFM），将VCG激励机制与多保真度优化相结合，并通过主动反事实优化的“热启动”方法大幅降低计算成本，为预算受限的大语言模型生成式广告提供了兼具激励兼容性、策略无操纵性与计算可行性的统一解决方案。

    

    大语言模型（LLM）响应中的生成式广告需要在两个严格约束下优化赞助配置：广告商的策略性行为以及随机生成的高昂成本。为解决这一问题，我们提出了激励感知多保真度机制（IAMFM），这是一个将 Vickrey-Clarke-Groves（VCG）激励机制与多保真度优化相结合的统一框架，旨在最大化期望社会福利。我们比较了两种算法实例化方式（基于淘汰的和基于模型的），揭示了它们在预算依赖下的性能权衡。关键的是，为了使 VCG 在计算上切实可行，我们引入了主动反事实优化，这是一种“热启动”方法，可重用优化数据以高效计算支付。我们为近似策略无操纵性和个体理性提供了形式化保证，从而为激励一致、预算受限的生成式广告建立了一种通用方法。

    arXiv:2604.06263v2 Announce Type: replace-cross  Abstract: Generative advertising in large language model (LLM) responses requires optimizing sponsorship configurations under two strict constraints: the strategic behavior of advertisers and the high cost of stochastic generations. To address this, we propose the Incentive-Aware Multi-Fidelity Mechanism (IAMFM), a unified framework coupling Vickrey-Clarke-Groves (VCG) incentives with Multi-Fidelity Optimization to maximize expected social welfare. We compare two algorithmic instantiations (elimination-based and model-based), revealing their budget-dependent performance trade-offs. Crucially, to make VCG computationally feasible, we introduce Active Counterfactual Optimization, a "warm-start" approach that reuses optimization data for efficient payment calculation. We provide formal guarantees for approximate strategy-proofness and individual rationality, establishing a general approach for incentive-aligned, budget-constrained generativ
    
[^41]: MemSifter：通过结果驱动的代理推理卸载大语言模型记忆检索

    MemSifter: Offloading LLM Memory Retrieval via Outcome-Driven Proxy Reasoning

    [https://arxiv.org/abs/2603.03379](https://arxiv.org/abs/2603.03379)

    MemSifter提出了一种将大语言模型的记忆检索任务卸载到小型代理模型的新框架，该代理模型通过结果驱动的推理在检索前理解任务需求，从而避免了复杂索引方法的高计算成本和信息丢失，同时几乎不增加推理开销。

    

    随着大语言模型越来越多地被应用于长时间运行的任务，维持有效的长期记忆已成为一个关键挑战。当前方法常常面临成本与准确性之间的权衡：简单的存储方法往往无法检索到相关信息，而复杂的索引方法（如记忆图谱）需要大量计算并可能导致信息丢失。此外，依赖工作的大语言模型来处理所有记忆在计算上既昂贵又缓慢。为了解决这些局限性，我们提出了MemSifter，一种将记忆检索过程卸载到小型代理模型的新型框架。MemSifter不增加主要工作大语言模型的负担，而是使用较小的模型在检索必要信息之前先对任务进行推理。这种方法在索引阶段不需要繁重的计算，并且在推理期间增加的开销极小。为了优化代理模型……

    arXiv:2603.03379v3 Announce Type: replace-cross  Abstract: As Large Language Models (LLMs) are increasingly used for long-duration tasks, maintaining effective long-term memory has become a critical challenge. Current methods often face a trade-off between cost and accuracy. Simple storage methods often fail to retrieve relevant information, while complex indexing methods (such as memory graphs) require heavy computation and can cause information loss. Furthermore, relying on the working LLM to process all memories is computationally expensive and slow. To address these limitations, we propose MemSifter, a novel framework that offloads the memory retrieval process to a small-scale proxy model. Instead of increasing the burden on the primary working LLM, MemSifter uses a smaller model to reason about the task before retrieving the necessary information. This approach requires no heavy computation during the indexing phase and adds minimal overhead during inference. To optimize the proxy
    
[^42]: DeepXiv-SDK：一个面向科学文献的智能体数据接口

    DeepXiv-SDK: An Agentic Data Interface for Scientific Literature

    [https://arxiv.org/abs/2603.00084](https://arxiv.org/abs/2603.00084)

    DeepXiv-SDK提出了一个三层的智能体数据接口，通过将非结构化、以人为中心的科学文献数据转换为规范化的结构化JSON表示，使大语言模型智能体能够更有效、高效且具成本意识地访问和利用科学文献。

    

    arXiv:2603.00084v3 公告类型：replace-cross 摘要：大语言模型智能体（LLM-agents）正被越来越多地用于加速科学研究的进展。然而，一个持续存在的瓶颈是数据访问：智能体不仅缺乏现成的检索工具，还必须处理互联网上以人为中心的非结构化数据，例如HTML网页和PDF文件，这导致了过度的token消耗、工作效率受限以及脆弱的证据查找。这一差距促使了“智能体数据接口”的开发，其旨在使智能体能够以更有效、高效且具成本意识的方式访问和利用科学文献。在本文中，我们介绍了DeepXiv-SDK，它为科学文献提供了一个三层智能体数据接口。1）数据层，将非结构化的、以人为中心的数据转换为JSON格式的规范化结构化表示，提高了数据的可用性并实现了数据的渐进式可访问性。2）服务层……

    arXiv:2603.00084v3 Announce Type: replace-cross  Abstract: LLM-agents are increasingly used to accelerate the progress of scientific research. Yet a persistent bottleneck is data access: agents not only lack readily available tools for retrieval, but also have to work with unstrcutured, human-centric data on the Internet, such as HTML web-pages and PDF files, leading to excessive token consumption, limit working efficiency, and brittle evidence look-up. This gap motivates the development of \textit{an agentic data interface}, which is designed to enable agents to access and utilize scientific literature in a more effective, efficient, and cost-aware manner.   In this paper, we introduce DeepXiv-SDK, which offers a three-layer agentic data interface for scientific literature. 1) Data Layer, which transforms unstructured, human-centric data into normalized and structured representations in JSON format, improving data usability and enabling progressive accessibility of the data. 2) Servic
    
[^43]: MERGE：面向大规模流式推荐的下一代物品索引范式

    MERGE: Next-Generation Item Indexing Paradigm for Large-Scale Streaming Recommendation

    [https://arxiv.org/abs/2601.20199](https://arxiv.org/abs/2601.20199)

    提出了MERGE这一下一代物品索引范式，通过从头自适应构建聚类、动态监控聚类占用并由细到粗合并形成层次化索引结构，有效解决了现有向量量化方法在工业流式推荐中面对高度偏斜、非平稳物品分布时分配精度差和聚类不均衡的问题。

    

    物品索引将大规模物品语料库映射为紧凑的离散表示，对于判别式和生成式推荐系统都至关重要，然而现有的基于向量量化（VQ）的方法难以应对工业流式推荐系统中常见的高度偏斜且非平稳的物品分布，导致分配精度差、聚类占用不均衡以及聚类分离不足等问题。为应对这些挑战，我们提出了MERGE，这是一种下一代物品索引范式，它能够从头自适应地构建聚类，动态监控聚类占用情况，并通过由细到粗的合并形成层次化索引结构。大量实验表明，与现有索引方法相比，MERGE显著提升了分配精度、聚类均匀性和聚类分离度，同时在线A/B测试显示关键业务指标取得了显著增长，凸显了其潜力。

    arXiv:2601.20199v3 Announce Type: replace  Abstract: Item indexing, which maps a large corpus of items into compact discrete representations, is critical for both discriminative and generative recommender systems, yet existing Vector Quantization (VQ)-based approaches struggle with the highly skewed and non-stationary item distributions common in industrial streaming recommenders, leading to poor assignment accuracy, imbalanced cluster occupancy, and insufficient cluster separation. To address these challenges, we propose MERGE, a next-generation item indexing paradigm that adaptively constructs clusters from scratch, dynamically monitors cluster occupancy, and forms hierarchical index structures via fine-to-coarse merging. Extensive experiments demonstrate that MERGE significantly improves assignment accuracy, cluster uniformity, and cluster separation compared with existing indexing methods, while online A/B tests show substantial gains in key business metrics, highlighting its poten
    
[^44]: 分隔先于极化：推荐策略如何塑造回音室的形成路径

    Segregation Before Polarization: How Recommendation Strategies Shape Echo Chamber Pathways

    [https://arxiv.org/abs/2601.16457](https://arxiv.org/abs/2601.16457)

    该研究在一个扩展的动态有界信任模型中比较基于观点与基于网络结构的推荐算法，发现基于观点的推荐更倾向于“先分隔后极化”的回音室形成路径，使个体更早陷入孤立，而转发机制虽能扩大内容传播范围却使回音室更加牢固。

    

    社交媒体平台通过用户偏好与推荐系统之间的反馈循环促成回音室的形成。尽管算法同质化已被广泛研究，但与基于链接的内容推荐相比，基于内容的推荐如何塑造回音室形成的路径仍不清楚。我们在一个扩展的动态有界信任模型中比较了理想化的基于观点和基于结构的推荐算法，分别依据观点接近度和网络接近度来选择和推荐内容。在名义上平衡的影响力和重连条件下，基于观点的推荐相比基于结构的推荐更倾向于“先分隔后极化”路径。沿着该路径，个体会更早地陷入孤立。在大多数包含转发和保留发帖历史的设置中，集体回音室的形成更为缓慢，但最终更为牢固。此外，转发使内容在关注链接之外流通，然而转发与更多的……（摘要原文在此处被截断）

    arXiv:2601.16457v3 Announce Type: replace-cross  Abstract: Social media platforms facilitate echo chambers through feedback loops between user preferences and recommendation systems. While algorithmic homogeneity is well-studied, how content-based recommendation shapes the pathways of echo chamber formation compared to link-based content recommendation remains unclear. We compare idealized opinion- and structure-based algorithms in an extended dynamic Bounded Confidence Model, selecting and recommending content by opinion and network proximity, respectively. At nominally balanced influence and rewiring, opinion-based recommendation favors segregation-before-polarization (SbP) relative to structure-based recommendation. Along SbP, individuals become isolated earlier. For most settings with reposting and retained posting histories, collective echo chambers develop more slowly but become stronger. Furthermore, reposting circulates content beyond follow links yet is associated with more pe
    
[^45]: VeriTaS：首个面向多模态自动事实核查的动态基准测试

    VeriTaS: The First Dynamic Benchmark for Multimodal Automated Fact-Checking

    [https://arxiv.org/abs/2601.08611](https://arxiv.org/abs/2601.08611)

    VeriTaS 是首个面向多模态自动事实核查的动态基准测试，通过完全自动化的七阶段流程每季度更新来自 54 种语言的文本与视听声明，从而避免静态基准的数据泄露问题，持续可靠地评估自动事实核查系统的真实能力。

    

    arXiv:2601.08611v3 公告类型：replace-cross 摘要：网络虚假信息规模的不断增长，迫切需要自动事实核查技术。然而，现有用于评估自动事实核查系统的基准测试在任务范围、模态、领域、语言多样性、真实感或虚假信息类型的覆盖面上普遍存在局限。关键问题在于，这些基准测试是静态的，因此当其中的声明进入大语言模型的预训练语料库后，会出现数据泄露问题。其结果是，基准测试的性能不再能够可靠地反映核查声明的真实能力。我们提出了已验证论题与声明基准，这是首个面向多模态自动事实核查的动态基准测试，旨在基础模型持续大规模预训练的背景下保持稳健性。VeriTaS 目前包含来自 54 种语言、104 家专业事实核查组织的 25,000 条真实世界声明，涵盖文本和视听内容。声明通过一个完全自动化的七阶段流程每季度添加，该流程对声明进行规范化处理……

    arXiv:2601.08611v3 Announce Type: replace-cross  Abstract: The growing scale of online misinformation urgently demands Automated Fact-Checking (AFC). Existing benchmarks for evaluating AFC systems, however, are largely limited in terms of task scope, modalities, domain, language diversity, realism, or coverage of misinformation types. Critically, they are static, thus subject to data leakage as their claims enter the pretraining corpora of LLMs. As a result, benchmark performance no longer reliably reflects the actual ability to verify claims. We introduce Verified Theses and Statements (VeriTaS), the first dynamic benchmark for multimodal AFC, designed to remain robust under ongoing large-scale pretraining of foundation models. VeriTaS currently comprises 25,000 real-world claims from 104 professional fact-checking organizations across 54 languages, covering textual and audiovisual content. Claims are added quarterly via a fully automated seven-stage pipeline that normalizes claim for
    
[^46]: MemoBrain：作为智能体推理之“执行大脑”的记忆模型

    MemoBrain: Executive Memory as an Agentic Brain for Reasoning

    [https://arxiv.org/abs/2601.08079](https://arxiv.org/abs/2601.08079)

    MemoBrain提出了一种面向工具增强智能体的执行记忆模型，通过在推理步骤上构建依赖感知的记忆，主动剪除无效步骤、折叠已完成的子轨迹并动态管理工作上下文，从而在长时程推理中维持逻辑连贯性与任务对齐。

    

    工具增强智能体框架中的复杂推理本质上是长时程的，这会导致推理轨迹和瞬态工具产物不断累积，从而给大型语言模型有限的工作上下文带来压力。在缺乏显式记忆机制的情况下，这种累积会破坏逻辑连续性并削弱任务对齐。这使得记忆不再仅仅是一个辅助性的效率问题，而是维持长时程连贯、目标导向推理的核心组件。我们提出了MemoBrain，一种面向工具增强智能体的执行记忆模型，它在推理步骤之上构建具有依赖感知能力的记忆，捕捉关键的中间状态及其逻辑关系。MemoBrain作为与推理智能体协同工作的“副驾驶”，在不阻塞执行的情况下组织推理进展，并主动管理工作上下文。具体而言，它剪除无效步骤、折叠已完成的子轨迹，并保留紧凑的（摘要在此处截断）

    arXiv:2601.08079v2 Announce Type: replace  Abstract: Complex reasoning in tool-augmented agent frameworks is inherently long-horizon, causing reasoning traces and transient tool artifacts to accumulate and strain the bounded working context of large language models. Without explicit memory mechanisms, such accumulation disrupts logical continuity and undermines task alignment. This positions memory not as an auxiliary efficiency concern, but as a core component for sustaining coherent, goal-directed reasoning over long horizons.   We propose MemoBrain, an executive memory model for tool-augmented agents that constructs a dependency-aware memory over reasoning steps, capturing salient intermediate states and their logical relations. Operating as a co-pilot alongside the reasoning agent, MemoBrain organizes reasoning progress without blocking execution and actively manages the working context. Specifically, it prunes invalid steps, folds completed sub-trajectories, and preserves a compac
    
[^47]: 面向生成式推荐的双层优化：连接分词与生成

    Bi-Level Optimization for Generative Recommendation: Bridging Tokenization and Generation

    [https://arxiv.org/abs/2510.21242](https://arxiv.org/abs/2510.21242)

    提出了BLOGER框架，通过双层优化在统一过程中显式建模分词器与推荐器之间的相互依赖，解决了生成式推荐中因分词器缺乏推荐目标直接指导而导致的标识符次优问题。

    

    生成式推荐正作为一种变革性范式兴起，它通过直接生成推荐物品，而非依赖匹配来工作。构建这样的系统通常涉及两个关键组件：(1) 优化分词器以获得合适的物品标识符，以及 (2) 基于这些标识符训练推荐器。现有方法往往将这两个组件分开处理——要么顺序进行，要么交替进行——忽视了它们之间的相互依赖性。这种分离可能导致错位：分词器在训练时缺乏来自推荐目标的直接指导，可能产生次优的标识符，从而降低推荐性能。为解决这一问题，我们提出了BLOGER（Bi-Level Optimization for GEnerative Recommendation），一个面向生成式推荐的双层优化框架，它在统一的优化过程中显式建模分词器与推荐器之间的相互依赖性。下层使用…（摘要在此处被截断）

    arXiv:2510.21242v3 Announce Type: replace  Abstract: Generative recommendation is emerging as a transformative paradigm by directly generating recommended items, rather than relying on matching. Building such a system typically involves two key components: (1) optimizing the tokenizer to derive suitable item identifiers, and (2) training the recommender based on those identifiers. Existing approaches often treat these components separately--either sequentially or in alternation--overlooking their interdependence. This separation can lead to misalignment: the tokenizer is trained without direct guidance from the recommendation objective, potentially yielding suboptimal identifiers that degrade recommendation performance.   To address this, we propose BLOGER, a Bi-Level Optimization for GEnerative Recommendation framework, which explicitly models the interdependence between the tokenizer and the recommender in a unified optimization process. The lower level trains the recommender using t
    
[^48]: 用于序列推荐的布朗桥扩散模型

    Brownian Bridge Diffusion for Sequential Recommendation

    [https://arxiv.org/abs/2507.06121](https://arxiv.org/abs/2507.06121)

    提出一种用于序列推荐的布朗桥扩散模型，通过以偏好为中心的桥接设计实现“物品↔历史”的直接转换，避免了传统扩散方法中“物品↔噪声”范式带来的额外噪声重建负担，从而更好地捕捉用户偏好结构。

    

    扩散模型以其通过迭代加噪和去噪过程获得的强大生成能力而闻名，近来已成为序列推荐领域一种有前景的范式。为了融合用户历史以实现个性化，现有方法通常遵循受文本引导图像生成启发的“历史引导去噪”范式，其中目标物品表示是从以用户历史交互为条件的高斯噪声中重建得到的。然而，这种设计从根本上仍锚定于“物品↔噪声”的公式化框架，引入了额外的噪声重建负担，可能分散模型对捕捉用户特定偏好结构的注意力。受此局限的启发，我们从以偏好为中心的视角重新审视基于扩散的序列推荐，并采用一种偏好桥接设计，使模型能够实现直接的“物品↔历史”转换，而不是……

    arXiv:2507.06121v3 Announce Type: replace  Abstract: Diffusion models, known for their strong generative capability derived from iterative noising and denoising processes, have recently emerged as a promising paradigm for sequential recommendation. To incorporate user history for personalization, existing methods typically follow a history-guided denoising paradigm inspired by text-guided image generation, where target item representations are reconstructed from Gaussian noise conditioned on user historical interactions. However, this design remains fundamentally anchored to an "item $\leftrightarrow$ noise" formulation, introducing an additional noise-reconstruction burden that may distract the model from capturing user-specific preference structures. Motivated by this limitation, we revisit diffusion-based sequential recommendation from a preference-centric perspective and adopt a preference bridging design that enables a direct "item $\leftrightarrow$ history" transition instead of 
    
[^49]: 深度排序系统中预测的无约束单调校准

    Unconstrained Monotonic Calibration of Predictions in Deep Ranking Systems

    [https://arxiv.org/abs/2504.14243](https://arxiv.org/abs/2504.14243)

    该论文提出使用无约束单调神经网络（UMNN）作为校准器来校准深度排序系统的预测值，相比传统的固定形式变换函数（如分段线性函数），具有更强的表达能力和灵活性。

    

    排序模型主要关注建模预测值之间的相对顺序，而往往忽视了预测绝对值准确性的重要性。然而，准确的绝对值对于某些下游任务而言至关重要，这就需要对原始预测进行校准。为了解决这一问题，现有的校准方法通常采用具有保序性质的预定义变换函数来调整原始预测。遗憾的是，这些函数往往遵循固定形式，例如分段线性函数，其表达能力和灵活性有限，从而限制了它们在复杂校准场景中的有效性。为了缓解这一问题，我们提出使用无约束单调神经网络（UMNN）来实现校准器，它能够以强大的建模能力学习任意的单调函数。这种方法显著放松了对校准器的约束……

    arXiv:2504.14243v2 Announce Type: replace  Abstract: Ranking models primarily focus on modeling the relative order of predictions while often neglecting the significance of the accuracy of their absolute values. However, accurate absolute values are essential for certain downstream tasks, necessitating the calibration of the original predictions. To address this, existing calibration approaches typically employ predefined transformation functions with order-preserving properties to adjust the original predictions. Unfortunately, these functions often adhere to fixed forms, such as piece-wise linear functions, which exhibit limited expressiveness and flexibility, thereby constraining their effectiveness in complex calibration scenarios. To mitigate this issue, we propose implementing a calibrator using an Unconstrained Monotonic Neural Network (UMNN), which can learn arbitrary monotonic functions with great modeling power. This approach significantly relaxes the constraints on the calib
    
[^50]: GradCraft：通过整体梯度雕琢提升多任务推荐系统

    GradCraft: Elevating Multi-task Recommendations through Holistic Gradient Crafting

    [https://arxiv.org/abs/2407.19682](https://arxiv.org/abs/2407.19682)

    提出GradCraft方法，通过动态调整梯度幅度实现幅度平衡，并利用投影技术同时兼顾所有冲突任务以全局解决梯度方向冲突，从而提升多任务推荐系统的性能。

    

    推荐系统需要同时优化多个目标以准确建模用户兴趣，因此必须应用多任务学习方法。然而，现有的推荐领域多任务学习方法忽略了推荐场景的特定特征，无法实现合理的梯度平衡。为应对这一挑战，我们将多任务学习的目标设定为达到合适的梯度幅度平衡和全局方向平衡，并据此提出了一种名为GradCraft的创新方法。GradCraft动态调整梯度幅度使其与最大梯度范数对齐，从而减轻梯度幅度对后续操作的干扰。随后，该方法在同时考虑所有冲突任务的情况下采用投影技术消除方向上的梯度冲突，并从理论上保证全局性地解决方向冲突问题。

    arXiv:2407.19682v3 Announce Type: replace  Abstract: Recommender systems require the simultaneous optimization of multiple objectives to accurately model user interests, necessitating the application of multi-task learning methods. However, existing multi-task learning methods in recommendations overlook the specific characteristics of recommendation scenarios, falling short in achieving proper gradient balance. To address this challenge, we set the target of multi-task learning as attaining the appropriate magnitude balance and the global direction balance, and propose an innovative methodology named GradCraft in response. GradCraft dynamically adjusts gradient magnitudes to align with the maximum gradient norm, mitigating interference from gradient magnitudes for subsequent manipulation. It then employs projections to eliminate gradient conflicts in directions while considering all conflicting tasks simultaneously, theoretically guaranteeing the global resolution of direction conflic
    
[^51]: LabelCraft：通过自动化标签构建赋能短视频推荐

    LabelCraft: Empowering Short Video Recommendations with Automated Label Crafting

    [https://arxiv.org/abs/2312.10947](https://arxiv.org/abs/2312.10947)

    LabelCraft是一种自动化标签生成方法，它将标签构建视为推荐模型优化之上的更高层次优化问题，并利用可训练的标签模型与元学习技术解决双层优化难题，从而为短视频推荐自动生成更可靠的用户反馈标签，显式优化平台关键运营指标。

    

    短视频推荐常常因用户反馈质量的问题而面临局限，这些反馈可能无法准确反映用户的真实兴趣。为了应对这一挑战，一项新的任务应运而生：从原始反馈中生成更可靠的标签。现有的标签生成方法依赖于人工规则，需要大量的人力投入，且可能与平台的预期目标不一致。为了突破这些限制，我们提出了LabelCraft，这是一种新颖的自动化标签生成方法，能够显式地优化平台成功所需的关键运营指标。通过将标签生成公式化为推荐模型优化之上的更高层次优化问题，LabelCraft引入了一个可训练的标签模型来实现自动化标签机制建模。借助元学习技术，LabelCraft有效解决了推荐模型与标签模型带来的双层优化难题，实现了自动化标签的...

    arXiv:2312.10947v3 Announce Type: replace  Abstract: Short video recommendations often face limitations due to the quality of user feedback, which may not accurately depict user interests. To tackle this challenge, a new task has emerged: generating more dependable labels from original feedback. Existing label generation methods rely on manual rules, demanding substantial human effort and potentially misaligning with the desired objectives of the platform. To transcend these constraints, we introduce LabelCraft, a novel automated label generation method explicitly optimizing pivotal operational metrics for platform success. By formulating label generation as a higher-level optimization problem above recommender model optimization, LabelCraft introduces a trainable labeling model for automatic label mechanism modeling. Through meta-learning techniques, LabelCraft effectively addresses the bi-level optimization hurdle posed by the recommender and labeling models, enabling the automatic a
    
[^52]: 基于影响函数的推荐遗忘（推荐卸载）

    Recommendation Unlearning via Influence Function

    [https://arxiv.org/abs/2307.02147](https://arxiv.org/abs/2307.02147)

    本文提出基于影响函数的推荐遗忘框架IFRU，通过估计待删除数据对模型的影响，无需重训练即可高效更新模型，实现完整、高效且无害的推荐遗忘。

    

    推荐遗忘（Recommendation Unlearning）是一项新兴任务，旨在满足用户从已训练好的推荐模型中删除不可用数据（例如某些历史行为）的需求。现有方法通过在移除不可用数据后对模型进行完全或部分重训练来处理遗忘请求。然而，这些方法并不实用：完全重训练的计算成本过高，而部分训练则很可能造成性能损失。鉴于此，理想的推荐遗忘方法应以更高效的方式获得与完全重训练相近的模型，即实现完整、高效且无害的遗忘。在这项工作中，我们提出了一种新的基于影响函数的推荐遗忘框架（IFRU），该框架利用影响函数估计不可用数据对模型的影响，从而无需重新训练即可高效地更新模型。鉴于近期推荐模型使用历史数据进行（此处摘要不完整，原文在输入时被截断）

    arXiv:2307.02147v5 Announce Type: replace  Abstract: Recommendation unlearning is an emerging task to serve users for erasing unusable data (e.g., some historical behaviors) from a well-trained recommender model. Existing methods process unlearning requests by fully or partially retraining the model after removing the unusable data. However, these methods are impractical due to the high computation cost of full retraining and the highly possible performance damage of partial training. In this light, a desired recommendation unlearning method should obtain a similar model as full retraining in a more efficient manner, i.e., achieving complete, efficient and harmless unlearning.   In this work, we propose a new Influence Function-based Recommendation Unlearning (IFRU) framework, which efficiently updates the model without retraining by estimating the influence of the unusable data on the model via the influence function. In the light that recent recommender models use historical data for
    
[^53]: 利用观看时间反馈进行短视频推荐：一种因果标记框架

    Leveraging Watch-time Feedback for Short-Video Recommendations: A Causal Labeling Framework. (arXiv:2306.17426v1 [cs.IR])

    [http://arxiv.org/abs/2306.17426](http://arxiv.org/abs/2306.17426)

    该论文提出了一种因果标记框架，利用观看时间反馈进行短视频推荐。通过构建多个语义的标签，并使用分位数来提取观看时间的信息，使模型学习更加容易，同时减少偏见对推荐结果的影响。

    

    随着短视频应用的普及，短视频推荐的重要性大大增加。与其他推荐场景不同，短视频推荐系统大量依赖于观看时间的反馈。现有方法简单地将观看时间视为直接标签，未能充分利用其广泛的语义并引入偏见，从而限制了基于观看时间建模用户兴趣的潜力。为了克服这一挑战，我们提出了一个名为去偏多语义提取标记（DML）的框架。DML利用观看时间分布得出的分位数构建包含各种语义的标签，优先考虑相对顺序而不是绝对标签值。这种方法便于模型学习，同时符合推荐的排序目标。此外，我们引入了受因果调整启发的方法来优化标签定义，从而减少偏见对推荐结果的影响。

    With the proliferation of short video applications, the significance of short video recommendations has vastly increased. Unlike other recommendation scenarios, short video recommendation systems heavily rely on feedback from watch time. Existing approaches simply treat watch time as a direct label, failing to effectively harness its extensive semantics and introduce bias, thereby limiting the potential for modeling user interests based on watch time. To overcome this challenge, we propose a framework named Debiasied Multiple-semantics-extracting Labeling (DML). DML constructs labels that encompass various semantics by utilizing quantiles derived from the distribution of watch time, prioritizing relative order rather than absolute label values. This approach facilitates easier model learning while aligning with the ranking objective of recommendations. Furthermore, we introduce a method inspired by causal adjustment to refine label definitions, thereby reducing the impact of bias on th
    

