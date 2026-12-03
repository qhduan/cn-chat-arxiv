# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [FlashRetrieve: Ultrafast and High-Throughput Sparse Retrieval using GPU Acceleration](https://arxiv.org/abs/2612.04332) | FlashRetrieve通过动态块最大剪枝、共享内存分数累加和跨工作线程共享的全局top-k阈值三项技术，首次实现了基于GPU的超高速精确top-k稀疏检索，在MS MARCO上达到每查询39微秒（比最强精确基线快14倍）和近15万查询/秒的吞吐量。 |
| [^2] | [Rebalance to Retrieve: Closed-Loop Semantic Supplementation for Image-Text Matching](https://arxiv.org/abs/2612.04324) | 该论文提出受杠杆启发的覆盖平衡估计器来量化图文之间的语义覆盖不平衡，并通过闭环守护控制器对弱势模态进行语义补充，从而提升图文匹配性能。 |
| [^3] | [Multi-Task Post-Training of Small Language Models for Industrial Job-Person Matching: From SFT Cold-Start to Reinforcement Learning](https://arxiv.org/abs/2612.04106) | 该论文提出基于Qwen3-4B的能力阶梯式多任务两阶段后训练方法（SFT冷启动加基于GSPO的强化学习），以单一小模型的无CoT推理满足工业级人岗匹配在延迟与成本上的双重约束。 |
| [^4] | [Improving Sequential Recommendation through Reinforced Serendipitous Guidance from LLMs](https://arxiv.org/abs/2612.03849) | 提出RESELL框架，通过教师LLM进行意外性意图推理，再以强化学习将能力蒸馏到学生LLM中，实现低延迟的意外性引导，从而改进序列推荐并缓解过滤气泡问题。 |
| [^5] | [REAL: A Rubric- and Evidence-driven Agentic Labeling Framework for Search Relevance](https://arxiv.org/abs/2612.03806) | 提出了REAL框架，通过将证据收集、相关性判断、审查和评分标准更新整合为多智能体协作系统，实现高质量、低成本的搜索相关性自动标注。 |
| [^6] | [An Approach to the External Auditing of Query Fan-Out: Derived Queries, Sources, and Observability in Web-Search-Enabled LLM APIs](https://arxiv.org/abs/2612.03698) | 本文提出一套基于七个原则的外部审计方法，通过公开API系统性地审计网络搜索增强型LLM的查询扇出行为，发现模型派生的查询与用户原始查询几乎不一致（匹配率仅9%，OpenAI系统中为0）。 |
| [^7] | [Asymmetric Query and Static Gallery Calibration for Frozen Composed Image Retrieval](https://arxiv.org/abs/2612.03666) | 该论文提出RGCC两阶段校准框架，通过低秩查询残差校准查询端、并将离线学习的校正折叠进静态图库向量，在保持原生静态索引的前提下显著提升冻结组合图像检索性能。 |
| [^8] | [Web-to-Table: A Comparison of RAG Pipelines for Web-based Table Completion](https://arxiv.org/abs/2612.03623) | 该论文提出了Web-to-Table评估框架和W2T-Bench基准，通过统一实体匹配、证据提取和数据融合环节，系统比较了逐值、逐记录和自适应三种检索策略在基于实时网络表格补全任务中的表现差异。 |
| [^9] | [ENCORE: Private Retrieval Beyond Vector Similarity](https://arxiv.org/abs/2612.03596) | ENCORE是一种两阶段隐私检索协议，通过量化嵌入向量筛选候选结果并用交叉编码器重排序，大幅超越了现有仅基于向量相似度的隐私检索方法的检索质量。 |
| [^10] | [An artist ranking system based on social media mining](https://arxiv.org/abs/2612.03582) | 本文首次将社交媒体挖掘应用于艺术市场，提出将艺术家视为品牌，通过挖掘推特上提及艺术家姓名的帖子来测量品牌资产与知名度，从而构建艺术家排名系统。 |
| [^11] | [Cross-modal Image Recommendation for News Articles by Multimodal Foundation Models-based Retrieval-Reranking](https://arxiv.org/abs/2612.03476) | 该论文针对新闻文章图像推荐任务，提出了一种基于视觉语言模型和多模态大语言模型等基础模型、并结合多层次文本粒度的检索-重排序方法。 |
| [^12] | [Hypergraph Reasoning and Clustering-based Aspect Enhancement for Explainable Recommendation](https://arxiv.org/abs/2612.03416) | 提出H-CLARE框架，通过构建用户-物品-方面超图并结合双阶段注意力机制与多尺度聚类感知表示学习，捕捉用户、物品与方面间的高阶异构依赖，同时提升可解释推荐的解释性与可扩展性。 |
| [^13] | [Hierarchical Conditional Transition Memory for Generative Recommendation](https://arxiv.org/abs/2612.03251) | 提出层级条件转移记忆（HCTM），通过将生成式推荐解耦为检索增强的转移查找与上下文相关的偏好推理，显式利用可复用的语义标记转移结构来增强模型表征能力。 |
| [^14] | [Intent-guided Semantic Regularization for LLM-enhanced Sequential Recommendation](https://arxiv.org/abs/2612.03208) | 提出IntReg方法，利用自然语言用户意图作为语义引导来正则化LLM增强的序列推荐模型训练，解决了LLM语义在训练中逐渐退化以及物品级表示无法捕获高层用户意图的问题。 |
| [^15] | [Detection-Driven CSI-AoI Effective Capacity Maximization for ISAC Systems Using FBC](https://arxiv.org/abs/2612.03042) | 本文提出了一种在有限块长编码下由目标检测概率驱动CSI信息年龄演化的ISAC系统有效容量最大化框架，显式刻画了检测失败导致的CSI跨块老化及信道失配对传输性能的影响。 |
| [^16] | [Refetch times of AI crawlers: a paired comparison with Googlebot](https://arxiv.org/abs/2612.02670) | 该研究首次通过Kaplan-Meier生存分析量化了AI爬虫重新抓取页面的时间，发现Googlebot约13天即可重新抓取一半页面，而AI搜索爬虫明显更慢（OpenAI需28天，Perplexity超过90天），训练爬虫的时间则因运营商而异。 |
| [^17] | [Generating Assignments for Domain-Specific Programming Languages with Retrieval-Augmented Generation](https://arxiv.org/abs/2612.02668) | 研究发现，检索增强生成（RAG）能帮助教师更快地为LLM训练数据中代表性不足的教学库（如BRIDGES）生成编程作业，同时减少所需迭代次数和幻觉率。 |
| [^18] | [ColPiPNN: Lifting Partition-Based Graph Construction for Scalable Multi-Vector Retrieval](https://arxiv.org/abs/2612.02602) | ColPiPNN 提出了一种原生多向量图索引，通过将词元嵌入划分为重叠分区并进行聚合，避免了构建与查询阶段昂贵的 Chamfer 文档级计算，从而实现比倒排索引更快、更可扩展的多向量检索。 |
| [^19] | [Select Sentences, Not Reasoning Chains: Efficient Evidence Completion via Selective Feedback Retrieval](https://arxiv.org/abs/2612.02064) | 论文提出选择性反馈检索（SFR），一种轻量级两遍框架，通过从首轮检索结果中选取关键句子并对查询向量做微小调整执行一次补充检索，高效补全多文档问答中缺失的桥接证据，避免了基于LLM的迭代搜索带来的高延迟。 |
| [^20] | [Weighted Intra-Text Coherence as a Measure of Topic Models' Interpretability](https://arxiv.org/abs/2612.01863) | 该论文提出了一种通过对训练文本中相邻词对的关联分数按主题后验概率加权平均来计算文本内一致性的新方法，以评估主题模型区分文档中不同主题对象的可解释性。 |
| [^21] | [Benchmarking Small Language Models for Legal Retrieval-Augmented Generation: Structural Validity, Citation Compliance, and Inference Efficiency](https://arxiv.org/abs/2612.01130) | 本研究在基于BM25检索与llama.cpp推理的本地法律RAG流水线中，对五个小型语言模型在结构有效性、引用合规性与推理效率方面进行了基准测试。 |
| [^22] | [ConTra: A Training Framework for Effective Contextual Retrieval via Prefix Generation](https://arxiv.org/abs/2611.34366) | ConTra提出了一种强化学习训练框架，通过训练轻量级前缀生成器为文档分块生成上下文前缀，使上下文同时服务于向量检索与文本重排序，并显著降低索引阶段的生成成本。 |
| [^23] | [EvoMemState: Evolving Memory State for Personal Agents](https://arxiv.org/abs/2611.03743) | EvoMemState 提出一种以状态为中心的记忆框架，用关系状态跟踪事实的时效、关联与冲突，用推理状态决定事实如何服务于当前请求，从而提升个人智能体长期记忆的个性化辅助能力。 |
| [^24] | [Same Trajectory, Different Knowledge: Information-State-Aware On-Policy Distillation for Search Agents](https://arxiv.org/abs/2611.01987) | 提出ISA-Distill方法，通过估计学生代理的事实可恢复性并从互补视角生成教师反馈，解决了在线策略蒸馏中教师与学生之间的信息状态不匹配问题，使教师反馈更契合学生的实际能力。 |
| [^25] | [Search When Needed, Proceed When Reliable: Metacognitive Reliability Supervision for Efficient Agentic Search](https://arxiv.org/abs/2610.41738) | 该论文提出元认知可靠性监督框架，通过评估LLM中间推理状态的可靠性来训练模型在需要时搜索、可靠时推进，从而实现更高效的智能体搜索。 |
| [^26] | [Bezier-Guided Adaptive Flow for Cross-domain Sequential Recommendation](https://arxiv.org/abs/2610.30825) | 提出BGAFlow，一个结合贝塞尔引导的状态自适应语义演化与用户级迁移控制的个性化跨域序列推荐框架，利用LLM推断的用户画像和基于兴趣重叠度的个性化迁移视界，实现对跨域知识迁移的精确调控。 |
| [^27] | [From Interests to Semantic IDs: Retrieval-Grounded Credit Assignment for Generative Recommendation](https://arxiv.org/abs/2609.29983) | 提出基于检索的查询归因方法，为每条推理轨迹分配可追溯的兴趣级信用，从而解决生成式推荐训练中稀疏精确匹配SID奖励导致的信用分配缺口问题。 |
| [^28] | [Learning Better Reasoning for Generative Recommendation with Semantic IDs](https://arxiv.org/abs/2609.29973) | 提出Evo-Rec三阶段框架，使生成式推荐系统能够筛选有效的推理轨迹并从自身生成中逐步学习更优的推理，从而避免低质量推理误导物品生成并提升推荐性能。 |
| [^29] | [Tie Handling Is Part of the Evaluation Protocol: An Order-Invariance Audit for Tie-Heavy Recommender Scores](https://arxiv.org/abs/2609.26977) | 该论文揭示了离线推荐评估中平局决胜规则被忽视的问题：仅改变平局处理方式（如从输入顺序改为哈希决胜）就会使NDCG@10从0.85骤降至0.17，因此平局处理应被视为评估协议的一部分，并提出了“行序不变性”作为评估器的重要审计标准。 |
| [^30] | [Forensic Paired Auditing of Multi-Hop Retrieval with Pair-ID](https://arxiv.org/abs/2608.08944) | 本文提出Pair-ID取证式配对审计方法，通过交叉对比证据添加与段落删除等干预手段审计多跳检索系统，发现不同诊断方式常产生分歧动作但对最终答案影响甚微，且引入验证器反而会显著降低精确匹配性能。 |
| [^31] | [Large language models for post-publication peer review: Evidence from expert recommendations and citation indicators](https://arxiv.org/abs/2604.16387) | 本研究以H1 Connect平台的专家推荐和引用指标为基准，构建粗粒度文章推荐与细粒度评分、分类及专家风格评论两类任务，系统评测了多种BERT变体、通用及推理型大语言模型在发表后同行评审中的表现，证明大语言模型有望支持发表后同行评审。 |
| [^32] | [MaRI: Accelerating Ranking Model Inference via Structural Re-parameterization in Large Scale Recommendation System](https://arxiv.org/abs/2602.23105) | MaRI是一种矩阵重参数化推理框架，通过消除特征融合矩阵乘法中冗余的用户侧计算，在不损失精度的情况下加速大规模推荐系统中排序模型的推理，为现有加速技术提供了无损的补充方案。 |
| [^33] | [Life-Bench: A Benchmark and Knowledge Graph Framework for Multimodal Personalization Beyond Concept Recognition](https://arxiv.org/abs/2602.19001) | 本文提出了Life-Bench——一个包含11,800多个问答对、按概念识别、事件理解和聚合推理三个层次组织的合成多模态个性化基准测试，并配套提出个人知识图谱框架LifeGraph，通过结构化检索与按需访问源视觉证据，在事件理解和聚合推理任务上表现出显著优势。 |
| [^34] | [Semantic Tokens Beat IDs in Large Ranking Models: A Scaling Law Perspective](https://arxiv.org/abs/2601.22694) | 论文提出TRM框架，从缩放定律视角证明语义词元比物品/查询ID具有更大的扩展潜力，在稀疏存储减少72%的同时AUC提升0.85%，且随模型容量增大持续超越现有最先进模型。 |
| [^35] | [Understanding the Core: Generative Temporal-Hierarchical Behavior Modeling for Recommendation](https://arxiv.org/abs/2511.03155) | 提出GAMER框架，通过将用户-物品行为链整合到最深观测状态，在时序层次化行为序列上进行生成式预训练，在利用密集行为轨迹的同时优先建模稀疏但最关键的核心行为。 |

# 详细

[^1]: FlashRetrieve：基于GPU加速的超高速高吞吐量稀疏检索

    FlashRetrieve: Ultrafast and High-Throughput Sparse Retrieval using GPU Acceleration

    [https://arxiv.org/abs/2612.04332](https://arxiv.org/abs/2612.04332)

    FlashRetrieve通过动态块最大剪枝、共享内存分数累加和跨工作线程共享的全局top-k阈值三项技术，首次实现了基于GPU的超高速精确top-k稀疏检索，在MS MARCO上达到每查询39微秒（比最强精确基线快14倍）和近15万查询/秒的吞吐量。

    

    我们提出了FlashRetrieve，一个精确的top-k稀疏检索引擎，它将高效的查询处理技术适配到GPU上使用。FlashRetrieve结合了三项技术：(1)动态块最大剪枝、(2)共享内存分数累加以及(3)跨并行工作线程共享的全局top-k阈值。实验表明，它可以在单块消费级GPU上以每查询39微秒的速度对MS MARCO执行BM25检索（比最强的精确基线快14倍），并在批量处理查询时实现接近15万查询/秒的吞吐量。我们发现该系统还支持其他稀疏表示方法（包括SPLADE-v3，每查询78微秒），可在多种GPU架构和多GPU环境中运行，并能扩展到超出GPU可用内存的文档集合（在1.34亿篇MS MARCO v2文档上达到每查询64微秒，其中1.7GB的倒排文件被卸载到主机内存中）。总之，FlashRetrieve能够为最终用户提供更快的检索结果，应对海量查询需求。

    arXiv:2612.04332v1 Announce Type: new  Abstract: We introduce FlashRetrieve, an exact top-k sparse retrieval engine that adapts efficient query processing techniques for use on GPUs. FlashRetrieve combines (1) dynamic block-max pruning, (2) shared-memory score accumulation, and (3) a global top-k threshold shared across parallel workers. Experiments show that it can perform BM25 retrieval over MS MARCO at 39 {\mu}s/query on a single consumer-grade GPU (14x faster than the strongest exact baseline), achieving a throughput of nearly 150k queries/s when queries are batched. We find that it supports other sparse representations (including SPLADE-v3, at 78 {\mu}s/query), runs on a variety of GPU architectures and multi-GPU environments, and scales to collections that exceed available GPU memory (64 {\mu}s/query over 134M MS MARCO v2 passages, with 1.7 GB of postings offloaded to host memory). Altogether, FlashRetrieve provides faster retrieval results to end users, can handle the deluge of 
    
[^2]: 再平衡以检索：面向图文匹配的闭环语义补充

    Rebalance to Retrieve: Closed-Loop Semantic Supplementation for Image-Text Matching

    [https://arxiv.org/abs/2612.04324](https://arxiv.org/abs/2612.04324)

    该论文提出受杠杆启发的覆盖平衡估计器来量化图文之间的语义覆盖不平衡，并通过闭环守护控制器对弱势模态进行语义补充，从而提升图文匹配性能。

    

    图文匹配比较两个被默认为以相近粒度描述同一内容的表示，但它们通常并非如此：一条文本描述往往只点名少数概念，而其图像能提供多得多的信息，或者相反。我们将这一现象形式化为“语义覆盖不平衡”，并使其可测量。我们的覆盖平衡估计器将两种模态投影到同一个由动态语义原子构成的共享字典上，并将质量差距与内容差距相结合。我们用一种受杠杆启发的公式来实例化该平衡估计器：自身侧的显著性充当力臂，跨模态支持充当力，由此得到的统计量可被证明是对称的、近似尺度不变的、对词元复制严格不变，并且仅当两个覆盖分布完全重合时才等于一——这一性质是标量容量差距所不具备的。随后我们闭合这一循环：一个有界的守护控制器从仅用于训练的语料中为不足的模态进行补充……（摘要原文在此处截断）

    arXiv:2612.04324v1 Announce Type: cross  Abstract: Image-text matching compares two representations tacitly assumed to describe the same content at comparable granularity. They usually do not: a caption names a handful of concepts while its image affords many more, or the reverse. We formalise this as semantic coverage imbalance and make it measurable. Our Coverage-Balance Estimator projects both modalities onto one shared dictionary of dynamic semantic atoms and combines a mass gap with a content gap. We instantiate the balance estimator using a lever-inspired formulation in which own-side salience supplies the arm and cross-modal support supplies the force, yielding a statistic that is provably symmetric, approximately scale-invariant, exactly invariant to token duplication, and equal to one only when the two coverage profiles coincide, a property that scalar capacity gaps lack. We then close the loop: a bounded guarded controller supplements the deficient modality from a train-only 
    
[^3]: 面向工业场景人岗匹配的小语言模型多任务后训练：从SFT冷启动到强化学习

    Multi-Task Post-Training of Small Language Models for Industrial Job-Person Matching: From SFT Cold-Start to Reinforcement Learning

    [https://arxiv.org/abs/2612.04106](https://arxiv.org/abs/2612.04106)

    该论文提出基于Qwen3-4B的能力阶梯式多任务两阶段后训练方法（SFT冷启动加基于GSPO的强化学习），以单一小模型的无CoT推理满足工业级人岗匹配在延迟与成本上的双重约束。

    

    人岗匹配是招聘平台的核心组成部分。大语言模型（LLM）在语义判断方面表现更好，但在该场景中部署却很困难：在线流程对延迟和并发有严格限制，API调用和自托管推理成本随请求量增长，而长思维链（CoT）会同时加剧这两方面的问题。我们研究了两个场景及一条低成本路径：简历筛选必须在一分钟内给出判定，需用自托管模型替代按次计费的外部API；广告邀请排序必须在约十分钟内处理完所有JD-简历对，任何减速都会错失时间窗口。这些约束只剩下一个可行区域：使用单一的小模型且进行无CoT推理。我们基于Qwen3-4B，将JD维度抽取、维度级匹配和整体匹配组织成一个能力阶梯，采用独立样本和一条蒸馏流水线进行两阶段训练：先进行SFT冷启动，再进行基于GSPO的强化学习（RL）。在分层（数据上的实验结果……原文摘要在此处截断）

    arXiv:2612.04106v1 Announce Type: new  Abstract: Job-person matching is a core component of recruitment platforms. Large language models (LLMs) judge semantics better, yet deploying them here is difficult: online pipelines bound latency and concurrency, API and self-hosted inference costs scale with volume, and long chain-of-thought (CoT) tightens both. We study two scenarios and a low-cost path: resume screening must return a verdict in one minute, replacing a per-call external API with a self-hosted model; ad-invitation ranking must consume all JD-resume pairs in about ten minutes, so any slowdown misses the window. They leave one feasible region: a single small model with no-CoT inference.   We build on Qwen3-4B and organize JD dimension extraction, dimension-level matching, and overall matching into a capability ladder, with independent samples and one distillation pipeline for two-stage training: an SFT cold start followed by GSPO-based reinforcement learning (RL). On stratified e
    
[^4]: 通过大语言模型的强化式意外性引导改进序列推荐

    Improving Sequential Recommendation through Reinforced Serendipitous Guidance from LLMs

    [https://arxiv.org/abs/2612.03849](https://arxiv.org/abs/2612.03849)

    提出RESELL框架，通过教师LLM进行意外性意图推理，再以强化学习将能力蒸馏到学生LLM中，实现低延迟的意外性引导，从而改进序列推荐并缓解过滤气泡问题。

    

    意外性推荐旨在向用户引入意想不到却又有趣的物品，以拓宽用户兴趣，缓解过滤气泡问题并提升系统的长期收益。尽管近期研究已探索将大语言模型（LLM）用于意外性推荐，但现有方法仍存在以下不足：（1）由于LLM的高昂成本，无法在大规模物品集合上实现低延迟的探索；（2）无法有效地将意外性探索与协同信号的利用相结合。为解决上述局限，我们提出了RESELL，一种通过来自LLM的强化式意外性引导来改进序列推荐的新型框架。具体而言，RESELL首先利用一个教师LLM从历史交互中进行意外性意图推理；然后，基于推理轨迹并结合以意外物品召回为奖励的强化学习（RL）训练一个学生LLM；随后，该学生LLM作为……

    arXiv:2612.03849v1 Announce Type: new  Abstract: Serendipity recommendation aims to introduce unexpected yet interesting items to broaden user interests, mitigating filter bubbles and improving long-term system profits. While recent studies have explored Large Language Models (LLMs) for serendipitous recommendation, existing methods still fail to: (1) achieve low-latency exploration over a large scale of items due to the high cost of LLMs; and (2) effectively integrate serendipitous exploration with the exploitation of collaborative signals.   To address the above limitations, we propose RESELL, a novel framework to improve sequential recommendation via reinforced serendipitous guidance from LLMs. Specifically, RESELL first utilizes a teacher LLM to perform serendipitous intent reasoning from historical interactions. Then, a student LLM is trained upon the reasoning trajectories and reinforcement learning (RL) based on the recall of serendipitous items. The student LLM then serves as t
    
[^5]: REAL：一个基于评分标准与证据驱动的搜索相关性智能体标注框架

    REAL: A Rubric- and Evidence-driven Agentic Labeling Framework for Search Relevance

    [https://arxiv.org/abs/2612.03806](https://arxiv.org/abs/2612.03806)

    提出了REAL框架，通过将证据收集、相关性判断、审查和评分标准更新整合为多智能体协作系统，实现高质量、低成本的搜索相关性自动标注。

    

    高质量的标注对于工业搜索广告中相关性模型的训练至关重要，但大规模人工标注成本高昂，且存在标注者之间的分歧。尽管大语言模型（LLM）在相关性标注方面展现出潜力，但现有方法聚焦于单个阶段，缺乏对人工标注流程的整体建模与协同优化。我们提出了REAL，一个基于评分标准与证据驱动的智能体标注框架，它将证据收集、判断、审查和评分标准更新整合为一个协作系统。在证据收集与判断方面，Judge Agent（评判智能体）利用从Analyzer（分析器）获取的增强知识进行相关性判断。对于低置信度样本，Review Agent（审查智能体）通过选择性反事实验证来检验替代标签，从而重新评估初始判断。在评分标准更新方面，Feedback Agent（反馈智能体）通过诊断标注错误来识别错误模式……

    arXiv:2612.03806v1 Announce Type: new  Abstract: High-quality annotations are essential for training relevance models in industrial search advertising, but large-scale manual annotation is costly and subject to inter-annotator disagreement. Although large language models (LLMs) show promise for relevance annotation, existing methods focus on individual stages, lacking holistic modeling and coordinated optimization of the human annotation workflow.   We propose REAL, a Rubric- and Evidence-driven Agentic Labeling framework that integrates evidence gathering, judgment, review, and rubric updating into a collaborative system. For evidence gathering and judgment, Judge Agent uses augmented knowledge obtained from Analyzers to make relevance judgments. For low-confidence samples, Review Agent examines alternative labels through selective counterfactual verification to reassess the initial judgment. For rubric updating, Feedback Agent diagnoses annotation errors to identify error patterns an
    
[^6]: 查询扇出的外部审计方法：网络搜索增强型LLM API中的派生查询、来源与可观测性

    An Approach to the External Auditing of Query Fan-Out: Derived Queries, Sources, and Observability in Web-Search-Enabled LLM APIs

    [https://arxiv.org/abs/2612.03698](https://arxiv.org/abs/2612.03698)

    本文提出一套基于七个原则的外部审计方法，通过公开API系统性地审计网络搜索增强型LLM的查询扇出行为，发现模型派生的查询与用户原始查询几乎不一致（匹配率仅9%，OpenAI系统中为0）。

    

    当具备网络搜索能力的大语言模型（LLM）回答问题时，它通常并不会按照用户所写的内容进行搜索：它会自行决定是否搜索、编写自己的查询（即派生查询），并从其选择的来源中合成答案，这一过程被称为“查询扇出”。我们提出了一种通过提供商公开API对查询扇出进行外部审计的方法，该方法围绕七个原则组织：字面性、可观测性即数据、噪声底限、自我比较、校准、预先承诺和可追溯性。我们将其应用于GPT-5.6 Luna、Claude Sonnet 5.5、Gemini 3.6 Flash和DeepSeek V4 Flash，采用配对实验设计：选取Google 2025年巴西年度搜索中的12个主题、使用巴西葡萄牙语和英语的提示词、模拟巴西和美国两个用户来源，并对每个组合执行五次相同的运行（共960次API调用）。结果显示，在2,015个派生查询中仅有9%与字面查询匹配，而在OpenAI的系统中则没有任何匹配；仅有1%……

    arXiv:2612.03698v1 Announce Type: cross  Abstract: When a large language model (LLM) with web search answers a question, it usually does not search for what the user wrote: it decides whether to search, writes its own queries (derived queries), and synthesizes an answer from the sources it selects, a process known as query fan-out. We propose an approach for the external audit of query fan-out through providers' public APIs, organized around seven principles: literalness, observability as data, noise floor, self-comparison, calibration, pre-commitment, and traceability. We apply it to GPT-5.6 Luna, Claude Sonnet 5.5, Gemini 3.6 Flash, and DeepSeek V4 Flash in a paired design: 12 topics from Google's 2025 Year in Search for Brazil, prompts in Brazilian Portuguese and English, simulated user origin in Brazil and the United States, and five identical executions per combination (960 API calls). Only 9% of 2,015 derived queries match the literal query, and none do in OpenAI's system; only 1
    
[^7]: 冻结组合图像检索的非对称查询与静态图库校准

    Asymmetric Query and Static Gallery Calibration for Frozen Composed Image Retrieval

    [https://arxiv.org/abs/2612.03666](https://arxiv.org/abs/2612.03666)

    该论文提出RGCC两阶段校准框架，通过低秩查询残差校准查询端、并将离线学习的校正折叠进静态图库向量，在保持原生静态索引的前提下显著提升冻结组合图像检索性能。

    

    冻结组合图像检索（CIR）面临非对称的适配条件：查询端在请求时可以观察参考图像和修改文本，而图库向量必须保持静态以支持预索引搜索。我们提出了排序梯度互补校准（RGCC），这是一个有预算约束的两阶段框架，在保持原生静态索引的同时对检索两侧进行校准。查询-差分-文本校准（QDT）将组合查询、参考图像差分和文本线索融合为一个低秩查询残差，并受图库分数扰动预算的约束。在QDT冻结后，跨查询的列表级梯度按图像聚合，投影到其正交补空间并加以约束，形成可复用的回归目标。一个仅依赖图像的预测器学习这些目标，并将其校正离线地融合进原始维度的图库向量中。在任务适配的2.13B Qwen3-VL主干上，RGCC将CIRR测试集R@1提升1.12个百分点至54.73，FashionIQ验证集……（摘要在此处截断）

    arXiv:2612.03666v1 Announce Type: new  Abstract: Frozen composed image retrieval (CIR) presents asymmetric adaptation conditions: queries observe a reference image and modification text at request time, whereas gallery vectors must remain static for pre-indexed search. We introduce Ranking-Gradient Complementary Calibration (RGCC), a budgeted two-stage framework that calibrates both sides while preserving the native static index. Query-difference-text calibration (QDT) combines composed, reference-difference, and text cues into a low-rank query residual under a gallery score-perturbation budget. With QDT frozen, cross-query listwise gradients are aggregated per image, projected into its orthogonal complement, and bounded to form reusable regression targets. An image-only predictor learns these targets and folds its corrections offline into original-dimensional gallery vectors. On a task-adapted 2.13B Qwen3-VL host, RGCC improves CIRR test R@1 by 1.12 points to 54.73, FashionIQ validati
    
[^8]: Web-to-Table：基于网络的表格补全任务中RAG流水线的比较

    Web-to-Table: A Comparison of RAG Pipelines for Web-based Table Completion

    [https://arxiv.org/abs/2612.03623](https://arxiv.org/abs/2612.03623)

    该论文提出了Web-to-Table评估框架和W2T-Bench基准，通过统一实体匹配、证据提取和数据融合环节，系统比较了逐值、逐记录和自适应三种检索策略在基于实时网络表格补全任务中的表现差异。

    

    通过属性描述实体的表格是收集和比较信息的常见方式，但填充此类表格所需的数值往往分散在格式、时效性和可靠性各不相同的网页上。检索增强生成（RAG）可以从实时网络中填充表格单元格，并将每个数值链接到支持它的证据，然而目前尚不清楚该任务的检索应如何最佳组织。我们在Web-to-Table这一评估框架内比较了三种RAG流水线，该框架中所有流水线共享实体匹配、仅基于证据的信息提取和确定性数据融合，主要区别在于其检索策略。逐值流水线对每个单元格执行一次搜索，逐记录流水线对每个实体执行一次搜索，而自适应RAG流水线则在证据不足的地方执行额外搜索，其查询由语言模型生成。在W2T-Bench——一个新的包含1,200个单元格、涵盖产品、城市和（摘要截断）……的基准数据集上……

    arXiv:2612.03623v1 Announce Type: new  Abstract: Tables that describe entities by their attributes are a common way to collect and compare information, but the values needed to fill such tables are often spread over web pages that differ in format, recency and reliability. Retrieval-augmented generation (RAG) can fill table cells from the live web and link every value to the evidence that supports it, yet it is unclear how retrieval for this task is best organised. We compare three RAG pipelines within Web-to-Table, an evaluation framework in which all pipelines share entity matching, evidence-only extraction and deterministic data fusion, and differ mainly in their retrieval strategy. The value-wise pipeline searches once per cell, the record-wise pipeline once per entity, and the adaptive RAG pipeline performs additional searches, with queries written by the language model, wherever evidence remains insufficient. On W2T-Bench, a new benchmark of 1,200 cells on products, cities and at
    
[^9]: ENCORE：超越向量相似度的隐私检索

    ENCORE: Private Retrieval Beyond Vector Similarity

    [https://arxiv.org/abs/2612.03596](https://arxiv.org/abs/2612.03596)

    ENCORE是一种两阶段隐私检索协议，通过量化嵌入向量筛选候选结果并用交叉编码器重排序，大幅超越了现有仅基于向量相似度的隐私检索方法的检索质量。

    

    信息检索（IR）被广泛用于获取与查询相关的信息，而查询会暴露用户的使用意图；在检索增强生成（RAG）中，每个用户提示都会成为这样一个查询。隐私检索（PR）可以将查询对IR服务器隐藏，但迄今为止其检索质量代价巨大：使用相同的编码器，Tiptoe、PACMANN和PILLAR在七个文本语料库上仅达到非隐私穷举搜索nDCG@10的30-47%、54-77%和73-91%。这三者的最终排序都由向量相似度决定。相比之下，IR系统通常会添加第二阶段，使用更强的评分器（如交叉编码器）对候选结果进行重排序；但仅仅在现有PR协议上添加这样的阶段并不足够，因为其候选结果遗漏了太多相关文档。本文提出了ENCORE，一种两阶段的PR协议，它使用量化嵌入向量选择候选结果，并使用交叉编码器进行重排序；客户端……

    arXiv:2612.03596v1 Announce Type: cross  Abstract: Information retrieval (IR) is widely used to obtain information relevant to a query, and a query reveals what its user intends to do; in retrieval-augmented generation (RAG), every user prompt becomes such a query. Private retrieval (PR) hides the query from the IR server, but so far at a large cost in retrieval quality: with the same encoder, Tiptoe, PACMANN and PILLAR reach only 30-47%, 54-77% and 73-91% of the nDCG@10 of non-private exhaustive search on seven text corpora. All three decide their final order by vector similarity. IR systems, in contrast, generally add a second stage that reranks the candidates with a stronger scorer, such as a cross-encoder, and adding such a stage to an existing PR protocol is not enough, since its candidates miss too many relevant documents.   This paper presents ENCORE, a two-stage PR protocol that selects candidates with quantized embedding vectors and reranks them with a cross-encoder; the clien
    
[^10]: 基于社交媒体挖掘的艺术家排名系统

    An artist ranking system based on social media mining

    [https://arxiv.org/abs/2612.03582](https://arxiv.org/abs/2612.03582)

    本文首次将社交媒体挖掘应用于艺术市场，提出将艺术家视为品牌，通过挖掘推特上提及艺术家姓名的帖子来测量品牌资产与知名度，从而构建艺术家排名系统。

    

    目前，社交媒体用户几乎对一切事物都会发表自己的观点和感受。这种在线行为催生了大量应用，即利用社交媒体数据以类似民意调查或问卷调查的方式来测量公众舆论。本文将展示社交媒体挖掘在艺术市场中的一个应用。据我们所知，这是首次尝试通过挖掘社交媒体为艺术市场提取定量和定性数据。尽管此前已有关于分析和预测其他市场的研究，但这些方法无法直接应用于艺术市场。在我们提出的方法中，艺术家将被视为品牌，也就是说，我们将挖掘提及特定艺术家姓名的推特帖子，并尝试以类似品牌资产和品牌知名度的测量方式对艺术家进行排名。艺术市场的特殊性主要在主题相关的构建中加以考虑。

    arXiv:2612.03582v1 Announce Type: cross  Abstract: Currently users on social media post their opinion and feelings about almost everything. This online behavior has led to numerous applications where social media data are used to measure public opinion in a similar way as a poll or a survey. In this paper, we will present an application of social media mining for the art market. To the best of our knowledge, this will be the first attempt to mine social media to extract quantitative and qualitative data for the art market. Although there are previous works on analyzing and predicting other markets, these methodologies cannot be applied directly to the art market. In our proposed methodology, artists will be treated as brands. That is, we will mine Twitter posts that mention specific artists' names and attempt to rank artists in a similar manner as brand equity and awareness would be measured. The particularities of the art market are considered mainly in the construction of a topic-spe
    
[^11]: 基于多模态基础模型的检索-重排序方法实现新闻文章的跨模态图像推荐

    Cross-modal Image Recommendation for News Articles by Multimodal Foundation Models-based Retrieval-Reranking

    [https://arxiv.org/abs/2612.03476](https://arxiv.org/abs/2612.03476)

    该论文针对新闻文章图像推荐任务，提出了一种基于视觉语言模型和多模态大语言模型等基础模型、并结合多层次文本粒度的检索-重排序方法。

    

    为给定的新闻文章检索相关图像是一项具有挑战性的任务，可以被视为跨模态检索问题的一种特殊形式。本 notebook 论文介绍了我们在 MediaEval NewsImages 2025 基准测试任务中的解决方案。我们提出了一种基于多模态基础模型（如视觉语言模型 VLM 和多模态大语言模型）的检索-重排序解决方案，并利用了多个层次的文本粒度。我们报告了所提交方案的官方评测结果，以及我们在内部开展的用于评估方案效果的额外实验。

    arXiv:2612.03476v1 Announce Type: cross  Abstract: Retrieving relevant images for a given news article is challenging and can be considered a special version of the cross-modal retrieval problem. This notebook paper presents our solution for the MediaEval NewsImages 2025 benchmarking task. We propose a retrieval-reranking solution based on multimodal foundation models such as VLMs and multimodal LLMs, and utilizing multiple levels of textual granularity. We report the official results of our submitted runs and additional experiments we conducted internally to evaluate our runs.
    
[^12]: 基于超图推理与聚类的方面增强可解释推荐

    Hypergraph Reasoning and Clustering-based Aspect Enhancement for Explainable Recommendation

    [https://arxiv.org/abs/2612.03416](https://arxiv.org/abs/2612.03416)

    提出H-CLARE框架，通过构建用户-物品-方面超图并结合双阶段注意力机制与多尺度聚类感知表示学习，捕捉用户、物品与方面间的高阶异构依赖，同时提升可解释推荐的解释性与可扩展性。

    

    可解释推荐需要识别驱动用户偏好的方面级理由，然而现有的大多数方法依赖于浅层交互图或粗粒度嵌入，因此无法捕捉用户、物品和方面之间异构的高阶依赖关系。我们提出了H-CLARE，这是一个基于图的框架，它将超图推理与聚类感知表示学习相统一，以同时提升可解释性和可扩展性。H-CLARE构建了一个用户-物品-方面超图来建模三元语义关系，并采用双阶段注意力机制在节点与超边之间传播信息，从而生成富有表现力的方面级嵌入。为了缓解数据稀疏性和计算开销，多尺度聚类模块将用户和物品划分为语义连贯的簇，从而实现方面描述符的高效检索。检索到的簇级证据被整合到一个检索……（原文摘要在此处截断）

    arXiv:2612.03416v1 Announce Type: new  Abstract: Explainable recommendation requires identifying the aspect-level rationales that drive user preferences, yet most existing methods rely on shallow interaction graphs or coarse-grained embeddings and thus fail to capture heterogeneous, higher-order dependencies among users, items, and aspects. We present H-CLARE, a graph-based framework that unifies hypergraph reasoning with cluster-aware representation learning to improve both interpretability and scalability. H-CLARE constructs a user-item-aspect hypergraph to model triadic semantic relations and applies a dual-stage attention mechanism to propagate information between nodes and hyperedges, producing expressive aspect-level embeddings. To mitigate data sparsity and computational cost, a multi-scale clustering module groups users and items into semantically coherent clusters, enabling efficient retrieval of aspect descriptors. Retrieved cluster-level evidence is integrated into a retriev
    
[^13]: 面向生成式推荐的层级条件转移记忆

    Hierarchical Conditional Transition Memory for Generative Recommendation

    [https://arxiv.org/abs/2612.03251](https://arxiv.org/abs/2612.03251)

    提出层级条件转移记忆（HCTM），通过将生成式推荐解耦为检索增强的转移查找与上下文相关的偏好推理，显式利用可复用的语义标记转移结构来增强模型表征能力。

    

    基于语义ID（SID）的生成式推荐（GR）将每个物品表示为一个简短的语义标记序列。这些标记引入了双重角色依赖：细粒度的标记转移用于捕获跨实例共享的可复用结构，而下一物品的选择则需要对用户历史进行动态的上下文推理。标准的稠密Transformer在统一的计算中将这两种角色纠缠在一起，缺乏针对循环出现结构模式的显式检索路径。我们的实证研究表明，现有的GR模型未能充分利用这类可复用的转移，从而限制了其表征能力。为解决这一问题，我们提出层级条件转移记忆（HCTM），将生成过程解耦为检索增强的转移查找和依赖上下文的偏好推理。HCTM将编码器侧的物品内部标记记忆与解码器侧的前缀条件转移记忆相结合，融合……

    arXiv:2612.03251v1 Announce Type: new  Abstract: Generative recommendation (GR) with Semantic-ID (SID) represents each item as a short sequence of semantic tokens. These tokens introduce dual-role dependencies: fine-grained token transitions capture reusable structures shared across instances, whereas next-item selection demands dynamic contextual inference over user history. Standard dense Transformers entangle both roles within uniform computations, lacking an explicit retrieval pathway for recurrent structural patterns. Our empirical investigation reveals that existing GR models fail to fully exploit such reusable transitions, hindering their representational capacity. To address this, we propose Hierarchical Conditional Transition Memory (HCTM), which decouples generation into retrieval-augmented transition lookup and context-dependent preference inference. HCTM integrates an encoder-side Item-Internal Token Memory with a decoder-side Prefix-Conditioned Transition Memory, fusing re
    
[^14]: 面向LLM增强序列推荐的意图引导语义正则化

    Intent-guided Semantic Regularization for LLM-enhanced Sequential Recommendation

    [https://arxiv.org/abs/2612.03208](https://arxiv.org/abs/2612.03208)

    提出IntReg方法，利用自然语言用户意图作为语义引导来正则化LLM增强的序列推荐模型训练，解决了LLM语义在训练中逐渐退化以及物品级表示无法捕获高层用户意图的问题。

    

    大语言模型（LLM）增强的序列推荐（SR）利用丰富的物品语义来缓解长尾问题。一种突出的范式是“LLM作为提取器”，该方法使用LLM生成的表示来初始化序列推荐模型中的物品嵌入，在效率和性能上都带来了提升。然而，现有方法存在两个局限性：（i）LLM语义在行为驱动的训练过程中逐渐退化；（ii）物品级表示无法捕获跨物品和跨用户共享的更高层级的用户意图，而这种意图能够在稀疏交互场景下提供稳健的引导。为了解决这些局限性，我们提出了意图引导语义正则化，该方法利用自然语言形式的用户意图作为训练序列推荐模型时的语义引导。具体而言，IntReg首先构建一个领域特定的意图池，然后将每个用户序列表示为依赖于上下文的意图混合，从而得到语义分布……

    arXiv:2612.03208v1 Announce Type: new  Abstract: Large Language Model (LLM)-enhanced Sequential Recommendation (SR) leverages rich item semantics to alleviate the long-tail problem. A prominent paradigm, LLM-as-Extractor, initializes item embeddings in SR models with LLM-generated representations, offering both efficiency and performance gains. However, existing methods have two limitations: (i) LLM semantics gradually deteriorate during behavior-driven training, and (ii) item-level representations fail to capture higher-level user intents shared across items and users, which can provide robust guidance under sparse interactions. To address these limitations, we propose Intent-guided semantic Regularization (IntReg), which leverages natural-language user intents as semantic guidance in training SR models. Specifically, IntReg first constructs a domain-specific intent pool. Each user sequence is then represented as a context-dependent mixture of intents, yielding a semantic distribution
    
[^15]: 面向ISAC系统的检测驱动CSI-AoI有效容量最大化（基于有限块长编码FBC）

    Detection-Driven CSI-AoI Effective Capacity Maximization for ISAC Systems Using FBC

    [https://arxiv.org/abs/2612.03042](https://arxiv.org/abs/2612.03042)

    本文提出了一种在有限块长编码下由目标检测概率驱动CSI信息年龄演化的ISAC系统有效容量最大化框架，显式刻画了检测失败导致的CSI跨块老化及信道失配对传输性能的影响。

    

    通感一体化（ISAC）在统一框架内支持感知辅助的信道获取与数据传输，因此对时延和可靠性要求苛刻的业务极具吸引力。然而，现有的基于ISAC的服务质量（QoS）框架通常仅在单个传输块内刻画感知质量或信道状态信息（CSI）质量，未能显式跟踪CSI在跨传输块之间的持续性。在实际系统中，目标检测失败会阻碍CSI的更新，迫使后续传输依赖过时的信道知识，从而导致信道失配逐步加剧。为应对这一挑战，本文在有限块长编码（FBC）条件下提出了一种检测驱动的CSI信息年龄（CSI-AoI）有效容量框架。具体而言，该方法利用目标检测概率对CSI更新过程进行建模，并据此推导CSI-AoI的分布（原文摘要在此处截断）。

    arXiv:2612.03042v1 Announce Type: cross  Abstract: Integrated sensing and communication (ISAC) supports sensing-assisted channel acquisition and data transmission within a unified framework, making it attractive for latency- and reliability-critical services. However, existing ISAC-based quality of service (QoS) frameworks typically characterize sensing or channel-state-information (CSI) quality within individual transmission blocks, without explicitly tracking the cross-block persistence of CSI. In practical systems, unsuccessful target detection can prevent CSI refresh and force subsequent transmissions to rely on outdated channel knowledge, resulting in progressively increasing channel mismatch. To address this challenge, this paper develops a detection-driven CSI age-of-information (CSI-AoI) effective capacity framework under finite blocklength coding (FBC). Specifically, the target detection probability is used to model the CSI update process and derive the CSI-AoI distribution an
    
[^16]: AI爬虫的重新抓取时间：与Googlebot的配对比较

    Refetch times of AI crawlers: a paired comparison with Googlebot

    [https://arxiv.org/abs/2612.02670](https://arxiv.org/abs/2612.02670)

    该研究首次通过Kaplan-Meier生存分析量化了AI爬虫重新抓取页面的时间，发现Googlebot约13天即可重新抓取一半页面，而AI搜索爬虫明显更慢（OpenAI需28天，Perplexity超过90天），训练爬虫的时间则因运营商而异。

    

    AI答案引擎通过三种类型的爬虫来了解网络：训练爬虫为未来的模型收集页面，搜索爬虫保持引擎索引的最新状态，以及用户抓取器在用户提示触发时检索页面。当发布者更改了某个页面后，答案引擎只有在这些爬虫之一重新抓取该页面之后才能展示这一更改。以往的研究分析了请求次数和不同页面的数量，但尚无研究测量爬虫重新抓取一个页面所需的时间。在这项工作中，我们使用Kaplan-Meier生存分析测量了十个爬虫（包括八个AI爬虫）在Prerender客户网站上的重新抓取时间，并将其与相同月份、相同域名上的Googlebot进行比较。在典型客户的网站上，Googlebot在13天内就会重新抓取其一半的页面。AI搜索爬虫则较慢：OpenAI的爬虫需要28天，Perplexity的爬虫超过90天。训练爬虫则因运营商而异，从6天到（原文在此处截断）……

    arXiv:2612.02670v1 Announce Type: cross  Abstract: AI answer engines learn about the web through three types of crawlers: training crawlers collect pages for future models, search crawlers keep the engine's index up-to-date, and user fetchers retrieve a page when a user's prompt triggers it. When a publisher changes a page, an answer engine can show the change only after one of these crawlers fetches the page again. Previous works have analyzed request counts and distinct pages, but none have measured how long a crawler takes to refetch a page. In this work, we measure the refetch time of ten crawlers (including eight AI crawlers) on Prerender customer sites using a Kaplan-Meier survival analysis, and compare it with Googlebot on the same domains in the same months. Googlebot fetched half of its pages again within 13 days on a typical customer's site. AI search crawlers are slower: OpenAI's took 28 days and Perplexity's more than 90. Training crawlers differ by operator, from 6 days fo
    
[^17]: 使用检索增强生成为特定领域编程语言生成作业

    Generating Assignments for Domain-Specific Programming Languages with Retrieval-Augmented Generation

    [https://arxiv.org/abs/2612.02668](https://arxiv.org/abs/2612.02668)

    研究发现，检索增强生成（RAG）能帮助教师更快地为LLM训练数据中代表性不足的教学库（如BRIDGES）生成编程作业，同时减少所需迭代次数和幻觉率。

    

    大型语言模型（LLM）可以帮助教师快速起草编程作业，但要确保这些作业与课程目标、课程专用软件和编程模式完全一致却颇具挑战性，当教师使用教学库或 teaspoon 语言时尤其如此。我们研究了使用检索增强生成（RAG）技术，基于 BRIDGES（一个旨在支持数据结构可视化的研究工具包和 API）来生成作业。结果表明，RAG 既减少了生成可用作业所需的迭代次数，也降低了幻觉率，尽管某些幻觉依然存在。这些初步结果表明，RAG 可能有助于简化为 LLM 训练数据中代表性不足的库和语言创建作业的流程。

    arXiv:2612.02668v1 Announce Type: cross  Abstract: Large language models (LLMs) can help instructors quickly draft programming assignments, but it can be challenging to ensure that these assignments are fully aligned with course goals, course-specific software, and programming patterns. This is especially true when instructors use pedagogical libraries or teaspoon languages. We investigate the use of retrieval-augmented generation (RAG) to generate assignments based on BRIDGES, a research toolkit and API designed to support the visualization of data structures. Results show that RAG reduces both the iterations needed to produce functional assignments and the hallucination rate, although some hallucinations persist. These preliminary results suggest that RAG may help streamline assignment creation for libraries and languages that are not well represented in LLM training data.
    
[^18]: ColPiPNN：提升基于分区的图构建方法，实现可扩展的多向量检索

    ColPiPNN: Lifting Partition-Based Graph Construction for Scalable Multi-Vector Retrieval

    [https://arxiv.org/abs/2612.02602](https://arxiv.org/abs/2612.02602)

    ColPiPNN 提出了一种原生多向量图索引，通过将词元嵌入划分为重叠分区并进行聚合，避免了构建与查询阶段昂贵的 Chamfer 文档级计算，从而实现比倒排索引更快、更可扩展的多向量检索。

    

    诸如 ColBERT 之类的多向量模型将查询和文档表示为词元向量的集合，通过 Chamfer 相似度进行评分，并取得了出色的检索准确率。PLAID 和 WARP 等多向量检索系统依赖于词元级别的倒排索引（IVF）。相比之下，在单向量搜索中，邻近图是标准方案，因为它在对比 IVF 少得多的候选对象的情况下就能达到高召回率。这在 Chamfer 场景下尤为重要，因为每次 Chamfer 比较都需要对数千个词元对进行评分。然而，Vamana 风格的图构建在此场景下非常缓慢，因为每次插入节点时都需要使用代价高昂的 Chamfer 分数在部分图上进行搜索。在查询阶段，尽管朴素图搜索的评分文档数量远少于 IVF，但在 Chamfer 下仍然很慢。我们提出了 ColPiPNN，一种原生的多向量图索引。为了避免构建阶段进行文档级搜索，ColPiPNN 扩展了 PiPNN 方法，将词元嵌入划分到相互重叠的叶子分区中，并对（进行聚合提升……）[摘要在此处截断]

    arXiv:2612.02602v1 Announce Type: cross  Abstract: Multi-vector models such as ColBERT represent queries and documents as sets of token vectors, scored by Chamfer similarity, and achieve excellent retrieval accuracy. Multi-vector retrieval systems like PLAID and WARP rely on token-level inverted indexes (IVF). In single-vector search, by contrast, proximity graphs are the standard because they reach high recall while comparing far fewer candidates than IVF. This matters even more under Chamfer, which scores thousands of token pairs per comparison. However, Vamana-style graph building is very slow here because each insertion searches the partial graph using costly Chamfer scores. At query time, naive graph search remains slow under Chamfer even though it scores far fewer documents than IVF.   We present ColPiPNN, a native multi-vector graph index. To avoid document-level search at build, ColPiPNN extends PiPNN by partitioning token embeddings into overlapping leaves, aggregating (liftin
    
[^19]: 选择句子，而非推理链：通过选择性反馈检索实现高效证据补全

    Select Sentences, Not Reasoning Chains: Efficient Evidence Completion via Selective Feedback Retrieval

    [https://arxiv.org/abs/2612.02064](https://arxiv.org/abs/2612.02064)

    论文提出选择性反馈检索（SFR），一种轻量级两遍框架，通过从首轮检索结果中选取关键句子并对查询向量做微小调整执行一次补充检索，高效补全多文档问答中缺失的桥接证据，避免了基于LLM的迭代搜索带来的高延迟。

    

    多文档问答需要检索出一套完整的支持文档，然而初始检索可能会返回许多相关文档，却遗漏关键的桥接性文档，导致证据集合不完整。仅仅在问题不变的情况下检索更多文档往往无法填补这一空缺，因为缺失的文档可能与问题几乎没有重叠。现有的稠密伪相关反馈（PRF）方法利用检索到的段落来优化查询，但其目标是总体相关性而非缺失的证据；而大语言模型（LLM）智能体虽能引导迭代式搜索，却会带来数秒的生成延迟。我们提出了选择性反馈检索（SFR），这是一个基于冻结编码器和文档索引的轻量级两遍框架。SFR从第一遍检索结果中选取少量信息量丰富的句子，将其与问题一起编码，并施加一个较小的查询向量调整，从而进行一次补充检索。在HotpotQA、2WikiMul……（摘要不完整）

    arXiv:2612.02064v1 Announce Type: new  Abstract: Multi-document question answering requires retrieving a complete set of supporting documents, yet initial retrieval can return many relevant documents while missing a critical bridging piece, leaving the evidence set incomplete. Simply retrieving more documents with the unchanged question rarely fills this gap, as a missing document may share little overlap with the question. Existing dense pseudo-relevance feedback (PRF) methods refine queries using retrieved passages for general relevance rather than missing evidence, whereas large language model (LLM) agents guide iterative search but incur multi-second generation latency. We propose Selective Feedback Retrieval (SFR), a lightweight two-pass framework over a frozen encoder and document index. SFR selects a few informative sentences from first-pass results, encodes them with the question, and applies a small query-vector adjustment for one supplemental search. Across HotpotQA, 2WikiMul
    
[^20]: 加权文本内一致性作为主题模型可解释性的度量

    Weighted Intra-Text Coherence as a Measure of Topic Models' Interpretability

    [https://arxiv.org/abs/2612.01863](https://arxiv.org/abs/2612.01863)

    该论文提出了一种通过对训练文本中相邻词对的关联分数按主题后验概率加权平均来计算文本内一致性的新方法，以评估主题模型区分文档中不同主题对象的可解释性。

    

    我们探讨了哪些一致性度量能够识别出可以区分文档中各个主题对象的模型和主题。为了度量文本内一致性，我们提出对训练文本中相邻词语的关联分数进行平均，并根据主题在两个位置上的后验概率对每对词的出现进行加权。我们在七个语料库上比较了24个模型，其中包括我们构建的RWGT-2026数据集——一个按学科标注的俄语维基百科文章集合。我们对每个模型的20个领域特定主题取主题级一致性的平均值。一个大语言模型对1300份留出文档进行了标注。文档中具有相同主题标签的词出现构成了主题链。符合条件的主题链至少包含两次词出现、具有足够的词汇覆盖率，并定义了主题概率。如果某个主题是唯一在主题链的词汇表内位置上具有最高平均后验概率的主题，则该主题主导该主题链。保持该主题不变，我们取其在所主导主题链中的平均值……

    arXiv:2612.01863v1 Announce Type: new  Abstract: We ask which coherence measures identify models and topics that distinguish the subjects in a document. To measure intra-text coherence, we propose averaging association scores for nearby words in training texts, weighting each pair occurrence by the topic's posterior probabilities at both positions. We compared 24 models in each of seven corpora, including our RWGT-2026 collection of Russian Wikipedia articles labeled by subject. We averaged topic-level coherence over each model's 20 domain-specific topics. A large language model annotated 1,300 held-out documents. Word occurrences with the same subject label in a document formed a thematic chain. Eligible chains had at least two occurrences, sufficient vocabulary coverage, and defined topic probabilities. A topic led a chain if it alone had the highest mean posterior probability over the chain's in-vocabulary positions. Keeping that topic fixed, we took its mean in the chain it led and
    
[^21]: 面向法律检索增强生成的小型语言模型基准测试：结构有效性、引用合规性与推理效率

    Benchmarking Small Language Models for Legal Retrieval-Augmented Generation: Structural Validity, Citation Compliance, and Inference Efficiency

    [https://arxiv.org/abs/2612.01130](https://arxiv.org/abs/2612.01130)

    本研究在基于BM25检索与llama.cpp推理的本地法律RAG流水线中，对五个小型语言模型在结构有效性、引用合规性与推理效率方面进行了基准测试。

    

    检索增强生成（RAG）可以使语言模型的回答基于外部证据，但其在法律场景中的实用性不仅仅取决于流畅的文本生成。本研究在一个本地法律RAG流水线中对五个小型语言模型（SLM）进行了基准测试，该流水线使用BM25在FIRE 2019法律人工智能辅助（AILA）语料库上进行检索，并通过llama.cpp进行推理。对于每个查询，系统检索先前的案例文档，构建受约束的提示词，并从结构可用性、引用行为和推理效率三个方面对生成的回答进行评估。引用有据回答率（citation-grounded response rate）定义为：结构可用的回答中至少包含一条指向被检索文档引用的查询所占的比例；引用精确率（citation precision）则单独衡量提取出的引用中指向被检索文档的比例。这两种指标均不验证被引用的案例是否实质性地支持所生成的回答（原文摘要在此处截断）。

    arXiv:2612.01130v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) can condition language-model responses on external evidence, but its usefulness in legal settings depends on more than fluent text generation. This study benchmarks five small language models (SLMs) in a local legal RAG pipeline using BM25 retrieval over the FIRE 2019 Artificial Intelligence for Legal Assistance (AILA) corpus and inference through llama.cpp. For each query, the system retrieves prior case documents, constructs a constrained prompt, and evaluates the generated response for structural usability, citation behaviour, and inference efficiency. Citation-grounded response rate is defined as the proportion of queries for which a structurally usable response contains at least one citation to a retrieved document; citation precision separately measures the proportion of extracted citations that refer to retrieved documents. Neither measure verifies whether a cited case substantively supports a 
    
[^22]: ConTra：一种通过前缀生成实现高效上下文检索的训练框架

    ConTra: A Training Framework for Effective Contextual Retrieval via Prefix Generation

    [https://arxiv.org/abs/2611.34366](https://arxiv.org/abs/2611.34366)

    ConTra提出了一种强化学习训练框架，通过训练轻量级前缀生成器为文档分块生成上下文前缀，使上下文同时服务于向量检索与文本重排序，并显著降低索引阶段的生成成本。

    

    数据管理系统为诸如查找相关研究和提取合同条款等任务组织大规模文本集合。系统通过将长文档切分为可独立索引的块，使其变得可检索。分块可能会将文本与其标识性细节分离。索引方面的挑战在于，既要保持每个块可独立检索，又要保留查找和排序该块所需的上下文。现有方法要么将该上下文编码到块向量中，要么将其作为文本前缀附加。仅编码在向量中的上下文对文本重排序器是不可用的；基于提示生成的前缀虽可同时服务于向量搜索和重排序，但在索引阶段生成成本高昂，且性能可能不及上下文编码器。我们提出ConTra（Context That Travels，即“可传递的上下文”），一个用于训练轻量级前缀生成器的强化学习框架。其奖励函数将冻结的嵌入模型与重排序模型的反馈同事实校验和长度控制相结合。

    arXiv:2611.34366v1 Announce Type: cross  Abstract: Data management systems organize large text collections for tasks such as finding relevant studies and extracting contract clauses. Systems make long documents searchable by splitting them into independently indexed chunks. Chunking can separate text from its identifying details. The indexing challenge is to keep each chunk independently searchable while preserving the context needed to find and rank it. Existing methods either encode that context in chunk vectors or attach it as a text prefix. Context encoded only in vectors is unavailable to text rerankers. Prompted prefixes serve both vector search and reranking, but are costly to generate at indexing time and can underperform contextual encoders. We propose ConTra (Context That Travels), a reinforcement learning framework for training lightweight prefix generators. Its reward combines feedback from frozen embedding and reranking models with factual verification and length control. 
    
[^23]: EvoMemState：面向个人智能体的演化记忆状态

    EvoMemState: Evolving Memory State for Personal Agents

    [https://arxiv.org/abs/2611.03743](https://arxiv.org/abs/2611.03743)

    EvoMemState 提出一种以状态为中心的记忆框架，用关系状态跟踪事实的时效、关联与冲突，用推理状态决定事实如何服务于当前请求，从而提升个人智能体长期记忆的个性化辅助能力。

    

    长期记忆使大语言模型（LLM）智能体能够通过在多次交互中保留用户信息来提供持续的个性化辅助。现有系统通过事实抽取、组织、更新和检索来支持这一过程，但在很大程度上将记忆作为相互独立的事实来维护。这种以事实为中心的范式可能忽视新事实如何更新、约束或与先前事实发生冲突，同时将它们对当前请求的适用性、角色和优先级隐含化。本文提出了 EvoMemState，一个以状态为中心的框架，它通过两种互补的状态来增强持久事实：关系状态捕捉随着记忆演化各事实如何保持有效以及彼此之间的关系，推理状态则决定这些事实应如何应用于当前请求。具体而言，EvoMemState 包含三个关键组件：(i) 本体引导的记忆状态归纳，抽取……（摘要原文在此处被截断）

    arXiv:2611.03743v2 Announce Type: replace-cross  Abstract: Long-term memory enables large language model (LLM) agents to provide continuous personalized assistance by retaining user information across interactions. Existing systems support this process through fact extraction, organization, updating, and retrieval, but largely maintain memories as independent facts. This fact-centric paradigm may overlook how new facts update, constrain, or conflict with earlier ones, while leaving their applicability, role, and priority for the current request implicit. In this paper, we introduce EvoMemState, a state-centric framework that augments persistent facts with two complementary states: Relational States that capture how facts remain valid and relate to one another as memory evolves, and a Reasoning State that determines how these facts should be applied to the current request. Specifically, EvoMemState consists of three key components: (i) Ontology-Guided Memory State Induction extracts Per
    
[^24]: 相同轨迹，不同知识：面向搜索代理的信息状态感知在线策略蒸馏

    Same Trajectory, Different Knowledge: Information-State-Aware On-Policy Distillation for Search Agents

    [https://arxiv.org/abs/2611.01987](https://arxiv.org/abs/2611.01987)

    提出ISA-Distill方法，通过估计学生代理的事实可恢复性并从互补视角生成教师反馈，解决了在线策略蒸馏中教师与学生之间的信息状态不匹配问题，使教师反馈更契合学生的实际能力。

    

    在线策略蒸馏通过教师对学生生成轨迹的反馈来训练搜索代理。近期方法通过支持证据、参考答案或事后信息来增强教师的上下文。然而，这种特权信息可能使教师依赖于学生从其当前状态无法可靠恢复的事实。由此产生的信息状态不匹配可能导致教师低估有助于学生建立这些事实的检索的价值。为了解决这种不匹配问题，我们提出了信息状态感知蒸馏（ISA-Distill），它根据学生的事实可恢复性来调整教师反馈。ISA-Distill估计学生能够可靠恢复与动作相关知识的程度，并从两个互补的视角为同一采样的动作推导教师反馈。事实使用视角为教师提供相关事实，从而产生指导学生如何使用知识的反馈。

    arXiv:2611.01987v2 Announce Type: replace  Abstract: On-policy distillation trains search agents with teacher feedback on student-generated trajectories. Recent methods augment the teacher's context with supporting evidence, reference answers, or hindsight information. However, this privileged information may allow the teacher to rely on facts that the student cannot reliably recover from its current state. The resulting information-state mismatch can lead the teacher to undervalue retrieval that helps the student establish those facts. To address this mismatch, we introduce Information-State-Aware Distillation (ISA-Distill), which adapts teacher feedback to the student's factual recoverability. ISA-Distill estimates how reliably the student can recover action-relevant knowledge and derives teacher feedback for the same sampled action from two complementary views. The fact-use view supplies the teacher with the relevant fact, producing feedback that guides the student in using knowledg
    
[^25]: 需要时搜索，可靠时推进：面向高效智能体搜索的元认知可靠性监督

    Search When Needed, Proceed When Reliable: Metacognitive Reliability Supervision for Efficient Agentic Search

    [https://arxiv.org/abs/2610.41738](https://arxiv.org/abs/2610.41738)

    该论文提出元认知可靠性监督框架，通过评估LLM中间推理状态的可靠性来训练模型在需要时搜索、可靠时推进，从而实现更高效的智能体搜索。

    

    高效的智能体搜索要求大语言模型（LLM）能够判断自己是可以基于当前知识可靠地继续推进，还是需要额外的外部证据。基于最终答案正确性或轨迹级反馈的监督方法评估的是已实现的轨迹表现。然而，观测到的轨迹表现是由随机生成、检索质量和下游推理共同塑造的，因此这类信号只能为当前决策状态的可靠性以及检索证据如何改变其可靠性提供间接证据。一个有效的奖励应当在需要外部信息时鼓励搜索，并偏好那些对答案有贡献的搜索。为此，我们提出了一个元认知框架，用于训练LLM基于其中间推理状态的可靠性来做出搜索决策。该框架通过估计局部结论的可靠性来区分是否需要……

    arXiv:2610.41738v1 Announce Type: new  Abstract: Efficient agentic search requires large language models (LLMs) to determine whether they can reliably proceed with their current knowledge or need additional external evidence. Supervision based on final-answer correctness or trajectory-level feedback evaluates realized trajectory performance. However, observed trajectory performance is jointly shaped by stochastic generation, retrieval quality, and downstream reasoning. Such signals therefore provide only indirect evidence of how reliable the current decision state was and how retrieved evidence changed its reliability. An effective reward should encourage search when external information is needed and favor searches that contribute to the answer. To this end, we propose a metacognitive framework for training LLMs to make search decisions based on the reliability of their intermediate reasoning states. Our framework estimates the reliability of local conclusions to distinguish whether t
    
[^26]: 贝塞尔引导的自适应流用于跨域序列推荐

    Bezier-Guided Adaptive Flow for Cross-domain Sequential Recommendation

    [https://arxiv.org/abs/2610.30825](https://arxiv.org/abs/2610.30825)

    提出BGAFlow，一个结合贝塞尔引导的状态自适应语义演化与用户级迁移控制的个性化跨域序列推荐框架，利用LLM推断的用户画像和基于兴趣重叠度的个性化迁移视界，实现对跨域知识迁移的精确调控。

    

    跨域序列推荐旨在通过跨领域迁移有用的偏好知识来缓解数据稀疏和冷启动问题。然而，用户在不同领域间表现出不同程度的偏好一致性，而现有方法通常依赖于全局对齐目标或粗粒度的迁移策略。这类方法可能会引入无关信息，并且在根据个人用户偏好调整语义表示方面灵活性有限。为了应对这些挑战，我们提出了BGAFlow，这是一个将状态自适应语义演化与用户特定迁移控制相结合的个性化框架。BGAFlow首先通过统一的双域预训练建立共享语义空间，其中用户画像由大语言模型（LLM）推断得到。随后，基于潜在兴趣重叠度，它估计出一个个性化视界，以确定每个用户适当的迁移程度。为了实现……（摘要原文在此处截断）

    arXiv:2610.30825v1 Announce Type: new  Abstract: Cross-domain sequential recommendation aims to alleviate data sparsity and cold-start problems by transferring useful preference knowledge across domains. However, users exhibit varying degrees of preference consistency across domains, while existing methods often rely on global alignment objectives or coarse-grained transfer strategies. Such approaches may introduce irrelevant information and provide limited flexibility in adapting semantic representations to individual user preferences. To address these challenges, we propose BGAFlow, a personalized framework that combines state-adaptive semantic evolution with user-specific transfer control. BGAFlow first establishes a shared semantic space through unified dual-domain pretraining with user profiles inferred by a large language model (LLM). Based on latent interest overlap, it then estimates a personalized horizon to determine the appropriate transfer extent for each user. To enable se
    
[^27]: 从兴趣到语义ID：面向生成式推荐的基于检索的信用分配

    From Interests to Semantic IDs: Retrieval-Grounded Credit Assignment for Generative Recommendation

    [https://arxiv.org/abs/2609.29983](https://arxiv.org/abs/2609.29983)

    提出基于检索的查询归因方法，为每条推理轨迹分配可追溯的兴趣级信用，从而解决生成式推荐训练中稀疏精确匹配SID奖励导致的信用分配缺口问题。

    

    语义ID（SIDs）将目录中的每个物品编码为一段简短的token序列，使生成式推荐器能够以自回归方式预测下一个物品。推理增强的变体（一种日益普遍的扩展形式）会先生成一段文本推理轨迹，再通过束搜索解码出下一个物品的SID。这类推荐器通常在精确匹配SID奖励下采用组相对策略优化进行训练，而这种奖励在大规模目录中非常稀疏。由此产生两种失败模式：当一组rollout全部未命中目标时，该组的优势为零，不产生任何学习信号；而共享相同SID奖励的rollout无论其推理轨迹差异多大，都会获得完全相同的优势。在这两种情况下，奖励仅反映解码出的SID，而从不反映产生该SID的推理过程，从而造成信用分配缺口。我们通过基于检索的查询归因来弥合这一缺口：每条轨迹被结构化为一个历史摘要、一组兴趣假设以及……

    arXiv:2609.29983v1 Announce Type: cross  Abstract: Semantic IDs (SIDs) encode each catalog item as a short token sequence, enabling generative recommenders to predict the next item autoregressively. Reasoning-enhanced variants, an increasingly common extension, first generate a textual trace and then decode a next-item SID by beam search. Such recommenders are commonly trained with group-relative policy optimization under an exact-match SID reward, which is sparse in large catalogs. Two failure modes follow. When all rollouts in a group miss the target, the group yields zero advantage and no learning signal. Rollouts sharing the same SID reward receive identical advantages, however much their traces differ. In both cases the reward reflects only the decoded SID, never the reasoning that produced it. This creates a credit-assignment gap.   We address this gap with retrieval-grounded query attribution. Each trace is structured into a history summary, a set of interest hypotheses, and a f
    
[^28]: 基于语义ID学习生成式推荐的更优推理

    Learning Better Reasoning for Generative Recommendation with Semantic IDs

    [https://arxiv.org/abs/2609.29973](https://arxiv.org/abs/2609.29973)

    提出Evo-Rec三阶段框架，使生成式推荐系统能够筛选有效的推理轨迹并从自身生成中逐步学习更优的推理，从而避免低质量推理误导物品生成并提升推荐性能。

    

    生成式推荐将物品检索重新表述为序列生成任务，使统一模型能够直接从用户的交互历史中生成下一个物品。语义ID通过将每个物品表示为离散编码，使语义相关的物品之间能够共享知识，从而让这一范式变得高效且可扩展。最近的研究在语义ID生成之前引入显式推理，帮助模型总结用户兴趣并推断可能的偏好转变。然而，推理并不天然有益：不准确或缺乏信息量的推理可能会误导后续的物品生成，最终降低推荐性能。这引出了一个核心挑战：推荐系统如何选择并学习有效的推理轨迹，并从自身生成的内容中逐步演进出更好的推理？在这项工作中，我们提出了Evo-Rec，一个用于学习更优推理并进一步提升推荐性能的三阶段框架。

    arXiv:2609.29973v1 Announce Type: cross  Abstract: Generative recommendation reformulates item retrieval as sequence generation, allowing a unified model to directly generate the next item from a user's interaction history. Semantic IDs further make this paradigm effective and scalable by representing each item as discrete codes, enabling knowledge sharing among semantically related items. Recent studies introduce explicit reasoning before Semantic-ID generation, helping models summarize user interests and infer possible preference transitions. However, reasoning is not inherently beneficial: Inaccurate or uninformative reasoning may mislead subsequent item generation and ultimately degrade recommendation performance. This raises a central challenge: how can a recommender select and learn effective reasoning traces and progressively evolve toward better reasoning from its own generations? In this work, we propose Evo-Rec, a three-stage framework for learning better reasoning and furthe
    
[^29]: 平局处理是评估协议的一部分：针对高平局推荐得分的顺序不变性审计

    Tie Handling Is Part of the Evaluation Protocol: An Order-Invariance Audit for Tie-Heavy Recommender Scores

    [https://arxiv.org/abs/2609.26977](https://arxiv.org/abs/2609.26977)

    该论文揭示了离线推荐评估中平局决胜规则被忽视的问题：仅改变平局处理方式（如从输入顺序改为哈希决胜）就会使NDCG@10从0.85骤降至0.17，因此平局处理应被视为评估协议的一部分，并提出了“行序不变性”作为评估器的重要审计标准。

    

    离线top-k评估通常将一个留出的相关物品与采样的负样本一起排序。当多个候选物品获得完全相同的分数时，平局决胜规则就成为排序的一部分。一种常见的实现方式是将相关物品放在首位，然后使用稳定排序，这样在分数相同时会保持输入顺序，从而使相关物品赢得每一次平局。我们将“行序不变”（row-order invariant）定义为：在不改变候选物品的身份、标签或分数的前提下，仅对输入候选进行排列时，最终排序保持不变的性质。我们通过固定候选物品和分数、仅改变平局决胜规则的方式对该性质进行审计。在30,000条Amazon Beauty & Personal Care数据行上，对于基于评分加权的属性重叠分数，采用输入顺序平局决胜时NDCG@10为0.85；而基于用户和物品ID的确定性哈希平局决胜将其降至0.17。在均匀随机平局决胜下的精确期望与平均观测值高度吻合。

    arXiv:2609.26977v1 Announce Type: new  Abstract: Offline top-k evaluation often ranks one held-out relevant item together with sampled negatives. When several candidates receive exactly the same score, the tie-breaking rule becomes part of the ranking. A common implementation stores the relevant item first and then applies a stable sort, which preserves input order among equal scores; the relevant item therefore wins every tie. We call an evaluator row-order invariant when permuting the input candidates without changing their identities, labels, or scores leaves the final ranking unchanged. We audit this property by holding candidates and scores fixed and changing only the tie-breaking rule. On 30,000 Amazon Beauty & Personal Care rows, NDCG@10 for a rating-weighted attribute-overlap score is 0.85 under input-order tie-breaking. A deterministic hash tie-break based on user and item IDs lowers it to 0.17. The exact expectation under uniform random tie-breaking closely matches the mean o
    
[^30]: 基于Pair-ID的多跳检索取证式配对审计

    Forensic Paired Auditing of Multi-Hop Retrieval with Pair-ID

    [https://arxiv.org/abs/2608.08944](https://arxiv.org/abs/2608.08944)

    本文提出Pair-ID取证式配对审计方法，通过交叉对比证据添加与段落删除等干预手段审计多跳检索系统，发现不同诊断方式常产生分歧动作但对最终答案影响甚微，且引入验证器反而会显著降低精确匹配性能。

    

    多跳检索系统即使获取了正确答案，也可能返回错误答案。我们提出Pair-ID，一种配对审计方法，用于追踪证据编辑、检索动作和答案返回如何影响最终得分。我们将支持性证据添加与段落删除进行交叉对比，然后在单独样本上通过恢复原始上下文并固定五个候选动作来测试检索反馈。在1,024个保留的HotpotQA和2WikiMultiHopQA问题上，临时删除与完整上下文诊断在45.4%的问题-种子对中产生了不同的动作。采用直接返回时，二者的精确匹配差异为+0.33个百分点（95%区间为-0.55至+1.21）。带有验证器的目标选择器比固定挑战搜索落后8.72分，且每个问题多消耗0.261个分配的GPU秒。在相同所选动作的事后消融实验中，验证器使精确匹配降低了8.11分。

    arXiv:2608.08944v2 Announce Type: replace-cross  Abstract: A multi-hop retrieval system can acquire a correct answer and still return an incorrect one. We introduce Pair-ID, a paired audit that tracks how evidence edits, retrieval actions, and answer return contribute to the final score. We cross support addition with passage removal, then test retrieval feedback on a separate sample by restoring the original context and fixing five candidate actions. On 1,024 held-out HotpotQA and 2WikiMultiHopQA questions, temporary deletion and intact-context diagnosis yielded different actions in 45.4% of question-seed pairs. With direct return, their exact-match difference was +0.33 percentage points (95% interval -0.55 to +1.21). The targeted selector with a verifier trailed fixed challenge search by 8.72 points and used 0.261 more allocated GPU seconds per question. In a post-hoc ablation on the same selected actions, the verifier lowered exact match by 8.11 points. With direct return on both pa
    
[^31]: 大语言模型用于发表后同行评审：来自专家推荐与引用指标的证�据

    Large language models for post-publication peer review: Evidence from expert recommendations and citation indicators

    [https://arxiv.org/abs/2604.16387](https://arxiv.org/abs/2604.16387)

    本研究以H1 Connect平台的专家推荐和引用指标为基准，构建粗粒度文章推荐与细粒度评分、分类及专家风格评论两类任务，系统评测了多种BERT变体、通用及推理型大语言模型在发表后同行评审中的表现，证明大语言模型有望支持发表后同行评审。

    

    摘要：评估科学研究质量对学术交流至关重要，然而传统方法在可扩展性、主观性和时效性方面存在局限。本研究通过将大语言模型（LLMs）与专家判断及基于引用的指标进行基准对比，考察其能否支持发表后同行评审任务。利用H1 Connect这一发表后同行评审平台，我们构建了两项任务：文章推荐（任务1，粗粒度）以及推荐文章的评分、分类和专家风格评论（任务2，细粒度）。评估的模型包括BERT变体（BERT、SciBERT、BioBERT、PubMedBERT、SentenceBERT和RoBERTa）、通用大语言模型（GPT-4o-mini、Llama 3.3-70B、Qwen3-235B、Gemini 2.5 Flash-Lite和DeepSeek V3.1）以及面向推理的大语言模型（GPT-o3-mini、GPT-5和DeepSeek R1），并在零样本、少样本和有监督微调策略下进行评估。（注：原摘要在此处被截断）

    arXiv:2604.16387v2 Announce Type: replace-cross  Abstract: Assessing scientific research quality is essential to scholarly communication, yet conventional approaches face limitations in scalability, subjectivity, and timeliness. This study examines whether large language models (LLMs) can support post-publication peer-review tasks by benchmarking against expert judgments and citation-based indicators. Using H1 Connect, a post-publication peer-review platform, we construct two tasks: article recommendation (Task 1, coarse-grained) and recommended article rating, classifications, and expert-style commenting (Task 2, fine-grained). Models include BERT variants (BERT, SciBERT, BioBERT, PubMedBERT, SentenceBERT, and RoBERTa), general-purpose LLMs (GPT-4o-mini, Llama 3.3-70B, Qwen3-235B, Gemini 2.5 Flash-Lite, and DeepSeek V3.1), and reasoning-oriented LLMs (GPT-o3-mini, GPT-5, and DeepSeek R1), are evaluated under zero-shot, few-shot, and supervised fine-tuning strategies. Accuracy-wise, th
    
[^32]: MaRI：通过结构重参数化加速大规模推荐系统中的排序模型推理

    MaRI: Accelerating Ranking Model Inference via Structural Re-parameterization in Large Scale Recommendation System

    [https://arxiv.org/abs/2602.23105](https://arxiv.org/abs/2602.23105)

    MaRI是一种矩阵重参数化推理框架，通过消除特征融合矩阵乘法中冗余的用户侧计算，在不损失精度的情况下加速大规模推荐系统中排序模型的推理，为现有加速技术提供了无损的补充方案。

    

    排序模型（即粗排模型和精排模型）是大规模推荐系统的核心组件，负责根据用户偏好对海量候选物品进行打分。为了满足在线服务严格的延迟要求，通常采用结构轻量化或知识蒸馏技术来加速排序模型。然而，这些方法通常会导致不可忽视的精度下降。值得注意的是，通过优化特征融合矩阵乘法来实现无损加速的角度，特别是通过结构重参数化的方式，仍然未被充分探索。在本文中，我们提出了MaRI，一种新颖的矩阵重参数化推理框架，它作为现有技术的补充方法，能够在不损失任何精度的情况下加速排序模型推理。MaRI的动机源于这样一个观察：在特征融合矩阵乘法中，用户侧的计算是冗余的。

    arXiv:2602.23105v2 Announce Type: replace  Abstract: Ranking models, i.e., coarse-ranking and fine-ranking models, serve as core components in large-scale recommendation systems, responsible for scoring massive item candidates based on user preferences. To meet the stringent latency requirements of online serving, structural lightweighting or knowledge distillation techniques are commonly employed for ranking model acceleration. However, these approaches typically lead to a non-negligible drop in accuracy. Notably, the angle of lossless acceleration by optimizing feature fusion matrix multiplication, particularly through structural reparameterization, remains underexplored. In this paper, we propose MaRI, a novel Matrix Re-parameterized Inference framework, which serves as a complementary approach to existing techniques while accelerating ranking model inference without any accuracy loss. MaRI is motivated by the observation that user-side computation is redundant in feature fusion mat
    
[^33]: Life-Bench：超越概念识别的多模态个性化基准测试与知识图谱框架

    Life-Bench: A Benchmark and Knowledge Graph Framework for Multimodal Personalization Beyond Concept Recognition

    [https://arxiv.org/abs/2602.19001](https://arxiv.org/abs/2602.19001)

    本文提出了Life-Bench——一个包含11,800多个问答对、按概念识别、事件理解和聚合推理三个层次组织的合成多模态个性化基准测试，并配套提出个人知识图谱框架LifeGraph，通过结构化检索与按需访问源视觉证据，在事件理解和聚合推理任务上表现出显著优势。

    

    随着大语言模型日益成为个人助手的核心驱动力，用户期望它们能够对多模态生活履历进行推理——从识别人物到理解事件再到聚合规律，然而现有基准测试主要针对概念级识别。我们推出了Life-Bench，这是一个完全合成、经人工验证的多模态基准测试，包含超过11,800个问答对，涵盖10个任务，并按所需证据范围分为三个层次：概念识别、事件理解和聚合推理。该基准中以照片为中心的个人生活履历在嵌入统计特征上与真实用户账户的分布保持一致。个人数据的互联结构天然适合基于图的解决方案；为此我们提出了LifeGraph，一个个人知识图谱框架，提供结构化检索并支持按需访问源视觉证据，在事件理解和聚合推理任务上展现出特别的优势。对四种检索方法的系统性评估……

    arXiv:2602.19001v2 Announce Type: cross  Abstract: As large language models increasingly power personal assistants, users expect them to reason over multimodal life histories, from recognizing people to understanding events to aggregating patterns, yet existing benchmarks primarily target concept-level recognition. We introduce Life-Bench, a fully synthetic, human-verified multimodal benchmark of over 11,800 question-answer pairs across 10 tasks, organized by required evidence scope: concept identification, event understanding, and aggregated reasoning. The benchmark's photo-centric personal histories are distributionally aligned with real user accounts under embedding statistic. The interconnected structure of personal data invites graph-based solutions; we propose LifeGraph, a personal knowledge graph framework providing structured retrieval with on-demand access to source visual evidence, showing particular promise on event and aggregated tasks. Systematic evaluation of four retriev
    
[^34]: 大型排序模型中语义词元胜过ID：从缩放定律的视角看

    Semantic Tokens Beat IDs in Large Ranking Models: A Scaling Law Perspective

    [https://arxiv.org/abs/2601.22694](https://arxiv.org/abs/2601.22694)

    论文提出TRM框架，从缩放定律视角证明语义词元比物品/查询ID具有更大的扩展潜力，在稀疏存储减少72%的同时AUC提升0.85%，且随模型容量增大持续超越现有最先进模型。

    

    近期关于扩展排序模型的研究已经为推荐系统和搜索引擎带来了显著提升。然而，大多数大规模排序系统依赖于物品和查询ID，即每个物品或查询都被视为一个独立的类别符号，并映射到一个可学习的嵌入。随着物品和查询的快速出现与消失，这些嵌入变得难以训练和维护。这种不稳定性阻碍了神经网络参数的有效学习，并限制了排序模型的可扩展性。在本文中，我们证明了语义词元相比物品和查询ID具有更大的扩展潜力。我们提出的框架TRM改进了词元的生成与应用流程，在稀疏存储减少72%的同时实现了0.85%的AUC提升。大量实验进一步表明，随着模型容量的扩展，TRM始终优于当前最先进的模型。最后，TRM已经……

    arXiv:2601.22694v2 Announce Type: replace  Abstract: Recent studies on scaling up ranking models have achieved substantial improvement for recommendation systems and search engines. However, most large-scale ranking systems rely on item and query IDs, where each item or query is treated as an independent categorical symbol and mapped to a learned embedding. As items and queries rapidly appear and disappear, these embeddings become difficult to train and maintain. This instability impedes effective learning of neural network parameters and limits the scalability of ranking models. In this paper, we show that semantic tokens possess greater scaling potential compared to item and query IDs. Our proposed framework TRM improves the token generation and application pipeline, leading to a 72% reduction in sparse storage while achieving a 0.85% increase in AUC. Extensive experiments further show that TRM consistently outperforms state-of-the-art models as model capacity scales.Finally, TRM has
    
[^35]: 理解核心行为：面向推荐的生成式时序层次化行为建模

    Understanding the Core: Generative Temporal-Hierarchical Behavior Modeling for Recommendation

    [https://arxiv.org/abs/2511.03155](https://arxiv.org/abs/2511.03155)

    提出GAMER框架，通过将用户-物品行为链整合到最深观测状态，在时序层次化行为序列上进行生成式预训练，在利用密集行为轨迹的同时优先建模稀疏但最关键的核心行为。

    

    工业推荐系统观察到丰富的用户行为，但核心行为——即行为层次中最深层的交互，且通常是对主要推荐目标而言最强的可观测信号——却是稀疏的。仅基于核心行为的下一词元预测会产生过短的序列，难以进行有效的兴趣建模；而纳入曝光和互动行为虽能丰富时序证据，却可能稀释这一核心目标。因此，核心挑战在于如何利用密集的行为轨迹，同时优先考虑核心行为。我们将这类行为历史视为时序层次化的：用户兴趣随时间演化，而不同互动深度的行为扮演着不对等的角色。我们提出GAMER，一个面向时序层次化行为序列生成式预训练的仅解码器框架。GAMER将每条局部的用户-物品行为链整合为其最深观测状态，称为整合链状态……

    arXiv:2511.03155v2 Announce Type: replace  Abstract: Industrial recommender systems observe abundant user behaviors, but the core behavior, the deepest interaction in the hierarchy and typically the strongest observable signal for the primary recommendation objective, is sparse. Core-behavior-only next-token prediction yields sequences too short for effective interest modeling, whereas incorporating exposure and engagement behaviors enriches temporal evidence but can dilute this objective. The central challenge is therefore to exploit dense behavioral trajectories while prioritizing the core behavior. We view such histories as temporal-hierarchical: user interest evolves over time, while behaviors at different engagement depths play unequal roles. We propose GAMER, a decoder-only framework for generative pretraining over temporal-hierarchical behavior sequences. GAMER consolidates each local user-item behavior chain into its deepest observed state, termed a consolidated chain state, an
    

