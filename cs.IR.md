# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Query Likelihood, Three Decades Later](https://arxiv.org/abs/2612.25077) | 本文重新审视了近三十年前Ponte和Croft提出的查询似然检索方法，并提出了tQL（transformer查询似然），利用仅经过下一词元预训练的“纯”transformer语言模型以无监督方式直接估计查询似然，检验现代语言模型下查询似然的有效性。 |
| [^2] | [Lossless Is Not a Benchmark Score: An Occurrence Contract and Storage Audit for Agent Memory](https://arxiv.org/abs/2612.25039) | 该论文为智能体记忆插件提出了“出现性契约”与存储审计方法，用以证明 LCM-X 插件既不丢失宿主对话记录中的任何一次消息出现，也不会在存储中留下静默的重复副本。 |
| [^3] | [Form Bias in Information Retrieval and RAG: Preferences, Mechanisms, Mitigations, and Challenges](https://arxiv.org/abs/2612.24877) | 本综述系统梳理了信息检索与RAG中检索器因文档书写与呈现方式（而非内容本身）而产生的“形式偏差”现象，涵盖其偏好表现、形成机制、对下游生成与评估的影响、缓解方法及未来挑战。 |
| [^4] | [CoSearch: Cooperative Estimation across Memory and SSD for Graph-Based Vector Search](https://arxiv.org/abs/2612.24657) | CoSearch通过协同融合内存中点编码与SSD父记录边编码的估计（基于统一无偏内积估计器CoEst），在图向量搜索中大幅降低内存占用和随机I/O次数，实现更高的查询吞吐量。 |
| [^5] | [A Framework for Skill Gap Detection and Training Recommendation Using Large Language Models and Reasoning](https://arxiv.org/abs/2612.24647) | 该论文提出了一种将大语言模型与符号推理相结合的两阶段混合人工智能框架，利用ESCO职业分类体系实现技能差距检测和面向个人需求的个性化培训推荐。 |
| [^6] | [Composed Image Retrieval for Cultural Heritage Collections through Query Reformulation with Generative Multimodal Large Language Models](https://arxiv.org/abs/2612.24609) | 本文提出一种生成式单模态组合图像检索方案，利用多模态大语言模型将参考图像和文本修饰词重构为统一的自然语言查询描述，再结合 OpenCLIP 等先进检索模型，为文化遗产藏品检索提供了新思路，并探索了结构化元数据对检索效果的提升作用。 |
| [^7] | [SciHelix: Role-Aware Evidence Routing for Heterogeneous Knowledge Composition in Scientific Agents](https://arxiv.org/abs/2612.24405) | SciHelix是一个角色感知的路由插件，通过学习将资源间的输入-输出匹配与语义相关性相结合，帮助科学智能体跨领域发现并补充计划中缺失的异构知识资源，在五个基准测试上显著提升准确率同时保持稳定性。 |
| [^8] | [AISS: An Ontology for Aircraft Turnaround Operations and Event Confirmation](https://arxiv.org/abs/2612.24231) | 本文提出AISS本体，用OWL语义模型表示飞机过站地面作业的依赖关系、资源需求和事件来源资质，并证明要求有资质操作员报告或双独立传感器印证可将错误的作业就绪决策从五次降至一次。 |
| [^9] | [How Feedback Granularity Shapes Sample Thresholds for Average Precision](https://arxiv.org/abs/2612.24073) | 该论文刻画了反馈粒度（每条记录揭示的正样本子集大小分布 R）如何决定达到相同平均精度提升所需的样本量：当采样率 c 不超过阈值 1/𝔼[R(R−1)] 时，期望 AP 相对极小极大极限 b=2/(p+1) 的超出量以 1/log n 的速度衰减，而超过阈值后衰减速度骤降为 log log log n/log log n，并给出了在后者情形下保证超出量 Ω((log n)^(−1/3)) 的确定性多项式时间排序构造算法。 |
| [^10] | [Hook First, Play Real: Balancing Personalization and Gameplay Fidelity in Game Video Advertising](https://arxiv.org/abs/2612.23903) | 该论文提出 GameHook 多智能体框架，通过将个性化生成的广告钩子与真实游戏录像无缝结合，在保持玩法真实性的同时实现吸引目标用户的个性化游戏视频广告。 |
| [^11] | [Searching Places in Historical Photo Archives by Fusing Complementary Visual Features](https://arxiv.org/abs/2612.23898) | 该论文发现传统实例检索模型在历史照片上表现不佳，提出通过倒数排名融合与知识蒸馏两种方法融合地点识别、地理定位和通用图像表示模型的互补特征，并结合合成做旧图像的域适应微调，显著提升了历史照片档案库中同地点图像的检索效果。 |
| [^12] | [Vector length shifts MTEB classification rankings under a fixed-penalty probe](https://arxiv.org/abs/2612.23818) | 该论文发现MTEB分类任务的排名对向量长度敏感：将返回未归一化向量的模型以单位长度重新评分后，37个模型中有30个排名下降（最多下降58位），且共有715个模型对交换了顺序，表明向量长度会显著改变固定惩罚探针下的MTEB分类排名。 |
| [^13] | [Are LLM Rankers Worth It? Compact Fine-Tuned Rankers on Two Financial Retrieval Tasks](https://arxiv.org/abs/2612.23681) | 研究表明，紧凑的微调 MiniLM 排序器在专家标注充分的金融检索任务上可媲美甚至超越基于 GPT-5 的 LLM 排序流水线，其性能瓶颈主要在于证据可及性和标注覆盖率，而非排序器本身的规模。 |
| [^14] | [DocsQA: A Benchmark for Documentation Retrieval and Answer Coverage in Developer Support](https://arxiv.org/abs/2612.23599) | 论文提出DocsQA基准，将真实开发者问题与文档页面及答案要求相链接，用于评估开发者支持智能体的文档检索与答案覆盖度，发现索引搜索智能体比文件系统智能体节省约60%的运行时token，但各智能体间的答案覆盖率无显著差异。 |
| [^15] | [Count Bytes, Not Vectors: At Equal Storage, Many Low-Bit Vectors Beat Few Full-Precision Ones](https://arxiv.org/abs/2612.23342) | 该论文发现在相同存储预算下，用k-means将每页向量合并为更多的1-2比特低精度质心，在检索效果上全面优于存储少量全精度向量，且在任何预算下均无其他压缩方法能显著超越这一策略。 |
| [^16] | [FlourishFinder: Expert-Guided Similarity Search for Medieval Pen Flourishing](https://arxiv.org/abs/2612.23094) | 该论文提出FlourishFinder网页应用，将基于孪生神经网络的度量学习与专家人机协同反馈相结合，实现中世纪手稿钢笔花饰图案的相似性检索，并提供可视化解释与模型持续微调能力。 |
| [^17] | [Scraping with Jev: hybrid web extraction with structured decisions](https://arxiv.org/abs/2612.23053) | 提出一种混合式网页信息抽取框架：以结构化决策模型 Jev 的质量标志作为调度器，对“健康”页面使用经典的确定性包装器抽取、其余页面再回退到 LLM 抽取，从而在 SWDE 八个垂直领域上以远低于纯 LLM 方案的成本取得 0.709 的平均 F1。 |
| [^18] | [W3alpha: A News-to-Alpha Benchmark for Utility-Driven Web3 Recommendation and Trading Backtesting](https://arxiv.org/abs/2612.23017) | 提出 W3α 基准，首次将 Web3 新闻推荐与量化交易回测相结合，通过下游经济效用而非仅点击率来评估推荐价值。 |
| [^19] | [Understand Once, Retrieve Many Times: SAADI for Single-Pass Retrieval of Distributed Evidence in Long Documents](https://arxiv.org/abs/2612.23014) | 提出 SAADI 方法，在索引阶段预先构建与查询无关的文档状态（包含活跃实体记忆和层次化摘要），使单遍 top-k 检索器无需查询时的 LLM 调用即可高效检索长文档中分散的分布式证据。 |
| [^20] | [What If Recommender Systems Were Circuits?](https://arxiv.org/abs/2612.22996) | 提出CiRe——一种用非负平方电路取代点积的即插即用交互头，使推荐系统支持可处理的概率推断与最大似然训练（无需负采样），并在九种架构和五个数据集上频繁取得相当或更优的top-k排序性能。 |
| [^21] | [RoSC: Robust Semantic Communication for Cross-Modal Retrieval](https://arxiv.org/abs/2612.22995) | 提出RoSC框架，通过轻量级共享残差适配器和SNR感知噪声注入策略，在不修改预训练编码器的前提下，显著提升了无线信道中跨模态检索对信道噪声的鲁棒性。 |
| [^22] | [Cascade-Balanced Optimization: Learning to Interact with Rules for E-commerce Relevance Modeling](https://arxiv.org/abs/2612.22992) | 提出级联平衡优化方法，让大语言模型学习从规则索引中选取规则进行交互，并通过在语义单元和决策阶段上进行层次化目标归一化，解决了电商相关性建模中轨迹长度与深度不均导致的优化偏差问题。 |
| [^23] | [TopoSID: Topological Pairwise Alignment for Semantic ID in Generative Recommendation](https://arxiv.org/abs/2612.20909) | TopoSID通过构建交互图与属性图并定义无需参数的多阶拓扑相似度分数，将物品间的成对关系拓扑显式注入语义ID的量化过程，从而提升生成式推荐的性能并避免联合训练图网络的冲突与扩展性问题。 |
| [^24] | [ALEX: Adaptive Legal RAG via Complexity-Aware Routing and Coherence-Driven Evidence Optimization](https://arxiv.org/abs/2612.14550) | 该论文提出ALEX框架，通过复杂度感知的动态工作流路由和一致性驱动的证据优化，解决了现有法律RAG系统推理深度不匹配和证据不连贯的问题。 |
| [^25] | [Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning](https://arxiv.org/abs/2612.05414) | Ontology-RAG提出了一种零LLM索引调用、基于主体-文档本体与接收者类型化VirtualSet遍历的多跳检索架构，在不牺牲精度的情况下大幅降低索引成本，并将三个多跳问答基准上的黄金链连通性提升至最高88.9%。 |
| [^26] | [Diversity Is Measured, Not Assumed: Generating Memory Evaluations from Real Order Histories](https://arxiv.org/abs/2612.04967) | 该论文提出了PantryBenchGen流水线，能够从真实订单历史中大规模自动生成具有可测量多样性的消费者记忆评估基准，并将记忆质量评估与下游智能体行为解耦。 |
| [^27] | [Directed Upstream Learning: Steering Auxiliary Models for Frozen Recommenders](https://arxiv.org/abs/2612.04678) | 提出有向上游学习（DUL）方法，在下游推荐排序器保持冻结的前提下，通过推荐监督引导并结合语义锚点与几何锚点约束，将独立开发的上游模型适配为对下游的补充，避免了直接微调导致的过度特化问题，并在4个下游架构和13个数据集的全部52种设置中均取得性能提升。 |
| [^28] | [Ontology-Compiled 2D Clinical State Fields with Bidirectional Diffusion Encoders for Zero-Training Cross-Ontology Medical Coding](https://arxiv.org/abs/2611.30218) | 该论文提出无词表框架OCSF，通过将临床文档编码为固定维度的二维状态矩阵，并利用离线编译的Tikhonov反卷积算子匹配任意目标本体，实现了无需重新训练、数秒内即可切换医学编码词表的零训练跨本体医学编码。 |
| [^29] | [Controlled Knowledge Engineering for Taxonomy Induction with Tool-Grounded LLM Agents and Runtime-Adaptive Policies](https://arxiv.org/abs/2611.13966) | 本文提出TIGA架构，将分类体系归纳形式化为显式状态与受约束动作空间上的迭代决策过程，借助可执行的分类编辑工具、记录调用与理由的记忆机制以及运行时自适应策略，克服LLM自由生成中的实体幻觉与无效层次关系，实现完整、结构有效且语义连贯的自动分类体系构建。 |
| [^30] | [OneTrans-V2: Unifying Retrieval, Pre-rank, and Fine-rank with One Transformer in Industrial Recommender](https://arxiv.org/abs/2609.28589) | OneTrans-V2用一个共享Transformer统一工业推荐系统的召回、粗排和精排三个级联阶段，实现一次用户序列编码、联合训练、精排到粗排的模型内知识蒸馏以及稀疏MoE扩展。 |
| [^31] | [Glyph: A Multi-Strategy Agentic System for Column Description and Sensitivity-Ontology Tagging of Enterprise Data Catalogs](https://arxiv.org/abs/2609.10430) | 本文提出Glyph生产级系统，将列描述生成与敏感性本体标注建模为协作式LLM智能体，通过基于管道源代码的主动检索增强生成和三种并行标注策略，解决企业数据目录的文档欠账问题。 |
| [^32] | [DynaKRAG: A Unified Framework for Learnable Evidence Control in Multi-Hop Retrieval-Augmented Generation](https://arxiv.org/abs/2607.06507) | DynaKRAG提出了一个统一框架，通过学习状态条件策略动态控制证据获取与答案生成，显著提升了多跳RAG的效率与准确性。 |
| [^33] | [Public Sentiment Analysis of Traffic Management Policies in Knoxville: A Social Media Driven Study](https://arxiv.org/abs/2512.03103) | 本研究通过VADER情感分析和LDA主题建模对Twitter和Reddit上7906条帖子进行分析，揭示了诺克斯维尔市交通管理政策引发的以负面为主的公众情感，并证明社交媒体可作为交通政策的实时公众舆情监测工具。 |

# 详细

[^1]: 查询似然：三十年之后

    Query Likelihood, Three Decades Later

    [https://arxiv.org/abs/2612.25077](https://arxiv.org/abs/2612.25077)

    本文重新审视了近三十年前Ponte和Croft提出的查询似然检索方法，并提出了tQL（transformer查询似然），利用仅经过下一词元预训练的“纯”transformer语言模型以无监督方式直接估计查询似然，检验现代语言模型下查询似然的有效性。

    

    近三十年前，Ponte和Croft提出了一种基于语言建模的信息检索方法，将相关性重新解释为查询生成概率。该方法的核心是查询似然的估计：即由文档D估计出的语言模型（LM）“生成”所观测到的查询Q的概率 $\Pr(Q \mid D)$。尽管自Ponte和Croft的工作以来语言模型已取得了长足的进步，但该领域已在很大程度上放弃了这一方法。在本文中，我们重新审视查询似然，并提出一个简单的问题：当使用现代transformer语言模型进行估计时，查询似然的有效性究竟如何？为了忠实于Ponte和Croft原始方法的无监督特性，我们使用一个仅在非结构化文本上进行过下一词元预训练的“纯”语言模型。为此，我们提出了transformer查询似然，它使用解码器直接估计查询似然。

    arXiv:2612.25077v1 Announce Type: new  Abstract: Nearly three decades ago, Ponte and Croft proposed a language modeling approach to information retrieval where relevance was reinterpreted in terms of query generation probabilities. At the core of their approach was the estimation of query likelihood: the probability $\Pr(Q \mid D)$ that a language model (LM) estimated from a document $D$ would "generate" the observed query $Q$. While language models have advanced considerably since Ponte and Croft's work, the field has largely moved away from this approach. In this paper, we revisit query likelihood, asking a simple question: How effective is query likelihood when estimated with modern transformer LMs? To stay true to the unsupervised nature of Ponte and Croft's original approach, we use a "pure" LM that has undergone only next-token pre-training on unstructured text. To this end, we introduce transformer Query Likelihood (tQL), which estimates query likelihood directly using a decoder
    
[^2]: 无损不是基准测试分数：面向智能体记忆的出现性契约与存储审计

    Lossless Is Not a Benchmark Score: An Occurrence Contract and Storage Audit for Agent Memory

    [https://arxiv.org/abs/2612.25039](https://arxiv.org/abs/2612.25039)

    该论文为智能体记忆插件提出了“出现性契约”与存储审计方法，用以证明 LCM-X 插件既不丢失宿主对话记录中的任何一次消息出现，也不会在存储中留下静默的重复副本。

    

    嵌入在另一个智能体运行框架中的记忆插件并不拥有对话记录：宿主会对它进行重放、重试、合并与重启。这样的插件如何证明自己既不丢失任何消息，也不会存储静默的副本？我们的答案是：基于对“一次消息出现”的定义，以及将其存储内容与宿主对话记录进行比对的审计。我们针对 LCM-X——我们为 Hermes Agent 开发的无损上下文管理（LCM）插件（截至 v0.30.4 版本）——给出了这两者。我们将无损性的“保留”部分表述为一个出现性契约：宿主对话记录中的每一次出现都必须被存储，重放不应产生新的出现，而在存疑时倾向于保留带标记的副本；部分情形仍未解决。针对一个桩宿主，其测试用例复现了一个已知的线上缺陷：一条缺少时间戳或消息 ID 的变更回复未被存储。在真实网关上的十二次对话中，最终对话记录的每一行都有对应的存储匹配，但重试、撤销与外部投递常常留下可见的第二副本。（摘要原文在此处截断）

    arXiv:2612.25039v1 Announce Type: cross  Abstract: A memory plugin inside another agent's harness does not own the transcript: the host replays, retries, merges and restarts it. How can such a plugin show that it loses no message and stores no silent copy? Our answer: against a definition of one message occurrence and an audit of its store against the host's transcript. We give both for LCM-X, our Lossless Context Management (LCM) plugin for Hermes Agent, through v0.30.4. We state the retention half of losslessness as an occurrence contract: each occurrence in the host's transcript is stored, a replay creates none, and doubt favours a marked copy; some cases stay open. Against a stub host, its cases reproduced one known shipped loss: a changed reply without timestamp or message id was not stored. In twelve chats on a real gateway, every final-transcript row had a stored match, but retries, undos and outside deliveries often left visible second copies. A storage audit of v0.30.4 and v0.
    
[^3]: 信息检索与RAG中的形式偏差：偏好、机制、缓解方法与挑战

    Form Bias in Information Retrieval and RAG: Preferences, Mechanisms, Mitigations, and Challenges

    [https://arxiv.org/abs/2612.24877](https://arxiv.org/abs/2612.24877)

    本综述系统梳理了信息检索与RAG中检索器因文档书写与呈现方式（而非内容本身）而产生的“形式偏差”现象，涵盖其偏好表现、形成机制、对下游生成与评估的影响、缓解方法及未来挑战。

    

    在搜索和检索增强生成（RAG）中，检索器决定了哪些文档能够到达用户或语言模型。越来越多的研究表明，检索器还会根据文档的书写或呈现方式来评分，我们将这种倾向称为形式偏差。检索器可能偏好模型生成的文本而非人类撰写的文本，偏好短段落而非长段落，偏好置于文档前部的证据，偏好字面词项重叠，以及偏好特定的表面格式。这些偏好会向下游传播：它们影响生成器阅读和引用哪些来源，决定当生成页面进入语料库后还有多少人类撰写的内容保持可见，以及评估对系统得出何种结论。尽管实证证据丰富，但这些证据分散在各个研究之间——这些研究在不同语料库和指标上测试孤立的信号，而用语言模型重写页面会同时改变其来源、长度、风格和流畅度。本综述对这一文献进行了系统组织……（原文截断）

    arXiv:2612.24877v1 Announce Type: new  Abstract: Retrievers decide which documents reach a user or a language model in search and retrieval-augmented generation (RAG). A growing body of work shows that retrievers also score documents by how they are written or presented, a tendency we call form bias. They may favor model-generated text over human text, short passages over long ones, evidence placed early in a document, literal term overlap, and particular surface formats. These preferences propagate downstream: they shape which sources a generator reads and cites, how much human-written content remains visible as generated pages enter the corpus, and what an evaluation concludes about a system. Although the empirical evidence is extensive, it remains scattered across studies that test isolated signals on different corpora and metrics, while rewriting a page with a language model simultaneously alters its provenance, length, style, and fluency. This survey organizes the literature by th
    
[^4]: CoSearch：面向基于图的向量搜索的内存与SSD跨设备协同估计

    CoSearch: Cooperative Estimation across Memory and SSD for Graph-Based Vector Search

    [https://arxiv.org/abs/2612.24657](https://arxiv.org/abs/2612.24657)

    CoSearch通过协同融合内存中点编码与SSD父记录边编码的估计（基于统一无偏内积估计器CoEst），在图向量搜索中大幅降低内存占用和随机I/O次数，实现更高的查询吞吐量。

    

    基于SSD的图搜索使用紧凑的内存内编码来筛选待检索的向量记录，但更长的编码虽能改善路由效果，却以占用整个数据集范围的内存为代价。我们提出了CoSearch，它将内存中点编码的估计与随父节点SSD记录一同存储的边编码的估计相结合。CoSearch建立在CoEst之上，CoEst是一个具有方差和概率界的统一无偏内积估计器，可指导码本设计与融合。由于边信息来自多个父节点，CoSearch在发出SSD读取之前逐步细化候选对象的优先级。独立可调的点编码和边编码预算使SSD信息能够弥补过短或缺失的点编码。在完全没有点编码的情况下，CoSearch在95%召回率的top-100搜索中实现了约为PipeANN两倍的几何平均QPS，同时峰值搜索内存减少60-88%。在相同的标准点编码预算下，其随机I/O操作比PipeANN减少15-74%。

    arXiv:2612.24657v1 Announce Type: cross  Abstract: SSD-based graph search uses compact in-memory codes to select vector records for retrieval, but longer codes improve routing at the cost of collection-wide memory. We present CoSearch, which combines estimates from point codes in memory and edge codes stored with parent SSD records. CoSearch builds on CoEst, a unified unbiased inner-product estimator with variance and probability bounds that guide codebook design and fusion. As edge information arrives from multiple parents, CoSearch incrementally refines candidate priorities before issuing SSD reads. Independently adjustable point and edge budgets let SSD information compensate for short or absent point codes. With no point codes, CoSearch achieves about twice the geometric-mean QPS of PipeANN at 95% recall for top-100 search while using 60-88% less peak search memory. At matched standard point-code budgets, it performs 15-74% fewer random I/Os than PipeANN.
    
[^5]: 基于大语言模型与推理的技能差距检测与培训推荐框架

    A Framework for Skill Gap Detection and Training Recommendation Using Large Language Models and Reasoning

    [https://arxiv.org/abs/2612.24647](https://arxiv.org/abs/2612.24647)

    该论文提出了一种将大语言模型与符号推理相结合的两阶段混合人工智能框架，利用ESCO职业分类体系实现技能差距检测和面向个人需求的个性化培训推荐。

    

    在一个由自动化和数字化转型塑造的劳动力市场中，终身学习对于保障就业能力和劳动力韧性至关重要。然而，两大挑战制约了有效的技能提升与再培训：一是识别不断演变的职业所需的能力，二是选择与个人学习需求相匹配的培训机会。招聘广告、简历和课程描述中往往包含隐含、模糊或不一致的技能表述，使得大规模的能力匹配变得困难。为解决这一问题，我们提出了一种面向劳动力发展应用中个性化学习推荐的混合人工智能框架。所提出的方法分两个阶段将生成式人工智能与符号推理相结合。首先，大语言模型利用欧洲技能、能力、资格与职业分类（ESCO）中的概念对职位和培训文档进行语义增强……

    arXiv:2612.24647v1 Announce Type: new  Abstract: In a labor market shaped by automation and digital transformation, lifelong learning is essential for employability and workforce resilience. However, two major challenges limit effective upskilling and reskilling: identifying the competencies required for evolving occupations and selecting training opportunities aligned with individual learning needs. Job advertisements, resumes, and course descriptions often contain implicit, ambiguous, or inconsistent references to skills, making competency matching difficult at scale. To address this problem, we propose a hybrid artificial intelligence framework for personalized learning recommendation in workforce development applications. The proposed method combines generative artificial intelligence with symbolic reasoning in two stages. First, large language models enrich job and training documents with concepts from the European Skills, Competences, Qualifications and Occupations classification
    
[^6]: 通过生成式多模态大语言模型的查询重构实现文化遗产藏品的组合图像检索

    Composed Image Retrieval for Cultural Heritage Collections through Query Reformulation with Generative Multimodal Large Language Models

    [https://arxiv.org/abs/2612.24609](https://arxiv.org/abs/2612.24609)

    本文提出一种生成式单模态组合图像检索方案，利用多模态大语言模型将参考图像和文本修饰词重构为统一的自然语言查询描述，再结合 OpenCLIP 等先进检索模型，为文化遗产藏品检索提供了新思路，并探索了结构化元数据对检索效果的提升作用。

    

    组合图像检索旨在通过将参考图像与描述期望语义变化的文本修饰词相结合，从图像库中检索目标图像。虽然近期的组合图像检索方法主要在共享的多模态嵌入空间中执行任务，本文针对文化遗产藏品实证研究了一种生成式单模态的表述方式。基于一个专为画廊、图书馆、档案馆和博物馆藏品设计的组合图像检索基准，我们评估了所提流程的有效性：该流程利用生成式多模态大语言模型将参考图像和文本修饰词转换为统一的自然语言描述。随后，生成的描述由最先进的检索模型（如 OpenCLIP）进行编码，以针对藏品中的图像执行图像检索。此外，我们还考察了结构化藏品元数据在提升检索效果中的作用。

    arXiv:2612.24609v1 Announce Type: new  Abstract: Composed Image Retrieval (CIR) aims to retrieve target images from an image gallery by combining a reference image with a textual modifier describing desired semantic changes. While recent CIR approaches operate primarily in a shared multimodal embedding space to perform CIR tasks, this paper empirically investigates a generative single-modality formulation for cultural heritage collections. Using a CIR benchmark designed for Galleries, Libraries, Archives, and Museums (GLAM) collections, we evaluate the effectiveness of our pipeline that converts reference images and textual modifiers into unified natural language descriptions via generative Multimodal Large Language Models (MLLMs). The generated descriptions are subsequently encoded by state-of-the-art retrieval models, such as OpenCLIP, to perform image retrieval against images in the collection. In addition, we examine the role of structured collection metadata in improving retrieval
    
[^7]: SciHelix：面向科学智能体异构知识组合的角色感知证据路由

    SciHelix: Role-Aware Evidence Routing for Heterogeneous Knowledge Composition in Scientific Agents

    [https://arxiv.org/abs/2612.24405](https://arxiv.org/abs/2612.24405)

    SciHelix是一个角色感知的路由插件，通过学习将资源间的输入-输出匹配与语义相关性相结合，帮助科学智能体跨领域发现并补充计划中缺失的异构知识资源，在五个基准测试上显著提升准确率同时保持稳定性。

    

    科学智能体可能检索到正确的公式，却忽略了能够提供缺失输入的工具，尤其是当该工具来自其他领域且使用不同术语时。我们提出了SciHelix，一个角色感知的路由插件，它跨来源、领域和知识类型搜索那些输出可以补充现有选择器计划中缺失输入的资源。通过成对的求解器试验，SciHelix学会将这些输入-输出匹配与语义相关性相结合，以判断计划是否充分，以及在需要时应添加哪个资源。在与Qwen3.5-9B智能体进行的21,840次成对运行中，SciHelix在五个基准测试上将准确率提升0.88至3.63个百分点，其中511次成功纠正中有391次涉及异构证据。该智能体在每个基准测试上至少保留了96.3%的初始正确答案，且尽管总token使用量增加了46.4%，仍有59.3%的运行未使用额外token。SciHelix因此有助于科学智能体更有效地组合异构知识。

    arXiv:2612.24405v1 Announce Type: new  Abstract: Scientific agents may retrieve the right formula yet overlook a tool that supplies a missing input, especially when the tool comes from another field and uses different terminology. We introduce SciHelix, a role-aware routing plug-in that searches across sources, domains, and knowledge types for resources whose outputs can supply inputs missing from an existing selector's plan. From paired solver trials, SciHelix learns to combine these input-output matches with semantic relevance to decide whether the plan suffices and, if needed, which resource to add. In 21,840 paired runs with a Qwen3.5-9B agent, SciHelix raises accuracy by 0.88 to 3.63 percentage points across five benchmarks, with heterogeneous evidence involved in 391 of 511 successful corrections. The agent retains at least 96.3% of initially correct answers on each benchmark, and 59.3% of runs use no extra tokens despite a 46.4\% increase in total token use. SciHelix thus helps 
    
[^8]: AISS：面向飞机过站保障作业与事件确认的本体

    AISS: An Ontology for Aircraft Turnaround Operations and Event Confirmation

    [https://arxiv.org/abs/2612.24231](https://arxiv.org/abs/2612.24231)

    本文提出AISS本体，用OWL语义模型表示飞机过站地面作业的依赖关系、资源需求和事件来源资质，并证明要求有资质操作员报告或双独立传感器印证可将错误的作业就绪决策从五次降至一次。

    

    在飞机过站（地面停留）期间，机场各合作方需要知道哪些作业可以继续进行、这些作业需要哪些资源，以及哪些证据能够确认其前提条件已经满足。我们提出了机场信息语义方案（AISS），这是一个OWL本体，用于表示地面作业、其依赖关系和资源需求，以及报告事件的各类信息来源。五项能力查询在一个合成的过站场景中返回了预期的答案。另一项覆盖十个合成案例的比较展示了来源资质和传感器独立性如何影响作业就绪决策：接受来自有资质操作员的报告或来自两个独立传感器的相互印证，仅产生一次错误的就绪决策，而接受任何正面报告时则产生五次错误的就绪决策。一项资源分配仿真展示了两个规划器如何使用相同的事件和资源描述。（注：原文摘要在此处截断）

    arXiv:2612.24231v1 Announce Type: new  Abstract: During aircraft turnaround, airport partners need to know which operations can proceed, which resources they require, and what evidence confirms that their prerequisites have been met. We present the Airport Information Semantic Scheme (AISS), an OWL ontology that represents ground operations, their dependencies and resource requirements, and the sources that report events. Five competency queries returned the expected answers for a synthetic turnaround scenario. A separate comparison across ten synthetic cases showed how source qualification and sensor independence affected readiness decisions. Accepting a report from a qualified operator or corroboration from two independent sensors yielded one false readiness decision, compared with five when any positive report was accepted. A resource allocation simulation illustrates how two planners can use the same event and resource descriptions. The evaluation establishes these capabilities for
    
[^9]: 反馈粒度如何塑造平均精度的样本阈值

    How Feedback Granularity Shapes Sample Thresholds for Average Precision

    [https://arxiv.org/abs/2612.24073](https://arxiv.org/abs/2612.24073)

    该论文刻画了反馈粒度（每条记录揭示的正样本子集大小分布 R）如何决定达到相同平均精度提升所需的样本量：当采样率 c 不超过阈值 1/𝔼[R(R−1)] 时，期望 AP 相对极小极大极限 b=2/(p+1) 的超出量以 1/log n 的速度衰减，而超过阈值后衰减速度骤降为 log log log n/log log n，并给出了在后者情形下保证超出量 Ω((log n)^(−1/3)) 的确定性多项式时间排序构造算法。

    

    两种日志策略在平均意义上可以保留相同数量的正标签，但在获得相同的平均精度（AP）提升时却需要不同的样本量。我们研究了从 ⌊cn⌋ 条独立记录中学习到的对 n 个项目的排序。每条记录揭示其 p 个正样本中的一个均匀子集，其大小 R≥2 为独立抽取。对于固定的 p、c 以及相等的项目边际，期望 AP 与最优总体 AP 之间的极小极大比率趋向于 b=2/(p+1)。当 c ≤ 1/𝔼[R(R−1)] 时，超出 b 的部分量级为 1/log n；当 c 高于此阈值时，量级为 log log log n / log log n。在后一种情形下，一种确定性多项式时间搜索算法在相继的排名区间中放置不同大小的密集组，保证超出量达到 Ω((log n)^(−1/3))。我们还获得了该情形下随允许边际偏差 d 变化的匹配统计界限。对于固定的 d>0，每条记录中均匀采样一个正样本所得到的计数可达到……（原文摘要在此处被截断）

    arXiv:2612.24073v1 Announce Type: new  Abstract: Two logging policies can retain the same number of positive labels on average yet require different sample sizes for the same gain in average precision (AP). We study one ranking of $n$ items learned from $\lfloor cn\rfloor$ independent records. Each record reveals a uniform subset of its $p$ positives, with size $R\ge2$ drawn independently. For fixed $p,c$ and equal item marginals, the minimax ratio of expected AP to optimal population AP tends to $b=2/(p+1)$. The excess over $b$ has order $1/\log n$ for $c\le 1/\mathbb{E}[R(R-1)]$ and $\log\log\log n/\log\log n$ above this threshold. In the latter regime, a deterministic polynomial-time search places dense groups of different sizes in successive rank intervals, guaranteeing excess $\Omega((\log n)^{-1/3})$. We also obtain matching statistical bounds in this regime as the allowed marginal deviation $d$ varies. For fixed $d>0$, counts from one uniformly sampled positive per record attain
    
[^10]: 钩子先行，玩法真实：游戏视频广告中个性化与玩法真实性的平衡

    Hook First, Play Real: Balancing Personalization and Gameplay Fidelity in Game Video Advertising

    [https://arxiv.org/abs/2612.23903](https://arxiv.org/abs/2612.23903)

    该论文提出 GameHook 多智能体框架，通过将个性化生成的广告钩子与真实游戏录像无缝结合，在保持玩法真实性的同时实现吸引目标用户的个性化游戏视频广告。

    

    游戏视频广告在短视频平台上吸引潜在玩家方面发挥着重要作用。现有的基于规则的编辑方法能够保留游戏玩法的真实性，但个性化和多样性有限；而直接生成视频广告则可能产生幻觉性的游戏画面与机制，从而误导用户。为了平衡这两个目标，我们提出了一种混合生成范式，将个性化生成的广告钩子与真实的游戏录像相结合，在不损害玩法真实性的前提下，制作引人入胜且符合用户兴趣的广告。为实现这一目标，我们提出了 GameHook——一个以钩子为中心的多智能体框架，负责协调个性化钩子的生成及其与真实游戏内容的无缝融合。具体而言，GameHook 在群体层面建模用户偏好，并利用专门的智能体共同规划广告叙事、生成并优化个性化钩子，以及合成连贯的视听内容。

    arXiv:2612.23903v1 Announce Type: cross  Abstract: Game video advertising plays an important role in attracting potential players on short-video platforms. Existing rule-based editing approaches preserve gameplay fidelity but offer limited personalization and diversity, whereas directly generating video ads may introduce hallucinated game visuals and mechanics, potentially misleading users. To balance these objectives, we introduce a hybrid generation paradigm that combines personalized generative hooks with authentic gameplay footage, enabling engaging, interest-aligned advertising without compromising gameplay fidelity. To achieve this, we propose GameHook, a hook-centric multi-agent framework that coordinates personalized hook generation and its seamless integration with authentic gameplay. Specifically, GameHook models user preferences at the group level and employs specialized agents to jointly plan ad narratives, generate and refine personalized hooks, and compose coherent audiov
    
[^11]: 通过融合互补视觉特征在历史照片档案库中检索地点

    Searching Places in Historical Photo Archives by Fusing Complementary Visual Features

    [https://arxiv.org/abs/2612.23898](https://arxiv.org/abs/2612.23898)

    该论文发现传统实例检索模型在历史照片上表现不佳，提出通过倒数排名融合与知识蒸馏两种方法融合地点识别、地理定位和通用图像表示模型的互补特征，并结合合成做旧图像的域适应微调，显著提升了历史照片档案库中同地点图像的检索效果。

    

    在历史档案库中查找同一建筑物或地点的其他照片，有助于元数据的丰富与检索。这通常被视为实例级图像检索问题，并用单一模型来解决，该模型生成的图像嵌入经过训练，能够在不同视角下匹配同一地点。然而，此类方法在历史照片集上的表现如何仍不清楚。我们假设在相关任务上训练的深度神经网络已经学习到了针对这一检索任务的互补特征。因此，本文研究了用于视觉地点识别、地理定位和通用图像表示的模型，并提出了两种融合这些模型以结合各自优势的方法：倒数排名融合与知识蒸馏。我们还提出了一种使用人工合成做旧图像进行域适应的微调方法。实验结果表明，实例检索模型在历史照片集上的表现确实明显较差。

    arXiv:2612.23898v1 Announce Type: new  Abstract: Finding other photographs of the same building or place in a historical archives supports metadata enrichment and search. This is usually treated as instance-level image retrieval and solved with a single model which generates an image embedding trained to match the same place across viewpoints. However, it remains unclear how well such approaches perform on historical photo collections. We hypothesise that deep neural networks trained on related tasks have learned complementary features for this retrieval task. In this paper, we therefore investigate models for visual place recognition, geolocation and general image representation and propose two methods of fusing these models to combine their strengths: reciprocal rank fusion and distillation. We also suggest a fine-tuning approach that uses synthetically aged images for domain adaptation. The experimental results show that instance-retrieval models indeed perform significantly worse o
    
[^12]: 固定惩罚探针下向量长度会改变MTEB分类任务的排名

    Vector length shifts MTEB classification rankings under a fixed-penalty probe

    [https://arxiv.org/abs/2612.23818](https://arxiv.org/abs/2612.23818)

    该论文发现MTEB分类任务的排名对向量长度敏感：将返回未归一化向量的模型以单位长度重新评分后，37个模型中有30个排名下降（最多下降58位），且共有715个模型对交换了顺序，表明向量长度会显著改变固定惩罚探针下的MTEB分类排名。

    

    用于文档路由和筛选的文本嵌入模型通常通过大规模文本嵌入基准（MTEB）来选择。其分类任务通过在每个类别的少量冻结向量上训练带有固定 $\ell_2$ 惩罚的逻辑回归探针来为模型打分，而将向量缩放 $c$ 倍等价于将该惩罚除以 $c^2$。对所有包含分类分数的254个英语模型进行审计后发现，58个模型根据其配置返回未归一化的向量，另有7个模型可能也是如此。通过基准自身的流程对其中37个模型重新评分，将每个向量归一化为单位长度（83%的官方任务分数在半分以内复现）。在单位长度下，所有37个模型在Banking77上的准确率均下降，而35个模型在TweetSentimentExtraction上的准确率上升。在七任务分类排名中，Kendall's $\tau_b$ 为0.955，共有715个模型对交换了排名顺序。37个模型中有30个排名下降，最多下降58位。

    arXiv:2612.23818v1 Announce Type: new  Abstract: Text-embedding models for routing and filtering documents are often chosen with the Massive Text Embedding Benchmark (MTEB). Its classification tasks score a model by training a logistic-regression probe with a fixed $\ell_2$ penalty on a few frozen vectors per class, and rescaling the vectors by $c$ is equivalent to dividing that penalty by $c^2$. An audit of the 254 English models with all classification scores finds 58 that return unnormalised vectors by their configuration and 7 more that probably do. Thirty-seven of them were re-scored through the benchmark's own pipeline with each vector normalised to unit length (83% of official task scores reproduce within half a point). At unit length, Banking77 accuracy falls for all 37 models and TweetSentimentExtraction accuracy rises for 35. In the seven-task classification ranking, Kendall's $\tau_b$ is 0.955 and 715 model pairs swap order. Thirty of the 37 models fall, by up to 58 places, 
    
[^13]: 大语言模型排序器值得吗？紧凑型微调排序器在两个金融检索任务上的表现

    Are LLM Rankers Worth It? Compact Fine-Tuned Rankers on Two Financial Retrieval Tasks

    [https://arxiv.org/abs/2612.23681](https://arxiv.org/abs/2612.23681)

    研究表明，紧凑的微调 MiniLM 排序器在专家标注充分的金融检索任务上可媲美甚至超越基于 GPT-5 的 LLM 排序流水线，其性能瓶颈主要在于证据可及性和标注覆盖率，而非排序器本身的规模。

    

    大语言模型（LLM）提供了灵活的相关性排序能力，但会带来高昂的推理成本。这种成本是否值得，还是监督学习能提供更经济的替代方案？我们研究了两个金融检索场景。在开放语料库基准 FiQA 上，对紧凑型 MiniLM 重排序器进行微调仅带来有限提升（最高 0.351 对比其预训练起点的 0.347 nDCG@10），这与证据可及性和监督标注的双重限制相一致：四分之一的测试查询在 BM25 前 100 个候选中没有任何已标注的相关段落，且这些候选中 98.7% 均未标注。已发表的 LLM 流水线 PRISM 在 FiQA 上的提升主要来自更强的检索器（OpenAI 文本嵌入），而非 GPT-5 的重排序。在 FinAgentBench 上——该任务的搜索范围限定在单一公司文件内，且专家对每个段落都进行了标注——我们的三模型 MiniLM 流水线在 50 支队伍中排名第二（0.723 nDCG@5），高于 PRISM（0.712）。

    arXiv:2612.23681v1 Announce Type: new  Abstract: Large language models (LLMs) offer flexible relevance ranking but impose substantial inference costs. Is this cost justified, or can supervised learning offer a more economical alternative? We study two financial retrieval settings. On FiQA, an open-corpus benchmark, fine-tuning a compact MiniLM reranker yields limited gains over its pretrained starting point (at most 0.351 versus 0.347 nDCG@10), consistent with limits on both evidence accessibility and supervision: a quarter of test queries have no labeled relevant passage among their BM25 top-100 candidates, and 98.7% of those candidates are unlabeled. PRISM, a published LLM pipeline, derives most of its FiQA gain from a stronger retriever (OpenAI text embeddings) rather than GPT-5 reranking. On FinAgentBench, where the search is confined to a single filing and experts label every passage, our three-model MiniLM pipeline placed second among 50 teams (0.723 nDCG@5), above PRISM (0.712),
    
[^14]: DocsQA：开发者支持中的文档检索与答案覆盖度基准测试

    DocsQA: A Benchmark for Documentation Retrieval and Answer Coverage in Developer Support

    [https://arxiv.org/abs/2612.23599](https://arxiv.org/abs/2612.23599)

    论文提出DocsQA基准，将真实开发者问题与文档页面及答案要求相链接，用于评估开发者支持智能体的文档检索与答案覆盖度，发现索引搜索智能体比文件系统智能体节省约60%的运行时token，但各智能体间的答案覆盖率无显著差异。

    

    开发者支持智能体必须查找产品文档，并解释解决某个问题所需的条件与步骤。仅检索到相关页面并不能说明答案涵盖了哪些步骤，也不能说明智能体消耗了多少token。我们提出了DocsQA——一个将GitHub Discussions中的467个真实问题与四个软件产品的4,860个文档页面相连接的基准测试，包含601个规范化的问题-页面标注以及1,926个由模型生成的答案要求。我们在两种搜索设置下评估了五个静态检索器，并使用共享的生成模型在1,401个回合上比较了三个智能体。在该开发数据池上，两个采用索引搜索的智能体比文件系统智能体少使用59.0-60.5%的运行时token。平均加权答案覆盖率介于71.1%至72.2%之间，且所有覆盖率差异的配对95%置信区间均包含零。在对同一批50个文档包的三次审查中，150个判断中有111个（74.0%）评定为……（原文摘要至此截断）

    arXiv:2612.23599v1 Announce Type: cross  Abstract: Developer-support agents must find product documentation and explain the conditions and steps needed to resolve a question. Retrieving a relevant page alone tells us little about which steps the answer covers or how many tokens the agent used. We introduce DocsQA, a benchmark linking 467 real questions from GitHub Discussions to 4,860 documentation pages across four software products, 601 normalized question-page labels, and 1,926 model-generated answer requirements. We evaluate five static retrievers in two search settings and compare three agents over 1,401 episodes with a shared generation model. On this development pool, the two agents with indexed search used 59.0-60.5% fewer runtime tokens than the filesystem agent. Mean weighted answer coverage ranged from 71.1% to 72.2%. All paired 95% intervals for coverage differences included zero. Across three reviews of the same 50 documentation packages, 111 of 150 judgments (74.0%) rated
    
[^15]: 计算字节，而非向量：在相同存储下，大量低比特向量胜过少量全精度向量

    Count Bytes, Not Vectors: At Equal Storage, Many Low-Bit Vectors Beat Few Full-Precision Ones

    [https://arxiv.org/abs/2612.23342](https://arxiv.org/abs/2612.23342)

    该论文发现在相同存储预算下，用k-means将每页向量合并为更多的1-2比特低精度质心，在检索效果上全面优于存储少量全精度向量，且在任何预算下均无其他压缩方法能显著超越这一策略。

    

    延迟交互检索器（如ColPali）每页存储约一千个向量，以bf16格式总计258 KB。一页的大小（以比特计）等于向量数量 × 每个向量的维度 × 每个维度的比特数，因此压缩器可以减少这三个因素中的任何一个。在维度由检索器固定的情况下，大多数压缩器要么保留更少的向量，要么以更少的比特存储每个向量，并且仅在该单一维度上进行评估。我们在每页相同字节数（从256字节到16 KB）的条件下比较各种压缩器。当k-means将每页的向量合并为质心时，在每维度1-2比特的条件下存储更多质心，在高达4 KB的所有预算下都优于以bf16存储更少质心。在ViDoRe v1的1 KB设置下，1比特的64个质心比bf16的4个质心的nDCG@5得分高出12.6分。这一效果在另一个检索器以及ViDoRe v2和v3上同样成立。在我们测试的所有压缩器中，无论是剪枝、合并还是量化，都没有在任何预算下显著超越使用1比特质心的k-means。

    arXiv:2612.23342v1 Announce Type: new  Abstract: Late-interaction retrievers such as ColPali store about a thousand vectors per page, totalling 258 KB in bf16. A page's size in bits is its number of vectors x dimensions per vector x bits per dimension, so a compressor can reduce any of the three. With the dimensions fixed by the retriever, most compressors either keep fewer vectors or store every vector in fewer bits, and are evaluated on that axis alone. We compare compressors at equal bytes per page, from 256 B to 16 KB. When k-means merges each page's vectors into centroids, storing more centroids at 1-2 bits per dimension beats storing fewer centroids in bf16 at every budget up to 4 KB. On ViDoRe v1 at 1 KB, 64 centroids at 1 bit score 12.6 nDCG@5 points above 4 centroids in bf16. The effect holds for a second retriever and on ViDoRe v2 and v3. No compressor we test, whether it prunes, merges or quantises, significantly beats k-means with 1-bit centroids at any budget.
    
[^16]: FlourishFinder：面向中世纪钢笔花饰的专家引导相似性搜索

    FlourishFinder: Expert-Guided Similarity Search for Medieval Pen Flourishing

    [https://arxiv.org/abs/2612.23094](https://arxiv.org/abs/2612.23094)

    该论文提出FlourishFinder网页应用，将基于孪生神经网络的度量学习与专家人机协同反馈相结合，实现中世纪手稿钢笔花饰图案的相似性检索，并提供可视化解释与模型持续微调能力。

    

    对中世纪手稿中钢笔花饰的人工分析是一项耗时的工作，随着数字化进程不断扩大可获得历史资料的规模，这一任务愈发难以持续。我们提出了FlourishFinder，这是一个网页应用程序，通过度量学习和人机协同反馈，支持领域专家进行基于相似性的钢笔花饰图案检索。该系统将手稿页面扫描件分割为图像块，使用孪生神经网络对其进行嵌入，并检索视觉上相似的花饰图案。相似特征激活图为检索到的匹配结果提供可视化解释，同时专家反馈被用于模型的周期性微调。与领域专家开展的初步可用性评估表明，该系统广受好评，为专家引导的标注与改进工作流程提供了实用基础。FlourishFinder证明了度量学习与专家反馈相结合是一种可行的方法。

    arXiv:2612.23094v1 Announce Type: cross  Abstract: The manual analysis of pen flourishing in medieval manuscripts is a time-intensive task that becomes increasingly difficult to sustain as digitization efforts expand the volume of accessible historical material. We present FlourishFinder, a web application that supports domain experts in similarity-based retrieval of pen flourish motifs through metric learning and human-in-the-loop feedback. The system segments manuscript page scans into patches, embeds them using a Siamese Neural Network, and retrieves visually similar motifs. Similar Feature Activation Maps provide visual explanations of retrieved matches, while expert feedback is used for periodic model fine-tuning. A preliminary usability assessment with domain experts indicates that the system is well-received, providing a practical basis for expert-guided annotation and refinement workflows. FlourishFinder demonstrates that metric learning combined with expert feedback is a viabl
    
[^17]: 使用 Jev 进行网页抓取：基于结构化决策的混合式网页信息抽取

    Scraping with Jev: hybrid web extraction with structured decisions

    [https://arxiv.org/abs/2612.23053](https://arxiv.org/abs/2612.23053)

    提出一种混合式网页信息抽取框架：以结构化决策模型 Jev 的质量标志作为调度器，对“健康”页面使用经典的确定性包装器抽取、其余页面再回退到 LLM 抽取，从而在 SWDE 八个垂直领域上以远低于纯 LLM 方案的成本取得 0.709 的平均 F1。

    

    越来越多的生产级数据管道、检索系统和语言模型智能体依赖于从公共网页中抽取的结构化信息。目前主流的实现方式是对每个页面调用一次大语言模型（LLM）来生成带类型的记录，这相当于用推理负载替代了解析负载：成本随流量增长，输出在不同运行之间不一致，而且模型偶尔会输出源页面上并不存在的值。我们重新审视了经典的监督式包装器归纳方法，并将其与结构化决策模型 Jev 相结合，其类型化的质量标志不仅作为信号，更被用作调度器：被 Jev 标记为“健康”的页面由确定性抽取器返回结果，其余页面则交由 LLM 重新抽取。在涵盖 SWDE 全部八个垂直领域的 8,000 个留出测试页面上，这种调度式混合方法达到了平均每页 F1 值 0.709，而单独使用确定性抽取器仅为 0.591，单独使用零样本 gpt-4o-mini 仅为 0.556（在相同的……原文摘要至此截断）。

    arXiv:2612.23053v1 Announce Type: cross  Abstract: A growing fraction of production data pipelines, retrieval systems, and language-model agents depend on structured information extracted from the public web. The dominant implementation calls a large language model (LLM) once per page to produce typed records. This substitutes inference workload for parsing workload: cost scales with traffic, outputs vary across runs, and the model occasionally emits values absent from the source page. We revisit classical supervised wrapper induction and pair it with a structured decision model (Jev) whose typed quality flag is used not just as a signal but as a dispatcher: pages Jev marks "healthy" are returned by the deterministic extractor; the rest are re-extracted with an LLM. On 8,000 held-out pages across all eight SWDE verticals, the dispatched hybrid achieves mean per-page F1 of 0.709, versus 0.591 for the deterministic extractor alone and 0.556 for zero-shot gpt-4o-mini alone through the sam
    
[^18]: W3alpha：面向效用驱动的 Web3 推荐与交易回测的新闻到 Alpha 基准

    W3alpha: A News-to-Alpha Benchmark for Utility-Driven Web3 Recommendation and Trading Backtesting

    [https://arxiv.org/abs/2612.23017](https://arxiv.org/abs/2612.23017)

    提出 W3α 基准，首次将 Web3 新闻推荐与量化交易回测相结合，通过下游经济效用而非仅点击率来评估推荐价值。

    

    推荐系统已成为现代新闻平台不可或缺的组成部分，传统上通常以点击率等参与度指标为优化目标（例如微软新闻和今日头条）。随着新闻推荐扩展到 Web3 等专业领域——在这些领域中信息具有高度的时间敏感性和决策导向性——仅凭排序质量已无法完整反映推荐的价值，因此需要对下游经济效用进行补充性评估。为填补这一空白，我们提出了 W3α，一个基于工业级 Web3 信息平台构建的新闻到 Alpha 基准。该基准涵盖四年间人工精选的新闻以及多样化的用户交互，并带有与市场数据对齐的毫秒级精度时间戳。除了标准的推荐基准测试之外，W3α 还提供了一套定量交易评估协议，将推荐的新闻转化为结构化情感上下文，并衡量由此产生的下游效用……

    arXiv:2612.23017v1 Announce Type: cross  Abstract: Recommender systems have become an integral part of modern news platforms and have traditionally been optimized for engagement metrics such as click-through rate (e.g., Microsoft News and Toutiao). As news recommendation extends to specialized domains such as Web3, where information is highly time-sensitive and decision-oriented, ranking quality alone provides an incomplete view of recommendation value, motivating complementary evaluation of downstream economic utility. To address this gap, we introduce W3{\alpha}, a News-to-Alpha benchmark built from an industrial Web3 information platform. It spans four years of manually curated news and diverse user interactions, with millisecond-resolution timestamps aligned with market data. Beyond standard recommendation benchmarking, W3{\alpha} provides a quantitative trading evaluation protocol that converts recommended news into structured sentiment context and measures downstream utility unde
    
[^19]: 一次理解，多次检索：SAADI 用于长文档中分布式证据的单遍检索

    Understand Once, Retrieve Many Times: SAADI for Single-Pass Retrieval of Distributed Evidence in Long Documents

    [https://arxiv.org/abs/2612.23014](https://arxiv.org/abs/2612.23014)

    提出 SAADI 方法，在索引阶段预先构建与查询无关的文档状态（包含活跃实体记忆和层次化摘要），使单遍 top-k 检索器无需查询时的 LLM 调用即可高效检索长文档中分散的分布式证据。

    

    当相关证据分散在远距离的段落中或需要多跳推理时，长文档检索尤其具有挑战性，特别是在检索预算有限的情况下。单遍 top-k 检索器在查询时具有可预测的计算量和延迟，而智能体系统则通过多步骤阅读文档来追求更高的召回率。我们将渐进式文档理解迁移到索引阶段，使单遍 top-k 检索器无需查询时的 LLM 调用或自适应轨迹即可加以利用。SAADI（Stateful Accumulation of Document Information，文档信息的有状态累积）通过对每个文本块进行一次状态更新调用，构建一个与查询无关的文档状态，其中包含活跃实体记忆和前缀内容的层次化摘要。原始文本块仍然作为检索单元和证据单元。在查询时，辅助记忆和摘要分数与稀疏或稠密的基础检索器在单遍 top-k 过程中进行融合。包括摘要折叠在内的所有索引阶段调用次数在任何查询到来之前就已固定。

    arXiv:2612.23014v1 Announce Type: cross  Abstract: Long-document retrieval is challenging when relevant evidence is spread across distant passages or multiple hops especially under a limited retrieval budget. Single-pass top-k retrievers have predictable compute and latency at query time, whereas agentic systems pursue higher recall by reading a document over several steps. We move progressive document understanding to index time so that a single-pass top-k retriever can use it without query-time LLM calls or adaptive trajectories. SAADI(Stateful Accumulation of Document Information) builds a query-agnostic document state with one state-update call per chunk, using an active-entity memory and a hierarchical summary of the prefix. The original chunks remain the retrieval and evidence units. At query time, auxiliary memory and summary scores are fused with a sparse or dense base retriever in a single top-k pass. Index-time calls, including summary folds, are fixed before any query arrive
    
[^20]: 如果推荐系统是电路会怎样？

    What If Recommender Systems Were Circuits?

    [https://arxiv.org/abs/2612.22996](https://arxiv.org/abs/2612.22996)

    提出CiRe——一种用非负平方电路取代点积的即插即用交互头，使推荐系统支持可处理的概率推断与最大似然训练（无需负采样），并在九种架构和五个数据集上频繁取得相当或更优的top-k排序性能。

    

    推荐系统的研究主要集中于学习更丰富的用户与物品表示以及设计新颖的目标函数，而许多方法仍然将用户-物品交互建模为通过点积实现的简单分解。我们从概率视角重新审视这一分解组件，探究它能否在不重新设计底层推荐架构的前提下，支持可处理的概率推断与学习。为此，我们提出了CiRe，一种即插即用的交互头，它用非负平方电路取代常用的点积，从而提供了一个可用最大似然训练的可处理生成模型，避免了负采样，并支持对用户-物品交互的概率查询。我们在九种推荐架构和五个数据集上的实验表明，CiRe经常能够达到或超越top-k排序性能，并在……（原文摘要此处截断）

    arXiv:2612.22996v1 Announce Type: cross  Abstract: Recommender system research largely focused on learning richer user and item representations and designing novel objective functions, while many approaches still model user-item interactions as a simple factorization realized via a dot product. We revisit this factorised component from a probabilistic perspective, asking whether it can support tractable probabilistic inference and learning, without redesigning the underlying recommender architecture. To this end, we introduce CiRe, a plug-in interaction head that replaces the usual dot product with a nonnegative squared circuit, thus delivering a tractable generative model that can be trained with maximum likelihood, avoiding the use of negative sampling and supporting probabilistic queries over user--item interactions. We show that across nine recommender architectures and five datasets, CiRe frequently matches or improves top-$k$ ranking performance with the strongest results combini
    
[^21]: RoSC：面向跨模态检索的鲁棒语义通信

    RoSC: Robust Semantic Communication for Cross-Modal Retrieval

    [https://arxiv.org/abs/2612.22995](https://arxiv.org/abs/2612.22995)

    提出RoSC框架，通过轻量级共享残差适配器和SNR感知噪声注入策略，在不修改预训练编码器的前提下，显著提升了无线信道中跨模态检索对信道噪声的鲁棒性。

    

    在失真无线信道上进行跨模态检索仍然是语义通信（SemCom）系统中的一个关键挑战。尽管CLIP等模型在干净条件下能够取得优异的检索性能，但当信道噪声破坏跨模态相似性关系时，其性能会显著下降，尤其是在低信噪比（SNR）情况下。为解决这一问题，我们提出了鲁棒语义通信，这是一个无需修改预训练编码器即可提升跨模态检索噪声鲁棒性的框架。具体而言，RoSC采用轻量级共享残差适配器在传输前对语义特征进行精炼，提升其对信道失真的适应性，同时保持跨模态对齐。我们进一步在训练过程中引入了批级别的SNR感知噪声注入策略，使模型能够在无需针对特定SNR进行微调的情况下，泛化到广泛的SNR条件。

    arXiv:2612.22995v1 Announce Type: cross  Abstract: Cross-modal retrieval over distorted wireless channels remains a key challenge in semantic communication (SemCom) systems. Although models such as CLIP achieve strong retrieval performance under clean conditions, their performance degrades substantially when channel noise disrupts cross-modal similarity relationships, particularly in low-SNR regimes. To address this issue, we propose Robust Semantic Communication (RoSC), a framework that improves the noise resilience of cross-modal retrieval without modifying pretrained encoders. Specifically, RoSC employs a lightweight shared residual adapter to refine semantic features before transmission, improving their adaptability to channel distortion while preserving cross-modal alignment. We further introduce a batch-level SNR-aware noise injection strategy during training, enabling the model to generalize across a wide range of SNR conditions without SNR-specific fine-tuning. RoSC is backbone
    
[^22]: 级联平衡优化：面向电商相关性建模的规则交互学习

    Cascade-Balanced Optimization: Learning to Interact with Rules for E-commerce Relevance Modeling

    [https://arxiv.org/abs/2612.22992](https://arxiv.org/abs/2612.22992)

    提出级联平衡优化方法，让大语言模型学习从规则索引中选取规则进行交互，并通过在语义单元和决策阶段上进行层次化目标归一化，解决了电商相关性建模中轨迹长度与深度不均导致的优化偏差问题。

    

    电商搜索相关性通常依赖于细粒度的领域规则，然而现有的大语言模型方法一般通过提示、外部检索或奖励设计来决定规则的使用。我们提出了一种学习式的规则交互机制，模型从紧凑的规则索引中为每个查询-商品对选择适用的规则，环境则返回这些规则的完整文本，以供后续推理和分阶段决策使用。由此产生的结构化轨迹在组件长度和决策深度上差异显著，导致标准的词元级目标会隐式地将优化权重与词元数量和轨迹深度相耦合。为解决这一问题，我们提出了级联平衡优化，它在语义单元和活跃决策阶段上对目标进行层次化归一化。我们将CBO同时应用于监督微调和组相对策略优化两种场景，并在一个工业基准数据集上进行了验证。

    arXiv:2612.22992v1 Announce Type: cross  Abstract: E-commerce search relevance often depends on fine-grained domain rules, yet existing large language model approaches typically determine rule use through prompting, external retrieval, or reward design. We introduce a learned rule interaction mechanism in which the model selects applicable rules for each query-item pair from a compact index, and the environment returns their full texts for subsequent reasoning and staged decisions. The resulting structured trajectories vary substantially in both component length and decision depth, causing standard token-level objectives to implicitly couple optimization weight with token count and trajectory depth. To address this issue, we propose Cascade-Balanced Optimization (CBO), which hierarchically normalizes objectives across semantic units and active decision stages. We instantiate CBO for both supervised fine-tuning and group relative policy optimization. On an industrial benchmark containin
    
[^23]: TopoSID：生成式推荐中语义ID的拓扑成对对齐方法

    TopoSID: Topological Pairwise Alignment for Semantic ID in Generative Recommendation

    [https://arxiv.org/abs/2612.20909](https://arxiv.org/abs/2612.20909)

    TopoSID通过构建交互图与属性图并定义无需参数的多阶拓扑相似度分数，将物品间的成对关系拓扑显式注入语义ID的量化过程，从而提升生成式推荐的性能并避免联合训练图网络的冲突与扩展性问题。

    

    生成式推荐（GR）通过向量量化为每个物品分配一个离散的语义ID（SID），并以自回归方式预测用户偏好。然而，现有的量化方法仅优化逐点重构目标，完全忽略了物品之间成对关系拓扑结构，而这种结构对推荐质量至关重要。我们提出TopoSID，一个用于SID构建的拓扑成对对齐框架，将物品间关系结构显式地注入到离散词元空间中。TopoSID构建交互图和属性图来捕获协同信息及基于属性的物品关系，并定义了一种无需参数的多阶拓扑相似度分数，该分数在理论上等价于GCN传播所捕获的结构信息，同时避免了联合训练图网络所带来的优化冲突与可扩展性瓶颈。该分数随后被用作成对对齐（摘要在此处截断）

    arXiv:2612.20909v1 Announce Type: cross  Abstract: Generative recommendation (GR) assigns each item a discrete Semantic ID (SID) via vector quantization and autoregressively predicts user preferences. However, existing quantization methods optimize purely pointwise reconstruction objectives, entirely ignoring the pairwise relational topology between items that is fundamental to recommendation quality. We propose TopoSID, a topological pairwise alignment framework for SID construction that explicitly injects inter-item relational structure into the discrete token space. TopoSID constructs an interaction graph and an attribute graph to capture collaborative and attribute-based item relationships, and defines a parameter-free multi-order topological similarity score that captures structural information theoretically equivalent to GCN propagation, yet avoids the optimization conflicts and scalability bottlenecks of jointly training a graph network. This score is then used as pairwise align
    
[^24]: ALEX：通过复杂度感知路由与一致性驱动证据优化的自适应法律检索增强生成

    ALEX: Adaptive Legal RAG via Complexity-Aware Routing and Coherence-Driven Evidence Optimization

    [https://arxiv.org/abs/2612.14550](https://arxiv.org/abs/2612.14550)

    该论文提出ALEX框架，通过复杂度感知的动态工作流路由和一致性驱动的证据优化，解决了现有法律RAG系统推理深度不匹配和证据不连贯的问题。

    

    法律检索增强生成（RAG）已成为回答基于领域知识的法律问题的有效范式。然而，现有的法律RAG系统在两个方面仍存在局限：（i）推理遵循与查询无关的固定工作流程，导致推理深度与问题不匹配，损害了准确性与效率之间的权衡；（ii）检索仅根据查询与段落的相关性选择top-k段落，而未强制保证证据集合层面的连贯性，因此不连贯的证据可能会淹没并误导下游的法律推理。为了解决这些局限，我们提出了ALEX，一个将复杂度感知的工作流路由与一致性驱动的证据优化相统一的自适应法律执行框架。ALEX包括：（1）一个复杂度分类器，通过多指标评估和置信度驱动的伪标签将问题划分到三个复杂度级别；（2）一个动态路由机制，根据……将查询导向专门的推理工作流。

    arXiv:2612.14550v1 Announce Type: cross  Abstract: Legal retrieval-augmented generation (RAG) has become an effective paradigm for answering domain-grounded legal questions. However, existing legal RAG systems remain limited in two aspects: (i) reasoning follows a query-agnostic workflow, which results in mismatched reasoning depth and degrades the accuracy--efficiency trade-off; and (ii) retrieval selects top-k passages by query--passage relevance without enforcing set-level coherence, so incoherent evidence can overwhelm and mislead downstream legal reasoning. To address these limitations, we propose ALEX, an Adaptive Legal EXecutor framework that unifies complexity-aware workflow routing with coherence-driven evidence optimization. ALEX includes (1) a complexity classifier that assigns questions to three complexity levels via multi-metric assessment and confidence-driven pseudo-labeling, (2) a dynamic routing mechanism that directs queries to specialized reasoning workflows based on
    
[^25]: Ontology-RAG：零LLM索引的主体-文档本体与接收者类型化VirtualSet遍历实现多跳推理

    Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning

    [https://arxiv.org/abs/2612.05414](https://arxiv.org/abs/2612.05414)

    Ontology-RAG提出了一种零LLM索引调用、基于主体-文档本体与接收者类型化VirtualSet遍历的多跳检索架构，在不牺牲精度的情况下大幅降低索引成本，并将三个多跳问答基准上的黄金链连通性提升至最高88.9%。

    

    多跳检索增强生成面临尖锐的成本-精度困境：平面检索会遗漏跨文档桥接信息，基于OpenIE的Graph-RAG需要数万次索引LLM调用，父节点增强的包含树被单一文档独占，而标准交叉编码器会降级未明确陈述的第二跳段落。我们提出Ontology-RAG，这是一种完全基于Entitir的可执行OntologyWorld与接收者类型化的Outline VirtualSet代数构建的通用检索架构。在零离线LLM调用的情况下，原始仓库可编译为规范化的12定义主体-文档本体，其句子级SubjectMention关联将完整黄金链连通性在MuSiQue、2WikiMultiHopQA和HotpotQA上分别提升至88.1%、69.1%和88.9%。在这一单一本体之上，Ontology-RAG提供两种模式：轻量模式通过残差门控二部图传播，在所有语料库上评估同一个固定的VirtualSet表达式，且查询阶段零LLM调用，并且……（原文摘要至此截断）

    arXiv:2612.05414v1 Announce Type: cross  Abstract: Multi-hop retrieval-augmented generation confronts a sharp cost-accuracy dilemma: flat retrieval misses cross-document bridges, OpenIE Graph-RAG invokes tens of thousands of indexing LLM calls, parent-boosted containment trees monopolize single documents, and standard cross-encoders demote unstated second-hop passages. We present Ontology-RAG, a generic retrieval architecture built purely on Entitir's executable OntologyWorld and receiver-typed Outline VirtualSet algebra. With zero offline LLM calls, raw repositories compile into a normalized 12-definition subject-document ontology whose sentence-scoped SubjectMention incidences raise complete gold-chain connectivity to 88.1%, 69.1%, and 88.9% on MuSiQue, 2WikiMultiHopQA, and HotpotQA. Over this single ontology, Ontology-RAG exposes two modes: Light Mode evaluates one fixed VirtualSet expression across every corpus with zero query LLM calls via residual-gated bipartite propagation and 
    
[^26]: 多性是可测量的，而非假设的：从真实订单历史生成记忆评估

    Diversity Is Measured, Not Assumed: Generating Memory Evaluations from Real Order Histories

    [https://arxiv.org/abs/2612.04967](https://arxiv.org/abs/2612.04967)

    该论文提出了PantryBenchGen流水线，能够从真实订单历史中大规模自动生成具有可测量多样性的消费者记忆评估基准，并将记忆质量评估与下游智能体行为解耦。

    

    个性化对智能体商务体验至关重要，而个性化又依赖于消费者记忆。该领域大多数记忆基准测试是在记忆的下游评估智能体，将记忆质量与智能体行为和测试框架混为一谈。我们提出了PantryBenchGen，这是一个从订单历史中大规模生成消费者记忆基准的流水线，并在公开的Delivery Hero推荐数据集（DHRD）上运行了该流水线。每个问题由一个受最多五个语义轴（记忆类型、查找类型、动词、名词、情境）约束的大语言模型起草。随后由大语言模型评判者根据消费者订单历史中的证据对问答对进行评估。被判定为缺乏支持的问题则转化为弃答问题，用于测试幻觉。通过开源NLP工具Stanza进行的确定性解析器检查，确认每个问题与其固定语义轴的意图相匹配。我们的流水线使问题多样性可以作为一种多样性指标进行测量（……

    arXiv:2612.04967v1 Announce Type: new  Abstract: Personalization is crucial to the agentic commerce experience, and is in turn dependent on consumer memory. Most benchmarks for memory in this space evaluate an agent downstream of memory, confounding memory quality with agent behavior and harness. We present PantryBenchGen, a pipeline that generates consumer memory benchmarks at scale from order histories, and we run it on the public Delivery Hero Recommendation Dataset (DHRD). Each question is drafted by an LLM constrained by up to five semantic axes (memory type, lookup type, verb, noun, situation). LLM judges then evaluate the question-answer pair against evidence in the consumer's order history. Questions deemed unsupported then become abstention questions to test for hallucination. A deterministic parser check with Stanza, an open-source NLP tool, confirms that each question matches the intent of its fixed semantic axes. Our pipeline makes question diversity measurable as variety (
    
[^27]: 有向上游学习：为冻结的推荐系统引导辅助模型

    Directed Upstream Learning: Steering Auxiliary Models for Frozen Recommenders

    [https://arxiv.org/abs/2612.04678](https://arxiv.org/abs/2612.04678)

    提出有向上游学习（DUL）方法，在下游推荐排序器保持冻结的前提下，通过推荐监督引导并结合语义锚点与几何锚点约束，将独立开发的上游模型适配为对下游的补充，避免了直接微调导致的过度特化问题，并在4个下游架构和13个数据集的全部52种设置中均取得性能提升。

    

    成熟的推荐系统依赖于对线上服务至关重要的排序器，而重新训练这些排序器成本高昂或风险较大。我们研究了与常规适配问题相反的情形：下游排序器保持冻结，而独立开发的上游模型通过轻量级的加性接口进行适配以补充下游。在推荐目标上直接微调上游是自然的解决方案，但我们发现这会使上游过度特化为针对特定排序器的修正，抹除可解码的语义、扭曲表示的几何结构，并带来不稳定的收益。有向上游学习（Directed Upstream Learning, DUL）则将推荐监督作为适配的方向，同时利用语义锚点保持上游自身任务的可解性，利用几何锚点限制其偏离预训练的几何结构。在四个冻结的下游架构以及覆盖2K至2M用户的十三个数据集上，DUL在全部52种实验设置中均优于仅使用下游的基线。

    arXiv:2612.04678v1 Announce Type: new  Abstract: Mature recommendation systems rely on serving-critical rankers that are costly or risky to retrain. We study the reverse of the usual adaptation problem: the downstream ranker stays frozen, while an independently developed upstream is adapted to complement it through a lightweight additive interface. Fine-tuning the upstream on the recommendation objective is the natural solution, but we find that it over-specializes the upstream into a ranker-specific correction, erasing decodable semantics, distorting representation geometry, and yielding unstable gains. Directed Upstream Learning (DUL) instead uses recommendation supervision as the direction of adaptation, while a semantic anchor keeps the upstream's own task solvable and a geometric anchor limits drift from the pretrained geometry. Across four frozen downstream architectures and thirteen datasets spanning 2K to 2M users, DUL improves the downstream-only baseline in all 52 settings an
    
[^28]: 基于本体编译二维临床状态场与双向扩散编码器的零训练跨本体医学编码

    Ontology-Compiled 2D Clinical State Fields with Bidirectional Diffusion Encoders for Zero-Training Cross-Ontology Medical Coding

    [https://arxiv.org/abs/2611.30218](https://arxiv.org/abs/2611.30218)

    该论文提出无词表框架OCSF，通过将临床文档编码为固定维度的二维状态矩阵，并利用离线编译的Tikhonov反卷积算子匹配任意目标本体，实现了无需重新训练、数秒内即可切换医学编码词表的零训练跨本体医学编码。

    

    医疗系统不断修订临床分类体系、更新报销计划并协调跨国登记系统。现有的自动化编码模型将临床文本理解绑定到固定的词表专用输出头上，每当编码集合发生变更时都需要人工重新标注和重新训练。我们提出了本体编译二维临床状态场，这是一个无词表框架，它将临床文档阅读与目标本体索引解耦，使得一个训练好的编码器可以在数秒内切换到任意医学词表，而无需针对目标词表进行训练。单次前向传播的双向扩散预训练编码器与无词表解码器将每份临床病历映射为固定维度的二维状态矩阵，不包含任何编码特定参数。任意目标本体都可以通过公开的文本描述在CPU上离线编译为一个尺度不变的Tikhonov反卷积算子，该算子在压制同级编码干扰的同时……（原文摘要在此处截断）

    arXiv:2611.30218v1 Announce Type: new  Abstract: Healthcare systems continually revise clinical taxonomies, update reimbursement schedules, and harmonize cross-border registries. Existing automated coding models bind clinical text understanding to fixed vocabulary-specific heads, requiring manual relabeling and retraining whenever code sets change. We introduce Ontology-Compiled 2D Clinical State Fields (OCSF), a vocabulary-free framework that decouples clinical document reading from target ontology indexing so one trained encoder can switch across arbitrary medical vocabularies in seconds without target training. A single-pass bidirectional diffusion-pretrained encoder and vocabulary-free decoder map each clinical note into a fixed-dimension two-dimensional state matrix with zero code-specific parameters. Any target ontology is compiled offline on CPU from public text descriptions into a scale-invariant Tikhonov deconvolution operator that suppresses sibling-code interference while pr
    
[^29]: 基于工具锚定LLM智能体与运行时自适应策略的分类体系归纳受控知识工程

    Controlled Knowledge Engineering for Taxonomy Induction with Tool-Grounded LLM Agents and Runtime-Adaptive Policies

    [https://arxiv.org/abs/2611.13966](https://arxiv.org/abs/2611.13966)

    本文提出TIGA架构，将分类体系归纳形式化为显式状态与受约束动作空间上的迭代决策过程，借助可执行的分类编辑工具、记录调用与理由的记忆机制以及运行时自适应策略，克服LLM自由生成中的实体幻觉与无效层次关系，实现完整、结构有效且语义连贯的自动分类体系构建。

    

    分类体系是一类结构化的知识表示，可支持语义搜索、推荐、产品目录组织以及检索增强生成。从固定的候选实体集合自动构建分类体系，所需的远不止看似合理的文本生成：所得的层次结构必须完整、结构有效且语义连贯。大型语言模型（LLM）在这项任务上前景可观，但迭代式的自由形式生成仍容易出现实体遗漏或幻觉、无效的层次关系以及不一致的组织原则等问题。我们提出了TIGA（Taxonomy Induction with Tool-Grounded Agents，基于工具锚定智能体的分类体系归纳），这是一种知识工程架构，它将分类体系归纳形式化为在显式状态与受约束动作空间上的迭代决策过程。TIGA结合了可执行的分类体系编辑工具、记录工具调用、理由与结果的记忆机制，以及运行时自适应的策略。

    arXiv:2611.13966v1 Announce Type: cross  Abstract: Taxonomies are structured knowledge representations that support semantic search, recommendation, product catalog organization, and retrieval-augmented generation. Their automated construction from a fixed set of candidate entities requires more than plausible text generation: the resulting hierarchy must be complete, structurally valid, and semantically coherent. Large Language Models (LLMs) are promising for this task, but iterative free-form generation remains vulnerable to omitted or hallucinated entities, invalid hierarchical relations, and inconsistent organizational principles. We introduce TIGA (Taxonomy Induction with Tool-Grounded Agents), a knowledge-engineering architecture that formulates taxonomy induction as an iterative decision process over an explicit state and constrained action space. TIGA combines executable taxonomy-editing tools, an memory that records tool calls, rationales, and outcomes, and a runtime-adaptive 
    
[^30]: OneTrans-V2：在工业推荐系统中用一个Transformer统一召回、粗排与精排

    OneTrans-V2: Unifying Retrieval, Pre-rank, and Fine-rank with One Transformer in Industrial Recommender

    [https://arxiv.org/abs/2609.28589](https://arxiv.org/abs/2609.28589)

    OneTrans-V2用一个共享Transformer统一工业推荐系统的召回、粗排和精排三个级联阶段，实现一次用户序列编码、联合训练、精排到粗排的模型内知识蒸馏以及稀疏MoE扩展。

    

    工业推荐系统通常以召回、粗排和精排的级联形式运行，但这些阶段通常作为独立模型进行训练和部署，导致用户行为序列被重复编码、各阶段优化相互孤立，并造成重复的工程投入。在OneTrans模型层面统一的基础上，我们提出了OneTrans-V2，用一个Transformer统一整个级联流程。它将用户行为序列仅编码一次作为共享上下文，同时保留各阶段特定的候选特征与计算。联合训练使三个阶段相互促进，并实现了从精排到粗排的模型内知识蒸馏。我们通过稀疏混合专家模型扩展共享骨干网络，在激活计算量受限的情况下提升模型容量，并采用μP风格的参数化来稳定扩展过程。为了统一面向特定目标的各召回通道，我们引入了决策条件生成式召回。

    arXiv:2609.28589v1 Announce Type: new  Abstract: Industrial recommendation systems typically operate as a \emph{cascade} of retrieval, pre-rank, and fine-rank, but these stages are usually trained and served as separate models, causing repeated user-sequence encoding, isolated optimization, and duplicated engineering effort. Building on OneTrans' model-level unification, we present OneTrans-V2, one Transformer that unifies the entire cascade. It encodes the user behavior sequence once as a shared context while preserving stage-specific candidate features and computation. Joint training lets the three stages reinforce one another and enables in-model knowledge distillation from fine-rank to pre-rank. We scale the shared backbone with sparse mixture-of-experts (MoE), which increases capacity with bounded activated computation, and stabilize scaling with $\mu$P-style parameterization. To consolidate objective-specific retrieval channels, we introduce Decision-Conditioned Generative Retrie
    
[^31]: Glyph：一个用于企业数据目录列描述生成与敏感性本体标注的多策略智能体系统

    Glyph: A Multi-Strategy Agentic System for Column Description and Sensitivity-Ontology Tagging of Enterprise Data Catalogs

    [https://arxiv.org/abs/2609.10430](https://arxiv.org/abs/2609.10430)

    本文提出Glyph生产级系统，将列描述生成与敏感性本体标注建模为协作式LLM智能体，通过基于管道源代码的主动检索增强生成和三种并行标注策略，解决企业数据目录的文档欠账问题。

    

    企业数据湖中表的积累速度超过了人工管理员对其进行文档化和分类的速度，导致许多列缺失描述信息且未被分配治理标签。这种文档欠账削弱了数据发现、访问控制和法规合规能力。我们提出了Glyph，一个生产级系统，它将两个相互耦合的问题——列描述生成和用于数据分类的列类型标注——建模为由有状态图编排的协作式LLM智能体。描述器将生成过程建立在产生每一列的管道源代码之上，通过推理-行动工具循环（主动检索增强生成）按需从企业GitHub中检索相关代码。标注器通过并行运行三种互补策略（基于描述的标注器、基于业务线正则表达式的标注器，以及由微调对比编码器支持的元数据标注器），从受治理的包含275个叶子节点的数据分类本体中为列分配标签……

    arXiv:2609.10430v1 Announce Type: cross  Abstract: Enterprise data lakes accumulate tables faster than human stewards can document or classify them, leaving columns with missing descriptions and unassigned governance labels. This documentation debt undermines data discovery, access control, and regulatory compliance. We present Glyph, a production system that frames two coupled problems, column description generation and column type annotation for data classification, as cooperating LLM agents orchestrated as stateful graphs. The Descriptor grounds generation in the pipeline source code that produces each column, retrieved on demand from an enterprise GitHub via a reasoning--acting tool loop (active Retrieval-Augmented Generation). The Tagger assigns labels from a governed 275-leaf Data Classification Ontology by running three complementary strategies in parallel (a description tagger, a line-of-business regex tagger, and a metadata tagger backed by a fine-tuned contrastive encoder ove
    
[^32]: DynaKRAG：多跳检索增强生成中可学习证据控制的统一框架

    DynaKRAG: A Unified Framework for Learnable Evidence Control in Multi-Hop Retrieval-Augmented Generation

    [https://arxiv.org/abs/2607.06507](https://arxiv.org/abs/2607.06507)

    DynaKRAG提出了一个统一框架，通过学习状态条件策略动态控制证据获取与答案生成，显著提升了多跳RAG的效率与准确性。

    

    多跳检索增强生成（RAG）顺序获取证据，每个文档贡献支持事实、桥梁实体、查询细化或回答问题的充分证据。证据获取可能涉及迭代检索、查询重构、证据评估和充分性检查。我们引入了DynaKRAG，一个统一的证据-动作框架，学习共享的状态条件策略来协调这些操作。在每一步，确定性有效性层构建可执行动作集，学习的延续门在答案生成和进一步证据获取之间选择，学习的优势评分器根据相对于即时答案生成的预测增益对可行证据操作进行排序。所选操作更新共享状态，并可能启用其他操作。在HotpotQA、2Wiki和MuSiQue上，使用Qwen2.5-7B、GPT-4o-mini和Llama-3.1-8B，Dy

    arXiv:2607.06507v2 Announce Type: replace  Abstract: Multi-hop retrieval-augmented generation (RAG) acquires evidence sequentially, with each document contributing supporting facts, bridge entities, query refinements, or sufficient evidence for answering. Evidence acquisition can involve iterative retrieval, query reformulation, evidence assessment, and sufficiency checking. We introduce DynaKRAG, a unified evidence-action framework that learns a shared state-conditioned policy for coordinating these operations. At each step, a deterministic validity layer constructs the executable action set, a learned continuation gate selects between answer generation and further evidence acquisition, and a learned advantage scorer ranks feasible evidence operations by their predicted gain relative to immediate answer generation. The selected operation updates the shared state and may enable additional operations. Across HotpotQA, 2Wiki, and MuSiQue with Qwen2.5-7B, GPT-4o-mini, and Llama-3.1-8B, Dy
    
[^33]: 诺克斯维尔市交通管理政策的公众情感分析：一项基于社交媒体的研究

    Public Sentiment Analysis of Traffic Management Policies in Knoxville: A Social Media Driven Study

    [https://arxiv.org/abs/2512.03103](https://arxiv.org/abs/2512.03103)

    本研究通过VADER情感分析和LDA主题建模对Twitter和Reddit上7906条帖子进行分析，揭示了诺克斯维尔市交通管理政策引发的以负面为主的公众情感，并证明社交媒体可作为交通政策的实时公众舆情监测工具。

    

    本研究利用来自Twitter和Reddit平台的社交媒体数据，对田纳西州诺克斯维尔市交通管理政策的公众情感进行了全面分析。我们收集并分析了2022年1月至2023年12月期间的7906条帖子，采用情感感知词典与推理器（VADER）进行情感分析，并使用潜在狄利克雷分配（LDA）进行主题建模。研究发现公众情感以负面为主，且在不同平台和主题之间存在显著差异：与Reddit相比，Twitter上表现出更多的负面情感；主题建模识别出六个不同主题，其中施工相关主题的负面情感最为强烈，而一般性交通讨论则相对更为正面。时空分析揭示了情感表达在地理和时间维度上的模式。本研究展示了社交媒体作为实时公众情感监测工具的潜力……

    arXiv:2512.03103v1 Announce Type: cross  Abstract: This study presents a comprehensive analysis of public sentiment toward traffic management policies in Knoxville, Tennessee, utilizing social media data from Twitter and Reddit platforms. We collected and analyzed 7906 posts spanning January 2022 to December 2023, employing Valence Aware Dictionary and sEntiment Reasoner (VADER) for sentiment analysis and Latent Dirichlet Allocation (LDA) for topic modeling. Our findings reveal predominantly negative sentiment, with significant variations across platforms and topics. Twitter exhibited more negative sentiment compared to Reddit. Topic modeling identified six distinct themes, with construction-related topics showing the most negative sentiment while general traffic discussions were more positive. Spatiotemporal analysis revealed geographic and temporal patterns in sentiment expression. The research demonstrates social media's potential as a real-time public sentiment monitoring tool for 
    

