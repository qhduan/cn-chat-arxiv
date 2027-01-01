# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [AMIS: Advanced Metadata Intelligent System](https://arxiv.org/abs/2612.50827) | AMIS是一个基于大语言模型的智能助手，它将CAO_CRM本体作为推理结构本身，帮助人文研究者为缺乏内在元数据的文学和历史文物自动生成丰富的元数据描述。 |
| [^2] | [Private Vector Search for Cloud-Native Databases](https://arxiv.org/abs/2612.50804) | 该论文首次将隐私最近邻搜索作为数据库系统的一部分进行设计与实现，提出了在云原生向量数据库中每次搜索均以安全两方计算运行的方案，并通过局部性感知的数据布局将服务器每查询计算量降低近50%。 |
| [^3] | [EasyMem: Making Long-Term Conversational Memory Easier for Smaller Language Models](https://arxiv.org/abs/2612.50633) | EasyMem通过将逐字存储、检索控制和形式验证交给确定性模块，让小型语言模型（1.7B-4B）以更简单可靠的方式实现长期对话记忆，在50次对比中有39次超越了五种已发表的记忆系统和原始轮次检索。 |
| [^4] | [What Aggregate Accuracy Hides in Multimodal Agent Memory](https://arxiv.org/abs/2612.50504) | 该论文提出MM-MemAudit干预式审计框架，揭示单一聚合准确率掩盖了多模态智能体记忆系统在存储、检索和推理各阶段的具体故障，并通过大规模评估发现各环节普遍存在的瓶颈。 |
| [^5] | [WSP4Rec: Towards Controllable Weight-Space Programming for Recommender Systems](https://arxiv.org/abs/2612.50459) | 该论文首次系统研究推荐系统中的权重空间编程，揭示了“可编辑性-可控性”差距，并通过推导四条权重空间推理原则提出了WSP4Rec框架，实现了大语言模型对推荐模型权重的精确可控修改，同时保持个性化。 |
| [^6] | [STLQ++: Efficient Index Construction and Search with Topological Linkage Vector Quantization](https://arxiv.org/abs/2612.50427) | STLQ++通过排名单偏差编码器和交替全重放训练流水线实现高效的浅层多码本量化，在利用拓扑连接冗余提升精度的同时显著加速索引构建与检索。 |
| [^7] | [Arena-OM: Agent Harness for Ontology Matching Evaluation](https://arxiv.org/abs/2612.50420) | Arena-OM是一个基于大语言模型智能体的本体匹配评估平台，通过函数调用、模型上下文协议（MCP）和技能机制实现自动化、统一的OM系统公平评估。 |
| [^8] | [GRADE: Relevance-Aligned Grassmannian Subspace Compression for Dense Retrieval](https://arxiv.org/abs/2612.50340) | GRADE 提出在格拉斯曼流形上通过多正样本对比损失学习相关性对齐的 k 维正交子空间，实现无需重训编码器的稠密检索嵌入事后降维，在线查询仅增加一次矩阵-向量乘法开销，并在多个数据集上取得超越现有压缩方法的效果。 |
| [^9] | [Bool-SPLADE: Expanding the Logical Expressivity of Learned Sparse Retrieval](https://arxiv.org/abs/2612.50164) | Bool-SPLADE 通过在冻结索引上解析布尔逻辑查询、展开分支并分别对每个要求进行软合取评分，突破了传统学习型稀疏检索单一点积评分的逻辑表达能力限制。 |
| [^10] | [LaMR: Latent Memory for Long-Horizon Recommendation Agents](https://arxiv.org/abs/2612.50101) | LaMR提出了一种面向长周期推荐代理的潜在记忆框架，通过语义协同码本和循环记忆更新，将用户记忆维护为固定大小的LLM侧隐藏状态，实现无需文本解码的高效记忆写入、更新与读取，同时保留协同信号和梯度可训练性。 |
| [^11] | [Prefill-Only Inference-Cost Attacks and Defenses in Reasoning RAG via Conflict-Induced Hesitation](https://arxiv.org/abs/2612.50090) | 该论文提出从预填充阶段激活中提取两个近乎正交的“冲突诱发犹豫”（CIH）方向，无需解码完整响应或长度监督，即可在推理型RAG中预测并引导由注入段落引发的过长思维链，实现对推理成本攻击的跨模型攻击与防御。 |
| [^12] | [Auditing Human-AI Agreement in E-Commerce Evaluation](https://arxiv.org/abs/2612.50085) | 该研究揭示合并的 Fleiss' kappa 一致性分数无法反映模型与单个人类评分员的真实一致水平，并提出利用已发布的统计数据来界定模型直接一致性的审计方法。 |
| [^13] | [SURF: Expressive Structural Adaptation for Billion-Scale Link Prediction with Graph Foundation Models](https://arxiv.org/abs/2612.49730) | SURF通过预计算全邻域节点签名、轻量级关系条件结构算子和分数融合来增强预训练图Transformer骨干，在保持高效索引检索的同时解决了邻域采样丢失结构证据、相似度读取受限和跨关系负迁移三大瓶颈，实现十亿规模的链接预测。 |
| [^14] | [Eliciting User Intent through Adaptive Multiple-Choice Questions for Interactive Recommendation](https://arxiv.org/abs/2612.49707) | 提出ChoiceRec框架，通过呈现基于明确意图假设的自适应多选题，结合贝叶斯潜在意图记忆和信息价值来优化提问时机与内容，从而更有效地在交互式推荐中引导和澄清用户意图。 |
| [^15] | [Visibility in Generative Search: The Role of Engagement Signals](https://arxiv.org/abs/2612.49665) | 该研究构建了基于14.9万条Instagram帖子的受控生成式搜索实验环境，发现当呈现互动信号时，互动度更高的帖子会被系统性地更频繁引用，证明互动信号显著影响生成式搜索引擎的引用分配。 |
| [^16] | [Living Evidence: a large language model-assisted platform for traceable, continuously updated evidence synthesis](https://arxiv.org/abs/2612.49624) | 本文构建并验证了开源平台“Living Evidence”，利用大语言模型在研究者监督下实现从文献检索、引文核查提取到标准化编码的全流程可追溯证据综合，并可持续更新为可比的临床发现仪表板。 |
| [^17] | [From Brand Preference to Position Bias: How Marketing Claims Reshape LLM Product Recommendations](https://arxiv.org/abs/2612.49494) | 营销声明能让新品牌在大语言模型的产品推荐中击败成熟品牌，但这种优势高度依赖位置偏差——当产品排列顺序反转时，多数模型会让在位品牌重新夺回推荐多数。 |
| [^18] | [GainRank: Marginal-Gain Reranking for Deep-Research Agents](https://arxiv.org/abs/2612.49492) | 提出GainRank——一个根据智能体访问历史按边际收益（与问题相关但尚未被覆盖）对候选文档进行评分重排序的紧凑交叉编码器，其训练无需标准答案，能显著提升深度研究智能体的答案准确率并减少搜索步数。 |
| [^19] | [What Top-10 Checks Miss: Calibrating Retriever Upgrades Across Context Budgets](https://arxiv.org/abs/2612.49490) | 该论文提出利用共形风险控制在查询级别校准检索器升级前后的排序选择，解决了仅在大截断处评估会遗漏较小上下文预算下相关证据丢失的问题，从而在控制风险的同时保留更多检索效用。 |
| [^20] | [An Empirical Study of Hybrid Retrieval Gains under Conformal Filtering](https://arxiv.org/abs/2612.49484) | 该实证研究发现共形过滤会削弱甚至逆转混合检索相对密集检索的答案率优势，且这一逆转现象对校准集划分敏感，表明检索增益未必能完整传递到用户端。 |
| [^21] | [AI Agents for Chemical Process Safety: Incident and Enforcement Analysis](https://arxiv.org/abs/2612.49463) | 该论文开发了一个用于化工过程安全分析的多智能体AI系统，通过监督者整合文档搜索与结构化数据查询的结果，在基准测试中将目标来源排入前五的命中率（70.6%）远超传统检索增强生成（31.1%）。 |
| [^22] | [Keeping Weak Signals in View: A Network-Based Approach to Text Mining for Foresight in Space Research](https://arxiv.org/abs/2612.49400) | 本文提出一种基于网络的文本挖掘方法和候选列表验证策略，能够在前瞻性研究中捕捉主题建模方法（如BERTopic）容易遗漏的罕见弱信号概念，并通过2010-2015年太空研究文献的历史回溯验证了其有效性。 |
| [^23] | [Where Semantic Cache Verifiers Break: Minimal Pairs, Uncertainty, and Calibration Drift](https://arxiv.org/abs/2612.49380) | 该论文通过最小对、不确定性机制和校准漂移的系统压力测试，揭示语义缓存验证器对对抗性编辑依然脆弱——现成验证器接受84%的对抗样本，而词级差异、LLM裁判延迟和共形门控等补救措施均不如成本调优阈值加定期重新校准的简单方案。 |
| [^24] | [Do search-augmented models cite their own developer's web properties more than the opponent on the same prompt? A paired analysis of the public Search Arena battles, March to May 2025](https://arxiv.org/abs/2612.49366) | 该研究通过对公开Search Arena对战数据的配对分析发现，Gemini在同一提示下引用Google自有域名的比例仅比对手高1.13个百分点，未达到预先设定的2个百分点的实质性差异标准。 |
| [^25] | [Fidelity Synopses: Pre-Execution Plan Selection for Approximate Vector Search](https://arxiv.org/abs/2610.41407) | 该论文提出“忠实度摘要”方法，借鉴关系型数据库的离线摘要思想，在执行前预测各近似向量搜索配置的忠实度，从而为每个查询动态选择满足其需求的最低成本配置，在典型场景下可将近似搜索成本减半。 |
| [^26] | [Self-Indexing Attention for Compression-Compatible Sparse Long-Context LLM Inference](https://arxiv.org/abs/2609.13205) | 提出了一种免训练的自索引注意力框架，利用共享的1比特符号索引在预填充和解码阶段统一实现高效token检索，同时兼容外部KV缓存压缩，在5%注意力密度下达到接近密集注意力的准确率，并获得高达6.1倍预填充和10.3倍解码的算子加速。 |
| [^27] | [SciLENS: RL-Driven Autonomous Agents for Scientific Localized Evidence Navigation and Synthesis](https://arxiv.org/abs/2609.03338) | SciLENS提出了一个完全本地化运行的强化学习驱动自主智能体框架，开创性地将结构化可视化集成到推理循环中以缓解上下文耗尽，并通过自动化的多跳子图合成流水线与跨模型共识验证实现无需人工标注的智能体训练，从而在约1200万条学术记录上实现科学证据的本地化导航与综合。 |
| [^28] | [Is Serving-Time Language-Model Inference Necessary for Recommendation? Evidence from Generative and Agentic Settings](https://arxiv.org/abs/2608.01260) | 该论文提出基于恢复的机制审计方法与无需语言模型解码的LIME-Rec，证明在单轮下一物品排序中服务时语言模型推理并非必要，且LIME-Rec在三个Amazon数据集的全部12个组合上全面超越现有基于语言模型的推荐系统。 |
| [^29] | [RRCM: Ranking-Driven Retrieval over Collaborative and Meta Memories for LLM Recommendation](https://arxiv.org/abs/2605.07129) | 该论文提出RRCM框架，通过排序驱动的检索与推理机制，自适应地从协同记忆和元记忆中为大语言模型推荐构建决策相关的上下文，解决固定上下文构建策略的局限与上下文窗口过载导致的细粒度证据丢失问题。 |
| [^30] | [Locating Errors in Tables Whose Entries and Totals May Both Be Wrong](https://arxiv.org/abs/2604.23588) | 该论文研究了当表格的条目与总计都可能出错时如何定位错误，给出了使表格恢复自洽的最短更正列表长度的公式与唯一性判定条件，并证明在错误位置固定、大小随机的假设下，真实的更正几乎必然是唯一的最短列表。 |
| [^31] | [Exceptions to Exceptions: How Deep Must a Rule Be Read?](https://arxiv.org/abs/2604.23585) | 该论文证明：对于含嵌套例外的树状法律文本，当条件满足概率低于某临界值时，有限深度阅读的出错概率随深度指数衰减；一旦超过该临界值，任何阅读深度下都存在以固定正概率被误读的文本。 |
| [^32] | [WebExpert: domain-aware web agents with critic-guided expert experience for high-precision search](https://arxiv.org/abs/2604.06177) | WebExpert是一个领域感知的网络智能体，通过句子级经验检索、弱监督面板归纳和偏好优化规划三项创新，在金融、生物医学等专业领域的网络搜索任务中显著提升答案精确匹配率并减少页面跳转次数。 |
| [^33] | [InfoDCL: Informative Noise Enhanced Diffusion Based Contrastive Learning](https://arxiv.org/abs/2512.16576) | 提出了InfoDCL框架，通过将噪声与辅助语义信息融合的单步扩散过程生成真实用户偏好作为对比视图，并采用协同训练目标策略来增强推荐系统中的对比学习。 |
| [^34] | [OneEdit: A Neural-Symbolic Collaboratively Knowledge Editing System](https://arxiv.org/abs/2409.07497) | OneEdit是一个结合知识图谱与大语言模型的神经-符号协同知识编辑系统，通过自然语言实现便捷的知识管理，并利用回滚机制处理知识冲突和抵御有毒知识攻击。 |

# 详细

[^1]: AMIS：高级元数据智能系统

    AMIS: Advanced Metadata Intelligent System

    [https://arxiv.org/abs/2612.50827](https://arxiv.org/abs/2612.50827)

    AMIS是一个基于大语言模型的智能助手，它将CAO_CRM本体作为推理结构本身，帮助人文研究者为缺乏内在元数据的文学和历史文物自动生成丰富的元数据描述。

    

    根据FAIR原则，确保文档能够在网络上被查找的关键步骤是使用丰富的元数据对其进行描述。在数字人文领域，生成此类描述在很大程度上仍然依赖人工且耗时费力。现有的自动化工作将目标词表视为需要填充的输出模式，并假设文档中本身就包含待提取的元数据——这一假设对科学论文成立，但对文学和历史文物却很少成立。为应对这些挑战，我们提出了AMIS（高级元数据智能系统），一个旨在帮助人文研究者创建丰富元数据的基于大语言模型的助手。AMIS建立在CAO_CRM本体之上，并将其用作推理本身的结构：每个语义实体的形式化定义、其属性以及它所描述的生命周期的时序顺序，决定了向语言模型提出什么问题以及在何种情境下提出。

    arXiv:2612.50827v1 Announce Type: cross  Abstract: A key step in ensuring that a document is findable on the Web, in accordance with the FAIR principles, is to describe it using rich metadata. In the field of digital humanities, producing such descriptions remains largely manual and time consuming. Existing work on automating this task treats the target vocabulary as an output schema to be filled, and assumes that the document contains the metadata to be extracted, an assumption that holds for scientific articles but rarely for literary and historical objects. To address these challenges, we present AMIS (Advanced Metadata Intelligent System), an LLM-based assistant designed to help humanities researchers create rich metadata. AMIS builds on the CAO\_CRM ontology, and uses it as the structure of the reasoning itself: the formal definition of each semantic entity, its properties and the chronological order of the life cycle it describes determine what the language model is asked, in whi
    
[^2]: 面向云原生数据库的隐私向量搜索

    Private Vector Search for Cloud-Native Databases

    [https://arxiv.org/abs/2612.50804](https://arxiv.org/abs/2612.50804)

    该论文首次将隐私最近邻搜索作为数据库系统的一部分进行设计与实现，提出了在云原生向量数据库中每次搜索均以安全两方计算运行的方案，并通过局部性感知的数据布局将服务器每查询计算量降低近50%。

    

    云原生数据库将计算与存储分离，使二者能够独立扩展，向量数据库在嵌入搜索中也采用了相同的架构。当双方属于互不信任的参与方时，持有语料库的服务器不能获知查询内容，而客户端除搜索结果外也不应获知任何其他信息。隐私最近邻搜索算法可以提供这些保证，但此前一直被作为独立的密码学协议加以研究，而非作为数据库系统的一部分，其开销对实际部署而言仍然过高。我们描述了一个向量数据库的设计与实现，其中每次搜索都以客户端与服务器之间的安全两方计算方式运行。我们还提出了一种在构建索引时计算的局部性感知数据布局，在两个标准基准测试上，该布局相对于基线将服务器每次查询的计算量减少了近50%，并且（相对……）

    arXiv:2612.50804v1 Announce Type: new  Abstract: Cloud-native databases separate compute from storage so that each can scale independently, and vector databases have adopted the same architecture for embedding search. When the two sides belong to mutually distrusting parties, the server holding the corpus must not learn the query, and the client must learn nothing beyond the results of its search. Private nearest neighbor search algorithms provide these guarantees, but they have been studied as standalone cryptographic protocols rather than as part of a database system, and they remain too costly for practical deployment. We describe the design and implementation of a vector database in which every search runs as a secure two-party computation between the client and the server. We also propose a locality-aware data layout, computed when the index is built, which reduces the server's per-query computation by nearly 50% relative to the baseline on two standard benchmarks, with a relative
    
[^3]: EasyMem：让小型语言模型更轻松地实现长期对话记忆

    EasyMem: Making Long-Term Conversational Memory Easier for Smaller Language Models

    [https://arxiv.org/abs/2612.50633](https://arxiv.org/abs/2612.50633)

    EasyMem通过将逐字存储、检索控制和形式验证交给确定性模块，让小型语言模型（1.7B-4B）以更简单可靠的方式实现长期对话记忆，在50次对比中有39次超越了五种已发表的记忆系统和原始轮次检索。

    

    现有的对话记忆架构严重依赖强大的大型语言模型来执行历史改写、检索规划和精确推理。当一个小型本地模型必须同时承担记忆构建和问答任务时，这种依赖造成了显著的失衡。在跨越三个开放权重模型系列的十种设置中，五种已发表的记忆系统在50次对比中有39次表现不如原始轮次检索，其中包括紧凑型1.7B-4B规模下的15次对比中的13次。我们提出了EasyMem，它在本地模型中保留有限范围的语义解释，同时将逐字存储、检索控制和形式化验证转移至确定性模块。EasyMem逐字存储所有对话轮次，并辅以选择性的用户轮次锚点，无需LLM规划即可融合两种视图，并将单token语义路由器与确定性的时间对齐、参与者范围限定和条件符号验证相结合。在所有十种设置中，EasyMem均优于原始轮次检索（摘要原文在此处截断）。

    arXiv:2612.50633v1 Announce Type: cross  Abstract: Existing conversational memory architectures rely heavily on strong LLMs for history rewriting, retrieval planning, and exact reasoning. This dependence creates a sharp mismatch when one smaller local model must handle both memory construction and question answering. Across ten settings spanning three open-weight families, five published memory systems underperform raw-turn retrieval in 39 of 50 comparisons, including 13 of 15 at compact 1.7B-4B scales. We introduce EasyMem, which keeps bounded semantic interpretation in the local model while shifting verbatim storage, retrieval control, and formal verification to deterministic modules. EasyMem stores all turns verbatim alongside selective human-turn anchors, fuses both views without LLM planning, and combines a one-token semantic router with deterministic temporal alignment, participant scoping, and conditional symbolic verification. Across all ten settings, EasyMem improves over raw-
    
[^4]: 多模态智能体记忆中聚合准确率所隐藏的问题

    What Aggregate Accuracy Hides in Multimodal Agent Memory

    [https://arxiv.org/abs/2612.50504](https://arxiv.org/abs/2612.50504)

    该论文提出MM-MemAudit干预式审计框架，揭示单一聚合准确率掩盖了多模态智能体记忆系统在存储、检索和推理各阶段的具体故障，并通过大规模评估发现各环节普遍存在的瓶颈。

    

    单一的端到端准确率均值已成为多模态智能体记忆评估事实上的黄金标准。然而，一个汇总分数会混淆不匹配的实验设置，在相同条件下抵消相反方向的答案变化，并掩盖存储、检索和推理各环节中的错误。直接检查存储的文本声明既无法在图结构、分层摘要和视觉指针等形式之间推广，也无法捕捉检索到的图像与文本在有限预算下如何交互。我们提出MM-MemAudit，一个基于干预的框架，通过测试答案在匹配的截断长度与预算、受控图像加载以及直接使用真实历史记录等条件下如何变化来定位故障。对11个系统和三个开源视觉语言模型在四个基准上的评估揭示了每个阶段的瓶颈。在存储方面，一旦通过统一的截断和字幕生成器消除了排名逆转，五个8B摘要智能体在各基准上花费了3-4倍的写入令牌，却仍未能……（原文摘要在此处截断）

    arXiv:2612.50504v1 Announce Type: new  Abstract: A single end-to-end accuracy mean has become the de facto gold standard for multimodal agent memory. Yet one summary score conflates mismatched setups, cancels opposing answer changes under aligned conditions, and hides errors across storage, retrieval, and reasoning. Direct inspection of stored textual claims neither generalizes across graphs, layered summaries, and visual pointers nor captures how retrieved images and text interact under bounded budgets. We introduce MM-MemAudit, an intervention-based framework that locates failures by testing how answers change under matched cutoffs and budgets, controlled image loads, and direct ground-truth history. Evaluating 11 systems and three open vision-language models across four benchmarks uncovers bottlenecks at every stage. In storage, once aligned cutoffs and captioners remove ranking reversals, five 8B summarization agents spend 3-4x as many write tokens across benchmarks yet fail to bea
    
[^5]: WSP4Rec：面向推荐系统的可控权重空间编程

    WSP4Rec: Towards Controllable Weight-Space Programming for Recommender Systems

    [https://arxiv.org/abs/2612.50459](https://arxiv.org/abs/2612.50459)

    该论文首次系统研究推荐系统中的权重空间编程，揭示了“可编辑性-可控性”差距，并通过推导四条权重空间推理原则提出了WSP4Rec框架，实现了大语言模型对推荐模型权重的精确可控修改，同时保持个性化。

    

    权重空间编程使大语言模型能够直接解释和修改神经网络权重，但其实际效用仍未得到充分探索。这一能力对推荐系统尤其具有吸引力，因为推荐系统的平台目标（例如缓解流行度偏差）的演变速度往往快于用户反馈的积累速度。我们首次系统性地研究了推荐场景中的权重空间编程，并揭示了一个“可编辑性-可控性”差距：虽然大语言模型能够引导已学习的用户偏好，但它们难以在保持个性化的同时精确控制这些变化。为了弥合这一差距，我们利用了正是使选择性干预变得复杂的稀疏-稠密耦合中所蕴含的统计信息，并推导出四条权重空间推理原则，分别规范编辑定位、方向解耦、幅度控制和行为可达性。这些原则构成了WSP4Rec的基础——一个由理论指导、大语言模型驱动的框架。

    arXiv:2612.50459v1 Announce Type: new  Abstract: Weight-space programming (WSP) enables large language models (LLMs) to directly interpret and modify neural network weights, yet its practical utility remains underexplored. This capability is particularly appealing for recommender systems, where platform objectives (e.g., mitigating popularity bias) often evolve faster than user feedback accumulates. We first systematically investigate WSP for recommendation and uncover an editability-controllability gap. While LLMs can steer learned preferences, they struggle to precisely control these changes while preserving personalization. To bridge this gap, we exploit the statistical information inherent in the very sparse-dense coupling that complicates selective intervention and derive four Weight-Space Reasoning Principles governing edit localization, directional decoupling, magnitude control, and behavioral reachability. These principles underpin WSP4Rec, a theory-guided, LLM-driven framework
    
[^6]: STLQ++：基于拓扑连接向量量化的高效索引构建与搜索

    STLQ++: Efficient Index Construction and Search with Topological Linkage Vector Quantization

    [https://arxiv.org/abs/2612.50427](https://arxiv.org/abs/2612.50427)

    STLQ++通过排名单偏差编码器和交替全重放训练流水线实现高效的浅层多码本量化，在利用拓扑连接冗余提升精度的同时显著加速索引构建与检索。

    

    多码本量化（MCQ）被广泛应用于近似最近邻搜索，能够实现紧凑存储和快速的非对称距离计算（ADC）。然而，传统方法对数据库向量进行独立编码，忽略了邻近向量之间的空间冗余，在受限的比特预算下限制了精度。我们之前提出的方法——空间拓扑连接量化（STLQ），通过紧凑的有向森林利用这种跨向量冗余，但会带来高昂的构建成本，并在检索过程中引入顺序遍历依赖。为解决这些局限性，我们提出了STLQ++，一种高效的浅层MCQ方法，在提高精度的同时加速了索引构建与检索。在索引构建方面，STLQ++引入了排名单偏差编码器，在改进码字初始化的同时减少了代价高昂的精炼过程。交替全重放训练流水线进一步摊销了（摘要在此处截断）

    arXiv:2612.50427v1 Announce Type: cross  Abstract: Multi-codebook quantization (MCQ) is widely used for approximate nearest neighbor search, enabling compact storage and fast asymmetric distance computation (ADC). However, conventional methods encode database vectors independently, ignoring spatial redundancy among nearby vectors and limiting accuracy under constrained bit budgets. Our previous method, Spatio-Topological Linkage Quantization (STLQ), exploits such cross-vector redundancy through a compact directed forest, but incurs heavy construction costs and introduces sequential traversal dependencies during retrieval. To address these limitations, we propose STLQ++, an efficient shallow MCQ method that improves accuracy while accelerating both index construction and retrieval. For index construction, STLQ++ introduces a ranked single-deviation encoder that improves code initialization while reducing costly refinements. An alternating full-replay training pipeline further amortizes 
    
[^7]: Arena-OM：用于本体匹配评估的智能体测试框架

    Arena-OM: Agent Harness for Ontology Matching Evaluation

    [https://arxiv.org/abs/2612.50420](https://arxiv.org/abs/2612.50420)

    Arena-OM是一个基于大语言模型智能体的本体匹配评估平台，通过函数调用、模型上下文协议（MCP）和技能机制实现自动化、统一的OM系统公平评估。

    

    本体匹配（OM）是实现本体互操作性的关键技术。尽管多年来已开发出许多OM系统，但OM评估已变得至关重要。由于各类OM系统采用不同的编程语言和定制化设置，进行公平比较十分困难。本文提出了Arena-OM，一个用于OM评估的智能体平台。Arena-OM采用面向大语言模型（LLM）的测试框架工程方法，构建了一个用于OM评估的自主LLM智能体。该智能体通过函数调用访问内部数据集和评估标准，通过模型上下文协议（MCP）访问不同类型的OM系统，并利用技能机制来引导评估工作流程。通过重现本体对齐评估倡议（OAEI）2025竞赛的结果，验证了其在自动化、统一化真实应用场景OM评估方面的有效性。

    arXiv:2612.50420v1 Announce Type: new  Abstract: Ontology matching (OM) is a key technique for achieving ontology interoperability. While many OM systems have been developed over the years, OM evaluation has become critical. The variety of OM systems, with different programming languages and customised settings, makes it difficult to conduct fair comparisons. In this paper, we propose Arena-OM, an agentic platform for OM evaluation. Arena-OM adopts harness engineering for large language models (LLMs) and builds an autonomous LLM agent for OM evaluation. The agent uses function calling to access internal datasets and criteria, uses the model context protocol (MCP) to access different types of OM systems, and uses skills to guide the evaluation workflow. Reproducing the results of the Ontology Alignment Evaluation Initiative (OAEI) 2025 campaign demonstrates its effectiveness in automating unified OM evaluation for real-world applications.
    
[^8]: GRADE：面向稠密检索的相关性对齐格拉斯曼子空间压缩

    GRADE: Relevance-Aligned Grassmannian Subspace Compression for Dense Retrieval

    [https://arxiv.org/abs/2612.50340](https://arxiv.org/abs/2612.50340)

    GRADE 提出在格拉斯曼流形上通过多正样本对比损失学习相关性对齐的 k 维正交子空间，实现无需重训编码器的稠密检索嵌入事后降维，在线查询仅增加一次矩阵-向量乘法开销，并在多个数据集上取得超越现有压缩方法的效果。

    

    事后降维对工业应用至关重要，它可以在不重新训练编码器的情况下降低峰值内存占用，并加速对预计算嵌入的检索。然而，现有的事后压缩方法要么通过非线性压缩破坏方向语义，要么在仅保留极少维度时仍保留含噪声的线性方向，从而损害排序质量。为解决这些局限，我们提出了一个基于格拉斯曼流形的检索对齐嵌入降维框架，称为 GRADE。GRADE 在多正样本对比损失的约束下，在格拉斯曼流形上学习一个 k 维子空间，并通过水平切空间更新与带符号 QR 收缩来优化该子空间。离线阶段，所得的正交投影将候选文档嵌入压缩为共享的 k 维索引；在线阶段，查询投影仅在检索前增加一次矩阵-向量乘法的开销。在五个数据集上，余弦变体 GRADE-cos 超越了所有压缩基线方法。

    arXiv:2612.50340v1 Announce Type: new  Abstract: Post-hoc dimensionality reduction is vital for industrial applications. It cuts peak memory and speeds up search on precomputed embeddings without retraining encoders. However, existing post-hoc methods either break direction meanings through nonlinear compression or still keep noisy linear directions that hurt ranking when only a few dimensions remain. To address these limitations, we introduce a Grassmannian Retrieval-Aligned Dimensionality Reduction of Embeddings framework, called GRADE. GRADE learns a $k$-dimensional subspace on the Grassmann manifold under a multi-positive contrastive loss. It optimizes this subspace via horizontal tangent updates and signed QR retraction. Offline, the resulting orthogonal projection compresses candidate embeddings into a shared $k$-dimensional index. Online, query projection adds only one matrix-vector product before search. Across five datasets, the cosine variant GRADE-cos surpasses all compressi
    
[^9]: Bool-SPLADE：扩展学习型稀疏检索的逻辑表达能力

    Bool-SPLADE: Expanding the Logical Expressivity of Learned Sparse Retrieval

    [https://arxiv.org/abs/2612.50164](https://arxiv.org/abs/2612.50164)

    Bool-SPLADE 通过在冻结索引上解析布尔逻辑查询、展开分支并分别对每个要求进行软合取评分，突破了传统学习型稀疏检索单一点积评分的逻辑表达能力限制。

    

    学习型稀疏检索器通过单个点积对每个文档进行评分，导致冻结索引中已存储的逻辑结构无法被利用。当对k≥2个要求的唯一完全匹配是k个部分匹配的平均值时，对于任何带符号的查询向量，其点积都等于这些部分匹配的均值，因此部分匹配总能与之打平或胜出；而在相同的固定向量上，使用软合取分别对每个要求进行评分，则能将该完全匹配严格排在首位。类似地，对于 (A ∧ B) ∨ (C ∧ D) 这样的查询，对分支取最大值能够将有效匹配与交叉匹配区分开来，这是任何单个点积（即使采用线性分支分数）都无法超越的。Bool-SPLADE 通过“边际边优先”解码（marginal-edge-first decoding）在单次冻结编码器前向传递中解析要求、可选分支和排除项，将并行选项展开为多个分支，通过每个分支一次带符号点积来检索候选文档，并分别对每个要求进行评分。在 LIMIT+ 数据集上，跨越九个冻结骨干模型（参数规模从66M到8B），……

    arXiv:2612.50164v1 Announce Type: new  Abstract: Learned sparse retrievers score each document with a single dot product, leaving logical structure already stored in a frozen index unused. When the only full match to $k \ge 2$ requirements is the average of $k$ partial matches, its dot product equals their mean for every signed query vector, so a partial match always ties or beats it; scoring each requirement separately with a soft conjunction ranks it strictly first on the same fixed vectors. Likewise, on $(A \land B) \lor (C \land D)$, taking a max over branches separates valid matches from cross-matches that no single dot product can outrank, even with linear branch scores. Bool-SPLADE parses requirements, alternatives, and exclusions in one frozen encoder pass via marginal-edge-first decoding, expands parallel options into branches, retrieves candidates via one signed dot product per branch, and scores each requirement separately. On LIMIT+ across nine frozen backbones (66M-8B), st
    
[^10]: LaMR：面向长周期推荐代理的潜在记忆

    LaMR: Latent Memory for Long-Horizon Recommendation Agents

    [https://arxiv.org/abs/2612.50101](https://arxiv.org/abs/2612.50101)

    LaMR提出了一种面向长周期推荐代理的潜在记忆框架，通过语义协同码本和循环记忆更新，将用户记忆维护为固定大小的LLM侧隐藏状态，实现无需文本解码的高效记忆写入、更新与读取，同时保留协同信号和梯度可训练性。

    

    基于大语言模型（LLM）构建的推荐代理（RecAgents）日益需要在长周期内为用户提供服务，在这种场景下反复读取完整历史记录的成本变得越来越高。主流的文本记忆推荐代理通过额外的LLM调用重写文本记忆，导致昂贵的生成开销、阻断梯度传播，并丢失协同信号。连续潜在记忆虽然避免了解码，但推荐代理面临三大障碍：多模态冷启动写入、固定容量读取稀释，以及缺乏文本目标时的长周期信用分配。我们提出LaMR，将用户记忆维护为固定大小的LLM侧隐藏状态，无需文本解码即可完成写入、更新和读取。语义协同码本（SCC）将热物品和冷物品映射到共享码空间中的紧凑连续token；循环记忆更新（RMU）在一次无需生成的过程中将每个物品块压缩为与请求无关的状态，保持延迟平稳且近乎无损（摘要原文在此处截断）。

    arXiv:2612.50101v1 Announce Type: new  Abstract: Recommendation agents (RecAgents) built on large language models (LLMs) increasingly serve users over long horizons, where re-reading full histories becomes increasingly expensive. Prevailing text-memory RecAgents rewrite textual memories via extra LLM calls, incurring costly generation, blocking gradients, and losing collaborative signals. Continuous latent memories avoid decoding, yet RecAgents pose three obstacles: multimodal cold-start writing, fixed-capacity readout dilution, and long-horizon credit assignment without text targets. We propose LaMR, maintaining user memory as a fixed-size LLM-side hidden state written, updated, and read without text decoding. A semantic-collaborative codebook (SCC) maps warm and cold items into compact continuous tokens in a shared code space; recurrent memory update (RMU) compresses each item block into a request-independent state in one generation-free pass, keeping latency flat with near-lossless 
    
[^11]: 基于冲突诱发犹豫的推理型RAG中仅预填充阶段的推理成本攻击与防御

    Prefill-Only Inference-Cost Attacks and Defenses in Reasoning RAG via Conflict-Induced Hesitation

    [https://arxiv.org/abs/2612.50090](https://arxiv.org/abs/2612.50090)

    该论文提出从预填充阶段激活中提取两个近乎正交的“冲突诱发犹豫”（CIH）方向，无需解码完整响应或长度监督，即可在推理型RAG中预测并引导由注入段落引发的过长思维链，实现对推理成本攻击的跨模型攻击与防御。

    

    检索增强生成使推理型语言模型能够回答知识密集型查询，但它也引入了一个推理成本攻击面：单条注入的段落即可诱发过长的思维链。现有的隐蔽成本攻击需要在奖励评估期间解码完整响应来优化段落，使训练时间与输出长度直接耦合。我们研究了能否在解码开始之前，从预填充激活中读取扩展推理的信号。通过在一个开放权重代理模型上进行长度匹配的事实矛盾与深思式风格对比，我们提取出两个近乎正交的冲突诱发犹豫（Conflict-Induced Hesitation, CIH）方向。沿这些方向进行正向引导可以在留出的推理查询上扩展响应长度，且其预填充投影在五个未见过的前沿目标模型上，无需任何长度监督即可与相对于干净文本的输出长度变化相关。

    arXiv:2612.50090v1 Announce Type: cross  Abstract: Retrieval-Augmented Generation (RAG) enables reasoning language models to answer knowledge-intensive queries, but it also introduces an inference-cost attack surface in which a single injected passage induces excessively long chains of thought. Existing stealthy cost attacks optimize passages by decoding full responses during reward evaluation, coupling training time directly to output length. We investigate whether signals of extended reasoning can instead be read from prefill activations before decoding begins. From length-matched factual-contradiction and deliberative-style contrasts on an open-weight proxy model, we extract two nearly orthogonal Conflict-Induced Hesitation (CIH) directions. Positive steering along these directions expands response length on held-out reasoning queries, and their prefill projections correlate with clean-relative output-length shifts across five unseen frontier target models without length supervision
    
[^12]: 审计电子商务评估中的人机一致性

    Auditing Human-AI Agreement in E-Commerce Evaluation

    [https://arxiv.org/abs/2612.50085](https://arxiv.org/abs/2612.50085)

    该研究揭示合并的 Fleiss' kappa 一致性分数无法反映模型与单个人类评分员的真实一致水平，并提出利用已发布的统计数据来界定模型直接一致性的审计方法。

    

    电子商务研究人员使用大语言模型来判断商品是否符合购物者的搜索需求，并对诸如账单请求等记录进行分类。为了将这些模型与人类评分员进行比较，一些研究将人类评分与模型评分合并为单一的一致性分数，或者将模型与人类多数投票结果进行比较。这两种比较都无法直接回答：模型与单个人类评分员一致的频率，是否与两名人类评分员彼此一致的频率相当。我们证明，在保持人类评分小组不变的情况下，为每个条目添加一个模型评分，即使模型的直接匹配率高于或低于人类之间的一致率，合并的 Fleiss' kappa 值也可能保持不变。针对一个账单基准测试，我们利用已发布的 kappa 值和公开的人类标签频率来界定直接一致性，前提是合并分数是在每条测试记录的相同五个原始人类评分基础上增加一个模型评分。此外，在一项商品搜索研究中，一些（原文在此处截断）

    arXiv:2612.50085v1 Announce Type: new  Abstract: E-commerce researchers use large language models to judge whether products match shoppers' searches and to classify records such as billing requests. To compare these models with human raters, some studies combine human and model ratings into one agreement score, or compare the model with the human majority vote. Neither comparison directly answers whether the model agrees with an individual human rater as often as two humans agree with each other. We show that adding a model rating to each item in an unchanged human panel can leave the pooled Fleiss' kappa unchanged even when the model's direct match rate is higher or lower than the agreement rate between humans. For a billing benchmark, we use the published kappa values and released human label frequencies to bound direct agreement, provided the pooled score adds one model rating to the same five original human ratings on every test record. Separately, in a product-search study, some m
    
[^13]: SURF：面向十亿规模链接预测、基于图基础模型的高表现力结构自适应方法

    SURF: Expressive Structural Adaptation for Billion-Scale Link Prediction with Graph Foundation Models

    [https://arxiv.org/abs/2612.49730](https://arxiv.org/abs/2612.49730)

    SURF通过预计算全邻域节点签名、轻量级关系条件结构算子和分数融合来增强预训练图Transformer骨干，在保持高效索引检索的同时解决了邻域采样丢失结构证据、相似度读取受限和跨关系负迁移三大瓶颈，实现十亿规模的链接预测。

    

    在现实世界的推荐系统中，链接预测通常以检索的形式呈现：从海量候选集中识别相关的物品或实体。图基础模型（GFMs）能够在不同的关系、任务和图域之间共享预测知识，但必须在捕捉多样化的结构链接模式的同时，保持高效的索引检索能力。我们识别出检索兼容型GFMs中的三个瓶颈：邻域采样可能丢弃具有预测价值的结构证据；标准的相似度读取方式限制了其应用；共享的结构机制在跨关系使用时可能产生负迁移。我们提出了SURF，该方法通过预计算的全邻域节点签名、轻量级的关系条件结构算子以及分数融合，对预训练的图Transformer骨干网络（默认为HGT）进行增强。每个领域-关系任务无需更新共享骨干网络即可适应并组合结构证据……

    arXiv:2612.49730v1 Announce Type: cross  Abstract: In real-world recommendation systems, link prediction often takes the form of retrieval: identifying relevant items or entities from massive candidate populations. Graph Foundation Models (GFMs) can share predictive knowledge across relationships, tasks, and graph domains, but must capture diverse structural linking patterns while preserving efficient indexed retrieval. We identify three bottlenecks in retrieval-compatible GFMs: neighborhood sampling can discard predictive structural evidence, standard similarity readouts restrict its use, and shared structural mechanisms can suffer negative transfer across relationships. We introduce SURF, which augments a pretrained graph-transformer backbone (HGT by default) with precomputed full-neighborhood node signatures, lightweight relation-conditioned structural operators, and score fusion. Each domain-relationship task adapts and combines structural evidence without updating the shared backb
    
[^14]: 通过自适应多选题引导用户意图的交互式推荐

    Eliciting User Intent through Adaptive Multiple-Choice Questions for Interactive Recommendation

    [https://arxiv.org/abs/2612.49707](https://arxiv.org/abs/2612.49707)

    提出ChoiceRec框架，通过呈现基于明确意图假设的自适应多选题，结合贝叶斯潜在意图记忆和信息价值来优化提问时机与内容，从而更有效地在交互式推荐中引导和澄清用户意图。

    

    交互式推荐系统通过主动反馈来澄清用户的当前需求并相应地调整推荐。然而，自由形式的交互使得系统难以预测用户可能的各种回答将如何更新其对用户的认知，同时要求用户去回忆、组织和表达那些可能尚未清晰形成的偏好。为了应对这些挑战，我们提出了ChoiceRec，这是一个基于选择的框架，它呈现明确的高层意图假设，并要求用户选择最符合其当前目标的一项。这种受限的响应空间使用户能够识别出自己偏好的意图，而非从零开始构建表述，同时也让系统能够在提问之前预测每个选项的效果。ChoiceRec维护一个贝叶斯潜在意图记忆，从推荐边界和记忆不确定性中构建对决策敏感的备选项，并利用信息价值来决定何时提问……

    arXiv:2612.49707v1 Announce Type: new  Abstract: Interactive recommender systems clarify users' current needs and adapt recommendations through active feedback. However, free-form interaction makes it difficult for systems to anticipate how possible responses will update their belief about the user, while requiring users to recall, organize, and articulate preferences that may not yet be clearly formed. To address these challenges, we propose ChoiceRec, a choice-based framework that presents explicit high-level intent hypotheses and asks users to select the one that best matches their current goal. This constrained response space lets users recognize a preferred intent rather than formulate it from scratch and allows the system to anticipate the effect of each choice before asking a question. ChoiceRec maintains a Bayesian latent intent memory, constructs decision-sensitive alternatives from recommendation boundaries and memory uncertainty, uses value of information to decide when to a
    
[^15]: 生成式搜索中的可见性：互动信号的作用

    Visibility in Generative Search: The Role of Engagement Signals

    [https://arxiv.org/abs/2612.49665](https://arxiv.org/abs/2612.49665)

    该研究构建了基于14.9万条Instagram帖子的受控生成式搜索实验环境，发现当呈现互动信号时，互动度更高的帖子会被系统性地更频繁引用，证明互动信号显著影响生成式搜索引擎的引用分配。

    

    生成式搜索引擎正在改变内容的可见性，它们用综合生成的答案和引用面板取代了传统的排名链接。虽然带有互动信号（如社交媒体帖子）的在线内容十分普遍，但这些信号在多大程度上影响生成式搜索中的引用分配仍未得到充分研究。我们在一个受控的生成式搜索环境中研究了这些动态，该环境基于涵盖三个领域的14.9万条Instagram帖子的语料库构建，使用了四个语言模型和四种呈现条件，这些条件在排名顺序以及是否显示互动信号上有所不同。我们发现，改变呈现方式会重塑在相同候选来源池中哪些来源被引用。通过控制位置、相关性和语言特征，我们证明当互动信号存在时，互动度更高的帖子会系统性地更有可能被引用。此外，我们进一步表明，尽管这种效应存在，……（原文在此处截断）

    arXiv:2612.49665v1 Announce Type: new  Abstract: Generative search engines are transforming content visibility by replacing ranked links with synthesized answers and citation panels. While online content accompanied by engagement signals, such as social media posts, are prevalent, the extent to which these signals influence citation allocation within generative search remains understudied. We examine these dynamics in a controlled generative search environment built over a corpus of 149K Instagram posts across three domains, with four language models and four presentation conditions that vary in ranking order and whether engagement signals are shown. We find that altering the presentation reshapes which sources are cited from an identical candidate pool. By controlling for position, relevance, and linguistic features, we show that when engagement signals are present, posts with higher engagement are systematically more likely to be cited. Further, we show that while this effect is mode
    
[^16]: Living Evidence（动态证据）：一个大语言模型辅助的可追溯、持续更新的证据综合平台

    Living Evidence: a large language model-assisted platform for traceable, continuously updated evidence synthesis

    [https://arxiv.org/abs/2612.49624](https://arxiv.org/abs/2612.49624)

    本文构建并验证了开源平台“Living Evidence”，利用大语言模型在研究者监督下实现从文献检索、引文核查提取到标准化编码的全流程可追溯证据综合，并可持续更新为可比的临床发现仪表板。

    

    目的：构建并验证“Living Evidence”，这是一个开源平台，利用大语言模型完成从文献检索到可比发现仪表板的证据获取全过程。材料与方法：研究者设定问题并做出最终决策。该平台查找研究，提取每项效应估计值并附上支持性引文，再与原文进行核对；将人群、药物和结局编码为标准术语（SNOMED CT、RxNorm以及解剖学治疗学化学分类ATC），并将效应估计值归类到各个临床问题中，而不进行数据合并。在筛选、提取、源文核查和编码过程中，两个模型独立工作，第三个模型负责仲裁。我们在胰高血糖素样肽-1受体激动剂（GLP-1 RA）与癌症的观察性研究上运行了该平台。结果：在371条初始记录中，该平台纳入了109项研究，保留了3,726个效应估计值；其中符合临床问题的估计值形成了459个临床问题，9（摘要原文在此处中断）

    arXiv:2612.49624v1 Announce Type: new  Abstract: Objective: To build and validate the Living Evidence, an open-source platform that uses large language models to retrieve evidence from literature search to a dashboard of comparable findings. Materials and Methods: The researcher sets the question and makes the final decisions. The platform finds studies, extracts each estimate with a supporting quote and checks it against the source, codes populations, drugs and outcomes to standard vocabularies (SNOMED CT, RxNorm and Anatomical Therapeutic Chemical classes), and groups the estimates into clinical questions, without pooling them. In screening, extraction, source checking and coding, two models work independently and a third adjudicates. We ran it on observational studies of glucagon-like peptide-1 receptor agonists and cancer. Results: Of 371 initial records, the platform included 109 studies and kept 3,726 effect estimates. Those that fitted a clinical question formed 459 questions, 9
    
[^17]: 从品牌偏好到位置偏差：营销声明如何重塑大语言模型的产品推荐

    From Brand Preference to Position Bias: How Marketing Claims Reshape LLM Product Recommendations

    [https://arxiv.org/abs/2612.49494](https://arxiv.org/abs/2612.49494)

    营销声明能让新品牌在大语言模型的产品推荐中击败成熟品牌，但这种优势高度依赖位置偏差——当产品排列顺序反转时，多数模型会让在位品牌重新夺回推荐多数。

    

    一个新品牌在添加营销声明后开始赢得推荐。但当产品交换位置时，它还能继续获胜吗？我们分析了三个大型语言模型共2,219次选择。每个模型在一个成熟护肤品牌（在位者）与一个虚构的挑战者品牌之间做出选择。在未添加营销文本时，在位者赢得了全部147次有效选择。当挑战者被列在首位时，它在90次比较中的44次赢得了多数；但在这44次中的19次里，当顺序反转时，在位者重新夺回了多数。这种情况出现在GPT-4o-mini的20个案例中的13个、Claude Sonnet的8个中的6个，而Gemini Flash的16个案例中均未出现。在一个涵盖英语和中文四种护肤任务的公开数据集中，挑战者被列在第二位时，失去了46次首位获胜中的24次。在产品属性分五个层级变化的81个系列中，两个位置之间选择率的平均绝对差距在第一次改进时最大。对于某些模型，（摘要原文在此处截断）

    arXiv:2612.49494v1 Announce Type: new  Abstract: A new brand starts winning recommendations after adding a marketing claim. Does it still win when the products switch places? We analyze 2,219 choices by three large language models. Each model chose between an established skincare brand (the incumbent) and a fictional challenger. With no added text, the incumbent won all 147 valid choices. When listed first, the challenger won a majority in 44 of 90 comparisons. In 19 of those 44, the incumbent regained the majority when the order was reversed. This happened in 13 of 20 cases with GPT-4o-mini, six of eight with Claude Sonnet and none of 16 with Gemini Flash. In a related public dataset covering four skincare tasks in English and Chinese, the challenger lost 24 of 46 first-position wins when listed second. Across 81 series in which a product attribute varied over five levels, the mean absolute gap in selection rates between positions was largest at the first improvement. For some models,
    
[^18]: GainRank：面向深度研究智能体的边际收益重排序

    GainRank: Marginal-Gain Reranking for Deep-Research Agents

    [https://arxiv.org/abs/2612.49492](https://arxiv.org/abs/2612.49492)

    提出GainRank——一个根据智能体访问历史按边际收益（与问题相关但尚未被覆盖）对候选文档进行评分重排序的紧凑交叉编码器，其训练无需标准答案，能显著提升深度研究智能体的答案准确率并减少搜索步数。

    

    深度研究智能体在搜索过程中需要能够补充有用信息的证据。一篇相关文档可能对已访问过的文档几乎没有额外贡献，从而占据了一个本可以用来呈现缺失证据的结果位置。我们研究了边际收益重排序（marginal-gain reranking），该方法倾向于选择与主要问题相关但尚未被之前访问过的文档所覆盖的候选内容。使用在线LLM裁判的概念验证实验表明，与基于相关性的重排序相比，按边际收益进行重排序可以减少智能体的搜索步数。我们提出了GainRank，这是一个紧凑的交叉编码器，它根据智能体的访问历史对候选内容的边际收益进行评分。它的训练基于由Qwen3.5-27B对相关性和覆盖度的判断离线导出的收益标签，无需访问标准答案（gold answers）。在使用Tongyi的四个第一阶段检索器上，GainRank相对于不进行重排序的基线，在InfoSeek-Eval上平均提升答案准确率7.0个百分点，以及8.0个……

    arXiv:2612.49492v1 Announce Type: new  Abstract: Deep-research agents need evidence that adds useful information as their searches progress. A relevant document may contribute little beyond previously visited documents, occupying a result slot that could otherwise present missing evidence. We study marginal-gain reranking, which favours candidates that are relevant to the main question but not yet covered by previously visited documents. A proof of concept with online LLM judges shows that reranking by marginal gain reduces agent steps compared with relevance reranking. We introduce GainRank, a compact cross-encoder that scores candidates by their marginal gain given the agent's visit history. It is trained on gain labels derived offline from Qwen3.5-27B judgements of relevance and coverage, without access to gold answers. Across four first-stage retrievers with Tongyi, GainRank improves answer accuracy over no reranking by an average of 7.0 percentage points on InfoSeek-Eval and 8.0 p
    
[^19]: 前十大检查遗漏了什么：跨上下文预算的检索器升级校准

    What Top-10 Checks Miss: Calibrating Retriever Upgrades Across Context Budgets

    [https://arxiv.org/abs/2612.49490](https://arxiv.org/abs/2612.49490)

    该论文提出利用共形风险控制在查询级别校准检索器升级前后的排序选择，解决了仅在大截断处评估会遗漏较小上下文预算下相关证据丢失的问题，从而在控制风险的同时保留更多检索效用。

    

    检索器升级可以在提高平均检索效果的同时，将相关证据移至下游应用可用上下文之外。这给向具有不同上下文预算的应用提供相同排序结果的服务带来了问题。我们使用共形风险控制来校准查询级别在现有排序与候选排序之间的选择。该策略将在任何评估深度上先前成功检索的丢失视为性能退化。在Natural Questions数据集上，在最大截断处的评估遗漏了较小预算下的大多数性能退化。联合校准减少了这些损失，并在相似的观测风险下比随机切换保留了更多的检索效用，尽管经验风险略微超过了目标。在一项探索性问答研究中，该策略比无限制替换保留了更多先前正确的答案，同时保留了其大部分准确率提升。

    arXiv:2612.49490v1 Announce Type: new  Abstract: A retriever upgrade can improve average retrieval effectiveness while moving relevant evidence beyond the context available to a downstream application. This creates a problem for services that supply the same ranking to applications with different context budgets. We use conformal risk control to calibrate a query-level choice between the incumbent and candidate rankings. The policy treats the loss of a previously successful retrieval at any evaluated depth as a regression. On Natural Questions, evaluation at the largest cutoff missed most regressions at smaller budgets. Joint calibration reduced these losses and preserved more retrieval utility than random switching at similar observed risk, although empirical risk narrowly exceeded the target. In an exploratory question-answering study, the policy preserved more previously correct answers than unrestricted replacement while retaining much of its accuracy gain.
    
[^20]: 共形过滤下混合检索增益的实证研究

    An Empirical Study of Hybrid Retrieval Gains under Conformal Filtering

    [https://arxiv.org/abs/2612.49484](https://arxiv.org/abs/2612.49484)

    该实证研究发现共形过滤会削弱甚至逆转混合检索相对密集检索的答案率优势，且这一逆转现象对校准集划分敏感，表明检索增益未必能完整传递到用户端。

    

    混合检索相比单纯密集检索能够从语言模型中引出更多答案。但当共形过滤器可以扣留答案时，这些增益中有多少能够真正到达用户？我们在检索增强生成场景下研究这一问题，将初始弃答与生成后被抑制的答案区分开来。在多个问答基准上，混合检索在答案率上通常保持对密集检索的优势，尽管在最严格的事实性目标下差距会缩小。在NewsQA数据集上，过滤器删除了足够多的混合检索答案，以致在更大检索深度下逆转了两种方法的排名。这种逆转对校准集的划分方式较为敏感。使用Claude进行的探索性复现保持了总体优势，但没有重现该逆转现象。BM25与两种神经检索方法相比仍然具有竞争力。通过追踪答案在生成与过滤过程中的变化，本研究揭示了检索优势在何处减弱、消失或改变方向。

    arXiv:2612.49484v1 Announce Type: new  Abstract: Hybrid retrieval can elicit more answers from a language model than dense retrieval alone. How many of those gains reach users when a conformal filter can withhold an answer? We study this question in retrieval-augmented generation by separating initial abstentions from answers suppressed after generation. Across question answering benchmarks, hybrid retrieval generally retains an advantage in answer rate over dense retrieval, although the gap narrows at the strictest factuality target. On NewsQA, the filter removes enough hybrid answers to reverse the ranking at the greater retrieval depth. This reversal is sensitive to the calibration split. An exploratory replication with Claude preserves the aggregate advantage but does not reproduce the reversal. BM25 remains competitive with both approaches. Tracking answers through generation and filtering reveals where a retrieval advantage diminishes, disappears or changes direction.
    
[^21]: 面向化工过程安全的AI智能体：事故与执法分析

    AI Agents for Chemical Process Safety: Incident and Enforcement Analysis

    [https://arxiv.org/abs/2612.49463](https://arxiv.org/abs/2612.49463)

    该论文开发了一个用于化工过程安全分析的多智能体AI系统，通过监督者整合文档搜索与结构化数据查询的结果，在基准测试中将目标来源排入前五的命中率（70.6%）远超传统检索增强生成（31.1%）。

    

    分析化工制造中的事故与执法行动需要工程师从调查报告、建议措施、法规和检查记录中提取证据。人工审查十分费力，且术语和归档实践的差异可能会掩盖相关证据。我们开发了一个多智能体系统，用于搜索文档和查询结构化数据，并由一个监督者将各智能体的发现整合为带有引用的响应。我们使用包含214个标准问题和24个对抗性问题的基准对该系统进行了评估，并重新审视了此前对美国79起化工厂事故的分析。对于193个符合条件的问题，在三次运行中，该系统在70.6%的情况下将目标来源排在前五个结果之中。传统检索增强生成（RAG）在单次运行中达到31.1%，单个智能体达到29.0%。通过按来源交错排列传统搜索结果，命中率从31.1%提升至63.2%。对于管道（内容在此处截断）……

    arXiv:2612.49463v1 Announce Type: new  Abstract: Analyzing incidents and enforcement actions in chemical manufacturing requires engineers to extract evidence from investigation reports, recommendations, regulations and inspection records. Manual review is laborious, and differences in terminology and filing practices can obscure relevant evidence. We developed a multi-agent system to search documents and query structured data. A supervisor combines the agents' findings into a response with citations. We evaluated the system using a benchmark of 214 standard and 24 adversarial questions and revisited an earlier analysis of 79 US chemical plant incidents. For 193 eligible questions, the system placed a target source among the first five results in 70.6% of cases across three runs. Conventional retrieval-augmented generation achieved 31.1% and a single agent achieved 29.0% in one run each. Interleaving conventional search results by source raised the rate from 31.1% to 63.2%. For a piping
    
[^22]: 保持弱信号在视野中：一种基于网络的太空研究前瞻性文本挖掘方法

    Keeping Weak Signals in View: A Network-Based Approach to Text Mining for Foresight in Space Research

    [https://arxiv.org/abs/2612.49400](https://arxiv.org/abs/2612.49400)

    本文提出一种基于网络的文本挖掘方法和候选列表验证策略，能够在前瞻性研究中捕捉主题建模方法（如BERTopic）容易遗漏的罕见弱信号概念，并通过2010-2015年太空研究文献的历史回溯验证了其有效性。

    

    前瞻性研究的任务之一是捕捉变化的早期迹象，在科学领域，这些迹象往往表现为仅在少数论文中被提及的罕见概念。文本挖掘能够搜索远超人类阅读能力的大量论文，但一个不在候选列表中的概念永远无法到达那些判断其重要性的专家手中。本文提出了一种验证此类候选列表的策略，以及一种基于网络的方法，用于找回基于主题建模的前瞻性研究容易遗漏的罕见概念。所有方法仅阅读2010-2015年的空间研究摘要，并使用仅在2015年之前文本上训练的语言模型生成的嵌入。每个列表都与一个包含975个短语的核查清单进行比较，这些短语在2010-2015年间罕见，但在2020-2025年变得常见。这一比较显示了每种方法在当时会将哪些短语保留在视野中，而不要求其预测这些短语的增长。标准BERTopic（一种广泛使用的主题建模方法）仅找回了975个短语中的1个。

    arXiv:2612.49400v1 Announce Type: new  Abstract: One of the tasks of foresight is to notice early signs of change, and in science these often appear as rare concepts mentioned in only a few papers. Text mining can search far more papers than a human can read, but a concept missing from its list of candidates never reaches the experts who judge what matters. This paper proposes a strategy for validating such lists and a network-based method for recovering rare concepts that foresight studies based on topic modelling can miss. All methods read only space research abstracts from 2010-2015 and use embeddings from a language model trained only on text up to 2015. Each list is compared with a checklist of 975 phrases that were rare in those years and common in 2020-2025. The comparison shows which of these phrases each method would have kept in view at the time, without asking it to predict their growth. Standard BERTopic, a widely used topic modelling method, recovered 1 of the 975 phrases,
    
[^23]: 语义缓存验证器在何处失效：最小对、不确定性与校准漂移

    Where Semantic Cache Verifiers Break: Minimal Pairs, Uncertainty, and Calibration Drift

    [https://arxiv.org/abs/2612.49380](https://arxiv.org/abs/2612.49380)

    该论文通过最小对、不确定性机制和校准漂移的系统压力测试，揭示语义缓存验证器对对抗性编辑依然脆弱——现成验证器接受84%的对抗样本，而词级差异、LLM裁判延迟和共形门控等补救措施均不如成本调优阈值加定期重新校准的简单方案。

    

    语义缓存使用小型交叉编码器和校准阈值来验证边缘命中。我们在三个基准数据流和一个真实客服数据流上对此进行了压力测试。(1) 在306个由大语言模型生成的最小对上，现成的验证器在强制验证下接受率达到84.0%，而领域内微调并无帮助。仅假接受本身就足以造成误导：对缓存查询进行词级差异比较可将假接受降至12.4%，但这主要是通过拒绝正确的改写实现的。在与对抗性编辑幅度相当的正确编辑上，词级差异方法在所有八组对比中均产生负面影响；只有使用针对性数据进行训练的NLI预训练交叉编码器明显优于相似度方法（AUC 0.82-0.86 对比 0.68），但在10%假拒绝率下仍会接受41-51%的对抗对。(2) 基于边际的LLM裁判延迟机制以及每请求的共形门控，均无法超越经过成本调优的阈值加定期重新校准这一简单方案。(3) 被舍弃的检索相似度信息仅对弱验证器有所帮助。在两候选级联中，第二……（原文摘要截断）

    arXiv:2612.49380v1 Announce Type: new  Abstract: Semantic caches verify borderline hits with a small cross-encoder and a calibrated threshold. We stress-test this on three benchmark streams and a real support stream. (1) On 306 LLM-generated minimal pairs, an off-the-shelf verifier accepts 84.0% under forced verification, and in-domain fine-tuning does not help. False accepts alone mislead: a word-level diff of the cached query cuts them to 12.4% mostly by rejecting correct rewordings. On correct edits as small as the adversarial ones, the diff hurts in all eight comparisons, and only an NLI-pretrained cross-encoder with targeted data clearly beats similarity (AUC 0.82-0.86 vs 0.68), still accepting 41-51% of adversarial pairs at 10% false rejects. (2) Margin-based deferral to an LLM judge and a per-request conformal gate do not beat a cost-tuned threshold with periodic recalibration. (3) The discarded retrieval similarity helps only a weak verifier. In a two-candidate cascade the seco
    
[^24]: 搜索增强模型在相同提示下是否比对手更多地引用其开发者自己的网络资产？——对2025年3月至5月公开Search Arena对战的配对分析

    Do search-augmented models cite their own developer's web properties more than the opponent on the same prompt? A paired analysis of the public Search Arena battles, March to May 2025

    [https://arxiv.org/abs/2612.49366](https://arxiv.org/abs/2612.49366)

    该研究通过对公开Search Arena对战数据的配对分析发现，Gemini在同一提示下引用Google自有域名的比例仅比对手高1.13个百分点，未达到预先设定的2个百分点的实质性差异标准。

    

    搜索增强语言模型会引用网页，而其中一些网页属于模型开发者自身。我们探究的问题是：模型是否在相同提示下比对手模型更多地引用其开发者拥有的主机域名。我们使用公开的Search Arena发布数据（2025年3月至5月的24,069场对战，涵盖来自Google、OpenAI和Perplexity的12个搜索模型的API版本），将每场对战的两方进行配对，并依据一份在分析运行前即已固定的所有者名单统计被引用链接。在4,303场其中一方为Gemini模型的对战中，Google拥有的主机平均占Gemini一方引用链接的5.73%，占对手方的4.60%，差异为1.13个百分点（98.33%置信区间为0.49至1.78），低于预先设定的2个百分点这一最小关注差异阈值。关于Gemini的重定向链接在数据发布前如何处理并无文档记录；我们的规则在发布数据中未发现此类链接。仅作描述性说明：YouTube解释了这一差异（1.30个百分点）……（摘要原文在此处被截断）

    arXiv:2612.49366v1 Announce Type: new  Abstract: Search-augmented language models cite web pages, and some of those pages belong to the model's own developer. We ask whether a model cites its developer's hosts more than a rival model does on the same prompt. We use the public Search Arena release (24,069 battles from March to May 2025, API versions of 12 search models from Google, OpenAI and Perplexity), pair the two sides of each battle, and count cited links on an owner list fixed before the run. In 4,303 battles with a Gemini model on one side, Google-owned hosts were on average over battles 5.73% of the Gemini side's cited links and 4.60% of the opponent's, a difference of 1.13 percentage points (98.33% interval 0.49 to 1.78), below the 2 points set in advance as the smallest difference of interest. How Gemini's redirect links were handled before release is undocumented; our rule found none in the release. As description only: YouTube accounts for the difference (1.30 points); the 
    
[^25]: 忠实度摘要：近似向量搜索的执行前计划选择

    Fidelity Synopses: Pre-Execution Plan Selection for Approximate Vector Search

    [https://arxiv.org/abs/2610.41407](https://arxiv.org/abs/2610.41407)

    该论文提出“忠实度摘要”方法，借鉴关系型数据库的离线摘要思想，在执行前预测各近似向量搜索配置的忠实度，从而为每个查询动态选择满足其需求的最低成本配置，在典型场景下可将近似搜索成本减半。

    

    向量搜索已成为一种具有多种物理实现的数据库算子：不同的索引族、构建时与搜索时参数，以及压缩或磁盘驻留的变体。每种实现都在成本与忠实度之间进行权衡，忠实度指某个配置返回的查询精确top-k最近邻的比例。然而现有部署通常离线选定一种配置并用于所有查询，因此它们按最难处理的查询来配置规模，而对其他查询支付了过高的成本。在一个包含580万条目的LAION基准测试中（使用四种嵌入模型），若让每个查询都运行在满足其需求的最低成本配置上，在典型设置下可将成本大致减半。要利用这一点，需要在运行前预测每个配置的忠实度，这十分困难，因为忠实度恰恰是由近似索引试图避免的精确搜索所定义的。关系型优化器通过离线摘要解决了基数估计的类似问题；我们为向量搜索提出了对应的方案。

    arXiv:2610.41407v1 Announce Type: cross  Abstract: Vector search has become a database operator with many physical implementations: different index families, build-time and search-time parameters, and compressed or disk-resident variants. Each trades cost against fidelity, the fraction of a query's exact top-k nearest neighbors that a configuration returns. Deployments nevertheless choose one configuration offline and use it for every query, so they are sized for their hardest queries and overpay for the rest. On a 5.8M-item LAION benchmark with four embedding models, running each query on the cheapest configuration that suffices for it would roughly halve the cost in a typical setting. Exploiting this requires predicting each configuration's fidelity before running it, which is hard because fidelity is defined by the very exact search that approximate indexes avoid. Relational optimizers solve the analogous problem for cardinality with offline synopses; we propose one for vector searc
    
[^26]: 面向压缩兼容的稀疏长上下文大语言模型推理的自索引注意力

    Self-Indexing Attention for Compression-Compatible Sparse Long-Context LLM Inference

    [https://arxiv.org/abs/2609.13205](https://arxiv.org/abs/2609.13205)

    提出了一种免训练的自索引注意力框架，利用共享的1比特符号索引在预填充和解码阶段统一实现高效token检索，同时兼容外部KV缓存压缩，在5%注意力密度下达到接近密集注意力的准确率，并获得高达6.1倍预填充和10.3倍解码的算子加速。

    

    稀疏长上下文推理需要在预填充（prefill）和解码（decode）两个阶段都进行高效的token检索。现有方法通常对这两个阶段采用不同的检索策略，导致单一检索表示无法在整个推理过程中被复用。我们提出了自索引注意力，这是一个基于共享变换域符号-幅值表示的免训练框架。键值符号提供了一个可复用的token级索引，用于分组的预填充选择和解码检索，同时该表示与外部KV缓存压缩保持兼容，无需单独的索引器元数据。这种1比特索引通过现代加速器广泛支持的按位运算实现高效检索。在5%注意力密度下，自索引注意力在LongBench和RULER基准上仍接近密集注意力的表现，并实现了高达6.1倍的预填充和10.3倍的解码注意力算子加速。与TurboQuant和DeepSeekV4-Flash结合的实验进一步验证了该方法的有效性。

    arXiv:2609.13205v1 Announce Type: cross  Abstract: Sparse long-context inference requires efficient token retrieval in both prefill and decode. Existing methods often use different retrieval strategies for the two stages, preventing one retrieval representation from being reused throughout inference. We propose Self-Indexing Attention, a training-free framework built on a shared transform-domain sign-magnitude representation. The key signs provide a reusable token-level index for grouped prefill selection and decode retrieval, while the same representation remains compatible with external KV-cache compression without separate indexer metadata. This 1-bit index enables efficient retrieval through bitwise operations widely supported by modern accelerators. At 5% attention density, Self-Indexing Attention remains close to dense attention on LongBench and RULER and achieves up to 6.1x prefill and 10.3x decode attention-operator speedups. Experiments with TurboQuant and DeepSeekV4-Flash fur
    
[^27]: SciLENS：用于科学本地化证据导航与综合的强化学习驱动自主智能体

    SciLENS: RL-Driven Autonomous Agents for Scientific Localized Evidence Navigation and Synthesis

    [https://arxiv.org/abs/2609.03338](https://arxiv.org/abs/2609.03338)

    SciLENS提出了一个完全本地化运行的强化学习驱动自主智能体框架，开创性地将结构化可视化集成到推理循环中以缓解上下文耗尽，并通过自动化的多跳子图合成流水线与跨模型共识验证实现无需人工标注的智能体训练，从而在约1200万条学术记录上实现科学证据的本地化导航与综合。

    

    科学文献综合智能体日益依赖专有在线服务，这限制了系统的可复现性、隐私保护和离线部署能力。为应对这一挑战，我们提出了SciLENS（科学本地化证据导航与综合系统），一个完全本地化运行的自主智能体框架，其构建于索引约1200万条学术记录的双层基础设施之上。SciLENS开创性地将结构化可视化作为可操作工具集成到推理循环中，使智能体能够将复杂的引用拓扑结构压缩为经过验证的数据驱动图表，从而在宏观层面的文献综合过程中缓解上下文耗尽问题。为了在没有人工标注的情况下训练该智能体，我们开发了一个自动化数据合成流水线，从引用知识图谱中提取多跳子图，并通过20个前沿模型的跨模型共识进行验证。随后，智能体通过反向分解评分准则进行对齐训练。

    arXiv:2609.03338v1 Announce Type: new  Abstract: Scientific literature synthesis agents increasingly rely on proprietary online services, limiting reproducibility, privacy, and offline deployment. To address this challenge, we introduce SciLENS Scientific Localized Evidence Navigation and Synthesis), a fully local autonomous agent framework operating on a dual-tier infrastructure indexing approximately 12 million academic records. SciLENS pioneers the integration of structural visualization as an actionable tool within the reasoning loop, enabling the agent to compress complex citation topologies into validated data-driven charts and thereby mitigate context exhaustion during macro-level synthesis. To train the agent without human annotation, we develop an automated data synthesis pipeline that extracts multi-hop subgraphs from a citation knowledge graph, verified by cross-model consensus among 20 frontier models. The agent is subsequently aligned through a reverse-decomposition rubric
    
[^28]: 推荐系统是否需要服务时语言模型推理？来自生成式与智能体场景的证据

    Is Serving-Time Language-Model Inference Necessary for Recommendation? Evidence from Generative and Agentic Settings

    [https://arxiv.org/abs/2608.01260](https://arxiv.org/abs/2608.01260)

    该论文提出基于恢复的机制审计方法与无需语言模型解码的LIME-Rec，证明在单轮下一物品排序中服务时语言模型推理并非必要，且LIME-Rec在三个Amazon数据集的全部12个组合上全面超越现有基于语言模型的推荐系统。

    

    语言模型（LMs）在推荐系统中的应用日益增多，用于生成推荐或协调推荐工具。然而，其优异性能是否意味着服务时的语言模型推理是必要的？我们在单轮下一物品排序的场景下研究了这一问题。我们引入了基于恢复的机制审计方法，在受控的信息与评估条件下，测试独立的替代方案能否在不使用被审计推理机制的情况下达到基于语言模型推荐系统的准确率。针对生成式推荐，我们提出了LIME-Rec，它结合了序列、协同与离线语义信息，而无需自回归语言模型解码。在三个Amazon Reviews数据集上，LIME-Rec在全部12个数据集-指标组合中均取得了最高的报告平均值，在Recall@10上相比基于语言模型的生成式推荐系统GRAM取得了高达15.2%的相对提升。

    arXiv:2608.01260v3 Announce Type: replace-cross  Abstract: Language models (LMs) are increasingly used in recommender systems to generate recommendations or coordinate recommendation tools. However, does their strong performance imply that serving-time LM inference is necessary? We examine this question in the setting of single-turn next-item ranking. We introduce recovery-based mechanism auditing, which tests whether independent alternatives can achieve the accuracy of LM-based recommender systems without the audited inference mechanisms under controlled information and evaluation conditions. For generative recommendation, we propose LIME-Rec, which combines sequential, collaborative, and offline semantic information without autoregressive LM decoding. On three Amazon Reviews datasets (Beauty, Toys, and Sports), LIME-Rec achieves the highest reported mean in all 12 dataset-metric combinations, with up to a 15.2% relative improvement in Recall@10 over GRAM, an LM-based generative recom
    
[^29]: RRCM：面向大语言模型推荐的排序驱动协同记忆与元记忆检索框架

    RRCM: Ranking-Driven Retrieval over Collaborative and Meta Memories for LLM Recommendation

    [https://arxiv.org/abs/2605.07129](https://arxiv.org/abs/2605.07129)

    该论文提出RRCM框架，通过排序驱动的检索与推理机制，自适应地从协同记忆和元记忆中为大语言模型推荐构建决策相关的上下文，解决固定上下文构建策略的局限与上下文窗口过载导致的细粒度证据丢失问题。

    

    大语言模型已成为推荐系统的一种有前景的新范式，具备强大的语义理解与自然语言推理能力。尽管近期取得了进展，基于大语言模型的推荐系统在从异构证据中构建决策相关上下文时仍面临两大挑战。其一，现有方法往往依赖固定的上下文构建策略：协同行为证据和物品侧元数据通常通过预定义提示词、静态检索流水线或手工设计的注入机制来融入，难以确定哪些信息对每个具体实例真正有益。其二，丰富的元数据和交互历史容易使上下文窗口不堪重负，而激进的压缩或过滤又可能丢弃对排序至关重要的细粒度证据。为应对这些挑战，我们提出了RRCM，一个在协同记忆与元记忆之上构建的、由排序驱动的检索与推理框架。

    arXiv:2605.07129v3 Announce Type: replace-cross  Abstract: Large language models (LLMs) have emerged as a promising paradigm for recommender systems, offering strong semantic understanding and natural-language reasoning. Despite recent progress, LLM-based recommenders still face two challenges in constructing decision-relevant contexts from heterogeneous evidence. First, existing methods often rely on fixed context construction strategies: collaborative behavioral evidence and item-side metadata are typically incorporated through predefined prompts, static retrieval pipelines, or hand-crafted injection mechanisms, making it difficult to determine what information is truly beneficial for each instance. Second, rich metadata and interaction histories can easily overwhelm the context window, while aggressive compression or filtering may discard fine-grained evidence critical for ranking. To address these challenges, we propose RRCM, a ranking-driven retrieval-and-reasoning framework over 
    
[^30]: 定位条目与总计皆可能有误的表格中的错误

    Locating Errors in Tables Whose Entries and Totals May Both Be Wrong

    [https://arxiv.org/abs/2604.23588](https://arxiv.org/abs/2604.23588)

    该论文研究了当表格的条目与总计都可能出错时如何定位错误，给出了使表格恢复自洽的最短更正列表长度的公式与唯一性判定条件，并证明在错误位置固定、大小随机的假设下，真实的更正几乎必然是唯一的最短列表。

    

    报告通常会打印一个表格，并附有每行的总计、每列的总计以及一个总总计。当条目和总计都可能出错时，我们探讨失败的求和运算能告诉我们错误出在哪里。我们假设正确的表格能够精确相加（不含舍入），并且一次更正可以用任何实数（包括负数）替换任何印刷数字。我们寻找使表格能够正确相加的最短更正列表，给出了其长度的公式，并描述了何时只有一个最短列表。即使最短列表是唯一的，它也不一定是真实的那个，因为错误可能部分相互抵消。将行总计视为额外的一列，列总计视为额外的一行，总总计位于两者的交汇处。假设错误的位置是固定的，而错误的大小是随机的且服从一个联合概率密度。那么，以概率一，真实的更正是唯一的……（摘要在此处被截断）

    arXiv:2604.23588v2 Announce Type: replace  Abstract: Reports often print a table together with a total for every row, a total for every column and a grand total. We ask what failed sums say about where the mistakes are, when entries and totals can both be wrong. We assume that the correct table adds up exactly, without rounding, and that a correction may replace any printed number by any real number, including a negative one. We look for the shortest lists of corrections that make the table add up. We give a formula for their length and describe when there is only one shortest list. A shortest list need not be the true one, even if it is the only one, because mistakes can cancel in part. Count the row totals as a further column and the column totals as a further row, with the grand total where the two meet. Suppose that the positions of the mistakes are fixed and that their sizes are random with a joint probability density. Then, with probability one, the true corrections are the only 
    
[^31]: 例外中的例外：一条规则需要被读到多深？

    Exceptions to Exceptions: How Deep Must a Rule Be Read?

    [https://arxiv.org/abs/2604.23585](https://arxiv.org/abs/2604.23585)

    该论文证明：对于含嵌套例外的树状法律文本，当条件满足概率低于某临界值时，有限深度阅读的出错概率随深度指数衰减；一旦超过该临界值，任何阅读深度下都存在以固定正概率被误读的文本。

    

    法律可以包含“例外的例外”。一条条款恰好在其条件被满足且其任何例外都不适用时才适用。读者沿着一条规则的例外逐层深入到某个深度，并仅凭条件来判断最后到达的条款。如果各条件是否满足是相互独立的随机事件，那么需要阅读到多深？设这些条款在规则之下构成一棵有限树。固定每条条款的例外数量上限（至少为二）以及条件满足概率的上限（小于一）。我们证明：当该概率低于某个临界值时，错误回答的概率存在一个对所有此类文本普遍适用的界，该界随阅读深度呈指数递减；而当该概率高于临界值时，在每个深度都存在某些此类文本以至少固定的正概率被误读。该临界值源自随机树上针对正则文本的博弈，其中每个条件都具有最大概率，且位于最末层之上的每条条款都具有最大……

    arXiv:2604.23585v2 Announce Type: replace  Abstract: Laws can contain exceptions to exceptions. A provision applies exactly when its condition is met and none of its exceptions applies. A reader follows the exceptions from a rule down to some depth and judges those reached last by their conditions alone. How much must be read if conditions are met independently at random? Let the provisions form a finite tree below the rule. Fix a maximal number of exceptions per provision, at least two, and a maximal probability of a condition, below one. We show that, below a critical value of this probability, the chance of a wrong answer has a bound, common to all such texts, that decreases exponentially with depth. Above it, at every depth some such texts are read wrongly with at least a fixed positive probability. The critical value is known from games on random trees for regular texts, in which every condition has the maximal probability and every provision above the last level has the maximal n
    
[^32]: WebExpert：具有评论家引导专家经验的高精度搜索领域感知网络智能体

    WebExpert: domain-aware web agents with critic-guided expert experience for high-precision search

    [https://arxiv.org/abs/2604.06177](https://arxiv.org/abs/2604.06177)

    WebExpert是一个领域感知的网络智能体，通过句子级经验检索、弱监督面板归纳和偏好优化规划三项创新，在金融、生物医学等专业领域的网络搜索任务中显著提升答案精确匹配率并减少页面跳转次数。

    

    金融、生物医学和制药等领域的专业网络任务仍然具有挑战性，原因在于缺乏领域先验知识：查询容易漂移、证据噪声大、推理脆弱。我们提出了WebExpert，一个领域感知的网络智能体，其特点包括：(i) 基于主题合并和规则蒸馏的句子级经验检索；(ii) 轻量模式的面板归纳，通过弱监督自举出时间/地区/政策/行业等面板维度，而非依赖静态手写词库；(iii) 偏好优化规划，通过成对偏好学习和覆盖率感知目标共同改进查询规划与检索。在推理阶段，轻量级经验门控使解码偏向活跃面板维度，并在低检索置信度时执行回退机制。在GAIA、GPQA、HLE和WebWalkerQA基准上，WebExpert相比最强的浏览基线将答案精确匹配率（EM）提升了1.5-1.8个百分点（WebExpert+SFT提升3.0-4.4个百分点），同时减少了页面跳转次数。

    arXiv:2604.06177v2 Announce Type: replace-cross  Abstract: Specialized web tasks in finance, biomedicine, and pharmaceuticals remain challenging due to missing domain priors: queries drift, evidence is noisy, and reasoning is brittle. We present WebExpert, a domain-aware web agent featuring: (i) sentence-level experience retrieval with topic merging and rule distillation, (ii) schema-light facet induction that bootstraps time/region/policy/industry facets from weak supervision instead of static hand-written lexicons, and (iii) preference-optimized planning that jointly improves query planning and retrieval via pairwise preference learning alongside a coverage-aware objective. At inference, a lightweight experience gate biases decoding toward active facets with fallback under low-retrieval confidence. On GAIA, GPQA, HLE, and WebWalkerQA, WebExpert improves Answer Exact Match (EM) by 1.5-1.8 pp (and WebExpert+SFT by 3.0-4.4 pp) over the strongest browsing baseline while reducing page hop
    
[^33]: InfoDCL：信息性噪声增强的基于扩散的对比学习

    InfoDCL: Informative Noise Enhanced Diffusion Based Contrastive Learning

    [https://arxiv.org/abs/2512.16576](https://arxiv.org/abs/2512.16576)

    提出了InfoDCL框架，通过将噪声与辅助语义信息融合的单步扩散过程生成真实用户偏好作为对比视图，并采用协同训练目标策略来增强推荐系统中的对比学习。

    

    对比学习在推荐系统中展现出了巨大的潜力。由于无法获知用户的真实偏好，现有方法通常通过随机扰动原始交互图来构建更稀疏的视图。鉴于推荐数据的稀疏特性，这种范式只能捕获不足的语义信息。为解决这一问题，我们提出了InfoDCL，一种新颖的基于扩散模型的推荐对比学习框架。不同于注入随机采样的高斯噪声，我们采用单步扩散过程将噪声与辅助语义信息相融合以生成信号，并将其输入标准扩散过程，从而生成真实的用户偏好作为对比视图。此外，基于对InfoDCL中生成过程与偏好学习之间相互影响的全面分析，我们构建了协同训练目标策略来……

    arXiv:2512.16576v2 Announce Type: replace  Abstract: Contrastive learning has demonstrated promising potential in recommender systems. Existing methods typically construct sparser views by randomly perturbing the original interaction graph, as they have no idea about the authentic user preferences. Owing to the sparse nature of recommendation data, this paradigm can only capture insufficient semantic information. To address the issue, we propose InfoDCL, a novel diffusion-based contrastive learning framework for recommendation. Rather than injecting randomly sampled Gaussian noise, we employ a single-step diffusion process that integrates noise with auxiliary semantic information to generate signals and feed them to the standard diffusion process to generate authentic user preferences as contrastive views. Besides, based on a comprehensive analysis of the mutual influence between generation and preference learning in InfoDCL, we build a collaborative training objective strategy to tran
    
[^34]: OneEdit：一个神经-符号协同的知识编辑系统

    OneEdit: A Neural-Symbolic Collaboratively Knowledge Editing System

    [https://arxiv.org/abs/2409.07497](https://arxiv.org/abs/2409.07497)

    OneEdit是一个结合知识图谱与大语言模型的神经-符号协同知识编辑系统，通过自然语言实现便捷的知识管理，并利用回滚机制处理知识冲突和抵御有毒知识攻击。

    

    知识表示自人工智能诞生以来一直是其核心目标。符号知识图谱（KG）和神经大语言模型（LLM）都可以表示知识。知识图谱提供了高度准确且显式的知识表示，但面临可扩展性问题；而大语言模型提供了广泛的知识覆盖，但会产生巨大的训练成本，并且难以进行精确可靠的知识操作。为此，我们提出了OneEdit，一个使用自然语言进行协同知识编辑的神经-符号原型系统，它借助知识图谱与大语言模型实现易于使用的知识管理。OneEdit由三个模块组成：1）解释器，用于与用户进行自然语言交互；2）控制器，管理来自不同用户的编辑请求，利用带有回滚机制的知识图谱来处理知识冲突并防止有毒知识攻击；3）编辑器，利用来自控制器的知识来（执行编辑操作）……

    arXiv:2409.07497v2 Announce Type: replace  Abstract: Knowledge representation has been a central aim of AI since its inception. Symbolic Knowledge Graphs (KGs) and neural Large Language Models (LLMs) can both represent knowledge. KGs provide highly accurate and explicit knowledge representation, but face scalability issue; while LLMs offer expansive coverage of knowledge, but incur significant training costs and struggle with precise and reliable knowledge manipulation. To this end, we introduce OneEdit, a neural-symbolic prototype system for collaborative knowledge editing using natural language, which facilitates easy-to-use knowledge management with KG and LLM. OneEdit consists of three modules: 1) The Interpreter serves for user interaction with natural language; 2) The Controller manages editing requests from various users, leveraging the KG with rollbacks to handle knowledge conflicts and prevent toxic knowledge attacks; 3) The Editor utilizes the knowledge from the Controller to
    

