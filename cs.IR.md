# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [RAG over Compiled LLM-Wikis vs. Raw Documents: Per-Stage Failure Attribution and Cost-Scaling](https://arxiv.org/abs/2612.35420) | 该论文提出对RAG流程（源、编译、检索、答案生成）进行逐阶段失败归因的评估方法，实验表明基于LLM编译Wiki的检索相比原始文档并无系统性的答案质量优势，且编译损失会随输入超出上下文预算而增长。 |
| [^2] | [Exploiting Complementary Item Information for Generative Recommendation](https://arxiv.org/abs/2612.35385) | 提出CVGR²框架，通过联合建模多个互补的SID视图与稠密表示精炼，并利用重排序机制，克服单一语义标识符信息不足的局限，从而提升生成式推荐的性能。 |
| [^3] | [From Sessions to Tokens: Pathwise Credit Assignment for Long-Term User Engagement in Generative Recommendation](https://arxiv.org/abs/2612.35210) | 提出S2T-PO后训练框架，通过路径级信用分配将会话级反馈精确归因到生成式推荐中语义标识符的每个token，从而优化长期用户参与度。 |
| [^4] | [Online Retriever Selection from Large Pools under Partial Feedback](https://arxiv.org/abs/2612.35104) | 该论文提出一种基于赌博机算法的在线检索器选择方法，面对360个候选检索器的稀疏反馈，通过在相似问题及相似检索器之间共享观察结果，实现了比单一检索器基线更高的检索召回率。 |
| [^5] | [Rashomon Recall: What Makes a Memory System Win, Architecture or Benchmark?](https://arxiv.org/abs/2612.34986) | 该论文通过每个部件均可开关的记忆系统ICE与对话回放评测框架LSREP开展的预注册研究发现：记忆系统在不同基准测试上的胜负主要由基准测试本身的设问方式（如问题涉及的是谁的言语）决定，而非由记忆架构本身决定。 |
| [^6] | [When Retrieval Becomes Authority: Measuring and Mitigating Epistemic Drift in Retrieval-Augmented Generation](https://arxiv.org/abs/2612.34833) | 论文提出“检索诱导的认识漂移”这一新概念，指出RAG模型会将不可靠的检索内容视为权威并转化为自身结论而非仅作归属，并设计了区分“归属”与“背书”的评估框架来测量这种漂移。 |
| [^7] | [Real-Time Adaptive Tour Recommendation with Agentic AI](https://arxiv.org/abs/2612.34647) | AdaptTour提出了一个智能体AI系统的整体控制架构，通过融合天气、排队、交通中断、用户疲劳等行程中的实时信号，在锁定已执行行程的同时对剩余行程持续重规划，并在每轮迭代中强制执行预算、无障碍、成员偏好及碳排放等多重约束。 |
| [^8] | [OUKD: A Reproducible Framework and Web Corpus for Higher Education](https://arxiv.org/abs/2612.34597) | 本文提出了OUKD数据集及种子驱动的获取与处理框架，从加纳高等教育网站中采集并处理出149,457个唯一文档（约5,976万词），为机构信息检索和文献分析提供了可追溯、可复现的语料资源。 |
| [^9] | [DG-HCA: Dual-Granularity Hierarchical Credit Assignment for Generative Recommendation](https://arxiv.org/abs/2612.34367) | 提出 DG-HCA 双粒度层次化信用分配框架，通过在推理轨迹和 SID 动作两个层面分别分配信用，解决了生成式推荐中序列级强化学习粗粒度监督导致的信用信号冲突问题。 |
| [^10] | [MemVista: Domain-Adaptive User Memory Evolution for LLM Recommendation Agents](https://arxiv.org/abs/2612.34311) | MemVista 提出从推荐错误中自动学习领域自适应的“记忆侧面”来演化大语言模型推荐智能体的用户记忆，通过配置证据提取与画像合成，在十二个领域和六个骨干模型上显著优于基线方法。 |
| [^11] | [BEACON: A Scalable System for Investigating Generative AI Abuse](https://arxiv.org/abs/2612.34309) | BEACON通过将调查单元从单个提示词转变为跨账户和会话的相关请求社区，利用多语言嵌入、稀疏相似度图和社区检测，实现对生成式AI滥用事件的高效可扩展调查。 |
| [^12] | [UniMixer-V2: Co-Scaling Feature Interaction and Sequence Modeling in Recommenders](https://arxiv.org/abs/2612.34300) | 提出UniMixer-V2，通过归一化混合框架在单一模块内实现特征交互与序列建模的协同扩展，并通过共享用户侧计算提升推荐排序效率。 |
| [^13] | [RepeatMem: Scope-Aware Retrieval for Scope-Complete Queries in Long-Horizon Agent Memory](https://arxiv.org/abs/2612.34253) | RepeatMem 提出了一种可附加的检索模块，通过在会话到达时预先构建可复用、与查询无关的键到会话访问路径，并在推理时基于布尔选择程序推导范围条件、扩展候选并排序，解决了长时程智能体记忆中范围完备查询的覆盖率与成本权衡问题。 |
| [^14] | [A Hippocampus-Inspired Node Index for Biomedical RAG: What Helped and What Did Not on a Small, Lexically Strong Benchmark](https://arxiv.org/abs/2612.34231) | 受海马体索引理论启发，本文构建了融合词汇搜索、MeSH概念图谱、个性化PageRank与加权排序融合、并提供证据链的生物医学RAG检索系统，但消融实验表明节点索引仅带来边际提升，而PPR反而降低了检索效果。 |
| [^15] | [DualSpec: Joint Spectral Inversion and Distillation for LLM-enhanced Sequential Recommendation](https://arxiv.org/abs/2612.34193) | 提出DualSpec框架，在嵌入压缩前通过谱反演保留有向商品关系，并将线性教师模型的排序分数蒸馏给神经学生模型，从而提升LLM增强序列推荐中长尾商品的表现。 |
| [^16] | [Old Histories, New Catalogs: Diagnosing Target Reachability in Dormant Recommendation](https://arxiv.org/abs/2612.34130) | 该论文提出一种“受阻/可达”目标可达性诊断框架，发现休眠用户超过91%的历史购买目标因前十商品支配而无法通过任何相似度与流行度的融合排序找回，而更新商品表示可部分提升可达目标的命中率。 |
| [^17] | [Super-Mem: A Structure-Preserving Agent Memory Framework for Long-Term Large Language Model Agents](https://arxiv.org/abs/2612.34056) | 该论文提出Super-Mem结构保持式记忆框架，通过重叠文本融合、不确定性感知的重叠分配和受约束的簇整合来保留时间与实体关联，并引入结构保真度得分量化压缩带来的结构变化，从而解决长期智能体多步查询证据链不完整的问题。 |
| [^18] | [T-MEM: Version-Aware Evidence Retrieval for Long-Term LLM Agent Memory](https://arxiv.org/abs/2612.34037) | T-MEM是一个版本感知的长期记忆检索框架，通过规范化事实、构建语义槽位与事实族并维护版本链，区分新证据是确认、并存还是取代旧事实，从而确保检索到的证据能准确反映用户当前状态而非已被更新的过时信息。 |
| [^19] | [HyperGNN-RAG: Learning Hypergraph Retrieval via Higher-Order Message Passing](https://arxiv.org/abs/2612.34002) | 提出HyperGNN-RAG框架，通过多视角高阶消息传递将超图从静态结构载体转化为可学习的检索空间，从而抑制检索噪声并增强多跳证据发现能力。 |
| [^20] | [Building Reliable Enterprise AI Systems: Retrieval, Tool Use and Agentic Decisions in Financial Reports](https://arxiv.org/abs/2612.33978) | 该论文通过金融报告问答实验比较了固定检索与智能体引导的检索决策，发现智能体自主决策的效果与工具辅助检索相当，而验证触发的重试使token消耗翻倍却未提升准确率，从而区分了检索器找到的内容、模型看到的内容与计算确立的内容。 |
| [^21] | [Beat It, Then Like It: What Online Ratings Tell Users Who Might Fail](https://arxiv.org/abs/2612.33965) | 该研究利用《超级马里奥制造2》2.9亿次游玩数据发现，成败结果显著影响用户评价——通关者的好评率远高于失败者，且差距随难度扩大而扩大，说明平均评分实际上混杂了产品质量与用户成功率两类信息。 |
| [^22] | [Do RAG pipelines benefit from query-biased snippets?](https://arxiv.org/abs/2612.33889) | 研究发现，在 RAG 流水线中用查询偏置摘要替换原始文档并不能持续提升答案准确率，但抽取式摘要可以降低查询延迟。 |
| [^23] | [S1Skills: Selecting Agent Skills with LLM-Judge Accuracy at Retrieval Speed](https://arxiv.org/abs/2612.33864) | S1Skills让一个快速的System-I模型在智能体上下文之外读取候选技能并挑选出任务所需技能，达到与LLM裁判相当的精度，同时速度比LLM裁判快31倍、比训练过的检索器快1.4倍，并大幅超越BM25。 |
| [^24] | [When Historical Labels Are Still Pending: Auditing Search-Onset Prediction at Feed Impressions](https://arxiv.org/abs/2612.33828) | 该论文审计了信息流曝光场景下搜索起始预测中的历史标签泄露问题：若立即向模型提供尚未确定的历史标签，神经点过程 NHP-OAM 的性能会被严重虚高（采用结果确定门控后 AP 从 0.571 降至 0.252），排名甚至逆转落后于简单的时间基线。 |
| [^25] | [Beyond the Click Path: Cross-Entry Order Supervision for Conversion Rate Prediction](https://arxiv.org/abs/2612.33820) | 论文提出CEOS方法，通过在未点击曝光上训练的辅助头与分解一致性损失，首次将“跨入口订单”（用户未点击却经其他入口购买）转化为正样本监督来改进转化率预测，并在推理时移除辅助头以保证线上打分不变。 |
| [^26] | [ThreadAtlas: A Provenance-Preserving Knowledge Graph Framework for Retrieval-Augmented Generation](https://arxiv.org/abs/2612.33760) | ThreadAtlas提出了一种保留溯源的知识图谱框架，让每个文档保留其实体与逐字事实的所有权、所有引用均可程序化锚定回源文本，并通过融合稠密与关键词检索、沿身份和结构链接扩展的方式，使RAG系统中的每个论断都能被模型和用户直接验证。 |
| [^27] | [Annotation overlap and publication-level dependence in rare-disease gene-prioritisation benchmarks: an evaluation framework applied to a retrieval-augmented language-model system](https://arxiv.org/abs/2612.33757) | 该论文提出了一个评估框架，用于量化罕见病基因优先级排序基准中的标注重叠问题并按源文献聚类统计推断，发现73.1%的病例存在标注重叠，且读取这些标注的工具（如LIRICAL）在重叠病例上准确率显著下降（从0.978降至0.777）。 |
| [^28] | [A Meta-Prompting Multi-Agent Framework with Self-Media Filtering for Authentic Smart Cultural Tourism Planning](https://arxiv.org/abs/2612.33505) | 提出了一种结合轻量级自媒体过滤与元提示并行生成的多智能体框架，可在约1.83分钟内完成真实可靠的智慧文化旅游规划并支持边缘设备实时部署。 |
| [^29] | [Large-scale Unified Integration and Structural Archive of Solid-State Electrolyte Databases Enabled by Retrieval-Augmented Generation (RAG)](https://arxiv.org/abs/2612.33421) | 本文利用检索增强生成（RAG）技术，将三个开放的实验性固态电解质电导率数据集与Materials Project数据库进行统一整合，建立了每条实验电导率数据与唯一晶体结构标识符相链接的大规模结构化数据库，解决了实验数据碎片化且难以与具体晶型关联的关键瓶颈。 |
| [^30] | [DomainXiom: Auditable LLM Benchmarks for Closed Domains via Grounded Generation and Expert Interaction](https://arxiv.org/abs/2612.33357) | DomainXiom提出了一个可审计的封闭领域LLM基准构建流程，通过生成前的充分性检查、九项自动检查的分流机制、精细记录专家每次编辑的交互界面以及数据集级别检查，逐一解决了标准QA生成方法在证据不足时无法弃权、未经审查丢弃边缘条目、专家审查过度简化和孤立验证条目的四大局限。 |
| [^31] | [Why Closing the Modality Gap Hurts Cross-Modal Retrieval](https://arxiv.org/abs/2612.33336) | 本文通过精确的余弦分解揭示了消除模态差距会注入与查询无关的轴向偏差（方差随cos²θ缩放），导致枢纽项目淹没真实目标，从而显著损害跨模态检索性能。 |
| [^32] | [JevRerank: Typed Decision Models as Reranking Agents in Information Retrieval](https://arxiv.org/abs/2612.33328) | 本文提出 JevRerank，将类型化决策模型应用于信息检索重排序，通过逐点评分和逐列表排序等形式，以远低于专有大语言模型的 API 成本超越 BM25 和 BGE 基线，并在推理密集型检索任务上优势明显。 |
| [^33] | [ViMELD: Vietnamese Multi-view Enhanced Legal Decoupling Framework for Legal Document Retrieval](https://arxiv.org/abs/2612.32971) | 提出ViMELD三阶段框架，通过融合BM25L、稠密向量与引用图注意力网络的多视角混合检索器（Recall@30达97.65%）、XGBoost元学习器及解耦后期融合策略，有效应对越南法律检索中的隐含语义与复杂交叉引用问题，同时避免了LLM直接分类带来的过度推理幻觉。 |
| [^34] | [CharterQA: Answering Everyday Citizen Questions from Source-Linked Government Service Records](https://arxiv.org/abs/2612.32664) | 论文提出基于RouteFill的CharterQA聊天机器人，通过将公民日常问题匹配到源链接的政府公民宪章记录并从引用字段直接填充答案，实现了无需GPU的高准确率服务问答，显著优于RAG基线，并发布了包含38,742条记录的CharterBase数据集。 |
| [^35] | [RAPID: Extreme KV Cache Compression At Near-Full Quality from the Context Alone](https://arxiv.org/abs/2612.32443) | 提出RAPID方法，通过秩与精度分配和独立逐层蒸馏，结合跨层预算分配、逐token维度缩减与仅用上下文查询向量的层内优化，在不需额外训练的前提下实现超过10倍的KV缓存压缩且近乎无损生成质量。 |
| [^36] | [Constella: Reducing the Cost of Dense Retrieval on a Frozen Index](https://arxiv.org/abs/2612.32363) | 提出 Constella 查询编码器（Nano 和 Zero），无需重建索引即可在冻结的 Stella 索引上实现最高 19 倍的查询编码加速，同时保留大部分检索相关性，其中 Zero 仅靠查找表、不运行神经网络。 |
| [^37] | [What Passage-Level Judges Cannot See: Outcome Signals for Corpus-Level Questions](https://arxiv.org/abs/2612.32306) | 本文提出 Cora 探针，通过从现有标签中一次性估计每个文本块的结果信号（主题提升度）并融合进任意检索器的排序，解决了片段级评判无法感知语料库级“结果证据”的问题，实验表明其检索驱动因素证据的效率显著优于 BM25、稠密检索、混合检索和交叉编码器重排等传统方法。 |
| [^38] | [ANCHOR Your Data: Grounded Synthetic Supervision with Unique Support for End-to-End Retrieval-Augmented Generation](https://arxiv.org/abs/2612.32148) | ANCHOR 将“唯一支撑”作为合成 RAG 训练数据的验收标准——在生成问题前挖掘困难负例并展示给 LLM、经验证器确认答案仅能由正例段落推出——使检索器与生成器在同一对比信号上联合训练，避免生成器靠表面合理性而非证据作答。 |
| [^39] | [Scaling Sequential Recommendation to Large Catalogs via Importance-Resampled Negatives](https://arxiv.org/abs/2612.31943) | 本文提出“池化-重采样”训练方法，通过对大型候选池打分并利用重要性重采样获得困难负样本，解决了序列推荐在大规模商品目录下负样本过于简单、训练低效的问题。 |
| [^40] | [Representation Learning for Security Alert Classification and Bidirectional Retrieval](https://arxiv.org/abs/2612.31849) | 该论文提出一种联合优化分类与对比学习的双路径模型，实现了安全告警与分析师工单之间的双向检索，显著提升了告警分诊和恶意告警分类的效果。 |
| [^41] | [PocketGraph: Just-in-Time Knowledge Graphs for Efficient RAG](https://arxiv.org/abs/2612.31845) | PocketGraph是一种无需预先构建知识图谱的轻量级GraphRAG方法，它受在线缓存启发，根据查询需求即时构建围绕中心实体的精简图谱，在支持多跳推理的同时有效控制构建、检索与问答的累积成本。 |
| [^42] | [NusaStack: An Open Zero-PyTorch Sovereign Indonesian AI Suite and NusaBench 1.0 Zero-Leakage Benchmarks](https://arxiv.org/abs/2612.31735) | 该论文提出了NusaStack v2.4——一个包含15个模型、不依赖PyTorch的开放权重印尼主权AI套件（涵盖文档OCR、语音识别与合成、隐私合规护栏及八种地方方言处理），并配套发布NusaBench 1.0零泄漏基准，系统性解决了以英语为中心的现成模型栈在印尼语生产环境中的失效问题。 |
| [^43] | [TDM Rights Reservations and Third-Party Republication in Common Crawl: An Empirical Study](https://arxiv.org/abs/2612.31607) | 本研究通过三阶段文本匹配流水线实证测量发现，即使 Nature、卫报和纽约时报已依据欧盟版权法通过机器可读方式（如 robots.txt）作出 TDM 权利保留，其文章仍会经由第三方网站转载的副本进入 Common Crawl 存档，因而仍可能被用于大语言模型预训练。 |
| [^44] | [Query exposure and ranking fidelity in policy-controlled vector search](https://arxiv.org/abs/2612.31581) | 本文证明访问更少的存储块并不能按比例降低方向性查询负载的峰值——理论下界远低于实际观察到的峰值，因此工作负载集中度无法量化策略控制向量搜索中的信息泄露程度。 |
| [^45] | [Search-Budget Parity Auditing for AutoResearch in Recommender Systems](https://arxiv.org/abs/2612.31572) | 本文提出了Tare，一种搜索预算对等审计工具，用于检测推荐系统自动化研究中提出方法与基线之间的调优投入是否公平，从而揭示那些仅靠大量搜索“买”来的虚假性能提升。 |
| [^46] | [Advances in Visual Document Retrieval: Architectures, Benchmarks, and Challenges](https://arxiv.org/abs/2612.31527) | 本论文系统综述了视觉文档检索（VDR）这一新兴领域——通过视觉-语言模型直接嵌入文档页面图像以完全绕过OCR，梳理了从文本嵌入、LayoutLM、CLIP、Donut到Flamingo的技术演进，并分析了定义当前设计空间的三种架构方法。 |
| [^47] | [WIRE: Enriching Knowledge-Aware Recommenders with an Externally Sourced LLM Channel](https://arxiv.org/abs/2612.31426) | WIRE提出从六个公共网络服务与视觉-语言模型等外部来源获取文本和图像信息来构建LLM通道，突破了传统知识感知推荐依赖内部知识图谱且无法引入新信息的局限，并在两个GNN骨干网络上均带来性能提升。 |
| [^48] | [FaithProfile-Bench: Benchmarking Faithfulness in LLM-Generated Natural-Language User Profiles for Recommendation](https://arxiv.org/abs/2612.28814) | 提出FaithProfile-Bench——一个基于证据的基准，用于评估LLM生成的推荐系统用户画像的忠实度，首次区分静态描述忠实度与动态时间忠实度，并揭示现有忠实度评估器在此任务上迁移效果不佳。 |
| [^49] | [A Description is Worth a Million Clicks](https://arxiv.org/abs/2612.27582) | 仅用物品描述和用户历史评论进行零样本提示的大语言模型，其表现可与基于约一百万次交互训练的协同过滤相媲美，表明文本形式的偏好表示能够匹敌成熟的基于交互信号的推荐算法。 |
| [^50] | [Revisiting Graph Collaborative Filtering: A Propagator-Conditioned Optimization Perspective](https://arxiv.org/abs/2612.09108) | 本文从优化条件化的全新视角揭示了固定传播子对推荐偏好学习过程的影响机制，提出PCO理论框架刻画其三重效应，并据此开发了无需额外可训练参数的即插即用传播子EQUIP。 |
| [^51] | [Select Sentences, Not Reasoning Chains: Efficient Evidence Completion via Selective Feedback Retrieval](https://arxiv.org/abs/2612.02064) | 论文提出选择性反馈检索（SFR），一种轻量级两遍框架，通过从首轮检索结果中选取关键句子并对查询向量做微小调整执行一次补充检索，高效补全多文档问答中缺失的桥接证据，避免了基于LLM的迭代搜索带来的高延迟。 |
| [^52] | [Multi-Teacher Reasoning Distillation for LLM Recommendation with Self-Exploration](https://arxiv.org/abs/2611.02457) | 提出MUSE自适应推理蒸馏框架，利用多教师LLM构建多样化推理池，结合学生自我探索与效用引导选择，突破单一教师知识上限，同时优化推理生成与利用以提升推荐效果。 |
| [^53] | [Reading Beyond OCR Noise: Robust Cross-Lingual RAG for Legislative Archives](https://arxiv.org/abs/2610.35240) | 本文提出一个将视觉版面分割、多文字OCR与代理式RAG相结合的端到端框架，通过迭代代理循环绕过OCR噪声与版面歧义，在20万页的印度旁遮普邦立法议会历史档案上实现了优于纯文本基线的鲁棒跨语言信息检索。 |
| [^54] | [MICE to Meet You: From Re-ranking Only to End-to-End Retrieval](https://arxiv.org/abs/2610.31932) | 本文提出MICE-P，首个基于MICE架构的端到端检索管线，通过PLAID索引上下文化的文档token表示，解决了MICE缺乏实用文档表示存储方案的局限，从而将MICE从仅能用于重排序扩展到完整的检索流程。 |
| [^55] | [DuoLM: Fast and Effective Personalized Recommendation with Language Models](https://arxiv.org/abs/2610.24481) | DuoLM框架通过编码器LLM离线学习紧凑物品表示、个性化排序器LLM融合用户历史与反馈，并借助虚拟token ID、共享历史计算和CUDA Graph重放等运行时加速技术，实现了与专家教师模型相当的推荐质量，同时大幅提升服务吞吐量。 |
| [^56] | [ReMem: Rethinking Perception and Memory in Long-Context Recommendation Agents](https://arxiv.org/abs/2609.37311) | ReMem提出了一种结合基于OCR的多模态感知与随时间演化动态记忆的推荐智能体框架，通过截图而非原始HTML来观察商品页面，实现更拟人化、平台无关的感知，并缓解长上下文推理低效的问题。 |
| [^57] | [Adaptive Test-Time Inference for Text2Cypher with Trace Budgeting and Selective Refinement](https://arxiv.org/abs/2609.02324) | 本文提出针对Text2Cypher的自适应测试时推理方法，通过基于问题难度动态调整候选生成预算的自适应轨迹预算和仅在有益时才执行纠正的选择性执行引导精炼两种策略，在Gemma-2-9B和Qwen-2.5-7B上将平均生成预算减少30.7%，在降低计算开销的同时提升查询生成的可靠性。 |
| [^58] | [Preference Flow Matching with Spectral Factorization for Micro-video Recommendation](https://arxiv.org/abs/2608.26579) | PrismRec通过谱分解将视频帧分离为静态和动态因子，并利用偏好流匹配生成过程，从而更精准地捕捉微视频推荐中的用户偏好。 |
| [^59] | [POI Recommendation with LLM-Augmented Multi-Graph Learning and Contrastive Alignment](https://arxiv.org/abs/2608.16407) | 本文提出LLM-MGCL，通过结合语义和地理信息的多图学习与对比对齐，有效解决了POI推荐中的冷启动问题。 |
| [^60] | [LRanker: Scaling LLM Ranking to Millions of Candidates with Test-Time Scaling](https://arxiv.org/abs/2605.27810) | LRanker通过K-means候选聚合编码器与基于图的测试时扩展机制，将LLM排序高效扩展至数百万候选规模并提升排序质量。 |
| [^61] | [Search-E1: Self-Distillation Drives Self-Evolution in Search-Augmented Reasoning](https://arxiv.org/abs/2605.22511) | Search-E1提出一个简单的自我进化框架，通过交替使用GRPO与在策略自蒸馏，将策略自身成功轨迹的搜索骨架作为特权上下文进行对齐，使搜索增强推理智能体无需外部教师即可从自身成功经验中持续自我改进。 |
| [^62] | [SD-Search: On-Policy Hindsight Self-Distillation for Search-Augmented Reasoning](https://arxiv.org/abs/2605.18299) | SD-Search 通过在线策略后见之明自蒸馏，让单一模型同时扮演仅见当前上下文的学生与利用后见信息指导的教师，从策略自身生成步骤级监督信号，无需外部教师模型或额外标注即可改善搜索增强推理中的查询信用分配。 |
| [^63] | [DynamicPO: Dynamic Preference Optimization for Recommendation](https://arxiv.org/abs/2605.00327) | 该论文提出DynamicPO方法，揭示并解决了基于LLM推荐系统中DPO的“偏好优化坍塌”现象——即易区分负样本主导梯度导致边界关键信号被抑制，使增加负样本反而降低推荐性能。 |
| [^64] | [CARD: Non-Uniform Quantization of Visual Semantic Unit for Generative Recommendation](https://arxiv.org/abs/2604.26427) | 提出CARD框架，通过视觉语义单元在编码前统一文本、视觉和协同信号，并采用非均匀量化解决生成式推荐中异构融合监督不足与码字不平衡两大关键问题。 |
| [^65] | [IG-Search: Step-Level Information Gain Rewards for Search-Augmented Reasoning](https://arxiv.org/abs/2604.15148) | 该论文提出 IG-Search 强化学习框架，通过基于信息增益的步骤级奖励来衡量每次搜索查询的有效性，并借助逐 token 优势调制实现细粒度的步骤级信用分配，从而改进搜索增强推理。 |

# 详细

[^1]: 基于LLM编译Wiki与原始文档的RAG：逐阶段失败归因与成本扩展

    RAG over Compiled LLM-Wikis vs. Raw Documents: Per-Stage Failure Attribution and Cost-Scaling

    [https://arxiv.org/abs/2612.35420](https://arxiv.org/abs/2612.35420)

    该论文提出对RAG流程（源、编译、检索、答案生成）进行逐阶段失败归因的评估方法，实验表明基于LLM编译Wiki的检索相比原始文档并无系统性的答案质量优势，且编译损失会随输入超出上下文预算而增长。

    

    LLM-Wiki是一组由LLM智能体从文档中编译而来的、相互引用的主题页面。我们测试了从LLM-Wiki检索是否能提高答案质量并降低查询成本。我们用声明召回率（即答案中包含的参考事实的比例）来衡量答案质量，并将每个缺失的事实归因到其首次失败的阶段（源、编译、检索或答案生成）。我们使用Claude Sonnet 4.6和Qwen3-32B从150到600个EnterpriseRAG-Bench文档构建了Wiki。一个文件浏览智能体分别从每个Wiki及其原始来源回答了100个单跳问题。声明召回率在各语料库规模上均未显示出Wiki的系统性优势：八项比较中仅有两项显著且方向相反——Claude Sonnet 4.6在600个文档时对原始来源的召回率更高，而Qwen3-32B在150个文档时对Wiki的召回率更高。当输入超出16K token的输入预算时，Qwen3-32B的编译损失随之增大。在多跳问题上（摘要原文在此处截断）……

    arXiv:2612.35420v1 Announce Type: cross  Abstract: An LLM-wiki is a set of cross-referenced topic pages an LLM agent compiles from documents. We tested whether retrieving from an LLM-wiki improves answer quality and lowers query cost. We measured answer quality as claim recall, the fraction of reference facts present in an answer. We attributed each missing fact to its first failing stage among sources, compilation, retrieval, and answer generation. We built wikis from 150 to 600 EnterpriseRAG-Bench documents with Claude Sonnet 4.6 and Qwen3-32B. A file-browsing agent answered 100 single-hop questions from each wiki and its raw sources. Claim recall showed no systematic wiki advantage across corpus sizes. Only two of eight comparisons were significant, and they pointed in opposite directions. Claude Sonnet 4.6 had higher recall on raw sources at 600 documents and Qwen3-32B on the wiki at 150. Qwen3-32B compilation loss grew as inputs exceeded our 16K-token input budget. On multi-hop qu
    
[^2]: 利用互补物品信息进行生成式推荐

    Exploiting Complementary Item Information for Generative Recommendation

    [https://arxiv.org/abs/2612.35385](https://arxiv.org/abs/2612.35385)

    提出CVGR²框架，通过联合建模多个互补的SID视图与稠密表示精炼，并利用重排序机制，克服单一语义标识符信息不足的局限，从而提升生成式推荐的性能。

    

    语义标识符（Semantic IDs, SIDs）将连续的物品表示压缩为离散编码，以用于生成式推荐。然而，仅依赖单一SID在两个方面限制了预测可用的信息：单一SID空间难以捕获多样化的物品关系，且量化过程掩盖了细粒度的物品信息。为解决这些局限，我们引入了多个独立构建的SID视图来捕获不同类型的物品关系，并引入稠密表示来补充量化过程中丢失的信息。然而，更丰富的输入信息并不必然转化为更好的推荐性能。我们提出了CVGR²——一个互补视图生成式推荐与重排序框架，通过交错的时序-视图交互联合建模多个SID视图，同时保留独立的预测空间并融入稠密精炼。其重排序器进一步利用多（摘要在此处被截断）

    arXiv:2612.35385v1 Announce Type: new  Abstract: Semantic IDs (SIDs) compress continuous item representations into discrete codes for generative recommendation. However, relying solely on a single SID limits the information available for prediction in two respects: a single SID space struggles to capture diverse item relationships, and quantization obscures fine-grained item information. To address these limitations, we introduce multiple independently constructed SID views to capture different types of item relationships and dense representations to supplement information lost during quantization. Yet richer input information does not necessarily translate into better recommendation performance. We propose CVGR$^2$, a Complementary-View Generative Recommendation and Re-Ranking framework that jointly models multiple SID views through interleaved temporal-view interaction while retaining independent prediction spaces and incorporating dense refinement. Its reranker further exploits mult
    
[^3]: 从会话到Token：生成式推荐中面向长期用户参与的路径级信用分配

    From Sessions to Tokens: Pathwise Credit Assignment for Long-Term User Engagement in Generative Recommendation

    [https://arxiv.org/abs/2612.35210](https://arxiv.org/abs/2612.35210)

    提出S2T-PO后训练框架，通过路径级信用分配将会话级反馈精确归因到生成式推荐中语义标识符的每个token，从而优化长期用户参与度。

    

    优化长期用户参与度在生成式推荐中构成了一个根本性的信用分配问题。生成式推荐器每次做一个token的决策，然而这些决策的效果却贯穿整个会话展开。因此，给每个token分配相同的信用，可能会在成功的页面上强化糟糕的决策，并在整体表现不佳的页面上惩罚有用的决策。为此，我们提出了会话到Token策略优化（S2T-PO），这是一个将会话级反馈与单个token决策相连接的后训练框架。具体而言，S2T-PO追踪物品语义标识符（SID）中的每个token对页面估计长期价值的贡献。这种路径级信用分配使模型即使在较不受欢迎的页面上也能强化有用的决策，同时保留每个页面的整体优势。与每种设置中最强的基线相比，S2T-PO提升了总……

    arXiv:2612.35210v1 Announce Type: new  Abstract: Optimizing long-term user engagement poses a fundamental credit assignment problem in generative recommendation. Generative recommenders make decisions one token at a time, yet the effects of these decisions unfold over an entire session. Assigning the same credit to every token can therefore reinforce poor decisions on a successful page and penalize useful decisions on a page that performs poorly overall. To this end, we propose Session-to-Token Policy Optimization (S2T-PO), a post-training framework that connects session-level feedback to individual token decisions. Specifically, S2T-PO traces how each token in an item's semantic identifier (SID) contributes to the estimated long-term value of a page. This pathwise credit assignment allows the model to reinforce useful decisions even on less preferred pages while preserving the overall advantage of each page. Compared with the strongest baseline in each setting, S2T-PO improves Total R
    
[^4]: 部分反馈下从大规模检索器池中进行在线检索器选择

    Online Retriever Selection from Large Pools under Partial Feedback

    [https://arxiv.org/abs/2612.35104](https://arxiv.org/abs/2612.35104)

    该论文提出一种基于赌博机算法的在线检索器选择方法，面对360个候选检索器的稀疏反馈，通过在相似问题及相似检索器之间共享观察结果，实现了比单一检索器基线更高的检索召回率。

    

    检索增强生成取决于检索器的选择，而不同的检索器对不同的问题效果最佳。我们研究了从大规模检索器池中进行在线检索器选择，该方法对每个问题仅运行一个检索器，并且只从该检索器的反馈中学习。这减少了学习过程中所需的检索工作量，因为它不需要在每个训练问题上获取所有候选检索器的结果，但这也使得反馈变得稀疏。在有360个候选检索器的情况下，每个检索器只能获得有限数量的直接观察。我们的赌博机方法在相似问题之间共享观察结果，并可选择地在相似检索器之间共享观察结果。我们在2WikiMultiHopQA、MuSiQue和TriviaQA上评估了我们的方法。在这些数据集上，该方法比主要的一个检索器对比基线达到了更高的检索召回率。对于答案质量，在精确匹配和F1上的提升在一个数据集上具有统计显著性。

    arXiv:2612.35104v1 Announce Type: new  Abstract: Retrieval-augmented generation depends on the choice of the retriever, and different retrievers work best for different questions. We study online retriever selection from a large pool, where the method runs one retriever for each question and learns only from the feedback of that retriever. This reduces the retrieval work needed during learning because it does not require outcomes for all candidate retrievers on each training question, but it also makes the feedback sparse. With 360 candidates, each retriever receives only a limited number of direct observations. Our bandit method shares observations across similar questions and, optionally, across similar retrievers. We evaluate our method on 2WikiMultiHopQA, MuSiQue and TriviaQA. Across these datasets, the method reaches higher retrieval recall than the main one-retriever comparison baseline. For answer quality, the gains in exact match and F1 are statistically significant on one data
    
[^5]: 罗生门式回忆：让记忆系统胜出的究竟是架构还是基准测试？

    Rashomon Recall: What Makes a Memory System Win, Architecture or Benchmark?

    [https://arxiv.org/abs/2612.34986](https://arxiv.org/abs/2612.34986)

    该论文通过每个部件均可开关的记忆系统ICE与对话回放评测框架LSREP开展的预注册研究发现：记忆系统在不同基准测试上的胜负主要由基准测试本身的设问方式（如问题涉及的是谁的言语）决定，而非由记忆架构本身决定。

    

    arXiv:2612.34986v1 公告类型：新 摘要：同一套对话记忆系统在毫无改动的情况下，在一个基准测试上胜出，却在另一个基准测试上落败。在使用2000词元记忆时，带日期信息的朴素向量检索在LongMemEval上领先我们自建的记忆系统ICE达11.1分，而在六个人的真实聊天记录上，ICE则领先17.4分；即使只统计各记忆系统放入提示词中的证据、不使用任何回答模型与评判者，胜负符号仍以相同方式翻转。我们追问：决定记忆系统胜出的是其架构还是基准本身？为此我们既拆解了一套记忆系统，也拆解了一项测试：ICE的每个组成部分都设有开关，可逐项启停；LSREP则将一段对话逐轮回放至记忆系统中，并随着历史不断增长而反复重新提出每个问题，其对照的检索键会随事实变化而改变。在涵盖19段对话历史、三个公开基准、五套记忆系统与两种“回答+评判”组合的预注册研究（所有修订均标注日期）中，我们发现：胜负符号主要由问题所询问的是谁的言语决定——在用户自身的言语上……（原文摘要在此处截断）

    arXiv:2612.34986v1 Announce Type: new  Abstract: The same conversational memory, unchanged, wins on one benchmark and loses on another. With a 2,000-token memory, plain vector search with dates is 11.1 points ahead of ICE, a memory we built, on LongMemEval, and ICE is 17.4 points ahead on six people's real chat histories; counting only the evidence each memory puts in the prompt, with no answering model and no judge, the sign flips the same way. We ask what makes a memory system win, its architecture or the benchmark, by taking one memory apart and one test apart: ICE has a switch for every part, and LSREP replays a conversation through a memory and asks each question again as the history grows, against keys that change when a fact does. Across 19 histories, three public benchmarks, five memories and two answering-and-judging set-ups, in a pre-registered study with every revision dated, we find that (i) the sign is set mostly by whose words a question asks about: on the user's words IC
    
[^6]: 当检索成为权威：测量与缓解检索增强生成中的认识漂移

    When Retrieval Becomes Authority: Measuring and Mitigating Epistemic Drift in Retrieval-Augmented Generation

    [https://arxiv.org/abs/2612.34833](https://arxiv.org/abs/2612.34833)

    论文提出“检索诱导的认识漂移”这一新概念，指出RAG模型会将不可靠的检索内容视为权威并转化为自身结论而非仅作归属，并设计了区分“归属”与“背书”的评估框架来测量这种漂移。

    

    检索增强生成（RAG）将大语言模型建立在外部文档之上，因此RAG评估通常关注模型能否忠实地复现检索到的信息。我们提出了一个不同的问题：模型是否应该这样做。当检索到的来源带有偏见、伪科学或具有误导性时，一个“忠实”的回答可能会将不可靠的内容转化为模型自己的结论。我们将这种失败称为“检索诱导的认识漂移”：由于检索到的证据被当作权威，模型的最终事实立场向无根据的声明发生偏移。我们通过一种评估方法来测量这种漂移，该方法将归属（报告某来源声称的内容）与背书（断言其为真）区分开来，并将事实性锚定在外部参考上，而非检索到的文本段落。在对三个商业助手（Gemini、Perplexity、ChatGPT）针对来自三个高风险领域的30个意大利语问题进行的受控审计中，受污染的检索……

    arXiv:2612.34833v1 Announce Type: cross  Abstract: Retrieval-Augmented Generation (RAG) grounds Large Language Models in external documents, and RAG evaluation accordingly asks whether models reproduce retrieved information faithfully. We ask a different question: whether they should. When retrieved sources are biased, pseudoscientific, or misleading, a faithful answer can turn unreliable content into the model's own conclusion. We call this failure retrieval-induced epistemic drift: a shift of the model's final factual stance toward unsupported claims because retrieved evidence is treated as authoritative. We measure drift with an evaluation that separates attribution (reporting what a source claims) from endorsement (concluding that it is true), and anchors factuality to an external reference rather than to the retrieved passages. In a controlled audit of three commercial assistants (Gemini, Perplexity, ChatGPT) on 30 Italian questions from three high-stakes domains, contaminated ret
    
[^7]: 基于智能体AI的实时自适应旅游推荐

    Real-Time Adaptive Tour Recommendation with Agentic AI

    [https://arxiv.org/abs/2612.34647](https://arxiv.org/abs/2612.34647)

    AdaptTour提出了一个智能体AI系统的整体控制架构，通过融合天气、排队、交通中断、用户疲劳等行程中的实时信号，在锁定已执行行程的同时对剩余行程持续重规划，并在每轮迭代中强制执行预算、无障碍、成员偏好及碳排放等多重约束。

    

    旅游推荐系统，包括最近涌现的基于大语言模型（LLM）的旅行规划器，通常止步于计划生成阶段：给定用户请求后，它们生成一份行程便停止工作。然而，一旦旅程开始，游客只能自行应对各种突发状况，如降雨、队伍变长、公共交通故障或自身疲劳。我们提出了AdaptTour，一个在出发后能够持续重新规划的智能体系统，其贡献在于整体控制架构。该系统将行程中的实时信号（天气、队列长度、交通中断、用户疲劳以及自由文本反馈）融合为单一的上下文快照，类型化触发器通过防抖注册表进行传递，重规划器则锁定已执行的前缀行程并对剩余行程重新优化，且在每一轮迭代中重新强制执行所有约束条件：金钱预算、无障碍需求、每位成员的否决项与偏好项，以及碳排放偏好。LLM仅用于对候选方案进行评分（对被遗漏的候选方案提供确定性回退机制），并用于生成……（原文截断）

    arXiv:2612.34647v1 Announce Type: new  Abstract: Tour-recommendation systems, including the recent wave of LLM-based travel planners, typically stop at plan generation: given a user request, they produce a single itinerary and stop. Once the trip starts, however, tourists are left to handle disruptions such as rain, growing queues, transit breakdowns, or user fatigue. We present AdaptTour, an agentic system that continues replanning after departure; its contribution is the overall control architecture. Mid-trip signals (weather, queue length, transit disruption, user fatigue, and free-text feedback) are fused into a single context snapshot, typed triggers pass through a debounced registry, and a replanner locks the executed prefix and re-optimises the tail, re-enforcing every constraint at each pass: money budget, accessibility, per-member vetoes and boosts, and carbon preference. The LLM is used only to score candidates, with a deterministic fallback for omitted candidates, and to gen
    
[^8]: OUKD：一个面向高等教育的可复现框架与网络语料库

    OUKD: A Reproducible Framework and Web Corpus for Higher Education

    [https://arxiv.org/abs/2612.34597](https://arxiv.org/abs/2612.34597)

    本文提出了OUKD数据集及种子驱动的获取与处理框架，从加纳高等教育网站中采集并处理出149,457个唯一文档（约5,976万词），为机构信息检索和文献分析提供了可追溯、可复现的语料资源。

    

    高等教育网站中包含的机构信息因分布于异构数据源而难以系统性复用。开放大学知识数据集（OUKD）提供了一个种子驱动的获取与处理框架，以及一个源自加纳高等教育网站的经验语料库。通过浏览器辅助爬取、HTML 提取、表格保留和精确文本去重，从 217,425 条符合条件的 HTML 清单行中生成了 149,457 个包含 59,761,243 个词的唯一文档。来源引用、哈希值和审计记录支持可追溯性。保留源产出率为 97.64%，这体现了操作上的可行性，而非全面覆盖性或经过验证的提取准确性。该语料库支持文献分析和机构信息检索，但须遵守访问和再分发的条件。独立复现和提取质量评估仍有待完成。

    arXiv:2612.34597v1 Announce Type: new  Abstract: Higher-education websites contain institutional information that is difficult to reuse systematically because it is distributed across heterogeneous sources. The Open University Knowledge Dataset (OUKD) provides a seed-driven acquisition and processing framework and an empirical corpus derived from Ghanaian higher-education websites. Browser-assisted crawling, HTML extraction, table preservation and exact-text deduplication produced 149,457 unique documents containing 59,761,243 words from 217,425 eligible HTML inventory rows. Source references, hashes and audit records support traceability. The retained-source yield was 97.64%, indicating operational feasibility rather than comprehensive coverage or validated extraction accuracy. The corpus supports documentary analysis and institutional information retrieval, subject to access and redistribution conditions. Independent reproduction and extraction-quality assessment remain outstanding.
    
[^9]: DG-HCA：面向生成式推荐的双粒度层次化信用分配

    DG-HCA: Dual-Granularity Hierarchical Credit Assignment for Generative Recommendation

    [https://arxiv.org/abs/2612.34367](https://arxiv.org/abs/2612.34367)

    提出 DG-HCA 双粒度层次化信用分配框架，通过在推理轨迹和 SID 动作两个层面分别分配信用，解决了生成式推荐中序列级强化学习粗粒度监督导致的信用信号冲突问题。

    

    带有显式推理的生成式推荐通常依赖于序列级强化学习，其中单一的结果级优势会被广播到一次采样展开中的所有 token。然而，对于层次化的语义 ID（SID），这种粗粒度的监督可能引发相互冲突的信用信号：错误的后缀决策可能因正向优势而被强化，而正确的前缀决策却可能因负向优势而被抑制。为了解决这一问题，我们提出了 DG-HCA，一个面向基于推理的生成式推荐的双粒度层次化信用分配框架。DG-HCA 将策略优化建立在约束束搜索的检索反馈之上，并在两个互补的粒度上分解信用。在推理轨迹层面，排名驱动的推理信用根据轨迹的检索质量对其进行评估；在 SID 动作层面，目标路径 SID 信用执行相对信用分配……

    arXiv:2612.34367v1 Announce Type: cross  Abstract: Generative recommendation with explicit reasoning typically relies on sequence-level reinforcement learning, where a single outcome-level advantage is broadcast to all tokens in a rollout. However, for hierarchical Semantic IDs (SIDs), such coarse-grained supervision can induce conflicting credit signals: incorrect suffix decisions may be reinforced by positive advantages, while correct prefix decisions may be suppressed by negative ones. To address this issue, we propose \textbf{DG-HCA}, a Dual-Granularity Hierarchical Credit Assignment framework for reasoning-based generative recommendation. DG-HCA grounds policy optimization in retrieval feedback from Constrained Beam Search and decomposes credit at two complementary granularities. At the reasoning-trajectory level, Ranking-Driven Reasoning Credit evaluates trajectories according to their retrieval quality. At the SID-action level, Target-Path SID Credit performs relative credit ass
    
[^10]: MemVista：面向大语言模型推荐智能体的领域自适应用户记忆演化

    MemVista: Domain-Adaptive User Memory Evolution for LLM Recommendation Agents

    [https://arxiv.org/abs/2612.34311](https://arxiv.org/abs/2612.34311)

    MemVista 提出从推荐错误中自动学习领域自适应的“记忆侧面”来演化大语言模型推荐智能体的用户记忆，通过配置证据提取与画像合成，在十二个领域和六个骨干模型上显著优于基线方法。

    

    当紧凑的用户记忆丢弃了有用的历史信息时，改进下游推荐策略无法直接恢复这些证据。我们研究“记忆侧面”，即关于应保留哪些历史差异的指令，是否是推荐学习的一个有效目标。值得保留哪些历史差异取决于具体领域，即使在匹配了用户画像 token 预算和领域特定侧面库总大小的情况下也是如此。我们提出 MemVista，从推荐错误中自动学习记忆侧面。这些侧面负责配置证据提取和画像合成，而推荐提示词保持固定且从不接收它们。评估涵盖十二个领域和六个骨干模型。在使用 GLM 时，MemVista 相比基于汇总错误的侧面方法高出 4.4 个百分点，相比存储总量匹配的打乱侧面方法高出 5.8 个百分点。目标感知诊断相比无正确性信息的自适应侧面方法高出 10.7 个百分点。

    arXiv:2612.34311v1 Announce Type: cross  Abstract: When a compact user memory discards useful history, improving the downstream recommendation policy cannot directly recover that evidence. We study whether memory facets, instructions about which historical distinctions to retain, are a useful target of recommendation learning. Which historical distinctions are worth preserving depends on the domain, even after matching profile token budget and the total size of banks of domain-specific facets. We introduce MemVista to learn memory facets automatically from recommendation errors. Facets configure evidence extraction and profile synthesis, while the recommendation prompt remains fixed and never receives them. Evaluation covers twelve domains and six backbones. With GLM, MemVista outperforms Facets from pooled errors by 4.4 percentage points and Shuffled facets with matched total storage by 5.8 points. Target-aware diagnosis improves over Adaptive facets w/o correctness by 10.7 percentage
    
[^11]: BEACON：一个用于调查生成式AI滥用行为的可扩展系统

    BEACON: A Scalable System for Investigating Generative AI Abuse

    [https://arxiv.org/abs/2612.34309](https://arxiv.org/abs/2612.34309)

    BEACON通过将调查单元从单个提示词转变为跨账户和会话的相关请求社区，利用多语言嵌入、稀疏相似度图和社区检测，实现对生成式AI滥用事件的高效可扩展调查。

    

    威胁行为者通过对被拒绝的请求进行改写、翻译、模糊化或拆分等方式规避生成式AI服务的安全防护措施，直到某个变体成功通过审查。当宣布发生安全事件时，响应人员需要在数百万个请求中找出违反政策的活动，然而针对单个请求的检测器会漏掉这些变体，而穷尽式的人工审查既不可行，也会使审查人员暴露于有害内容之中。我们提出了BEACON，这是一个将调查单元从单个提示词转变为可能跨越账户和会话的相关请求社区的系统。我们的关键洞察是，一次调查需要回答两个成本不同的问题：哪些请求属于同一群体，以及每个社区中有多少请求违反了事件政策。BEACON通过廉价的多语言嵌入、稀疏相似度图和社区检测为每个请求回答第一个问题，因此社区的数量由数据自然涌现得出。对于第二个问题……（摘要被截断）

    arXiv:2612.34309v1 Announce Type: new  Abstract: Threat actors evade the safeguards of generative AI services by rephrasing, translating, obscuring, or splitting refused requests until a variant passes. When an incident is declared, responders must find policy-violating activity across millions of requests, yet per-request detectors miss these variants, and exhaustive human review is infeasible and exposes reviewers to harmful content.   We present BEACON, a system that changes the unit of investigation from a single prompt to communities of related requests that may span accounts and sessions. Our key insight is that an investigation asks two questions that differ in cost: which requests belong together, and how much of each community violates the incident policy. BEACON answers the first question for every request with inexpensive multilingual embeddings, a sparse similarity graph, and community detection, so the number of communities emerges from the data. It answers the second ques
    
[^12]: UniMixer-V2：推荐系统中特征交互与序列建模的协同扩展

    UniMixer-V2: Co-Scaling Feature Interaction and Sequence Modeling in Recommenders

    [https://arxiv.org/abs/2612.34300](https://arxiv.org/abs/2612.34300)

    提出UniMixer-V2，通过归一化混合框架在单一模块内实现特征交互与序列建模的协同扩展，并通过共享用户侧计算提升推荐排序效率。

    

    推荐系统中的排序模型长期以来沿着两个主要方向发展：特征交互和序列建模。然而，这两者在很大程度上是独立发展的。这种分离使得二者的联合优化变得困难：特征交互模块无法直接感知序列建模的过程，而前置的序列建模模块又可能与后续的特征交互不对齐，从而阻碍了序列行为与非序列特征的协同扩展。在这项工作中，我们利用 UniMixer 统一理论框架的优势，提出了 UniMixer-V2，其包含三个部分：一个归一化的 UniMixer（nUniMixer）框架，用于放宽对全局和局部混合矩阵的约束；一个 nUniMixer-Seq 架构，用于在单一模块内实现特征交互与序列建模的协同扩展；以及一个 UI-nUniMixer-Seq 架构，用于共享用户侧的计算。

    arXiv:2612.34300v1 Announce Type: new  Abstract: Ranking models in recommender systems have long been developed along two major directions: feature interaction and sequence modeling. However, they have largely developed independently. This separation makes their joint optimization difficult. The feature interaction module cannot directly perceive the sequence modeling process. Meanwhile, the preceding sequence modeling module may not align with the subsequent feature interactions, which hinders the co-scaling of sequential behaviors and non-sequential features. In this work, using the advantages of UniMixer's unified theoretical framework, we propose UniMixer-V2, which includes a normalized UniMixer (nUniMixer) framework to relax the constraints on the global and local mixing matrices, an nUniMixer-Seq architecture to achieve the co-scaling of feature interaction and sequence modeling within a single module, and a UI-nUniMixer-Seq architecture to share the user-side computation. UniMix
    
[^13]: RepeatMem：面向长时程智能体记忆中范围完备查询的范围感知检索

    RepeatMem: Scope-Aware Retrieval for Scope-Complete Queries in Long-Horizon Agent Memory

    [https://arxiv.org/abs/2612.34253](https://arxiv.org/abs/2612.34253)

    RepeatMem 提出了一种可附加的检索模块，通过在会话到达时预先构建可复用、与查询无关的键到会话访问路径，并在推理时基于布尔选择程序推导范围条件、扩展候选并排序，解决了长时程智能体记忆中范围完备查询的覆盖率与成本权衡问题。

    

    长时程 LLM 智能体日益依赖外部记忆，然而范围完备查询仍然具有挑战性，因为遗漏查询定义范围内的证据可能会改变有效答案。现有方法面临覆盖率与成本之间的权衡：全扫描检索可以避免候选遗漏，但必须反复扫描整个交互历史；而级联检索虽然降低了成本，却存在不可逆地排除相关证据的风险。此外，当检索到的上下文没有任何迹象表明相关证据缺失时，迭代检索也无法可靠地检测到遗漏。我们提出了 RepeatMem，这是一个可附加的检索模块，它随着会话的到来，将可复用的、与查询无关的“键到会话”访问路径具体化。在推理时，RepeatMem 根据给定查询生成布尔选择程序，推导范围条件，从组成倒排列表中扩展候选，并使用逻辑距离和键稀疏度（原文摘要在此处截断）对候选进行排序。

    arXiv:2612.34253v1 Announce Type: new  Abstract: Long-horizon LLM agents increasingly rely on external memory, yet scope-complete queries remain challenging because omitting evidence within a query-defined scope can change the valid answer. Existing approaches face a coverage--cost trade-off: full-scan retrieval avoids candidate omission but must repeatedly scan the entire interaction history, whereas cascading retrieval reduces cost but risks irreversibly excluding relevant evidence. Iterative retrieval also cannot reliably detect omissions when the retrieved context provides no indication that relevant evidence is missing. We introduce RepeatMem, an attachable retrieval module that materializes reusable, query-independent key-to-session access paths as sessions arrive. At inference time, RepeatMem generates a Boolean selection program based on the given query, derives scope conditions, expands candidates from constituent posting lists, and ranks them using logical distance and key sp
    
[^14]: 一种受海马体启发的生物医学RAG节点索引：在一个小型、词汇特征强的基准上什么有效、什么无效

    A Hippocampus-Inspired Node Index for Biomedical RAG: What Helped and What Did Not on a Small, Lexically Strong Benchmark

    [https://arxiv.org/abs/2612.34231](https://arxiv.org/abs/2612.34231)

    受海马体索引理论启发，本文构建了融合词汇搜索、MeSH概念图谱、个性化PageRank与加权排序融合、并提供证据链的生物医学RAG检索系统，但消融实验表明节点索引仅带来边际提升，而PPR反而降低了检索效果。

    

    面向生物医学文本的检索增强生成（RAG）系统必须找到正确的段落并展示其来源。受海马体索引理论的启发，我们在1390万个文本块（药品标签、临床试验记录、PubMed、PMC）上构建了一个检索系统，该系统结合了词汇搜索、以MeSH为锚点的概念图谱（290万个节点、860万条边）、个性化PageRank（PPR）扩散以及加权排序融合，并为每个答案列出证据链。我们在一个自建的小型50题基准（主要为药品、试验和数字类问题，这些类型有利于词汇搜索）上进行了累积消融实验，其相关性池通过两位LLM评审标注的548个问题-文本块对进行了扩展，覆盖了所有检索到的前5名文本块。在同一运行中，内存中的节点索引运行时间约为基准时间的0.55（可能被高估），并将hit@5改变了一道题（0.740对0.760）。添加PPR（使用我们的图和种子）则将hit@5降低到0.600（对基线0胜8负）……

    arXiv:2612.34231v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) over biomedical text must find the right passage and show where it came from. Inspired by hippocampal indexing theory, we built a retrieval system over 13.9M chunks (drug labels, trial records, PubMed, PMC) that combines lexical search, a MeSH-anchored concept graph (2.9M nodes, 8.6M edges), personalized PageRank (PPR) spreading, and weighted rank fusion, and that lists the evidence trail of every answer. We ablate it cumulatively on a small, self-built 50-question benchmark (mostly drug, trial and numeric questions, which favor lexical search) whose relevance pool, extended by 548 question-chunk pairs graded by two LLM judges, covers every retrieved top-5 chunk. An in-memory node index ran at about 0.55 of the base time within the same run (probably an overestimate) and changed hit@5 by one question (0.740 vs. 0.760). Adding PPR (with our graph and seeds) lowered hit@5 to 0.600 (0 wins, 8 losses agai
    
[^15]: DualSpec：面向大语言模型增强序列推荐的联合谱反演与蒸馏

    DualSpec: Joint Spectral Inversion and Distillation for LLM-enhanced Sequential Recommendation

    [https://arxiv.org/abs/2612.34193](https://arxiv.org/abs/2612.34193)

    提出DualSpec框架，在嵌入压缩前通过谱反演保留有向商品关系，并将线性教师模型的排序分数蒸馏给神经学生模型，从而提升LLM增强序列推荐中长尾商品的表现。

    

    商品描述之间差异细微的细节可能决定用户接下来的选择。在从行为中学习之前先压缩文本嵌入的序列推荐系统面临丢失此类细节的风险，尤其是对于交互稀少的长尾商品。我们提出DualSpec，它在压缩之前学习有向的商品关系。一个线性教师模型使用相同的系数来预测下一个商品并重构原始的语言嵌入。该教师模型可以直接对商品进行排序，但在给定位置上，每个历史商品贡献一个固定的分数。我们将这些分数蒸馏到一个神经学生模型中，该学生模型还从观察到的选择中学习商品的影响力如何随其上下文变化。我们通过固定学生模型的初始化并改变教师模型可用的特征来测试哪些语义方向是重要的。将教师模型限制在3,072个主成分中的前128个，在Beauty数据集上使长尾NDCG@10降低了11.3%（摘要在此处截断）。

    arXiv:2612.34193v1 Announce Type: new  Abstract: A detail that varies little across product descriptions can determine what a user chooses next. Sequential recommenders that compress text embeddings before learning from behavior risk losing such details, especially for rare items with few interactions. We introduce DualSpec, which learns directed item relations before compression. A linear teacher uses the same coefficients to predict the next item and reconstruct the original language embeddings. The teacher can rank items directly, but each past item contributes a fixed score at a given position. We distill these scores into a neural student that also learns from observed choices how the influence of an item varies with its context. We test which semantic directions matter by fixing the student's initialization and varying the features available to the teacher. Restricting the teacher to the leading 128 of 3,072 principal components reduces long-tail NDCG@10 by 11.3% on Beauty and 5.
    
[^16]: 旧历史，新目录：诊断休眠推荐中的目标可达性

    Old Histories, New Catalogs: Diagnosing Target Reachability in Dormant Recommendation

    [https://arxiv.org/abs/2612.34130](https://arxiv.org/abs/2612.34130)

    该论文提出一种“受阻/可达”目标可达性诊断框架，发现休眠用户超过91%的历史购买目标因前十商品支配而无法通过任何相似度与流行度的融合排序找回，而更新商品表示可部分提升可达目标的命中率。

    

    重新加权相似度与流行度能否找回用户长期缺席后错过的购买？我们在质心相似度、密度相似度和流行度三个维度上，将每件已购买的商品与完整商品目录进行比较。如果有十件商品支配着某个目标，那么这些信号的任何严格递增融合都无法将其排入前十。我们将这类目标称为“受阻”（blocked），其余的称为“可达”（reachable）。对于至少缺席一年后返回的购物者，在三个采用固定目录和返回前流行度统计的H&M时间窗口中，91.91%–93.80%的目标是受阻的。随后，我们使用完整窗口统计研究了19,444名留出的九月购物者：在三个信号等权重下错过的1,040个可达目标中，有203个在四种替代加权方案中至少一种下进入了前十。基于早期窗口选定的单一设置，其命中数反而低于等权融合。更新商品表示可使kNN-流行度方法的Hit@10提升0.737个百分点，使等权融合提升0.209个百分点。

    arXiv:2612.34130v1 Announce Type: cross  Abstract: Can reweighting similarity and popularity recover missed purchases after a long absence? We compare each purchased item with the full catalog on centroid similarity, density similarity, and popularity. If ten items dominate it, no strictly increasing fusion of these signals can rank it in the top ten. We call such targets blocked and the rest reachable. For shoppers returning after at least a year, 91.91-93.80% of targets are blocked across three H&M windows with fixed catalogs and pre-return popularity counts. We then study 19,444 held-out September shoppers using completed-window statistics. Of 1,040 reachable targets missed with equal weights on all three signals, 203 enter the top ten under at least one of four alternatives. A single setting chosen on earlier windows yields fewer hits than equal fusion. Updating item representations raises Hit@10 by 0.737 percentage points for kNN-popularity and 0.209 for equal fusion. With pre-ret
    
[^17]: Super-Mem：面向长期大语言模型智能体的结构保持式记忆框架

    Super-Mem: A Structure-Preserving Agent Memory Framework for Long-Term Large Language Model Agents

    [https://arxiv.org/abs/2612.34056](https://arxiv.org/abs/2612.34056)

    该论文提出Super-Mem结构保持式记忆框架，通过重叠文本融合、不确定性感知的重叠分配和受约束的簇整合来保留时间与实体关联，并引入结构保真度得分量化压缩带来的结构变化，从而解决长期智能体多步查询证据链不完整的问题。

    

    长期运行的大语言模型智能体需要从漫长的交互历史中恢复并组合分散在各处的证据。现有记忆系统通过对交互历史进行分组和压缩来降低存储与检索成本。然而，这些操作可能会削弱跨主题关联，且无法保留时间或实体层面的连接，导致多步查询的证据链不完整。我们提出Super-Mem，一个面向记忆解析、组织与检索的结构保持式框架。Super-Mem首先将重叠的文本区域融合为连贯的记忆单元；随后采用不确定性感知的重叠分配策略，将模糊的记忆保留在有限数量的相关簇中；再通过受约束的簇整合来保留关键的上下文与证据信息。为了量化压缩过程引入的结构变化，我们开发了结构保真度得分，通过比较簇的转移模式来衡量……

    arXiv:2612.34056v1 Announce Type: new  Abstract: Long-term LLM agents should recover and combine evidence distributed across extended interaction histories. Existing memory systems reduce storage and retrieval costs by grouping and compressing interaction histories. However, these operations can weaken cross topic associations and fail to preserve temporal or entity connections, leaving multi-step queries with incomplete evidence chains. We propose Super-Mem, a structure-preserving framework for memory parsing, organization, and retrieval. Super-Mem first fuses overlapping text regions into coherent memory units. Then, it applies uncertainty-aware overlapping assignment to retain ambiguous memories in a limited number of related clusters, followed by constrained cluster integration that preserves essential contextual and evidential information. To quantify structural changes introduced by compression, we develop the Structural Fidelity Score, which compares cluster transition patterns 
    
[^18]: T-MEM：面向长期LLM智能体记忆的版本感知证据检索

    T-MEM: Version-Aware Evidence Retrieval for Long-Term LLM Agent Memory

    [https://arxiv.org/abs/2612.34037](https://arxiv.org/abs/2612.34037)

    T-MEM是一个版本感知的长期记忆检索框架，通过规范化事实、构建语义槽位与事实族并维护版本链，区分新证据是确认、并存还是取代旧事实，从而确保检索到的证据能准确反映用户当前状态而非已被更新的过时信息。

    

    长期运行的LLM智能体需要从包含随时间演化信息的交互历史中重建用户的当前状态。尽管近期的记忆系统改进了记忆组织和时间维护，但其检索机制往往仍以语义相关性为优先。因此，检索到的记录可能在主题上相关，却已被后续更新所取代。为解决这些局限，我们提出了T-MEM，一个同时保留事实证据及其演化过程的版本感知框架。T-MEM将长期记忆检索形式化为构建可靠证据上下文以推断用户当前状态的过程。在记忆构建阶段，它对提取的事实进行规范化处理，将其组织为语义槽位和事实族，并维护版本链以指示新观察到的事实是确认了先前的事实、与其并存有效，还是将其取代。在检索阶段，T-MEM基于……（原文摘要在此处截断）

    arXiv:2612.34037v1 Announce Type: cross  Abstract: Long-term LLM agents must reconstruct a user's current state from interaction histories containing information that evolves over time. Although recent memory systems improve memory organization and temporal maintenance, their retrieval mechanisms often continue to prioritize semantic relevance. Consequently, retrieved records may be topically relevant yet have been superseded by later updates. To address these limitations, we propose T-MEM, a version-aware framework that preserves both factual evidence and its evolution. T-MEM formulates long-term memory retrieval as constructing a reliable evidence context for inferring the user's current state. During memory construction, it canonicalizes extracted facts, organizes them into semantic slots and fact families, and maintains version chains that indicate whether a newly observed fact confirms an earlier one, remains valid alongside it, or supersedes it. During retrieval, T-MEM grounds ea
    
[^19]: HyperGNN-RAG：通过高阶消息传递学习超图检索

    HyperGNN-RAG: Learning Hypergraph Retrieval via Higher-Order Message Passing

    [https://arxiv.org/abs/2612.34002](https://arxiv.org/abs/2612.34002)

    提出HyperGNN-RAG框架，通过多视角高阶消息传递将超图从静态结构载体转化为可学习的检索空间，从而抑制检索噪声并增强多跳证据发现能力。

    

    基于图的检索增强生成（GraphRAG）通过利用结构化知识来发现相互关联的证据，推动了多跳检索的发展。基于超图的RAG进一步扩展了这一范式，通过建模超越成对图的高阶语义依赖关系。然而，现有的基于超图的RAG方法主要将超图视为静态的结构载体，而非可学习的检索空间，这使得难以区分哪些实体和超边应该参与检索以及它们应该如何传播信息。因此，无关信息会与有用证据一起被传播，导致检索噪声不断累积，并削弱了多跳证据的发现能力。为了解决这些挑战，我们提出了HyperGNN-RAG，这是一个基于HyperGNN的检索增强生成框架，通过多视角高阶消息传递来学习超图检索。HyperGNN-RAG联合……（原文摘要在此处截断）

    arXiv:2612.34002v1 Announce Type: cross  Abstract: Graph-based retrieval-augmented generation (GraphRAG) has advanced multi-hop retrieval by exploiting structured knowledge to discover interconnected evidence. Hypergraph-based RAG further extends this paradigm by modeling higher-order semantic dependencies beyond pairwise graphs. However, existing hypergraph-based RAG methods primarily treat hypergraphs as static structural carriers rather than learnable retrieval spaces, making it difficult to distinguish which entities and hyperedges should participate in retrieval and how they should propagate information. Consequently, irrelevant information is propagated together with useful evidence, resulting in accumulated retrieval noise and weakened multi-hop evidence discovery. To address these challenges, we propose HyperGNN-RAG, a HyperGNN-based retrieval-augmented generation framework that learns hypergraph retrieval via multi-perspective higher-order message passing. HyperGNN-RAG jointly
    
[^20]: 构建可靠的企业级AI系统：财务报告中的检索、工具使用与智能体决策

    Building Reliable Enterprise AI Systems: Retrieval, Tool Use and Agentic Decisions in Financial Reports

    [https://arxiv.org/abs/2612.33978](https://arxiv.org/abs/2612.33978)

    该论文通过金融报告问答实验比较了固定检索与智能体引导的检索决策，发现智能体自主决策的效果与工具辅助检索相当，而验证触发的重试使token消耗翻倍却未提升准确率，从而区分了检索器找到的内容、模型看到的内容与计算确立的内容。

    

    文档问答系统何时应该检索更多证据？我们在来自FinQA和TAT-QA的2,150个仅含表格或仅含文本的问题上评估了混合检索。随后，我们使用冻结的Qwen3.5-4B模型比较了固定检索与模型引导检索。在32个FinQA问题上，直接回答匹配了2个参考答案，工具辅助回答匹配了11个，增加第二页后匹配了13个，而智能体从未请求更多证据，匹配了11个。颠倒动作标签改变了32个决策中的30个。在另一个包含200个问题的独立子集上，检查缺失术语保留了固定扩展所发现的全部11个额外的完整证据集，同时跳过了55个第二页。这一结果关乎证据覆盖率。在其中的16个问题上，由验证触发的重试使token使用量翻倍，但严格一致性保持不变，仍为16个中的8个。这些实验区分了检索器所找到的内容、模型所看到的内容以及计算所确立的内容。

    arXiv:2612.33978v1 Announce Type: cross  Abstract: When should a document answering system retrieve more evidence? We evaluate hybrid retrieval on 2,150 table-only or prose-only questions from FinQA and TAT-QA. We then compare fixed and model-directed retrieval with a frozen Qwen3.5-4B. On 32 FinQA questions, direct answers matched two references, tool-assisted answers matched 11 and adding a second page matched 13. The agent never requested more evidence and matched 11. Reversing action labels changed 30 of 32 decisions. On a separate subset of 200 questions, checking for missing terms retained all 11 additional complete evidence sets found by fixed expansion while skipping 55 second pages. This result concerns evidence coverage. On 16 of those questions, a verification-triggered retry doubled token use and left strict agreement unchanged at 8 of 16. The experiments distinguish what the retriever finds, what the model sees and what the calculation establishes.
    
[^21]: 先通关，再点赞：在线评分向可能失败的用户传递了什么信息

    Beat It, Then Like It: What Online Ratings Tell Users Who Might Fail

    [https://arxiv.org/abs/2612.33965](https://arxiv.org/abs/2612.33965)

    该研究利用《超级马里奥制造2》2.9亿次游玩数据发现，成败结果显著影响用户评价——通关者的好评率远高于失败者，且差距随难度扩大而扩大，说明平均评分实际上混杂了产品质量与用户成功率两类信息。

    

    在线平台将用户评价压缩成一个单一的平均评分，用于引导消费者选择、算法排序和创作者奖励。然而，许多被评分的数字产品——如游戏关卡、在线课程和AI辅助任务——需要一定的技能，且可能以失败告终。对于这类产品，平均评分将“成功用户对产品的积极评价程度”与“成功用户的比例”混为一谈。本研究借鉴自我选择理论与期望失验理论，利用《超级马里奥制造2》的服务器记录（2.903亿次游玩和2750万条评论），探究消费结果如何塑造个体评价以及聚合评分对决策的支持作用。研究显示，通关关卡的玩家对关卡表示认可的比例远高于失败的玩家，且这一结果差距随难度上升而扩大，在最难的10%关卡中达到52.3%对5.8%。在同一玩家和同一关卡内，当状态标记切换（通关与否）时，评论中的赞扬比例从28.1%升至45.2%……

    arXiv:2612.33965v1 Announce Type: cross  Abstract: Online platforms collapse user evaluations into a single average rating that guides consumer choices, algorithmic rankings, and creator rewards. Yet many rated digital products, such as game levels, online courses, and AI-assisted tasks, require skill and can end in failure. For such products, an average rating confounds how favorably successful users evaluate a product with how many succeed. Drawing on self-selection and expectation-disconfirmation theories, this study investigates how consumption outcomes shape individual evaluations and aggregate rating decision support, using Super Mario Maker 2 server records (290.3 million plays and 27.5 million comments). Players who complete a level endorse it far more often than players who fail, and this outcome gap widens with difficulty, reaching 52.3% versus 5.8% in the hardest decile. Within the same player and level, praise in comments rises from 28.1% to 45.2% when the status flag switc
    
[^22]: RAG 流水线能从查询偏置摘要中受益吗？

    Do RAG pipelines benefit from query-biased snippets?

    [https://arxiv.org/abs/2612.33889](https://arxiv.org/abs/2612.33889)

    研究发现，在 RAG 流水线中用查询偏置摘要替换原始文档并不能持续提升答案准确率，但抽取式摘要可以降低查询延迟。

    

    检索增强生成（RAG）继承了由数十年关于人类如何搜索和消费结果的研究所形成的设计选择。查询偏置摘要便是其中之一：它是简短的抽取式或生成式替代文本，能让读者在不打开完整文档的情况下判断相关性。目前尚不清楚这一优势是否能迁移到生成器——大语言模型（LLM）——上，因为 LLM 本可以阅读完整文档，但在标准 RAG 中却只能读到摘要部分而无法阅读更多内容。在 KILT-NQ 和 KILT-TriviaQA 数据集上使用三个生成器 LLM，我们将检索到的前 5 个维基百科页面替换为抽取式（BM25、交叉编码器）和生成式（LLM 生成）的查询偏置摘要，并与原始文档以及可预先计算的、与查询无关的表示进行答案准确率和查询延迟的对比。没有任何摘要方法能持续优于原始文档提升答案准确率：抽取式摘要缩短了查询时间

    arXiv:2612.33889v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) inherits design choices shaped by decades of research into how humans search and consume results. Query-biased snippets are one such design choice: short extractive or abstractive surrogates that let a reader judge relevance without opening the full document. It is unclear whether this benefit transfers to the generator, a large language model (LLM), which can read the full document and yet, in standard RAG, cannot read beyond the snippet. On KILT-NQ and KILT-TriviaQA with three generator LLMs, we replace the top-5 retrieved Wikipedia pages with extractive (BM25, cross-encoder) and abstractive (LLM-generated) query-biased snippets, and compare answer accuracy and query-time latency against the original documents and against query-independent representations that can be pre-computed. No snippet method consistently improves answer accuracy over the original documents: extractive snippets cut query-time 
    
[^23]: S1Skills：以检索速度实现LLM裁判级精度的智能体技能选择

    S1Skills: Selecting Agent Skills with LLM-Judge Accuracy at Retrieval Speed

    [https://arxiv.org/abs/2612.33864](https://arxiv.org/abs/2612.33864)

    S1Skills让一个快速的System-I模型在智能体上下文之外读取候选技能并挑选出任务所需技能，达到与LLM裁判相当的精度，同时速度比LLM裁判快31倍、比训练过的检索器快1.4倍，并大幅超越BM25。

    

    LLM智能体需要加载技能（技能打包了指令和脚本），并且必须从共享库中选择技能。真实世界的库由众多来源构建而成，充满噪声：它们把任务所需的技能埋没在大量重叠的、通用的以及近乎重复的技能之中。目前智能体自行做出选择，但在庞大的库中（例如10000个技能），技能的名称和描述已无法全部放进其上下文，因此它必须进行搜索，而搜索常常会遗漏任务所需的技能。我们提出S1Skills：一个快速的System-I模型在智能体上下文之外读取候选技能，并将任务所需的技能移交给智能体，而智能体作为System II只负责执行。在SkillsBench的87个任务以及一个主要来自公开来源的10000技能库上，配备System-I模型Jev的S1Skills的选择精度与LLM裁判相当，但速度快31倍；与经过训练的检索器精度相当且速度是其1.4倍；同时比BM25高出15个点。当它还负责决定移交多少个技能时……（摘要在此处截断）

    arXiv:2612.33864v1 Announce Type: cross  Abstract: LLM agents load skills, which package instructions and scripts, and must choose them from shared libraries. Real libraries, built from many sources, are noisy: they bury a task's skills among overlapping, generic, and near-duplicate ones. Today the agent chooses by itself, but in a sprawling library (e.g., 10,000 skills) the skills' names and descriptions no longer fit in its context, so it must search, and its search often misses the skills the task needs. We propose S1Skills, in which a fast System-I model reads candidates outside the agent's context and hands over the skills a task needs, while the agent, as System II, only executes. On SkillsBench's 87 tasks with a 10,000-skill library drawn mostly from public sources, S1Skills with the System-I model Jev chooses as accurately as an LLM judge but 31x faster, matches a trained retriever at 1.4x its speed, and beats BM25 by 15 points. When it also decides how many skills to hand over
    
[^24]: 当历史标签仍未确定时：在信息流曝光时刻审计搜索起始预测

    When Historical Labels Are Still Pending: Auditing Search-Onset Prediction at Feed Impressions

    [https://arxiv.org/abs/2612.33828](https://arxiv.org/abs/2612.33828)

    该论文审计了信息流曝光场景下搜索起始预测中的历史标签泄露问题：若立即向模型提供尚未确定的历史标签，神经点过程 NHP-OAM 的性能会被严重虚高（采用结果确定门控后 AP 从 0.571 降至 0.252），排名甚至逆转落后于简单的时间基线。

    

    两次信息流曝光可能先于同一次搜索发生。在第二次曝光时，第一次请求已经可见，但其最终标签可能恰好泄露我们想要预测的那次搜索。当把搜索动机模型从应用打开场景迁移到信息流曝光场景时，我们对这种重叠进行了审计。我们保持观测事件不变，比较两种历史标签供给方式：立即提供每个历史标签（事件时间访问），或将其扣留直至结果确定（结果确定门控访问）。在密集的 Qilin 曝光数据上，门控使神经点过程模型 NHP-OAM 的三种子平均精度均值（AP）从 0.571 降至 0.252，并在每一个随机种子中都逆转了其相对于时间基线（0.302 AP）的排名。全部 8,522 个待定的正例历史槽位都指向决定当前目标的那次搜索，它们覆盖了 1,710 个正例预测和 430 次不同的搜索。在会话开始时，所有保留的标签均已确定，基于直方图的梯度提升树（HGBDT）得分为 0（摘要原文在此处截断）。

    arXiv:2612.33828v1 Announce Type: cross  Abstract: Two feed impressions can precede the same search. At the second impression, the first request is already visible, but its final label can reveal the very search we want to predict. We audit this overlap when transferring a search-motivation model from app openings to feed impressions. We hold the observed events fixed and either supply each historical label immediately (event-time access) or withhold it until the outcome is known (resolution-gated access). On dense Qilin impressions, gating lowers the three-seed mean average precision (AP) of the neural point process NHP-OAM from 0.571 to 0.252, reversing its ranking against a timing baseline (0.302 AP) in every seed. All 8,522 pending positive history slots point to the search that determines the current target. They cover 1,710 positive predictions and 430 distinct searches. At session start, all retained labels have resolved and histogram-based gradient-boosted trees (HGBDT) score 0
    
[^25]: 超越点击路径：面向转化率预测的跨入口下单监督

    Beyond the Click Path: Cross-Entry Order Supervision for Conversion Rate Prediction

    [https://arxiv.org/abs/2612.33820](https://arxiv.org/abs/2612.33820)

    论文提出CEOS方法，通过在未点击曝光上训练的辅助头与分解一致性损失，首次将“跨入口订单”（用户未点击却经其他入口购买）转化为正样本监督来改进转化率预测，并在推理时移除辅助头以保证线上打分不变。

    

    转化率（CVR）预测是工业推荐系统中排序与计费的核心信号。当前的CVR模型在点击空间内进行监督训练，然而在多入口平台上，点击并非转化的必要前提：用户可能跳过被曝光的入口，仍通过搜索、推荐或详情页购买该商品。我们将这类订单称为“跨入口订单”，它反映了真实的购买意图，但点击空间的损失函数会将其截断为负样本。我们提出CEOS，在保持线上打分仍局限于点击空间的同时，将监督扩展到点击空间之外。在共享主干网络上，一个在未点击曝光上训练的辅助头通过分解一致性损失与点击路径耦合，使未点击订单首次成为正样本监督；该辅助头在推理阶段被移除，线上服务保持不变。在离线实验中，业务A（HoME）的线上打分保持不变，CEOS将pCVR AUC从……（摘要原文在此处截断）

    arXiv:2612.33820v1 Announce Type: new  Abstract: Conversion rate (CVR) prediction is a core signal for ranking and billing in industrial recommenders. Current CVR models are supervised inside the click space, yet on multi-entry platforms a click is not a prerequisite for conversion: a user may skip the exposing entry and still buy the item via search, recommendation, or a detail page. We call such an order a \emph{cross-entry order}; it reflects genuine purchase intent, but click-space losses truncate it to a negative. We propose \textsc{Ceos}, which extends supervision beyond the click space while keeping the serving score inside it. On a shared backbone, an auxiliary head trained on un-clicked exposures is coupled to the click path by a decomposition-consistency loss, so un-clicked orders become positive supervision for the first time; the head is dropped at inference, leaving serving unchanged. Offline, under an unchanged serving score on business~A (HoME), CEOS lifts pCVR AUC from 
    
[^26]: ThreadAtlas：一个面向检索增强生成的溯源保留知识图谱框架

    ThreadAtlas: A Provenance-Preserving Knowledge Graph Framework for Retrieval-Augmented Generation

    [https://arxiv.org/abs/2612.33760](https://arxiv.org/abs/2612.33760)

    ThreadAtlas提出了一种保留溯源的知识图谱框架，让每个文档保留其实体与逐字事实的所有权、所有引用均可程序化锚定回源文本，并通过融合稠密与关键词检索、沿身份和结构链接扩展的方式，使RAG系统中的每个论断都能被模型和用户直接验证。

    

    由语言模型构建的知识图谱日益成为检索增强生成（RAG）的支撑力量，然而事实抽取、实体合并与摘要生成常常将论断与其支撑证据割裂开来，阻碍了模型和人类的验证。我们提出了ThreadAtlas，一种保留溯源的图架构，其中每个文档保留对其自身实体、叙事和逐字事实的所有权，并且每条引用都以程序化方式锚定在源文本中。无论断的父节点在跨文档间链接共指实体，而不会使论断脱离其来源。检索融合了图记录与原始文本上的稠密检索和关键词搜索，并通过身份链接和结构链接进行扩展，将记录连同其源段落一起打包进阅读器上下文。将该存储库渲染为维基形式，进一步允许用户直接对照源文本来审计任何实体或论断。在LongMemEval基准上2000词元的预算下，ThreadAtlas优于……（摘要原文在此处截断）

    arXiv:2612.33760v1 Announce Type: new  Abstract: Language model constructed knowledge graphs increasingly power retrieval-augmented generation (RAG), yet fact extraction, entity merging, and summarization frequently sever claims from their supporting evidence, obstructing model and human verification. We present ThreadAtlas, a provenance-preserving graph architecture where individual documents retain ownership of their entities, narratives, and verbatim facts, with every quotation programmatically anchored in the source text. Claim-free parent nodes link coreferent entities across documents without detaching assertions from their origin. Retrieval fuses dense and keyword search across graph records and raw text, expanding via identity and structural links to pack records with their source passages into the reader context. Rendering the store as a wiki further allows users to audit any entity or claim directly against its source. At a 2,000-token budget on LongMemEval, ThreadAtlas outpe
    
[^27]: 罕见病基因优先级排序基准中的标注重叠与文献级依赖性：一个应用于检索增强语言模型系统的评估框架

    Annotation overlap and publication-level dependence in rare-disease gene-prioritisation benchmarks: an evaluation framework applied to a retrieval-augmented language-model system

    [https://arxiv.org/abs/2612.33757](https://arxiv.org/abs/2612.33757)

    该论文提出了一个评估框架，用于量化罕见病基因优先级排序基准中的标注重叠问题并按源文献聚类统计推断，发现73.1%的病例存在标注重叠，且读取这些标注的工具（如LIRICAL）在重叠病例上准确率显著下降（从0.978降至0.777）。

    

    arXiv:2612.33757v1 公告类型：cross 摘要：临床AI基准测试，包括罕见病基因优先级排序的基准测试，通常转录自已发表的病例报告，而这些报告可能已经被整理进被评估工具所读取的知识资源中；即使每篇文献仅贡献一个病例，这一问题也依然重要。当多个病例来自同一篇文献时，它们之间也不再相互独立。我们提出了一个评估框架，用于测量每个病例的标注重叠程度，并在源文献层面对统计推断进行聚类。在来自415篇文献的1047个Phenopacket Store病例上（使用50个候选基因列表），我们评估了Exomiser、LIRICAL、一个无模型的表型相似性排序器、GenoAgent（一种检索增强的智能体系统）及其无检索的语言模型对照组，并根据致病疾病的HPO标注是否引用了源文献对top-1准确率进行分层分析。标注重叠影响了73.1%的病例。读取这些标注的LIRICAL在重叠病例上的准确率从0.978降至0.777。

    arXiv:2612.33757v1 Announce Type: cross  Abstract: Clinical AI benchmarks, including those for rare-disease gene prioritisation, are often transcribed from published case reports that may already be curated into the knowledge resources the evaluated tools read; this matters even when each publication contributes one case. When several cases share a publication, they are also not independent. We present an evaluation framework that measures this annotation overlap per case and clusters statistical inference on source publication. On 1047 Phenopacket Store cases from 415 publications (50-gene candidate lists), we evaluated Exomiser, LIRICAL, a model-free phenotype-similarity ranker, GenoAgent (a retrieval-augmented agentic system) and its no-retrieval language-model control, stratifying top-1 accuracy by whether the causal disease's HPO annotations cite the source publication. Overlap affected 73.1% of cases. LIRICAL, which reads those annotations, fell from 0.978 to 0.777 on overlap-abs
    
[^28]: 一种面向真实智慧文化旅游规划的带自媒体过滤的元提示多智能体框架

    A Meta-Prompting Multi-Agent Framework with Self-Media Filtering for Authentic Smart Cultural Tourism Planning

    [https://arxiv.org/abs/2612.33505](https://arxiv.org/abs/2612.33505)

    提出了一种结合轻量级自媒体过滤与元提示并行生成的多智能体框架，可在约1.83分钟内完成真实可靠的智慧文化旅游规划并支持边缘设备实时部署。

    

    智慧文化旅游需要真实、动态的决策支持——然而大语言模型会产生幻觉，且原始的用户生成内容（UGC）充满噪声。为弥合这一差距，我们提出了一种元提示多智能体框架，通过轻量级DQC流水线（32 KB，每条0.6秒）过滤自媒体噪声，并通过并行提示生成协调领域特定知识。端到端工作流约在1.83分钟内完成规划，实现了在边缘设备上的实时部署。在西藏旅游规划上的评估表明，我们的方法在真实性（消融实验提升49.25%）、成本效益和可用性方面均优于基线方法，自动化9维评估证实了其鲁棒性。该框架使大语言模型能够在垂直领域中进行可靠的、基于真实经验的推理。

    arXiv:2612.33505v1 Announce Type: cross  Abstract: Smart cultural tourism demands authentic, dynamic decision support - yet LLMs hallucinate and raw UGC is noisy. To bridge this, we propose a meta-prompting multi-agent framework that filters self-media noise via a lightweight DQC pipeline (32 KB, 0.6 s/post) and coordinates domain-specific knowledge via parallel prompt generation. The end-to-end workflow completes planning in about 1.83 minutes, enabling real-time deployment on edge devices. Evaluated on Tibet travel planning, our method outperforms baselines in authenticity (+49.25% ablation gain), cost-effectiveness, and usability, with automated 9-dim evaluation confirming robustness. The framework enables reliable, experience-grounded LLM reasoning in vertical domains.
    
[^29]: 基于检索增强生成（RAG）实现固态电解质数据库的大规模统一集成与结构归档

    Large-scale Unified Integration and Structural Archive of Solid-State Electrolyte Databases Enabled by Retrieval-Augmented Generation (RAG)

    [https://arxiv.org/abs/2612.33421](https://arxiv.org/abs/2612.33421)

    本文利用检索增强生成（RAG）技术，将三个开放的实验性固态电解质电导率数据集与Materials Project数据库进行统一整合，建立了每条实验电导率数据与唯一晶体结构标识符相链接的大规模结构化数据库，解决了实验数据碎片化且难以与具体晶型关联的关键瓶颈。

    

    固态电解质（SSE）的发展日益受到以数据为中心的筛选方法和机器学习方法的推动，然而实验电导率数据记录仍然难以大规模复用，因为这些数据是碎片化的，且通常无法通过机器方式与特定的晶体结构进行关联。诸如Materials Project（MP）等通用数据库提供了经过整理的结构和计算描述符，但通常缺乏实验测量的离子电导率。相反，专门的SSE数据集虽然整理了电导率测量数据，但往往只提供粗糙或不一致的结构描述符（例如材料族标签、空间群），导致所报告的电导率对应于哪种晶型（多形体）并不明确。我们通过将三个开放的实验性SSE电导率数据集与MP进行协调统一来解决这一瓶颈，创建了一个合并数据集，其中每条保留的电导率测量数据都与唯一的MP标识符相关联并进行了标注……（摘要原文在此处截断）

    arXiv:2612.33421v1 Announce Type: cross  Abstract: The development of solid-state electrolytes (SSEs) is increasingly driven by data-centric screening and machine-learning approaches, yet the experimental conductivity record remains difficult to reuse at scale because it is fragmented and often not machine-linkable to a specific crystal structure. Generalist databases such as the Materials Project (MP) provide curated structures and computed descriptors, but typically lack experimentally measured ionic conductivities. Conversely, specialist SSE datasets curate conductivity measurements but frequently provide only coarse or inconsistent structural descriptors (e.g. family labels, space group), leaving it ambiguous which polymorph a reported conductivity pertains to.   We address this bottleneck by harmonizing three open experimental SSE conductivity datasets against MP, creating a merged corpus in which each retained conductivity measurement is linked to a unique MP identifier and annot
    
[^30]: DomainXiom：通过有据生成与专家交互实现可审计的封闭领域LLM基准测试

    DomainXiom: Auditable LLM Benchmarks for Closed Domains via Grounded Generation and Expert Interaction

    [https://arxiv.org/abs/2612.33357](https://arxiv.org/abs/2612.33357)

    DomainXiom提出了一个可审计的封闭领域LLM基准构建流程，通过生成前的充分性检查、九项自动检查的分流机制、精细记录专家每次编辑的交互界面以及数据集级别检查，逐一解决了标准QA生成方法在证据不足时无法弃权、未经审查丢弃边缘条目、专家审查过度简化和孤立验证条目的四大局限。

    

    在自身文档上部署大语言模型（LLM）的组织需要基于这些文档构建的基准测试。公开基准无法覆盖此类场景，领域专家稀缺，且所构建的数据集必须能够经受审计。标准做法是从检索到的段落生成问答对，再用LLM裁判进行过滤，但这种设置在检索证据不足时无法弃权，会在没有人工审查的情况下丢弃边缘条目，将专家审查简化为二元判定，并且孤立地验证每个条目。我们提出了DomainXiom，这是一个针对上述每个局限给出对应要素的构建流程：生成前的证据充分性检查；九项自动检查，将每个候选项分流至接受、拒绝或专家审查；一个专家交互界面，记录每一次编辑并要求对自由格式答案进行实质性修改；以及数据集级别的检查。该流程记录检查结果和专家（摘要在此处被截断）

    arXiv:2612.33357v1 Announce Type: new  Abstract: Organizations that deploy large language models (LLMs) on their own documents need benchmarks built from those documents. Pub- lic benchmarks do not cover them, domain experts are scarce, and the resulting dataset must withstand audit. The standard recipe generates question-answer (QA) pairs from retrieved passages and filters them with an LLM judge. In this setting it cannot abstain when the retrieved evidence is insufficient, discards borderline items without human review, reduces expert review to a binary verdict, and verifies items in isolation. We present DomainXiom, a construction pipeline that answers each limitation with one ele- ment: a sufficiency check before generation; nine automatic checks that route each candidate to acceptance, rejection, or expert review; an expert interface that measures every edit and requires a sub- stantive one on free-form answers; and a dataset-level check. The pipeline records check results and ex
    
[^31]: 为什么消除模态差距会损害跨模态检索

    Why Closing the Modality Gap Hurts Cross-Modal Retrieval

    [https://arxiv.org/abs/2612.33336](https://arxiv.org/abs/2612.33336)

    本文通过精确的余弦分解揭示了消除模态差距会注入与查询无关的轴向偏差（方差随cos²θ缩放），导致枢纽项目淹没真实目标，从而显著损害跨模态检索性能。

    

    与普遍认知相反，更小的模态差距并不利于跨模态检索。事实上，消除模态差距会显著损害性能。乍看之下，缩小模态差距似乎理所当然，因为余弦排序表明将查询向目标模态拉近可以增强对齐。然而，这种直觉忽略了枢纽性危害，即通用项目会主导不相关查询的顶部检索结果。通过精确的余弦分解，我们展示了为什么较小的模态间角度会让枢纽项目压过真正的目标。缩小查询与集合均值之间的角度θ会注入一种与查询无关的轴向偏差，其方差随 cos²θ 缩放，使中心项目获得持续性加分，从而淹没查询特定的信号。对θ的追踪显示，对齐文本与图像均值会使15个设置中的文生图 Recall@10 (R@10) 从50.94%降至41.36%，而θ=90°仍然并非最优，因为上尾干扰项会使最优角度在不同编码器之间发生偏移……

    arXiv:2612.33336v1 Announce Type: new  Abstract: Contrary to prevailing belief, a smaller modality gap is not better for cross-modal retrieval. In fact, closing it substantially hurts performance. At first glance, narrowing it seems natural, since cosine ranking suggests pulling queries toward the target modality strengthens alignment. However, this intuition overlooks the harm of hubness, where generic items dominate top results across unrelated queries. Through an exact cosine decomposition, we show why small inter-modal angles let hubs overwhelm true targets. Shrinking $\theta$ between query and collection means injects a query-independent axial bias whose variance scales as $\cos^2\theta$, giving central items a persistent bonus drowning out query-specific signals. Tracing $\theta$ shows aligning text and image means drops T2I Recall@10 (R@10) from 50.94% to 41.36% over 15 settings, yet $\theta=90^\circ$ stays suboptimal as upper-tail distractors shift the optimum across encoders a
    
[^32]: JevRerank：类型化决策模型作为信息检索中的重排序智能体

    JevRerank: Typed Decision Models as Reranking Agents in Information Retrieval

    [https://arxiv.org/abs/2612.33328](https://arxiv.org/abs/2612.33328)

    本文提出 JevRerank，将类型化决策模型应用于信息检索重排序，通过逐点评分和逐列表排序等形式，以远低于专有大语言模型的 API 成本超越 BM25 和 BGE 基线，并在推理密集型检索任务上优势明显。

    

    类型化决策模型在给定输入状态和问题的条件下，预测指定答案集上的概率分布。这使它们天然适合信息检索中的重排序任务，因为这些概率可以提供相关性分数和候选偏好。然而，合适的排序形式及其有效性仍未得到充分探索。本文提出了 JevRerank，包含三种形式：逐点相关性评分、成对文档比较，以及通过窗口化候选选择进行的逐列表排序。使用 Jev 1.13（Jev）在逐点和逐列表形式下的实验表明，该方法优于 BM25 和 BGE-base-en-v1.5 检索基线，并以远低于专有大语言模型的标准化重排序 API 成本实现了具有竞争力的排序质量。特别值得注意的是，逐点形式的 Jev 在推理密集型检索任务上相比所评估的专有逐点大语言模型展现出明显优势。

    arXiv:2612.33328v1 Announce Type: new  Abstract: Typed decision models predict probability distributions over a specified answer set given an input state and a question. This makes them a natural fit for reranking in information retrieval, where these probabilities can provide relevance scores and candidate preferences. However, suitable ranking formulations and their effectiveness remain underexplored. In this paper, we introduce JevRerank with three formulations: pointwise relevance scoring, pairwise document comparison, and listwise ranking through windowed candidate selection. Experiments with Jev 1.13 (Jev) in the pointwise and listwise formulations show that it improves upon both BM25 and BGE-base-en-v1.5 retrieval baselines and achieves competitive ranking quality at substantially lower standardized reranking API cost than proprietary LLMs. In particular, pointwise Jev shows a clear advantage over the evaluated proprietary pointwise LLMs on reasoning-intensive retrieval tasks. T
    
[^33]: ViMELD：面向法律文档检索的越南语多视角增强法律解耦框架

    ViMELD: Vietnamese Multi-view Enhanced Legal Decoupling Framework for Legal Document Retrieval

    [https://arxiv.org/abs/2612.32971](https://arxiv.org/abs/2612.32971)

    提出ViMELD三阶段框架，通过融合BM25L、稠密向量与引用图注意力网络的多视角混合检索器（Recall@30达97.65%）、XGBoost元学习器及解耦后期融合策略，有效应对越南法律检索中的隐含语义与复杂交叉引用问题，同时避免了LLM直接分类带来的过度推理幻觉。

    

    越南法律信息检索（LIR）面临着法条隐含语义以及条文之间密集且非线性交叉引用拓扑结构的双重挑战。尽管大型语言模型（LLM）在语义重排序方面展现出强大能力，但将其直接部署为僵化的分类器或裁判时，在多标签场景中往往会引发“过度推理”幻觉以及灾难性的召回率下降。本文提出了ViMELD——一个越南语多视角增强法律解耦框架。ViMELD协调了三个专门化阶段：（1）多视角混合检索器，整合稀疏检索（BM25L）、稠密向量嵌入以及引用图注意力网络（GAT）来捕捉条文级别的引用拓扑，实现了高达97.65%的Recall@30；（2）基于结构、语义和交叉编码器不确定性特征训练的稳健逐点XGBoost元学习器；（3）解耦后期融合策略，

    arXiv:2612.32971v1 Announce Type: cross  Abstract: Vietnamese Legal Information Retrieval (LIR) is challenged by the implicit semantics of statutory provisions and the dense, non-linear topology of cross-references among articles. While Large Language Models (LLMs) demonstrate strong capabilities in semantic reranking, their direct deployment as rigid classifiers or judges frequently induces "over-reasoning" hallucinations and catastrophic recall degradation in multi-label scenarios. This paper introduces ViMELD, a Vietnamese Multi-view Enhanced Legal Decoupling framework. ViMELD orchestrates three specialized stages: (1) a Multi-View Hybrid Retriever integrating Sparse (BM25L), Dense vector embeddings, and a Citation Graph Attention Network (GAT) to capture article-level citation topology, achieving a strong Recall@30 of 97.65%; (2) a robust pointwise XGBoost Meta-Learner trained on structural, semantic, and cross-encoder uncertainty features; and (3) a Decoupled Late Fusion strategy,
    
[^34]: CharterQA：从源链接的政府服务记录中回答公民日常问题

    CharterQA: Answering Everyday Citizen Questions from Source-Linked Government Service Records

    [https://arxiv.org/abs/2612.32664](https://arxiv.org/abs/2612.32664)

    论文提出基于RouteFill的CharterQA聊天机器人，通过将公民日常问题匹配到源链接的政府公民宪章记录并从引用字段直接填充答案，实现了无需GPU的高准确率服务问答，显著优于RAG基线，并发布了包含38,742条记录的CharterBase数据集。

    

    公民需要关于政府服务的准确信息，包括费用、所需文件和办理时间。政府将这些信息发布在公民宪章中，由各办事机构分别维护并随时间更新。然而，公民用日常语言提问，而通用聊天机器人往往返回错误的事实。我们提出了CharterQA，一个基于RouteFill构建的已部署聊天机器人，它从源链接的宪章记录中回答问题。该系统将问题与记录相匹配，澄清模糊的服务事项，并直接从引用的单元格中填充答案。工作人员可以上传新的宪章并批准字段级别的更改。我们还发布了CharterBase数据集，包含来自1,186份孟加拉国宪章的38,742条记录，以及经人工审核的测试问题。在50个志愿者编写的问题上，这个无需GPU的已部署系统达到了70%的准确率，而RAG最多只有30%。在生成的问题上，当服务被明确指定时，它达到96.6%的准确率，否则为68.7%，优于四种RAG基线方法……

    arXiv:2612.32664v1 Announce Type: new  Abstract: Citizens need accurate facts about government services, including fees, required documents and processing times. Governments publish these in citizen charters, which offices maintain separately and update over time. Yet citizens ask in everyday language, and general chatbots often return incorrect facts. We present CharterQA, a deployed chatbot built on RouteFill, which answers from source linked charter records. It matches questions to records, clarifies ambiguous services and fills answers directly from cited cells. Staff can upload new charters and approve field level changes. We also release CharterBase, comprising 38,742 records from 1,186 Bangladeshi charters with human reviewed test questions. On 50 volunteer written questions, the GPU free deployed system achieves 70% accuracy, versus at most 30% for RAG. On generated questions, it achieves 96.6% accuracy when the service is specified and 68.7% otherwise, outperforming four RAG b
    
[^35]: RAPID：仅凭上下文实现近乎无损质量的极限KV缓存压缩

    RAPID: Extreme KV Cache Compression At Near-Full Quality from the Context Alone

    [https://arxiv.org/abs/2612.32443](https://arxiv.org/abs/2612.32443)

    提出RAPID方法，通过秩与精度分配和独立逐层蒸馏，结合跨层预算分配、逐token维度缩减与仅用上下文查询向量的层内优化，在不需额外训练的前提下实现超过10倍的KV缓存压缩且近乎无损生成质量。

    

    arXiv:2612.32443v1 公告类型：新论文 摘要：KV缓存的大小是长上下文模型推理服务中的主要瓶颈。现有的现代KV压缩算法至少在以下目标之一上表现不足：1. 保持与未压缩时相同的生成质量；2. 快速压缩，无需大量的训练、数据生成或额外的模型使用（除上下文本身之外）；3. 实现尽可能极致的压缩：截至2026年中期，最先进技术相比半精度浮点数存储的完整KV缓存已实现超过10倍的压缩率。我们提出了RAPID（基于独立逐层蒸馏的秩与精度分配），我们的评估表明它是最接近同时满足上述三个目标的方法。RAPID结合了逐层潜在表示、跨层预算分配、逐token维度缩减、逐维度量化，以及仅利用上下文中的查询向量进行的层内优化。其表示与分配策略均基于注意力输出的二阶模型（摘要在此处截断）……

    arXiv:2612.32443v1 Announce Type: new  Abstract: The size of KV caches is a dominant bottleneck in long-context model serving. Modern KV compression algorithms fall short on at least one of the following objectives. 1. To maintain uncompressed generation quality. 2. To compress fast, without heavy training, data generation, or model use (beyond context itself). 3. To achieve best possible compression: SOTA as of mid-2026 is over 10X rate as compared to full KV cache storage at half-precision floating points.   We introduce RAPID (Rank And Precision allocation with Independent per-layer Distillation) which our evaluations show to be the closest to satisfying all three objectives. RAPID combines layer-wise latent representations, cross layer budget allocation, per token dimension reduction, per dimension quantization, and intra-layer optimization using query vectors from the context only. The representation and the allocation both follow from a second-order model of the attention-output 
    
[^36]: Constella：降低冻结索引上稠密检索的成本

    Constella: Reducing the Cost of Dense Retrieval on a Frozen Index

    [https://arxiv.org/abs/2612.32363](https://arxiv.org/abs/2612.32363)

    提出 Constella 查询编码器（Nano 和 Zero），无需重建索引即可在冻结的 Stella 索引上实现最高 19 倍的查询编码加速，同时保留大部分检索相关性，其中 Zero 仅靠查找表、不运行神经网络。

    

    替换嵌入模型通常需要对整个语料库进行重新编码。我们为一个基于 Stella（一个 4 亿参数的英文嵌入模型）构建的现有索引训练了两个查询编码器。Constella Nano 使用更小的 transformer。Constella Zero 则通过学习到的查找表生成稠密查询向量，无需运行任何神经网络。应用可以在每次请求时从这三个编码器中灵活选择，同时保持索引不变。在一百万 MS MARCO 文段的二值量化索引上，Stella 的查询编码与搜索耗时中位数为 21.3 ms；Zero 仅需 1.1 ms，实现 19 倍加速，并保留了 Stella 85% 的相关性得分；Nano 需 2.5 ms，实现 8.6 倍加速，保留了 95% 的相关性得分。在相同工作负载的对比测试中，Zero 的相关性得分比 BM25 高出 24.5%，中位数仅多耗时 0.45 ms。这使得查找表成为在满足应用相关性目标场景下的实用选择。我们展示了如何（摘要在此处截断）。

    arXiv:2612.32363v1 Announce Type: new  Abstract: Replacing an embedding model can require re-encoding the entire corpus. We trained two query encoders for an existing index built with Stella, a 400-million-parameter English embedding model. Constella Nano uses a smaller transformer. Constella Zero produces dense query vectors from a learned lookup table without running a neural network. An application can choose among all three encoders for each request while keeping the same index.   On a binary-quantized index of one million MS MARCO passages, Stella took a median of 21.3 ms for query encoding and search. Zero took 1.1 ms, a 19x speedup, and retained 85% of Stella's relevance score. Nano took 2.5 ms, an 8.6x speedup, and retained 95%.   In a matched test on the same workload, Zero scored 24.5% higher than BM25 on relevance and took 0.45 ms longer at the median. That makes a lookup table a practical option for traffic where it meets the application's relevance target. We show how to t
    
[^37]: 片段级评判者所看不到的：面向语料库级问题的结果信号

    What Passage-Level Judges Cannot See: Outcome Signals for Corpus-Level Questions

    [https://arxiv.org/abs/2612.32306](https://arxiv.org/abs/2612.32306)

    本文提出 Cora 探针，通过从现有标签中一次性估计每个文本块的结果信号（主题提升度）并融合进任意检索器的排序，解决了片段级评判无法感知语料库级“结果证据”的问题，实验表明其检索驱动因素证据的效率显著优于 BM25、稠密检索、混合检索和交叉编码器重排等传统方法。

    

    当分析师询问某个结果为何会在一个带标注的集合中出现时（例如为什么客服支持电话会升级），需要能够说明与该结果相关联条件的文本片段。某个片段是否构成这样的证据，取决于对整个集合的统计量，而任何单个片段都无法揭示这一信息。我们通过 Cora 来研究这一场景——一个简单的探针，它从现有标签中一次性估计每个文本块的结果信号（主题提升度），并将其融合进任意检索器的排序中。在两种评估设置下，系统的排名发生了变化。当一个已知的结果驱动因素被植入真实对话时，BM25、稠密检索、混合检索以及交叉编码器重排器仅达到随机率的 0.33–1.15 倍，而 Cora 与 BM25 结合在 Δ = 0.2 时以随机率 2.24 倍的效率检索到驱动因素证据，并且在不存在驱动因素时不表现出高于随机水平的富集。在三个对话语料库上，由经过两名人类标注者验证的 LLM 进行逐片段评判（摘要在此处被截断）。

    arXiv:2612.32306v1 Announce Type: cross  Abstract: An analyst who asks why an outcome occurs across a labeled collection, such as why support calls escalate, needs passages that illustrate conditions associated with the outcome. Whether a passage is such evidence depends on a statistic over the whole collection, which no single passage reveals. We study this setting with Cora, a simple probe that estimates a per-chunk outcome signal (topic uplift) once from existing labels and fuses it into any retriever's ranking. System rankings change between two evaluation settings. When a known driver of the outcome is planted into real conversations, BM25, dense retrieval, a hybrid and a cross-encoder re-ranker reach only 0.33-1.15$\times$ the random rate, while Cora with BM25 retrieves driver evidence at 2.24$\times$ that rate at $\Delta = 0.2$ and shows no above-random enrichment when no driver exists. On three conversation corpora judged passage by passage by LLMs validated against two human a
    
[^38]: 用 ANCHOR 锚定你的数据：面向端到端检索增强生成的具有唯一支撑的合成监督

    ANCHOR Your Data: Grounded Synthetic Supervision with Unique Support for End-to-End Retrieval-Augmented Generation

    [https://arxiv.org/abs/2612.32148](https://arxiv.org/abs/2612.32148)

    ANCHOR 将“唯一支撑”作为合成 RAG 训练数据的验收标准——在生成问题前挖掘困难负例并展示给 LLM、经验证器确认答案仅能由正例段落推出——使检索器与生成器在同一对比信号上联合训练，避免生成器靠表面合理性而非证据作答。

    

    检索增强生成（RAG）的合成训练数据通常在满足“其来源段落能够回答所生成的问题”这一条件时即被接受，而没有任何机制检查语料库中该段落的邻近段落是否也能同样好地回答该问题。当邻近段落也能回答时，检索器会被迫去区分那些同样相关的段落，而生成器则可能学会凭借表面合理性而非证据作答，这种失败只有在模型遇到真实检索器返回的近似相似样本时才会暴露出来。我们提出 ANCHOR，转而将“唯一支撑”作为数据的接受标准，要求答案只能从正例段落推导得出，而不能从其任何邻近段落推导得出。该流程在生成任何内容之前先挖掘困难负例，在 LLM 撰写问题时将它们展示给模型，并且只有在验证器确认满足该要求后才保留该实例。每个被接受的元组（q, a, d+, D-）都在同一对比信号上同时训练检索器和生成器……

    arXiv:2612.32148v1 Announce Type: new  Abstract: Synthetic training data for retrieval-augmented generation (RAG) is usually accepted once the passage it was written from answers the generated question, and nothing checks whether that passage's neighbors in the corpus answer it just as well. When they do, the retriever is pushed to separate passages that are equally relevant, and the generator can learn to answer from plausibility instead of evidence, a failure that surfaces only once it meets the near misses a real retriever returns. We introduce ANCHOR, which instead makes unique support the acceptance criterion, requiring that an answer follows from the positive passage and from none of its neighbors. The pipeline mines hard negatives before anything is generated, shows them to the LLM while it writes the question, and keeps an instance only if a validator confirms that requirement. Each accepted tuple (q, a, d+, D-) trains the retriever and the generator on the same contrast, so th
    
[^39]: 通过重要性重采样负样本将序列推荐扩展到大规模商品目录

    Scaling Sequential Recommendation to Large Catalogs via Importance-Resampled Negatives

    [https://arxiv.org/abs/2612.31943](https://arxiv.org/abs/2612.31943)

    本文提出“池化-重采样”训练方法，通过对大型候选池打分并利用重要性重采样获得困难负样本，解决了序列推荐在大规模商品目录下负样本过于简单、训练低效的问题。

    

    序列推荐系统利用用户的交互历史（如点击、浏览或购买行为）来预测用户接下来会与哪个商品进行交互。这类系统通常使用softmax进行训练，即对观测到的下一个商品与目录中的所有其他商品进行打分比较。对于包含数百万商品的大型目录，计算完整的softmax代价极高，因此这些模型通常只针对一小部分采样的负样本商品进行训练，即模型学习将其排在真实下一个商品之后的其他目录商品。然而，从固定分布中抽取的负样本通常过于简单：模型早已将它们排在目标商品之后很远的位置，而具有信息量的困难负样本（即模型将其排在接近最顶部的商品）却很少被采样到。在本文中，我们提出了“池化-重采样”训练方法：在每一步训练中，模型先对一个大型候选池进行打分（但不通过该池进行反向传播），然后使用重要性重采样从该池中采样训练负样本……

    arXiv:2612.31943v1 Announce Type: new  Abstract: Sequential recommender systems use a user's interaction history, such as clicks, views or purchases, to predict what the user will interact with next. They are commonly trained with a softmax that scores the observed next item against every other item in the catalog. For large catalogs containing millions of items, computing this full softmax is very expensive, so these models are usually trained against a small sample of negative items, i.e., other catalog items that the model learns to rank below the true next item. However, negatives drawn from a fixed distribution are usually too easy: the model already ranks them far below the target item, while informative hard negatives, which the model ranks near the top, are rarely sampled. In this paper, we present pool-and-resample training, where at each step, the model scores a large candidate pool without backpropagating through it, then samples the training negatives from that pool using i
    
[^40]: 用于安全告警分类与双向检索的表示学习

    Representation Learning for Security Alert Classification and Bidirectional Retrieval

    [https://arxiv.org/abs/2612.31849](https://arxiv.org/abs/2612.31849)

    该论文提出一种联合优化分类与对比学习的双路径模型，实现了安全告警与分析师工单之间的双向检索，显著提升了告警分诊和恶意告警分类的效果。

    

    安全运营中心（SOC）需要对端点检测与响应（EDR）系统产生的大量告警进行分诊。这些告警包含诸如命令行和进程谱系等低层级的痕迹信息，而调查过程中编写的工单则记录了分析师的推理过程和最终判定结果。我们使用97,306份SOC工单来训练模型，用于告警分类以及告警与工单之间的双向检索。通过联合优化分类和对比学习，我们的双路径模型在告警到工单的检索上达到了23.3%的Top-1准确率，而仅用分类任务训练的编码器只有3.7%。在反方向上，该模型达到了62.9%的Top-1准确率。我们还训练了一个使用检索到的工单作为证据的独立分类器，其恶意类F1值达到80.72%，PR-AUC达到0.854。在一项盲测案例研究中，三名SOC分析师对检索到的工单相关性评分为4.77分（满分5分）。

    arXiv:2612.31849v1 Announce Type: cross  Abstract: Security Operations Centers (SOCs) triage large volumes of alerts generated by endpoint detection and response (EDR) systems. These alerts contain low-level artifacts such as command lines and process lineage, while the tickets written during investigation capture the analyst's reasoning and eventual verdict. We use 97,306 SOC tickets to train models for both alert classification and bidirectional retrieval between alerts and tickets. By jointly optimizing classification and contrastive learning, our dual-path model achieves 23.3% Top-1 alert-to-ticket retrieval accuracy, compared to 3.7% for an encoder trained on classification alone. In the reverse direction, the model achieves 62.9% Top-1 accuracy. We also train a separate classifier that uses retrieved tickets as evidence, achieving a malicious-class F1 of 80.72% and a PR-AUC of 0.854. In a blind case study, three SOC analysts rated the retrieved tickets 4.77 out of 5 for relevance
    
[^41]: PocketGraph：面向高效RAG的即时知识图谱

    PocketGraph: Just-in-Time Knowledge Graphs for Efficient RAG

    [https://arxiv.org/abs/2612.31845](https://arxiv.org/abs/2612.31845)

    PocketGraph是一种无需预先构建知识图谱的轻量级GraphRAG方法，它受在线缓存启发，根据查询需求即时构建围绕中心实体的精简图谱，在支持多跳推理的同时有效控制构建、检索与问答的累积成本。

    

    图检索增强生成已成为一种强大的范式，它通过为大型语言模型提供存储在图中的关系知识来支持多跳推理。一个核心挑战是如何高效地构建这些知识图谱。大多数方法在观察到任何用户查询之前就预先构建图，为提取和存储后续查询可能永远用不到的知识而付出巨大的成本。我们提出了PocketGraph，一种轻量级的GraphRAG方法，它无需预先构建图，而是即时构建精简的图，并根据查询需求决定何时构建、使用和调整图。为此，一个受在线缓存启发的查询路由器，结合一个围绕最中心实体扩展图的简单规则，维护了高度可复用知识的紧凑记忆，并控制图构建、检索和查询回答整个过程中的累积成本。在查询流上……（原文摘要在此处截断）

    arXiv:2612.31845v1 Announce Type: new  Abstract: Graph retrieval-augmented generation (GraphRAG) has emerged as a powerful paradigm for equipping large language models with relational knowledge stored in graphs to support multi-hop reasoning. A central challenge is how to construct these knowledge graphs efficiently. Most methods build the graph upfront, before observing a single user query, incurring substantial costs to extract and store knowledge that subsequent queries may never use. We present PocketGraph, a lightweight GraphRAG method that requires no upfront graph construction and builds a lean graph on the fly, deciding when to build, use, and adapt it based on the query demand. To do so, a query router inspired by online caching, together with a simple rule that grows the graph around its most central entities, maintains a compact memory of highly reusable knowledge and controls the cumulative cost across graph construction, retrieval, and query answering. On query streams der
    
[^42]: NusaStack：开放零PyTorch主权印尼AI套件与NusaBench 1.0零泄漏基准测试

    NusaStack: An Open Zero-PyTorch Sovereign Indonesian AI Suite and NusaBench 1.0 Zero-Leakage Benchmarks

    [https://arxiv.org/abs/2612.31735](https://arxiv.org/abs/2612.31735)

    该论文提出了NusaStack v2.4——一个包含15个模型、不依赖PyTorch的开放权重印尼主权AI套件（涵盖文档OCR、语音识别与合成、隐私合规护栏及八种地方方言处理），并配套发布NusaBench 1.0零泄漏基准，系统性解决了以英语为中心的现成模型栈在印尼语生产环境中的失效问题。

    

    在企业、教育、法律、初级医疗、政府科技工程、农业和公共服务等领域的生产级印尼语AI部署中，现成的以英语为中心的模型栈由于上下文长度限制、未脱敏的国民身份标识违反印尼《个人数据保护法》（UU PDP No. 27/2022）、方言与语码转换失效、领域幻觉以及边缘端量化不稳定等问题而系统性失败。我们提出NusaStack v2.4和NusaBench 1.0，这是一个开放权重、零PyTorch依赖的15模型主权印尼AI套件，涵盖12种体裁的多模态文档OCR（NusaDoc v3.0：在n=432样本上使用独立Q4_K_M + mmproj GGUF格式，精确匹配率从3.01%提升至95.14%，字段准确率达99.52%）、语音识别与合成（NusaVoice、NusaSpeak）、符合UU-PDP的隐私护栏（TamengNusa：ONNX F1为0.9756 / 判别F1为0.9967）、八种努桑塔拉地区语言变体（NusaDialek-4B：语域准确率从11.25%提升至70.00%，严格语码转换JSON达96.74%）、8K Matryosh（摘要在此处被截断）。

    arXiv:2612.31735v1 Announce Type: cross  Abstract: Production Indonesian AI deployments across enterprises, education, law, primary care, GovTech engineering, agriculture, and public services fail systematically under off-the-shelf English-centric model stacks due to short context limits, unredacted national identifiers violating Indonesia's Personal Data Protection Law (UU PDP No. 27/2022), dialect and code-switching collapse, domain hallucination, and edge quantization instability. We present NusaStack v2.4 and NusaBench 1.0, an open-weight, zero-PyTorch 15-model sovereign Indonesian AI suite spanning 12-genre multimodal document OCR (NusaDoc v3.0: 3.01%->95.14% exact record, 99.52% field accuracy across n=432 with standalone Q4_K_M + mmproj GGUF), speech ASR/TTS (NusaVoice, NusaSpeak), UU-PDP privacy guardrails (TamengNusa: 0.9756 ONNX / 0.9967 judge F1), eight Nusantara regional varieties (NusaDialek-4B: 11.25%->70.00% register accuracy, 96.74% strict code-switch JSON), 8K Matryosh
    
[^43]: Common Crawl 中的 TDM（文本与数据挖掘）权利保留与第三方转载：一项实证研究

    TDM Rights Reservations and Third-Party Republication in Common Crawl: An Empirical Study

    [https://arxiv.org/abs/2612.31607](https://arxiv.org/abs/2612.31607)

    本研究通过三阶段文本匹配流水线实证测量发现，即使 Nature、卫报和纽约时报已依据欧盟版权法通过机器可读方式（如 robots.txt）作出 TDM 权利保留，其文章仍会经由第三方网站转载的副本进入 Common Crawl 存档，因而仍可能被用于大语言模型预训练。

    

    arXiv:2612.31607v1 Announce Type: cross 摘要：大语言模型在很大程度上是在在线网络存档 Common Crawl 中的文本上进行预训练的。根据欧盟版权法，出版商可以通过机器可读的方式对其内容作出禁止文本与数据挖掘（TDM）的权利保留声明，而 robots.txt 是欧盟《通用人工智能模型实践准则》所认可的一种重要机制。此类文件仅对提供它的主机有效，而被保留的内容是否会通过其他网站上的副本进入存档，此前尚未有人进行过测量。本研究针对 Nature（《自然》）、The Guardian（《卫报》）和 The New York Times（《纽约时报》）的 3,622 篇 2018 年之前发表的文章，在两个完整的 Common Crawl 快照中进行了检索：一个抓取于 2018 年 12 月（在任何权利保留之前），另一个抓取于 2026 年 1 月（三家出版商均已作出保留之后）。研究采用了一个三阶段流水线，结合了词序列筛选、基于嵌入的检索和字符级包含判定；超过阈值的候选段落对在人工标注验证中取得了约 0.95 的估计精确率（95% 置信区间：0.83–0.99）。（原文摘要至此处截断）

    arXiv:2612.31607v1 Announce Type: cross  Abstract: Large language models are largely pretrained on text from the online web archive: Common Crawl. Under EU copyright law, publishers may reserve their content from text and data mining by machine-readable means, and robots.txt is one prominent mechanism recognised in the EU Code of Practice for General-Purpose AI Models. Such a file applies only to the host serving it, and whether reserved content reaches the archive through copies on other websites has not been measured. For Nature, The Guardian and The New York Times, 3,622 pre-2018 articles were searched for in two complete Common Crawl snapshots, crawled in December 2018, before any reservation, and in January 2026, after all three publishers had made one. A three-stage pipeline combined word-sequence screening, embedding-based retrieval and character-level containment; candidate passage pairs above the threshold achieved an estimated precision of 0.95 (95\% CI 0.83--0.99) on a manua
    
[^44]: 策略控制向量搜索中的查询暴露与排序保真度

    Query exposure and ranking fidelity in policy-controlled vector search

    [https://arxiv.org/abs/2612.31581](https://arxiv.org/abs/2612.31581)

    本文证明访问更少的存储块并不能按比例降低方向性查询负载的峰值——理论下界远低于实际观察到的峰值，因此工作负载集中度无法量化策略控制向量搜索中的信息泄露程度。

    

    访问更少的存储块是否会按总访问量的比例降低峰值方向性查询负载？当每个查询仅拥有一个授权策略时，我们基于策略内的查询方向和所访问的最小块数，推导出该峰值的一个下界。我们在由数据集合、访问策略、编码器和随机种子构成的75个固定组合上，对穷举评分重放了检索路由。在八次探测时，该下界在所有情况下都超过了所保留的访问量比例。相对于穷举搜索，访问量的中位数比例为15.85%，下界为34.36%，而在随机放置和均衡聚类下观察到的峰值分别为81.90%和92.20%。在所有45个每个查询至少跳过一个块的情形中，两种峰值均严格超过该下界。在总访问量相同的条件下，聚类在每种情况下都保留了更多的参考标识符，并在61个情形中留下了更高的峰值。工作负载集中度并不能量化信息泄露。

    arXiv:2612.31581v1 Announce Type: new  Abstract: Does visiting fewer storage blocks reduce peak directional query load in proportion to total visits? When each query has one authorized policy, we derive a lower bound on the peak from the query directions within policies and the minimum number of blocks visited. We replayed routes on exhaustive scores in 75 fixed combinations of collection, access policy, encoder and seed. At eight probes the bound exceeded the fraction of visits retained in every case. Median fractions relative to exhaustive search were 15.85% for visits, 34.36% for the bound and 81.90% and 92.20% for observed peaks under random placement and balanced clustering, respectively. Both peaks strictly exceeded the bound in all 45 cases where every query skipped at least one block. At equal total visits, clustering retained more reference identifiers in every case and left a higher peak in 61. Workload concentration does not quantify disclosure. For a store observing exact s
    
[^45]: 推荐系统中AutoResearch的搜索预算对等性审计

    Search-Budget Parity Auditing for AutoResearch in Recommender Systems

    [https://arxiv.org/abs/2612.31572](https://arxiv.org/abs/2612.31572)

    本文提出了Tare，一种搜索预算对等审计工具，用于检测推荐系统自动化研究中提出方法与基线之间的调优投入是否公平，从而揭示那些仅靠大量搜索“买”来的虚假性能提升。

    

    AutoResearch智能体越来越多地承担起推荐系统研究的实验循环：它们实现一种方法，在验证数据上进行调优，并报告其相对基线的性能提升。这类报告只有在一条隐含前提下才可信，即基线获得了与方法同等的搜索投入。然而，这一实验循环使该前提变得脆弱：它会不断修改并重新评估所提出的方法，而每个基线通常仅以默认设置运行一次，且报告只记录提升幅度，却不记录双方背后各自的试验次数。以这种方式获得的提升可以是无数据泄漏的、测量正确的、如实报告的，因此现有的针对基准选择、数据泄漏、评估指标和事后选择等环节的审计，无法判断这些提升中有多少是靠搜索调优“买”来的。这个问题十分紧迫，因为推荐系统的实验框架已经将这类提升直接写入论文和部署决策之中。为解决这一问题，我们提出了Tare——一种预算对等审计，它会读取搜索预算……（原文摘要在此处截断）

    arXiv:2612.31572v1 Announce Type: new  Abstract: AutoResearch agents increasingly run the experimental loop of recommender-systems research: they implement a method, tune it on validation data and report its gain over baselines. Such a report is trustworthy only under a hidden premise, namely that the baselines received the same search effort as the method. The loop makes this premise fragile. It keeps editing and re-scoring the method while each baseline typically runs once at its defaults, and the report records the gain but not the number of trials behind each side. A gain obtained in this way can be leak-free, correctly measured and honestly reported, so existing audits of benchmark choice, leakage, metrics and post-hoc selection cannot tell how much of it was bought by search. The question is pressing because recommendation harnesses already feed such gains into papers and deployment decisions. To solve this problem, we present Tare, a budget-parity audit that reads the search bud
    
[^46]: 视觉文档检索的进展：架构、基准与挑战

    Advances in Visual Document Retrieval: Architectures, Benchmarks, and Challenges

    [https://arxiv.org/abs/2612.31527](https://arxiv.org/abs/2612.31527)

    本论文系统综述了视觉文档检索（VDR）这一新兴领域——通过视觉-语言模型直接嵌入文档页面图像以完全绕过OCR，梳理了从文本嵌入、LayoutLM、CLIP、Donut到Flamingo的技术演进，并分析了定义当前设计空间的三种架构方法。

    

    视觉丰富的文档（如年度报告或科学论文）不仅在文本中编码意义，还在版面布局、表格和图形中编码意义，而包含OCR（光学字符识别）的流水线无法完全提取这些信息。依赖于OCR、版面检测和文本分块的传统检索流程本质上是有损的，会丢弃或扭曲用户真正需要的视觉证据。本书章节讨论了新兴的视觉文档检索（VDR）领域，该领域通过视觉-语言模型直接嵌入文档页面图像，从而完全绕过OCR。我们追溯了从文本嵌入到版面感知模型（LayoutLM）、对比式视觉-语言对齐（CLIP）、无需OCR的文档理解（Donut）以及少样本多模态推理的发展历程。随后，我们对定义当前设计空间的三种架构方法进行了详细分析。

    arXiv:2612.31527v1 Announce Type: cross  Abstract: Visually rich documents, such as annual reports or scientific papers, encode meaning not only in text, but also in layout, tables, and figures, whose information is not completely extracted with OCR (Optical Character Recognition) inclusive pipelines. Traditional retrieval pipelines that depend on OCR, layout detection, and text chunking are inherently lossy, discarding or distorting exactly the visual evidence that users need. This book chapter discusses the emerging field of Visual Document Retrieval (VDR), which bypasses OCR entirely by embedding document page images directly through vision-language models. We trace the progression from text embeddings through layout-aware models (LayoutLM), contrastive vision-language alignment (CLIP), OCR-free document understanding (Donut), and few-shot multimodal reasoning (Flamingo). We then present a detailed analysis of three architectural approaches that define the current design space. Mult
    
[^47]: WIRE：利用外部来源的LLM通道丰富知识感知推荐系统

    WIRE: Enriching Knowledge-Aware Recommenders with an Externally Sourced LLM Channel

    [https://arxiv.org/abs/2612.31426](https://arxiv.org/abs/2612.31426)

    WIRE提出从六个公共网络服务与视觉-语言模型等外部来源获取文本和图像信息来构建LLM通道，突破了传统知识感知推荐依赖内部知识图谱且无法引入新信息的局限，并在两个GNN骨干网络上均带来性能提升。

    

    arXiv:2612.31426v1 公告类型： cross（交叉）

    arXiv:2612.31426v1 Announce Type: cross  Abstract: An LLM-derived channel is only as informative as the text it was built from. In knowledge-aware recommendation that text is usually drawn from inside the system: the item fields a dataset provides, or the triples of its own knowledge graph. Such a channel adds no fact the system did not already hold, and cannot be built at all where no graph exists.   WIRE (Web-sourced Item Representation Enrichment) assembles it from outside instead. Each catalogue item is resolved against six public Web services across the three catalogues, and a vision-language model describes the item's cover or poster, so that the channel carries content and imagery absent from the knowledge graph. It enters two GNN backbones under one protocol, one knowledge-aware and multi-view contrastive, the other knowledge-graph-free, at a point of entry treated as a variable, and every difference is judged against a noise floor measured per dataset.   Both backbones improve
    
[^48]: FaithProfile-Bench：面向推荐系统的LLM生成自然语言用户画像忠实度基准测试

    FaithProfile-Bench: Benchmarking Faithfulness in LLM-Generated Natural-Language User Profiles for Recommendation

    [https://arxiv.org/abs/2612.28814](https://arxiv.org/abs/2612.28814)

    提出FaithProfile-Bench——一个基于证据的基准，用于评估LLM生成的推荐系统用户画像的忠实度，首次区分静态描述忠实度与动态时间忠实度，并揭示现有忠实度评估器在此任务上迁移效果不佳。

    

    自然语言用户画像用于在基于大语言模型的推荐系统中总结用户的交互历史，但其质量通常仅通过下游效用进行间接评估，而未验证画像中的声明是否得到用户历史证据的支持，或是否准确捕捉了用户兴趣的演变过程。为填补这一空白，我们提出了FaithProfile-Bench，一个基于证据的画像忠实度评估基准。该基准包含由10个大语言模型在三个公开推荐数据集上生成的1,021个画像，并附带声明级别的证据标注、二元的画像级别标签，以及一个涵盖静态错误与时间扭曲的五分类体系。此外，该基准区分了“静态描述忠实度”与“动态时间忠实度”，从而支持细粒度的评估与诊断。实验表明，现有的代表性忠实度评估器在此设定下的迁移效果较差……

    arXiv:2612.28814v1 Announce Type: cross  Abstract: Natural-language user profiles summarize interaction histories in LLM-based recommender systems, but their quality is typically assessed only indirectly through downstream utility, without verifying whether profile claims are supported by user histories or accurately capture the evolution of user interests. To address this gap, we present \textbf{FaithProfile-Bench}, an evidence-grounded benchmark for evaluating profile faithfulness. It includes 1,021 profiles generated by 10 LLMs across three public recommendation datasets, along with claim-level evidence annotations, binary profile-level labels, and a five-category taxonomy covering static errors and temporal distortions. Moreover, the benchmark distinguishes \textit{static descriptive faithfulness} from \textit{dynamic temporal faithfulness}, enabling fine-grained evaluation and diagnosis. Experiments show that representative faithfulness evaluators transfer poorly to this setting, 
    
[^49]: 一段描述胜过百万次点击

    A Description is Worth a Million Clicks

    [https://arxiv.org/abs/2612.27582](https://arxiv.org/abs/2612.27582)

    仅用物品描述和用户历史评论进行零样本提示的大语言模型，其表现可与基于约一百万次交互训练的协同过滤相媲美，表明文本形式的偏好表示能够匹敌成熟的基于交互信号的推荐算法。

    

    人类偏好的表示指导着搜索、内容推荐流、广告以及大语言模型（LLM）的对齐。几十年来，这些表示都是从固定形式的信号（评分、点赞、点击）中学习得到的，围绕它们也构建了诸如协同过滤等成熟且可扩展的算法。然而，人们更自然地是用语言来表达自己的偏好，如今大语言模型使直接处理这类文本成为可能。在来自Amazon和Goodreads的六个大规模数据集上，我们将基于海量交互数据训练并深度调优的协同过滤方法，与仅通过物品描述和用户历史评论进行提示的零样本大语言模型进行对比。这个简单的文本基线可以与在大约一百万次交互上训练的协同过滤相媲美。为了探究其中原因，我们使用大语言模型将文本提炼为数千个可解释的物品特征以及每位用户对这些特征的明确偏好。这些特征能够预测……

    arXiv:2612.27582v1 Announce Type: cross  Abstract: Representations of human preferences guide search, content feeds, advertising, and large language model (LLM) alignment. For decades, these representations have been learned from fixed-form signals (ratings, likes, clicks), and mature, scalable algorithms such as collaborative filtering were built around them. Yet people express their preferences far more naturally in language. LLMs now make it possible to work with such text directly. On six large-scale datasets from Amazon and Goodreads, we compare collaborative filtering, trained and heavily tuned on abundant interaction data, against a zero-shot LLM prompted with only item descriptions and users' past reviews. This simple text baseline is competitive with collaborative filtering trained on around one million interactions. To probe why, we use LLMs to distill text into thousands of interpretable item characteristics and each user's stated preferences over them. These features predic
    
[^50]: 重新审视图协同过滤：一种传播子条件化优化视角

    Revisiting Graph Collaborative Filtering: A Propagator-Conditioned Optimization Perspective

    [https://arxiv.org/abs/2612.09108](https://arxiv.org/abs/2612.09108)

    本文从优化条件化的全新视角揭示了固定传播子对推荐偏好学习过程的影响机制，提出PCO理论框架刻画其三重效应，并据此开发了无需额外可训练参数的即插即用传播子EQUIP。

    

    固定图传播被广泛应用于图协同过滤中，但其作用主要从表征塑形的角度来理解。我们研究了一个互补的优化条件化问题：固定传播子如何影响推荐偏好学习的过程？为回答这一问题，我们提出了传播子条件化优化，将固定传播子的协同过滤形式化为基于传播子诱导排序测量的低秩半正定核学习。PCO刻画了三种效应：偏好学习之前诱导的期望排序间隔、由传播子与三元组采样器共同决定的早期逐行梯度压力，以及支配排序比较条件化的联合几何结构。基于这些洞察，我们开发了EQUIP，一种无需额外可训练参数、即插即用的传播子，它在不改变原有损失函数的情况下提升推荐性能。

    arXiv:2612.09108v1 Announce Type: new  Abstract: Fixed graph propagation is widely used in graph collaborative filtering, yet its role is primarily understood from a representation-shaping perspective. We investigate a complementary optimization-conditioning question: how does a fixed propagator affect the process through which recommendation preferences are learned? To address this question, we introduce Propagator-Conditioned Optimization (PCO), which formulates fixed-propagator collaborative filtering as low-rank positive-semidefinite kernel learning over propagator-induced ranking measurements. PCO characterizes three effects: the expected ranking margins induced before preference learning, the early row-wise gradient pressure jointly determined by the propagator and triplet sampler, and the joint geometry governing the conditioning of ranking comparisons. Guided by these insights, we develop EQUIP, a no additional trainable parameters, plug-and-play propagator that leaves the loss
    
[^51]: 选择句子，而非推理链：通过选择性反馈检索实现高效证据补全

    Select Sentences, Not Reasoning Chains: Efficient Evidence Completion via Selective Feedback Retrieval

    [https://arxiv.org/abs/2612.02064](https://arxiv.org/abs/2612.02064)

    论文提出选择性反馈检索（SFR），一种轻量级两遍框架，通过从首轮检索结果中选取关键句子并对查询向量做微小调整执行一次补充检索，高效补全多文档问答中缺失的桥接证据，避免了基于LLM的迭代搜索带来的高延迟。

    

    多文档问答需要检索出一套完整的支持文档，然而初始检索可能会返回许多相关文档，却遗漏关键的桥接性文档，导致证据集合不完整。仅仅在问题不变的情况下检索更多文档往往无法填补这一空缺，因为缺失的文档可能与问题几乎没有重叠。现有的稠密伪相关反馈（PRF）方法利用检索到的段落来优化查询，但其目标是总体相关性而非缺失的证据；而大语言模型（LLM）智能体虽能引导迭代式搜索，却会带来数秒的生成延迟。我们提出了选择性反馈检索（SFR），这是一个基于冻结编码器和文档索引的轻量级两遍框架。SFR从第一遍检索结果中选取少量信息量丰富的句子，将其与问题一起编码，并施加一个较小的查询向量调整，从而进行一次补充检索。在HotpotQA、2WikiMul……（摘要不完整）

    arXiv:2612.02064v1 Announce Type: new  Abstract: Multi-document question answering requires retrieving a complete set of supporting documents, yet initial retrieval can return many relevant documents while missing a critical bridging piece, leaving the evidence set incomplete. Simply retrieving more documents with the unchanged question rarely fills this gap, as a missing document may share little overlap with the question. Existing dense pseudo-relevance feedback (PRF) methods refine queries using retrieved passages for general relevance rather than missing evidence, whereas large language model (LLM) agents guide iterative search but incur multi-second generation latency. We propose Selective Feedback Retrieval (SFR), a lightweight two-pass framework over a frozen encoder and document index. SFR selects a few informative sentences from first-pass results, encodes them with the question, and applies a small query-vector adjustment for one supplemental search. Across HotpotQA, 2WikiMul
    
[^52]: 面向大语言模型推荐的自探索式多教师推理蒸馏

    Multi-Teacher Reasoning Distillation for LLM Recommendation with Self-Exploration

    [https://arxiv.org/abs/2611.02457](https://arxiv.org/abs/2611.02457)

    提出MUSE自适应推理蒸馏框架，利用多教师LLM构建多样化推理池，结合学生自我探索与效用引导选择，突破单一教师知识上限，同时优化推理生成与利用以提升推荐效果。

    

    推理增强的推荐系统（RecSys）通过在历史交互之上生成推理轨迹再进行推荐，从而增强用户偏好建模。知识蒸馏为将这种推理能力从强大的大语言模型迁移到轻量级推荐系统提供了实用的范式。然而，现有方法通常依赖单一固定教师，受限于教师知识的天花板，并且不加区分地蒸馏教师生成的轨迹，而不评估其对下游推荐的实际效用。为解决这些局限，我们提出了MUSE（多教师效用引导选择与自我探索），这是一个自适应推理蒸馏框架，能够同时改进推理生成与推理利用。MUSE首先利用多个教师LLM构建多样化的推理池，并通过学生自我探索对其进行逐步增强。

    arXiv:2611.02457v2 Announce Type: replace-cross  Abstract: Reasoning-augmented recommender systems (RecSys) enhance user preference modeling by generating reasoning trajectories over historical interactions before making recommendations. Knowledge distillation provides a practical paradigm for transferring such reasoning capabilities from powerful large language models to lightweight RecSys. However, existing methods typically rely on a single fixed teacher, remain constrained by the teacher knowledge ceiling, and indiscriminately distill teacher-generated trajectories without assessing their actual utility for downstream recommendation. To address these limitations, we propose MUSE (Multi-Teacher Utility-guided Selection with Self-Exploration), an adaptive reasoning distillation framework that jointly improves reasoning generation and reasoning utilization. MUSE first constructs a diverse reasoning pool using multiple teacher LLMs and progressively augments it via student self-explora
    
[^53]: 超越OCR噪声的阅读：面向立法档案的鲁棒跨语言检索增强生成

    Reading Beyond OCR Noise: Robust Cross-Lingual RAG for Legislative Archives

    [https://arxiv.org/abs/2610.35240](https://arxiv.org/abs/2610.35240)

    本文提出一个将视觉版面分割、多文字OCR与代理式RAG相结合的端到端框架，通过迭代代理循环绕过OCR噪声与版面歧义，在20万页的印度旁遮普邦立法议会历史档案上实现了优于纯文本基线的鲁棒跨语言信息检索。

    

    印度的历史公共档案带来了严峻的计算机视觉与文档图像分析挑战：数十年的议会记录仅以退化的多栏扫描页面形式保存，其特点是混合文字、复杂版面和密集的视觉噪声，其中OCR失败是信息检索的首要障碍。我们提出了一个端到端框架，将基于视觉的版面分割和多文字OCR与代理式检索增强生成（RAG）管道相结合。我们的方法专门研究视觉退化和版面碎片化如何传播为文本提取错误，并利用迭代式代理循环在生成答案之前绕过OCR噪声和版面歧义。在20万页的旁遮普邦立法议会（Punjab Vidhan Sabha）档案上的评估表明，我们的系统能够鲁棒地处理历史文档退化问题，性能优于标准的纯文本基线方法。

    arXiv:2610.35240v1 Announce Type: cross  Abstract: India's historical public archives present severe computer vision and document image analysis challenges: decades of parliamentary records survive only as degraded, multi-column scanned pages featuring mixed scripts, complex layouts, and dense visual noise where OCR failure is the primary obstacle to information retrieval. We present an end-to-end framework that couples vision-based layout segmentation and multi-script OCR with an agentic retrieval-augmented generation (RAG) pipeline. Our approach specifically addresses how visual degradation and layout fragmentation propagate into text extraction errors, using an iterative agentic loop to navigate around OCR noise and layout ambiguities before generating answers. Evaluated on the 200,000-page Punjab Vidhan Sabha archive, our system demonstrates robust handling of historical document degradation, outperforming standard text-only baselines.
    
[^54]: MICE很高兴见到你：从仅用于重排序到端到端检索

    MICE to Meet You: From Re-ranking Only to End-to-End Retrieval

    [https://arxiv.org/abs/2610.31932](https://arxiv.org/abs/2610.31932)

    本文提出MICE-P，首个基于MICE架构的端到端检索管线，通过PLAID索引上下文化的文档token表示，解决了MICE缺乏实用文档表示存储方案的局限，从而将MICE从仅能用于重排序扩展到完整的检索流程。

    

    晚期交互模型通过允许预先计算文档表示并对其进行高效索引，为神经检索提供了最先进的效率与效果权衡。然而，其相对简单的交互机制（通常是MaxSim）使得其效果 compared to 交叉编码器有所受限。MICE是近期提出的一种重排序架构，旨在通过富有表现力的基于Transformer的评分获得类似交叉编码器的效果，同时借助文档侧预计算来降低推理时的计算开销。然而，此前并未探索出存储这些文档表示的实用方法。本文针对这一局限，提出了MICE-P——首个基于MICE的端到端检索管线，该管线基于PLAID对上下文化的文档token表示进行索引。我们通过使用Ettin Family在匹配的实验条件下训练可比模型，对MICE、ColBERT与交叉编码器进行了受控比较……

    arXiv:2610.31932v1 Announce Type: new  Abstract: Late-interaction models offer state-of-the-art efficiency-effectiveness trade-offs for neural retrieval by enabling document representations to be pre-computed and efficiently indexed. Yet, their relatively simple interaction mechanisms, typically MaxSim, can limit their effectiveness compared to cross-encoders. MICE, a recently introduced re-ranking architecture, aims to combine cross-encoder-like effectiveness through expressive transformer-based scoring with reduced inference-time computation through document-side pre-computation. However, no practical way to store these document representations was explored. We address this limitation here and introduce MICE-P, the first end-to-end retrieval pipeline with MICE, based on PLAID to index the contextualized document token representations. We conduct a controlled comparison of MICE, ColBERT and cross-encoders by training comparable models using the Ettin Family under matched experimental 
    
[^55]: DuoLM：基于语言模型的快速高效个性化推荐

    DuoLM: Fast and Effective Personalized Recommendation with Language Models

    [https://arxiv.org/abs/2610.24481](https://arxiv.org/abs/2610.24481)

    DuoLM框架通过编码器LLM离线学习紧凑物品表示、个性化排序器LLM融合用户历史与反馈，并借助虚拟token ID、共享历史计算和CUDA Graph重放等运行时加速技术，实现了与专家教师模型相当的推荐质量，同时大幅提升服务吞吐量。

    

    语言模型能够基于丰富的物品内容、用户历史和反馈进行个性化推荐。然而，使用全文输入评估大量候选物品会带来巨大的在线计算开销，并限制服务吞吐量。我们提出了DuoLM，一个快速且有效的个性化推荐框架，它将紧凑的推荐模型与高效的推理运行时相结合。其中，编码器LLM学习紧凑的物品表示以供离线复用，而个性化排序器LLM则将这些表示与用户历史和反馈相结合来完成推荐。我们通过推荐监督和教师蒸馏对两个模型进行端到端训练。运行时系统还通过用于嵌入访问的虚拟token ID、共享历史计算和CUDA Graph重放进一步加速推理。基准测试结果表明，我们的框架实现了与专家教师模型相当的推荐质量。在单个H100上，它可以提供（摘要在此处截断）

    arXiv:2610.24481v2 Announce Type: replace  Abstract: Language models can make personalized recommendations from rich item content, user history, and feedback. However, evaluating many candidates with full-text inputs incurs substantial online computation and limits serving throughput. We introduce DuoLM, a framework for fast and effective personalized recommendation that integrates a compact recommendation model with an efficient serving runtime. An encoder LLM learns compact item representations for offline reuse, while a personalized ranker LLM combines them with user history and feedback for recommendation. We train both models end to end with recommendation supervision and teacher distillation. The runtime further accelerates inference through virtual token IDs for embedding access, shared history computation, and CUDA Graph replay. Benchmark results show that our framework achieves recommendation quality comparable to that of the expert teacher model. On a single H100, it delivers
    
[^56]: ReMem：重新思考长上下文推荐智能体中的感知与记忆

    ReMem: Rethinking Perception and Memory in Long-Context Recommendation Agents

    [https://arxiv.org/abs/2609.37311](https://arxiv.org/abs/2609.37311)

    ReMem提出了一种结合基于OCR的多模态感知与随时间演化动态记忆的推荐智能体框架，通过截图而非原始HTML来观察商品页面，实现更拟人化、平台无关的感知，并缓解长上下文推理低效的问题。

    

    近期的推荐智能体通过将推荐转变为一种主动的、用户侧的范式，提供了颇具前景的替代方案，其中生成式智能体能够自主感知外部平台、推理用户偏好并执行决策。然而，现有的推荐智能体仍存在两个关键局限：其一，基于嘈杂且异构的商品页面导致的脆弱的商品感知；其二，对冗长用户历史和多步交互轨迹进行低效的长上下文推理。为应对这些挑战，我们提出了一种新颖的推荐智能体框架，称为ReMem，它将基于OCR的多模态感知与随时间演化的动态记忆相结合。ReMem不再解析原始HTML，而是通过截图观察商品页面，并借助OCR工具提取结构化的多模态信息，从而实现更拟人化且与平台无关的感知机制。为支持长程偏好建模，ReMem进一步引入了……

    arXiv:2609.37311v1 Announce Type: new  Abstract: Recent Recommendation Agents (RecAgents) offer a promising alternative by shifting recommendation to an active, user-side paradigm, where generative agents autonomously perceive external platforms, reason over user preferences, and execute decisions. However, existing RecAgents still suffer from two critical limitations: brittle item perception based on noisy and heterogeneous item pages, and inefficient long-context reasoning over extended user histories and multi-step interaction traces. To address these challenges, we propose a novel recommendation agent framework, termed as ReMem, that combines OCR-based multimodal perception with time-evolving dynamic memory. Instead of parsing raw HTML, ReMem observes item pages through screenshots and extracts structured multimodal information via an OCR tool, enabling a more humanoid and platform-agnostic perception mechanism. To support long-horizon preference modeling, ReMem further introduces 
    
[^57]: 基于轨迹预算与选择性精炼的Text2Cypher自适应测试时推理

    Adaptive Test-Time Inference for Text2Cypher with Trace Budgeting and Selective Refinement

    [https://arxiv.org/abs/2609.02324](https://arxiv.org/abs/2609.02324)

    本文提出针对Text2Cypher的自适应测试时推理方法，通过基于问题难度动态调整候选生成预算的自适应轨迹预算和仅在有益时才执行纠正的选择性执行引导精炼两种策略，在Gemma-2-9B和Qwen-2.5-7B上将平均生成预算减少30.7%，在降低计算开销的同时提升查询生成的可靠性。

    

    大语言模型已经为结构化数据库实现了自然语言接口，但生成的查询仍可能包含语法错误、违反数据库模式，或在执行时失败。测试时推理策略无需额外训练即可提高生成可靠性，但现有方法通常使用固定的推理预算和统一的精炼策略，导致对不同复杂度的问题进行了不必要的计算。在这项工作中，我们研究了Text2Cypher的自适应测试时推理，并引入了两种策略：自适应轨迹预算，根据问题难度动态调整候选生成预算；以及选择性执行引导精炼，仅在预期额外推理有益时才应用纠正。在Gemma-2-9B和Qwen-2.5-7B上的实验表明，自适应轨迹预算将平均生成预算减少了30.7%，并将墙钟时间（摘要原文在此处截断）

    arXiv:2609.02324v1 Announce Type: new  Abstract: Large language models have enabled natural language interfaces for structured databases, but generated queries may still contain syntactic errors, violate database schemas, or fail during execution. Test-time inference strategies improve generation reliability without additional training, but existing approaches often use fixed inference budgets and uniform refinement strategies, leading to unnecessary computation across questions with different complexity levels. In this work, we investigate adaptive test-time inference for Text2Cypher and introduce two strategies: adaptive trace budgeting, which dynamically adjusts the candidate generation budget based on question difficulty, and selective execution-guided refinement, which applies correction only when additional inference is expected to be beneficial. Experiments on Gemma-2-9B and Qwen-2.5-7B show that adaptive trace budgeting reduces the average generation budget by 30.7% and wall-cl
    
[^58]: 基于谱分解的偏好流匹配用于微视频推荐

    Preference Flow Matching with Spectral Factorization for Micro-video Recommendation

    [https://arxiv.org/abs/2608.26579](https://arxiv.org/abs/2608.26579)

    PrismRec通过谱分解将视频帧分离为静态和动态因子，并利用偏好流匹配生成过程，从而更精准地捕捉微视频推荐中的用户偏好。

    

    微视频推荐旨在从历史交互和多模态视频内容中推断用户偏好，从而识别下一个感兴趣的视频。然而，现有方法将帧序列压缩为单一的整体表示，纠缠了共同塑造用户偏好的稳定视觉语义和动态演变特征。同时，基于扩散和流匹配的推荐器仅以粗略的行为上下文为条件来生成过程，将内部时间结构排除在偏好形成之外。因此，我们提出了PrismRec，一个用于微视频推荐的基于谱分解的偏好流匹配框架。类似于棱镜将白光分散为其组成光谱，PrismRec设计了谱语义分解（SSF），通过先验引导的可学习频率从帧级表示中推导出互补的静态语义和动态因子。

    arXiv:2608.26579v1 Announce Type: new  Abstract: Micro-video recommendation aims to infer user preferences from historical interactions and multimodal video content, thereby identifying the next video of interest. However, prevailing methods compress frame sequences into a single holistic representation, entangling the stable visual semantics and the evolving dynamics that jointly shape user preferences. Meanwhile, diffusion- and flow matching-based recommenders condition their generation process solely on coarse behavioral context, leaving its internal temporal structure outside preference formation. We therefore propose PrismRec, a Preference Flow Matching framework with Spectral Factorization for Micro-video Recommendation. Analogous to a prism that disperses white light into its constituent spectrum, PrismRec devises Spectral Semantic Factorization (SSF) to derive complementary static semantic and dynamic factors from frame-level representations via a prior-guided learnable frequen
    
[^59]: 基于大语言模型增强的多图学习与对比对齐的兴趣点推荐

    POI Recommendation with LLM-Augmented Multi-Graph Learning and Contrastive Alignment

    [https://arxiv.org/abs/2608.16407](https://arxiv.org/abs/2608.16407)

    本文提出LLM-MGCL，通过结合语义和地理信息的多图学习与对比对齐，有效解决了POI推荐中的冷启动问题。

    

    摘要：基于图神经网络的兴趣点（POI）推荐模型通过在用户-物品交互上传播协同信号实现强性能，但它们在冷启动问题上表现不佳，即交互很少或没有交互的物品无法被有效表示。在本文中，我们提出了大语言模型增强的多图对比学习（LLM-MGCL），这是一种多图神经网络，利用物品的语义和空间信息，通过两个辅助物品-物品图扩展LightGCN骨干网络：一个是由大语言模型生成的图片摘要和关键词的句子嵌入构建的语义图，另一个是根据商业地点之间的哈弗辛距离推导出的地理图。物品嵌入在所有三个图上并行传播，通过加性融合，并通过双向InfoNCE对比目标跨视图对齐，连接同一物品的行为、语义和空间表示。

    arXiv:2608.16407v1 Announce Type: cross  Abstract: Point-of-interest (POI) recommendation models based on graph neural networks achieve strong performance by propagating collaborative signals over user-item interactions, yet they struggle with the cold-start problem, where items with few or no interactions are not represented. In this paper, we propose LLM-augmented Multi-Graph Contrastive Learning (LLM-MGCL), a multi-graph neural network that uses semantic and spatial information about items to extend the LightGCN backbone with two auxiliary item-item graphs: a semantic graph constructed from sentence embeddings of LLM-generated photo summaries and keywords, and a geographic graph derived from Haversine distances between business locations. Item embeddings are propagated over all three graphs in parallel, fused additively, and aligned across views through a bidirectional InfoNCE contrastive objective that connects behavioral, semantic, and spatial representations of the same items. Ex
    
[^60]: LRanker：通过测试时扩展将大语言模型排序扩展到数百万候选

    LRanker: Scaling LLM Ranking to Millions of Candidates with Test-Time Scaling

    [https://arxiv.org/abs/2605.27810](https://arxiv.org/abs/2605.27810)

    LRanker通过K-means候选聚合编码器与基于图的测试时扩展机制，将LLM排序高效扩展至数百万候选规模并提升排序质量。

    

    大语言模型（LLM）为排序任务提供了强大的语义表示能力，但当候选池包含数百万个项目时，在有限的上下文中处理候选文本、并反复调用LLM进行候选级别的比较，其代价可能十分高昂。我们提出了LRanker，一个通过测试时扩展将LLM排序扩展到数百万候选的框架。该框架结合了两个互补的组件：候选聚合编码器利用K-means聚类对候选嵌入进行离线汇总，并以紧凑的全局候选信息作为条件来引导LLM；随后排序通过缓存候选嵌入的内积分数来完成。基于图的测试时扩展机制将额外的推理计算分配给以分区为条件的查询嵌入，并对它们的排序分数进行集成。这将处理大规模候选池的评分能力与利用额外测试时计算提升排序质量分离开来。

    arXiv:2605.27810v2 Announce Type: replace  Abstract: Large language models (LLMs) offer strong semantic representations for ranking, but processing candidate texts within limited contexts and repeatedly invoking an LLM for candidate-level comparisons can be costly when candidate pools contain millions of items. We propose LRanker, a framework for scaling LLM ranking to millions of candidates with test-time scaling. The framework combines two complementary components. A candidate aggregation encoder summarizes offline candidate embeddings using K-means clustering and conditions the LLM on compact global candidate information; ranking then uses inner-product scores with cached candidate embeddings. A graph-based test-time scaling mechanism allocates additional inference computation to partition-conditioned query embeddings and ensembles their ranking scores. This separates the ability to score large candidate pools from the use of additional test-time computation to improve ranking quali
    
[^61]: Search-E1：自蒸馏驱动搜索增强推理的自我进化

    Search-E1: Self-Distillation Drives Self-Evolution in Search-Augmented Reasoning

    [https://arxiv.org/abs/2605.22511](https://arxiv.org/abs/2605.22511)

    Search-E1提出一个简单的自我进化框架，通过交替使用GRPO与在策略自蒸馏，将策略自身成功轨迹的搜索骨架作为特权上下文进行对齐，使搜索增强推理智能体无需外部教师即可从自身成功经验中持续自我改进。

    

    基于结果的强化学习为训练搜索增强推理智能体提供了一种简单而有效的方案。近期研究通过更强的外部教师模型、辅助的过程监督、专门的奖励塑形以及日益复杂的训练流程来寻求进一步改进。这引出了一个自然的问题：智能体能否通过从自身的成功经验中学习而持续改进？我们提出了Search-E1，一个简单的自我进化框架，它在原始GRPO与在策略自蒸馏（OPSD）之间交替进行。在每轮GRPO之后，Search-E1从策略自身生成的同类轨迹中进行挖掘，并将一条高效成功轨迹的搜索骨架——即它所发出的查询序列——作为特权上下文呈现出来。随后，通过token级别的前向KL散度目标，将标准推理上下文下的策略与该特权上下文下策略自身的分布进行对齐。通过这种方式，策略……（原文摘要在此处截断）

    arXiv:2605.22511v3 Announce Type: replace  Abstract: Outcome based reinforcement learning provides a simple and effective recipe for training search augmented reasoning agents. Recent work seeks further improvements through stronger external teachers, auxiliary process supervision, specialized reward shaping, and increasingly elaborate training pipelines. This raises a natural question: can agents continue improving by learning from their own successful experience? We present Search-E1, a simple self evolution framework that alternates vanilla GRPO with on policy self distillation (OPSD). After each GRPO round, Search-E1 mines sibling trajectories generated by the policy itself and exposes the search skeleton of an efficient successful trajectory, that is, the sequence of queries it issued, as privileged context. A token level forward KL objective then aligns the policy under its standard inference context with its own distribution under this privileged context. In this way, the policy
    
[^62]: SD-Search：面向搜索增强推理的在线策略后见之明自蒸馏方法

    SD-Search: On-Policy Hindsight Self-Distillation for Search-Augmented Reasoning

    [https://arxiv.org/abs/2605.18299](https://arxiv.org/abs/2605.18299)

    SD-Search 通过在线策略后见之明自蒸馏，让单一模型同时扮演仅见当前上下文的学生与利用后见信息指导的教师，从策略自身生成步骤级监督信号，无需外部教师模型或额外标注即可改善搜索增强推理中的查询信用分配。

    

    搜索增强推理智能体将内部推理与对外部检索器的调用交织进行，其性能取决于所发出的每个查询的质量。然而，在基于结果奖励的强化学习下，一次 rollout 中的每个搜索决策都共享同一条轨迹级奖励，导致单个查询无法获得步骤级的信用分配。近期的过程监督方法试图通过从策略外部获取步骤级信号来弥补这一缺口，但它们要么依赖一个规模大得多的教师模型，要么依赖由更强外部系统生成的子问题标注。与之相反，我们提出 SD-Search，它通过在线策略的后见之明自蒸馏从策略自身获得步骤级监督，既不需要外部教师，也不需要额外标注。在 SD-Search 中，同一个模型扮演两种仅在条件信息上不同的角色：一个只能看到推理时可用上下文的学生，以及一个能利用后见之明信息为搜索步骤提供指导的教师。

    arXiv:2605.18299v2 Announce Type: replace  Abstract: Search-augmented reasoning agents interleave internal reasoning with calls to an external retriever, and their performance relies on the quality of each issued query. However, under outcome-reward reinforcement learning, every search decision in a rollout shares the same trajectory-level reward, leaving individual queries without step-specific credit. Recent process-supervision approaches address this gap by drawing step-level signals from outside the policy, relying either on a much larger teacher model, or on sub-question annotations produced by a stronger external system. In contrast, we propose SD-Search, which derives step-level supervision from the policy itself through on-policy hindsight self-distillation, requiring neither an external teacher nor additional annotations. In SD-Search, a single model plays two roles that differ only in conditioning: a student that sees only the context available at inference time, and a teache
    
[^63]: DynamicPO：面向推荐的动态偏好优化

    DynamicPO: Dynamic Preference Optimization for Recommendation

    [https://arxiv.org/abs/2605.00327](https://arxiv.org/abs/2605.00327)

    该论文提出DynamicPO方法，揭示并解决了基于LLM推荐系统中DPO的“偏好优化坍塌”现象——即易区分负样本主导梯度导致边界关键信号被抑制，使增加负样本反而降低推荐性能。

    

    在基于大语言模型（LLM）的推荐系统中，直接偏好优化（DPO）能够有效地将推荐与用户偏好对齐，这需要采用多负样本目标函数，以利用丰富的隐式反馈负样本并锐化偏好边界。然而，我们的实证分析揭示了一个反直觉的现象——偏好优化坍塌，即尽管训练损失持续下降，增加负样本数量反而可能导致性能退化。我们进一步从理论上证明，这种坍塌源于梯度抑制，其原因是易于区分的负样本主导了真正定义用户偏好边界的边界关键负样本。因此，与边界相关的信号得不到充分优化，削弱了模型的决策边界。基于这些观察，我们提出了DynamicPO（动态偏好优化），一种……（摘要在此处截断）

    arXiv:2605.00327v5 Announce Type: replace-cross  Abstract: In large language model (LLM)-based recommendation systems, direct preference optimization (DPO) effectively aligns recommendations with user preferences, requiring multi-negative objective functions to leverage abundant implicit-feedback negatives and sharpen preference boundaries. However, our empirical analyses reveal a counterintuitive phenomenon, preference optimization collapse, where increasing the number of negative samples can lead to performance degradation despite a continuously decreasing training loss. We further theoretically demonstrate that this collapse arises from gradient suppression, caused by the dominance of easily discriminable negatives over boundary-critical negatives that truly define user preference boundaries. As a result, boundary-relevant signals are under-optimized, weakening the model's decision boundary. Motivated by these observations, we propose DynamicPO (Dynamic Preference Optimization), a l
    
[^64]: CARD：面向生成式推荐的视觉语义单元非均匀量化

    CARD: Non-Uniform Quantization of Visual Semantic Unit for Generative Recommendation

    [https://arxiv.org/abs/2604.26427](https://arxiv.org/abs/2604.26427)

    提出CARD框架，通过视觉语义单元在编码前统一文本、视觉和协同信号，并采用非均匀量化解决生成式推荐中异构融合监督不足与码字不平衡两大关键问题。

    

    生成式推荐框架通常将物品表示为离散的语义ID（SIDs）。尽管现有研究试图通过引入多模态内容、协同信号或更先进的量化技术来增强SID的构建，但学习高质量的SIDs仍面临两个关键挑战：（1）两阶段生成式推荐范式（SID构建和自回归生成）为异构融合提供的监督不足，阻碍了高质量SIDs的学习；（2）非均匀的嵌入导致码字不平衡和生成偏差。为应对这些挑战，我们提出了一种新颖的生成式推荐框架，称为CARD。CARD引入了一种视觉语义单元，在编码之前将文本、视觉和协同信号统一为结构化的视觉表示，实现整体语义建模并有效缓解语义鸿沟，从而重新……（摘要至此截断）

    arXiv:2604.26427v2 Announce Type: replace  Abstract: Generative recommendation frameworks typically represent items as discrete Semantic IDs (SIDs). While existing studies have sought to enhance SID construction by incorporating multimodal content, collaborative signals, or more advanced quantization techniques, learning high-quality SIDs still faces two key challenges: (1) The two-stage generative recommendation paradigm (SID construction and autoregressive generation) provides insufficient supervision for heterogeneous fusion, which hinders learning high-quality SIDs, and (2) non-uniform embeddings lead to codeword imbalance and generation bias. To address these challenges, we propose a novel generative recommendation framework, called CARD. CARD introduces a visual semantic unit that unifies textual, visual, and collaborative signals into a structured visual representation prior to encoding, enabling holistic semantic modeling and effectively alleviating the semantic gap, thereby re
    
[^65]: IG-Search：用于搜索增强推理的步骤级信息增益奖励

    IG-Search: Step-Level Information Gain Rewards for Search-Augmented Reasoning

    [https://arxiv.org/abs/2604.15148](https://arxiv.org/abs/2604.15148)

    该论文提出 IG-Search 强化学习框架，通过基于信息增益的步骤级奖励来衡量每次搜索查询的有效性，并借助逐 token 优势调制实现细粒度的步骤级信用分配，从而改进搜索增强推理。

    

    强化学习已成为训练大型语言模型执行搜索增强推理的有效范式。然而，现有方法依赖于轨迹级奖励，无法在 rollout 组内区分精确的搜索查询与模糊或冗余的搜索查询，并且当所有采样轨迹都失败时，梯度信号会坍缩到接近零。在本文中，我们提出了 IG-Search，这是一个引入基于信息增益的步骤级奖励的强化学习框架。对于每个搜索步骤，信息增益衡量检索到的文档相对于随机文档的反事实基线，能在多大程度上提高模型对标准答案的置信度，从而反映底层搜索查询的有效性。该信号通过 GRPO 中逐 token 的优势调制反馈到相应的搜索查询 token 上，实现了 rollout 内细粒度的步骤级信用分配。

    arXiv:2604.15148v2 Announce Type: replace  Abstract: Reinforcement learning has emerged as an effective paradigm for training large language models to perform search-augmented reasoning. However, existing approaches rely on trajectory-level rewards that cannot distinguish precise search queries from vague or redundant ones within a rollout group, and collapse to a near-zero gradient signal whenever every sampled trajectory fails. In this paper, we propose IG-Search, a reinforcement learning framework that introduces a step-level reward based on Information Gain (IG). For each search step, IG measures how much the retrieved documents improve the model's confidence in the gold answer relative to a counterfactual baseline of random documents, thereby reflecting the effectiveness of the underlying search query. This signal is fed back to the corresponding search-query tokens via per-token advantage modulation in GRPO, enabling fine-grained, step-level credit assignment within a rollout. Un
    

