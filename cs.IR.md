# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Learning What to Keep: Online Semantic Retention for Long-Horizon LLM Contexts](https://arxiv.org/abs/2612.48925) | 提出SAVOR策略，通过联合评估所有候选驱逐方案并利用对话结束后的后见之明产生成对监督信号，为长时程LLM智能体在线决定保留哪些记忆，在三个基准上显著优于任何固定启发式规则。 |
| [^2] | [Reproducing Three Knowledge Tracing Models](https://arxiv.org/abs/2612.48888) | 本文通过复现KeenKT、FINER和DenoiseKT三个知识追踪模型，揭示了答案信息经由网络路径、预计算查找表和兄弟行评分三条途径泄漏到自身预测中，从而虚增离线AUC的问题。 |
| [^3] | [FrontierScholar: Mapping Scientific Progress to Navigate Research Frontiers](https://arxiv.org/abs/2612.48820) | FrontierScholar通过将文献构建为层次化知识维基，使AI科研智能体从以论文为中心的检索转向以知识为中心的探索，显著提升了论文检索召回率、引用覆盖率和研究构思的新颖性。 |
| [^4] | [Rethinking Visual Document Retrieval with Agentic Search using Learned Sparse Representations](https://arxiv.org/abs/2612.48794) | 该论文将基于BM25的文本搜索智能体Piika扩展至学习型稀疏表示的倒排索引上以检索页面图像并进行细粒度裁剪检查，证明了学习型稀疏检索足以支持视觉文档的智能体搜索，其效果可与单次密集检索基线相当甚至更优。 |
| [^5] | [Simeron Recall pairs dual-plane retrieval with encrypted and one-bit memory](https://arxiv.org/abs/2612.48768) | 该论文提出 Simeron Recall 检索系统，通过将查询路由与负载存储分离，并利用 Bussgang 符号量化技术，证明了在固定字节预算下更宽的二进制权重库能够超越更高精度的存储方案。 |
| [^6] | [RoboDB: Retrieval-Augmented Robot In-Context Learning from Internet Demonstrations](https://arxiv.org/abs/2612.48582) | 本文提出了Robot RAG方法并构建了RoboDB数据库，通过从互联网规模（超过11K数据集）的机器人数据中检索并筛选相关经验，使通用前沿模型无需针对性训练即可在复杂机器人任务上受益于其他机器人的演示。 |
| [^7] | [From Pretrained LLMs to Industrial Generative Retrieval: Adaptation, Personalization, and Efficiency](https://arxiv.org/abs/2612.48404) | 提出统一的大语言模型框架KAD，通过WideTuning扩展前馈网络并结合多任务持续预训练与检索监督微调，使预训练大语言模型适配工业生成式检索，在尽量保持通用能力的前提下实现语义标识符对接、领域知识获取、个性化检索与高吞吐候选生成。 |
| [^8] | [CMR: Content-Anchored Selective Memory Retrieval for Long-Sequence Recommendation](https://arxiv.org/abs/2612.48366) | 提出CMR方法，通过受控比较组织读取过程，并将最具选择性的检索锚定在离线构建且冻结的内容键上，使序列推荐在有限读取预算下高效利用长交互历史，并能迁移至新的商品目录。 |
| [^9] | [Replacing Serial Denoising with Parallel Mixtures for Generative Recommendation](https://arxiv.org/abs/2612.48268) | 提出SwiftDiff单次扩散框架，通过用户条件下的并行混合预测（JUMP）替代串行多步去噪，在仅需一次主干网络评估的情况下实现高效的全目录推荐打分。 |
| [^10] | [Choosing Pseudonym Scope for Text Deduplication](https://arxiv.org/abs/2612.47996) | 该研究量化了假名化对法院判决书文本去重的影响，发现文档特定假名会严重阻碍副本检测，建议在原始文本可用时先匹配去重再做假名替换，若仅有假名化文本则须同时报告副本恢复率与判决书丢失情况。 |
| [^11] | [SparseMem: LLM-Free Sparse Retrieval for Long-Term Conversational Agent Memory](https://arxiv.org/abs/2612.47959) | 提出SparseMem，通过共享的可学习稀疏表示在无需调用大语言模型的情况下同时构建对话记忆中的语义与结构信息，以低成本实现对长程和局部关系证据的高效检索。 |
| [^12] | [Query Expansion with Knowledge Graphs via Activation Steering in Dense Retrievers](https://arxiv.org/abs/2612.47634) | 提出KG-Steer，一种无需训练的方法，利用激活引导技术将知识图谱知识注入稠密检索器内部的查询表示中，从而避免传统查询扩展中附加文本导致的查询漂移问题。 |
| [^13] | [Reason2Vec: Dense Retrievers Can Teach Themselves with LLM Reasoning](https://arxiv.org/abs/2612.47471) | Reason2Vec将LLM生成的查询推理文本作为特权信息，训练稠密检索器的单一查询向量在测试时无需调用LLM即可重现推理排序效果，在BRIGHT上超越现有最佳无LLM检索器6.2分。 |
| [^14] | [ATLAS - Actionable Topic Learning At Scale: Distilling LLM Expertise into Actionable Insights](https://arxiv.org/abs/2612.47363) | ATLAS系统将无监督聚类与迭代式LLM引导的细化相结合，并将结果蒸馏为紧凑的T5分类器，使标签准确率相比无监督基线提升17.7个百分点，同时推理成本降低71-213倍。 |
| [^15] | [DriftSID-Bench: Measuring Semantic-ID Codebook Drift, Head-vs-Cold Trade-Offs, and Serving Physics in Generative Recommendation](https://arxiv.org/abs/2612.42339) | 该论文提出DriftSID-Bench——首个严格因果的开源生成式推荐基准，通过在评估窗口前冻结SID分词器消除了现有离线评估中的未来数据泄露问题，从而能够真实量化语义ID码本漂移、头部与冷启动权衡及线上服务特性。 |
| [^16] | [GR-MARC: Group-Robust Multi-Attribution Reward Calibration for Long-Term User Retention in Short-Video Recommendation](https://arxiv.org/abs/2612.41843) | 该论文提出GR-MARC统一框架，通过群组鲁棒的多归因奖励校准来处理不同用户群体多样化的长期留存归因路径，并平衡延迟反馈标签的完整性与实时反馈的响应性，从而优化短视频推荐中的长期用户留存。 |
| [^17] | [Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning](https://arxiv.org/abs/2612.05414) | Ontology-RAG提出了一种零LLM索引调用、基于主体-文档本体与接收者类型化VirtualSet遍历的多跳检索架构，在不牺牲精度的情况下大幅降低索引成本，并将三个多跳问答基准上的黄金链连通性提升至最高88.9%。 |
| [^18] | [GovernRAG: Governance of Retrieval and Response Generation](https://arxiv.org/abs/2612.02208) | 提出了 GovernRAG 治理层，通过知识范围契约和接地契约，在源文档与派生索引发生变化时保持 RAG 系统人工部署审批的范围约束，确保检索与响应生成始终处于受控状态。 |
| [^19] | [MIPR: A Benchmark for Reasoning-Intensive Multimodal Intent-to-Product Retrieval with Multi-Category Solutions](https://arxiv.org/abs/2611.22509) | 该论文提出了 MIPR 基准，首个针对需要推理、且一个意图可由多类别商品满足的多模态意图到商品检索任务，包含 3,522 条查询和 30,731 个商品，实验显示现有最优模型与理想上限仍有较大差距，凸显了该任务的挑战性。 |
| [^20] | [Anonymous in Name Only: A Critical Review and a Reidentification Exercise on the European Commission's Anonymization Measures for Google Search Data under Article 6(11) of the DMA](https://arxiv.org/abs/2611.17012) | 本文批判性地审查了欧盟委员会依据《数字市场法》第6(11)条为谷歌搜索数据共享所制定的匿名化措施，指出其存在重大概念缺陷，并通过在真实数据上的低成本重识别实验证明该方法不应成为监管基准。 |
| [^21] | [The Delayed Countdown Method for Validating Review-Oriented AI Workflows in eDiscovery](https://arxiv.org/abs/2610.31311) | 本文提出延迟倒计时方法，为电子取证中审查导向型AI工作流的有效性验证提供了一种简单实用、易于集成、兼容任意停止规则并能给出有效置信区间的评估方案。 |
| [^22] | [When Inputs Receive No Score: Evaluating Open-Web Event Admission on the Complete Stream](https://arxiv.org/abs/2610.17814) | 该研究提出在完整数据流（包括处理流水线无法评分的输入）上评估开放网络事件条目准入，发现评分可用性会改变排序比较结果并使可实现的保留率存在上限，导致90%全流目标无法仅靠阈值调整达成。 |
| [^23] | [TransRetrieval: Scaling Up Transformer-Based Retrieval for Industrial Recommendation](https://arxiv.org/abs/2608.25528) | 本文提出TransRetrieval框架，通过加权平均聚合、目标token压缩和领域嵌入技术，解决了特征异质性导致的扩展收益递减问题，实现了计算和跨领域数据的有效扩展。 |
| [^24] | [JKO-RAG: Distributional Retrieval as Wasserstein Free-Energy Gradient Flow](https://arxiv.org/abs/2607.24776) | 该论文提出JKO-RAG，将RAG重排序建模为在Wasserstein-2梯度流下最小化“相关性+熵+冗余”自由能泛函的过程，并通过线性响应理论证明Wasserstein几何凭借其稠密且几何感知的邻近Hessian能抑制查询改写引发的质量输运，从而使检索比KL方法更稳定。 |
| [^25] | [An Interpretable CF-RL-TOPSIS Fusion Model for Skills-Aware Talent Recommendation](https://arxiv.org/abs/2605.24155) | 本研究提出了一种可解释的CF-RL-TOPSIS融合模型，通过整合协同过滤、强化学习和熵权TOPSIS三种方法进行技能感知的人才推荐，在两个公开ICT人才数据集上显著优于现有基准方法。 |
| [^26] | [Search-E1: Self-Distillation Drives Self-Evolution in Search-Augmented Reasoning](https://arxiv.org/abs/2605.22511) | Search-E1提出一个简单的自我进化框架，通过交替使用GRPO与在策略自蒸馏，将策略自身成功轨迹的搜索骨架作为特权上下文进行对齐，使搜索增强推理智能体无需外部教师即可从自身成功经验中持续自我改进。 |
| [^27] | [IG-Search: Step-Level Information Gain Rewards for Search-Augmented Reasoning](https://arxiv.org/abs/2604.15148) | 该论文提出 IG-Search 强化学习框架，通过基于信息增益的步骤级奖励来衡量每次搜索查询的有效性，并借助逐 token 优势调制实现细粒度的步骤级信用分配，从而改进搜索增强推理。 |
| [^28] | [Modeling Stage-wise Evolution of User Interests for News Recommendation](https://arxiv.org/abs/2603.10471) | 该论文提出一个统一框架，从全局和局部两个时间视角分别建模用户的长期偏好与短期兴趣的分阶段演化，以更好地捕捉动态变化的用户行为，从而提升个性化新闻推荐效果。 |
| [^29] | [SAGE: Benchmarking and Improving Scientific Literature Retrieval for Deep Research Agents](https://arxiv.org/abs/2602.05975) | 该论文提出了SAGE基准（涵盖四个科学领域的1200个推理密集型查询、基于18万篇论文的语料库），评估并揭示了现有前沿深度研究智能体在特定领域语料库上难以全面识别相关科学文献的问题，并进一步探索改进其检索机制的方法。 |
| [^30] | [Propagating Similarity, Mitigating Uncertainty: Similarity Propagation-enhanced Uncertainty for Multimodal Recommendation](https://arxiv.org/abs/2601.19198) | 该论文提出SPUMR框架，通过构建模态相似性图和协同相似性图细化表示，并利用不确定性感知偏好聚合模块自适应融合多模态特征，显式建模并缓解多模态推荐中的模态不确定性。 |
| [^31] | [FusID: Modality-Fused Semantic IDs for Generative Music Recommendation](https://arxiv.org/abs/2601.08764) | FusID提出了一种模态融合的语义ID框架，通过多模态融合、表示学习和乘积量化三个组件，解决了现有独立模态分词方法中的跨模态冗余和模态交互捕捉不足的问题，从而提升生成式音乐推荐的效果。 |
| [^32] | [LLM-I2I: Offline Data Augmentation with Large Language Models for Item-to-Item Retrieval](https://arxiv.org/abs/2512.21595) | LLM-I2I提出了一种面向部署的离线数据增强框架，通过LLM生成器合成候选交互并用LLM判别器过滤不可靠样本，从而增强I2I检索对长尾物品的召回能力，且完全无需在线LLM推理。 |
| [^33] | [OPERA: A Reinforcement Learning--Enhanced Orchestrated Planner-Executor Architecture for Reasoning-Oriented Multi-Hop Retrieval](https://arxiv.org/abs/2508.16438) | 提出OPERA架构，通过强化学习增强的规划器-执行器编排机制实现检索与推理的深度耦合，有效解决面向推理的多跳检索中规划失效、检索欠佳和过滤不足三大难题。 |
| [^34] | [Rethinking Group Recommender Systems in the Era of Generative AI: From One-Shot Recommendations to Conversational Group Decision Support](https://arxiv.org/abs/2507.00535) | 本文指出现有群组推荐系统的一次性推荐模式可能偏离用户的真实需求与期望，并提出将群组决策研究的洞见与生成式AI的最新进展相结合，把群组推荐从一次性推荐转变为对话式的群组决策支持。 |
| [^35] | [BBQRec: Behavior-Bind Quantization for Multi-Modal Sequential Recommendation](https://arxiv.org/abs/2504.06636) | 提出BBQRec框架，通过在表示、量化和生成三个阶段强制实施结构化行为对齐，解决多模态序列推荐中偏好模式与模态噪声解耦不足以及码本语义信息丢失的问题。 |
| [^36] | [CARROT: A Learned Cost-Constrained Retrieval Optimization System for RAG](https://arxiv.org/abs/2411.00744) | 该论文提出CARROT系统，将检索优化建模为成本约束问题并采用蒙特卡洛树搜索方法，解决了现有RAG系统中块独立检索、效用非单调以及检索策略无法适应查询特点的三大挑战。 |

# 详细

[^1]: 学习保留什么：面向长时程LLM上下文的在线语义保留

    Learning What to Keep: Online Semantic Retention for Long-Horizon LLM Contexts

    [https://arxiv.org/abs/2612.48925](https://arxiv.org/abs/2612.48925)

    提出SAVOR策略，通过联合评估所有候选驱逐方案并利用对话结束后的后见之明产生成对监督信号，为长时程LLM智能体在线决定保留哪些记忆，在三个基准上显著优于任何固定启发式规则。

    

    长时程LLM智能体会不断积累交互历史，但活跃上下文是有限的：为了持续运行，智能体必须在上下文压缩时决定保留哪些信息，而这发生在尚不知道未来任务需要什么之前。我们将这一决策问题研究为有界在线语义保留问题：在固定预算B下，每条新到达的记忆必须被拒绝，或通过驱逐一条现有记忆而被接纳。我们提出SAVOR——一种面向在线保留的清单感知估值策略，它对所有B+1种潜在移除方案进行联合打分。在对话轨迹结束后，一步后见之明评估根据剩余记忆还能支持多少未来任务来评判每种移除方案，从而产生成对监督信号，同时保持推理阶段的因果性。在LoCoMo、PersonaMem-v2和PerLTQA三个数据集上，最佳的固定启发式规则随数据流而变化，没有任何固定规则在全部三个数据集上都可靠。经过联合训练，SAVOR在三个数据集上分别弥补了随机策略到最优策略之间差距的37.8%、39.3%和59.4%。

    arXiv:2612.48925v1 Announce Type: cross  Abstract: Long-horizon LLM agents continually accumulate interaction history, but active context is finite: to continue operating, agents must decide what information to retain as context is compacted, before knowing what future tasks will need. We study this decision as bounded online semantic retention, in which each arriving memory must be rejected or admitted by evicting an incumbent under a fixed budget B. We introduce SAVOR, a Slate-Aware Valuation for Online Retention policy that jointly scores all B+1 potential removals. After a conversation trajectory ends, one-step hindsight judges each removal by how many future tasks the remaining memory can still support, yielding pairwise supervision while keeping inference causal. Across LoCoMo, PersonaMem-v2, and PerLTQA, the best fixed heuristic changes with the stream, and no fixed rule is reliable across all three. Trained jointly, SAVOR closes 37.8%, 39.3%, and 59.4% of the random-to-oracle g
    
[^2]: 复现三个知识追踪模型

    Reproducing Three Knowledge Tracing Models

    [https://arxiv.org/abs/2612.48888](https://arxiv.org/abs/2612.48888)

    本文通过复现KeenKT、FINER和DenoiseKT三个知识追踪模型，揭示了答案信息经由网络路径、预计算查找表和兄弟行评分三条途径泄漏到自身预测中，从而虚增离线AUC的问题。

    

    离线AUC只有在模型无法看到它被要求预测的那个答案时才具有信息价值。我们基于公开代码重新运行了三个近期的知识追踪（KT）模型——KeenKT、FINER和DenoiseKT，并以来自IR会议的sparseKT和AT-DKT作为锚点，追踪了答案到达其自身预测的三条路径。网络路径：KeenKT中存在两条读取当前和后续答案的路径。在关闭这两条路径后重新训练，KeenKT在ASSISTments 2015上失去了对AKT的领先优势（发表时为9.32分，我们的运行中为19.92分，修复后为-0.64分），在ASSISTments 2009上也是如此；模型维护者此后已关闭了这两条路径。查找路径：FINER的预计算查找表依赖于当前答案。在其附带的数据上，当去除这种依赖重新训练后，FINER从高于DKT 8.44分下降到低于DKT 0.19分，其自带的案例表在六个数据集中的五个上也显示出相同的模式。兄弟行路径：在EdNet上，对每个概念行都进行评分而不是每个问题只评一次，会使AUC提高26。

    arXiv:2612.48888v1 Announce Type: new  Abstract: Offline AUC is informative only if a model cannot see the answer that it is asked to predict. We rerun three recent knowledge tracing (KT) models from released code, KeenKT, FINER and DenoiseKT, with sparseKT and AT-DKT as anchors from IR venues, and trace three routes by which an answer reaches its own prediction. Network: two paths in KeenKT read the current and later answers. Retrained with both closed, KeenKT loses its lead over AKT on ASSISTments 2015 (9.32 points published, 19.92 in our runs, -0.64 after the repair) and on ASSISTments 2009; the maintainers have since closed both paths. Lookup: FINER's precomputed lookup depends on the current answer. On its bundled data, FINER falls from 8.44 points above DKT to 0.19 below when retrained without this dependence, and its own case table shows the matching pattern on five of six datasets. Sibling rows: on EdNet, scoring every concept row instead of each question once raises AUC by 26.
    
[^3]: FrontierScholar：绘制科学进展图谱以导航研究前沿

    FrontierScholar: Mapping Scientific Progress to Navigate Research Frontiers

    [https://arxiv.org/abs/2612.48820](https://arxiv.org/abs/2612.48820)

    FrontierScholar通过将文献构建为层次化知识维基，使AI科研智能体从以论文为中心的检索转向以知识为中心的探索，显著提升了论文检索召回率、引用覆盖率和研究构思的新颖性。

    

    科学发现依赖于针对开放知识空白的高质量构思。然而，随着文献规模的不断扩张，基于非结构化文献集合的传统检索方式会收窄探索的范围，对于必须在有限上下文窗口内反复综合碎片化信息源的AI科研智能体而言尤其如此。本文提出FrontierScholar，一种层次化的文献维基系统，将智能体从以论文为中心的检索转向以知识为中心的探索。在离线阶段，该系统将论文提炼为结构化页面，将其组织成多层次的研究树，并综合跨论文的研究进展与尚未解决的知识空白。在在线阶段，智能体通过一个轻量级界面对该层次结构进行导航，从宽泛的研究领域逐步深入到具体的研究方向及其背后的底层论文。与网页搜索和专用基线相比，FrontierScholar提升了论文检索的召回率、报告引用的覆盖率以及所提出研究构思的新颖性。经人工验证的重新评估表明……

    arXiv:2612.48820v1 Announce Type: cross  Abstract: Scientific discovery depends on high-quality ideation targeting open knowledge gaps. Yet as literature expands, conventional search over unstructured collections narrows exploration, especially for AI research agents that must repeatedly synthesize fragmented sources within finite context windows. Here we introduce FrontierScholar, a hierarchical literature wiki that shifts agents from paper-centric retrieval to knowledge-centric exploration. Offline, it distills papers into structured pages, organizes them into a multi-level research tree, and synthesizes cross-paper progress and open gaps. Online, agents navigate this hierarchy through a lightweight interface, moving from broad domains to specific research lines and underlying papers. Compared with web search and specialized baselines, FrontierScholar improves paper-search recall, report citation coverage, and the novelty of proposed ideas. Human-validated re-evaluation shows that se
    
[^4]: 基于学习稀疏表示的智能体搜索重新思考视觉文档检索

    Rethinking Visual Document Retrieval with Agentic Search using Learned Sparse Representations

    [https://arxiv.org/abs/2612.48794](https://arxiv.org/abs/2612.48794)

    该论文将基于BM25的文本搜索智能体Piika扩展至学习型稀疏表示的倒排索引上以检索页面图像并进行细粒度裁剪检查，证明了学习型稀疏检索足以支持视觉文档的智能体搜索，其效果可与单次密集检索基线相当甚至更优。

    

    视觉文档检索目前由密集检索器主导，这类检索器将文本查询和页面图像映射到共享嵌入空间中进行语义匹配。虽然学习型稀疏检索器相比密集检索器可能提供更高的搜索效率并需要更少的存储空间，但两者在单次检索效果上仍存在显著差距。受先前研究发现的启发——即更强大的智能体可以缩小文本智能体搜索中词汇检索与密集检索之间的效果差距——我们提出这样的问题：基于倒排索引的学习型稀疏检索是否足以支持视觉文档上的智能体搜索？我们扩展了Piika（一个基于BM25的文本搜索智能体），使其能够从学习型稀疏表示构建的倒排索引中检索页面图像，并对其进行裁剪以实现细粒度检查。我们证明，结合GPT-6.1-Terra和V-SPLADE-Efficient的Piika在ViDoRe v1上与强大的单次密集基线相比具有竞争力，并在更具挑战性的Vi（摘要在此处截断）

    arXiv:2612.48794v1 Announce Type: new  Abstract: Visual document retrieval is dominated by dense retrievers that map textual queries and page images into a shared embedding space for semantic matching. While learned sparse retrievers may offer greater search efficiency and require less storage than their dense counterparts, a substantial gap in one-shot retrieval effectiveness remains. Motivated by prior findings that more capable agents can narrow the effectiveness gap between lexical and dense retrieval in textual agentic search, we ask: Is learned sparse retrieval with inverted indexes sufficient for agentic search over visual documents? We extend Piika, a BM25-based search agent for text, to retrieve page images from an inverted index of learned sparse representations and to crop them for fine-grained inspection. We show that Piika with GPT-6.1-Terra and V-SPLADE-Efficient is competitive with strong one-shot dense baselines on ViDoRe v1 and surpasses them on the more challenging Vi
    
[^5]: Simeron Recall：将双平面检索与加密及单比特存储相结合

    Simeron Recall pairs dual-plane retrieval with encrypted and one-bit memory

    [https://arxiv.org/abs/2612.48768](https://arxiv.org/abs/2612.48768)

    该论文提出 Simeron Recall 检索系统，通过将查询路由与负载存储分离，并利用 Bussgang 符号量化技术，证明了在固定字节预算下更宽的二进制权重库能够超越更高精度的存储方案。

    

    语言模型在预训练后权重保持固定，无法自主吸收新文档。持续微调和权重编辑存在覆盖先前技能的风险，且删除后会留下痕迹；而标准检索系统则将可读文本与庞大的稠密索引和外部重排序器存储在一起。本研究将查询路由和原生重排序与负载存储分离，以测试多少性能来自神经权重、多少来自周边索引。Simeron Recall 将 Haar 旋转球形码、键控词汇布隆过滤器与冻结模型重排序相结合，并配有两个可互换的存储：一个经过认证的压缩保险库和一个相位锁定的二进制权重库。在线性权重叠加框架下，Bussgang 符号量化使得更宽的二进制权重在每个固定字节预算下都能超越更高精度的权重库。该系统在 SQuAD、维基百科、六个官方 BEIR 基准、长上下文检索及一百万……（原文摘要至此截断）上进行了评估。

    arXiv:2612.48768v1 Announce Type: cross  Abstract: Language models keep their weights fixed after pretraining and cannot absorb new documents on their own. Continued fine-tuning and weight editing risk overwriting earlier skills and leave traces after deletion, and standard retrieval systems store readable text beside large dense indexes and external rerankers. Here we separate query routing and native reranking from payload storage to test how much performance comes from neural weights and how much comes from the surrounding index. Simeron Recall pairs Haar-rotated spherical codes, keyed lexical Bloom filters and frozen-model reranking with two interchangeable stores, an authenticated compressed vault and a phase-locked binary weight bank. Within linear weight superposition, Bussgang sign quantization lets wider binary weights outperform higher-precision banks at every fixed byte budget. Evaluated on SQuAD, Wikipedia, six official BEIR benchmarks, long-context retrieval and a million 
    
[^6]: RoboDB：基于互联网演示的检索增强式机器人上下文学习

    RoboDB: Retrieval-Augmented Robot In-Context Learning from Internet Demonstrations

    [https://arxiv.org/abs/2612.48582](https://arxiv.org/abs/2612.48582)

    本文提出了Robot RAG方法并构建了RoboDB数据库，通过从互联网规模（超过11K数据集）的机器人数据中检索并筛选相关经验，使通用前沿模型无需针对性训练即可在复杂机器人任务上受益于其他机器人的演示。

    

    诸如GPT-6 Astra和Claude Opus 5.6等前沿模型已展现出强大的机器人能力，无需针对机器人的专门训练即可直接控制真实机器人。虽然这些模型在简单任务上已经表现良好，但最近的研究表明，在更复杂的任务上，它们可以通过上下文学习获益，即利用预先在同一机器人、同一场景中收集的相同任务的演示。在本文中，我们展示了机器人可以从互联网规模的机器人数据中检索经验而获益，我们将这种方法称为机器人RAG（Robot RAG）。具体而言，我们构建了RoboDB，这是一个对来自Hugging Face上超过11K个数据集的机器人轨迹进行清洗和索引的数据库。在执行任务时，机器人使用智能体（RUA）以任务指令和场景照片查询RoboDB，并从检索到的轨迹（这些轨迹是在其他机器人上录制的）中挑选出有用的部分。随后，它会推理这些经验如何迁移到自己的场景中，然后再执行动作。

    arXiv:2612.48582v1 Announce Type: cross  Abstract: Frontier models such as GPT-6 Astra and Claude Opus 5.6 have shown strong robotics capabilities, controlling real robots directly without robot-specific training. While they already perform well on simple tasks, recent work shows that on more complex tasks they benefit from in-context learning with demonstrations of the same task, collected beforehand on the same robot in the same scene. In this paper, we show that robots can instead benefit from experience retrieved from internet-scale robot data, an approach we call Robot RAG. Specifically, we build RoboDB, a database that cleans and indexes robot episodes from more than 11K datasets on Hugging Face. At execution time, a robot-use agent (RUA) queries RoboDB with its task instruction and a photo of its scene, and selects the useful ones among the retrieved episodes, which were recorded on other robots. It then reasons about how this experience carries over to its own scene before it a
    
[^7]: 从预训练大语言模型到工业生成式检索：适配、个性化与效率

    From Pretrained LLMs to Industrial Generative Retrieval: Adaptation, Personalization, and Efficiency

    [https://arxiv.org/abs/2612.48404](https://arxiv.org/abs/2612.48404)

    提出统一的大语言模型框架KAD，通过WideTuning扩展前馈网络并结合多任务持续预训练与检索监督微调，使预训练大语言模型适配工业生成式检索，在尽量保持通用能力的前提下实现语义标识符对接、领域知识获取、个性化检索与高吞吐候选生成。

    

    预训练大语言模型（LLM）通过直接从用户上下文生成语义标识符（SIDs），为工业生成式检索带来了新的机遇。然而，将其适配到生产系统中面临三大挑战：在获取领域知识和推荐能力的同时保持通用能力、在有限的输入预算下有效利用长文本用户画像，以及支持高吞吐量的候选生成。为应对这些挑战，我们提出了KAD，一个面向工业生成式检索的统一大语言模型框架。首先，WideTuning通过增加可训练通道扩展预训练前馈网络，以提供额外的适配容量。结合多任务持续预训练和检索监督微调，它在支持语义标识符对接、领域知识获取和个性化检索的同时，力求限制预训练能力的退化。

    arXiv:2612.48404v1 Announce Type: cross  Abstract: Pretrained large language models (LLMs) offer new opportunities for industrial generative retrieval by generating semantic identifiers (SIDs) directly from user context. However, adapting them to production systems presents three challenges: acquiring domain knowledge and recommendation capabilities while preserving general-purpose abilities, effectively leveraging long textual user profiles under limited input budgets, and supporting high-throughput candidate generation.   To address these challenges, we propose KAD, a unified LLM-based framework for industrial generative retrieval. First, WideTuning expands pretrained feed-forward networks with trainable channels to provide additional adaptation capacity. Combined with multi-task continued pretraining and retrieval supervised fine-tuning, it supports SID grounding, domain knowledge acquisition, and personalized retrieval while aiming to limit degradation of pretrained capabilities. S
    
[^8]: CMR：面向长序列推荐的内容锚定选择性记忆检索

    CMR: Content-Anchored Selective Memory Retrieval for Long-Sequence Recommendation

    [https://arxiv.org/abs/2612.48366](https://arxiv.org/abs/2612.48366)

    提出CMR方法，通过受控比较组织读取过程，并将最具选择性的检索锚定在离线构建且冻结的内容键上，使序列推荐在有限读取预算下高效利用长交互历史，并能迁移至新的商品目录。

    

    长交互历史存储成本低，但读取成本高。用户的记录可能包含数千条条目，其中大多数与下一次点击毫无关联，且其中的每个标识符都与发布它的商品目录绑定。我们研究了在有限读取预算下的下一项预测问题：读取器必须低成本地读取，即在内存中仅保留B个较早的条目，并且它学到的读取规则必须能够迁移到新的商品目录中，此时只需重新构建离线键。目前没有推荐系统能同时满足这两个要求，因此更长历史带来的收益无法归因，检索也无法在目录变更后继续有效。我们提出了内容锚定选择性记忆检索（CMR），这是一种序列推荐方法，它将固定预算下的读取组织为受控比较，并将最具选择性的读取锚定在从交互数据中离线构建且保持冻结的内容键上。受控比较使得收益……

    arXiv:2612.48366v1 Announce Type: new  Abstract: Long interaction histories are cheap to store and expensive to read. A user's record may hold thousands of entries, most of which bear on none of the next clicks, and every identifier in it is tied to the catalog that issued it. We study next-item prediction under a limited readout budget. The reader must read cheaply, keeping only B earlier entries in memory, and the rule it learns for reading them must carry over to a new catalog, where only the offline keys are rebuilt. No current recommender meets both demands, so gains from longer histories stay unattributable and retrieval does not survive a catalog change.   We propose Content-Anchored Selective Memory Retrieval (CMR), a method for sequential recommendation that organizes the readout over a fixed budget as a controlled comparison and anchors the most selective readout on content keys that are frozen and built offline from interaction data. The controlled comparison makes the gain 
    
[^9]: 以并行混合取代串行去噪的生成式推荐

    Replacing Serial Denoising with Parallel Mixtures for Generative Recommendation

    [https://arxiv.org/abs/2612.48268](https://arxiv.org/abs/2612.48268)

    提出SwiftDiff单次扩散框架，通过用户条件下的并行混合预测（JUMP）替代串行多步去噪，在仅需一次主干网络评估的情况下实现高效的全目录推荐打分。

    

    当前主流的生成式推荐系统依赖于串行解码：它们要么以自回归方式生成离散语义标识符（SID），要么通过多步去噪来恢复这些标识符。离散扩散在双向上下文下提升了生成的一致性，然而其推理过程仍然是串行的，需要反复调用主干网络进行评估，并且随着去噪步数或束搜索宽度的增加，计算成本不断攀升。为解决这一问题，我们提出了SwiftDiff——一个单次通过的扩散框架，它将跨位置依赖的建模从串行去噪的“深度”转向并行“宽度”。其核心是联合用户条件混合预测（JUMP），通过共享单次主干网络评估的、以用户为条件的并行分支混合来建模联合SID分布。FlashJUMP通过融合的GPU算子实现高效的全目录打分，而历史感知倾斜（HAT）则进一步将分布向用户偏好方向调整……（原文摘要在此处截断）

    arXiv:2612.48268v1 Announce Type: new  Abstract: The dominant generative recommenders rely on serial decoding. They either emit discrete semantic identifiers (SIDs) autoregressively or recover them via multi-step denoising. Discrete diffusion improves generation consistency under bidirectional context. Yet inference remains sequential, requiring repeated backbone evaluations and incurring growing computational costs as the number of denoising steps or beam width increases. To address this, we propose SwiftDiff, a one-pass diffusion framework that shifts the modeling of cross-position dependence from serial denoising depth to parallel width. At its core, Joint User-Conditioned Mixture Prediction (JUMP) models the joint SID distribution through a user-conditioned mixture of parallel branches sharing a single backbone evaluation. FlashJUMP enables efficient full-catalog scoring through fused GPU operators, while History-Aware Tilting (HAT) further refines the distribution toward preferenc
    
[^10]: 为文本去重选择假名作用范围

    Choosing Pseudonym Scope for Text Deduplication

    [https://arxiv.org/abs/2612.47996](https://arxiv.org/abs/2612.47996)

    该研究量化了假名化对法院判决书文本去重的影响，发现文档特定假名会严重阻碍副本检测，建议在原始文本可用时先匹配去重再做假名替换，若仅有假名化文本则须同时报告副本恢复率与判决书丢失情况。

    

    同一姓名使用不同假名可能会隐藏法院判决书各副本之间的共同措辞。我们在1,268份判决书和400个构建的副本上测试了匹配效果，所有发布版本均使用文档特定的假名。在相似度阈值0.70下，原始文本恢复了364个副本，而文档特定假名仅恢复17个。当副本继承其原始文本的标识符标注（即使用共享假名）时，恢复了364个副本，但有五份判决书未保留任何记录。降低文档特定假名的阈值可将恢复数量恢复至364。在相同恢复率下，原始文本匹配比假名匹配少导致29份判决书失去保留记录（11对40）。若原始文本可用，应在文档特定替换之前进行匹配；若仅有假名化文本，应在报告副本恢复情况的同时报告判决书损失情况。

    arXiv:2612.47996v1 Announce Type: new  Abstract: Different pseudonyms for the same name can hide shared wording across copies of a court judgment. We test matching on 1,268 judgments and 400 constructed copies. All releases use document-specific pseudonyms. At a similarity cutoff of 0.70, original text recovered 364 copies and document-specific pseudonyms recovered 17. When copies inherited identifier annotations from their originals, shared pseudonyms recovered 364 copies and left five judgments without a retained record. Lowering the cutoff for document-specific pseudonyms restored recovery to 364. At equal recovery, original-text matching left 29 fewer judgments without a retained record (11 versus 40). Match before document-specific replacement if originals are available. With pseudonymized text alone, report judgment loss alongside copy recovery.
    
[^11]: SparseMem：面向对话智能体长期记忆的无大语言模型稀疏检索

    SparseMem: LLM-Free Sparse Retrieval for Long-Term Conversational Agent Memory

    [https://arxiv.org/abs/2612.47959](https://arxiv.org/abs/2612.47959)

    提出SparseMem，通过共享的可学习稀疏表示在无需调用大语言模型的情况下同时构建对话记忆中的语义与结构信息，以低成本实现对长程和局部关系证据的高效检索。

    

    对话智能体的长期记忆可以形式化为预算约束下的检索问题，即从庞大的历史对话记录中为某个问题选择证据。然而，证据并不总是与问题在语义上相似，因此检索需要同时利用语义信息和结构信息，包括主题相关的对话轮次之间的长程关系，以及相邻轮次之间的局部关系。现有方法通常依靠大语言模型（LLM）以高昂的成本提取高质量的结构信息，而基于稠密相似度或关键词的高效替代方案则会遗漏大量间接证据。为解决这一问题，我们提出了SparseMem，它无需调用大语言模型，即可从共享的可学习稀疏表示中构建语义记忆和结构记忆。该方法将每个对话轮次编码为稀疏加权的语义单元，既支持语义匹配又能显露出结构：共享单元捕获长程关系，而互补单元……

    arXiv:2612.47959v1 Announce Type: new  Abstract: Long-term memory for conversational agents can be formulated as retrieval under a budget, which selects evidence for a question from an extensive history. However, evidence is not always semantically similar to the question, so retrieval requires both semantic and structural information, including long-range relations between topically related turns and local relations between neighboring turns. Existing methods generally extract high-quality structural information with large language models (LLMs) at high cost, whereas efficient alternatives based on dense similarity or keywords miss much indirect evidence. To address this problem, we propose SparseMem, which builds semantic and structural memory from shared learned sparse representations without LLM calls. It encodes each turn as sparsely weighted semantic units that support semantic matching and expose structure: shared units capture long-range relations, while complementary units in 
    
[^12]: 通过激活引导在稠密检索器中利用知识图谱进行查询扩展

    Query Expansion with Knowledge Graphs via Activation Steering in Dense Retrievers

    [https://arxiv.org/abs/2612.47634](https://arxiv.org/abs/2612.47634)

    提出KG-Steer，一种无需训练的方法，利用激活引导技术将知识图谱知识注入稠密检索器内部的查询表示中，从而避免传统查询扩展中附加文本导致的查询漂移问题。

    

    查询扩展通过向查询添加外部知识来提升检索效果。知识图谱（KG）以单个事实的形式提供此类知识。然而，扩展知识通常被附加到查询文本中，附加的文本可能会稀释原始查询并导致查询漂移（即偏离原始意图），因此收益不稳定，且在许多查询上性能会下降。现有的基于知识图谱的查询扩展方法存在同样的问题：它们将检索到的事实压缩成单个段落，然后附加到查询中或与其嵌入进行插值，这要么会干扰查询，要么只能带来很小的收益。我们提出了KG-Steer，一种新颖的无需训练的方法，它使用激活引导技术将知识图谱知识添加到检索器内部的查询表示中，而不是添加到其输入中。对于每个查询，KG-Steer将检索到的三元组分组为知识单元，并让大语言模型对每个单元对检索的有用程度进行评分。

    arXiv:2612.47634v1 Announce Type: cross  Abstract: Query expansion helps retrieval by adding external knowledge to the query. Knowledge graphs (KGs) offer such knowledge as individual facts. However, expansion knowledge is often appended to the query. The appended text can dilute the original query and cause query drift, a shift away from the original intent. Gains are therefore unstable, and performance degrades on many queries. Existing KG-based query expansion methods share this problem: they condense the retrieved facts into a single passage that is appended to the query or interpolated with its embedding, and they either disturb the query or bring only small gains. We propose KG-Steer, a novel training-free method that uses activation steering to add KG knowledge to the query inside the retriever instead of in its input. For each query, KG-Steer groups retrieved triples into knowledge units and asks a large language model to score how useful each unit is for retrieval. KG-Steer th
    
[^13]: Reason2Vec：稠密检索器可以通过LLM推理进行自我教学

    Reason2Vec: Dense Retrievers Can Teach Themselves with LLM Reasoning

    [https://arxiv.org/abs/2612.47471](https://arxiv.org/abs/2612.47471)

    Reason2Vec将LLM生成的查询推理文本作为特权信息，训练稠密检索器的单一查询向量在测试时无需调用LLM即可重现推理排序效果，在BRIGHT上超越现有最佳无LLM检索器6.2分。

    

    面向推理密集型搜索的检索器通常通过为每个查询调用大型语言模型来获得最强结果，要么让LLM写出查询背后的推理过程，要么让LLM作为智能体进行搜索。我们研究稠密检索器能否在训练期间学会这种推理能力，从而在测试时只需原始查询即可。我们提出Reason2Vec，它将训练查询中已附带的LLM生成的推理文本视为特权信息：检索器逐token读取查询的推理文本以对候选文档进行排序，并训练其自身针对原始查询的单一向量来重现该排序。仅使用原始查询，Reason2Vec在BRIGHT上达到44.5 nDCG@10，比已发表的测试时不使用LLM的最佳检索器高出6.2分，并且在TEMPO和BRIGHT-Pro上也处于领先地位。即使另一方法读取GPT-4的推理，它也能与不使用特权推理训练的相同配方相媲美。

    arXiv:2612.47471v1 Announce Type: cross  Abstract: Retrievers for reasoning-intensive search get their strongest results by calling a large language model (LLM) for every query, either to write out the reasoning behind the query or to search as an agent. We study whether a dense retriever can instead learn this reasoning during training, so that the original query suffices at test time. We propose Reason2Vec, which treats the LLM-written reasoning texts that already accompany training queries as privileged information: the retriever reads a query's reasoning text token by token to rank candidate documents, and its own single vector of the original query is trained to reproduce that ranking. With the original queries, Reason2Vec reaches 44.5 nDCG@10 on BRIGHT, 6.2 points above the best published retriever that uses no LLM at test time, and it also leads on TEMPO and BRIGHT-Pro. It matches the same recipe trained without privileged reasoning even when that recipe reads GPT-4's reasoning 
    
[^14]: ATLAS - 大规模可操作主题学习：将LLM专业知识蒸馏为可操作洞察

    ATLAS - Actionable Topic Learning At Scale: Distilling LLM Expertise into Actionable Insights

    [https://arxiv.org/abs/2612.47363](https://arxiv.org/abs/2612.47363)

    ATLAS系统将无监督聚类与迭代式LLM引导的细化相结合，并将结果蒸馏为紧凑的T5分类器，使标签准确率相比无监督基线提升17.7个百分点，同时推理成本降低71-213倍。

    

    各领域的从业者——医疗、法律、金融、客户分析——需要与其专业词汇和粒度相匹配的主题模型，然而无监督方法只能产生通用标签，而用大语言模型为每个文档逐一标注既昂贵又不确定。我们提出ATLAS，一个将无监督聚类与迭代式LLM引导的细化相结合，并将结果蒸馏为紧凑、可复用的T5分类器的系统。三个基于LLM的组件通过主动学习提升标签质量，使LLM评判的标签准确率（与标注LLM Claude 3.7 Sonnet的一致性）比初始无监督基线提高了17.7个百分点（中等分辨率；在3个数据集、1K至100K文档规模上进行了14种实验配置）。来自其他模型家族的两个独立评判模型在细化前后对保留文档进行评分，发现在运行该循环的地方总体增益约为10个百分点，但并非在每次运行中都出现。推理成本比使用LLM便宜71-213倍。

    arXiv:2612.47363v1 Announce Type: cross  Abstract: Practitioners across domains - healthcare, legal, finance, customer analytics - need topic models matched to their vocabulary and granularity, yet unsupervised methods produce generic labels while labeling every document with an LLM is expensive and non-deterministic. We present ATLAS, a system that combines unsupervised clustering with iterative LLM-guided refinement and distills the result into a compact, reusable T5 classifier. Three LLM-based components improve label quality through active learning, raising LLM-judged label accuracy (agreement with the labeling LLM, Claude 3.7 Sonnet) by +17.7 percentage points over the initial unsupervised baseline (Mid-level resolution; 14 experiment configurations on 3 datasets, 1K-100K documents). Two judges from other model families, rating held-out documents before and after refinement, find a pooled gain of about 10 points where the loop ran, but not in every run. Inference is 71-213x cheape
    
[^15]: DriftSID-Bench：度量生成式推荐中的语义ID码本漂移、头部与冷启动权衡及服务物理特性

    DriftSID-Bench: Measuring Semantic-ID Codebook Drift, Head-vs-Cold Trade-Offs, and Serving Physics in Generative Recommendation

    [https://arxiv.org/abs/2612.42339](https://arxiv.org/abs/2612.42339)

    该论文提出DriftSID-Bench——首个严格因果的开源生成式推荐基准，通过在评估窗口前冻结SID分词器消除了现有离线评估中的未来数据泄露问题，从而能够真实量化语义ID码本漂移、头部与冷启动权衡及线上服务特性。

    

    生成式推荐器以紧凑的 $L$ 令牌语义ID（SID）取代了扁平的百万级物品嵌入表，这些SID来自对预训练内容嵌入的残差量化。现有离线评估存在一个共同的结构性缺陷：SID分词器在留一法（leave-last-one-out）划分之前就在完整的多年物品目录上进行拟合，从而泄露了未来的物品分布并掩盖了纵向的码本漂移。我们提出DriftSID-Bench，这是一个开源、严格因果的12窗口基准，涵盖三个宽松许可领域（时尚、媒体、知识）中22,993名用户与12,259件物品的396,166条时序交互，其中57.3%的物品在 $T_4$ 分词器冻结之后才出现，产生了83,304个第0天冷启动事件。在三个随机种子下对四种分词器和六个序列推荐器进行评估，得出四项发现。第一，尺度感知的正交投影（SRQ-VAE）将层级间残差耦合 $|\cos(e_l, r_{l+1})|$ 降低了1.9……（摘要原文在此处截断）

    arXiv:2612.42339v1 Announce Type: cross  Abstract: Generative recommenders replace flat million-scale item embedding tables with compact $L$-token Semantic IDs (SIDs) from residual quantization of pretrained content embeddings. Existing offline evaluations share a structural flaw: the SID tokenizer is fit on the full multi-year item catalog before leave-last-one-out splitting, leaking future item distributions and hiding longitudinal codebook drift. We introduce DriftSID-Bench, an open-source, strictly causal 12-window benchmark of 396,166 chronological interactions across 22,993 users and 12,259 items in three permissively licensed domains (fashion, media, knowledge), where 57.3% of items arrive after the $T_4$ tokenizer freeze, yielding 83,304 Day-0 cold-start events. Evaluating four tokenizers and six sequential recommenders across three seeds yields four findings. First, scale-aware orthogonal projection (SRQ-VAE) reduces inter-level residual coupling $|\cos(e_l, r_{l+1})|$ by $1.9
    
[^16]: GR-MARC：面向短视频推荐中长期用户留存的群组鲁棒多归因奖励校准

    GR-MARC: Group-Robust Multi-Attribution Reward Calibration for Long-Term User Retention in Short-Video Recommendation

    [https://arxiv.org/abs/2612.41843](https://arxiv.org/abs/2612.41843)

    该论文提出GR-MARC统一框架，通过群组鲁棒的多归因奖励校准来处理不同用户群体多样化的长期留存归因路径，并平衡延迟反馈标签的完整性与实时反馈的响应性，从而优化短视频推荐中的长期用户留存。

    

    长期用户留存是短视频推荐中的关键目标。然而，精确优化留存仍然具有挑战性，因为用户表现出多样化的行为模式，其通向长期参与 engagement 的路径各不相同。同一交互信号对不同用户可能反映不同程度的长期价值，这使得在统一建模范式下进行留存归因变得困难。此外，可靠的留存结果需要一个延迟的观察窗口，而实时交互提供的是新鲜但不完整的反馈，这在标签完整性与模型响应性之间造成了固有的权衡。为应对这些挑战，我们提出了 GR-MARC（Group-Robust Multi-Attribution Reward Calibration，群组鲁棒多归因奖励校准），一个用于长期留存优化的统一框架。GR-MARC 利用带有成熟回访标签的延迟反馈离线数据流来训练多归因奖励模型，以捕获互补……（原文摘要至此截断）

    arXiv:2612.41843v1 Announce Type: new  Abstract: Long-term user retention is a critical objective in short-video recommendation. However, accurately optimizing retention remains challenging because users exhibit diverse behavioral patterns with different pathways toward long-term engagement. The same interaction signal may reflect different levels of long-term value for different users, making retention attribution difficult under a unified modeling paradigm. Moreover, reliable retention outcomes require a delayed observation window, whereas real-time interactions provide fresh but incomplete feedback, creating an inherent trade-off between label completeness and model responsiveness. To address these challenges, we propose GR-MARC (Group-Robust Multi-Attribution Reward Calibration), a unified framework for long-term retention optimization. GR-MARC leverages a delayed-feedback offline data stream with mature revisit labels to train a multi-attribution reward model, capturing complement
    
[^17]: Ontology-RAG：零LLM索引的主体-文档本体与接收者类型化VirtualSet遍历实现多跳推理

    Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning

    [https://arxiv.org/abs/2612.05414](https://arxiv.org/abs/2612.05414)

    Ontology-RAG提出了一种零LLM索引调用、基于主体-文档本体与接收者类型化VirtualSet遍历的多跳检索架构，在不牺牲精度的情况下大幅降低索引成本，并将三个多跳问答基准上的黄金链连通性提升至最高88.9%。

    

    多跳检索增强生成面临尖锐的成本-精度困境：平面检索会遗漏跨文档桥接信息，基于OpenIE的Graph-RAG需要数万次索引LLM调用，父节点增强的包含树被单一文档独占，而标准交叉编码器会降级未明确陈述的第二跳段落。我们提出Ontology-RAG，这是一种完全基于Entitir的可执行OntologyWorld与接收者类型化的Outline VirtualSet代数构建的通用检索架构。在零离线LLM调用的情况下，原始仓库可编译为规范化的12定义主体-文档本体，其句子级SubjectMention关联将完整黄金链连通性在MuSiQue、2WikiMultiHopQA和HotpotQA上分别提升至88.1%、69.1%和88.9%。在这一单一本体之上，Ontology-RAG提供两种模式：轻量模式通过残差门控二部图传播，在所有语料库上评估同一个固定的VirtualSet表达式，且查询阶段零LLM调用，并且……（原文摘要至此截断）

    arXiv:2612.05414v1 Announce Type: cross  Abstract: Multi-hop retrieval-augmented generation confronts a sharp cost-accuracy dilemma: flat retrieval misses cross-document bridges, OpenIE Graph-RAG invokes tens of thousands of indexing LLM calls, parent-boosted containment trees monopolize single documents, and standard cross-encoders demote unstated second-hop passages. We present Ontology-RAG, a generic retrieval architecture built purely on Entitir's executable OntologyWorld and receiver-typed Outline VirtualSet algebra. With zero offline LLM calls, raw repositories compile into a normalized 12-definition subject-document ontology whose sentence-scoped SubjectMention incidences raise complete gold-chain connectivity to 88.1%, 69.1%, and 88.9% on MuSiQue, 2WikiMultiHopQA, and HotpotQA. Over this single ontology, Ontology-RAG exposes two modes: Light Mode evaluates one fixed VirtualSet expression across every corpus with zero query LLM calls via residual-gated bipartite propagation and 
    
[^18]: GovernRAG：检索与响应生成的治理

    GovernRAG: Governance of Retrieval and Response Generation

    [https://arxiv.org/abs/2612.02208](https://arxiv.org/abs/2612.02208)

    提出了 GovernRAG 治理层，通过知识范围契约和接地契约，在源文档与派生索引发生变化时保持 RAG 系统人工部署审批的范围约束，确保检索与响应生成始终处于受控状态。

    

    工业维护助手使用检索增强生成（RAG）技术，基于设备手册、标准操作程序、检查报告和故障排除记录来回答问题。访问感知检索、文档版本管理、证据追踪、接地校验和拒答机制虽然能应对各自的故障模式，但当源文档及其派生索引发生变化时，这些方法无法共同保持人工部署审批所界定的范围。GovernRAG 引入了一个包含两个契约的治理层。知识范围契约记录一个不可变的部署快照，其中包括已批准的文档与文本块标识符、源文件哈希值、逻辑索引清单以及检索设置。在证据到达重排序器或语言模型之前，稠密检索和稀疏检索都被限制在该快照范围内。一旦源文档或索引出现不匹配，该契约将被标记为过期，并阻断推理过程，直至人工重新审批。接地契约评估证据的充分性

    arXiv:2612.02208v1 Announce Type: new  Abstract: Industrial maintenance assistants use Retrieval-Augmented Generation (RAG) to answer questions from equipment manuals, standard operating procedures, inspection reports, and troubleshooting records. Access-aware retrieval, document versioning, evidence tracking, grounding checks, and abstention address individual failure modes, but do not jointly preserve the scope of a human deployment approval as sources and their derived indexes change. GovernRAG introduces a governance layer with two contracts. The Knowledge-Scope Contract records an immutable deployment snapshot of approved document and chunk identifiers, source-file hashes, logical index manifests, and retrieval settings. Dense and sparse retrieval are restricted to this snapshot before evidence reaches the reranker or language model. A source or index mismatch marks the contract stale and blocks inference until human reapproval. The Grounding Contract assesses evidence sufficiency
    
[^19]: MIPR：一个面向需要推理的多模态意图到商品检索（含多类别解决方案）的评测基准

    MIPR: A Benchmark for Reasoning-Intensive Multimodal Intent-to-Product Retrieval with Multi-Category Solutions

    [https://arxiv.org/abs/2611.22509](https://arxiv.org/abs/2611.22509)

    该论文提出了 MIPR 基准，首个针对需要推理、且一个意图可由多类别商品满足的多模态意图到商品检索任务，包含 3,522 条查询和 30,731 个商品，实验显示现有最优模型与理想上限仍有较大差距，凸显了该任务的挑战性。

    

    真实世界的电商查询往往只表达用户意图而不指明目标商品，且同一意图可能由多个类别的商品来满足。然而，现有多模态检索基准通常假设目标相对明确，对具有多类别解决方案的意图检索探索不足。为填补这一空白，我们提出了 MIPR，一个多模态意图到商品检索基准，包含 3,522 条多模态查询和 30,731 个商品的共享语料库。MIPR 具有推理密集型检索、多类别解决方案和细粒度相关性标签的特点。实验表明，最好的基于嵌入的检索器在完整查询集上仅达到 49.23% 的 nDCG@10，在具有多个解决方案类别的查询上达到 55.86% 的解决方案类别 recall@10。通过重排，这两个分数分别提升至 60.11% 和 67.00%，但与候选池的乐观上限之间仍存在显著差距。这些结果确立了……（原文在此截断）

    arXiv:2611.22509v1 Announce Type: new  Abstract: Real-world e-commerce queries often express user intent without naming a target product, and a single intent may be fulfilled by products from multiple categories. However, existing multimodal retrieval benchmarks typically assume a relatively well-defined target, leaving retrieval for intents with multi-category solutions less explored. To fill this gap, we introduce MIPR, a benchmark for Multimodal Intent-to-Product Retrieval comprising 3,522 multimodal queries and a shared corpus of 30,731 products. MIPR features reasoning-intensive retrieval, multi-category solutions, and fine-grained relevance labels. Experiments show that the best embedding-based retriever achieves 49.23% nDCG@10 on the full query set, and 55.86% solution-category recall@10 on queries with multiple solution categories. Reranking improves these scores to 60.11% and 67.00%, respectively, yet substantial gaps to the candidate-pool oracle remain. These results establis
    
[^20]: 仅名义上的匿名化：对欧盟委员会依据《数字市场法》第6(11)条针对谷歌搜索数据所制定匿名化措施的批判性审查与重识别实验

    Anonymous in Name Only: A Critical Review and a Reidentification Exercise on the European Commission's Anonymization Measures for Google Search Data under Article 6(11) of the DMA

    [https://arxiv.org/abs/2611.17012](https://arxiv.org/abs/2611.17012)

    本文批判性地审查了欧盟委员会依据《数字市场法》第6(11)条为谷歌搜索数据共享所制定的匿名化措施，指出其存在重大概念缺陷，并通过在真实数据上的低成本重识别实验证明该方法不应成为监管基准。

    

    arXiv:2611.17012v2 公告类型：replace-cross 摘要：2026年7月，欧盟委员会（EC）规定了Alphabet必须实施的匿名化措施，以便依据《数字市场法》（DMA）第6(11)条与竞争对手搜索引擎共享谷歌搜索数据。作为欧盟数字规则框架下委员会如何具体落实匿名化的首个实例，该方法论可能成为监管基准。本文论证了其不应成为基准的原因。我们对欧盟委员会提出的匿名化措施进行了批判性审查，涵盖残余风险的界定、抑制阈值以及对合同保障措施的依赖等方面。针对每一个问题，我们都指出了重大的概念性缺陷，并在适用情况下，利用Alphabet提供的、受欧盟委员会措施保护的真实谷歌搜索数据的实证观察来展示这些缺陷。重要的是，我们给出了低工作量重识别、记录链接以及机密属性

    arXiv:2611.17012v2 Announce Type: replace-cross  Abstract: In July 2026, the European Commission (EC) set out the anonymization measures Alphabet must implement to share Google Search data with competing search engines under Article 6(11) of the Digital Markets Act. As the first concrete illustration of how the EC operationalizes anonymization under the EU digital rulebook, this methodology could become a regulatory benchmark. In this paper, we show why it should not. We critically review the anonymization measures proposed by the EC, from the characterization of residual risk to the suppression thresholds and the reliance on contractual safeguards. For each of those issues, we highlight significant conceptual flaws, and, where applicable, we illustrate these flaws with empirical observations from real Google Search data provided by Alphabet and protected under the EC's measures. Importantly, we present examples of low-effort reidentification, record linkage, and confidential attribute
    
[^21]: 用于验证电子取证中审查导向型AI工作流的延迟倒计时方法

    The Delayed Countdown Method for Validating Review-Oriented AI Workflows in eDiscovery

    [https://arxiv.org/abs/2610.31311](https://arxiv.org/abs/2610.31311)

    本文提出延迟倒计时方法，为电子取证中审查导向型AI工作流的有效性验证提供了一种简单实用、易于集成、兼容任意停止规则并能给出有效置信区间的评估方案。

    

    面向审查的工作流已成为电子取证中AI辅助文档审查的主流方法。然而，如何验证审查导向型工作流的有效性，一直是法律领域技术辅助审查（TAR）中一个令人困惑且充满争议的话题。我们分析了这一争议的根源，并为审查导向型工作流提出了一种简单而实用的评估方法。我们的延迟倒计时方法易于融入现有的审查导向型工作流和软件中，兼容任意停止规则，并能产生关于有效性的有效频率学派置信区间。我们阐释了该方法的概念基础，提供了示例计算，讨论了对逻辑上不可能的召回率值的处理，并就降低审查成本的后续研究提出了建议。

    arXiv:2610.31311v1 Announce Type: new  Abstract: Review-oriented workflows have become the dominant approach to AI-assisted document review in electronic discovery (eDiscovery). How to validate the effectiveness of review-oriented workflows has, however, remained a confusing and controversial topic in technology-assisted review (TAR) in the law. We examine the sources of this controversy, and propose a simple and practical evaluation approach for review-oriented workflows. Our Delayed Countdown method is easily incorporated into existing review-oriented workflows and software, is compatible with arbitrary stopping rules, and produces valid frequentist confidence intervals on effectiveness. We explain the conceptual foundations of the method, provide example computations, discuss the handling of logically impossible recall values, and suggest future work on decreasing review costs.
    
[^22]: 当输入未获得评分时：在完整数据流上评估开放网络事件准入

    When Inputs Receive No Score: Evaluating Open-Web Event Admission on the Complete Stream

    [https://arxiv.org/abs/2610.17814](https://arxiv.org/abs/2610.17814)

    该研究提出在完整数据流（包括处理流水线无法评分的输入）上评估开放网络事件条目准入，发现评分可用性会改变排序比较结果并使可实现的保留率存在上限，导致90%全流目标无法仅靠阈值调整达成。

    

    一条网络条目可以链接到正确的事件，却不贡献值得组织的信息。因此，条目级别的准入评估应从完整的输入开始，包括那些处理流水线无法评分的输入。我们研究了这种上游选择如何改变排序比较并约束运营决策。在六个指令模型骨干、三种策略和602个人工标注的评估条目上，各系统对具有不同类别构成的不同条目群体进行评分。在共享输入上比较排序，可以将这些群体差异与判别能力区分开来。评分的可用性还限制了可达到的保留率：四种配置仅对十二个正类开发条目中的十个进行了评分，使得仅通过阈值调整无法达到全流90%的目标。配对的精确率实验表明，这一约束同时取决于执行配置与模型选择。Qwen 对相同数量的评估条目进行评分，未……（原文摘要在此处截断）

    arXiv:2610.17814v2 Announce Type: replace  Abstract: A Web item can link to the correct event without contributing information worth organizing. Evaluating item-level admission therefore begins with complete inputs, including those a processing pipeline fails to score. We study how this upstream selection changes ranking comparisons and constrains operational decisions. Across six instruction-model backbones, three strategies, and 602 human-annotated evaluation items, systems score different populations with different class compositions. Comparing rankings on shared inputs separates these population differences from discrimination. Score availability also limits attainable retention: four configurations score only ten of twelve positive development items, making a 90% full-stream target unreachable by threshold adjustment. Paired precision experiments show that this constraint depends on execution configuration as well as model choice. Qwen scores the same number of evaluation items un
    
[^23]: TransRetrieval：扩展基于Transformer的工业推荐检索

    TransRetrieval: Scaling Up Transformer-Based Retrieval for Industrial Recommendation

    [https://arxiv.org/abs/2608.25528](https://arxiv.org/abs/2608.25528)

    本文提出TransRetrieval框架，通过加权平均聚合、目标token压缩和领域嵌入技术，解决了特征异质性导致的扩展收益递减问题，实现了计算和跨领域数据的有效扩展。

    

    arXiv:2608.25528v1 公告类型：新 摘要：将扩展定律应用于推荐检索受到特征异质性的阻碍：简单堆叠Transformer层会导致收益递减，因为异构字段会产生严重的token范数发散。我们提出了TransRetrieval，一种基于Transformer的检索框架，能够随计算预算和跨领域数据扩展。关键使能因素是(1)加权平均聚合，它恢复了Transformer所依赖的同质token假设。在此基础上，我们引入了(2)目标token压缩，将每个候选的FLOPs减少85%，同时保持交叉注意力的表达能力，以及(3)位置风格领域嵌入，以可忽略的额外成本统一多个领域，将跨领域数据转化为扩展资产。在40亿交互的工业数据集和公开的KuaiRand基准上，将每个目标的计算量从0.1扩展到2 MFLOPs，Recall@2000提高了+19.3/+22.2个百分点，证实了其稳健性。

    arXiv:2608.25528v1 Announce Type: new  Abstract: Applying scaling laws to recommendation retrieval is hindered by feature heterogeneity: naively stacking Transformer layers yields diminishing returns because heterogeneous fields produce severe token-norm divergence. We present TransRetrieval, a Transformer-based retrieval framework that scales with both computational budget and cross-domain data. The key enabler is (1) weighted average aggregation, which restores the homogeneous-token assumption Transformers rely on. Building on this, we introduce (2) target token compression that cuts per-candidate FLOPs by 85% while preserving cross-attention expressiveness, and (3) position-style domain embeddings that unify multiple domains at negligible additional cost, turning cross-domain data into a scaling asset. On a 40-billion-interaction industrial dataset and the public KuaiRand benchmark, scaling compute from 0.1 to 2 MFLOPs per target yields +19.3/+22.2 pt Recall@2000, confirming robust 
    
[^24]: JKO-RAG：作为Wasserstein自由能梯度流的分布检索

    JKO-RAG: Distributional Retrieval as Wasserstein Free-Energy Gradient Flow

    [https://arxiv.org/abs/2607.24776](https://arxiv.org/abs/2607.24776)

    该论文提出JKO-RAG，将RAG重排序建模为在Wasserstein-2梯度流下最小化“相关性+熵+冗余”自由能泛函的过程，并通过线性响应理论证明Wasserstein几何凭借其稠密且几何感知的邻近Hessian能抑制查询改写引发的质量输运，从而使检索比KL方法更稳定。

    

    RAG（检索增强生成）流水线返回的是段落的排序列表。我们认为这是一种错配：下游语言模型实际上以一个集合为条件，而选择问题在本质上是几何性的。我们提出JKO-RAG，将重排序框架化为通过Jordan–Kinderlehrer–Otto（JKO）邻近格式、在Wasserstein-2梯度流下最小化自由能泛函 F(p)=相关性+熵+冗余度。其基础度量 C_ij=(1-cos⟨z_i,z_j⟩)² 编码了嵌入流形的语义几何。我们的核心贡献是一个线性响应理论，解释了为什么Wasserstein几何有帮助：Wasserstein检索映射与KL检索映射仅在邻近Hessian上存在差异——对W²而言是稠密的且具备几何感知能力，对KL而言是对角的且对几何不敏感——这一差异抑制了查询改写所引起的质量输运。该理论给出了一个可证伪的预测：稳定性优势……（摘要在此处截断）

    arXiv:2607.24776v2 Announce Type: replace-cross  Abstract: RAG pipelines return a \emph{ranked list} of passages. We argue this is a mismatch: the downstream language model conditions on a \emph{set}, and the selection problem is fundamentally geometric. We propose \jko, which frames reranking as minimising a free-energy functional $F(p)=\text{relevance}+\text{entropy}+\text{redundancy}$ under Wasserstein-2 gradient flow via the Jordan--Kinderlehrer--Otto proximal scheme. The ground metric $C_{ij}=(1-\cos\langle z_i,z_j\rangle)^2$ encodes the semantic geometry of the embedding manifold. Our central contribution is a \emph{linear-response theory} explaining \emph{why} the Wasserstein geometry helps: the Wasserstein and KL retrieval maps differ only in their proximal Hessian -- dense and geometry-aware for $W^2$, diagonal and geometry-blind for KL -- and this difference damps the mass transport that query paraphrase induces. The theory yields a falsifiable prediction: the stability advan
    
[^25]: 面向技能感知人才推荐的可解释CF-RL-TOPSIS融合模型

    An Interpretable CF-RL-TOPSIS Fusion Model for Skills-Aware Talent Recommendation

    [https://arxiv.org/abs/2605.24155](https://arxiv.org/abs/2605.24155)

    本研究提出了一种可解释的CF-RL-TOPSIS融合模型，通过整合协同过滤、强化学习和熵权TOPSIS三种方法进行技能感知的人才推荐，在两个公开ICT人才数据集上显著优于现有基准方法。

    

    有效的技能感知人才推荐必须平衡行为转换模式、轨迹敏感的适应性以及可审查的职业层级标准。然而，关于这些信号如何相互作用的公开基准证据仍然有限。本研究提出CF-RL-TOPSIS，这是一种可解释的后期融合模型，它集成了一个转换感知的协同过滤分支、一个紧凑的强化学习式职业族老虎机分支，以及一个由六个语义代理指标构建的熵权TOPSIS分支；经验证筛选的融合系数保持可审计性。该模型在两个冻结的公开ICT人才历史基准数据集JobHop和Karrierewege上进行评估，采用重复的时间顺序top-5排名和配对Wilcoxon检验。在JobHop数据集上，完整的混合模型达到NDCG@5 = 0.3040 ± 0.0073，并显著超越了repeat-last、item Markov、转换感知协同过滤、CF+TOPSIS混合模型、GRU4Rec和SAS等基线方法。

    arXiv:2605.24155v2 Announce Type: replace-cross  Abstract: Effective skills-aware talent recommendation must balance behavioral transition patterns, trajectory-sensitive adaptation, and inspectable occupation-level criteria. Evidence from public benchmarks on how these signals interact, however, remains limited. This study proposes CF-RL-TOPSIS, an interpretable late-fusion model that integrates a transition-aware collaborative branch, a compact reinforcement-style occupation-family bandit, and an entropy-weighted TOPSIS branch constructed from six semantic proxies; the validation-selected fusion coefficients remain auditable. The model is evaluated on two frozen public ICT talent-history benchmarks, JobHop and Karrierewege, using repeated chronological top-5 ranking and paired Wilcoxon tests. On JobHop the full hybrid attains NDCG@5 = 0.3040 +/- 0.0073 and significantly surpasses repeat-last, item Markov, transition-aware collaborative filtering, the CF+TOPSIS hybrid, GRU4Rec, and SAS
    
[^26]: Search-E1：自蒸馏驱动搜索增强推理的自我进化

    Search-E1: Self-Distillation Drives Self-Evolution in Search-Augmented Reasoning

    [https://arxiv.org/abs/2605.22511](https://arxiv.org/abs/2605.22511)

    Search-E1提出一个简单的自我进化框架，通过交替使用GRPO与在策略自蒸馏，将策略自身成功轨迹的搜索骨架作为特权上下文进行对齐，使搜索增强推理智能体无需外部教师即可从自身成功经验中持续自我改进。

    

    基于结果的强化学习为训练搜索增强推理智能体提供了一种简单而有效的方案。近期研究通过更强的外部教师模型、辅助的过程监督、专门的奖励塑形以及日益复杂的训练流程来寻求进一步改进。这引出了一个自然的问题：智能体能否通过从自身的成功经验中学习而持续改进？我们提出了Search-E1，一个简单的自我进化框架，它在原始GRPO与在策略自蒸馏（OPSD）之间交替进行。在每轮GRPO之后，Search-E1从策略自身生成的同类轨迹中进行挖掘，并将一条高效成功轨迹的搜索骨架——即它所发出的查询序列——作为特权上下文呈现出来。随后，通过token级别的前向KL散度目标，将标准推理上下文下的策略与该特权上下文下策略自身的分布进行对齐。通过这种方式，策略……（原文摘要在此处截断）

    arXiv:2605.22511v3 Announce Type: replace  Abstract: Outcome based reinforcement learning provides a simple and effective recipe for training search augmented reasoning agents. Recent work seeks further improvements through stronger external teachers, auxiliary process supervision, specialized reward shaping, and increasingly elaborate training pipelines. This raises a natural question: can agents continue improving by learning from their own successful experience? We present Search-E1, a simple self evolution framework that alternates vanilla GRPO with on policy self distillation (OPSD). After each GRPO round, Search-E1 mines sibling trajectories generated by the policy itself and exposes the search skeleton of an efficient successful trajectory, that is, the sequence of queries it issued, as privileged context. A token level forward KL objective then aligns the policy under its standard inference context with its own distribution under this privileged context. In this way, the policy
    
[^27]: IG-Search：用于搜索增强推理的步骤级信息增益奖励

    IG-Search: Step-Level Information Gain Rewards for Search-Augmented Reasoning

    [https://arxiv.org/abs/2604.15148](https://arxiv.org/abs/2604.15148)

    该论文提出 IG-Search 强化学习框架，通过基于信息增益的步骤级奖励来衡量每次搜索查询的有效性，并借助逐 token 优势调制实现细粒度的步骤级信用分配，从而改进搜索增强推理。

    

    强化学习已成为训练大型语言模型执行搜索增强推理的有效范式。然而，现有方法依赖于轨迹级奖励，无法在 rollout 组内区分精确的搜索查询与模糊或冗余的搜索查询，并且当所有采样轨迹都失败时，梯度信号会坍缩到接近零。在本文中，我们提出了 IG-Search，这是一个引入基于信息增益的步骤级奖励的强化学习框架。对于每个搜索步骤，信息增益衡量检索到的文档相对于随机文档的反事实基线，能在多大程度上提高模型对标准答案的置信度，从而反映底层搜索查询的有效性。该信号通过 GRPO 中逐 token 的优势调制反馈到相应的搜索查询 token 上，实现了 rollout 内细粒度的步骤级信用分配。

    arXiv:2604.15148v2 Announce Type: replace  Abstract: Reinforcement learning has emerged as an effective paradigm for training large language models to perform search-augmented reasoning. However, existing approaches rely on trajectory-level rewards that cannot distinguish precise search queries from vague or redundant ones within a rollout group, and collapse to a near-zero gradient signal whenever every sampled trajectory fails. In this paper, we propose IG-Search, a reinforcement learning framework that introduces a step-level reward based on Information Gain (IG). For each search step, IG measures how much the retrieved documents improve the model's confidence in the gold answer relative to a counterfactual baseline of random documents, thereby reflecting the effectiveness of the underlying search query. This signal is fed back to the corresponding search-query tokens via per-token advantage modulation in GRPO, enabling fine-grained, step-level credit assignment within a rollout. Un
    
[^28]: 面向新闻推荐的用户兴趣分阶段演化建模

    Modeling Stage-wise Evolution of User Interests for News Recommendation

    [https://arxiv.org/abs/2603.10471](https://arxiv.org/abs/2603.10471)

    该论文提出一个统一框架，从全局和局部两个时间视角分别建模用户的长期偏好与短期兴趣的分阶段演化，以更好地捕捉动态变化的用户行为，从而提升个性化新闻推荐效果。

    

    个性化新闻推荐具有高度的时间敏感性，因为用户兴趣往往受新兴事件、热门话题以及不断变化的现实情境所驱动。这些动态特性使得模型不仅需要刻画反映稳定阅读习惯和高阶协同模式的长期偏好，还需要捕捉随时间快速变化的、依赖情境的短期兴趣。然而，大多数现有方法依赖于单一的静态交互图，难以在用户行为不断演变的过程中同时捕捉长期偏好模式和短期兴趣变化。为了应对这一挑战，我们提出了一个从全局和局部时间视角学习用户偏好的统一框架：全局偏好建模组件从整体交互图中捕捉长期协同信号，而局部偏好建模组件则将历史交互划分为不同的阶段……

    arXiv:2603.10471v2 Announce Type: replace-cross  Abstract: Personalized news recommendation is highly time-sensitive, as user interests are often driven by emerging events, trending topics, and shifting real-world contexts. These dynamics make it essential to model not only users' long-term preferences, which reflect stable reading habits and high-order collaborative patterns, but also their short-term, context-dependent interests that change rapidly over time. However, most existing approaches rely on a single static interaction graph, which struggles to capture both long-term preference patterns and short-term interest changes as user behavior evolves. To address this challenge, we propose a unified framework that learns user preferences from both global and local temporal perspectives. A global preference modeling component captures long-term collaborative signals from the overall interaction graph, while a local preference modeling component partitions historical interactions into 
    
[^29]: SAGE：面向深度研究智能体的科学文献检索基准测试与改进

    SAGE: Benchmarking and Improving Scientific Literature Retrieval for Deep Research Agents

    [https://arxiv.org/abs/2602.05975](https://arxiv.org/abs/2602.05975)

    该论文提出了SAGE基准（涵盖四个科学领域的1200个推理密集型查询、基于18万篇论文的语料库），评估并揭示了现有前沿深度研究智能体在特定领域语料库上难以全面识别相关科学文献的问题，并进一步探索改进其检索机制的方法。

    

    深度研究智能体通过自主搜索、浏览和综合在线来源的证据，在处理复杂查询方面展现出了强大的潜力。然而，它们的检索机制在很大程度上仍然是围绕专有的网络搜索API构建的，而许多现实世界的应用需要智能体在特定领域的语料库上运行，例如科学文献集合或专门的内部报告。这一差距提出了一个关键问题：深度研究智能体能否有效地在特定领域的语料库上运行？为了研究这个问题，我们聚焦于科学文献检索，并介绍了SAGE，这是一个涵盖四个科学领域、包含1200个推理密集型查询的基准测试，构建于一个由180,000篇论文组成的语料库之上。我们评估了七个前沿的深度研究智能体，发现所有系统都难以全面地识别相关论文。以开源智能体为骨干，我们进一步将BM25与基于嵌入的方法进行比较……

    arXiv:2602.05975v3 Announce Type: replace-cross  Abstract: Deep research agents have shown strong potential for complex queries by autonomously searching, browsing, and synthesizing evidence from online sources. However, their retrieval mechanisms are still largely built around proprietary web search APIs, while many real-world applications require agents to operate over domain-specific corpora such as scientific collections, or specialized internal reports. This gap raises a critical question: can deep research agents effectively operate over domain-specific corpora? To investigate this question, we focus on scientific literature retrieval and introduce SAGE, a benchmark of 1,200 reasoning-intensive queries across four scientific domains, built over a corpus of 180,000 papers. We evaluate seven frontier deep research agents and find that all systems struggle to comprehensively identify relevant papers. Using open-source agents as the backbone, we further compare BM25 with embedding-ba
    
[^30]: 传播相似性，缓解不确定性：面向多模态推荐的相似性传播增强不确定性方法

    Propagating Similarity, Mitigating Uncertainty: Similarity Propagation-enhanced Uncertainty for Multimodal Recommendation

    [https://arxiv.org/abs/2601.19198](https://arxiv.org/abs/2601.19198)

    该论文提出SPUMR框架，通过构建模态相似性图和协同相似性图细化表示，并利用不确定性感知偏好聚合模块自适应融合多模态特征，显式建模并缓解多模态推荐中的模态不确定性。

    

    多模态推荐（MMR）系统对现代平台至关重要，但常常受到模态特征中固有噪声和不确定性的困扰，例如模糊的图像、多样的视觉外观或含糊的文本。现有方法往往忽视这种模态特有的不确定性，导致特征融合效果不佳。此外，它们未能利用用户和物品之间丰富的相似性模式来细化表示及其相应的不确定性估计。为应对这些挑战，我们提出了一种新颖的框架——面向多模态推荐的相似性传播增强不确定性方法（SPUMR）。SPUMR 通过首先构建模态相似性图和协同相似性图，从内容和行为两个角度细化表示，从而显式地建模并缓解不确定性。随后，不确定性感知偏好聚合模块自适应地融合细化后的多模态特征，从而提升推荐效果。

    arXiv:2601.19198v2 Announce Type: replace  Abstract: Multimodal Recommendation (MMR) systems are crucial for modern platforms but are often hampered by inherent noise and uncertainty in modal features, such as blurry images, diverse visual appearances, or ambiguous text. Existing methods often overlook this modality-specific uncertainty, leading to ineffective feature fusion. Furthermore, they fail to leverage rich similarity patterns among users and items to refine representations and their corresponding uncertainty estimates. To address these challenges, we propose a novel framework, Similarity Propagation-enhanced Uncertainty for Multimodal Recommendation (SPUMR). SPUMR explicitly models and mitigates uncertainty by first constructing the Modality Similarity Graph and the Collaborative Similarity Graph to refine representations from both content and behavioral perspectives. The Uncertainty-aware Preference Aggregation module then adaptively fuses the refined multimodal features, ass
    
[^31]: FusID：面向生成式音乐推荐的模态融合语义ID

    FusID: Modality-Fused Semantic IDs for Generative Music Recommendation

    [https://arxiv.org/abs/2601.08764](https://arxiv.org/abs/2601.08764)

    FusID提出了一种模态融合的语义ID框架，通过多模态融合、表示学习和乘积量化三个组件，解决了现有独立模态分词方法中的跨模态冗余和模态交互捕捉不足的问题，从而提升生成式音乐推荐的效果。

    

    生成式推荐系统通过利用语义ID来表示物品，已取得显著进展。然而，现有对各模态独立进行分词的方法存在两个关键局限：（1）跨模态冗余降低了效率；（2）未能捕捉模态间交互，限制了物品的表示能力。我们提出了FusID，这是一种模态融合的语义ID框架，通过三个关键组件解决上述局限：（i）多模态融合，通过联合编码跨模态信息来学习统一的表示；（ii）表示学习，使频繁共同出现的物品嵌入彼此更接近，同时保持区分度并防止特征冗余；（iii）乘积量化，将融合后的连续嵌入转换为多个离散token，以缓解ID冲突。在多模态下一首歌推荐（即歌单……）任务上的评估表明（原文在此处截断）

    arXiv:2601.08764v2 Announce Type: replace  Abstract: Generative recommendation systems have achieved significant advances by leveraging semantic IDs to represent items. However, existing approaches that tokenize each modality independently face two critical limitations: (1) redundancy across modalities that reduces efficiency, and (2) failure to capture inter-modal interactions that limits item representation. We introduce FusID, a modality-fused semantic ID framework that addresses these limitations through three key components: (i) multimodal fusion that learns unified representations by jointly encoding information across modalities, (ii) representation learning that brings frequently co-occurring item embeddings closer while maintaining distinctiveness and preventing feature redundancy, and (iii) product quantization that converts the fused continuous embeddings into multiple discrete tokens to mitigate ID conflict. Evaluated on a multimodal next-song recommendation (i.e., playlist
    
[^32]: LLM-I2I：基于大语言模型的离线数据增强方法用于物品到物品检索

    LLM-I2I: Offline Data Augmentation with Large Language Models for Item-to-Item Retrieval

    [https://arxiv.org/abs/2512.21595](https://arxiv.org/abs/2512.21595)

    LLM-I2I提出了一种面向部署的离线数据增强框架，通过LLM生成器合成候选交互并用LLM判别器过滤不可靠样本，从而增强I2I检索对长尾物品的召回能力，且完全无需在线LLM推理。

    

    物品到物品（I2I）检索方法因其高效性和低服务延迟而被广泛应用于工业推荐系统中，然而稀疏的观测交互往往限制了其检索低频（长尾）物品的能力。我们提出了LLM-I2I，一个面向部署的离线数据增强框架，它利用大语言模型且不引入在线LLM推理。该框架首先用一个长尾感知的目标对LLM生成器进行微调，以合成候选交互，然后采用单独训练的LLM判别器来过滤不可靠的候选。保留下来的交互被用于重新训练现有的I2I模型，并物化为标准的倒排索引以供在线检索使用。我们在三个Amazon评论类别以及一个包含2.09亿用户、6800万物品和100亿交互的工业数据集上评估了LLM-I2I，采用BM25、BPR、YouTubeDNN和Swing作为代表性骨干模型。LLM-I2I显著提升了……

    arXiv:2512.21595v2 Announce Type: replace-cross  Abstract: Item-to-item (I2I) retrieval methods are widely used in industrial recommender systems because of their efficiency and low serving latency, yet sparse observed interactions often limit their ability to retrieve underrepresented items. We present \textbf{LLM-I2I}, a deployment-oriented offline data-augmentation framework that uses LLMs without introducing online LLM inference. It first fine-tunes an LLM generator with a long-tail-aware objective to synthesize candidate interactions and then employs a separately trained LLM discriminator to filter unreliable candidates. The retained interactions are used to retrain existing I2I models and materialize standard inverted indices for online retrieval. We evaluate LLM-I2I on three Amazon Review categories and an industrial dataset containing 209 million users, 68 million items, and 10 billion interactions, using BM25, BPR, YouTubeDNN, and Swing as representative backbones. LLM-I2I imp
    
[^33]: OPERA：一种强化学习增强的面向推理多跳检索的编排式规划器-执行器架构

    OPERA: A Reinforcement Learning--Enhanced Orchestrated Planner-Executor Architecture for Reasoning-Oriented Multi-Hop Retrieval

    [https://arxiv.org/abs/2508.16438](https://arxiv.org/abs/2508.16438)

    提出OPERA架构，通过强化学习增强的规划器-执行器编排机制实现检索与推理的深度耦合，有效解决面向推理的多跳检索中规划失效、检索欠佳和过滤不足三大难题。

    

    大型语言模型（LLM）和密集检索器的最新进展推动了检索增强生成（RAG）领域的显著进步。然而，现有方法在面向复杂推理的多跳检索任务中面临重大挑战：1）面向推理的规划能力不足：先前的方法难以针对复杂查询生成稳健的多步规划，因为基于规则的分解器在超出模板的问题上表现不佳。2）推理驱动的检索欠佳：相关方法采用的查询改写手段有限，导致迭代检索循环往往无法定位到黄金文档。3）推理引导的过滤不充分：主流方法缺乏细粒度的推理来有效地从噪声结果中过滤出显著信息，阻碍了检索知识的利用。从根本上说，这些局限性都源于当前RAG中检索与推理之间的弱耦合。

    arXiv:2508.16438v5 Announce Type: replace-cross  Abstract: Recent advances in large language models (LLMs) and dense retrievers have driven significant progress in retrieval-augmented generation (RAG). However, existing approaches face significant challenges in complex reasoning-oriented multi-hop retrieval tasks: 1) Ineffective reasoning-oriented planning: Prior methods struggle to generate robust multi-step plans for complex queries, as rule-based decomposers perform poorly on out-of-template questions. 2) Suboptimal reasoning-driven retrieval: Related methods employ limited query reformulation, leading to iterative retrieval loops that often fail to locate golden documents. 3) Insufficient reasoning-guided filtering: Prevailing methods lack the fine-grained reasoning to effectively filter salient information from noisy results, hindering utilization of retrieved knowledge. Fundamentally, these limitations all stem from the weak coupling between retrieval and reasoning in current RAG
    
[^34]: 生成式AI时代下的群组推荐系统再思考：从一次性推荐到对话式群组决策支持

    Rethinking Group Recommender Systems in the Era of Generative AI: From One-Shot Recommendations to Conversational Group Decision Support

    [https://arxiv.org/abs/2507.00535](https://arxiv.org/abs/2507.00535)

    本文指出现有群组推荐系统的一次性推荐模式可能偏离用户的真实需求与期望，并提出将群组决策研究的洞见与生成式AI的最新进展相结合，把群组推荐从一次性推荐转变为对话式的群组决策支持。

    

    早在二十五年前，关于如何设计面向用户群组而非个体用户的推荐系统，一些早期构想便已出现。自那时起，研究者们提出了大量算法方法来获取个体偏好、聚合这些偏好并生成群组推荐。然而，尽管研究成果颇丰，现实中真正投入使用的群组推荐系统却相对罕见。这一现象促使我们反思学术研究中的一些假设，特别是关于群组成员之间沟通如何展开、以及由推荐支持的决策应当如何做出的假设。在这篇文章中，我们认为其中一些假设及相应的系统设计可能并未完全符合用户的实际需求或期望。因此，我们提出了一个前瞻性视角，探讨如何将群组决策研究的洞见与生成式AI的最新进展（包括系统层面的……）相结合。

    arXiv:2507.00535v3 Announce Type: replace-cross  Abstract: More than twenty-five years ago, early ideas emerged on how to design systems that provide recommendations to groups of users rather than individuals. Since then, a wide range of algorithmic approaches has been proposed to elicit individual preferences, aggregate them, and generate group recommendations. However, despite this substantial body of work, relatively few examples of real-world group recommender systems are in use. This observation invites reflection on the assumptions of the academic research, particularly regarding how inter-group communication unfolds and how recommendation-supported decisions should be made. In this essay, we suggest that some of these assumptions and corresponding system designs may not fully align with users' needs or expectations. We therefore outline a forward-looking perspective that explores how insights from group-decision making research and recent advances in Generative AI, including sys
    
[^35]: BBQRec：面向多模态序列推荐的行为绑定量化

    BBQRec: Behavior-Bind Quantization for Multi-Modal Sequential Recommendation

    [https://arxiv.org/abs/2504.06636](https://arxiv.org/abs/2504.06636)

    提出BBQRec框架，通过在表示、量化和生成三个阶段强制实施结构化行为对齐，解决多模态序列推荐中偏好模式与模态噪声解耦不足以及码本语义信息丢失的问题。

    

    序列推荐越来越多地利用多模态信息（如文本和图像）来缓解交互稀疏性问题。近期的生成式方法通常将物品标记化为离散的语义ID，并自回归地预测下一个物品。然而，现有方法存在两个关键局限：（1）在标记化阶段，行为通常仅被视为辅助信号或软约束，未能从结构上将偏好模式与模态噪声解耦；（2）在生成阶段，仅保留离散ID而丢弃了底层的码本表示，切断了标记化阶段建立的语义联系。本文提出了面向多模态序列推荐的行为绑定量化框架（BBQRec），该框架在表示、量化和生成各阶段强制实施结构化的行为对齐。不同于以往依赖辅助正则化的方法，……

    arXiv:2504.06636v2 Announce Type: replace  Abstract: Sequential recommendation increasingly leverages multi-modal information (e.g., texts and images) to alleviate interaction sparsity. Recent generative approaches typically tokenize items into discrete semantic IDs and autoregressively predict the next item. However, existing approaches suffer from two key limitations: (1) in the tokenizer stage, behavior is often treated as an auxiliary signal or soft constraint, failing to structurally decouple preference patterns from modality noise; (2) in the generative stage, only discrete IDs are retained while the underlying codebook representations are discarded, severing the semantic link established during tokenization.   In this paper, we propose the Behavior-Bind Quantized framework for multi-modal Sequential Recommendation (BBQRec), which enforces structural behavior alignment across representation, quantization, and generation. Unlike prior methods that rely on auxiliary regularization,
    
[^36]: CARROT：面向RAG的学习型成本约束检索优化系统

    CARROT: A Learned Cost-Constrained Retrieval Optimization System for RAG

    [https://arxiv.org/abs/2411.00744](https://arxiv.org/abs/2411.00744)

    该论文提出CARROT系统，将检索优化建模为成本约束问题并采用蒙特卡洛树搜索方法，解决了现有RAG系统中块独立检索、效用非单调以及检索策略无法适应查询特点的三大挑战。

    

    大语言模型（LLM）在生成和推理任务中展现出令人印象深刻的能力，但在处理最新知识方面存在困难，导致不准确或幻觉。检索增强生成（RAG）通过检索外部知识并将其融入输入提示中缓解了这一问题。特别是，由于LLM的上下文窗口限制和长上下文幻觉，通常只检索最相关的“块”。然而，当前的RAG系统面临三个关键挑战：（1）块通常是独立检索的，没有考虑它们之间的关系，例如冗余和排序；（2）块的效用是非单调的，因为添加更多块可能会降低质量；（3）检索策略无法适应不同查询的独特特征。为了克服这些挑战，我们设计了一个面向RAG的成本约束检索优化框架。我们采用蒙特卡洛树搜索……

    arXiv:2411.00744v3 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) have demonstrated impressive ability in generation and reasoning tasks but struggle with handling up-to-date knowledge, leading to inaccuracies or hallucinations. Retrieval-Augmented Generation (RAG) mitigates this by retrieving and incorporating external knowledge into input prompts. In particular, due to LLMs' context window limitations and long-context hallucinations, only the most relevant "chunks" are retrieved. However, current RAG systems face three key challenges: (1) chunks are often retrieved independently without considering their relationships, such as redundancy and ordering; (2) the utility of chunks is non-monotonic, as adding more chunks can degrade quality; and (3) retrieval strategies fail to adapt to the unique characteristics of different queries. To overcome these challenges, we design a cost-constrained retrieval optimization framework for RAG. We adopt a Monte Carlo Tree Searc
    

