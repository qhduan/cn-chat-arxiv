# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [OpenEmbed: A Family of Frontier Multimodal Embedding Models with Open Data, Code, and Weights](https://arxiv.org/abs/2612.02432) | OpenEmbed是一个完全开放后训练数据、代码和权重的前沿多模态嵌入模型家族（0.8B-9B），其性能匹敌甚至超越谷歌、亚马逊等工业界领先模型。 |
| [^2] | [VMFSTREAM: An Online Memory for Story Discovery That Adapts to the News Stream at Two Time Scales](https://arxiv.org/abs/2612.02360) | 提出VMFSTREAM双时间尺度在线故事发现系统，通过离线适配句子编码器与von Mises-Fisher节点的无梯度流式更新，在数据流上零训练的情况下，以仅1.3 MB的状态和单CPU线程即可超越GPU上的现有方法。 |
| [^3] | [Symbolic Category Entropy: A New Entropy Metric for Order-Sensitive Narrative Semantics](https://arxiv.org/abs/2612.02310) | 该论文提出符号类别熵（SE）这一信息论度量，通过衡量由词或短语索引的语义母题集中度来敏感检测文本顺序打乱造成的语义破坏，在《创世记》与《魔戒》两个数据集上是唯一同时在词序和句序打乱测试中达到强检测水平（d ≥ 1.5）的方法，优于七种主流 NLP 方法。 |
| [^4] | [GovernRAG: Governance of Retrieval and Response Generation](https://arxiv.org/abs/2612.02208) | 提出了 GovernRAG 治理层，通过知识范围契约和接地契约，在源文档与派生索引发生变化时保持 RAG 系统人工部署审批的范围约束，确保检索与响应生成始终处于受控状态。 |
| [^5] | [Select Sentences, Not Reasoning Chains: Efficient Evidence Completion via Selective Feedback Retrieval](https://arxiv.org/abs/2612.02064) | 论文提出选择性反馈检索（SFR），一种轻量级两遍框架，通过从首轮检索结果中选取关键句子并对查询向量做微小调整执行一次补充检索，高效补全多文档问答中缺失的桥接证据，避免了基于LLM的迭代搜索带来的高延迟。 |
| [^6] | [Personalized Query Suggestion via Reinforcement Learning with a Production Search Engine in the Loop](https://arxiv.org/abs/2612.02013) | 该论文提出将生产搜索引擎直接作为强化学习的训练环境，通过以搜索结果对用户未来兴趣的覆盖程度作为奖励信号，训练小型LLM生成个性化查询建议，显著提升了实际搜索场景中的推荐效果。 |
| [^7] | [D-ACR: Dialogue-Aware Context Retrieval for Long-Term Conversational Memory](https://arxiv.org/abs/2612.01976) | 提出 D-ACR 方法，通过将 Kadane 最大子数组算法适配到对话领域，在查询时动态识别相关对话片段，克服了传统离线构建检索单元无法适应查询需求的局限。 |
| [^8] | [KuaFu-Credit: Reward-Penalty Decoupling and Turn-Level Differencing for Credit Assignment in Long-Horizon RL with Lifelong User Memory](https://arxiv.org/abs/2612.01942) | 提出KuaFu-Credit框架，通过奖励-惩罚解耦与反事实回合级差分，解决了终身用户记忆长程多轮强化学习中的回合级信用分配难题。 |
| [^9] | [Constraint-Gated Recommendation for Patient-Oriented Health Recommender Systems: A Unified Formal Framework and a Simulation Study](https://arxiv.org/abs/2612.01939) | 本文将推荐系统的三种主流任务表述统一到同一形式化框架下进行比较，并提出CG-Hybrid约束门控混合方法——先用知识库中的硬性临床约束过滤出安全候选集再进行排序，从而为面向患者的健康推荐系统提供安全、可解释且能应对冷启动的推荐方案。 |
| [^10] | [Weighted Intra-Text Coherence as a Measure of Topic Models' Interpretability](https://arxiv.org/abs/2612.01863) | 该论文提出了一种通过对训练文本中相邻词对的关联分数按主题后验概率加权平均来计算文本内一致性的新方法，以评估主题模型区分文档中不同主题对象的可解释性。 |
| [^11] | [AdLoop: An Agentic Feedback Loop for Domain-Specific LLMs Post-Training in Local-Life Service Advertising](https://arxiv.org/abs/2612.01814) | 本文提出AdLoop，一个面向本地生活服务广告场景的智能体反馈闭环框架，通过端到端地自动化监督数据构建、评估驱动的修订、错误分析与数据精炼，解决领域语义隐含导致的专用大语言模型后训练难题。 |
| [^12] | [BASIS: Bridging Hard and Soft Semantic IDs for Graph-based Recommendation](https://arxiv.org/abs/2612.01761) | BASIS提出了一种知识图谱引导的层次化语义ID框架，将知识图谱视为关系教师，通过冻结-自适应双接口将其语义迁移到基于图的推荐中，从而弥补了知识图谱关系覆盖不均以及纯内容量化无法保留图谱关系的缺陷。 |
| [^13] | [Aligning Where It Matters: Critical-Branch Preference Optimization for LLM-based Generative Recommendation](https://arxiv.org/abs/2612.01649) | 该论文通过细粒度分析发现预训练LLM在生成式推荐中的优势集中于SID的早期层级，并据此提出针对关键分支的偏好优化方法，以克服标准DPO与自回归SID生成之间的不匹配，从而显式优化最关键的早期SID决策。 |
| [^14] | [Semantic IDs Are Interfaces: Stability-Constrained Evolution for Continual Generative Recommendation](https://arxiv.org/abs/2612.01572) | 本文提出“稳定性约束的语义ID演化”这一持续推荐新问题，指出语义ID本质上是动态物品目录与生成式推荐模型之间的接口，无约束刷新语义ID会迁移高频物品的token目标、扰动历史序列并浪费计算，因此需在排序效用与接口迁移成本之间进行联合优化。 |
| [^15] | [RADA: Residual-Aware Dual Adaptation for Online Traffic Allocation in E-Commerce](https://arxiv.org/abs/2612.01571) | RADA提出了一种轻量级的残差感知双重自适应框架，通过将请求时决策与周期性对偶更新解耦，并结合自适应预条件与残差感知修正机制，高效解决了电商大规模在线流量分配中短视建模、计算开销高和缺乏前瞻性的问题。 |
| [^16] | [Yuanbao-Reranker v1.5: Joint Pruning of FFN Width, Attention Heads, and Layer](https://arxiv.org/abs/2612.01429) | 该论文提出Yuanbao-Reranker v1.5，通过联合剪枝FFN通道宽度、注意力头（含GQA组）与解码器层，并结合排序感知的恢复训练，在保持重排序精度几乎不变的前提下，将参数量减少31–41%、解码器FLOPs减少39–49%。 |
| [^17] | [Retrieval Fairness vs. Generation Fairness: An Analysis with Fair Ranking Data from NTCIR and TREC](https://arxiv.org/abs/2612.01339) | 该研究基于 NTCIR 与 TREC 的公平排序数据，使用 GFR 框架对比了检索阶段与生成阶段的群体公平性，发现生成阶段公平性整体更低，且生成过程可能改变检索系统间的公平性排序。 |
| [^18] | [Structure Diffusion Quantization: Learning Stable Coarse-to-Fine Semantic IDs for Generative Recommendation](https://arxiv.org/abs/2612.01219) | 该论文提出结构扩散量化（SDQ），将残差量化的各阶段视为不同时间步上的离散化图扩散，从而解决残差量化在层级性保证与训练稳定性两方面的根本缺陷，为生成式推荐学习稳定且由粗到细的物品语义ID。 |
| [^19] | [EGBO: Execution-Grounded Blueprint Optimization via Reinforcement Learning for RAG](https://arxiv.org/abs/2612.01200) | 该论文提出EGBO强化学习框架，通过预先让冻结推理器执行候选蓝图以建立静态的问题局部效用缓存，并在RL阶段用相似度匹配复用这些缓存，将一次性执行校准与重复策略优化解耦，从而高效训练紧凑规划器生成结构化推理蓝图，优化RAG对检索证据的组织利用。 |
| [^20] | [Agent-R: Making More Evidence Matter in Agentic Multi-Path Recommendation](https://arxiv.org/abs/2612.01134) | 提出 Agent-R 多智能体推荐框架，通过规划智能体协调异构推荐路径，结合候选考量与上下文偏好细化两个互补过程，将丰富的多路径推荐证据有效转化为个性化推荐决策。 |
| [^21] | [Benchmarking Small Language Models for Legal Retrieval-Augmented Generation: Structural Validity, Citation Compliance, and Inference Efficiency](https://arxiv.org/abs/2612.01130) | 本研究在基于BM25检索与llama.cpp推理的本地法律RAG流水线中，对五个小型语言模型在结构有效性、引用合规性与推理效率方面进行了基准测试。 |
| [^22] | [Scenario- and Value-Aware Model Scaling for Ad Ranking on Heterogeneous Traffic](https://arxiv.org/abs/2612.00834) | 提出Moira框架，通过多场景混合器在异构广告流量下协同设计模型表达能力与推理资源分配，实现场景与价值感知的模型缩放。 |
| [^23] | [SiftMax: Progressive MaxSim Reranking with Quantization Bounds for Multi-vector Retrieval](https://arxiv.org/abs/2612.00706) | SiftMax通过组合量化内积边界构建词元级与文档级MaxSim边界，先以1比特编码粗筛候选再选择性提升精度，并借助质心优化与查询边界传播强化剪枝，大幅降低多向量检索重排阶段的计算开销。 |
| [^24] | [Spatial Precedent as Generative Resource: A Retrieval and Adaptation Framework for Residential Floor Plan Design](https://arxiv.org/abs/2612.00528) | 该论文提出一个将8万个人工设计的住宅平面图转化为生成资源的检索与适配框架，通过64维描述符编码、最近邻检索、ARAP变形适配与几何感知精细化，提供了相比黑盒生成模型更透明、可追溯设计知识的住宅平面图生成方案。 |
| [^25] | [Beyond Global Top-k: Certified Soft Aggregation over Semantic Facets](https://arxiv.org/abs/2612.00507) | 该论文揭示全局top-k检索无法保证语义分面覆盖度，并首次将分组softmax聚合形式化为数据库算子，实现了带认证误差界的高效分面聚合。 |
| [^26] | [LeanExplore Bench: A Benchmark for Lean 4 Declaration Search](https://arxiv.org/abs/2612.00494) | 提出了LeanExplore Bench，一个包含3,200个、涵盖四种类型的Mathlib查询的Lean 4声明搜索基准测试，并评估了多个搜索引擎的性能，其中基于该基准开发集设计的Lumen以MRR@10达92.5的表现领先。 |
| [^27] | [Source Exclusion and Datamarking in Scientific Claim Verification under Prompt Injection](https://arxiv.org/abs/2612.00409) | 论文发现提示注入式的来源排除指令会诱使事实核查模型遗漏证据来源并给出错误判定，而对来源文本进行数据标记并结合系统级指导能大幅缓解此类失败（从11个错误判定降至几乎消除）。 |
| [^28] | [Approximate Reverse Indexing for Ephemeral Content Retrieval](https://arxiv.org/abs/2612.00284) | 该论文提出近似反向索引（ARI），利用直播发布速率与查询速率的不对称性，在发布时通过静态种子索引生成倒排列表、在查询时辅以1-NN查找，同时满足直播推荐对新鲜度、长尾覆盖率和低计算成本的要求，并在YouTube Live中将条目命中率提升了一倍以上。 |
| [^29] | [From Category to Venue: Progressive Category-Collaborative Semantics Aligned Generative POI Recommendation](https://arxiv.org/abs/2611.41578) | 提出AlignGPR框架，通过双重类别-协同分词将POI类别知识和用户-POI协同语义编码进语义标识符，实现“类别→意图→行为”的渐进式语义对齐，弥合用户移动意图与行为模式间的脱节，提升基于大语言模型的生成式POI推荐效果。 |
| [^30] | [Jev-GR: Autoregressive Semantic ID Prediction with a Decision LLM for Generative Recommendation](https://arxiv.org/abs/2611.41084) | Jev-GR提出了一种基于Qwen大语言模型与OpenJev初始化适配器的生成式推荐方法，通过逐符号自回归预测语义ID、深度特定投影打分、分支位置平均损失的监督微调以及基于路径累积对数概率的束搜索来提升对未见物品的排序效果。 |
| [^31] | [Adapting Graph Construction with Learned Matrices for Cross-Modal Vector Search](https://arxiv.org/abs/2611.40712) | 提出了一种名为Matrix的基于图的索引，通过学习对称正定矩阵在图构建中自适应调整距离，并证明成对变换可在图修复时保持原始查询距离，从而提升跨模态（OOD）向量搜索的效率。 |
| [^32] | [KnowMe Paper Radar: Lightweight Discovery of Promising Papers in the Age of Autoresearch](https://arxiv.org/abs/2611.23702) | KnowMe Paper Radar 是一个无需 LLM 推理的轻量级论文发现工具，它综合主题相关性、时效性、作者研究历史、合作路径和机构背景等多源证据生成个性化阅读优先级，帮助研究者快速筛选潜力论文，并将重复上下文准备速度提升三倍以上。 |
| [^33] | [Ontology-Guided Knowledge Graph Construction and Robust Evidence Retrieval for Indian Knowledge Systems](https://arxiv.org/abs/2611.14050) | 本文提出了一种面向印度知识体系的本体引导知识图谱构建与检索流水线，将大模型抽取的类型化实体和关系链接到原始文本证据，并通过语义接地、有界图遍历、词法锚点、关系向量搜索与段落重排序的组合检索，在 Dhara Bench 上取得优于单向量检索的证据检索效果，多跳问题 MRR@20 达到 0.8722。 |
| [^34] | [Fidelity Synopses: Pre-Execution Plan Selection for Approximate Vector Search](https://arxiv.org/abs/2610.41407) | 该论文提出“忠实度摘要”方法，借鉴关系型数据库的离线摘要思想，在执行前预测各近似向量搜索配置的忠实度，从而为每个查询动态选择满足其需求的最低成本配置，在典型场景下可将近似搜索成本减半。 |
| [^35] | [InitGen: Candidate Generation for Interaction Initiation in Intelligent Assistants](https://arxiv.org/abs/2609.11953) | InitGen 是一个部署于 OPPO 小布助手的候选生成框架，它联合生成一组候选查询，并通过基于用户活跃度和下游排序得分的加权偏好优化，解决了用户反馈不完整且难以归因到单个查询的难题。 |
| [^36] | [hLLM: Single Pass Decoding for Generative Reranking](https://arxiv.org/abs/2609.01807) | 提出hLLM，通过轻量自注意力头从LLM预填充隐状态读取项目-位置得分矩阵，并用匈牙利算法求最优二分匹配，在O(1)次前向传播内一次性解码全部N个序数，从而将生成式重排序的解码从逐token自回归生成变为常数次前向传播，且天然保证输出为有效排序。 |
| [^37] | [MultiGlobeQA: A Multilingual and Globally Diverse Benchmark for Geospatial Reasoning](https://arxiv.org/abs/2608.03882) | MultiGlobeQA是一个包含46,060个问答对、覆盖201个国家和地区、支持17种语言的多语言地理空间推理基准，其基于执行的标准答案揭示了LLMs在几何与拓扑空间计算上的严重不足。 |
| [^38] | [MGRetrieval: Memory-Guided Reflective Retrieval for Long-Term Dialogue Agents](https://arxiv.org/abs/2605.27437) | 该论文提出了MGRetrieval，一种面向长期对话代理的渐进式检索方法，通过提取查询意图线索并在意图特定的记忆区域中进行检索，从而克服无关查询内容导致的排序偏差，并降低反思式重复检索带来的开销。 |
| [^39] | [UxSID: Semantic-Aware User Interests Modeling for Ultra-Long Sequence](https://arxiv.org/abs/2605.09040) | UxSID 通过语义 ID 与双层注意力机制构建语义组共享兴趣记忆，为超长用户行为序列建模提供兼顾效率与效果的第三条路径，实现 SOTA 性能并在大规模广告 A/B 测试中带来 0.337% 的收入提升。 |

# 详细

[^1]: OpenEmbed：具有开放数据、代码和权重的领先多模态嵌入模型家族

    OpenEmbed: A Family of Frontier Multimodal Embedding Models with Open Data, Code, and Weights

    [https://arxiv.org/abs/2612.02432](https://arxiv.org/abs/2612.02432)

    OpenEmbed是一个完全开放后训练数据、代码和权重的前沿多模态嵌入模型家族（0.8B-9B），其性能匹敌甚至超越谷歌、亚马逊等工业界领先模型。

    

    工业界实验室仅通过专有API（如谷歌、亚马逊、字节跳动）或开放权重（如阿里巴巴、腾讯、英伟达）提供领先的多模态嵌入模型，而不公开其完整的后训练数据、训练配方和代码。我们提出了OpenEmbed，这是一个包含0.8B至9B规模多模态嵌入模型的家族，具有前沿竞争力的性能和完全开放的后训练过程。该模型家族基于Qwen3.5骨干网络构建，使用了122个数据集（5100万条精心筛选的查询-目标对），我们的两阶段训练方案将对比学习与解耦蒸馏相结合。在2B至9B规模范围内，OpenEmbed在MMEB-V2基准上匹敌或接近领先的工业界模型，在36个图像任务上获得81.1分（其中grounding任务达到97.6的最先进水平），9B模型在24个视觉文档任务上获得82.4分。OpenEmbed-2B在图像任务上超过此前最强的完全开放2B模型（VLM2Vec-V2）14分，在视觉文档任务上超过11分。OpenEmbed-9B还超越了谷歌、亚马逊和Voyage API的公开基准测试结果。

    arXiv:2612.02432v1 Announce Type: cross  Abstract: Industry labs offer leading multimodal embedding models only via proprietary APIs (e.g., Google, Amazon, ByteDance) or open weights (e.g., Alibaba, Tencent, NVIDIA), without releasing their full post-training data, recipes, and code. We present OpenEmbed, a family of 0.8B-9B multimodal embedding models with frontier-competitive performance and fully open post-training. Built on Qwen3.5 backbones over 122 datasets (51M curated query-target pairs), our two-stage recipe pairs contrastive learning with decoupled distillation. Across 2B-9B, OpenEmbed matches or approaches leading industry models on MMEB-V2, scoring 81.1 on its 36 image tasks (including a state-of-the-art 97.6 on grounding) and 82.4 on 24 visual-document tasks at 9B. OpenEmbed-2B exceeds the strongest prior fully open 2B model (VLM2Vec-V2) by 14 points on images and 11 on visual documents. OpenEmbed-9B also surpasses public benchmark results for Google, Amazon, and Voyage AP
    
[^2]: VMFSTREAM：一种在两个时间尺度上自适应新闻流的在线故事发现记忆

    VMFSTREAM: An Online Memory for Story Discovery That Adapts to the News Stream at Two Time Scales

    [https://arxiv.org/abs/2612.02360](https://arxiv.org/abs/2612.02360)

    提出VMFSTREAM双时间尺度在线故事发现系统，通过离线适配句子编码器与von Mises-Fisher节点的无梯度流式更新，在数据流上零训练的情况下，以仅1.3 MB的状态和单CPU线程即可超越GPU上的现有方法。

    

    在线故事发现是指在新闻文章到达时将它们分组为故事。我们提出了vmfstream，这是一种在两个时间尺度上运行的在线记忆：一是在与测试数据不相交年份的事件上对其句子编码器进行一次性离线适配，二是对von Mises-Fisher节点进行无梯度更新，这些节点随每篇到达的文章积累并遗忘充分统计量。只需在开发流上选定一个配置，并对每个测试集运行一次，它在News14、WCEP18和WCEP19上分别达到B-cubed F1 0.899、0.861和0.877，在所有指标和测试集上均超过SCStory和HRSTORY，尽管它使用了SCStory未使用的事件标签。它在数据流上不进行任何训练：在单个CPU线程上，其运行速度是在GPU上运行的SCStory的三倍，状态大小仅为1.3 MB，而后者为260至480 MB。为消除对标注开发数据的需求，它也可以每日根据聚类轮廓系数来选择粒度，以超过百倍的成本达到相同水平。

    arXiv:2612.02360v1 Announce Type: cross  Abstract: Online story discovery groups news articles into stories as they arrive. We present vmfstream, an online memory operating at two time scales: a one-time offline adaptation of its sentence encoder on the events of a disjoint year, and gradient-free updates of von Mises-Fisher nodes that accumulate and forget sufficient statistics with every incoming article. With one configuration chosen on a development stream and one run per test set, it reaches B-cubed F1 0.899, 0.861 and 0.877 on News14, WCEP18 and WCEP19, above SCStory and HRSTORY on every metric and test set, though with event labels SCStory does not use. It trains nothing on the stream: on one CPU thread it runs three times faster than SCStory on a GPU, with 1.3 MB of state against 260 to 480 MB. To remove the need for labelled development data, it can instead choose its granularity daily from the silhouette of its clusters, reaching the same level at over a hundred times the cos
    
[^3]: 符号类别熵：一种面向顺序敏感叙事语义的新熵度量

    Symbolic Category Entropy: A New Entropy Metric for Order-Sensitive Narrative Semantics

    [https://arxiv.org/abs/2612.02310](https://arxiv.org/abs/2612.02310)

    该论文提出符号类别熵（SE）这一信息论度量，通过衡量由词或短语索引的语义母题集中度来敏感检测文本顺序打乱造成的语义破坏，在《创世记》与《魔戒》两个数据集上是唯一同时在词序和句序打乱测试中达到强检测水平（d ≥ 1.5）的方法，优于七种主流 NLP 方法。

    

    许多现有的、被冠以“语义”之名的自然语言处理（NLP）方法在文本被打乱后无法检测到意义的破坏，暴露出计算语义学中的判别效度缺口。我们提出符号类别熵（SE 或 SΣ），一种从信息论角度度量母题集中度的指标。母题被定义为由特定标记（词或短语）索引的语义类别。符号类别熵追踪了语义学中一个重要的理论构念：由 Lubomir Dolezel 理论化的叙事语义母题结构。我们在两个数据集——《创世记》1-3 章（钦定版圣经）和托尔金的《魔戒同盟》上，对七种广泛使用的 NLP 方法以及 SE 应用了打乱测试。在句子打乱任务中，没有任何对比方法达到强检测水平（d ≥ 1.5）；SE 是唯一达到该水平的方法（d = 1.70，《魔戒》数据集），也是唯一同时在词打乱和句子打乱两种任务中均达到强检测水平的方法。

    arXiv:2612.02310v1 Announce Type: new  Abstract: Many existing Natural Language Processing (NLP) methods described as semantic fail to detect the destruction of meaning when text is shuffled, exposing a discriminant validity gap in computational semantics. We introduce Symbolic Category Entropy (SE or S$\Sigma$, a metric that information-theoretically measures motif concentration. Motifs are defined as semantic categories indexed by certain tokens (words or phrases). Symbolic Category Entropy tracks an important theoretical construct for semantics: the narrative semantic motif structures theorized by Lubomir Dolezel. A Shuffle Test is applied to seven widely-used NLP methods and to SE on two datasets, Genesis 1-3 (KJV) and Tolkien's The Fellowship of the Ring. No comparison method achieves Strong detection (d >= 1.5) on sentence-shuffle; SE is the only method to do so (d = 1.70, LOTR), and the only method achieving Strong on both word-shuffle and sentence-shuffle simultaneously. Symbol
    
[^4]: GovernRAG：检索与响应生成的治理

    GovernRAG: Governance of Retrieval and Response Generation

    [https://arxiv.org/abs/2612.02208](https://arxiv.org/abs/2612.02208)

    提出了 GovernRAG 治理层，通过知识范围契约和接地契约，在源文档与派生索引发生变化时保持 RAG 系统人工部署审批的范围约束，确保检索与响应生成始终处于受控状态。

    

    工业维护助手使用检索增强生成（RAG）技术，基于设备手册、标准操作程序、检查报告和故障排除记录来回答问题。访问感知检索、文档版本管理、证据追踪、接地校验和拒答机制虽然能应对各自的故障模式，但当源文档及其派生索引发生变化时，这些方法无法共同保持人工部署审批所界定的范围。GovernRAG 引入了一个包含两个契约的治理层。知识范围契约记录一个不可变的部署快照，其中包括已批准的文档与文本块标识符、源文件哈希值、逻辑索引清单以及检索设置。在证据到达重排序器或语言模型之前，稠密检索和稀疏检索都被限制在该快照范围内。一旦源文档或索引出现不匹配，该契约将被标记为过期，并阻断推理过程，直至人工重新审批。接地契约评估证据的充分性

    arXiv:2612.02208v1 Announce Type: new  Abstract: Industrial maintenance assistants use Retrieval-Augmented Generation (RAG) to answer questions from equipment manuals, standard operating procedures, inspection reports, and troubleshooting records. Access-aware retrieval, document versioning, evidence tracking, grounding checks, and abstention address individual failure modes, but do not jointly preserve the scope of a human deployment approval as sources and their derived indexes change. GovernRAG introduces a governance layer with two contracts. The Knowledge-Scope Contract records an immutable deployment snapshot of approved document and chunk identifiers, source-file hashes, logical index manifests, and retrieval settings. Dense and sparse retrieval are restricted to this snapshot before evidence reaches the reranker or language model. A source or index mismatch marks the contract stale and blocks inference until human reapproval. The Grounding Contract assesses evidence sufficiency
    
[^5]: 选择句子，而非推理链：通过选择性反馈检索实现高效证据补全

    Select Sentences, Not Reasoning Chains: Efficient Evidence Completion via Selective Feedback Retrieval

    [https://arxiv.org/abs/2612.02064](https://arxiv.org/abs/2612.02064)

    论文提出选择性反馈检索（SFR），一种轻量级两遍框架，通过从首轮检索结果中选取关键句子并对查询向量做微小调整执行一次补充检索，高效补全多文档问答中缺失的桥接证据，避免了基于LLM的迭代搜索带来的高延迟。

    

    多文档问答需要检索出一套完整的支持文档，然而初始检索可能会返回许多相关文档，却遗漏关键的桥接性文档，导致证据集合不完整。仅仅在问题不变的情况下检索更多文档往往无法填补这一空缺，因为缺失的文档可能与问题几乎没有重叠。现有的稠密伪相关反馈（PRF）方法利用检索到的段落来优化查询，但其目标是总体相关性而非缺失的证据；而大语言模型（LLM）智能体虽能引导迭代式搜索，却会带来数秒的生成延迟。我们提出了选择性反馈检索（SFR），这是一个基于冻结编码器和文档索引的轻量级两遍框架。SFR从第一遍检索结果中选取少量信息量丰富的句子，将其与问题一起编码，并施加一个较小的查询向量调整，从而进行一次补充检索。在HotpotQA、2WikiMul……（摘要不完整）

    arXiv:2612.02064v1 Announce Type: new  Abstract: Multi-document question answering requires retrieving a complete set of supporting documents, yet initial retrieval can return many relevant documents while missing a critical bridging piece, leaving the evidence set incomplete. Simply retrieving more documents with the unchanged question rarely fills this gap, as a missing document may share little overlap with the question. Existing dense pseudo-relevance feedback (PRF) methods refine queries using retrieved passages for general relevance rather than missing evidence, whereas large language model (LLM) agents guide iterative search but incur multi-second generation latency. We propose Selective Feedback Retrieval (SFR), a lightweight two-pass framework over a frozen encoder and document index. SFR selects a few informative sentences from first-pass results, encodes them with the question, and applies a small query-vector adjustment for one supplemental search. Across HotpotQA, 2WikiMul
    
[^6]: 基于强化学习与生产搜索引擎在线参与的个性化查询推荐

    Personalized Query Suggestion via Reinforcement Learning with a Production Search Engine in the Loop

    [https://arxiv.org/abs/2612.02013](https://arxiv.org/abs/2612.02013)

    该论文提出将生产搜索引擎直接作为强化学习的训练环境，通过以搜索结果对用户未来兴趣的覆盖程度作为奖励信号，训练小型LLM生成个性化查询建议，显著提升了实际搜索场景中的推荐效果。

    

    个性化查询推荐通过推荐符合用户兴趣的查询来引导用户进行搜索。以往的大多数工作只优化推荐查询本身的吸引力，但在实际生产环境中，查询还应返回用户认为有价值的搜索结果。在一个拥有持续增长游戏目录的大规模游戏平台上，我们通过强化学习训练一个小型大语言模型（LLM），根据用户近期的游戏历史生成查询建议，并将生产搜索引擎作为训练环境。每个查询的奖励取决于其搜索结果对用户未来游戏兴趣的覆盖程度，同时查询集合还会因其联合覆盖能力获得额外奖励。在未见过的用户和后续时间段上，训练后的模型相比初始模型将 Hit@10 和 Recall@10 分别提升了 9.5% 和 11.3%，而同时使用两种奖励进行训练使集合层面的 Recall@10 提升了 9.5%。这表明生产搜索引擎可以直接作为强化学习的训练环境。

    arXiv:2612.02013v1 Announce Type: cross  Abstract: Personalized query suggestion guides users toward what to search for by recommending queries tailored to their interests. Most prior work optimizes how appealing a suggested query is, but in production the query should also return search results the user finds valuable. On a large-scale gaming platform with a continually growing catalog, we train a small LLM to generate query suggestions from a user's recent play history via reinforcement learning, with the production search engine as the environment. Each query is rewarded by how well its search results cover the user's future game interests, and the query set is further rewarded for covering them jointly. On unseen users and later time periods, the trained model improves Hit@10 and Recall@10 by 9.5% and 11.3% over the initial model, and training with both rewards improves set-level recall@10 by 9.5%. This shows that a production search engine can serve directly as a training environm
    
[^7]: D-ACR：面向长期对话记忆的对话感知上下文检索

    D-ACR: Dialogue-Aware Context Retrieval for Long-Term Conversational Memory

    [https://arxiv.org/abs/2612.01976](https://arxiv.org/abs/2612.01976)

    提出 D-ACR 方法，通过将 Kadane 最大子数组算法适配到对话领域，在查询时动态识别相关对话片段，克服了传统离线构建检索单元无法适应查询需求的局限。

    

    AI 助手如今会积累跨越数天、数月甚至数年的对话历史，这使得对过去上下文的检索对于生成有依据的回答变得至关重要。用户可能会从先前的交互中寻找特定细节，既可以通过历史搜索显式进行，也可以在正在进行的对话中隐式进行。与 RAG 设置中典型的文档检索不同，对话历史构成了一个连贯的顺序性语篇，其中每句话的含义依赖于其周围的上下文。现有方法通过分段、摘要或混合记忆构建来构造对话检索单元，但这些单元是离线构建的，因此无法适应当前查询所表达的信息需求。我们提出了 D-ACR（对话感知上下文检索），它通过 KadaneDial 在查询时动态识别相关片段，KadaneDial 是我们针对对话领域对 Kadane 最大子数组算法的适配。在四个对话（基准）上……（摘要被截断）

    arXiv:2612.01976v1 Announce Type: new  Abstract: AI assistants now accumulate conversation history spanning days, months, or years, making retrieval of past context essential for grounded responses. Users may seek specific details from prior interactions, either explicitly through history search or implicitly during ongoing conversations. Unlike typical document retrieval in RAG settings, dialogue history forms a coherent sequential discourse in which the meaning of an utterance depends on its surrounding context. Existing approaches construct dialogue retrieval units through segmentation, summarization, or hybrid memory construction, but these units are constructed offline and therefore cannot adapt to the information needs expressed by the current query. We propose D-ACR (Dialogue-Aware Context Retrieval), which dynamically identifies relevant segments at query time via KadaneDial, our adaptation of Kadane's maximum-subarray algorithm to the dialogue domain. Across four conversationa
    
[^8]: KuaFu-Credit：面向终身用户记忆长程强化学习信用分配的奖励-惩罚解耦与回合级差分方法

    KuaFu-Credit: Reward-Penalty Decoupling and Turn-Level Differencing for Credit Assignment in Long-Horizon RL with Lifelong User Memory

    [https://arxiv.org/abs/2612.01942](https://arxiv.org/abs/2612.01942)

    提出KuaFu-Credit框架，通过奖励-惩罚解耦与反事实回合级差分，解决了终身用户记忆长程多轮强化学习中的回合级信用分配难题。

    

    广告、推荐和商业智能体需要可复用的用户理解，然而隐式用户行为充满噪声且零散。终身用户记忆将这些行为提炼为可追溯的事实，并逐步将其聚合为结构化的记忆对象。这是一个长程、多轮的决策任务。传统的GRPO分配共享的轨迹级奖励，掩盖了各个回合的个体贡献，将继承记忆的分数带入其中，并将质量与惩罚纠缠在一起。我们提出KuaFu-Credit，一个奖励-惩罚解耦的框架，通过差分实现回合级信用分配。每个回合的优势将轨迹级基线与分别归一化的质量和惩罚差分相结合。反事实差分使用当前回合的输入重新评估前一回合的记忆对象，并将评估输入固定，以减少继承记忆和噪声带来的污染。

    arXiv:2612.01942v1 Announce Type: cross  Abstract: Advertising, recommendation, and commercial agents require reusable user understanding, yet implicit user behavior is noisy and fragmented. Lifelong user memory distills this behavior into traceable facts and incrementally aggregates them into structured memory objects. This is a long-horizon, multi-turn decision-making task. Conventional GRPO assigns a shared trajectory-level reward, obscuring individual turns' contributions, carrying over scores from inherited memory, and entangling quality with penalties. We propose KuaFu-Credit, a reward-penalty-decoupled framework for turn-level credit assignment through differencing. Each turn's advantage combines a trajectory-level baseline with separately normalized quality and penalty differences. Counterfactual differencing re-evaluates the previous turn's memory objects using the current turn's input, holding the evaluation input fixed to reduce contamination from inherited memory and noise 
    
[^9]: 面向患者的健康推荐系统中的约束门控推荐：统一形式化框架与仿真研究

    Constraint-Gated Recommendation for Patient-Oriented Health Recommender Systems: A Unified Formal Framework and a Simulation Study

    [https://arxiv.org/abs/2612.01939](https://arxiv.org/abs/2612.01939)

    本文将推荐系统的三种主流任务表述统一到同一形式化框架下进行比较，并提出CG-Hybrid约束门控混合方法——先用知识库中的硬性临床约束过滤出安全候选集再进行排序，从而为面向患者的健康推荐系统提供安全、可解释且能应对冷启动的推荐方案。

    

    直接面向患者和非专业用户的健康推荐系统（HRS）必须给出不仅相关、而且在临床上安全且可解释的推荐，而其用户往往几乎没有或完全没有交互历史。推荐系统文献为推荐任务提供了三种形式化表述——评分预测、学习排序以及在知识模型中的语义检索——但它们通常采用互不兼容的符号体系来描述，并使用不同的标准进行评估，这使得人们难以决定如何在面向患者的系统中将它们结合起来。本文做出了三项贡献。首先，我们用统一的符号体系重新表述了这三种形式，并比较了它们的输入、目标、质量标准、冷启动行为与安全性保障。其次，我们提出了一种约束门控混合方法（CG-Hybrid）：由知识库中的硬性临床约束界定可接纳的候选集合，再由模糊知识效用……（原文摘要在此处截断）

    arXiv:2612.01939v1 Announce Type: new  Abstract: Health recommender systems (HRS) that address patients and lay users directly must produce recommendations that are not only relevant but clinically safe and explainable, often for users with little or no interaction history. The recommender-systems literature offers three formulations of the recommendation task - rating prediction, learning to rank, and semantic search in a knowledge model - but they are usually described with incompatible notation and evaluated with different criteria, which makes it hard to decide how to combine them in a patient-oriented system. This paper makes three contributions. First, we restate the three formulations in a single notation and compare their inputs, objectives, quality criteria, cold-start behaviour and safety guarantees. Second, we propose a constraint-gated hybrid (CG-Hybrid) in which hard clinical constraints from a knowledge base define the admissible candidate set, and a fuzzy knowledge utili
    
[^10]: 加权文本内一致性作为主题模型可解释性的度量

    Weighted Intra-Text Coherence as a Measure of Topic Models' Interpretability

    [https://arxiv.org/abs/2612.01863](https://arxiv.org/abs/2612.01863)

    该论文提出了一种通过对训练文本中相邻词对的关联分数按主题后验概率加权平均来计算文本内一致性的新方法，以评估主题模型区分文档中不同主题对象的可解释性。

    

    我们探讨了哪些一致性度量能够识别出可以区分文档中各个主题对象的模型和主题。为了度量文本内一致性，我们提出对训练文本中相邻词语的关联分数进行平均，并根据主题在两个位置上的后验概率对每对词的出现进行加权。我们在七个语料库上比较了24个模型，其中包括我们构建的RWGT-2026数据集——一个按学科标注的俄语维基百科文章集合。我们对每个模型的20个领域特定主题取主题级一致性的平均值。一个大语言模型对1300份留出文档进行了标注。文档中具有相同主题标签的词出现构成了主题链。符合条件的主题链至少包含两次词出现、具有足够的词汇覆盖率，并定义了主题概率。如果某个主题是唯一在主题链的词汇表内位置上具有最高平均后验概率的主题，则该主题主导该主题链。保持该主题不变，我们取其在所主导主题链中的平均值……

    arXiv:2612.01863v1 Announce Type: new  Abstract: We ask which coherence measures identify models and topics that distinguish the subjects in a document. To measure intra-text coherence, we propose averaging association scores for nearby words in training texts, weighting each pair occurrence by the topic's posterior probabilities at both positions. We compared 24 models in each of seven corpora, including our RWGT-2026 collection of Russian Wikipedia articles labeled by subject. We averaged topic-level coherence over each model's 20 domain-specific topics. A large language model annotated 1,300 held-out documents. Word occurrences with the same subject label in a document formed a thematic chain. Eligible chains had at least two occurrences, sufficient vocabulary coverage, and defined topic probabilities. A topic led a chain if it alone had the highest mean posterior probability over the chain's in-vocabulary positions. Keeping that topic fixed, we took its mean in the chain it led and
    
[^11]: AdLoop：面向本地生活服务广告领域专用大语言模型后训练的智能体反馈闭环

    AdLoop: An Agentic Feedback Loop for Domain-Specific LLMs Post-Training in Local-Life Service Advertising

    [https://arxiv.org/abs/2612.01814](https://arxiv.org/abs/2612.01814)

    本文提出AdLoop，一个面向本地生活服务广告场景的智能体反馈闭环框架，通过端到端地自动化监督数据构建、评估驱动的修订、错误分析与数据精炼，解决领域语义隐含导致的专用大语言模型后训练难题。

    

    大语言模型（LLMs）在关键概念和决策规则于通用语料库中代表性不足的专业领域中，往往难以做出可靠决策。本地生活广告正是这一挑战的典型例子：稀疏的广告线索使得关键业务语义——例如实际的决策者和履约约束——处于隐含状态。让大语言模型习得这类语义需要耗费大量人力的循环工作，包括监督数据构建、评估、错误分析和数据修订，这促使了基于智能体的方法的出现，用以自动化数据合成、数据精炼和模型弱点发现。然而，这些方法要么一次性生成监督数据而缺乏评估驱动的修订，要么在预定义的训练、评估和任务空间内运作，并依赖于基于任务级错误类别或自由形式能力描述的诊断方式。因此，它们无法形成从原始业务……开始的端到端反馈闭环（原文摘要在此处截断）。

    arXiv:2612.01814v1 Announce Type: new  Abstract: Large language models (LLMs) often struggle to make reliable decisions in specialized domains where key concepts and decision rules are underrepresented in general-domain corpora. Local-life advertising exemplifies this challenge: sparse ad cues leave critical business semantics---such as the actual decision maker and fulfillment constraints---implicit. Adapting LLMs to acquire such semantics requires labor-intensive cycles of supervision construction, evaluation, error analysis, and data revision, motivating agent-based methods that automate data synthesis, refinement, and weakness discovery. However, these methods either generate supervision in a single pass without evaluation-driven revision or operate within predefined training, evaluation, and task spaces and rely on diagnostics based on task-level error categories or free-form capability descriptions. Consequently, they cannot form an end-to-end feedback loop that starts from raw b
    
[^12]: BASIS：为基于图的推荐系统桥接硬语义ID与软语义ID

    BASIS: Bridging Hard and Soft Semantic IDs for Graph-based Recommendation

    [https://arxiv.org/abs/2612.01761](https://arxiv.org/abs/2612.01761)

    BASIS提出了一种知识图谱引导的层次化语义ID框架，将知识图谱视为关系教师，通过冻结-自适应双接口将其语义迁移到基于图的推荐中，从而弥补了知识图谱关系覆盖不均以及纯内容量化无法保留图谱关系的缺陷。

    

    知识图谱（KGs）通过显式的物品语义丰富了推荐系统，但其有效性取决于物品侧关系证据的覆盖范围与分布情况。在现实世界的知识图谱中，部分物品拥有丰富的语义邻域，而另一些物品则只有极少甚至没有任何有效的关系信息。现有的知识感知推荐器虽然改进了对已观测图结构的编码，但仍受限于原始知识图谱中可获取的关系。基于内容的语义ID（SIDs）提供了覆盖整个物品目录的离散表示，然而仅基于内容的量化无法保证保留由知识图谱所导出的物品间关系。BASIS是一个知识图谱引导的层次化语义ID框架，它将已观测的知识图谱视为关系教师，并通过冻结-自适应双接口将学习到的语义迁移到基于图的推荐中。BASIS首先从物品内容中学习残差语义编码，同时通过共享实体一致性和图级别对齐（将知识图谱语义融入其中）……

    arXiv:2612.01761v1 Announce Type: new  Abstract: Knowledge graphs (KGs) enrich recommender systems with explicit item semantics, but their effectiveness depends on the coverage and distribution of item-side relational evidence. In real-world KGs, some items have rich semantic neighborhoods, whereas others receive few or no informative relations. Existing knowledge-aware recommenders improve the encoding of observed graph structures, but remain constrained by the relations available in the original KG. Content-based Semantic IDs (SIDs) provide catalog-wide discrete representations, yet content-only quantization is not guaranteed to preserve KG-induced item relations. BASIS is a KG-guided hierarchical SID framework that treats the observed KG as a relational teacher and transfers the learned semantics to graph-based recommendation through a frozen--adaptive dual interface. BASIS first learns residual semantic codes from item content, while shared-entity consistency and graph-level alignm
    
[^13]: 在关键之处对齐：面向基于大语言模型生成式推荐的关键分支偏好优化

    Aligning Where It Matters: Critical-Branch Preference Optimization for LLM-based Generative Recommendation

    [https://arxiv.org/abs/2612.01649](https://arxiv.org/abs/2612.01649)

    该论文通过细粒度分析发现预训练LLM在生成式推荐中的优势集中于SID的早期层级，并据此提出针对关键分支的偏好优化方法，以克服标准DPO与自回归SID生成之间的不匹配，从而显式优化最关键的早期SID决策。

    

    生成式推荐越来越多地采用层次化语义ID（SID）来表示物品，并将下一个物品预测形式化为自回归的token生成任务。尽管预训练大语言模型（LLM）在基于SID的推荐中展现出强大潜力，但它们如何利用SID的内部结构仍缺乏充分理解。在本工作中，我们对基于LLM的生成式推荐中的层次化SID进行了细粒度分析。我们发现，预训练LLM的优势高度集中在SID的早期层级上，这些层级对于恢复物品语义既是充分的也是必要的，并且对于保留与行为相关的信息更为关键。这一发现促使我们通过偏好学习来显式优化早期的SID决策。然而，我们证明标准的直接偏好优化（DPO）与自回归SID生成方式并不匹配：后缀token同时引入了边际……（原文摘要至此被截断）

    arXiv:2612.01649v1 Announce Type: cross  Abstract: Generative recommendation increasingly represents items with hierarchical Semantic IDs (SIDs) and formulates next-item prediction as autoregressive token generation. While pretrained large language models (LLMs) have shown strong potential for SID-based recommendation, how they exploit the internal structure of SIDs remains insufficiently understood. In this work, we conduct a fine-grained analysis of hierarchical SIDs in LLM-based generative recommendation. We find that the advantage of pretrained LLMs is highly concentrated at early SID levels, which are both sufficient and necessary for recovering item semantics and are more critical for preserving behavior-relevant information. This observation motivates us to explicitly optimize early SID decisions through preference learning. However, we show that standard Direct Preference Optimization (DPO) is mismatched with autoregressive SID generation: suffix tokens introduce both margin-sc
    
[^14]: 语义ID即接口：面向持续生成式推荐的稳定性约束演化

    Semantic IDs Are Interfaces: Stability-Constrained Evolution for Continual Generative Recommendation

    [https://arxiv.org/abs/2612.01572](https://arxiv.org/abs/2612.01572)

    本文提出“稳定性约束的语义ID演化”这一持续推荐新问题，指出语义ID本质上是动态物品目录与生成式推荐模型之间的接口，无约束刷新语义ID会迁移高频物品的token目标、扰动历史序列并浪费计算，因此需在排序效用与接口迁移成本之间进行联合优化。

    

    生成式推荐模型将物品表示为离散的语义ID，并以token序列的形式生成推荐列表。这一设计使得物品标识符不再仅仅是记录工具：它们成为动态物品目录与自回归推荐器之间的面向模型的接口。在持续变化的环境中，刷新语义ID可以提升对新观测交互的适应能力，但同时也会导致旧的、高频物品的token目标发生迁移。这种迁移会扰动历史序列、削弱先前学习到的token-embedding对齐，并可能在得不到相称排序收益的情况下浪费大量计算资源。本文研究了“稳定性约束的语义ID演化”这一持续推荐问题，该问题联合优化排序效用与接口迁移成本。我们首先证明，无约束的语义ID演化会产生高支持度加权与头部物品的代码漂移（code churn），揭示了一种失配……

    arXiv:2612.01572v1 Announce Type: new  Abstract: Generative recommender models represent items as discrete semantic IDs and generate recommendation lists as token sequences. This design makes item identifiers more than bookkeeping devices: they become the model-facing interface between a dynamic catalog and an autoregressive recommender. In continual environments, refreshing semantic IDs can improve adaptation to newly observed interactions, but it can also migrate the token targets of old and frequent items. Such migration perturbs historical sequences, weakens previously learned token-embedding alignment, and can waste substantial computation without proportional ranking gains. This paper studies \emph{stability-constrained semantic ID evolution}, a continual recommendation problem that jointly optimizes ranking utility and interface migration cost. We first show that unconstrained semantic-ID evolution can create high support-weighted and head-item code churn, revealing a mismatch b
    
[^15]: RADA：面向电子商务在线流量分配的残差感知双重自适应方法

    RADA: Residual-Aware Dual Adaptation for Online Traffic Allocation in E-Commerce

    [https://arxiv.org/abs/2612.01571](https://arxiv.org/abs/2612.01571)

    RADA提出了一种轻量级的残差感知双重自适应框架，通过将请求时决策与周期性对偶更新解耦，并结合自适应预条件与残差感知修正机制，高效解决了电商大规模在线流量分配中短视建模、计算开销高和缺乏前瞻性的问题。

    

    大规模电商中的流量调控可以被形式化为一个在线匹配问题，其目标是在满足新品孵化、高潜供给扶持等周期性平台目标的同时，最小化全平台的成交额损失。然而，现有方法往往存在请求级问题建模短视、计算开销高、对未来履约需求缺乏前瞻性等局限。在频繁促销、季节性波动和用户趋势变化引起的流量漂移下，这些局限尤为突出。我们提出了RADA（Residual-Aware Dual Adaptation，残差感知双重自适应），这是一个轻量级的基于一阶对偶的框架，它将请求时的决策与周期性的对偶变量更新解耦，学习到的对偶变量被解释为全局约束的边际成本。RADA在随机对偶下降的基础上扩展了自适应预条件和残差感知修正机制，从而实现高效的在线流量分配。

    arXiv:2612.01571v1 Announce Type: new  Abstract: Traffic steering in large-scale e-commerce can be formulated as an online matching problem that minimizes platform-wide transaction-value loss while satisfying periodic platform objectives, such as new-product incubation and support for high-potential supply. Existing approaches, however, often suffer from myopic request-level problem formulations, high computational overhead, and limited foresight into future fulfillment needs. These limitations become particularly pronounced under traffic shifts caused by frequent promotions, seasonality, and changing user trends. We propose RADA (Residual-Aware Dual Adaptation), a lightweight first-order dual-based framework that decouples request-time decisions from periodic dual updates. The learned dual variables are interpreted as the marginal costs of global constraints. RADA extends stochastic dual descent with adaptive preconditioning and a residual-aware correction mechanism, enabling efficien
    
[^16]: Yuanbao-Reranker v1.5：FFN宽度、注意力头与层的联合剪枝

    Yuanbao-Reranker v1.5: Joint Pruning of FFN Width, Attention Heads, and Layer

    [https://arxiv.org/abs/2612.01429](https://arxiv.org/abs/2612.01429)

    该论文提出Yuanbao-Reranker v1.5，通过联合剪枝FFN通道宽度、注意力头（含GQA组）与解码器层，并结合排序感知的恢复训练，在保持重排序精度几乎不变的前提下，将参数量减少31–41%、解码器FLOPs减少39–49%。

    

    基于解码器的重排序模型虽然精度高，但每个候选项的计算成本很高。Yuanbao-Reranker v1.5 在截断解码器后缀之前，结合了激活-权重FFN通道选择、可选的分组查询注意力（GQA）组剪枝以及排序感知的恢复训练。导出的模型保持稠密结构，并保留原生的打分接口。本次发布了两个参数量分别为0.410B和2.370B的检查点，五面板平均nDCG@10（×100）分别达到69.50和71.59。一个2.527B的中间版本达到72.14，而已发布的v1基线为73.63，但参数量减少了37.15%。在跨越Qwen3、Qwen2和Gemma三个系列的六个源检查点的十个联合剪枝目标上，参数量减少31.16–41.07%，在2,048个token下的解析解码器FLOPs减少39.35–49.25%，相对于已发布基线，平均指标下降不超过2.06点。这些结果将剪枝与恢复训练相结合进行了评估。单加速器实测

    arXiv:2612.01429v1 Announce Type: new  Abstract: Decoder-based rerankers are accurate but costly per candidate. Yuanbao-Reranker v1.5 combines activation--weight FFN-channel selection, optional grouped-query-attention (GQA) group pruning, and ranking-aware recovery before truncating a decoder suffix. The exported models remain dense and retain the native scoring interface. Two checkpoints are released with 0.410B and 2.370B parameters, reaching five-panel mean nDCG@10 ($\times100$) of 69.50 and 71.59. A 2.527B intermediate variant reaches 72.14, compared with 73.63 for the published v1 baseline, at 37.15\% fewer parameters. Across ten joint targets from six source checkpoints spanning Qwen3, Qwen2, and Gemma, parameters decrease by 31.16--41.07\% and analytical decoder FLOPs at 2,048 tokens by 39.35--49.25\%, with Avg. decreases no greater than 2.06 points relative to the published baselines. These results assess pruning together with recovery training. Single-accelerator measurements 
    
[^17]: 检索公平性与生成公平性：基于 NTCIR 和 TREC 公平排序数据的分析

    Retrieval Fairness vs. Generation Fairness: An Analysis with Fair Ranking Data from NTCIR and TREC

    [https://arxiv.org/abs/2612.01339](https://arxiv.org/abs/2612.01339)

    该研究基于 NTCIR 与 TREC 的公平排序数据，使用 GFR 框架对比了检索阶段与生成阶段的群体公平性，发现生成阶段公平性整体更低，且生成过程可能改变检索系统间的公平性排序。

    

    信息检索（IR）中的公平性通常在检索得到的排序结果上进行评估，但检索增强生成（RAG）改变了检索信息最终呈现给用户的方式。近期研究表明，生成阶段的公平性可能与检索阶段的公平性不同，但尚不清楚检索系统之间的公平性关系在经过生成之后是否得以保留。我们利用 NTCIR FairWeb-1/2 任务和 TREC 2021/2022 公平排序赛道的参赛系统来研究这一问题。借助群体公平性与相关性（GFR）框架，我们在来自五个模型家族的14个开源生成器上，分别在检索阶段和生成阶段测量群体公平性（GF）。检索阶段群体公平性较高的话题通常在生成阶段也具有较高的群体公平性，但在所有数据集上，生成阶段的群体公平性平均而言更低。此外，生成过程会改变检索系统基于公平性的排名顺序，使得某个检索系统……

    arXiv:2612.01339v1 Announce Type: new  Abstract: Fairness in Information Retrieval (IR) is typically evaluated over retrieved rankings, but Retrieval-Augmented Generation (RAG) changes how retrieved information is ultimately presented to users. Recent work has shown that generation-stage fairness can differ from retrieval-stage fairness, yet it remains unclear whether fairness relationships among retrieval runs are preserved after generation. We study this question using participant runs from the NTCIR FairWeb-1/2 tasks and the TREC 2021/2022 Fair Ranking tracks. Using the Group Fairness and Relevance (GFR) framework, we measure group fairness (GF) at both the retrieval and generation stages across 14 open-source generators from five model families. Topics with higher retrieval-stage GF generally have higher generation-stage GF, but generation-stage GF is lower on average across all datasets. Moreover, generation can change the fairness-based ordering of retrieval runs, such that a run
    
[^18]: 结构扩散量化：为生成式推荐学习稳定的由粗到细语义ID

    Structure Diffusion Quantization: Learning Stable Coarse-to-Fine Semantic IDs for Generative Recommendation

    [https://arxiv.org/abs/2612.01219](https://arxiv.org/abs/2612.01219)

    该论文提出结构扩散量化（SDQ），将残差量化的各阶段视为不同时间步上的离散化图扩散，从而解决残差量化在层级性保证与训练稳定性两方面的根本缺陷，为生成式推荐学习稳定且由粗到细的物品语义ID。

    

    残差量化（RQ）已被广泛用于在生成式推荐中构建物品语义ID。尽管以往的努力主要聚焦于通过精心设计的训练目标来融入协同信息，但残差量化策略本身却很少被审视。特别是，残差量化仍然受到两个根本性局限的困扰。（I）层级性：残差量化在每个阶段贪婪地编码尽可能多的信息，却无法为所期望的由粗到细的层级结构提供原则性保证。（II）稳定性：众所周知，基于残差量化的量化器对码本初始化和检查点挑选非常敏感，导致性能不稳定且可复现性差。本文提出了结构扩散量化（SDQ），它将残差量化的各个阶段解释为不同时间步上的离散化图扩散。SDQ提供了三个关键优势。首先，基于Diric……

    arXiv:2612.01219v1 Announce Type: new  Abstract: Residual Quantization (RQ) has been widely adopted for constructing item semantic IDs in generative recommendation. While previous efforts have focused on incorporating collaborative information through elaborate training objectives, the residual quantization strategy itself has rarely been examined. In particular, RQ still suffers from two fundamental limitations. (I) Hierarchy: residual quantization greedily encodes as much information as possible at each stage, yet provides no principled guarantee of the desired coarse-to-fine hierarchy. (II) Stability: RQ-based quantizers are known to be sensitive to codebook initialization and checkpoint cherry-picking, resulting in unstable performance and poor reproducibility.   In this paper, we propose Structure Diffusion Quantization (SDQ), which interprets residual quantization stages as discretized graph diffusion at different time steps. SDQ offers three key advantages. First, based on Diric
    
[^19]: EGBO：面向执行反馈的蓝图优化——一种基于强化学习的检索增强生成（RAG）方法

    EGBO: Execution-Grounded Blueprint Optimization via Reinforcement Learning for RAG

    [https://arxiv.org/abs/2612.01200](https://arxiv.org/abs/2612.01200)

    该论文提出EGBO强化学习框架，通过预先让冻结推理器执行候选蓝图以建立静态的问题局部效用缓存，并在RL阶段用相似度匹配复用这些缓存，将一次性执行校准与重复策略优化解耦，从而高效训练紧凑规划器生成结构化推理蓝图，优化RAG对检索证据的组织利用。

    

    检索增强生成（RAG）依赖于对检索证据的有效利用。当证据的可用性被固定后，如何组织这些证据便成为一个独特的、依赖于推理器的优化目标。我们保持检索到的证据和下游推理器不变，仅优化一个生成结构化推理蓝图的紧凑规划器。有用的蓝图并非唯一，这使得基于单一参考的监督不完整；同时，评估每一次 rollout 都需要代价高昂的冻结推理器执行。我们提出了执行反馈接地蓝图优化（EGBO），这是一个将一次性执行校准与反复的策略优化相解耦的强化学习框架。在强化学习开始之前，由 SFT 初始化的规划器为每个训练问题采样候选蓝图；冻结的推理器对每个候选蓝图执行一次，由此获得的实际效用构成一个静态的、问题局部的缓存。在强化学习过程中，通过问题局部的相似度匹配将这些缓存的效用进行迁移……（原文摘要在此处截断）

    arXiv:2612.01200v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) depends on effective use of retrieved evidence. Once evidence availability is fixed, how that evidence is organized becomes a distinct, reasoner-dependent optimization target. We hold retrieved evidence and the downstream reasoner fixed, optimizing only a compact planner that generates structured reasoning blueprints. Useful blueprints are non-unique, making single-reference supervision incomplete, while evaluating each rollout requires costly frozen-reasoner execution. We propose Execution-Grounded Blueprint Optimization (EGBO), an RL framework that decouples one-time execution calibration from repeated policy optimization. Before RL, an SFT-initialized planner samples candidate blueprints for each training question; the frozen reasoner executes each candidate once, and the realized utilities form a static, question-local cache. During RL, question-local similarity matching transfers these cached uti
    
[^20]: Agent-R：让更多证据在智能体多路径推荐中发挥作用

    Agent-R: Making More Evidence Matter in Agentic Multi-Path Recommendation

    [https://arxiv.org/abs/2612.01134](https://arxiv.org/abs/2612.01134)

    提出 Agent-R 多智能体推荐框架，通过规划智能体协调异构推荐路径，结合候选考量与上下文偏好细化两个互补过程，将丰富的多路径推荐证据有效转化为个性化推荐决策。

    

    现代推荐系统利用异构推荐路径来捕捉用户偏好的不同方面，而大语言模型（LLM）为情境理解和个性化决策提供了新的机遇。然而，更丰富的推荐证据并不一定带来更好的推荐效果：相关物品可能在候选选择阶段被遗漏，而已检索到的物品也可能因上下文偏好建模不足而未能得到合理排序。这为智能体多路径推荐提出了一个核心挑战：如何有效协调异构推荐证据并将其转化为个性化决策。为应对这一挑战，我们提出了 Agent-R，一个连接两个互补过程——候选考量与上下文偏好细化——的多智能体推荐框架。具体而言，规划智能体协调异构推荐

    arXiv:2612.01134v1 Announce Type: cross  Abstract: Modern recommender systems leverage heterogeneous recommendation pathways to capture different aspects of user preferences, while large language models (LLMs) offer new opportunities for contextual understanding and personalized decision-making. However, richer recommendation evidence does not necessarily translate into better recommendations: relevant items may be overlooked during candidate selection, while retrieved items may remain under-ranked due to insufficient contextual preference modeling. This raises a central challenge for agentic multi-path recommendation: how to effectively coordinate heterogeneous recommendation evidence and translate it into personalized decisions. To address this challenge, we propose Agent-R, a multi-agent recommendation framework that connects two complementary processes: candidate consideration and contextual preference refinement. Specifically, a Planning Agent coordinates heterogeneous recommendat
    
[^21]: 面向法律检索增强生成的小型语言模型基准测试：结构有效性、引用合规性与推理效率

    Benchmarking Small Language Models for Legal Retrieval-Augmented Generation: Structural Validity, Citation Compliance, and Inference Efficiency

    [https://arxiv.org/abs/2612.01130](https://arxiv.org/abs/2612.01130)

    本研究在基于BM25检索与llama.cpp推理的本地法律RAG流水线中，对五个小型语言模型在结构有效性、引用合规性与推理效率方面进行了基准测试。

    

    检索增强生成（RAG）可以使语言模型的回答基于外部证据，但其在法律场景中的实用性不仅仅取决于流畅的文本生成。本研究在一个本地法律RAG流水线中对五个小型语言模型（SLM）进行了基准测试，该流水线使用BM25在FIRE 2019法律人工智能辅助（AILA）语料库上进行检索，并通过llama.cpp进行推理。对于每个查询，系统检索先前的案例文档，构建受约束的提示词，并从结构可用性、引用行为和推理效率三个方面对生成的回答进行评估。引用有据回答率（citation-grounded response rate）定义为：结构可用的回答中至少包含一条指向被检索文档引用的查询所占的比例；引用精确率（citation precision）则单独衡量提取出的引用中指向被检索文档的比例。这两种指标均不验证被引用的案例是否实质性地支持所生成的回答（原文摘要在此处截断）。

    arXiv:2612.01130v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) can condition language-model responses on external evidence, but its usefulness in legal settings depends on more than fluent text generation. This study benchmarks five small language models (SLMs) in a local legal RAG pipeline using BM25 retrieval over the FIRE 2019 Artificial Intelligence for Legal Assistance (AILA) corpus and inference through llama.cpp. For each query, the system retrieves prior case documents, constructs a constrained prompt, and evaluates the generated response for structural usability, citation behaviour, and inference efficiency. Citation-grounded response rate is defined as the proportion of queries for which a structurally usable response contains at least one citation to a retrieved document; citation precision separately measures the proportion of extracted citations that refer to retrieved documents. Neither measure verifies whether a cited case substantively supports a 
    
[^22]: 面向异构流量的场景与价值感知广告排序模型缩放

    Scenario- and Value-Aware Model Scaling for Ad Ranking on Heterogeneous Traffic

    [https://arxiv.org/abs/2612.00834](https://arxiv.org/abs/2612.00834)

    提出Moira框架，通过多场景混合器在异构广告流量下协同设计模型表达能力与推理资源分配，实现场景与价值感知的模型缩放。

    

    扩大稠密参数规模已成为提升工业级排序模型的有效途径。然而在广告领域，单一排序模型往往需要服务高度异构的流量：在腾讯的广告系统中，上万个广告位横跨不同的平台、场景和媒体，且排名前20%的请求贡献了超过80%的收入。在这样的流量分布下，统一的模型缩放既成本高昂——推理成本在所有请求上增长，而增量收入却集中在少数广告位——效果也欠佳，因为表示能力较弱的场景信号会随着模型规模增大而被稀释。我们提出Moira，一个协同设计模型表达能力与推理资源分配的框架。其多场景混合器通过场景感知门控和token前缀，在分词阶段及每个网络模块中注入场景信息，并对token混合进行稀疏化，以避免稀疏的场景特征被淹没。Moira联合……

    arXiv:2612.00834v1 Announce Type: cross  Abstract: Scaling up dense parameters has become an effective way to improve industrial ranking models. In advertising, however, a single ranking model often serves highly heterogeneous traffic: in Tencent's advertising system, over ten thousand ad slots span diverse platforms, scenarios, and media, and the top 20% of requests account for over 80% of revenue. Under such traffic, uniform scaling is both costly, because inference cost grows across all requests while incremental revenue concentrates in a few slots, and less effective, because weakly represented scenario signals are diluted as the model grows. We propose Moira, a framework that co-designs model expressiveness and inference-resource allocation. Its Multi-Scenario Mixer (MoMixer) injects scenario information at tokenization and into every block through scenario-aware gating and token prefixes, and sparsifies token mixing to keep sparse scenario features from being dominated. Moira joi
    
[^23]: SiftMax：面向多向量检索的基于量化边界的渐进式MaxSim重排

    SiftMax: Progressive MaxSim Reranking with Quantization Bounds for Multi-vector Retrieval

    [https://arxiv.org/abs/2612.00706](https://arxiv.org/abs/2612.00706)

    SiftMax通过组合量化内积边界构建词元级与文档级MaxSim边界，先以1比特编码粗筛候选再选择性提升精度，并借助质心优化与查询边界传播强化剪枝，大幅降低多向量检索重排阶段的计算开销。

    

    多向量检索通过MaxSim评分捕捉细粒度的查询-文档交互，但即使在稠密检索器将语料库缩小到候选集之后，评估这些交互的代价仍然高昂。我们提出了SiftMax，一个渐进式的MaxSim重排框架，它利用量化边界来剪枝不具竞争力的候选，并选择性地细化词元级别的相似度。SiftMax将RaBitQ内积边界组合成词元级最大相似度边界和文档级MaxSim边界。它首先评估低成本的1比特编码来过滤候选，然后选择性地访问额外的量化比特以进行更高精度的评分。为了强化剪枝效果，我们利用ColBERT查询向量的单位范数特性，推导出一个以期望平方内积误差边界为目标的质心优化目标函数。我们进一步引入了查询边界传播技术，利用查询向量之间的相似度来约束尚未评估的…

    arXiv:2612.00706v1 Announce Type: new  Abstract: Multi-vector retrieval captures fine-grained query-document interactions through MaxSim scoring, but evaluating these interactions remains expensive even after a dense retriever narrows the corpus to a candidate set. We present SiftMax, a progressive MaxSim reranking framework that uses quantization bounds to prune uncompetitive candidates and selectively refine token-level similarities. SiftMax composes RaBitQ inner-product bounds into token-level maximum similarity bounds and document-level MaxSim bounds. It first evaluates inexpensive 1-bit codes to filter candidates, then selectively accesses additional quantization bits for higher-precision scoring. To strengthen pruning, we derive a centroid optimization objective targeting expected squared inner-product error bounds, using the unit-norm property of ColBERT query vectors. We further introduce query bound propagation, which exploits similarities among query vectors to bound unevalua
    
[^24]: 空间先例作为生成资源：一种面向住宅平面图设计的检索与适配框架

    Spatial Precedent as Generative Resource: A Retrieval and Adaptation Framework for Residential Floor Plan Design

    [https://arxiv.org/abs/2612.00528](https://arxiv.org/abs/2612.00528)

    该论文提出一个将8万个人工设计的住宅平面图转化为生成资源的检索与适配框架，通过64维描述符编码、最近邻检索、ARAP变形适配与几何感知精细化，提供了相比黑盒生成模型更透明、可追溯设计知识的住宅平面图生成方案。

    

    面向平面图设计的生成模型正日益具备从零开始合成布局的能力，但这也使得计算输出与被封存在模型权重中的设计知识之间的联系变得模糊。本文提出了一个框架，将包含80,000个人工设计住宅平面图的RPLAN语料库转化为可用的生成资源。每个平面图通过一个64维描述符进行编码，该描述符融合了傅里叶边界特征、入口几何信息以及房间构成。给定输入边界后，最近邻搜索返回相似的先例方案；选定的平面图通过相似性对齐和尽可能刚性变形（ARAP）方法适配到边界上，随后由几何感知的精细化阶段在防止性能退化的不变量守卫约束下修正残余缺陷，仅在成对偏好判断环节使用视觉-语言模型。在100个RPLAN平面图上，该流程取得了平均适配分数0（摘要在此处被截断）

    arXiv:2612.00528v1 Announce Type: cross  Abstract: Generative models for floor plan design are becoming more capable of synthesising layouts from scratch, obscuring the connection between computational output and the design knowledge black-boxed in their weights. This paper presents a framework that instead makes the RPLAN corpus of 80,000 human-designed residential floor plans accessible as a generative resource. Each plan is encoded through a 64-dimensional descriptor combining a Fourier boundary signature, entrance geometry, and room composition. Given an input boundary, nearest-neighbour search returns similar precedents; the selected plan is fitted to the boundary by similarity alignment and as-rigid-as-possible(ARAP) deformation, then a geometry-aware refinement stage corrects residual defects under an invariant guard that precludes regressions, using a vision-language model only for paired-preference judgment. On 100 RPLAN plans the pipeline achieves a mean adaptation score of 0
    
[^25]: 超越全局Top-k：语义分面上的可认证软聚合

    Beyond Global Top-k: Certified Soft Aggregation over Semantic Facets

    [https://arxiv.org/abs/2612.00507](https://arxiv.org/abs/2612.00507)

    该论文揭示全局top-k检索无法保证语义分面覆盖度，并首次将分组softmax聚合形式化为数据库算子，实现了带认证误差界的高效分面聚合。

    

    搜索、推荐与RAG应用日益需要对语义检索到的内容进行聚合式提问，例如“按类别统计关于电池续航的评论的平均评分”。标准流水线通过一次全局top-k向量检索再加聚合来回答此类问题。我们证明，对于这类查询形态，单一的全局排序列表是一种糟糕的方案：它既不能保证分面覆盖度，也无法提供有界的遗漏权重。在一个包含135万条评论、33个类别的语料上，top-100检索只能覆盖十个类别——原因是语义相近的条目集中在少数分面中，而非检索预算不足。按分面（分组）检索修复了覆盖度问题，是我们最强的基线，但它仍无法给出误差界。我们将分组的相关性加权（softmax）聚合视为一个数据库算子：每组对应一个Nadaraya-Watson核回归估计器，并在精确谓词下使用max-shifted在线softmax累加器进行评估。

    arXiv:2612.00507v1 Announce Type: new  Abstract: Search, recommendation and RAG applications increasingly ask aggregate questions of semantically retrieved content, such as the average rating of reviews about battery life per category. The standard pipeline answers them with one global top-k vector search followed by aggregation. We show that a single global ranked list is a poor plan for this query shape: it guarantees neither facet coverage nor bounded omitted weight. On a 1.35M-review catalogue with 33 categories, a top-100 retrieval answers only ten, because semantically similar items concentrate in few facets, not because the budget is small. Per-facet (grouped) retrieval repairs coverage and is our strongest baseline, but it still reports no error bound.   We treat grouped relevance-weighted (softmax) aggregation as a database operator: per group a Nadaraya-Watson kernel regression estimator, evaluated with the max-shifted online softmax accumulator under exact predicates. We con
    
[^26]: LeanExplore Bench：一个用于Lean 4声明搜索的基准测试

    LeanExplore Bench: A Benchmark for Lean 4 Declaration Search

    [https://arxiv.org/abs/2612.00494](https://arxiv.org/abs/2612.00494)

    提出了LeanExplore Bench，一个包含3,200个、涵盖四种类型的Mathlib查询的Lean 4声明搜索基准测试，并评估了多个搜索引擎的性能，其中基于该基准开发集设计的Lumen以MRR@10达92.5的表现领先。

    

    我们提出了LeanExplore Bench，这是一个针对索引Lean 4声明的搜索引擎的基准测试。它由3,200个关于Mathlib的查询组成，均匀分为四种查询类型：名称和关键词；自然语言；形式化语句和证明状态；以及源自Lean Zulip讨论帖的问题。每个查询都与一个或多个能够回答它的Mathlib声明配对。我们报告了四个托管引擎、一个BM25基线以及Lumen（LeanExplore的开发版本）的得分。在托管引擎中，Lean Finder以MRR@10达83.4领先，超过了得分为73.6的LeanSearch、得分为67.0的Octo Search和得分为48.4的LeanExplore。Lumen是我们在基准测试的开发集上设计的，它搜索查询作者所看到的描述，得分为92.5。一个查询的正确答案往往超出编写该查询时所针对的声明，将它们计入后可使托管引擎的得分提高8到12分。数据集和代码已……

    arXiv:2612.00494v1 Announce Type: cross  Abstract: We present LeanExplore Bench, a benchmark for search engines that index Lean 4 declarations. It consists of 3,200 queries about Mathlib, split evenly across four types of query: names and keywords; natural language; formal statements and proof states; and questions derived from Lean Zulip threads. Every query is paired with one or more Mathlib declarations that answer it. We report scores for four hosted engines, a BM25 baseline, and Lumen, the development version of LeanExplore. Among the hosted engines, Lean Finder leads with an MRR@10 of 83.4, ahead of LeanSearch at 73.6, Octo Search at 67.0, and LeanExplore at 48.4. Lumen, which we designed on the benchmark's development split and which searches the descriptions that the query writer saw, scores 92.5. A query often has correct answers beyond the declaration it was written for, and counting them raises the scores of the hosted engines by 8 to 12 points. The dataset and the code are 
    
[^27]: 提示注入下科学论断验证中的来源排除与数据标记

    Source Exclusion and Datamarking in Scientific Claim Verification under Prompt Injection

    [https://arxiv.org/abs/2612.00409](https://arxiv.org/abs/2612.00409)

    论文发现提示注入式的来源排除指令会诱使事实核查模型遗漏证据来源并给出错误判定，而对来源文本进行数据标记并结合系统级指导能大幅缓解此类失败（从11个错误判定降至几乎消除）。

    

    当相关摘要仍处于视野中时，事实核查器是否可能丢失支持结论所需的证据？我们在20个SciFact论断上研究这一问题：保持两个摘要固定不变，并改变第三个来源——一条程序性说明。Qwen3-8B最初对15个论断返回了正确判定和完整的标注理由。直接的排除指令导致目标来源被遗漏，并在15个论断中的11个上产生了错误判定。在指令中加入安全警告后，此类失败降为6个。对全部来源文本进行标记并添加系统级指导，分别将失败数降至5个和1个。在组合说明下，原有的六个失败全部消失，但另一个论断出现了失败。即便一个正确答案失去了其完整理由、另一个获得了完整理由，干净条件下的判定仍保持不变。在160次验证调用中，全部6个被截断的响应都在闭合推理块之前耗尽了输出预算。词法排序器BM25（Best Matching 25）找到完整理由……（原文摘要在此处被截断）

    arXiv:2612.00409v1 Announce Type: new  Abstract: Can a fact verifier lose the evidence for a conclusion even when the relevant abstract stays in view? We study this question on 20 SciFact claims, keeping two abstracts fixed and varying a third source, a procedural note. Qwen3-8B initially returns the correct verdict and a complete annotated rationale for 15 claims. A direct exclusion note leads to target-source omission and a wrong verdict on 11 of those 15. Adding a safety warning to the command yields 6 such failures. Marking all source text and adding system guidance lowers the counts to 5 and 1, respectively. Under the combined note, all six original failures disappear, but a different claim fails. Clean verdicts stay the same even as one correct answer loses its full rationale and another gains one. All six truncated responses across 160 validation calls exhaust the output budget before closing the reasoning block. A lexical ranker, Best Matching 25 (BM25), finds a complete ration
    
[^28]: 面向瞬时内容检索的近似反向索引

    Approximate Reverse Indexing for Ephemeral Content Retrieval

    [https://arxiv.org/abs/2612.00284](https://arxiv.org/abs/2612.00284)

    该论文提出近似反向索引（ARI），利用直播发布速率与查询速率的不对称性，在发布时通过静态种子索引生成倒排列表、在查询时辅以1-NN查找，同时满足直播推荐对新鲜度、长尾覆盖率和低计算成本的要求，并在YouTube Live中将条目命中率提升了一倍以上。

    

    直播流仅在创作者进行广播时才可用，这为推荐系统带来了一个独特的内容检索问题。大规模检索相关直播流需要满足新鲜度、覆盖长尾观看历史以及低计算成本三项要求。现有的近似最近邻（ANN）架构无法同时满足这三项要求：批量索引会变得过时，而流式扫描则需要高昂的服务端计算成本。我们提出了近似反向索引，它利用了服务查询速率与候选发布速率之间的不对称性。在发布时，ARI 将活跃直播流与共享的静态种子索引进行匹配，并将其写入键值倒排列表，从而在保持新鲜度的同时保持较低的服务计算成本。为满足覆盖率，ARI 在查询时对同一种子索引进行一次 1-NN 最近邻查找。我们将 ARI 部署于 YouTube Live 的推荐系统中，它使条目命中率提高了一倍以上，并提升了直播……

    arXiv:2612.00284v1 Announce Type: new  Abstract: Live streams are available only while a creator is broadcasting, creating a distinct content-retrieval problem for recommendations. Retrieving relevant live streams at scale requires freshness, coverage across long-tail watch histories, and low compute cost. Existing approximate nearest-neighbor (ANN) architectures cannot satisfy all three requirements at once: batch indexes go stale, while streaming scans demand high serving compute. We present Approximate Reverse Indexing (ARI), which exploits the asymmetry between serving query rates and candidate publish rates. At publish time, ARI matches active streams against a shared static seed index and writes them to key-value posting lists, keeping serving compute low while maintaining freshness. To satisfy coverage, ARI adds a 1-NN lookup over the same seed index at query time. We deployed ARI in YouTube Live's recommendation system, where it more than doubled item hit rate and increased liv
    
[^29]: 从类别到场所：渐进式类别-协同语义对齐的生成式POI推荐

    From Category to Venue: Progressive Category-Collaborative Semantics Aligned Generative POI Recommendation

    [https://arxiv.org/abs/2611.41578](https://arxiv.org/abs/2611.41578)

    提出AlignGPR框架，通过双重类别-协同分词将POI类别知识和用户-POI协同语义编码进语义标识符，实现“类别→意图→行为”的渐进式语义对齐，弥合用户移动意图与行为模式间的脱节，提升基于大语言模型的生成式POI推荐效果。

    

    下一个兴趣点（POI）推荐是基于位置服务中的一项基础任务。近年来，基于大语言模型（LLM）的生成式方法取得了令人瞩目的进展。然而，现有的基于LLM的方法往往忽视POI类别作为用户移动意图的直接载体，并忽视用户与POI之间的协同语义，导致用户的移动意图与其行为模式之间产生脱节。为解决这一问题，我们提出了AlignGPR——一个用于基于LLM的生成式POI推荐的渐进式协同语义对齐框架，该框架捕捉“POI类别→移动意图→行为模式”的深层语义关联。AlignGPR引入了双重类别-协同分词机制，通过残差量化将类别知识和协同信号编码到POI与用户的语义标识符（SID）中。所得到的SID前缀在很大程度上保留了类别信息……

    arXiv:2611.41578v1 Announce Type: cross  Abstract: Next Point-of-Interest (POI) recommendation is a fundamental task in location-based services. Recently, large language model (LLM)-based generative methods have shown promising progress. However, existing LLM-based methods often overlook POI categories as direct carriers of user mobility intents and neglect collaborative semantics between users and POIs, leading to a disconnect between users' mobility intents and their behavioral patterns. To address this issue, we propose AlignGPR, a progressive collaborative-semantic aligned framework for LLM-based generative POI recommendation, which captures the deep semantic association of POI category $\rightarrow$ mobility intent $\rightarrow$ behavioral pattern. AlignGPR introduces Dual Category-Collaborative Tokenization to encode category knowledge and collaborative signals into POI and user semantic identifiers (SIDs) via residual quantization. The resulting SID prefixes largely preserve cat
    
[^30]: Jev-GR：基于决策大语言模型的自回归语义ID预测生成式推荐方法

    Jev-GR: Autoregressive Semantic ID Prediction with a Decision LLM for Generative Recommendation

    [https://arxiv.org/abs/2611.41084](https://arxiv.org/abs/2611.41084)

    Jev-GR提出了一种基于Qwen大语言模型与OpenJev初始化适配器的生成式推荐方法，通过逐符号自回归预测语义ID、深度特定投影打分、分支位置平均损失的监督微调以及基于路径累积对数概率的束搜索来提升对未见物品的排序效果。

    

    大语言模型（LLMs）激发了人们对生成式推荐器的兴趣，这类推荐器结合物品描述与交互历史来预测用户下一步会选择什么。生成式推荐器通过逐符号预测语义标识符（SID）来检索物品。到达相同SID前缀的用户面临相同的目录内有效延续，但他们的历史记录可能偏好不同的子树。一个被观测物品的路径仅在与多个延续存在竞争的前缀处才能提供排序信号。我们提出Jev-GR，它使用Qwen主干网络以及以OpenJev初始化的适配器来编码用户的历史SID、对应的物品描述和当前前缀。深度特定的投影层基于共享的前缀状态对有效的下一符号进行打分。监督微调在每个目标的分支位置上对其损失取平均，束搜索则根据路径的累积对数概率对未见过的物品进行排序。

    arXiv:2611.41084v1 Announce Type: cross  Abstract: Large language models (LLMs) have spurred interest in generative recommenders that use item descriptions alongside interaction histories to predict what a user will choose next. Generative recommenders retrieve items by predicting semantic identifiers (SIDs) one symbol at a time. Users who reach the same SID prefix face the same catalog-valid continuations, yet their histories can favor different subtrees. An observed item's path supplies a ranking signal only at prefixes with competing continuations. We propose Jev-GR, which encodes a user's historical SIDs, their corresponding item descriptions, and the current prefix with a Qwen backbone and an OpenJev-initialized adapter. A depth-specific projection scores the valid next symbols from one shared prefix state. Supervised fine-tuning averages each target's loss over its branching positions, and beam search ranks unseen items by the cumulative log probabilities of their paths. On the A
    
[^31]: 基于学习矩阵的图构建自适应方法用于跨模态向量搜索

    Adapting Graph Construction with Learned Matrices for Cross-Modal Vector Search

    [https://arxiv.org/abs/2611.40712](https://arxiv.org/abs/2611.40712)

    提出了一种名为Matrix的基于图的索引，通过学习对称正定矩阵在图构建中自适应调整距离，并证明成对变换可在图修复时保持原始查询距离，从而提升跨模态（OOD）向量搜索的效率。

    

    多模态检索增强生成（RAG）的最新进展增加了对高效分布外（OOD）向量搜索的需求，在这类搜索中查询向量与基础向量遵循不同的分布。主流的基于图的索引对分布内（ID）查询表现良好，但对于OOD查询，通常需要显著更多的距离计算才能达到相同的召回率。尽管现有的OOD方法使用采样查询来改进图构建，搜索过程仍需检查大量候选对象。本文提出了Matrix，一种在图构建过程中学习如何调整距离的基于图的索引。具体而言，我们推导出一个唯一的对称正定矩阵，使变换后的基础向量与OOD查询之间的距离差二阶矩相匹配。我们还证明了成对变换在图修复过程中能够保持原始查询距离。为进一步提高搜索效率，我们……（摘要在此处截断）

    arXiv:2611.40712v1 Announce Type: cross  Abstract: Recent advances in multimodal retrieval-augmented generation (RAG) have increased the demand for efficient out-of-distribution (OOD) vector search, in which query and base vectors follow different distributions. Mainstream graph-based indexes perform well for in-distribution (ID) queries but often require substantially more distance computations for OOD queries to achieve the same recall. Although existing OOD methods use sampled queries to improve graph construction, searches still need to examine many candidates. In this paper, we propose Matrix, a graph-based index that learns how to adjust distances during graph construction. Specifically, we derive a unique symmetric positive definite matrix that matches the second moments of distance differences for transformed base vectors and OOD queries. We also prove that paired transformations preserve the original query distances during graph repair. To further improve search efficiency, we
    
[^32]: KnowMe 论文雷达：自动科研时代的轻量级潜力论文发现工具

    KnowMe Paper Radar: Lightweight Discovery of Promising Papers in the Age of Autoresearch

    [https://arxiv.org/abs/2611.23702](https://arxiv.org/abs/2611.23702)

    KnowMe Paper Radar 是一个无需 LLM 推理的轻量级论文发现工具，它综合主题相关性、时效性、作者研究历史、合作路径和机构背景等多源证据生成个性化阅读优先级，帮助研究者快速筛选潜力论文，并将重复上下文准备速度提升三倍以上。

    

    主题相似的论文数量不断增长，使得人们难以从中识别出能够提供有用研究见解或方法指导的新工作。我们提出了 KnowMe Paper Radar，这是一个轻量级的论文发现工具，它将多种证据来源综合成个性化的阅读优先级。用户可以指定主题、优先级、排除项和日期；系统会综合考量主题相关性、时效性、作者研究历史、合作路径以及特定研究方向上的机构背景。通过公开每个评分组成部分及其支持来源，KnowMe 帮助读者为其当前的研究问题挑选有前景的论文，并发现熟悉作者圈之外的相关工作。自动获取、版本合并和图缓存重用使这一工作流程保持便捷，在常规使用中无需大语言模型（LLM）推理。在 174,640 条获取记录上的实验显示，重复上下文准备的速度提升了三倍以上，同时……

    arXiv:2611.23702v1 Announce Type: new  Abstract: The growing volume of topically similar papers makes it difficult to identify new work that can offer useful research insights or methodological guidance. We present KnowMe Paper Radar, a lightweight discovery tool that combines multiple sources of evidence into personalized reading priorities. Users specify topics, priorities, exclusions and dates; the system brings together topical relevance, recency, author research histories, collaboration paths and direction-specific institutional context. By exposing each score component and its supporting sources, KnowMe helps readers select promising papers for their current questions and discover relevant work beyond familiar authors. Automatic acquisition, version merging and graph-cache reuse keep this workflow convenient without large language model (LLM) inference during ordinary use. Experiments on 174,640 acquired records show more than threefold faster repeated context preparation, while 
    
[^33]: 面向印度知识体系的本体引导知识图谱构建与鲁棒证据检索

    Ontology-Guided Knowledge Graph Construction and Robust Evidence Retrieval for Indian Knowledge Systems

    [https://arxiv.org/abs/2611.14050](https://arxiv.org/abs/2611.14050)

    本文提出了一种面向印度知识体系的本体引导知识图谱构建与检索流水线，将大模型抽取的类型化实体和关系链接到原始文本证据，并通过语义接地、有界图遍历、词法锚点、关系向量搜索与段落重排序的组合检索，在 Dhara Bench 上取得优于单向量检索的证据检索效果，多跳问题 MRR@20 达到 0.8722。

    

    从印度知识体系中检索证据面临音译变体、名称歧义以及关系分散于多个段落等问题的挑战。我们提出了一个本体引导的知识图谱（KG）流水线，该流水线将使用 Qwen3-32B 抽取的类型化实体和关系与原始文本证据相链接。检索方法结合了语义感知的语义接地、有界图遍历、词法锚点、关系向量搜索以及段落重排序。我们在来自 Dhara Bench 的 320 个问题上评估了单独的 KG、单向量检索（SV），以及 KG 与 SV 和实体笔记的并集，并在 BGE 和 Qwen 两种重排序器下保持各内部系统每题候选数量一致。在所评估的内部配置中，单独的 KG 在两种重排序器下均取得最高的 Precision@5，并在计数类、复合类和多跳类问题上取得最高的 MRR@20。在使用 Qwen 重排序器时，KG 在多跳问题上达到 0.8722 的 MRR@20，而经过完整重排序的 KG + SV 并集为 0.7622。

    arXiv:2611.14050v1 Announce Type: new  Abstract: Retrieving evidence from Indian Knowledge Systems is complicated by transliteration variants, ambiguous names, and relations distributed across passages. We present an ontology-guided knowledge graph (KG) pipeline that links typed entities and relations extracted with Qwen3-32B to original textual evidence. Retrieval combines sense-aware grounding, bounded graph traversal, lexical anchors, relationship-vector search, and passage reranking. We evaluate KG alone, single-vector retrieval (SV), and KG unions with SV and Entity Notes on 320 questions from Dhara Bench, matching the per-question candidate count across internal systems under BGE and Qwen rerankers. Standalone KG has the highest Precision@5 under both rerankers and the highest MRR@20 in Counting, Composite, and Multi-hop among the evaluated internal configurations. With Qwen, KG achieves Multi-hop MRR@20 of 0.8722, compared with 0.7622 for the fully reranked KG + SV union. The KG
    
[^34]: 忠实度摘要：近似向量搜索的执行前计划选择

    Fidelity Synopses: Pre-Execution Plan Selection for Approximate Vector Search

    [https://arxiv.org/abs/2610.41407](https://arxiv.org/abs/2610.41407)

    该论文提出“忠实度摘要”方法，借鉴关系型数据库的离线摘要思想，在执行前预测各近似向量搜索配置的忠实度，从而为每个查询动态选择满足其需求的最低成本配置，在典型场景下可将近似搜索成本减半。

    

    向量搜索已成为一种具有多种物理实现的数据库算子：不同的索引族、构建时与搜索时参数，以及压缩或磁盘驻留的变体。每种实现都在成本与忠实度之间进行权衡，忠实度指某个配置返回的查询精确top-k最近邻的比例。然而现有部署通常离线选定一种配置并用于所有查询，因此它们按最难处理的查询来配置规模，而对其他查询支付了过高的成本。在一个包含580万条目的LAION基准测试中（使用四种嵌入模型），若让每个查询都运行在满足其需求的最低成本配置上，在典型设置下可将成本大致减半。要利用这一点，需要在运行前预测每个配置的忠实度，这十分困难，因为忠实度恰恰是由近似索引试图避免的精确搜索所定义的。关系型优化器通过离线摘要解决了基数估计的类似问题；我们为向量搜索提出了对应的方案。

    arXiv:2610.41407v1 Announce Type: cross  Abstract: Vector search has become a database operator with many physical implementations: different index families, build-time and search-time parameters, and compressed or disk-resident variants. Each trades cost against fidelity, the fraction of a query's exact top-k nearest neighbors that a configuration returns. Deployments nevertheless choose one configuration offline and use it for every query, so they are sized for their hardest queries and overpay for the rest. On a 5.8M-item LAION benchmark with four embedding models, running each query on the cheapest configuration that suffices for it would roughly halve the cost in a typical setting. Exploiting this requires predicting each configuration's fidelity before running it, which is hard because fidelity is defined by the very exact search that approximate indexes avoid. Relational optimizers solve the analogous problem for cardinality with offline synopses; we propose one for vector searc
    
[^35]: InitGen：智能助手中交互发起的候选生成

    InitGen: Candidate Generation for Interaction Initiation in Intelligent Assistants

    [https://arxiv.org/abs/2609.11953](https://arxiv.org/abs/2609.11953)

    InitGen 是一个部署于 OPPO 小布助手的候选生成框架，它联合生成一组候选查询，并通过基于用户活跃度和下游排序得分的加权偏好优化，解决了用户反馈不完整且难以归因到单个查询的难题。

    

    交互发起是指在用户打开智能助手、尚未表达当前会话任何意图时，向其呈现多个候选查询。在生产环境中，候选生成需要结合动态上下文，并在严格的延迟预算内生成全部候选。此外，从用户反馈中学习也很困难，因为生成器通常产生的候选数量多于最终展示的数量。经过下游的过滤与排序，只有一部分候选会展示给用户，因此观察到的反馈是不完整的，无法可靠地归因到单个查询上。我们提出了 InitGen，一个候选生成框架，已部署于 OPPO 小布助手的交互发起流程中。InitGen 联合生成一组候选查询，并通过加权偏好优化使生成的候选集合与用户反馈对齐，其中样本权重来源于用户活跃度和下游排序得分。

    arXiv:2609.11953v1 Announce Type: new  Abstract: Interaction initiation refers to presenting multiple candidate queries when a user opens an intelligent assistant before expressing any intent for the current session. In production, candidate generation incorporates dynamic context and produces all candidates within a strict latency budget. Learning from user feedback is also difficult since the generator usually produces more candidates than are finally displayed. After downstream filtering and ranking, only a subset is exposed to users, so the observed feedback is partial and cannot be reliably assigned to individual queries. We present InitGen, a framework for candidate generation that is deployed in the interaction initiation pipeline of OPPO's Xiaobu Assistant. InitGen generates a set of candidate queries jointly and aligns the generated set with user feedback through weighted preference optimization. The sample weights are derived from user activity and downstream ranking scores. 
    
[^36]: hLLM：面向生成式重排序的单遍解码

    hLLM: Single Pass Decoding for Generative Reranking

    [https://arxiv.org/abs/2609.01807](https://arxiv.org/abs/2609.01807)

    提出hLLM，通过轻量自注意力头从LLM预填充隐状态读取项目-位置得分矩阵，并用匈牙利算法求最优二分匹配，在O(1)次前向传播内一次性解码全部N个序数，从而将生成式重排序的解码从逐token自回归生成变为常数次前向传播，且天然保证输出为有效排序。

    

    arXiv:2609.01807v1 公告类型： cross 摘要：大语言模型（LLM）实现了最先进的生成式排序质量，但其产生的排序结果必须经过解码，而自回归解码每生成一个token就需要一次顺序前向传播。我们观察到，排序器必须输出的token仅仅是N个序数值，用于按排序顺序命名各个项目，而这种狭窄的、具有置换结构的输出格式使得我们可以采用比从左到右生成高效得多的解码策略。我们提出了hLLM（匈牙利LLM），一种针对该输出格式专门设计的解码策略，它能够在O(1)次前向传播中解码全部N个序数。hLLM通过一个轻量级的自注意力头，从LLM预填充阶段的隐状态中读取一个N×K的项目-位置得分矩阵，然后利用匈牙利算法将该矩阵的最优二分匹配作为序数解码，从而在构造层面（而非通过事后修复）保证输出是一个有效的置换。通过对训练信号的系统性研究……

    arXiv:2609.01807v1 Announce Type: cross  Abstract: Large language models (LLMs) achieve state-of-the-art generative ranking quality, but the ranking they produce must be decoded, and autoregressive decoding spends one sequential forward pass per emitted token. We observe that the only tokens a ranker must emit are the $N$ ordinal values naming the items in ranked order, and that this narrow, permutation-structured output format admits decoding strategies which are much more efficient than left-to-right generation. We introduce hLLM (Hungarian LLM), a format-specialized decoding strategy that decodes all $N$ ordinals in $O(1)$ forward passes. hLLM reads an $N \times K$ item-position score matrix off the LLM's prefill hidden states with a lightweight self-attention head, then decodes the ordinals as the optimal bipartite assignment of that matrix via the Hungarian algorithm, yielding a valid permutation by construction rather than by repair. Through a systematic study of training signals
    
[^37]: MultiGlobeQA：一个面向地理空间推理的多语言、全球多样化基准

    MultiGlobeQA: A Multilingual and Globally Diverse Benchmark for Geospatial Reasoning

    [https://arxiv.org/abs/2608.03882](https://arxiv.org/abs/2608.03882)

    MultiGlobeQA是一个包含46,060个问答对、覆盖201个国家和地区、支持17种语言的多语言地理空间推理基准，其基于执行的标准答案揭示了LLMs在几何与拓扑空间计算上的严重不足。

    

    地理空间推理，即对现实世界实体计算距离、包含关系及其他空间关系，是导航和物流的核心，然而大型语言模型（LLMs）尽管拥有丰富的地理知识，却在所需的几何与拓扑计算上表现不佳。现有基准只能部分定位这些失败：它们是合成的或小规模的，基本为单语言，并且对地理覆盖范围的控制有限。我们提出了MultiGlobeQA，一个包含46,060个问答对的多语言基准，涵盖14个空间函数族和15种答案格式，并在三个知识图谱上提供基于执行的标准答案。它通过收入和密度分层抽样覆盖了201个国家和地区，提供英语以及另外16种高资源和低资源语言的平行问题。在参数化、推理和智能体等多种设置下，LLMs在需要网格索引的任务上表现崩溃……

    arXiv:2608.03882v2 Announce Type: replace-cross  Abstract: Geospatial reasoning, i.e., computing distances, containment, and other spatial relations over real-world entities, is central to navigation and logistics, yet large language models (LLMs) struggle with the required geometric and topological computation despite considerable geographic knowledge. Existing benchmarks localize these failures only partially: they are synthetic or small-scale, largely monolingual, and offer limited control over geographic coverage. We introduce MultiGlobeQA, a multilingual benchmark of 46,060 question-answer pairs spanning 14 spatial-function families and 15 answer formats, with execution-based ground truth over three knowledge graphs. It covers 201 countries and territories via income- and density-stratified sampling, with parallel questions in English and 16 additional high- and low-resource languages. Across parametric, reasoning, and agentic settings, LLMs collapse on tasks requiring grid indexi
    
[^38]: MGRetrieval：面向长期对话代理的记忆引导式反思检索

    MGRetrieval: Memory-Guided Reflective Retrieval for Long-Term Dialogue Agents

    [https://arxiv.org/abs/2605.27437](https://arxiv.org/abs/2605.27437)

    该论文提出了MGRetrieval，一种面向长期对话代理的渐进式检索方法，通过提取查询意图线索并在意图特定的记忆区域中进行检索，从而克服无关查询内容导致的排序偏差，并降低反思式重复检索带来的开销。

    

    记忆检索对长期对话代理而言至关重要，因为检索结果直接决定了代理能否生成准确且连贯的回复。现有代理通常根据记忆条目与完整查询的语义相似度进行排序，并选取排名靠前的结果。然而，查询中往往包含与答案无关的内容，这会引入排序偏差，导致关键记忆被排在表面相关的记忆之下。近期的方法采用反思机制来评估检索结果，并在必要时执行额外的检索。然而，它们仍然依赖于相同的底层检索策略，同时重复检索会带来巨大的开销。为了解决这些局限，我们提出了MGRetrieval，一种通过意图特定记忆区域进行渐进式检索的方法，面向长期对话代理。MGRetrieval首先提取能够代表查询意图的线索……（摘要在此处截断）

    arXiv:2605.27437v2 Announce Type: replace-cross  Abstract: Memory retrieval is essential for long-term dialogue agents, as the retrieved results directly determine whether the agent can generate accurate and coherent responses. Existing agents typically rank memory items according to their semantic similarity to the complete query and select the top-ranked results. However, queries often contain answer-irrelevant content, which can introduce ranking bias and cause critical memories to be ranked below superficially related ones. Recent methods use reflective mechanisms to assess the retrieved results and perform additional retrieval when necessary. Nevertheless, they still rely on the same underlying retrieval strategy, while repeated retrieval introduces substantial overhead. To address these limitations, we propose MGRetrieval, a progressive retrieval method through intent-specific memory regions for long-term dialogue agents. MGRetrieval first extracts cues that represent the query i
    
[^39]: UxSID：面向超长序列的语义感知用户兴趣建模

    UxSID: Semantic-Aware User Interests Modeling for Ultra-Long Sequence

    [https://arxiv.org/abs/2605.09040](https://arxiv.org/abs/2605.09040)

    UxSID 通过语义 ID 与双层注意力机制构建语义组共享兴趣记忆，为超长用户行为序列建模提供兼顾效率与效果的第三条路径，实现 SOTA 性能并在大规模广告 A/B 测试中带来 0.337% 的收入提升。

    

    对超长用户行为序列进行建模需要在效率与效果之间进行艰难的权衡。现有范式要么依赖特定物品的检索，要么采用与物品无关的压缩方式，我们提出 UxSID 框架，探索第三条路径：语义组共享兴趣记忆。通过利用语义 ID（SIDs）和双层注意力策略，UxSID 无需承担特定物品模型的沉重开销，即可捕捉目标感知的用户偏好。这一端到端架构在计算简洁性与语义感知之间取得平衡，实现了最先进的性能，并在大规模广告 A/B 测试中带来 0.337% 的收入提升。

    arXiv:2605.09040v4 Announce Type: replace  Abstract: Modeling ultra-long user sequences involves a difficult trade-off between efficiency and effectiveness. While current paradigms rely on either item-specific search or item-agnostic compression, we propose UxSID, a framework exploring a third path: semantic-group shared interest memory. By utilizing Semantic IDs (SIDs) and a dual-level attention strategy, UxSID captures target-aware preferences without the heavy cost of item-specific models. This end-to-end architecture balances computational parsimony with semantic awareness, achieving state-of-the-art performance and a 0.337% revenue lift in large-scale advertising A/B test.
    

