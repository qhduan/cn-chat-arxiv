# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [MExAS: Measuring Exhaustive Agentic Search](https://arxiv.org/abs/2611.41869) | 该论文提出了MExAS基准，通过事实核查、编程、法律和医学领域的10个语料库系统评估智能体的穷尽式搜索能力，发现所有前沿搜索智能体在此类任务上均表现不佳。 |
| [^2] | [Do AI Assistants Fetch Empty Pages More? A Pre-Specified Log Study of ChatGPT-User Fetches, Referred Visits and Index Crawls on a Long-Tail Site](https://arxiv.org/abs/2611.41860) | 本预先规定的日志研究发现，ChatGPT的用户触发代理并不会比文章页面更频繁地重新抓取空页面或缺失页面，从而推翻了“AI助手更容易抓取空页面”的假设。 |
| [^3] | [From Category to Venue: Progressive Category-Collaborative Semantics Aligned Generative POI Recommendation](https://arxiv.org/abs/2611.41578) | 提出AlignGPR框架，通过双重类别-协同分词将POI类别知识和用户-POI协同语义编码进语义标识符，实现“类别→意图→行为”的渐进式语义对齐，弥合用户移动意图与行为模式间的脱节，提升基于大语言模型的生成式POI推荐效果。 |
| [^4] | [LAMP: Language-Aligned Multi-Intent Parallel Decoding of Semantic IDs for Generative Recommendation](https://arxiv.org/abs/2611.41409) | LAMP提出了一种单次遍历的生成式推荐解码方法，通过在多个学习到的意图槽位下对候选物品的完整语义ID评分并用LogSumExp池化，在保证解码效率的同时保留了码词耦合和多意图表达能力，避免了自回归解码的多次遍历和并行解码的“幽灵”元组问题。 |
| [^5] | [The Photo Gap: How Much Retrieval Accuracy Consumer Photographs Cost Zero-Shot Fashion Encoders](https://arxiv.org/abs/2611.41388) | 该论文通过在 DeepFashion Consumer-to-Shop 基准上零样本评估七个公开图像编码器，量化了消费者实拍照片相比商品目录图像所造成的检索精度损失（Recall@10 仅为 7.9% 至 46.6%），并设计了目录图像对照实验来区分照片难度与商品难度各自的贡献。 |
| [^6] | [Trust Matters: Unbiased Interleaving for Ranker Selection Under User Trust Bias](https://arxiv.org/abs/2611.41307) | 提出了首个信任感知平衡交错框架，通过新颖的信用归因机制，在任意程度的用户信任偏差下实现可证明无偏的排序器比较与保真度。 |
| [^7] | [Ledger: Learned Budget Allocation For Approximate Nearest Neighbor Search](https://arxiv.org/abs/2611.41192) | 该论文提出了Ledger框架，通过学习式方法在固定计算预算下为不同查询自适应地分配搜索力度，从而最大化近似最近邻搜索的召回率，解决了均匀预算分配对简单查询过度花费、对困难查询投入不足的问题。 |
| [^8] | [Jev-GR: Autoregressive Semantic ID Prediction with a Decision LLM for Generative Recommendation](https://arxiv.org/abs/2611.41084) | Jev-GR提出了一种基于Qwen大语言模型与OpenJev初始化适配器的生成式推荐方法，通过逐符号自回归预测语义ID、深度特定投影打分、分支位置平均损失的监督微调以及基于路径累积对数概率的束搜索来提升对未见物品的排序效果。 |
| [^9] | [A Multi-Layer Reference-Free Completeness Framework for Retrieval Tuning in ESG KPI Extraction](https://arxiv.org/abs/2611.41053) | 该论文提出了一个融合响应级完整性、字段级完整性、披露条件级完整性和拒答分类的多层无参考评估框架，使ESG KPI提取RAG系统在缺乏标注答案的情况下也能有效进行检索参数调优。 |
| [^10] | [Compare Before You Pack: Single-Pass Joint Evidence Selection for Long-Term Conversational Memory](https://arxiv.org/abs/2611.40954) | 提出了在冻结检索之上训练的单遍证据选择器 Vernier，它通过一次前向传播双向比较所有检索到的对话轮次，以单一固定阈值在预算内剪除冗余和过时内容，无需昂贵的离线 LLM 记忆构建即可为长期对话记忆保留紧凑的无损证据。 |
| [^11] | [Codebook-Based Semantic IDs in Generative Recommendation: Enabling Interface, Emerging Bottleneck](https://arxiv.org/abs/2611.40864) | 本文回顾了生成式推荐中基于码本语义ID的两阶段流水线，指出语义ID虽作为赋能接口取得成功，但尚未形成物品身份的稳定理论，并系统梳理了其在相似性保持、长尾偏斜、目录漂移、模型对齐及生产约束等方面的核心挑战。 |
| [^12] | [CollabBank: Compact Collaborative Memory for Accurate Federated Recommendation](https://arxiv.org/abs/2611.40811) | 该论文提出CollabBank，一种基于记忆库的联邦推荐新方法，将联邦协作建模为对服务器端紧凑协同记忆库的检索，利用预训练语言模型的语义化物品嵌入构建共享记忆，从而无需收集原始交互数据即可实现更精准的个性化推荐。 |
| [^13] | [Adapting Graph Construction with Learned Matrices for Cross-Modal Vector Search](https://arxiv.org/abs/2611.40712) | 提出了一种名为Matrix的基于图的索引，通过学习对称正定矩阵在图构建中自适应调整距离，并证明成对变换可在图修复时保持原始查询距离，从而提升跨模态（OOD）向量搜索的效率。 |
| [^14] | [CC-RankMixer: View-Centered Training of Per-Token FFNs for Industrial Ranking](https://arxiv.org/abs/2611.40710) | CC-RankMixer提出一种以视图为中心的训练参数化方法，通过共享权重中心耦合各P-FFN并借助乘性偏移保留视图特定变换，训练所得权重可无损折叠回独立P-FFN，在不增加推理成本的前提下显著提升工业排序的AUC和LogLoss。 |
| [^15] | [Synchronous Verified Semantic Caching: An Empirical Study](https://arxiv.org/abs/2611.40702) | 本文首次实证测量了在单层语义缓存中于返回前同步验证灰色地带命中的真实轻量级验证器，发现神谕验证器在相同错误率下可将命中率提升20-28个百分点，但现成的交叉编码器几乎无法实现这一收益。 |
| [^16] | [Does Positional Encoding Matter for Semantic ID-based Generative Recommendation?](https://arxiv.org/abs/2611.40349) | 论文提出SimPos方法，通过将用户交互顺序与残差量化层次顺序解耦，用无需额外参数的交互级和残差级注意力偏置取代Transformer的位置编码，从而有效提升基于语义ID的生成式推荐性能。 |
| [^17] | [When Does Query Expansion Help Agent Memory? A Multi-Seed Study of Selective Expansion and Gate Reliability](https://arxiv.org/abs/2611.40323) | 该论文提出仅在稠密检索置信度低时才触发的选择性查询侧扩展（SQE），通过多种子实验发现其能以55%的token节省带来0.9个百分点的Recall@5提升，但该增益未达到统计显著性，且固定top-1门控的可靠性不优于随机选择。 |
| [^18] | [ANTIDOTE: A Defense Harness for Retrieval Diversification and Evidence Consolidation in Agentic Recommender Systems](https://arxiv.org/abs/2611.40294) | 该论文提出Antidote防御框架与ARSBench基准测试，系统揭示并应对智能体推荐系统中检索候选多样性不足和重排序易被评论文本操纵这两大失效模式。 |
| [^19] | [OmniPreRank: Progressive Computation Reuse for Pre-Ranking as a Step towards Unified Ranking](https://arxiv.org/abs/2611.40289) | 提出 OmniPreRank，通过共享 Transformer 骨干上的浅层/深层双头设计与 GPU 状态缓存机制，使预排序深层阶段复用浅层阶段留下的中间计算状态而非重新计算，实现渐进式计算复用，作为迈向统一排序的低成本增量路径。 |
| [^20] | [Clipstral: Image, Video, and Multilingual Text Embedder](https://arxiv.org/abs/2611.40240) | Clipstral 是一个 1.2B 参数的开放权重双编码器模型，支持原生分辨率图像处理、视频理解以及任意长度的多语言文本嵌入，在检索和零样本分类任务上均表现卓越。 |
| [^21] | [Diagnosing the Limits of Large Language Models for Structured Scientific Evidence Extraction](https://arxiv.org/abs/2611.40039) | 该论文提出了一个基于模式约束的分层评估框架，系统性地诊断了大型语言模型在从科学全文中提取结构化证据时的可靠性及其能力边界。 |
| [^22] | [Adaptive Temporal Retrieval for Time-Sensitive Question Answering](https://arxiv.org/abs/2611.39979) | 提出TempoRAG，在稠密索引之上引入时间策略（双头查询路由器、动态日期窗口、充分性循环和日期感知句子选择），使系统能够显式判断检索必要性及证据时间范围，在时间敏感问答上优于标准RAG和固定日期过滤器。 |
| [^23] | [Unified Slate and Top-k User Modeling Under the Mixed Multinomial Logit Model](https://arxiv.org/abs/2611.39930) | 本文提出混合多项Logit模型（MXL）作为轻量级统一框架，能够同时处理top-k推荐和slate推荐两种任务，克服了现有方法忽略物品间竞争或架构复杂且互不兼容的问题。 |
| [^24] | [CRAFTS: Candidate-Ranking Agent with Feedback-Refined Transferable Skills](https://arxiv.org/abs/2611.39730) | CRAFTS框架将历史推荐经验中反复出现的偏好判断和候选比较模式抽象为可迁移的决策技能，并通过反馈精炼机制弥合技能检索与技能运用之间的差距，从而提升LLM推荐智能体的候选排序能力 |
| [^25] | [Beyond Single View: Cross-Modal Graph Transformation for LLM-based Recommendation](https://arxiv.org/abs/2611.39580) | 提出GTRec框架，通过将图结构转换为视觉模态以保留全局拓扑依赖，从而解决基于LLM推荐中的语义扁平化和"Lost-in-the-Middle"问题。 |
| [^26] | [Beyond Alternative Text: Institutional Semantic Preparation and Local Question Answering for STEM Documents](https://arxiv.org/abs/2611.39552) | 该论文提出“准备器/阅读器”架构，由机构用大型多模态推理模型一次性解读STEM文档并存储冗余可复用的语义层，盲人用户端通过小型CPU语言模型按需检索证据进行问答，从而将信息存储量与聆听时间分离，解决了屏幕阅读器在描述简洁性与细节完整性之间的两难。 |
| [^27] | [The Revision Is the Evidence: Evolution-Aware Retrieval for Auditing 5G Security Standards](https://arxiv.org/abs/2611.39386) | 该论文将3GPP修订历史本身作为审计证据，构建了包含近20万个变更请求的双时态协议演化图谱3GPP-EvoCorp及配套的SpecGuard系统，通过在查询日期冻结的快照下进行演化感知检索，生成每项主张均可溯源至变更请求或条款版本的5G安全标准审计报告。 |
| [^28] | [Toryx Stratum: Evidence Selection for Local Multi-Document QA](https://arxiv.org/abs/2611.39207) | 本文提出与30亿参数级开放权重语言模型配套的证据选择层 STRATUM，证明仅提供其从约35-45个候选中精选的至多十个段落，即可在三个多跳问答数据集上显著提升精确匹配率。 |
| [^29] | [PoTAS: Post-hoc Tail Alignment of Similarity Scores for Embedding Compatibility with Mixed Databases](https://arxiv.org/abs/2611.39198) | 提出事后框架PoTAS，通过尾部匹配校准与难负例精炼对齐新旧嵌入模型的相似度分数高分尾部，无需重新训练嵌入主干即可在混合数据库中有效合并检索结果。 |
| [^30] | [Towards Explainability with a Multi-Branch Gated and Cross-Attention Hybrid Rating Predictor Recommender System](https://arxiv.org/abs/2611.39145) | 该论文提出一种两阶段混合推荐系统，通过协同注意力自编码器学习嵌入并结合多分支门控聚合机制，在提升稀疏矩阵下评分预测精度的同时实现各信息源贡献的可解释性，微调后的AFIN在ML-100K和ML-1M上分别取得了0.9073和0.8497的最低RMSE。 |
| [^31] | [ViCam3D: Geometry-Supervised Virtual Cameras for Text-3D Scene Retrieval](https://arxiv.org/abs/2611.38902) | 该论文提出ViCam3D，一种几何监督的虚拟相机管线，通过贪心表面覆盖初始化相机集合并用轻量级网络优化其姿态以最大化几何覆盖与观测熵，进而渲染判别性视图并基于冻结EVA-CLIP构建可复用视觉索引，实现无需逐场景神经表示拟合的双向文本-3D场景检索。 |
| [^32] | [FOLBench: A Logic-Grounded Evaluation Suite for Evaluating Open-Ended Responses using Graph-Based Semantic Metrics on First-Order Logic form of Natural Language](https://arxiv.org/abs/2611.38479) | FOLBench是一个基于逻辑的评估套件，通过将自然语言转换为一阶逻辑并采用基于图的对称语义度量，为开放式回答提供可解释、确定性、可验证且可组合的评估信号。 |
| [^33] | [Where Should the Vectors Live? Locality-Aware Retrieval for RAG on Geo-Distributed SQL](https://arxiv.org/abs/2611.38297) | 该论文在地理分布式SQL数据库上比较了五种向量放置策略，发现近似最近邻搜索会显著放大网络距离——仅放置方式不同即可导致中位延迟相差112倍（6.4毫秒至700毫秒以上），而追求本地性的策略则需在数据新鲜度或写入延迟上付出代价。 |
| [^34] | [MOLDCAST: Contradiction Retrieval with a Single Inner Product](https://arxiv.org/abs/2611.38271) | MOLDCAST通过单一内积即可计算矛盾检测得分，使标准向量索引能直接在大规模语料库上执行矛盾检索，同时揭示了现有基准的捷径问题并构建了基于维基百科修订记录的新基准。 |
| [^35] | [SocialWeave: Supporting Comment-supplemented Navigation of Video Content with Structured Engagement with Community Comments](https://arxiv.org/abs/2611.38232) | SocialWeave将社区评论与基于视频内容的引导融合为导航支架，研究发现评论在用户路径决策时刻开辟了平行的咨询渠道，可用于验证和探索新方向。 |
| [^36] | [Rethinking Decomposition: A Controlled Pilot Study of Agentic Text-to-SQL](https://arxiv.org/abs/2611.38183) | 本文通过受控实验发现，在Text-to-SQL任务中，基于LLM的问题分解相比直接生成并未带来统计上显著的性能提升，从而质疑了智能体式问题分解的必要性。 |
| [^37] | [Skill-Venus: Towards Agent-Oriented Skill Search](https://arxiv.org/abs/2611.38132) | 该论文提出了面向智能体的技能搜索框架 Skill-Venus，通过技能搜索元技能使 LLM 智能体能够在任务执行过程中按需自主查询、检查并加载技能，并构建基于技能的合成数据流水线来训练该技能搜索模型。 |
| [^38] | [Delegate or Pay: LLM Agents Navigating Knowledge Graphs with Decision Models](https://arxiv.org/abs/2611.37204) | 提出将知识图谱问答中琐碎的关系选择决策委托给轻量级决策模型，避免昂贵的LLM在处理简单选择时浪费token，从而兼顾答案质量与推理成本。 |
| [^39] | [MELODI: Similarity-Identity Decoupling for Lightweight Ranking](https://arxiv.org/abs/2611.31940) | 本文提出相似性-身份解耦框架 MELODI，证明了相似度算子线性条件下“先池化后相似”与“先相似后池化”等价，从而以更高效的轻量级设计在公开及工业数据集上达到或超越现有排序基线。 |
| [^40] | [Beyond Semantic Relevance: Evidence-Supported Stopping Depth in Open-Set Hierarchical Event Linking](https://arxiv.org/abs/2611.16194) | 该论文揭示了层次化事件链接中的“全退避悖论”——66.4%的错误源于过度下降到缺乏证据支持的最细粒度叶子节点，一刀切退避策略在低密度场景有益却损害高密度场景，且15个以上基线方法均无法可靠超越全退避，从而主张应以证据支持而非单纯语义相关性来决定层次遍历的停止深度。 |
| [^41] | [What Constitutes Food Similarity? Visual Representations and Retrieval in Indian Cuisine](https://arxiv.org/abs/2610.37867) | 该研究超越以身份保持为导向的传统评估，利用七种预训练视觉表示在印度菜系上系统分析食物相似性检索，揭示不同表示如何组织并揭示（或掩盖）烹饪家族层面的关系结构。 |
| [^42] | [Jev-as-a-Judge for Brazilian Portuguese Information Retrieval: Relevance Assessment and Reranking](https://arxiv.org/abs/2610.23346) | 该研究证明，作为快速结构化决策模型的Jev充当“评判者”时，虽然在单个文档层面的相关性判断与人工标注存在一定差异，但其生成的相关性判断能产生与官方标注高度一致（Kendall's tau达0.90–0.93）的检索系统排名，并能有效充当重排序器，适用于巴西葡萄牙语信息检索。 |
| [^43] | [RCER: Reconstructing Cross-Evidence Relations for Iterative Retrieval-Augmented Generation](https://arxiv.org/abs/2610.19398) | 提出RCER迭代检索增强生成方法，通过轮间关系证据获取、推理上下文重构和跨证据组合推理，直接从积累的源段落中重构实体对应关系与推理依赖关系，从而更好地回答复杂问题。 |
| [^44] | [Coverage Is Not Redundancy: Maintenance Cost and Exposure of Query-Aware Admission Indexes in Vector Databases Under Workload Drift](https://arxiv.org/abs/2608.16043) | 本文发现向量数据库中查询感知准入索引的维护存在结构性限制，即覆盖率无法替代冗余观测，导致暴露度存在无法通过降低延迟消除的下限。 |
| [^45] | [Escaping the Euclidean Void: Manifold-Informed Flow Matching for Sequential Recommendation](https://arxiv.org/abs/2607.23762) | 提出MIRAGE框架，利用物品共现图在保持流匹配直线路径不变的前提下校正嵌入几何，解决生成式序列推荐中路径穿越缺乏有效物品语义的“欧几里得虚空”问题。 |
| [^46] | [BACH: A Bayesian Admixture of Contrastive Heads for Multi-Interest Two-Tower Retrieval](https://arxiv.org/abs/2607.08107) | BACH 将多兴趣双塔检索器中的多个对比头视为潜在检索组件，通过变分下界拟合每用户的 softmax 混合，以软职责向所有头发送加权对比梯度并用独立门控塔预测用户特定权重，从而克服目标路由设计在训练与服务间的不一致性以及无法表达用户级头权重差异的缺陷。 |
| [^47] | [Multi-Agent Transactive Memory](https://arxiv.org/abs/2606.19911) | 提出多智能体交互记忆（MATM）框架，通过群体级的共享存储与检索机制，让智能体能够复用彼此的运行轨迹中所蕴含的程序性知识，从而提升任务执行效率。 |
| [^48] | [Agentic Hybrid RAG for Evidence-Grounded Muon Collider Analysis](https://arxiv.org/abs/2606.10381) | 该论文提出了一种面向缪子对撞机研究的证据支撑型智能体混合RAG框架，通过融合稀疏词汇与稠密语义的混合检索器以及负责查询分解、证据扩展和有据答案生成的智能体推理模块，在不牺牲检索精度的情况下实现高效的科学证据定位、整合与验证。 |
| [^49] | [Enhancing LLM Medical Coding with Structured External Knowledge](https://arxiv.org/abs/2605.27377) | 提出RAG-Coding，一种无需训练的智能体方法，通过将ICD表格列表编码为知识图谱并将编码指南提炼为针对特定编码的摘要来增强大语言模型，显著提升了医学编码的准确性。 |
| [^50] | [OBLIQ-Bench: Exposing Overlooked Bottlenecks in Modern Retrievers with Latent and Implicit Queries](https://arxiv.org/abs/2605.06235) | 本文提出OBLIQ-Bench基准，通过五个基于真实长尾语料库的斜向搜索任务，揭示了检索与验证之间的不对称性——推理型大语言模型能可靠识别潜在相关性，但现有检索系统却难以召回大多数相关文档。 |
| [^51] | [VLM2Rec: Resolving Modality Collapse in Vision-Language Model Embedders for Multimodal Sequential Recommendation](https://arxiv.org/abs/2603.17450) | 本文提出VLM2Rec框架，通过弱模态惩罚机制解决视觉-语言模型嵌入器在多模态序列推荐中的模态坍缩问题，实现模态利用平衡并提升推荐准确性。 |
| [^52] | [Multi-Field Tool Retrieval](https://arxiv.org/abs/2602.05366) | 该论文识别出现有工具检索范式的三大根本挑战——工具文档不完整、查询与文档的语义粒度错配以及工具效用的多维度特性，并提出多字段工具检索方法以应对这些问题。 |

# 详细

[^1]: MExAS：衡量穷尽式智能体搜索

    MExAS: Measuring Exhaustive Agentic Search

    [https://arxiv.org/abs/2611.41869](https://arxiv.org/abs/2611.41869)

    该论文提出了MExAS基准，通过事实核查、编程、法律和医学领域的10个语料库系统评估智能体的穷尽式搜索能力，发现所有前沿搜索智能体在此类任务上均表现不佳。

    

    基于语言模型的智能体已成为查询文档语料库的流行方式，为用户提供了便捷访问海量数据的途径。然而，以往关于智能体搜索的工作在很大程度上忽视了穷尽式搜索这一问题：即在大规模语料库中找出每一个相关答案。这一场景在法律和医学等高风险领域尤为重要，因为哪怕只漏掉一个相关的法律案例或治疗方案，都可能造成严重后果。为弥补这一空白，我们提出了MExAS，一个用于系统评估智能体穷尽式搜索能力的基准。MExAS在事实核查、编程、法律和医学领域的10个语料库上引入了穷尽式搜索任务。利用MExAS，我们评估了基于Codex和Claude Code框架构建的前沿搜索智能体的性能。我们的结果表明，所有智能体在穷尽式搜索任务上都表现挣扎，表现最好的

    arXiv:2611.41869v1 Announce Type: new  Abstract: Language model-powered agents have become a popular approach to querying document corpora, providing users with easy access to vast amounts of data. However, prior work on agentic search has largely overlooked the problem of exhaustive search: identifying every relevant answer within a large-scale corpus. This setting is particularly important in high-stakes domains such as law and medicine, where failing to retrieve even a single relevant legal case or treatment option can have serious consequences. To address this gap, we introduce MExAS, a benchmark for systematically evaluating the exhaustive search capabilities of agents. MExAS introduces exhaustive search tasks over 10 corpora in fact-checking, programming, law, and medicine. Using MExAS, we evaluate the performance of frontier search agents built with the Codex and Claude Code harnesses. Our results show that all agents struggle on exhaustive search tasks, with the top performing 
    
[^2]: AI助手会更频繁地抓取空页面吗？对长尾网站上ChatGPT-User抓取、引荐访问与索引爬取的预先规定日志研究

    Do AI Assistants Fetch Empty Pages More? A Pre-Specified Log Study of ChatGPT-User Fetches, Referred Visits and Index Crawls on a Long-Tail Site

    [https://arxiv.org/abs/2611.41860](https://arxiv.org/abs/2611.41860)

    本预先规定的日志研究发现，ChatGPT的用户触发代理并不会比文章页面更频繁地重新抓取空页面或缺失页面，从而推翻了“AI助手更容易抓取空页面”的假设。

    

    当用户向AI助手提问时，助手可能会为该用户抓取一个网页，随后可能将用户引导至该网页。网站所有者可以在其日志中看到这两类事件，但据我们所知，以往的研究要么只统计爬虫请求，要么只统计引荐流量，从未在同一批页面上同时统计两者。我们报告了一项针对glasp.co（一个YouTube摘要页面网站）的观察性日志研究，涵盖了ChatGPT的用户触发代理（ChatGPT-User）在四周内（2026年10月27日至11月23日）抓取的数万个页面。分析计划在结果观察期开始前通过私人的、带时间戳的提交被固定下来；这并非公开注册，也无法从外部验证。研究使用Holm校正检验了三个单侧假设。H1假设（空页面和缺失页面比文章页面被更频繁地重新抓取）未获支持：空页面相对于文章页面的校正后重新抓取率比为0.84（95%置信区间为0.81至0.87）。探索性检查显示……

    arXiv:2611.41860v1 Announce Type: new  Abstract: When a person asks an AI assistant a question, the assistant may fetch a web page for that person and may then send the person to it. Site owners see both events in their logs, but to our knowledge prior studies count either crawler requests or referral traffic, not both on the same pages. We report an observational log study on glasp.co, a site of YouTube summary pages, covering tens of thousands of pages that ChatGPT's user-triggered agent (ChatGPT-User) fetched over four weeks (27 October to 23 November 2026). The analysis plan was fixed in a private, time-stamped commit before the outcome window; it is not a public registration and cannot be verified from outside. Three one-sided hypotheses were tested with Holm correction. H1, that empty and missing pages are re-fetched more than article pages, was not supported: the adjusted re-fetch rate ratio for empty versus article pages was 0.84 (95% CI 0.81 to 0.87). Exploratory checks show t
    
[^3]: 从类别到场所：渐进式类别-协同语义对齐的生成式POI推荐

    From Category to Venue: Progressive Category-Collaborative Semantics Aligned Generative POI Recommendation

    [https://arxiv.org/abs/2611.41578](https://arxiv.org/abs/2611.41578)

    提出AlignGPR框架，通过双重类别-协同分词将POI类别知识和用户-POI协同语义编码进语义标识符，实现“类别→意图→行为”的渐进式语义对齐，弥合用户移动意图与行为模式间的脱节，提升基于大语言模型的生成式POI推荐效果。

    

    下一个兴趣点（POI）推荐是基于位置服务中的一项基础任务。近年来，基于大语言模型（LLM）的生成式方法取得了令人瞩目的进展。然而，现有的基于LLM的方法往往忽视POI类别作为用户移动意图的直接载体，并忽视用户与POI之间的协同语义，导致用户的移动意图与其行为模式之间产生脱节。为解决这一问题，我们提出了AlignGPR——一个用于基于LLM的生成式POI推荐的渐进式协同语义对齐框架，该框架捕捉“POI类别→移动意图→行为模式”的深层语义关联。AlignGPR引入了双重类别-协同分词机制，通过残差量化将类别知识和协同信号编码到POI与用户的语义标识符（SID）中。所得到的SID前缀在很大程度上保留了类别信息……

    arXiv:2611.41578v1 Announce Type: cross  Abstract: Next Point-of-Interest (POI) recommendation is a fundamental task in location-based services. Recently, large language model (LLM)-based generative methods have shown promising progress. However, existing LLM-based methods often overlook POI categories as direct carriers of user mobility intents and neglect collaborative semantics between users and POIs, leading to a disconnect between users' mobility intents and their behavioral patterns. To address this issue, we propose AlignGPR, a progressive collaborative-semantic aligned framework for LLM-based generative POI recommendation, which captures the deep semantic association of POI category $\rightarrow$ mobility intent $\rightarrow$ behavioral pattern. AlignGPR introduces Dual Category-Collaborative Tokenization to encode category knowledge and collaborative signals into POI and user semantic identifiers (SIDs) via residual quantization. The resulting SID prefixes largely preserve cat
    
[^4]: LAMP：面向生成式推荐的语言对齐多意图语义ID并行解码

    LAMP: Language-Aligned Multi-Intent Parallel Decoding of Semantic IDs for Generative Recommendation

    [https://arxiv.org/abs/2611.41409](https://arxiv.org/abs/2611.41409)

    LAMP提出了一种单次遍历的生成式推荐解码方法，通过在多个学习到的意图槽位下对候选物品的完整语义ID评分并用LogSumExp池化，在保证解码效率的同时保留了码词耦合和多意图表达能力，避免了自回归解码的多次遍历和并行解码的“幽灵”元组问题。

    

    生成式推荐器通过预测离散语义ID（SIDs）来检索下一个物品，然而现有解码器在索引分辨率、解码效率和多意图表达能力之间面临着严峻的矛盾。自回归解码器需要通过多次骨干网络遍历串行化处理长编码，并可能通过束搜索将有效目标剪枝掉。并行解码器可以在单次遍历中对扁平编码进行评分，但预测单一的位置边缘分布会破坏物品内部的码词耦合，并可能将不受支持的“幽灵”元组与合理的购买行为绑定在一起。我们提出了LAMP（语言对齐多意图并行解码），这是一种单次遍历的生成式推荐器，它通过在多个学习到的意图槽位下对每个候选物品的完整ID进行评分，再通过LogSumExp进行池化，从而保持码词耦合。在训练过程中，一种软赢家通吃的混合损失将梯度集中在能更好解释观测目标的槽位上，同时两个仅用于训练的双向l……

    arXiv:2611.41409v1 Announce Type: cross  Abstract: Generative recommenders retrieve next items by predicting discrete semantic IDs (SIDs), yet existing decoders face an acute tension among index resolution, decoding efficiency, and multi-intent expressiveness. Autoregressive decoders serialize long codes across multiple backbone passes and risk pruning valid targets via beam search. Parallel decoders score flat codes in one pass, but predicting a single set of position-wise marginals breaks intra-item codeword coupling and can tie unsupported "ghost" tuples with plausible purchases. We introduce LAMP (Language-Aligned Multi-Intent Parallel Decoding), a single-pass generative recommender that preserves codeword coupling by scoring each candidate's complete ID under multiple learned intent slots before pooling via LogSumExp. During training, a soft winner-take-all mixture loss concentrates gradients on slots that better explain the observed target, while two training-only bidirectional l
    
[^5]: 照片差距：消费者照片使零样本时尚编码器损失多少检索精度

    The Photo Gap: How Much Retrieval Accuracy Consumer Photographs Cost Zero-Shot Fashion Encoders

    [https://arxiv.org/abs/2611.41388](https://arxiv.org/abs/2611.41388)

    该论文通过在 DeepFashion Consumer-to-Shop 基准上零样本评估七个公开图像编码器，量化了消费者实拍照片相比商品目录图像所造成的检索精度损失（Recall@10 仅为 7.9% 至 46.6%），并设计了目录图像对照实验来区分照片难度与商品难度各自的贡献。

    

    从照片中将服装匹配到其商品目录条目，是视觉搜索、穿搭和转售类产品的常规组成部分，而在实践中，这类系统通常直接使用发布状态的图像编码器，不进行针对任务的特定训练。此类系统在商品目录图像上进行调优和演示，但它们实际从用户那里接收到的照片，却是人们在手机上、在家中拍摄的。我们测量了这种差异所付出的代价。我们在 DeepFashion Consumer-to-Shop 基准上对七个公开发布的编码器（CLIP ViT-B/32、CLIP ViT-L/14、SigLIP ViT-B/16、FashionCLIP、Marqo-FashionCLIP、Marqo-FashionSigLIP 和 DINOv2）进行了零样本评估：以 47,434 张消费者照片作为查询，针对 16,941 件商品的 22,669 张目录图像进行检索，Recall@10 的范围为 7.9% 至 46.6%。为了将照片本身的难度与商品本身的难度区分开来，我们增加了一个对照组，即将相同 4,152 件服装的目录图像作为查询，在同一个图像库上进行检索。在相同的……（原文摘要在此处被截断）

    arXiv:2611.41388v1 Announce Type: cross  Abstract: Matching a garment to its catalog entry from a photograph is a routine component of visual search, styling and resale products, and in practice it is built on an image encoder used as released, without task-specific training. Such systems are tuned and demonstrated on catalog imagery, yet the photographs they receive from users are taken on phones, in homes, by people. We measure what that difference costs. Seven publicly released encoders (CLIP ViT-B/32, CLIP ViT-L/14, SigLIP ViT-B/16, FashionCLIP, Marqo-FashionCLIP, Marqo-FashionSigLIP and DINOv2) are evaluated zero-shot on the DeepFashion Consumer-to-Shop benchmark: 47,434 consumer photographs queried against 22,669 catalog images of 16,941 items. Recall@10 ranges from 7.9% to 46.6%. To separate the difficulty of the photograph from the difficulty of the item, we add a control in which catalog images of the same 4,152 garments serve as queries against the same gallery. On identical 
    
[^6]: 信任至关重要：用户信任偏差下用于排序器选择的无偏交错方法

    Trust Matters: Unbiased Interleaving for Ranker Selection Under User Trust Bias

    [https://arxiv.org/abs/2611.41307](https://arxiv.org/abs/2611.41307)

    提出了首个信任感知平衡交错框架，通过新颖的信用归因机制，在任意程度的用户信任偏差下实现可证明无偏的排序器比较与保真度。

    

    交错实验被广泛用于替代A/B测试，以加速排序系统之间的比较。然而，尽管具有理论保证，现有的“无偏”交错方法仍可能产生误导性结论，因为其分析依赖于在真实环境中并不成立的简化用户行为假设。因此，现有方法的一个重要局限性在很大程度上未被认识到：在现实形式的用户行为（如信任偏差）下，它们的理论保证可能失效。信任偏差是指用户对排序系统产生信任，并更倾向于与排名较高的结果进行交互。为了解决这一根本性局限，我们提出了信任感知平衡交错方法，这是首个通过新颖的信用归因机制，在任意程度的信任偏差下都能提供可证明无偏的排序器比较和保真度的交错框架。随后我们展示了现有的基于倾向得分的交错方法……

    arXiv:2611.41307v1 Announce Type: new  Abstract: Interleaving experiments are widely used in place of A/B tests to accelerate comparisons between ranking systems. Yet, despite their theoretical guarantees, existing "unbiased" interleaving methods can produce misleading conclusions because their analyses rely on simplified user behavior assumptions that do not hold in real-world settings. As a result, an important limitation of existing methods has remained largely unrecognized: their guarantees can fail under realistic forms of user behavior such as trust bias, where users develop trust in ranking systems and preferentially engage with higher-ranked results.   To resolve this fundamental limitation, we introduce Trust-Aware Balanced Interleaving, the first interleaving framework that provides provably unbiased ranker comparisons and fidelity under arbitrary levels of trust bias through a novel credit-attribution mechanism. We then show that existing propensity-scored interleaving metho
    
[^7]: Ledger：面向近似最近邻搜索的学习式预算分配

    Ledger: Learned Budget Allocation For Approximate Nearest Neighbor Search

    [https://arxiv.org/abs/2611.41192](https://arxiv.org/abs/2611.41192)

    该论文提出了Ledger框架，通过学习式方法在固定计算预算下为不同查询自适应地分配搜索力度，从而最大化近似最近邻搜索的召回率，解决了均匀预算分配对简单查询过度花费、对困难查询投入不足的问题。

    

    近似最近邻（ANN）搜索正被越来越多地用于支撑检索增强生成（即RAG）流水线，这些流水线用于将大语言模型（LLM）对接外部数据。为了保持检索的准确性，现有方法在查询运行之前就设定其搜索力度，目标是无论如何都要达到预定义的“召回率目标”。但对于一类日益增长的受计算或时间约束的工作负载来说，这是不可能实现的。相反，它们的目标是在固定预算下最大化召回率。众所周知，召回率收益会随搜索力度的增加而递减，如果将预算均匀地分配到查询工作负载中，要么会在召回率已趋于平缓的简单查询上过度花费力度，要么会在召回率仍在攀升的困难查询上投入不足。与此同时，现有的自适应方法仍然与召回率目标绑定。无论哪种方式，在紧张预算下运行的下游任务都会受到影响。本文提出了面向召回的学习式搜索力度预算分配框架Ledger……

    arXiv:2611.41192v1 Announce Type: cross  Abstract: Approximate nearest neighbor (ANN) search is increasingly used to power retrieval-augmented generation (a.k.a. RAG) pipelines, which are used to ground LLMs in external data. To keep retrieval accurate, existing methods set the search effort of a query before it runs, with the goal of hitting a predefined "recall target" at any cost. For a growing class of compute- or time-constrained workloads, this is not possible. Instead, their goal is to maximize recall under a fixed budget. Recall gains are known to diminish with search effort, and spending a budget uniformly across a query workload either (i) overspends effort on easy queries whose recall has flattened, or (ii) underspends it on hard queries whose recall is climbing. Adaptive methods, meanwhile, remain tied to recall targets. Either way, downstream tasks that operate under tight budgets suffer.   This paper presents the Learned Effort BuDGEting for Recall (a.k.a. Ledger) framewo
    
[^8]: Jev-GR：基于决策大语言模型的自回归语义ID预测生成式推荐方法

    Jev-GR: Autoregressive Semantic ID Prediction with a Decision LLM for Generative Recommendation

    [https://arxiv.org/abs/2611.41084](https://arxiv.org/abs/2611.41084)

    Jev-GR提出了一种基于Qwen大语言模型与OpenJev初始化适配器的生成式推荐方法，通过逐符号自回归预测语义ID、深度特定投影打分、分支位置平均损失的监督微调以及基于路径累积对数概率的束搜索来提升对未见物品的排序效果。

    

    大语言模型（LLMs）激发了人们对生成式推荐器的兴趣，这类推荐器结合物品描述与交互历史来预测用户下一步会选择什么。生成式推荐器通过逐符号预测语义标识符（SID）来检索物品。到达相同SID前缀的用户面临相同的目录内有效延续，但他们的历史记录可能偏好不同的子树。一个被观测物品的路径仅在与多个延续存在竞争的前缀处才能提供排序信号。我们提出Jev-GR，它使用Qwen主干网络以及以OpenJev初始化的适配器来编码用户的历史SID、对应的物品描述和当前前缀。深度特定的投影层基于共享的前缀状态对有效的下一符号进行打分。监督微调在每个目标的分支位置上对其损失取平均，束搜索则根据路径的累积对数概率对未见过的物品进行排序。

    arXiv:2611.41084v1 Announce Type: cross  Abstract: Large language models (LLMs) have spurred interest in generative recommenders that use item descriptions alongside interaction histories to predict what a user will choose next. Generative recommenders retrieve items by predicting semantic identifiers (SIDs) one symbol at a time. Users who reach the same SID prefix face the same catalog-valid continuations, yet their histories can favor different subtrees. An observed item's path supplies a ranking signal only at prefixes with competing continuations. We propose Jev-GR, which encodes a user's historical SIDs, their corresponding item descriptions, and the current prefix with a Qwen backbone and an OpenJev-initialized adapter. A depth-specific projection scores the valid next symbols from one shared prefix state. Supervised fine-tuning averages each target's loss over its branching positions, and beam search ranks unseen items by the cumulative log probabilities of their paths. On the A
    
[^9]: 面向ESG关键绩效指标提取中检索调优的多层无参考完整性框架

    A Multi-Layer Reference-Free Completeness Framework for Retrieval Tuning in ESG KPI Extraction

    [https://arxiv.org/abs/2611.41053](https://arxiv.org/abs/2611.41053)

    该论文提出了一个融合响应级完整性、字段级完整性、披露条件级完整性和拒答分类的多层无参考评估框架，使ESG KPI提取RAG系统在缺乏标注答案的情况下也能有效进行检索参数调优。

    

    用于ESG关键绩效指标（KPI）提取的检索增强生成（RAG）系统在很大程度上依赖于分块大小和检索深度等检索设置，但当无法大规模获得真实参考答案时，选择这些设置十分困难。本文利用基于数据完整性的无参考评估框架，研究抽取式ESG RAG流水线中的检索调优问题。我们定义了一个多层完整性框架，该框架结合了响应级完整性、面向结构化输出的字段级完整性、以披露为条件的完整性以及拒答分类体系。我们将该框架应用于对分层选取的欧洲可持续发展报告和ESG问题集上，针对分块大小和top-k检索进行参数扫描。结果表明，检索参数会显著影响完整性和成本，且所提出的框架为在没有标注参考答案的情况下比较不同配置提供了一种实用的方法。

    arXiv:2611.41053v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) systems for ESG KPI extraction depend strongly on retrieval settings such as chunk size and retrieval depth, but selecting these settings is difficult when ground-truth answers are unavailable at scale. This paper studies retrieval tuning in an extractive ESG RAG pipeline using a reference-free evaluation framework based on data completeness. We define a multi-layer completeness framework that combines response-level completeness, field-level completeness for structured outputs, disclosure-conditional completeness, and a refusal taxonomy. We apply this framework to a parameter sweep over chunk size and top-k retrieval on a stratified set of European sustainability reports and ESG questions. The results show that retrieval parameters materially affect completeness and cost, and that the proposed framework provides a practical way to compare configurations without annotated reference answers. The framew
    
[^10]: 先比较再打包：面向长期对话记忆的单遍联合证据选择

    Compare Before You Pack: Single-Pass Joint Evidence Selection for Long-Term Conversational Memory

    [https://arxiv.org/abs/2611.40954](https://arxiv.org/abs/2611.40954)

    提出了在冻结检索之上训练的单遍证据选择器 Vernier，它通过一次前向传播双向比较所有检索到的对话轮次，以单一固定阈值在预算内剪除冗余和过时内容，无需昂贵的离线 LLM 记忆构建即可为长期对话记忆保留紧凑的无损证据。

    

    长期对话智能体需要在数百个会话之上回答查询，而其中只有少数轮次能够支撑答案。逐字检索（verbatim retrieval）对每个轮次单独评分以衡量主题相关性，无法捕捉状态更新、多轮关联以及跨查询校准，迫使系统在固定的 top-k 窗口内输入嘈杂且过时的轮次。因此，大多数记忆系统依赖离线的 LLM 记忆构建来解决冲突、关联会话并压缩上下文，这会消耗数千万 token，并不可逆地丢失日期或措辞信息。为了直接在无损的逐字检索之上恢复这些优势，我们提出了 Vernier，一个在冻结检索之上训练的单遍证据选择器。给定查询和检索到的候选内容，Vernier 在一次前向传播中双向比较所有轮次，保留紧凑的证据集合，并在预算内通过单一固定阈值剪除冗余或过时的轮次。在零样本设置下，该方法在五个阅读器和四个基准上进行了评估。

    arXiv:2611.40954v1 Announce Type: cross  Abstract: Long-term conversational agents answer queries over hundreds of sessions where few turns support the answer. Verbatim retrieval scores turns individually for topical relevance, missing state updates, multi-turn links, and cross-query calibration, forcing systems to feed noisy, outdated turns inside a fixed top-$k$ window. Most memory systems therefore rely on offline LLM memory construction to resolve conflicts, link sessions, and compact context, burning tens of millions of tokens and irreversibly losing dates or phrasing. To recover these benefits directly over lossless verbatim retrieval, we propose Vernier, a single-pass evidence selector trained over frozen retrieval. Given a query and retrieved candidates, Vernier compares all turns bidirectionally in one forward pass, retains compact evidence sets, and prunes redundant or outdated turns within a budget under one fixed threshold. Evaluated zero-shot across five readers and four b
    
[^11]: 生成式推荐中基于码本的语义ID：赋能接口与新出现的瓶颈

    Codebook-Based Semantic IDs in Generative Recommendation: Enabling Interface, Emerging Bottleneck

    [https://arxiv.org/abs/2611.40864](https://arxiv.org/abs/2611.40864)

    本文回顾了生成式推荐中基于码本语义ID的两阶段流水线，指出语义ID虽作为赋能接口取得成功，但尚未形成物品身份的稳定理论，并系统梳理了其在相似性保持、长尾偏斜、目录漂移、模型对齐及生产约束等方面的核心挑战。

    

    基于码本的语义ID（Semantic IDs，SIDs）是通过对物品表示进行量化而生成的短离散码序列，它通过将目录规模的检索转化为低基数生成，使生成式推荐变得切实可行。然而，这一接口如今也集中了该领域最棘手的问题。我们以过去-现在-未来的视角重新审视基于SID推荐的标准两阶段流水线——先使用RQ-VAE、K-means变体或相关方法进行物品标记化，再训练生成器来输出所得的编码。我们的核心论点是：这些标识符作为赋能接口取得了成功，但尚未成为推荐系统中物品身份的稳定理论：单个SID必须同时保持行为上有用的相似性、在头部-尾部偏斜下保护物品身份、在目录漂移中保持有效、与语言模型生成器对齐，并在生产约束下保持可解码性。我们围绕五个……（原文在此处截断）

    arXiv:2611.40864v1 Announce Type: cross  Abstract: Codebook-based semantic IDs (SIDs), short discrete code sequences produced by quantization over item representations, made generative recommendation practical by turning catalog-scale retrieval into low-cardinality generation. Yet the same interface now concentrates the field's hardest questions. We revisit the canonical two-stage pipeline for SID-based recommendation - item tokenization using RQ-VAE, K-means variants, or related methods, followed by training a generator to emit the resulting codes - as a past-present-future story. Our thesis is that these identifiers succeeded as an enabling interface, but not yet as a stable theory of item identity for recommendation: a single SID must simultaneously preserve behaviorally useful similarity, protect identity under head-tail skew, survive catalog drift, align with language-model generators, and remain decodable under production constraints. We organize the present literature around fiv
    
[^12]: CollabBank：面向精准联邦推荐的紧凑协同记忆库

    CollabBank: Compact Collaborative Memory for Accurate Federated Recommendation

    [https://arxiv.org/abs/2611.40811](https://arxiv.org/abs/2611.40811)

    该论文提出CollabBank，一种基于记忆库的联邦推荐新方法，将联邦协作建模为对服务器端紧凑协同记忆库的检索，利用预训练语言模型的语义化物品嵌入构建共享记忆，从而无需收集原始交互数据即可实现更精准的个性化推荐。

    

    联邦推荐旨在跨分布式客户端构建个性化推荐模型，而无需在中央服务器上收集客户端的原始交互数据。有效的联邦协作需要在异构客户端之间共享有用的知识。然而，现有方法在融合客户端间的协同知识时，并未显式区分不同的行为模式，这可能导致传输无关信息，同时忽略对目标客户端有用的信号。此外，大多数方法通过迭代式联邦优化来学习此类知识，需要反复的客户端-服务器通信轮次来更新共享状态。在本工作中，我们提出CollabBank（协同记忆库），这是一种新颖的基于记忆的方法，将联邦协作转化为对服务器端紧凑记忆库的检索。在服务器端，CollabBank首先利用预训练语言模型提供的语义丰富的物品嵌入来构建一个小型可共享的……

    arXiv:2611.40811v1 Announce Type: new  Abstract: Federated recommendation aims to build personalized recommendation models across distributed clients without collecting their raw interaction data on a central server. Effective federated collaboration requires sharing useful knowledge across heterogeneous clients. However, existing methods combine collaborative knowledge across clients without explicitly separating distinct behavioral patterns, potentially transferring irrelevant information while overlooking useful signals for a target client. Moreover, most learn such knowledge through iterative federated optimization, requiring repeated client-server rounds to update shared states.   In this work, we propose CollabBank (Collaborative Memory Bank), a novel memory-based method that casts federated collaboration as retrieval over compact server-side memories. On the server, CollabBank first uses semantically rich item embeddings from a pretrained language model to construct a small shar
    
[^13]: 基于学习矩阵的图构建自适应方法用于跨模态向量搜索

    Adapting Graph Construction with Learned Matrices for Cross-Modal Vector Search

    [https://arxiv.org/abs/2611.40712](https://arxiv.org/abs/2611.40712)

    提出了一种名为Matrix的基于图的索引，通过学习对称正定矩阵在图构建中自适应调整距离，并证明成对变换可在图修复时保持原始查询距离，从而提升跨模态（OOD）向量搜索的效率。

    

    多模态检索增强生成（RAG）的最新进展增加了对高效分布外（OOD）向量搜索的需求，在这类搜索中查询向量与基础向量遵循不同的分布。主流的基于图的索引对分布内（ID）查询表现良好，但对于OOD查询，通常需要显著更多的距离计算才能达到相同的召回率。尽管现有的OOD方法使用采样查询来改进图构建，搜索过程仍需检查大量候选对象。本文提出了Matrix，一种在图构建过程中学习如何调整距离的基于图的索引。具体而言，我们推导出一个唯一的对称正定矩阵，使变换后的基础向量与OOD查询之间的距离差二阶矩相匹配。我们还证明了成对变换在图修复过程中能够保持原始查询距离。为进一步提高搜索效率，我们……（摘要在此处截断）

    arXiv:2611.40712v1 Announce Type: cross  Abstract: Recent advances in multimodal retrieval-augmented generation (RAG) have increased the demand for efficient out-of-distribution (OOD) vector search, in which query and base vectors follow different distributions. Mainstream graph-based indexes perform well for in-distribution (ID) queries but often require substantially more distance computations for OOD queries to achieve the same recall. Although existing OOD methods use sampled queries to improve graph construction, searches still need to examine many candidates. In this paper, we propose Matrix, a graph-based index that learns how to adjust distances during graph construction. Specifically, we derive a unique symmetric positive definite matrix that matches the second moments of distance differences for transformed base vectors and OOD queries. We also prove that paired transformations preserve the original query distances during graph repair. To further improve search efficiency, we
    
[^14]: CC-RankMixer：面向工业排序的以视图为中心的逐Token前馈网络训练

    CC-RankMixer: View-Centered Training of Per-Token FFNs for Industrial Ranking

    [https://arxiv.org/abs/2611.40710](https://arxiv.org/abs/2611.40710)

    CC-RankMixer提出一种以视图为中心的训练参数化方法，通过共享权重中心耦合各P-FFN并借助乘性偏移保留视图特定变换，训练所得权重可无损折叠回独立P-FFN，在不增加推理成本的前提下显著提升工业排序的AUC和LogLoss。

    

    工业排序模型需要具有强表达力的特征交互，同时不能增加线上服务成本。RankMixer采用了无参数的Token混合和独立的逐Token前馈网络（P-FFN）。我们提出CC-RankMixer，这是一种以视图为中心的训练参数化方法，它通过共享的权重中心耦合各个P-FFN，同时通过乘性偏移保留视图特定的变换。学习到的有效权重可以在部署前被精确地折叠回普通的独立P-FFN，从而保持已部署的P-FFN计算图及其理论推理计算量不变。我们推导了跨视图梯度耦合和有效权重更新，以刻画共享学习信号与专有学习信号之间的相互作用。在使用原始排序损失和Adagrad优化器的情况下，CC-RankMixer在KuaiRand-27K、MovieLens-1M和工业音乐数据集上的AUC和LogLoss均优于RankMixer。在工业音乐数据集上，AUC从0.7119提升至0.7245，LogLoss从0.61……（摘要在此处截断）

    arXiv:2611.40710v1 Announce Type: new  Abstract: Industrial ranking models need expressive feature interactions without increasing serving cost. RankMixer uses parameter-free token mixing and independent per-token feed-forward networks (P-FFNs). We propose CC-RankMixer, a view-centered training parameterization that couples P-FFNs through a shared weight center while preserving view-specific transformations through multiplicative offsets. The learned effective weights fold exactly into ordinary independent P-FFNs before deployment, preserving the deployed P-FFN graph and its theoretical inference computation. We derive cross-view gradient coupling and effective-weight updates to characterize how shared and specialized learning signals interact. Using the original ranking loss with Adagrad, CC-RankMixer improves both AUC and LogLoss over RankMixer on KuaiRand-27K, MovieLens-1M, and industrial music. On industrial music, AUC increases from 0.7119 to 0.7245 and LogLoss decreases from 0.61
    
[^15]: 同步验证式语义缓存：一项实证研究

    Synchronous Verified Semantic Caching: An Empirical Study

    [https://arxiv.org/abs/2611.40702](https://arxiv.org/abs/2611.40702)

    本文首次实证测量了在单层语义缓存中于返回前同步验证灰色地带命中的真实轻量级验证器，发现神谕验证器在相同错误率下可将命中率提升20-28个百分点，但现成的交叉编码器几乎无法实现这一收益。

    

    语义缓存在新查询与旧查询足够相似时会复用大语言模型过去的答案，但相似并不等于正确：在本文研究的基准测试中，宽松的静态阈值会在11-34%的请求上返回错误答案。先前的工作要么学习更好的阈值（vCache），要么增加一个异步运行、位于服务路径之外的LLM裁判，并在评估时用神谕替代该裁判（Krites）。我们测量了此前缺失的情形：一个真实的、轻量级的验证器，在单层缓存中对灰色地带的命中进行同步检查，并在其被返回之前完成验证。我们在匹配的错误率下，将其与静态阈值和自适应阈值进行比较，使用了两个公开基准（约21万个请求）、第三个改述数据集以及真实的客服流量。在使用神谕验证器时，同步门控在匹配错误率下将命中率提升了20-28个百分点，说明该机制具有真实的提升空间。而现成的交叉编码器几乎无法捕捉到这一空间：

    arXiv:2611.40702v1 Announce Type: new  Abstract: Semantic caches reuse an LLM's past answer when a new query is similar enough to an old one, but similarity is not correctness: on the benchmarks studied here, a loose static threshold serves a wrong answer on 11-34% of requests. Prior work either learns better thresholds (vCache) or adds an LLM judge that runs asynchronously, off the serving path, and is evaluated with an oracle in place of the judge (Krites). We measure the missing case: a real, lightweight verifier that checks gray-zone hits synchronously, before they are served, in a single-tier cache. We compare it with static and adaptive thresholds at matched error rate on two public benchmarks (about 210,000 requests), a third paraphrase dataset, and real customer-support traffic.   With an oracle verifier, synchronous gating raises hit rate by 20-28 percentage points at matched error rate, so the mechanism has real headroom. An off-the-shelf cross-encoder captures little of it: 
    
[^16]: 位置编码对基于语义ID的生成式推荐重要吗？

    Does Positional Encoding Matter for Semantic ID-based Generative Recommendation?

    [https://arxiv.org/abs/2611.40349](https://arxiv.org/abs/2611.40349)

    论文提出SimPos方法，通过将用户交互顺序与残差量化层次顺序解耦，用无需额外参数的交互级和残差级注意力偏置取代Transformer的位置编码，从而有效提升基于语义ID的生成式推荐性能。

    

    语义ID（Semantic IDs）已成为生成式推荐中一种有效的表示方式，其中每个物品由多个离散编码表示。这些编码通常沿用户交互序列被序列化为扁平化的词元序列以进行生成式建模。然而，这种形式将两种结构上不同的位置变化来源耦合在一起：用户交互的序列顺序和由残差量化引起的层次顺序。我们认为这两种结构应当在各自的位置轴上分别建模。基于这一洞察，我们提出了SimPos，这是一种简单的结构感知位置建模方法，它用分离的交互级和残差级注意力偏置取代Transformer骨干网络的位置编码，且无需额外的可学习参数。在四个真实世界推荐数据集上，使用不同骨干网络和残差分词器的实验表明……

    arXiv:2611.40349v1 Announce Type: cross  Abstract: Semantic IDs have emerged as an effective representation for generative recommendation, where each item is represented by multiple discrete codes. These codes are typically serialized along the user interaction sequence into a flattened token sequence for generative modeling. However, such a formulation couples two structurally different sources of positional variation: the sequential order of user interactions and the hierarchical order induced by residual quantization. We argue that these two structures should be modeled on their respective positional axes. Based on this insight, we propose SimPos, a simple structure-aware positional modeling method that replaces the Transformer backbone's positional encoding with separate interaction-level and residual-level attention biases, requiring no additional learnable parameters. Experiments on four real-world recommendation datasets with different backbones and residual tokenizers show that
    
[^17]: 查询扩展何时有助于智能体记忆？关于选择性扩展与门控可靠性的多种子研究

    When Does Query Expansion Help Agent Memory? A Multi-Seed Study of Selective Expansion and Gate Reliability

    [https://arxiv.org/abs/2611.40323](https://arxiv.org/abs/2611.40323)

    该论文提出仅在稠密检索置信度低时才触发的选择性查询侧扩展（SQE），通过多种子实验发现其能以55%的token节省带来0.9个百分点的Recall@5提升，但该增益未达到统计显著性，且固定top-1门控的可靠性不优于随机选择。

    

    长时程软件智能体会存储执行轨迹，并在之后用自然语言问题来检索这些轨迹，因此查询与记忆内容是用不同的“语言”书写的。LLM查询扩展可以弥合这一鸿沟，但它需要对每次查询都进行生成，成本较高。我们研究了选择性查询侧扩展（SQE），该方法仅当top-1稠密检索得分较低时，才使用假设性执行轨迹和改写来扩展查询，然后通过倒数排名融合（RRF）融合所有排名结果。在8个重采样并重建索引的记忆库上（针对SWE-smith智能体步骤的4,000次查询），SQE在仅扩展48%查询的情况下达到69.4%的Recall@5；在按token计量的复测中，其LLM token消耗比始终开启的扩展方案少55%。相对于稠密检索的观测增益为0.9个Recall@5百分点（95%置信区间[+0.1, +1.7]，Holm校正后p=0.092）。Recall@1有所下降，且在相似预算下，固定的top-1门控相比随机选择并未表现出可靠增益。在预言分析中……

    arXiv:2611.40323v1 Announce Type: cross  Abstract: Long-horizon software agents store execution traces and later retrieve them with natural-language questions, so the query and the memory are written in different "languages". LLM query expansion can bridge this gap, but it costs generation on every query. We study Selective Query-Side Expansion (SQE), which expands a query with hypothetical execution traces and paraphrases only when the top-1 dense retrieval score is low, then fuses all rankings with Reciprocal Rank Fusion. Across 8 resampled memory stores with rebuilt indices (4,000 queries over SWE-smith agent steps), SQE reaches 69.4% Recall@5 while expanding 48% of queries; in a token-measured rerun it uses 55% fewer LLM tokens than always-on expansion. The observed gain over dense retrieval is 0.9 Recall@5 points (95% CI [+0.1, +1.7], Holm-adjusted p=0.092). Recall@1 drops, and the fixed top-1 gate shows no reliable gain over random selection at a similar budget. In an oracle anal
    
[^18]: ANTIDOTE：面向智能体推荐系统的检索多样化与证据整合防御框架

    ANTIDOTE: A Defense Harness for Retrieval Diversification and Evidence Consolidation in Agentic Recommender Systems

    [https://arxiv.org/abs/2611.40294](https://arxiv.org/abs/2611.40294)

    该论文提出Antidote防御框架与ARSBench基准测试，系统揭示并应对智能体推荐系统中检索候选多样性不足和重排序易被评论文本操纵这两大失效模式。

    

    智能体推荐系统作为代理，架起用户与平台之间的桥梁。它们接收用户请求，并通过主动查询外部工具来检索候选项目、收集用于重排序的证据，从而构建推荐结果。然而，对外部检索候选项目和评论证据的依赖，在“先检索后重排序”的流程中引入了两种不同的失效模式：检索阶段候选项目曝光度受限，以及重排序阶段易受评论文本操纵的影响。为了系统地研究这些问题，我们构建了智能体推荐系统基准测试ARSBench，实验表明检索阶段的多样性不足会限制下游品牌和特征的覆盖范围，而注入的无属性主观文本能够操纵产品排名。为解决这些问题，我们提出了Antidote，一个专为智能体推荐系统设计的防御框架。它采用Forage模块来探测局部代表性不足的特征并（摘要在此处截断）

    arXiv:2611.40294v1 Announce Type: cross  Abstract: Agentic recommender systems operate as proxies to bridge users with platforms. They receive requests and construct recommendations by actively querying external tools to retrieve candidates and gather evidence for reranking. However, reliance on externally retrieved candidates and review evidence introduces two distinct failure modes in the retrieve-then-rerank pipeline: limited candidate exposure at retrieval and susceptibility to review-text manipulation during reranking. To systematically investigate these issues, we construct an Agentic Recommender Systems Benchmark, ARSBench, demonstrating that retrieval-stage diversity deficits constrain downstream brand and feature coverage, while injected attribute-free subjective text can manipulate product rankings. To address these issues, we propose Antidote, a defense harness designed for agentic recommender systems. It employs a Forage module to probe locally underrepresented features and
    
[^19]: OmniPreRank：面向统一排序的渐进式计算复用预排序方法

    OmniPreRank: Progressive Computation Reuse for Pre-Ranking as a Step towards Unified Ranking

    [https://arxiv.org/abs/2611.40289](https://arxiv.org/abs/2611.40289)

    提出 OmniPreRank，通过共享 Transformer 骨干上的浅层/深层双头设计与 GPU 状态缓存机制，使预排序深层阶段复用浅层阶段留下的中间计算状态而非重新计算，实现渐进式计算复用，作为迈向统一排序的低成本增量路径。

    

    统一排序旨在用单一模型取代“召回—排序”级联架构，正在推荐领域受到关注，但工业广告系统中各阶段与竞价、候选过滤及业务规则紧密耦合，整体替换代价高昂。我们探索一条渐进式路径：各阶段保留其决策职能，同时将其模型与计算逐步合并，使后续阶段延续先前阶段的计算，而非从头重新开始。我们将该设计实例化为 OmniPreRank——一个多任务 Transformer，在预排序内部跨过滤器合并计算。共享骨干网络在两个深度上分别设置浅层与深层头部，各自预测一个排序信号以及用于竞价的交易价值。浅层轮次为全部候选打分；在竞价与引擎侧过滤之后，深层轮次从保留候选的中间状态继续计算。GPU 状态缓存与请求路由机制支持计算跨请求延续。

    arXiv:2611.40289v1 Announce Type: new  Abstract: Unified ranking, which replaces the retrieval-and-ranking cascade with one model, is gaining attention in recommendation, but industrial advertising systems tightly couple each stage with bidding, candidate filtering, and business rules, making wholesale replacement costly. We pursue an incremental path: stages retain their decision roles while their models and computation are progressively merged, so later stages continue earlier computation rather than restarting. We instantiate this design as OmniPreRank, a multitask Transformer that merges computation across a filter within pre-ranking. Shallow and Deep heads at two depths of a shared backbone each predict a ranking signal and the transaction value used for bidding. The shallow round scores all candidates; after bidding and engine-side filtering, the deep round resumes from retained candidates' intermediate states. GPU state caching and request routing enable continuation across requ
    
[^20]: Clipstral：图像、视频与多语言文本嵌入器

    Clipstral: Image, Video, and Multilingual Text Embedder

    [https://arxiv.org/abs/2611.40240](https://arxiv.org/abs/2611.40240)

    Clipstral 是一个 1.2B 参数的开放权重双编码器模型，支持原生分辨率图像处理、视频理解以及任意长度的多语言文本嵌入，在检索和零样本分类任务上均表现卓越。

    

    将图像、视频和文本嵌入到一个共享空间中，能够对大规模媒体集合进行检索、整理和零样本分类。真实的媒体集合是异构的，其中的图像和视频具有广泛的分辨率范围，而其描述文本可能很长且是多语言的。然而，目前尚无紧凑的开放模型能在这一完整范围内同时擅长检索与分类任务。我们提出了 Clipstral，一个为此场景而构建的 1.2B 参数开放权重双编码器。其视觉塔是一个视觉 Transformer，能够以原始分辨率和宽高比处理图像，并通过一个轻量级的时空编码器扩展至视频处理，该编码器可联合关注所有帧的图像块 token；其文本塔则可嵌入多种语言、任意长度的文本。在一个涵盖四种分辨率下 37 个图像和视频基准的统一零样本评测协议下，我们将 Clipstral 与参数量高达 4B 的 13 个开放权重编码器进行了比较。Clipstral 是最强的图像和（摘要在此处截断）

    arXiv:2611.40240v1 Announce Type: cross  Abstract: Embedding images, videos and text in a shared space enables retrieval, curation and zero-shot classification over large media collections. Real collections are heterogeneous, with images and videos across a wide range of resolutions and descriptions that can be long and multilingual. Yet, no compact open model excels at both retrieval and classification across this full range. We introduce Clipstral, a 1.2B open-weight dual encoder built for this setting. The vision tower is a vision transformer that can process images at their native resolution and aspect ratio, and extends to video through a lightweight spatio-temporal encoder that attends jointly to the patch tokens of all frames; the text tower embeds text of any length in many languages. Under one zero-shot protocol covering 37 image and video benchmarks at four resolutions, we compare Clipstral with 13 open-weight encoders up to 4B parameters. Clipstral is the strongest image and
    
[^21]: 诊断大型语言模型在结构化科学证据提取中的局限性

    Diagnosing the Limits of Large Language Models for Structured Scientific Evidence Extraction

    [https://arxiv.org/abs/2611.40039](https://arxiv.org/abs/2611.40039)

    该论文提出了一个基于模式约束的分层评估框架，系统性地诊断了大型语言模型在从科学全文中提取结构化证据时的可靠性及其能力边界。

    

    科学证据主要以非结构化文章的形式传播，而许多下游工作流程需要关于研究人群、变量、方法和定量发现的结构化表示。大型语言模型（LLM）为实现这一转换的自动化提供了一条有前景的途径，但它们在从解析后的科学全文中构建受模式约束的证据记录方面的可靠性仍缺乏充分理解。证据综合是一个代表性的应用场景：系统综述和荟萃分析在进行定量整合之前，需要准确、结构化的研究信息。我们提出了一个基于模式约束的、分层级的结构化科学证据提取评估框架，其任务难度从单一实体识别逐步提升到关系元组以及语料库级别的统计任务。我们在五个科学领域对前沿的商业模型和开源权重模型进行了评估（摘要原文在此处被截断）。

    arXiv:2611.40039v1 Announce Type: new  Abstract: Scientific evidence is predominantly communicated through unstructured articles, while many downstream workflows require structured representations of study populations, variables, methods, and quantitative findings. Large language models (LLMs) offer a promising route toward automating this transformation, yet their reliability in constructing schema-constrained evidence records from parsed scientific full texts remains insufficiently understood. Evidence synthesis is a representative use case in which systematic reviews and meta-analyses require accurate, structured study information before quantitative integration can begin. We present a schema-grounded, tiered evaluation framework for structured scientific evidence extraction that increases task difficulty from single-entity identification to relational tuples and corpus-level statistical tasks. We evaluate frontier commercial and open-weight models across five scientific domains und
    
[^22]: 面向时间敏感问答的自适应时序检索

    Adaptive Temporal Retrieval for Time-Sensitive Question Answering

    [https://arxiv.org/abs/2611.39979](https://arxiv.org/abs/2611.39979)

    提出TempoRAG，在稠密索引之上引入时间策略（双头查询路由器、动态日期窗口、充分性循环和日期感知句子选择），使系统能够显式判断检索必要性及证据时间范围，在时间敏感问答上优于标准RAG和固定日期过滤器。

    

    许多问题的答案会随时间而变化，但标准的检索增强生成（RAG）仅按语义相似度对段落进行排序，并未显式决定是否需要检索以及证据应覆盖哪些日期。TempoRAG在单一稠密索引之上增加了一个时间策略：一个双头查询路由器（判断检索必要性以及问题属于当前、历史还是无时间性），一个宽度跟随问题时间线索的日期窗口，一个充分性循环，以及日期感知的句子选择。我们将一个冻结配置与无检索、标准RAG、固定的±2年过滤器以及TempRALM式年份衰减排序器进行比较，所有检索系统共享抽取式阅读器、答案投影和实体截断。该策略在77个模板化问题上与固定过滤器持平（精确匹配0.948 vs. 0.935，McNemar p=1.0），在193个关于六个保留实体的问题上显著优于固定过滤器（0.762 vs. 0.684，p=6.1e-5），并在包含度指标上具有不显著的优势。

    arXiv:2611.39979v1 Announce Type: new  Abstract: Answers to many questions change over time, yet standard retrieval-augmented generation (RAG) ranks passages by semantic similarity alone and makes no explicit decision about whether to retrieve or which dates the evidence should cover. TempoRAG adds a temporal policy on top of one dense index: a two-head query router (retrieval necessity; current, historical, or timeless), a date window whose width follows the question's time cue, a sufficiency loop, and date-aware sentence selection. We compare one frozen configuration with no retrieval, standard RAG, a fixed +/-2-year filter, and a TempRALM-style year-decay ranker, with an extractive reader, answer projection, and entity cut shared by all retrieving systems. The policy ties the fixed filter on 77 templated questions (exact match 0.948 vs. 0.935, McNemar p=1.0), beats it on 193 questions about six held-out entities (0.762 vs. 0.684, p=6.1e-5), and has a non-significant containment edge
    
[^23]: 基于混合多项Logit模型的统一Slate与Top-k用户建模

    Unified Slate and Top-k User Modeling Under the Mixed Multinomial Logit Model

    [https://arxiv.org/abs/2611.39930](https://arxiv.org/abs/2611.39930)

    本文提出混合多项Logit模型（MXL）作为轻量级统一框架，能够同时处理top-k推荐和slate推荐两种任务，克服了现有方法忽略物品间竞争或架构复杂且互不兼容的问题。

    

    当用户只能从多个推荐物品中选择一个时，物品之间会相互竞争。现有的top-k推荐方法忽略了这种竞争，产生单调的推荐列表，在吸引用户参与度方面表现不佳。现有的slate推荐方法则需要复杂的架构，与top-k推荐不兼容，导致构建和维护这些系统的成本高昂，尤其是在需要同时服务top-k任务的情况下。在本文中，我们提出采用混合多项Logit模型（MXL）作为轻量级替代方案，它能够同时执行这两项任务。与多嵌入方法类似，MXL可以学习不同用户需求和替代品的重要性。其通用且具有理论基础的框架能够同时解释top-k和slate选择行为。我们推导了一种MXL的实现方式，该实现与常见的基于矩阵分解的推荐模型兼容。

    arXiv:2611.39930v1 Announce Type: new  Abstract: When users can choose only one of multiple recommended items, items compete with one another. Existing top-k recommendation methods ignore this competition, producing monotone recommendation lists that under-perform at drawing user engagement. Existing slate recommendation methods require complex architectures that are incompatible with top-k recommendation, rendering building and maintaining these systems expensive, especially when top-k tasks need to be served simultaneously. In this paper, we propose employing the mixed multinomial logit model (MXL) as a light-weight alternative that can perform both tasks. Similar to multi-embedding methods, the MXL learns the importance of different user needs and substitutes. Its generalistic and theoretically grounded framework can explain both top-k and slate choice behaviour. We derive an implementation of the MXL that is compatible with common matrix factorization-based recommendation models an
    
[^24]: CRAFTS：具备反馈精炼可迁移技能的候选排序智能体

    CRAFTS: Candidate-Ranking Agent with Feedback-Refined Transferable Skills

    [https://arxiv.org/abs/2611.39730](https://arxiv.org/abs/2611.39730)

    CRAFTS框架将历史推荐经验中反复出现的偏好判断和候选比较模式抽象为可迁移的决策技能，并通过反馈精炼机制弥合技能检索与技能运用之间的差距，从而提升LLM推荐智能体的候选排序能力

    

    基于大语言模型（LLM）的推荐智能体在理解用户偏好和支持个性化决策方面已展现出巨大潜力。然而，现有方法主要依赖特定实例的交互上下文或案例级的外部记忆来进行偏好建模。这些信息虽然有用，但往往冗余且受限于具体上下文，为偏好解读和候选比较提供的可复用指导十分有限。为解决这一局限，我们提出了CRAFTS（Candidate-Ranking Agent with Feedback-Refined Transferable Skills，具备反馈精炼可迁移技能的候选排序智能体），该框架将历史推荐经验中反复出现的偏好判断和候选比较模式抽象为可迁移的决策技能。面对一个新的推荐实例时，CRAFTS会检索与其交互上下文最相关的技能。为弥合技能检索与有效技能运用之间的差距，CRAFTS引入了技能引导的轨迹（摘要在此处被截断）

    arXiv:2611.39730v1 Announce Type: new  Abstract: LLM-based recommendation agents have demonstrated considerable potential in understanding user preferences and supporting personalized decision-making. However, existing approaches primarily rely on instance-specific interaction contexts or case-level external memory for preference modeling. While useful, such information is often redundant and context-bound, providing limited reusable guidance for preference interpretation and candidate comparison. To address this limitation, we propose CRAFTS (Candidate-Ranking Agent with Feedback-Refined Transferable Skills), a framework that abstracts recurring patterns of preference judgment and candidate comparison from historical recommendation experiences into transferable decision skills. Given a new recommendation instance, CRAFTS retrieves the skills most relevant to its interaction context. To bridge the gap between skill retrieval and effective skill use, CRAFTS introduces skill-guided traje
    
[^25]: 超越单一视图：面向基于大语言模型推荐的跨模态图变换

    Beyond Single View: Cross-Modal Graph Transformation for LLM-based Recommendation

    [https://arxiv.org/abs/2611.39580](https://arxiv.org/abs/2611.39580)

    提出GTRec框架，通过将图结构转换为视觉模态以保留全局拓扑依赖，从而解决基于LLM推荐中的语义扁平化和"Lost-in-the-Middle"问题。

    

    大语言模型（LLMs）最近被引入到基于图的推荐系统中，以增强传统基于图的推荐方法的语义理解能力，其典型做法是将图转换为文本序列。然而，这类方法仍面临两大挑战：（1）过长的输入序列加剧了"Lost-in-the-Middle"（迷失在中间）问题，导致模型无法充分利用长上下文中间部分的信息；（2）图中的多跳和多关系拓扑依赖被线性化为顺序文本，导致语义扁平化并削弱了结构建模能力。为解决这些局限，我们提出了GTRec，一个基于多模态大语言模型（MLLM）的推荐框架。为缓解语义扁平化问题，我们将MITG转换为视觉模态，从而保留了超越线性化文本序列的全局拓扑结构和复杂图依赖。为缓解"Lost-in-the-Middle"问题……（摘要在此处截断）

    arXiv:2611.39580v1 Announce Type: new  Abstract: Large Language Models (LLMs) have recently been introduced into graph-based recommendation to enhance the semantic understanding of traditional graph-based recommendation methods, typically by converting graphs into textual sequences. However, such methods still face two major challenges: (1) long input sequences exacerbate the Lost-in-the-Middle'' problem, causing the model to underutilize information in the middle of long contexts, (2) the multi-hop and multi-relational topological dependencies in graphs are linearized into sequential text, leading to semantic flattening and weakening structural modeling capacity. To address these limitations, we propose GTRec, a framework for multimodal LLM (MLLM)-based recommendation. To alleviate semantic flattening, we transform the MITG into a visual modality, which preserves global topology and complex graph dependencies beyond linearized textual sequences. To mitigate the Lost-in-the-Middle'' pr
    
[^26]: 超越替代文本：面向STEM文档的机构级语义准备与本地问答

    Beyond Alternative Text: Institutional Semantic Preparation and Local Question Answering for STEM Documents

    [https://arxiv.org/abs/2611.39552](https://arxiv.org/abs/2611.39552)

    该论文提出“准备器/阅读器”架构，由机构用大型多模态推理模型一次性解读STEM文档并存储冗余可复用的语义层，盲人用户端通过小型CPU语言模型按需检索证据进行问答，从而将信息存储量与聆听时间分离，解决了屏幕阅读器在描述简洁性与细节完整性之间的两难。

    

    一幅科学图形可以被用于查询其整体模式、某个特定数值或两者之间的比较关系。对于依赖屏幕阅读器软件的盲人用户而言，简短的描述可能遗漏所需的细节，而详尽无遗的描述则会将一次简单的查询变成长时间的聆听。我们提出了一种概念验证性的“准备器/阅读器”架构，将存储的信息量与读者必须聆听的信息量分离开来。机构承担使用大型、多模态、具备推理能力的语言模型对每份文档进行一次性解读所需的成本和处理时间。准备器软件将描述、结构化数据、数值事实和来源引用记录在一个可复用的语义层中。这个有意保持冗余的语义层是为机器消费而设计的，而非用于向用户进行顺序朗读：其细节占用的是存储空间，而不是聆听时间。阅读器软件从这个语义层中检索相关证据，供一个小型、基于CPU的语言模型使用。

    arXiv:2611.39552v1 Announce Type: new  Abstract: A scientific graphic can be consulted for its overall pattern, a particular value, or a comparison. For a blind user relying on screen-reader software, a short description may omit the needed detail, while an exhaustive one can turn a simple lookup into lengthy listening. We present a proof-of-concept preparer/reader architecture that separates the amount of information stored from the amount the reader must hear. The institution bears the cost and processing time of using a large, multimodal, reasoning-capable language model to interpret each document once. Preparer software records descriptions, structured data, numerical facts, and source references in a reusable semantic layer. This deliberately verbose layer is intended for machine consumption, not sequential narration to the user: its detail occupies storage rather than listening time. Reader software retrieves relevant evidence from this layer for a small, CPU-based language model
    
[^27]: 修订即证据：面向5G安全标准审计的演化感知检索

    The Revision Is the Evidence: Evolution-Aware Retrieval for Auditing 5G Security Standards

    [https://arxiv.org/abs/2611.39386](https://arxiv.org/abs/2611.39386)

    该论文将3GPP修订历史本身作为审计证据，构建了包含近20万个变更请求的双时态协议演化图谱3GPP-EvoCorp及配套的SpecGuard系统，通过在查询日期冻结的快照下进行演化感知检索，生成每项主张均可溯源至变更请求或条款版本的5G安全标准审计报告。

    

    标准是版本化的语料库：对3GPP规范的每一次修改都是一个公开的变更请求，说明改动了什么、为何改动以及涉及哪些条款。审计需要回答某一天适用哪个条款版本、某次修订触及了什么内容，以及哪段文本支持每项主张；而文档检索无法区分已废止版本与现行版本。我们将修订历史视为证据。3GPP-EvoCorp将198,553个解析后的变更请求（其中26,932个与安全相关）组织成一个经过审核的双时态协议演化图谱，包含35.1万个节点和104万条类型化边，并配有三个经专家校验的基准数据集。SpecGuard在以查询日期冻结的快照下对该图谱进行检索、分类与遍历，撰写审计报告，其中每项主张均引用一个变更请求或条款版本，且对声明为“生效中”的规则依据当时的现行版本进行核对。在按时间顺序划分的39种配置和四种骨干网络下，它提升了结构精确……（摘要原文在此处截断）

    arXiv:2611.39386v1 Announce Type: cross  Abstract: Standards are versioned corpora: every change to a 3GPP specification is a public Change Request stating what changed, why, and which clauses it touches. An audit asks which clause version holds at a date, what a revision touched, and which text supports each claim; document retrieval cannot tell superseded from current versions. We treat the revision history as the evidence. 3GPP-EvoCorp organizes 198,553 parsed Change Requests, 26,932 of them security-relevant, into an audited bitemporal Protocol Evolutionary Graph with 351K nodes and 1.04M typed edges, with three expert-checked benchmarks. SpecGuard retrieves, classifies and traverses the graph under a snapshot frozen at the query date and writes audits in which every claim cites a Change Request or clause version and rules stated as in force are checked against the version current then. Across 39 configurations and four backbones under chronological splits, it lifts structural exac
    
[^28]: Toryx Stratum：面向本地多文档问答的证据选择

    Toryx Stratum: Evidence Selection for Local Multi-Document QA

    [https://arxiv.org/abs/2611.39207](https://arxiv.org/abs/2611.39207)

    本文提出与30亿参数级开放权重语言模型配套的证据选择层 STRATUM，证明仅提供其从约35-45个候选中精选的至多十个段落，即可在三个多跳问答数据集上显著提升精确匹配率。

    

    多文档问答需要先找到相关证据，再利用这些证据生成答案。我们评估了 Toryx Stratum（STRATUM），这是一个证据选择层，与经过适配的300亿参数开放权重大型语言模型（LLM）Toryx-Glimmer 相结合。核心问题在于：当所有所需证据已经存在于更大的上下文中时，选择出的证据子集是否仍能提高答案准确率。我们通过一个对照实验来检验这一点：保持回答模型和问题不变，仅改变所提供的证据。该对照使用的是同样用于配置选择的开发集问题，因此其结果并非留出测试结果。仅提供 STRATUM 选出的段落（每题约35至45个候选中最多选出十个），而非完整候选集，在全部三个开发集上都提高了精确匹配率（EM）：在 HotpotQA 上提升6.0分，在 2WikiMultiHopQA 上提升3.0分，在 MuSiQue 上提升9.0分。配对的95%置信区间……（摘要在此处截断）

    arXiv:2611.39207v1 Announce Type: new  Abstract: Multi-document question answering requires finding the relevant evidence and then using it to produce an answer. We evaluate Toryx Stratum (STRATUM), an evidence-selection layer coupled to Toryx-Glimmer, an adapted 30-billion-parameter open-weight large language model (LLM). The central question is whether a selected subset of evidence can improve answer accuracy when all required evidence is already present in the larger context.   We test this with a control that keeps the answering model and the questions fixed and changes only the evidence supplied. The control uses development questions that also informed configuration choices, so its results are not held out. Supplying only STRATUM's selected passages (up to ten of roughly 35 to 45 candidates per question) instead of the full candidate set raised exact match (EM) on all three development sets: by 6.0 points on HotpotQA, 3.0 on 2WikiMultiHopQA and 9.0 on MuSiQue. The paired 95% inte
    
[^29]: PoTAS：面向混合数据库嵌入兼容性的相似度分数事后尾部对齐

    PoTAS: Post-hoc Tail Alignment of Similarity Scores for Embedding Compatibility with Mixed Databases

    [https://arxiv.org/abs/2611.39198](https://arxiv.org/abs/2611.39198)

    提出事后框架PoTAS，通过尾部匹配校准与难负例精炼对齐新旧嵌入模型的相似度分数高分尾部，无需重新训练嵌入主干即可在混合数据库中有效合并检索结果。

    

    arXiv:2611.39198v1 公告类型：新论文 摘要：在已部署的检索系统中升级嵌入模型时，由于嵌入不兼容，往往需要对整个图库进行代价高昂的重新嵌入。向后兼容方法使新查询能够检索旧的嵌入，但渐进式迁移会产生混合数据库，需要将来自新旧嵌入的检索结果合并在一起。我们发现，在现实的跨模型、跨模态升级场景中，不匹配的相似度分数分布使这种合并变得十分困难。为解决这一问题，我们提出了PoTAS——一个事后框架，它对齐控制检索结果合并的高分尾部，而无需重新训练任何嵌入主干。该框架结合了两项技术：尾部匹配校准（TMC），它无需训练或参考数据，即可在感知分区大小的深度处对齐分数尾部；以及聚焦尾部的难负例精炼（THN），它利用高分的负例来精炼向后适配器。在图文检索和视觉文档检索任务上……（原文摘要至此被截断）

    arXiv:2611.39198v1 Announce Type: new  Abstract: Upgrading embedding models in deployed retrieval systems often requires costly re-embedding of the entire gallery due to embedding incompatibility. Backward-compatible methods enable new queries to retrieve old embeddings, but gradual migration results in mixed databases requiring retrieval results from old and new embeddings to be combined. We find that mismatched similarity score distributions make this combination challenging in realistic cross-model, cross-modal upgrades. To address this, we propose PoTAS, a post-hoc framework that aligns the high-score tails governing retrieval result merging without retraining either embedding backbone. It combines tail-matched calibration (TMC), which aligns score tails at partition-size-aware depths without training or reference data, with tail-focused hard-negative refinement (THN), which refines the backward adapter using high-scoring negatives. Across image-text and visual document retrieval, 
    
[^30]: 迈向可解释性：基于多分支门控与交叉注意力混合评分预测器的推荐系统

    Towards Explainability with a Multi-Branch Gated and Cross-Attention Hybrid Rating Predictor Recommender System

    [https://arxiv.org/abs/2611.39145](https://arxiv.org/abs/2611.39145)

    该论文提出一种两阶段混合推荐系统，通过协同注意力自编码器学习嵌入并结合多分支门控聚合机制，在提升稀疏矩阵下评分预测精度的同时实现各信息源贡献的可解释性，微调后的AFIN在ML-100K和ML-1M上分别取得了0.9073和0.8497的最低RMSE。

    

    尽管将协同嵌入与辅助特征相结合的推荐系统在评分预测上已取得强劲效果，但在提高预测准确性和对稀疏评分矩阵的鲁棒性方面仍存在差距，同时还需要解释每个信息来源对给定预测的贡献程度。为应对这些挑战，我们提出了一种在MovieLens 100K和1M数据集上评估的两阶段方法。在第一阶段，协同注意力自编码器（CAAE）学习用户和电影嵌入。在第二阶段，预测器基于这些嵌入和辅助特征构建四个交互分支，并比较了两种分支聚合机制：独立softmax门控（AFIN）和池化前的跨分支自注意力（AFINca），每种机制均在冻结编码器和微调编码器下进行评估。微调后的AFIN取得了最低的RMSE，在ML-100K上为0.9073，在ML-1M上为0.8497，而跨分支注意力并未带来准确率的提升。

    arXiv:2611.39145v1 Announce Type: cross  Abstract: While recommender systems that combine collaborative embeddings with side features have achieved strong results on rating prediction, there remains a gap in improving prediction accuracy and robustness to sparse rating matrices, along with a need to explain how much each source contributes to a given prediction. To address these challenges, we propose a two-stage approach evaluated on MovieLens 100K and 1M. In the first stage, a Collaborative Attention Autoencoder (CAAE) learns user and movie embeddings. In the second stage, a predictor builds four interaction branches from these embeddings and the side features, and we compare two branch-aggregation mechanisms, an independent softmax gate (AFIN) and self-attention across branches before pooling (AFINca), each evaluated with frozen and fine-tuned encoders. Fine-tuned AFIN achieves the lowest RMSE, 0.9073 on ML-100K and 0.8497 on ML-1M, and cross-branch attention yields no accuracy gain
    
[^31]: ViCam3D：面向文本-3D场景检索的几何监督虚拟相机

    ViCam3D: Geometry-Supervised Virtual Cameras for Text-3D Scene Retrieval

    [https://arxiv.org/abs/2611.38902](https://arxiv.org/abs/2611.38902)

    该论文提出ViCam3D，一种几何监督的虚拟相机管线，通过贪心表面覆盖初始化相机集合并用轻量级网络优化其姿态以最大化几何覆盖与观测熵，进而渲染判别性视图并基于冻结EVA-CLIP构建可复用视觉索引，实现无需逐场景神经表示拟合的双向文本-3D场景检索。

    

    文本-3D场景检索需要弥合自然语言与非结构化点云之间的深层模态鸿沟。虽然渲染虚拟视图为利用强大的预训练图像-文本模型提供了一条有前景的桥梁，但这些视图的检索价值严格取决于它们所暴露的场景表面。我们提出了ViCam3D（Virtual Cameras for 3D，面向3D的虚拟相机），一个用于双向文本-3D场景检索的几何监督相机管线。为了在无需人工标注的情况下捕获具有判别性的视图，ViCam3D通过贪心表面覆盖初始化一个具有预算约束的相机集合，并利用一个以最大化几何覆盖度和观测熵为目标的轻量级网络对其姿态进行优化。通过渲染这些优化后的视图并使用冻结的EVA-CLIP进行编码，我们构建了一个可复用的视觉索引，完全避免了针对每个场景的神经表示拟合。随后，一个方向特定的分数归一化接口实现了无缝的、免训练的……（原文摘要在此处被截断）

    arXiv:2611.38902v1 Announce Type: cross  Abstract: Text-3D scene retrieval requires bridging the profound modality gap between natural language and unstructured point clouds. While rendering virtual views offers a promising bridge to leverage powerful pretrained image-text models, the retrieval value of these views strictly depends on which scene surfaces they expose. We present ViCam3D (Virtual Cameras for 3D), a geometry-supervised camera pipeline for bidirectional text-3D scene retrieval. To capture discriminative views without manual annotations, ViCam3D initializes a budgeted camera set via Greedy Surface Coverage and refines their poses using a lightweight network trained to maximize geometric coverage and observation entropy. By rendering these refined views and encoding them with frozen EVA-CLIP, we construct a reusable visual index that completely bypasses per-scene neural representation fitting. A direction-specific score normalization interface then enables seamless, trainin
    
[^32]: FOLBench：一个基于逻辑的评估套件，通过基于一阶逻辑形式自然语言的图语义度量来评估开放式回答

    FOLBench: A Logic-Grounded Evaluation Suite for Evaluating Open-Ended Responses using Graph-Based Semantic Metrics on First-Order Logic form of Natural Language

    [https://arxiv.org/abs/2611.38479](https://arxiv.org/abs/2611.38479)

    FOLBench是一个基于逻辑的评估套件，通过将自然语言转换为一阶逻辑并采用基于图的对称语义度量，为开放式回答提供可解释、确定性、可验证且可组合的评估信号。

    

    评估人类或大型语言模型的开放式回答仍然是一个根本性的挑战。现有的度量方法——从BLEU和ROUGE到基于嵌入的相似度以及LLM-as-a-judge——都难以捕捉逻辑忠实性、结构一致性和语义蕴含关系。本文的成果是FOLBench，一个基于逻辑的评估套件，其中包含通过解析由自然语言翻译而来的一阶逻辑所构建的基于图的度量。该对称度量套件及其组合方式用于比较候选自然语言与黄金参考答案的一阶逻辑形式。FOLBench提供可解释、确定性、可验证且可组合的评估信号。本文还共享了一个参数高效微调的小型语言模型，以促进从自然语言到一阶逻辑的翻译。此外，该微调后的语言模型还使用AWQ量化技术进行了量化处理。

    arXiv:2611.38479v1 Announce Type: new  Abstract: Evaluating open-ended responses from humans or large language models (LLMs) remains a fundamental challenge. Existing metrics ranging from BLEU and ROUGE to embedding-based similarity and LLM-as-a-judge struggle to capture logical fidelity, structural consistency, and semantic entailment. The outcome of this paper entails FOLBench, a logic-grounded evaluation suite that consists of graph-based metrics built from parsing the First-Order Logic (FOL) translated from Natural Language (NL). The suite of symmetric metrics and its composition compares the First-Order Logic forms of candidate Natural Language and gold references. FOLBench provides interpretable, deterministic, verifiable, and compositional evaluation signals. A parameter efficient fine-tuned small language model is also shared to facilitate translations from Natural Language (NL) to First-Order Logic (FOL). In addition, this fine-tuned language model is quantized using AWQ quant
    
[^33]: 向量应该存放在哪里？地理分布式SQL上面向RAG的局部性感知检索

    Where Should the Vectors Live? Locality-Aware Retrieval for RAG on Geo-Distributed SQL

    [https://arxiv.org/abs/2611.38297](https://arxiv.org/abs/2611.38297)

    该论文在地理分布式SQL数据库上比较了五种向量放置策略，发现近似最近邻搜索会显著放大网络距离——仅放置方式不同即可导致中位延迟相差112倍（6.4毫秒至700毫秒以上），而追求本地性的策略则需在数据新鲜度或写入延迟上付出代价。

    

    企业级检索增强生成（RAG）越来越多地在地理分布式SQL数据库中运行向量搜索，在这种环境中语料库是新鲜的、事务性的，并且受数据驻留规则约束。向量相对于其用户的位置决定了检索延迟、新鲜度和合规性。我们在一个可商用的地理分布式SQL数据库的三区域部署上，通过模拟广域网延迟并使用其原生向量索引，比较了五种放置策略：集中式表、从副本读取、全局表，以及全局搜索或本地搜索的本地区域分区。工作负载为20,963个SQuAD段落配合真实问题。近似最近邻搜索会放大网络距离：一次远程top-10查询在其本地成本之外额外消耗4.2次往返，因此仅在放置策略不同的情况下，中位延迟跨越6.4毫秒至700毫秒以上（112倍）。而本地策略则需在别处付出代价，如数据过时、写入延迟或混合问题。

    arXiv:2611.38297v1 Announce Type: cross  Abstract: Enterprise retrieval-augmented generation (RAG) increasingly runs vector search inside geo-distributed SQL databases, where the corpus is fresh, transactional, and subject to data-residency rules. Where the vectors live relative to their users then decides retrieval latency, freshness, and compliance. We compare five placement strategies on a three-region deployment of a commercially available geo-distributed SQL database with emulated wide-area latency and its native vector index: a centralized table, follower reads, a global table, and home-region partitioning searched globally or locally. The workload is 20,963 SQuAD passages with real questions. Approximate nearest neighbor search amplifies network distance: a remote top-10 query costs 4.2 round trips beyond its local cost, so medians span 6.4 ms to over 700 ms (112x) across strategies that differ only in placement. Local strategies pay elsewhere, in staleness, write latency, or mi
    
[^34]: MOLDCAST：基于单一内积的矛盾检索

    MOLDCAST: Contradiction Retrieval with a Single Inner Product

    [https://arxiv.org/abs/2611.38271](https://arxiv.org/abs/2611.38271)

    MOLDCAST通过单一内积即可计算矛盾检测得分，使标准向量索引能直接在大规模语料库上执行矛盾检索，同时揭示了现有基准的捷径问题并构建了基于维基百科修订记录的新基准。

    

    矛盾检索是一项要求系统在大规模语料库中找出与输入查询陈述相矛盾的段落的任务。以往研究认为余弦相似度无法表达这种关系。我们提出了MOLDCAST，一个矛盾检测器，其得分仅为单一内积，因此任何标准向量索引都能将其应用于整个语料库。MOLDCAST通过学习到的槽位来描述每个段落，其设计理念是：当两个段落在它们共同承诺的槽位上取值不同时，二者便产生冲突。在标准基准测试中，MOLDCAST的表现与当前最先进的方法SparseCL相当，且索引规模缩小了40%。然而，我们发现这些基准测试在很大程度上仅凭段落本身即可解答。为此，我们基于真实的维基百科修订记录构建了一个新基准，消除了这一捷径。在该新基准上，MOLDCAST将矛盾段落排在混淆段落之上的频率是SparseCL的三倍。分析表明，其取值充当了……的指纹（原文在此处截断）。

    arXiv:2611.38271v1 Announce Type: new  Abstract: Contradiction retrieval is a task that asks a system to find, in a large corpus, the passages that contradict an input query statement. Past work has argued that cosine similarity cannot express this relation. We present MOLDCAST, a contradiction detector whose score is a single inner product, so that any standard vector index can apply it to a whole corpus. MOLDCAST describes each passage by learned slots, designed so that two passages clash when their values differ in slots to which both commit. On the standard benchmarks, MOLDCAST performs on par with SparseCL, the current method, with a 40% smaller index. However, we find that these benchmarks can largely be solved from the passage alone. We therefore build a new benchmark from real Wikipedia revisions that removes this shortcut. On it, MOLDCAST ranks contradictions above their confounders three times as often as SparseCL. An analysis shows that its values act as fingerprints of the 
    
[^35]: SocialWeave：通过与社区评论的结构化互动，支持评论补充的视频内容导航

    SocialWeave: Supporting Comment-supplemented Navigation of Video Content with Structured Engagement with Community Comments

    [https://arxiv.org/abs/2611.38232](https://arxiv.org/abs/2611.38232)

    SocialWeave将社区评论与基于视频内容的引导融合为导航支架，研究发现评论在用户路径决策时刻开辟了平行的咨询渠道，可用于验证和探索新方向。

    

    人们在在线视频中的导航行为常常会留下具有社会可访问性的线索，例如反应和评论片段。基于信息觅食理论和先前的研究，这些痕迹可以作为跨视频导航的“社会气味”，然而它们往往位于页面折叠线以下，且累积数量远超人们所能利用的程度。这引发了两个新的需求：理解这些临时性评论在可用时实际上如何影响导航行为，以及如何使它们变得可访问和可操作。我们提出了SocialWeave，这是一个将社交评论与基于视频内容的引导相融合作为导航支架的视频导航界面。在一项使用YouTube数据的研究中，我们将SocialWeave与仅基于内容的引导以及视频播放列表进行了比较。我们发现，评论开辟了一条平行的咨询渠道，参与者在路径决策时刻会查阅评论以进行验证和寻找新的方向。我们的研究揭示了影响人类互动的行为和立场因素。

    arXiv:2611.38232v1 Announce Type: cross  Abstract: People's navigation over online videos often leaves socially accessible cues, such as reactions, comment snippets. Drawing on Information Foraging Theory and prior work, these traces could act as "social scent" for cross-video navigation, yet they sit below the fold and accumulate beyond what people can leverage. This raises the need to understand how these ad hoc comments actually influence navigational behavior if available and how to make them accessible and actionable. We present SocialWeave, a video navigation interface that blends social comments with video-content-based guidance as navigation scaffold. In a study using YouTube data, we compared SocialWeave with content-based guidance only and a video playlist. We found that comments opened a parallel consultation channel, as participants consulted them at routing moments for verification and new directions. Our study reveals behavioral and stance factors impacting human interact
    
[^36]: 重新思考问题分解：智能体式Text-to-SQL的受控初步研究

    Rethinking Decomposition: A Controlled Pilot Study of Agentic Text-to-SQL

    [https://arxiv.org/abs/2611.38183](https://arxiv.org/abs/2611.38183)

    本文通过受控实验发现，在Text-to-SQL任务中，基于LLM的问题分解相比直接生成并未带来统计上显著的性能提升，从而质疑了智能体式问题分解的必要性。

    

    智能体式Text-to-SQL系统通常在生成SQL之前将复杂问题分解为中间子问题。然而，问题分解本身的独立贡献仍不明确，因为现有方法通常将其与其他架构组件结合使用。为填补这一空白，我们提出了一个受控实验框架来分离问题分解的影响，并开展了受控初步研究。评估对象包括来自真实数据库的100个人工构建的自然语言问题-标准SQL对，以及来自所选BIRD基准数据库的62个额外问题。具体而言，我们在选择性路由和强制路由两种模式下，比较直接生成与基于大语言模型（LLM）的管理者编排式分解，同时在多个模型家族中保持数据库、模式、提示词、验证机制和评估协议不变。结果表明，管理者编排式分解并未带来统计上显著的性能提升……

    arXiv:2611.38183v1 Announce Type: new  Abstract: Agentic Text-to-SQL systems often decompose complex questions into intermediate sub-questions before SQL generation. However, the independent contribution of decomposition remains unclear, as existing approaches typically combine it with other architectural components. To address this gap, we propose a controlled experimental framework to isolate the effects of decomposition and conduct a controlled pilot study. The evaluation compares 100 human-crafted natural-language question-gold SQL pairs from a real-world database and 62 additional questions from selected BIRD benchmark databases. Specifically, we compare direct generation with Large Language Model (LLM)-based manager-orchestrated decomposition under selective and forced routing, while keeping databases, schema, prompts, verification mechanisms, and evaluation protocol fixed across multiple model families. The results show no statistically significant performance improvement from m
    
[^37]: Skill-Venus：迈向面向智能体的技能搜索

    Skill-Venus: Towards Agent-Oriented Skill Search

    [https://arxiv.org/abs/2611.38132](https://arxiv.org/abs/2611.38132)

    该论文提出了面向智能体的技能搜索框架 Skill-Venus，通过技能搜索元技能使 LLM 智能体能够在任务执行过程中按需自主查询、检查并加载技能，并构建基于技能的合成数据流水线来训练该技能搜索模型。

    

    随着大语言模型（LLM）智能体越来越依赖外部技能来解决复杂任务，从庞大的技能库中有效检索有用技能变得至关重要。然而，现有的技能搜索方法主要依赖用户的初始请求，忽视了智能体在执行任务过程中不断演化的能力需求。为了解决这一局限，我们提出了 Skill-Venus，一个面向智能体的技能搜索框架，它通过一个技能搜索元技能实现了按需获取技能的新范式。智能体利用该元技能自主地为当前步骤构建查询、检查候选技能、加载合适的技能，并在出现新需求时再次进行搜索。为这一范式训练技能搜索模型需要能够同时捕捉智能体在执行过程中搜索什么以及哪些技能能帮助它们推进任务的数据。为了获得这些数据，我们开发了一个基于技能的合成数据流水线，生成了近1……（原文摘要在此处截断）

    arXiv:2611.38132v1 Announce Type: cross  Abstract: As large language model (LLM) agents increasingly rely on external skills to solve complex tasks, effectively retrieving useful skills from large repositories has become essential. However, existing skill search methods primarily rely on the initial user request, overlooking the evolving capability needs that arise as agents execute tasks. To address this limitation, we introduce Skill-Venus, an agent-oriented skill search framework that enables a new paradigm of on-demand skill acquisition through a skill-search meta-skill. Agents use the meta-skill to autonomously formulate queries for the current step, inspect candidate skills, load suitable ones, and search again as new needs arise. Training a skill search model for this paradigm requires data that capture both what agents search for during execution and which skills help them make progress. To obtain these data, we develop a skill-grounded synthesis pipeline that produces nearly 1
    
[^38]: 委托还是付费：利用决策模型导航知识图谱的LLM智能体

    Delegate or Pay: LLM Agents Navigating Knowledge Graphs with Decision Models

    [https://arxiv.org/abs/2611.37204](https://arxiv.org/abs/2611.37204)

    提出将知识图谱问答中琐碎的关系选择决策委托给轻量级决策模型，避免昂贵的LLM在处理简单选择时浪费token，从而兼顾答案质量与推理成本。

    

    在智能体式知识图谱问答（KGQA）中，LLM智能体通过逐步遍历图谱来寻找问题的答案，读取其访问的每个实体的关系以及这些关系所指向的事实。由于LLM既要引导搜索方向，又要读取搜索返回的所有内容，它独自承担了全部工作。然而，这些工作中有很大一部分造成了token的浪费，因为许多实体拥有数百个关系，而选择适合问题的关系往往过于琐碎，不值得动用昂贵的LLM。现有方法仍然将这些选择留给LLM，只是控制它读取的内容量——要么对候选关系进行剪枝（冒着丢弃答案的风险），要么全部展示并为此支付每一个token的费用。我们提出了第三种方案：将这些决策委托给一个决策模型。这类模型非常适合此项任务，因为它像LLM一样理解上下文，并在给定选项中做出选择，例如哪个关系合适，或者是否……（原文摘要在此处截断）

    arXiv:2611.37204v1 Announce Type: cross  Abstract: In agentic knowledge graph question answering (KGQA), an LLM agent finds the answer to a question by navigating the graph step by step, reading the relations of each entity it visits and the facts they lead to. Since the LLM both directs the search and reads everything it returns, it carries the whole load on its own. Yet much of this load results in wasted tokens, because many entities have hundreds of relations, and choosing the ones that fit the question is often too trivial to deserve an expensive LLM. Existing approaches still leave these choices to the LLM and only control how much it reads, either pruning the candidates at the risk of discarding the answer, or showing them all and paying for every token. We propose a third option and delegate the choices to a decision model. Such a model is well suited to this task, as it understands the context like an LLM and chooses among given options, such as which relation fits or whether 
    
[^39]: MELODI：面向轻量级排序的相似性-身份解耦

    MELODI: Similarity-Identity Decoupling for Lightweight Ranking

    [https://arxiv.org/abs/2611.31940](https://arxiv.org/abs/2611.31940)

    本文提出相似性-身份解耦框架 MELODI，证明了相似度算子线性条件下“先池化后相似”与“先相似后池化”等价，从而以更高效的轻量级设计在公开及工业数据集上达到或超越现有排序基线。

    

    对于延迟受限的候选排序任务，我们提出了一种相似性-身份解耦框架，将目标-历史兼容性与仅目标信息分离开来。我们研究了计算池化相似度的两种顺序——先相似后池化与先池化后相似，并证明对于每个固定的目标，相似度算子在其历史参数上的线性性是两种顺序等价的充分条件，从而为计算成本更低的先池化后相似形式提供了理论依据。我们将该框架实例化为解耦身份与相似性的多头高效轻量算子（MELODI），其相似性分支将目标条件化的多头历史池化与一个对其池化历史输入呈线性的单一无残差交叉层相结合，而其身份分支则依赖于具体问题设定。在公开基准数据集上，MELODI 达到或超越了所评估的目标感知与目标无关基线。在两个大规模工业数据集上，它的……

    arXiv:2611.31940v1 Announce Type: cross  Abstract: For latency-constrained candidate ranking, we propose a similarity-identity decoupling framework that separates target-history compatibility from target-only information. We study two orders for computing pooled similarity, similarity-then-pool and pool-then-similarity, and identify linearity of the similarity operator in its history argument, for each fixed target, as sufficient for their equivalence, justifying the cheaper pool-then-similarity form. We instantiate the framework as multi-head efficient lightweight operator for decoupling identity and similarity (MELODI), whose similarity branch combines target-conditioned multi-head history pooling with a single residual-free cross layer that is linear in its pooled-history input and whose identity branch is problem-dependent. On public benchmark datasets, MELODI matches or surpasses the evaluated target-aware and target-agnostic baselines. On two large-scale industrial datasets, its 
    
[^40]: 超越语义相关性：开放集层次化事件链接中的证据支持停止深度

    Beyond Semantic Relevance: Evidence-Supported Stopping Depth in Open-Set Hierarchical Event Linking

    [https://arxiv.org/abs/2611.16194](https://arxiv.org/abs/2611.16194)

    该论文揭示了层次化事件链接中的“全退避悖论”——66.4%的错误源于过度下降到缺乏证据支持的最细粒度叶子节点，一刀切退避策略在低密度场景有益却损害高密度场景，且15个以上基线方法均无法可靠超越全退避，从而主张应以证据支持而非单纯语义相关性来决定层次遍历的停止深度。

    

    将开放世界的社交帖子和新闻标题链接到层次化事件本体时，不仅需要判断主题相关性，还需要决定有证据支持的停止深度：即何时文本证据足以支撑下降到细粒度的叶子节点，何时应退回到更粗粒度的祖先节点。通过在两个平台（X/Twitter 和 Hacker News）、九条故事线和1,177条标注记录（包括前瞻性盲测划分 Reserve-160，其中80条经双人审核，κ=0.852）上的研究，我们观察到了“全退避悖论”（All-Backoff Paradox）：66.4%（184/277）的留存集错误源于过度下降到缺乏证据支持的原子叶子节点，因此一刀切的全退避策略在低密度划分上可将精确匹配提升3.62至16.25个百分点，但在高密度划分上却使准确率下降7.50个百分点。对15个以上的信息检索、自然语言推理、选择性预测和层次化对冲（DARTS）基线方法进行基准测试表明，没有一种方法能可靠地超越全退避策略。通过因果证伪、反事实片段掩蔽以及直接的 Δ(e,a) 验证……（原文摘要在此处截断）

    arXiv:2611.16194v2 Announce Type: replace  Abstract: Linking open-world social posts and news headlines to hierarchical event ontologies requires deciding not only topical relevance, but also evidence-supported stopping depth: when textual evidence justifies descending to a fine-grained leaf versus backing off to a coarser ancestor. Across two platforms (X/Twitter and Hacker News), nine Storylines, and 1,177 annotated records (including a prospective blind split, Reserve-160, with 80 dual-audited items, $\kappa=0.852$), we observe an All-Backoff Paradox: 66.4% (184/277) of held-out errors stem from over-descending into unsupported Atomic leaves, so blanket backoff raises exact match by +3.62 to +16.25 pp on low-density splits yet lowers high-density accuracy by -7.50 pp. Benchmarking 15+ IR, NLI, selective-prediction, and hierarchical-hedging (DARTS) baselines shows none reliably beats All-Backoff. Through causal falsifications, counterfactual span masking, and direct $\Delta(e,a)$ ver
    
[^41]: 什么是食物相似性？印度菜系中的视觉表示与检索

    What Constitutes Food Similarity? Visual Representations and Retrieval in Indian Cuisine

    [https://arxiv.org/abs/2610.37867](https://arxiv.org/abs/2610.37867)

    该研究超越以身份保持为导向的传统评估，利用七种预训练视觉表示在印度菜系上系统分析食物相似性检索，揭示不同表示如何组织并揭示（或掩盖）烹饪家族层面的关系结构。

    

    食物相似性是检索、推荐、替换及其他食物计算任务的基础，然而食物表示通常仅通过身份保持（identity preservation）来评估。我们探讨超越身份的食物相似性：不同的视觉表示如何将食物组织成关系邻域，这些邻域揭示或掩盖了哪些烹饪关系，以及这些结构在不同表示之间出现得有多一致。印度菜系提供了一个具有挑战性的场景：视觉上相似的食物可能具有不同的烹饪身份，而同一烹饪家族内的食物在外观上可能差异很大。我们使用扩展的Khana数据集和七个预训练视觉表示（涵盖卷积模型、基于Transformer的模型、自监督模型以及图像-文本对齐模型），评估图像到图像的检索和图像到菜品的邻域，考察烹饪家族结构、对比案例以及跨表示（的一致性）……

    arXiv:2610.37867v1 Announce Type: new  Abstract: Food similarity underlies retrieval, recommendation, substitution, and other food computing tasks, yet food representations are typically evaluated by identity preservation. We ask what happens to food similarity beyond identity: how different visual representations organize foods into relational neighborhoods, what culinary relationships these neighborhoods reveal or obscure, and how consistently these structures emerge across representations. Indian cuisine provides a challenging setting in which visually similar foods may have different culinary identities, while foods within a culinary family can vary substantially in appearance. Using an expanded Khana dataset and seven pretrained visual representations spanning convolutional, transformer-based, self-supervised, and image-text aligned models, we evaluate image-to-image retrieval and image-to-dish neighborhoods, examining culinary-family structure, contrast cases, and cross-represent
    
[^42]: Jev作为评判者应用于巴西葡萄牙语信息检索：相关性评估与重排序

    Jev-as-a-Judge for Brazilian Portuguese Information Retrieval: Relevance Assessment and Reranking

    [https://arxiv.org/abs/2610.23346](https://arxiv.org/abs/2610.23346)

    该研究证明，作为快速结构化决策模型的Jev充当“评判者”时，虽然在单个文档层面的相关性判断与人工标注存在一定差异，但其生成的相关性判断能产生与官方标注高度一致（Kendall's tau达0.90–0.93）的检索系统排名，并能有效充当重排序器，适用于巴西葡萄牙语信息检索。

    

    本研究探讨了Jev——一个为快速、结构化决策而设计的System One（第一系统）模型——在信息检索中的应用。我们采用Jev-as-a-judge（Jev作为评判者）的方式，为四个涵盖不同领域的巴西葡萄牙语信息检索文档集合生成相关性判断，并将其与各集合的官方相关性判断进行比较。我们还将Jev作为重排序器进行了评估。在相关性评估方面，完全一致率介于52.9%至64.9%之间，二次加权Cohen's kappa介于0.52至0.82之间。大多数分歧都涉及相邻的相关性等级，至少94.5%的标注完全匹配或仅相差一个相关性等级。尽管在单个查询—文档层面存在差异，但Jev生成的qrels（相关性判断集合）产生了与官方标注相似的检索系统排名：对于NormasTCU和Ulysses-RFCorpus两个数据集，在两种评估指标下Kendall's tau（肯德尔等级相关系数）介于0.90至0.93之间。在重排序任务中，Jev对每个查询的BM25检索出的前1000个候选文档进行了重新排序（原文在此处截断）。

    arXiv:2610.23346v1 Announce Type: new  Abstract: This study investigates Jev, a System One model designed for fast, structured decision-making, in information retrieval. We use Jev-as-a-judge to generate relevance judgments for four Brazilian Portuguese IR collections covering different domains and compare them with the official relevance judgments of each collection. We also evaluate Jev as a reranker. For relevance assessment, exact agreement ranged from 52.9% to 64.9%, while quadratic weighted Cohen's kappa ranged from 0.52 to 0.82. Most disagreements involved adjacent relevance levels, with at least 94.5% of annotations matching exactly or differing by only one relevance level. Despite differences at the individual query--document level, Jev-generated qrels produced similar retrieval system rankings, with Kendall's tau ranging from 0.90 to 0.93 for NormasTCU and Ulysses-RFCorpus across the two evaluation metrics. For reranking, Jev reordered the top 1,000 BM25 candidates for each o
    
[^43]: RCER：面向迭代检索增强生成的跨证据关系重构

    RCER: Reconstructing Cross-Evidence Relations for Iterative Retrieval-Augmented Generation

    [https://arxiv.org/abs/2610.19398](https://arxiv.org/abs/2610.19398)

    提出RCER迭代检索增强生成方法，通过轮间关系证据获取、推理上下文重构和跨证据组合推理，直接从积累的源段落中重构实体对应关系与推理依赖关系，从而更好地回答复杂问题。

    

    迭代检索增强生成（RAG）通过从检索到的证据中积累知识来回答复杂问题，但随着新信息的出现，现有方法难以在检索到的段落之间重构实体对应关系和推理依赖关系。我们提出了RCER，这是一种迭代RAG方法，能够直接从积累的源段落中重构这些跨证据关系。轮间关系证据获取识别实体对应关系和关系依赖，以驱动动态问题分解和迭代检索。推理上下文重构通过联合选择互补段落并推导跨证据推断，独立构建连贯的推理上下文。跨证据组合推理利用这些推断建立实体对应关系，并在所选段落之间组合关系以推导答案。实验表明

    arXiv:2610.19398v1 Announce Type: new  Abstract: Iterative retrieval-augmented generation (RAG) accumulates knowledge from retrieved evidence to answer complex questions, but existing methods struggle to reconstruct entity correspondences and inferential dependencies across retrieved passages as new information emerges. We propose RCER, an iterative RAG method that reconstructs these cross-evidence relations directly from accumulated source passages. Inter-round relational evidence acquisition identifies entity correspondences and relational dependencies to drive dynamic problem decomposition and iterative retrieval. Reasoning context reconstruction independently constructs a coherent reasoning context through joint selection of complementary passages and derivation of cross-evidence inferences. Cross-evidence compositional reasoning leverages these inferences to establish entity correspondences and compose relations across selected passages for answer derivation. Experiments show that
    
[^44]: 覆盖率并非冗余：向量数据库中查询感知准入索引在工作负载漂移下的维护成本与暴露度

    Coverage Is Not Redundancy: Maintenance Cost and Exposure of Query-Aware Admission Indexes in Vector Databases Under Workload Drift

    [https://arxiv.org/abs/2608.16043](https://arxiv.org/abs/2608.16043)

    本文发现向量数据库中查询感知准入索引的维护存在结构性限制，即覆盖率无法替代冗余观测，导致暴露度存在无法通过降低延迟消除的下限。

    

    在服务于生产级检索的向量数据库中，单个插入的文档可能被异常大量的查询工作负载所检索——即检索枢纽——并主导整个主题返回的证据。一种新兴的防御措施在摄取时通过准入检查来防范这一问题：它维护一组哨兵查询，并且仅当文档对这些哨兵的反k近邻计数低于阈值tau时才允许其被摄入。在工作负载漂移下，该哨兵集是一个查询感知的辅助索引，必须在线维护，我们研究了这种维护对摄取路径施加的成本。我们识别出一个结构性限制——覆盖率并非冗余：一旦某个区域被覆盖，监控器就会停止提升哨兵，但谓词仅在tau个哨兵见证到枢纽时才拒绝它，因此暴露度有一个观测限制的下限，任何更新或强制执行延迟的减少都无法弥补。我们在真实的HNSW、IVF-Flat和IVF-PQ索引上进行了实验。

    arXiv:2608.16043v1 Announce Type: cross  Abstract: In a vector database serving production-scale retrieval, a single inserted document can be retrieved for an anomalously large share of the query workload -- a retrieval hub -- and dominate the evidence returned for an entire topic. An emerging defense guards against this at ingest with an admission check: it maintains a set of sentinel queries and admits a document only if its reverse-kNN count against them stays below a threshold tau. Under workload drift this sentinel set is a query-aware auxiliary index that must be maintained online, and we study the cost that maintenance imposes on the ingest path. We identify a structural limit -- coverage is not redundancy: a monitor stops promoting sentinels once a region is covered, but the predicate rejects a hub only once tau sentinels witness it, so exposure has an observation-limited floor that no reduction in update or enforcement latency can close. On real HNSW, IVF-Flat, and IVF-PQ inde
    
[^45]: 逃离欧几里得虚空：面向序列推荐的流形感知流匹配

    Escaping the Euclidean Void: Manifold-Informed Flow Matching for Sequential Recommendation

    [https://arxiv.org/abs/2607.23762](https://arxiv.org/abs/2607.23762)

    提出MIRAGE框架，利用物品共现图在保持流匹配直线路径不变的前提下校正嵌入几何，解决生成式序列推荐中路径穿越缺乏有效物品语义的“欧几里得虚空”问题。

    

    传统推荐系统通过优化用户-物品关系来捕捉用户偏好，而连续生成式推荐则将这一过程重新定义为生成目标表示的动态轨迹。扩散模型通过缓慢的迭代去噪来构建这一轨迹，而流匹配通过在连续嵌入空间中沿直线路径传输源噪声来加速生成过程。然而，由于物品目录本质上是离散且稀疏分布的，即使是这些笔直的欧几里得路径，也常常会穿越缺乏有效物品语义的不被支持的区域。我们将这种失败形式化为“欧几里得虚空”问题，并提出了MIRAGE——一个面向序列推荐中加速嵌入生成的流形感知校正框架，它在保持直线概率路径不变的前提下，校正所学习到的嵌入几何结构。通过利用物品共现图作为代理……

    arXiv:2607.23762v2 Announce Type: replace-cross  Abstract: Conventional recommenders capture users' preferences by optimizing user-item relations, whereas continuous generative recommendation reframes this process as the dynamic trajectory of generating a target representation. While diffusion models build this trajectory through slow iterative denoising, flow matching accelerates generation by transporting source noise along straight probability paths in a continuous embedding space. However, since item catalogs are inherently discrete and sparsely distributed, even these straight Euclidean paths often traverse unsupported regions devoid of valid item semantics. Formalizing this failure as the Euclidean void, we propose MIRAGE, a Manifold-Informed Rectification framework for Accelerated Generation of Embeddings in sequential recommendation, which rectifies the learned embedding geometry around an unchanged straight probability path. By leveraging an item co-occurrence graph as a proxy
    
[^46]: BACH：面向多兴趣双塔检索的贝叶斯对比头混合

    BACH: A Bayesian Admixture of Contrastive Heads for Multi-Interest Two-Tower Retrieval

    [https://arxiv.org/abs/2607.08107](https://arxiv.org/abs/2607.08107)

    BACH 将多兴趣双塔检索器中的多个对比头视为潜在检索组件，通过变分下界拟合每用户的 softmax 混合，以软职责向所有头发送加权对比梯度并用独立门控塔预测用户特定权重，从而克服目标路由设计在训练与服务间的不一致性以及无法表达用户级头权重差异的缺陷。

    

    双塔检索器将每个用户压缩成单一嵌入向量，迫使不相关的兴趣共享同一表示。多兴趣检索器虽然会输出多个嵌入向量，但常见的目标路由设计存在两个局限：首先，目标路由仅通过最近邻的头传递直接的对比梯度，且在服务阶段无法复现这一过程，因为服务时是由最优头对每个候选进行打分；其次，未加权的最大值无法表达各头之间用户特有的不等质量分配。我们提出贝叶斯对比头混合，将该类头视为潜在的检索组件，并通过变分下界拟合每用户的 softmax 混合。软职责向每个头而非仅向被选中的头发送加权对比梯度，同时一个独立的门控塔预测最大值无法表达的用户特定权重。摊销的幂球面或 von Mises-Fisher 密度提供这些职责（摘要在此处截断）。

    arXiv:2607.08107v2 Announce Type: replace-cross  Abstract: Two-tower retrievers compress each user into one embedding, forcing unrelated interests to share one representation. Multi-interest retrievers emit several embeddings, but a common target-routed design has two limitations. First, target routing sends direct contrastive gradient only through the nearest head and cannot be reproduced at serving, where the best head scores each candidate. Second, the unweighted maximum cannot express unequal user-specific mass across heads. We introduce \emph{Bayesian Admixture of Contrastive Heads}~(BACH), which treats the heads as latent retrieval components and fits a per-user mixture of softmaxes with a variational lower bound. Soft responsibilities send weighted contrastive gradients to every head rather than one selected head, and a separate gating tower predicts the user-specific weights a maximum cannot express. Amortized power-spherical or von Mises-Fisher densities supply those responsib
    
[^47]: 多智能体交互记忆

    Multi-Agent Transactive Memory

    [https://arxiv.org/abs/2606.19911](https://arxiv.org/abs/2606.19911)

    提出多智能体交互记忆（MATM）框架，通过群体级的共享存储与检索机制，让智能体能够复用彼此的运行轨迹中所蕴含的程序性知识，从而提升任务执行效率。

    

    具有多样化能力的LLM智能体的去中心化部署，催生了对跨异构智能体群体知识共享基础设施的需求。正如搜索引擎为人类的问题解决而索引人类生成的产物一样，检索系统可以组织智能体生成的产物以供智能体之间复用，从而将检索增强生成从人类撰写的文档扩展到智能体生成的内容。尤其是智能体的运行轨迹中编码了可复用的程序性知识，但这些轨迹通常在使用一次后就被丢弃，或仅由产生它们的智能体所保留，迫使新实例化的智能体重新探索已有的解决方案。我们提出多智能体交互记忆（MATM），这是一个面向智能体轨迹的群体级存储与检索框架，其中生产者智能体将轨迹贡献到共享存储库中，消费者智能体则检索这些轨迹以改进任务执行。在具有长程、程序性……（原文摘要在此处截断）

    arXiv:2606.19911v2 Announce Type: replace  Abstract: Decentralized deployment of LLM agents with diverse capabilities motivates infrastructure for knowledge sharing across heterogeneous agent populations. Just as search engines index human-generated artifacts for human problem solving, retrieval systems can organize agent-generated artifacts for reuse across agents, extending retrieval-augmented generation from human-authored documents to agent-generated ones. Agent trajectories in particular encode reusable procedural knowledge, yet are typically discarded after a single use or retained only by the producing agent, forcing newly instantiated agents to rediscover existing solutions. We propose Multi-Agent Transactive Memory (MATM), a framework for population-level storage and retrieval of agent trajectories, where producer agents contribute trajectories to a shared repository and consumer agents retrieve them to improve task execution. In interactive environments with long, procedurall
    
[^48]: 面向证据支撑的缪子对撞机分析的智能体混合检索增强生成框架

    Agentic Hybrid RAG for Evidence-Grounded Muon Collider Analysis

    [https://arxiv.org/abs/2606.10381](https://arxiv.org/abs/2606.10381)

    该论文提出了一种面向缪子对撞机研究的证据支撑型智能体混合RAG框架，通过融合稀疏词汇与稠密语义的混合检索器以及负责查询分解、证据扩展和有据答案生成的智能体推理模块，在不牺牲检索精度的情况下实现高效的科学证据定位、整合与验证。

    

    缪子对撞机研究涵盖加速器物理、探测器仪器以及高能唯象学，相关证据散布在迅速增长且高度异构的科学文献之中。随着高能物理（HEP）领域日益探索智能体辅助的分析工作流，高效地定位、整合和验证科学证据成为一项关键能力。虽然检索增强生成（RAG）为科学问答提供了一个有前景的框架，但在不损害检索精度的前提下集成智能体推理仍然是一个关键挑战。在本工作中，我们提出了智能体混合RAG（agentic hybrid RAG），这是一个面向缪子对撞机研究的证据支撑型RAG框架。该框架将混合检索器（整合稀疏词汇检索与稠密语义检索）与智能体推理模块相结合，用于查询分解、证据扩展和有据答案生成。为实现系统……

    arXiv:2606.10381v3 Announce Type: replace-cross  Abstract: Muon collider research spans accelerator physics, detector instrumentation, and high-energy phenomenology, with relevant evidence scattered across a rapidly expanding and heterogeneous body of scientific literature. As high-energy physics (HEP) increasingly explores agent-assisted analysis workflows, efficiently locating, integrating, and verifying scientific evidence becomes an essential capability. While retrieval-augmented generation (RAG) offers a promising framework for scientific question answering, integrating agentic reasoning without compromising retrieval precision remains a key challenge. In this work, we present agentic hybrid RAG, an evidence-grounded RAG framework for muon collider research. The framework combines a hybrid retriever, integrating sparse lexical and dense semantic retrieval, with an agentic reasoning module for query decomposition, evidence expansion, and grounded answer generation. To enable system
    
[^49]: 利用结构化外部知识增强大语言模型医学编码

    Enhancing LLM Medical Coding with Structured External Knowledge

    [https://arxiv.org/abs/2605.27377](https://arxiv.org/abs/2605.27377)

    提出RAG-Coding，一种无需训练的智能体方法，通过将ICD表格列表编码为知识图谱并将编码指南提炼为针对特定编码的摘要来增强大语言模型，显著提升了医学编码的准确性。

    

    准确的医学编码需要查阅权威资源，如ICD表格列表和编码指南。现有的基于大语言模型的自动化方法主要依赖模型内部知识，这容易产生幻觉，且无法跟上指南的更新。我们提出了RAG-Coding，这是一种基于智能体、无需训练的方法，通过结构化外部知识来增强大语言模型。具体而言，我们将表格列表编码为知识图谱，以捕捉层级性和指导性的编码关系，并将指南提炼为简洁的、针对特定编码的摘要，而非直接检索原始文本。在MDACE数据集上，RAG-Coding在五个大语言模型骨干网络上的micro-F1指标比最强的基于大语言模型的基线高出3-13%，macro-F1指标高出1-8%；与监督式最先进方法PLM-ICD相比，RAG-Coding的召回率高出11%，代价是精确率低6%。我们还发布了MDACE-2025，一个由专家重新标注的数据集。

    arXiv:2605.27377v3 Announce Type: replace-cross  Abstract: Accurate medical coding requires consulting authoritative resources such as the ICD tabular list and coding guidelines. Existing LLM-based automated methods largely rely on internal model knowledge, which is prone to hallucination and cannot keep pace with guideline updates. We introduce RAG-Coding, an agentic, training-free method that augments LLMs with structured external knowledge. Specifically, we encode the tabular list as a knowledge graph capturing hierarchical and instructional code relationships, and distil the guidelines into concise, code-specific summaries rather than retrieving raw text. On the MDACE dataset, RAG-Coding outperforms the strongest LLM-based baseline by 3--13\% in micro-F1 and 1--8\% in macro-F1 across five LLM backbones; compared to the supervised state-of-the-art, PLM-ICD, RAG-Coding achieves 11\% higher recall at the cost of 6\% lower precision. We also release MDACE-2025, an expert re-annotation 
    
[^50]: OBLIQ-Bench：用潜藏与隐式查询揭示现代检索器中被忽视的瓶颈

    OBLIQ-Bench: Exposing Overlooked Bottlenecks in Modern Retrievers with Latent and Implicit Queries

    [https://arxiv.org/abs/2605.06235](https://arxiv.org/abs/2605.06235)

    本文提出OBLIQ-Bench基准，通过五个基于真实长尾语料库的斜向搜索任务，揭示了检索与验证之间的不对称性——推理型大语言模型能可靠识别潜在相关性，但现有检索系统却难以召回大多数相关文档。

    

    检索基准测试正日益趋于饱和，但我们认为高效搜索远非一个已被解决的问题。我们识别出一类称之为“斜向”的查询，这类查询旨在寻找能够体现某种潜在模式的文档，例如找出所有表达某种隐含立场的推文、展示某种特定失败模式的聊天记录，或符合某个抽象场景的转录文本。我们研究了斜向性产生的三种机制，并提出了OBLIQ-Bench——一套基于真实长尾语料库的五个斜向搜索问题。OBLIQ-Bench揭示了检索与验证之间一个被忽视的不对称性：只要相关文档被检索出来，具备推理能力的大语言模型就能可靠地识别其潜在相关性，但即使是复杂的检索流水线也往往无法首先将大多数相关文档检索出来。我们希望OBLIQ-Bench能够推动对高效捕捉潜在模式的检索架构的研究。

    arXiv:2605.06235v3 Announce Type: replace-cross  Abstract: Retrieval benchmarks are increasingly saturating, but we argue that efficient search is far from a solved problem. We identify a class of queries we call oblique, which seek documents that instantiate a latent pattern, like finding all tweets that express an implicit stance, chat logs that demonstrate a particular failure mode, or transcripts that match an abstract scenario. We study three mechanisms through which obliqueness may arise and introduce OBLIQ-Bench, a suite of five oblique search problems over real long-tail corpora. OBLIQ-Bench exposes an overlooked asymmetry between retrieval and verification, where reasoning LLMs reliably recognize latent relevance whenever relevant documents are surfaced, but even sophisticated retrieval pipelines fail to surface most relevant documents in the first place. We hope that OBLIQ-Bench will drive research into retrieval architectures that efficiently capture latent patterns and impl
    
[^51]: VLM2Rec：解决多模态序列推荐中视觉-语言模型嵌入器的模态坍缩问题

    VLM2Rec: Resolving Modality Collapse in Vision-Language Model Embedders for Multimodal Sequential Recommendation

    [https://arxiv.org/abs/2603.17450](https://arxiv.org/abs/2603.17450)

    本文提出VLM2Rec框架，通过弱模态惩罚机制解决视觉-语言模型嵌入器在多模态序列推荐中的模态坍缩问题，实现模态利用平衡并提升推荐准确性。

    

    多模态环境下的序列推荐（SR）通常依赖于小型冻结的预训练编码器，这限制了语义容量，并阻碍了协同过滤（CF）信号完全整合到项目表示中。受大型语言模型（LLMs）作为高容量嵌入器近期成功的启发，我们研究了使用视觉-语言模型（VLMs）作为CF感知的多模态嵌入器用于序列推荐。然而，我们发现，用于适应VLM生成嵌入并注入CF信号的标准对比监督微调（SFT）会放大固有的模态不平衡：优化过程由一种模态主导，而另一种模态退化，最终损害推荐准确性。为解决此问题，我们提出VLM2Rec，一个基于VLM嵌入器的多模态序列推荐框架，旨在促进模态利用的平衡。具体而言，我们引入了弱模态惩罚机制。

    arXiv:2603.17450v2 Announce Type: replace-cross  Abstract: Sequential Recommendation (SR) in multimodal settings typically relies on small frozen pretrained encoders, which limits semantic capacity and prevents Collaborative Filtering (CF) signals from being fully integrated into item representations. Inspired by the recent success of Large Language Models (LLMs) as high-capacity embedders, we investigate the use of Vision-Language Models (VLMs) as CF-aware multimodal embedders for SR. However, we find that standard contrastive Supervised Fine-Tuning (SFT), used to adapt VLMs for embedding generation and inject CF signals, can amplify inherent modality imbalance: optimization becomes dominated by one modality while the other degrades, ultimately undermining recommendation accuracy. To address this, we propose VLM2Rec, a VLM embedder-based framework for multimodal sequential recommendation designed to promote balanced modality utilization. Specifically, we introduce Weak-modality Penali
    
[^52]: 多字段工具检索

    Multi-Field Tool Retrieval

    [https://arxiv.org/abs/2602.05366](https://arxiv.org/abs/2602.05366)

    该论文识别出现有工具检索范式的三大根本挑战——工具文档不完整、查询与文档的语义粒度错配以及工具效用的多维度特性，并提出多字段工具检索方法以应对这些问题。

    

    将外部工具集成到大语言模型（LLM）中，使其能够与真实世界环境交互并解决复杂任务。随着可用工具规模的不断增长，有效的工具检索对于缓解LLM上下文窗口的限制并确保计算效率至关重要。现有方法通常将工具检索视为传统的临时检索任务，将用户查询与完整的原始工具文档进行匹配。在本文中，我们识别出限制该范式有效性的三个根本挑战：(i) 工具文档的不完整性和结构不一致性；(ii) 用户查询与技术性工具文档之间存在显著的语义和粒度不匹配；以及最重要的，(iii) 工具效用的多方面特性，其涉及功能、输入约束和输出格式等不同维度，且这些维度在格式和重要性上各不相同。

    arXiv:2602.05366v2 Announce Type: replace-cross  Abstract: Integrating external tools enables Large Language Models (LLMs) to interact with real-world environments and solve complex tasks. Given the growing scale of available tools, effective tool retrieval is essential to mitigate constraints of LLMs' context windows and ensure computational efficiency. Existing approaches typically treat tool retrieval as a traditional ad-hoc retrieval task, matching user queries against the entire raw tool documentation. In this paper, we identify three fundamental challenges that limit the effectiveness of this paradigm: (i) the incompleteness and structural inconsistency of tool documentation; (ii) the significant semantic and granular mismatch between user queries and technical tool documents; and, most importantly, (iii) the multi-aspect nature of tool utility, that involves distinct dimensions, such as functionality, input constraints, and output formats, varying in format and importance. To ad
    

