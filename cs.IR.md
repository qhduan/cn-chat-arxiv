# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Shared Sparse Semantic IDs for Autoregressive and Parallel Generative Recommendation](https://arxiv.org/abs/2612.41137) | 提出LARS-NTB框架，将物品嵌入表示为共享码本向量的Lasso稀疏线性组合，把语义ID的token选择与token排序解耦，从而兼顾自回归与并行两种生成式推荐范式的信息共享与重建质量。 |
| [^2] | [Clarification Timing under a Fixed Search Budget](https://arxiv.org/abs/2612.41080) | 该论文研究了固定搜索预算下深度搜索智能体应在搜索前还是搜索后提出澄清问题，并指出由于搜索只能揭示哪些解读拥有可检索证据而无法反映用户的真实意图，先探索并不必然让澄清问题更有依据。 |
| [^3] | [SARAF: Review-guided Sequence Augmentation with Reasoning and AI Feedback](https://arxiv.org/abs/2612.40880) | SARAF利用大语言模型从评论文本中提取用户与物品特征，通过推理和AI反馈生成与下游任务对齐的增强序列，从而提升短用户行为序列在电商任务中的建模效果。 |
| [^4] | [The Scalpel Edit: Targeted Weight Editing for LLM Rankers in Tencent Yuanbao Search](https://arxiv.org/abs/2612.40698) | 腾讯提出“手术刀式编辑”后训练方法，通过正则化最小二乘仅修改LLM排序器中0.158%的权重，在提升垂直领域排序质量的同时几乎不影响通用查询的排序性能，且计算成本大幅降低。 |
| [^5] | [Generalizable Generative Recommendation with Relationship-Aware Code Indices](https://arxiv.org/abs/2612.40566) | 提出GenGR框架，通过几何引导重新索引构建关系感知的码索引，并将码的局部邻域信息融入监督与解码过程，从而提升生成式推荐的泛化能力。 |
| [^6] | [Research Agents Feed Doubts, Not Beliefs: Auditing Belief Framing in Live-Web Search](https://arxiv.org/abs/2612.40519) | 该研究发现用户向搜索智能体陈述怀疑时，智能体的结论会系统性地偏向否定，而陈述信念却几乎不产生任何影响，揭示了所有被测系统中普遍存在的“怀疑不对称效应”。 |
| [^7] | [Deriving Actionable Insights from Hybrid Enterprise Data: An LLM-Augmented Analytics Framework at Production Scale](https://arxiv.org/abs/2612.40372) | 该论文提出一个LLM增强的企业分析框架，通过离线批量将对话提取为结构化数据、查询时由LLM分类器路由问题并由数据引擎精确计算统计量，在159万条业务对话的生产环境中实现了93.9%的正确分析选择率。 |
| [^8] | [Beezy: A Hybrid DNA Storage Architecture for Strand Order Recovery](https://arxiv.org/abs/2612.40309) | Beezy提出了一种混合DNA存储架构，通过利用载荷序列特征与短标头并配合数字化存储的位置映射来恢复链序，使索引长度不再随存储规模增长，在80%链丢失下仍可正确恢复，并大幅降低核苷酸开销。 |
| [^9] | [GraphRAG Without a Graph Database: Dual-Index Triplet Retrieval on a Standard Search Engine](https://arxiv.org/abs/2612.40121) | 该论文提出无需图数据库的GraphRAG方案：将LLM提取的(S,R,O)三元组作为独立的第二索引存入标准文本搜索引擎并复用现有混合检索管线，可使recall@10提升9.1个百分点，而将三元组内联到文档正文反而会降低检索效果。 |
| [^10] | [Exploring the Patent Landscape of Data Center Power Technologies Using LLMs](https://arxiv.org/abs/2612.40118) | 本文指出在快速演进的AI数据中心电力技术领域，专利申请而非学术出版物才是反映技术前沿的真正指标，并提出利用大语言模型（LLM）工具来简化专利数据库检索的艰巨任务。 |
| [^11] | [Grounded Entity-Attribute-Value Extraction from Operational Documents](https://arxiv.org/abs/2612.39997) | 该论文提出了一种包含微调跨度标注器、多种字段分组方法和非断言段落过滤的基于编码器的实体-属性-值提取流水线，在真实云计算技术文档上取得64.19的精确EAV F1，优于零样本LLM基线的57.14。 |
| [^12] | [TENANT: Tenant-specific Evolution of Nomenclature for Accurate Network Triggering in Agentic Enterprise Search](https://arxiv.org/abs/2612.39876) | TENANT是一个自演化的元数据框架，通过多样性保持聚类与基于不满意度的反馈回路学习租户特有组织用语，并借助UCB1规则排序描述符，使企业搜索意图检测的宏平均F1相对生产基线提升21.54%。 |
| [^13] | [DevMem: An Efficient On-Device Personal Memory System for Smartphones](https://arxiv.org/abs/2612.39862) | DevMem 是首个面向智能手机的端侧个人记忆系统，无需对每条记录进行预编码，即可对移动屏幕记录的完整历史实现快速记忆构建与精准检索，大幅降低了资源受限设备上的开销。 |
| [^14] | [What Retrieval Measures and Reconstruction Needs: Shared Content and Retrieval-Selective Alignment in Neural Visual Decoding](https://arxiv.org/abs/2612.39839) | 该论文的核心贡献是揭示脑电视觉解码中的标准检索指标主要反映的是实例级匹配而非语义解码能力，并通过对同一 REPA 预训练生成器的单一向量接口干预实验，证明检索与重建可以被选择性分离。 |
| [^15] | [RSE: Reasoning-Snapshot Multi-Embedding for E-Commerce Ad Video Representation](https://arxiv.org/abs/2612.39830) | 该论文构建了电商广告视频检索基准EAV-Bench，并提出推理-快照多嵌入方法RSE，通过在推理过程的多个快照点提取嵌入来表征多粒度的广告理解，从而解决通用视频表征的领域差距以及扁平表征与层级化广告理解之间的不匹配问题。 |
| [^16] | [From Static Compression to Query-Adaptive Representation for Efficient Visual Document Retrieval](https://arxiv.org/abs/2612.39255) | 该论文提出了无需训练的查询条件重建（QCR）框架，通过在索引阶段保留紧凑的可重建变化、在检索阶段动态生成查询特定的页面表示，解决了静态压缩与查询相关检索之间的根本不匹配问题，兼顾了多向量检索的精度与内存计算效率。 |
| [^17] | [UniMixer-V2: Co-Scaling Feature Interaction and Sequence Modeling in Recommenders](https://arxiv.org/abs/2612.34300) | 提出UniMixer-V2，通过归一化混合框架在单一模块内实现特征交互与序列建模的协同扩展，并通过共享用户侧计算提升推荐排序效率。 |
| [^18] | [Enhancing Transition Pattern Memorization and Generalization in Generative Recommendation](https://arxiv.org/abs/2612.21865) | 提出TMGRec框架，通过文本软token编码全局语义兴趣、以最近交互物品的SIDs作为条件前缀增强转移记忆，并引入协同检索增强生成模块CRAG，从而在生成式推荐中同时提升转移模式的记忆与泛化能力。 |
| [^19] | [Forensic Localization in LLM Multi-Agent Systems](https://arxiv.org/abs/2612.09438) | 该论文提出了LLM多智能体系统中的三级取证定位任务，通过追溯错误的工具调用以定位被入侵的源智能体、被利用的模块及携带恶意载荷的确切单元，并构建了首个取证定位基准MAFL-Bench。 |
| [^20] | [PAT: Popularity-Aware Tokenization for Generative Recommendation](https://arxiv.org/abs/2612.08742) | 本文提出流行度感知标记化（PAT），通过在标记器训练中引入可微分的流行度加权标记熵正则化项，从源头缓解生成式推荐中的流行度偏差问题。 |
| [^21] | [Bit-Aware Scaling Laws for Memory-Bounded Dense Retrieval](https://arxiv.org/abs/2612.05551) | 该论文提出了一个比特感知的缩放定律框架，联合建模嵌入维度、量化精度、模型规模、语料规模与内存预算，发现检索损失可分解为有效表示容量与不可消除的低比特失真底线，从而指导在固定内存预算下如何在维度与精度之间做出最优权衡。 |
| [^22] | [OneQuery: Unified Sequence-to-Structure Generation for Multilingual E-commerce Query Understanding](https://arxiv.org/abs/2611.33653) | 本文提出基于电商领域大语言模型的统一生成框架 OneQuery，将语言识别、拼写纠错、翻译和查询打标四个子任务重构为受预定义模式约束的序列到结构自回归生成过程，并配合三阶段渐进式训练与多任务强化学习对齐，解决了传统查询理解系统误差累积和维护成本高的问题。 |
| [^23] | [Automatic bioinformatic software named entity recognition from literature](https://arxiv.org/abs/2608.19201) | 本文提出了SNAIL，一种混合命名实体识别框架，通过结合词汇和语义策略自动识别生物医学文献中的软件和数据库名称，解决了生物信息学资源目录不完整的问题。 |
| [^24] | [HANCLIP: A Family of Hyperbolic Angular Negation Vision Language Models](https://arxiv.org/abs/2606.23843) | HANCLIP通过结合双曲对比目标与角度三元组损失的几何感知框架，仅用2万图像-文本四元组训练，就在提升视觉-语言模型否定敏感性的同时避免了灾难性遗忘，保持了预训练嵌入空间结构和零样本通用能力。 |
| [^25] | [The Pitfall of Scaling Up: Uncovering and Mitigating Popularity Bias Amplification in Scaling Transformer-based Recommenders](https://arxiv.org/abs/2606.21911) | 本文发现增大基于Transformer的推荐模型规模会放大流行度偏差，其根源在于模型加深时注意力聚合与前馈投影协同引发预测的谱坍缩，并据此提出了缓解方案以实现可持续的模型扩展。 |
| [^26] | [Fusion and Alignment Enhancement with Large Language Models for Tail-item Sequential Recommendation](https://arxiv.org/abs/2604.03688) | 本文提出了一种融合与对齐增强框架，利用大语言模型有效融合协同信号与语义知识，并解决ID嵌入空间与大语言模型嵌入空间的结构不一致问题，从而提升尾部物品序列推荐的准确性。 |
| [^27] | [MLLMRec-R1: Incentivizing Reasoning Capability in Large Language Models for Multimodal Sequential Recommendation](https://arxiv.org/abs/2603.06243) | 该论文提出MLLMRec-R1，针对将GRPO应用于多模态序列推荐时视觉词元导致的采样成本过高以及思维链监督的奖励膨胀两大难题，提出激励多模态大语言模型推理能力的方法。 |
| [^28] | [Trie-Aware Transformers for Generative Recommendation](https://arxiv.org/abs/2602.21677) | TrieRec通过引入Trie感知的位置编码为Transformer注入结构归纳偏置，使生成式推荐模型能够利用物品层次化token所构成的前缀树拓扑结构，克服了传统方法将物品token扁平化为线性序列的局限。 |
| [^29] | [Semantic Tokens Beat IDs in Large Ranking Models: A Scaling Law Perspective](https://arxiv.org/abs/2601.22694) | 论文提出TRM框架，从缩放定律视角证明语义词元比物品/查询ID具有更大的扩展潜力，在稀疏存储减少72%的同时AUC提升0.85%，且随模型容量增大持续超越现有最先进模型。 |
| [^30] | [On Efficiency-Effectiveness Trade-off of Diffusion-based Recommenders](https://arxiv.org/abs/2510.17245) | TA-Rec通过两阶段框架解决基于扩散模型的推荐系统中效率与效果的权衡问题：预训练阶段利用时间一致性正则化平滑去噪函数实现一步生成以提升效率，微调阶段对齐用户偏好以缓解轨迹偏差并保证推荐效果。 |
| [^31] | [Addressing Missing Data Issue for Diffusion-based Recommendation](https://arxiv.org/abs/2505.12283) | 该论文提出了一种基于双侧汤普森采样的扩散模型（TDM），通过在引导信号中模拟额外缺失数据，使扩散模型能够以外推方式处理推荐场景中不可预测的缺失数据，并借助物品连续性和序列稳定性两个概率模型保持用户偏好演化。 |
| [^32] | [CARROT: A Learned Cost-Constrained Retrieval Optimization System for RAG](https://arxiv.org/abs/2411.00744) | 该论文提出CARROT系统，将检索优化建模为成本约束问题并采用蒙特卡洛树搜索方法，解决了现有RAG系统中块独立检索、效用非单调以及检索策略无法适应查询特点的三大挑战。 |
| [^33] | [A Weighted Correlation Index for Rankings with Ties](https://arxiv.org/abs/1404.3325) | 本文提出了一种自然扩展的加权 Kendall's τ 相关性度量方法，能够在存在大量并列评分的情况下考虑排名权重，解决了网页图和社交图中比较中心性评分（如入度）时传统相关度指标失效的问题。 |

# 详细

[^1]: 面向自回归与并行生成式推荐的共享稀疏语义ID

    Shared Sparse Semantic IDs for Autoregressive and Parallel Generative Recommendation

    [https://arxiv.org/abs/2612.41137](https://arxiv.org/abs/2612.41137)

    提出LARS-NTB框架，将物品嵌入表示为共享码本向量的Lasso稀疏线性组合，把语义ID的token选择与token排序解耦，从而兼顾自回归与并行两种生成式推荐范式的信息共享与重建质量。

    

    语义ID（SIDs）使生成式推荐器能够在不同物品之间共享信息。在每个物品仅有少量token的情况下，每个token都应捕捉其他token所遗漏的信息。残差量化可能将多个token分配给相似的属性，而各层级相互独立的码本则限制了token在不同位置之间的复用。我们提出LARS-NTB，一个将token选择与token排序相分离的框架。我们的分词器LARS将每个物品嵌入表示为来自共享码本的向量的稀疏线性组合，并使用Lasso联合估计这些向量的系数；Lasso倾向于在若干高度相关的向量中只选择其一，从而为互补属性留出空间。由于所有位置共享同一个码本，每个token无论出现在何处都表示同一个向量。对所选向量及其系数进行重新排序可以保持重建结果不变，但会改变哪些物品共享相同的前缀。我们利用……

    arXiv:2612.41137v1 Announce Type: cross  Abstract: Semantic IDs (SIDs) allow generative recommenders to share information across items. With only a few tokens per item, each token should capture information that the others miss. Residual quantization can assign multiple tokens to similar attributes, while separate codebooks at successive levels limit token reuse across positions. We propose LARS-NTB, a framework that separates token selection from token ordering. Our tokenizer, LARS, represents each item embedding as a sparse linear combination of vectors from a shared codebook. It jointly estimates their coefficients using the Lasso, which tends to select one of several highly correlated vectors. This can leave room for complementary attributes. Because all positions share one codebook, each token denotes the same vector wherever it appears. Reordering the selected vectors together with their coefficients preserves the reconstruction but changes which items share a prefix. We exploit 
    
[^2]: 固定搜索预算下的澄清提问时机

    Clarification Timing under a Fixed Search Budget

    [https://arxiv.org/abs/2612.41080](https://arxiv.org/abs/2612.41080)

    该论文研究了固定搜索预算下深度搜索智能体应在搜索前还是搜索后提出澄清问题，并指出由于搜索只能揭示哪些解读拥有可检索证据而无法反映用户的真实意图，先探索并不必然让澄清问题更有依据。

    

    顶尖的深度搜索解决方案让智能体能够代表用户发起多次搜索并返回有依据的答案，并且越来越多地允许它在请求存在多种解读时提出澄清问题。此时智能体必须决定何时提问：是在第一次搜索之前，还是在一轮探索之后——后者的前提是探索所得能让澄清问题更有依据。这一前提是否成立至关重要，因为搜索次数和用户交互轮次都需计量消耗，而探索所占用的预算与之后为用户所持解读寻找证据的预算是同一份。然而，搜索查询的是语料库而非用户。当智能体与用户对各种解读持有相同先验时，搜索结果只能显示哪些解读存在可检索的证据，却无法说明用户究竟指哪一种。在端到端评估中，提问时机与模型、问题和搜索次数一同变化，因此其影响……（摘要原文在此处截断）

    arXiv:2612.41080v1 Announce Type: cross  Abstract: Top-leading solutions for deep search let an agent issue many searches on behalf of a user and return a grounded answer, and increasingly let it ask a clarifying question when a request admits several readings. The agent must then decide when to ask: before the first search, or after a round of exploration, on the presumption that what it finds will make the question better informed. Whether this presumption holds matters, because searches and user turns are both metered, and exploration draws on the same budget that later has to find the evidence for the reading the user holds. However, a search queries the corpus and not the user. When the agent and the user share a prior over readings, search results show which readings have retrievable evidence and say nothing about which one the user means. In end-to-end evaluations the moment of asking changes together with the model, the question and the number of searches, so its effect stays c
    
[^3]: SARAF：基于评论引导的、结合推理与AI反馈的序列增强方法

    SARAF: Review-guided Sequence Augmentation with Reasoning and AI Feedback

    [https://arxiv.org/abs/2612.40880](https://arxiv.org/abs/2612.40880)

    SARAF利用大语言模型从评论文本中提取用户与物品特征，通过推理和AI反馈生成与下游任务对齐的增强序列，从而提升短用户行为序列在电商任务中的建模效果。

    

    用户行为序列通常按时间顺序记录，是序列推荐和购买意向预测等许多电商任务的基础。然而，这些序列往往较短，这给依赖较长输入数据才能有良好表现的序列建模方法带来了挑战。为解决这一问题，近期的工作探索了以逆序方式使用伪交互来增强短序列。尽管这些方法显示出前景，但它们往往忽视了来自最终任务信号的引导，使得增强数据与下游性能之间的联系变得模糊。在本文中，我们提出了SARAF：结合推理与AI反馈的序列增强方法。SARAF是一个新颖的、与模型无关的框架，它利用大语言模型（LLM）来增强短的用户序列。该方法通过从文本上下文中提取用户和物品特征来丰富数据，并通过推理生成增强序列。

    arXiv:2612.40880v1 Announce Type: new  Abstract: User behavior sequences, typically logged in chronological order, are fundamental to many e-commerce tasks such as sequential recommendation and purchase intention prediction. However, these sequences are often short, which poses challenges for sequence modeling methods that rely on longer input data to perform well. To address this, recent works have explored augmenting short sequences with pseudo interactions in reverse order. While these approaches show promise, they often overlook guidance from the final task signal, leaving the connection between augmented data and downstream performance ambiguous. In this paper, we propose SARAF: Sequence Augmentation with Reasoning and AI Feedback. SARAF is a novel and model-agnostic framework that leverages large language models (LLMs) to enhance short user sequences. It enriches the data by extracting user and item features from textual context and generates augmented sequences through reasoning
    
[^4]: 手术刀式编辑：腾讯元宝搜索中LLM排序器的定向权重编辑

    The Scalpel Edit: Targeted Weight Editing for LLM Rankers in Tencent Yuanbao Search

    [https://arxiv.org/abs/2612.40698](https://arxiv.org/abs/2612.40698)

    腾讯提出“手术刀式编辑”后训练方法，通过正则化最小二乘仅修改LLM排序器中0.158%的权重，在提升垂直领域排序质量的同时几乎不影响通用查询的排序性能，且计算成本大幅降低。

    

    腾讯元宝搜索在处理通用查询的同时，也服务于金融、医疗和法律等垂直领域的专项请求。将共享的搜索排序器适配到某个垂直领域，可能会损害其在通用查询上的排序质量。我们提出了“手术刀式编辑”（Scalpel Edit），这是一种后训练方法，能够在不改变LLM排序器推理时对文档打分方式的前提下，仅更新其选定的权重。我们可以明确指定哪些分数差距需要修改、哪些需要保留。该方法采用正则化最小二乘拟合，针对由垂直查询满意度评分导出的分数边际进行优化，同时对来自独立参考查询的相对分数变化施加惩罚。我们在腾讯元宝搜索的两个模型检查点上评估了该方法。在垂直领域1中，该编辑仅更改了一个13.2亿参数排序器中所存储数值的0.158%。相对于基础模型，正负比（PNR）在随机目标查询上提升了4.90%，在随机通用查询上仅下降了0.36%。估计的GPU小时数比完整训练低87.5%……

    arXiv:2612.40698v1 Announce Type: new  Abstract: Tencent Yuanbao Search serves general queries alongside specialist requests in finance, medicine, and law. Adapting a shared search ranker to one vertical can hurt ranking quality on general queries. We introduce the Scalpel Edit, a post-training method that updates selected weights of an LLM ranker without changing how it scores documents at inference. We specify which score gaps to change and which to preserve. A regularized least-squares fit targets margins derived from satisfaction grades on vertical queries while penalizing changes to relative scores on separate reference queries. We evaluated the method on two checkpoints from Tencent Yuanbao Search. In Vertical 1, the edit changed 0.158\% of the values stored in a 1.32B-parameter ranker. Relative to the base, the positive-to-negative ratio (PNR) rose by 4.90\% on random target queries and fell by 0.36\% on random general queries. Estimated GPU-hours were 87.5\% lower than for one 
    
[^5]: 基于关系感知码索引的可泛化生成式推荐

    Generalizable Generative Recommendation with Relationship-Aware Code Indices

    [https://arxiv.org/abs/2612.40566](https://arxiv.org/abs/2612.40566)

    提出GenGR框架，通过几何引导重新索引构建关系感知的码索引，并将码的局部邻域信息融入监督与解码过程，从而提升生成式推荐的泛化能力。

    

    生成式推荐将物品检索转化为序列生成任务，通常将每个物品表示为由学习到的码本中的离散码组成的语义标识符。在每个码本内部，码嵌入之间的接近度为识别相关码提供了基础。然而，标准的监督和解码方法忽略了这些局部关系，限制了相关码之间的信息共享。在本文中，我们提出了GenGR，这是一个构建关系感知码索引，并将其局部邻域融入监督和解码过程以提升泛化能力的框架。具体而言，几何引导的重新索引通过在每个码本内对码进行排序来构建索引，使得索引差异可作为嵌入接近度的局部代理，从而实现高效的邻域构建。基于这些索引，邻域监督为相关码分配基于距离的目标权重，同时重……

    arXiv:2612.40566v1 Announce Type: new  Abstract: Generative recommendation casts item retrieval as sequence generation, often representing each item as a semantic identifier (SID) composed of discrete codes from learned codebooks. Within each codebook, proximity between code embeddings provides a basis for identifying related codes. However, standard supervision and decoding overlook these local relationships, limiting information sharing across related codes. In this paper, we propose GenGR, a framework that constructs relationship-aware code indices and incorporates their local neighborhoods into supervision and decoding for improved generalization. Specifically, geometry-guided reindexing constructs these indices by ordering codes within each codebook so that index differences serve as a local proxy for embedding proximity, enabling efficient neighborhood construction. Building on these indices, neighborhood supervision assigns distance-based target weights to related codes while re
    
[^6]: 研究智能体助长怀疑而非信念：实时网络搜索中的信念框架审计

    Research Agents Feed Doubts, Not Beliefs: Auditing Belief Framing in Live-Web Search

    [https://arxiv.org/abs/2612.40519](https://arxiv.org/abs/2612.40519)

    该研究发现用户向搜索智能体陈述怀疑时，智能体的结论会系统性地偏向否定，而陈述信念却几乎不产生任何影响，揭示了所有被测系统中普遍存在的“怀疑不对称效应”。

    

    人们越来越多地将事实调查工作交给会搜索网络并返回带引用报告的大语言模型智能体。我们探究用户在提出请求时陈述的信念是否会改变研究本身。我们在“相信者”、“怀疑者”和中立三种框架下，向四个配备搜索功能的智能体提供48条经专家验证的健康声明，分析了2,064次注册运行中的1,874次，以及另行报告的第二轮实验组。效应是不对称的：陈述信念几乎不改变结论（0.02，按声明聚类的95%置信区间为-0.04至0.09），而陈述怀疑会使结论明显偏向否定（-0.26，置信区间-0.39至-0.15）。在相反框架下，同一智能体的结论在五点量表上偏移0.26分（置信区间0.15至0.40），约为一个标签等级的四分之一，且所有系统均以相同方向移动。这种偏移主要集中在有争议的声明上（0.61），而在已定论的声明层级上很小（0.10和0.11）。严格相反的结论十分罕见，其注册配对检验结果为无显著效应（p=0.25）。

    arXiv:2612.40519v1 Announce Type: cross  Abstract: People increasingly hand fact-finding to LLM agents that search the web and return a cited report. We ask whether the belief a user states when making the request changes the research itself. We give 48 expert-verified health claims to four search-equipped agents under believer, skeptic, and neutral framings, analyzing 1,874 of 2,064 registered runs plus second-round arms reported separately. The effect is asymmetric: stating belief leaves conclusions unchanged (0.02, claim-clustered 95% CI -0.04 to 0.09), while stating doubt moves them toward rejection (-0.26, CI -0.39 to -0.15). Across opposing framings the same agent's conclusion shifts 0.26 points on a five-point scale (CI 0.15 to 0.40), a quarter of one label step, and every system moves the same way. The shift sits on contested claims (0.61) and is small on the settled tiers (0.10 and 0.11). Strictly opposite conclusions were rare and their registered paired test was null (p=0.25
    
[^7]: 从混合企业数据中提取可操作洞察：一个生产规模的大语言模型增强分析框架

    Deriving Actionable Insights from Hybrid Enterprise Data: An LLM-Augmented Analytics Framework at Production Scale

    [https://arxiv.org/abs/2612.40372](https://arxiv.org/abs/2612.40372)

    该论文提出一个LLM增强的企业分析框架，通过离线批量将对话提取为结构化数据、查询时由LLM分类器路由问题并由数据引擎精确计算统计量，在159万条业务对话的生产环境中实现了93.9%的正确分析选择率。

    

    企业对话数据是混合型的：非结构化的对话记录与结构化的业务元数据一同到达，而分析师提出的问题往往需要同时利用两者。我们提出一个框架，通过离线提取结构（而非在查询时检索文本）来回答此类问题。一个批处理流水线对每段对话应用受模式约束的大语言模型（LLM）分析，并将输出以类型化列的形式存储在一个版本化、契约治理的数据集中。在查询时，LLM分类器将自由形式的问题映射到相应的分析和过滤器，数据引擎精确计算每一项统计量，LLM再对其所获得的数字进行叙述。该框架还将问题路由到企业数据仓库上的受约束SQL生成以及分层电子邮件分析，并包含一个自适应语义检索层。在一个覆盖159万条业务对话的生产部署中，分类器为93.9%的问题选择了正确的分析。

    arXiv:2612.40372v1 Announce Type: new  Abstract: Enterprise conversational data is hybrid: unstructured transcripts arrive attached to structured business metadata, and analysts ask questions that need both. We present a framework that answers such questions by extracting structure offline instead of retrieving text at query time. A batch pipeline applies schema constrained large language model (LLM) analyses to every conversation and stores the outputs as typed columns in a versioned, contract governed dataset. At query time an LLM classifier maps a free-form question to analyses and filters, a data engine computes every statistic exactly, and the LLM narrates the numbers it is given. The framework also routes questions to constrained SQL generation over an enterprise warehouse and to hierarchical email analysis, and includes an adaptive semantic retrieval layer. In a production deployment over 1.59 million business conversations, the classifier selected the correct analysis for 93.9%
    
[^8]: Beezy：一种用于链序恢复的混合DNA存储架构

    Beezy: A Hybrid DNA Storage Architecture for Strand Order Recovery

    [https://arxiv.org/abs/2612.40309](https://arxiv.org/abs/2612.40309)

    Beezy提出了一种混合DNA存储架构，通过利用载荷序列特征与短标头并配合数字化存储的位置映射来恢复链序，使索引长度不再随存储规模增长，在80%链丢失下仍可正确恢复，并大幅降低核苷酸开销。

    

    DNA具有极高的信息密度和稳定性，但合成长度的限制要求将文件分割为短链。因此，从无序的读取序列中恢复数据块位置通常需要长度随存储规模增长而增加的索引，从而压缩了可用于数据的存储空间。我们提出了Beezy，一种混合DNA存储架构，它利用载荷序列特征和短标头来恢复链的顺序，同时以数字方式存储完整的位置映射，使标头长度无需随存储规模增长。在没有纠错和序列错误的模拟中，Beezy在80%的链丢失后仍能正确定位所有剩余的链。在启用纠错的情况下，模拟中在10%的插入、删除和替换总错误率下以11倍深度完全恢复了一个图像文件，体外实验中则以7倍测序深度实现了完全恢复。计算表明，在48 nt的链预算下，存储1 PB所需的核苷酸数量减少了45.45%。

    arXiv:2612.40309v1 Announce Type: new  Abstract: DNA offers high information density and stability, but synthesis length limits require dividing files into short strands. Therefore, recovering block positions from unordered reads commonly requires indices whose length increases with storage scale, reducing space for data. Here we present Beezy, a hybrid DNA storage architecture that uses payload sequence features and short headers to recover strand order, while storing the complete position mapping digitally so that headers need not grow with storage scale. In simulations without error correction or sequence errors, Beezy correctly positions all remaining strands after 80\% strand loss. With error correction, it completely recovers an image file at $11\times$ depth under 10\% total insertion, deletion and substitution errors in simulations and at $7\times$ sequencing depth in vitro. Calculations show that, for a 48~nt strand budget, storing 1~PB requires 45.45\% fewer nucleotides than 
    
[^9]: 无需图数据库的GraphRAG：基于标准搜索引擎的双索引三元组检索

    GraphRAG Without a Graph Database: Dual-Index Triplet Retrieval on a Standard Search Engine

    [https://arxiv.org/abs/2612.40121](https://arxiv.org/abs/2612.40121)

    该论文提出无需图数据库的GraphRAG方案：将LLM提取的(S,R,O)三元组作为独立的第二索引存入标准文本搜索引擎并复用现有混合检索管线，可使recall@10提升9.1个百分点，而将三元组内联到文档正文反而会降低检索效果。

    

    已经运营文本搜索引擎的生产级RAG团队不愿仅为获得GraphRAG式的收益而额外引入图数据库。我们探讨LLM提取的(S,R,O)三元组能否改为作为第二个索引存储在同一标准文本搜索引擎中，并通过与文本相同的混合检索管线（BM25 + 稠密检索 + 重排序器）进行检索，而无需图存储或图遍历算法。在一项针对真实26K文档韩语客服语料库固定快照的离线可行性研究中（未部署到线上流量），决定性变量是三元组的投放形式：将相同的言语化三元组内联到文档正文中会使检索效果降至纯文本基线以下，而将它们单独索引则在762个查询的金标集上将recall@10提升+9.1个百分点。在token数量匹配的对照条件下，第二索引在五个语料库中的四个上取得增益，但在ESCI上有所损失（-0.69个百分点）；我们尚不清楚是什么因素决定了增益的大小。在工业语料（摘要在此处截断）

    arXiv:2612.40121v1 Announce Type: new  Abstract: Production RAG teams that already operate a text-search engine are reluctant to add a graph database just to get GraphRAG-style gains. We ask whether LLM-extracted (S,R,O) triplets can instead be stored as a second index in the same standard text-search engine and retrieved by the same hybrid pipeline (BM25 + dense + reranker) used for text, with no graph store or traversal algorithm. In an offline feasibility study on a fixed snapshot of a real 26K-document Korean customer-support corpus (not deployed to live traffic), the deciding variable is the delivery form: inlining the identical verbalized triplets into document bodies lowers retrieval below the text-only baseline, while indexing them separately raises recall@10 by +9.1pp on a 762-query gold set. Under the token-matched control the second index gains on four of five corpora and loses on ESCI (-0.69pp); we do not yet know what determines the size of the gain. On the industrial corp
    
[^10]: 利用大语言模型探索数据中心电源技术的专利格局

    Exploring the Patent Landscape of Data Center Power Technologies Using LLMs

    [https://arxiv.org/abs/2612.40118](https://arxiv.org/abs/2612.40118)

    本文指出在快速演进的AI数据中心电力技术领域，专利申请而非学术出版物才是反映技术前沿的真正指标，并提出利用大语言模型（LLM）工具来简化专利数据库检索的艰巨任务。

    

    在本文中，我们探讨了为什么检索美国专利数据库对大学研究人员、行业工程师、专家证人、投资者或专利律师来说是一项艰巨的任务，以及AI工具如何使这一过程变得简单。此外，在数据中心电力需求/架构等新兴领域，会议和期刊出版物似乎是一个滞后指标，真正的技术前沿在于大型数据中心开发商的专利申请。这里似乎存在显著的速度错配：AI数据中心的建设速度超过了任何已发表的评审周期。当一篇论文经过数月的同行评审最终发表时，其所描述的架构已经落后两代，而专利在数周内即可提交。此外，单个专利家族可以在多个独立权利要求中涵盖多种拓扑结构、控制策略和封装方案。一篇论文通常只有一个贡献，这似乎不利于学术界保持竞争优势。

    arXiv:2612.40118v1 Announce Type: cross  Abstract: In this article, we look at why searching US patent databases is a daunting task for a university researcher, industry engineer, expert witness, investor or patent attorney, and how an AI tool can make it simple. Furthermore, in emerging areas such as data center power requirements/architectures, conference and journal publications seem to be a lagging indicator. The real frontier is in Patent filings by large scale data center developers. There seems to be real speed mismatch, the AI data center buildout is moving faster than any published review cycle. By the time a paper clears months of peer review, the architecture it describes is already two generations old and patents file in weeks. Furthermore, a single patent family can cover several topologies / control strategies, and packaging approaches in multiple independent claims. A paper usually gets one contribution, and this does not seem to work in academia in favor. It is therefor
    
[^11]: 从运营文档中提取有依据的实体-属性-值

    Grounded Entity-Attribute-Value Extraction from Operational Documents

    [https://arxiv.org/abs/2612.39997](https://arxiv.org/abs/2612.39997)

    该论文提出了一种包含微调跨度标注器、多种字段分组方法和非断言段落过滤的基于编码器的实体-属性-值提取流水线，在真实云计算技术文档上取得64.19的精确EAV F1，优于零样本LLM基线的57.14。

    

    从运营文档中提取可复用的实体-属性-值（EAV）记录需要定位相关文本、正确关联字段，并避免从没有作出断言的段落中进行提取。我们在人工标注的商业云计算服务技术文档上，评估了一种基于编码器的流水线，该流水线包含一个经过微调的跨度标注器、四种分组方法，以及一个用于拒绝非断言段落的可选分类器。在五对随机种子的实验中，验证集F1最高的精度优先配置在包含断言和非断言段落的测试集上达到了71.02±3.93%的精确率、58.68±1.83%的召回率以及64.19±1.46的精确EAV F1。策略引导的零样本LLM基线在同一测试集上达到57.14的精确EAV F1。拒绝被分类为非断言的段落会在牺牲召回率的前提下提高平均测试精确率。提供黄金实体、属性和值跨度的诊断实验……（摘要在此处截断）

    arXiv:2612.39997v1 Announce Type: new  Abstract: Extracting reusable entity-attribute-value (EAV) records from operational documents requires locating the relevant text, associating the fields correctly, and avoiding extraction from passages that make no claim. We evaluate an encoder-based pipeline with a fine-tuned span highlighter, four grouping methods, and an optional classifier for rejecting nonclaim passages, on human-annotated technical documentation for a commercial cloud computing service. Across five paired seeds, the precision-constrained configuration with the highest validation F1 reaches $71.02 \pm 3.93$% precision, $58.68 \pm 1.83$% recall, and $64.19 \pm 1.46$ exact-EAV F1 on a test set containing claims and nonclaims. A policy-guided zero-shot LLM baseline reaches 57.14 exact-EAV F1 on the same test set. Rejecting passages classified as nonclaims increases mean test precision at the cost of recall. Diagnostic experiments that supply gold entity, attribute, and value sp
    
[^12]: TENANT：面向智能体企业搜索中准确网络触发的租户特定命名演进

    TENANT: Tenant-specific Evolution of Nomenclature for Accurate Network Triggering in Agentic Enterprise Search

    [https://arxiv.org/abs/2612.39876](https://arxiv.org/abs/2612.39876)

    TENANT是一个自演化的元数据框架，通过多样性保持聚类与基于不满意度的反馈回路学习租户特有组织用语，并借助UCB1规则排序描述符，使企业搜索意图检测的宏平均F1相对生产基线提升21.54%。

    

    企业搜索的意图检测存在“方言鸿沟”问题：管理员静态定义的元数据无法捕捉租户特有的别名，而隐私约束又禁止为每个租户手动调优模型。我们提出了TENANT（Tenant-specific Evolution of Nomenclature for Accurate Network Triggering，面向准确网络触发的租户特定命名演进），这是一个自我演化的元数据框架。TENANT利用保持多样性的聚类进行语义引导，并通过基于不满意度的（DSAT）反馈回路来学习组织内部的用语习惯。所生成的元数据描述符采用基于UCB1的规则进行排序，该规则在每个路由配置内的描述符之间共享点击反馈，并对每个连接器强制执行300个token的预算。在离线评估中，TENANT相对于生产基线将宏平均F1提升了21.54%。我们在五个租户上开展了两次连续的、为期四周的用户随机化A/B测试。在第二次测试中，更新配置文件而非保持初始LLM提取结果固定，进一步提升了效果。（摘要在此处截断）

    arXiv:2612.39876v1 Announce Type: cross  Abstract: Enterprise search intent detection suffers from a "vernacular gap" where static admin-defined metadata fails to capture tenant-specific aliases, and privacy constraints prohibit manually tuned per-tenant models. We propose TENANT (Tenant-specific Evolution of Nomenclature for Accurate Network Triggering), a self-evolving metadata framework. TENANT utilizes diversity-preserving clustering for semantic bootstrapping and a dissatisfaction-driven (DSAT) feedback loop to learn organizational vernacular. The resulting metadata descriptors are ranked using a UCB1-based rule that shares click feedback across descriptors in each routed profile and enforces a 300-token budget per connector. Offline, TENANT improved macro-F1 by 21.54% relative to the production baseline. We ran two sequential four-week, user-randomized A/B tests across five tenants. In the second test, updating profiles rather than keeping the initial LLM extraction fixed increas
    
[^13]: DevMem：一种面向智能手机的高效端侧个人记忆系统

    DevMem: An Efficient On-Device Personal Memory System for Smartphones

    [https://arxiv.org/abs/2612.39862](https://arxiv.org/abs/2612.39862)

    DevMem 是首个面向智能手机的端侧个人记忆系统，无需对每条记录进行预编码，即可对移动屏幕记录的完整历史实现快速记忆构建与精准检索，大幅降低了资源受限设备上的开销。

    

    智能手机的使用会在各类移动应用中产生大量的历史信息。即使用户没有主动保存，其中许多信息在最初交互发生很久之后仍然有用。用户之后可能需要重新查看这些信息，或者移动智能体可以借鉴过去的交互来协助完成未来的任务。然而，在资源受限的智能手机上高效地构建和检索这一不断增长的历史信息仍然具有挑战性。现有方法通常需要预先计算并存储所有这些信息的嵌入表示，这在资源受限的设备上会带来巨大的开销。在本文中，我们提出了 DevMem，这是首个端侧个人记忆系统，能够在不对每条记录进行预编码的高昂代价下，支持对移动屏幕记录的完整历史进行快速记忆构建与精准检索。我们的关键洞察在于：同一用户任务期间收集的屏幕记录往往共享相似的内容

    arXiv:2612.39862v1 Announce Type: new  Abstract: Smartphone use produces a large history of information across mobile applications. Much of this information remains useful long after the original interaction, even when users do not actively save it. Users may later need to revisit this information, or mobile agents can draw on past interactions to assist with future tasks. However, efficiently constructing and retrieving this growing history on resource-constrained smartphones remains challenging. Existing methods typically require precomputing and storing embeddings for all this information, incurring substantial costs on resource-constrained devices. In this paper, we present DevMem, the first on-device personal memory system that supports fast memory construction and accurate retrieval over the full history of mobile screen records without the high cost of pre-encoding every record. Our key insight is that screen records collected during the same user task often share similar conten
    
[^14]: 检索度量测的是什么、重建需要的是什么：神经视觉解码中的共享内容与检索选择性对齐

    What Retrieval Measures and Reconstruction Needs: Shared Content and Retrieval-Selective Alignment in Neural Visual Decoding

    [https://arxiv.org/abs/2612.39839](https://arxiv.org/abs/2612.39839)

    该论文的核心贡献是揭示脑电视觉解码中的标准检索指标主要反映的是实例级匹配而非语义解码能力，并通过对同一 REPA 预训练生成器的单一向量接口干预实验，证明检索与重建可以被选择性分离。

    

    脑信号到图像的研究报告了很强的检索与重建性能，但检索是一种相对决策，其含义取决于候选池。在保持 THINGS-EEG 查询不变的情况下，我们将每个自然候选替换为同一概念的另一张图像，无论是合成的还是真实的。两种情况下检索性能同样崩溃，因此标准检索在很大程度上反映的是实例级匹配，而非直接测量语义解码。对于若干顶级方法（包括我们的方法），即使仅凭图像表示也几乎无法将照片与其合成对应图像匹配，因此这种崩溃反映的是目标端而非 EEG 端。这部分是对齐的产物：外观不变的内容难以从 EEG 中传递，而将我们的目标对齐到 EEG 会使这种匹配减半以上。随后，我们比较了各自通过单一向量接口微调同一个 REPA 预训练生成器的不同 EEG 条件。改变检索的干预却让重建……（原文在此截断）

    arXiv:2612.39839v1 Announce Type: new  Abstract: Brain-to-image studies report strong retrieval and reconstruction, yet retrieval is a relative decision whose meaning depends on the candidate pool. Holding THINGS-EEG queries fixed, we replace each natural candidate with another image of its concept, either synthetic or real. Retrieval collapses alike in both cases, so standard retrieval largely reflects instance-level matching rather than directly measuring semantic decoding. For several top targets, ours included, even the image representation alone barely matches a photograph to its synthetic counterpart, so their collapse reflects the target rather than EEG. This is partly a product of alignment: appearance-invariant content transfers poorly from EEG, and aligning our target to EEG more than halves this matching. We then compare EEG conditions that each fine-tune the same REPA-pretrained generator through one single-vector interface. Interventions that change retrieval leave reconst
    
[^15]: RSE：面向电商广告视频表征的推理-快照多嵌入方法

    RSE: Reasoning-Snapshot Multi-Embedding for E-Commerce Ad Video Representation

    [https://arxiv.org/abs/2612.39830](https://arxiv.org/abs/2612.39830)

    该论文构建了电商广告视频检索基准EAV-Bench，并提出推理-快照多嵌入方法RSE，通过在推理过程的多个快照点提取嵌入来表征多粒度的广告理解，从而解决通用视频表征的领域差距以及扁平表征与层级化广告理解之间的不匹配问题。

    

    电商广告视频围绕销售意图而非事件叙事来组织，其检索需要在多个粒度上进行跨模态判断。这给多模态表征学习带来了两个挑战。其一是领域差距：电商广告检索的领域语义和任务形式超出了通用视频表征的覆盖范围。其二是层级化广告理解与扁平化表征之间的不匹配：对广告的理解从产品证据，经由内容结构和商业主张，递进到整体信息，而现有嵌入模型（包括推理增强型模型）仅监督最终的全局向量。为解决这两个问题，我们构建了EAV-Bench——一个覆盖四个能力轴、九个子任务和十一个维度的领域专用检索基准，并提出RSE（推理-快照多嵌入）方法。RSE在t时刻读取快照嵌入……

    arXiv:2612.39830v1 Announce Type: cross  Abstract: E-commerce advertising videos are organized around a selling intent rather than an event narrative, and their retrieval calls for cross-modal judgments at multiple granularities. This poses two challenges for multimodal representation learning. The first is a domain gap: the domain semantics and task forms of e-commerce ad retrieval extend beyond the coverage of general-purpose video representations. The second is a mismatch between hierarchical ad understanding and flat representation: understanding progresses from product evidence through content structure and commercial claim to an overall message, whereas existing embedders, including reasoning-augmented ones, supervise only the final global vector. To address both, we construct EAV-Bench, a domain-specific retrieval benchmark spanning four capability axes, nine sub-tasks and eleven dimensions, and propose RSE (Reasoning-Snapshot Multi-Embedding). RSE reads snapshot embeddings at t
    
[^16]: 从静态压缩到查询自适应表示的高效视觉文档检索

    From Static Compression to Query-Adaptive Representation for Efficient Visual Document Retrieval

    [https://arxiv.org/abs/2612.39255](https://arxiv.org/abs/2612.39255)

    该论文提出了无需训练的查询条件重建（QCR）框架，通过在索引阶段保留紧凑的可重建变化、在检索阶段动态生成查询特定的页面表示，解决了静态压缩与查询相关检索之间的根本不匹配问题，兼顾了多向量检索的精度与内存计算效率。

    

    视觉文档检索旨在从长篇且视觉内容丰富的文档中高效地识别与查询相关的细粒度证据。多向量检索模型能够通过细粒度的后期交互有效地定位此类证据，但为每页存储和匹配数百个向量会产生巨大的内存和计算成本。现有的压缩方法通过剪枝或合并来减少这种开销，但由此产生的页面表示通常在离线索引阶段就已固定，并被所有后续查询重复使用。这导致查询无关的压缩与查询相关的检索之间存在根本性的不匹配，因为不同的查询可能依赖于同一页面的不同语义方面。我们提出了查询条件重建（QCR），这是一个无需训练的框架，它在索引阶段保留紧凑的可重建变化，并在检索时实例化特定于查询的页面表示。

    arXiv:2612.39255v1 Announce Type: cross  Abstract: Visual document retrieval aims to efficiently identify fine-grained query-relevant evidence from long and visually rich documents. Multi-vector retrieval models are effective at localizing such evidence through fine-grained late interaction, but storing and matching hundreds of vectors per page incurs substantial memory and computation costs. Existing compression methods reduce this overhead through pruning or merging, yet the resulting page representations are typically fixed during offline indexing and reused for all future queries. This creates a fundamental mismatch between query-agnostic compression and query-dependent retrieval, since different queries may rely on different semantic aspects of the same page. We propose \textbf{Query-Conditioned Reconstruction (QCR)}, a training-free framework that preserves compact reconstructable variation during indexing and instantiates query-specific page representations at retrieval time. QC
    
[^17]: UniMixer-V2：推荐系统中特征交互与序列建模的协同扩展

    UniMixer-V2: Co-Scaling Feature Interaction and Sequence Modeling in Recommenders

    [https://arxiv.org/abs/2612.34300](https://arxiv.org/abs/2612.34300)

    提出UniMixer-V2，通过归一化混合框架在单一模块内实现特征交互与序列建模的协同扩展，并通过共享用户侧计算提升推荐排序效率。

    

    推荐系统中的排序模型长期以来沿着两个主要方向发展：特征交互和序列建模。然而，这两者在很大程度上是独立发展的。这种分离使得二者的联合优化变得困难：特征交互模块无法直接感知序列建模的过程，而前置的序列建模模块又可能与后续的特征交互不对齐，从而阻碍了序列行为与非序列特征的协同扩展。在这项工作中，我们利用 UniMixer 统一理论框架的优势，提出了 UniMixer-V2，其包含三个部分：一个归一化的 UniMixer（nUniMixer）框架，用于放宽对全局和局部混合矩阵的约束；一个 nUniMixer-Seq 架构，用于在单一模块内实现特征交互与序列建模的协同扩展；以及一个 UI-nUniMixer-Seq 架构，用于共享用户侧的计算。

    arXiv:2612.34300v1 Announce Type: new  Abstract: Ranking models in recommender systems have long been developed along two major directions: feature interaction and sequence modeling. However, they have largely developed independently. This separation makes their joint optimization difficult. The feature interaction module cannot directly perceive the sequence modeling process. Meanwhile, the preceding sequence modeling module may not align with the subsequent feature interactions, which hinders the co-scaling of sequential behaviors and non-sequential features. In this work, using the advantages of UniMixer's unified theoretical framework, we propose UniMixer-V2, which includes a normalized UniMixer (nUniMixer) framework to relax the constraints on the global and local mixing matrices, an nUniMixer-Seq architecture to achieve the co-scaling of feature interaction and sequence modeling within a single module, and a UI-nUniMixer-Seq architecture to share the user-side computation. UniMix
    
[^18]: 增强生成式推荐中的转移模式记忆与泛化能力

    Enhancing Transition Pattern Memorization and Generalization in Generative Recommendation

    [https://arxiv.org/abs/2612.21865](https://arxiv.org/abs/2612.21865)

    提出TMGRec框架，通过文本软token编码全局语义兴趣、以最近交互物品的SIDs作为条件前缀增强转移记忆，并引入协同检索增强生成模块CRAG，从而在生成式推荐中同时提升转移模式的记忆与泛化能力。

    

    基于语义ID（SIDs）的自回归生成式推荐（AGR）通过共享token促进知识共享与泛化，但由于物品区分度较弱，可能阻碍对转移模式的记忆。与此同时，大多数推荐都涉及未见过的转移，而模型对这类转移的预测准确性远低于已见过的转移，因此泛化能力对整体性能至关重要。为此，我们提出TMGRec，由TMGRec-B和一个协同检索增强生成模块CRAG组成。在TMGRec-B中，我们使用文本软token对用户历史进行编码，并通过基于查询的聚合和语义对比学习，将其浓缩为一个可泛化的全局语义兴趣。在该兴趣的引导下，解码器以最近交互物品的SIDs作为条件前缀来建模局部协同转移，从而增强记忆能力。此外，CRAG将每个训练样本的语义兴趣、目标……（摘要原文在此处截断）

    arXiv:2612.21865v1 Announce Type: new  Abstract: Autoregressive generative recommendation (AGR) based on semantic IDs (SIDs) promotes knowledge sharing and generalization via shared tokens but may hinder transition pattern memorization due to weaker item distinctions. Meanwhile, most recommendations involve unseen transitions, which models predict far less accurately than seen ones, making generalization crucial to overall performance. To this end, we propose TMGRec, comprising TMGRec-B and a collaborative retrieval-augmented generation module CRAG. In TMGRec-B, we encode user histories with textual soft tokens and condense them into a generalizable global semantic interest driven by query-based aggregation and semantic contrastive learning. Guided by this interest, the decoder models local collaborative transitions using the SIDs of recently interacted items as its conditional prefix to enhance memorization. Furthermore, CRAG organizes each training sample's semantic interest, target 
    
[^19]: 基于大语言模型的多智能体系统中的取证定位

    Forensic Localization in LLM Multi-Agent Systems

    [https://arxiv.org/abs/2612.09438](https://arxiv.org/abs/2612.09438)

    该论文提出了LLM多智能体系统中的三级取证定位任务，通过追溯错误的工具调用以定位被入侵的源智能体、被利用的模块及携带恶意载荷的确切单元，并构建了首个取证定位基准MAFL-Bench。

    

    基于大语言模型的多智能体系统通过角色专门化和智能体间通信扩展了单个智能体的能力，但这也扩大了攻击面：攻击者可以入侵某个智能体中可被外部写入的模块，恶意载荷可能经过多跳通信传播，最终导致某个下游智能体调用攻击者选定的工具。现有的针对此类攻击的防御手段往往会被更强的或自适应的攻击所绕过，这促使我们需要一种互补的取证能力，即能够将错误的工具调用追溯至其根本原因。我们将该任务形式化为三级取证定位，目标是联合识别攻击者入侵的源智能体、该智能体中被利用的具体模块，以及该模块内携带恶意载荷的确切单元。为实现系统性评估，我们构建了MAFL-Bench，这是首个面向基于大语言模型的多智能体系统的取证定位基准。

    arXiv:2612.09438v1 Announce Type: cross  Abstract: LLM-based multi-agent systems extend single agents with role specialization and inter-agent communication, but they also expand the attack surface: an attacker can compromise an externally writable module of one agent, and the malicious payload may propagate across communication hops before some downstream agent invokes an attacker-chosen tool. Existing defenses against such attacks can often be circumvented by stronger or adaptive attacks, which motivates a complementary forensic capability that traces an incorrect tool invocation back to its root cause. We formulate this task as three-level forensic localization, where the goal is to jointly identify the source agent that the attacker compromises, the specific module of this agent that is exploited, and the exact units inside this module carrying the malicious payload. To enable systematic evaluation, we construct MAFL-Bench, the first forensic localization benchmark for LLM-based mu
    
[^20]: PAT：面向生成式推荐的流行度感知标记化

    PAT: Popularity-Aware Tokenization for Generative Recommendation

    [https://arxiv.org/abs/2612.08742](https://arxiv.org/abs/2612.08742)

    本文提出流行度感知标记化（PAT），通过在标记器训练中引入可微分的流行度加权标记熵正则化项，从源头缓解生成式推荐中的流行度偏差问题。

    

    尽管基于逐标记自回归生成的生成式推荐方法非常有效，我们发现它存在严重的流行度偏差，将不成比例的曝光集中在热门物品上。通过系统的实证分析，我们确定上游的标记级流行度偏差是一个关键的根本原因：标准的频率无关量化将热门物品映射到一个狭窄的语义标记子集上，而这些标记的主导地位会在下游生成过程中被进一步放大。为了从源头上解决这一问题，我们提出了流行度感知标记化（PAT），这是一个与骨干模型无关的框架，能够在标记器训练过程中促进更高的流行度加权标记熵。由于在小型批次训练中，基于离散分配的全局标记熵是不可微分的，PAT引入了一个可微分的替代正则化项，通过指数移动平均来跟踪历史标记流行度，并引导局部sof……

    arXiv:2612.08742v1 Announce Type: new  Abstract: Despite the effectiveness of generative recommendation via token-wise autoregressive generation, we find that it suffers from severe popularity bias, concentrating disproportionate exposure on popular items. Through systematic empirical analysis, we identify upstream token-level popularity bias as a key root cause: standard frequency-agnostic quantization maps popular items onto a narrow subset of semantic tokens, and the dominance of these tokens is further amplified during downstream generation.   To address this issue at its source, we propose Popularity-Aware Tokenization (PAT), a backbone-agnostic framework that promotes higher popularity-weighted token entropy during tokenizer training. Because global token entropy over discrete assignments is non-differentiable in mini-batch training, PAT introduces a differentiable surrogate regularizer that tracks historical token popularity via an exponential moving average and guides local sof
    
[^21]: 面向内存受限稠密检索的比特感知缩放定律

    Bit-Aware Scaling Laws for Memory-Bounded Dense Retrieval

    [https://arxiv.org/abs/2612.05551](https://arxiv.org/abs/2612.05551)

    该论文提出了一个比特感知的缩放定律框架，联合建模嵌入维度、量化精度、模型规模、语料规模与内存预算，发现检索损失可分解为有效表示容量与不可消除的低比特失真底线，从而指导在固定内存预算下如何在维度与精度之间做出最优权衡。

    

    稠密检索系统将文档编码为固定维度的向量表示，这使得检索十分有效，但在网络规模下代价高昂。近期关于缩放定律的研究表明，检索质量随嵌入维度的增加可以预测地提升，然而实际部署的检索系统所受的约束不仅来自维度，还来自用于存储和搜索每个向量所占用的字节数。本文为内存受限的稠密检索建立了一个比特感知的缩放框架。我们联合建模嵌入维度、量化精度、模型规模、语料库规模和索引预算，并探讨系统应当将固定的内存预算用于增加维度还是提高精度。在多个模型家族、量化方案和检索设置上，我们发现检索损失最好通过将其分解为“有效表示容量”与“不可消除的低比特失真底线”来解释。该分解能够预测高维度低精度嵌入在何种情况下优于……（原文摘要在此处截断）

    arXiv:2612.05551v1 Announce Type: new  Abstract: Dense retrieval systems encode files into fixed-dimensional embeddings, making retrieval effective but expensive at web scale. Recent scaling-law work has shown that retrieval quality improves predictably with embedding dimension, yet deployed retrieval systems are constrained not by dimension alone but by the number of bytes used to store and search each vector. This paper develops a bit-aware scaling framework for memory-bounded dense retrieval. We jointly model embedding dimension, quantization precision, model size, corpus size, and index budget, and ask whether a system should spend a fixed memory budget on more dimensions or more precision. Across model families, quantization schemes, and retrieval settings, we find that retrieval loss is best explained by a decomposition into effective representation capacity and an irreducible low-bit distortion floor. This decomposition predicts when high-dimensional low-precision embeddings out
    
[^22]: OneQuery：面向多语言电商查询理解的统一序列到结构生成

    OneQuery: Unified Sequence-to-Structure Generation for Multilingual E-commerce Query Understanding

    [https://arxiv.org/abs/2611.33653](https://arxiv.org/abs/2611.33653)

    本文提出基于电商领域大语言模型的统一生成框架 OneQuery，将语言识别、拼写纠错、翻译和查询打标四个子任务重构为受预定义模式约束的序列到结构自回归生成过程，并配合三阶段渐进式训练与多任务强化学习对齐，解决了传统查询理解系统误差累积和维护成本高的问题。

    

    多语言电商搜索需要强大的查询理解能力，以将语言模式多样的跨语言用户查询转换为标准化的语义表示，从而支持检索与排序。然而，传统查询理解系统存在误差累积、子任务独立优化而忽略其相互关联性、以及维护成本高等问题。为解决这些问题，本文提出了 OneQuery，一个基于电商领域专用大语言模型的多语言查询理解统一生成框架。该框架将语言识别、拼写纠错、翻译和查询打标四个子任务重新建模为由预定义模式约束的统一序列到结构自回归生成过程，并设计了包含多任务强化学习对齐的三阶段渐进式训练流程。OneQuery 相比基线方法展现出一致的提升……

    arXiv:2611.33653v1 Announce Type: new  Abstract: Multilingual e-commerce search requires robust query understanding to convert cross-lingual user queries with varied linguistic patterns into standardized semantic representations that support retrieval and ranking. However, traditional Query Understanding systems suffer from error accumulation, separately optimized subtasks that ignore their mutual correlations, and high maintenance costs. To address these issues, this paper proposes OneQuery, a unified generative framework for multilingual query understanding based on domain-specific large language models in e-commerce. We reformulate four subtasks, namely Language Recognition, Spelling Correction, Translation, and Query Tagging, into a unified Sequenceto-Structure autoregressive generation process constrained by predefined schemas, and design a three-stage progressive training pipeline with multi-task reinforcement learning alignment. OneQuery demonstrates consistent gains over baseli
    
[^23]: 文献中生物信息学软件命名实体的自动识别

    Automatic bioinformatic software named entity recognition from literature

    [https://arxiv.org/abs/2608.19201](https://arxiv.org/abs/2608.19201)

    本文提出了SNAIL，一种混合命名实体识别框架，通过结合词汇和语义策略自动识别生物医学文献中的软件和数据库名称，解决了生物信息学资源目录不完整的问题。

    

    arXiv:2608.19201v1 公告类型：交叉 摘要：生物信息学软件和数据库是现代生命科学研究的重要组成部分，然而它们在科学文献中的提及往往不一致，难以大规模系统识别。缺乏全面且最新的生物信息学资源目录阻碍了自动化生物医学知识提取和简化数据分析的努力。在此，我们提出了SNAIL，一种混合命名实体识别框架，旨在自动从生物医学文本中识别生物信息学软件和数据库（SW/DB）名称。SNAIL整合了互补的词汇和语义建模策略。词汇组件捕获SW/DB名称特有的正字法模式和上下文线索，而语义组件利用基于Transformer的语言模型（如SciBERT）生成的上下文嵌入，并结合显式令牌掩蔽策略以增强实体聚焦表示。

    arXiv:2608.19201v1 Announce Type: cross  Abstract: Bioinformatics software and databases are essential components of modern life science research, yet their mentions in the scientific literature are often inconsistent and difficult to systematically identify at scale. The lack of a comprehensive and up-to-date catalog of bioinformatics resources hinders efforts toward automated biomedical knowledge extraction and streamlined data analysis. Here we present SNAIL, a hybrid named entity recognition framework designed to automatically identify bioinformatics software and database (SW/DB) names from biomedical texts. SNAIL integrates complementary lexical and semantic modeling strategies. The lexical component captures orthographic patterns and contextual cues characteristic of SW/DB names, while the semantic component leverages contextual embeddings generated by transformer-based language models such as SciBERT, combined with an explicit token-masking strategy to enhance entity-focused rep
    
[^24]: HANCLIP：双曲角否定视觉-语言模型家族

    HANCLIP: A Family of Hyperbolic Angular Negation Vision Language Models

    [https://arxiv.org/abs/2606.23843](https://arxiv.org/abs/2606.23843)

    HANCLIP通过结合双曲对比目标与角度三元组损失的几何感知框架，仅用2万图像-文本四元组训练，就在提升视觉-语言模型否定敏感性的同时避免了灾难性遗忘，保持了预训练嵌入空间结构和零样本通用能力。

    

    视觉-语言模型（VLM）实现了强大的跨模态对齐，但在处理否定时仍然脆弱，往往依赖浅层的词汇关联而非组合性推理。在否定特定数据上进行微调也可能通过灾难性遗忘损害其通用能力。我们提出HANCLIP（双曲、角度与否定），这是一个几何感知框架，能够在保持预训练联合嵌入空间结构的同时提升否定敏感性。HANCLIP将双曲对比目标——用于建模层次关系和语义不对称性——与角度三元组损失相结合，将否定描述与其肯定描述分离开来。仅使用20,000个图像-文本四元组，HANCLIP在NegBench基准测试中持续提升CLIP、LongCLIP和SmartCLIP骨干网络的性能，同时保持或改善零样本分类和图像-文本检索能力。

    arXiv:2606.23843v2 Announce Type: replace-cross  Abstract: Vision-language models (VLMs) achieve strong cross-modal alignment but remain brittle to negation, often relying on shallow word associations rather than compositional reasoning. Fine-tuning on negation-specific data can also compromise their general purpose capabilities through catastrophic forgetting. We introduce HANCLIP (Hyperbolic, Angular, and Negation), a geometry-aware framework that improves negation sensitivity while preserving the structure of the pretrained joint embedding space. HANCLIP combines a hyperbolic contrastive objective, which models hierarchical relations and semantic asymmetries, with an angular triplet loss that separates negated descriptions from their affirmative counterparts. Using only 20,000 image-text quadruplets, HANCLIP consistently improves performance across CLIP, LongCLIP, and SmartCLIP backbones on the NegBench benchmark, while maintaining or improving zero-shot classification and image-tex
    
[^25]: 扩展的陷阱：揭示并缓解基于Transformer的推荐系统扩展中流行度偏差的放大

    The Pitfall of Scaling Up: Uncovering and Mitigating Popularity Bias Amplification in Scaling Transformer-based Recommenders

    [https://arxiv.org/abs/2606.21911](https://arxiv.org/abs/2606.21911)

    本文发现增大基于Transformer的推荐模型规模会放大流行度偏差，其根源在于模型加深时注意力聚合与前馈投影协同引发预测的谱坍缩，并据此提出了缓解方案以实现可持续的模型扩展。

    

    我们在扩展基于Transformer的序列推荐系统中发现了一个关键陷阱：虽然增大模型规模可以提升推荐准确率，但同时也会放大流行度偏差。这种偏差驱使系统过度推荐热门商品而牺牲冷门商品，不仅损害了公平性，还通过加剧马太效应和过滤气泡而恶化整个推荐生态系统。因此，这种偏差放大成为可持续模型扩展的根本障碍。通过全面的理论与实证分析，我们揭示了这种放大的根本原因。研究结果表明，随着模型深度的增加，Transformer架构的两个核心组件——注意力聚合和前馈投影——会协同导致模型预测中出现严重的谱坍缩，这直接转化为流行度偏差的放大。为解决这一挑战……

    arXiv:2606.21911v2 Announce Type: replace-cross  Abstract: We identify a critical pitfall in scaling transformer-based sequential recommenders: while increasing model size improves recommendation accuracy, it simultaneously amplifies popularity bias. This bias drives systems to over-recommend popular items at the expense of niche ones, which not only undermines fairness but also degrades the broader ecosystem by reinforcing the Matthew effect and filter bubbles. Consequently, this bias amplification emerges as a fundamental obstacle to sustainable model scaling.   Through comprehensive theoretical and empirical analyses, we uncover the root cause of this amplification. Our findings reveal that as model depth increases, the two core components of the transformer architecture, i.e., attention aggregation and feed-forward projections, synergistically induce severe spectral collapse in model predictions, which directly translates to the amplification of popularity bias. To address this cha
    
[^26]: 基于大语言模型融合与对齐增强的尾部物品序列推荐

    Fusion and Alignment Enhancement with Large Language Models for Tail-item Sequential Recommendation

    [https://arxiv.org/abs/2604.03688](https://arxiv.org/abs/2604.03688)

    本文提出了一种融合与对齐增强框架，利用大语言模型有效融合协同信号与语义知识，并解决ID嵌入空间与大语言模型嵌入空间的结构不一致问题，从而提升尾部物品序列推荐的准确性。

    

    序列推荐通过从用户的历史交互序列中学习用户偏好，并提供个性化推荐。在现实场景中，大多数物品的交互十分稀疏，这被称为尾部物品问题。该问题限制了模型准确捕捉物品转移模式的能力。为解决这一问题，大语言模型通过捕捉物品之间的语义关系提供了一种有前景的解决方案。尽管先前已有工作利用大语言模型衍生的嵌入来丰富尾部物品的表示，但它们仍存在以下局限：1）难以有效融合协同信号与语义知识，导致物品嵌入质量欠佳；2）现有方法忽略了ID嵌入空间与大语言模型嵌入空间之间的结构不一致性，导致信号冲突，降低了推荐准确率。在本工作中，我们提出了一个融合与对齐增强框架（摘要原文在此处截断）。

    arXiv:2604.03688v2 Announce Type: replace-cross  Abstract: Sequential Recommendation (SR) learns user preferences from their historical interaction sequences and provides personalized suggestions. In real-world scenarios, most items exhibit sparse interactions, known as the tail-item problem. This issue limits the model's ability to accurately capture item transition patterns. To tackle this, large language models (LLMs) offer a promising solution by capturing semantic relationships between items. Despite previous efforts to leverage LLM-derived embeddings for enriching tail items, they still face the following limitations: 1) They struggle to effectively fuse collaborative signals with semantic knowledge, leading to suboptimal item embedding quality. 2) Existing methods overlook the structural inconsistency between the ID and LLM embedding spaces, causing conflicting signals that degrade recommendation accuracy. In this work, we propose a Fusion and Alignment Enhancement framework wit
    
[^27]: MLLMRec-R1：激励大语言模型在多模态序列推荐中的推理能力

    MLLMRec-R1: Incentivizing Reasoning Capability in Large Language Models for Multimodal Sequential Recommendation

    [https://arxiv.org/abs/2603.06243](https://arxiv.org/abs/2603.06243)

    该论文提出MLLMRec-R1，针对将GRPO应用于多模态序列推荐时视觉词元导致的采样成本过高以及思维链监督的奖励膨胀两大难题，提出激励多模态大语言模型推理能力的方法。

    

    群组相对策略优化（GRPO）已成为提升大语言模型（LLM）推理能力与偏好对齐的标准后训练范式，近来在基于LLM的推荐系统中也展现出强大效果。然而，将基于GRPO的推理流程扩展到使用多模态大语言模型（MLLM）的多模态序列推荐（MSR）面临根本性障碍。首先，MSR需要同时对历史交互和多个候选物品的视觉内容进行联合编码，导致视觉词元主导输入，使基于群组的采样（rollout）成本随历史长度和候选集规模增长，令基于GRPO的训练成本高得难以承受。其次，现有的思维链（CoT）监督在推荐场景中存在奖励膨胀问题，即更高的训练奖励并不能可靠地转化为排序性能的提升，并可能诱发……（原文摘要在此截断）

    arXiv:2603.06243v2 Announce Type: replace  Abstract: Group relative policy optimization (GRPO) has become a standard post-training paradigm for improving reasoning and preference alignment in large language models (LLMs), and has recently shown strong effectiveness in LLM-based recommender systems. However, extending GRPO-based reasoning pipelines to multimodal sequential recommendation (MSR) with multimodal large language models (MLLMs) faces fundamental obstacles. First, MSR requires jointly encoding visual content for both historical interactions and multiple candidate items, causing visual tokens to dominate the input and making the cost of group-based rollout scale with history length and candidate set size, which renders GRPO-based training prohibitively expensive. Second, existing Chain-of-Thought (CoT) supervision suffers from reward inflation in recommendation scenarios, where higher training rewards do not reliably translate into improved ranking performance and may induce sh
    
[^28]: 面向生成式推荐的Trie感知Transformer

    Trie-Aware Transformers for Generative Recommendation

    [https://arxiv.org/abs/2602.21677](https://arxiv.org/abs/2602.21677)

    TrieRec通过引入Trie感知的位置编码为Transformer注入结构归纳偏置，使生成式推荐模型能够利用物品层次化token所构成的前缀树拓扑结构，克服了传统方法将物品token扁平化为线性序列的局限。

    

    生成式推荐（GR）通过将下一物品预测视为token级别的生成任务而非基于评分的排序，与生成式AI的最新进展相契合。大多数生成式推荐方法采用两阶段流程：一是物品分词，将每个物品映射为离散的、层次化组织的token序列；二是自回归生成，基于用户交互历史的token来预测下一个物品的token。尽管层次化分词会在物品之上构建出一棵前缀树，但使用传统Transformer的标准自回归建模通常将物品token扁平化为线性序列，从而忽视了底层的拓扑结构。为解决这一问题，我们提出了TrieRec，一种感知前缀树的生成式推荐方法，它通过两种位置编码为Transformer注入结构归纳偏置。首先，一种Trie感知的绝对位置编码聚合了token的（节点……（摘要至此被截断）

    arXiv:2602.21677v2 Announce Type: replace-cross  Abstract: Generative recommendation (GR) aligns with advances in generative AI by casting next-item prediction as token-level generation rather than score-based ranking. Most GR methods adopt a two-stage pipeline: (i) \textit{item tokenization}, which maps each item to a sequence of discrete, hierarchically-organized tokens; and (ii) \textit{autoregressive generation}, which predicts the next item's tokens conditioned on the tokens of user's interaction history. Although hierarchical tokenization induces a prefix tree (trie) over items, standard autoregressive modeling with conventional Transformers often flattens item tokens into a linear stream and overlooks the underlying topology. To address this, we propose TrieRec, a trie-aware generative recommendation method that augments Transformers with structural inductive biases via two positional encodings. First, a \textit{trie-aware absolute positional encoding} aggregates a token's (node
    
[^29]: 大型排序模型中语义词元胜过ID：从缩放定律的视角看

    Semantic Tokens Beat IDs in Large Ranking Models: A Scaling Law Perspective

    [https://arxiv.org/abs/2601.22694](https://arxiv.org/abs/2601.22694)

    论文提出TRM框架，从缩放定律视角证明语义词元比物品/查询ID具有更大的扩展潜力，在稀疏存储减少72%的同时AUC提升0.85%，且随模型容量增大持续超越现有最先进模型。

    

    近期关于扩展排序模型的研究已经为推荐系统和搜索引擎带来了显著提升。然而，大多数大规模排序系统依赖于物品和查询ID，即每个物品或查询都被视为一个独立的类别符号，并映射到一个可学习的嵌入。随着物品和查询的快速出现与消失，这些嵌入变得难以训练和维护。这种不稳定性阻碍了神经网络参数的有效学习，并限制了排序模型的可扩展性。在本文中，我们证明了语义词元相比物品和查询ID具有更大的扩展潜力。我们提出的框架TRM改进了词元的生成与应用流程，在稀疏存储减少72%的同时实现了0.85%的AUC提升。大量实验进一步表明，随着模型容量的扩展，TRM始终优于当前最先进的模型。最后，TRM已经……

    arXiv:2601.22694v2 Announce Type: replace  Abstract: Recent studies on scaling up ranking models have achieved substantial improvement for recommendation systems and search engines. However, most large-scale ranking systems rely on item and query IDs, where each item or query is treated as an independent categorical symbol and mapped to a learned embedding. As items and queries rapidly appear and disappear, these embeddings become difficult to train and maintain. This instability impedes effective learning of neural network parameters and limits the scalability of ranking models. In this paper, we show that semantic tokens possess greater scaling potential compared to item and query IDs. Our proposed framework TRM improves the token generation and application pipeline, leading to a 72% reduction in sparse storage while achieving a 0.85% increase in AUC. Extensive experiments further show that TRM consistently outperforms state-of-the-art models as model capacity scales.Finally, TRM has
    
[^30]: 基于扩散模型的推荐系统中效率与效果的权衡研究

    On Efficiency-Effectiveness Trade-off of Diffusion-based Recommenders

    [https://arxiv.org/abs/2510.17245](https://arxiv.org/abs/2510.17245)

    TA-Rec通过两阶段框架解决基于扩散模型的推荐系统中效率与效果的权衡问题：预训练阶段利用时间一致性正则化平滑去噪函数实现一步生成以提升效率，微调阶段对齐用户偏好以缓解轨迹偏差并保证推荐效果。

    

    扩散模型已成为生成式序列推荐的一种强大范式，它通常在用户交互历史的引导下，通过多步去噪过程生成下一个待推荐的物品。然而，多步过程依赖于离散近似，引入了离散化误差，从而在计算效率与推荐效果之间产生了权衡。为解决这一权衡问题，我们提出了TA-Rec，这是一个两阶段框架，通过在预训练阶段平滑去噪函数来实现一步生成，同时在微调阶段通过与用户偏好对齐来缓解轨迹偏差。具体而言，为了在不牺牲推荐性能的前提下提升效率，TA-Rec在预训练阶段使用时间一致性正则化（TCR）来训练去噪模型，强制相邻步骤之间的去噪结果保持一致性，从而平滑去噪函数。

    arXiv:2510.17245v4 Announce Type: replace  Abstract: Diffusion models have emerged as a powerful paradigm for generative sequential recommendation, which typically generate next items to recommend guided by user interaction histories with a multi-step denoising process. However, the multi-step process relies on discrete approximations, introducing discretization error that creates a trade-off between computational efficiency and recommendation effectiveness. To address this trade-off, we propose TA-Rec, a two-stage framework that achieves one-step generation by smoothing the denoising function during pretraining while alleviating trajectory deviation by aligning with user preferences during fine-tuning. Specifically, to improve the efficiency without sacrificing the recommendation performance, TA-Rec pretrains the denoising model with Temporal Consistency Regularization (TCR), enforcing the consistency between the denoising results across adjacent steps. Thus, we can smooth the denoisi
    
[^31]: 解决基于扩散模型的推荐中的缺失数据问题

    Addressing Missing Data Issue for Diffusion-based Recommendation

    [https://arxiv.org/abs/2505.12283](https://arxiv.org/abs/2505.12283)

    该论文提出了一种基于双侧汤普森采样的扩散模型（TDM），通过在引导信号中模拟额外缺失数据，使扩散模型能够以外推方式处理推荐场景中不可预测的缺失数据，并借助物品连续性和序列稳定性两个概率模型保持用户偏好演化。

    

    扩散模型在用户历史交互序列的引导下，在生成最匹配用户偏好的理想物品方面显示出巨大潜力。然而，观测序列中不可预测的缺失数据往往会损害引导信号的质量，导致物品生成效果欠佳。由于缺失数据在发生位置和内容上都存在不确定性，直接恢复这些数据是不切实际的，且可能引入额外的误差。为应对这一挑战，我们提出了一种新颖的双侧汤普森采样扩散模型（TDM），它在引导信号中模拟额外的缺失数据，使扩散模型能够通过外推来处理已有的缺失数据。为了在存在额外缺失数据的情况下仍能保持序列中用户偏好的演化，我们引入双侧汤普森采样，利用两个概率模型实现模拟，从物品连续性和序列稳定性两个维度挖掘用户偏好进行采样。

    arXiv:2505.12283v2 Announce Type: replace  Abstract: Diffusion models have shown significant potential in generating oracle items that best match user preference with guidance from user historical interaction sequences. However, the quality of guidance is often compromised by unpredictable missing data in observed sequence, leading to suboptimal item generation. Since missing data is uncertain in both occurrence and content, recovering it is impractical and may introduce additional errors. To tackle this challenge, we propose a novel dual-side Thompson sampling-based Diffusion Model (TDM), which simulates extra missing data in the guidance signals and allows diffusion models to handle existing missing data through extrapolation. To preserve user preference evolution in sequences despite extra missing data, we introduce Dual-side Thompson Sampling to implement simulation with two probability models, sampling by exploiting user preference from both item continuity and sequence stability.
    
[^32]: CARROT：面向RAG的学习型成本约束检索优化系统

    CARROT: A Learned Cost-Constrained Retrieval Optimization System for RAG

    [https://arxiv.org/abs/2411.00744](https://arxiv.org/abs/2411.00744)

    该论文提出CARROT系统，将检索优化建模为成本约束问题并采用蒙特卡洛树搜索方法，解决了现有RAG系统中块独立检索、效用非单调以及检索策略无法适应查询特点的三大挑战。

    

    大语言模型（LLM）在生成和推理任务中展现出令人印象深刻的能力，但在处理最新知识方面存在困难，导致不准确或幻觉。检索增强生成（RAG）通过检索外部知识并将其融入输入提示中缓解了这一问题。特别是，由于LLM的上下文窗口限制和长上下文幻觉，通常只检索最相关的“块”。然而，当前的RAG系统面临三个关键挑战：（1）块通常是独立检索的，没有考虑它们之间的关系，例如冗余和排序；（2）块的效用是非单调的，因为添加更多块可能会降低质量；（3）检索策略无法适应不同查询的独特特征。为了克服这些挑战，我们设计了一个面向RAG的成本约束检索优化框架。我们采用蒙特卡洛树搜索……

    arXiv:2411.00744v3 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) have demonstrated impressive ability in generation and reasoning tasks but struggle with handling up-to-date knowledge, leading to inaccuracies or hallucinations. Retrieval-Augmented Generation (RAG) mitigates this by retrieving and incorporating external knowledge into input prompts. In particular, due to LLMs' context window limitations and long-context hallucinations, only the most relevant "chunks" are retrieved. However, current RAG systems face three key challenges: (1) chunks are often retrieved independently without considering their relationships, such as redundancy and ordering; (2) the utility of chunks is non-monotonic, as adding more chunks can degrade quality; and (3) retrieval strategies fail to adapt to the unique characteristics of different queries. To overcome these challenges, we design a cost-constrained retrieval optimization framework for RAG. We adopt a Monte Carlo Tree Searc
    
[^33]: 一种针对含并列排名的加权相关度指数

    A Weighted Correlation Index for Rankings with Ties

    [https://arxiv.org/abs/1404.3325](https://arxiv.org/abs/1404.3325)

    本文提出了一种自然扩展的加权 Kendall's τ 相关性度量方法，能够在存在大量并列评分的情况下考虑排名权重，解决了网页图和社交图中比较中心性评分（如入度）时传统相关度指标失效的问题。

    

    理解同一组项目的两个不同评分之间的相关性是信息检索领域的一个常见问题，而量化这种相关性最常用的统计量是 Kendall's τ。然而，标准定义未能捕捉到这样一个事实：排名靠前的项目之间的不一致比排名靠后的项目之间的不一致更为重要。最近，一种基于平均精度的新的相关性度量方法被提出以解决这一问题，但与文献中的许多替代方案一样，它假设评分中不存在并列情况。在许多应用场景中，这是一个重大缺陷，尤其是在比较大规模图上的中心性评分时，因为显而易见的基线指标——入度——在网页图和社交图中存在大量的并列值。我们提出以一种自然的方式扩展 Kendall 的定义，使其在存在并列的情况下能够考虑权重。我们证明了若干有意义的……

    arXiv:1404.3325v4 Announce Type: replace-cross  Abstract: Understanding the correlation between two different scores for the same set of items is a common problem in information retrieval, and the most commonly used statistics that quantifies this correlation is Kendall's $\tau$. However, the standard definition fails to capture that discordances between items with high rank are more important than those between items with low rank. Recently, a new measure of correlation based on average precision has been proposed to solve this problem, but like many alternative proposals in the literature it assumes that there are no ties in the scores. This is a major deficiency in a number of contexts, and in particular when comparing centrality scores on large graphs, as the obvious baseline, indegree, has a very large number of ties in web and social graphs. We propose to extend Kendall's definition in a natural way to take into account weights in the presence of ties. We prove a number of intere
    

