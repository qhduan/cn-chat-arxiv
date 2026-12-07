# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [LLM-Enhanced Multi-Hypergraph Diffusion Network for API Recommendation](https://arxiv.org/abs/2612.07840) | LeadRec提出了一种LLM增强的多超图扩散网络，通过向量量化表示生成模块弥合LLM输出与推荐输入间的语义鸿沟，并利用多视图对比超图卷积联合建模API间的可替代与互补高阶关系，同时抑制消息传递中的噪声累积，从而提升API推荐准确性。 |
| [^2] | [Beyond Query Resampling: Reference-Pool Intervals for System Differences under LLM Relevance Judgments](https://arxiv.org/abs/2612.07802) | 该论文提出一种“参考池区间”方法，通过同时重采样查询并从独立的参考池中抽取LLM裁判层，显著提升了对系统差异估计的覆盖率（预设测试0.98–0.99，事后分析0.92–0.97），突破了传统仅重采样查询、裁判固定的局限。 |
| [^3] | [BAD: Backtracking Autoregressive Decoding in Generative Recommendation](https://arxiv.org/abs/2612.07775) | 提出BAD方法，在生成式推荐的自回归解码中引入回溯机制，克服错误token导致的不可逆分支陷阱，解决回溯概率估计困难与试错模拟延迟过高两大挑战。 |
| [^4] | [Vision-Language Identity Reranking for Text-to-Image Person Retrieval](https://arxiv.org/abs/2612.07762) | 提出VLIR方法，在单个视觉-语言模型中联合学习跨模态匹配与模态内身份关联，通过身份条件池化将同一行人多个视角图像的得分相互传播，从而显著提升文本到图像行人检索的性能。 |
| [^5] | [Familiarity-Aware Score Adjustment for Recommendation: An Empirical Study Across Five Tasks](https://arxiv.org/abs/2612.07549) | 本文提出对“熟悉”与“陌生”候选进行显式的熟悉度感知分数调整，在五项推荐任务上实证证明该方法能稳定提升NDCG（平均相对提升0.9%–30.7%），并揭示独立打分器的收益因任务和模型而异——共享编码器配合历史感知输出层可用约四分之一的参数达到相当效果。 |
| [^6] | [EdgeVDB: A 324 KB Vector Database for Sub-Millisecond On-Device RAG](https://arxiv.org/abs/2612.07423) | EdgeVDB是一个仅324 KB的开源嵌入式向量数据库，集成了向量检索、词法排序、实体图和设备间复制等多种功能，能在Android设备上以亚毫秒级延迟实现0.99以上的高召回率检索，为端侧RAG提供了比现有方案快1.7至2.3倍的检索层。 |
| [^7] | [Interpretable Exercise Recommendation through Stochastic Control](https://arxiv.org/abs/2612.07250) | 该论文提出了一个基于部分可观测马尔可夫决策过程与项目反应理论的可解释个性化练习推荐框架，结合蒙特卡洛树搜索算法实现推荐，并能识别题库中的问题题目以辅助教师。 |
| [^8] | [ChunkingVDR: Bridging Page-Level and Token-Level Visual Document Retrieval with Structured Page Chunks](https://arxiv.org/abs/2612.07150) | ChunkingVDR提出了一种块级多向量视觉文档检索框架，通过轴向块金字塔划分、轻量级残差对齐适配器和双路线多尺度检索算法，在细粒度证据匹配与检索效率之间实现了平衡。 |
| [^9] | [EmojiCorpusAnalyzer (ECA): An Index and Retrieval Workbench for Emoji in Chinese Social-Media Corpora](https://arxiv.org/abs/2612.07075) | EmojiCorpusAnalyzer (ECA) 是一个本地工作台，能够对中文社交媒体语料库（如微博和小红书）中的 Unicode 及平台原生表情符号按精确形式、类别和码点跨度进行索引与检索，并通过验证脚本确保统计结果的可重现性。 |
| [^10] | [Reranking Misses the Bridge: Diagnosing Multi-Hop RAG Failures with Grounded-Bridge Reranking](https://arxiv.org/abs/2612.06892) | 多跳RAG中重排序失败的根源在于后续黄金段落与中间桥梁实体相关而与查询表面无关，本文提出无需训练的GBR方法，通过带引用的推理链在单次LLM调用中恢复桥梁实体并据此重排序，从而修复多跳检索失效问题。 |
| [^11] | [Persona-Conditioned Memory Construction for Long-Term Role-Playing Agents](https://arxiv.org/abs/2612.06745) | 该论文提出 DualMem 方法，将客观事实与角色人设条件化的洞察作为相互关联的记忆组件存储，并构建 RoleMemo 数据集用于评估长期角色扮演中的记忆构建能力，其通过监督微调与强化学习训练的 40 亿参数模型显著优于现有无人设条件化的零样本记忆框架。 |
| [^12] | [E4EL: CRF-Based Efficient Zero-Shot End-to-End Framework for E-Commerce Entity Linking](https://arxiv.org/abs/2612.06652) | 该论文提出了E4EL——一种基于CRF的轻量级端到端框架，能够高效实现电商场景下的零样本实体链接，同时克服了两阶段系统推理成本高和生成式模型无法处理新库存商品的局限。 |
| [^13] | [Ranking Beyond Retrieval: Bounded Personalization, LLM Reranking and Exact-Name Resolution for Enterprise MCP Tool Discovery](https://arxiv.org/abs/2612.06553) | 该论文在生产级MCP工具发现网关中提出三项检索后排序改进——有界个性化（将使用量提升限制在检索前20名且不超过最佳融合分数的6%）、LLM是/否谓词重排序器和精确名称解析，将工具发现的Hit@1从36%提升至74%。 |
| [^14] | [Chopper: A Merchant-Level Payment Transformer for Credit Card Fraud Detection](https://arxiv.org/abs/2612.06476) | 提出Chopper模型，通过在商户级支付序列上预训练Transformer，并引入排名分词机制（精确捕捉卡号等高基数身份属性的重复）和无泄漏的序列构建方法，从而更有效地检测信用卡欺诈。 |
| [^15] | [Evidential Graph Reasoning for LLM Factuality: A Belief-Function Fusion of Retrieved Triples](https://arxiv.org/abs/2612.06456) | 提出基于Dempster-Shafer证据理论的证据图推理方法，将检索到的证据结构化为知识图谱三元组，显式量化每个事实的支持与反驳证据并融合判定，使大语言模型的事实判断可检验、可解释，且在证据不足或冲突时能够弃权而不是强行给出结论。 |
| [^16] | [Granite Embedding Vision R2](https://arxiv.org/abs/2611.35217) | 该论文提出 7.48 亿参数的多语言视觉嵌入模型 granite-embedding-748m-vision-r2，无需 OCR 即可直接用文本查询检索文档页面图像，在单次前向传播中同时输出单向量与多向量嵌入，以更快的速度和更少的向量存储占据企业级视觉文档检索的速度-质量帕累托前沿。 |
| [^17] | [Local-to-Global Sentence-Level Graph Reranking for Scientific Synthesis](https://arxiv.org/abs/2608.30525) | 提出LoG-Reranker，一个局部到全局的句子级图重排序框架，通过句子级粒度建模并利用图结构捕捉科学候选间互补、上下文和对比关系，从而提升检索增强科学综述的信息覆盖与全面性。 |
| [^18] | [Spike Hijacking in Late-Interaction Retrieval](https://arxiv.org/abs/2604.05253) | 本研究揭示了MaxSim机制导致的梯度集中特性会降低长文档检索精度并带来安全漏洞，提出的“尖峰劫持”攻击仅需向无关页面注入少量由查询token嵌入平均值构成的向量，即可使ColQwen2.5的Hit@1从0.588暴跌至0.135，并对所有测试的多向量检索模型均有效。 |
| [^19] | [A Logical-Rule Autoencoder for Interpretable Recommendations](https://arxiv.org/abs/2604.04270) | 本文提出了一种设计上即具备可解释性的逻辑规则自编码器LIA，通过可学习的门控参数自动选择AND/OR逻辑运算符，并利用连接权重符号编码否定条件，从而从数据中发现人类可读的逻辑规则，实现透明可解释的协同过滤推荐。 |
| [^20] | [AutoDataset: A Lightweight System for Continuous Dataset Discovery and Search](https://arxiv.org/abs/2603.07271) | AutoDataset是一个轻量级自动化系统，通过持续监控arXiv论文并采用低开销的多阶段流水线（包括F1达0.94的轻量级分类器和句子级提取器），实现了数据集的实时发现与检索。 |
| [^21] | [Trie-Aware Transformers for Generative Recommendation](https://arxiv.org/abs/2602.21677) | TrieRec通过引入Trie感知的位置编码为Transformer注入结构归纳偏置，使生成式推荐模型能够利用物品层次化token所构成的前缀树拓扑结构，克服了传统方法将物品token扁平化为线性序列的局限。 |
| [^22] | [Compress, Cross and Scale: Multi-Level Compression Cross Networks for Scalable and Efficient Recommendation](https://arxiv.org/abs/2602.12041) | 该论文提出多级压缩交叉网络MLCC及其多通道扩展MC-MLCC，通过分层压缩与动态交叉组合以更低的计算复杂度捕获高阶特征交互，实现模型容量与计算成本的解耦，从而构建可扩展且高效的推荐系统。 |

# 详细

[^1]: 面向API推荐的LLM增强多超图扩散网络

    LLM-Enhanced Multi-Hypergraph Diffusion Network for API Recommendation

    [https://arxiv.org/abs/2612.07840](https://arxiv.org/abs/2612.07840)

    LeadRec提出了一种LLM增强的多超图扩散网络，通过向量量化表示生成模块弥合LLM输出与推荐输入间的语义鸿沟，并利用多视图对比超图卷积联合建模API间的可替代与互补高阶关系，同时抑制消息传递中的噪声累积，从而提升API推荐准确性。

    

    Web API推荐旨在识别满足混搭需求的API，从而提升服务发现与组合的效率。然而，实现准确的API推荐仍面临三个主要局限：大语言模型（LLM）的输出与推荐器的输入之间存在语义鸿沟；可替代与互补关系通常未被联合建模；重复的消息传递可能累积噪声信息（例如来自描述错误和不一致的术语）并降低表示质量。为解决这些局限，我们提出了LeadRec，一种LLM增强的多超图扩散网络。具体而言，LLM增强的向量量化表示生成模块将LLM输出的表示转换为面向推荐的表示。多视图对比超图卷积模块联合建模高阶可替代与互补关系。

    arXiv:2612.07840v1 Announce Type: new  Abstract: Web API recommendation aims to identify APIs that satisfy mashup requirements, thereby improving service discovery and composition efficiency. However, achieving accurate API recommendation still faces three main limitations: a semantic gap exists between the outputs of LLMs and the inputs of recommenders; substitutable and complementary relationships are generally not jointly modeled; and repeated message passing may accumulate noisy information (e.g., from description errors and inconsistent terminology) and reduce representation quality. To address these limitations, we propose LeadRec, an LLM-enhanced multi-hypergraph diffusion network. Specifically, an LLM-enhanced vector-quantized representation generation module transforms the representations output by the LLM into recommendation-oriented representations. A multi-view contrastive hypergraph convolution module jointly models high-order substitutable and complementary relationships 
    
[^2]: 超越查询重采样：LLM相关性裁判下系统差异的参考池区间

    Beyond Query Resampling: Reference-Pool Intervals for System Differences under LLM Relevance Judgments

    [https://arxiv.org/abs/2612.07802](https://arxiv.org/abs/2612.07802)

    该论文提出一种“参考池区间”方法，通过同时重采样查询并从独立的参考池中抽取LLM裁判层，显著提升了对系统差异估计的覆盖率（预设测试0.98–0.99，事后分析0.92–0.97），突破了传统仅重采样查询、裁判固定的局限。

    

    检索评估通常使用一个或少数几个LLM相关性裁判来比较不同系统的表现，然而仅对查询进行重采样的区间方法将裁判固定不变，只能衡量裁判组内的精度。我们构建了一种参考池区间，该方法在重采样查询的同时，从一个可与测试裁判组分离的参考池中抽取裁判层。其目标是在给定裁判池下衡量系统差异，这里指TREC DL 2023的33个LLMJudge运行结果（来自七个团队）。在该池内的预设测试中，使用单个裁判和10至25个查询时，查询区间对池差异的覆盖率为0.84–0.89，而参考池区间的覆盖率达到0.98–0.99。在使用来自其他团队的参考裁判的事后分析中，以及在TREC DL 2020和2019上使用来自其他模型家族参考裁判的分析中，在无放回抽取10个查询的条件下，参考池区间对各分区上每个集合的池差异的平均覆盖率达到0.92–0.97。

    arXiv:2612.07802v1 Announce Type: new  Abstract: Retrieval evaluations compare systems with one or a few LLM relevance judges, yet intervals that resample only queries hold the judges fixed and measure within-panel precision alone. We construct a reference-pool interval that resamples queries and draws its judge layer from a reference pool that can be kept apart from the test panel. Its target is the system difference under a stated judge pool, here the 33 LLMJudge runs (seven teams) of TREC DL 2023. In pre-specified tests within this pool, with one judge and 10 to 25 queries, the query interval covers the pool difference at 0.84--0.89 and the reference-pool interval at 0.98--0.99. In post hoc analyses with reference judges from other teams or, in TREC DL 2020 and 2019, from other model families, the reference-pool interval covers each collection's pool difference at 0.92--0.97 on average across partitions, with 10 queries drawn without replacement. On those post hoc draws, it covers m
    
[^3]: BAD：生成式推荐中的回溯自回归解码

    BAD: Backtracking Autoregressive Decoding in Generative Recommendation

    [https://arxiv.org/abs/2612.07775](https://arxiv.org/abs/2612.07775)

    提出BAD方法，在生成式推荐的自回归解码中引入回溯机制，克服错误token导致的不可逆分支陷阱，解决回溯概率估计困难与试错模拟延迟过高两大挑战。

    

    生成式推荐（GR）将每个物品表示为离散 token 的序列，并自回归地逐个生成目标物品的 token。然而，由于标准的自回归解码是严格单向前进的，一旦选定了错误的 token，生成过程就会不可逆地陷入错误分支，使目标物品永远无法被生成。值得注意的是，我们的实证分析显示，超过 80% 的样本在第一个 token 上就已经偏离了正确路径。虽然为解码配备回溯机制、从错误 token 上后退一步是一种直观的补救方法，但在生成式推荐中实现它面临两个主要挑战：回溯概率难以准确估计，且显式的试错模拟会带来高昂的延迟，同时与现有解码策略不兼容。为了克服这些挑战，我们提出了 BAD（回溯自回归解码）……

    arXiv:2612.07775v1 Announce Type: new  Abstract: Generative recommendation (GR) represents each item as a sequence of discrete tokens and autoregressively generates the target item token by token. However, because standard autoregressive decoding is strictly forward-only, once an incorrect token is selected, the generation is irreversibly trapped in an erroneous branch, rendering the target item permanently unreachable. Notably, our empirical analysis reveals that over 80\% of samples already go astray at the first token. While equipping decoding with a backtracking mechanism to step back from erroneous tokens is an intuitive remedy, realizing it in GR faces two primary challenges: backtracking probabilities are non-trivial to estimate, and explicit trial-and-error simulation incurs prohibitive latency while being incompatible with existing decoding strategies. To overcome these challenges, we propose \textbf{BAD} (\underline{\textbf{B}}acktracking \underline{\textbf{A}}utoregressive \
    
[^4]: 面向文本到图像行人检索的视觉-语言身份重排序

    Vision-Language Identity Reranking for Text-to-Image Person Retrieval

    [https://arxiv.org/abs/2612.07762](https://arxiv.org/abs/2612.07762)

    提出VLIR方法，在单个视觉-语言模型中联合学习跨模态匹配与模态内身份关联，通过身份条件池化将同一行人多个视角图像的得分相互传播，从而显著提升文本到图像行人检索的性能。

    

    文本到图像行人检索（TIPR）是在图像库中检索出与自然语言描述相符的行人的所有图像。由于描述通常是基于单张图像撰写的，该行人的其他视角图像可能会隐藏部分被描述的属性。大多数重排序方法，包括近期基于视觉-语言模型（VLM）构建的方法，都是独立地对每个候选图像进行评分，可能将这些视角图像排在长相相似的行人之后。即使对于一个经过微调的VLM重排序器，一个理想模型（将同一行人的每个视角图像赋予其最佳匹配视角的分数）也能将mAP提升10.7-16.1个点。为了解决这个问题，我们提出了视觉-语言身份重排序（VLIR），它在单个VLM内联合学习跨模态匹配和模态内身份关联。基于相同的视觉token，VLM生成一个依赖于查询的匹配分数，并通过一个线性头生成一个不依赖于查询的身份嵌入。随后，身份条件池化利用这些嵌入来传播被……（摘要截断）

    arXiv:2612.07762v1 Announce Type: cross  Abstract: Text-to-image person retrieval (TIPR) searches a gallery for every image of a person described in natural language. A description is written from a single image, so other views of the person may hide some described attributes. Most rerankers, including recent ones built on vision-language models (VLMs), score each candidate independently and can rank such views below look-alikes. Even for a fine-tuned VLM reranker, an oracle that gives every view of the described person its best-matching view's score raises mAP by 10.7-16.1 points. To address this problem, we propose Vision-Language Identity Reranking (VLIR), which jointly learns cross-modal matching and intra-modal identity association within a single VLM. From the same visual tokens, the VLM produces a query-dependent match score and, through a linear head, a query-independent identity embedding. Identity-conditioned pooling then uses these embeddings to propagate the score of the be
    
[^5]: 面向推荐的熟悉度感知分数调整：跨五项任务的实证研究

    Familiarity-Aware Score Adjustment for Recommendation: An Empirical Study Across Five Tasks

    [https://arxiv.org/abs/2612.07549](https://arxiv.org/abs/2612.07549)

    本文提出对“熟悉”与“陌生”候选进行显式的熟悉度感知分数调整，在五项推荐任务上实证证明该方法能稳定提升NDCG（平均相对提升0.9%–30.7%），并揭示独立打分器的收益因任务和模型而异——共享编码器配合历史感知输出层可用约四分之一的参数达到相当效果。

    

    序列推荐器已经能够从交互历史中学习。我们研究当对用户而言“熟悉”的候选和“陌生”的候选接受显式的分数调整，以及当每组候选各自拥有独立打分器时，推荐排序能获得多大提升。我们在 KuaiLive、Twitch、Yambda、VTuber 和 KuaiRec 五个数据集上，比较了同一基线架构在有无一种由验证集选定的调整时的表现，每个 KuaiRec 打分规则还会选择其训练轮次。在五项任务中，测试归一化折损累计增益（NDCG）的平均相对提升范围从 0.9% 到 30.7%，且每个任务在全部三个随机种子上均获得提升。独立打分器的价值取决于任务和模型：在 KuaiLive 上，一个带有历史感知输出层的共享编码器，以约四分之一的可训练参数实现了与两个独立打分器几乎相同的 NDCG@20；在 Twitch 上，为新主播使用不同的打分器提升了其排名，而……（原文摘要在此处截断）

    arXiv:2612.07549v1 Announce Type: new  Abstract: Sequential recommenders already learn from interaction histories. We study how much their rankings improve when candidates familiar to a user and candidates new to that user receive an explicit score adjustment, and when each group benefits from its own scorer. We compare the same baseline architecture with and without one validation-selected adjustment on KuaiLive, Twitch, Yambda, VTuber, and KuaiRec. Each KuaiRec scoring rule also selects its training epoch. Across the five tasks, mean relative gains in test normalized discounted cumulative gain (NDCG) range from 0.9% to 30.7%, with gains at all three seeds on every task. The value of separate scorers depends on the task and the model. On KuaiLive, a shared encoder with a history-aware output layer achieves nearly the same NDCG@20 as two separate scorers with about one quarter of their trainable parameters. On Twitch a different scorer for new streamers improves their ranks, while spli
    
[^6]: EdgeVDB：一个用于亚毫秒级端侧RAG的324 KB向量数据库

    EdgeVDB: A 324 KB Vector Database for Sub-Millisecond On-Device RAG

    [https://arxiv.org/abs/2612.07423](https://arxiv.org/abs/2612.07423)

    EdgeVDB是一个仅324 KB的开源嵌入式向量数据库，集成了向量检索、词法排序、实体图和设备间复制等多种功能，能在Android设备上以亚毫秒级延迟实现0.99以上的高召回率检索，为端侧RAG提供了比现有方案快1.7至2.3倍的检索层。

    

    检索增强生成（RAG）正在向手机和其他边缘设备迁移，在这些设备上，检索层必须能装入一个体积很小的二进制文件、无需服务器即可运行，并在移动处理器上表现良好。我们提出了EdgeVDB，这是一个用C++17编写的开源嵌入式向量数据库，通过单一的C接口提供Kotlin、Swift和Python绑定。它以HNSW索引为核心，在仅324 KB的库中集成了词法（BM25）和结构化排序信号、基于规则的实体图、对象与关系存储，以及设备间的复制功能。我们在四款搭载两家厂商处理器的Android设备上，使用真实的句子嵌入对该索引进行了评估：一款旗舰机型（骁龙8 Gen 3）和三款中端芯片。在所有四款设备上，EdgeVDB都是我们在高召回率下测试过的最快引擎。在57,638个向量上，旗舰设备以每次查询0.48毫秒的中位数延迟达到0.994的recall@10，中端设备则为0.61至0.72毫秒，比hnswlib快1.7至2.3倍。（注：原文摘要在此处被截断）

    arXiv:2612.07423v1 Announce Type: cross  Abstract: Retrieval-augmented generation is moving onto phones and other edge devices, where the retrieval layer must fit in a small binary, run without a server, and perform well on mobile processors. We present EdgeVDB, an open-source embedded vector database written in C++17 with a single C interface used by Kotlin, Swift and Python bindings. Around an HNSW index it packages lexical (BM25) and structural ranking signals, a rule-based entity graph, an object and relation store, and device-to-device replication, in a 324 KB library. We evaluate the index on real sentence embeddings on four Android devices with processors from two vendors: a flagship (Snapdragon 8 Gen 3) and three mid-range chips. On all four, EdgeVDB is the fastest engine we tested at high recall. Over 57,638 vectors it reaches 0.994 recall@10 at a median of 0.48 ms per query on the flagship and 0.61 to 0.72 ms on the mid-range devices, which is 1.7 to 2.3 times faster than hns
    
[^7]: 基于随机控制的可解释练习推荐

    Interpretable Exercise Recommendation through Stochastic Control

    [https://arxiv.org/abs/2612.07250](https://arxiv.org/abs/2612.07250)

    该论文提出了一个基于部分可观测马尔可夫决策过程与项目反应理论的可解释个性化练习推荐框架，结合蒙特卡洛树搜索算法实现推荐，并能识别题库中的问题题目以辅助教师。

    

    我们研究了在线学习平台中面向学生的个性化练习推荐问题。我们提出了一个基于部分可观测马尔可夫决策过程和项目反应理论的框架，以构建一个在知识追踪基准测试中取得有竞争力表现的可解释模型。我们给出了一个基于蒙特卡洛树搜索算法的推荐器。我们还证明了该模型可用于识别题库中存在问题的题目，从而为教师提供更多实用价值。

    arXiv:2612.07250v1 Announce Type: cross  Abstract: We study the problem of personalized exercise recommendation to students in an online learning platform. We propose a framework based on partially observed Markov decision processes and item response theory to develop an interpretable model which achieves competitive performance on knowledge tracing benchmarks. A recommender based on a Monte Carlo tree search algorithm is presented. We also demonstrate that our model can be used to identify problematic questions within the question set, providing further utility to instructors.
    
[^8]: ChunkingVDR：通过结构化页面块桥接页面级与标记级视觉文档检索

    ChunkingVDR: Bridging Page-Level and Token-Level Visual Document Retrieval with Structured Page Chunks

    [https://arxiv.org/abs/2612.07150](https://arxiv.org/abs/2612.07150)

    ChunkingVDR提出了一种块级多向量视觉文档检索框架，通过轴向块金字塔划分、轻量级残差对齐适配器和双路线多尺度检索算法，在细粒度证据匹配与检索效率之间实现了平衡。

    

    视觉文档检索（VDR）通过使用视觉-语言模型将页面图像编码为嵌入向量来构建检索系统。现有方法面临一个根本性的权衡：标记级多向量模型能够通过后期交互实现细粒度的证据匹配，但需要大量的存储空间并带来较高的检索延迟；页面级单向量模型更为高效，但将整个页面压缩为单一的全局表示，导致局部证据被忽略。为解决这一问题，我们提出了ChunkingVDR，一种块级多向量VDR框架。该框架首先通过沿水平和垂直阅读轴对页面进行划分，构建一个轴向块金字塔；随后，一个轻量级的残差对齐适配器通过多节点对比学习来校准查询与块的表示；最后，一种双路线多尺度检索算法在多个尺度上聚合与查询相关的证据。无需昂贵的标记级……

    arXiv:2612.07150v1 Announce Type: new  Abstract: Visual Document Retrieval (VDR) builds retrieval systems by encoding page image into embedding with vision-language models. Existing methods face a fundamental trade-off. Token-level multi-vector models enable fine-grained evidence matching through late interaction, but require substantial storage and incur high retrieval latency. Page-level single-vector models are more efficient, but compress the entire page into a single global representation, causing local evidence to be overlooked. To address this issue, we propose **ChunkingVDR**, a chunk-level multi-vector VDR framework. It first constructs an axial chunk pyramid by partitioning pages along horizontal and vertical reading axes. A lightweight residual alignment adapter then calibrates query and chunk representations through multi-node contrastive learning. Finally, a two-route multi-scale retrieval algorithm aggregates query-relevant evidence across scales. Without costly token-lev
    
[^9]: EmojiCorpusAnalyzer (ECA)：一个用于中文社交媒体语料库中表情符号的索引与检索工作台

    EmojiCorpusAnalyzer (ECA): An Index and Retrieval Workbench for Emoji in Chinese Social-Media Corpora

    [https://arxiv.org/abs/2612.07075](https://arxiv.org/abs/2612.07075)

    EmojiCorpusAnalyzer (ECA) 是一个本地工作台，能够对中文社交媒体语料库（如微博和小红书）中的 Unicode 及平台原生表情符号按精确形式、类别和码点跨度进行索引与检索，并通过验证脚本确保统计结果的可重现性。

    

    EmojiCorpusAnalyzer (ECA) 是一个本地工作台，用于对中文社交媒体语料库中的 Unicode 表情符号和平台原生表情符号进行索引与检索。ECA 按照每个检测到的形式的精确表面字符串、类别及其在显示文本中的码点跨度进行索引。演示流程使用了两个经过清洗和脱敏的示例语料库，分别包含 5,000 条微博帖子和 5,000 条小红书笔记。这些文本按其正式表情符号的数量进行配对，正式表情符号包括可识别的 Unicode 序列以及配置文件中声明的平台原生标签。每个语料库包含 3,439 条至少含有一个正式表情符号的文本，以及 26,265 次正式表情符号的出现。对 U+2728 (SPARKLES) 的精确形式查询返回了 264 条微博文本中的 766 次出现和 245 条小红书文本中的 527 次出现。频率统计与上下文一致性检索所得到的匹配文本数量相互一致，且搭配锚点保留了已索引的跨度。验证脚本使用文档中记录的语料库、配置文件和查询设置重现了这些检查。

    arXiv:2612.07075v1 Announce Type: cross  Abstract: EmojiCorpusAnalyzer (ECA) is a local workbench for indexing and retrieving Unicode and platform-native emoji in Chinese social-media corpora. ECA indexes each detected form by its exact surface string, class, and code-point span in the display text. The walkthrough uses two cleaned and masked demonstration corpora of 5,000 Weibo posts and 5,000 RedNote notes. The texts are paired on their counts of formal emoji, which include recognized Unicode sequences and profile-declared platform-native labels. Each corpus contains 3,439 texts with at least one formal emoji and 26,265 formal emoji occurrences. An exact-form query for U+2728 (SPARKLES) returns 766 occurrences in 264 Weibo texts and 527 in 245 RedNote texts. Matching-text counts agree across frequency and concordance, and the collocation anchors preserve the indexed spans. The verification scripts reproduce these checks with the documented corpora, profiles, and query settings.
    
[^10]: 重排序遗漏了桥梁：用有据桥梁重排序诊断多跳RAG的失败

    Reranking Misses the Bridge: Diagnosing Multi-Hop RAG Failures with Grounded-Bridge Reranking

    [https://arxiv.org/abs/2612.06892](https://arxiv.org/abs/2612.06892)

    多跳RAG中重排序失败的根源在于后续黄金段落与中间桥梁实体相关而与查询表面无关，本文提出无需训练的GBR方法，通过带引用的推理链在单次LLM调用中恢复桥梁实体并据此重排序，从而修复多跳检索失效问题。

    

    检索增强生成（RAG）已成为知识密集型问答的标准方案，其中最困难的设定是多跳问答，即证据需要跨多个段落进行链式串联。然而，负责筛选哪些检索段落送入阅读器的重排序器在此设定下常常失效：标准的交叉编码器和列表式LLM重排序器在多跳查询上表现不稳定甚至有害。我们将这种失败归因于“查询不可见的桥梁”：后续跳数的黄金（正确）段落与中间桥梁实体相关，而非与查询表面文本相关，因此基于相关性的重排序器会降级或丢弃候选池中已经存在的黄金段落；我们通过oracle桥梁注入探针从因果层面证实了这一诊断。为解决该问题，我们提出了有据桥梁重排序（Grounded-Bridge Reranking, GBR），这是一种无需训练的重排序器，它（i）在单次LLM调用中通过带引用支撑的推理链恢复桥梁实体，（ii）将恢复的……

    arXiv:2612.06892v1 Announce Type: cross  Abstract: Retrieval-augmented generation (RAG) has become the standard recipe for knowledge-intensive question answering, and its hardest setting is multi-hop QA, where evidence must be chained across passages. However, the reranker that selects which retrieved passages reach the reader often fails in this setting: standard cross-encoders and listwise LLM rerankers are unstable or even harmful on multi-hop queries. We trace this failure to the query-invisible bridge: a later-hop gold passage is relevant to an intermediate bridge entity rather than to the query surface, so relevance-based rerankers demote or drop gold that is already in the candidate pool; we confirm this diagnosis causally with an oracle bridge-injection probe. To address this issue, we propose Grounded-Bridge Reranking (GBR), a training-free reranker that (i) recovers the bridge entity through a citation-backed reasoning chain in a single LLM call, and (ii) grounds the recovere
    
[^11]: 面向长期角色扮演智能体的角色人设条件化记忆构建

    Persona-Conditioned Memory Construction for Long-Term Role-Playing Agents

    [https://arxiv.org/abs/2612.06745](https://arxiv.org/abs/2612.06745)

    该论文提出 DualMem 方法，将客观事实与角色人设条件化的洞察作为相互关联的记忆组件存储，并构建 RoleMemo 数据集用于评估长期角色扮演中的记忆构建能力，其通过监督微调与强化学习训练的 40 亿参数模型显著优于现有无人设条件化的零样本记忆框架。

    

    arXiv:2612.06745v1 公告类型：新论文 摘要：持续的角色扮演不仅仅是检索过去的事件：智能体必须记住这些事件与其被赋予的角色之间的关联。现有的记忆系统通常只保留中立的客观事实，而将这种解读工作留到回复生成阶段。我们通过 RoleMemo 数据集研究角色人设条件化的记忆构建，该数据集包含相互独立的训练集与评估集，用于对长对话中分散的证据进行推理。其四个推理任务同时评估事实检索能力以及做出符合角色设定回复所需的人物解读能力。在 RoleMemo 上的评估揭示了无人设条件化框架的关键局限。为此，我们提出 DualMem，它将事实和基于角色人设的洞察作为相互关联的记忆组件进行存储。一个 40 亿参数的构建模型通过监督微调和强化学习来学习这一过程。在 RoleMemo 上，训练后的模型优于所评估的由 De（原文在此处截断）驱动的零样本记忆框架。

    arXiv:2612.06745v1 Announce Type: new  Abstract: Persistent role-playing requires more than retrieving past events: an agent must remember how those events relate to its assigned character. Existing memory systems commonly preserve neutral facts, leaving such interpretation to response generation. We study persona-conditioned memory construction through RoleMemo, a dataset with separate training and evaluation splits for reasoning over dispersed evidence in long conversations. Its four reasoning tasks evaluate factual retrieval and the interpretations needed for in-character responses. Evaluation on RoleMemo exposes critical limitations of persona-agnostic frameworks. We thus propose DualMem, which stores facts and persona-conditioned insights as linked memory components. A 4-billion-parameter construction model learns this process through supervised fine-tuning and reinforcement learning. On RoleMemo, the trained model outperforms the evaluated zero-shot memory frameworks driven by De
    
[^12]: E4EL：基于CRF的高效零样本端到端电商实体链接框架

    E4EL: CRF-Based Efficient Zero-Shot End-to-End Framework for E-Commerce Entity Linking

    [https://arxiv.org/abs/2612.06652](https://arxiv.org/abs/2612.06652)

    该论文提出了E4EL——一种基于CRF的轻量级端到端框架，能够高效实现电商场景下的零样本实体链接，同时克服了两阶段系统推理成本高和生成式模型无法处理新库存商品的局限。

    

    实体链接是电商搜索中查询理解的关键组成部分。对于给定的用户查询，实体链接方法将提及（mention）关联到商品目录或知识图谱实体，这些实体被下游系统用于检索、推荐和相关性排序。现有方法通常遵循两种范式。第一种是两阶段系统，采用双编码器检索候选实体，再由交叉编码器进行消歧。虽然这类系统可以执行零样本实体链接，但其对Transformer骨干网络的依赖在电商规模下会带来不小的推理开销。第二种是端到端生成模型，它们联合检测提及并生成相应的实体名称，但无法对训练时未曾见过名称或ID的新库存商品进行零样本实体链接。为了应对这些挑战，我们提出了一种针对实时电商场景优化的轻量级替代方案……

    arXiv:2612.06652v1 Announce Type: new  Abstract: Entity linking is a critical component of query understanding in e-commerce search. For a given user query, entity linking approaches ground mentions to catalog or Knowledge Graph entities, which are used in downstream systems for retrieval, recommendation, and relevance ranking. Prior approaches typically follow two paradigms in general. First, two-stage systems, which employ a bi-encoder to retrieve candidate entities followed by a cross-encoder for disambiguation. While these systems can perform zero-shot entity linking, their reliance on transformer backbones introduce non-trivial inference cost at e-commerce scale. Second, end-to-end generative models, which jointly detect mentions and generate corresponding entity names, but they cannot handle zero-shot entity linking for new inventory items whose names or IDs were unseen during training. To address these challenges, we present a lightweight alternative optimized for real-time e-co
    
[^13]: 超越检索的排序：面向企业MCP工具发现的有界个性化、LLM重排序与精确名称解析

    Ranking Beyond Retrieval: Bounded Personalization, LLM Reranking and Exact-Name Resolution for Enterprise MCP Tool Discovery

    [https://arxiv.org/abs/2612.06553](https://arxiv.org/abs/2612.06553)

    该论文在生产级MCP工具发现网关中提出三项检索后排序改进——有界个性化（将使用量提升限制在检索前20名且不超过最佳融合分数的6%）、LLM是/否谓词重排序器和精确名称解析，将工具发现的Hit@1从36%提升至74%。

    

    企业级模型上下文协议（MCP）网关在一个端点之后暴露了数千个工具，因此LLM智能体必须通过搜索来查找工具。我们早期的工作SCOUT表明，稀疏与稠密混合检索可将工具模式（schema）的token消耗削减约99%，但正确的工具往往虽在候选列表中却未排首位。本文描述了我们在一个生产网关中于检索之后新增的组件，该网关前置255个MCP服务器（205个活跃、3,021个工具），并在基于2,264个工具注册表快照的50个查询基准上进行了评估。首先，有界个性化：早期的使用量提升机制，其幅度远大于融合排序之间的分差，会将习惯性工具推到正确工具之上。将该提升限制在检索前20名、并以最佳融合分数的6%为上限后，Hit@1从36%提升至74%（20个查询改善、1个变差；精确McNemar检验 p < 1e-4）。其次，LLM谓词重排序器针对每个候选工具回答一个是/否相关性问题，其……

    arXiv:2612.06553v1 Announce Type: new  Abstract: Enterprise gateways for the Model Context Protocol (MCP) expose thousands of tools behind one endpoint, so LLM agents must find tools by search. Our earlier work, SCOUT, showed that hybrid sparse and dense retrieval cuts tool-schema tokens by about 99%, but the right tool is often in the candidate list without being first. This paper describes what we added after retrieval in a production gateway fronting 255 MCP servers (205 active, 3,021 tools), evaluated on a 50-query benchmark over a 2,264-tool registry snapshot. First, bounded personalization: an earlier usage boost, on a scale far larger than the gaps between fused ranks, pushed habitual tools above the correct one. Restricting the boost to the retrieval top 20 and capping it at 6% of the best fused score raised Hit@1 from 36% to 74% (20 queries gained, 1 lost; exact McNemar p < 1e-4). Second, an LLM predicate reranker answers one yes/no relevance question per candidate, and its or
    
[^14]: Chopper：一种用于信用卡欺诈检测的商户级支付Transformer模型

    Chopper: A Merchant-Level Payment Transformer for Credit Card Fraud Detection

    [https://arxiv.org/abs/2612.06476](https://arxiv.org/abs/2612.06476)

    提出Chopper模型，通过在商户级支付序列上预训练Transformer，并引入排名分词机制（精确捕捉卡号等高基数身份属性的重复）和无泄漏的序列构建方法，从而更有效地检测信用卡欺诈。

    

    支付服务提供商处理的每一笔刷卡支付，在获得授权之前都必须进行欺诈筛查。许多欺诈模式，例如刷卡测试（card-testing）爆发以及在不同、互不相关的持卡人之间重复使用的身份信息，只有在商户所收到的支付流中才会显现出来，并且难以通过针对单笔支付人工设计的特征来捕捉。在本文中，我们提出了 Chopper，这是一个基于 Transformer 的模型，它在商户级支付序列上进行预训练，并针对信用卡欺诈检测进行微调。Chopper 通过为每笔支付引入一小组摘要令牌，在支付内部与支付之间交替进行注意力计算，并引入了两个专门为支付数据设计的组件：1) 序列内的排名分词方法，能够精确地揭示高基数身份属性（如卡号）的重复情况，且其词表大小与属性的基数无关；2) 一种无数据泄漏的序列构建方法，将商户最近的支付序列（原文在此处截断）……

    arXiv:2612.06476v1 Announce Type: cross  Abstract: Every card payment processed by a payment service provider must be screened for fraud before it is authorized. Many fraud patterns, such as card-testing bursts and identities reused across unrelated cardholders, only emerge from the stream of payments received by a merchant, and are difficult to capture with per-payment engineered features. In this paper, we present Chopper, a transformer-based model that is pre-trained on merchant-level payment sequences and fine-tuned for credit card fraud detection. Chopper alternates attention within and across payments through a small set of summary tokens per payment, and it introduces two components tailored to payment data: 1) a within-sequence rank tokenization that exposes the repetition of high-cardinality identity attributes, such as card numbers, exactly and with a vocabulary independent of their cardinality; and 2) a leakage-free sequence construction that pairs the merchant's recent paym
    
[^15]: 面向大语言模型事实性的证据图推理：基于信念函数融合的检索三元组方法

    Evidential Graph Reasoning for LLM Factuality: A Belief-Function Fusion of Retrieved Triples

    [https://arxiv.org/abs/2612.06456](https://arxiv.org/abs/2612.06456)

    提出基于Dempster-Shafer证据理论的证据图推理方法，将检索到的证据结构化为知识图谱三元组，显式量化每个事实的支持与反驳证据并融合判定，使大语言模型的事实判断可检验、可解释，且在证据不足或冲突时能够弃权而不是强行给出结论。

    

    在论断验证任务中，检索增强生成（RAG）通过提供外部上下文来减少幻觉，但检索到的证据是在模型生成过程中被隐式结合的，因此每个事实对最终判定的影响无法被表示出来，即使证据薄弱或相互冲突，模型仍会返回判定结果。我们研究将证据结构化为由原子事实构成的知识图谱（KG）并显式建模每个事实的贡献，能否提升大语言模型（LLM）的事实一致性。我们提出了证据图推理方法，这是一种作用于知识图谱三元组上的Dempster-Shafer证据推理器，它（i）为每个事实赋予分级的支持与反驳证据，（ii）通过可组合的软逻辑算子融合这些证据，以及（iii）当融合后的证据质量不足以支持任何判定时选择弃权并推迟回答。该聚合过程是一种显式计算，因此每个事实对结果的贡献是可检验的，而非推断所得。（原文摘要至此处截断，后续实验部分信息不完整）

    arXiv:2612.06456v1 Announce Type: cross  Abstract: In claim verification, retrieval-augmented generation (RAG) reduces hallucination by supplying external context, but the retrieved evidence is combined inside the model's generation, so each fact's influence on the verdict is not represented, and a verdict is returned even when the evidence is weak or conflicting. We study whether structuring that evidence as a knowledge graph (KG) of atomic facts and explicitly modeling each fact's contribution can improve the factual consistency of large language models (LLMs).   We propose Evidential Graph Reasoning, a Dempster-Shafer reasoner over knowledge-graph triples that (i) attributes graded support and refutation to each fact, (ii) fuses them through compositional soft-logic operators, and (iii) abstains and defers when the fused mass supports no verdict. The aggregation is an explicit computation, so each fact's contribution to the outcome is inspectable rather than inferred.   Across AVeri
    
[^16]: Granite 视觉嵌入模型 R2

    Granite Embedding Vision R2

    [https://arxiv.org/abs/2611.35217](https://arxiv.org/abs/2611.35217)

    该论文提出 7.48 亿参数的多语言视觉嵌入模型 granite-embedding-748m-vision-r2，无需 OCR 即可直接用文本查询检索文档页面图像，在单次前向传播中同时输出单向量与多向量嵌入，以更快的速度和更少的向量存储占据企业级视觉文档检索的速度-质量帕累托前沿。

    

    我们推出了 granite-embedding-748m-vision-r2，这是一个拥有 7.48 亿参数的多语言嵌入模型，使视觉文档检索在企业级规模上切实可行。它无需 OCR 或版面分析，即可直接根据文本查询检索页面图像，并在一次前向传播中同时生成用于快速搜索单向量嵌入和用于精确后期交互的紧凑多向量嵌入。在八个视觉文档检索基准测试中，其平均 nDCG 达到 0.721，同时在单块 NVIDIA H200 GPU 上每秒可编码约 35 页，速度超过我们评估中的全部 20 个对比模型，使其位于速度-质量的帕累托前沿。在所有小于 10 亿参数的评估模型中，唯一检索质量更高的模型运行速度只有它的一半，且每页需存储约 1,500 个向量，而我们的模型仅需约 600 个。此外，该模型在多语言文本检索上的表现与纯文本模型 granite-embedding-311m-multilingual-r2 相当，并能够查询已构建的现有文本索引。

    arXiv:2611.35217v1 Announce Type: new  Abstract: We introduce granite-embedding-748m-vision-r2, a 748M-parameter multilingual embedding model that makes visual document retrieval practical at enterprise scale. It retrieves page images directly from text queries without OCR or layout analysis, producing both single-vector embeddings for fast search and compact multi-vector embeddings for accurate late interaction in one forward pass. Across eight visual document retrieval benchmarks, it averages 0.721 nDCG while encoding about 35 pages per second on one NVIDIA H200 GPU- faster than all 20 comparison models in our evaluation, placing it on the speed-quality Pareto front. The only evaluated model under 1B parameters with higher retrieval quality runs at half its speed and stores roughly 1,500 vectors per page, compared with about 600 for ours. The model also matches the text-only granite-embedding-311m-multilingual-r2 on multilingual text retrieval and can query existing text indexes buil
    
[^17]: 面向科学综述的局部到全局句子级图重排序

    Local-to-Global Sentence-Level Graph Reranking for Scientific Synthesis

    [https://arxiv.org/abs/2608.30525](https://arxiv.org/abs/2608.30525)

    提出LoG-Reranker，一个局部到全局的句子级图重排序框架，通过句子级粒度建模并利用图结构捕捉科学候选间互补、上下文和对比关系，从而提升检索增强科学综述的信息覆盖与全面性。

    

    检索增强的科学综述旨在通过整合多篇论文中的信息，形成全面且有依据的回答，从而解答复杂的研究问题。由于生成器只能综合由重排序器所选择和组织的信息，因此生成综述的质量关键取决于重排序的结果。然而，大多数重排序器在段落级别上运行，这使得关键的方法论、实证和对比信息被埋没在冗长而扁平的上下文中，削弱了所生成论断的依据性。此外，现有重排序器主要依赖独立的查询-候选评分方式，忽视了科学候选之间的互补、上下文和对比关系，限制了信息覆盖范围以及最终综述的全面性。为了解决这些局限性，我们提出了LoG-Reranker，一个面向科学综述的局部到全局句子级图重排序框架……（原文在此截断）

    arXiv:2608.30525v1 Announce Type: new  Abstract: Retrieval-augmented scientific synthesis aims to answer complex research questions by integrating information from multiple papers into comprehensive and well-grounded responses. Since the generator can only synthesize the information selected and organized by the reranker, the quality of the generated synthesis depends critically on the reranked results. However, most rerankers operate at the passage level, which leaves key methodological, empirical, and comparative information buried in long and flat contexts, weakening the grounding of generated claims. Moreover, existing rerankers mainly rely on independent query-candidate scoring which overlooks complementary, contextual, and contrasting relations across scientific candidates, limiting information coverage and the comprehensiveness of the resulting synthesis. To address these limitations, we propose LoG-Reranker, a local-to-global sentence-level graph reranking framework for scienti
    
[^18]: 后期交互检索中的尖峰劫持攻击

    Spike Hijacking in Late-Interaction Retrieval

    [https://arxiv.org/abs/2604.05253](https://arxiv.org/abs/2604.05253)

    本研究揭示了MaxSim机制导致的梯度集中特性会降低长文档检索精度并带来安全漏洞，提出的“尖峰劫持”攻击仅需向无关页面注入少量由查询token嵌入平均值构成的向量，即可使ColQwen2.5的Hit@1从0.588暴跌至0.135，并对所有测试的多向量检索模型均有效。

    

    后期交互检索器使用硬最大相似度对文档进行评分：每个查询token只保留与其最匹配的文档patch。我们研究了这一规则如何塑造训练过程，以及它暴露出哪些攻击面。在采用批内对比训练的受控合成环境中，MaxSim将patch级别的梯度集中到的patch数量远少于Top-k或softmax池化，且随着文档变长，其准确率下降更快。在ColQwen2.5上，无需重新训练也保持了同样的梯度集中顺序。针对冻结模型的定向攻击展示了其实际代价：在无关页面中添加几个“尖峰”向量（每个向量是若干查询token嵌入的平均值），会使ColQwen2.5的Hit@1从0.588降至0.135，且该攻击在我们测试的所有六个多向量检查点上均大幅削减了Hit@1。第二种攻击则无需访问索引。在干净检索器能够正确回答的查询中，在……上绘制查询的词语（原文在此处截断）

    arXiv:2604.05253v2 Announce Type: replace-cross  Abstract: Late-interaction retrievers score a document with hard maximum similarity (MaxSim): each query token keeps only its best-matching document patch. We study how this rule shapes training and what it exposes to attack. In a controlled synthetic setting with in-batch contrastive training, MaxSim concentrates the patch-level gradient on far fewer patches than Top-k or softmax pooling, and its accuracy falls faster as documents get longer. On ColQwen2.5 the same ordering of gradient concentration holds without retraining. Targeted attacks on frozen models show the practical cost. Adding a few "spike" vectors, each the average of several query-token embeddings, to unrelated pages drops ColQwen2.5's Hit@1 from 0.588 to 0.135, and the attack cuts Hit@1 sharply on all six multi-vector checkpoints we test. A second attack needs no access to the index. Among queries that the clean retriever answers correctly, drawing the query's words on a
    
[^19]: 一种用于可解释推荐的逻辑规则自编码器

    A Logical-Rule Autoencoder for Interpretable Recommendations

    [https://arxiv.org/abs/2604.04270](https://arxiv.org/abs/2604.04270)

    本文提出了一种设计上即具备可解释性的逻辑规则自编码器LIA，通过可学习的门控参数自动选择AND/OR逻辑运算符，并利用连接权重符号编码否定条件，从而从数据中发现人类可读的逻辑规则，实现透明可解释的协同过滤推荐。

    

    大多数深度学习推荐模型以黑盒方式运行，依赖于掩盖其决策过程的潜在表示。这种内在可解释性的缺失，在需要透明度和问责性的应用中引发了担忧。在这项工作中，我们提出了一种用于协同过滤的逻辑规则可解释自编码器，简称LIA，它在设计上就是可解释的。LIA引入了一个可学习的逻辑规则层，其中每个规则神经元都配备了一个门控参数，可在训练过程中自动在AND（与）和OR（或）运算符之间进行选择，使模型能够直接从数据中发现多样的逻辑模式。为了在不使输入维度加倍的情况下同时表达肯定和否定条件，LIA通过连接权重的符号来编码否定，为字面项选择及其极性提供了一种参数高效的机制。通过学习明确的、人类可读的重构规则，LIA……

    arXiv:2604.04270v2 Announce Type: replace-cross  Abstract: Most deep learning recommendation models operate as black boxes, relying on latent representations that obscure their decision processes. This lack of intrinsic interpretability raises concerns in applications that require transparency and accountability. In this work, we propose a Logical-rule Interpretable Autoencoder (LIA) for collaborative filtering that is interpretable by design. LIA introduces a learnable logical rule layer in which each rule neuron is equipped with a gate parameter that automatically selects between AND and OR operators during training, enabling the model to discover diverse logical patterns directly from data. To express both positive and negated conditions without doubling the input dimensionality, LIA encodes negation through the sign of connection weights, providing a parameter-efficient mechanism for literal selection and polarity. By learning explicit, human-readable reconstruction rules, LIA allo
    
[^20]: AutoDataset：一个用于持续数据集发现与搜索的轻量级系统

    AutoDataset: A Lightweight System for Continuous Dataset Discovery and Search

    [https://arxiv.org/abs/2603.07271](https://arxiv.org/abs/2603.07271)

    AutoDataset是一个轻量级自动化系统，通过持续监控arXiv论文并采用低开销的多阶段流水线（包括F1达0.94的轻量级分类器和句子级提取器），实现了数据集的实时发现与检索。

    

    特定任务数据集的持续扩展已成为机器学习进步的主要驱动力。然而，发现新发布的数据集仍然十分困难，因为现有平台主要依赖人工整理或社区提交，导致覆盖率有限且存在显著延迟。为应对这一挑战，我们提出了AutoDataset，一个轻量级的自动化实时数据集发现与检索系统。AutoDataset采用“论文优先”的方法，通过持续监控arXiv，直接从新发表的研究中检测并索引数据集。该系统通过低开销的多阶段流水线运行。首先，一个轻量级分类器快速过滤标题和摘要以识别发布数据集的论文，实现了0.94的F1分数，每个标题-摘要对的中位筛选时间仅为9.56毫秒。对于识别出的论文，我们使用GROBID解析PDF，并应用句子级提取器来提取……

    arXiv:2603.07271v2 Announce Type: replace  Abstract: The continuous expansion of task-specific datasets has become a major driver of progress in machine learning. However, discovering newly released datasets remains difficult, as existing platforms largely depend on manual curation or community submissions, leading to limited coverage and substantial delays. To address this challenge, we introduce AutoDataset, a lightweight, automated system for real-time dataset discovery and retrieval. AutoDataset adopts a paper-first approach by continuously monitoring arXiv to detect and index datasets directly from newly published research. The system operates through a low-overhead multi-stage pipeline. First, a lightweight classifier rapidly filters titles and abstracts to identify papers releasing datasets, achieving an F1 score of 0.94 with a median screening time of 9.56 ms per title--abstract pair. For identified papers, we parse PDFs with GROBID and apply a sentence-level extractor to extra
    
[^21]: 面向生成式推荐的Trie感知Transformer

    Trie-Aware Transformers for Generative Recommendation

    [https://arxiv.org/abs/2602.21677](https://arxiv.org/abs/2602.21677)

    TrieRec通过引入Trie感知的位置编码为Transformer注入结构归纳偏置，使生成式推荐模型能够利用物品层次化token所构成的前缀树拓扑结构，克服了传统方法将物品token扁平化为线性序列的局限。

    

    生成式推荐（GR）通过将下一物品预测视为token级别的生成任务而非基于评分的排序，与生成式AI的最新进展相契合。大多数生成式推荐方法采用两阶段流程：一是物品分词，将每个物品映射为离散的、层次化组织的token序列；二是自回归生成，基于用户交互历史的token来预测下一个物品的token。尽管层次化分词会在物品之上构建出一棵前缀树，但使用传统Transformer的标准自回归建模通常将物品token扁平化为线性序列，从而忽视了底层的拓扑结构。为解决这一问题，我们提出了TrieRec，一种感知前缀树的生成式推荐方法，它通过两种位置编码为Transformer注入结构归纳偏置。首先，一种Trie感知的绝对位置编码聚合了token的（节点……（摘要至此被截断）

    arXiv:2602.21677v2 Announce Type: replace-cross  Abstract: Generative recommendation (GR) aligns with advances in generative AI by casting next-item prediction as token-level generation rather than score-based ranking. Most GR methods adopt a two-stage pipeline: (i) \textit{item tokenization}, which maps each item to a sequence of discrete, hierarchically-organized tokens; and (ii) \textit{autoregressive generation}, which predicts the next item's tokens conditioned on the tokens of user's interaction history. Although hierarchical tokenization induces a prefix tree (trie) over items, standard autoregressive modeling with conventional Transformers often flattens item tokens into a linear stream and overlooks the underlying topology. To address this, we propose TrieRec, a trie-aware generative recommendation method that augments Transformers with structural inductive biases via two positional encodings. First, a \textit{trie-aware absolute positional encoding} aggregates a token's (node
    
[^22]: 压缩、交叉与扩展：面向可扩展高效推荐的多级压缩交叉网络

    Compress, Cross and Scale: Multi-Level Compression Cross Networks for Scalable and Efficient Recommendation

    [https://arxiv.org/abs/2602.12041](https://arxiv.org/abs/2602.12041)

    该论文提出多级压缩交叉网络MLCC及其多通道扩展MC-MLCC，通过分层压缩与动态交叉组合以更低的计算复杂度捕获高阶特征交互，实现模型容量与计算成本的解耦，从而构建可扩展且高效的推荐系统。

    

    高阶特征交互建模是现代点击率和转化率预测的核心，但如何高效地扩展仍是挑战。尽管深度学习推荐模型在工业推荐系统中占据主导地位，其交互模块在表达能力、计算效率和可扩展性之间仍面临权衡。因此，对现有交互架构进行简单直接的扩展往往会带来高昂的系统成本，但在生产环境中的收益却有限，这促使人们需要一种能够更好地将模型容量与计算成本解耦的新设计。在本工作中，我们提出了多级压缩交叉网络，这是一种结构化的特征交互架构，将分层压缩与动态交叉组合相结合，以更优的计算复杂度捕获高阶特征依赖关系。我们进一步引入了MC-MLCC，这是一种多通道扩展，它将……（摘要原文在此处被截断）

    arXiv:2602.12041v2 Announce Type: replace  Abstract: High-order feature interaction modeling is central to modern click-through rate and conversion rate prediction, yet remains challenging to scale efficiently. Although deep learning recommendation models (DLRMs) dominate industrial recommender systems, their interaction modules still face a trade-off among expressiveness, computational efficiency, and scalability. As a result, straightforward scaling of existing interaction architectures often leads to substantial system cost but limited gains in production, motivating a new design that can better decouple model capacity from computational cost. In this work, we propose the Multi-Level Compression Cross network, a structured feature interaction architecture that combines hierarchical compression with dynamic cross composition to capture high-order feature dependencies with favorable computational complexity. We further introduce MC-MLCC, a Multi-Channel extension that decomposes inter
    

