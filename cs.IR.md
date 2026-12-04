# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [MESH: Towards Efficient and Accurate Multi-Hop Retrieval of Enterprise Information for Confidential AI Systems](https://arxiv.org/abs/2612.05915) | MESH是一个在可信执行环境中运行的语义检索框架，通过将机密文档编译为链接知识页面与导航摘要，并由检索代理追踪未解决证据需求来引导有界迭代检索，实现了高效准确的机密多跳问答。 |
| [^2] | [HAFAR: Hallucination-Aware Filtering and Augmentation Refinement for LLM-Augmented Recommender Systems](https://arxiv.org/abs/2612.05834) | 提出HAFAR预训练过滤器，通过四类声明分类法、用户级H分数和三重门控机制，在LLM生成的合成用户画像进入推荐系统训练图之前，依据用户真实交互历史逐条审计其可信度，从而抑制模型幻觉并缓解增强带来的流行度偏差与长尾覆盖下降。 |
| [^3] | [REMAIN: Remembering Past the Context in Streaming Egocentric Video](https://arxiv.org/abs/2612.05562) | REMAIN 通过语音和帧双键索引的无字幕长期记忆与局部流式窗口相结合，以低成本持续记忆多小时视频历史，并在证据超出当前窗口时将准确率提升 9.1 个百分点。 |
| [^4] | [Bit-Aware Scaling Laws for Memory-Bounded Dense Retrieval](https://arxiv.org/abs/2612.05551) | 该论文提出了一个比特感知的缩放定律框架，联合建模嵌入维度、量化精度、模型规模、语料规模与内存预算，发现检索损失可分解为有效表示容量与不可消除的低比特失真底线，从而指导在固定内存预算下如何在维度与精度之间做出最优权衡。 |
| [^5] | [Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning](https://arxiv.org/abs/2612.05414) | Ontology-RAG提出了一种零LLM索引调用、基于主体-文档本体与接收者类型化VirtualSet遍历的多跳检索架构，在不牺牲精度的情况下大幅降低索引成本，并将三个多跳问答基准上的黄金链连通性提升至最高88.9%。 |
| [^6] | [EchoMem: Evaluating Implicit Associations in Long-Term Conversational Assistants](https://arxiv.org/abs/2612.05380) | 提出了EchoMem基准，包含1,309个实例（对话历史长达193K token），基于调节焦点理论将隐式关联分为约束导向与优化导向两类九个子类型，并通过端到端评分与分阶段指标全面评估长期对话助手处理隐式关联的能力。 |
| [^7] | [How soon AI crawlers fetch new pages: a paired comparison with Googlebot](https://arxiv.org/abs/2612.05157) | 该论文首次在2,677个真实网站上大规模测量了八个AI爬虫抓取新页面的速度，通过Kaplan-Meier分析发现AI爬虫30天内仅能到达28%-65%的新页面，远低于Googlebot的80%-97%，揭示了AI系统索引和训练语料对新鲜内容的获取显著滞后。 |
| [^8] | [Beyond Late Fusion: Reciprocal Critique and Revocable Decoding for Multimodal Generative Recommendation](https://arxiv.org/abs/2612.04884) | 提出轻量级监督插件RECAP，通过相互证据批判定位多模态生成中的首个分歧点并撤销修复错误后缀，突破了传统后期融合无法覆盖的召回盲区，显著提升多模态生成式推荐效果。 |
| [^9] | [CURE: Coupled User-Grouped Reinforcement Learning for Cross-Domain Recommendation with Non-Overlapping Users](https://arxiv.org/abs/2612.04785) | 该论文提出了基于LLM的CURE框架，通过智能体流程构建跨域伪监督，并利用用户级联合归一化将域内与跨域梯度更新耦合，在用户完全不重叠、缺乏真实标注的跨域推荐场景中实现有效的跨域学习。 |
| [^10] | [Directed Upstream Learning: Steering Auxiliary Models for Frozen Recommenders](https://arxiv.org/abs/2612.04678) | 提出有向上游学习（DUL）方法，在下游推荐排序器保持冻结的前提下，通过推荐监督引导并结合语义锚点与几何锚点约束，将独立开发的上游模型适配为对下游的补充，避免了直接微调导致的过度特化问题，并在4个下游架构和13个数据集的全部52种设置中均取得性能提升。 |
| [^11] | [The Illusion of Test-Time Reasoning in Multimodal Retrieval](https://arxiv.org/abs/2612.04601) | 研究揭示多模态检索中推理嵌入模型的收益大多不显著且集中于视频检索任务，简单的免训练嵌入均值中心化即可消除大部分收益，表明模型并不真正需要其生成的推理链。 |
| [^12] | [A Game-Integrated On-Device Gaming Assistant](https://arxiv.org/abs/2612.04595) | 本文提出了一种直接读取游戏引擎状态、基于开发者文档并在端侧本地运行的游戏助手，利用小型大语言模型结合混合检索与动态游戏状态查询两种工具，以低成本动态辅助新手玩家学习复杂策略游戏。 |
| [^13] | [Good Papers: Telling Which Research Papers Are Worth Reading](https://arxiv.org/abs/2612.04552) | 提出了开源网站Good Papers，以20个AI审稿人角色的即时评分作为先验，结合带防操纵机制的读者投票，为每篇机器学习新论文生成“是否值得阅读”的0-100%分数，并通过多智能体辩论解释评分理由。 |
| [^14] | [Efficient Business-Controllable Autoregressive Re-ranking for Industrial Recommendation](https://arxiv.org/abs/2612.04447) | 该论文提出一种业务可控、掩码驱动的判别式自回归重排框架，通过动态注意力与可行性掩码编码依赖关系、统一静态服务图与跨轮缓存优化推理效率、以及非对角Transformer缓解自环主导问题，在保留显式评分以支持业务控制的同时解决了工业推荐生成式重排的延迟瓶颈。 |
| [^15] | [Refetch times of AI crawlers: a paired comparison with Googlebot](https://arxiv.org/abs/2612.02670) | 该研究首次通过Kaplan-Meier生存分析量化了AI爬虫重新抓取页面的时间，发现Googlebot约13天即可重新抓取一半页面，而AI搜索爬虫明显更慢（OpenAI需28天，Perplexity超过90天），训练爬虫的时间则因运营商而异。 |
| [^16] | [From Category to Venue: Progressive Category-Collaborative Semantics Aligned Generative POI Recommendation](https://arxiv.org/abs/2611.41578) | 提出AlignGPR框架，通过双重类别-协同分词将POI类别知识和用户-POI协同语义编码进语义标识符，实现“类别→意图→行为”的渐进式语义对齐，弥合用户移动意图与行为模式间的脱节，提升基于大语言模型的生成式POI推荐效果。 |
| [^17] | [Where Should the Vectors Live? Locality-Aware Retrieval for RAG on Geo-Distributed SQL](https://arxiv.org/abs/2611.38297) | 该论文在地理分布式SQL数据库上比较了五种向量放置策略，发现近似最近邻搜索会显著放大网络距离——仅放置方式不同即可导致中位延迟相差112倍（6.4毫秒至700毫秒以上），而追求本地性的策略则需在数据新鲜度或写入延迟上付出代价。 |
| [^18] | [Decision Columns as an Index: Interpretable Embeddings for Explainable Entity Matching and Search](https://arxiv.org/abs/2611.27910) | 该论文提出用“决策列”（决策模型对自然语言问题给出的“是/否/未提及”校准答案）构建可解释嵌入，使相似度可精确分解为逐问题贡献、支持语义过滤与增量扩展，并在产品基准上取得与稠密嵌入相当的实体匹配效果，同时提供精确可审计的解释。 |
| [^19] | [Lightfoot: Graph Retrieval-Augmented Generation with Exact, Model-Free Document Deletion](https://arxiv.org/abs/2611.11010) | Lightfoot 是一种图检索增强生成系统，它将图中的每个实体、链接、事实和同义词边都定义为逐段落提取结果的确定性函数，从而实现无需语言模型调用的检索以及作为数据库事务的精确文档删除（在 11,402 段语料库上删除 10% 仅需 14 秒且结果与全新索引完全一致），解决了现有 GraphRAG 系统的模型调用成本和文档删除不精确问题。 |
| [^20] | [SPAR: Enhancing Industrial-Scale Generative POI Recommendation via Real-World Spatial Perception](https://arxiv.org/abs/2609.02062) | 论文提出SPAR统一框架，通过三个协同阶段将真实的城市空间知识（距离、方向、可达性）显式注入兴趣空间，解决现有生成式POI推荐方法预测结果偏离用户实时位置的问题。 |
| [^21] | [Multi-Decoder OneRec: Controllable Generative Retrieval for Multi-Objective Industrial Recommendation](https://arxiv.org/abs/2607.26500) | 提出Multi-Decoder OneRec框架，通过共享表示结合逐目标的LoRA专家隔离适配与协调解码，在统一生成式检索中实现多目标工业推荐的可控配额管理。 |
| [^22] | [KuaiLive-M3: A Multi-Modal, Multi-Domain, and Multi-Feedback Dataset for Live Streaming Recommendation](https://arxiv.org/abs/2607.24862) | 该论文发布了采集自快手的大规模直播推荐数据集KuaiLive-M3，首次同时涵盖多模态直播内容、短视频与直播间的跨领域用户交互以及显式与隐式相结合的多层级反馈，弥补了现有直播数据集的三大不足。 |
| [^23] | [Memorization in LLM-Based Generative Recommendation: Observations, Implications, and Improved Training](https://arxiv.org/abs/2606.17276) | 本研究揭示了基于大语言模型的生成式推荐系统存在显著的“一跳记忆”现象——其相对于传统基线的大部分性能提升，实际上来自可以通过记忆训练数据直接预测的目标物品，而非对预训练知识的真正泛化利用。 |
| [^24] | [Attention Calibration for Position-Fair Dense Retrieval](https://arxiv.org/abs/2606.02737) | 该论文提出一种带强度系数的注意力校准方法，缓解密集检索中嵌入表示偏向文本前部内容的位置偏差问题，同时将校准内存开销从数 GiB 降至 1 MiB 以下，显著提升相关片段位于文本后部时的检索性能。 |
| [^25] | [Personal Visual Memory from Explicit and Implicit Evidence](https://arxiv.org/abs/2605.28806) | 该论文针对图像中承载的显式与隐式个人信息，提出了一个个人视觉记忆基准，并设计了VisualMem混合视觉-文本架构，利用结构化个人视觉记忆模块而非简单的图像描述来增强文本记忆系统。 |
| [^26] | [DADF: A Distribution-Aware Debiasing Framework for Watch-Time Regression in Recommender Systems](https://arxiv.org/abs/2605.17863) | DADF是一个分布感知的第二阶段去偏框架，通过对冻结的观看时长预测器施加乘性修正、利用视频时长路由专门的修正专家并融入辅助互动表征，在不替换成熟第一阶段模型的前提下有效纠正短视频推荐系统对观看时长的高估与低估问题。 |
| [^27] | [One Score, Two Speeds: Selective Generation for Clinical Order Entry](https://arxiv.org/abs/2510.17614) | OG-RANK是一种双速临床医嘱重排序系统，通过单一模型的选择性生成机制，在提升医嘱首位一致率至56.1%的同时，将平均延迟从5.0秒降至2.7秒。 |

# 详细

[^1]: MESH：面向机密AI系统的高效准确企业信息多跳检索

    MESH: Towards Efficient and Accurate Multi-Hop Retrieval of Enterprise Information for Confidential AI Systems

    [https://arxiv.org/abs/2612.05915](https://arxiv.org/abs/2612.05915)

    MESH是一个在可信执行环境中运行的语义检索框架，通过将机密文档编译为链接知识页面与导航摘要，并由检索代理追踪未解决证据需求来引导有界迭代检索，实现了高效准确的机密多跳问答。

    

    企业AI应用通常需要将分布在多个机密文档中的信息连接起来，提供给第三方AI系统。为了降低隐私和安全风险，我们主张使用可信执行环境（TEE）在Agentic AI处理过程中保护这些知识，但TEE存在内存限制以及检索和推理延迟较高的问题。为此，我们提出了MESH（基于层次结构的多跳证据搜索），一个面向准确高效机密多跳问答的语义检索框架。MESH将源文档编译为相互链接的知识页面，保留源引用并记录新事实与先前事实之间的关联。随后，它将直接链接页面的重叠组总结为导航摘要，并使用混合词汇方法对其进行索引。在推理过程中，检索代理跟踪尚未解决的证据需求，并利用这些需求来引导有界迭代检索。

    arXiv:2612.05915v1 Announce Type: new  Abstract: Enterprise AI applications often require connecting information that is distributed across multiple confidential documents to third-party AI systems. To mitigate privacy and security risks, we advocate trusted execution environments (TEEs) for protecting this knowledge during Agentic AI processing, but TEEs come with memory constraints and higher latency for retrieval and inference. To this end, we present MESH (Multi-hop Evidence Search over Hierarchies), a semantic retrieval framework for accurate and efficient confidential multi-hop question answering. MESH compiles source documents into linked knowledge pages that retain source references and record how new facts relate to earlier ones. It then summarizes overlapping groups of directly linked pages into navigation summaries, which are indexed with hybrid lexical methods. During inference, the retrieval agent tracks unresolved evidence requirements and uses them to steer bounded itera
    
[^2]: HAFAR：面向LLM增强推荐系统的幻觉感知过滤与增强精炼方法

    HAFAR: Hallucination-Aware Filtering and Augmentation Refinement for LLM-Augmented Recommender Systems

    [https://arxiv.org/abs/2612.05834](https://arxiv.org/abs/2612.05834)

    提出HAFAR预训练过滤器，通过四类声明分类法、用户级H分数和三重门控机制，在LLM生成的合成用户画像进入推荐系统训练图之前，依据用户真实交互历史逐条审计其可信度，从而抑制模型幻觉并缓解增强带来的流行度偏差与长尾覆盖下降。

    

    arXiv:2612.05834v1 公告类型：交叉 摘要：大语言模型（LLM）越来越多地被用于生成合成用户画像，这些画像会成为推荐系统的训练边，然而这些画像中的偏好声明很少与用户自身的行为进行核对。我们提出了HAFAR（幻觉感知过滤与增强精炼），这是一个预训练过滤器，它会在任何合成边进入训练图之前，根据用户自身的交互历史对每一条LLM生成的声明进行审计。HAFAR结合了三个关键组件：基于显式证据函数构建的四类声明分类法（支持、矛盾、无法验证、标签不稳定）、针对每个用户的H分数，以及对用户可靠性、声明支持和跨种子稳定性进行把关的三重门控过滤器。在MovieLens-1M数据集上的实验表明，朴素的增强方法使平均推荐流行度（ARP）提高了62.1个单位，并使长尾覆盖率（LTC）降低了0.025（ARP的显著性p < 0.001），同时归一化折损累积增益（NDCG@10）提高了0.009。

    arXiv:2612.05834v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used to generate synthetic user profiles that become training edges for recommender systems, yet the preference claims in these profiles are rarely checked against the user's own behaviour. We propose HAFAR (Hallucination-Aware Filtering and Augmentation Refinement), a pre-training filter that audits each LLM-generated claim against the user's own interaction history before any synthetic edge enters the training graph. HAFAR combines a four-category claim taxonomy (Supported, Contradicted, Unverifiable, Label-Unstable) built on an explicit evidence function, a per-user H-score, and a three-gate filter on user reliability, claim support, and cross-seed stability. On MovieLens-1M, naive augmentation raises Average Recommendation Popularity (ARP) by 62.1 units and lowers Long-Tail Coverage (LTC) by 0.025 (p < 0.001 for ARP), while normalised discounted cumulative gain (NDCG@10) rises by 0.009,
    
[^3]: REMAIN：在流式自我中心视频中记忆上下文之外的信息

    REMAIN: Remembering Past the Context in Streaming Egocentric Video

    [https://arxiv.org/abs/2612.05562](https://arxiv.org/abs/2612.05562)

    REMAIN 通过语音和帧双键索引的无字幕长期记忆与局部流式窗口相结合，以低成本持续记忆多小时视频历史，并在证据超出当前窗口时将准确率提升 9.1 个百分点。

    

    流式视频理解在记忆效率与长时程保留之间面临根本性的权衡。现有的流式模型会丢弃或压缩久远的历史信息，从而丢失数小时前的上下文；而长视频记忆系统则不论是否有查询需求，都通过生成模型为每个片段生成字幕来保存历史。我们提出 REMAIN，它将局部流式窗口与无需字幕的长期记忆相结合。REMAIN 不使用字幕，而是通过两个互补的键——语音和帧——对过去的片段进行索引，并在一次模型调用中将检索到的片段与当前窗口一同读取。通过在写入阶段绕过密集字幕生成，REMAIN 能够以低成本持续写入记忆，同时随时准备回答查询。在 TeleEgo 的多小时自我中心视频流上，REMAIN 在证据位于窗口内的查询上保持了准确率，并在证据超出窗口时将准确率提升了 9.1 个百分点。在 EgoLifeQ

    arXiv:2612.05562v1 Announce Type: cross  Abstract: Streaming video understanding faces a fundamental trade-off between memory efficiency and long-horizon retention. Existing streaming models discard or compress distant history, losing context from hours earlier, whereas long-video memory systems preserve it by captioning every clip with a generative model regardless of query demand. We introduce REMAIN, which pairs a local streaming window with a caption-free long-term memory. Instead of captions, REMAIN indexes past clips by two complementary keys, speech and frames, and reads the retrieved clips with the current window in one model call. By bypassing dense captioning during ingestion, REMAIN writes memory continuously at low cost while remaining ready to answer a query at any moment. On TeleEgo's multi-hour egocentric streams, REMAIN preserves accuracy on queries whose evidence lies within the window, and improves accuracy by 9.1 points once the evidence falls outside it. On EgoLifeQ
    
[^4]: 面向内存受限稠密检索的比特感知缩放定律

    Bit-Aware Scaling Laws for Memory-Bounded Dense Retrieval

    [https://arxiv.org/abs/2612.05551](https://arxiv.org/abs/2612.05551)

    该论文提出了一个比特感知的缩放定律框架，联合建模嵌入维度、量化精度、模型规模、语料规模与内存预算，发现检索损失可分解为有效表示容量与不可消除的低比特失真底线，从而指导在固定内存预算下如何在维度与精度之间做出最优权衡。

    

    稠密检索系统将文档编码为固定维度的向量表示，这使得检索十分有效，但在网络规模下代价高昂。近期关于缩放定律的研究表明，检索质量随嵌入维度的增加可以预测地提升，然而实际部署的检索系统所受的约束不仅来自维度，还来自用于存储和搜索每个向量所占用的字节数。本文为内存受限的稠密检索建立了一个比特感知的缩放框架。我们联合建模嵌入维度、量化精度、模型规模、语料库规模和索引预算，并探讨系统应当将固定的内存预算用于增加维度还是提高精度。在多个模型家族、量化方案和检索设置上，我们发现检索损失最好通过将其分解为“有效表示容量”与“不可消除的低比特失真底线”来解释。该分解能够预测高维度低精度嵌入在何种情况下优于……（原文摘要在此处截断）

    arXiv:2612.05551v1 Announce Type: new  Abstract: Dense retrieval systems encode files into fixed-dimensional embeddings, making retrieval effective but expensive at web scale. Recent scaling-law work has shown that retrieval quality improves predictably with embedding dimension, yet deployed retrieval systems are constrained not by dimension alone but by the number of bytes used to store and search each vector. This paper develops a bit-aware scaling framework for memory-bounded dense retrieval. We jointly model embedding dimension, quantization precision, model size, corpus size, and index budget, and ask whether a system should spend a fixed memory budget on more dimensions or more precision. Across model families, quantization schemes, and retrieval settings, we find that retrieval loss is best explained by a decomposition into effective representation capacity and an irreducible low-bit distortion floor. This decomposition predicts when high-dimensional low-precision embeddings out
    
[^5]: Ontology-RAG：零LLM索引的主体-文档本体与接收者类型化VirtualSet遍历实现多跳推理

    Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning

    [https://arxiv.org/abs/2612.05414](https://arxiv.org/abs/2612.05414)

    Ontology-RAG提出了一种零LLM索引调用、基于主体-文档本体与接收者类型化VirtualSet遍历的多跳检索架构，在不牺牲精度的情况下大幅降低索引成本，并将三个多跳问答基准上的黄金链连通性提升至最高88.9%。

    

    多跳检索增强生成面临尖锐的成本-精度困境：平面检索会遗漏跨文档桥接信息，基于OpenIE的Graph-RAG需要数万次索引LLM调用，父节点增强的包含树被单一文档独占，而标准交叉编码器会降级未明确陈述的第二跳段落。我们提出Ontology-RAG，这是一种完全基于Entitir的可执行OntologyWorld与接收者类型化的Outline VirtualSet代数构建的通用检索架构。在零离线LLM调用的情况下，原始仓库可编译为规范化的12定义主体-文档本体，其句子级SubjectMention关联将完整黄金链连通性在MuSiQue、2WikiMultiHopQA和HotpotQA上分别提升至88.1%、69.1%和88.9%。在这一单一本体之上，Ontology-RAG提供两种模式：轻量模式通过残差门控二部图传播，在所有语料库上评估同一个固定的VirtualSet表达式，且查询阶段零LLM调用，并且……（原文摘要至此截断）

    arXiv:2612.05414v1 Announce Type: cross  Abstract: Multi-hop retrieval-augmented generation confronts a sharp cost-accuracy dilemma: flat retrieval misses cross-document bridges, OpenIE Graph-RAG invokes tens of thousands of indexing LLM calls, parent-boosted containment trees monopolize single documents, and standard cross-encoders demote unstated second-hop passages. We present Ontology-RAG, a generic retrieval architecture built purely on Entitir's executable OntologyWorld and receiver-typed Outline VirtualSet algebra. With zero offline LLM calls, raw repositories compile into a normalized 12-definition subject-document ontology whose sentence-scoped SubjectMention incidences raise complete gold-chain connectivity to 88.1%, 69.1%, and 88.9% on MuSiQue, 2WikiMultiHopQA, and HotpotQA. Over this single ontology, Ontology-RAG exposes two modes: Light Mode evaluates one fixed VirtualSet expression across every corpus with zero query LLM calls via residual-gated bipartite propagation and 
    
[^6]: EchoMem：评估长期对话助手中的隐式关联

    EchoMem: Evaluating Implicit Associations in Long-Term Conversational Assistants

    [https://arxiv.org/abs/2612.05380](https://arxiv.org/abs/2612.05380)

    提出了EchoMem基准，包含1,309个实例（对话历史长达193K token），基于调节焦点理论将隐式关联分为约束导向与优化导向两类九个子类型，并通过端到端评分与分阶段指标全面评估长期对话助手处理隐式关联的能力。

    

    记忆系统帮助对话助手利用过去的交互来个性化响应。然而，过去记忆与当前请求之间的联系往往未被明确说明，这种未言明的联系被称为隐式关联。现有基准测试所覆盖的隐式关联类型范围有限，且在记忆流水线各环节上的评估也较为有限。为弥补这些空白，我们提出了EchoMem，这是一个包含1,309个实例、对话历史长达193K token的基准。EchoMem借鉴调节焦点理论，将隐式关联组织为约束导向和优化导向两大类别，并细分为九个子类型。每个实例将一个当前请求与一个目标记忆以及一个桥接关系配对，用以解释为什么该记忆应当影响响应。在评估方面，针对每个实例的评分标准对端到端响应进行打分，同时分阶段指标评估记忆的保留、传递和利用。

    arXiv:2612.05380v1 Announce Type: new  Abstract: Memory systems help conversational assistants personalize responses using past interactions. However, the connection between a past memory and the current request is often unstated. This unstated connection is known as an implicit association. Existing benchmarks cover a limited range of implicit association types. They also provide limited evaluation across the memory pipeline. To address these gaps, we introduce EchoMem, a benchmark of 1,309 instances with conversation histories up to 193K tokens. Drawing on regulatory focus theory, EchoMem organizes implicit associations into constraint-oriented (C) and optimization-oriented (O) categories across nine subtypes. Each instance pairs a current request with a target memory and a bridging relation that explains why the memory should inform the response. For evaluation, instance-specific rubrics score end-to-end responses, while stage-wise metrics assess memory retention, delivery, and util
    
[^7]: AI爬虫多快抓取新页面：与Googlebot的配对比较

    How soon AI crawlers fetch new pages: a paired comparison with Googlebot

    [https://arxiv.org/abs/2612.05157](https://arxiv.org/abs/2612.05157)

    该论文首次在2,677个真实网站上大规模测量了八个AI爬虫抓取新页面的速度，通过Kaplan-Meier分析发现AI爬虫30天内仅能到达28%-65%的新页面，远低于Googlebot的80%-97%，揭示了AI系统索引和训练语料对新鲜内容的获取显著滞后。

    

    网站上的新页面（例如产品或文章），只有在AI系统的爬虫抓取之后，才能进入该系统自己的索引或训练语料库。AI爬虫如何发现和选择页面尚无文档记录，而已发表的关于它们多快抓取新页面的唯一测量仅涵盖单个网站。在这项工作中，我们测量了八个AI爬虫和两个搜索爬虫是否以及何时抓取一个网站的新页面，采用Kaplan-Meier方法对首次抓取时间进行分析，并与智能手机版Googlebot在同一页面上进行配对比较，研究对象涵盖2025年2月至2026年9月期间2,677个Prerender客户账户。在30天内，AI搜索爬虫在中位数网站上可到达28%至47%的新页面，训练类爬虫到达31%至65%，而Googlebot在同一页面上到达80%至97%，用户触发的抓取器ChatGPT-User到达22%。爬虫所到达的大部分页面都是在第一天到达的；到第180天它会再增加12到17个百分点，但差距……

    arXiv:2612.05157v1 Announce Type: cross  Abstract: A new page on a website, such as a product or an article, can enter an AI system's own index or training corpus only after the system's crawler has fetched it. How AI crawlers find and choose pages is undocumented, and the only published measurement of how soon they fetch new pages covers a single website. In this work, we measure whether and when eight AI crawlers and two search crawlers fetch a site's new pages, using a Kaplan-Meier analysis of the time to first fetch, paired with smartphone Googlebot on the same pages, on 2,677 Prerender customer accounts from February 2025 to September 2026. Within 30 days, the AI search crawlers reach 28 to 47% of the new pages on the median site and the training crawlers 31 to 65%, against 80 to 97% for Googlebot on the same pages, and the user-triggered fetcher ChatGPT-User reaches 22%. Most of what a crawler reaches, it reaches on the first day; by day 180 it adds 12 to 17 points, but the gap t
    
[^8]: 超越后期融合：面向多模态生成式推荐的相互批判与可撤销解码

    Beyond Late Fusion: Reciprocal Critique and Revocable Decoding for Multimodal Generative Recommendation

    [https://arxiv.org/abs/2612.04884](https://arxiv.org/abs/2612.04884)

    提出轻量级监督插件RECAP，通过相互证据批判定位多模态生成中的首个分歧点并撤销修复错误后缀，突破了传统后期融合无法覆盖的召回盲区，显著提升多模态生成式推荐效果。

    

    多种多模态生成式推荐器采用交叉条件目标来训练文本与视觉语义标识符（SID）预测，然而标准推理过程仅生成模态特定的候选并对完整列表进行融合，而不对个别决策进行批判。在SynGR数据集上，原生Top-10的遗漏中有近一半位于四个宽度为20的正向与反向束的并集之外，超出了固定集合重排序所能覆盖的范围。我们提出了RECAP（带可操作前缀修复的相互证据批判），一个参数量仅6.1M的监督式修正插件，可为冻结的骨干模型提供兼容的相互接口。该插件定位第一个可能的分歧点，在没有可信的合法替代方案时选择弃权，否则在更新后的证据下撤销并修复依赖的后缀。修复后的提案由原生模型重新评分，并在融合过程保持不变的前提下，竞争进入原始固定宽度的束中。在MQL4GRec、MACRec和SynGR等数据集上的实验（原文摘要在此处截断）。

    arXiv:2612.04884v1 Announce Type: new  Abstract: Several multimodal generative recommenders are trained with cross-conditioned objectives for textual and visual semantic identifier (SID) prediction, yet standard inference generates modality-specific candidates and fuses completed lists without critiquing individual decisions. On SynGR, nearly half of native Top-10 misses lie outside the union of four width-20 direct and reciprocal beams, beyond fixed-set reranking. We introduce RECAP (Reciprocal Evidence Critique with Actionable Prefix Repair), a 6.1M-parameter supervised correction plug-in for frozen backbones with compatible reciprocal interfaces. It localizes the first likely divergence, abstains without a credible legal alternative, and otherwise revokes and repairs the dependent suffix under refreshed evidence. Repaired proposals are rescored by the native model and compete for inclusion in the original fixed-width beam before unchanged fusion. Across MQL4GRec, MACRec, and SynGR o
    
[^9]: CURE：面向非重叠用户跨域推荐的耦合用户分组强化学习

    CURE: Coupled User-Grouped Reinforcement Learning for Cross-Domain Recommendation with Non-Overlapping Users

    [https://arxiv.org/abs/2612.04785](https://arxiv.org/abs/2612.04785)

    该论文提出了基于LLM的CURE框架，通过智能体流程构建跨域伪监督，并利用用户级联合归一化将域内与跨域梯度更新耦合，在用户完全不重叠、缺乏真实标注的跨域推荐场景中实现有效的跨域学习。

    

    跨域推荐对于在多服务平台上实现交叉销售至关重要；然而，用户重叠度有限以及严格的跨服务数据共享限制，往往导致跨域学习缺乏甚至完全没有真实标注监督。为弥合这一差距，我们提出了一种基于大语言模型（LLM）的框架，用于非重叠用户场景下的跨域推荐。首先，我们提出了一个智能体式流程，通过利用用户的源域历史来生成目标域物品推荐，从而构建在非重叠用户场景下原本无法获得的跨域伪监督。基于该数据集，我们进一步提出了耦合用户分组强化学习，它通过用户级联合归一化在域内与跨域梯度更新之间引入耦合，从而利用可靠的域内信号来校准合成的跨域更新。我们提供了理论分析，表明u……（原文摘要到此截断）

    arXiv:2612.04785v1 Announce Type: cross  Abstract: Cross-Domain Recommendation is essential for enabling cross-sell in multi-service platforms; however, limited user overlap and strict cross-service data-sharing constraints often result in little to no ground-truth supervision for cross-domain learning. To bridge this gap, we propose an LLM-based framework for cross-domain recommendation in the non-overlapping user scenario. First, we propose an agentic pipeline that constructs cross-domain pseudo supervision, which is unavailable in the non-overlapping user scenario, by leveraging a user's source-domain history to generate a target-domain item recommendation. Using this dataset, we further propose Coupled User-GRouped REinforcement Learning (CURE), which induces coupling between in- and cross-domain gradient updates via user-level joint normalization, thereby calibrating synthetic cross-domain updates against reliable in-domain signals. We provide a theoretical analysis showing that u
    
[^10]: 有向上游学习：为冻结的推荐系统引导辅助模型

    Directed Upstream Learning: Steering Auxiliary Models for Frozen Recommenders

    [https://arxiv.org/abs/2612.04678](https://arxiv.org/abs/2612.04678)

    提出有向上游学习（DUL）方法，在下游推荐排序器保持冻结的前提下，通过推荐监督引导并结合语义锚点与几何锚点约束，将独立开发的上游模型适配为对下游的补充，避免了直接微调导致的过度特化问题，并在4个下游架构和13个数据集的全部52种设置中均取得性能提升。

    

    成熟的推荐系统依赖于对线上服务至关重要的排序器，而重新训练这些排序器成本高昂或风险较大。我们研究了与常规适配问题相反的情形：下游排序器保持冻结，而独立开发的上游模型通过轻量级的加性接口进行适配以补充下游。在推荐目标上直接微调上游是自然的解决方案，但我们发现这会使上游过度特化为针对特定排序器的修正，抹除可解码的语义、扭曲表示的几何结构，并带来不稳定的收益。有向上游学习（Directed Upstream Learning, DUL）则将推荐监督作为适配的方向，同时利用语义锚点保持上游自身任务的可解性，利用几何锚点限制其偏离预训练的几何结构。在四个冻结的下游架构以及覆盖2K至2M用户的十三个数据集上，DUL在全部52种实验设置中均优于仅使用下游的基线。

    arXiv:2612.04678v1 Announce Type: new  Abstract: Mature recommendation systems rely on serving-critical rankers that are costly or risky to retrain. We study the reverse of the usual adaptation problem: the downstream ranker stays frozen, while an independently developed upstream is adapted to complement it through a lightweight additive interface. Fine-tuning the upstream on the recommendation objective is the natural solution, but we find that it over-specializes the upstream into a ranker-specific correction, erasing decodable semantics, distorting representation geometry, and yielding unstable gains. Directed Upstream Learning (DUL) instead uses recommendation supervision as the direction of adaptation, while a semantic anchor keeps the upstream's own task solvable and a geometric anchor limits drift from the pretrained geometry. Across four frozen downstream architectures and thirteen datasets spanning 2K to 2M users, DUL improves the downstream-only baseline in all 52 settings an
    
[^11]: 多模态检索中测试时推理的幻象

    The Illusion of Test-Time Reasoning in Multimodal Retrieval

    [https://arxiv.org/abs/2612.04601](https://arxiv.org/abs/2612.04601)

    研究揭示多模态检索中推理嵌入模型的收益大多不显著且集中于视频检索任务，简单的免训练嵌入均值中心化即可消除大部分收益，表明模型并不真正需要其生成的推理链。

    

    推理型嵌入模型在生成多模态嵌入之前会先产生一段思维链，并在 MMEB-V2 和 RMIR 等基准上报告了性能提升，但代价是巨大的训练和推理成本。我们探究这些收益从何而来，以及它们是否真正显著。在五个开源推理嵌入模型和所有 MMEB-V2 任务上，我们对比了每个模型在使用与不使用其自身推理时的表现。这些收益很小且集中在视频检索和时刻检索上，而对嵌入进行免训练的均值中心化处理即可消除其中很大一部分：在中心化之前，五个模型中只有三个的提升在统计上显著，中心化之后仅剩两个。中心化在视频任务以及模型训练数据之外的任务上帮助最大，在这些场景中，嵌入中存在的共享偏移量会使模型偏向高频候选而非正确答案。我们还发现移除推理痕迹的代价很小，这表明模型虽然会“阅读”自己的推理，但并不严格依赖它。

    arXiv:2612.04601v1 Announce Type: cross  Abstract: Reasoning embedders generate a chain of thought before producing a multimodal embedding, and report gains on benchmarks such as MMEB-V2 and RMIR at a large training and inference cost. We ask where these gains come from, and whether they are truly significant. Across five open reasoning embedders and all MMEB-V2 tasks, we compare each checkpoint with and without its own reasoning. The gains are small and concentrated in Video and Moment Retrieval, and a training-free mean-centering of the embeddings removes a large part of them: they are statistically significant for only three of the five models before centering and for two after. Centering helps most on video and on tasks outside the models' training data, where a shared offset in the embeddings favors frequent candidates over the correct ones. We find that removing the reasoning trace costs little, showing how models read their reasoning but do not strictly need it. Feeding the embe
    
[^12]: 一种与游戏深度集成的端侧游戏助手

    A Game-Integrated On-Device Gaming Assistant

    [https://arxiv.org/abs/2612.04595](https://arxiv.org/abs/2612.04595)

    本文提出了一种直接读取游戏引擎状态、基于开发者文档并在端侧本地运行的游戏助手，利用小型大语言模型结合混合检索与动态游戏状态查询两种工具，以低成本动态辅助新手玩家学习复杂策略游戏。

    

    策略游戏叠加了大量复杂且相互关联的机制，使新玩家面临陡峭的学习曲线。传统的游戏引导方式虽然可以缓解部分学习障碍，但随着游戏的不断演进，这些方式往往是静态的且维护成本高昂。近期的第三方游戏助手旨在提供更动态的辅助，但它们通常依赖昂贵的视觉模型，并且往往依赖准确度未经核实的社区来源。为了解决这些局限性，我们提出了一种端侧游戏助手，它直接从游戏引擎读取游戏状态，利用开发者编写的文档，并在本地运行以保持较低的查询成本。我们提出了一种智能体架构，其中一个小型端侧大语言模型借助两个工具迭代地进行规划、查询并完善其回答：一个是基于预处理游戏数据的混合检索管道，另一个是用于查询动态游戏数据的游戏状态检索工具。我们讨论了该架构的实现方式……

    arXiv:2612.04595v1 Announce Type: new  Abstract: Strategy games layer many complex, interconnected mechanics, resulting in steep learning curves for new players. Traditional onboarding approaches can alleviate some of these learning barriers, but they are often static and expensive to maintain as the game evolves. Recent third-party game assistants aim to provide more dynamic assistance. However, they often rely on expensive vision models and tend to depend on community sources of unverified accuracy. To address these limitations, we propose an on-device game assistant that reads game state directly from the engine, draws on developer-authored documentation, and runs locally to keep query cost low. We present an agentic architecture in which a small on-device LLM iteratively plans, queries, and refines its response using two tools: a hybrid retrieval pipeline over preprocessed game data and a game state retrieval tool for querying dynamic game data. We discuss how we implemented the ar
    
[^13]: Good Papers：判断哪些研究论文值得阅读

    Good Papers: Telling Which Research Papers Are Worth Reading

    [https://arxiv.org/abs/2612.04552](https://arxiv.org/abs/2612.04552)

    提出了开源网站Good Papers，以20个AI审稿人角色的即时评分作为先验，结合带防操纵机制的读者投票，为每篇机器学习新论文生成“是否值得阅读”的0-100%分数，并通过多智能体辩论解释评分理由。

    

    机器学习领域如今每月产出数千篇论文，然而研究者用来决定阅读哪些论文的信号要么迟缓（引用量）、要么粗糙（录用与否的决定）、要么被推广行为左右（点赞数和社交媒体）。我们提出了Good Papers，一个开源网站，它为每篇新论文回答一个问题：这篇论文值得读吗？每篇论文会从两个互补的来源获得一个0-100%的分数和一个简单标签。一个由20个审稿人角色组成的AI评审团，每个角色以校准好的阈值回答一个具体而狭窄的问题，在论文刚出现时就对其进行评分，并充当先验。随后由读者接手，投票“值得阅读”或“不适合我”，并配备防止自我推广、拉帮结派投票和从众效应的保障机制：利益冲突过滤、声誉权重、基于bridging的聚合方式，以及在分数揭晓前完成投票。系统还通过一场多智能体讨论——由持相反结论的角色对每篇论文展开辩论——来解释每个分数的由来。

    arXiv:2612.04552v1 Announce Type: new  Abstract: Machine learning now produces thousands of papers a month, yet the signals researchers use to choose what to read are slow (citations), coarse (accept-or-reject decisions) or driven by promotion (upvotes and social media). We present Good Papers, an open-source website that answers one question for each new paper: is it worth reading? Each paper receives a 0-100% score and a plain label from two complementary sources. An AI panel of 20 reviewer personas, each answering one narrow question with a calibrated threshold, rates every paper the moment it appears and serves as a prior. Readers then take over by voting "Worth reading" or "Not for me", with safeguards against self-promotion, bloc voting and herding: conflict-of-interest filtering, reputation weights, bridging-based aggregation and voting before the score is revealed. A multi-agent discussion, in which personas with opposing verdicts debate each paper, explains every score. The li
    
[^14]: 面向工业推荐的高效业务可控自回归重排

    Efficient Business-Controllable Autoregressive Re-ranking for Industrial Recommendation

    [https://arxiv.org/abs/2612.04447](https://arxiv.org/abs/2612.04447)

    该论文提出一种业务可控、掩码驱动的判别式自回归重排框架，通过动态注意力与可行性掩码编码依赖关系、统一静态服务图与跨轮缓存优化推理效率、以及非对角Transformer缓解自环主导问题，在保留显式评分以支持业务控制的同时解决了工业推荐生成式重排的延迟瓶颈。

    

    生成式重排将每个决策条件化于先前已选物品之上，从而实现具备上下文感知能力的列表建模。然而工业部署面临两大障碍：一是业务控制需要显式的候选级评分，二是每一轮需要对数百个候选物品进行打分，使投影和注意力计算成为延迟瓶颈。本文提出了一种业务可控的、掩码驱动的判别式自回归重排框架。该框架保留了显式评分，并将业务系数和在线控制表示为模型输入。动态注意力与可行性掩码编码了自回归依赖关系以及业务兼容的候选选择。多轮预测、规则执行与选择在统一的静态服务图中运行，从而实现图级别的优化。跨轮缓存机制可复用轮次不变的投影计算。对于更深的网络层，非对角Transformer（Off-Diagonal Transformer, ODT）通过移除候选侧的键值投影来缓解自环主导问题。

    arXiv:2612.04447v1 Announce Type: cross  Abstract: Generative re-ranking conditions each decision on previously selected items, enabling context-aware list modeling. Industrial deployment faces two barriers: business controls require explicit candidate-level scores, and scoring hundreds of candidates at every round makes projection and attention a latency bottleneck.   We propose a business-controllable, mask-driven discriminative auto-regressive (AR) re-ranking framework. It preserves explicit scores and represents business coefficients and online controls as model inputs. Dynamic attention and feasibility masks encode AR dependencies and business-compatible candidate selection. Multi-round prediction, rule execution, and selection run in a unified static serving graph, enabling graph-level optimization. Cross-round caching reuses round-invariant projections. For deeper layers, the Off-Diagonal Transformer (ODT) mitigates Self-Loop Dominance by removing candidate-side key-value projec
    
[^15]: AI爬虫的重新抓取时间：与Googlebot的配对比较

    Refetch times of AI crawlers: a paired comparison with Googlebot

    [https://arxiv.org/abs/2612.02670](https://arxiv.org/abs/2612.02670)

    该研究首次通过Kaplan-Meier生存分析量化了AI爬虫重新抓取页面的时间，发现Googlebot约13天即可重新抓取一半页面，而AI搜索爬虫明显更慢（OpenAI需28天，Perplexity超过90天），训练爬虫的时间则因运营商而异。

    

    AI答案引擎通过三种类型的爬虫来了解网络：训练爬虫为未来的模型收集页面，搜索爬虫保持引擎索引的最新状态，以及用户抓取器在用户提示触发时检索页面。当发布者更改了某个页面后，答案引擎只有在这些爬虫之一重新抓取该页面之后才能展示这一更改。以往的研究分析了请求次数和不同页面的数量，但尚无研究测量爬虫重新抓取一个页面所需的时间。在这项工作中，我们使用Kaplan-Meier生存分析测量了十个爬虫（包括八个AI爬虫）在Prerender客户网站上的重新抓取时间，并将其与相同月份、相同域名上的Googlebot进行比较。在典型客户的网站上，Googlebot在13天内就会重新抓取其一半的页面。AI搜索爬虫则较慢：OpenAI的爬虫需要28天，Perplexity的爬虫超过90天。训练爬虫则因运营商而异，从6天到（原文在此处截断）……

    arXiv:2612.02670v1 Announce Type: cross  Abstract: AI answer engines learn about the web through three types of crawlers: training crawlers collect pages for future models, search crawlers keep the engine's index up-to-date, and user fetchers retrieve a page when a user's prompt triggers it. When a publisher changes a page, an answer engine can show the change only after one of these crawlers fetches the page again. Previous works have analyzed request counts and distinct pages, but none have measured how long a crawler takes to refetch a page. In this work, we measure the refetch time of ten crawlers (including eight AI crawlers) on Prerender customer sites using a Kaplan-Meier survival analysis, and compare it with Googlebot on the same domains in the same months. Googlebot fetched half of its pages again within 13 days on a typical customer's site. AI search crawlers are slower: OpenAI's took 28 days and Perplexity's more than 90. Training crawlers differ by operator, from 6 days fo
    
[^16]: 从类别到场所：渐进式类别-协同语义对齐的生成式POI推荐

    From Category to Venue: Progressive Category-Collaborative Semantics Aligned Generative POI Recommendation

    [https://arxiv.org/abs/2611.41578](https://arxiv.org/abs/2611.41578)

    提出AlignGPR框架，通过双重类别-协同分词将POI类别知识和用户-POI协同语义编码进语义标识符，实现“类别→意图→行为”的渐进式语义对齐，弥合用户移动意图与行为模式间的脱节，提升基于大语言模型的生成式POI推荐效果。

    

    下一个兴趣点（POI）推荐是基于位置服务中的一项基础任务。近年来，基于大语言模型（LLM）的生成式方法取得了令人瞩目的进展。然而，现有的基于LLM的方法往往忽视POI类别作为用户移动意图的直接载体，并忽视用户与POI之间的协同语义，导致用户的移动意图与其行为模式之间产生脱节。为解决这一问题，我们提出了AlignGPR——一个用于基于LLM的生成式POI推荐的渐进式协同语义对齐框架，该框架捕捉“POI类别→移动意图→行为模式”的深层语义关联。AlignGPR引入了双重类别-协同分词机制，通过残差量化将类别知识和协同信号编码到POI与用户的语义标识符（SID）中。所得到的SID前缀在很大程度上保留了类别信息……

    arXiv:2611.41578v1 Announce Type: cross  Abstract: Next Point-of-Interest (POI) recommendation is a fundamental task in location-based services. Recently, large language model (LLM)-based generative methods have shown promising progress. However, existing LLM-based methods often overlook POI categories as direct carriers of user mobility intents and neglect collaborative semantics between users and POIs, leading to a disconnect between users' mobility intents and their behavioral patterns. To address this issue, we propose AlignGPR, a progressive collaborative-semantic aligned framework for LLM-based generative POI recommendation, which captures the deep semantic association of POI category $\rightarrow$ mobility intent $\rightarrow$ behavioral pattern. AlignGPR introduces Dual Category-Collaborative Tokenization to encode category knowledge and collaborative signals into POI and user semantic identifiers (SIDs) via residual quantization. The resulting SID prefixes largely preserve cat
    
[^17]: 向量应该存放在哪里？地理分布式SQL上面向RAG的局部性感知检索

    Where Should the Vectors Live? Locality-Aware Retrieval for RAG on Geo-Distributed SQL

    [https://arxiv.org/abs/2611.38297](https://arxiv.org/abs/2611.38297)

    该论文在地理分布式SQL数据库上比较了五种向量放置策略，发现近似最近邻搜索会显著放大网络距离——仅放置方式不同即可导致中位延迟相差112倍（6.4毫秒至700毫秒以上），而追求本地性的策略则需在数据新鲜度或写入延迟上付出代价。

    

    企业级检索增强生成（RAG）越来越多地在地理分布式SQL数据库中运行向量搜索，在这种环境中语料库是新鲜的、事务性的，并且受数据驻留规则约束。向量相对于其用户的位置决定了检索延迟、新鲜度和合规性。我们在一个可商用的地理分布式SQL数据库的三区域部署上，通过模拟广域网延迟并使用其原生向量索引，比较了五种放置策略：集中式表、从副本读取、全局表，以及全局搜索或本地搜索的本地区域分区。工作负载为20,963个SQuAD段落配合真实问题。近似最近邻搜索会放大网络距离：一次远程top-10查询在其本地成本之外额外消耗4.2次往返，因此仅在放置策略不同的情况下，中位延迟跨越6.4毫秒至700毫秒以上（112倍）。而本地策略则需在别处付出代价，如数据过时、写入延迟或混合问题。

    arXiv:2611.38297v1 Announce Type: cross  Abstract: Enterprise retrieval-augmented generation (RAG) increasingly runs vector search inside geo-distributed SQL databases, where the corpus is fresh, transactional, and subject to data-residency rules. Where the vectors live relative to their users then decides retrieval latency, freshness, and compliance. We compare five placement strategies on a three-region deployment of a commercially available geo-distributed SQL database with emulated wide-area latency and its native vector index: a centralized table, follower reads, a global table, and home-region partitioning searched globally or locally. The workload is 20,963 SQuAD passages with real questions. Approximate nearest neighbor search amplifies network distance: a remote top-10 query costs 4.2 round trips beyond its local cost, so medians span 6.4 ms to over 700 ms (112x) across strategies that differ only in placement. Local strategies pay elsewhere, in staleness, write latency, or mi
    
[^18]: 决策列作为索引：面向可解释实体匹配与搜索的可解释嵌入

    Decision Columns as an Index: Interpretable Embeddings for Explainable Entity Matching and Search

    [https://arxiv.org/abs/2611.27910](https://arxiv.org/abs/2611.27910)

    该论文提出用“决策列”（决策模型对自然语言问题给出的“是/否/未提及”校准答案）构建可解释嵌入，使相似度可精确分解为逐问题贡献、支持语义过滤与增量扩展，并在产品基准上取得与稠密嵌入相当的实体匹配效果，同时提供精确可审计的解释。

    

    业务数据系统必须判断记录是否指向同一实体，并检索出满足那些决定性属性并不明确的请求的记录。随着智能体对这些记录执行操作，这两项任务都需要可审计的理由。稠密嵌入虽然表现良好，但其坐标不透明、无法按语义过滤，且要添加新属性就必须对整个语料库重新编码。我们提出由决策列构建的可解释嵌入：每一列存储一个决策模型对某个自然语言问题的校准答案，取值为“是”、“否”或“未提及”。一条记录的嵌入就是它在有序问题集上的一组答案。相似度可以精确分解为逐问题的贡献，而新增问题只会增加坐标、不会改变已有坐标。在公开的产品基准测试中，在“先检索后验证”的实体匹配器中，问题空间检索在统计意义上与稠密候选生成相当，同时还能提供精确的解释。

    arXiv:2611.27910v1 Announce Type: cross  Abstract: Business data systems must determine whether records refer to the same entity and retrieve records satisfying requests whose decisive properties are implicit. As agents act on these records, both tasks require auditable reasons. Dense embeddings perform well but offer opaque coordinates, cannot be filtered by meaning, and require corpus re-encoding to add new properties. We propose interpretable embeddings built from decision columns: each column stores a decision model's calibrated answer to a natural-language question, with outcomes yes, no, or not stated. A record's embedding is its answers across an ordered set of questions. Similarity decomposes exactly into per-question contributions, and new questions add coordinates without altering existing ones.   On public product benchmarks, question-space retrieval matches dense candidate generation statistically in a retrieve-then-verify entity matcher, while providing exact explanations 
    
[^19]: Lightfoot：具有精确、无模型文档删除功能的图检索增强生成

    Lightfoot: Graph Retrieval-Augmented Generation with Exact, Model-Free Document Deletion

    [https://arxiv.org/abs/2611.11010](https://arxiv.org/abs/2611.11010)

    Lightfoot 是一种图检索增强生成系统，它将图中的每个实体、链接、事实和同义词边都定义为逐段落提取结果的确定性函数，从而实现无需语言模型调用的检索以及作为数据库事务的精确文档删除（在 11,402 段语料库上删除 10% 仅需 14 秒且结果与全新索引完全一致），解决了现有 GraphRAG 系统的模型调用成本和文档删除不精确问题。

    

    基于图的检索增强生成（GraphRAG）提升了多跳问答能力，但已部署的系统还需承担研究对比中很少被测量的成本：查询时的模型调用、图的构建以及正确地删除文档。我们提出了 Lightfoot，这是一种 GraphRAG 系统，其中每个实体、链接、事实和同义词边都是携带块级溯源信息的逐段落提取结果的确定性函数。检索过程无需调用语言模型，索引过程每个段落仅需一次调用，而删除文档则是一个无需模型调用的数据库事务：在包含 11,402 个段落的语料库上删除 10% 的文档仅需 14 秒，之后得到的图与对剩余文档重新构建的新索引完全一致。在一个包含大量近似重复名称的语料库上，HippoRAG 2 的同义词列表上限导致其结果比重建少 565 条边，而 Lightfoot 始终保持精确。在 MuSiQue 和 2WikiMultiHopQA 的保留测试问题上，使用相同的提取、嵌入和答案模型……

    arXiv:2611.11010v2 Announce Type: replace  Abstract: Graph-based retrieval-augmented generation (GraphRAG) improves multi-hop question answering, but deployed systems pay costs that research comparisons rarely measure: model calls at query time, building the graph, and removing documents correctly. We present Lightfoot, a GraphRAG system in which every entity, link, fact and synonym edge is a deterministic function of per-passage extractions that carry chunk-level provenance. Retrieval makes no language-model call, indexing makes one per passage, and deleting a document is a database transaction with no model calls: 14 seconds for 10% of an 11,402-passage corpus, after which the graph is identical to a fresh index of the surviving documents. On a corpus of near-duplicate names, HippoRAG 2's capped synonym lists leave 565 fewer edges than a rebuild, while Lightfoot remains exact. Under identical extraction, embedding and answer models on held-out questions of MuSiQue, 2WikiMultiHopQA an
    
[^20]: SPAR：通过真实世界空间感知增强工业级生成式POI推荐

    SPAR: Enhancing Industrial-Scale Generative POI Recommendation via Real-World Spatial Perception

    [https://arxiv.org/abs/2609.02062](https://arxiv.org/abs/2609.02062)

    论文提出SPAR统一框架，通过三个协同阶段将真实的城市空间知识（距离、方向、可达性）显式注入兴趣空间，解决现有生成式POI推荐方法预测结果偏离用户实时位置的问题。

    

    生成式兴趣点（POI）推荐通过自回归方式生成目标POI的语义ID（SID），为基于位置的服务展现了巨大前景，因为只有用户能够实际到达的推荐才有价值。然而，现有方法在由行为序列和协同信号定义的兴趣空间中运作，地理信息仅作为SID的文本属性存在，缺乏显式机制来学习或保留城市地点之间在距离、方向和可达性上的关系；因此其预测虽然在行为上合理，却往往偏离用户的实时位置。我们认为此类服务需要将真实的城市空间知识注入兴趣空间，而非仅从行为中推断地理信息。为此，我们提出SPAR——一个统一框架，其三个协同阶段共同构建、培育并保留城市空间知识：(1) 在分词层面，Spatially-I（摘要原文在此处被截断）

    arXiv:2609.02062v1 Announce Type: new  Abstract: Generative Point-of-Interest (POI) recommendation, autoregressively generating a target POI's semantic ID (SID), holds great promise for Location-Based Services, where a recommendation helps only if the user can reach it. Yet, existing methods operate within an interest space defined by behavior sequences and collaborative signals, where geography enters only as a textual attribute of the SID, leaving no explicit mechanism to learn or preserve how urban places are related by distance, direction, and reachability; their predictions are thus behaviorally plausible yet far from the user's real-time location. We argue that such services require injecting real urban spatial knowledge into the interest space, rather than inferring geography from behavior alone. Hence, we propose SPAR, a unified framework whose three synergistic stages jointly construct, cultivate, and preserve urban spatial knowledge: (1) at the tokenization level, Spatially-I
    
[^21]: 多解码器OneRec：面向多目标工业推荐的可控生成式检索

    Multi-Decoder OneRec: Controllable Generative Retrieval for Multi-Objective Industrial Recommendation

    [https://arxiv.org/abs/2607.26500](https://arxiv.org/abs/2607.26500)

    提出Multi-Decoder OneRec框架，通过共享表示结合逐目标的LoRA专家隔离适配与协调解码，在统一生成式检索中实现多目标工业推荐的可控配额管理。

    

    工业推荐系统通过为目标特定的召回路径分配显式配额来构建候选池。这种设计虽然提供了配额控制能力，但随着路径数量的增长，建模、训练与线上服务日益碎片化。基于语义ID的生成式检索提供了一种统一的替代方案，然而单一解码器会将不同目标的策略相互纠缠，并限制候选集合的互补性。我们提出Multi-Decoder OneRec，这是一个将共享表示、隔离的目标适配与协调解码相结合的可控框架。所有目标共享一个用户-上下文模块和通用解码器，同时每个目标额外附加一个隔离的、参数高效的LoRA专家。在训练阶段，基于曝光样本的下一词预测（NTP）用于更新共享基座模型，目标过滤的NTP用于更新基于事件的专家，KL正则化的策略优化用于更新观看时长专家；梯度路由对各目标进行隔离……

    arXiv:2607.26500v2 Announce Type: replace  Abstract: Industrial recommender systems build candidate pools by assigning explicit quotas to objective-specific retrieval routes. This design offers quota control but increasingly fragments modeling, training, and serving as the route set grows. Semantic-ID-based generative retrieval provides a unified alternative, yet a single decoder entangles objective policies and limits candidate complementarity. We propose Multi-Decoder OneRec, a controllable framework that combines shared representations, isolated objective adaptation, and coordinated decoding. All objectives share a user-context module and the General Decoder, while each objective adds an isolated, parameter-efficient LoRA expert. During training, exposure-sample next-token prediction (NTP) updates the shared base, target-filtered NTP updates the event-based experts, and Kullback-Leibler (KL)-regularized policy optimization updates the Watch-time expert; gradient routing isolates the
    
[^22]: KuaiLive-M3：面向直播推荐的多模态、多领域、多反馈数据集

    KuaiLive-M3: A Multi-Modal, Multi-Domain, and Multi-Feedback Dataset for Live Streaming Recommendation

    [https://arxiv.org/abs/2607.24862](https://arxiv.org/abs/2607.24862)

    该论文发布了采集自快手的大规模直播推荐数据集KuaiLive-M3，首次同时涵盖多模态直播内容、短视频与直播间的跨领域用户交互以及显式与隐式相结合的多层级反馈，弥补了现有直播数据集的三大不足。

    

    现有的公开直播数据集存在三大主要局限：它们对随时间演变的多模态直播内容的获取有限，忽视了用户在短视频与直播之间的跨领域交互，并且仅包含隐式行为信号，缺乏能够捕捉用户感知内容质量与满意度的显式反馈。这些局限导致现有基准无法真实反映现实世界的直播场景，也阻碍了直播推荐领域的全面研究。为了解决这些局限，我们推出了KuaiLive-M3，一个面向直播推荐的多模态、多领域、多反馈数据集，其数据采集自中国领先的直播与短视频平台快手。KuaiLive-M3涵盖21,938名用户，包含3,500万次直播交互和1.11亿次短视频交互，具有细粒度时间戳和多样化的用户交互信息。

    arXiv:2607.24862v2 Announce Type: replace  Abstract: Existing public live streaming datasets suffer from three major limitations: they provide limited access to temporally evolving multimodal live content, overlook users' cross-domain interactions between short videos and live streams, and contain only implicit behavioral signals without explicit feedback that captures users' perceived content quality and satisfaction. These limitations prevent existing benchmarks from faithfully reflecting real-world live streaming scenarios and hinder comprehensive research on live streaming recommendation. To address these limitations, we introduce KuaiLive-M3, a multi-modal, multi-domain, and multi-feedback dataset for live streaming recommendation, collected from Kuaishou, a leading live streaming and short video platform in China. KuaiLive-M3 covers 21,938 users and contains 35 million live streaming interactions and 111 million short video interactions, with fine-grained timestamps and diverse u
    
[^23]: 基于大语言模型的生成式推荐中的记忆化现象：观察、启示与改进训练

    Memorization in LLM-Based Generative Recommendation: Observations, Implications, and Improved Training

    [https://arxiv.org/abs/2606.17276](https://arxiv.org/abs/2606.17276)

    本研究揭示了基于大语言模型的生成式推荐系统存在显著的“一跳记忆”现象——其相对于传统基线的大部分性能提升，实际上来自可以通过记忆训练数据直接预测的目标物品，而非对预训练知识的真正泛化利用。

    

    生成式推荐（GR）已成为推荐系统领域一个颇有前景的研究方向。近年来，大语言模型（LLM）被越来越多地应用于生成式推荐，因为其丰富的预训练知识有望帮助模型超越传统面向记忆的基线方法所能捕捉的常见用户行为模式，实现更好的泛化。然而，现有的基于LLM的生成式推荐工作在很大程度上忽略了LLM众所周知的记忆化倾向——如果这种倾向存在于针对生成式推荐微调过的LLM中，将会限制其对预训练知识的利用。在本工作中，我们通过考察“一跳记忆”来研究这一担忧，即模型推荐训练数据中物品的直接后继物品。我们发现，LLM比非LLM的生成式推荐模型更多地表现出这种行为——事实上，它们相对于生成式推荐基线的大部分性能提升，实际上来自那些目标物品可以通过一跳记忆直接预测的用户。我们直觉上认为，提升性能……（原文摘要在此处截断）

    arXiv:2606.17276v4 Announce Type: replace-cross  Abstract: Generative recommendation (GR) has emerged as a promising direction for recommender systems. Recently, large language models (LLMs) have been increasingly adopted for GR, as their rich pretrained knowledge is expected to help them generalize beyond common user behavior patterns that traditional memorization-oriented baselines can capture. However, existing LLM-based GR works largely ignore LLMs' well-known tendency to memorize, which, if present in LLMs fine-tuned for GR, would restrict their utilization of pretrained knowledge. In this work, we investigate this concern by examining one-hop memorization, where a model recommends items that are direct successors of items in the training data. We show that LLMs do this more than non-LLM-based GR models-in fact, the vast majority of their gains over GR baselines are actually on users whose target items can be predicted through one-hop memorization. We intuit that improving perform
    
[^24]: 面向位置公平密集检索的注意力校准

    Attention Calibration for Position-Fair Dense Retrieval

    [https://arxiv.org/abs/2606.02737](https://arxiv.org/abs/2606.02737)

    该论文提出一种带强度系数的注意力校准方法，缓解密集检索中嵌入表示偏向文本前部内容的位置偏差问题，同时将校准内存开销从数 GiB 降至 1 MiB 以下，显著提升相关片段位于文本后部时的检索性能。

    

    密集检索将一段文本压缩为单个向量，但这种压缩存在位置偏差：文本前部的内容主导嵌入表示，当相关片段出现在较后位置时，检索性能会下降。先前的工作提出了一种推理时方法，通过均衡池化标记（pooling token）在文本各片段上的注意力来抵消这种偏差。然而，该方法存在以下问题：（i）它以固定强度重新分配注意力；（ii）尽管在不同层和不同架构之间存在显著差异，它仍强制将池化标记对自身的注意力固定为统一的段落级质量；（iii）其对检索效果的影响尚未得到评估。我们引入了一个强度系数，在未校准与完全均衡的注意力之间进行插值调节，并提供一种高效实现，将校准的峰值内存开销从 5-7 GiB 降低至 1 MiB 以下。在三个嵌入模型和两种池化方案上的实验表明，适度的校准能够带来更好的检索效果。

    arXiv:2606.02737v2 Announce Type: replace-cross  Abstract: Dense retrieval compresses a passage into a single vector, but this compression is positionally skewed: early content dominates the embedding, and retrieval degrades when the relevant span appears later. Prior work proposed an inference-time method that counteracts this skew by equalizing the pooling token's attention across passage segments. However, (i) it redistributes attention at a fixed strength, (ii) it forces the pooling token's attention to itself to a fixed basket-level mass despite substantial variation across layers and architectures, and (iii) its effect on retrieval has not been evaluated. We introduce a strength coefficient that interpolates between uncalibrated and fully equalized attention, together with an efficient implementation that reduces peak calibration memory overhead from 5-7 GiB to under 1 MiB. Across three embedding models and two pooling schemes, moderate calibration provides a better retrieval tra
    
[^25]: 基于显式与隐式证据的个人视觉记忆

    Personal Visual Memory from Explicit and Implicit Evidence

    [https://arxiv.org/abs/2605.28806](https://arxiv.org/abs/2605.28806)

    该论文针对图像中承载的显式与隐式个人信息，提出了一个个人视觉记忆基准，并设计了VisualMem混合视觉-文本架构，利用结构化个人视觉记忆模块而非简单的图像描述来增强文本记忆系统。

    

    长期记忆对个性化AI智能体而言正变得越来越重要，但现有的基准测试和方法仍主要局限于以文本为中心。即使包含图像，后续问题所需的用户特定信息通常也能仅从文本中恢复，且大多数记忆系统将图像轮次简化为通用描述。然而，图像往往承载着文本中很少提及的个人信息——既包括显式证据（如反复出现的与用户相关联的实体），也包括隐式证据（如从视觉或多模态线索中推断出的潜在用户事实）。我们引入了一个针对这两种证据形式的个人视觉记忆基准，并提出了VisualMem——一种视觉-文本混合架构，它通过结构化的个人视觉记忆模块来增强文本记忆后端。VisualMem并非将图像坍缩为简单描述，而是利用对话上下文来解析身份、所有权以及持久的用户事实。

    arXiv:2605.28806v2 Announce Type: replace-cross  Abstract: Long-term memory is increasingly important for personalized AI agents, yet existing benchmarks and methods remain largely text-centric. Even when images are included, the user-specific information needed for later questions is typically recoverable from text alone, and most memory systems reduce image turns to generic captions. Yet images often carry personal information that text rarely states---both explicit evidence, such as recurring user-associated entities, and implicit evidence, such as latent user facts inferred from visual or multimodal cues. We introduce a benchmark for personal visual memory that targets both forms of evidence, and propose VisualMem, a hybrid visual--text architecture that augments a text-memory backend with a structured personal visual memory module. Rather than collapsing images into captions, VisualMem uses conversational context to resolve identity, ownership, and durable user facts. Experiments 
    
[^26]: DADF：推荐系统中面向观看时长回归的分布感知去偏框架

    DADF: A Distribution-Aware Debiasing Framework for Watch-Time Regression in Recommender Systems

    [https://arxiv.org/abs/2605.17863](https://arxiv.org/abs/2605.17863)

    DADF是一个分布感知的第二阶段去偏框架，通过对冻结的观看时长预测器施加乘性修正、利用视频时长路由专门的修正专家并融入辅助互动表征，在不替换成熟第一阶段模型的前提下有效纠正短视频推荐系统对观看时长的高估与低估问题。

    

    短视频推荐系统中的观看时长预测器可以通过其自身分数实现近似校准，但仍会系统性高估短时观测值、低估长时观测值。我们研究这种标签空间的均值收缩是否包含推理时可预测的残差结构，从而无需替换成熟的第一阶段模型即可加以修正。我们提出DADF，一个分布感知的第二阶段框架，对冻结的观看时长预测器施加乘性修正。DADF通过分组特定的变换稳定长尾修正目标，利用视频时长将样本路由到专门的修正专家，并融入辅助的互动表征。时长仅被用于索引异构的残差分布，而不被视为观测模式的成因。在KuaiRec和WeChat21数据集上结合七个第一阶段骨干模型的实验，以及在大规模工业排序系统上的实验表明，DADF能够有效提升观看时长预测的精度与校准性。

    arXiv:2605.17863v4 Announce Type: replace  Abstract: Watch-time predictors in short-video recommender systems can be approximately calibrated by their own scores while still overestimating short observations and underestimating long ones. We study whether this label-space mean shrinkage contains inference-time-predictable residual structure that can be corrected without replacing a mature first-stage model. We propose DADF, a distribution-aware second-stage framework that applies multiplicative correction to a frozen watch-time predictor. DADF stabilizes long-tailed correction targets with group-specific transformations, uses video duration to route specialized correction experts, and incorporates auxiliary engagement representations. Duration is used only to index heterogeneous residual distributions, not treated as the cause of the observed pattern. Experiments on KuaiRec and WeChat21 with seven first-stage backbones, together with a large-scale industrial ranking system, show that D
    
[^27]: 一个分数，两种速度：临床医嘱录入的选择性生成

    One Score, Two Speeds: Selective Generation for Clinical Order Entry

    [https://arxiv.org/abs/2510.17614](https://arxiv.org/abs/2510.17614)

    OG-RANK是一种双速临床医嘱重排序系统，通过单一模型的选择性生成机制，在提升医嘱首位一致率至56.1%的同时，将平均延迟从5.0秒降至2.7秒。

    

    临床医嘱目录通常包含针对同一药物、检查或手术的多个条目，通过剂量、给药途径或影像协议等细节加以区分。在这些条目中进行选择既需要临床医生的医嘱意图，也需要就诊情境信息。语言模型可以通过生成完整排序来比较这些候选条目，但对每个请求都执行此操作会增加延迟。我们提出了OG-RANK，这是一个双速重排序器，使用一个适配模型进行快速候选评分和选择性联合排序生成。同样的分数既产生快速排序，又决定是否对该列表投入额外计算，从而避免了使用单独的路由模型。在214例去标识化的医嘱病例上，选择性生成将与临床医生签署医嘱的首位一致率从44.9%提升至56.1%，保留了始终生成方式净收益的70.6%，同时避免了在55%的请求上进行生成。平均重排序延迟从5.0秒降至2.7秒。

    arXiv:2510.17614v2 Announce Type: replace  Abstract: Clinical order catalogs often contain several entries for the same medication, test, or procedure, distinguished by details such as dose, route, or imaging protocol. Selecting among them requires both the clinician's ordering intent and encounter context. A language model can compare these candidates by generating a complete ranking, but doing so for every request adds latency. We introduce OG-RANK, a two-speed reranker that uses one adapted model for fast candidate scoring and selective joint-ranking generation. The same scores produce the fast ordering and determine whether to spend additional computation on the list, avoiding a separate routing model. On 214 de-identified ordering cases, selective generation raises top-rank agreement with clinician-signed orders from 44.9% to 56.1%, retaining 70.6% of the net gain from always generating while avoiding generation on 55% of requests. Mean reranking latency falls from 5.0 to 2.7 s. M
    

