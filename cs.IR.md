# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Design Debt in Neural Retrieval: Encoders Should Read Like BM25](https://arxiv.org/abs/2612.31336) | 该论文提出神经检索器继承了通用编码器的“设计债务”，通过在分词、预训练和微调整个流程中引入 BM25 式的文本规范化（大小写折叠、词干化、去停用词与标点），验证了检索主要依赖查询与文档的粗粒度匹配，从而提升检索的效率与效果。 |
| [^2] | [MosaicRec: Diagnosing Specification Grounding and Set Construction in Recommendation Agents](https://arxiv.org/abs/2612.31020) | MosaicRec是一个将推荐智能体的检索后流程拆分为规格锚定与集合构建两个阶段的新基准，用于分别评估各阶段表现、诊断阶段间交互，并衡量推荐结果对显式用户请求的合规性。 |
| [^3] | [SPA: A Structured Preference Attribution Framework for LLM-Based Explainable Recommendation](https://arxiv.org/abs/2612.30909) | 提出SPA框架，通过生成保留方面、观点、极性和上下文信息的结构化偏好因素，并利用轻量级评分器与Shapley归因量化各因素对具体推荐预测的支撑作用，从而提升基于大语言模型的可解释推荐的准确性。 |
| [^4] | [LLM2VM: Constrained Distillation of LLM Recommenders into Value Models](https://arxiv.org/abs/2612.30726) | 提出LLM2VM端到端框架，通过两阶段后训练强大的LLM推荐器作为教师，并将其约束蒸馏为可在工业规模下毫秒级响应的轻量级在线价值模型。 |
| [^5] | [EvoLog: Tracking Knowledge Evolution with Logs for Retrieval-Augmented Generation](https://arxiv.org/abs/2612.30707) | 提出EvoLog框架，通过演化日志显式记录知识有效性的状态转换，使检索器能够直接识别并排除过时知识，从而提升动态知识库场景下RAG系统的回答准确性。 |
| [^6] | [GReCF: Generative Recommendation via Continuous-Space Collaborative Filtering](https://arxiv.org/abs/2612.30575) | 该论文提出GReCF，将生成式推荐形式化为连续物品空间中的协同偏好场补全问题，通过自适应多兴趣主题表示与残差偏好注意力将用户偏好注入预训练扩散模型，实现超越固定目录的图像模态新颖物品推荐。 |
| [^7] | [What Survives the Proof? How Lean Proof Packaging Changes Premise Retrieval Scores](https://arxiv.org/abs/2612.30549) | 该研究通过将Lean证明中的投影替换为其原始组件证明并重新提交内核验证，系统量化了证明打包（依赖标注）约定对前提检索分数的显著影响——例如BM25检索器的Recall@5可从22.64%降至15.06%。 |
| [^8] | [Retrieval-Augmented Modular Prompt Tuning for Low-Resource Data-to-Text Generation](https://arxiv.org/abs/2612.30538) | 该论文提出了一种检索增强的模块化提示微调方法，以解决低资源数据到文本生成中数据稀疏、提示设计与搜索困难以及幻觉等问题。 |
| [^9] | [Degree-Corrected Motif Closure for Graph Contrastive Recommendation](https://arxiv.org/abs/2612.30399) | 该论文提出度零模体意外闭合模型，通过将模体闭合与保持度数的零期望对比来消除流行度偏差，仅保留超出流行度效应的意外闭合以构建稀疏模体增强图视图并与LightGCN结合，从而提升图对比推荐的性能。 |
| [^10] | [Multi-Relational Dependency Recovery via Dual-Level Graph Expansion for Federated Bundle Recommendation](https://arxiv.org/abs/2612.30311) | 提出FedBRIDGE框架，通过协作层面和组合层面的双层图扩展，在联邦捆绑推荐中恢复缺失的多关系依赖，同时无需传输原始交互或显式用户嵌入以保护用户隐私。 |
| [^11] | [Fast, Cheap, and Faithful: A Regional Sandbox for Autonomous RecSys Research](https://arxiv.org/abs/2612.30146) | 提出区域沙盒方法，在小而自包含区域的全部数据上训练未改动的生产推荐模型，以极低成本忠实复现生产质量，为LLM智能体驱动的自主推荐系统研究提供快速、廉价且可靠的评估环境。 |
| [^12] | [IMPRINT: Rethinking Retrieval for Long-Term Conversational Agent Memory](https://arxiv.org/abs/2612.30095) | 该论文指出对话智能体长期记忆的瓶颈在于稠密嵌入检索原语而非记忆结构，并提出 IMPRINT 系统，通过 IDF 加权的词元倒排索引实现“印记追踪”式稀有词精确匹配，其检索分离裕度与文本长度无关，且无需训练、无需 GPU。 |
| [^13] | [KNIT: Recovering the Passage That Top-k Truncation Cuts](https://arxiv.org/abs/2612.30020) | KNIT 提出一种无需训练的段落选择层，通过基于实体链接的图结构以集合方式选取 top-k 段落，恢复了多跳问答中被传统逐段打分截断裁掉的关键证据段落，从而提升证据链补全率。 |
| [^14] | [Ask Once, Answer Many: Rethinking Shared Memory for Multi-User Agents Across Organizational Silos](https://arxiv.org/abs/2612.29983) | 该论文提出经验证的联合查询（VJI）框架：联合LLM规划器每轮为多用户发出一个共享查询，由确定性的故障关闭关系路由器为每个用户派生带审计证书的任务级记忆，实现跨组织数据孤岛下“广泛询问、精准交付”的共享内存，性能较批量个体规划提升9.31个百分点。 |
| [^15] | [TRIM: Training-Free Retrieval from Intermediate Model States](https://arxiv.org/abs/2612.29933) | 提出免训练、免修改模型的TRIM框架，证明LLM中间层并非缺乏检索相关信息，而是原生单向量读取方式无法捕获它——通过词元级匹配和基于注意力的重新聚合即可显著恢复中间层的检索性能。 |
| [^16] | [Say What You Want, Skip What You Don't: Steering Generative Recommenders via Decoupled Reading and Descendant Look-Ahead](https://arxiv.org/abs/2612.29876) | ReqSteer通过冻结生成式推荐器并引入组合式请求阅读器来解析用户的自然语言约束（含否定与混合请求），同时利用累积后代前瞻策略在束搜索剪枝中保留符合约束的候选物品，从而实现更准确、更可控的推荐。 |
| [^17] | [Zero-LLM Cross-Lingual Graph-Constrained MCP Dispatch: Non-Bijective Statutory Chaining, Split-Conformal Abstention, and the Linear-Readout Expressivity Dichotomy](https://arxiv.org/abs/2612.29724) | 提出一个完全不依赖大语言模型的嵌入式Rust属性图框架，通过五种模式的结构编译谱系、非双射法条链接与分裂保形弃权机制，将22种印度表列语言的查询可靠调度到MCP工具，从而解决跨文字模式漂移、法定取代链断裂与余弦阈值失效三大问题。 |
| [^18] | [Internalizing Dense Recommendation Knowledge for Generative Recommendation via Progressive Transfer](https://arxiv.org/abs/2612.29601) | 提出DEGET渐进式迁移框架，首次将稠密推荐知识内化到生成式推荐原生的编码器-解码器架构中用于训练生成模型本身，通过全目录稠密匹配优化语义投影器与编码器，从而提升生成式推荐性能。 |
| [^19] | [N-best Verifier for Semantic-ID Generative Retrieval](https://arxiv.org/abs/2612.27573) | 本文提出参数高效、与服务流程对齐的N-best验证器（NBV）后训练方法，利用冻结生成器产生的N-best物品候选池以及历史状态、候选SID嵌入和序列得分，弥合了下一词元预测训练目标与在线多正例物品排序目标之间的不一致。 |
| [^20] | [Generative Contextual Ranking: Request-Level Global Optimization of Recommendation Slates](https://arxiv.org/abs/2612.25623) | 提出生成式上下文排序（GCR），通过自回归的请求级列表构建取代传统的独立评分方式，捕捉物品间的冗余、互补和位置依赖等效应，实现推荐列表的全局优化。 |
| [^21] | [Searching Places in Historical Photo Archives by Fusing Complementary Visual Features](https://arxiv.org/abs/2612.23898) | 该论文发现传统实例检索模型在历史照片上表现不佳，提出通过倒数排名融合与知识蒸馏两种方法融合地点识别、地理定位和通用图像表示模型的互补特征，并结合合成做旧图像的域适应微调，显著提升了历史照片档案库中同地点图像的检索效果。 |
| [^22] | [When Greedy Is Sorting: Exact and Certified Ideal Rankings for Novelty Metrics](https://arxiv.org/abs/2611.10576) | 该论文证明当每篇文档至多对应一个意图判定时，α-DCG 与 ERR-IA 的理想排名可通过虚拟分数变换加多路归并（ChainMerge）在近线性时间内精确求得，远优于贪心近似所需的 Θ(nK) 复杂度。 |
| [^23] | [Close and Sort: Exact Maximum-Likelihood Aggregation of Cyclic Rank-Two Preferences](https://arxiv.org/abs/2611.10538) | 该论文提出CloseSort算法，通过将秩二对数几率矩阵解释为闭合多边形的边向量并进行极角排序，在O(n log n)时间内精确求解含循环偏好的最大似然排名聚合问题。 |
| [^24] | [Query Expansion Is More Than Generation: Improving Dense Retrieval through Better Integration](https://arxiv.org/abs/2608.25521) | 本文提出AnchorQE，一种无需训练的查询扩展集成方法，通过分别编码原始查询和扩展并基于无监督在线策略插值，解决了LLM生成的扩展在稠密检索中性能下降的问题。 |
| [^25] | [Agents Don't Need a New Index: A Scientific Knowledge Layer over Lexical Search](https://arxiv.org/abs/2607.28229) | 该论文提出EMBL AI LIBRARIAN，一个基于单个LLM的知识层，将现有词汇检索引擎（如Europe PMC）升级为面向AI智能体的接口，使智能体用自然语言提问即可获得由LLM规划子查询并从论文中精准定位的相关证据，无需构建新索引或学习查询语法。 |
| [^26] | [Multi-View Attention Fusion on Heterogeneous Hypergraph with Behavioral Profiling for Personalized Learning Resource Recommendation](https://arxiv.org/abs/2603.13310) | 提出了一种结合行为画像模块与多视图注意力融合的异构超图统一模型，通过捕捉动态学习行为并推断潜在高阶关系来补全超图，在个性化学习资源推荐任务上于五个数据集的绝大多数指标组合中排名第一或第二。 |

# 详细

[^1]: 神经检索中的设计债务：编码器应当像 BM25 一样“阅读”

    Design Debt in Neural Retrieval: Encoders Should Read Like BM25

    [https://arxiv.org/abs/2612.31336](https://arxiv.org/abs/2612.31336)

    该论文提出神经检索器继承了通用编码器的“设计债务”，通过在分词、预训练和微调整个流程中引入 BM25 式的文本规范化（大小写折叠、词干化、去停用词与标点），验证了检索主要依赖查询与文档的粗粒度匹配，从而提升检索的效率与效果。

    

    神经检索器通常由通用编码器微调而来，因此继承了那些并非为检索而做出的设计选择——我们将其称为“设计债务”。文本生成依赖于细粒度的语言特征，而我们假设检索主要依赖查询与文档之间的粗粒度匹配，因此基于原始文本训练的编码器会将模型容量耗费在检索并不需要的语言变化建模上。为检验这一假设，我们将经典词法检索器的文本规范化手段——大小写折叠、词干化、停用词与标点符号去除——引入神经检索技术栈。在受控实验环境下，我们将该方法应用于整个建模流程：分词器训练、三个参数规模（17M、68M 和 150M）的编码器预训练，以及作为稠密检索器、延迟交互检索器和稀疏检索器的微调。除了更短输入序列带来的效率提升之外，规范化还使编……（原文摘要在此处截断）

    arXiv:2612.31336v1 Announce Type: new  Abstract: Neural retrievers are typically fine-tuned from general-purpose encoders, thereby inheriting design choices that were not made with retrieval in mind-what we call design debt. Whereas text generation depends on fine-grained linguistic features, we hypothesize that retrieval relies mainly on coarse-grained matching between queries and documents, so that encoders trained on raw text spend capacity modeling linguistic variation that retrieval does not need. We test that hypothesis by bringing the text normalization of classical lexical retrievers-case folding, stemming, and stopword and punctuation removal-to the neural retrieval stack. In a controlled setting, we apply it across the entire modeling pipeline: tokenizer training, encoder pretraining at three parameter scales (17M, 68M, and 150M), and fine-tuning as dense, late-interaction, and sparse retrievers. Beyond the efficiency gains from shorter input sequences, normalization makes en
    
[^2]: MosaicRec：诊断推荐智能体中的规格锚定与集合构建

    MosaicRec: Diagnosing Specification Grounding and Set Construction in Recommendation Agents

    [https://arxiv.org/abs/2612.31020](https://arxiv.org/abs/2612.31020)

    MosaicRec是一个将推荐智能体的检索后流程拆分为规格锚定与集合构建两个阶段的新基准，用于分别评估各阶段表现、诊断阶段间交互，并衡量推荐结果对显式用户请求的合规性。

    

    推荐智能体可以利用用户历史、物品目录和外部工具来满足复杂的用户请求。它们的任务不仅仅是对看似合理的物品进行排序，而是构建能够共同满足基于分布式证据的约束条件的推荐集合。仅凭端到端的成功无法揭示智能体是否正确锚定了这些约束、构建了合规的集合，或从先前的错误中恢复。我们提出了MosaicRec，这是一个将检索后推荐流程拆分为规格锚定和集合构建两个阶段的基准，能够对每个阶段进行独立评估并诊断两者之间的交互。该基准针对具有单一可执行解读的显式请求，衡量的是对请求的合规性而非偏好对齐。MosaicRec包含来自Goodreads的保留任务以及独立构建的Amazon数据划分，每个任务均配有经求解器认证可行的规格说明。

    arXiv:2612.31020v1 Announce Type: new  Abstract: Recommendation agents can draw on user histories, item catalogs, and external tools to satisfy complex user requests. Their task is not merely to rank plausible items, but to construct recommendation sets that jointly satisfy constraints grounded in distributed evidence. End-to-end success alone cannot reveal whether an agent correctly grounded these constraints, constructed a compliant set, or recovered from an earlier error. We introduce MosaicRec, a benchmark that separates the post-retrieval recommendation pipeline into specification grounding and set construction, enabling separate evaluation of each stage and diagnosis of their interaction. It targets explicit requests that have a single executable reading, and it measures compliance with the request rather than preference alignment. MosaicRec contains held-out tasks from Goodreads and an independently constructed Amazon split, each paired with a solver-certified feasible specifica
    
[^3]: SPA：面向基于大语言模型的可解释推荐的结构化偏好归因框架

    SPA: A Structured Preference Attribution Framework for LLM-Based Explainable Recommendation

    [https://arxiv.org/abs/2612.30909](https://arxiv.org/abs/2612.30909)

    提出SPA框架，通过生成保留方面、观点、极性和上下文信息的结构化偏好因素，并利用轻量级评分器与Shapley归因量化各因素对具体推荐预测的支撑作用，从而提升基于大语言模型的可解释推荐的准确性。

    

    大语言模型（LLM）为同时执行推荐任务和生成个性化解释提供了有前景的基础。然而，流畅的解释并不一定反映与特定用户-物品交互最相关的偏好证据。现有方法通常聚合多个偏好线索，或主要基于语义相关性来选择线索，而没有显式评估各个线索如何支持相应的推荐。为了解决这一局限性，我们提出了SPA，一个面向基于大语言模型的可解释推荐的结构化偏好归因框架。SPA首先生成结构化的偏好因素，保留细粒度的方面、观点、极性和上下文信息。然后，它采用轻量级的因素条件评分器和Shapley归因来量化每个因素对当前预测的交互特定支撑作用。最后，SPA引入被选中的因素（摘要在此处截断）

    arXiv:2612.30909v1 Announce Type: cross  Abstract: Large language models (LLMs) provide a promising foundation for jointly performing recommendation and generating personalized explanations. However, fluent explanations do not necessarily reflect the preference evidence most relevant to a specific user--item interaction. Existing methods often aggregate multiple preference cues or select them based primarily on semantic relevance, without explicitly assessing how individual cues support the corresponding recommendation. To address this limitation, we propose SPA, a Structured Preference Attribution framework for LLM-based explainable recommendation. SPA first generates structured preference factors that preserve fine-grained aspect, opinion, polarity, and contextual information. It then employs a lightweight factor-conditioned scorer and Shapley attribution to quantify the interaction-specific support of each factor for the current prediction. Finally, SPA incorporates selected factors
    
[^4]: LLM2VM：将大语言模型推荐器约束蒸馏为价值模型

    LLM2VM: Constrained Distillation of LLM Recommenders into Value Models

    [https://arxiv.org/abs/2612.30726](https://arxiv.org/abs/2612.30726)

    提出LLM2VM端到端框架，通过两阶段后训练强大的LLM推荐器作为教师，并将其约束蒸馏为可在工业规模下毫秒级响应的轻量级在线价值模型。

    

    工业推荐系统通常依赖一个轻量级的价值模型，将数十个预测和信号组合成一个用于对候选进行排序的单一分数，因此所有相互竞争目标之间的权衡都在该模型中完成。这个模型通常是一个手工调整的公式，每当用户行为或上游预测发生漂移时都需要人工重新校准。大语言模型能够从用户、物品和上下文信号中联合学习，产生这类调优所试图逼近的整体排序判断，但其冗长的思维链在工业排序器中服务成本过高——工业排序器必须在每秒数百万次查询的规模下于毫秒级内作出响应。我们提出LLM2VM，这是一个端到端框架，它训练一个强大的LLM推荐器作为教师，并将其蒸馏为轻量级的在线价值模型。教师模型经过两个阶段的后训练：监督微调教会它对每个请求的候选进行列表式排序，第二阶段训练（原文在此处截断）……

    arXiv:2612.30726v1 Announce Type: cross  Abstract: Industrial recommendation systems usually rely on a lightweight value model to combine dozens of predictions and signals into a single score that ranks candidates, so every trade-off between competing objectives is made there. This model is often a hand-tuned formula, manually re-calibrated whenever user behavior or upstream predictions drift. Large language models, which learn jointly from user, item, and context signals, produce the holistic ranking judgments that such tuning approximates, but their long chains of thought are too expensive to serve in an industrial ranker, which must respond within milliseconds at millions of queries per second.   We present LLM2VM, an end-to-end framework that trains a strong LLM recommender as a teacher and distills it into a lightweight online value model. The teacher is post-trained in two stages: supervised fine-tuning teaches it to rank each request's candidates listwise, and a second stage tra
    
[^5]: EvoLog：通过日志追踪知识演化以增强检索增强生成

    EvoLog: Tracking Knowledge Evolution with Logs for Retrieval-Augmented Generation

    [https://arxiv.org/abs/2612.30707](https://arxiv.org/abs/2612.30707)

    提出EvoLog框架，通过演化日志显式记录知识有效性的状态转换，使检索器能够直接识别并排除过时知识，从而提升动态知识库场景下RAG系统的回答准确性。

    

    在检索增强生成（RAG）系统中，语料库的演化会导致检索器返回已经发生变化或过时的事实，进而使生成模型产生错误的答案。现有方法通常通过索引重建、仅追加更新或启发式降权等方式间接解决这一问题，而未能显式建模由语料库更新触发的知识有效性状态转换。我们认为，知识过时本质上是一个状态追踪问题。通过将每次更新与对应的现有知识关联起来，并在演化日志中显式记录其状态转换，检索器便可以直接识别并排除无效信息，从而减少对生成模型在检索后区分无效证据的依赖。基于这一洞察，我们提出了EvoLog，一个面向动态知识库的日志驱动RAG框架。EvoLog保留原始文档作为直接的……

    arXiv:2612.30707v1 Announce Type: cross  Abstract: Corpus evolution in retrieval-augmented generation (RAG) systems causes retrievers to return facts that have since changed or become outdated, leading generation models to produce incorrect answers. Existing methods typically address this issue indirectly through index rebuilding, append-only updates, or heuristic downweighting, without explicitly modeling the state transitions in knowledge validity triggered by corpus updates. We argue that outdated knowledge is fundamentally a state-tracking problem. Linking each update to the corresponding existing knowledge and explicitly recording its state transitions in an evolution log allows the retriever to directly identify and exclude invalid information. This reduces reliance on the generation model to distinguish invalid evidence after retrieval. Based on this insight, we propose EvoLog, a log-driven RAG framework for dynamic knowledge bases. EvoLog preserves original documents as direct 
    
[^6]: GReCF：基于连续空间协同过滤的生成式推荐

    GReCF: Generative Recommendation via Continuous-Space Collaborative Filtering

    [https://arxiv.org/abs/2612.30575](https://arxiv.org/abs/2612.30575)

    该论文提出GReCF，将生成式推荐形式化为连续物品空间中的协同偏好场补全问题，通过自适应多兴趣主题表示与残差偏好注意力将用户偏好注入预训练扩散模型，实现超越固定目录的图像模态新颖物品推荐。

    

    生成式推荐旨在创造并推荐超出固定目录的新颖物品，以应对用户不断演变或未被现有目录充分捕捉的偏好。在生成与用户历史偏好一致的内容的同时，在已观测历史之外进行可靠的外推至关重要。我们将该任务形式化为连续物品空间中的协同偏好场补全问题，其中基于用户的协同过滤和基于物品的协同过滤提供了两种补全机制。我们在GReCF中实例化这一框架——GReCF是我们提出的图像模态下无需参考样本的生成式推荐器。GReCF采用自适应的多兴趣主题表示用户，将每次生成锚定到一个主题上，并通过残差偏好注意力将用户和主题条件注入预训练的扩散模型中。共享训练在用户之间传递协同证据，而掩码兴趣训练则学习共现物品之间的关系。

    arXiv:2612.30575v1 Announce Type: cross  Abstract: Generative recommendation aims to create and recommend novel items beyond fixed catalogs, addressing users' evolving or unrepresented preferences that existing catalogs cannot adequately capture. It is important to generate content aligned with users' historical preferences while reliably extrapolating beyond observed history. We formulate this task as collaborative preference-field completion in continuous item space, with user-based and item-based collaborative filtering providing two completion mechanisms. We instantiate this formulation in GReCF, our proposed reference-free generative recommender in the image modality. GReCF represents users with adaptive multi-interest themes, anchors each generation to one theme, and injects user and theme conditions into a pretrained diffusion model through residual preference attention. Shared training transfers evidence across users, while masked-interest training learns relations among co-occ
    
[^7]: 什么在证明中幸存？Lean证明打包方式如何改变前提检索分数

    What Survives the Proof? How Lean Proof Packaging Changes Premise Retrieval Scores

    [https://arxiv.org/abs/2612.30549](https://arxiv.org/abs/2612.30549)

    该研究通过将Lean证明中的投影替换为其原始组件证明并重新提交内核验证，系统量化了证明打包（依赖标注）约定对前提检索分数的显著影响——例如BM25检索器的Recall@5可从22.64%降至15.06%。

    

    当一个Lean证明使用等价关系中的某一方向时，依赖提取器可能将该等价关系本身、两个方向、或所选方向背后的引理记为依赖。这种选择对检索分数有多大影响？我们将投影替换为其原始的组件证明，并将每次改写提交给Lean内核验证。在包含1,834个mathlib模块的固定样本中，2,573个改写后的使用方中有2,090个获得了直接定理引用，而927个在打包消失之外失去了传递性定理引用。在固定排名的情况下，在2,093个配对查询上，基于陈述的BM25检索器的平均Recall@5从22.64%下降到15.06%。在较小样本上，冻结的ReProver重排序器在相同的两种标签约定下分别取得21.56%和12.04%的分数。大部分不对称性在重排序之前就已显现。随后，我们在两个独立的项目中改变论证和最终化简。在Ramanujan级数的记录式证明中，25个阶段标签中有6个……

    arXiv:2612.30549v1 Announce Type: cross  Abstract: When a Lean proof uses one direction of an equivalence, a dependency extractor may credit the equivalence itself, both directions, or the lemmas behind the chosen direction. How much does that choice matter to a retrieval score? We replace projections with their original component proofs and submit each rewrite to Lean's kernel. In a fixed sample of 1,834 mathlib modules, 2,090 of 2,573 rewritten consumers gain direct theorem references, while 927 lose transitive theorem references beyond the disappearing bundles. Holding rankings fixed, mean Recall@5 falls from 22.64% to 15.06% for a statement-based BM25 retriever on 2,093 paired queries. A frozen ReProver reranker on a smaller sample scores 21.56% and 12.04% on the same two label conventions. Much of the asymmetry is visible before reranking. We then vary the argument and the final reduction in two separate developments. In a logged proof of Ramanujan's series, six of 25 stage labels
    
[^8]: 面向低资源数据到文本生成的检索增强模块化提示微调

    Retrieval-Augmented Modular Prompt Tuning for Low-Resource Data-to-Text Generation

    [https://arxiv.org/abs/2612.30538](https://arxiv.org/abs/2612.30538)

    该论文提出了一种检索增强的模块化提示微调方法，以解决低资源数据到文本生成中数据稀疏、提示设计与搜索困难以及幻觉等问题。

    

    数据到文本生成任务是指将数据（通常以属性-值对的形式给出）转化为自然语言描述。尽管该任务与许多不同的数据领域相关——超越了传统上已被充分研究的天气预报、餐厅推荐和体育报道等任务——但数据到文本生成方法在适用性上的一个主要挑战通常是数据稀疏性。对于许多应用而言，可用于训练模型的属性-值输入和目标语言输出形式的训练数据极其有限。鉴于这种数据稀疏的设定，最近开发的提示方法似乎最适合解决数据到文本任务，因为与微调方法不同，它们不需要大量的训练数据。然而，基于提示的方法也面临挑战，因为 a) 提示的设计和搜索并非易事；b) 由于这些方法的强归纳偏置，可能会出现幻觉问题……

    arXiv:2612.30538v1 Announce Type: new  Abstract: Data-to-text (D2T) generation describes the task of verbalizing data, often given as attribute-value pairs. While this task is relevant for many different data domains beyond the traditionally well-explored tasks of weather forecasting, restaurant recommendations, and sports reporting, a major challenge to the applicability of data-to-text generation methods is typically data sparsity. For many applications, there is extremely little training data in terms of attribute-value inputs and target language outputs available for training a model. Given the sparse data setting, recently developed prompting methods seem most suitable for addressing D2T tasks since they do not require substantial amounts of training data, unlike finetuning approaches. However, prompt-based approaches are also challenging, as a) the design and search of prompts are non-trivial; and b) hallucination problems may occur because of the strong inductive bias of these m
    
[^9]: 面向图对比推荐的度校正模体闭合方法

    Degree-Corrected Motif Closure for Graph Contrastive Recommendation

    [https://arxiv.org/abs/2612.30399](https://arxiv.org/abs/2612.30399)

    该论文提出度零模体意外闭合模型，通过将模体闭合与保持度数的零期望对比来消除流行度偏差，仅保留超出流行度效应的意外闭合以构建稀疏模体增强图视图并与LightGCN结合，从而提升图对比推荐的性能。

    

    基于图的推荐系统通过将用户-物品交互建模为二部图，并经由高阶邻域传播协同信号，从而取得了不错的性能。然而，现有的图协同过滤和图对比学习方法中仍然存在稀疏交互敏感性和流行度偏差这一关键问题。更具体地说，高度数物品通常会以多种方式和局部子图的形式参与交互，这使得难以判断观察到的模体究竟是真正具有信息量的，还是仅仅是节点度数带来的结果。为解决这一关键局限，我们提出了一种用于推荐的度零模体意外闭合模型。该方法将模体闭合与保持度数的零期望进行对比评估，只保留那些超出流行度效应而显得意外的闭合。此外，由保留的闭合形成一个稀疏的模体增强图视图，并与LightGCN集成

    arXiv:2612.30399v1 Announce Type: new  Abstract: Graph-based recommender systems achieve reasonable performance by modeling user-item interactions as a bipartite graph and propagating collaborative signals via higher-order neigh borhoods. However, there is remain the key issue of sparse interaction sensitivity and pop ularity bias in existing graph collaborative filtering and graph contrastive learning methods. More specifically, high-degree items generally participate in various ways and local subgraphs, making it hard to find whether an observed motif is really informative or only a consequence of node degree. Toaddress this key limitation, we proposed a Degree-Null Motif Surprisal Closure model for recommendation. This method evaluates motif closures against a degree-preserving null expectation and retains only those closures that are surprising beyond popularity effects. Furthermore, a sparse motif-enhanced graph view is formed from retained closures and inte grated with a LightGCN
    
[^10]: 基于双层图扩展的多关系依赖恢复联邦捆绑推荐

    Multi-Relational Dependency Recovery via Dual-Level Graph Expansion for Federated Bundle Recommendation

    [https://arxiv.org/abs/2612.30311](https://arxiv.org/abs/2612.30311)

    提出FedBRIDGE框架，通过协作层面和组合层面的双层图扩展，在联邦捆绑推荐中恢复缺失的多关系依赖，同时无需传输原始交互或显式用户嵌入以保护用户隐私。

    

    捆绑推荐旨在将一组连贯的商品作为一个整体进行推荐。大多数现有方法假设可以集中访问用户-捆绑包、用户-商品和捆绑包-商品关系。在联邦设置中，用户交互分布在各个客户端上，破坏了这些关系之间的信息传播。恢复缺失的高阶依赖可以提高推荐质量，但存在暴露细粒度用户偏好的风险。我们提出了FedBRIDGE，一个具有集成双层图扩展的隐私感知联邦捆绑推荐框架。FedBRIDGE在不传输原始交互或显式用户嵌入的情况下恢复缺失的依赖。在协作层面，每个客户端将用户交互过的捆绑包和商品聚合为偏好代理。FedBRIDGE对这些代理使用模糊隶属度匹配来识别跨客户端的协作邻居。在组合层面，它识别了……

    arXiv:2612.30311v1 Announce Type: new  Abstract: Bundle recommendation aims to suggest coherent sets of items as a whole. Most existing methods assume centralized access to user-bundle, user-item, and bundle-item relations. In federated settings, user interactions are distributed across clients, disrupting the propagation of information across these relations. Recovering the missing high-order dependencies can improve recommendation quality but risks exposing fine-grained user preferences. We propose FedBRIDGE, a privacy-aware Federated Bundle Recommendation framework with Integrated Dual-Level Graph Expansion. FedBRIDGE recovers missing dependencies without transmitting raw interactions or explicit user embeddings. At the collaborative level, each client aggregates the bundles and items a user has interacted with into preference proxies. FedBRIDGE uses fuzzy membership matching on these proxies to identify collaborative neighbors across clients. At the composition level, it identifies
    
[^11]: 快速、廉价且忠实：用于自主推荐系统研究的区域沙盒

    Fast, Cheap, and Faithful: A Regional Sandbox for Autonomous RecSys Research

    [https://arxiv.org/abs/2612.30146](https://arxiv.org/abs/2612.30146)

    提出区域沙盒方法，在小而自包含区域的全部数据上训练未改动的生产推荐模型，以极低成本忠实复现生产质量，为LLM智能体驱动的自主推荐系统研究提供快速、廉价且可靠的评估环境。

    

    LLM智能体现在可以在数小时内实现新的建模想法，这使得大规模推荐系统的瓶颈从构思转向了评估——在生产环境中验证一项改动仍需数周到数月的时间。一种常见的加速评估方法是在流量的随机子样本上训练模型，但随机子采样会使“用户-物品”交互图变得稀疏，从而降低模型质量。我们转而提出“区域沙盒”：在一个小型、自成一体的区域的全部数据上训练未作改动的生产架构，以极低的成本保留密集的本地交互。在某大型短视频平台的排序模型上进行评估，区域沙盒在真实的区域实验中达到了与生产系统相当的质量，而同等规模的随机子样本模型则显著降低了用户的满意互动量。该模型在流式模式下训练速度快一个数量级，而在物化快照上训练速度接近两个数量级……

    arXiv:2612.30146v1 Announce Type: cross  Abstract: LLM agents can now implement new modeling ideas in hours, shifting the bottleneck in large-scale recommender systems from ideation to evaluation, where verifying a change in production still takes weeks to months. A common way to evaluate faster is to train on a random subsample of traffic, but random subsampling thins out the user-item interaction graph and degrades model quality. We instead propose the Regional Sandbox: train the unchanged production architecture on all data from one small, self-contained region, preserving dense local interactions at a fraction of the cost. Evaluated on the ranking model of a major short-form video platform, the Regional Sandbox matches production quality in a live regional experiment, whereas an equal-size random-subsample model significantly degrades satisfied user engagement. It trains an order of magnitude faster in streaming mode -- and nearly two orders of magnitude faster on a materialized sn
    
[^12]: IMPRINT：重新思考面向对话智能体长期记忆的检索

    IMPRINT: Rethinking Retrieval for Long-Term Conversational Agent Memory

    [https://arxiv.org/abs/2612.30095](https://arxiv.org/abs/2612.30095)

    该论文指出对话智能体长期记忆的瓶颈在于稠密嵌入检索原语而非记忆结构，并提出 IMPRINT 系统，通过 IDF 加权的词元倒排索引实现“印记追踪”式稀有词精确匹配，其检索分离裕度与文本长度无关，且无需训练、无需 GPU。

    

    面向对话智能体的长期记忆系统在记忆组织方式上各不相同，但都共享同一个检索原语：按余弦相似度排序的稠密嵌入。我们认为，这一原语（而非记忆结构）才是真正的瓶颈，因为个人化回忆依赖于罕见的用户特定标识符，而均值池化会将这些标识符的确切身份平均掉。我们将回忆重新定义为“印记追踪”，其中每个罕见词元都是一条指向其来源会话的痕迹，并将其实现为 IMPRINT 系统：其单一的“词元画像表”既充当 IDF 加权的倒排索引，又驱动一个在线整合池，无需检索训练、索引阶段无需 LLM 调用、查询阶段无需 GPU。我们证明，稀有度加权精确匹配能够保持一个与检索单元长度无关的分离裕度，而稠密嵌入的裕度则按 $L^{-1/2}$ 衰减；同一结果也解释了为什么先前的工作否定了会话级稀疏检索。在 LoCoM（基准上）……

    arXiv:2612.30095v1 Announce Type: cross  Abstract: Long-term memory systems for conversational agents differ in how they organize memory but share one retrieval primitive: dense embeddings ranked by cosine similarity. We argue that this primitive, not the memory structure, is the bottleneck, because personal recall hinges on rare user-specific identifiers whose exact identity mean pooling averages away. We reframe recall as imprint-following, where each rare token is a trace pointing back to its source session, and instantiate it in IMPRINT, whose single Token Profile Table serves as an IDF-weighted inverted index and drives an online consolidation pool, with no retrieval training, no LLM calls at indexing, and no GPU at query time. We prove that rarity-weighted exact matching keeps a separation margin independent of the retrieval-unit length, whereas the dense margin decays as $L^{-1/2}$; the same result explains why session-level sparse retrieval was dismissed by prior work. On LoCoM
    
[^13]: KNIT：恢复被 Top-k 截断裁掉的段落

    KNIT: Recovering the Passage That Top-k Truncation Cuts

    [https://arxiv.org/abs/2612.30020](https://arxiv.org/abs/2612.30020)

    KNIT 提出一种无需训练的段落选择层，通过基于实体链接的图结构以集合方式选取 top-k 段落，恢复了多跳问答中被传统逐段打分截断裁掉的关键证据段落，从而提升证据链补全率。

    

    检索增强生成（RAG）将检索流水线的 top-k 段落传给回答问题的 LLM。对于多跳问题，只有当 top-k 包含该问题证据链中的每一段时，证据才算完整。但传统的 top-k 选择是对每个段落单独打分的，依据是其与问题的匹配程度。补全证据链的那一段落往往仅通过一个问题从未提及的桥接实体与其他段落相连，因此它排名很低，落在了 top-k 之外。我们提出了 KNIT，这是一个无需训练的层，它将 top-k 作为一个集合来选取。KNIT 保留流水线的相关性得分，并添加共享实体的段落之间的链接，这些链接读取自每个语料库只构建一次的图。图阶段选出共同覆盖该问题的 2k 个相互链接的段落，再由一次 LLM 调用从中保留 k 个。我们将一个在 MuSiQue 上固定下来的配置应用于五个语料库上的五种已发表的检索流水线。我们测量链式补全率：占比……

    arXiv:2612.30020v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) passes the top k passages of a retrieval pipeline to the LLM that answers. For a multi-hop question, the evidence is complete only when the top k holds every passage of the question's evidence chain. But top-k selection scores each passage on its own, by how well it matches the question. The passage that completes a chain is often linked to the others only through a bridge entity the question never names, so it ranks low and falls outside the top k. We introduce KNIT, a training-free layer that selects the top k as a set. KNIT keeps the pipeline's relevance scores and adds links between passages that share an entity, read from a graph built once per corpus. A graph stage selects 2k linked passages that together cover the question, and one LLM call keeps k of them. We apply one configuration, fixed on MuSiQue, to five published retrieval pipelines on five corpora. We measure chain completion: the share
    
[^14]: 一次提问，多方解答：重新思考跨组织数据孤岛的多用户智能体共享内存

    Ask Once, Answer Many: Rethinking Shared Memory for Multi-User Agents Across Organizational Silos

    [https://arxiv.org/abs/2612.29983](https://arxiv.org/abs/2612.29983)

    该论文提出经验证的联合查询（VJI）框架：联合LLM规划器每轮为多用户发出一个共享查询，由确定性的故障关闭关系路由器为每个用户派生带审计证书的任务级记忆，实现跨组织数据孤岛下“广泛询问、精准交付”的共享内存，性能较批量个体规划提升9.31个百分点。

    

    同时服务多个用户的工作场所智能体，必须在稀缺的注意力预算下从同事的私人数据孤岛中收集证据。我们认为，共享内存的决策应当在上游的获取阶段就完成。为单个用户进行狭窄的提问会丢弃同伴所需的记录；而广泛提问并转发原始回复则会泄露同伴的记录。我们提出了经验证的联合查询（Verified Joint Inquiry, VJI），实现“广泛询问、精准交付”。一个联合LLM规划器每轮为多个用户发出一个共享查询，将回复汇集到共享回执内存（L1）；一个确定性的、故障关闭（fail-closed）的关系路由器为每个用户派生出任务范围的工作内存（L2），并附上经过审计的声明需求等价性证书，且零原始数据回退。在全部47个符合条件的开发集分离的PeopleJoin-QA组织中，以每轮一次查询的方式，VJI比批量个体规划高出9.31个百分点（p=0.0006）。这一增益在多次运行、负载费用以及第二个模型家族中均可复现。

    arXiv:2612.29983v1 Announce Type: new  Abstract: Workplace agents serving multiple users at once must gather evidence from colleagues' private silos under scarce attention budgets. We argue that shared memory here is decided upstream, at acquisition time. Asking narrowly for one user discards records needed by peers. Asking broadly and forwarding raw replies leaks peer records. We propose Verified Joint Inquiry (VJI), which asks wide and delivers narrow. A joint LLM planner issues one shared query per turn for several users, pooling replies in Shared Receipt Memory (L1). A deterministic, fail-closed relational router derives each user's Task-Scoped Working Memory (L2), attaching an audited certificate of declared-demand equivalence with zero raw fallback. Across all 47 eligible development-disjoint PeopleJoin-QA organizations at one query per turn, VJI beats batch individual planning by +9.31 pp (p=0.0006). This gain replicates across runs, payload fees, and a second model family. It n
    
[^15]: TRIM：基于中间模型状态的无训练检索

    TRIM: Training-Free Retrieval from Intermediate Model States

    [https://arxiv.org/abs/2612.29933](https://arxiv.org/abs/2612.29933)

    提出免训练、免修改模型的TRIM框架，证明LLM中间层并非缺乏检索相关信息，而是原生单向量读取方式无法捕获它——通过词元级匹配和基于注意力的重新聚合即可显著恢复中间层的检索性能。

    

    大语言模型（LLM）的中间层在被读取为单个向量用于稠密检索时往往表现不佳。目前尚不清楚这些层是缺乏与检索相关的信息，还是原生读取方式未能捕获这些信息。我们提出了免训练的中间模型状态检索框架TRIM，该框架结合理论分析与检索干预手段，在不训练或修改底层模型的前提下研究这一问题。我们绕过单向量池化，在浅层状态上执行词元级匹配。结果表明，即使是非常浅的层，尽管原生读取方式的性能接近于零，仍能恢复可观的检索性能，这说明与检索相关的证据早已存在，只是分散在各词元之中。利用模型自身的注意力对词元状态进行重新聚合，可显著提升中间深度层的单向量检索性能，这表明不完整的聚合限制了原生读取方式的效果。

    arXiv:2612.29933v1 Announce Type: new  Abstract: Intermediate layers of large language models (LLMs) often perform poorly in dense retrieval when read out as a single vector. It remains unclear whether these layers lack retrieval-relevant information or the native readout fails to capture it. We introduce training-free retrieval from intermediate model states (TRIM), a framework combining theoretical analysis and retrieval interventions to investigate this question without training or modifying the underlying model. We bypass single-vector pooling and perform token-level matching on shallow states. Even very shallow layers recover substantial retrieval performance despite near-zero performance with the native readout, indicating that retrieval-relevant evidence is already present but remains distributed across tokens. Re-aggregating token states using the model's own attention substantially improves single-vector retrieval at middle depths, suggesting that incomplete aggregation limits
    
[^16]: 说出你想要的，跳过你不要的：通过解耦阅读与后代前瞻引导生成式推荐器

    Say What You Want, Skip What You Don't: Steering Generative Recommenders via Decoupled Reading and Descendant Look-Ahead

    [https://arxiv.org/abs/2612.29876](https://arxiv.org/abs/2612.29876)

    ReqSteer通过冻结生成式推荐器并引入组合式请求阅读器来解析用户的自然语言约束（含否定与混合请求），同时利用累积后代前瞻策略在束搜索剪枝中保留符合约束的候选物品，从而实现更准确、更可控的推荐。

    

    生成式推荐器从交互历史中将物品解码为语义ID（SID），但用户常常用自然语言表达即时偏好，包括否定式和混合式请求，例如“想要轻松一点的，不要政治类的”。在这样的请求上对推荐器进行微调会导致请求误读：在诊断性探测中，模型对保留否定习语的极性准确率从67.6%降至40.0%，且单极性控制器无法表达混合约束。我们提出ReqSteer，保持推荐器冻结不变，将请求解析委托给组合式请求阅读器，通过文本蕴含对属性和约束数量进行评分。由于SID构成一个有限的目录字典树，累积后代前瞻在真实的后代物品上进行聚合，使符合约束的候选能够在早期束剪枝中存活；同时共同访问历史支持解决了与用户无关的平局打破问题。在MIND、Beauty数据集上采用交叉标注和双阈值评估（摘要原文在此处被截断）

    arXiv:2612.29876v1 Announce Type: new  Abstract: Generative recommenders decode items as semantic IDs (SIDs) from interaction history, yet users often express immediate preferences in natural language, including negations and mixed requests like "something lighthearted, no politics." Fine-tuning the recommender on such requests causes request misreading: in diagnostic probes, polarity accuracy on held-out negation idioms falls from 67.6% to 40.0%, and single-polarity controllers cannot express mixed constraints. We propose ReqSteer, which keeps the recommender frozen and delegates parsing to a Compositional Request Reader scoring attributes and constraint count via textual entailment. Because SIDs form a finite catalog trie, Cumulative Descendant Look-Ahead aggregates over real descendant items so compliant candidates survive early beam pruning, while Co-Visitation History Support addresses user-agnostic tie-breaking. Under cross-annotation and dual-threshold evaluation on MIND, Beauty
    
[^17]: 零LLM跨语言图约束MCP调度：非双射法条链接、分裂保形弃权与线性读出表达性二分性

    Zero-LLM Cross-Lingual Graph-Constrained MCP Dispatch: Non-Bijective Statutory Chaining, Split-Conformal Abstention, and the Linear-Readout Expressivity Dichotomy

    [https://arxiv.org/abs/2612.29724](https://arxiv.org/abs/2612.29724)

    提出一个完全不依赖大语言模型的嵌入式Rust属性图框架，通过五种模式的结构编译谱系、非双射法条链接与分裂保形弃权机制，将22种印度表列语言的查询可靠调度到MCP工具，从而解决跨文字模式漂移、法定取代链断裂与余弦阈值失效三大问题。

    

    将查询跨22种印度表列语言路由到类型化的模型上下文协议（MCP）工具时会暴露三种失败模式：小型语言模型会产生跨文字系统的模式漂移和多秒级延迟；平面向量索引会颠倒法定取代链条，并在2024年印度刑法典（IPC）向《婆罗多尼亚亚法典》（Bharatiya Nyaya Sanhita）过渡期间切断最高法院判例的检索；统一的余弦阈值在文字系统各向异性下限下失效。我们提出了一个嵌入式Rust属性图框架（构建于Samyama-Graph之上的JanSetu-Graph），统一了五种模式的结构编译NLQ与MCP谱系：直接客户端、双编码器HNSW程序（模式1）、固定头与动态决策模型（模式2A–2C）、生成式MCP或Cypher模型（模式3–4），以及混合 $G_{\mathrm{esc}}$ 级联（模式5）。从单个嵌入向量出发，模式1在工具示例与实体槽位上探测并行HNSW索引，通过两种……来解决1:N拆分、M:1合并与1:0省略（摘要在此处截断）。

    arXiv:2612.29724v1 Announce Type: new  Abstract: Routing queries across 22 Scheduled Languages to typed Model Context Protocol (MCP) tools exposes three failure modes: small language models incur cross-script schema drift and multi-second latency; flat vector indexes invert statutory supersession chains and sever Supreme Court precedent retrieval across the 2024 Indian Penal Code to Bharatiya Nyaya Sanhita transition; and uniform cosine thresholds fail under script-anisotropic floors. We present an embedded Rust property-graph framework (JanSetu-Graph on Samyama-Graph) unifying a Five-Mode Schema-Compiled NLQ and MCP Spectrum: direct clients, bi-encoder HNSW programs (Mode 1), fixed-head and dynamic decision models (Modes 2A--2C), generative MCP or Cypher models (Modes 3--4), and hybrid $G_{\mathrm{esc}}$ cascades (Mode 5). From one embedding, Mode 1 probes parallel HNSW indexes over tool exemplars and entity slots, resolves $1{:}N$ splits, $M{:}1$ merges, and $1{:}0$ omissions via two
    
[^18]: 通过渐进式迁移将稠密推荐知识内化于生成式推荐

    Internalizing Dense Recommendation Knowledge for Generative Recommendation via Progressive Transfer

    [https://arxiv.org/abs/2612.29601](https://arxiv.org/abs/2612.29601)

    提出DEGET渐进式迁移框架，首次将稠密推荐知识内化到生成式推荐原生的编码器-解码器架构中用于训练生成模型本身，通过全目录稠密匹配优化语义投影器与编码器，从而提升生成式推荐性能。

    

    生成式推荐（GR）已成为一种有前景的端到端物品检索范式，它直接从用户交互历史中生成目标物品的语义标识符（SID）。近期研究凸显了稠密推荐（DR）知识对提升生成式推荐性能的价值。然而，现有方法主要将稠密推荐知识用于语义标识符的学习或辅助性稠密检索，而其在训练生成模型本身的潜力尚未得到充分探索。我们提出了DEGET，一个渐进式的稠密到生成迁移框架，将稠密匹配中的稠密推荐知识整合到生成式推荐原生的编码器-解码器架构中。DEGET首先通过全目录稠密匹配联合优化语义投影器与编码器，使其能够从稠密推荐中捕获用户偏好知识；随后利用学到的投影器将物品量化为语义标识符。在冻结整个编码器与稠密物品表示的前提下……

    arXiv:2612.29601v1 Announce Type: cross  Abstract: Generative recommendation (GR) has emerged as a promising paradigm for end-to-end item retrieval, directly generating semantic identifiers (SIDs) of target items from user interaction histories. Recent studies have highlighted the value of dense recommendation (DR) knowledge for improving performance in GR. However, existing approaches primarily exploit DR knowledge for SID learning or auxiliary dense retrieval, leaving its potential for training the generative model itself underexplored. We propose DEGET, a progressive Dense-to-Generative Transfer framework that integrates DR knowledge of dense matching into GR's native encoder-decoder architecture. DEGET first jointly optimizes the semantic projector and encoder through full-catalog dense matching, enabling them to capture user preference knowledge from DR. The learned projector is then used to quantize items into SIDs. With the entire encoder and dense item representations frozen, w
    
[^19]: 面向语义ID生成式检索的N-best验证器

    N-best Verifier for Semantic-ID Generative Retrieval

    [https://arxiv.org/abs/2612.27573](https://arxiv.org/abs/2612.27573)

    本文提出参数高效、与服务流程对齐的N-best验证器（NBV）后训练方法，利用冻结生成器产生的N-best物品候选池以及历史状态、候选SID嵌入和序列得分，弥合了下一词元预测训练目标与在线多正例物品排序目标之间的不一致。

    

    语义ID（SID）生成式检索通过教师强制的下一词元预测（NTP）进行训练，但在线服务是在有限束搜索和SID到物品的落地映射之后返回排序物品的，且每条用户历史往往对应多个相关物品。因此，NTP通常无法优化在线服务最终所需的多正例物品排序目标。对于固定的候选池，这两个目标仅在只有一个正例候选、且每个SID恰好对应一个候选物品时才等价——而这些条件会被SID碰撞以及无效或无法检索的路径所破坏。本文提出了N-best验证器（NBV），这是一种参数高效、与服务流程对齐的后训练方法。冻结的生成器产生其实际实现得到的N-best物品候选池；NBV随后利用冻结的历史状态、候选SID嵌入以及序列得分，来提升分配给池内相关物品（相对于生成器自身干扰物品）的聚合概率。

    arXiv:2612.27573v1 Announce Type: new  Abstract: Semantic-ID (SID) generative retrieval is trained by teacher-forced next-token prediction (NTP), yet serving returns ranked items after finite beam search and SID-to-item grounding, often with several relevant items per history. NTP therefore does not generally optimize the multi-positive item-ranking objective that serving ultimately requires. For a fixed candidate pool, the two objectives are equal only when there is only one positive candidate and each SID corresponds to exactly one candidate item---conditions broken by SID collisions and invalid or unretrieved routes. This paper presents the \emph{$N$-best Verifier} (NBV), a parameter-efficient, serving-aligned post-training method. A frozen generator produces its implemented $N$-best item pool; NBV then uses frozen history states, candidate SID embeddings, and sequence scores to increase the aggregate probability assigned to relevant in-pool items over the generator's own distractor
    
[^20]: 生成式上下文排序：推荐列表的请求级全局优化

    Generative Contextual Ranking: Request-Level Global Optimization of Recommendation Slates

    [https://arxiv.org/abs/2612.25623](https://arxiv.org/abs/2612.25623)

    提出生成式上下文排序（GCR），通过自回归的请求级列表构建取代传统的独立评分方式，捕捉物品间的冗余、互补和位置依赖等效应，实现推荐列表的全局优化。

    

    现代推荐系统通常对用户-物品对进行独立评分，即使用户实际上是以有序列表的形式消费推荐结果的。这种不匹配导致排序器无法建模物品的效用如何依赖于之前的推荐，并可能将冗余内容紧密放置在一起，降低多样性并损害用户体验。为解决这一问题，我们提出生成式上下文排序（GCR），用自回归的请求级列表构建取代独立评分。在每一步，GCR 基于用户历史和已放置的物品来选择下一个物品，从而捕捉物品间的效应，如主题冗余、互补性和位置依赖。GCR 是一种轻量级的架构改动，可以插入任何排序阶段而无需全栈重写。其主要代价是自回归解码带来的服务开销，我们通过一系列服务优化来抵消这一开销……

    arXiv:2612.25623v1 Announce Type: cross  Abstract: Modern recommender systems typically score user-item pairs independently, even though users consume recommendations as ordered slates. This mismatch prevents rankers from modeling how an item's utility depends on earlier recommendations and can place redundant content close together, reducing diversity and degrading user experience. To solve this problem, we propose Generative Contextual Ranking (GCR), which replaces independent scoring with autoregressive, request-level slate construction. At each step, GCR selects an item conditioned on the user's history and the items already placed, capturing inter-item effects such as topical redundancy, complementarity and position dependence. GCR is a lightweight architectural change that can be inserted at any ranking stage without a full-stack rewrite. Its principal cost is the serving overhead of autoregressive decoding, which we offset with a set of serving optimizations that improve through
    
[^21]: 通过融合互补视觉特征在历史照片档案库中检索地点

    Searching Places in Historical Photo Archives by Fusing Complementary Visual Features

    [https://arxiv.org/abs/2612.23898](https://arxiv.org/abs/2612.23898)

    该论文发现传统实例检索模型在历史照片上表现不佳，提出通过倒数排名融合与知识蒸馏两种方法融合地点识别、地理定位和通用图像表示模型的互补特征，并结合合成做旧图像的域适应微调，显著提升了历史照片档案库中同地点图像的检索效果。

    

    在历史档案库中查找同一建筑物或地点的其他照片，有助于元数据的丰富与检索。这通常被视为实例级图像检索问题，并用单一模型来解决，该模型生成的图像嵌入经过训练，能够在不同视角下匹配同一地点。然而，此类方法在历史照片集上的表现如何仍不清楚。我们假设在相关任务上训练的深度神经网络已经学习到了针对这一检索任务的互补特征。因此，本文研究了用于视觉地点识别、地理定位和通用图像表示的模型，并提出了两种融合这些模型以结合各自优势的方法：倒数排名融合与知识蒸馏。我们还提出了一种使用人工合成做旧图像进行域适应的微调方法。实验结果表明，实例检索模型在历史照片集上的表现确实明显较差。

    arXiv:2612.23898v1 Announce Type: new  Abstract: Finding other photographs of the same building or place in a historical archives supports metadata enrichment and search. This is usually treated as instance-level image retrieval and solved with a single model which generates an image embedding trained to match the same place across viewpoints. However, it remains unclear how well such approaches perform on historical photo collections. We hypothesise that deep neural networks trained on related tasks have learned complementary features for this retrieval task. In this paper, we therefore investigate models for visual place recognition, geolocation and general image representation and propose two methods of fusing these models to combine their strengths: reciprocal rank fusion and distillation. We also suggest a fine-tuning approach that uses synthetically aged images for domain adaptation. The experimental results show that instance-retrieval models indeed perform significantly worse o
    
[^22]: 当贪心即排序：新颖性度量的精确且可认证的理想排名

    When Greedy Is Sorting: Exact and Certified Ideal Rankings for Novelty Metrics

    [https://arxiv.org/abs/2611.10576](https://arxiv.org/abs/2611.10576)

    该论文证明当每篇文档至多对应一个意图判定时，α-DCG 与 ERR-IA 的理想排名可通过虚拟分数变换加多路归并（ChainMerge）在近线性时间内精确求得，远优于贪心近似所需的 Θ(nK) 复杂度。

    

    用于归一化新颖性度量的理想排名在一般情况下是 NP难问题，因此广泛使用的 α-nDCG 评估器采用一种贪心规则来近似其分母，该规则在每个排名位置都需要重新扫描所有剩余文档。我们识别出一个适用情形，在该情形下，对于 α-DCG 和意图感知期望倒数排名（ERR-IA）而言，这一理想排名既精确又计算廉价。当每篇文档至多在一个意图下获得正判定时，每个度量都归约为经典的“在边际收益递减的链上分配固定预算”问题。通过一种度量特定的虚拟分数变换加多路归并——我们称之为 ChainMerge——可以从 G 个预排序的意图组中以 O(G+K log G) 的时间，或从 n 个全局预排序候选中以 O(n+K log G) 的时间，返回全局最优的 top-K 排名，而无需贪心规则所需的 Θ(nK)。当意图判定存在重叠时，精确的 α-DCG 优化在标准……（原文摘要在此处截断）下是 NP难的。

    arXiv:2611.10576v2 Announce Type: replace  Abstract: The ideal ranking that normalizes novelty metrics is NP-hard to compute in general, so widely used $\alpha$-nDCG evaluators approximate its denominator with a greedy rule that rescans every remaining document at each rank. We identify a regime in which this ideal ranking is exact and cheap for both $\alpha$-DCG and intent-aware expected reciprocal rank (ERR-IA). When each document is positively judged for at most one intent, each metric reduces to the classical allocation of a fixed budget across chains of decreasing marginal gains. A metric-specific virtual-score transformation followed by a multiway merge, which we call ChainMerge, returns the globally optimal top-$K$ ranking in $O(G+K\log G)$ time from $G$ preordered intent groups, or in $O(n+K\log G)$ time from $n$ globally preordered candidates, instead of the $\Theta(nK)$ of the greedy rule. When intent judgments overlap, exact $\alpha$-DCG optimization is NP-hard under the sta
    
[^23]: 闭合与排序：循环秩二偏好的精确最大似然聚合

    Close and Sort: Exact Maximum-Likelihood Aggregation of Cyclic Rank-Two Preferences

    [https://arxiv.org/abs/2611.10538](https://arxiv.org/abs/2611.10538)

    该论文提出CloseSort算法，通过将秩二对数几率矩阵解释为闭合多边形的边向量并进行极角排序，在O(n log n)时间内精确求解含循环偏好的最大似然排名聚合问题。

    

    成对概率广泛出现在排名聚合、推荐系统以及人类或大语言模型评估中，然而将它们转换为最大似然排序列表是一个加权Kemeny问题，一般情况下是NP难的。目前已知的针对秩二锦标赛的精确算法仅使用比较符号，并不优化该似然目标。我们证明，当反对称对数几率矩阵 $W_{ij}=\log(p_{ij}/p_{ji})$ 的秩为二时（包括诱导偏好包含循环的情况），该加权问题可以精确求解。将 $W_{ij}$ 写为 $\det(h_i,h_j)$，并添加闭合向量 $h_0=-\sum_i h_i$，可将目标函数转化为闭合多边形有向面积的两倍。这一几何结构催生了CloseSort算法：它对 $n+1$ 条边向量进行极角排序，在 $h_0$ 之后切分，并从因子出发以 $O(n\log n)$ 的时间返回全局最大似然排序。同样的几何结构能够识别次优解，并在超出精确秩二的情况下给出稳定性证书。当较小的……（摘要在此处截断）

    arXiv:2611.10538v2 Announce Type: replace-cross  Abstract: Pairwise probabilities arise in rank aggregation, recommendation, and human or LLM evaluation, yet converting them into a maximum-likelihood list is a weighted Kemeny problem and is NP-hard in general. Known exact algorithms for rank-two tournaments use only comparison signs and do not optimize this likelihood. We show that the weighted problem is exactly solvable when the skew-symmetric log-odds matrix $W_{ij}=\log(p_{ij}/p_{ji})$ has rank two, including when the induced preferences contain cycles. Writing $W_{ij}=\det(h_i,h_j)$ and adding the closing vector $h_0=-\sum_i h_i$ turns the objective into twice the signed area of a closed polygon. This geometry yields CloseSort, which polar-sorts the $n+1$ edge vectors, cuts after $h_0$, and returns a global maximum-likelihood order in $O(n\log n)$ time from the factors. The same geometry identifies the runner-up and gives a stability certificate beyond exact rank two. When the sma
    
[^24]: 查询扩展不仅仅是生成：通过更好集成提升稠密检索

    Query Expansion Is More Than Generation: Improving Dense Retrieval through Better Integration

    [https://arxiv.org/abs/2608.25521](https://arxiv.org/abs/2608.25521)

    本文提出AnchorQE，一种无需训练的查询扩展集成方法，通过分别编码原始查询和扩展并基于无监督在线策略插值，解决了LLM生成的扩展在稠密检索中性能下降的问题。

    

    大型语言模型（LLMs）可以在无需任务特定训练的情况下生成查询扩展，但相同的扩展往往会使冻结的稠密检索器性能变差。我们识别出一个未被充分探索的因素：先前的工作通常关注生成什么文本，而生成的文本如何整合到稠密检索器中却受到较少的系统性关注。通过保持生成的扩展固定不变，我们表明性能下降通常可以归因于集成方法本身。我们引入AnchorQE，一种无需训练的方法，该方法分别编码原始查询及其扩展，然后进行插值。插值因子使用一种无监督的在线策略估计，该策略作用于未标记测试流的一小部分。直观上，我们的策略仅在扩展既检索能力强且与原始查询的检索证据一致时，才赋予高扩展信任度。我们展示了AnchorQE改进了检索性能。

    arXiv:2608.25521v1 Announce Type: new  Abstract: Large language models (LLMs) can generate query expansions without task-specific training, yet the same expansions often make a frozen dense retriever worse. We identify an underexplored factor: prior work has often focused on what text is generated, while how generated text is incorporated into dense retrievers has received less systematic attention. By holding generated expansions fixed, we show that performance degradation can often be attributed to the integration method itself. We introduce AnchorQE, a training-free method that separately encodes the original query and its expansion before interpolating them. The interpolation factor is estimated using an unsupervised online strategy that operates over a small part of the unlabeled test stream. Intuitively, our strategy assigns high expansion trust only when expansions are both retrieval-strong and consistent with the original query's retrieved evidence. We show that AnchorQE improv
    
[^25]: 智能体不需要新索引：构建在词汇检索之上的科学知识层

    Agents Don't Need a New Index: A Scientific Knowledge Layer over Lexical Search

    [https://arxiv.org/abs/2607.28229](https://arxiv.org/abs/2607.28229)

    该论文提出EMBL AI LIBRARIAN，一个基于单个LLM的知识层，将现有词汇检索引擎（如Europe PMC）升级为面向AI智能体的接口，使智能体用自然语言提问即可获得由LLM规划子查询并从论文中精准定位的相关证据，无需构建新索引或学习查询语法。

    

    网络正越来越多地被AI智能体而非人类所访问。每个智能体都需要知识，而在智能体工作流迅速增多的科学领域尤其如此。大型科学文献库已经可以通过成熟的词汇检索引擎访问，但这些接口并非为AI智能体而设计：它们要求关键词和复杂的查询语法，并返回整篇论文，因此每个智能体都必须学习查询语法、发起多次检索，并阅读整篇文章才能找到所需的证据。我们提出了EMBL AI LIBRARIAN，这是一个为AI智能体升级词汇检索接口的知识层：智能体用自然语言提问，即可获得能够回答该问题的证据。单个LLM协调整个知识检索过程：它规划由搜索引擎执行的互补子查询，然后阅读选定的论文并定位相关证据。我们在Europe PMC（一个开放的词汇检索引擎）上实现了LIBRARIAN。

    arXiv:2607.28229v2 Announce Type: replace-cross  Abstract: The web is increasingly accessed by AI agents rather than humans. Every agent needs knowledge, and nowhere more so than in science, where agentic pipelines are proliferating. Large scientific corpora are already reachable through mature lexical search engines, but these interfaces are not built for AI agents: they expect keywords and complex syntax and return whole papers, so every agent must learn the query syntax, issue several searches, and read entire articles to find the evidence it needs. We introduce EMBL AI LIBRARIAN, a knowledge layer that upgrades lexical search interfaces for AI agents: an agent asks in natural language and receives evidence that answers it. A single LLM orchestrates the whole knowledge retrieval process: it plans complementary subqueries executed by the search engine, then reads the selected papers and locates the relevant evidence. We instantiate LIBRARIAN on Europe PMC, an open lexical search engi
    
[^26]: 基于行为画像的异构超图多视图注意力融合个性化学习资源推荐

    Multi-View Attention Fusion on Heterogeneous Hypergraph with Behavioral Profiling for Personalized Learning Resource Recommendation

    [https://arxiv.org/abs/2603.13310](https://arxiv.org/abs/2603.13310)

    提出了一种结合行为画像模块与多视图注意力融合的异构超图统一模型，通过捕捉动态学习行为并推断潜在高阶关系来补全超图，在个性化学习资源推荐任务上于五个数据集的绝大多数指标组合中排名第一或第二。

    

    许多现有的基于超图的推荐方法忽视了学习过程中固有的动态行为过程，并且常常过度简化了超图多个视图之间的互补信息。我们提出了一个统一模型，将异构超图构建与行为画像模块及多视图注意力融合模块相结合。行为画像模块旨在捕捉不断演变的行为过程，并推断对超图补全至关重要的潜在高阶关系。多视图融合模块整合来自不同关系视图的信息，丰富整体数据表示。我们在四个公开基准数据集和一个自建数据集上对该框架进行了评估。在我们测试的最高补全比例下，所提出的模型在20个数据集-指标组合中的19个中排名第一或第二。将超图补全比例从0%变化到5%可以提升……（摘要原文在此处截断）

    arXiv:2603.13310v2 Announce Type: replace-cross  Abstract: Many existing hypergraph-based recommendation approaches overlook the dynamic behavioral processes inherent in learning and often oversimplify the complementary information across the multiple views of a hypergraph. We propose a unified model that couples heterogeneous hypergraph construction with a behavioral profiling module and a multiview attention fusion module. The behavioral profiling module is designed to capture evolving behavioral processes and infer latent higher-order relations crucial for hypergraph completion. The multi-view fusion module integrates information from distinct relational views, enriching the overall data representation. We evaluate the framework on four public benchmark datasets and one self-constructed dataset. Under the highest completion ratio we test, the proposed model ranks first or second in 19 of the 20 dataset-metric combinations. Varying the hypergraph completion ratio from 0% to 5% raises
    

