# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [DP-RAG: Dual-Database Document Supply-Chain Poisoning in Retrieval-Augmented Generation](https://arxiv.org/abs/2612.15364) | 提出DP-RAG框架，通过维护平行干净与投毒向量库，在黑盒条件下系统评估关键词堆砌、资源耗尽和Unicode操纵三种文档供应链投毒攻击对RAG系统检索与生成阶段的影响。 |
| [^2] | [Atlas-Patent: Developing a High-Fidelity Search Agent for Patent Practice](https://arxiv.org/abs/2612.15137) | 本文介绍并部署了 Atlas-Patent——一个面向专利实务的高保真智能体搜索系统，其“保真度”体现为忠实遵循用户约束、基于原始文献判断并提供可验证证据，并通过 12 周的专利律师调研、基线评估和封闭测试完成了真实世界验证。 |
| [^3] | [Learning-Free Attribute Hypergraphs for Relational Retrieval](https://arxiv.org/abs/2612.15128) | 本文提出了一种无需训练的属性超图方法用于关系检索，将物品作为顶点、共享属性值或交互作为超边，并通过加权随机游走等简单评分函数对候选排序，在专利检索和图书推荐任务上达到了可匹敌甚至超越图神经网络的性能。 |
| [^4] | [WeMM-Embedding-Omni: Pushing the Embedding Frontier Across Modalities, Tasks, and Scales](https://arxiv.org/abs/2612.15097) | WeMM-Embedding-Omni 是一系列覆盖 0.9B 至 35B-A3B 规模的通用全模态嵌入模型，支持文本、图像、音频、视频及交错输入，通过三阶段训练流程在 MMEB-v3 等公开评测中达到最先进性能。 |
| [^5] | [SpreadRAG: Evidence Spread as a Difficulty Axis for Multi-Evidence Retrieval](https://arxiv.org/abs/2612.14861) | 该论文提出用“证据散布”（金标准证据在嵌入空间中的分散程度）作为衡量多证据检索难度的轴，并构建了包含 31,089 条审核查询的 Wikipedia 压力测试基准 SpreadRAG，实验证明检索性能随散布增大而系统性下降，单向量稠密检索器受影响尤为严重。 |
| [^6] | [LoRA Scope: Semantic Change Probing for LoRA Search and Evaluation](https://arxiv.org/abs/2612.14821) | 提出LoRA Scope框架，通过探测LoRA在CLIP空间中引起的语义变化，结合LoUPE诊断提示词构建、LoUPE分数评估和LoCAL检索对齐三个组件，实现对LoRA适配器的理解、评估与检索。 |
| [^7] | [GRIPS: Evidence-grounded RAG for Sustainable Public Procurement](https://arxiv.org/abs/2612.14742) | GRIPS是一个证据支撑的检索增强生成框架，通过层次化文档摄取、混合检索、重排序和自适应证据验证等技术，帮助采购专家高效起草以权威文件为依据的可持续公共采购标准，并系统比较了八种生成策略。 |
| [^8] | [Geometric Signatures of Compounding Error in Sequential Recommendation](https://arxiv.org/abs/2612.14596) | 该论文首次从隐藏状态几何的角度刻画了序列推荐中预测反馈导致的误差累积现象，发现自回归生成的隐藏状态轨迹更直、偏离干净参考状态，并会穿越模型的自然激活流形，进而扩展 Ollivier-Ricci 曲率来度量误差传播。 |
| [^9] | [FLEKHS: Flexible Knowledge Harvesting with Human-in-the-Loop for Clinical Applications](https://arxiv.org/abs/2612.14567) | FLEKHS是一种无需大语言模型、在本地MongoDB中利用启发式方法与语义相似度构建临床知识库的系统，通过人在回路的可解释推理保障数据安全与人工监督，并可将验证后的属性和条件转换为MongoDB只读查询。 |
| [^10] | [ALEX: Adaptive Legal RAG via Complexity-Aware Routing and Coherence-Driven Evidence Optimization](https://arxiv.org/abs/2612.14550) | 该论文提出ALEX框架，通过复杂度感知的动态工作流路由和一致性驱动的证据优化，解决了现有法律RAG系统推理深度不匹配和证据不连贯的问题。 |
| [^11] | [Beyond Hallucinated References: A Benchmark of RAG and Agentic Approaches for Claim Verification](https://arxiv.org/abs/2612.14537) | 该论文提出了首个针对“引用真实但被误用”场景的引用支撑论断验证基准，系统对比了标准RAG与智能体RAG在多个数据集和LLM上的表现，发现智能体检索并非普遍优于标准RAG，且性能随任务复杂度显著下降。 |
| [^12] | [Layout Complexity Does Not Predict Extraction Loss: A Pre-Registered Test of a Routing Signal for Small and Large Language Models](https://arxiv.org/abs/2612.14284) | 该预注册研究表明，文档布局复杂度评分（如MSRI）并不能预测廉价文本抽取是否会造成内容损失，因此不适合作为在小型语言模型与更大模型之间进行路由的信号。 |
| [^13] | [Auditing Title-Style Exposure Shifts in LLM Recommenders with Item Title Generation](https://arxiv.org/abs/2612.14249) | 本文提出一种实证审计框架，揭示了标题生成型LLM推荐系统中，按词性、句法结构和风格嵌入划分的标题风格群体会遭受系统性的曝光放大或抑制，且该现象无法完全由商品流行度解释。 |
| [^14] | [BadCarrier: Exploiting GraphRAG Retrieval Interfaces for Prompt Injection](https://arxiv.org/abs/2612.14246) | 该论文发现GraphRAG检索中“获得检索相关性的图对象与最终暴露给大模型的文本可以不一致”这一结构性漏洞，并提出BadCarrier攻击，通过在同一文档中共置查询对齐的路由块和提示块，实现查询感知的黑盒文档注入式提示攻击。 |
| [^15] | [Objective vs. Subjective Content Understanding: Quantifying the Gap Between World Knowledge in Foundation Models And User Behavior For Short-Video Engagement Forecast](https://arxiv.org/abs/2612.14174) | 该论文量化了基础模型所编码的客观世界知识与用户交互行为中蕴含的主观理解之间的差距，揭示了现代推荐系统中“两者重合”这一隐含假设的代价。 |
| [^16] | [Evaluating Vector Search at Fixed Retrieval Quality: A Cross-Architecture CPU Benchmark of ANN Libraries](https://arxiv.org/abs/2612.14076) | 该论文提出以固定检索质量（通过bootstrap下界保持99%的精确搜索MRR@10或nDCG@10）而非召回率来评估ANN库，并在五种x86和ARM CPU上对六个主流库进行跨架构基准测试，结果表明其基于二进制编码检索加精排的sweet-ANN系统速度最快。 |
| [^17] | [Mapping Retailer Assortments onto Aid Categories: Multilingual Product Categorisation on the CPU for Cash and Voucher Assistance](https://arxiv.org/abs/2612.14018) | 提出了catsort——一个可在CPU上部署的1.18亿参数多语言双编码器，利用中心化原型和枢纽度校正技术，无需重新训练即可将零售商商品目录一键映射到援助项目的商品类别，为现金和代金券援助提供了高效的多语言产品分类方案。 |
| [^18] | [Improving the Improver: Does Recursive Harness Improvement Emerge in Web Search Agents?](https://arxiv.org/abs/2612.14010) | 该论文提出创建者-执行者协同进化框架与逐代评估协议，发现进化后的创建者虽能超越初始创建者，但其框架改进能力在各代间波动而非持续累积，表明递归式框架改进尚未真正涌现。 |
| [^19] | [MaxSim Is Not One Function: LIRK-Bench, a Benchmark of CPU Late-Interaction Kernels for ColBERT-Style Reranking](https://arxiv.org/abs/2612.13986) | 本文提出 LIRK-Bench，首个对 ColBERT 风格重排序的 CPU 后期交互（MaxSim）内核进行正确性校验的基准，发现了包括 NumKong 在 Intel AMX CPU 上产生无效分数在内的两个新缺陷，并揭示了在 answerai-colbert-small 等分数接近的场景下不精确实现会导致高达 21% 的 nDCG@10 损失。 |
| [^20] | [A Text-Attentive GCN for Scholarly Paper Recommendation on the AMiner Citation Network](https://arxiv.org/abs/2612.13931) | 该论文提出一种融合图卷积网络与文本注意力机制的学术推荐方法，利用共同作者与引用关系构建图并结合摘要TF-IDF特征，通过聚类伪标签训练，在AMiner引文网络上取得92.2%的验证准确率。 |
| [^21] | [Do Re-ranking Weights Selected on Interaction Logs Respect an Accuracy Budget? Evidence from KuaiRec](https://arxiv.org/abs/2612.13864) | 该研究利用 KuaiRec 近乎完全观测的数据发现，在他人交互日志上为多样性/校准重排序调参选出的权重经常违反预设精度预算（38% 超支、23% 超支两倍，且在基于正播放训练模型的校准重排序中最严重），说明离线日志会低估重排序带来的精度损失。 |
| [^22] | [Async Attention](https://arxiv.org/abs/2612.13771) | 提出异步注意力方法，将注意力输出的使用延迟到后续步骤以将其移出关键路径，在平均准确率仅下降0.3个百分点的前提下，于128k-10M上下文长度上实现数倍的注意力解码延迟降低，同时保持GPU显存占用恒定。 |
| [^23] | [OmniDeBERTa: Replacing Modality Towers with One Efficient Encoder that Embeds, Decides and Writes across Text, Images and Speech](https://arxiv.org/abs/2612.11176) | OmniDeBERTa 用单一 DeBERTa 主干加每模态前馈专家取代传统分离的多塔架构，仅 1.15 亿活跃参数即可同时完成文本、图像与语音的嵌入、token 级决策以及无需解码器的文本生成。 |
| [^24] | [LTV-GPT: A Generative Framework for Any-Horizon Customer Lifetime Value Prediction](https://arxiv.org/abs/2612.11153) | 该论文提出LTV-GPT生成式框架，通过显式建模每日价值轨迹并解决价值离散化损失、曝光偏差及逐点目标函数等三大挑战，实现用单个模型预测任意时间跨度的客户生命周期价值。 |
| [^25] | [Efficient yet Effective: Visual Document Retrieval via Plug-and-Play Reconstructive Late Interaction](https://arxiv.org/abs/2612.10866) | 提出ReLI框架，一种面向冻结多向量视觉文档检索模型的即插即用方法，用稀疏页面-令牌代码替代密集语料库嵌入，并在MaxSim评分前对代码进行解码重构，在显著降低存储与计算成本的同时持续提升检索排序精度。 |
| [^26] | [LazFormer: Scaling Transformers for Industrial Recommendation via Transferable Generative Pre-training](https://arxiv.org/abs/2609.14978) | LazFormer提出了一种面向工业推荐的可迁移生成式预训练方法，用于扩展Transformer，解决了预训练与排序之间特征不一致导致的负迁移以及稀疏参数过拟合等问题。 |
| [^27] | [Controlled Memory Interference in Continual LLM Agents](https://arxiv.org/abs/2608.07622) | 该论文提出可控记忆干扰（CMI）诊断框架，揭示在持续型LLM智能体的记忆演化中，良性积累影响有限，而关系特异性干扰会显著抑制记忆更新可塑性且几乎无稳定性收益。 |
| [^28] | [Cartridges at Scale: Training Modular KV Caches over Large Document Collections](https://arxiv.org/abs/2606.04557) | 提出CAS训练框架，通过动态干扰项混合和内存高效的预算管理器实现可组合的多弹夹KV缓存训练，可扩展至超过百万token的文档集合，并比单体弹夹提升10-31个百分点。 |
| [^29] | [.OG: A Native File Format for the Agentic Era](https://arxiv.org/abs/2604.27820) | 提出与Markdown完全兼容的.og（ObjectGraph）文件格式，通过类型化节点、边、角色作用域和索引以及两步调用协议，让智能体只读取所需内容及其依赖闭包，从而大幅节省上下文消耗并保证作用域隔离。 |

# 详细

[^1]: DP-RAG：检索增强生成中的双数据库文档供应链投毒

    DP-RAG: Dual-Database Document Supply-Chain Poisoning in Retrieval-Augmented Generation

    [https://arxiv.org/abs/2612.15364](https://arxiv.org/abs/2612.15364)

    提出DP-RAG框架，通过维护平行干净与投毒向量库，在黑盒条件下系统评估关键词堆砌、资源耗尽和Unicode操纵三种文档供应链投毒攻击对RAG系统检索与生成阶段的影响。

    

    检索增强生成（RAG）通过将大语言模型（LLM）与特定领域知识库相结合来增强模型能力，但同时也沿文档供应链引入了严重的安全漏洞。现有的安全研究往往只评估孤立的攻击技术、依赖僵硬的二元指标，或假设不现实的特权（例如访问模型权重或流水线代码）。为解决这些局限，我们提出了DP-RAG（双数据库投毒RAG），这是一个可复现的框架，通过维护平行的干净与投毒向量库，在黑盒约束下系统性地隔离供应链投毒。DP-RAG统一了三种不同的投毒范式——用于检索锚定的关键词堆砌、用于上下文窗口膨胀的资源耗尽、以及用于解析逃逸的Unicode操纵——并以出版物风格的对抗性文档形式投递。我们使用四种互补的指标来衡量攻击在检索和生成阶段的进展。

    arXiv:2612.15364v1 Announce Type: cross  Abstract: Large Language Models (LLMs) Retrieval-Augmented Generation (RAG) grounds LLMs in domain-specific knowledge bases, but introduces severe security vulnerabilities along the document supply chain. Existing security studies often evaluate isolated attack techniques, rely on rigid binary metrics, or assume unrealistic privileges such as access to model weights or pipeline code. To address these limitations, we present DP-RAG (Dual-database Poisoned RAG), a reproducible framework that maintains parallel clean and poisoned vector stores to systematically isolate supply-chain poisoning under black-box constraints. DP-RAG unifies three distinct poisoning archetypes-keyword stuffing for retrieval anchoring, resource exhaustion for context window bloating, and Unicode manipulation for parsing evasion-delivered as publication-style adversarial documents. We measure attack progression across retrieval and generation using four complementary metric
    
[^2]: Atlas-Patent：面向专利实务的高保真搜索智能体的开发

    Atlas-Patent: Developing a High-Fidelity Search Agent for Patent Practice

    [https://arxiv.org/abs/2612.15137](https://arxiv.org/abs/2612.15137)

    本文介绍并部署了 Atlas-Patent——一个面向专利实务的高保真智能体搜索系统，其“保真度”体现为忠实遵循用户约束、基于原始文献判断并提供可验证证据，并通过 12 周的专利律师调研、基线评估和封闭测试完成了真实世界验证。

    

    我们介绍了 Atlas-Patent，一个由我们开发并部署的高保真智能体搜索系统，旨在支持专利实务中复杂的、基于约束条件的检索任务。此处的“保真度”超越了传统的检索精度：它指忠实遵循用户指定的约束条件、基于原始源文本作出判断，并提供可验证的支撑证据。在本报告中，我们追溯了该系统的开发历程：从为期 12 周的专利律师调研，到面向领域的专项技术定制、受控评估，以及通过封闭测试进行的真实世界验证。我们展示了专家识别出的需求如何指导系统设计，以及如何对照既有基线评估系统的技术性能。最后，我们通过真实世界的实际使用情况和专利从业者的反馈，检验了该智能体的实用价值。

    arXiv:2612.15137v1 Announce Type: new  Abstract: We introduce Atlas-Patent, a high-fidelity agentic search system that we developed and deployed to support complex, constraint-driven searches in patent practice. Here, fidelity goes beyond conventional retrieval precision: it refers to faithful adherence to user-specified constraints, judgments grounded in the original source text, and verifiable supporting evidence. In this report, we trace the development journey from a 12-week patent attorney study to domain-specific technical tailoring, controlled evaluation, and real-world validation through a closed beta. We demonstrate how expert-identified requirements informed system design and how technical performance was evaluated against established baselines. Finally, we examine the agent's practical utility through real-world use and feedback from patent practitioners.
    
[^3]: 面向关系检索的无学习属性超图

    Learning-Free Attribute Hypergraphs for Relational Retrieval

    [https://arxiv.org/abs/2612.15128](https://arxiv.org/abs/2612.15128)

    本文提出了一种无需训练的属性超图方法用于关系检索，将物品作为顶点、共享属性值或交互作为超边，并通过加权随机游走等简单评分函数对候选排序，在专利检索和图书推荐任务上达到了可匹敌甚至超越图神经网络的性能。

    

    图神经网络（GNN）是关系检索任务（如现有技术检索和推荐系统）的默认方法，但它们需要标注的训练数据，且每当数据发生变化时都需要重新训练。我们研究了一种无需学习的替代方案。物品作为超图的顶点，超边由共享的属性值或交互构成——例如术语、分类代码、申请人、过去的引用、读者、标签或访客——候选结果通过该超图上的简单评分函数进行排序：带重启的加权随机游走、其精确的一步转移概率，或BM25。整个方法无需任何训练；仅在可用验证查询上调整少量设置。在三个主要实验中，最佳的无学习评分器可匹敌甚至超越GNN：在164,075件日本专利数据上，当加入申请人、代理人和IPC超边后，在截断数高达100的情况下达到了有监督GNN的召回率水平；在Goodbooks图书推荐数据集上，一步转移评分器超越了LightG[...]（原文摘要在此处截断）

    arXiv:2612.15128v1 Announce Type: new  Abstract: Graph neural networks (GNNs) are the default for relational retrieval, such as prior-art search and recommendation, but they need labeled training data and retraining whenever the data change. We study a learning-free alternative. Items are vertices of a hypergraph whose hyperedges are shared attribute values or interactions -- terms, classification codes, applicants, past citations, readers, tags, or visitors -- and candidates are ranked by simple scoring functions on this hypergraph: a weighted random walk with restart, its exact one-step transition, or BM25. Nothing is trained; a few settings are tuned, on validation queries where available. In three main experiments the best learning-free scorer matches or exceeds a GNN: on 164,075 Japanese patents it reaches the recall of a supervised GNN for cut-offs up to 100 once applicant, attorney, and IPC hyperedges are added; on Goodbooks book recommendation the one-step scorer exceeds LightG
    
[^4]: WeMM-Embedding-Omni：跨模态、任务与规模推进嵌入模型的前沿

    WeMM-Embedding-Omni: Pushing the Embedding Frontier Across Modalities, Tasks, and Scales

    [https://arxiv.org/abs/2612.15097](https://arxiv.org/abs/2612.15097)

    WeMM-Embedding-Omni 是一系列覆盖 0.9B 至 35B-A3B 规模的通用全模态嵌入模型，支持文本、图像、音频、视频及交错输入，通过三阶段训练流程在 MMEB-v3 等公开评测中达到最先进性能。

    

    在本报告中，我们提出了 WeMM-Embedding-Omni，这是一系列通用全模态嵌入模型，在模态、任务和规模三个维度上推进了 WeMM-Embedding 系列的发展。该系列模型规模涵盖 0.9B 到 35B-A3B，支持灵活的输出维度，能够处理文本、图像、视觉文档、独立音频以及原生音视频，并支持任意交错的输入。所有变体均通过一个三阶段训练流程进行训练，该流程结合了大规模全模态对齐、精选的多教师蒸馏，以及将闭集决策任务纳入同一双编码器模型的联合训练。WeMM-Embedding-Omni 在大量公开评测中取得了最先进的性能。我们的 35B-A3B 模型在 MMEB-v3 上达到 65.4 分，显著超越所有先前模型，甚至 0.9B 模型也超过了大多数规模更大的基线模型。该系列在 MAEB 音频和 MV 等基准上比现有基线高出近 10 分。

    arXiv:2612.15097v1 Announce Type: cross  Abstract: In this report, we present WeMM-Embedding-Omni, a family of universal omnimodal embedding models that advances the WeMM-Embedding series across modalities, tasks, and scales. The family spans model sizes from 0.9B to 35B-A3B with flexible output dimensions and supports text, images, visual documents, standalone audio, and native audio--visual videos alongside arbitrarily interleaved inputs. All variants are trained through a three-stage pipeline combining large-scale omnimodal alignment and curated multi-teacher distillation with joint training that incorporates closed-set decision tasks into the same bi-encoder model. WeMM-Embedding-Omni achieves state-of-the-art performance across extensive public evaluations. Our 35B-A3B model reaches 65.4 on MMEB-v3, significantly surpassing all prior models, and even the 0.9B model exceeds most larger baselines. The family outperforms existing baselines by nearly 10 points on the MAEB audio and MV
    
[^5]: SpreadRAG：证据散布作为多证据检索的难度轴

    SpreadRAG: Evidence Spread as a Difficulty Axis for Multi-Evidence Retrieval

    [https://arxiv.org/abs/2612.14861](https://arxiv.org/abs/2612.14861)

    该论文提出用“证据散布”（金标准证据在嵌入空间中的分散程度）作为衡量多证据检索难度的轴，并构建了包含 31,089 条审核查询的 Wikipedia 压力测试基准 SpreadRAG，实验证明检索性能随散布增大而系统性下降，单向量稠密检索器受影响尤为严重。

    

    多跳检索增强生成需要在有限的 top-K 预算内检索出互补的段落。单向量稠密检索器从单一的查询方向对所有段落进行排序，即使所需的证据在嵌入空间中相距甚远也是如此。我们使用“证据散布”来量化这种分散程度，即对于给定编码器而言，能够包住所⾦标准段落嵌入的球冠的最小角半径。在现有的多跳基准测试和稠密检索器上，随着散布的增大，Recall@K 通常会下降。然而，现有基准对高散布情形的覆盖较为稀疏，且对散布水平的表示不均衡。因此，我们提出了 SpreadRAG，一个基于 Wikipedia 的压力测试基准，包含 31,089 条经过审核的查询，并在每个证据数量内具有广泛的散布变化。跨检索器、语料库规模和检索干预的实验表明，检索性能沿该难度轴系统性下降，其中稠密单向量检索器的表现尤为明显。

    arXiv:2612.14861v1 Announce Type: new  Abstract: Multi-hop retrieval-augmented generation requires retrieving complementary passages within a limited top-K budget. A single-vector dense retriever ranks all passages from one query direction, even when the required evidence lies far apart in embedding space. We quantify this dispersion using evidence spread, the minimum angular radius of a spherical cap enclosing the gold-passage embeddings for a given encoder. Across existing multi-hop benchmarks and dense retrievers, Recall@K generally declines as spread increases. However, existing benchmarks sparsely cover high-spread cases and unevenly represent spread levels. We therefore introduce SpreadRAG, a Wikipedia-based stress test with 31,089 audited queries and broad spread variation within each evidence count. Experiments across retrievers, corpus scales, and retrieval interventions show that performance degrades systematically along this axis, with dense single-vector retrievers particul
    
[^6]: LoRA Scope：用于LoRA搜索与评估的语义变化探测方法

    LoRA Scope: Semantic Change Probing for LoRA Search and Evaluation

    [https://arxiv.org/abs/2612.14821](https://arxiv.org/abs/2612.14821)

    提出LoRA Scope框架，通过探测LoRA在CLIP空间中引起的语义变化，结合LoUPE诊断提示词构建、LoUPE分数评估和LoCAL检索对齐三个组件，实现对LoRA适配器的理解、评估与检索。

    

    随着面向文本到图像扩散模型的LoRA适配器数量快速增长，仅凭缩略图和随附文档已经难以理解、评估和检索这些适配器。我们提出LoRA Scope框架，该框架通过LoRA所改变的内容来表征每个LoRA：即基础模型与LoRA适配后生成结果之间的CLIP空间差异。该框架通过诊断提示词和生成图像连接三个互补组件：LoUPE（通过提示探索理解LoRA）利用大语言模型（LLM）引导的探索和视觉语言模型（VLM）引导的细化，构建针对特定适配器的诊断提示词；LoUPE分数衡量LoRA所引发变化的稳定性、精确性和强度，并与人类判断高度相关；LoCAL（LoRA CLIP对齐器）通过学习的查询适配器，将LoRA权重表示与这些诊断提示词及LoRA生成图像的CLIP嵌入进行对齐，从而在无需查询时扩散生成的情况下，实现文本到LoRA以及图像到LoRA的检索。

    arXiv:2612.14821v1 Announce Type: new  Abstract: The rapid growth of LoRA adapters for text-to-image diffusion models has made them difficult to understand, evaluate, and search beyond thumbnails and accompanying documentation. We introduce LoRA Scope, a framework that represents each LoRA by what it changes: the CLIP-space difference between matched base and LoRA-adapted generations. It connects three complementary components via diagnostic prompts and generated images. LoUPE (LoRA Understanding through Prompt Exploration) constructs adapter-specific diagnostic prompts using LLM-guided exploration and VLM-guided refinement; the LoUPE Score measures the stability, precision, and strength of the induced changes and correlates with human judgments; and LoCAL (LoRA CLIP Aligner) aligns LoRA weight representations with CLIP embeddings of these prompts and LoRA-generated images through learned query adapters, enabling both text- and image-to-LoRA retrieval without query-time diffusion gener
    
[^7]: GRIPS：面向可持续公共采购的证据支撑型检索增强生成框架

    GRIPS: Evidence-grounded RAG for Sustainable Public Procurement

    [https://arxiv.org/abs/2612.14742](https://arxiv.org/abs/2612.14742)

    GRIPS是一个证据支撑的检索增强生成框架，通过层次化文档摄取、混合检索、重排序和自适应证据验证等技术，帮助采购专家高效起草以权威文件为依据的可持续公共采购标准，并系统比较了八种生成策略。

    

    可持续公共采购需要基于证据的可持续性标准，然而起草这些标准目前仍是手动、耗时的，且难以在不同商品和服务类别之间实现标准化。我们提出了GRIPS（Grounded Retrieval In Procurement Sustainability，采购可持续性证据支撑检索），这是一个易于使用的检索增强生成框架，可帮助采购专家起草以权威文件为依据的标准。GRIPS集成了层次化文档摄取、混合检索、交叉编码器重排序以及自适应证据验证。我们比较了八种生成策略，涵盖直接的上下文提示、思维链推理和思维树搜索，其中包括针对层次化采购标准量身定制的证据支撑式规划方法。我们通过一项基于瑞士国家可持续性建议的案例研究对该框架进行了评估。评估结合了大模型评审（LLM-as-a-Judge）与德语母语采购专家的人工评估。

    arXiv:2612.14742v1 Announce Type: new  Abstract: Sustainable public procurement requires evidence-based sustainability criteria, yet drafting them remains manual, time-consuming, and difficult to standardize across groups of goods and services. We present GRIPS (Grounded Retrieval In Procurement Sustainability), an accessible retrieval-augmented generation framework that assists procurement experts in drafting criteria grounded in authoritative documents. GRIPS integrates hierarchical document ingestion, hybrid retrieval, cross-encoder re-ranking, and adaptive evidence verification. We compare eight generation strategies spanning direct in-context prompting, Chain-of-Thought reasoning, and Tree-of-Thought search, including retrieval-grounded planning tailored to hierarchical procurement criteria. We evaluate this framework through a case study using Swiss national sustainability recommendations. Our evaluation combines LLM-as-a-Judge with assessment by native German-speaking procuremen
    
[^8]: 序列推荐中复合误差的几何特征

    Geometric Signatures of Compounding Error in Sequential Recommendation

    [https://arxiv.org/abs/2612.14596](https://arxiv.org/abs/2612.14596)

    该论文首次从隐藏状态几何的角度刻画了序列推荐中预测反馈导致的误差累积现象，发现自回归生成的隐藏状态轨迹更直、偏离干净参考状态，并会穿越模型的自然激活流形，进而扩展 Ollivier-Ricci 曲率来度量误差传播。

    

    当序列推荐系统将其预测结果反馈到输入历史中时，初始的排序误差可能会影响后续的推荐。我们研究了这种误差传播如何改变模型隐藏状态的几何结构。通过用反事实替代项替换观测用户序列中的物品，我们将返回观测序列的延续与自回归生成的延续进行比较。在三个亚马逊评论（Amazon Reviews）类别中，自回归生成的延续与干净轨迹保持分离，并显示出更低的检索准确率。它们的隐藏状态路径表现出更低的弯曲能量和更高的直线性，同时远离干净的参考状态。结合流形绕行比率的增加，这些发现与轨迹穿越模型自然激活流形的情形相一致。为了度量相邻上下文的演化方式，我们将 Ollivier-Ricci 曲率从静态物品邻域进行了扩展（原文摘要至此截断）。

    arXiv:2612.14596v1 Announce Type: cross  Abstract: When sequential recommenders feed their predictions back into the input history, an initial ranking error can affect subsequent recommendations. We study how this error propagation changes the geometry of the model's hidden states. By replacing items in observed user sequences with counterfactual alternatives, we compare continuations that return to the observed sequence with those generated autoregressively. Across three Amazon Reviews categories, autoregressive continuations remain separated from the clean trajectories and show lower retrieval accuracy. Their hidden-state paths exhibit lower bending energy and greater straightness, while moving farther from clean reference states. Together with increased manifold detour ratios, these findings are consistent with trajectories that cut across the model's natural activation manifold. To measure how nearby contexts evolve, we extend Ollivier-Ricci curvature from static item neighbourhood
    
[^9]: FLEKHS：面向临床应用的、人在回路中的灵活知识采集系统

    FLEKHS: Flexible Knowledge Harvesting with Human-in-the-Loop for Clinical Applications

    [https://arxiv.org/abs/2612.14567](https://arxiv.org/abs/2612.14567)

    FLEKHS是一种无需大语言模型、在本地MongoDB中利用启发式方法与语义相似度构建临床知识库的系统，通过人在回路的可解释推理保障数据安全与人工监督，并可将验证后的属性和条件转换为MongoDB只读查询。

    

    我们提出了FLEKHS，它无需大语言模型即可在MongoDB数据库内为临床试验应用构建知识库。正如临床环境所要求的那样，敏感数据绝不离开服务器，并由人类始终保持监督。FLEKHS能够从扁平、部分嵌套或完全嵌套的集合中，通过启发式方法和语义相似度推断包含关系和关联关系，并将其存储为伪图，其中带有记录每一条推理提议和每一个人工决策的推理状态。推理过程是可解释的，用户可以在验证每一步之前更改阈值、编辑关系并重新推断。随后，用户可以使用经过验证的知识库，将一组属性和条件转换为MongoDB只读查询。

    arXiv:2612.14567v1 Announce Type: cross  Abstract: We present FLEKHS, which harvests a knowledge base for clinical trial applications inside a MongoDB database without a large language model. Sensitive data never leave the server, and humans keep oversight, as clinical settings require. From collections that are flat, partly nested or fully nested, FLEKHS infers containment and associative relationships through heuristics and semantic similarity, and stores them as a pseudo-graph with an inference state that records every proposal and every human decision. The inference is explainable, and the user can change thresholds, edit relationships and re-infer before validating each step. Users can then use the validated knowledge base to convert a set of attributes and conditions into a MongoDB read-only query.
    
[^10]: ALEX：通过复杂度感知路由与一致性驱动证据优化的自适应法律检索增强生成

    ALEX: Adaptive Legal RAG via Complexity-Aware Routing and Coherence-Driven Evidence Optimization

    [https://arxiv.org/abs/2612.14550](https://arxiv.org/abs/2612.14550)

    该论文提出ALEX框架，通过复杂度感知的动态工作流路由和一致性驱动的证据优化，解决了现有法律RAG系统推理深度不匹配和证据不连贯的问题。

    

    法律检索增强生成（RAG）已成为回答基于领域知识的法律问题的有效范式。然而，现有的法律RAG系统在两个方面仍存在局限：（i）推理遵循与查询无关的固定工作流程，导致推理深度与问题不匹配，损害了准确性与效率之间的权衡；（ii）检索仅根据查询与段落的相关性选择top-k段落，而未强制保证证据集合层面的连贯性，因此不连贯的证据可能会淹没并误导下游的法律推理。为了解决这些局限，我们提出了ALEX，一个将复杂度感知的工作流路由与一致性驱动的证据优化相统一的自适应法律执行框架。ALEX包括：（1）一个复杂度分类器，通过多指标评估和置信度驱动的伪标签将问题划分到三个复杂度级别；（2）一个动态路由机制，根据……将查询导向专门的推理工作流。

    arXiv:2612.14550v1 Announce Type: cross  Abstract: Legal retrieval-augmented generation (RAG) has become an effective paradigm for answering domain-grounded legal questions. However, existing legal RAG systems remain limited in two aspects: (i) reasoning follows a query-agnostic workflow, which results in mismatched reasoning depth and degrades the accuracy--efficiency trade-off; and (ii) retrieval selects top-k passages by query--passage relevance without enforcing set-level coherence, so incoherent evidence can overwhelm and mislead downstream legal reasoning. To address these limitations, we propose ALEX, an Adaptive Legal EXecutor framework that unifies complexity-aware workflow routing with coherence-driven evidence optimization. ALEX includes (1) a complexity classifier that assigns questions to three complexity levels via multi-metric assessment and confidence-driven pseudo-labeling, (2) a dynamic routing mechanism that directs queries to specialized reasoning workflows based on
    
[^11]: 超越幻觉式引用：面向论断验证的RAG与智能体方法基准测试

    Beyond Hallucinated References: A Benchmark of RAG and Agentic Approaches for Claim Verification

    [https://arxiv.org/abs/2612.14537](https://arxiv.org/abs/2612.14537)

    该论文提出了首个针对“引用真实但被误用”场景的引用支撑论断验证基准，系统对比了标准RAG与智能体RAG在多个数据集和LLM上的表现，发现智能体检索并非普遍优于标准RAG，且性能随任务复杂度显著下降。

    

    随着AI辅助写作的日益普及，检查引用文献是否真正支持科学论断变得越来越重要。现有工具可以检测不存在的参考文献，但无法解决引用真实却被误用时的论断-来源不匹配问题。我们在两种设置下对基于引用的论断验证进行了基准测试：标准检索增强生成（RAG）以及采用迭代式工具检索的智能体RAG变体。在三个数据集（FEVER、MMLongBench和科学错误检测数据集）和四个大语言模型上的实验表明，性能随任务复杂度的增加而大幅下降。智能体检索并非在所有情况下都优于标准RAG：对于Gemma-4 31B，智能体检索始终更优；但对于Qwen3.6-35B-A3B和GPT-OSS 120B，它仅在两个更复杂的数据集上表现更好；而GPT 5.4-mini除在错误检测数据集外均出现性能下降。增加检索深度并不能可靠地提升更难数据集上的Macro-F1分数，这表明（摘要在此处截断）。

    arXiv:2612.14537v1 Announce Type: cross  Abstract: As AI-assisted writing becomes common, checking whether cited sources truly support scientific claims is increasingly important. Existing tools can detect non-existent references, but they do not address claim-source mismatch when citations are real but misused. We benchmark citation-grounded claim verification with two settings: standard retrieval-augmented generation (RAG) and an agentic RAG variant with iterative tool-based retrieval. Across three datasets (FEVER, MMLongBench, and the scientific Error Detection dataset) and four LLMs, performance drops substantially with task complexity. Agentic retrieval is not universally better than standard RAG: with Gemma-4 31B the former is consistently better, but with Qwen3.6-35B-A3B and GPT-OSS 120B it is only better on the two more complex datasets. GPT 5.4-mini degrades except on Error Detection. Increasing retrieval depth does not reliably improve Macro-F1 on the harder datasets, indicat
    
[^12]: 布局复杂度无法预测抽取损失：一项面向小型与大型语言模型路由信号的预注册测试

    Layout Complexity Does Not Predict Extraction Loss: A Pre-Registered Test of a Routing Signal for Small and Large Language Models

    [https://arxiv.org/abs/2612.14284](https://arxiv.org/abs/2612.14284)

    该预注册研究表明，文档布局复杂度评分（如MSRI）并不能预测廉价文本抽取是否会造成内容损失，因此不适合作为在小型语言模型与更大模型之间进行路由的信号。

    

    文档处理流水线可以通过对每个PDF进行路由来节省推理成本：如果其文本能够被干净地抽取出来，纯文本抽取配合一个小型语言模型（SLM）即可处理；否则则交给OCR、视觉-语言模型（VLM）或更大的模型。路由信号必须在推理之前计算，且相对于它所节省的推理成本而言开销要足够小。一个自然的选择是文档在结构上呈现出的复杂程度。我们测试了该信号是否能预测廉价的文本抽取是否会丢失内容。我们构建了一个五级评分标准，标注者仅凭可见版面判断文档对自动化抽取的难度，并对来自五个文档家族的90个原生数字PDF进行了双重标注（首轮独立评分的加权Cohen's kappa = 0.56）。MSRI（多模态结构丰富度指数，Multimodal Structural Richness Index）是一个通过pdfplumber在CPU上计算的闭式布局评分，每篇文档的中位数计算耗时为0.8秒，其留一法kappa达到0.38，在统计上与……（注：原文摘要至此被截断）

    arXiv:2612.14284v1 Announce Type: new  Abstract: A document pipeline can save on inference by routing each PDF. If its text extracts cleanly, plain text extraction and a small language model (SLM) can handle it; if not, it goes to OCR, a vision-language model (VLM) or a larger model. The routing signal has to be computed before inference and cost little next to the inference it saves. A natural choice is how structurally complex a document looks. We test whether that signal predicts whether cheap text extraction will lose content. We build a five-tier rubric on which annotators judge, from the visible layout alone, how hard a document will be for automated extraction, and double-annotate 90 born-digital PDFs from five document families (weighted Cohen's kappa = 0.56 on a first independent pass). MSRI (Multimodal Structural Richness Index), a closed-form layout score computed with pdfplumber in a median 0.8 s per document on a CPU, reaches leave-one-out kappa = 0.38, statistically tied 
    
[^13]: 基于商品标题生成的LLM推荐系统中标题风格曝光偏移的审计

    Auditing Title-Style Exposure Shifts in LLM Recommenders with Item Title Generation

    [https://arxiv.org/abs/2612.14249](https://arxiv.org/abs/2612.14249)

    本文提出一种实证审计框架，揭示了标题生成型LLM推荐系统中，按词性、句法结构和风格嵌入划分的标题风格群体会遭受系统性的曝光放大或抑制，且该现象无法完全由商品流行度解释。

    

    标题生成型LLM推荐系统将商品标题用作文本标识符，这引出了一个疑问：标题风格是否与商品曝光相关联。本文研究了“标题风格曝光偏移”，即相对于用户历史和商品池参考分布，某些标题风格群体被系统性放大或抑制的现象。我们开发了一种实证审计方法：（1）基于词性模式、句法结构和学习到的风格嵌入构建标题风格群体；（2）测量输出分布相对于行为参考分布与可得性参考分布的凸混合在分布层面的发散程度；（3）量化相对于这些参考的群体层面的放大与抑制。我们进一步考察了这些偏移在不同分组粒度下的稳健性及其在不同排名区间中的变化，并评估商品流行度能否解释所观察到的偏移。在三个亚马逊商品领域的实验结果表明……

    arXiv:2612.14249v1 Announce Type: new  Abstract: Title-generating LLM recommenders use item titles as textual identifiers, raising the question of whether title style is associated with item exposure. In this paper, we study title-style exposure shifts, the systematic amplification or suppression of title-style groups relative to user-history and item-pool reference distributions. We develop an empirical audit that (1) constructs title-style groups based on part-of-speech patterns, syntactic structures, and learned style embeddings; (2) measures distribution-level output divergence from convex mixtures of behavioral and availability-based references; and (3) quantifies group-level amplification and suppression relative to these references. We further examine the robustness of these shifts across grouping granularities and their variation across rank bands, and assess whether item popularity can explain the observed shifts. Experimental results across three Amazon product domains reveal
    
[^14]: BadCarrier：利用GraphRAG检索接口进行提示注入攻击

    BadCarrier: Exploiting GraphRAG Retrieval Interfaces for Prompt Injection

    [https://arxiv.org/abs/2612.14246](https://arxiv.org/abs/2612.14246)

    该论文发现GraphRAG检索中“获得检索相关性的图对象与最终暴露给大模型的文本可以不一致”这一结构性漏洞，并提出BadCarrier攻击，通过在同一文档中共置查询对齐的路由块和提示块，实现查询感知的黑盒文档注入式提示攻击。

    

    图检索增强生成（GraphRAG）可能会暴露并非因查询相关性而被排序的源文本。以往针对传统RAG的攻击主要针对段落检索或答案生成阶段，而针对GraphRAG的攻击通常以图知识或推理为目标。通过将GraphRAG检索形式化为“查询到图的映射、图传播、图到文本的投影”三个阶段，我们发现了一种结构性的提示注入漏洞：获得检索相关性的图对象不一定是暴露给大语言模型（LLM）的文本。该漏洞允许从路由块中提取的与查询对齐的条目获得图访问权限并传播相关性，而投影阶段则会将其共享的携带提示注入内容的文档返回给答案生成器。为利用这一漏洞，我们设计了BadCarrier——一种查询感知的黑盒文档注入攻击，它在单个文档中同时放置与查询对齐的路由块和提示块。

    arXiv:2612.14246v1 Announce Type: new  Abstract: Graph Retrieval-Augmented Generation (GraphRAG) can expose source text that was not itself ranked for query relevance. Prior attacks on conventional RAG target passage retrieval or answer generation, while attacks on GraphRAG typically target graph knowledge or reasoning. By formalizing GraphRAG retrieval as query-to-graph mapping, graph propagation, and graph-to-text projection, we identify a structural prompt-delivery vulnerability: the graph object that earns retrieval relevance need not be the text exposed to the large language model (LLM). The vulnerability allows query-aligned entries extracted from a routing block to gain graph access and propagate relevance, while projection returns their shared prompt-bearing document to the answer generator. To exploit this vulnerability, we design BadCarrier, a query-aware black-box document-injection attack that co-locates a query-aligned routing block and a prompt block in one document. Acro
    
[^15]: 客观与主观内容理解：量化基础模型世界知识与用户行为之间的差距用于短视频互动预测

    Objective vs. Subjective Content Understanding: Quantifying the Gap Between World Knowledge in Foundation Models And User Behavior For Short-Video Engagement Forecast

    [https://arxiv.org/abs/2612.14174](https://arxiv.org/abs/2612.14174)

    该论文量化了基础模型所编码的客观世界知识与用户交互行为中蕴含的主观理解之间的差距，揭示了现代推荐系统中“两者重合”这一隐含假设的代价。

    

    基础模型编码了客观的、基本静态的世界知识，这些知识以语言形式形式化，并且越来越多地以像素和其他模态呈现。但它们对嵌入在用户行为中的知识的捕捉程度如何——这些信号是嘈杂的、依赖于上下文的、且本质上主观的？现代推荐系统在很大程度上隐含地假设两者是重合的：冷启动依赖多模态嵌入相似性，生成式检索则从冻结的多模态编码器中导出语义ID。我们使这一假设显式化并衡量其代价。利用大规模短视频数据，我们通过两个任务量化了客观内容理解（冻结的基础模型嵌入）与主观内容理解（针对交互数据端到端调优的模型）之间的差距。首先，我们沿着主观信号的分级阶梯预测内容项目的生命周期互动率——即基于冻结嵌入的学习头部与端到端微调的对比。

    arXiv:2612.14174v1 Announce Type: new  Abstract: Foundation models encode objective, largely static world knowledge, formalized in language and, increasingly, in pixels and other modalities. But how well do they capture the knowledge embedded in user behavior - signals that are noisy, context-dependent, and irreducibly subjective? Much of modern recommendation implicitly assumes the two coincide: cold-start leans on multi-modal embedding similarity, and generative retrieval derives semantic IDs from frozen multi-modal encoders. We make this assumption explicit and measure its cost.   Using large-scale short-video data, we quantify the gap between objective content understanding (frozen foundation model embeddings) and subjective content understanding (models tuned end-to-end to interaction data) through two tasks. First, we predict a content item's lifetime engagement rates along a graded ladder of subjective signal - a learned head over frozen embeddings versus end-to-end fine-tuning.
    
[^16]: 在固定检索质量下评估向量搜索：ANN库的跨架构CPU基准测试

    Evaluating Vector Search at Fixed Retrieval Quality: A Cross-Architecture CPU Benchmark of ANN Libraries

    [https://arxiv.org/abs/2612.14076](https://arxiv.org/abs/2612.14076)

    该论文提出以固定检索质量（通过bootstrap下界保持99%的精确搜索MRR@10或nDCG@10）而非召回率来评估ANN库，并在五种x86和ARM CPU上对六个主流库进行跨架构基准测试，结果表明其基于二进制编码检索加精排的sweet-ANN系统速度最快。

    

    近似最近邻（ANN）索引通常在召回率目标下进行比较，而应用实际感知的是最终排序结果的检索质量；在代码搜索任务上，召回率在两个方向上都误判了这种质量（探索性研究）。因此，我们将每个系统约束在其最快的配置下，该配置通过自助法（bootstrap）下界在开发查询上保持精确搜索99%的MRR@10或nDCG@10，且该下界在任何保留查询运行之前被冻结；这一做法仅用于选择配置，并不为新查询提供任何保证。我们的系统sweet-ANN来自开源的sweet-search引擎，使用二进制编码查找候选向量（向量数不超过15万时进行精确扫描，超过时进行HNSW遍历），随后对其进行精排重打分。我们将其与六个库（FAISS、USearch、hnswlib、ScaNN、DiskANN和Intel SVS）在五个x86和ARM CPU上进行比较，单核单查询依次执行。在两批全新的50万和100万向量数据集上进行的预注册复制实验中，使用同一嵌入模型和三个云CPU，它速度更快（摘要在此处截断）。

    arXiv:2612.14076v1 Announce Type: new  Abstract: Approximate nearest-neighbour indexes are usually compared at a recall target, although applications see the retrieval quality of the final ranking; on code search, recall misjudged that quality in both directions (exploratory). We therefore hold each system to its fastest configuration that keeps 99% of exact-search MRR@10 or nDCG@10 on development queries by a bootstrap lower bound, frozen before any held-out query runs; this selects configurations and guarantees nothing for new queries. Our system, sweet-ANN from the open-source sweet-search engine, finds candidates with binary codes (an exact scan up to 150k vectors, an HNSW walk above) and rescores them. It is compared with six libraries (FAISS, USearch, hnswlib, ScaNN, DiskANN and Intel SVS) on five x86 and ARM CPUs, one query at a time on one core. In a pre-registered replication on two fresh sets of 0.5M and 1M vectors, with one embedding model and three cloud CPUs, it was faster
    
[^17]: 将零售商商品目录映射到援助类别：面向现金和代金券援助的CPU端多语言产品分类

    Mapping Retailer Assortments onto Aid Categories: Multilingual Product Categorisation on the CPU for Cash and Voucher Assistance

    [https://arxiv.org/abs/2612.14018](https://arxiv.org/abs/2612.14018)

    提出了catsort——一个可在CPU上部署的1.18亿参数多语言双编码器，利用中心化原型和枢纽度校正技术，无需重新训练即可将零售商商品目录一键映射到援助项目的商品类别，为现金和代金券援助提供了高效的多语言产品分类方案。

    

    通过零售商发放的限制性现金和代金券援助，需要将每个零售商商品目录中的每一件商品反复映射到援助项目的商品类别上，每个零售商的商品数量达数万件。商品标题是多语言且含噪声的，各援助项目之间的类别清单各不相同，目标类别清单中不存在标注数据，且部署环境仅限于CPU服务器。我们提出了catsort，一个1.18亿参数的多语言双编码器，它通过对文本类别卡的中心化原型并施加枢纽度校正来为商品标题评分，因此新目录只需一次编码处理，无需重新训练。该模型在126种语言的100万个商品标题上训练，由开源权重语言模型裁判标注了GS1 GPC、UNSPSC、ISO 18245商户类别代码和Google产品分类体系。在2,002个项目的黄金测试集上，GPC、UNSPSC和MCC的accuracy@1分别达到0.37、0.34和0.34，在商户Google标签上达到0.32；accuracy@5为0……

    arXiv:2612.14018v1 Announce Type: new  Abstract: Restricted cash and voucher assistance delivered through retailers requires every item of each retailer's assortment to be mapped onto the programme's goods categories, repeatedly, at tens of thousands of items per retailer. Titles are multilingual and noisy, category lists differ between programmes, no labelled data exist in the target lists, and deployment is limited to CPU servers. We present catsort, a 118-million-parameter multilingual bi-encoder that scores titles against centred prototypes of textual category cards with a hubness correction, so a new catalogue needs one encoding pass and no retraining. It was trained on one million titles in 126 languages, labelled for GS1 GPC, UNSPSC, ISO 18245 merchant category codes and the Google Product Taxonomy by open-weight language-model judges. On 2,002-item gold sets it reaches accuracy@1 of 0.37, 0.34 and 0.34 for GPC, UNSPSC and MCC, and 0.32 on merchant Google labels; accuracy@5 is 0
    
[^18]: 改进改进者：递归式框架改进会在网络搜索智能体中涌现吗？

    Improving the Improver: Does Recursive Harness Improvement Emerge in Web Search Agents?

    [https://arxiv.org/abs/2612.14010](https://arxiv.org/abs/2612.14010)

    该论文提出创建者-执行者协同进化框架与逐代评估协议，发现进化后的创建者虽能超越初始创建者，但其框架改进能力在各代间波动而非持续累积，表明递归式框架改进尚未真正涌现。

    

    自动框架优化的最新进展使智能体不仅能够改进其解决任务的框架，还能改进用于改进的机制本身。然而，自主进化能否实现“递归式框架改进”（RHI），即每一代都成为比前代更优秀的框架改进者，仍不清楚。我们在网络搜索智能体中研究了这一问题。我们开发了一个自主的创建者-执行者协同进化框架，其中两个角色共享同一个固定的基础模型，并引入了一种逐代评估协议，在相同条件下衡量每个创建者的框架改进能力。在三个网络搜索基准和三个基础模型上的实验表明，进化后的创建者可以超越初始创建者，但其收益在各代之间波动而非持续累积——这一差异是仅对比首代与末代的评估方式所忽视的。协同进化产生了能够检索证据的执行者……

    arXiv:2612.14010v1 Announce Type: cross  Abstract: Recent advances in automatic harness optimization have enabled agents to improve not only their task-solving harnesses but also the mechanisms that improve them. However, whether autonomous evolution can achieve Recursive Harness Improvement (RHI), where each generation becomes a better harness improver than its predecessor, remains unclear. We investigate this question in web search agents. We develop an autonomous creator-executor co-evolution framework in which both roles share a fixed base model, and introduce a generation-wise evaluation protocol that measures each creator's harness-improving capability under identical conditions. Experiments across three web search benchmarks and three base models show that evolved creators can surpass the initial creator, but their gains fluctuate across generations rather than accumulating, a difference that first-versus-last comparisons overlook. Co-evolution yields executors that retrieve evi
    
[^19]: MaxSim 并非单一函数：LIRK-Bench——面向 ColBERT 风格重排序的 CPU 后期交互内核基准测试

    MaxSim Is Not One Function: LIRK-Bench, a Benchmark of CPU Late-Interaction Kernels for ColBERT-Style Reranking

    [https://arxiv.org/abs/2612.13986](https://arxiv.org/abs/2612.13986)

    本文提出 LIRK-Bench，首个对 ColBERT 风格重排序的 CPU 后期交互（MaxSim）内核进行正确性校验的基准，发现了包括 NumKong 在 Intel AMX CPU 上产生无效分数在内的两个新缺陷，并揭示了在 answerai-colbert-small 等分数接近的场景下不精确实现会导致高达 21% 的 nDCG@10 损失。

    

    用于 ColBERT 风格重排序的后期交互（MaxSim）库在归一化、截断和填充方式上各不相同，因此缺乏正确性检查的延迟比较实际上是在比较不同的函数。我们提出了 LIRK-Bench（后期交互重排序内核基准），它在来自开源代码搜索引擎 sweet-search 和两个 BEIR 数据集的重排序调用上，将每个实现与其自身评分契约对应的 float64 参考实现进行对比检验。该基准在五个 CPU 上、在记录的代码冻结版本下，将该引擎的 int4 内核 sweet-maxsim 与 NumPy、PyTorch、maxsim-cpu、NextPlaid 和 NumKong 进行了比较。这些检验发现了两个新缺陷（包括 NumKong 在 Intel AMX CPU 上产生无效分数），并证实了一个已知缺陷。在 ColBERTv2 上几乎无害的实现选择，在候选分数彼此接近的 answerai-colbert-small 上代价高昂：int4 规则最多损失 21% 的 nDCG@10，NumKong 的得分仅达到其精确分数的一半左右。对于 ColBERTv2，在冻结前固定……（摘要原文在此处截断）

    arXiv:2612.13986v1 Announce Type: new  Abstract: Late-interaction (MaxSim) libraries for ColBERT-style reranking differ in normalization, clamping and padding, so a latency comparison without a correctness check compares different functions. We present LIRK-Bench (Late-Interaction Reranking Kernels), which checks each implementation against a float64 reference of its own scoring contract on rerank calls from the open-source code-search engine sweet-search and two BEIR datasets. It compares the engine's int4 kernel, sweet-maxsim, with NumPy, PyTorch, maxsim-cpu, NextPlaid and NumKong on five CPUs under a recorded freeze. The checks found two new defects, including invalid NumKong scores on Intel AMX CPUs, and confirmed a known one. Choices almost harmless on ColBERTv2 are costly on answerai-colbert-small, whose candidate scores lie close together: the int4 rule loses up to 21% of its nDCG@10, and NumKong reaches about half of its exact score. For ColBERTv2, a test fixed before the held-
    
[^20]: 一种用于AMiner引文网络学术论文推荐的文本注意力图卷积网络

    A Text-Attentive GCN for Scholarly Paper Recommendation on the AMiner Citation Network

    [https://arxiv.org/abs/2612.13931](https://arxiv.org/abs/2612.13931)

    该论文提出一种融合图卷积网络与文本注意力机制的学术推荐方法，利用共同作者与引用关系构建图并结合摘要TF-IDF特征，通过聚类伪标签训练，在AMiner引文网络上取得92.2%的验证准确率。

    

    研究人员在快速增长文献中难以找到相关论文。文本信号与关系信号是论文推荐系统的常见输入，我们描述了一个将二者结合的流程。论文构成一个图，其边来自共同作者和引用关系，每篇论文带有其摘要的词频-逆文档频率（TF-IDF）特征以及书目元数据。图卷积网络（GCN）对该图进行编码，文本注意力分支对摘要词进行重新加权，两个输出被融合为论文嵌入。由于语料库没有相关性判断标注，模型被训练来预测由聚类得到的伪标签，推荐结果则根据嵌入之间的余弦相似度进行排序。在AMiner引文网络的一个随机子集上，该模型在伪标签任务上达到了92.2%的验证准确率。如果候选论文与查询论文属于同一聚类即被视为相关，则排序结果……

    arXiv:2612.13931v1 Announce Type: new  Abstract: Researchers struggle to find relevant papers in a fast-growing literature. Text and relational signals are common inputs to paper recommenders, and we describe a pipeline that combines both. Papers form a graph whose edges come from shared authors and citations, and each paper carries term frequencyinverse document frequency (TF-IDF) features of its abstract together with bibliographic metadata. A graph convolutional network (GCN) encodes the graph, a text attention branch re-weights abstract terms, and the two outputs are fused into a paper embedding. Because the corpus has no relevance judgements, the model is trained to predict cluster-derived pseudo-labels, and recommendations are ranked by cosine similarity between embeddings. On a random subset of the AMiner citation network, the model reaches 92.2% validation accuracy on the pseudo-label task. If a candidate is relevant if it is in the same cluster as the query, the rankings have 
    
[^21]: 在交互日志上选择的重排序权重是否遵守精度预算？来自KuaiRec的证据

    Do Re-ranking Weights Selected on Interaction Logs Respect an Accuracy Budget? Evidence from KuaiRec

    [https://arxiv.org/abs/2612.13864](https://arxiv.org/abs/2612.13864)

    该研究利用 KuaiRec 近乎完全观测的数据发现，在他人交互日志上为多样性/校准重排序调参选出的权重经常违反预设精度预算（38% 超支、23% 超支两倍，且在基于正播放训练模型的校准重排序中最严重），说明离线日志会低估重排序带来的精度损失。

    

    研究团队通常在较小的精度预算内，基于离线日志来调整多样性或校准重排序器的权重 λ。我们检验了这类选择在 KuaiRec 近乎完全观测的矩阵（1,411 个用户 × 3,327 个视频）上是否能守住预算。针对 14 个推荐器与 MMR 或校准重排序的组合，一个预先定义的规则会在 NDCG@10 损失不超过 2% 的约束下，选出能最大化用户喜欢物品间多样性的 λ，并在留出用户上对每个选择进行检验（100 次随机划分）。结果显示：在其他用户日志上选出的权重在 38% 的检验中超出预算，在 23% 的检验中超出预算两倍；而基于完全观测反馈选择时，这两个比例分别为 20% 和 5%。两倍超支集中在七个基于正播放训练的模型的校准重排序上（56% 对 0%）。在这些情形下，日志会低估精度成本，尤其当重排序使推荐列表偏向更长视频时；即使采用时长调整的标签，也只能将超支比例降至 37%（对比 4%）。均匀 1% 子采样……（摘要在此处截断）

    arXiv:2612.13864v1 Announce Type: cross  Abstract: Teams often tune the weight $\lambda$ of a diversity or calibration re-ranker on offline logs within a small accuracy budget. We check whether such choices keep the budget on KuaiRec's nearly fully observed matrix (1,411 users $\times$ 3,327 videos). For 14 recommenders combined with MMR or calibrated re-ranking, a predefined rule picks the $\lambda$ that maximizes diversity among liked items within a 2% loss of NDCG@10, and each choice is checked on held-out users (100 random splits). Weights chosen on other users' logs exceed the budget in 38% of checks and twice it in 23%, against 20% and 5% when chosen on fully observed feedback. Twofold excesses concentrate on calibrated re-ranking of the seven models trained on positive plays (56% against none). There the logs understate the accuracy cost, especially when re-ranking shifts lists toward longer videos; a duration-adjusted label lowers it only to 37% (against 4%). Uniform 1% subsamp
    
[^22]: 异步注意力

    Async Attention

    [https://arxiv.org/abs/2612.13771](https://arxiv.org/abs/2612.13771)

    提出异步注意力方法，将注意力输出的使用延迟到后续步骤以将其移出关键路径，在平均准确率仅下降0.3个百分点的前提下，于128k-10M上下文长度上实现数倍的注意力解码延迟降低，同时保持GPU显存占用恒定。

    

    长上下文LLM解码速度慢且内存消耗大，因为各层必须等待注意力机制读取不断增长的KV缓存，而这些缓存会占满稀缺的GPU显存。我们提出了异步注意力，它将注意力输出的使用延迟到后续步骤，从而将注意力从关键路径上移除。在解码阶段，异步注意力可以与后续层并行运行，可以对相邻token进行批处理以共享KV缓存读取，也可以在CPU上基于卸载的KV缓存/向量数据库以稀疏注意力/检索的方式运行，从而在隐藏其延迟的同时保持GPU显存占用恒定。预填充和序列并行训练并未得到加速。我们在约120亿参数的MoE模型和约3.5万亿训练token的规模上进行了受控消融实验。平均准确率仅下降0.3个百分点。作为交换，在128k至10M的上下文长度范围内，异步注意力将注意力解码延迟降低了1.9-4.9倍（GPU上的密集注意力）、3.3-7.5倍（GPU上的稀疏注意力），以及至少52-12倍（截断）。

    arXiv:2612.13771v1 Announce Type: cross  Abstract: Long-context LLM decoding is slow and memory-intensive since layers wait for attention to read a growing KV cache that fills scarce GPU memory. We introduce asynchronous attention (async attention), which delays the use of attention outputs to later steps, taking attention off the critical path. During decode, async attention can run in parallel with subsequent layers, be batched across adjacent tokens to share KV-cache reads, or run as sparse attention/retrieval on CPU over an offloaded KV cache / vector database, hiding its latency while keeping GPU memory usage constant. Prefill and sequence-parallel training are not sped up. We run controlled ablations at a scale of ~12B-parameter MoEs and ~3.5T training tokens. Average accuracy drops by 0.3 percentage points. In exchange, across context lengths of 128k-10M, async attention reduces the attention decode latency by 1.9-4.9x (dense on GPU), 3.3-7.5x (sparse on GPU), and at least 52-12
    
[^23]: OmniDeBERTa：用一个能嵌入、决策与写作的高效编码器取代模态塔，横跨文本、图像与语音

    OmniDeBERTa: Replacing Modality Towers with One Efficient Encoder that Embeds, Decides and Writes across Text, Images and Speech

    [https://arxiv.org/abs/2612.11176](https://arxiv.org/abs/2612.11176)

    OmniDeBERTa 用单一 DeBERTa 主干加每模态前馈专家取代传统分离的多塔架构，仅 1.15 亿活跃参数即可同时完成文本、图像与语音的嵌入、token 级决策以及无需解码器的文本生成。

    

    多模态嵌入模型通常由分离的塔式结构构建，包含一个语言模型、一个视觉编码器和一个音频编码器，每个输入合计需运行数亿参数。我们提出 OmniDeBERTa，这是一系列紧凑的编码器，其中文本、图像和语音通过同一个 DeBERTa 主干，每种模态配有对应的前馈专家。该编码器从零开始训练，训练中唯一使用的预训练网络是多塔教师模型 EmbeddingGemma-2，它在两个深度上对学生模型进行监督：中间层预测教师模型补丁特征与帧特征的离散编码，顶层则匹配教师模型的嵌入及其邻域。在同一个主干中进行掩码语言建模和跨模态重建，使编码器无需解码器即可完成 token 级决策并撰写字幕与转录文本。凭借 1.15 亿活跃参数，OmniDeBERTa-300M-A115M-Embedder 在 MTEB(eng, v2) 上取得 66.3 分。

    arXiv:2612.11176v1 Announce Type: new  Abstract: Multimodal embedding models are usually built from separate towers, with a language model, a vision encoder and an audio encoder that together run hundreds of millions of parameters per input. We present OmniDeBERTa, a family of compact encoders in which text, images and speech pass through one DeBERTa trunk with a feed-forward expert per modality. The encoder is trained from scratch, and the only pre-trained network used in training is a multi-tower teacher, EmbeddingGemma-2, which supervises two depths of the student. A middle layer predicts discrete codes of the teacher's patch and frame features, and the top layer matches the teacher's embeddings and their neighbourhoods. Masked language modelling and cross-modal reconstruction in the same trunk let the encoder also make token-level decisions and write captions and transcripts without a decoder. With 115M active parameters, OmniDeBERTa-300M-A115M-Embedder scores 66.3 on MTEB(eng, v2)
    
[^24]: LTV-GPT：一种面向任意时间跨度客户生命周期价值预测的生成式框架

    LTV-GPT: A Generative Framework for Any-Horizon Customer Lifetime Value Prediction

    [https://arxiv.org/abs/2612.11153](https://arxiv.org/abs/2612.11153)

    该论文提出LTV-GPT生成式框架，通过显式建模每日价值轨迹并解决价值离散化损失、曝光偏差及逐点目标函数等三大挑战，实现用单个模型预测任意时间跨度的客户生命周期价值。

    

    客户生命周期价值（LTV）是用户在与企业的整个关系期间所产生的总价值。大多数现有的LTV方法直接对预定义时间跨度的累计价值进行回归，将底层的每日价值轨迹压缩为端点目标。与之相比，生成式范式显式地建模未来价值轨迹，使单个模型能够推导出预测窗口内任意时间跨度的累计LTV。然而，这种建模方式带来了三个挑战。第一，基于token的自回归生成需要对连续的每日价值进行离散化，但标准的分类损失忽略了不同价值区间之间的数值距离。第二，教师强制通过训练与推理之间的不匹配造成曝光偏差，而零膨胀和长尾的价值分布放大了由此产生的误差传播。第三，逐点的每日目标函数即使……（摘要在此处截断）

    arXiv:2612.11153v1 Announce Type: cross  Abstract: Customer lifetime value (LTV) is the total value a user generates throughout their relationship with a business. Most existing LTV methods directly regress cumulative value at predefined horizons, compressing the underlying daily value trajectory into endpoint targets. In contrast, the generative paradigm explicitly models the future value trajectory, enabling a single model to derive cumulative LTV at any horizon within the prediction window. However, this formulation introduces three challenges. First, token-based autoregressive generation requires discretizing continuous daily value, but the standard categorical loss ignores numerical distances between value bins. Second, teacher forcing creates exposure bias through a train-inference mismatch, while the zero-inflated and long-tailed value distribution amplifies the resulting error propagation. Third, pointwise daily objectives penalize small shifts in purchase timing even when the 
    
[^25]: 高效且有效：基于即插即用重构式晚期交互的视觉文档检索

    Efficient yet Effective: Visual Document Retrieval via Plug-and-Play Reconstructive Late Interaction

    [https://arxiv.org/abs/2612.10866](https://arxiv.org/abs/2612.10866)

    提出ReLI框架，一种面向冻结多向量视觉文档检索模型的即插即用方法，用稀疏页面-令牌代码替代密集语料库嵌入，并在MaxSim评分前对代码进行解码重构，在显著降低存储与计算成本的同时持续提升检索排序精度。

    

    多向量视觉文档检索（VDR）模型使用晚期交互进行细粒度的查询-页面匹配，但密集的页面-令牌存储和全语料库范围内的MaxSim计算代价高昂。近期工作使用稀疏自动编码器（SAE）将密集的令牌嵌入编码为稀疏代码，并直接在稀疏空间中执行最终的晚期交互评分，从而降低语料库存储和每次比较的成本。然而，全语料库范围的令牌评分依然昂贵，且严格的稀疏预算会扭曲用于排序的令牌相似度。我们发现这些稀疏代码保留了足够的关联信息用于候选检索，而在执行MaxSim之前对相同代码进行解码能够持续改善最终排序结果。受这些发现的启发，我们提出了重构式晚期交互（ReLI），这是一个面向冻结多向量VDR骨干网络的即插即用框架。ReLI用稀疏的页面-令牌代码替代密集的语料库嵌入，并通过页面级别的稀疏（原文摘要此处截断）

    arXiv:2612.10866v1 Announce Type: new  Abstract: Multi-vector visual document retrieval (VDR) models use late interaction for fine-grained query-page matching, but dense page-token storage and corpus-wide MaxSim are costly. Recent work uses sparse autoencoders (SAEs) to encode dense token embeddings as sparse codes and performs final late-interaction scoring directly in the sparse space, reducing corpus storage and per-comparison cost. However, corpus-wide token scoring remains expensive, and tight sparsity budgets distort the token similarities used for ranking. We find that the codes preserve enough relevance information for candidate retrieval. Decoding the same codes before MaxSim consistently improves final ranking. Motivated by these findings, we introduce Reconstructive Late Interaction (ReLI), a plug-and-play framework for frozen multi-vector VDR backbones. ReLI replaces dense corpus embeddings with sparse page-token codes and retrieves candidate pages through a page-level spar
    
[^26]: LazFormer：通过可迁移的生成式预训练扩展工业推荐中的Transformer

    LazFormer: Scaling Transformers for Industrial Recommendation via Transferable Generative Pre-training

    [https://arxiv.org/abs/2609.14978](https://arxiv.org/abs/2609.14978)

    LazFormer提出了一种面向工业推荐的可迁移生成式预训练方法，用于扩展Transformer，解决了预训练与排序之间特征不一致导致的负迁移以及稀疏参数过拟合等问题。

    

    Transformer凭借其出色的可扩展性在大语言模型中展现了良好的性能，已有若干研究探讨了Transformer在工业推荐中的可扩展性。这些研究通常依赖单一的排序模型从头开始同时优化稀疏和稠密参数，导致大量的计算资源消耗和缓慢的收敛。幸运的是，预训练模型通过为后续排序提供稀疏和稠密参数的良好初始化，为上述问题提供了一种有效的解决方案。然而，这类方法仍然面临两个主要局限：（1）由于预训练和排序中使用的输入特征通常不一致，直接将稠密参数从预训练迁移到排序可能导致负迁移；（2）排序过程中的多轮训练可能导致稀疏参数过拟合，而冻结稀疏参数则限制了它们的（摘要在此处截断）。

    arXiv:2609.14978v1 Announce Type: new  Abstract: Transformers have shown promising performance in LLMs due to their outstanding scalability, several studies have investigated the scalability of Transformers for industrial recommendation. They typically rely on a single ranking model to optimize both sparse and dense parameters from scratch, resulting in substantial computational resource consumption and slow convergence. Fortunately, the pre-training models offer an effective solution to the above issues by providing favorable initialization of both sparse and dense parameters for the subsequent ranking. However, they still face two major limitations: (1) Since the input features used in pre-training and ranking are usually inconsistent, directly transferring dense parameters from pre-training to ranking may lead to negative transfer. (2) Multi-epoch training during the ranking process may result in the overfitting of sparse parameters, while freezing the sparse parameters limits their
    
[^27]: 持续型大语言模型智能体中的可控记忆干扰

    Controlled Memory Interference in Continual LLM Agents

    [https://arxiv.org/abs/2608.07622](https://arxiv.org/abs/2608.07622)

    该论文提出可控记忆干扰（CMI）诊断框架，揭示在持续型LLM智能体的记忆演化中，良性积累影响有限，而关系特异性干扰会显著抑制记忆更新可塑性且几乎无稳定性收益。

    

    长期记忆使AI智能体能够在不同会话之间保持连续性、实现个性化行为，并通过积累的经验不断演化。然而，记忆演化并非仅仅是存储更多信息的过程：新经验可能会强化、修改或干扰现有的记忆状态。现有系统主要强调记忆构建和基于相关性的检索，但多条记忆可能同时保持相关性，却在状态、时间有效性或权威性上存在差异。我们提出了可控记忆干扰（CMI），这是一个受控诊断与数据生成框架，用于研究智能体记忆在不同记忆关系下如何演化。在受控记忆演化实验中，良性积累的影响有限，而关系特异性的干扰会显著抑制所测得的更新可塑性，且几乎没有带来稳定性方面的收益。在组合诊断中，成功需要同时检索指定……（原文摘要在此处截断）

    arXiv:2608.07622v2 Announce Type: replace  Abstract: Long-term memory enables AI agents to maintain continuity across sessions, personalize behavior, and evolve through accumulated experience. Yet memory evolution is not simply a process of storing more information: new experiences may reinforce, revise, or interfere with existing memory states. Existing systems mainly emphasize memory construction and relevance-based retrieval, but several memories may remain simultaneously relevant while differing in state, temporal validity, or authority. We introduce Controlled Memory Interference (CMI), a controlled diagnostic and data-generation framework for studying how agent memory evolves under different memory relationships. Across controlled memory evolution, benign accumulation has limited effects, whereas relationship-specific interference sharply suppresses measured update plasticity with little stability gain. In the composition diagnostic, success requires both retrieval of the designa
    
[^28]: 规模化弹夹：在大规模文档集合上训练模块化KV缓存

    Cartridges at Scale: Training Modular KV Caches over Large Document Collections

    [https://arxiv.org/abs/2606.04557](https://arxiv.org/abs/2606.04557)

    提出CAS训练框架，通过动态干扰项混合和内存高效的预算管理器实现可组合的多弹夹KV缓存训练，可扩展至超过百万token的文档集合，并比单体弹夹提升10-31个百分点。

    

    大型语言模型能够对长上下文进行推理，然而对数百万个token进行预填充是浪费的，因为其中许多内容在不同查询之间保持静态。弹夹通过将文档集合蒸馏为可复用的键值（KV）缓存来解决这一问题，从而在保持准确性的同时消除预填充。该方法的一个关键局限在于弹夹是单体且不可组合的：将整个集合编码为单个KV块无法扩展，而简单混合独立训练的弹夹会导致性能崩溃至接近随机水平。我们提出了规模化弹夹（CAS），这是一个用于可扩展多弹夹学习的训练框架，具有动态干扰项混合机制和一个内存高效的预算管理器，可以在GPU与持久化存储之间轮转数百个按文档划分的弹夹。我们的方法可扩展至超过一百万token的文档集合，相比单体弹夹提升了10-31个百分点。

    arXiv:2606.04557v2 Announce Type: replace  Abstract: Large Language Models can reason over long contexts, yet prefilling millions of tokens is wasteful as much of the content remains static across queries. Cartridges (Eyuboglu et al., 2026) address this by distilling document collections into reusable key-value (KV) caches that eliminate prefilling while preserving accuracy. A critical limitation of this approach is that cartridges are monolithic and non-compositional: encoding an entire collection into a single KV block does not scale, and naively mixing cartridges trained in isolation collapses performance to near chance. We introduce Cartridges at Scale (CAS), a training framework for scalable multi-cartridge learning with dynamic distractor mixing and a memory-efficient budget manager that rotates hundreds of per-document cartridges between GPU and persistent storage. Our approach scales to collections exceeding a million tokens, improving over a monolithic cartridge by 10--31 poin
    
[^29]: .OG：智能体时代的原生文件格式

    .OG: A Native File Format for the Agentic Era

    [https://arxiv.org/abs/2604.27820](https://arxiv.org/abs/2604.27820)

    提出与Markdown完全兼容的.og（ObjectGraph）文件格式，通过类型化节点、边、角色作用域和索引以及两步调用协议，让智能体只读取所需内容及其依赖闭包，从而大幅节省上下文消耗并保证作用域隔离。

    

    基于语言模型的智能体从技能文件、运行手册、计划和参考页面等文档中获取指令，而这些文档几乎全部以Markdown编写，通常的做法是将整个文件放入模型的上下文中。我们提出了ObjectGraph，一种扩展名为.og的文件格式，它在Markdown基础上增加了类型化节点、类型化边、角色作用域和索引，并设计了一个两步调用协议：智能体先读取索引，然后仅获取所需节点及其依赖的节点。任何Markdown文件都已经是有效的ObjectGraph文档，转译器可以在不改变内容的情况下添加注解——我们在30,550个文件上逐行验证了这一点。我们证明了该解析器恰好按前置顺序返回请求的深度有界依赖闭包，且角色所接收的内容不依赖于其作用域之外的内容。在272个文档上的914个问题中，通过该协议读取仅使用了约59%的（上下文）……（摘要原文在此处截断）

    arXiv:2604.27820v2 Announce Type: replace  Abstract: Agents built on language models take their instructions from documents such as skill files, runbooks, plans and reference pages. Almost all are written in Markdown, and the usual practice is to place the whole file in the model's context. We describe ObjectGraph, a file format with the extension .og that adds typed nodes, typed edges, role scopes and an index to Markdown, and a two-call protocol in which an agent reads the index and then fetches only the nodes it needs and the nodes those require. Any Markdown file is already a valid ObjectGraph document, and a transpiler adds the annotations without changing the content, which we check line by line on 30,550 files. We prove that the resolver returns exactly the depth-bounded dependency closure of a request in prerequisite order, and that what a role receives does not depend on content outside its scope. On 914 questions over 272 documents, reading through the protocol uses 59% of a 
    

