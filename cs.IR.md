# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [The Hidden Cost of Telling a Retrieval-Augmented Model Its Own Answer](https://arxiv.org/abs/2612.39682) | 本研究揭示了将模型自身闭卷答案写入提示词这一防御方法的隐性代价——它虽能在投毒情况下挽救模型已知的问题（准确率最多提升0.43），但当检索段落全部正确时，却会因模型自身的错误答案而损害未知问题的准确率（最多降低0.16）。 |
| [^2] | [Defending Digital Democracy: Mitigating Redundancy Attacks in Voting Advice Applications](https://arxiv.org/abs/2612.39555) | 本文提出基于克隆鲁棒加权公理化框架的自动化防御方法，通过对调查问题赋予非均匀权重来缓解选举建议应用中的冗余攻击，并在瑞士选举数据上验证了其有效性。 |
| [^3] | [Quantize, Repair, Check: How Far LLM Embedders and Rerankers Can Go Below 16 Bits](https://arxiv.org/abs/2612.39298) | 该研究系统评估了十六个LLM嵌入器与重排序器在低比特量化下的表现，发现基于MS MARCO文本计算的重要性矩阵（imatrix）配合小型低秩适配器，可使大多数模型在Q3_K_M量化下保持检索精度且不损失召回质量，实现中位66%的存储节省，且无需相关性标注即可预测量化损失。 |
| [^4] | [Evaluating Domain-Specific Language Models for Medical Report-Trial Linkage on a Large Expert-Curated Dataset: A Case Study on Schizophrenia Trials](https://arxiv.org/abs/2612.39258) | 该研究构建了首个大规模专家策展的精神分裂症报告-试验链接基准数据集（涵盖23,696份报告和16,125项试验），证明仅通过对比微调，参数量小60倍的领域特定模型即可超越大型通用嵌入模型（如OpenAI的text-embedding-3-large）。 |
| [^5] | [From Static Compression to Query-Adaptive Representation for Efficient Visual Document Retrieval](https://arxiv.org/abs/2612.39255) | 该论文提出了无需训练的查询条件重建（QCR）框架，通过在索引阶段保留紧凑的可重建变化、在检索阶段动态生成查询特定的页面表示，解决了静态压缩与查询相关检索之间的根本不匹配问题，兼顾了多向量检索的精度与内存计算效率。 |
| [^6] | [Causal Hypergraph Memory for Self-Evolving Multimodal Multilingual Agentic RAG](https://arxiv.org/abs/2612.39079) | 提出了因果超图记忆框架RMMMCHM，通过捕获实体、模态和语言之间的高阶关系并实现自进化记忆，显著提升了多模态多语言RAG的检索与生成性能，尤其有利于低资源语言。 |
| [^7] | [When Combining Sources Improves Estimation but Hurts Retrieval](https://arxiv.org/abs/2612.39071) | 将独立信息源与少样本结合虽能改善对检索目标的估计，但因无关记录的竞争反而可能降低检索精确率，且这种反转效应随返回列表长度呈现两个阈值的变化规律。 |
| [^8] | [DocLayout-MM-RAG Bench: A Provenance-Linked Benchmark for Document-Structure Representation, Supporting-Evidence Retrieval, and Answer Generation](https://arxiv.org/abs/2612.38955) | 该论文提出了DocLayout-MM-RAG Bench，一个溯源关联的基准，首次将文档结构表示、支持证据检索与答案生成三个环节纳入统一框架，用于系统评估视觉结构化文档上的检索增强生成（RAG）性能。 |
| [^9] | [The Style-Authorship Trade-off: Stopping Contrastive Content-Robust Authorship learning before style degrades](https://arxiv.org/abs/2612.38836) | 本文发现对比式作者身份对齐目标会使嵌入变得内容鲁棒却部分丢失风格信息（风格侵蚀），并提出STARGate方法在风格性能达到峰值前及时停止训练，以平衡内容鲁棒性与风格保留。 |
| [^10] | [Revision-Adaptive Patent Classification: Assigning Newly Introduced IPC Symbols without Task-Specific Retraining](https://arxiv.org/abs/2612.38698) | 本文提出一种无需重训练或目标标签示例的修订自适应专利分类方法，通过记忆检索提案、IPC层级导航与双LLM验证相结合，将新引入IPC分类号的精确恢复率从1.78%大幅提升至41.33%，跨组恢复率从0%提升至60.61%。 |
| [^11] | [EviCompose: Budget-Constrained Evidence Composition for Weak-Signal Risk Discovery over Long-Span, Cross-Session Histories](https://arxiv.org/abs/2612.38643) | 该论文提出EviCompose方法，在有限token预算下对跨会话长时序历史中稀疏、分散、隐性的弱证据进行组合，从而在市民服务平台上有效发现容易被忽视的高风险信号。 |
| [^12] | [When Does Symbolic Structure Help Retrieval from Meeting Archives? Comparing Evidence Gathering and Precedent Search](https://arxiv.org/abs/2612.38552) | 该论文提出一种模式固定、内容开放的STAR式神经符号情景记忆，用以研究符号结构何时能帮助会议档案的两种检索需求——跨会议的广泛证据收集与仅凭情境和任务的历史先例搜索。 |
| [^13] | [Right Paper, Wrong Answer: Evidence Use and Computational Intelligence in Scientific Question Answering](https://arxiv.org/abs/2612.38531) | 该研究在统一模型的科学问答挑战中发现错误答案多源于证据使用而非证据检索，据此构建了融合关键词与语义检索、且仅在检索结果佐证时才信任论文的系统，以 64.76 分跻身前 20 名，并验证多种计算智能方法均无可确认的增益。 |
| [^14] | [Adaptive Calibration for Reliable Recommendations](https://arxiv.org/abs/2612.38501) | 提出CARE自适应校准框架，通过损失监控和在线聚合机制动态调整推荐集合大小，在用户行为漂移下为任意推荐模型提供有限样本性能保证。 |
| [^15] | [PUCS MinHash: Product-Union Consistent Sampling for Product Jaccard Similarity Estimation](https://arxiv.org/abs/2612.38366) | 该论文提出PUCS MinHash方法，首次实现了对乘积Jaccard相似度（J_prod）的估计，填补了现有MinHash方法只能收敛于加权Jaccard相似度（J_wt）而无法估计J_prod的空白。 |
| [^16] | [Do Recommender Systems Serve Users with Accessibility Needs? Introducing the AccessRec Benchmark](https://arxiv.org/abs/2612.38365) | 该论文提出了AccessRec基准数据集，填补了现有数据集中无障碍需求信息的空白，用于研究推荐系统对有无障碍需求用户群体与普通用户之间推荐质量的公平性问题。 |
| [^17] | [Composed Document Image Retrieval via Edit-Localized Patch Prediction](https://arxiv.org/abs/2612.38339) | 该论文提出了首个面向组合文档图像检索任务的基准数据集CDocIR（含22,925个三元组），其中目标图像是参考文档经过添加、删除、替换、移动或重排版等编辑后的版本，且要求模型能够区分同一文档的不同编辑版本。 |
| [^18] | [Overview of the NTCIR-19 R2C2 (RAG Responses: Confident and Correct?) Task](https://arxiv.org/abs/2612.38304) | 本文概述了NTCIR-19 R2C2这一全新试点任务，其创新之处在于首次评估RAG系统响应的置信度分数，通过段落检索和带置信度回答两个子任务，吸引了来自七个国家的八个团队参与。 |
| [^19] | [PAIR: A Private Agentic Ideation Recommender](https://arxiv.org/abs/2612.38177) | PAIR是一个完全运行在本地工作站上的隐私保护型智能体创意推荐系统，通过本地大语言模型生成、评审与修订候选研究想法，并借助脱敏泄露门控和本地成对锦标赛机制，在确保未发表创新想法不外泄的前提下推荐下一步研究方向。 |
| [^20] | [Robust Causal Predict-Then-Optimize: Linking Short-Term and Long-Term Metrics in E-Commerce for Cost-Aware Impression Allocation](https://arxiv.org/abs/2612.38114) | 该论文提出RC-PTO框架，将短期使用量建模为连接曝光与GMV等长期价值的连续因果剂量，结合交叉拟合双重鲁棒估计与多选择背包线性规划，实现了电商中成本感知且对因果不确定性鲁棒的曝光分配。 |
| [^21] | [A Parsing Benchmark's Scorer Is a Measuring Instrument: OmniParseBench](https://arxiv.org/abs/2612.37952) | 论文指出现有文档解析基准的评分方式互相矛盾且含有错误，提出将评分器视为需明确规范和测试的测量仪器，并发布OmniParseBench（OPB v1.1），以57,697个不依赖任何模型的确定性通过/失败测试，在100种语言、4,532页文档上评估文本、表格和版面解析。 |
| [^22] | [Mapper-Based Chunking for Retrieval-Augmented Generation: A Topological Approach to Text Segmentation](https://arxiv.org/abs/2612.37936) | 本研究将拓扑数据分析中的Mapper算法应用于RAG的文本分块，但实验表明基于Mapper图的分块策略并未超越简单的固定大小分块基线，拓扑方法在此场景下未显示出优势。 |
| [^23] | [PARSE: Efficient SPARQL-based Question Answering over Knowledge Graphs with Graph-Grounded Query Refinement](https://arxiv.org/abs/2612.37903) | PARSE框架用“LLM起草SPARQL查询—确定性标注器对照图谱校验并检索替代项—LLM修复”的单次声明式查询，取代多轮三元组遍历，既大幅降低推理成本，又杜绝模型虚构图中不存在的连接。 |
| [^24] | [Multimodal Retrieval-Augmented Generation for Brazilian Regulatory Documents: A Case Study with Multi-Hop, Table and Image Questions](https://arxiv.org/abs/2612.37853) | 本文提出一种面向巴西联邦机构监管文件的多模态RAG流程，通过类型化分块、稠密-稀疏混合检索和可选知识图谱来处理文本、表格与图像，并构建了含200个问题的巴西葡萄牙语基准测试集用于评估。 |
| [^25] | [RevLLM: Training LLMs as Judges for Web-Scale Search Relevance](https://arxiv.org/abs/2612.37843) | 该论文提出RevLLM——通过两阶段课程学习（从大规模LLM生成监督信号过渡到基于相关性判断指南的人工标注样本）训练的大语言模型相关性评判器，有效应对了网络规模搜索中噪声监督、推理延迟和人工标注成本高等工业挑战，并显著提升了相关性判断的准确性、稳定性和区分能力。 |
| [^26] | [Counterfactual Sparse Matching for Shift-Robust Retrieval in Camera Networks](https://arxiv.org/abs/2612.36485) | 提出CoMPASS重排序器，通过“环境孪生/事件孪生”成对干预训练、原型路由的稀疏支持以及带延迟机制的干预边际，使相机网络检索能够区分事件变化与环境变化，实现对光照、相机、传感器等偏移的鲁棒检索与警报决策。 |
| [^27] | [A Self-Evolving Swarm of AI Researchers for Open-Ended Optimization](https://arxiv.org/abs/2612.08441) | 提出了NOVA——一个自进化、以智能体为中心的AI研究者群体，通过共享实验状态协调、预算调节的智能体选择、角色演化以及整合外部文献与实验证据的知识循环，实现对具有明确评估指标任务的开放式优化。 |
| [^28] | [Lexplorer: Navigating the Complexity of Legal Document Landscapes](https://arxiv.org/abs/2609.17366) | 本文提出了基于用户意图分类体系的灵活法律文献探索界面 Lexplorer，通过区分单篇、少量和大量文献的文本与数据视图，支持与互联法律文本集合的情境敏感交互，并在欧盟法背景下通过20位法律学者的评估验证了其有效性。 |
| [^29] | [UniRec: Cross-stage Multi-Task Fusion with Preference Alignment for Cascaded Recommender Systems](https://arxiv.org/abs/2609.11052) | UniRec提出了一种统一的跨阶段推荐融合模型，通过共享嵌入和单一计算图联合训练实现跨阶段梯度传播，并结合双轴偏好对齐机制，解决级联推荐系统中预排序与排序阶段的跨阶段不一致问题。 |
| [^30] | [BAD-VA: Bi-level Alignment Disruption Visual Attack for Multimodal Retrieval Augmented Generation](https://arxiv.org/abs/2511.15435) | 该论文提出BAD-VA视觉攻击方法，证明仅通过在用户输入的良性图像中嵌入对抗扰动，即可在无需修改文本查询或外部文档的前提下误导多模态检索增强生成系统的检索过程，揭示了一个被忽视的现实攻击面。 |
| [^31] | [Reliable Decision Making via Calibration Oriented Retrieval Augmented Generation](https://arxiv.org/abs/2411.08891) | 提出了校准检索增强生成方法CalibRAG，突破了传统RAG仅关注文档相关性的局限，通过检索确保LLM辅助的人类决策得到良好校准，从而实现可靠决策。 |

# 详细

[^1]: 告知检索增强模型其自身答案的隐性代价

    The Hidden Cost of Telling a Retrieval-Augmented Model Its Own Answer

    [https://arxiv.org/abs/2612.39682](https://arxiv.org/abs/2612.39682)

    本研究揭示了将模型自身闭卷答案写入提示词这一防御方法的隐性代价——它虽能在投毒情况下挽救模型已知的问题（准确率最多提升0.43），但当检索段落全部正确时，却会因模型自身的错误答案而损害未知问题的准确率（最多降低0.16）。

    

    检索增强模型可能被投毒的段落引导至错误答案。近期的防御方法通过利用模型在无检索情况下所掌握的知识来抵御此类攻击，最简单的做法是在提示词中直接给出模型的闭卷答案。然而，该答案仅在模型本身已知答案的问题上有所帮助；在其他问题上，它只是模型自身的错误，并可能将模型从正确的段落处引开。我们发现现有的防御评估中，没有一项按模型是否知晓答案来分别统计干净（未投毒）段落的准确率，而跨越所有问题的平均值会稀释这一损失。我们根据三次闭卷采样将每个问题分类为“已知”或“未知”，并在十个参数规模从1B到70B的开源权重模型上测试了这种防御的最简形式。在所有段落均被投毒的情况下，该防御能够挽救已知问题，在九个模型上将其准确率提升最高达0.43；而在所有段落均正确的情况下，它会损害未知问题，在七个模型上将其准确率降低最高达0.16。这一损失依然显著。

    arXiv:2612.39682v1 Announce Type: new  Abstract: Retrieval-augmented models can be steered to a wrong answer by poisoned passages. Recent defences resist this by drawing on what the model knows without retrieval, most simply by stating its closed-book answer in the prompt. That answer helps only on questions the model knows. Elsewhere it is the model's own error, and it can pull the model away from correct passages. None of the defence evaluations we found splits clean-passage accuracy by what the model knows, and an average over all questions dilutes this loss. We class each question as known or unknown from three closed-book samples, and we test a minimal form of this defence on ten open-weight models from 1B to 70B parameters. With every passage poisoned, the defence rescues known questions and raises their accuracy by up to 0.43 on nine models. With every passage correct, it harms unknown questions and lowers their accuracy by up to 0.16 on seven models. This loss remains significa
    
[^2]: 捍卫数字民主：缓解选举建议应用中的冗余攻击

    Defending Digital Democracy: Mitigating Redundancy Attacks in Voting Advice Applications

    [https://arxiv.org/abs/2612.39555](https://arxiv.org/abs/2612.39555)

    本文提出基于克隆鲁棒加权公理化框架的自动化防御方法，通过对调查问题赋予非均匀权重来缓解选举建议应用中的冗余攻击，并在瑞士选举数据上验证了其有效性。

    

    选举建议应用根据政策偏好将选民与候选人进行匹配，但其默认的推荐算法对所有调查问题赋予相同的权重。恶意行为者可以利用这一漏洞，通过注入冗余或相关问题来人为放大特定政策维度并扭曲推荐结果。我们提出了一种自动化防御方法，在标准的基于距离的推荐算法中为调查问题分配非均匀权重。这些权重源自克隆鲁棒加权公理化框架，该框架基于度量空间中的问题嵌入进行运算，能够降低冗余或策略性注入问题的影响力。我们使用现成的句子嵌入模型实例化该框架，并在2023年瑞士国民院选举的SmartVote数据上进行了评估——在苏黎世州上选择嵌入模型和半径参数，并在伯尔尼州上进行测试……

    arXiv:2612.39555v1 Announce Type: cross  Abstract: Voting Advice Applications (VAAs) match voters with candidates based on policy preferences, but their default recommendation algorithms weight all survey questions equally. Malicious actors can exploit this vulnerability by injecting redundant or correlated questions to artificially amplify specific policy dimensions and skew recommendations. We propose an automated defense that assigns non-uniform weights to survey questions in the standard distance-based recommendation algorithm. These weights are derived from the clone-robust weighting (CRW) axiomatic framework, which operates on an embedding of questions in a metric space and reduces the influence of redundant or strategically injected questions. We instantiate the framework with off-the-shelf sentence embeddings and evaluate it on SmartVote data from the 2023 Swiss National Council elections, selecting the embedding model and radius on the canton of Zurich and testing on Bern, wit
    
[^3]: 量化、修复、检验：LLM嵌入器与重排序器在16位精度之下能走多远

    Quantize, Repair, Check: How Far LLM Embedders and Rerankers Can Go Below 16 Bits

    [https://arxiv.org/abs/2612.39298](https://arxiv.org/abs/2612.39298)

    该研究系统评估了十六个LLM嵌入器与重排序器在低比特量化下的表现，发现基于MS MARCO文本计算的重要性矩阵（imatrix）配合小型低秩适配器，可使大多数模型在Q3_K_M量化下保持检索精度且不损失召回质量，实现中位66%的存储节省，且无需相关性标注即可预测量化损失。

    

    将生成式语言模型的权重量化至4比特，可以把内存占用降至三分之一，而精度损失很小。检索流水线如今与生成器一起运行LLM重排序器和嵌入器，也可能以同样的方式对它们进行量化。针对十六个此类模型，我们探究了在保持与16位相比nDCG@10偏差不超过±0.01的条件下，它们能被量化到什么程度；超过该点后哪些方法可以修复精度损失；以及能否在没有相关性标注的情况下预测这种损失。在深度评判的TREC DL测试池上，量化极限因模型而异：从Q8_0到Q3_K_M，中位文件大小缩小61%。常见的Q4_K_M量化已使两个Qwen3重排序器损失0.013，而浅层基准测试无法发现这一点。由MS MARCO文本计算的llama.cpp重要性矩阵（imatrix）是一种免费的修复手段，可消除Q3_K_M高达九成的精度损失；在需要之处辅以小型低秩适配器后，十二个模型可在Q3_K_M下保持性能（全部十六个模型的中位节省为66%）。在没有相关性标注的情况下，量化模型顶部检索结果的重叠度……（摘要原文在此处截断）

    arXiv:2612.39298v1 Announce Type: new  Abstract: Quantizing a generative language model's weights to 4 bits reduces memory to a third at little cost in accuracy. Retrieval pipelines now run LLM rerankers and embedders alongside the generator and may quantize them the same way. For sixteen such models, we ask how far they can be quantized while staying within +/-0.01 nDCG@10 of 16 bits, what repairs the loss beyond that point, and whether it can be predicted without relevance judgments. On deeply judged TREC DL pools, how far differs by model: from Q8_0 to Q3_K_M, for a median file 61% smaller. The common Q4_K_M already costs both Qwen3 rerankers 0.013, which shallow benchmarks miss. llama.cpp's importance matrix (imatrix), computed from MS MARCO text, is a free repair that removes up to nine tenths of the Q3_K_M loss; with a small low-rank adapter where needed, twelve models hold at Q3_K_M (median saving over all sixteen: 66%). Without judgments, the overlap of a quantized model's top 
    
[^4]: 在大型专家策展数据集上评估用于医学报告-试验链接的领域特定语言模型：以精神分裂症试验为例

    Evaluating Domain-Specific Language Models for Medical Report-Trial Linkage on a Large Expert-Curated Dataset: A Case Study on Schizophrenia Trials

    [https://arxiv.org/abs/2612.39258](https://arxiv.org/abs/2612.39258)

    该研究构建了首个大规模专家策展的精神分裂症报告-试验链接基准数据集（涵盖23,696份报告和16,125项试验），证明仅通过对比微调，参数量小60倍的领域特定模型即可超越大型通用嵌入模型（如OpenAI的text-embedding-3-large）。

    

    在循证医学中，已发表的临床试验报告往往从未与其对应的试验建立链接，这一缺口削弱了基于此类证据的系统综述和荟萃分析。由于此前缺乏适合研究该问题的基准，我们从源自Cochrane的精神分裂症研究注册库中构建了一个基准数据集，涵盖23,696份报告和16,125项试验，并在真实、嘈杂、部分多语言的检索设置下，利用该数据集评估了最先进的通用型和生物医学嵌入模型。此外，我们表明，仅对比微调就能显著提高报告-试验链接性能，将R@1从被评估的最大领域特定模型（7B参数）的78.8提升到参数量小60倍的模型的84.8。这个微调后的模型还优于OpenAI规模大得多的通用型text-embedding-3-large模型。在人工标注的医学概念上进一步训练……（原文摘要在此处被截断）

    arXiv:2612.39258v1 Announce Type: new  Abstract: In evidence-based medicine, published reports on clinical trials are often never linked to their corresponding trial, a gap that undermines the systematic reviews and meta-analyses built on this evidence. Because no suitable benchmark existed to study this problem, we constructed one from a Cochrane-originating schizophrenia study-based register, spanning 23,696 reports and 16,125 trials, and use it to evaluate state-of-the-art general-purpose and biomedical embedding models under a realistic, noisy, partially multilingual retrieval setting. Additionally, we show that contrastive fine-tuning alone already substantially improves report-trial linkage performance, raising R@1 from 78.8 for the largest domain-specific model evaluated (7B parameters) to 84.8 with a model 60 times smaller. This fine-tuned model also outperforms OpenAI's much larger general-purpose text-embedding-3-large model. Training on human-annotated medical concepts furth
    
[^5]: 从静态压缩到查询自适应表示的高效视觉文档检索

    From Static Compression to Query-Adaptive Representation for Efficient Visual Document Retrieval

    [https://arxiv.org/abs/2612.39255](https://arxiv.org/abs/2612.39255)

    该论文提出了无需训练的查询条件重建（QCR）框架，通过在索引阶段保留紧凑的可重建变化、在检索阶段动态生成查询特定的页面表示，解决了静态压缩与查询相关检索之间的根本不匹配问题，兼顾了多向量检索的精度与内存计算效率。

    

    视觉文档检索旨在从长篇且视觉内容丰富的文档中高效地识别与查询相关的细粒度证据。多向量检索模型能够通过细粒度的后期交互有效地定位此类证据，但为每页存储和匹配数百个向量会产生巨大的内存和计算成本。现有的压缩方法通过剪枝或合并来减少这种开销，但由此产生的页面表示通常在离线索引阶段就已固定，并被所有后续查询重复使用。这导致查询无关的压缩与查询相关的检索之间存在根本性的不匹配，因为不同的查询可能依赖于同一页面的不同语义方面。我们提出了查询条件重建（QCR），这是一个无需训练的框架，它在索引阶段保留紧凑的可重建变化，并在检索时实例化特定于查询的页面表示。

    arXiv:2612.39255v1 Announce Type: cross  Abstract: Visual document retrieval aims to efficiently identify fine-grained query-relevant evidence from long and visually rich documents. Multi-vector retrieval models are effective at localizing such evidence through fine-grained late interaction, but storing and matching hundreds of vectors per page incurs substantial memory and computation costs. Existing compression methods reduce this overhead through pruning or merging, yet the resulting page representations are typically fixed during offline indexing and reused for all future queries. This creates a fundamental mismatch between query-agnostic compression and query-dependent retrieval, since different queries may rely on different semantic aspects of the same page. We propose \textbf{Query-Conditioned Reconstruction (QCR)}, a training-free framework that preserves compact reconstructable variation during indexing and instantiates query-specific page representations at retrieval time. QC
    
[^6]: 面向自进化多模态多语言智能体RAG的因果超图记忆

    Causal Hypergraph Memory for Self-Evolving Multimodal Multilingual Agentic RAG

    [https://arxiv.org/abs/2612.39079](https://arxiv.org/abs/2612.39079)

    提出了因果超图记忆框架RMMMCHM，通过捕获实体、模态和语言之间的高阶关系并实现自进化记忆，显著提升了多模态多语言RAG的检索与生成性能，尤其有利于低资源语言。

    

    多模态多语言检索增强生成（MMRAG）旨在跨多种模态和语言检索相关信息。现有的大多数方法依赖于成对相似度和静态记忆，这限制了它们捕获高阶关系以及适应不断演化的知识的能力，尤其是在低资源语言场景下。为了解决这些问题，我们提出了RMMMCHM，这是一个面向自进化多模态MMRAG的因果超图记忆框架。RM$^3$CHM能够捕获实体、模态和语言之间的高阶关系。实验评估表明，与最先进的基线方法相比，RMMMCHM提升了检索和生成性能。

    arXiv:2612.39079v1 Announce Type: cross  Abstract: Multimodal multilingual Retrieval-Augmented Generation (MMRAG) seeks to retrieve relevant information across diverse modalities and languages. Most existing approaches rely on pairwise similarity and static memories, limiting their ability to capture higher-order relationships and adapt to evolving knowledge, especially for low-resource languages. To address these issues, we propose RMMMCHM, a causal hypergraph memory framework for self-evolving multimodal MMRAG. RM$^3$CHM captures higher-order relationships across entities, modalities, and languages. Experimental evaluation shows that RMMMCHM improves retrieval and generation performance compared to state-of-the-art baselines.
    
[^7]: 何时合并信息源能改善估计却损害检索

    When Combining Sources Improves Estimation but Hurts Retrieval

    [https://arxiv.org/abs/2612.39071](https://arxiv.org/abs/2612.39071)

    将独立信息源与少样本结合虽能改善对检索目标的估计，但因无关记录的竞争反而可能降低检索精确率，且这种反转效应随返回列表长度呈现两个阈值的变化规律。

    

    将少量相关样本与一个独立信息源相结合，可以改进我们对检索目标的估计，却可能使我们最终获得的相关结果更少。我们在高维高斯模型中研究少样本检索问题。在大样本池极限下，我们展示了来自无关记录的竞争如何在返回比例上产生两个阈值：低于第一个阈值时，仅使用样本本身即可最大化精确率；而最优用于估计的权重只有在高于第二个阈值时才有帮助。在两个阈值之间，该权重会损害检索性能，然而一个更小的权重却能胜过两种输入。精确率最优的信息源权重随返回列表增长从不减少。我们观察到估计层面的收益可以延续到图像检索中，并将精确率损失追溯到文本检索和脑电（EEG）检索中的竞争现象。在基于EEG的图像检索中，将在两个类别上训练的检测器与来自单一类别的16个样本相结合可以改善估计，且所有28名留出测试参与者都表现出相对于仅使用样本的预测性反转。

    arXiv:2612.39071v1 Announce Type: new  Abstract: Combining a few relevant examples with an independent source can improve our estimate of what to look for yet leave us with fewer relevant results. We study few-shot retrieval in a high-dimensional Gaussian model. In the large-pool limit, we show when competition from irrelevant records creates two thresholds in the fraction returned. Below the first, the examples alone maximize precision, while the weight best for estimation helps only above the second. In between, that weight hurts retrieval, yet a smaller one beats both inputs. The precision-optimal source weight never decreases as the list grows. We observe estimation gains carrying over to image retrieval and trace precision losses to competition in text and EEG retrieval. In EEG-based image retrieval, adding a detector trained on two categories to 16 examples from one improves estimation. All 28 held-out participants show the predicted reversal relative to the examples alone. Mean 
    
[^8]: DocLayout-MM-RAG Bench：一个面向文档结构表示、支持证据检索与答案生成的溯源关联基准

    DocLayout-MM-RAG Bench: A Provenance-Linked Benchmark for Document-Structure Representation, Supporting-Evidence Retrieval, and Answer Generation

    [https://arxiv.org/abs/2612.38955](https://arxiv.org/abs/2612.38955)

    该论文提出了DocLayout-MM-RAG Bench，一个溯源关联的基准，首次将文档结构表示、支持证据检索与答案生成三个环节纳入统一框架，用于系统评估视觉结构化文档上的检索增强生成（RAG）性能。

    

    目的：我们提出DocLayout-MM-RAG Bench，这是一个溯源关联的基准，用于在文档结构表示、支持证据检索和答案生成三个环节上评估针对视觉结构化文档的检索增强生成（RAG）。方法：该基准包含80份报告和1,559个证据关联的问答实例。六个版面分析系统对照人工精修的参考表示进行评估，检索评估涵盖词法、稠密向量、结构感知、多模态及页面图像等方法，且选定的检索输出在受控生成条件下与无证据设置和参考支持设置一并评估。结果：页面宏平均BBox-F1@0.50在年报上达到86.0%，在专业服务报告上达到89.3%，而元素类型分类和结构深度恢复在不同条件下表现出更大差异。支持证据检索的效果随检索单元而变化（摘要原文在此处截断）。

    arXiv:2612.38955v1 Announce Type: cross  Abstract: Purpose: We present DocLayout-MM-RAG Bench, a provenance-linked benchmark for evaluating retrieval-augmented generation (RAG) over visually structured documents across document-structure representation, supporting-evidence retrieval, and answer generation. Methods: The benchmark contains 80 reports and 1,559 evidence-linked question-answer instances. Six layout systems are evaluated against a human-refined reference representation, retrieval is assessed across lexical, dense, structure-aware, multimodal, and page-image approaches, and selected retrieval outputs are evaluated under controlled generation conditions alongside no-evidence and reference-support settings. Results: Page-macro BBox-F1@0.50 reaches 86.0% on Annual Reports and 89.3% on Professional Services Reports, whereas element-type classification and structural-depth recovery show greater variation across conditions. Supporting-evidence retrieval varies with retrieval-unit 
    
[^9]: 风格与作者身份的权衡：在风格退化之前停止对比式内容鲁棒的作者身份学习

    The Style-Authorship Trade-off: Stopping Contrastive Content-Robust Authorship learning before style degrades

    [https://arxiv.org/abs/2612.38836](https://arxiv.org/abs/2612.38836)

    本文发现对比式作者身份对齐目标会使嵌入变得内容鲁棒却部分丢失风格信息（风格侵蚀），并提出STARGate方法在风格性能达到峰值前及时停止训练，以平衡内容鲁棒性与风格保留。

    

    尽管对比式作者身份学习能够学到有效的风格表示，但风格与作者身份之间存在错位。先前的研究经常指出模型会错误地将作者身份与主题偏好相关联，但很少有研究关注风格退化的方向。作者身份嵌入在教育、法证和人文等领域有广泛的应用，因此对其数值表示的计算理解对学术界具有重要意义。我们提出了一个内容解耦的训练目标，并发现这种与作者身份对齐的目标会使嵌入既具有内容鲁棒性，又在一定程度上变得风格不变。作为应对方案，我们提出了STARGate，它与内容鲁棒目标相结合，能够精确地展示风格侵蚀效应，并旨在于风格性能达到峰值时停止训练。我们在一个包含14个语料的大型训练集的留出作者上以及STEB基准上进行了实验。我们的结果表明……

    arXiv:2612.38836v1 Announce Type: new  Abstract: While contrastive authorship learning teaches effective style representations, there is a misalignment between style and authorship. Prior work frequently points out that models wrongly correlate authorship with topic preference but few look at a degrading style direction. Authorship embeddings have plenty applications in fields such as education, forensics and humanities; thus computational understanding of their numerical representation holds strong significance to the academic community. We propose a content-decoupled training objective discovering that this same authorship-aligned objective makes embeddings both content-robust and partly style-invariant. As an answer we propose STARGate, which paired with the content-robust objective, shows exactly the style erosion effect and aims to stop at peak style performance. We experiment on held-out authors from a massive 14-body training set, as well as the STEB benchmark. Our results demon
    
[^10]: 修订自适应专利分类：无需任务特定重训练即可分配新引入的IPC分类号

    Revision-Adaptive Patent Classification: Assigning Newly Introduced IPC Symbols without Task-Specific Retraining

    [https://arxiv.org/abs/2612.38698](https://arxiv.org/abs/2612.38698)

    本文提出一种无需重训练或目标标签示例的修订自适应专利分类方法，通过记忆检索提案、IPC层级导航与双LLM验证相结合，将新引入IPC分类号的精确恢复率从1.78%大幅提升至41.33%，跨组恢复率从0%提升至60.61%。

    

    国际专利分类（IPC）的修订会引入固定标签分类器无法直接输出、且基于记忆的大语言模型（LLM）可能无法可靠识别的新分类号。我们评估了无需任务特定重训练或目标标签示例的修订自适应分类方法。该方法将两个独立的基于记忆的大组提案与当前IPC层级的导航相结合，扩展所选大组的合格下级分类，并通过核心选择和双LLM验证来评估累积技术范围。在对320件专利（258个正样本和62个源范围对照）的配对评估中，细分修订场景下的精确查询分类号恢复率从1.78%（4/225）提升至41.33%（93/225），差异为39.56个百分点（95%聚类自助法置信区间为31.75–47.58）。跨组恢复率从0%提升至60.61%。扩展后的候选空间覆盖了……（摘要原文在此处截断）

    arXiv:2612.38698v1 Announce Type: new  Abstract: Revision of the International Patent Classification (IPC) introduces symbols that fixed-label classifiers cannot directly emit and that memory-based large language models (LLMs) may not reliably identify. We evaluate revision-adaptive classification without task-specific retraining or target-labelled demonstrations. The approach combines two independent memory-based main-group proposals with navigation of the current IPC hierarchy, expands eligible descendants of selected main groups, and assesses cumulative technical scope through core selection and dual-LLM verification. In a paired evaluation of 320 patents (258 positives and 62 source-scope controls), exact query-symbol recovery for subdivision revisions increased from 1.78% (4/225) to 41.33% (93/225), a difference of 39.56 percentage points (95% cluster-bootstrap confidence interval, 31.75-47.58). Cross-group recovery increased from 0% to 60.61%. The expanded candidate space covered
    
[^11]: EviCompose：面向跨会话长时序历史中弱信号风险发现的预算约束证据组合方法

    EviCompose: Budget-Constrained Evidence Composition for Weak-Signal Risk Discovery over Long-Span, Cross-Session Histories

    [https://arxiv.org/abs/2612.38643](https://arxiv.org/abs/2612.38643)

    该论文提出EviCompose方法，在有限token预算下对跨会话长时序历史中稀疏、分散、隐性的弱证据进行组合，从而在市民服务平台上有效发现容易被忽视的高风险信号。

    

    大语言模型（LLM）极大地推进了从大规模文本中发现信号的能力，使得在市民服务平台上检测高风险事件成为可能。这些信号是微弱的，因为其证据稀少、分散且容易被忽视，但遗漏它们可能带来严重后果。实现弱信号发现仍然极具挑战性。首先，这些平台积累了跨会话的长时序历史（LCHs），数据量庞大但风险证据极其稀疏：在我们的真实数据集中，诉求者可能数月后才再次出现，且745,488个源片段中仅有0.27%被确认为风险证据。其次，与主要的大模型提供商不同，公共服务机构无法扩大模型规模，必须在有限的token预算下运行，保留更多证据就意味着解释证据所需的上下文空间更少。第三，风险信号往往是隐性的，每段对话单独看起来可能都是无害的，风险只有在……（会随跨会话历史累积而显现）。

    arXiv:2612.38643v1 Announce Type: new  Abstract: Large language models (LLMs) have greatly advanced signal discovery from large-scale text, enabling the detection of high-stakes risks on citizen service platforms. These signals are weak as their evidence is faint, scattered and easily overlooked, yet missing them can have severe consequences. Realizing weak signal discovery remains challenging. First, these platforms accumulate long-span, cross-session histories (LCHs), where the data are massive but risk evidence is extremely sparse: in our real-world dataset, a requester may return only after months and only 0.27% of 745,488 source segments are confirmed risk evidence. Second, unlike major LLM providers, public-service organizations cannot scale model size and must operate under a limited token budget. Keeping more evidence leaves less room for the context needed to interpret it. Third, risk signals are often implicit. Each conversation may look benign alone, and risk emerges only wh
    
[^12]: 符号结构何时有助于会议档案检索？——证据收集与先例搜索的对比

    When Does Symbolic Structure Help Retrieval from Meeting Archives? Comparing Evidence Gathering and Precedent Search

    [https://arxiv.org/abs/2612.38552](https://arxiv.org/abs/2612.38552)

    该论文提出一种模式固定、内容开放的STAR式神经符号情景记忆，用以研究符号结构何时能帮助会议档案的两种检索需求——跨会议的广泛证据收集与仅凭情境和任务的历史先例搜索。

    

    大语言模型（LLM）与检索增强生成（RAG）的进展使有依据的问答变得广泛实用。在企业环境中，一个自然的应用是支持基于会议档案的决策。这类档案面临两种截然不同的检索需求：跨会议收集广泛的证据，以及仅凭当前情境与任务查找历史先例。非结构化摘要将上下文、行动和结果混合为同一个向量，而开放的实体-关系图则在没有固定类型边界的情况下增加了抽取与LLM成本。我们研究了一种“模式固定、内容开放”的神经符号情景记忆，它将情景结构化为基于话语的情境（S）、任务（T）、行动（A）和结果（R）四种类型，构成STAR模式，并在写入时分别从S和T中提取STAR类型的概念标签。在针对55届国际计算机科学……（原文摘要至此截断）的两组系列内稠密检索基准上……（后续内容缺失）

    arXiv:2612.38552v1 Announce Type: cross  Abstract: Advances in large language models (LLMs) and retrieval-augmented generation (RAG) have made grounded question answering widely practical. In enterprise settings, a natural application is supporting decision-making over meeting archives. Such archives face two distinct retrieval needs: gathering broad evidence across meetings, and finding historical precedents from a current situation and task alone. Unstructured summaries blend context, actions, and outcomes into one vector, whereas open entity-relation graphs add extraction and LLM cost without fixed type boundaries. We study a Schema-Fixed, Content-Open neuro-symbolic episodic memory that structures episodes into utterance-grounded Situation ($S$), Task ($T$), Action ($A$), and Result ($R$) types, forming the STAR schema, and extracts STAR-typed concept tags separately from $S$ and $T$ at write time. Across two within-series dense-retrieval benchmarks on 55 International Computer Sci
    
[^13]: 正确的论文，错误的答案：科学问答中的证据使用与计算智能

    Right Paper, Wrong Answer: Evidence Use and Computational Intelligence in Scientific Question Answering

    [https://arxiv.org/abs/2612.38531](https://arxiv.org/abs/2612.38531)

    该研究在统一模型的科学问答挑战中发现错误答案多源于证据使用而非证据检索，据此构建了融合关键词与语义检索、且仅在检索结果佐证时才信任论文的系统，以 64.76 分跻身前 20 名，并验证多种计算智能方法均无可确认的增益。

    

    arXiv:2612.38531v1 公告类型：cross 摘要：检索增强系统常常已经找到了正确的科学论文，却仍然给出错误的答案。IEEE CIS 技术挑战赛要求所有参赛团队使用同一个模型 Olmo-3.1-32B-Instruct。在我们的参赛方案中，大多数错误答案所需的事实其实已经存在于提示中，因此我们将该任务视为一个证据使用问题，而非证据检索问题。我们提交的系统融合了关键词检索与语义检索，仅当检索结果予以佐证时才信任被点名的论文，按页序保留段落，并使用挑战赛提供的简短初始提示。该系统在公开测试集上取得 64.76 分，并进入最终排名前 20。我们还在同一问题上测试了多种计算智能（CI）方法：模糊聚合、基于自确信度与 Choquet 积分的选择方法、遗传算法以及低秩适应（LoRA）。这些方法均未带来可确认的收益，且每一种方法都在一个我们可以测量的假设上失败了。委员会的决策器在……（原文此处截断）

    arXiv:2612.38531v1 Announce Type: cross  Abstract: Retrieval-augmented systems often find the right scientific paper and still answer wrongly. The IEEE CIS Technical Challenge requires every team to use the same model, Olmo-3.1-32B-Instruct. In our entry, the needed fact was already in the prompt for most wrong answers, so we treated the task as a problem of evidence use, not evidence search. Our submitted system fuses keyword and semantic search, trusts a named paper only when the search results confirm it, keeps passages in page order and uses the challenge's short starter prompt. It scored 64.76 on the public test and reached the top 20 in the final ranking. We also tested computational intelligence (CI) methods on the same problem: fuzzy aggregation, selection by self-certainty and a Choquet integral, a genetic algorithm, and low-rank adaptation (LoRA). None gave a confirmed gain, and each failed on an assumption that we could measure. The council's decider changed its choice when 
    
[^14]: 面向可靠推荐的自适应校准

    Adaptive Calibration for Reliable Recommendations

    [https://arxiv.org/abs/2612.38501](https://arxiv.org/abs/2612.38501)

    提出CARE自适应校准框架，通过损失监控和在线聚合机制动态调整推荐集合大小，在用户行为漂移下为任意推荐模型提供有限样本性能保证。

    

    现代推荐系统通常在离线环境下训练，部署后在周期性刷新之间保持参数固定，然而用户行为在部署期间可能发生显著演变。这会导致排序效用随时间下降，并使得难以对推荐质量提供正式的保证。我们提出了CARE，一个自适应校准框架，它可以包装任意的主干推荐模型，并在交互数据流上输出具有有限样本性能保证的可变大小推荐集合。CARE结合了两个模块：（i）基于损失的监控模块，用于定位行为变化并触发阈值重新校准；（ii）在线聚合规则，通过动态重新加权候选集合预测器来促进紧凑的推荐集合。我们提供了理论结果，为基于效用的风险控制建立了有限样本保证，并给出了相对于最优组成成员的期望集合大小的界。

    arXiv:2612.38501v1 Announce Type: cross  Abstract: Modern recommender systems are typically trained offline and deployed with parameters held fixed between periodic refreshes, yet user behavior can evolve substantially during deployment. This can cause ranking utility to degrade over time and makes it difficult to provide formal guarantees about recommendation quality. We propose CARE, an adaptive calibration framework that wraps an arbitrary backbone recommender and outputs variable-size recommendation sets with finite-sample performance guarantees over interaction streams. CARE combines (i) a loss-based monitoring module that localizes behavioral changes and triggers threshold recalibration, and (ii) an online aggregation rule that promotes compact recommendation sets by dynamically reweighting candidate set predictors. We provide theoretical results establishing finite-sample guarantees for utility-based risk control and bounds on the expected set size relative to the best constitue
    
[^15]: PUCS MinHash：用于乘积Jaccard相似度估计的乘积-并集一致性采样

    PUCS MinHash: Product-Union Consistent Sampling for Product Jaccard Similarity Estimation

    [https://arxiv.org/abs/2612.38366](https://arxiv.org/abs/2612.38366)

    该论文提出PUCS MinHash方法，首次实现了对乘积Jaccard相似度（J_prod）的估计，填补了现有MinHash方法只能收敛于加权Jaccard相似度（J_wt）而无法估计J_prod的空白。

    

    Jaccard相似度是大规模相似度搜索的基石，而MinHash是其经典的局部敏感哈希（LSH）算法族。针对实值向量，现有的MinHash方法面向加权Jaccard相似度（J_wt），该相似度使用逐元素的最小值和最大值。我们研究了一种不同的度量方式——乘积Jaccard指数（J_prod），它用乘积取代最小值，用概率和取代最大值。凡是在分数值表现为独立发生概率的场景中，J_prod都会自然出现：它是独立采样实现的期望交集与期望并集之比，是在网格单元内随机放置的栅格化形状的期望重叠度，也是图像分割中软Jaccard目标函数所基于的系数。然而，目前尚无MinHash方案能够估计J_prod：标准加权MinHash收敛于J_wt而非J_prod。我们引入了乘积-并集一致性采样（Product-Union Consistent Sampling）……

    arXiv:2612.38366v1 Announce Type: cross  Abstract: Jaccard similarity underpins large-scale similarity search, and MinHash is its canonical locality-sensitive hashing (LSH) family. For real-valued vectors, existing MinHash methods target the weighted Jaccard similarity ($J_{wt}$), which uses element-wise minimum and maximum. We study a different measure, the Product Jaccard index ($J_{prod}$), which replaces the minimum with a product and the maximum with a probabilistic sum. $J_{prod}$ arises wherever fractional values behave as independent occurrence probabilities: it is the ratio of the expected intersection to the expected union of independently sampled realizations, the expected overlap of rasterized shapes placed at random within grid cells, and the coefficient underlying the soft Jaccard objective used in image segmentation. Yet no MinHash scheme estimates $J_{prod}$: standard weighted MinHash converges to $J_{wt}$, not $J_{prod}$. We introduce Product-Union Consistent Sampling 
    
[^16]: 推荐系统是否服务于有无障碍需求的用户？AccessRec基准的提出

    Do Recommender Systems Serve Users with Accessibility Needs? Introducing the AccessRec Benchmark

    [https://arxiv.org/abs/2612.38365](https://arxiv.org/abs/2612.38365)

    该论文提出了AccessRec基准数据集，填补了现有数据集中无障碍需求信息的空白，用于研究推荐系统对有无障碍需求用户群体与普通用户之间推荐质量的公平性问题。

    

    推荐系统（RSs）是各种个性化应用的算法支柱，基于位置的服务也不例外。尽管此类服务的一项核心任务是推荐用户将要前往的兴趣点（如酒店和餐厅），但关于比较两个用户群体——有无障碍需求的用户与无此需求的一般用户——之间推荐质量的讨论却十分稀少。有无障碍需求的用户在访问场所时往往有特殊的需求，但其少数群体身份严重挑战了数据驱动的推荐系统捕捉这些需求的能力。目前推荐系统领域的公平性研究通常通过人口统计学属性或统计特征（如年龄、性别或交互频率）来定义用户群体，由于无障碍需求信息从未被现有数据集记录，导致这一领域存在数据空白。为了填补这一空白并促进面向无障碍的公平性研究，我们从两个平台（原文在此处截断）……

    arXiv:2612.38365v1 Announce Type: new  Abstract: Recommender systems (RSs) are the algorithmic backbone for various personalization applications, and location-based services are no exception. Although a core task in such services is recommending points of interest like hotels and restaurants that users will visit, discussions are scarce on comparing recommendation quality between two user groups: users with accessibility needs and general users without them. Users with accessibility needs often have specialized demands when visiting a venue, yet their minority status severely challenges data-driven RSs to capture these needs. Current fairness studies in RSs typically define user groups by demographic attributes or statistics (e.g., age, gender, or interaction frequency), leaving a data gap for accessibility needs because this information is never recorded in existing datasets. To fill this gap and facilitate accessibility-oriented fairness research, we curate AccessRec from two platfor
    
[^17]: 通过编辑定位的补丁预测实现组合文档图像检索

    Composed Document Image Retrieval via Edit-Localized Patch Prediction

    [https://arxiv.org/abs/2612.38339](https://arxiv.org/abs/2612.38339)

    该论文提出了首个面向组合文档图像检索任务的基准数据集CDocIR（含22,925个三元组），其中目标图像是参考文档经过添加、删除、替换、移动或重排版等编辑后的版本，且要求模型能够区分同一文档的不同编辑版本。

    

    组合图像检索（CIR）利用一张参考图像和一段简短的修改文本来检索目标图像。现有的CIR基准数据集将分别收集的自然场景或时尚产品图像配对，并由文本描述二者之间的差异。我们研究组合文档图像检索任务，其中目标是参考文档经过编辑后的版本，页面元素被添加、删除、替换、移动或重新样式化。我们提出了CDocIR，这是面向该设置的首个基准数据集，包含22,925个三元组，每个三元组由一张参考图像、一段修改文本和一张目标图像组成，构建自五个类别的公开文档。在评估方面，检索库中包含来自同一文档但经过不同编辑的干扰项，要求方法能够区分同一文档的不同版本。在CDocIR上，仅使用参考图像即是一个强基线，而仅使用文本表现较差，但与参考图像结合使用时能够提升检索效果。我们对现有的CIR方法进行了基准测试（原文摘要在此处截断）。

    arXiv:2612.38339v1 Announce Type: cross  Abstract: Composed image retrieval (CIR) uses a reference image and a short modification text to retrieve a target image. Existing CIR benchmarks pair separately collected images of natural scenes or fashion products, with text describing their differences. We study composed document image retrieval, where the target is a edited version of the reference, with page elements added, removed, replaced, moved, or restyled. We introduce CDocIR, the first benchmark for this setting, with 22,925 triplets, each containing a reference image, modification text, and a target image, built from public documents across five classes. For evaluation, the galleries include same-source distractors with different edits, requiring methods to distinguish versions of the same document. On CDocIR, the reference image alone is a strong baseline, while text alone performs poorly but improves retrieval when paired with the reference. Benchmarking existing CIR methods and 
    
[^18]: NTCIR-19 R2C2（RAG响应：置信且正确？）任务概述

    Overview of the NTCIR-19 R2C2 (RAG Responses: Confident and Correct?) Task

    [https://arxiv.org/abs/2612.38304](https://arxiv.org/abs/2612.38304)

    本文概述了NTCIR-19 R2C2这一全新试点任务，其创新之处在于首次评估RAG系统响应的置信度分数，通过段落检索和带置信度回答两个子任务，吸引了来自七个国家的八个团队参与。

    

    本文对NTCIR-19 R2C2（RAG响应：置信且正确？）任务进行了概述，这是一个全新的试点任务，旨在评估RAG（检索增强生成）系统所返回响应的置信度分数。该任务设置了两个子任务：PR（段落检索）和AC（带置信度的回答）。共有八个团队参加了该任务，其成果代表了来自七个国家的努力。

    arXiv:2612.38304v1 Announce Type: new  Abstract: This paper provides an overview of the NTCIR-19 R2C2 (RAG Responses: Confident and Correct) task, a new pilot task that evaluates the confidence scores of responses returned by RAG (Retrieval-Augmented Generation) systems. The task hosted two subtasks: PR (Passage Retrieval) and AC (Answering with Confidence). Eight teams participated in the task; the results represent efforts from seven countries.
    
[^19]: PAIR：一个隐私保护型智能体创意推荐系统

    PAIR: A Private Agentic Ideation Recommender

    [https://arxiv.org/abs/2612.38177](https://arxiv.org/abs/2612.38177)

    PAIR是一个完全运行在本地工作站上的隐私保护型智能体创意推荐系统，通过本地大语言模型生成、评审与修订候选研究想法，并借助脱敏泄露门控和本地成对锦标赛机制，在确保未发表创新想法不外泄的前提下推荐下一步研究方向。

    

    研究者在完成一项研究之后，面临着关于后续研究方向的诸多抉择。其中，下一个研究问题的选择在将一篇论文转化为新的学术贡献的过程中起着重要作用。然而，尽管如今的托管式大语言模型（LLM）能够轻松提出此类研究方向，但在不暴露未发表的中间想法的前提下推导出这些方向，仍然给研究团队带来挑战。为应对这一挑战，我们提出了PAIR——一个隐私保护型智能体创意推荐系统，它将承载创新性的中间想法保留在单一本地工作站上。我们讨论了从单个提示词到PAIR的演进步骤，并描述了其有限状态设计：本地语言模型负责生成、评审、修订并落地候选想法；一个泄露门控仅允许将脱敏后的抽象版本送入可选的脱敏咨询环节；本地成对锦标赛机制则负责选出最终推荐。在59篇论文上，由三个LLM评审员进行的盲测成对评估……（原文摘要在此处截断）

    arXiv:2612.38177v1 Announce Type: cross  Abstract: Researchers face numerous choices as to which direction to pursue once a study is completed. Among these, the choice of the next research question plays an important role in turning a paper into a new contribution. However, while hosted large language models (LLMs) nowadays readily propose such directions, deriving them without exposing unpublished intermediate ideas still poses challenges to research groups. Addressing this challenge, we present PAIR, a Private Agentic Ideation Recommender that keeps novelty-bearing intermediate ideas on a single local workstation. We discuss the steps from a single prompt to PAIR and describe its finite-state design, in which local language models generate, critique, revise and ground candidate ideas, a leakage gate admits only their masked abstractions to an optional masked consultation and a local pairwise tournament selects the recommendation. Blind pairwise evaluations by three LLM judges on 59 p
    
[^20]: 鲁棒因果“预测-后优化”框架：在电商中连接短期与长期指标以实现成本感知的曝光分配

    Robust Causal Predict-Then-Optimize: Linking Short-Term and Long-Term Metrics in E-Commerce for Cost-Aware Impression Allocation

    [https://arxiv.org/abs/2612.38114](https://arxiv.org/abs/2612.38114)

    该论文提出RC-PTO框架，将短期使用量建模为连接曝光与GMV等长期价值的连续因果剂量，结合交叉拟合双重鲁棒估计与多选择背包线性规划，实现了电商中成本感知且对因果不确定性鲁棒的曝光分配。

    

    电商平台利用短期参与信号在会员权益与营销活动之间分配稀缺的曝光资源，但业务真正关心的是商品交易总额（GMV）和用户留存等长期结果。直接优化短期代理指标，或将长期指标的相关性预测直接代入优化器，都会导致预算的系统性错配。我们提出了鲁棒因果预测-后优化框架，该框架： 将短期使用量视为从曝光到使用再到长期价值这一因果链上的连续因果剂量，并使用交叉拟合的双重鲁棒估计器来估计细分人群层面的平均剂量-响应函数； 对剂量空间进行离散化，使得非凹、饱和甚至有害（引起疲劳）的响应能够进入多选择背包线性规划问题，其松弛形式对于随机流量分配策略是精确的； 通过……传播因果不确定性（摘要在此处被截断）

    arXiv:2612.38114v1 Announce Type: new  Abstract: E-commerce platforms allocate scarce impressions across member benefits and campaigns using short-term engagement signals, yet the business cares about long-term outcomes such as gross merchandise value (GMV) and retention. Optimizing the short-term proxy directly, or plugging correlational predictions of the long-term metric into an optimizer, systematically misallocates spend. We propose Robust Causal Predict-Then-Optimize (RC-PTO), a framework that (i) treats short-term usage as a continuous causal dose on a causal chain from impressions to usage to long-term value and estimates segment-level average dose-response functions with a cross-fitted doubly robust estimator; (ii) discretizes the dose space so that non-concave, saturating, and even harmful (fatiguing) responses enter a multiple-choice knapsack linear program whose relaxation is exact for randomized traffic-splitting policies; and (iii) propagates causal uncertainty through a 
    
[^21]: 解析基准测试的评分器是一种测量仪器：OmniParseBench

    A Parsing Benchmark's Scorer Is a Measuring Instrument: OmniParseBench

    [https://arxiv.org/abs/2612.37952](https://arxiv.org/abs/2612.37952)

    论文指出现有文档解析基准的评分方式互相矛盾且含有错误，提出将评分器视为需明确规范和测试的测量仪器，并发布OmniParseBench（OPB v1.1），以57,697个不依赖任何模型的确定性通过/失败测试，在100种语言、4,532页文档上评估文本、表格和版面解析。

    

    公开的文档解析基准测试之间存在分歧：其中两个基准对一对解析器的排序平均只有58%的时候是一致的，并且它们对输出的评分方式各不相同。编辑距离可能对将正确的表格从HTML改写为Markdown所扣的分比对一个错误的价格更多，模型评判会随版本变化而改变，而参考答案中包含的错误与系统之间的差距一样大。我们将评分器视为一种测量仪器，其行为应当被明确规定并加以测试。OmniParseBench（OPB v1.1）使用57,697个通过/失败测试对解析器进行评分，涵盖100种语言的4,532页文档，横跨文本、表格和版面布局；每个测试在声明的匹配规则下检查一个断言，并记录其答案的来源。评分器不包含任何模型：渲染相似的内容被视为读取相同，且数字永远不会被编辑。在生成的输入和已发布测试的样本上检查的蜕变关系，覆盖了评分器必须忽略的改写和错误……

    arXiv:2612.37952v1 Announce Type: cross  Abstract: Public document-parsing benchmarks disagree: two of them order a pair of parsers the same way 58% of the time on average, and they differ in how they score outputs. Edit distance can charge more for rewriting a correct table from HTML to Markdown than for a wrong price, model judges change between versions, and reference answers contain errors as large as the gaps between systems. We treat the scorer as a measuring instrument whose behavior should be specified and tested. OmniParseBench (OPB v1.1) grades parsers with 57,697 pass/fail tests on 4,532 pages in 100 languages, across text, tables and layout; each test checks one claim under a declared matching rule and records where its answer came from. The scorer contains no model: content that renders alike reads alike, and numbers are never edited. Metamorphic relations, checked on generated inputs and on a sample of the released tests, cover rewrites the scorer must ignore and errors i
    
[^22]: 基于Mapper算法的检索增强生成文本分块：一种拓扑学文本分割方法

    Mapper-Based Chunking for Retrieval-Augmented Generation: A Topological Approach to Text Segmentation

    [https://arxiv.org/abs/2612.37936](https://arxiv.org/abs/2612.37936)

    本研究将拓扑数据分析中的Mapper算法应用于RAG的文本分块，但实验表明基于Mapper图的分块策略并未超越简单的固定大小分块基线，拓扑方法在此场景下未显示出优势。

    

    这项工作评估了拓扑数据分析（TDA）中的Mapper算法，作为一种针对缺乏显式结构的西班牙语文档进行检索增强生成（RAG）的文本分割策略。固定大小分块是LangChain等框架中的主流技术，但其对语义内容并不敏感。我们利用开源多语言模型multilingual-e5-large生成的句子嵌入构建Mapper图，并通过三种策略（M1、M2、M4）从中构建检索单元，在先将各方法于独立查询集上校准后，在包含1733个句子和320个测试查询的语料库上与固定大小分块和语义分块基线进行了比较。所有检索均在相同的token预算下进行对比。结果表明Mapper并未超越最佳的固定大小基线：M1在小预算下接近单句分块的表现，在大预算下则落后于三句分块，而沿Mapper图扩展检索也未能带来额外的信号增益。

    arXiv:2612.37936v1 Announce Type: cross  Abstract: This work evaluates the Mapper algorithm from Topological Data Analysis (TDA) as a text segmentation strategy for Retrieval-Augmented Generation (RAG) over Spanish-language documents that lack explicit structure. Fixed-size chunking, the predominant technique in frameworks such as LangChain, is agnostic to semantic content. We built retrieval units from the Mapper graph of sentence embeddings produced by the open-source multilingual-e5-large model, using three strategies ($M_1$, $M_2$, $M_4$), and compared them with fixed-size and semantic baselines on a corpus of 1733 sentences and 320 test queries, after calibrating every method on a separate set of queries. Retrieval was compared at equal token budgets. Mapper did not outperform the best fixed-size baseline: $M_1$ was close to one-sentence chunks under small budgets and fell behind three-sentence chunks under large ones, and expanding retrieval along the Mapper graph added no signal
    
[^23]: PARSE：基于图谱校准查询细化的高效SPARQL知识图谱问答

    PARSE: Efficient SPARQL-based Question Answering over Knowledge Graphs with Graph-Grounded Query Refinement

    [https://arxiv.org/abs/2612.37903](https://arxiv.org/abs/2612.37903)

    PARSE框架用“LLM起草SPARQL查询—确定性标注器对照图谱校验并检索替代项—LLM修复”的单次声明式查询，取代多轮三元组遍历，既大幅降低推理成本，又杜绝模型虚构图中不存在的连接。

    

    主流的知识图谱问答（KGQA）方法采用“三元组游走”范式：大语言模型（LLM）阅读知识图谱（KG）序列化后的邻域信息，并决定下一步探索的位置，在连续多次推理调用中不断扩展已探索的子图，直到能够回答问题。因此，推理成本会随每一跳不断累积；而且由于答案由LLM生成，没有任何机制能够阻止它断言图中并不存在的连接。我们提出PARSE（Prompt, Annotate, and Repair with Structural Evaluation，基于结构化评估的提示、标注与修复），这是一个基于SPARQL的KGQA框架，用单一声明式查询取代多次调用的图遍历过程。LLM基于模式（schema）上下文起草SPARQL查询；一个确定性的标注器对照KG检查每个三元组模式，标记不匹配的行，并检索图中实际存在的替代项；随后LLM修复被标记的行，直到没有任何标记或固定预算耗尽。由于……

    arXiv:2612.37903v1 Announce Type: new  Abstract: Prevailing Knowledge Graph Question Answering (KGQA) methods adopt a triple-walking paradigm in which an LLM reads serialized neighbourhoods of the knowledge graph (KG) and decides where to explore next, expanding the explored subgraph over successive inference calls until it can answer. Inference cost therefore compounds with every hop, and because the answer is generated by the LLM, nothing prevents it from asserting connections that do not exist in the graph. We present PARSE (Prompt, Annotate, and Repair with Structural Evaluation), a SPARQL-based KGQA framework that replaces multi-call traversal with a single declarative query. The LLM drafts a SPARQL query from schema-grounded context; a deterministic annotator checks each triple pattern against the KG, flags the lines that fail, and retrieves alternatives that exist in the graph; and the LLM repairs the flagged lines until nothing is flagged or a fixed budget is exhausted. Because
    
[^24]: 面向巴西监管文件的多模态检索增强生成：多跳、表格与图像问题案例研究

    Multimodal Retrieval-Augmented Generation for Brazilian Regulatory Documents: A Case Study with Multi-Hop, Table and Image Questions

    [https://arxiv.org/abs/2612.37853](https://arxiv.org/abs/2612.37853)

    本文提出一种面向巴西联邦机构监管文件的多模态RAG流程，通过类型化分块、稠密-稀疏混合检索和可选知识图谱来处理文本、表格与图像，并构建了含200个问题的巴西葡萄牙语基准测试集用于评估。

    

    检索增强生成（RAG）是回答公众法规相关问题的聊天机器人的一种自然方法。然而，规范性文件集合构成了一个特别具有挑战性的领域，因为它们通常将连续文本与表格和图形相结合，且答案往往依赖于分布在多个文件中的法规之间的关系。本文研究了针对巴西某联邦机构监管文件的RAG技术。我们提出了一个处理流程，结合了带有上下文描述的类型化分块、适合规范性文件标识符的稠密与稀疏混合检索，以及一个将实体缩写与全称相统一的可选知识图谱。为了评估所提出的流程，我们开发了一种根据不同用户画像生成问题的方法，并构建了一个包含200个巴西葡萄牙语问题的基准测试集，其中包括多跳和多意图问题，以及依赖于（原文摘要在此处截断）的问题。

    arXiv:2612.37853v1 Announce Type: cross  Abstract: Retrieval-augmented generation (RAG) is a natural approach for chatbots that answer questions about public regulations. Normative collections, however, constitute a particularly challenging domain because they usually combine running text with tables and figures, and their answers often depend on relations among acts spread across several documents. This paper investigates RAG for the regulatory documents of a Brazilian federal agency. We propose a pipeline that combines typed chunks with contextual descriptions, hybrid dense and sparse retrieval suited to the identifiers of normative acts, and an optional knowledge graph in which acronyms and full names of entities are unified. To evaluate the proposed pipeline, we developed a methodology to generate questions according to different user profiles and built a benchmark of 200 questions in Brazilian Portuguese, including multi-hop and multi-intent questions and questions that depend on 
    
[^25]: RevLLM：训练大语言模型作为网络规模搜索相关性的评判器

    RevLLM: Training LLMs as Judges for Web-Scale Search Relevance

    [https://arxiv.org/abs/2612.37843](https://arxiv.org/abs/2612.37843)

    该论文提出RevLLM——通过两阶段课程学习（从大规模LLM生成监督信号过渡到基于相关性判断指南的人工标注样本）训练的大语言模型相关性评判器，有效应对了网络规模搜索中噪声监督、推理延迟和人工标注成本高等工业挑战，并显著提升了相关性判断的准确性、稳定性和区分能力。

    

    准确估计查询-文档相关性是提供高质量搜索体验的基础。在这项工作中，我们系统地研究了如何为网络规模的搜索构建可靠的基于大语言模型的相关性评判器，解决了监督信号噪声、内容异质性、数据覆盖不均衡、严格的推理延迟要求以及人工标注成本高等关键工业挑战。我们提出了RevLLM，一个基于大语言模型的相关性评判器，它通过两阶段课程学习过程进行训练：从大规模LLM生成的监督信号出发，逐步过渡到在既定相关性判断指南指导下构建的具有挑战性的人工标注样本。我们进一步研究了提示设计和训练策略，并为在工业规模上构建和部署基于大语言模型的评判器提供了实用见解。大量实验和生产环境分析表明，RevLLM持续提升了相关性判断的准确性、稳定性和区分能力。

    arXiv:2612.37843v1 Announce Type: cross  Abstract: Accurately estimating query-document relevance is fundamental to delivering high-quality search experiences. In this work, we systematically investigate how to build reliable LLM-based relevance judges for web-scale search, addressing key industrial challenges such as noisy supervision, heterogeneous content, uneven data coverage, stringent inference latency requirements, and the high cost of human annotation. We introduce RevLLM, an LLM-based relevance judge trained via a two-stage curriculum learning process that progresses from large-scale LLM-generated supervision to challenging human-annotated samples guided by established relevance judgment guidelines. We further study prompt design and training strategies, and provide practical insights into building and deploying LLM-based judges at industrial scale. Extensive experiments and in-production analyses show that RevLLM consistently improves relevance accuracy, stability, and discri
    
[^26]: 面向相机网络中偏移鲁棒检索的反事实稀疏匹配

    Counterfactual Sparse Matching for Shift-Robust Retrieval in Camera Networks

    [https://arxiv.org/abs/2612.36485](https://arxiv.org/abs/2612.36485)

    提出CoMPASS重排序器，通过“环境孪生/事件孪生”成对干预训练、原型路由的稀疏支持以及带延迟机制的干预边际，使相机网络检索能够区分事件变化与环境变化，实现对光照、相机、传感器等偏移的鲁棒检索与警报决策。

    

    物联网中的视觉感知贯穿于检索过程：一个冻结的视觉-语言嵌入模型为文本查询或自动警报召回候选相机帧，再由重排序器对其进行排序。重排序器会混淆共享同一场景但仅在某一关系上不同的图像，并把光照、相机或传感器的变化误判为事件的变化，因为密集相似度会对每个嵌入坐标上的证据求和，而环境所占据的坐标比事件更多。我们提出CoMPASS，一个通过成对干预训练的重排序器：来自同步相机和经验证的图像编辑的“环境孪生”在保持事件固定的情况下改变环境；“事件孪生”则相反。两个孪生目标提供了对环境偏移的鲁棒性；原型路由的稀疏支持使评分器可缓存并放大了这种鲁棒性；而带有延迟机制的干预边际将评分转化为警报决策，可求解为一个成本的……（原文摘要在此处截断）

    arXiv:2612.36485v1 Announce Type: cross  Abstract: Visual sensing in the Internet of Things runs through retrieval: a frozen vision-language embedding recalls candidate camera frames for a text query or an automatic alert, and a reranker orders them. The reranker confuses images that share a scene and differ in one relation, and mistakes a change of illumination, camera, or sensor for a change of event, because a dense similarity sums evidence over every embedding coordinate and the environment occupies more of them than the event. We propose CoMPASS, a reranker trained with paired interventions: environment twins, from synchronized cameras and validated image edits, hold the event fixed and change the environment; event twins do the reverse. Two twin objectives supply the robustness to environment shift, prototype-routed sparse supports make the scorer cacheable and enlarge that robustness, and an interventional margin with deferral turns the score into an alert decision solved as a c
    
[^27]: 面向开放式优化的自进化AI研究者群体

    A Self-Evolving Swarm of AI Researchers for Open-Ended Optimization

    [https://arxiv.org/abs/2612.08441](https://arxiv.org/abs/2612.08441)

    提出了NOVA——一个自进化、以智能体为中心的AI研究者群体，通过共享实验状态协调、预算调节的智能体选择、角色演化以及整合外部文献与实验证据的知识循环，实现对具有明确评估指标任务的开放式优化。

    

    随着AI系统演进为使用工具的智能体，开放式优化可以通过反复干预和可靠评估持续推进。然而，许多现有系统仍然以工作流为中心，具有预定义的阶段和角色，并遵循单一谱系或依赖手工设计的探索机制。我们提出了NOVA，一个自进化的、以智能体为中心的AI研究者群体，适用于具有明确定义评估指标的任务。智能体通过共享的实验状态进行协调，将彼此视为其不断演化的环境的一部分进行观察，同时保持各自独特的研究偏好。在固定预算下，智能体并发数量控制着广度与深度的权衡，预算调节的选择机制决定哪些智能体保持活跃。角色演化将成功和失败的轨迹提炼为更新的智能体策略。知识循环通过按需研究和智能体（驱动的检索）整合外部文献、商业知识和实验证据。

    arXiv:2612.08441v1 Announce Type: new  Abstract: As AI systems evolve into tool-using agents, open-ended optimization can proceed through repeated intervention and reliable evaluation. Yet many existing systems remain workflow-centric, with predefined stages and roles, and follow a single lineage or rely on hand-designed exploration mechanisms. We present NOVA, a self-evolving, agent-centric swarm of AI researchers for tasks with well-defined evaluation metrics. Agents coordinate through shared experimental state, observing one another as part of their evolving environment while maintaining distinct research preferences. Under a fixed budget, agent concurrency governs the breadth-depth trade-off, and budget-mediated selection determines which agents remain active. Role Evolution distills successful and failed trajectories into updated agent policies. The knowledge loop integrates external literature, business knowledge, and experimental evidence through on-demand research and an agent-
    
[^28]: Lexplorer：探索法律文献版图的复杂性

    Lexplorer: Navigating the Complexity of Legal Document Landscapes

    [https://arxiv.org/abs/2609.17366](https://arxiv.org/abs/2609.17366)

    本文提出了基于用户意图分类体系的灵活法律文献探索界面 Lexplorer，通过区分单篇、少量和大量文献的文本与数据视图，支持与互联法律文本集合的情境敏感交互，并在欧盟法背景下通过20位法律学者的评估验证了其有效性。

    

    随着技术和社会创新带来新的监管挑战，法律系统的复杂性日益增长——这增加了对能够与法律文献集合进行有效交互的界面的需求。通过对法律学者（n=15）的访谈，我们发现支持法律工作需要超越以检索为中心的法律信息系统范式。因此，我们提出了 Lexplorer，这是一个基于捕捉用户意图的分类体系构建的灵活界面，用于探索、导航和分析法律文献。Lexplorer 区分了单篇、少量和大量文献的文本视图和数据视图，支持用户与不断演变的互联法律文本集合进行情境敏感的交互，从而促进法律领域的自适应意义建构。我们在欧盟法的背景下与法律学者（n=20）共同评估了 Lexplorer，验证了我们提炼的需求、意图分类体系和原型设计。

    arXiv:2609.17366v1 Announce Type: cross  Abstract: As technological and social innovations create novel regulatory challenges, legal systems grow in complexity - increasing the need for interfaces that enable effective interactions with legal document collections. Through interviews with legal scholars (n=15), we find that supporting legal work requires going beyond retrieval-centered legal-information-system paradigms. Hence, we propose Lexplorer, a flexible interface for exploring, navigating, and analyzing legal documents, based on a taxonomy capturing user intents. Distinguishing text and data views for one, few, and many documents, Lexplorer enables context-sensitive interactions with evolving collections of interconnected legal texts, facilitating Adaptive Meaning Construction in law. We evaluate Lexplorer with legal scholars (n=20) in the context of European Union law, validating our elicited requirements, intent taxonomy, and prototype design. Resulting from a close collaborati
    
[^29]: UniRec：面向级联推荐系统的跨阶段多任务融合与偏好对齐

    UniRec: Cross-stage Multi-Task Fusion with Preference Alignment for Cascaded Recommender Systems

    [https://arxiv.org/abs/2609.11052](https://arxiv.org/abs/2609.11052)

    UniRec提出了一种统一的跨阶段推荐融合模型，通过共享嵌入和单一计算图联合训练实现跨阶段梯度传播，并结合双轴偏好对齐机制，解决级联推荐系统中预排序与排序阶段的跨阶段不一致问题。

    

    工业推荐系统采用具有不同目标、特征空间和延迟约束的级联阶段。分别优化预排序和排序可能导致跨阶段不一致：上游模型可能会过滤掉下游排序器所偏好的物品，而独立调优的下游融合可能会抵消上游的改进效果。现有多任务融合方法主要关注排序阶段内的多目标融合，而跨阶段方法通常只是在上游排序中添加下游分数因子。对两个阶段融合模块的联合优化在很大程度上仍未被探索。我们提出了UniRec，一个统一的跨阶段推荐融合模型。首先，两个融合代理部分共享输入嵌入，并在单一计算图中进行训练，因此来自任一阶段的梯度都会通过共享表示进行传播并影响另一个阶段。其次，我们引入了双轴偏好对齐

    arXiv:2609.11052v1 Announce Type: new  Abstract: Industrial recommender systems use cascaded stages with different objectives, feature spaces, and latency constraints. Optimizing pre-ranking and ranking separately can create cross-stage inconsistency: upstream models may filter out items preferred by downstream rankers, and independently tuned downstream fusion can offset upstream improvements. Existing multi-task fusion methods focus on multi-objective fusion within the ranking stage, and cross-stage methods typically only add a downstream score factor to upstream ranking. Joint optimization of fusion modules across both stages remains largely unexplored.   We propose UniRec, a Unified Cross-stage Recommendation Fusion model. First, the two fusion agents partially share input embeddings and are trained in a single computation graph, so gradients from either stage propagate through the shared representation and influence the other. Second, we introduce a dual-axis preference alignment 
    
[^30]: BAD-VA：面向多模态检索增强生成的双层对齐破坏视觉攻击

    BAD-VA: Bi-level Alignment Disruption Visual Attack for Multimodal Retrieval Augmented Generation

    [https://arxiv.org/abs/2511.15435](https://arxiv.org/abs/2511.15435)

    该论文提出BAD-VA视觉攻击方法，证明仅通过在用户输入的良性图像中嵌入对抗扰动，即可在无需修改文本查询或外部文档的前提下误导多模态检索增强生成系统的检索过程，揭示了一个被忽视的现实攻击面。

    

    视觉问答（VQA）从大语言多模态模型（LMMs）的最新进展中获益显著，尤其是通过多模态检索增强生成（MRAG），它通过检索最新的外部知识来增强模型的响应。尽管性能强大，基于MRAG的VQA系统的鲁棒性仍然缺乏全面深入的研究。现有研究主要关注知识投毒和文本查询攻击，这两种攻击方式往往依赖于不切实际的假设，例如大幅修改外部文档或直接篡改用户的输入查询。在这项工作中，我们识别出用户多模态查询中的图像模态是一个真实存在却在很大程度上被忽视的攻击面。我们证明，嵌入在看似良性图像中的对抗性扰动可以在不访问或修改文本查询的情况下误导检索过程，导致错误的知识被检索……

    arXiv:2511.15435v2 Announce Type: replace-cross  Abstract: Visual Question Answering (VQA) has benefited significantly from the recent advancement of Large Multimodal Models (LMMs), particularly through Multimodal Retrieval-Augmented Generation (MRAG), which enhances model responses by retrieving up-to-date external knowledge. Despite their strong performance, the robustness of MRAG-based VQA systems remains comprehensively underexplored. Existing studies primarily focus on knowledge poisoning and textual query attacks, both of which often rely on impractical assumptions, such as substantially modifying external documents or directly altering users' input queries. In this work, we identify the image modality within users' multimodal queries as a realistic yet largely overlooked attack surface. We show that adversarial perturbations embedded in seemingly benign images can mislead the retrieval process without accessing or modifying the textual query, resulting in incorrect knowledge ret
    
[^31]: 通过校准导向的检索增强生成实现可靠决策

    Reliable Decision Making via Calibration Oriented Retrieval Augmented Generation

    [https://arxiv.org/abs/2411.08891](https://arxiv.org/abs/2411.08891)

    提出了校准检索增强生成方法CalibRAG，突破了传统RAG仅关注文档相关性的局限，通过检索确保LLM辅助的人类决策得到良好校准，从而实现可靠决策。

    

    近年来，大语言模型（LLM）越来越多地被用于支持各种决策任务，帮助人类做出明智的决策。然而，当LLM自信地提供错误信息时，可能会导致人类做出次优决策。为了防止LLM在不确定的主题上生成错误信息，并提高生成内容的准确性，先前的研究提出了检索增强生成（RAG），即引用外部文档来生成回复。然而，以前的RAG方法只关注检索与输入查询最相关的文档，而没有专门致力于确保人类用户的决策得到良好校准。为了解决这一局限性，我们提出了一种新颖的检索方法，称为校准检索增强生成（CalibRAG），该方法确保由RAG辅助的决策得到良好校准。随后我们通过实验验证了……

    arXiv:2411.08891v5 Announce Type: replace-cross  Abstract: Recently, Large Language Models (LLMs) have been increasingly used to support various decision-making tasks, assisting humans in making informed decisions. However, when LLMs confidently provide incorrect information, it can lead humans to make suboptimal decisions. To prevent LLMs from generating incorrect information on topics they are unsure of and to improve the accuracy of generated content, prior works have proposed Retrieval Augmented Generation (RAG), where external documents are referenced to generate responses. However, previous RAG methods focus only on retrieving documents most relevant to the input query, without specifically aiming to ensure that the human user's decisions are well-calibrated. To address this limitation, we propose a novel retrieval method called Calibrated Retrieval-Augmented Generation (CalibRAG), which ensures that decisions informed by RAG are well-calibrated. Then we empirically validate that
    

