# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Evaluation Targets, Source Composition, and Candidate Limits in FEVER Retrieval](https://arxiv.org/abs/2612.46836) | 该论文在FEVER数据集上系统剖析了MiniLM相对BM25的成功差异来源（完全集中于共享页面或重复文本关联的声明组），量化了倒数排名融合带来的收益与损失，并推导出融合权重范围证明其中1,972个损失不可避免，同时表明用交叉编码器重排序前50个融合候选可进一步提升成功率。 |
| [^2] | [A Comparative Study of Recommendation Algorithms for E-commerce Under Data Sparsity](https://arxiv.org/abs/2612.46741) | 该论文在受控数据稀疏条件下，对七种主流推荐算法在电商隐式反馈 Top-K 排序任务中的表现进行了系统性基准测试，揭示了不同算法家族对数据稀疏性的鲁棒性差异。 |
| [^3] | [The Surface-Similarity Bias in Mind and Machine: A Two-Stage Test of Analogical Retrieval in Criminal Intelligence Reports](https://arxiv.org/abs/2612.46721) | 研究发现嵌入检索会延续人类的表面相似性偏差、在检索阶段遗漏基于作案手法的结构匹配项，而采用本地大语言模型对候选案例重排序的两阶段流水线能将大部分结构匹配项提升至分析师可见的顶部排位，但一旦在检索阶段丢失的类比则无法在后续挽回。 |
| [^4] | [CompanySim: Beyond Industry Taxonomies with Open Embeddings for Comparable-Company Retrieval](https://arxiv.org/abs/2612.46667) | 该论文提出了仅用公开数据训练的开放权重8B嵌入模型CompanySim，通过多信号联合训练规避了“分类体系陷阱”，在可比公司检索任务上显著超越行业分类代码和现有商业嵌入模型。 |
| [^5] | [PECO ontology for food safety domain applied in systems automating systematic literature reviews](https://arxiv.org/abs/2612.46613) | 该研究为食品安全领域构建了PECO本体，用于支持自动化系统性文献综述系统，帮助生成结构良好的文献数据库查询问题，从而提高文献检索的准确性和效率。 |
| [^6] | [PatentSim: Improving Global Prior-Art Retrieval with Citation-Informed Embeddings](https://arxiv.org/abs/2612.46361) | PatentSim通过审查员引文适配的80亿参数通用嵌入模型，在全球7420万英文专利族的现有技术检索上超越了专用专利编码器和公开索引，并开源了基准、代码和权重。 |
| [^7] | [ColdCast: Building and Operating a Generative Audience Index for Cold-Start Commerce Videos](https://arxiv.org/abs/2612.46318) | ColdCast是一个已部署的生成式系统，利用语言模型从视频转录、商品信息和早期互动预测冷启动电商视频的受众，并通过小时级求逆构建索引，使新视频在无反馈数据时也能被有效检索和分发，将点击匹配率从0.51%提升至0.78%。 |
| [^8] | [TFM-Rank: Efficient In-Context Learning to Rank with Tabular Foundation Models](https://arxiv.org/abs/2612.46070) | 提出TFM-Rank框架，通过自适应查询聚类、锚定压缩和共享排序适配器三个组件，解决了表格基础模型在上下文学习排序中上下文窗口受限的权衡问题，实现了大规模搜索与推荐场景下的高效排序。 |
| [^9] | [After Cold Start: Why Post-Cutoff Items Still Miss the Candidate List](https://arxiv.org/abs/2612.45997) | 该研究通过在六个领域重放57万余条真实推荐请求，系统揭示了图检索推荐中训练截止后新物品被漏召回的原因，并提出仅扩展截止后邻居的选择性策略，在不损害旧物品召回性能的前提下显著提升新物品的覆盖率。 |
| [^10] | [The Closed-World Fallacy in User Simulation: What Chat-Only Evaluation Misses](https://arxiv.org/abs/2612.45938) | 该论文提出“封闭世界谬误”这一概念——即假设用户任务随聊天结束的错误认知，并通过将聊天与真实网络活动关联的数据证明，真实用户在聊天结束后仍会继续搜索，而大语言模型模拟的用户要么过度搜索、要么预测能力低于简单基准率，因此仅聊天评估会掩盖这些模拟误差。 |
| [^11] | [Learning spatiotemporal preferences from online travelogues for tourist itinerary planning](https://arxiv.org/abs/2612.45916) | 本研究提出一个结合大语言模型与空间感知最大熵逆强化学习（SA-MEIRL）的框架，从在线游记中提取多日行程并学习游客的时空偏好，通过路线形态特征捕捉兴趣点偏好与路线组织之间的权衡，从而生成更贴近真实游客行为的多日旅游行程。 |
| [^12] | [ClaimPilot: An Agentic System for Auditable Healthcare Claims Anomaly Investigation](https://arxiv.org/abs/2612.45895) | 该论文提出了ClaimPilot，一个将图异常检测与大语言模型智能体相结合的可审计系统，通过协调检测器归因、统计分析、时序分析和政策模式映射四种解释工具，对异常医疗保险索赔进行交互式、可追溯的调查并揭示反复出现的欺诈模式。 |
| [^13] | [LIMUNE: Likelihood-Integrated Multi-Scale Neighbour Embedding for Local and Global Structure](https://arxiv.org/abs/2612.45805) | LIMUNE 提出了一个由单一标量 λ 控制的统一似然目标，将自适应多尺度邻域 KL 散度与基于对称随机配对图的秩-copula 全局距离损失耦合在一起，在 O(N) 时间内同时消除困惑度调参和地标图的度数不平衡与枢纽漂移，实现对高维数据局部与全局结构的显式平衡。 |
| [^14] | [TitleBridge: Recovering Missing Documents for Two-Hop Retrieval with Title Mentions](https://arxiv.org/abs/2612.45681) | TitleBridge 通过在检索结果中检测精确的页面标题提及并利用双向提及进行重排，无需任何额外训练即可在二跳多文档检索中恢复缺失文档，将二跳问题的完整文档覆盖率从 39.95% 提升至 53.21%。 |
| [^15] | [A Second Look at System One: What Reranking Benchmarks Miss](https://arxiv.org/abs/2612.45640) | 该研究揭示了重排序基准测试中被忽视的问题：标准评分对未判定段落不计分会严重扭曲检索系统比较的结论，而经过校准的语言模型评审小组虽比简单的“前十名安慰剂”方法更能预测真实评分，但其对差距修正的估计仍有2-4%的过冲，说明此类基准比较的结果需谨慎解读。 |
| [^16] | [Presentation Moves the Judge, and Obscurity Is Not Novelty: Preregistered Tests of Language-Model Novelty Judges](https://arxiv.org/abs/2612.45628) | 本研究通过十项预注册实验证明，大语言模型作为新颖性评判者在表面具体性匹配时能较好区分真正新颖的陈述与泛泛之谈，但会被虚构的精确数字等呈现线索操纵而误判，且容易将晦涩冷僻误认为新颖。 |
| [^17] | [Context-Slot Priors in AI Source Selection for AEO and GEO: Controlled Measurements on One Model](https://arxiv.org/abs/2612.45621) | 该论文通过将字节级相同的来源轮换置于六个上下文槽位的受控实验，首次直接测量了AI答案引擎的槽位先验，发现来源在上下文中的位置（而非搜索排名）极大影响其被引用概率——首槽位引用率达48.8%，末槽位仅9.8%。 |
| [^18] | [DG-HCA: Dual-Granularity Hierarchical Credit Assignment for Generative Recommendation](https://arxiv.org/abs/2612.34367) | 提出 DG-HCA 双粒度层次化信用分配框架，通过在推理轨迹和 SID 动作两个层面分别分配信用，解决了生成式推荐中序列级强化学习粗粒度监督导致的信用信号冲突问题。 |
| [^19] | [A Description is Worth a Million Clicks](https://arxiv.org/abs/2612.27582) | 仅用物品描述和用户历史评论进行零样本提示的大语言模型，其表现可与基于约一百万次交互训练的协同过滤相媲美，表明文本形式的偏好表示能够匹敌成熟的基于交互信号的推荐算法。 |
| [^20] | [Different Strokes for Different Folks: Memory Transformation Routing for LLM Agents](https://arxiv.org/abs/2612.10320) | 该论文发现不同的记忆转换方式对不同查询具有互补优势且无一始终最优，据此提出记忆感知路由器 MemRx，为每个查询动态选择最合适的原始或转换后记忆视图。 |
| [^21] | [Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning](https://arxiv.org/abs/2612.05414) | Ontology-RAG提出了一种零LLM索引调用、基于主体-文档本体与接收者类型化VirtualSet遍历的多跳检索架构，在不牺牲精度的情况下大幅降低索引成本，并将三个多跳问答基准上的黄金链连通性提升至最高88.9%。 |
| [^22] | [MOLDCAST: Contradiction Retrieval with a Single Inner Product](https://arxiv.org/abs/2611.38271) | MOLDCAST通过单一内积即可计算矛盾检测得分，使标准向量索引能直接在大规模语料库上执行矛盾检索，同时揭示了现有基准的捷径问题并构建了基于维基百科修订记录的新基准。 |
| [^23] | [KuaiRecV2: Benchmarking Large-Scale Continual Learning for Diversified and Multi-task Recommendation](https://arxiv.org/abs/2611.16795) | 该论文提出KuaiRecV2基准，针对推荐系统中离线评估与在线效果不一致的问题，从大规模持续学习、组合多样性和多任务奖励权衡三个关键因素出发，为多样化与多任务推荐提供了评测基准。 |
| [^24] | [Reasoning Quality Matters: Combating Reasoning Collapse in LLM-based Embedding Learning](https://arxiv.org/abs/2609.20563) | 本文提出CoFree两阶段框架，通过参考引导的监督微调和双重奖励机制，在将大语言模型推理能力融入嵌入优化的过程中有效防止推理崩塌，从而提升检索嵌入的质量。 |
| [^25] | [Pointing the Way, Hiding the Destination: Practical Private Dense Retrieval at Scale](https://arxiv.org/abs/2608.25735) | 本文提出了一种将深度哈希用作私有过滤器的方法，通过短候选列表和加密重排序实现大规模私有稠密检索，在不牺牲质量的情况下显著降低计算成本。 |
| [^26] | [Is Serving-Time Language-Model Inference Necessary for Recommendation? Evidence from Generative and Agentic Settings](https://arxiv.org/abs/2608.01260) | 该论文提出基于恢复的机制审计方法与无需语言模型解码的LIME-Rec，证明在单轮下一物品排序中服务时语言模型推理并非必要，且LIME-Rec在三个Amazon数据集的全部12个组合上全面超越现有基于语言模型的推荐系统。 |
| [^27] | [An Interpretable CF-RL-TOPSIS Fusion Model for Skills-Aware Talent Recommendation](https://arxiv.org/abs/2605.24155) | 本研究提出了一种可解释的CF-RL-TOPSIS融合模型，通过整合协同过滤、强化学习和熵权TOPSIS三种方法进行技能感知的人才推荐，在两个公开ICT人才数据集上显著优于现有基准方法。 |
| [^28] | [AdversarialCoT: Single-Document Retrieval Poisoning for LLM Reasoning](https://arxiv.org/abs/2604.12201) | 该论文提出AdversarialCoT攻击方法，仅需在检索语料库中投毒一个文档，通过提取目标LLM的推理框架并迭代优化对抗性思维链来利用其推理漏洞，即可显著降低RAG系统中大语言模型的推理准确率。 |
| [^29] | [IGMiRAG: Intuition-Guided Retrieval-Augmented Generation with Adaptive Mining of In-Depth Evidence](https://arxiv.org/abs/2602.07525) | 本文提出IGMiRAG框架，通过直觉引导的检索策略和构建分层异构超图来组织多粒度知识，自适应地挖掘深度证据，从而提升复杂推理任务中证据路径的完整性并降低简单查询的检索开销。 |
| [^30] | [Multi-Record Web Page Information Extraction From News Websites](https://arxiv.org/abs/2502.14625) | 本文创建了首个面向俄语新闻列表页信息提取任务的大规模开放数据集，包含13,120个网页，在规模、复杂性及属性多样性上显著超越现有数据集，填补了多记录列表页研究的空白。 |
| [^31] | [NewsXLM: A Multilingual Dataset and Model for Information Extraction from News Web Pages](https://arxiv.org/abs/2502.02167) | 该论文提出了首个大规模多语言新闻网页属性提取数据集NewsXLM，涵盖56种语言、759个网站的29,081个标注页面，并附带模型评估，突破了现有提取方法仅适用于英文的局限。 |
| [^32] | [ALTO: An Efficient Network Orchestrator for Compound AI Systems](https://arxiv.org/abs/2403.04311) | ALTO是一个网络编排器，针对生成语言模型的优化机会，实现了高吞吐量和低延迟，同时解决了流式中间输出的两个新挑战：正确性和负载平衡。 |
| [^33] | [AliCG: Fine-grained and Evolvable Conceptual Graph Construction for Semantic Search at Alibaba](https://arxiv.org/abs/2106.01686) | AliCG是阿里巴巴部署的概念图构建框架，通过对齐共识自举提取细粒度概念、低资源短语挖掘获取长尾概念，并基于用户行为估计概念分布以动态演化更新概念图，从而支撑语义搜索。 |

# 详细

[^1]: FEVER检索中的评估目标、来源构成与候选数量限制

    Evaluation Targets, Source Composition, and Candidate Limits in FEVER Retrieval

    [https://arxiv.org/abs/2612.46836](https://arxiv.org/abs/2612.46836)

    该论文在FEVER数据集上系统剖析了MiniLM相对BM25的成功差异来源（完全集中于共享页面或重复文本关联的声明组），量化了倒数排名融合带来的收益与损失，并推导出融合权重范围证明其中1,972个损失不可避免，同时表明用交叉编码器重排序前50个融合候选可进一步提升成功率。

    

    当检索系统遗漏证据时，更好的排序能在多大程度上提供帮助？我们在FEVER数据集上评估BM25和MiniLM，若某个声明排名前五的文本窗口覆盖了至少一个标注证据集中的所有句子，则将该声明计为成功。在109,810条带有证据的训练声明中，MiniLM比BM25多成功2,478条。其优势完全来自由共享页面或重复文本关联的最大声明组：在该组中MiniLM领先2,784条，而在其余部分BM25领先306条。通过倒数排名融合将两个top-50列表合并，产生了9,418个新的成功，但相对于BM25损失了3,478个。我们推导出了一个权重范围，使得两个系统共同检索到的每个窗口都排在仅由单一系统检索到的窗口之前。在此范围内，有1,972个损失是不可避免的。在13,332条带有证据的开发声明上，使用交叉编码器对前50个融合候选进行重排序，使成功数量从……（原文摘要在此处截断）

    arXiv:2612.46836v1 Announce Type: new  Abstract: When a retrieval system misses evidence, how often can a better ranking help? We evaluate BM25 and MiniLM on FEVER, counting a claim as a success if the top five text windows cover every sentence in at least one annotated evidence set. Across 109,810 training claims with evidence, MiniLM succeeds on 2,478 more claims than BM25. Its advantage comes entirely from the largest group of claims linked by shared pages or repeated text. MiniLM leads by 2,784 claims in that group, while BM25 leads by 306 elsewhere. Combining the two top-50 lists by reciprocal rank fusion yields 9,418 new successes but loses 3,478 relative to BM25. We derive the range of weights for which every window retrieved by both systems outranks every window retrieved by only one. Within this range, 1,972 of the losses are unavoidable. On 13,332 development claims with evidence, reranking the first 50 fused candidates with a cross-encoder raises the number of successes from
    
[^2]: 数据稀疏条件下电商推荐算法的比较研究

    A Comparative Study of Recommendation Algorithms for E-commerce Under Data Sparsity

    [https://arxiv.org/abs/2612.46741](https://arxiv.org/abs/2612.46741)

    该论文在受控数据稀疏条件下，对七种主流推荐算法在电商隐式反馈 Top-K 排序任务中的表现进行了系统性基准测试，揭示了不同算法家族对数据稀疏性的鲁棒性差异。

    

    数据稀疏性是电商推荐系统面临的主要挑战，对于交互历史较短的用户和长尾商品而言尤为突出。然而，其对不同算法家族在隐式反馈 Top-K 排序任务中的影响尚未得到充分理解。我们在 Amazon Reviews'23 和 H&M 个性化时尚推荐数据集上，对七种方法进行了基准测试，包括向量空间模型（VSM）、基于商品的 k 近邻、贝叶斯个性化排序矩阵分解（BPR-MF）、神经矩阵分解、轻量图卷积网络、基于自注意力的序列推荐以及双塔模型，并与随机推荐和最热门商品（MostPop）基线进行比较。通过可控的稀疏化处理，在用户、商品和测试集保持不变的情况下，改变训练数据中每用户的平均交互数（AIU）。我们在整体上评估召回率和归一化折损累计增益

    arXiv:2612.46741v1 Announce Type: cross  Abstract: Data sparsity is a major challenge for e-commerce recommender systems, particularly for users with short interaction histories and for long-tail items. Its effects on different algorithm families in implicit-feedback Top-$K$ ranking are not fully understood. We benchmark seven methods, namely the Vector Space Model (VSM), item-based $k$-nearest neighbors (ItemKNN), Bayesian Personalized Ranking matrix factorization (BPR-MF), Neural Matrix Factorization (NeuMF), Light Graph Convolution Network (LightGCN), Self-Attentive Sequential Recommendation (SASRec), and a Two-Tower model, against Random and Most Popular (MostPop) baselines on the Amazon Reviews'23 and H\&M Personalized Fashion Recommendations datasets. Controlled sparsification varies the average number of interactions per user (AIU) in the training data while the users, items, and test set stay fixed. We evaluate Recall and normalized discounted cumulative gain (nDCG) overall and
    
[^3]: 心理与机器中的表面相似性偏差：刑事情报报告中类比检索的两阶段测试

    The Surface-Similarity Bias in Mind and Machine: A Two-Stage Test of Analogical Retrieval in Criminal Intelligence Reports

    [https://arxiv.org/abs/2612.46721](https://arxiv.org/abs/2612.46721)

    研究发现嵌入检索会延续人类的表面相似性偏差、在检索阶段遗漏基于作案手法的结构匹配项，而采用本地大语言模型对候选案例重排序的两阶段流水线能将大部分结构匹配项提升至分析师可见的顶部排位，但一旦在检索阶段丢失的类比则无法在后续挽回。

    

    庞大的情报档案库使得类比式检索对人类和机器而言都是一个难题。人类倾向于依据表面特征而非作案手法（MO）等关系结构来检索案例。本文在一个合成的刑事情报语料库上构建了一个模仿MAC/FAC模型的两阶段流水线，并测试机器是否会延续这种人类偏差，以及大语言模型（LLM）能否找回结构匹配项。系统首先通过嵌入检索获取20个候选案例，再由本地大语言模型根据共享的作案手法步骤进行重新排序。10个目标报告中的每一个都预先植入了表面匹配项和结构匹配项，因此可对照已知答案检验排名结果。在第一阶段，全部10个目标中的表面匹配项均排在结构匹配项之前，且有2个结构匹配项从未进入大语言模型的视野。在第二阶段，剩余8个结构匹配项中的7个被排在了展示给分析师的前7位；而仅靠嵌入检索，10个目标中只有3个能达到这一位置。在检索阶段丢失的类比无法在后续阶段挽回，因此工具……

    arXiv:2612.46721v1 Announce Type: cross  Abstract: Vast intelligence archives make analogical recall a hard problem for both humans and machines. Humans tend to retrieve cases by superficial features instead of relational structures like modus operandi (MO). This paper presents a two-stage pipeline, modeled on MAC/FAC, over a synthetic criminal intelligence corpus, and tests whether machines perpetuate that human bias and whether LLMs can recover structural matches. Embedding search retrieves 20 candidates, and a local LLM re-ranks them by shared MO steps. Each of 10 target reports has planted surface and structural matches, so ranks are checked against known answers. At stage 1, surface matches outranked structural ones in all 10 targets, and 2 structural matches never reached the LLM. Stage 2 placed 7 of the remaining 8 in the top 7 shown to the analyst; embedding search alone would have placed only 3 of 10 there. An analogy lost at retrieval cannot be rescued later; therefore, tools
    
[^4]: CompanySim：基于开放嵌入模型超越行业分类体系的可比公司检索

    CompanySim: Beyond Industry Taxonomies with Open Embeddings for Comparable-Company Retrieval

    [https://arxiv.org/abs/2612.46667](https://arxiv.org/abs/2612.46667)

    该论文提出了仅用公开数据训练的开放权重8B嵌入模型CompanySim，通过多信号联合训练规避了“分类体系陷阱”，在可比公司检索任务上显著超越行业分类代码和现有商业嵌入模型。

    

    行业代码遗漏了大多数经济上可比的公司：在美国SEC文件中，66.5%的董事会选定的薪酬对标同行和56.4%的并购公允意见同行跨越了四位SIC行业代码边界。我们推出了CompanySim，一个开放权重的8B参数嵌入模型，用于可比公司检索，仅使用公开数据训练：薪酬同行、英文和德文的公司简短及详细描述，以及行业分类。仅在企业行业代码上进行微调会触发我们所说的“分类体系陷阱”：分类准确率上升，但跨行业同行检索、德英双语迁移和市场对齐能力却下降到低于基础模型的水平。对所有信号进行联合训练可以避免这种权衡。在留出的美国公司测试集上，CompanySim将薪酬同行检索的NDCG@10从21.9%提升至35.5%，并在经审计的并购同行、因子调整后的收益联动、机构共同持股以及横截面等指标上超越了Hoberg-Phillips ETNIC-3和OpenAI的text-embedding-3-large。

    arXiv:2612.46667v1 Announce Type: cross  Abstract: Industry codes miss most economically comparable companies: in US SEC filings, 66.5% of board-selected compensation peers and 56.4% of M&A fairness-opinion peers cross four-digit SIC boundaries. We introduce CompanySim, an open-weight 8B embedding model for comparable-company retrieval trained solely on public data: compensation peers, short and long company descriptions in English and German, and industry classifications. Fine-tuning on industry codes alone triggers what we call the Taxonomy Trap: classification rises, but cross-industry peer retrieval, German-English transfer, and market alignment fall below the base model. Joint training across all signals avoids this trade-off. On held-out US firms, CompanySim lifts compensation-peer NDCG@10 from 21.9% to 35.5% and beats Hoberg-Phillips ETNIC-3 and OpenAI's text-embedding-3-large on audited M&A peers, factor-adjusted return comovement, institutional co-holdings, and cross-sectional
    
[^5]: 应用于系统性文献综述自动化系统的食品安全领域PECO本体

    PECO ontology for food safety domain applied in systems automating systematic literature reviews

    [https://arxiv.org/abs/2612.46613](https://arxiv.org/abs/2612.46613)

    该研究为食品安全领域构建了PECO本体，用于支持自动化系统性文献综述系统，帮助生成结构良好的文献数据库查询问题，从而提高文献检索的准确性和效率。

    

    系统性文献综述（SLR）广泛应用于人类健康研究领域。这类综述旨在通过与人类健康相关的具体问题制定、识别与这些问题相关的文献来源、以及综合所收集的资料，来系统化医学知识。该流程中最重要的要素之一是巧妙地提出问题，该问题将触发文献检索过程，并确保在文献数据库中找到能够回答该问题的合适来源。本工作聚焦于促进对文献数据库进行恰当查询的程序及相关工具。为此，研究构建了一个本体，其概念代表了系统性文献综述中结构良好的问题的基本要素。结果表明，以逻辑运算符连接的关键表达式形式给出的文献数据库查询问题应当是结构化的……

    arXiv:2612.46613v1 Announce Type: new  Abstract: Systematic literature reviews (SLRs) are widely used in human health research. The reviews aim to systematize medical knowledge by formulating specific questions related to human health, identifying literature sources related to these questions, and then synthesizing the collected materials. One of the most important elements of the procedure is the skilful asking of a question that triggers the literature search process and ensures that appropriate sources are found in bibliographic databases that provide an answer to the question. This work focuses on procedures and related tools that facilitate appropriate querying of bibliographic databases. For this purpose, an ontology was built, the concepts of which represent the essential elements of well-formulated questions in systematic literature reviews. It turned out that questions to bibliographic databases given in the form of key expressions connected with logical operators should be st
    
[^6]: PatentSim：利用引文信息嵌入改进全球现有技术检索

    PatentSim: Improving Global Prior-Art Retrieval with Citation-Informed Embeddings

    [https://arxiv.org/abs/2612.46361](https://arxiv.org/abs/2612.46361)

    PatentSim通过审查员引文适配的80亿参数通用嵌入模型，在全球7420万英文专利族的现有技术检索上超越了专用专利编码器和公开索引，并开源了基准、代码和权重。

    

    PatentSim是一个通用的80亿参数嵌入模型，通过审查员X和Y引文进行适配，在全球7420万英文专利族的档案库中，在留出的现有技术检索任务和公开的PaECTER索引上均超越了专用专利编码器。适配过程在英文标题和摘要上使用LoRA方法。在一个包含50万专利族的留出基准上，紧凑的1024维PatentSim向量能在90%的查询中于前22个结果内找到被引用的专利族，而最强的专利编码器需要47个结果。在全球档案库中，PatentSim在41.5%的查询中将被引用专利族排在前20名，而公开的PaECTER索引为32.2%，未调优的BM25仅为19.9%。在独立的DAPFAM基准上，它将被引用专利族的排名高于所有外部基线，尽管PatEmbed-large在前500名内找回了更多被引用的专利族。基准、代码和适配器权重均已公开发布。

    arXiv:2612.46361v1 Announce Type: cross  Abstract: PatentSim, a general-purpose 8-billion-parameter embedding model adapted with examiner X and Y citations, outperforms dedicated patent encoders on held-out prior-art retrieval and the public PaECTER index across the global archive of 74.2 million English patent families. Adaptation uses LoRA on English titles and abstracts. On a held-out benchmark of 500,000 families, compact 1,024-dimensional PatentSim vectors find a cited family within the top 22 results for 90% of queries; the strongest patent encoder needs 47. In the global archive, PatentSim places a cited family in the top 20 for 41.5% of queries, against 32.2% for the public PaECTER index and 19.9% for untuned BM25. On the independent DAPFAM benchmark, it ranks cited families higher than all external baselines, although PatEmbed-large recovers more of them within the top 500. Benchmark, code, and adapter weights are openly released.
    
[^7]: ColdCast：为冷启动电商视频构建与运营生成式受众索引

    ColdCast: Building and Operating a Generative Audience Index for Cold-Start Commerce Videos

    [https://arxiv.org/abs/2612.46318](https://arxiv.org/abs/2612.46318)

    ColdCast是一个已部署的生成式系统，利用语言模型从视频转录、商品信息和早期互动预测冷启动电商视频的受众，并通过小时级求逆构建索引，使新视频在无反馈数据时也能被有效检索和分发，将点击匹配率从0.51%提升至0.78%。

    

    一条新的电商视频在收集到反馈之前，需要先拥有受众。我们提出ColdCast，一个已部署的系统，它基于视频转录文本、商品详情以及任何早期互动来预测受众。语言模型针对所请求的行为生成受众编码。我们每小时对这些预测进行求逆，使得请求无需运行模型即可检索视频。我们针对7,235条在入库时没有任何反馈记录的视频回放了其首次预测。在即时索引下，匹配到后来发生点击的受众的视频占比从双塔模型的0.51%提升至ColdCast的0.78%。在整个测试集上，在相同存储条件下，生成模型在点击召回率上领先0.443个百分点；当按受众和小时对齐列表长度后，这一领先缩小至0.210个百分点。在一百万条输入的回放中，使用即时索引时，在每受众五条视频的上限下，竞争视频带来的损耗抵消了71%的增益，在另一上限下为31%。

    arXiv:2612.46318v1 Announce Type: new  Abstract: A new commerce video needs an audience before it can collect feedback. We present ColdCast, a deployed system that predicts audiences from video transcripts, product details and any early interactions. A language model generates audience codes for a requested behaviour. We invert these predictions hourly so requests can retrieve videos without running the model. We replay the first prediction for 7,235 videos with no recorded feedback at entry. Under immediate indexing, the share of videos matching an audience that later clicked rose from 0.51% with a two-tower model to 0.78% with ColdCast. Across the full test set, the generator leads by 0.443 percentage points in click recall at equal storage. Matching list lengths by audience and hour reduces this lead to 0.210 points. In a replay of one million inputs with immediate indexing, losses on competing videos offset 71% of the gain at a limit of five videos per audience and 31% at a limit o
    
[^8]: TFM-Rank：基于表格基础模型的高效上下文学习排序

    TFM-Rank: Efficient In-Context Learning to Rank with Tabular Foundation Models

    [https://arxiv.org/abs/2612.46070](https://arxiv.org/abs/2612.46070)

    提出TFM-Rank框架，通过自适应查询聚类、锚定压缩和共享排序适配器三个组件，解决了表格基础模型在上下文学习排序中上下文窗口受限的权衡问题，实现了大规模搜索与推荐场景下的高效排序。

    

    表格基础模型（TFMs）支持通过上下文学习进行排序，但其有限的上下文窗口阻碍了其在大规模搜索与推荐中的应用。逐查询检索虽然能保留局部相关性，却需要重复编码重叠的历史数据；而单一的共享上下文则会牺牲查询的特异性。为解决这一权衡问题，我们提出了TFM-Rank，它结合了三个组件：(i) 自适应查询聚类，将具有相似候选特征的历史查询进行分组；(ii) 锚定压缩，构建紧凑且可复用的上下文，同时保留查询内的相关性对比；(iii) 共享排序适配器，通过成对偏好训练来优化冻结的TFM的预测。我们还引入了TFM-Rank Lite，这是一个无需训练的变体，省略了适配器，大幅降低了离线准备成本。在八个搜索与推荐基准和七种上下文预算设置下，TFM-Rank排名第一……

    arXiv:2612.46070v1 Announce Type: cross  Abstract: Tabular foundation models (TFMs) enable in-context learning to rank, but their limited context windows hinder applications in large-scale search and recommendation. Per-query retrieval preserves local relevance but repeatedly encodes overlapping historical data, whereas a single shared context sacrifices query specificity. To address this trade-off, we propose TFM-Rank, which combines three components: (i) Adaptive Query Clustering to group historical queries with similar candidate features, (ii) Anchored Compression to construct compact, reusable contexts that preserve within-query relevance contrasts, and (iii) a Shared Ranking Adapter trained on pairwise preferences to refine the frozen TFM's predictions. We also introduce TFM-Rank Lite, a training-free variant that omits the adapter and substantially reduces offline preparation costs. Across eight search and recommendation benchmarks and seven context budgets, TFM-Rank ranks first 
    
[^9]: 冷启动之后：为什么训练截止后出现的新物品仍然无法进入候选列表

    After Cold Start: Why Post-Cutoff Items Still Miss the Candidate List

    [https://arxiv.org/abs/2612.45997](https://arxiv.org/abs/2612.45997)

    该研究通过在六个领域重放57万余条真实推荐请求，系统揭示了图检索推荐中训练截止后新物品被漏召回的原因，并提出仅扩展截止后邻居的选择性策略，在不损害旧物品召回性能的前提下显著提升新物品的覆盖率。

    

    我们在六个领域重放了575,488条日常推荐请求，以探究为何训练截止日期后首次出现的物品仍然无法进入候选列表。在148,869个至少有20次先前交互的目标事件中，当我们为每个锚点读取32个邻居并启用两跳检索时，54.62%未能进入前120名。在97.49%的这些遗漏情况中，没有任何检索流提出该物品。Steam和MovieLens上的大多数遗漏在64名之外仍存在直接边；而四个亚马逊类别中的大多数则缺乏来自近期锚点的直接边。在一个事后实验中，我们改变排名33-64之间哪些邻居可以进入。仅添加截止日期后的邻居，使六个领域中这些有充分支持的目标的用户平均覆盖率提高了0.393-4.127个百分点；若同时添加截止日期前的邻居，则相对于该策略会损失0.261-6.062个百分点。在Steam上，选择性扩展恢复了在全量扩展下损失的4,330次早期命中中的4,281次。其针对截止日期前物品的NDCG@10点估计（原文在此处截断）

    arXiv:2612.45997v1 Announce Type: new  Abstract: We replay 575,488 daily recommendation requests across six domains to ask why items first seen after training still miss the candidate list. Of 148,869 target events with at least 20 prior interactions, 54.62% miss the top 120 when we read 32 neighbors per anchor and enable two-hop retrieval. No stream proposes the item in 97.49% of these misses. Most misses on Steam and MovieLens have a direct edge beyond rank 64. Most in four Amazon categories lack a direct edge from recent anchors. In a post hoc experiment, we vary which neighbors at ranks 33-64 can enter. Adding only post-cutoff neighbors raises user-averaged coverage of these well-supported targets by 0.393-4.127 percentage points across the six domains. Adding pre-cutoff neighbors as well costs 0.261-6.062 points relative to this policy. On Steam, selective expansion recovers 4,281 of the 4,330 earlier hits lost under full expansion. Its NDCG@10 point estimate for pre-cutoff items 
    
[^10]: 用户模拟中的封闭世界谬误：仅聊天评估遗漏了什么

    The Closed-World Fallacy in User Simulation: What Chat-Only Evaluation Misses

    [https://arxiv.org/abs/2612.45938](https://arxiv.org/abs/2612.45938)

    该论文提出“封闭世界谬误”这一概念——即假设用户任务随聊天结束的错误认知，并通过将聊天与真实网络活动关联的数据证明，真实用户在聊天结束后仍会继续搜索，而大语言模型模拟的用户要么过度搜索、要么预测能力低于简单基准率，因此仅聊天评估会掩盖这些模拟误差。

    

    模拟用户通常仅根据其在聊天中的行为来评判。但聊天往往只是更大任务的一部分。人们会继续搜索或访问其他网站，而聊天记录并不会记录这些行为。我们将“任务随聊天结束”这一假设称为封闭世界谬误，并在一个知情同意的参与者小组中对其进行检验，该小组成员的助手对话与其网络活动相关联。研究发现，人们在聊天结束后仍在继续行动：在41%的保留聊天退出后一天内，他们会搜索同一任务；在他们未发送消息的时段，其关联的搜索和零售商访问量比安慰剂基准高出12.0个百分点。两个被提示模拟这些用户的大语言模型表现过度，在原始提示下，超过90%的退出后仍在搜索，且两者预测人们下一步行动的能力都低于简单的基准率。仅聊天评估可能会掩盖此类错误。使用修改后的提示，其中一个模型在仅对聊天行为评分时与基准率持平，随后却……（摘要在此处截断）

    arXiv:2612.45938v1 Announce Type: cross  Abstract: Simulated users are usually judged only on what they do inside the chat. But a chat is often only one part of a larger task. People go on to search or visit other sites, and the chat log doesn't record that. We call the assumption that the task ends with the chat the closed-world fallacy, and we test it in a consenting panel whose assistant conversations are linked to their web activity. People kept going after the chat stopped. They searched for the same task within a day of 41% of held-out chat exits, and in hours when they sent no messages, their linked searches and retailer visits ran 12.0 points above a placebo. Two LLMs prompted to simulate these users overshot, searching after more than 90% of exits under our original prompts, and both forecast people's next actions worse than simple base rates. Chat-only evaluation can hide such errors. With a revised prompt, one of them tied the base rate when we scored only the chat, then los
    
[^11]: 从在线游记中学习时空偏好用于游客行程规划

    Learning spatiotemporal preferences from online travelogues for tourist itinerary planning

    [https://arxiv.org/abs/2612.45916](https://arxiv.org/abs/2612.45916)

    本研究提出一个结合大语言模型与空间感知最大熵逆强化学习（SA-MEIRL）的框架，从在线游记中提取多日行程并学习游客的时空偏好，通过路线形态特征捕捉兴趣点偏好与路线组织之间的权衡，从而生成更贴近真实游客行为的多日旅游行程。

    

    游客行程规划涉及在有限的时间预算内选择兴趣点（POIs）并将它们组织成连贯的游览路线。尽管针对单个兴趣点偏好的研究已相当广泛，但游客如何将游览组织成空间上连贯的路线仍然知之甚少，部分原因是可用数据有限。此外，现有研究往往集中于单日行程，忽视了跨天之间的依赖关系。为弥补这些不足，本研究开发了一个框架：利用大语言模型（LLMs）从在线游记中提取多日行程，并采用空间感知的最大熵逆强化学习（SA-MEIRL）模型来学习时空偏好并生成行程。该模型融入了路线形态特征，以捕捉兴趣点偏好与路线组织之间的权衡。该方法应用于来自粤港澳大湾区的Rednote（小红书）游记，SA-MEIRL取得了（原文摘要在此处截断）……

    arXiv:2612.45916v1 Announce Type: new  Abstract: Tourist itinerary planning involves selecting points of interest (POIs) and organizing them into coherent routes within a limited time budget. Although individual POI preferences have been widely studied, how tourists organize visits into spatially coherent routes remains less understood, partly due to limited data availability. Existing studies also tend to focus on single-day itineraries, overlooking dependencies across days. To address these gaps, this study develops a framework that uses large language models (LLMs) to extract multi-day itineraries from online travelogues and a spatially aware maximum entropy inverse reinforcement learning (SA-MEIRL) model to learn spatiotemporal preferences and generate itineraries. The model incorporates route morphology features to capture the trade-off between POI preferences and route organization. Applied to Rednote travelogues from the Guangdong-Hong Kong-Macao Greater Bay Area, SA-MEIRL achie
    
[^12]: ClaimPilot：一个用于可审计医疗索赔异常调查的智能体系统

    ClaimPilot: An Agentic System for Auditable Healthcare Claims Anomaly Investigation

    [https://arxiv.org/abs/2612.45895](https://arxiv.org/abs/2612.45895)

    该论文提出了ClaimPilot，一个将图异常检测与大语言模型智能体相结合的可审计系统，通过协调检测器归因、统计分析、时序分析和政策模式映射四种解释工具，对异常医疗保险索赔进行交互式、可追溯的调查并揭示反复出现的欺诈模式。

    

    医疗保险索赔欺诈检测旨在识别可疑的计费行为并防止欺诈性付款。基于图的方法能够捕捉医疗实体之间的关系，但仅凭异常分数无法提供交互式解释，无法整合计费统计、时间序列和政策文本，也无法揭示反复出现的欺诈模式。我们提出了ClaimPilot，一个用于对异常医疗保险索赔进行可审计调查的智能体系统。该系统基于公开的合成医疗保险记录构建异构索赔图，并应用AHEAD和GAD-NR来识别异常实体。一个大语言模型（LLM）智能体协调四种局部解释工具：检测器归因、统计分析、时序分析和政策模式映射。全局概念规则总结检测器反复出现的行为，而跨视图分析则检查互补证据是否支持某个发现，或者是否表明存在合法合理的解释。通过自然语言……（摘要原文在此处截断）

    arXiv:2612.45895v1 Announce Type: new  Abstract: Healthcare claims fraud detection seeks to identify suspicious billing and prevent fraudulent payments. Graph-based methods capture relationships among healthcare entities, but anomaly scores alone do not provide interactive explanations, integrate billing statistics, time series, and policy text, or reveal recurring fraud patterns. We present ClaimPilot, an agentic system for auditable investigation of anomalous Medicare claims. The system builds a heterogeneous claims graph from public synthetic Medicare records and applies AHEAD and GAD-NR to identify anomalous entities. A large language model (LLM) agent coordinates four local explanation tools: detector attribution, statistical analysis, temporal analysis, and policy pattern mapping. Global concept rules summarize recurring detector behavior, while cross-view analysis checks whether complementary evidence supports a finding or suggests a legitimate explanation. Through natural-langu
    
[^13]: LIMUNE：面向局部与全局结构的似然融合多尺度近邻嵌入

    LIMUNE: Likelihood-Integrated Multi-Scale Neighbour Embedding for Local and Global Structure

    [https://arxiv.org/abs/2612.45805](https://arxiv.org/abs/2612.45805)

    LIMUNE 提出了一个由单一标量 λ 控制的统一似然目标，将自适应多尺度邻域 KL 散度与基于对称随机配对图的秩-copula 全局距离损失耦合在一起，在 O(N) 时间内同时消除困惑度调参和地标图的度数不平衡与枢纽漂移，实现对高维数据局部与全局结构的显式平衡。

    

    高维数据的二维嵌入方法传统上要么侧重于局部邻域保持（如 t-SNE、UMAP），要么侧重于宏观尺度的度量保真度（如 MDS、Isomap）。近期的混合方法（如 DREAMS、AnchorMap、MERIDIAN）将 t-SNE 核心与全局正则化项或多阶段调度相结合，使得局部与全局之间的权衡是隐式的，而非由一个固定的统一目标函数所控制。我们提出了 LIMUNE，它通过一个标量 λ 将两种逐对对数似然耦合在一个统一目标中并加以最小化：(i) 从自适应多尺度邻居分布到 Student-t 嵌入核的 Kullback-Leibler 散度，从而免除了单一困惑度的调参；(ii) 在对称的 K_glob-正则随机配对图上（包含剖面高斯与对数正态两种特例）的单调秩-copula 距离损失，从而消除了二部地标图的 N/L 度数不平衡与径向枢纽漂移问题，且时间复杂度为 O(N)。

    arXiv:2612.45805v1 Announce Type: new  Abstract: Two-dimensional embeddings of high-dimensional data traditionally prioritise either local neighbourhood preservation (t-SNE, UMAP) or macro-scale metric fidelity (MDS, Isomap). Recent hybrid methods (DREAMS, AnchorMap, MERIDIAN) combine a t-SNE core with global regularisers or multi-phase schedules, leaving the local-versus-global trade-off implicit rather than governed by one stationary objective. We introduce LIMUNE, which minimises a unified objective coupling two per-pair log-likelihoods via one scalar $\lambda$: (i) the Kullback-Leibler divergence from an adaptive multi-scale neighbour distribution to a Student-$t$ embedding kernel, eliminating single-perplexity tuning, and (ii) a monotone rank-copula distance loss over a symmetric $K_{\mathrm{glob}}$-regular random pair graph (with profile-Gaussian and log-normal special cases), eliminating the $N/L$ degree imbalance and radial hub drift of bipartite landmark graphs in $O(N)$ time.
    
[^14]: TitleBridge：利用标题提及为二跳检索恢复缺失文档

    TitleBridge: Recovering Missing Documents for Two-Hop Retrieval with Title Mentions

    [https://arxiv.org/abs/2612.45681](https://arxiv.org/abs/2612.45681)

    TitleBridge 通过在检索结果中检测精确的页面标题提及并利用双向提及进行重排，无需任何额外训练即可在二跳多文档检索中恢复缺失文档，将二跳问题的完整文档覆盖率从 39.95% 提升至 53.21%。

    

    检索到的段落经常会提到一个在问题中从未出现的第二个文档。在具有规范页面标题的文档集合中，精确的标题提及可以在不需要额外训练、生成模型、命名实体识别器或图传播的情况下恢复这些缺失的证据。TitleBridge 扫描混合检索器的前三个结果以查找完整的页面标题，使用双向提及对候选进行重排，并在十个输出槽位中最多保留两个给被链接的页面。在 2,363 个多文档 MuSiQue 问题上，TitleBridge 在十个结果中将完整文档检索相对于池内标题重排器提高了 5.80 个百分点（95% 群组自助区间 [3.86, 8.07]），同时完整支持段落的覆盖率从 17.22% 提升到 23.15%。增益集中在 1,199 个二跳问题上，其完整文档覆盖率从混合检索器的 39.95% 提升至 53.21%，而对三跳或四跳问题几乎没有影响。在 492 个留出（摘要在此处截断）

    arXiv:2612.45681v1 Announce Type: cross  Abstract: A retrieved passage often names a second document that never appears in the question. In collections with canonical page titles, exact title mentions can recover that missing evidence without extra training, generative models, named entity recognizers, or graph propagation. TitleBridge scans the top three results of a hybrid retriever for complete page titles, reranks candidates using bidirectional mentions, and reserves up to two of the ten output slots for linked pages.   Across 2,363 multi-document MuSiQue questions, TitleBridge improves complete document retrieval at ten over an in-pool title reranker by 5.80 percentage points (95% group bootstrap interval [3.86, 8.07]), while complete supporting-paragraph coverage rises from 17.22% to 23.15%. Gains concentrate on the 1,199 two-hop questions, where full document coverage rises from 39.95% for the hybrid retriever to 53.21%, with little effect at three or four hops. On 492 held-out 
    
[^15]: 重新审视System One：重排序基准测试遗漏了什么

    A Second Look at System One: What Reranking Benchmarks Miss

    [https://arxiv.org/abs/2612.45640](https://arxiv.org/abs/2612.45640)

    该研究揭示了重排序基准测试中被忽视的问题：标准评分对未判定段落不计分会严重扭曲检索系统比较的结论，而经过校准的语言模型评审小组虽比简单的“前十名安慰剂”方法更能预测真实评分，但其对差距修正的估计仍有2-4%的过冲，说明此类基准比较的结果需谨慎解读。

    

    标准评分方法对未被判定（unjudged）的段落不给予任何分数。这会对检索系统之间的比较产生多大影响？我们复现了8B规模下的匹配System One对比实验。专用重排序器在全部十个测试集合上都击败了决策模型Kev。在我们审计的八个集合中，Kev在前十名结果中返回的未判定段落数量约为重排序器的1.7倍。一个由两个语言模型组成、经过校准的评审小组，根据排序提示词的不同，可以缩小平均差距的51-58%；而一个不使用文本内容、仅基于前十名成员资格的“安慰剂”方法则缩小了76-82%。然而，该评审小组能更好地预测某位作者的评分，以及独立评估者后来给Touché段落给出的评分；但两者都不能可靠地接近那些后续判定所产生的差距变化。当我们隐藏官方判定以模拟观察到的缺失判定模式时，评审小组对恢复平均差距所需修正的估计超出了2-4%，而安慰剂方法则超出38-41%。（摘要原文在此处截断）

    arXiv:2612.45640v1 Announce Type: cross  Abstract: Standard scoring gives no credit for unjudged passages. How much can this affect a comparison between retrieval systems? We reproduced the matched System One comparison at 8B. A dedicated reranker beat the decision model Kev on all ten collections. Across the eight we audited, Kev returned about 1.7 times as many unjudged passages in the top ten as the reranker.   A calibrated panel of two language models closed 51-58% of the average gap, depending on the ranking prompt. A text-free placebo based on top-ten membership closed 76-82%. Yet the panel better predicted both one author's grades and the grades that independent assessors later gave Touch\'e passages. Neither was reliably closer to the change in the gap that those later judgments produced. When we hid official judgments to mimic the observed pattern of missing ones, the panel overshot the correction needed to restore the average gap by 2-4% and the placebo by 38-41%. The judges'
    
[^16]: 呈现方式左右评判者，晦涩并非新颖：语言模型新颖性评判者的预注册测试

    Presentation Moves the Judge, and Obscurity Is Not Novelty: Preregistered Tests of Language-Model Novelty Judges

    [https://arxiv.org/abs/2612.45628](https://arxiv.org/abs/2612.45628)

    本研究通过十项预注册实验证明，大语言模型作为新颖性评判者在表面具体性匹配时能较好区分真正新颖的陈述与泛泛之谈，但会被虚构的精确数字等呈现线索操纵而误判，且容易将晦涩冷僻误认为新颖。

    

    arXiv:2612.45628v1 公告类型：交叉 摘要：语言模型越来越多地被用作判断文本是否携带新信息或具有原创性的评判者。我们报告了针对此类“大语言模型作为评判者”新颖性评分的十项预注册实验，实验基于一个真实但未发表的定量发现库，这些发现未出现在网络上是构造性保证的。当表面具体性相匹配时，强迫选择式评判者能够区分泛泛的陈述与真正新颖的陈述：在102对样本上达到0.9265 [0.8897, 0.9583]；在使用不同评判者对的143对样本上达到0.8785 [0.8415, 0.9138]，该轮次未达到预注册的精度目标；在来自消费级聊天界面的60个回答上达到0.9271 [0.8896, 0.9604]。随后出现了两个失败。第一，精确性线索会左右评判者：在一个陈述中加入一个虚构的两位小数数值和95%置信区间，而不改变其所断言的内容，会使60个聊天回答中被单条评分判定为新颖的比例从0.60上升到0.95（配对变化 +0.3500 [0.…（原文摘要在此处截断）

    arXiv:2612.45628v1 Announce Type: cross  Abstract: Language models are increasingly used as judges of whether a text carries new information, or originality. We report ten preregistered experiments on such LLM-as-a-judge novelty scores, built on a bank of true, unpublished quantitative findings whose absence from the web holds by construction. When surface specificity is matched, a forced-choice judge separates generic claims from genuinely novel ones: 0.9265 [0.8897, 0.9583] on 102 pairs; 0.8785 [0.8415, 0.9138] on 143 pairs with a different judge pair, a run that missed its preregistered precision target; and 0.9271 [0.8896, 0.9604] on 60 answers from a consumer chat interface. Two failures follow. First, a precision cue moves the judge: adding an invented two-decimal value and a 95 percent confidence interval to a claim, without changing what it asserts, raises the share of the 60 chat answers that a single-claim score classifies as novel from 0.60 to 0.95 (paired change +0.3500 [0.
    
[^17]: AEO与GEO中AI来源选择的上下文槽位先验：单模型受控测量

    Context-Slot Priors in AI Source Selection for AEO and GEO: Controlled Measurements on One Model

    [https://arxiv.org/abs/2612.45621](https://arxiv.org/abs/2612.45621)

    该论文通过将字节级相同的来源轮换置于六个上下文槽位的受控实验，首次直接测量了AI答案引擎的槽位先验，发现来源在上下文中的位置（而非搜索排名）极大影响其被引用概率——首槽位引用率达48.8%，末槽位仅9.8%。

    

    当AI答案引擎从多个检索到的来源中组织答案时，这些来源在模型上下文中的排列顺序可能会影响哪些来源被引用。在答案引擎优化（AEO）和生成式引擎优化（GEO）领域，这种上下文槽位常与搜索排名相混淆。我们在受控设置下直接测量了槽位先验：由24个合成实体构成的六个候选来源池，候选之间在质量上没有任何区分依据，也没有排名标签，其中一个来源的字节级完全相同副本被轮换放置于全部六个槽位。在一个OpenAI模型部署实例上（gpt-5-5，温度0.7，低推理努力），位于第一槽位的来源在0.4881 [0.4593, 0.5139]的答案中被引用（每个槽位1,008个答案），而最后一个槽位仅为0.0982，差距达39.0个百分点 [35.9, 42.1]。引用率曲线在第四槽位达到最低值0.0625，并在第六槽位出现微弱回升。

    arXiv:2612.45621v1 Announce Type: new  Abstract: When an AI answer engine composes an answer from several retrieved sources, the order in which those sources sit in the model's context may affect which ones it cites. For answer engine optimization (AEO) and generative engine optimization (GEO) this context slot is often confused with search rank. We measure the slot prior directly, in a controlled setting: a field of six candidate sources drawn from 24 synthetic entities, with nothing to tell the candidates apart on merit and no rank label, in which a byte-identical copy of one source is rotated through all six slots. On one OpenAI model deployment (gpt-5-5, temperature 0.7, low reasoning effort), the source in the first slot was cited in 0.4881 [0.4593, 0.5139] of answers, with 1,008 answers per slot, against 0.0982 in the last slot, a gap of 39.0 percentage points [35.9, 42.1]. The curve reached its lowest value at the fourth slot, 0.0625, and recovered weakly at the sixth, so it is 
    
[^18]: DG-HCA：面向生成式推荐的双粒度层次化信用分配

    DG-HCA: Dual-Granularity Hierarchical Credit Assignment for Generative Recommendation

    [https://arxiv.org/abs/2612.34367](https://arxiv.org/abs/2612.34367)

    提出 DG-HCA 双粒度层次化信用分配框架，通过在推理轨迹和 SID 动作两个层面分别分配信用，解决了生成式推荐中序列级强化学习粗粒度监督导致的信用信号冲突问题。

    

    带有显式推理的生成式推荐通常依赖于序列级强化学习，其中单一的结果级优势会被广播到一次采样展开中的所有 token。然而，对于层次化的语义 ID（SID），这种粗粒度的监督可能引发相互冲突的信用信号：错误的后缀决策可能因正向优势而被强化，而正确的前缀决策却可能因负向优势而被抑制。为了解决这一问题，我们提出了 DG-HCA，一个面向基于推理的生成式推荐的双粒度层次化信用分配框架。DG-HCA 将策略优化建立在约束束搜索的检索反馈之上，并在两个互补的粒度上分解信用。在推理轨迹层面，排名驱动的推理信用根据轨迹的检索质量对其进行评估；在 SID 动作层面，目标路径 SID 信用执行相对信用分配……

    arXiv:2612.34367v1 Announce Type: cross  Abstract: Generative recommendation with explicit reasoning typically relies on sequence-level reinforcement learning, where a single outcome-level advantage is broadcast to all tokens in a rollout. However, for hierarchical Semantic IDs (SIDs), such coarse-grained supervision can induce conflicting credit signals: incorrect suffix decisions may be reinforced by positive advantages, while correct prefix decisions may be suppressed by negative ones. To address this issue, we propose \textbf{DG-HCA}, a Dual-Granularity Hierarchical Credit Assignment framework for reasoning-based generative recommendation. DG-HCA grounds policy optimization in retrieval feedback from Constrained Beam Search and decomposes credit at two complementary granularities. At the reasoning-trajectory level, Ranking-Driven Reasoning Credit evaluates trajectories according to their retrieval quality. At the SID-action level, Target-Path SID Credit performs relative credit ass
    
[^19]: 一段描述胜过百万次点击

    A Description is Worth a Million Clicks

    [https://arxiv.org/abs/2612.27582](https://arxiv.org/abs/2612.27582)

    仅用物品描述和用户历史评论进行零样本提示的大语言模型，其表现可与基于约一百万次交互训练的协同过滤相媲美，表明文本形式的偏好表示能够匹敌成熟的基于交互信号的推荐算法。

    

    人类偏好的表示指导着搜索、内容推荐流、广告以及大语言模型（LLM）的对齐。几十年来，这些表示都是从固定形式的信号（评分、点赞、点击）中学习得到的，围绕它们也构建了诸如协同过滤等成熟且可扩展的算法。然而，人们更自然地是用语言来表达自己的偏好，如今大语言模型使直接处理这类文本成为可能。在来自Amazon和Goodreads的六个大规模数据集上，我们将基于海量交互数据训练并深度调优的协同过滤方法，与仅通过物品描述和用户历史评论进行提示的零样本大语言模型进行对比。这个简单的文本基线可以与在大约一百万次交互上训练的协同过滤相媲美。为了探究其中原因，我们使用大语言模型将文本提炼为数千个可解释的物品特征以及每位用户对这些特征的明确偏好。这些特征能够预测……

    arXiv:2612.27582v1 Announce Type: cross  Abstract: Representations of human preferences guide search, content feeds, advertising, and large language model (LLM) alignment. For decades, these representations have been learned from fixed-form signals (ratings, likes, clicks), and mature, scalable algorithms such as collaborative filtering were built around them. Yet people express their preferences far more naturally in language. LLMs now make it possible to work with such text directly. On six large-scale datasets from Amazon and Goodreads, we compare collaborative filtering, trained and heavily tuned on abundant interaction data, against a zero-shot LLM prompted with only item descriptions and users' past reviews. This simple text baseline is competitive with collaborative filtering trained on around one million interactions. To probe why, we use LLMs to distill text into thousands of interpretable item characteristics and each user's stated preferences over them. These features predic
    
[^20]: 因人而异：面向大语言模型智能体的记忆转换路由

    Different Strokes for Different Folks: Memory Transformation Routing for LLM Agents

    [https://arxiv.org/abs/2612.10320](https://arxiv.org/abs/2612.10320)

    该论文发现不同的记忆转换方式对不同查询具有互补优势且无一始终最优，据此提出记忆感知路由器 MemRx，为每个查询动态选择最合适的原始或转换后记忆视图。

    

    长期记忆使语言智能体能够在有限的上下文窗口之外保留信息。现有系统通常通过整合、增强或关系结构化等方式对交互历史进行转换，并在所有查询中应用固定的转换方式。我们证明这些转换具有互补的优势：每一种转换都能改善部分查询，同时损害其他查询的表现，没有任何单一转换能够始终占据主导地位。这一发现促使我们提出 MemRx，一种记忆感知路由器，可为每个查询在原始记忆视图与转换后的记忆视图之间进行选择。然而，仅基于查询和答案级别的监督进行路由是不够的：查询本身无法揭示相关证据在记忆中的组织方式，而答案评分则忽视了证据质量，并且可能对措辞敏感。MemRx 通过两个组件来解决这些局限性。探针条件路由将查询表示与从记忆中提取的状态信号相结合…

    arXiv:2612.10320v1 Announce Type: cross  Abstract: Long-term memory enables language agents to retain information beyond a bounded context window. Existing systems typically transform interaction histories through consolidation, augmentation, or relational structuring, applying a fixed transformation across queries. We show that these transformations offer complementary benefits: each improves some queries while degrading others, and no single transformation consistently dominates. This finding motivates MemRx, a memory-aware router that selects among raw and transformed memory views for each query. However, routing based solely on the query and answer-level supervision is insufficient: the query does not reveal how relevant evidence is organized in memory, while answer scores overlook evidence quality and can be sensitive to wording. MemRx addresses these limitations through two components. Probe-Conditioned Routing (PCR) combines query representations with memory-state signals extrac
    
[^21]: Ontology-RAG：零LLM索引的主体-文档本体与接收者类型化VirtualSet遍历实现多跳推理

    Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning

    [https://arxiv.org/abs/2612.05414](https://arxiv.org/abs/2612.05414)

    Ontology-RAG提出了一种零LLM索引调用、基于主体-文档本体与接收者类型化VirtualSet遍历的多跳检索架构，在不牺牲精度的情况下大幅降低索引成本，并将三个多跳问答基准上的黄金链连通性提升至最高88.9%。

    

    多跳检索增强生成面临尖锐的成本-精度困境：平面检索会遗漏跨文档桥接信息，基于OpenIE的Graph-RAG需要数万次索引LLM调用，父节点增强的包含树被单一文档独占，而标准交叉编码器会降级未明确陈述的第二跳段落。我们提出Ontology-RAG，这是一种完全基于Entitir的可执行OntologyWorld与接收者类型化的Outline VirtualSet代数构建的通用检索架构。在零离线LLM调用的情况下，原始仓库可编译为规范化的12定义主体-文档本体，其句子级SubjectMention关联将完整黄金链连通性在MuSiQue、2WikiMultiHopQA和HotpotQA上分别提升至88.1%、69.1%和88.9%。在这一单一本体之上，Ontology-RAG提供两种模式：轻量模式通过残差门控二部图传播，在所有语料库上评估同一个固定的VirtualSet表达式，且查询阶段零LLM调用，并且……（原文摘要至此截断）

    arXiv:2612.05414v1 Announce Type: cross  Abstract: Multi-hop retrieval-augmented generation confronts a sharp cost-accuracy dilemma: flat retrieval misses cross-document bridges, OpenIE Graph-RAG invokes tens of thousands of indexing LLM calls, parent-boosted containment trees monopolize single documents, and standard cross-encoders demote unstated second-hop passages. We present Ontology-RAG, a generic retrieval architecture built purely on Entitir's executable OntologyWorld and receiver-typed Outline VirtualSet algebra. With zero offline LLM calls, raw repositories compile into a normalized 12-definition subject-document ontology whose sentence-scoped SubjectMention incidences raise complete gold-chain connectivity to 88.1%, 69.1%, and 88.9% on MuSiQue, 2WikiMultiHopQA, and HotpotQA. Over this single ontology, Ontology-RAG exposes two modes: Light Mode evaluates one fixed VirtualSet expression across every corpus with zero query LLM calls via residual-gated bipartite propagation and 
    
[^22]: MOLDCAST：基于单一内积的矛盾检索

    MOLDCAST: Contradiction Retrieval with a Single Inner Product

    [https://arxiv.org/abs/2611.38271](https://arxiv.org/abs/2611.38271)

    MOLDCAST通过单一内积即可计算矛盾检测得分，使标准向量索引能直接在大规模语料库上执行矛盾检索，同时揭示了现有基准的捷径问题并构建了基于维基百科修订记录的新基准。

    

    矛盾检索是一项要求系统在大规模语料库中找出与输入查询陈述相矛盾的段落的任务。以往研究认为余弦相似度无法表达这种关系。我们提出了MOLDCAST，一个矛盾检测器，其得分仅为单一内积，因此任何标准向量索引都能将其应用于整个语料库。MOLDCAST通过学习到的槽位来描述每个段落，其设计理念是：当两个段落在它们共同承诺的槽位上取值不同时，二者便产生冲突。在标准基准测试中，MOLDCAST的表现与当前最先进的方法SparseCL相当，且索引规模缩小了40%。然而，我们发现这些基准测试在很大程度上仅凭段落本身即可解答。为此，我们基于真实的维基百科修订记录构建了一个新基准，消除了这一捷径。在该新基准上，MOLDCAST将矛盾段落排在混淆段落之上的频率是SparseCL的三倍。分析表明，其取值充当了……的指纹（原文在此处截断）。

    arXiv:2611.38271v1 Announce Type: new  Abstract: Contradiction retrieval is a task that asks a system to find, in a large corpus, the passages that contradict an input query statement. Past work has argued that cosine similarity cannot express this relation. We present MOLDCAST, a contradiction detector whose score is a single inner product, so that any standard vector index can apply it to a whole corpus. MOLDCAST describes each passage by learned slots, designed so that two passages clash when their values differ in slots to which both commit. On the standard benchmarks, MOLDCAST performs on par with SparseCL, the current method, with a 40% smaller index. However, we find that these benchmarks can largely be solved from the passage alone. We therefore build a new benchmark from real Wikipedia revisions that removes this shortcut. On it, MOLDCAST ranks contradictions above their confounders three times as often as SparseCL. An analysis shows that its values act as fingerprints of the 
    
[^23]: KuaiRecV2：面向多样化与多任务推荐的大规模持续学习基准测试

    KuaiRecV2: Benchmarking Large-Scale Continual Learning for Diversified and Multi-task Recommendation

    [https://arxiv.org/abs/2611.16795](https://arxiv.org/abs/2611.16795)

    该论文提出KuaiRecV2基准，针对推荐系统中离线评估与在线效果不一致的问题，从大规模持续学习、组合多样性和多任务奖励权衡三个关键因素出发，为多样化与多任务推荐提供了评测基准。

    

    推荐系统基于用户的交互历史检索其感兴趣的项目，近来受益于语义表示空间和模型-数据规模的扩展，取得了多项关键技术进步。然而，从业者与研究人员经常遇到简单的离线评估与复杂的在线结果之间的严重不一致，且这一差距在大模型时代依然存在。在这项工作中，我们解决了导致这种不一致性的几个关键因素：1）大规模持续学习挑战，即在实际需求中需要动态项目池和分布偏移下保持模型的长期有效性；2）组合多样性挑战，要求生成策略在更精细的token级别和整体项目级别上解决准确性与多样性之间的权衡；3）多任务奖励权衡挑战……（摘要不完整，在此处被截断）

    arXiv:2611.16795v2 Announce Type: replace  Abstract: Recommender systems, which retrieve items of interest to users based on their interaction histories, have recently witnessed several key technological advancements, benefiting from the semantic representation space and model-data scaling. Nevertheless, practitioners and researchers have frequently encountered critical inconsistencies between simple offline evaluations and complex online results, and this gap still exists in the era of large models. In this work, we address several key factors that contribute to this inconsistency: 1) the \textit{large-scale continual learning challenge} that assumes a practical demand to maintain long-term model effectiveness under dynamic item pools and distributional shifts; 2) the \textit{combinatorial diversity challenge} that requires the generation strategy to solve the accuracy-diversity trade-off in both the finer token level and the holistic item level; and 3) the \textit{multi-task reward b
    
[^24]: 推理质量至关重要：对抗基于大语言模型嵌入学习中的推理崩塌

    Reasoning Quality Matters: Combating Reasoning Collapse in LLM-based Embedding Learning

    [https://arxiv.org/abs/2609.20563](https://arxiv.org/abs/2609.20563)

    本文提出CoFree两阶段框架，通过参考引导的监督微调和双重奖励机制，在将大语言模型推理能力融入嵌入优化的过程中有效防止推理崩塌，从而提升检索嵌入的质量。

    

    大语言模型（LLMs）近期在生成用于检索的上下文丰富的文本嵌入方面展现出强大潜力。现有方法要么将嵌入学习视为被动特征提取，要么通过指令遵循利用LLM推理来实现更好的嵌入优化。然而，向嵌入目标的专门化可能会抑制有用的推理生成，或产生与检索无关的文本。我们将这两种形式的性能退化称为推理崩塌。为解决这一问题，我们提出了CoFree（无崩塌推理嵌入），这是一个两阶段框架，在保持推理质量的同时，逐步将LLM推理整合到查询和文档的嵌入优化中。在第一阶段，CoFree采用参考引导的监督微调来恢复推理能力，并保留基础嵌入模型的表征强度。在第二阶段，我们引入双重奖励机制……

    arXiv:2609.20563v1 Announce Type: new  Abstract: Large Language Models (LLMs) have recently shown strong potential for producing context-rich text embeddings for retrieval. Most existing methods either treat embedding learning as passive feature extraction or exploit LLM reasoning through instruction following for better embedding optimization. However, specialization toward embedding objectives can suppress useful reasoning generation or produce retrieval-irrelevant text. We refer to these two forms of degradation as reasoning collapse. To address this issue, we propose CoFree (Collapse-Free Reasoning Embedding), a two-stage framework that progressively integrates LLM reasoning into query and document embedding optimization while preserving reasoning quality. At the first stage, CoFree applies reference-guided supervised fine-tuning to restore the reasoning ability and retain representational strength of the foundation embedding model. At the second stage, we introduce dual rewards, a
    
[^25]: 指明方向，隐藏目的地：大规模实用私有稠密检索

    Pointing the Way, Hiding the Destination: Practical Private Dense Retrieval at Scale

    [https://arxiv.org/abs/2608.25735](https://arxiv.org/abs/2608.25735)

    本文提出了一种将深度哈希用作私有过滤器的方法，通过短候选列表和加密重排序实现大规模私有稠密检索，在不牺牲质量的情况下显著降低计算成本。

    

    arXiv:2608.25735v1 公告类型：交叉 摘要：托管式检索增强生成（RAG）和语义搜索允许用户查询提供方持有的有价值语料库，这引发了两种相互竞争的需求：隐藏每个查询和所选结果，同时仅向用户披露其有权接收的文档。现有的密码学方法要么通过对每个查询处理整个语料库而代价高昂，要么通过扫描几个聚类以牺牲质量换取效率。我们将学习型深度哈希重新用作私有过滤器：一种随机二进制代码将提供方指向一个短候选列表，而加密重排序和遗忘密钥传输保护精确查询和最终选择。该短列表绕过了全语料库密码学搜索，而不牺牲检索质量：使用200-500个候选，在涵盖25K至540万文档的五个零样本语料库上，它紧密匹配全语料库检索。在10-Gbps链路上对完整的268万段落NQ语料库，我们的原型...

    arXiv:2608.25735v1 Announce Type: cross  Abstract: Hosted retrieval-augmented generation (RAG) and semantic search allow users to query valuable provider-held corpora, raising two competing demands: to hide each query and chosen result, yet reveal only the documents that the user is authorized to receive. Existing cryptographic approaches either make this costly by processing the entire corpus for every query, or sacrifice quality for efficiency by scanning a few clusters. We repurpose learned deep hashing as a private filter: a randomized binary code points the provider to a short candidate list, while encrypted reranking and oblivious key transfer protect the precise query and final selection. This shortlist short-circuits full-corpus cryptographic search without sacrificing retrieval quality: with 200-500 candidates, it closely matches full-corpus retrieval across five zero-shot corpora spanning 25K to 5.4M documents. On the full 2.68M-passage NQ corpus over a 10-Gbps link, our prot
    
[^26]: 推荐系统是否需要服务时语言模型推理？来自生成式与智能体场景的证据

    Is Serving-Time Language-Model Inference Necessary for Recommendation? Evidence from Generative and Agentic Settings

    [https://arxiv.org/abs/2608.01260](https://arxiv.org/abs/2608.01260)

    该论文提出基于恢复的机制审计方法与无需语言模型解码的LIME-Rec，证明在单轮下一物品排序中服务时语言模型推理并非必要，且LIME-Rec在三个Amazon数据集的全部12个组合上全面超越现有基于语言模型的推荐系统。

    

    语言模型（LMs）在推荐系统中的应用日益增多，用于生成推荐或协调推荐工具。然而，其优异性能是否意味着服务时的语言模型推理是必要的？我们在单轮下一物品排序的场景下研究了这一问题。我们引入了基于恢复的机制审计方法，在受控的信息与评估条件下，测试独立的替代方案能否在不使用被审计推理机制的情况下达到基于语言模型推荐系统的准确率。针对生成式推荐，我们提出了LIME-Rec，它结合了序列、协同与离线语义信息，而无需自回归语言模型解码。在三个Amazon Reviews数据集上，LIME-Rec在全部12个数据集-指标组合中均取得了最高的报告平均值，在Recall@10上相比基于语言模型的生成式推荐系统GRAM取得了高达15.2%的相对提升。

    arXiv:2608.01260v3 Announce Type: replace-cross  Abstract: Language models (LMs) are increasingly used in recommender systems to generate recommendations or coordinate recommendation tools. However, does their strong performance imply that serving-time LM inference is necessary? We examine this question in the setting of single-turn next-item ranking. We introduce recovery-based mechanism auditing, which tests whether independent alternatives can achieve the accuracy of LM-based recommender systems without the audited inference mechanisms under controlled information and evaluation conditions. For generative recommendation, we propose LIME-Rec, which combines sequential, collaborative, and offline semantic information without autoregressive LM decoding. On three Amazon Reviews datasets (Beauty, Toys, and Sports), LIME-Rec achieves the highest reported mean in all 12 dataset-metric combinations, with up to a 15.2% relative improvement in Recall@10 over GRAM, an LM-based generative recom
    
[^27]: 面向技能感知人才推荐的可解释CF-RL-TOPSIS融合模型

    An Interpretable CF-RL-TOPSIS Fusion Model for Skills-Aware Talent Recommendation

    [https://arxiv.org/abs/2605.24155](https://arxiv.org/abs/2605.24155)

    本研究提出了一种可解释的CF-RL-TOPSIS融合模型，通过整合协同过滤、强化学习和熵权TOPSIS三种方法进行技能感知的人才推荐，在两个公开ICT人才数据集上显著优于现有基准方法。

    

    有效的技能感知人才推荐必须平衡行为转换模式、轨迹敏感的适应性以及可审查的职业层级标准。然而，关于这些信号如何相互作用的公开基准证据仍然有限。本研究提出CF-RL-TOPSIS，这是一种可解释的后期融合模型，它集成了一个转换感知的协同过滤分支、一个紧凑的强化学习式职业族老虎机分支，以及一个由六个语义代理指标构建的熵权TOPSIS分支；经验证筛选的融合系数保持可审计性。该模型在两个冻结的公开ICT人才历史基准数据集JobHop和Karrierewege上进行评估，采用重复的时间顺序top-5排名和配对Wilcoxon检验。在JobHop数据集上，完整的混合模型达到NDCG@5 = 0.3040 ± 0.0073，并显著超越了repeat-last、item Markov、转换感知协同过滤、CF+TOPSIS混合模型、GRU4Rec和SAS等基线方法。

    arXiv:2605.24155v2 Announce Type: replace-cross  Abstract: Effective skills-aware talent recommendation must balance behavioral transition patterns, trajectory-sensitive adaptation, and inspectable occupation-level criteria. Evidence from public benchmarks on how these signals interact, however, remains limited. This study proposes CF-RL-TOPSIS, an interpretable late-fusion model that integrates a transition-aware collaborative branch, a compact reinforcement-style occupation-family bandit, and an entropy-weighted TOPSIS branch constructed from six semantic proxies; the validation-selected fusion coefficients remain auditable. The model is evaluated on two frozen public ICT talent-history benchmarks, JobHop and Karrierewege, using repeated chronological top-5 ranking and paired Wilcoxon tests. On JobHop the full hybrid attains NDCG@5 = 0.3040 +/- 0.0073 and significantly surpasses repeat-last, item Markov, transition-aware collaborative filtering, the CF+TOPSIS hybrid, GRU4Rec, and SAS
    
[^28]: AdversarialCoT：针对大语言模型推理的单文档检索投毒攻击

    AdversarialCoT: Single-Document Retrieval Poisoning for LLM Reasoning

    [https://arxiv.org/abs/2604.12201](https://arxiv.org/abs/2604.12201)

    该论文提出AdversarialCoT攻击方法，仅需在检索语料库中投毒一个文档，通过提取目标LLM的推理框架并迭代优化对抗性思维链来利用其推理漏洞，即可显著降低RAG系统中大语言模型的推理准确率。

    

    检索增强生成（RAG）通过检索外部文档来增强大语言模型（LLM）的推理能力，但同时也开辟了新的攻击面。我们研究了RAG中的知识库投毒攻击，即攻击者将恶意内容注入检索语料库，这些内容随后会被检索器自然地呈现，并在LLM推理过程中被其消费。与以往通过大量投毒文档淹没语料库的工作不同，我们提出了AdversarialCoT，这是一种针对特定查询的攻击，只需在语料库中投毒单个文档。AdversarialCoT首先提取目标LLM的推理框架，以指导构建初始的对抗性思维链。对抗性文档通过与LLM的交互进行迭代优化，逐步暴露并利用关键的推理漏洞。在基准LLM上的实验表明，单个对抗性文档可以显著降低推理准确率。

    arXiv:2604.12201v2 Announce Type: replace  Abstract: Retrieval-augmented generation (RAG) enhances large language model (LLM) reasoning by retrieving external documents, but also opens up new attack surfaces. We study knowledge-base poisoning attacks in RAG, where an attacker injects malicious content into the retrieval corpus, which is then naturally surfaced by the retriever and consumed by the LLM during reasoning. Unlike prior work that floods the corpus with poisoned documents, we propose AdversarialCoT, a query-specific attack that poisons only a single document in the corpus. AdversarialCoT first extracts the target LLM's reasoning framework to guide the construction of an initial adversarial chain-of-thought (CoT). The adversarial document is iteratively refined through interactions with the LLM, progressively exposing and exploiting critical reasoning vulnerabilities. Experiments on benchmark LLMs show that a single adversarial document can significantly degrade reasoning accu
    
[^29]: IGMiRAG：直觉引导的检索增强生成与深度证据的自适应挖掘

    IGMiRAG: Intuition-Guided Retrieval-Augmented Generation with Adaptive Mining of In-Depth Evidence

    [https://arxiv.org/abs/2602.07525](https://arxiv.org/abs/2602.07525)

    本文提出IGMiRAG框架，通过直觉引导的检索策略和构建分层异构超图来组织多粒度知识，自适应地挖掘深度证据，从而提升复杂推理任务中证据路径的完整性并降低简单查询的检索开销。

    

    检索增强生成（RAG）通过将模型输出锚定在外部知识上来增强大型语言模型（LLMs）的能力。近期基于图和超图的RAG方法通过将成对关系和多实体关系建模为结构化链接来增强知识连接性。然而，它们在复杂推理任务上仍然受限：缺乏从低阶事实到高阶抽象的显式演绎依赖，且其检索策略通常无法适应不同查询的推理需求。因此，对于困难问题，证据路径往往碎片化，而对于简单问题，检索又会产生不必要的开销。为解决这些局限，我们提出了IGMiRAG，一种通过直觉引导策略来引导检索的新型框架。IGMiRAG构建了一个分层异构超图来组织多粒度知识，同时编码语义关联和演绎路径（原文摘要在此处截断）。

    arXiv:2602.07525v2 Announce Type: replace  Abstract: Retrieval-augmented generation (RAG) enhances large language models (LLMs) by grounding model outputs in external knowledge. Recent graph- and hypergraph-based RAG methods strengthen knowledge connectivity by modeling pairwise and multi-entity relations as structured links. However, they remain limited on complex reasoning tasks: they lack explicit deductive dependencies from low-order facts to high-order abstractions, and their retrieval strategies typically do not adapt to the reasoning requirements of different queries. As a result, evidence paths are often fragmented for difficult questions, while retrieval incurs unnecessary overhead for simple ones. To address these limitations, we propose IGMiRAG, a novel framework that directs retrieval through an intuition-guided strategy. IGMiRAG constructs a hierarchical heterogeneous hypergraph that organizes multi-granular knowledge, encoding both semantic associations and deductive path
    
[^30]: 从新闻网站的多记录网页中进行信息提取

    Multi-Record Web Page Information Extraction From News Websites

    [https://arxiv.org/abs/2502.14625](https://arxiv.org/abs/2502.14625)

    本文创建了首个面向俄语新闻列表页信息提取任务的大规模开放数据集，包含13,120个网页，在规模、复杂性及属性多样性上显著超越现有数据集，填补了多记录列表页研究的空白。

    

    本文专注于从包含大量记录的网页中提取信息的问题，这一任务在海量网络数据时代的重要性日益增长。近年来，神经网络方法的发展提高了从网页中提取信息的质量。然而，大多数研究和数据集都针对详细页面进行研究。这使得多记录“列表页”相对缺乏研究，尽管它们广泛存在且具有重要的实际意义。为了弥补这一研究空白，我们创建了一个专门为列表页设计的大规模、开放获取的数据集。这是俄语中首个针对此任务的数据集。我们的数据集包含13,120个带有新闻列表的网页，在规模和复杂性上都显著超过现有数据集。我们的数据集包含各种类型的属性，包括可选属性和多值属性，真实地反映了现实世界中列表页的特征。

    arXiv:2502.14625v2 Announce Type: replace  Abstract: In this paper, we focused on the problem of extracting information from web pages containing many records, a task of growing importance in the era of massive web data. Recently, the development of neural network methods has improved the quality of information extraction from web pages. Nevertheless, most of the research and datasets are aimed at studying detailed pages. This has left multi-record "list pages" relatively understudied, despite their widespread presence and practical significance. To address this gap, we created a large-scale, open-access dataset specifically designed for list pages. This is the first dataset for this task in the Russian language. Our dataset contains 13,120 web pages with news lists, significantly exceeding existing datasets in both scale and complexity. Our dataset contains attributes of various types, including optional and multi-valued, providing a realistic representation of real-world list pages. 
    
[^31]: NewsXLM：一个用于新闻网页信息提取的多语言数据集与模型

    NewsXLM: A Multilingual Dataset and Model for Information Extraction from News Web Pages

    [https://arxiv.org/abs/2502.02167](https://arxiv.org/abs/2502.02167)

    该论文提出了首个大规模多语言新闻网页属性提取数据集NewsXLM，涵盖56种语言、759个网站的29,081个标注页面，并附带模型评估，突破了现有提取方法仅适用于英文的局限。

    

    本文研究跨多种语言的新闻文章网页属性自动提取这一挑战。从新闻网页中自动提取结构化信息，对于多语言网页挖掘、聚合和分析应用至关重要。近期的神经网络方法虽然在英文网页提取数据集上表现有效，但由于其是在英文数据上预训练的，限制了其在其他语言上的适用性。我们提出了首个用于新闻网页属性提取的大规模多语言数据集，包含来自56种语言、759个网站的29,081个已标注页面。每个页面包含针对最多五个关键属性（标题、发布日期、正文、作者和标签）的DOM节点链接标注，同时还提供HTML和MHTML源文件、英文翻译版本、截图以及节点级渲染元数据。我们评估了多种开源提取方法，包括启发式工具和现代……

    arXiv:2502.02167v2 Announce Type: replace  Abstract: This paper addresses the challenge of automatically extracting attributes from news article web pages across multiple languages. Automatic extraction of structured information from news web pages is crucial for multilingual web mining, aggregation, and analytics applications. Recent neural approaches, while effective on web page extraction datasets in English, are pre-trained on English data, limiting their applicability to other languages. We present the first large-scale multilingual dataset for news web page attribute extraction, containing 29,081 annotated pages from 759 websites across 56 languages. Each page includes DOM-node-linked annotations for up to five key attributes (title, publication date, text, authors, and tags), together with HTML and MHTML sources, English-translated versions, screenshots, and node-level render metadata. We evaluate a variety of open-source extraction methods, including heuristic tools and modern 
    
[^32]: ALTO：一种用于复合AI系统的高效网络编排器

    ALTO: An Efficient Network Orchestrator for Compound AI Systems

    [https://arxiv.org/abs/2403.04311](https://arxiv.org/abs/2403.04311)

    ALTO是一个网络编排器，针对生成语言模型的优化机会，实现了高吞吐量和低延迟，同时解决了流式中间输出的两个新挑战：正确性和负载平衡。

    

    我们提出了ALTO，一种用于有效为诸如语言模型管道之类的复合AI系统提供服务的网络编排器。ALTO通过利用生成语言模型特有的优化机会：流式中间输出，实现了高吞吐量和低延迟。由于语言模型逐个生成token的输出，ALTO在可能时暴露了在阶段之间流式传输中间输出的机会。我们强调了在跨分布式管道阶段实例之间流式传输中间数据时出现的两个新挑战：正确性和负载平衡。我们还提出了聚合感知路由接口和分布式提示感知调度以应对这些挑战的需求。我们在一个复杂的聊天机器人验证管道上展示了ALTO部分输出流式传输的影响，将吞吐量提高了最多3倍，同时将固定延迟目标设置为4秒/请求，还减少了尾延迟。

    arXiv:2403.04311v1 Announce Type: new  Abstract: We present ALTO, a network orchestrator for efficiently serving compound AI systems such as pipelines of language models. ALTO achieves high throughput and low latency by taking advantage of an optimization opportunity specific to generative language models: streaming intermediate outputs. As language models produce outputs token by token, ALTO exposes opportunities to stream intermediate outputs between stages when possible. We highlight two new challenges of correctness and load balancing which emerge when streaming intermediate data across distributed pipeline stage instances. We also motivate the need for an aggregation-aware routing interface and distributed prompt-aware scheduling to address these challenges. We demonstrate the impact of ALTO's partial output streaming on a complex chatbot verification pipeline, increasing throughput by up to 3x for a fixed latency target of 4 seconds / request while also reducing tail latency by 1
    
[^33]: AliCG：面向阿里巴巴语义搜索的细粒度可演化概念图构建

    AliCG: Fine-grained and Evolvable Conceptual Graph Construction for Semantic Search at Alibaba

    [https://arxiv.org/abs/2106.01686](https://arxiv.org/abs/2106.01686)

    AliCG是阿里巴巴部署的概念图构建框架，通过对齐共识自举提取细粒度概念、低资源短语挖掘获取长尾概念，并基于用户行为估计概念分布以动态演化更新概念图，从而支撑语义搜索。

    

    概念图是知识图谱的一种特殊类型，在语义搜索中发挥着重要作用。先前的概念图构建方法通常从正式文本中提取高频、粗粒度且时间不变的概念。然而在实际应用中，有必要提取低频、细粒度且随时间变化的概念知识，并以演化的方式构建分类体系。本文介绍了一种在阿里巴巴实施和部署概念图的方法。具体而言，我们提出了一个名为AliCG的框架，该框架能够：a) 通过新颖的对齐共识自举方法提取细粒度概念；b) 通过新颖的低资源短语挖掘方法挖掘长尾概念；c) 通过基于显式和隐式用户行为的概念分布估计方法动态更新图。该框架已部署于阿里巴巴UC浏览器。

    arXiv:2106.01686v3 Announce Type: replace  Abstract: Conceptual graphs, which is a particular type of Knowledge Graphs, play an essential role in semantic search. Prior conceptual graph construction approaches typically extract high-frequent, coarse-grained, and time-invariant concepts from formal texts. In real applications, however, it is necessary to extract less-frequent, fine-grained, and time-varying conceptual knowledge and build taxonomy in an evolving manner. In this paper, we introduce an approach to implementing and deploying the conceptual graph at Alibaba. Specifically, We propose a framework called AliCG which is capable of a) extracting fine-grained concepts by a novel bootstrapping with alignment consensus approach, b) mining long-tail concepts with a novel low-resource phrase mining approach, c) updating the graph dynamically via a concept distribution estimation method based on implicit and explicit user behaviors. We have deployed the framework at Alibaba UC Browser.
    

