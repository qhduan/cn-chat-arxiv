# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [FiGen: Fine-Grained Generation for Interaction-Enhanced Pre-Ranking in Short-Video Search](https://arxiv.org/abs/2612.22932) | 提出FiGen框架，将跨塔对齐重构为条件生成任务，通过双向Q2V/V2Q生成器合成细粒度候选表示并结合目标感知交叉注意力，增强了短视频搜索预排序中查询条件下的细粒度匹配与交互能力。 |
| [^2] | [BlitzRank++ with Decision Models: Effective Reranking at Lower Cost](https://arxiv.org/abs/2612.22833) | 该论文提出将决策模型与增强的 BlitzRank++ 调度算法相结合，无需任务特定微调即可在仅约一半 API 成本下实现超越现有托管式商业重排序器的重排序效果。 |
| [^3] | [TEMPO-P: Evidence-Aware Temporal Path Optimization for Ordered Multimodal Event Retrieval in Video](https://arxiv.org/abs/2612.22770) | 提出TEMPO-P方法，在单一事件评分中融合视觉与分级OCR/ASR多模态证据，并利用线性复杂度的精确动态规划选出时序有序的紧凑路径，实现视频中按顺序的多模态事件检索并优化提交预算分配。 |
| [^4] | [Adaptive Multimodal Video Retrieval under Resource Constraints for Known-Item Search](https://arxiv.org/abs/2612.22728) | 该论文提出 HAMR 和 LMSDR 两种检索策略，通过共享多模态索引与可配置的硬件方案及 LLM 驱动的查询优化，在已知条目视频搜索任务中实现有效性与延迟的最佳权衡。 |
| [^5] | [Neighborhood-Based Collaborative Filtering Bandits](https://arxiv.org/abs/2612.22584) | 该论文提出了一种基于邻域聚合的协同过滤老虎机算法，通过用户相似度对历史观察进行重加权来实现个性化预测，并引入全局信息以应对冷启动场景，实验表明其性能与最先进方法相当且概念更为直观。 |
| [^6] | [Query Trees: A Measurement Theory for Auditing Brands in Generative Answers](https://arxiv.org/abs/2612.22548) | 该论文提出“查询树”这一层次化提问结构与配套测量理论，利用以重跑方差校准的容差判定哪些问法可视为等价，从而使生成式引擎答案中的品牌审计在各聚合层级上都可信可复现。 |
| [^7] | [Evaluating and Improving Search Relevance in Two-sided Marketplaces with Human-Aligned Multimodal LLMs](https://arxiv.org/abs/2612.22527) | 本文提出了一套已在Etsy生产环境部署的端到端系统，通过将多模态LLM标注器与专家相关性判断对齐，并将教师模型的语义知识蒸馏到低延迟三塔模型中，有效改进了双边市场电商搜索的相关性评估与在线检索过滤。 |
| [^8] | [From Structural Distances to Metric Learning: A Conceptual Review of Architectural Floor Plan Retrieval Methods](https://arxiv.org/abs/2612.22387) | 本文综述了2021年以来的15项建筑平面图检索研究，将其归纳为结构距离、工程化相似性、基于重建的学习和度量学习四种方法类别，并指出当前方法虽从数据学习相似性函数，但多由预定义的几何度量而非建筑学判断监督。 |
| [^9] | [When Does Structure Earn Its Cost? Graph Paths, Model-Guided Flat Search and the Judge in Multi-Hop Fact-Checking](https://arxiv.org/abs/2612.21944) | 该研究表明，在多跳事实核查中，在从文本提取的图上保留最佳证据链可将完整证据恢复率从14.6%大幅提升至88.5%，但这一结构收益依赖于熟悉的关系线索，并会随更强检索器的使用而明显缩减。 |
| [^10] | [Enhancing Transition Pattern Memorization and Generalization in Generative Recommendation](https://arxiv.org/abs/2612.21865) | 提出TMGRec框架，通过文本软token编码全局语义兴趣、以最近交互物品的SIDs作为条件前缀增强转移记忆，并引入协同检索增强生成模块CRAG，从而在生成式推荐中同时提升转移模式的记忆与泛化能力。 |
| [^11] | [MapSearchBench: Evaluating and Enhancing LLMs for Intelligent Map Search with Real-World User Interactions](https://arxiv.org/abs/2612.21859) | 该论文提出了MapSearchBench——首个基于大规模商业地图应用真实匿名用户交互构建的地图搜索基准，通过场景路由、意图识别、回复生成等分阶段任务以及多维评分与多裁判评估体系，系统评测并增强大语言模型在智能地图搜索中的能力。 |
| [^12] | [Retrieve, Read, or Reason? Dynamic Action Trajectory Optimization for Multimodal Document Understanding](https://arxiv.org/abs/2612.21852) | 提出了无需训练的ATOM框架，将多模态文档理解重新表述为动作轨迹优化问题，通过记忆中心的原子动作（检索、阅读、推理）和视觉-语义前瞻规划器，克服了长文档问答中的信息分散与局部检索失败传播问题。 |
| [^13] | [Personalized Visual Representation Alignment for Generative Multimodal Recommendation](https://arxiv.org/abs/2612.21787) | 该论文揭示了现有基于视觉-语言模型的多模态推荐方法中，通用视觉编码器无法捕捉个性化偏好、且视觉特征在 LLM 深层被低估而过度依赖文本描述这两大局限，并提出个性化视觉表征对齐方法来增强视觉特征对用户偏好的表达能力。 |
| [^14] | [Return of the Graph: Cost-Effective Large-k ANNS for Production Search and Recommendation](https://arxiv.org/abs/2612.21696) | RevANN通过将向量保留在DRAM、将邻接表打包进共享SSD页的设计，在大k值生产搜索与推荐场景下实现了比现有磁盘ANNS系统高4.8到10倍的性价比，并以少4到10倍的内存用量达到与内存HNSW相当的性能。 |
| [^15] | [HabitSim: Habit-Aware LLMs for User Simulation in Short-Video Recommendation](https://arxiv.org/abs/2612.21573) | 该论文提出HabitSim，一个基于经济学习惯形成理论的LLM用户模拟器，通过在训练目标中引入刻画跨会话消费持续性的替代奖励，实现短视频推荐场景下更符合真实习惯的用户行为模拟。 |
| [^16] | [A Framework for Legal-Intent-Aware Retrieval and Agentic Source Selection](https://arxiv.org/abs/2612.21490) | 该论文提出LIRAS框架，通过构建法律意图感知的结构化查询表示，结合意图聚焦的检索分支与意图引导的智能体后选择验证模块，显著提升了法律来源检索的准确性和来源选择质量。 |
| [^17] | [Latent Readouts for LLM-Based Recommendation](https://arxiv.org/abs/2612.21451) | ReadRec 通过在历史提示中附加轻量级可学习读出单元并与标题解码器联合训练，以仅 6,144 个参数的极小开销显著提升了基于大语言模型的推荐精度，同时将在线吞吐量提高至基线方法的 2.65 倍以上。 |
| [^18] | [Unsupervised Copy-Transform Rule Mining for the Voynich Manuscript: Quantitative Comparison with Natural-Language Baselines](https://arxiv.org/abs/2612.21159) | 该论文提出一种无监督的复制-转换规则挖掘方法，通过定量比较发现伏尼契手稿中词内编辑复制的比例远超自然语言文本，而与Naibbe密码等密码体系特征更为相似。 |
| [^19] | [Evaluating AI Assistants for Scientific Computing with Archi](https://arxiv.org/abs/2612.21129) | 该论文推出开源框架Archi，在CERN CMS实验和MIT SubMIT分析设施三个真实部署场景中，通过统一知识库、五种检索接口和基于真实用户问题的逐条事实评分方法，系统量化评估了科学计算运维AI智能体的准确性与成本。 |
| [^20] | [Audio Event Retrieval using Latent Sparse Terms](https://arxiv.org/abs/2612.20996) | 本文提出一种事后方法，利用稀疏自编码器从冻结的音频-文本编码器中提取潜在稀疏词表，使音频事件检索能够使用标准BM25倒排索引实现，并通过自动字幕扩展与对比相关性损失微调，在三个基准上超越稠密检索骨干模型。 |
| [^21] | [Curriculum-Aligned Formal Program Specification Using a Locally Fine-Tuned Small Language Model: Benchmark Evaluation and Student Perceptions](https://arxiv.org/abs/2612.20965) | 本研究通过对小型Gemma 2 2B模型进行本地LoRA微调，使其生成符合课程要求的形式化程序规范（输入、输出、前置与后置条件），并在消费级硬件上部署验证了技术效果与学生对该学习支持的积极认知。 |
| [^22] | [CRAFT: Correcting Credit Misattribution through Structure-Guided Reallocation for Feature Selection in Recommender Systems](https://arxiv.org/abs/2612.20940) | CRAFT是一个结构感知的推荐系统特征选择框架，通过显式建模并以可微分方式参数化特征间依赖关系来纠正贡献度错误归属，从而克服早期分数锁定现象和高度相关特征间的结构性冗余问题。 |
| [^23] | [TopoSID: Topological Pairwise Alignment for Semantic ID in Generative Recommendation](https://arxiv.org/abs/2612.20909) | TopoSID通过构建交互图与属性图并定义无需参数的多阶拓扑相似度分数，将物品间的成对关系拓扑显式注入语义ID的量化过程，从而提升生成式推荐的性能并避免联合训练图网络的冲突与扩展性问题。 |
| [^24] | [Retrieval-Optimal is not Knowledge-Optimal: Disentangled Agentic Search with Confidence Shaping](https://arxiv.org/abs/2612.20834) | 该论文发现检索最优与知识最优目标存在本质冲突，提出通过解耦子查询生成与知识条件推理并结合置信度塑形的方法，使智能体搜索能针对特定检索器优化查询策略，同时保持答案扎根于检索证据而非模型参数知识。 |
| [^25] | [Does a Class Weight Pay? A Matched-Twin Audit of Weighted Configurations in Boosted One-vs-Rest Top-$K$ Ranking](https://arxiv.org/abs/2612.20772) | 该论文通过预先注册的“匹配孪生”审计方法，在多种配置和五个子样本上系统比较了Boosting一对多Top-K排序器中加权与无权重版本的表现，发现类别权重在全部八个测试设置中均被舍弃，无权重孪生版本的中位MAP@7领先0.0102至0.0234，表明在这一场景下类别权重并不划算。 |
| [^26] | [Keep Defeating Defaults? An Update to a Worrying Analysis of Reproducibility and Progress in Recommender Systems](https://arxiv.org/abs/2612.20728) | 本文通过复现七篇顶级会议推荐系统论文，并创新性地采用“已发表结果—原始源代码结果—经验证移植实现”的三方比较方法，重新审视了五年前关于推荐系统可复现性差、新模型仅靠击败薄弱基线而宣称进展的担忧是否依然存在。 |
| [^27] | [Purpose-Aware Product Ranking via LLM-Annotated Aspect Ratings: A User-Centric Evaluation](https://arxiv.org/abs/2612.20691) | 提出了AspectRank框架，利用大语言模型自动标注用户评论的六种用途类别并生成用途感知的产品评分，使产品排序能够超越传统聚合星级评分，更好地满足不同使用场景下用户的多样化需求。 |
| [^28] | [Policy-Gated Verifiable Inference for GraphRAG](https://arxiv.org/abs/2612.20492) | 该论文提出一种GraphRAG架构，将每个响应与经数字签名、包含检索状态与策略引擎三元治理决策的可验证推理回执绑定，并提交至只追加的Merkle日志，使第三方审计者仅凭公钥即可验证响应的检索溯源与完整性。 |
| [^29] | [Degradis: A Severity-Controlled Corruption-Robustness Benchmark for Visual Document Retrieval](https://arxiv.org/abs/2612.20428) | Degradis是首个经过OCR校准的视觉文档检索损坏鲁棒性基准，通过对13,551页文档施加12种损坏类型和四个严重程度级别，揭示了检索性能损失与OCR字符错误率密切相关，且视觉检索模型的行为更像“读者”而非“旁观者”。 |
| [^30] | [What Does an AI Visibility Score Measure? Separating the Brand from the Noise in GEO](https://arxiv.org/abs/2612.20318) | 该研究通过预先固定分析方案的实验发现，AI可见度分数的变异中约51.4%来自品牌本身、29.6%来自品牌与具体问题的匹配度、仅3.0%来自测量日期，表明分数主要反映品牌的真实信号而非追踪器的测量噪声。 |
| [^31] | [Let the Request Read the Memory: Affordable Joint Computation for Implicit Memory Retrieval](https://arxiv.org/abs/2612.20088) | 该论文提出了ImpliMem隐式记忆检索基准与ImpliRead方法，让请求以列表读取加联合读取两次轻量操作来查阅预先写好的逐层KV记忆状态，从而以低成本实现能捕捉隐含关联的联合记忆检索。 |
| [^32] | [HighSchoolBench: Is Your Multimodal LLM Smarter Than a High Schooler?](https://arxiv.org/abs/2612.20086) | 提出了包含9,856道来自真实高中评估与竞赛、覆盖11个学科并完整保留图表公式等多模态内容的基准HighSchoolBench，评估发现推理模型虽在选择题上领先，但开放式和基于图像的题目仍是当前模型的难点。 |
| [^33] | [Casual Queries, Formal Documents: Register Mismatch and Query-Centred Hubs in Dense Retrieval](https://arxiv.org/abs/2612.20045) | 该论文首次系统量化了稠密检索中的语域错配现象：口语化查询检索语言模型生成的正式文档时，在44个数据集-模型组合中的40个出现性能下降，且结果过度集中于靠近查询中心而非语料库中心的“枢纽”文档，揭示了当前嵌入模型对语域差异的敏感性。 |
| [^34] | [HAB: Benchmarking Hardware-Grounded Arduino Code Generation from Natural Language](https://arxiv.org/abs/2612.20014) | 该论文提出了HAB基准（434个带硬件标注的真实Arduino项目）和六阶段HAB-REF参考流水线，系统评估了大语言模型将自然语言意图落地为符合真实硬件约束的可编译Arduino代码的能力，发现最佳模型编译率约80%且性能随难度增加而下降。 |
| [^35] | [CHIEF: Cost-Efficient Hybrid Text-to-Query Execution-in-the-loop Framework over EHR Tables and Clinical Notes](https://arxiv.org/abs/2612.20006) | 提出了CHIEF框架，通过路由器辅助的执行循环智能体将SQL查询与文本检索统一整合，实现对电子健康记录表格与临床文本的混合查询，并在新基准MIMIC-XQ上显著超越了BlendSQL等现有方法。 |
| [^36] | [QoSkill: Unifying Skill Selection and Execution for QoS-Aware LLM Agents](https://arxiv.org/abs/2612.19887) | 提出QoSkill架构，通过可更新的使用绑定将技能选择与执行统一起来，在选择技能时联合考虑任务需求、使用条件与阅读成本，从而实现QoS感知、高质量且资源高效的LLM智能体任务完成。 |
| [^37] | [Lim-PO: Replacing Reinforcement Learning with Fine-Tuning for Generative Recommendation](https://arxiv.org/abs/2612.19841) | 论文证明对于包括GRPO在内的一系列强化学习算法，有监督微调可以在无思考生成式推荐器中以更低成本完全复现其效果，据此提出Lim-PO方法，在训练性能和效率上均取得显著提升。 |
| [^38] | [Similar but Not Asserted: RELEVER, a Benchmark for Relation Evidence Retrieval](https://arxiv.org/abs/2612.19826) | 本文提出大规模关系证据检索基准RELEVER，要求系统识别明确断言实体间关系事实的段落而非仅表面相似的内容，评估发现现有最佳检索器性能也严重受限（Precision@R仅0.245），且通用检索排行榜无法预测该任务表现。 |
| [^39] | [Near-Miss Context Contamination and Language-Asymmetric Evidence Arbitration in LLMs](https://arxiv.org/abs/2612.19806) | 本文揭示了大语言模型在检索增强生成中的两类生成器端失败：真实但无关的“近似命中”上下文会在无直接矛盾时引发干扰项采纳，而当英语与当地语言证据冲突时，模型的语言偏好依赖于其所属模型家族。 |
| [^40] | [FacetRec: Composing Preference Facets for Sequential Recommendation](https://arxiv.org/abs/2612.19766) | FacetRec 从用户历史交互中提取互补的偏好切面，并通过 log-sum-exp 组合让每个候选物品从匹配的切面获取支持，在多个数据集上实现最先进的序列推荐性能（Hit@20 最高提升 17.93%）。 |
| [^41] | [Do Neural Retrievers Struggle with Morphological Mismatch in Indonesian?](https://arxiv.org/abs/2612.19664) | 该研究在印尼语检索基准上评估十四种现成检索方案，发现神经检索器并不会因查询与文档之间的形态失配（同一词根的不同形式）而显著降低性能，从而挑战了“形态丰富的语言需要构建专用检索模型”的常见假设。 |
| [^42] | [SAFIB: Spectral Adaptive Fusion with Information Bottleneck for Incomplete Multimodal Recommendation](https://arxiv.org/abs/2612.19560) | 提出SAFIB框架，将多模态表示分解为模态级频谱带并通过频域信息瓶颈正则化进行自适应融合，有效应对不完整模态场景下的语义错位与跨模态噪声问题。 |
| [^43] | [On the Similarity of Occupations](https://arxiv.org/abs/2612.19405) | 本文提出了一种结合词汇相似性与语义相似性这两类互补度量的职业相似性衡量方法，能够稳健地判断两个职业表述是否指代密切相关的职业。 |
| [^44] | [1STAR: Narrative Story Structuring for Operator-Centric Interactive Video Event Retrieval System](https://arxiv.org/abs/2612.19079) | 1STAR系统通过将OCR和ASR文本结构化为叙事故事单元（片头、主体、插播、片尾），并用单一长上下文嵌入索引取代多编码器排名融合，自动化了交互式视频检索中的操作摩擦，将R@50从86.5%提升至94.0%，同时保留操作员的控制权。 |
| [^45] | [PoliRAG-Bench: A Multi-Domain Benchmark for Citation-Aware Retrieval-Augmented Generation in Polish](https://arxiv.org/abs/2612.19069) | 提出了波兰语多领域引用感知RAG评估基准PoliRAG-Bench，结合规则与LLM-as-a-Judge双轨评估机制，并揭示模型规模并不能预测RAG性能。 |
| [^46] | [One Model, Two Query Worlds: Unifying Keyword and Natural-Language Query Understanding at NetEase Cloud Music](https://arxiv.org/abs/2612.16518) | 网易云音乐提出OneModel——一个自研的40亿参数生成模型，通过音乐领域持续预训练、验证式查询扩展合成和门控消费先验检索，在统一架构下同时实现关键词查询解析与自然语言语义扩展，解决了信号不对称、跨源差异及语义与检索效用错位三大挑战。 |
| [^47] | [LTV-GPT: A Generative Framework for Any-Horizon Customer Lifetime Value Prediction](https://arxiv.org/abs/2612.11153) | 该论文提出LTV-GPT生成式框架，通过显式建模每日价值轨迹并解决价值离散化损失、曝光偏差及逐点目标函数等三大挑战，实现用单个模型预测任意时间跨度的客户生命周期价值。 |
| [^48] | [Efficient yet Effective: Visual Document Retrieval via Plug-and-Play Reconstructive Late Interaction](https://arxiv.org/abs/2612.10866) | 提出ReLI框架，一种面向冻结多向量视觉文档检索模型的即插即用方法，用稀疏页面-令牌代码替代密集语料库嵌入，并在MaxSim评分前对代码进行解码重构，在显著降低存储与计算成本的同时持续提升检索排序精度。 |
| [^49] | [Learning Semantic and Co-engagement Aware Embedding for Item-to-Item Recommendation](https://arxiv.org/abs/2612.10396) | 该论文提出一种基于多模态大语言模型的多任务学习嵌入方法，通过批内对比学习与物品对共参与推理相结合，使物品嵌入同时感知语义内容与用户行为协同信号，从而提升物品对物品推荐的效果。 |
| [^50] | [Learning Path Recommendation via Self-Corrective Discrete Diffusion with Pedagogically Aware Guidance](https://arxiv.org/abs/2612.10336) | 该论文提出LPR-Diff，一种将学习路径推荐表述为序列填充问题的自纠错离散扩散框架，通过教学结构感知训练与引导采样实现灵活的生成顺序和早期决策修正，从而生成教学上更合理的学习路径。 |
| [^51] | [Diagnosing Cross-Domain Gains in LLM-Enhanced Sequential Recommendation](https://arxiv.org/abs/2612.09812) | 本文提出一个诊断框架，发现LLM增强序列推荐的性能提升主要来自LLM语义嵌入（尤其在长尾物品上），而跨域迁移带来的额外增益较小且不稳定，在多重比较校正后用户匹配与源域语义对应均无显著效应。 |
| [^52] | [Towards High-Performance Multimodal Discovery: Evaluating Retrieval Efficacy and Operational Scalability in Digital Libraries](https://arxiv.org/abs/2611.17726) | 该论文提出将数字图书馆页面（同时涵盖文本与图像）转换为数值向量以克服传统倒排索引对视觉语义的“盲区”，并系统评估了这种多模态检索方法的检索效能与运行可扩展性。 |
| [^53] | [Lightfoot: Graph Retrieval-Augmented Generation with Exact, Model-Free Document Deletion](https://arxiv.org/abs/2611.11010) | Lightfoot 是一种图检索增强生成系统，它将图中的每个实体、链接、事实和同义词边都定义为逐段落提取结果的确定性函数，从而实现无需语言模型调用的检索以及作为数据库事务的精确文档删除（在 11,402 段语料库上删除 10% 仅需 14 秒且结果与全新索引完全一致），解决了现有 GraphRAG 系统的模型调用成本和文档删除不精确问题。 |
| [^54] | [Web Scale on a Budget: Tail-Aware Retrieval Evaluation](https://arxiv.org/abs/2610.17986) | 该论文提出与图库规模无关的“每查询检索难度”指标，证明检索评估服从缩放定律，只需小规模随机采样即可在任意图库规模下估计检索性能，从而避免了为1亿张干扰图像建立完整索引所需的巨大计算与存储开销。 |
| [^55] | [Understanding ChatGPT Citations: Evidence from Production Web Search Across Model Generations](https://arxiv.org/abs/2610.15382) | 本研究首次在生产环境下系统观察了ChatGPT Web从查询重写、网页检索到引用选择的完整内部过程，揭示了不同模型代际间的检索行为差异，并发现检索频率、排名和查询重叠度是决定网页是否被引用的关键因素。 |
| [^56] | [ASIRF: An Agentic Framework for Context-Dependent Sensitive Information Redaction](https://arxiv.org/abs/2609.29191) | 该论文提出ASIRF智能体框架，通过在推理时从知识库检索领域特定的敏感信息定义，无需重新训练即可适应新领域进行敏感信息脱敏，在85%的模型-领域组合中召回率超越了OpenAI隐私过滤器。 |
| [^57] | [LSREP: A Longitudinal State-Replay Protocol for Evaluating Conversational Memory, with ICE v2 as an Audited Local-First Architecture](https://arxiv.org/abs/2609.16730) | 该论文提出了LSREP纵向评估协议来研究对话记忆的动态演化，并以本地优先记忆中间件ICE v2为案例，证明其在质量与向量RAG相当的同时显著减少检索片段并揭示基线在高密度场景下的灾难性失败。 |
| [^58] | [FROG: Efficient Range-Filtering Approximate Nearest Neighbor Search on GPUs](https://arxiv.org/abs/2608.16491) | FROG提出了一种面向GPU的全局感知顶点中心索引设计，通过优化邻居候选组织来显著提升范围过滤近似最近邻搜索的效率。 |
| [^59] | [Towards Efficient Reasoning in LLM-Based Recommender Systems via Model Merging](https://arxiv.org/abs/2608.10447) | 本文提出了首个基于模型融合的框架，通过将慢思考与快思考推荐模型合并，以无训练方式在共享参数空间中平衡推荐准确率与推理简洁性，从而降低推理成本。 |
| [^60] | [SciSchema.org: A Multidisciplinary Collection of Schemas for Structured Scientific Process Descriptions](https://arxiv.org/abs/2607.27955) | 本文提出SciSchema.org，一个包含16个专家标注的多学科模式集合，通过大语言模型与领域专家协作的人机回路模式挖掘工作流构建，用于将分散在文献中的科学过程细节结构化，以支持比较、可重复性、重用和自动化。 |
| [^61] | [DynaKRAG: A Unified Framework for Learnable Evidence Control in Multi-Hop Retrieval-Augmented Generation](https://arxiv.org/abs/2607.06507) | DynaKRAG提出了一个统一框架，通过学习状态条件策略动态控制证据获取与答案生成，显著提升了多跳RAG的效率与准确性。 |
| [^62] | [Recommendation as Generation: Unifying Personalized Video Generation and Recommendation at Industrial Scale](https://arxiv.org/abs/2606.25496) | 提出了推荐即生成新范式，通过共享语义ID将视频表示解耦为内容语义与风格语义，并借助视频生成代理按需生成与用户兴趣精准对齐的个性化视频。 |
| [^63] | [HoloRec: Holistic Encoding and Interleaved Reasoning for Generative Recommendation](https://arxiv.org/abs/2606.15331) | HoloRec 提出了一种内生式思维链生成式推荐机制，通过多粒度嵌套残差量化构建层次化语义编码矩阵并统一表征、推理与生成，同时支持快速预测的非思考模式与交错推理的思考模式。 |
| [^64] | [VERDI: Single-Call Confidence Estimation for Verification-Based LLM Judges via Decomposed Inference](https://arxiv.org/abs/2605.11334) | VERDI无需额外推理调用，通过将验证式评估分解为子检查并从推理轨迹中提取三个结构性信号，实现了对LLM裁判判定结果的可靠单次调用置信度估计，解决了词元对数概率不可用或饱和的问题。 |
| [^65] | [A Comprehensive Survey on Agent Skills: Taxonomy, Techniques, and Applications](https://arxiv.org/abs/2605.07358) | 该综述提出将“智能体技能”定义为在任务约束下协调工具、记忆与运行时上下文的可复用程序化构件，系统梳理了其分类体系、关键技术与实际应用，以解决LLM智能体在真实世界部署中从零推理带来的低效、易错和难维护问题。 |
| [^66] | [OpenSanctions Pairs: Large-Scale Entity Matching with LLMs](https://arxiv.org/abs/2603.11051) | 本文发布了首个大规模制裁数据实体匹配基准，并证明GPT-4o等大型语言模型显著优于传统规则方法。 |
| [^67] | [KG20C: A Curated Scholarly Knowledge Graph Benchmark for Link Prediction](https://arxiv.org/abs/2512.21799) | 本文提出了KG20C，一个从微软学术图谱构建的面向链接预测的精选学术知识图谱基准，具有挑战性且尚未饱和，可作为学术知识图谱研究的可复现资源。 |
| [^68] | [CLIP-PING: Lightweight CLIP Models with Proximus Intrinsic Neighbors Guidance for Resource-Constrained Vision-Language Systems](https://arxiv.org/abs/2412.03871) | 该论文提出CLIP-PING训练框架，通过自举预训练编码器提取的单模态特征并利用最近邻样本的内在引导来增强跨模态特征对齐，从而在降低GPU内存、计算成本和数据需求的同时提升轻量级视觉-语言模型的性能。 |
| [^69] | [Using bibliometrics to detect questionable authorship and affiliation practices and their impact on global research metrics: A case study of 14 universities](https://arxiv.org/abs/2407.18331) | 本研究通过文献计量学分析发现，14所发文量激增的大学存在第一作者署名率骤降、超高产作者与多机构署名论文激增等可疑署名行为，且这些行为同时推高了其顶级期刊发文和高被引论文比例，可能扭曲全球科研评价指标。 |

# 详细

[^1]: FiGen：面向短视频搜索中交互增强预排序的细粒度生成

    FiGen: Fine-Grained Generation for Interaction-Enhanced Pre-Ranking in Short-Video Search

    [https://arxiv.org/abs/2612.22932](https://arxiv.org/abs/2612.22932)

    提出FiGen框架，将跨塔对齐重构为条件生成任务，通过双向Q2V/V2Q生成器合成细粒度候选表示并结合目标感知交叉注意力，增强了短视频搜索预排序中查询条件下的细粒度匹配与交互能力。

    

    短视频搜索的预排序需要在严格的延迟约束下，对每个查询的数千个候选视频进行打分。主流的双塔架构虽然高效，但缺乏早期的跨侧交互，难以捕捉以查询为条件的匹配信号。现有的交互增强方法大多遵循判别式对齐范式，即将一个塔拟合到平均表示上，这削弱了细粒度监督，并掩盖了相关视频之间固有的语义多样性。我们提出FiGen，一种细粒度生成式对齐框架，将跨塔对齐重新表述为条件生成任务。FiGen采用双向的Q2V和V2Q生成器来合成具有层间语义和层内变化的细粒度候选级表示，并结合目标感知的交叉注意力来聚合最具信息量的生成语义以用于后期交互，从而注入丰富的跨……

    arXiv:2612.22932v1 Announce Type: new  Abstract: Short-video search pre-ranking must score thousands of candidate videos per query under strict latency constraints. The prevailing two-tower architecture, though efficient, lacks early cross-side interaction and struggles to capture query-conditioned matching signals. Existing interaction-enhanced methods mostly follow a discriminative alignment paradigm that fits one tower toward averaged representations, which weakens fine-grained supervision and obscures the inherent semantic diversity among relevant videos. We propose FiGen, a Fine-grained Generative alignment framework that reformulates cross-tower alignment as conditional generation. FiGen employs bidirectional Q2V and V2Q generators to synthesize fine-grained candidate-level representations with Inter-Level semantics and Intra-Level variations, together with target-aware cross-attention to aggregate the most informative generated semantics for late interaction, injecting rich cros
    
[^2]: 基于决策模型的 BlitzRank++：以更低成本实现高效重排序

    BlitzRank++ with Decision Models: Effective Reranking at Lower Cost

    [https://arxiv.org/abs/2612.22833](https://arxiv.org/abs/2612.22833)

    该论文提出将决策模型与增强的 BlitzRank++ 调度算法相结合，无需任务特定微调即可在仅约一半 API 成本下实现超越现有托管式商业重排序器的重排序效果。

    

    决策模型（如 Jev）会在显式答案选项上返回概率，使得检索到的候选文档可以通过相关性等级或直接选择的方式进行评判。我们证明这些模型无需任务特定的微调，即可作为有效且高效的重排序器开箱即用。在 TREC DL、BEIR、BRIGHT 和 Mr. TyDi 四个数据集上，所测试的最廉价决策模型 pplx-decider 在四基准平均 nDCG@10 指标上分别超过 Cohere Rerank 5 Pro 和 Voyage rerank-3（2026 年秋季的两个托管式逐点重排序器）1.8 分和 0.6 分，而其 API 成本仅为它们的 59% 和 52%。为实现这些结果，我们将决策重排序器与 BlitzRank++（我们对 BlitzRank 调度算法的增强版本）相结合，该算法自适应地选择候选子集，并利用分数差距和打破循环的边际机制来解决相互冲突的比较，同时保留接近的平局。我们的实验表明，决策模型通常能够取得更高的有效性……

    arXiv:2612.22833v1 Announce Type: new  Abstract: Decision models such as Jev return probabilities over explicit answer options, allowing retrieved candidates to be judged through relevance grades or direct choices. We show that these models are effective and efficient rerankers out of the box, without taskspecific fine-tuning. Across TREC DL, BEIR, BRIGHT, and Mr. TyDi, the cheapest tested decision model, pplx-decider, exceeds Cohere Rerank 5 Pro and Voyage rerank-3, two hosted pointwise rerankers from fall 2026, by 1.8 and 0.6 points in four-benchmark average nDCG@10, respectively, at only 59% and 52% of their API cost. To achieve these results, we pair decision rerankers with BlitzRank++, our enhanced version of the BlitzRank scheduling algorithm, which adaptively selects candidate subsets and uses score gaps and a cycle-breaking margin to resolve conflicting comparisons while preserving near ties. Our experiments indicate that decision models generally achieve higher effectiveness a
    
[^3]: TEMPO-P：面向视频中有序多模态事件检索的证据感知时序路径优化

    TEMPO-P: Evidence-Aware Temporal Path Optimization for Ordered Multimodal Event Retrieval in Video

    [https://arxiv.org/abs/2612.22770](https://arxiv.org/abs/2612.22770)

    提出TEMPO-P方法，在单一事件评分中融合视觉与分级OCR/ASR多模态证据，并利用线性复杂度的精确动态规划选出时序有序的紧凑路径，实现视频中按顺序的多模态事件检索并优化提交预算分配。

    

    有序多模态事件检索要求针对查询中的每个事件返回一个视频和一个关键帧，并按照事件被描述的顺序排列，其中每个事件可以由视觉内容、屏幕文字或语音来刻画。现有的时序对齐方法仅通过视觉相似度对事件进行评分，因此由字幕描述或口语短语定义的事件无法被表示；而且它们对每个事件单独进行候选对齐，导致一个检索效果较弱的事件就可能排除正确的视频。我们提出TEMPO-P，它将候选视频构建为跨事件和模态的并集，在单一事件评分中结合视觉证据与分级的OCR/ASR证据对每个关键帧打分，通过一个在候选关键帧数量上呈线性的精确动态规划选出时序有序的紧凑路径，并将有限的提交预算分配到最佳视频上。我们在胡志明市AI挑战赛的五个组织方查询以及六位标注者撰写的36个查询上进行了评估。

    arXiv:2612.22770v1 Announce Type: new  Abstract: Ordered multimodal event retrieval asks for one video and one keyframe per event of a query, in the order in which the events are described, where each event may be characterized by visual content, on-screen text or speech. Existing temporal alignment methods score events by visual similarity only, so an event defined by a caption or a spoken phrase cannot be represented, and they align per-event candidates, so one weakly retrieved event can discard the correct video. We propose TEMPO-P, which builds candidate videos as a union over events and modalities, scores every keyframe with visual and graded OCR/ASR evidence in a single event score, selects a temporally ordered, compact path by an exact dynamic program that is linear in the number of candidate keyframes, and distributes a limited submission budget over the best videos. We evaluate it on five organizer queries of the Ho Chi Minh City AI Challenge and on 36 queries written by six l
    
[^4]: 资源约束下面向已知条目搜索的自适应多模态视频检索

    Adaptive Multimodal Video Retrieval under Resource Constraints for Known-Item Search

    [https://arxiv.org/abs/2612.22728](https://arxiv.org/abs/2612.22728)

    该论文提出 HAMR 和 LMSDR 两种检索策略，通过共享多模态索引与可配置的硬件方案及 LLM 驱动的查询优化，在已知条目视频搜索任务中实现有效性与延迟的最佳权衡。

    

    交互式已知条目搜索旨在时间和硬件约束下找到确切的视频片段。仅依靠视觉检索可能会遗漏文本、语音和动作信息，而增加额外模型则会提高内存占用和延迟。我们提出了两种基于共享的视觉、字幕、OCR 和 ASR 索引的检索策略。硬件自适应多模态检索（HAMR）支持 CPU 和 GPU 两种配置，并可选配视觉-语言重排序模块。LLM 管理的稀疏-稠密检索（LMSDR）利用托管的语言模型来改写查询、选择检索通道并设置融合权重，同时仅保留一个本地稠密编码器。在胡志明市 AI Challenge 2026 的 TKIS、QA 和 TRAKE 查询上的离线评估显示了依赖任务的有效性-延迟权衡：CPU Lite 实现了 0.334 的合成 KIS MRR，优于 GPU 的 0.328，而重排序则以增加延迟为代价提升了经人工审核的 KIS 和 TRAKE 性能。我们的团队 MLIoT_GPUOverHeat 在资格赛中获得了 79.1/86 分的成绩。

    arXiv:2612.22728v1 Announce Type: new  Abstract: Interactive known-item search seeks an exact video moment under time and hardware constraints. Visual retrieval alone can miss text, speech, and actions, while additional models increase memory use and latency. We present two retrieval strategies over shared visual, caption, OCR, and ASR indexes. Hardware Adaptive Multimodal Retrieval (HAMR) supports CPU and GPU configurations with optional vision-language reranking. LLM Managed Sparse Dense Retrieval (LMSDR) uses a hosted language model to rewrite queries, select channels, and set fusion weights while retaining one local dense encoder. Offline evaluation on TKIS, QA, and TRAKE queries from the Ho Chi Minh City AI Challenge 2026 shows task-dependent effectiveness--latency trade-offs: CPU Lite achieves synthetic KIS MRR of 0.334 versus 0.328 for GPU, while reranking improves audited KIS and TRAKE at increased latency. Our team, MLIoT_GPUOverHeat, scored 79.1/86 points in the qualifying ro
    
[^5]: 基于邻域的协同过滤老虎机算法

    Neighborhood-Based Collaborative Filtering Bandits

    [https://arxiv.org/abs/2612.22584](https://arxiv.org/abs/2612.22584)

    该论文提出了一种基于邻域聚合的协同过滤老虎机算法，通过用户相似度对历史观察进行重加权来实现个性化预测，并引入全局信息以应对冷启动场景，实验表明其性能与最先进方法相当且概念更为直观。

    

    我们研究了一种新颖的基于邻域聚合的协同过滤老虎机算法。我们的方法从过去的交互中确定用户两两之间的相似度，并利用这些相似度来个性化调整适配后的（上下文）老虎机算法的预测。个性化是通过重新加权过去的观察结果来实现的，从而使聚合的信息向与相似用户的交互倾斜。然而，仅考虑相似用户是不够的，我们明确地引入了全局信息，以便在冷启动情况下也能取得良好的表现。在三个真实世界数据集以及不同场景下的实验表明，我们的算法与最先进方法相比具有竞争力，同时在概念上更加直观。

    arXiv:2612.22584v1 Announce Type: cross  Abstract: We investigate a novel collaborative filtering bandit algorithm using neighborhood-based aggregation. Our method determines pairwise user similarities from past interactions and uses them to personalize the predictions of an adapted (contextual) bandit algorithm. Personalization is achieved by reweighting past observations, thereby skewing the aggregated information towards interactions with similar users. Only taking into account similar users is not enough however and we explicitly incorporate global information to enable good performance in cold-start situations. Experiments on three real-world datasets and across different scenarios show that our algorithm performs competitive against state-of-the-art methods while being conceptually more intuitive.
    
[^6]: 查询树：一种用于审计生成式答案中品牌表现的测量理论

    Query Trees: A Measurement Theory for Auditing Brands in Generative Answers

    [https://arxiv.org/abs/2612.22548](https://arxiv.org/abs/2612.22548)

    该论文提出“查询树”这一层次化提问结构与配套测量理论，利用以重跑方差校准的容差判定哪些问法可视为等价，从而使生成式引擎答案中的品牌审计在各聚合层级上都可信可复现。

    

    如今对品牌的审计方式是向生成式引擎提问并统计答案中出现了哪些品牌名称，但此类审计缺乏一种结构来说明应当提出哪些问题、哪些问题可被视为同一问题，以及在何种聚合层级上得到的数字才是可信的。为此，我们提出了“查询树”：树顶为语义业务层级，其下为数据驱动的方面层级，叶节点则由可互换的表述分组构成，并配套相应的测量理论。不同表述通过其期望答案画像之间的距离进行比较；借助一个精确恒等式，该距离衡量了两个表述的答案之间的分歧相对于同一表述多次重跑所产生的分歧大多少，从而得到一个以重跑校准的容差。查询组是在每个受监控引擎上都处于该容差范围内的一组表述，由一个树节点承载。在一个组内，每个Lipschitz KPI的偏差都在容差之内，且每个足够清晰的优化……（原文摘要至此截断）

    arXiv:2612.22548v1 Announce Type: cross  Abstract: Brands are now audited by asking generative engines questions and counting which names the answers contain, but such audits lack a structure that says which questions to ask, which may be treated as the same question, and at which level of aggregation a number can be trusted. We propose the query tree for this purpose: semantic business levels at the top, data-driven facet levels below them, and groups of interchangeable phrasings at the leaves, together with its measurement theory. Phrasings are compared by the distance between their expected answer profiles; by an exact identity, this distance measures how much more two phrasings' answers disagree than reruns of one phrasing do, which yields a rerun-calibrated tolerance. A query group is a set of phrasings within this tolerance on every monitored engine, hosted by one tree node. Within a group every Lipschitz KPI agrees to within the tolerance and every sufficiently clear optimisatio
    
[^7]: 使用与人类对齐的多模态大语言模型评估和改进双边市场中的搜索相关性

    Evaluating and Improving Search Relevance in Two-sided Marketplaces with Human-Aligned Multimodal LLMs

    [https://arxiv.org/abs/2612.22527](https://arxiv.org/abs/2612.22527)

    本文提出了一套已在Etsy生产环境部署的端到端系统，通过将多模态LLM标注器与专家相关性判断对齐，并将教师模型的语义知识蒸馏到低延迟三塔模型中，有效改进了双边市场电商搜索的相关性评估与在线检索过滤。

    

    在大型电商市场中，仅靠用户参与度信号难以优化搜索相关性：点击和购买数据稀疏、延迟且偏向热门或高曝光的商品，而语义相关性往往是主观的且具有多模态特性。我们提出了一套端到端、已在生产环境部署的系统，使用与人类对齐的多模态大语言模型（LLM）来改进Etsy双边市场的搜索相关性。我们首先通过精选示例、基于推理的提示和自洽推断，将LLM标注器与专家相关性判断对齐，从而在主观领域实现可扩展的相关性标注。然后，我们在LLM标注的数据上训练一个多模态离线教师模型，并将其语义知识蒸馏到一个低延迟的三塔学生模型中，用于在线检索阶段的过滤。在离线实验中，多模态信号和推理监督持续提升了相关性分类的效果。

    arXiv:2612.22527v1 Announce Type: cross  Abstract: Search relevance in large e-commerce marketplaces is difficult to optimize using engagement signals alone: clicks and purchases are sparse, delayed, and biased toward popular or highly exposed items, while semantic relevance is often subjective and multimodal. We present an end-to-end, production-deployed system for improving search relevance in Etsy's two-sided marketplace using human-aligned multimodal large language models (LLMs). We first align an LLM annotator to expert relevance judgments with curated examples, reasoning-based prompting, and self-consistent inference, enabling scalable relevance labeling in a subjective domain. We then train a multimodal offline teacher on LLM-annotated data and distill its semantic knowledge into a low-latency three-tower student model for online retrieval-stage filtering. Across offline experiments, multimodal signals and rationale supervision consistently improve relevance classification, with
    
[^8]: 从结构距离到度量学习：建筑平面图检索方法的概念性综述

    From Structural Distances to Metric Learning: A Conceptual Review of Architectural Floor Plan Retrieval Methods

    [https://arxiv.org/abs/2612.22387](https://arxiv.org/abs/2612.22387)

    本文综述了2021年以来的15项建筑平面图检索研究，将其归纳为结构距离、工程化相似性、基于重建的学习和度量学习四种方法类别，并指出当前方法虽从数据学习相似性函数，但多由预定义的几何度量而非建筑学判断监督。

    

    建筑平面图相似性支持一项重要的建筑学任务：寻找相关先例，为新兴的AI辅助设计、比较与改编工作流程提供参考。然而，建筑相似性在计算上难以定义，因为平面图可能在形状、空间组织、功能或其他设计品质方面彼此相似。本文综述了平面图检索的最新方法，并考察了这些不同的相似性概念是如何被表示、学习和评估的。基于2021年以来发表的15项研究，我们区分出四种方法论类别：结构距离、工程化相似性、基于重建的学习和度量学习。我们进一步考察了这些方法中检索质量的评估方式。综述表明，虽然近期方法从数据中学习相似性函数，但它们通常由预定义的几何度量而非建筑学判断来监督。

    arXiv:2612.22387v1 Announce Type: cross  Abstract: Floor plan similarity supports an important architectural task: finding relevant precedents that can inform emerging, AI-assisted workflows for design, comparison, and adaptation. Yet architectural similarity is difficult to define computationally, because plans may resemble one another in shape, spatial organization, function, or other design qualities. This paper reviews recent approaches to floor plan retrieval and examines how these different notions of similarity are represented, learned, and evaluated. Based on 15 studies published since 2021, we distinguish four methodological groups: structural distances, engineered similarity, reconstruction-based learning, and metric learning. We further examine how retrieval quality is assessed across these approaches. The review shows that while recent methods learn similarity functions from data, they are commonly supervised by predefined geometric measures rather than architectural judgem
    
[^9]: 何时结构才值得付出代价？多跳事实核查中的图路径、模型引导的平面搜索与裁决者

    When Does Structure Earn Its Cost? Graph Paths, Model-Guided Flat Search and the Judge in Multi-Hop Fact-Checking

    [https://arxiv.org/abs/2612.21944](https://arxiv.org/abs/2612.21944)

    该研究表明，在多跳事实核查中，在从文本提取的图上保留最佳证据链可将完整证据恢复率从14.6%大幅提升至88.5%，但这一结构收益依赖于熟悉的关系线索，并会随更强检索器的使用而明显缩减。

    

    事实核查系统可以检索到某个断言所需的每一段文本，但在对段落逐个独立排序时仍可能丢弃作为“桥梁”的关键段落。我们在相同的四十个候选段落中选取八个段落时，比较了独立排序与链条保留两种策略。在三个各含1,000段文本的保留测试虚构世界上，在从文本提取的图中保留最佳路径，可将完整的多跳证据恢复率从14.6%提升到88.5%。当三个固定改写移除了熟悉的关系线索后，恢复率降至57.3%。在需要三到四个维基百科页面的400条HoVer断言上，不含别名消解的名称图与模型引导的平面搜索分别为84.0%和83.5%的断言提名了完整证据。使用MiniLM时，链条保留使图方法的恢复率从40.5%提升到49.2%，使模型引导搜索的恢复率从40.2%提升到72.2%。用BGE替换MiniLM进行最终选择后，引导搜索的链条保留增益从32.0个百分点降至16.5个百分点，并且对于t……

    arXiv:2612.21944v1 Announce Type: cross  Abstract: A fact-checker can retrieve every passage needed for a claim and still discard a bridge when ranking passages individually. We compare independent ranking and chain reservation when selecting eight passages from the same forty candidates. On three held-out fictional worlds of 1,000 passages each, reserving the best path in a graph extracted from text raises complete multi-hop evidence recovery from 14.6% to 88.5%. Recovery falls to 57.3% when three fixed rewrites remove familiar relation cues. On 400 HoVer claims requiring three or four Wikipedia pages, a name graph without alias resolution and model-guided flat search nominate complete evidence for 84.0% and 83.5% of claims respectively. With MiniLM, reservation raises recovery from 40.5% to 49.2% for the graph and from 40.2% to 72.2% for model-guided search. Replacing MiniLM with BGE for final selection reduces the reservation gain for guided search from 32.0 to 16.5 points and for t
    
[^10]: 增强生成式推荐中的转移模式记忆与泛化能力

    Enhancing Transition Pattern Memorization and Generalization in Generative Recommendation

    [https://arxiv.org/abs/2612.21865](https://arxiv.org/abs/2612.21865)

    提出TMGRec框架，通过文本软token编码全局语义兴趣、以最近交互物品的SIDs作为条件前缀增强转移记忆，并引入协同检索增强生成模块CRAG，从而在生成式推荐中同时提升转移模式的记忆与泛化能力。

    

    基于语义ID（SIDs）的自回归生成式推荐（AGR）通过共享token促进知识共享与泛化，但由于物品区分度较弱，可能阻碍对转移模式的记忆。与此同时，大多数推荐都涉及未见过的转移，而模型对这类转移的预测准确性远低于已见过的转移，因此泛化能力对整体性能至关重要。为此，我们提出TMGRec，由TMGRec-B和一个协同检索增强生成模块CRAG组成。在TMGRec-B中，我们使用文本软token对用户历史进行编码，并通过基于查询的聚合和语义对比学习，将其浓缩为一个可泛化的全局语义兴趣。在该兴趣的引导下，解码器以最近交互物品的SIDs作为条件前缀来建模局部协同转移，从而增强记忆能力。此外，CRAG将每个训练样本的语义兴趣、目标……（摘要原文在此处截断）

    arXiv:2612.21865v1 Announce Type: new  Abstract: Autoregressive generative recommendation (AGR) based on semantic IDs (SIDs) promotes knowledge sharing and generalization via shared tokens but may hinder transition pattern memorization due to weaker item distinctions. Meanwhile, most recommendations involve unseen transitions, which models predict far less accurately than seen ones, making generalization crucial to overall performance. To this end, we propose TMGRec, comprising TMGRec-B and a collaborative retrieval-augmented generation module CRAG. In TMGRec-B, we encode user histories with textual soft tokens and condense them into a generalizable global semantic interest driven by query-based aggregation and semantic contrastive learning. Guided by this interest, the decoder models local collaborative transitions using the SIDs of recently interacted items as its conditional prefix to enhance memorization. Furthermore, CRAG organizes each training sample's semantic interest, target 
    
[^11]: MapSearchBench：基于真实用户交互评估与增强大语言模型的智能地图搜索能力

    MapSearchBench: Evaluating and Enhancing LLMs for Intelligent Map Search with Real-World User Interactions

    [https://arxiv.org/abs/2612.21859](https://arxiv.org/abs/2612.21859)

    该论文提出了MapSearchBench——首个基于大规模商业地图应用真实匿名用户交互构建的地图搜索基准，通过场景路由、意图识别、回复生成等分阶段任务以及多维评分与多裁判评估体系，系统评测并增强大语言模型在智能地图搜索中的能力。

    

    在线地图搜索正在从关键词检索向对话式与智能体式交互演进，用户可以用自然语言表达空间约束、本地服务需求以及多步骤规划意图。现有的地理空间和本地搜索基准无法完整覆盖这一流程，该流程涉及查询路由、意图理解、基于证据的回复生成以及端到端的系统行为。我们提出了MapSearchBench，这是一个基于大规模商业地图应用收集的匿名用户交互构建的真实世界基准。它通过分阶段的地图搜索任务来评估大语言模型，包括场景路由、宏观与微观意图识别、受控回复生成以及端到端回复质量。MapSearchBench将基于准确率的指标与五维回复评分、多裁判评估以及受控成对比较相结合。在17个模型和4个完整系统上的实验表明……

    arXiv:2612.21859v1 Announce Type: new  Abstract: Online map search is moving beyond keyword retrieval toward conversational and agentic interaction, where users express spatial constraints, local-service needs, and multi-step planning intents in natural language. Existing geospatial and local-search benchmarks do not fully capture this pipeline, which involves query routing, intent understanding, evidence-grounded response generation, and end-to-end system behavior. We introduce MapSearchBench, a real-world benchmark built from anonymized user interactions collected from a large-scale commercial map application. It evaluates LLMs across staged map-search tasks, including scene routing, macro and micro intent recognition, controlled response generation, and end-to-end response quality. MapSearchBench combines accuracy-based metrics with five-dimensional response scoring, multi-judge evaluation, and controlled pairwise comparison. Experiments across 17 models and 4 complete systems show 
    
[^12]: 检索、阅读还是推理？面向多模态文档理解的动态动作轨迹优化

    Retrieve, Read, or Reason? Dynamic Action Trajectory Optimization for Multimodal Document Understanding

    [https://arxiv.org/abs/2612.21852](https://arxiv.org/abs/2612.21852)

    提出了无需训练的ATOM框架，将多模态文档理解重新表述为动作轨迹优化问题，通过记忆中心的原子动作（检索、阅读、推理）和视觉-语义前瞻规划器，克服了长文档问答中的信息分散与局部检索失败传播问题。

    

    多模态文档理解（MDU）要求在文本密集、布局复杂且长达数百页的文档中为答案提供依据。当前的方法，从一次性检索到迭代式RAG，都难以在这一庞大的信息空间中进行有效导航，常常陷入“路径长度悖论”：为弥合语义鸿沟而扩展跨模态推理链，反而会导致信息分散以及局部检索失败的传播。为解决这一问题，我们提出了ATOM，一个无需训练的推理时轨迹规划框架，它将多模态文档理解重新表述为一个动作轨迹优化问题。为应对信息分散问题，ATOM引入了三种以记忆为中心的原子动作（检索、阅读、推理），将分散的证据凝聚为持久的统一记忆。为缓解误传导问题，我们设计了视觉-语义前瞻规划器（VSLP）。通过在潜在信念空间中模拟未来步骤，VSLP……

    arXiv:2612.21852v1 Announce Type: new  Abstract: Multimodal Document Understanding (MDU) requires grounding answers in documents spanning hundreds of pages with dense text and complex layouts. Current approaches, ranging from one-shot retrieval to iterative RAG, struggle to navigate this massive information space, often falling into a Paradox of Path Length: extending cross-modal reasoning chains to bridge semantic gaps leads to information dispersion and the propagation of local retrieval failures. To address this, we propose ATOM, a training-free framework for inference-time trajectory planning that reformulates MDU as an action trajectory optimization problem. To tackle information dispersion, ATOM introduces three Memory-Centric Atomic Actions (Retrieve, Read, Reason) that crystallize scattered evidence into a persistent unified memory. To mitigate propagated misguidance, we design a Visual-Semantic Lookahead Planner (VSLP). By simulating future steps in a latent belief space, VSLP
    
[^13]: 面向生成式多模态推荐的个性化视觉表征对齐

    Personalized Visual Representation Alignment for Generative Multimodal Recommendation

    [https://arxiv.org/abs/2612.21787](https://arxiv.org/abs/2612.21787)

    该论文揭示了现有基于视觉-语言模型的多模态推荐方法中，通用视觉编码器无法捕捉个性化偏好、且视觉特征在 LLM 深层被低估而过度依赖文本描述这两大局限，并提出个性化视觉表征对齐方法来增强视觉特征对用户偏好的表达能力。

    

    随着用于多模态理解的视觉-语言模型的发展，推荐系统越来越多地利用它们来处理用户交互物品的异构数据源以完成推荐任务。通过在用户交互数据上对 VLM 进行微调，先前的工作使这些模型能够适应用户偏好，从而实现个性化的多模态推荐。然而，尽管取得了这些进展，我们发现了两个关键局限：1）视觉编码器（例如 CLIP）直接提取的视觉特征不足以捕捉个性化的用户偏好，因为此类编码器通常是为通用视觉感知而训练的，而非针对用户特定偏好；2）现有的基于 VLM 的方法在 LLM 的后续层中往往未能充分利用用户交互物品的视觉特征，而是依赖文本描述进行推荐——这是一种意外的偏差，削弱了视觉特征的贡献。为了（摘要内容在此处被截断）

    arXiv:2612.21787v1 Announce Type: cross  Abstract: With the development of Vision-Language Models (VLMs) for multimodal understanding, recommender systems have increasingly leveraged them to process heterogeneous sources of user-interacted items for recommendation. By fine-tuning VLMs on user interaction data, prior works have adapted these models to capture user preferences, enabling personalized multimodal recommendation. Despite these advances, however, we identify two key limitations: 1) the visual features directly extracted by vision encoders (e.g., CLIP) are insufficient for capturing personalized user preferences, as such encoders are generally trained for generic visual perception rather than capturing user-specific preferences; and 2) existing VLM-based methods often underutilize visual features of user-interacted items in later LLM layers, relying instead on textual descriptions for recommendation -- an unexpected bias that diminishes the contribution of visual features. To 
    
[^14]: 图的回归：面向生产搜索与推荐的高性价比大k值近似最近邻搜索（ANNS）

    Return of the Graph: Cost-Effective Large-k ANNS for Production Search and Recommendation

    [https://arxiv.org/abs/2612.21696](https://arxiv.org/abs/2612.21696)

    RevANN通过将向量保留在DRAM、将邻接表打包进共享SSD页的设计，在大k值生产搜索与推荐场景下实现了比现有磁盘ANNS系统高4.8到10倍的性价比，并以少4到10倍的内存用量达到与内存HNSW相当的性能。

    

    生产环境的搜索和推荐系统会返回数百到数千条结果供下游重排序使用。现有的基于磁盘的ANNS系统会将大部分I/O开销用于从磁盘获取已被发现的候选对象的全精度向量，这降低了吞吐量并增加了延迟。在典型的搜索和推荐场景下，邻接表占据了图索引的大部分空间。RevANN将向量保留在DRAM中，并将相邻向量的邻接表打包到共享的SSD页中。在90%召回率下，它每美元提供的QPS是Helmsman和PipeANN的4.8到10倍，并以少4到10倍的DRAM用量达到了内存版HNSW性能的0.7到1.1倍。

    arXiv:2612.21696v1 Announce Type: cross  Abstract: Production search and recommendation return hundreds to thousands of results for downstream reranking. Existing disk-based ANNS systems then spend most I/Os fetching on-disk full-precision vectors of candidates already discovered, which lowers throughput and raises latency. Under typical search and recommendation settings, adjacency lists take most of a graph index's space. RevANN keeps vectors in DRAM and packs the adjacency lists of nearby vectors into shared SSD pages. At 90% recall it serves 4.8 to 10x the QPS per dollar of Helmsman and PipeANN, and matches in-memory HNSW's (0.7 to 1.1x) with 4 to 10x less DRAM.
    
[^15]: HabitSim：面向短视频推荐中用户模拟的习惯感知大语言模型

    HabitSim: Habit-Aware LLMs for User Simulation in Short-Video Recommendation

    [https://arxiv.org/abs/2612.21573](https://arxiv.org/abs/2612.21573)

    该论文提出HabitSim，一个基于经济学习惯形成理论的LLM用户模拟器，通过在训练目标中引入刻画跨会话消费持续性的替代奖励，实现短视频推荐场景下更符合真实习惯的用户行为模拟。

    

    大语言模型（LLM）的出现使“用户模拟”成为一种无需昂贵的在线实验即可评估推荐策略的有前景范式。短视频推荐尤其具有挑战性，因为用户在单次访问中会观看连续的视频序列，同时在多个会话之间表现出持续性的消费模式。现有的基于LLM的模拟器依赖提示或token级微调来建模条目级或单会话响应，其训练目标中未对跨会话的行为一致性进行建模。通过对纵向短视频日志的实证分析，我们观察到用户消费强度存在显著的跨会话持续性。基于经济学中的习惯形成理论——即过去的消费会积累成影响当前效用的“习惯存量”——我们提出了HabitSim，一种习惯感知的LLM用户模拟器。HabitSim构建了一个替代奖励，将凹性的（原文摘要在此处截断）……

    arXiv:2612.21573v1 Announce Type: new  Abstract: The emergence of Large Language Models (LLMs) has made user simulation a promising paradigm for evaluating recommendation strategies without costly online experiments. Short-video recommendation is especially challenging because users watch continuous video sequences within each visit while exhibiting persistent consumption patterns across sessions. Existing LLM-based simulators rely on prompting or token-level fine-tuning to model item-level or single-session responses, leaving cross-session behavioral consistency unmodeled in the training objective. Through an empirical analysis of longitudinal short-video logs, we observe substantial cross-session persistence in user consumption intensity. Grounded in economic habit-formation theory, where past consumption accumulates into a habit stock that shapes current utility, we propose HabitSim, a habit-aware LLM user simulator. HabitSim formulates a surrogate reward that integrates concave int
    
[^16]: 法律意图感知检索与智能体化来源选择框架

    A Framework for Legal-Intent-Aware Retrieval and Agentic Source Selection

    [https://arxiv.org/abs/2612.21490](https://arxiv.org/abs/2612.21490)

    该论文提出LIRAS框架，通过构建法律意图感知的结构化查询表示，结合意图聚焦的检索分支与意图引导的智能体后选择验证模块，显著提升了法律来源检索的准确性和来源选择质量。

    

    检索能够支持查询的法律来源是一个相关性问题，而非相似性问题。正确的来源应当提供查询所需的特定法律命题。有效的法律检索需要识别多个隐含的来源需求、在长文本语境中定位稀疏的命题线索，并区分被真正援引依赖的先例与仅仅重述相同法律原则的案件。基于这些挑战，我们提出了LIRAS——一个法律意图感知的检索与智能体化来源选择框架。针对每个查询，LIRAS构建一个结构化表示（例如，突出显示查询中潜在的法律意图），用以指导两个组件：一是意图感知检索分支，为每个意图发出一个聚焦的查询以提高候选召回率；二是意图引导的智能体后选择模块，针对每个意图提出并验证候选来源。LIRAS超越了连续两届法律案例检索……（原文摘要此处截断）

    arXiv:2612.21490v1 Announce Type: new  Abstract: Retrieving legal sources supporting a query is a problem of relevance rather than similarity. The correct source supplies a specific proposition required by the query. Effective legal retrieval requires identifying multiple implicit source needs, locating sparse proposition cues within long contexts, and distinguishing relied-upon precedents from cases that merely restate the same doctrine. Motivated by these challenges, we introduce LIRAS, a Legal-Intent-aware Retrieval and Agentic Source Selection framework. For each query, LIRAS constructs a structured representation (e.g., highlighting potential legal intents in the query) that guides two components: an intent-aware retrieval branch that issues one focused query per intent to improve candidate recall, and an intent-guided agentic post-selection module that proposes and verifies candidates against each intent. LIRAS exceeds the best official systems from two consecutive legal case ret
    
[^17]: 面向基于大语言模型推荐的潜在读出机制

    Latent Readouts for LLM-Based Recommendation

    [https://arxiv.org/abs/2612.21451](https://arxiv.org/abs/2612.21451)

    ReadRec 通过在历史提示中附加轻量级可学习读出单元并与标题解码器联合训练，以仅 6,144 个参数的极小开销显著提升了基于大语言模型的推荐精度，同时将在线吞吐量提高至基线方法的 2.65 倍以上。

    

    语言模型推荐器通常通过反馈隐藏状态或生成初步推荐来构建潜在状态。那么，标题解码器能否在阅读交互历史的同时形成这些状态？ReadRec 在历史提示中附加了可学习的读出单元。因果注意力使每个读出单元能够从交互历史中收集证据，而下一标题预测任务则将读出单元与解码器进行联合训练。我们推导了读出单元对历史 token 的依赖关系，以及标题监督信号如何更新它们的查询。在三个商品领域上，无论采用哪种解码设置，ReadRec 在全部四个指标上均优于相应的解码器基线。在 B 解码下，它在 12 组对比中的 11 组领先于 IntuRec；在 D 解码下则在全部 12 组中领先。四个读出单元仅为 15 亿参数的解码器增加 6,144 个参数。在 A800 上，ReadRec 的在线吞吐量达到 IntuRec 的 2.65–2.68 倍，且其在线推荐流程所使用的参数减少 50.2%。代码见 https://github.com/LIZESHENG13/R

    arXiv:2612.21451v1 Announce Type: new  Abstract: Language-model recommenders form latent states by feeding back hidden states or generating preliminary recommendations. Can the title decoder form these states as it reads the interaction history? ReadRec appends learned readouts to the history prompt. Causal attention lets each readout gather evidence from the history. Next-title prediction trains the readouts and decoder jointly. We derive how the readouts depend on historical tokens and how title supervision updates their queries. On three product domains, ReadRec improves all four metrics over the corresponding decoder baseline under both decoding settings. It leads IntuRec in 11 of 12 comparisons under B decoding and all 12 under D. Four readouts add 6,144 parameters to a 1.5B decoder. ReadRec reaches 2.65--2.68 times IntuRec's online throughput on an A800 and uses 50.2% fewer parameters in its online recommendation pipeline. The code is available at https://github.com/LIZESHENG13/R
    
[^18]: 伏尼契手稿的无监督复制-转换规则挖掘：与自然语言基线的定量比较

    Unsupervised Copy-Transform Rule Mining for the Voynich Manuscript: Quantitative Comparison with Natural-Language Baselines

    [https://arxiv.org/abs/2612.21159](https://arxiv.org/abs/2612.21159)

    该论文提出一种无监督的复制-转换规则挖掘方法，通过定量比较发现伏尼契手稿中词内编辑复制的比例远超自然语言文本，而与Naibbe密码等密码体系特征更为相似。

    

    我们提出了一种无监督方法，用于挖掘伏尼契手稿中的复制-转换规则。该方法以字符马尔可夫背景为基准，对邻近词语的精确副本和编辑副本进行评分。三种合成对照实验达到了95.6%至99.0%的频率加权规则召回率。在一项涵盖20个语料库的研究中，对EVA和v101转录文本的无约束二元组拟合分别保留了84条和69条规则，其中包括精确复制。这些规则重现了词中填充编辑和前缀变化。Timm、Stolfi等人描述的规则家族分别承载了56%和49%的编辑权重。编辑副本分别获得了34.7%和24.5%的留出权重，而在十一个自然语言文本中仅为1.5%至8.9%。词内编辑分别承载了49.6%和48.1%的编辑权重，而自然语言中最多仅为14.0%。这两项对比在使用三元组和基于笔画的编码时依然成立。拉丁语的Naibbe密码同时呈现了这两种模式。在三种替代模型中，每个模型的199次抽样中有35至128次达到或超过其二元组分数增益……

    arXiv:2612.21159v1 Announce Type: new  Abstract: We introduce an unsupervised method for mining copy-transform rules in the Voynich manuscript. It scores exact and edited copies of nearby words against a character Markov background. Three synthetic controls yielded 95.6-99.0% frequency-weighted rule recall. In a 20-corpus study, unrestricted bigram fits to the EVA and v101 transcriptions retained 84 and 69 rules, including exact copying. The rules reproduced medial filler edits and prefix changes. Families described by Timm, Stolfi and others carried 56% and 49% of edit weight. Edited copies received 34.7% and 24.5% of held-out weight, versus 1.5-8.9% in eleven natural-language texts. Word-internal edits carried 49.6% and 48.1% of edit weight, versus at most 14.0%. Both contrasts persisted with trigrams and stroke-based encoding. The Naibbe cipher of Latin shared both patterns. Across three surrogate models, 35-128 of 199 draws per model matched or exceeded its bigram score gain, versu
    
[^19]: 使用Archi评估科学计算中的AI助手

    Evaluating AI Assistants for Scientific Computing with Archi

    [https://arxiv.org/abs/2612.21129](https://arxiv.org/abs/2612.21129)

    该论文推出开源框架Archi，在CERN CMS实验和MIT SubMIT分析设施三个真实部署场景中，通过统一知识库、五种检索接口和基于真实用户问题的逐条事实评分方法，系统量化评估了科学计算运维AI智能体的准确性与成本。

    

    AI智能体正日益被部署用于科学计算设施的运维工作，但其准确性如何，以及哪些设计选择真正重要，却很少被衡量。我们使用Archi（一个用于科学计算运维AI智能体的开源框架）在三个部署场景中评估了所构建的智能体。其中两个服务于欧洲核子研究中心（CERN）的CMS实验，即CMS计算运维和CMS远程分析构建器（CRAB），另一个服务于麻省理工学院（MIT）的SubMIT分析设施。在每个部署场景中，我们将工单、文档、代码和提交历史等内部资源整合为统一的知识库，智能体通过五种检索接口（从grep到向量搜索再到知识图谱）检索相同的数据。我们从每个部署场景的真实用户流量中收集基准测试问题，并对照专家审核的参考答案，逐条事实地对智能体的回答进行评分。我们比较了不同模型、检索接口、数……（原文在此截断）的准确性和成本。

    arXiv:2612.21129v1 Announce Type: new  Abstract: AI agents are increasingly deployed for operations in scientific computing facilities, but how accurate they are, and which design choices matter, is rarely measured. We evaluate agents built with Archi, an open-source framework for operational AI agents in scientific computing, across three deployments. Two serve the CMS experiment at CERN, CMS Computing Operations and the CMS Remote Analysis Builder (CRAB), and one serves MIT's SubMIT Analysis Facility. In each deployment, we consolidate internal sources such as tickets, documentation, code, and commit history into one knowledge base, and agents search the identical data through five retrieval interfaces, from grep to vector search and a knowledge graph. We collect benchmarks of questions from real user traffic in each deployment, and grade the agents' answers, fact by fact, against expert-reviewed references. We compare accuracy and cost of different models, retrieval interfaces, numb
    
[^20]: 基于潜在稀疏词项的音频事件检索

    Audio Event Retrieval using Latent Sparse Terms

    [https://arxiv.org/abs/2612.20996](https://arxiv.org/abs/2612.20996)

    本文提出一种事后方法，利用稀疏自编码器从冻结的音频-文本编码器中提取潜在稀疏词表，使音频事件检索能够使用标准BM25倒排索引实现，并通过自动字幕扩展与对比相关性损失微调，在三个基准上超越稠密检索骨干模型。

    

    文本到音频事件检索是将自然语言查询与音频录音进行匹配的任务。当前系统依赖于稠密嵌入，而标准的倒排索引搜索无法支持这种方式。我们提出了“基于潜在稀疏词项的音频检索”这一事后方法，可以从冻结的音频-文本编码器中提取共享的稀疏词表。我们在编码器的嵌入上训练一个top-k稀疏自编码器（SAE），并将每个激活的特征解读为用于BM25检索的潜在词项。尽管仅在文本上进行训练，所学到的词表能够泛化到音频嵌入上，并在Clotho、AudioCaps和MECAT三个音频事件检索基准上达到与稠密检索相当的表现。随后，我们使用自动生成的字幕对每段录音进行扩展，并仅使用对比相关性损失对SAE进行微调。所得的稀疏检索器在Clotho上最高超过其稠密骨干模型6.0%，在AudioCaps上超过3.1%，在MECAT上超过10.7%，并在所有数据集上超越了所有基线方法。

    arXiv:2612.20996v1 Announce Type: new  Abstract: Text-to-audio event retrieval matches natural-language queries against audio recordings. Current systems rely on dense embeddings, which standard inverted-index search cannot serve. We introduce Retrieval Over Audio using latent Sparse Terms, a post-hoc method that extracts a shared sparse vocabulary from a frozen audio-text encoder. We train a top-k sparse autoencoder (SAE) on the encoder's embeddings and read each active feature as a latent term for BM25 retrieval. Despite training only on text, the learned vocabulary generalizes to audio embeddings and matches dense retrieval on three audio event retrieval benchmarks: Clotho, AudioCaps, and MECAT. We then expand each recording with automatically generated captions and fine-tune only the SAE with a contrastive relevance loss. The resulting sparse retriever surpasses its dense backbone by up to 6.0% on Clotho, 3.1% on AudioCaps, and 10.7% on MECAT, and beats every baseline at every repo
    
[^21]: 使用本地微调的小型语言模型生成课程对齐的形式化程序规范：基准评估与学生认知

    Curriculum-Aligned Formal Program Specification Using a Locally Fine-Tuned Small Language Model: Benchmark Evaluation and Student Perceptions

    [https://arxiv.org/abs/2612.20965](https://arxiv.org/abs/2612.20965)

    本研究通过对小型Gemma 2 2B模型进行本地LoRA微调，使其生成符合课程要求的形式化程序规范（输入、输出、前置与后置条件），并在消费级硬件上部署验证了技术效果与学生对该学习支持的积极认知。

    

    随着生成式AI日益支持代码生成，问题表述与形式化规范仍然是编程教育中不可或缺的技能，然而通用模型的回答可能会绕过这些问题解决的基础阶段。本研究评估了本地参数高效微调能否提升模型与课程定义的输入、输出、前置条件和后置条件的对齐程度，并考察了学生对由此产生的学习支持的看法。研究采用低秩适应技术对指令微调的Gemma 2 2B模型进行适配，所用数据集包含3,000条指令-响应实例，涵盖求和与计数两类模式（其中2,700条用于训练，300条用于验证）。微调在一台配备16GB统一内存的Apple M1 Pro电脑上完成，适配后的模型作为程序规范知识库部署于集成Canvas的Ask ME助手中。在技术评估方面，基础模型与微调模型各自……（原文摘要在此处截断）

    arXiv:2612.20965v1 Announce Type: cross  Abstract: As generative AI increasingly supports code generation, problem formulation and formal specification remain essential skills in programming education, yet general-purpose model responses may bypass these foundational stages of problem solving. This study evaluated whether local, parameter-efficient fine-tuning improves alignment with course-defined Input, Output, Preconditions, and Postconditions and examined student perceptions of the resulting learning support. An instruction-tuned Gemma 2 2B model was adapted using Low-Rank Adaptation (LoRA) and a dataset of 3,000 instruction-response instances covering summation and counting patterns (2,700 training; 300 validation). Fine-tuning was conducted on an Apple M1 Pro computer with 16 GB of unified memory, and the adapted model was deployed as a Program Specification Knowledge Base within the Canvas-integrated Ask ME assistant. For technical evaluation, the base and fine-tuned models each
    
[^22]: CRAFT：通过结构引导的重分配纠正推荐系统特征选择中的贡献度错误归属

    CRAFT: Correcting Credit Misattribution through Structure-Guided Reallocation for Feature Selection in Recommender Systems

    [https://arxiv.org/abs/2612.20940](https://arxiv.org/abs/2612.20940)

    CRAFT是一个结构感知的推荐系统特征选择框架，通过显式建模并以可微分方式参数化特征间依赖关系来纠正贡献度错误归属，从而克服早期分数锁定现象和高度相关特征间的结构性冗余问题。

    

    特征选择是优化大规模深度推荐系统的关键步骤。大多数现有方法遵循“仅评分”范式，为每个特征域分配一个独立的标量重要性分数。然而，这类方法容易出现“早期分数锁定”现象：在早期优化阶段受到青睐的特征会通过表示共适应而固化，导致那些信息丰富但最初被低估的特征无法恢复其效用。此外，这些方法无法消除高度相关特征之间的结构性冗余。因此，模型不可避免地收敛到一个次优的特征子集。为解决这些问题，我们提出了CRAFT——一个结构感知的特征选择框架，它显式建模特征间依赖关系以纠正贡献度分配错误。具体而言，CRAFT以可微分的方式参数化特征依赖关系，并在……（原文摘要在此处截断）

    arXiv:2612.20940v1 Announce Type: new  Abstract: Feature selection is a critical step for optimizing large-scale deep recommendation systems. Most existing methods follow a score-only paradigm that assigns an independent scalar importance score to each feature field. However, such methods are prone to an early-score lock-in phenomenon: features favored during early optimization become entrenched through representation co-adaptation, preventing informative but initially underestimated features from recovering their utility. Furthermore, they fail to eliminate structural redundancy among highly correlated features. Consequently, the model inevitably converges on a suboptimal feature subset. To address these issues, we propose CRAFT, a structure-aware feature selection framework that explicitly models inter-feature dependencies to rectify credit misallocation. Specifically, CRAFT parameterizes feature dependencies in a differentiable manner and propagates feature representations over the 
    
[^23]: TopoSID：生成式推荐中语义ID的拓扑成对对齐方法

    TopoSID: Topological Pairwise Alignment for Semantic ID in Generative Recommendation

    [https://arxiv.org/abs/2612.20909](https://arxiv.org/abs/2612.20909)

    TopoSID通过构建交互图与属性图并定义无需参数的多阶拓扑相似度分数，将物品间的成对关系拓扑显式注入语义ID的量化过程，从而提升生成式推荐的性能并避免联合训练图网络的冲突与扩展性问题。

    

    生成式推荐（GR）通过向量量化为每个物品分配一个离散的语义ID（SID），并以自回归方式预测用户偏好。然而，现有的量化方法仅优化逐点重构目标，完全忽略了物品之间成对关系拓扑结构，而这种结构对推荐质量至关重要。我们提出TopoSID，一个用于SID构建的拓扑成对对齐框架，将物品间关系结构显式地注入到离散词元空间中。TopoSID构建交互图和属性图来捕获协同信息及基于属性的物品关系，并定义了一种无需参数的多阶拓扑相似度分数，该分数在理论上等价于GCN传播所捕获的结构信息，同时避免了联合训练图网络所带来的优化冲突与可扩展性瓶颈。该分数随后被用作成对对齐（摘要在此处截断）

    arXiv:2612.20909v1 Announce Type: cross  Abstract: Generative recommendation (GR) assigns each item a discrete Semantic ID (SID) via vector quantization and autoregressively predicts user preferences. However, existing quantization methods optimize purely pointwise reconstruction objectives, entirely ignoring the pairwise relational topology between items that is fundamental to recommendation quality. We propose TopoSID, a topological pairwise alignment framework for SID construction that explicitly injects inter-item relational structure into the discrete token space. TopoSID constructs an interaction graph and an attribute graph to capture collaborative and attribute-based item relationships, and defines a parameter-free multi-order topological similarity score that captures structural information theoretically equivalent to GCN propagation, yet avoids the optimization conflicts and scalability bottlenecks of jointly training a graph network. This score is then used as pairwise align
    
[^24]: 检索最优并非知识最优：基于置信度塑形的解耦智能体搜索

    Retrieval-Optimal is not Knowledge-Optimal: Disentangled Agentic Search with Confidence Shaping

    [https://arxiv.org/abs/2612.20834](https://arxiv.org/abs/2612.20834)

    该论文发现检索最优与知识最优目标存在本质冲突，提出通过解耦子查询生成与知识条件推理并结合置信度塑形的方法，使智能体搜索能针对特定检索器优化查询策略，同时保持答案扎根于检索证据而非模型参数知识。

    

    智能体检索增强生成训练大语言模型充当搜索智能体，迭代式地决定何时检索以及检索什么内容。这些智能体必须在不完善的检索系统下运行。一条知识最优轨迹，即其子查询遵循逻辑合理的分解计划，可能无法检索到回答问题所需的证据；相比之下，一条检索最优轨迹可能依赖看似偏离主题的子查询来获取必要证据。现有方法通常训练单一的交互策略，将子查询生成与证据推理耦合在一起。然而，这种耦合使得难以在不妨碍知识条件推理的情况下，将子查询生成适配到特定检索器的行为上，模型可能会退而依赖其内部参数知识，而不是将答案建立在检索到的证据之上。我们的目标是保持模型基于知识的推理能力。

    arXiv:2612.20834v1 Announce Type: new  Abstract: Agentic retrieval-augmented generation trains large language models to act as search agents that iteratively decide when and what to retrieve. These agents must operate with imperfect retrieval systems. A knowledge-optimal trajectory, whose subqueries follow a logically sound decomposition plan, may fail to retrieve the evidence needed to answer the question. In contrast, a retrieval-optimal trajectory may rely on seemingly tangential subqueries to obtain the necessary evidence. Existing methods typically train a single interaction policy that couples subquery generation with evidence reasoning. However, this coupling makes it difficult to adapt subquery generation to retriever-specific behavior without interfering with knowledge-conditioned reasoning. The model may fall back on its internal parametric knowledge rather than grounding its answers in the retrieved evidence. Our goal is to preserve the model's knowledge-based reasoning abil
    
[^25]: 类别权重值得吗？Boosting型一对多Top-K排序中加权配置的匹配孪生审计

    Does a Class Weight Pay? A Matched-Twin Audit of Weighted Configurations in Boosted One-vs-Rest Top-$K$ Ranking

    [https://arxiv.org/abs/2612.20772](https://arxiv.org/abs/2612.20772)

    该论文通过预先注册的“匹配孪生”审计方法，在多种配置和五个子样本上系统比较了Boosting一对多Top-K排序器中加权与无权重版本的表现，发现类别权重在全部八个测试设置中均被舍弃，无权重孪生版本的中位MAP@7领先0.0102至0.0234，表明在这一场景下类别权重并不划算。

    

    逐标签类别权重是解决一对多Top-K排序器中类别不平衡问题的常见补救措施；教科书式的逆运算将权重解读为在每个标签的对数几率中引入 $\ln w_j$ 的偏移。在Boosting排序器中，权重伴随一个配置：起始点、叶子步长上限和树的数量。起始点即初始得分：默认情况下为每个标签的先验对数几率，或为加权先验，即在先验基础上加上 $\ln w_j$。一项预先注册的审计在七个设置和一个未调参的Instacart单元中，于同一训练集的五个重叠子样本上，将来自两种起始点的每个加权排序器与调参和校准方式完全相同的无权重孪生版本进行对比。一项在获得任何审计结果之前即注册的规则规定：仅当权重在某一项效用指标（MAP@7或稀有类三分位recall@7）上领先、且在另一项上处于容差范围内或领先时才保留权重。结果表明，从默认起始点出发，权重在全部八个设置中均被舍弃；无权重孪生版本的中位MAP@7领先幅度为0.0102至0.0234（Instacart为0.0315）。从加权起始点……（原文在此处截断）

    arXiv:2612.20772v1 Announce Type: cross  Abstract: Per-label class weights are a common remedy for imbalance in one-vs-rest top-$K$ rankers; the textbook inverse reads a weight as a shift of $\ln w_j$ in each label's log-odds. In a boosted ranker the weight comes with a configuration: start, leaf-step cap and tree count. The start is the initial score: each label's prior log-odds by default, or the weighted prior, which adds $\ln w_j$. A self-registered audit compared each weighted ranker, from both starts, with an unweighted twin tuned and calibrated alike, in seven settings and one untuned Instacart cell, on five overlapping subsamples of one training set. A rule registered before any result of the audit kept the weight only where it was ahead on one utility (MAP@7 or rare-tercile recall@7) and within the margin or ahead on the other. From the default start the weight was dropped in all eight settings; the twin's median MAP@7 lead was 0.0102 to 0.0234 (Instacart: 0.0315). From the we
    
[^26]: 仍在击败默认基线吗？对推荐系统可复现性与进展的令人担忧分析的更新

    Keep Defeating Defaults? An Update to a Worrying Analysis of Reproducibility and Progress in Recommender Systems

    [https://arxiv.org/abs/2612.20728](https://arxiv.org/abs/2612.20728)

    本文通过复现七篇顶级会议推荐系统论文，并创新性地采用“已发表结果—原始源代码结果—经验证移植实现”的三方比较方法，重新审视了五年前关于推荐系统可复现性差、新模型仅靠击败薄弱基线而宣称进展的担忧是否依然存在。

    

    2019年，一项针对当时最新推荐模型的令人担忧的可复现性研究指出了常见研究实践中的重大缺陷。除了可复现性有限之外，作者还发现该领域的进展在很大程度上受到了实验设计的阻碍，即新提出的模型往往与薄弱或调优不足的基线进行比较。五年之后，我们重新审视这些问题，以评估推荐系统社区是否已采用更严格的方法学标准，以及如今关于超越最先进技术的声明能否得到更可靠的验证。为此，我们尝试复现在推荐系统研究顶级会议上发表的七篇论文的结果。我们还通过三方比较——即已发表的测量结果、从原始源代码获得的结果、以及经验证的移植实现的重复执行结果——来改进先前可复现性研究的方法学。

    arXiv:2612.20728v1 Announce Type: cross  Abstract: In 2019, an alarming reproducibility study of then-recent recommendation models identified major shortcomings in common research practices. Beyond limited reproducibility, the authors found that progress in the field was largely hampered by experimental designs in which newly proposed models were compared against weak or insufficiently tuned baselines. Half a decade later, we revisit these concerns to assess whether the community has adopted more rigorous methodological standards and whether claims of outperforming the state-of-the-art can be validated more reliably today. To this end, we attempted to reproduce the results of seven papers published at a premier venue for recommender systems research. We also refine the methodology of previous reproducibility studies through a three-way comparison of published measurements, results obtained from the original source code, and repeated executions of validated ported implementations. Combi
    
[^27]: 基于大语言模型标注的属性评分实现用途感知的产品排序：一项以用户为中心的评估

    Purpose-Aware Product Ranking via LLM-Annotated Aspect Ratings: A User-Centric Evaluation

    [https://arxiv.org/abs/2612.20691](https://arxiv.org/abs/2612.20691)

    提出了AspectRank框架，利用大语言模型自动标注用户评论的六种用途类别并生成用途感知的产品评分，使产品排序能够超越传统聚合星级评分，更好地满足不同使用场景下用户的多样化需求。

    

    电子商务产品排序系统传统上依赖于聚合的星级评分，这无法满足具有不同使用场景的用户的多样化需求。在本文中，我们提出了AspectRank，这是一个通过源自大语言模型（LLM）对用户评论进行标注而得到的用途感知评分来丰富产品排序的框架。我们收集了一个数据集，包含来自主要电子商务平台的50,949条评论，覆盖4,834个产品。利用大语言模型，我们自动将每条评论标注为六种用户用途类别之一——学生、游戏、专业、创意、旅行和个人——并通过来自两位独立标注者的1,500条人工标注进行了验证（标注者间Cohen's kappa = 0.55；LLM与人类一致性 = 64.7%，kappa = 0.58）。随后，我们通过一个考虑评论数量、用途特定评分和整体产品评……的加权评分公式，聚合评论级别的用途信号，从而计算每个产品的用途感知评分。

    arXiv:2612.20691v1 Announce Type: new  Abstract: E-commerce product ranking systems traditionally rely on aggregate star ratings, which fail to capture the diverse needs of users with different usage contexts. In this paper, we present AspectRank, a framework that enriches product ranking with purpose-aware ratings derived from large language model (LLM) annotations of user reviews. We collect a dataset of 50,949 reviews covering 4,834 products from major e-commerce platforms. Using an LLM, we automatically annotate each review with one of six user-purpose categories -- Student, Gaming, Professional, Creative, Travel, and Personal -- validated against 1,500 manual annotations from two independent annotators (inter-rater Cohen's kappa = 0.55; LLM-human agreement = 64.7%, kappa = 0.58). We then compute purpose-aware ratings per product by aggregating review-level purpose signals via a weighted scoring formula that accounts for review count, purpose-specific rating, and overall product ra
    
[^28]: 面向GraphRAG的策略门控可验证推理

    Policy-Gated Verifiable Inference for GraphRAG

    [https://arxiv.org/abs/2612.20492](https://arxiv.org/abs/2612.20492)

    该论文提出一种GraphRAG架构，将每个响应与经数字签名、包含检索状态与策略引擎三元治理决策的可验证推理回执绑定，并提交至只追加的Merkle日志，使第三方审计者仅凭公钥即可验证响应的检索溯源与完整性。

    

    在高风险、需审计的环境中部署检索增强生成（RAG）需要可验证的证据溯源与不可变的状态。标准的文本引用仅提供表层的来源归属，无法将响应以密码学方式绑定到查询时的检索状态，也无法保证时间上的完整性。我们提出了一种GraphRAG架构，为每个服务响应配对一个经数字签名的可验证推理回执。这些经规范化序列化的回执捕获检索状态（查询、文本块摘要、遍历的子图）以及治理输出：主张—实体绑定，以及Candor这一带版本控制的策略引擎所做出的三元决策（允许、限定、拒绝），且策略引擎的活动版本被绑定到回执之中。回执被提交到一个只追加的Merkle日志，使第三方审计者仅凭公钥即可验证日志包含性与消息完整性。我们在每（原文在此处截断）

    arXiv:2612.20492v1 Announce Type: cross  Abstract: Deploying retrieval-augmented generation (RAG) in high-risk, audit-critical environments requires verifiable evidence provenance and immutable state. Standard textual citations provide surface-level attribution but fail to cryptographically bind responses to query-time retrieval state or guarantee temporal integrity. We present a GraphRAG architecture that pairs each served response with a digitally signed Verifiable Inference Receipt. Canonically serialized receipts capture retrieval state (queries, chunk digests, traversed subgraphs) and governance outputs: claim-entity bindings and the ternary decision (allow, qualify, abstain) of Candor, a versioned policy engine whose active version is bound into the receipt. Receipts are committed to an append-only Merkle log, enabling third-party auditors with only the public key to verify log inclusion and message integrity. We evaluated the architecture over 4,080 layer-wise ablation runs per 
    
[^29]: Degradis：一个面向视觉文档检索的、严重程度可控的损坏鲁棒性基准测试

    Degradis: A Severity-Controlled Corruption-Robustness Benchmark for Visual Document Retrieval

    [https://arxiv.org/abs/2612.20428](https://arxiv.org/abs/2612.20428)

    Degradis是首个经过OCR校准的视觉文档检索损坏鲁棒性基准，通过对13,551页文档施加12种损坏类型和四个严重程度级别，揭示了检索性能损失与OCR字符错误率密切相关，且视觉检索模型的行为更像“读者”而非“旁观者”。

    

    视觉文档检索器在干净的基准测试上可与OCR流水线相媲美，但真实文档往往以嘈杂的扫描件、截图和照片的形式出现。干净的基准测试无法显示检索器能够承受哪些类型的损坏。据我们所知，Degradis是首个经过OCR校准的视觉文档检索基准测试，它在相同的13,551页文档上应用了12种损坏类型、各四个严重程度级别：包括十个ViDoRe V1子集、两个更难的金融子集（5,222页）以及1,600页生成的相似干扰页面。一个独立的OCR引擎用于衡量每个损坏级别对文档可读性的损害程度。在12个视觉检索器和三个OCR流水线上的实验表明，检索性能损失与该OCR引擎的字符错误率相关：对于十个全网格测试的检索器，两者在4,800个结果上的相关系数为r=-0.574，在金融子集上更是达到r=-0.78。在相同的字符错误率下，较小的像素变化并不能保护检索性能：这些模型的行为更像“读者”而非“旁观者”。最强的散焦模糊使ViDoRe上的nDCG@5降低了44.6%……

    arXiv:2612.20428v1 Announce Type: new  Abstract: Visual document retrievers rival OCR pipelines on clean benchmarks, but real documents may arrive as noisy scans, screenshots and photos. Clean benchmarks cannot show which damage a retriever survives. Degradis is, to our knowledge, the first OCR-calibrated benchmark for visual document retrieval, applying 12 corruption types at four severities on the same 13,551 pages: ten ViDoRe V1 subsets, two harder financial subsets (5,222 pages) and 1,600 generated look-alike pages. An independent OCR engine measures how much each level hurts legibility. Across 12 visual retrievers and three OCR pipelines, retrieval loss follows that engine's character error: for the ten full-grid retrievers the two correlate at r=-0.574 over 4,800 results, and at r=-0.78 on the financial subsets. At equal error, smaller pixel change does not protect retrieval: the models behave more like readers than lookers. The strongest defocus blur cuts nDCG@5 by 44.6% on ViDo
    
[^30]: AI可见度分数究竟衡量了什么？在GEO中将品牌信号与噪声分离

    What Does an AI Visibility Score Measure? Separating the Brand from the Noise in GEO

    [https://arxiv.org/abs/2612.20318](https://arxiv.org/abs/2612.20318)

    该研究通过预先固定分析方案的实验发现，AI可见度分数的变异中约51.4%来自品牌本身、29.6%来自品牌与具体问题的匹配度、仅3.0%来自测量日期，表明分数主要反映品牌的真实信号而非追踪器的测量噪声。

    

    AI可见度工具报告的是当买家询问某个品类时，ChatGPT、Claude或Gemini提及某品牌的频率，通常表现为一个每周波动的分数。我们此前的研究《GEO at Scale》（arXiv:2606.20065）测量了来自五个AI引擎的102,025条此类回答，发现全球品牌在73%的非品牌化回答中被提及，而小众品牌仅为11%。本文追问：一个可见度分数中有多少是真实信号？我们在Claude上对Ranqo自家的追踪器进行了测试，实验分析方案在收到任何回答之前就已预先固定：涵盖12个品类、96个买家提问的2,016条回答，每条回答均核对其所属品类的30个品牌（共计60,480次品牌检查），在七种追踪器设置下运行三天。结果显示：回答是否提及某品牌，约一半的变异来自品牌本身（51.4%）；另有29.6%来自品牌与问题列表中特定问题的契合程度；而运行日期仅贡献3.0%的变异。当使用20个问题时，一个在20%至40%的回答中被提及的品牌……（摘要原文在此处截断）

    arXiv:2612.20318v1 Announce Type: cross  Abstract: AI visibility tools report how often ChatGPT, Claude or Gemini names a brand when buyers ask about its category, usually as a score that moves from week to week. Our earlier study, GEO at Scale (arXiv:2606.20065), measured 102,025 such answers from five AI engines and found global brands named in 73% of unbranded answers and niche brands in 11%. Here we ask how much of a visibility score is real. We tested Ranqo's own tracker on Claude in an experiment whose analysis was fixed before any answer came in: 2,016 answers to 96 buyer questions in 12 categories, each checked for its category's 30 brands (60,480 brand checks in all), under seven tracker setups over three days. About half of the variation in whether an answer names a brand comes from the brand itself (51.4%). Another 29.6% comes from how the brand fits the particular questions on the list, and the day of the run adds only 3.0%. With 20 questions, a brand named in 20 to 40% of 
    
[^31]: 让请求读取记忆：面向隐式记忆检索的低成本联合计算

    Let the Request Read the Memory: Affordable Joint Computation for Implicit Memory Retrieval

    [https://arxiv.org/abs/2612.20088](https://arxiv.org/abs/2612.20088)

    该论文提出了ImpliMem隐式记忆检索基准与ImpliRead方法，让请求以列表读取加联合读取两次轻量操作来查阅预先写好的逐层KV记忆状态，从而以低成本实现能捕捉隐含关联的联合记忆检索。

    

    LLM助手在每次回复时会从不断增长的对话历史中检索几行内容，但一个请求所需的记忆往往是通过隐含含义而非共享内容相关联的，因此按相似度排序的检索器会漏掉它。在数据方面，当前的基准测试将LLM撰写的线索插入人类对话中，因此仅凭风格就能找到线索，而无需阅读请求本身。在方法方面，将请求与每条记忆分别编码的检索器无法捕捉只有将两者放在一起阅读时才显现的关联，而重排序器则需要对每条记忆运行一次完整的LLM计算。我们构建了ImpliMem，这是一个包含9.4K条合成请求的数据集，其中的记忆共享同一种风格，困难负例为同类事实，因此所需的记忆只能通过请求本身才能找到。我们还提出了ImpliRead，它将每条记忆一次性写为冻结LLM的逐层KV状态，并让请求对它们进行两次读取：列表式读取在一次遍历中筛选大量记忆，而联合（读取）……

    arXiv:2612.20088v1 Announce Type: new  Abstract: LLM assistants retrieve a few lines from a growing conversation history for each reply, but the memory a request needs is often relevant through an implication rather than through shared content, so retrievers that rank by similarity miss it. On the data side, current benchmarks insert LLM-written cues into human chat, so a cue can be found by its style without reading the request. On the method side, retrievers that encode the request and each memory apart miss links that appear only when both are read together, while rerankers run a full LLM pass per memory. We build ImpliMem, 9.4K synthetic requests whose memories share one style and whose hard negatives are facts of the same kind, so the needed memory can only be found through the request. We also propose ImpliRead, which writes each memory once as the per-layer KV states of a frozen LLM and lets the request read them twice: a list read screens many memories in one pass, and a joint 
    
[^32]: HighSchoolBench：你的多模态大语言模型比高中生更聪明吗？

    HighSchoolBench: Is Your Multimodal LLM Smarter Than a High Schooler?

    [https://arxiv.org/abs/2612.20086](https://arxiv.org/abs/2612.20086)

    提出了包含9,856道来自真实高中评估与竞赛、覆盖11个学科并完整保留图表公式等多模态内容的基准HighSchoolBench，评估发现推理模型虽在选择题上领先，但开放式和基于图像的题目仍是当前模型的难点。

    

    我们推出了HighSchoolBench，这是一个多模态基准数据集，包含9,856道来自24套9至12年级评估与竞赛的真实选择题和开放式题目，覆盖11个学科。该基准保留了题目所需的阅读文章、公式、示意图、图表、地图和表格；其中30.0%为开放式题目，26.7%需要图像。我们构建了一个可复用的处理流水线，结合光学字符识别、针对特定来源的预处理、基于大语言模型的信息提取以及人工校验。我们在零样本和少样本设置下评估了22个指令微调与推理型语言模型及视觉语言模型。结果显示，推理模型在选择题上表现领先，但开放式题目、基于图像的题目以及解答过程类任务仍然困难，且少样本带来的提升并不一致。

    arXiv:2612.20086v1 Announce Type: new  Abstract: We introduce HighSchoolBench, a multimodal benchmark of 9,856 authentic multiple-choice and open-ended questions from 24 Grades 9--12 assessments and competitions across 11 subjects. It preserves required passages, equations, diagrams, charts, maps, and tables; 30.0\% are open-ended and 26.7\% require images. A reusable pipeline combines optical character recognition, source-specific preprocessing, large language model-based information extraction, and human validation. We evaluate 22 instruction-tuned and reasoning language and vision-language models in zero- and few-shot settings. Reasoning models lead on multiple-choice questions, but open-ended, image-based, and worked-solution tasks remain difficult, with inconsistent few-shot gains.
    
[^33]: 口语化查询，正式文档：稠密检索中的语域错配与查询中心枢纽

    Casual Queries, Formal Documents: Register Mismatch and Query-Centred Hubs in Dense Retrieval

    [https://arxiv.org/abs/2612.20045](https://arxiv.org/abs/2612.20045)

    该论文首次系统量化了稠密检索中的语域错配现象：口语化查询检索语言模型生成的正式文档时，在44个数据集-模型组合中的40个出现性能下降，且结果过度集中于靠近查询中心而非语料库中心的“枢纽”文档，揭示了当前嵌入模型对语域差异的敏感性。

    

    稠密检索器越来越多地检索由语言模型撰写的正式文本，而人们则用自己的日常口语进行搜索。当被问及是否要保留帕玛森奶酪皮时，一个人会回答“留着它！”，而由大语言模型撰写的索引则会写“建议保留它”：这是同一个答案的两种语域。我们测量了这种语域错配对检索的影响。我们将四个数据集（SciFact、NFCorpus、FiQA、LoTTE）在保持内容不变的前提下重写为说明性语域和个人语域两种版本，并使用十一个嵌入模型进行检索。口语化查询对正式文档在44个数据集-模型组合中的40个降低了nDCG@10（即前十个结果的质量），并在36个组合中将检索结果集中到少数几个枢纽文档上；而反向的语域错配则不会产生这两种现象。在所有44个组合中，这些枢纽文档都最接近查询的中心，而非标准理论所预测的语料库中心。真实查询同样会受到影响：在LoTTE数据集上，论坛问题在同一答案上的性能损失比搜索查询更大

    arXiv:2612.20045v1 Announce Type: new  Abstract: Dense retrievers increasingly search formal text written by language models, while people search in their own casual words. Asked whether to keep a Parmesan rind, a person answers "Save it!" and an LLM-written index "It is recommended to save it": the same answer in two registers. We measure what this register mismatch does to retrieval. We rewrite four collections (SciFact, NFCorpus, FiQA, LoTTE) into an expository and a personal register with content held fixed, and retrieve with eleven embedding models. Casual queries against formal documents lower nDCG@10, the quality of the top ten results, in 40 of 44 collection-model pairs, and concentrate results on a few hub documents in 36; the reverse mismatch does neither. The hubs lie closest to the centre of the queries, not of the corpus as the standard account predicts, in all 44 pairs. Real queries pay too: on LoTTE, forum questions lose more than search queries on the same answers in al
    
[^34]: HAB：基于真实硬件约束的自然语言到Arduino代码生成基准测试

    HAB: Benchmarking Hardware-Grounded Arduino Code Generation from Natural Language

    [https://arxiv.org/abs/2612.20014](https://arxiv.org/abs/2612.20014)

    该论文提出了HAB基准（434个带硬件标注的真实Arduino项目）和六阶段HAB-REF参考流水线，系统评估了大语言模型将自然语言意图落地为符合真实硬件约束的可编译Arduino代码的能力，发现最佳模型编译率约80%且性能随难度增加而下降。

    

    大型语言模型能够生成看似合理的Arduino程序，但要实现可部署性，还必须将自然语言意图精确落地到具体的元器件、库、API、开发板能力与引脚约束上。我们提出了HAB——一个包含434个真实Arduino项目、带有标准化意图描述和硬件标注的基准，以及HAB-REF——一个能够展示中间落地决策的六阶段参考流水线。我们采用五折折外检索，在全部434个项目上评估了GPT-5.6、Claude Opus 4.6、Llama 4 Maverick和Mistral Medium 3.5。所有项目均在五个上游阶段上进行评分；编译结果则在236个明确目标开发板被冻结工具链支持的项目上报告。在该支持集合中，Claude和GPT的编译成功率分别为80.1%和76.7%，且性能随项目难度上升而下降。一项按难度分层的100个项目消融实验表明，任务分解的效果依赖于具体模型：它提升了GPT在……（原文摘要在此处截断）

    arXiv:2612.20014v1 Announce Type: new  Abstract: Large language models can produce plausible Arduino sketches, yet deployability also requires grounding natural-language intent in exact components, libraries, APIs, board capabilities, and pin constraints. We present HAB, a benchmark of 434 real-world Arduino projects with standardized intents and hardware annotations, and HAB-REF, a six-stage reference pipeline that exposes intermediate grounding decisions. We evaluate GPT-5.6, Claude Opus 4.6, Llama 4 Maverick, and Mistral Medium 3.5 on all 434 projects using five-fold out-of-fold retrieval. All projects are scored on the five upstream stages; compilation is reported on the 236 projects whose explicit board targets are supported by the frozen toolchain. Claude and GPT compile 80.1% and 76.7% of this supported set, respectively, while performance falls with project difficulty. A difficulty-stratified 100-project ablation shows that decomposition is model-dependent: it improves GPT over
    
[^35]: CHIEF：面向电子健康记录表格与临床文本的高效混合式文本到查询执行循环框架

    CHIEF: Cost-Efficient Hybrid Text-to-Query Execution-in-the-loop Framework over EHR Tables and Clinical Notes

    [https://arxiv.org/abs/2612.20006](https://arxiv.org/abs/2612.20006)

    提出了CHIEF框架，通过路由器辅助的执行循环智能体将SQL查询与文本检索统一整合，实现对电子健康记录表格与临床文本的混合查询，并在新基准MIMIC-XQ上显著超越了BlendSQL等现有方法。

    

    临床问题通常需要来自结构化表格和非结构化临床文本的证据，然而现有的自然语言接口通常将SQL生成和文本检索视为两个独立的任务。我们研究查询编写任务，即由大型语言模型（LLM）编写可执行的查询，同时由数据库服务执行检索、过滤、连接和聚合操作。我们提出了MIMIC-XQ，一个包含六种路由的基准测试集，涵盖针对MIMIC-IV和MIMIC-IV-Note的7,883个问题，并附带可执行的标准程序和经过验证的答案。我们提出了高效混合执行循环文本到查询框架（CHIEF），这是一个由路由器辅助的执行循环智能体，集成了PostgreSQL、Elasticsearch和本地连接服务。在一个对齐的100个问题评估中，CHIEF精确回答了全部48个计数类问题，而BlendSQL仅回答了12个；在52个行集类问题上，其宏平均精确率、召回率和F1分别为0.987、0.197和0.305，而BlendSQL仅为0.48（摘要在此处截断）。

    arXiv:2612.20006v1 Announce Type: new  Abstract: Clinical questions often require evidence from structured tables and unstructured notes, yet existing natural-language interfaces usually treat SQL generation and text retrieval as separate tasks. We study query authoring, in which a large language model (LLM) authors executable queries while database services perform retrieval, filtering, joins, and aggregation. We introduce MIMIC-XQ, a six-route benchmark containing 7,883 questions over MIMIC-IV and MIMIC-IV-Note, with executable gold programs and verified answers. We present Cost-Efficient Hybrid Execution-in-the-loop Text-to-Query Framework (CHIEF), a router-assisted, execution-in-the-loop agent that integrates PostgreSQL, Elasticsearch, and a local join service. On an aligned 100-question evaluation, CHIEF answers all 48 count questions exactly, compared with 12 for BlendSQL; on 52 row-set questions, its macro precision, recall, and F1 are 0.987, 0.197, and 0.305, compared with 0.48
    
[^36]: QoSkill：面向QoS感知LLM智能体的技能选择与执行统一框架

    QoSkill: Unifying Skill Selection and Execution for QoS-Aware LLM Agents

    [https://arxiv.org/abs/2612.19887](https://arxiv.org/abs/2612.19887)

    提出QoSkill架构，通过可更新的使用绑定将技能选择与执行统一起来，在选择技能时联合考虑任务需求、使用条件与阅读成本，从而实现QoS感知、高质量且资源高效的LLM智能体任务完成。

    

    使用大型语言模型（LLM）智能体完成复杂任务，需要以高效的资源利用将可复用的能力转化为可靠的结果。技能（Skill）封装了专业知识与工作流程，其交付质量和资源消耗不仅取决于功能相关性，还取决于其对当前需求的适配程度以及执行过程中的使用方式。现有的检索与自主执行方法使智能体能够发现并使用相关技能，然而，选择前对适用性与成本的评估需要与后续行动保持关联，以避免因忽视使用指导而产生的错误交付物和重复工作。我们提出了QoSkill，这是一种服务质量（QoS）感知的智能体架构，通过可更新的使用绑定将技能选择与执行连接起来。在选择技能时，QoSkill综合考虑任务需求、使用条件与阅读成本。在执行……（原文摘要在此处截断）

    arXiv:2612.19887v1 Announce Type: cross  Abstract: Completing complex tasks with large language model (LLM) agents requires turning reusable capabilities into reliable results with efficient resource use. Skills encapsulate specialized knowledge and workflows. Their delivery quality and resource consumption depend not only on functional relevance, but also on suitability for current requirements and how they are used during execution. Existing retrieval and autonomous execution methods enable agents to discover and use relevant Skills. However, pre-selection assessments of applicability and cost need to remain linked to subsequent actions to avoid incorrect deliverables and repeated work caused by overlooked usage guidance. We propose QoSkill, a quality-of-service (QoS)-aware agent architecture that connects Skill selection and execution through updatable use bindings. When selecting Skills, QoSkill jointly considers task requirements, usage conditions, and reading costs. During execut
    
[^37]: Lim-PO：用微调替代强化学习以实现生成式推荐

    Lim-PO: Replacing Reinforcement Learning with Fine-Tuning for Generative Recommendation

    [https://arxiv.org/abs/2612.19841](https://arxiv.org/abs/2612.19841)

    论文证明对于包括GRPO在内的一系列强化学习算法，有监督微调可以在无思考生成式推荐器中以更低成本完全复现其效果，据此提出Lim-PO方法，在训练性能和效率上均取得显著提升。

    

    生成式推荐已成为推荐系统领域的重要研究方向。然而，在对端到端生成式推荐器进行强化学习（RL）对齐时，低信噪比和稀疏奖励限制了强化学习带来的收益。主流观点认为，这些困难可以通过改进强化学习算法或使用排序模型提供额外监督来解决。本文的主要定理表明，对于包括GRPO在内的一系列强化学习算法，有监督微调能够以显著更低的成本在无思考（no-thinking）生成式推荐器中完全复现其效果。其权重由一个仅依赖于非零奖励轨迹概率的函数给出。我们将这类方法称为Lim-PO。实验表明，该方法在训练性能和效率上均有显著提升。这些结果为设计生成式推荐的后训练算法提供了一种新的思路。

    arXiv:2612.19841v1 Announce Type: new  Abstract: Generative recommendation has become an important direction in recommender systems. During reinforcement learning (RL) alignment of end-to-end generative recommenders, however, low signal-to-noise ratios and sparse rewards limit the gains from RL. The prevailing view is that these difficulties can be addressed by improving RL algorithms or by using a ranking model to provide additional supervision.   Our main theorem shows that, for a range of RL algorithms including GRPO, supervised fine-tuning can fully reproduce their effects in no-thinking generative recommenders at substantially lower cost. Its weights are given by a function that depends solely on the probabilities of trajectories with nonzero reward. We call this family of methods Lim-PO. Our experiments demonstrate significant gains in both training performance and efficiency. These results suggest a new approach to designing post-training algorithms for generative recommendation
    
[^38]: 相似但未断言：RELEVER，一个关系证据检索基准

    Similar but Not Asserted: RELEVER, a Benchmark for Relation Evidence Retrieval

    [https://arxiv.org/abs/2612.19826](https://arxiv.org/abs/2612.19826)

    本文提出大规模关系证据检索基准RELEVER，要求系统识别明确断言实体间关系事实的段落而非仅表面相似的内容，评估发现现有最佳检索器性能也严重受限（Precision@R仅0.245），且通用检索排行榜无法预测该任务表现。

    

    高风险应用需要为特定关系事实检索文本证据，而非宽泛的主题相似性。然而，标准检索基准关注一般语义相关性，掩盖了稠密模型无法过滤掉表面相似干扰项的问题。为弥补这一空白，我们提出了RELEVER，一个大规模形式化关系证据检索的基准。系统不能依赖宽泛的语义匹配，而必须识别明确断言实体间目标关系事实的段落。RELEVER涵盖1,100个查询，跨越108万个英文维基百科段落，产生了超过224万个由经过人工验证的LLM裁判标注的查询-段落对。对18个有竞争力的检索器和10个重排序器的评估揭示了严重的性能瓶颈：表现最佳的检索器ColBERTv2的Precision@R仅为0.245，且通用检索排行榜无法预测该任务的性能表现。

    arXiv:2612.19826v1 Announce Type: new  Abstract: High-stakes applications demand retrieving textual evidence for specific relational facts rather than broad topical similarity. However, standard retrieval benchmarks focus on general semantic relevance, masking dense models' inability to filter out superficially similar distractors. To address this gap, we introduce RELEVER, a benchmark formalizing RELation EVidence Retrieval at scale. Instead of relying on broad semantic matching, systems must identify passages that explicitly assert a targeted relational fact between entities. RELEVER spans 1,100 queries over 1.08M English Wikipedia paragraphs, producing over 2.24M query-passage pairs annotated by a human-validated LLM judge. Evaluating 18 competitive retrievers and 10 rerankers reveals a severe performance ceiling, where the top retriever, ColBERTv2, achieves a Precision@R of only 0.245, while general retrieval leaderboards fail to predict task performance. Ultimately, RELEVER expose
    
[^39]: 大语言模型中的近似命中上下文污染与语言非对称证据仲裁

    Near-Miss Context Contamination and Language-Asymmetric Evidence Arbitration in LLMs

    [https://arxiv.org/abs/2612.19806](https://arxiv.org/abs/2612.19806)

    本文揭示了大语言模型在检索增强生成中的两类生成器端失败：真实但无关的“近似命中”上下文会在无直接矛盾时引发干扰项采纳，而当英语与当地语言证据冲突时，模型的语言偏好依赖于其所属模型家族。

    

    检索增强生成假设语言模型能够利用相关上下文，同时拒绝语义相关但不具证据性的上下文。此外，多语言检索还引入了第二个假设：当证据以不同语言出现时，模型会根据事实内容而非语言线索进行仲裁。我们将这两个假设作为生成器端的失败加以测试，以理解模型如何跨语言绑定、比较和信任证据。我们首先研究“近似命中污染”，即添加关于邻近实体的、真实且关系匹配的上下文，但该上下文并不能回答目标问题。在Mintaka和PopQA数据集上，这种上下文在任何直接矛盾被引入之前就会提高干扰项的采纳率，且该效应在所有被测模型和语言中均持续存在。随后，我们研究语言证据仲裁，即英语证据与当地语言证据相冲突的情形。我们发现语言偏好依赖于模型家族。GPT-5.4-mini（摘要在此处被截断）

    arXiv:2612.19806v1 Announce Type: new  Abstract: Retrieval-augmented generation assumes that language models can use relevant context while rejecting semantically related but non-evidential context. Further, multilingual retrieval adds a second assumption that when evidence appears in different languages, models arbitrate by factual content instead of language cues. We test both these assumptions as generator-side failures to understand how models bind, compare, and trust evidence across languages. We first study near-miss contamination where we add true, relation-matched context about a nearby entity that does not answer the target question. Across Mintaka and PopQA, this context raises distractor adoption before any direct contradiction is introduced, and the effect persists across every tested model and language.   We then study language evidence arbitration where English and local-language evidence disagree. We find that language preference is model-family dependent. GPT-5.4-mini l
    
[^40]: FacetRec：为序列推荐组合偏好切面

    FacetRec: Composing Preference Facets for Sequential Recommendation

    [https://arxiv.org/abs/2612.19766](https://arxiv.org/abs/2612.19766)

    FacetRec 从用户历史交互中提取互补的偏好切面，并通过 log-sum-exp 组合让每个候选物品从匹配的切面获取支持，在多个数据集上实现最先进的序列推荐性能（Hit@20 最高提升 17.93%）。

    

    用户的交互历史可以通过不同的观察组合支持不同的下一物品。单一的评分向量将每个候选物品都绑定到同一个偏好摘要上。我们提出 FacetRec，它将互补的偏好切面从历史证据传递到候选物品的排序中。锚定于最新上下文状态和历史序列的查询在编码器的最后一层内竞争性地分配证据。Log-sum-exp 组合机制使每个候选物品能够从与其匹配的切面中获得支持。下一物品预测的交叉熵损失对整个模型进行联合训练。我们对证据分配机制进行了刻画，并证明这种组合会诱导出一个目录混合分布，其梯度将目标支持分配到各个切面上。在 Amazon Beauty、Toys、Sports 和 Yelp 数据集上的实验取得了最先进的性能，相比最强基线，Hit@20 最高提升 17.93%，NDCG@20 最高提升 18.47%。切面读出层仅增加 132 个存储参数，并显著降低了测量……

    arXiv:2612.19766v1 Announce Type: new  Abstract: A user's history supports different next items through different combinations of observations. A single scoring vector ties every candidate to the same preference summary. We introduce FacetRec, which carries complementary preference facets from historical evidence to candidate ranking. Queries anchored in the latest contextual state and history mean allocate evidence competitively within the final encoder layer. Log-sum-exp composition lets each candidate draw support from the facets that match it. Next-item cross-entropy trains the entire model jointly. We characterize evidence allocation and show that composition induces a catalog mixture whose gradients distribute target support across facets. Experiments on Amazon Beauty, Toys, Sports, and Yelp achieve state-of-the-art performance, improving Hit@20 by up to 17.93% and NDCG@20 by up to 18.47% over the strongest baselines. The facet readout adds 132 stored parameters and reduces measu
    
[^41]: 神经检索器在印尼语的形态失配问题上会表现不佳吗？

    Do Neural Retrievers Struggle with Morphological Mismatch in Indonesian?

    [https://arxiv.org/abs/2612.19664](https://arxiv.org/abs/2612.19664)

    该研究在印尼语检索基准上评估十四种现成检索方案，发现神经检索器并不会因查询与文档之间的形态失配（同一词根的不同形式）而显著降低性能，从而挑战了“形态丰富的语言需要构建专用检索模型”的常见假设。

    

    专用检索模型常常是为形态丰富、资源较少的语言而构建的，其背后的假设是：现成的多语言模型对这类语言的效果不佳。印尼语是检验这一假设的理想案例：它通过大量前缀和后缀构词，但采用拉丁字母书写，并且在预训练语料中具有良好的覆盖度，因此它形态丰富却并非低资源语言。我们在基于维基百科的 MIRACL-id 和 mr-TyDi-id 数据集上评估了十四种现成检索方案，范围从 BM25 到商业嵌入 API。我们比较了形态失配程度高与低的查询，即查询与其相关段落使用了同一词根的不同形式。结果显示，没有任何神经检索方案在高失配查询上的得分显著低于低失配查询。而作为阳性对照的、去除了印尼语词干提取器的 BM25，在 MIRACL-id 上的得分确实更低，约低 10 个 nDCG@10 点；并且在两个基准上……（原文摘要在此处被截断）

    arXiv:2612.19664v1 Announce Type: cross  Abstract: Dedicated retrieval models are often built for morphologically rich, lower-resource languages, on the assumption that off-the-shelf multilingual models serve them poorly. Indonesian is a good test of that assumption. It builds words with many prefixes and suffixes, but it is written in Latin script and is well represented in pretraining, so it is morphologically rich without being low-resource. We evaluate fourteen off-the-shelf retrieval setups, from BM25 to commercial embedding APIs, on the Wikipedia-based MIRACL-id and mr-TyDi-id collections. We compare queries with high and low morphological mismatch, meaning the query and its relevant passages use different forms of the same root. No neural setup scores significantly lower on high-mismatch queries than on low-mismatch ones. BM25 without its Indonesian stemmer, which we use as a positive control, does score lower on MIRACL-id, by about 10 nDCG@10 points, and on both benchmarks the 
    
[^42]: SAFIB：面向不完整多模态推荐的频谱自适应融合与信息瓶颈方法

    SAFIB: Spectral Adaptive Fusion with Information Bottleneck for Incomplete Multimodal Recommendation

    [https://arxiv.org/abs/2612.19560](https://arxiv.org/abs/2612.19560)

    提出SAFIB框架，将多模态表示分解为模态级频谱带并通过频域信息瓶颈正则化进行自适应融合，有效应对不完整模态场景下的语义错位与跨模态噪声问题。

    

    多模态推荐系统通过利用视觉和文本内容信号来增强协同推荐，然而在现实场景中，由于传感器故障、标注有限以及隐私约束，物品模态数据常常不完整。现有的不完整模态方法主要通过特征补全或不变表示学习来缓解性能下降，但这些方法通常作用于整体模态嵌入，无法刻画缺失条件下细粒度频谱分量的不均衡可靠性，使得语义错位与跨模态噪声问题在很大程度上未被充分探索。为解决这些局限，我们提出SAFIB——一个由频域信息瓶颈正则化的频谱自适应融合框架。SAFIB将图增强的多模态表示分解为模态级的频谱带，其中不同阶次的频率分量捕获语义信号（原文摘要在此处截断）。

    arXiv:2612.19560v1 Announce Type: new  Abstract: Multimodal recommender systems enhance collaborative recommendation by exploiting visual and textual content signals, yet item modalities are frequently incomplete in real-world scenarios due to sensor failures, limited annotations and privacy constraints. Existing incomplete-modality methods mitigate performance degradation mainly via feature completion or invariant representation learning. However, they typically operate on holistic modality embeddings and fail to characterize the uneven reliability of fine-grained spectral components under missing conditions, leaving semantic misalignment and cross-modal noise largely underexplored. To address these limitations, we propose SAFIB, a spectral adaptive fusion framework regularized by a frequency-domain information bottleneck. SAFIB decomposes graph-enhanced multimodal representations into modality-wise spectral bands, where frequency components of different orders capture semantic signal
    
[^43]: 论职业的相似性

    On the Similarity of Occupations

    [https://arxiv.org/abs/2612.19405](https://arxiv.org/abs/2612.19405)

    本文提出了一种结合词汇相似性与语义相似性这两类互补度量的职业相似性衡量方法，能够稳健地判断两个职业表述是否指代密切相关的职业。

    

    我们如何衡量两个职业之间的相似性？这一问题与职业教育和培训（VET）以及劳动力市场研究中的众多应用密切相关。诸如职位名称的自动分类、从文本文档中提取职业、或职业术语分析等方法，都需要在后台借助相似性度量；它们必须能够稳健地判断两个职业表述是否指代密切相关的职业。本文提出了一种衡量职业相似性的方法，同时考虑了两类互补的相似性：词汇相似性和语义相似性。词汇相似性刻画的是两个职业名称在字符串表示层面的相似程度，可用于处理拼写变体、排版错误和细微差异。例如，electrician 与 electricain（含拼写错误）……

    arXiv:2612.19405v1 Announce Type: new  Abstract: How can we measure the similarity of two occupations? This question is relevant for a wide range of applications in vocational education and training (VET) and labor-market research. Methods for the automatic classification of job titles, the extraction of occupations from textual documents, or the analysis of vocational terminology all require a similarity metric in the background; they must be able to robustly determine whether two occupational expressions refer to closely related occupations or not.   In this paper, we propose an approach for measuring the similarity of occupations, taking into account two complementary types of similarity: lexical and semantic similarity. Lexical similarity captures how similar two occupational titles are with respect to their string representations. It is useful for handling spelling variants, typographical errors, and minor differences. For example, electrician and electricain (including a typo) ha
    
[^44]: 1STAR：面向操作员中心的交互式视频事件检索系统的叙事故事结构化

    1STAR: Narrative Story Structuring for Operator-Centric Interactive Video Event Retrieval System

    [https://arxiv.org/abs/2612.19079](https://arxiv.org/abs/2612.19079)

    1STAR系统通过将OCR和ASR文本结构化为叙事故事单元（片头、主体、插播、片尾），并用单一长上下文嵌入索引取代多编码器排名融合，自动化了交互式视频检索中的操作摩擦，将R@50从86.5%提升至94.0%，同时保留操作员的控制权。

    

    在时间压力下进行交互式视频事件检索给操作员和引擎都带来了负担：查询必须精简以适应编码器，模态需要不断开启和关闭，还需要记住非目标片段。我们提出1STAR，通过两种方式默认自动化这些摩擦点，同时保留操作员的控制权。第一，叙事故事模态：Gemini 3.8 Flash将OCR和ASR文本结构化为片头（Intro）、主体（Main）、插播（Bump）和片尾（Outro）单元，取代嘈杂的独立文本通道。在WeMM系统中，原始的OCR和ASR通道会稀释排名，将R@50从86.5%降低到79.0%；而合成的故事通道将其提升到94.0%。同样的单元还驱动故事级别的去重和提交防护机制；在100个手工标记的插播片段上，开始和结束误差总和最多为3秒（其中88个在1秒以内）。第二，一个长上下文嵌入索引接受未经修剪的提示，取代三个双编码器的排名融合。在200个团队编写的已知条目查询上（英文翻译……摘要在此处截断）。

    arXiv:2612.19079v1 Announce Type: new  Abstract: Interactive video event retrieval under time pressure burdens the operator as well as the engine: queries must be trimmed to fit the encoder, modalities switched on and off, and non-target segments remembered. We present 1STAR, automating these frictions by default while preserving operator control, in two ways. First, a narrative Story modality: Gemini 3.8 Flash structures OCR and ASR into Intro, Main, Bump and Outro units, replacing noisy separate text lanes. Added to WeMM, raw OCR and ASR lanes dilute ranking and lower R@50 from 86.5% to 79.0%; the synthesized Story lane raises it to 94.0%. The same units drive story-level deduplication and submission guardrails; on 100 hand-marked bumpers, start and end errors sum to at most 3 s (88 within 1 s). Second, one long-context embedding index (WeMM-Embedding-2B) accepts untrimmed hints in place of a rank fusion of three dual-encoders. On 200 team-written known-item queries (English translat
    
[^45]: PoliRAG-Bench：一个面向波兰语引用感知检索增强生成的多领域基准测试

    PoliRAG-Bench: A Multi-Domain Benchmark for Citation-Aware Retrieval-Augmented Generation in Polish

    [https://arxiv.org/abs/2612.19069](https://arxiv.org/abs/2612.19069)

    提出了波兰语多领域引用感知RAG评估基准PoliRAG-Bench，结合规则与LLM-as-a-Judge双轨评估机制，并揭示模型规模并不能预测RAG性能。

    

    我们提出了一个用于评估波兰语检索增强生成（RAG）系统的多领域基准测试，涵盖行政、金融、法律和百科全书等领域。该基准测试提供了横跨六个数据集的人工标注实例，每个数据集均配备支持基于规则评估和LLM-as-a-Judge评估的标注。基于规则的快速指标可以确定性地检查答案内容、引用和拒答行为，无需外部评判者。LLM-as-a-Judge指标则评估答案的正确性和简洁性，弥补了基于规则评估不足的情况。我们评估了参数量从8B到671B的十一个语言模型，发现仅凭模型规模并不能预测其性能。该基准测试填补了波兰语RAG研究的空白，是对现有信息检索和问答基准的补充。我们还提供了一个可扩展的标注模式，可适配不同的领域。

    arXiv:2612.19069v1 Announce Type: cross  Abstract: We present a multi-domain benchmark for evaluating retrieval-augmented generation (RAG) systems in Polish, covering administrative, financial, legal, and encyclopedic domains. The benchmark provides human-annotated instances across six datasets, each equipped with annotations that enable both rule-based and LLM-as-a-Judge evaluation. Fast rule-based metrics deterministically check answer content, citations, and refusal behavior without requiring an external judge. LLM-as-a-Judge metrics assess answer correctness and conciseness, covering cases where rule-based evaluation is insufficient. We evaluate eleven language models ranging from 8B to 671B parameters and find that model size alone does not predict performance. The benchmark fills a gap in Polish RAG research as a complement to existing information retrieval and question answering benchmarks. We also provide an extensible annotation schema that can be adapted to different domains 
    
[^46]: 一个模型，两种查询世界：网易云音乐统一关键词与自然语言查询理解

    One Model, Two Query Worlds: Unifying Keyword and Natural-Language Query Understanding at NetEase Cloud Music

    [https://arxiv.org/abs/2612.16518](https://arxiv.org/abs/2612.16518)

    网易云音乐提出OneModel——一个自研的40亿参数生成模型，通过音乐领域持续预训练、验证式查询扩展合成和门控消费先验检索，在统一架构下同时实现关键词查询解析与自然语言语义扩展，解决了信号不对称、跨源差异及语义与检索效用错位三大挑战。

    

    网易云音乐通过基于BERT的主搜索流水线处理短关键词查询，其改写能力有限；而自然语言请求则由MusicMind处理，后者依赖高延迟的外部大语言模型，且在长尾音乐实体上表现较弱。统一这两种范式面临三大挑战：(1) 信号不对称——主搜索缺乏扩展标签，而MusicMind仅有稀疏的查询级消费日志；(2) 两个数据源在数据量、难度和标注噪声上存在差异；(3) 语义合理性与检索效用之间的错位，端到端强化学习存在损害核心解析能力的风险。我们提出OneModel，一个自托管的40亿参数生成模型，在统一模式下同时实现核心查询解析（意图、结构化约束、核心关键词）和多路径语义扩展。它通过经过验证的宽泛查询扩展合成和门控消费先验检索来衔接两个接口，并通过音乐领域持续预训练（CPT）注入曲库知识……

    arXiv:2612.16518v1 Announce Type: new  Abstract: NetEase Cloud Music serves short keyword queries via a BERT-based Main Search pipeline with limited rewriting, and natural-language requests via MusicMind using high-latency external LLMs weak on long-tail music entities. Unifying both faces three challenges: (1) asymmetric signals, as Main Search lacks expansion labels while MusicMind has sparse query-level consumption logs; (2) cross-source disparities in volume, difficulty, and annotation noise; and (3) misalignment between semantic plausibility and retrieval utility, where end-to-end RL risks degrading core parsing. We introduce OneModel, a self-hosted 4B generative model unifying core query parsing (intent, structured constraints, core keywords) and multi-path semantic expansion in one schema. It bridges both interfaces via verified broad-query expansion synthesis and gated consumption-prior retrieval, and injects catalog knowledge through music-domain continual pretraining (CPT) wi
    
[^47]: LTV-GPT：一种面向任意时间跨度客户生命周期价值预测的生成式框架

    LTV-GPT: A Generative Framework for Any-Horizon Customer Lifetime Value Prediction

    [https://arxiv.org/abs/2612.11153](https://arxiv.org/abs/2612.11153)

    该论文提出LTV-GPT生成式框架，通过显式建模每日价值轨迹并解决价值离散化损失、曝光偏差及逐点目标函数等三大挑战，实现用单个模型预测任意时间跨度的客户生命周期价值。

    

    客户生命周期价值（LTV）是用户在与企业的整个关系期间所产生的总价值。大多数现有的LTV方法直接对预定义时间跨度的累计价值进行回归，将底层的每日价值轨迹压缩为端点目标。与之相比，生成式范式显式地建模未来价值轨迹，使单个模型能够推导出预测窗口内任意时间跨度的累计LTV。然而，这种建模方式带来了三个挑战。第一，基于token的自回归生成需要对连续的每日价值进行离散化，但标准的分类损失忽略了不同价值区间之间的数值距离。第二，教师强制通过训练与推理之间的不匹配造成曝光偏差，而零膨胀和长尾的价值分布放大了由此产生的误差传播。第三，逐点的每日目标函数即使……（摘要在此处截断）

    arXiv:2612.11153v1 Announce Type: cross  Abstract: Customer lifetime value (LTV) is the total value a user generates throughout their relationship with a business. Most existing LTV methods directly regress cumulative value at predefined horizons, compressing the underlying daily value trajectory into endpoint targets. In contrast, the generative paradigm explicitly models the future value trajectory, enabling a single model to derive cumulative LTV at any horizon within the prediction window. However, this formulation introduces three challenges. First, token-based autoregressive generation requires discretizing continuous daily value, but the standard categorical loss ignores numerical distances between value bins. Second, teacher forcing creates exposure bias through a train-inference mismatch, while the zero-inflated and long-tailed value distribution amplifies the resulting error propagation. Third, pointwise daily objectives penalize small shifts in purchase timing even when the 
    
[^48]: 高效且有效：基于即插即用重构式晚期交互的视觉文档检索

    Efficient yet Effective: Visual Document Retrieval via Plug-and-Play Reconstructive Late Interaction

    [https://arxiv.org/abs/2612.10866](https://arxiv.org/abs/2612.10866)

    提出ReLI框架，一种面向冻结多向量视觉文档检索模型的即插即用方法，用稀疏页面-令牌代码替代密集语料库嵌入，并在MaxSim评分前对代码进行解码重构，在显著降低存储与计算成本的同时持续提升检索排序精度。

    

    多向量视觉文档检索（VDR）模型使用晚期交互进行细粒度的查询-页面匹配，但密集的页面-令牌存储和全语料库范围内的MaxSim计算代价高昂。近期工作使用稀疏自动编码器（SAE）将密集的令牌嵌入编码为稀疏代码，并直接在稀疏空间中执行最终的晚期交互评分，从而降低语料库存储和每次比较的成本。然而，全语料库范围的令牌评分依然昂贵，且严格的稀疏预算会扭曲用于排序的令牌相似度。我们发现这些稀疏代码保留了足够的关联信息用于候选检索，而在执行MaxSim之前对相同代码进行解码能够持续改善最终排序结果。受这些发现的启发，我们提出了重构式晚期交互（ReLI），这是一个面向冻结多向量VDR骨干网络的即插即用框架。ReLI用稀疏的页面-令牌代码替代密集的语料库嵌入，并通过页面级别的稀疏（原文摘要此处截断）

    arXiv:2612.10866v1 Announce Type: new  Abstract: Multi-vector visual document retrieval (VDR) models use late interaction for fine-grained query-page matching, but dense page-token storage and corpus-wide MaxSim are costly. Recent work uses sparse autoencoders (SAEs) to encode dense token embeddings as sparse codes and performs final late-interaction scoring directly in the sparse space, reducing corpus storage and per-comparison cost. However, corpus-wide token scoring remains expensive, and tight sparsity budgets distort the token similarities used for ranking. We find that the codes preserve enough relevance information for candidate retrieval. Decoding the same codes before MaxSim consistently improves final ranking. Motivated by these findings, we introduce Reconstructive Late Interaction (ReLI), a plug-and-play framework for frozen multi-vector VDR backbones. ReLI replaces dense corpus embeddings with sparse page-token codes and retrieves candidate pages through a page-level spar
    
[^49]: 面向物品对物品推荐学习语义与共参与感知的嵌入表示

    Learning Semantic and Co-engagement Aware Embedding for Item-to-Item Recommendation

    [https://arxiv.org/abs/2612.10396](https://arxiv.org/abs/2612.10396)

    该论文提出一种基于多模态大语言模型的多任务学习嵌入方法，通过批内对比学习与物品对共参与推理相结合，使物品嵌入同时感知语义内容与用户行为协同信号，从而提升物品对物品推荐的效果。

    

    物品对物品推荐检索并推荐与用户之前交互过的物品相关的物品，其有效性取决于物品嵌入。除了捕捉物品的语义内容之外，高质量的嵌入还应编码反映在用户行为中的协同信号。具体而言，当两个物品可能吸引相似的用户参与时，即使它们的内容并不相似，嵌入也应使它们彼此接近。为此，我们提出了一种基于多模态大语言模型（MLLM）的物品对物品嵌入模型，并在包含两个互补目标的多任务学习框架下进行训练。主要任务是一个批内对比学习模块，从精心筛选的正样本物品对中学习物品表示；辅助任务要求模型对一对物品进行推理，共同考虑它们的语义关系及其他信号，并预测该物品对是否可能表现出共参与行为。

    arXiv:2612.10396v1 Announce Type: new  Abstract: Item-to-item (I2I) recommendation retrieves and recommends items related to those a user has previously engaged with. Its effectiveness depends on item embeddings. Beyond capturing the semantic content of an item, a high-quality embedding should also encode the collaborative signals reflected in user behavior. Specifically, it should place two items close when they are likely to attract similar engagement, even if their content is not similar.   To this end, we propose an I2I embedding model built on a multimodal large language model (MLLM) and trained under a multi-task learning framework with two complementary objectives. The primary task is an in-batch contrastive learning module that learns item representations from carefully curated positive item pairs. The auxiliary task asks the model to reason over a pair of items, jointly considering their semantic relationship and other signals, and to predict whether the pair is likely to exhi
    
[^50]: 基于教学感知引导的自纠错离散扩散学习路径推荐

    Learning Path Recommendation via Self-Corrective Discrete Diffusion with Pedagogically Aware Guidance

    [https://arxiv.org/abs/2612.10336](https://arxiv.org/abs/2612.10336)

    该论文提出LPR-Diff，一种将学习路径推荐表述为序列填充问题的自纠错离散扩散框架，通过教学结构感知训练与引导采样实现灵活的生成顺序和早期决策修正，从而生成教学上更合理的学习路径。

    

    学习路径推荐（LPR）是在线教育中的一项核心任务，旨在为每个学习者提供适合其知识状态和目标的学习项目序列。现有方法以固定的从左到右顺序逐步构建学习路径，这种自回归特性无法优先考虑教学上重要的位置，并导致错误在路径上不断累积。为了解决这些局限性，我们提出了LPR-Diff，这是一种新颖的自纠错离散扩散框架，将LPR表述为序列填充问题，实现了灵活的生成顺序以及对早期决策的修订能力。在该框架基础上，我们引入了两个组件以生成教学上合适的路径：教学结构感知训练将学习项目之间的概念相似性和先修关系纳入建模，引导采样则倾向于朝向能够提高目标掌握程度并匹配每个学习者特点的概念进行生成。

    arXiv:2612.10336v1 Announce Type: cross  Abstract: Learning Path Recommendation (LPR) is a central task in online education that aims to provide sequences of learning items tailored to each learner's knowledge state and goals. Existing methods construct learning paths step by step in a fixed left-to-right order. This autoregressive nature cannot prioritize pedagogically important positions and causes errors to accumulate over the path. To address these limitations, we propose LPR-Diff, a novel self-correcting discrete diffusion framework that formulates LPR as a sequence infilling problem, enabling flexible generation order and revision of earlier decisions. Building on this framework, we introduce two components for educationally appropriate paths: pedagogical structure-aware training incorporates conceptual similarity and prerequisite relations among learning items, and guidance sampling favors generation toward concepts that improve mastery of the target goals and match each learner
    
[^51]: 诊断LLM增强序列推荐中的跨域增益

    Diagnosing Cross-Domain Gains in LLM-Enhanced Sequential Recommendation

    [https://arxiv.org/abs/2612.09812](https://arxiv.org/abs/2612.09812)

    本文提出一个诊断框架，发现LLM增强序列推荐的性能提升主要来自LLM语义嵌入（尤其在长尾物品上），而跨域迁移带来的额外增益较小且不稳定，在多重比较校正后用户匹配与源域语义对应均无显著效应。

    

    大语言模型（LLM）嵌入能够为交互历史稀疏的物品提供语义信息，但LLM增强的跨域推荐器所带来的性能提升本身并不能证明模型学到了可迁移的用户偏好。我们研究了在LLM物品嵌入保持固定的情况下，源域行为数据所带来的附加价值。我们的诊断框架涵盖物品适配器、共享用户嵌入和混合行为序列等机制，并采用身份置换、语义置换、推理时移除源域、仅用源域做辅助训练以及正则化替换等对照方法。在三对Amazon域的实验中，LLM增强模型相比SASRec带来7.85至10.40个百分点的提升，并在长尾物品上表现出增益，而跨域模型的额外增益则因任务和对比基线的不同而变化。经多重比较校正后，用户匹配或源域语义对应均未呈现出可检测的效应。

    arXiv:2612.09812v1 Announce Type: new  Abstract: Large language model (LLM) embeddings provide semantic information for items with sparse interaction histories, but improvements from LLM-enhanced cross-domain recommenders do not by themselves establish that transferable preferences have been learned. We examine the additional value of source-domain behavior when the LLM item embeddings are fixed. Our diagnostic framework covers item adapters, shared user embeddings, and mixed behavior sequences, using identity permutation, semantic permutation, inference-time source removal, auxiliary-only source training, and regularization replacement controls. For three Amazon domain pairs, LLM-enhanced models yield 7.85-10.40 percentage points over SASRec, delivering long-tail gains, whereas the additional gains of cross-domain models vary across tasks and comparison baselines. With multiple-comparison correction, no detectable effects emerge from user matching or source-domain semantic corresponde
    
[^52]: 迈向高性能多模态发现：评估数字图书馆中的检索效能与运行可扩展性

    Towards High-Performance Multimodal Discovery: Evaluating Retrieval Efficacy and Operational Scalability in Digital Libraries

    [https://arxiv.org/abs/2611.17726](https://arxiv.org/abs/2611.17726)

    该论文提出将数字图书馆页面（同时涵盖文本与图像）转换为数值向量以克服传统倒排索引对视觉语义的“盲区”，并系统评估了这种多模态检索方法的检索效能与运行可扩展性。

    

    拥有数百万册数字化藏书的大型数字存储库是科学与学术发现的重要引擎。然而，随着馆藏规模的不断增长，查找特定的研究或教育材料仍然是一项重大挑战。文本的多模态特性进一步加剧了这一困难，即这些文本将密集的叙述内容与重要的说明性图表、注释示意图以及复杂的版面布局结合在一起。从历史上看，文献发现一直由以倒排索引（如 Lucene 或 Solr）实现的全文本搜索索引提供支持。虽然这些系统在处理文本字符串方面具有良好的可扩展性，但它们对视觉信息的语义细微差别在根本上是“视而不见”的。我们探索了通过将文本转换为数值向量来提升发现能力的好处。通过将页面图像表示为数值向量而非 OCR 提取的文本，并对页面上的文本和图像同时进行这种向量化处理，我们能够同时捕获文本和（视觉）……（摘要在此处截断）

    arXiv:2611.17726v1 Announce Type: new  Abstract: Large-scale digital repositories with million plus digitized volumes serve as vital engines for scientific and scholarly discovery. However, as collections grow, finding specific research or educational material remains a significant challenge. This difficulty is compounded by the multimodal nature of texts, that is, texts which combine dense narrative content with essential illustrative charts, annotated diagrams, and complex layouts. Historically, discovery has been supported by full-text search indexes implemented as inverted indexes (e.g., Lucene or Solr). While these systems scale well for textual strings, they are fundamentally "blind" to the semantic nuance of visual information. We explore the benefit of discovery through texts that have been converted to numerical vectors. By representing page images as numerical vectors rather than OCR-extracted text, and doing so for both text and images on a page, we capture both textual and 
    
[^53]: Lightfoot：具有精确、无模型文档删除功能的图检索增强生成

    Lightfoot: Graph Retrieval-Augmented Generation with Exact, Model-Free Document Deletion

    [https://arxiv.org/abs/2611.11010](https://arxiv.org/abs/2611.11010)

    Lightfoot 是一种图检索增强生成系统，它将图中的每个实体、链接、事实和同义词边都定义为逐段落提取结果的确定性函数，从而实现无需语言模型调用的检索以及作为数据库事务的精确文档删除（在 11,402 段语料库上删除 10% 仅需 14 秒且结果与全新索引完全一致），解决了现有 GraphRAG 系统的模型调用成本和文档删除不精确问题。

    

    基于图的检索增强生成（GraphRAG）提升了多跳问答能力，但已部署的系统还需承担研究对比中很少被测量的成本：查询时的模型调用、图的构建以及正确地删除文档。我们提出了 Lightfoot，这是一种 GraphRAG 系统，其中每个实体、链接、事实和同义词边都是携带块级溯源信息的逐段落提取结果的确定性函数。检索过程无需调用语言模型，索引过程每个段落仅需一次调用，而删除文档则是一个无需模型调用的数据库事务：在包含 11,402 个段落的语料库上删除 10% 的文档仅需 14 秒，之后得到的图与对剩余文档重新构建的新索引完全一致。在一个包含大量近似重复名称的语料库上，HippoRAG 2 的同义词列表上限导致其结果比重建少 565 条边，而 Lightfoot 始终保持精确。在 MuSiQue 和 2WikiMultiHopQA 的保留测试问题上，使用相同的提取、嵌入和答案模型……

    arXiv:2611.11010v2 Announce Type: replace  Abstract: Graph-based retrieval-augmented generation (GraphRAG) improves multi-hop question answering, but deployed systems pay costs that research comparisons rarely measure: model calls at query time, building the graph, and removing documents correctly. We present Lightfoot, a GraphRAG system in which every entity, link, fact and synonym edge is a deterministic function of per-passage extractions that carry chunk-level provenance. Retrieval makes no language-model call, indexing makes one per passage, and deleting a document is a database transaction with no model calls: 14 seconds for 10% of an 11,402-passage corpus, after which the graph is identical to a fresh index of the surviving documents. On a corpus of near-duplicate names, HippoRAG 2's capped synonym lists leave 565 fewer edges than a rebuild, while Lightfoot remains exact. Under identical extraction, embedding and answer models on held-out questions of MuSiQue, 2WikiMultiHopQA an
    
[^54]: 低成本实现网络规模：尾部感知的检索评估

    Web Scale on a Budget: Tail-Aware Retrieval Evaluation

    [https://arxiv.org/abs/2610.17986](https://arxiv.org/abs/2610.17986)

    该论文提出与图库规模无关的“每查询检索难度”指标，证明检索评估服从缩放定律，只需小规模随机采样即可在任意图库规模下估计检索性能，从而避免了为1亿张干扰图像建立完整索引所需的巨大计算与存储开销。

    

    在实例检索中，一种常见做法是不断扩大图库（gallery）规模以提升基准测试的区分能力。一个典型的例子是ILIAS，它添加了多达1亿张干扰图像。通过主干网络对全部1亿张图像进行索引被视为达到可比规模不可避免的代价：每个模型需要数百GPU小时的计算和约200GB的描述符存储，而且每种新方法或消融实验都要重复支付这一代价。我们证明网络规模的索引代价在很大程度上是可以避免的：评估本身服从一个缩放定律。在图库中排名高于正样本的干扰项数量相对于图库规模服从二项分布。我们定义了“每查询检索难度”，这是一个与图库规模无关的量，可以在任意规模下给出检索指标，并证明该量可以从一个小规模随机样本中推导得出。该方法背后的采样排名机制在推荐系统和生物特征识别评估领域早已确立，但此前从未被发展成面向实例检索的、按查询级别可估计的方法。

    arXiv:2610.17986v2 Announce Type: replace-cross  Abstract: A common practice in instance retrieval is to grow the gallery size to improve a benchmark's discrimination capability. One prominent example is ILIAS, which adds up to 100 million distractor images. Indexing all 100M images through the backbone is treated as the unavoidable price of a comparable number: hundreds of GPU-hours and about 200 GB of descriptors per model, paid again for every method or ablation. We show the web-scale indexing price is largely avoidable: evaluation itself obeys a scaling law. The number of distractors that outrank a positive is Binomial in the gallery size. We define the per-query retrieval hardness, a gallery-scale agnostic quantity that yields a retrieval metric at any scale, and demonstrate it can be derived from a small random sample. The sampled-rank machinery behind this is long established in recommender-system and biometric evaluation but was never made per-query and estimable for instance r
    
[^55]: 理解ChatGPT引用：来自跨模型代际生产级网络搜索的证据

    Understanding ChatGPT Citations: Evidence from Production Web Search Across Model Generations

    [https://arxiv.org/abs/2610.15382](https://arxiv.org/abs/2610.15382)

    本研究首次在生产环境下系统观察了ChatGPT Web从查询重写、网页检索到引用选择的完整内部过程，揭示了不同模型代际间的检索行为差异，并发现检索频率、排名和查询重叠度是决定网页是否被引用的关键因素。

    

    ChatGPT Web等生成式引擎会检索网页来回答用户查询，但只有其中一部分会被选为引用参考。这种从检索到引用的过程对生成式引擎优化（GEO）至关重要，然而以往研究主要分析最终响应，对其内部过程及其在不同模型设置下的差异了解较少。为此，我们开展了一项观察性研究，考察ChatGPT Web如何重写查询、检索候选网页并选择引用参考，涵盖从GPT-5.2到GPT-5.5的四种设置（包括Instant即时模式和Thinking思考模式），并在URL、主机名和实体三个层面进行分析。Instant设置下的检索大多为单轮，而GPT-5.4 Thinking经常执行多轮检索，且摘要长度和来源类型的影响也因设置而异。尽管存在这些差异，在多次运行中被更频繁检索到、排名更高或与查询重叠度更大的候选网页更有可能被选为引用。

    arXiv:2610.15382v2 Announce Type: replace  Abstract: Generative engines such as ChatGPT Web retrieve webpages to answer user queries, but only a subset are selected as references. This retrieval-to-citation process matters for generative engine optimization (GEO), yet prior studies mainly analyze final responses, leaving the internal process and its variation across model settings less understood. To this end, we conduct an observational study of how ChatGPT Web rewrites queries, retrieves candidate webpages, and selects references across four settings from GPT-5.2 to GPT-5.5, covering Instant and Thinking modes, at the URL, hostname, and entity levels. The Instant settings remain mostly single-round, while GPT-5.4 Thinking frequently performs multiple retrieval rounds, and the effects of snippet length and source types also vary across settings. Despite these differences, candidates retrieved more often across runs, ranked higher, or overlapping more with the query are more likely to 
    
[^56]: ASIRF：一个面向上下文相关敏感信息脱敏的智能体框架

    ASIRF: An Agentic Framework for Context-Dependent Sensitive Information Redaction

    [https://arxiv.org/abs/2609.29191](https://arxiv.org/abs/2609.29191)

    该论文提出ASIRF智能体框架，通过在推理时从知识库检索领域特定的敏感信息定义，无需重新训练即可适应新领域进行敏感信息脱敏，在85%的模型-领域组合中召回率超越了OpenAI隐私过滤器。

    

    敏感信息是由领域和意图定义的，而非一个通用类别，然而诸如隐私过滤器和命名实体识别器等脱敏系统在训练时便固定了分类体系，导致每进入一个新领域都需要重新训练。我们提出了ASIRF（智能体敏感信息脱敏框架），它在推理时根据输入所属领域从灵活的知识库中检索领域特定的定义，无需重新训练即可适应新领域。我们评估了两种架构——三次调用的多智能体流水线和单智能体变体——涵盖十个小型开源权重模型和八个数据集（包括分布外的虚构领域），并以OpenAI隐私过滤器（OPF）作为基于训练分类器的基线。每个领域仅需数十条专家撰写的定义且不使用任何训练数据，ASIRF在80个模型-领域组合中的68个（85%）上，召回率至少由两种架构之一超过了OPF

    arXiv:2609.29191v1 Announce Type: new  Abstract: Sensitive information is defined by domain and intent, not a universal category, yet redaction systems such as privacy filters and named-entity recognizers fix a taxonomy at training time, requiring retraining for each new domain. We introduce ASIRF (Agentic Sensitive Information Redaction Framework), which retrieves domain-specific definitions based on the input's domain from a flexible knowledge base at inference time, needing no retraining to adapt. Two architectures, a three-call multi-agent pipeline and a single-agent variant, are evaluated across ten small open-weight models and eight datasets, including out-of-distribution fictional domains, against the OpenAI Privacy Filter (OPF) as a trained-classifier baseline. With only a few dozen expert-authored definitions per domain and no training data, ASIRF's recall exceeds OPF's in 68 of 80 model-domain combinations (85 percent), by at least one of the two architectures, with shortfall
    
[^57]: LSREP：一种用于评估对话记忆的纵向状态回放协议，以及作为经审计的本地优先架构的ICE v2

    LSREP: A Longitudinal State-Replay Protocol for Evaluating Conversational Memory, with ICE v2 as an Audited Local-First Architecture

    [https://arxiv.org/abs/2609.16730](https://arxiv.org/abs/2609.16730)

    该论文提出了LSREP纵向评估协议来研究对话记忆的动态演化，并以本地优先记忆中间件ICE v2为案例，证明其在质量与向量RAG相当的同时显著减少检索片段并揭示基线在高密度场景下的灾难性失败。

    

    对话记忆在使用过程中会发生变化，因此仅靠端点问答无法确定持久状态如何积累、老化或纳入修订。我们提出了LSREP，这是一种纵向状态回放评估协议，结合了有序回放、显式生命周期调度、重复探测、演化的参考答案以及机制保真度检查。其架构案例研究是ICE v2，这是一种具有类型化存储、检索融合和动态上下文预算的本地优先记忆中间件。该私有的单用户实例包含1,985轮对话、219个不同探测和跨52个检查点的1,211个探测检查点观察。在三个普通密度数据集上，ICE v2与向量RAG的平均质量差异接近于零，同时选择的片段减少了32%，但估计提示令牌多使用了6.6%。第四个高密度数据集暴露了无预算基线的灾难性失败。保真度审计限制了归因：

    arXiv:2609.16730v1 Announce Type: new  Abstract: Conversational memory changes during use, so endpoint question answering alone cannot establish how a persistent state accumulates, ages, or incorporates revisions. We introduce LSREP, a Longitudinal State-Replay Evaluation Protocol combining ordered replay, explicit lifecycle schedules, repeated probes, evolving reference answers, and mechanism-fidelity checks. Its architectural case study is ICE v2, a local-first memory middleware with typed stores, retrieval fusion, and dynamic context budgets. The private, single-user instantiation contains 1,985 turns, 219 distinct probes, and 1,211 probe-checkpoint observations across 52 checkpoints. On three ordinary-density datasets, ICE v2 has a near-zero mean quality difference from vector-RAG while selecting 32% fewer fragments but using 6.6% more estimated prompt tokens. A fourth, dense dataset exposes catastrophic failures of the unbudgeted baseline. The fidelity audit limits attribution: pr
    
[^58]: FROG：GPU上的高效范围过滤近似最近邻搜索

    FROG: Efficient Range-Filtering Approximate Nearest Neighbor Search on GPUs

    [https://arxiv.org/abs/2608.16491](https://arxiv.org/abs/2608.16491)

    FROG提出了一种面向GPU的全局感知顶点中心索引设计，通过优化邻居候选组织来显著提升范围过滤近似最近邻搜索的效率。

    

    摘要：arXiv:2608.16491v1 公告类型：交叉 摘要：范围过滤近似最近邻搜索（RFANNS）是现代向量数据库中的基本操作。给定一个查询向量$q$和一个数值范围谓词，RFANNS在属性满足范围谓词的对象中返回查询$q$的$k$个近似最近邻（$k$-ANN）。然而，现有的RFANNS方法不适合高吞吐量的GPU执行。CPU索引提供有限的并行可扩展性，通用GPU过滤高度依赖选择性，而基于局部优化子图构建的GPU索引可能导致长搜索轨迹和冗余距离计算。为了解决这些限制，我们提出了FROG，一种面向GPU的RFANNS索引，它用全局感知的顶点中心设计取代了多个局部最优子结构构建。它以一种对GPU友好的结构为每个顶点组织多样化的扩展邻居候选，并快速识别扩展。

    arXiv:2608.16491v1 Announce Type: cross  Abstract: Range-filtering approximate nearest neighbor search (RFANNS) is a fundamental operation in modern vector databases. Given a query vector $q$ and a numerical range predicate, RFANNS returns the $k$-approximate nearest neighbors ($k$-ANN) of the query $q$ among the objects whose attributes satisfy the range predicate. However, existing RFANNS methods are not well suited to high-throughput GPU execution. CPU indexes offer limited parallel scalability, generic GPU filtering is highly selectivity-dependent, and GPU indexes built from locally optimized subgraphs can incur long search trajectories and redundant distance computations. To address these limitations, we present FROG, a GPU-oriented RFANNS index that replaces multiple locally optimal substructure building with a globally aware, vertex-centric design. It organizes diverse expansion neighbor candidates for each vertex in a GPU-friendly structure and rapidly identifies the expansion 
    
[^59]: 通过模型融合实现基于大语言模型的推荐系统中的高效推理

    Towards Efficient Reasoning in LLM-Based Recommender Systems via Model Merging

    [https://arxiv.org/abs/2608.10447](https://arxiv.org/abs/2608.10447)

    本文提出了首个基于模型融合的框架，通过将慢思考与快思考推荐模型合并，以无训练方式在共享参数空间中平衡推荐准确率与推理简洁性，从而降低推理成本。

    

    基于大语言模型的推荐系统正日益采用“慢思考”模型，即在做出预测之前先生成逐步推理，通常比直接进行预测的“快思考”模型取得更高的准确率。然而，这些模型的推理轨迹往往不必要地冗长，增加了推理成本却未能带来相应的准确率提升。现有基于训练的推理压缩方法通常需要高昂的适应成本，而推理时方法则较为脆弱且难以扩展。这些局限性促使模型融合成为一个有前景的无训练方向，可在共享参数空间中的模型之间迁移专业化行为。特别是，将慢思考模型与快思考模型进行融合，为平衡推荐准确率与推理简洁性提供了一种自然的机制。为此，我们提出了据我们所知首个模型融合框架（摘要在此处截断）...

    arXiv:2608.10447v2 Announce Type: replace-cross  Abstract: Large language model-based recommender systems are increasingly adopting slow-thinking models that generate step-by-step reasoning before making predictions, often achieving higher accuracy than fast-thinking models that predict directly. However, their reasoning traces are often unnecessarily verbose, increasing inference costs without commensurate accuracy gains. Existing training-based approaches to reasoning compression often incur substantial adaptation costs, while inference-time methods are brittle and difficult to scale. These limitations motivate model merging as a promising training-free direction for transferring specialised behaviours between models in a shared parameter space. In particular, merging a slow-thinking model with a fast-thinking counterpart provides a natural mechanism for balancing recommendation accuracy and reasoning conciseness. To this end, we propose, to our knowledge, the first model merging fra
    
[^60]: SciSchema.org：用于结构化科学过程描述的多学科模式集合

    SciSchema.org: A Multidisciplinary Collection of Schemas for Structured Scientific Process Descriptions

    [https://arxiv.org/abs/2607.27955](https://arxiv.org/abs/2607.27955)

    本文提出SciSchema.org，一个包含16个专家标注的多学科模式集合，通过大语言模型与领域专家协作的人机回路模式挖掘工作流构建，用于将分散在文献中的科学过程细节结构化，以支持比较、可重复性、重用和自动化。

    

    科学过程通常以异构的文章论述形式描述，比较、可重复性、重用和自动化所需的细节散布在正文、表格、图表、实验协议和补充文件中。我们提出了SciSchema.org，这是一个包含16个专家标注模式的多学科集合，涵盖生物学与生物技术、材料与化学、成像与测量、物理学和心理学等领域。每个模式定义了用于描述过程实例的可重用字段，包括输入、输出、材料、仪器或软件、参数、条件、程序步骤、测量结果以及来源相关信息。这些模式是通过人在回路中的模式挖掘工作流创建的：大型语言模型根据过程规范、科学文章和专家反馈生成候选结构，随后由领域专家构建最终的主模式。

    arXiv:2607.27955v2 Announce Type: replace-cross  Abstract: Scientific processes are often described in heterogeneous article discourse, with details needed for comparison, reproducibility, reuse, and automation dispersed across prose, tables, figures, protocols, and supplementary files. We present SciSchema.org, a multidisciplinary collection of 16 expert-annotated schemas spanning Biology & Biotechnology, Materials & Chemistry, Imaging & Measurement, Physics, and Psychology. Each schema defines reusable fields for describing process instances, including inputs, outputs, materials, instruments or software, parameters, conditions, procedural steps, measurements, and provenance-related information. The schemas were created through a human-in-the-loop schema-mining workflow in which large language models generated candidate structures from process specifications, scientific articles, and expert feedback, followed by domain-expert construction of final master schemas. The dataset contains 
    
[^61]: DynaKRAG：多跳检索增强生成中可学习证据控制的统一框架

    DynaKRAG: A Unified Framework for Learnable Evidence Control in Multi-Hop Retrieval-Augmented Generation

    [https://arxiv.org/abs/2607.06507](https://arxiv.org/abs/2607.06507)

    DynaKRAG提出了一个统一框架，通过学习状态条件策略动态控制证据获取与答案生成，显著提升了多跳RAG的效率与准确性。

    

    多跳检索增强生成（RAG）顺序获取证据，每个文档贡献支持事实、桥梁实体、查询细化或回答问题的充分证据。证据获取可能涉及迭代检索、查询重构、证据评估和充分性检查。我们引入了DynaKRAG，一个统一的证据-动作框架，学习共享的状态条件策略来协调这些操作。在每一步，确定性有效性层构建可执行动作集，学习的延续门在答案生成和进一步证据获取之间选择，学习的优势评分器根据相对于即时答案生成的预测增益对可行证据操作进行排序。所选操作更新共享状态，并可能启用其他操作。在HotpotQA、2Wiki和MuSiQue上，使用Qwen2.5-7B、GPT-4o-mini和Llama-3.1-8B，Dy

    arXiv:2607.06507v2 Announce Type: replace  Abstract: Multi-hop retrieval-augmented generation (RAG) acquires evidence sequentially, with each document contributing supporting facts, bridge entities, query refinements, or sufficient evidence for answering. Evidence acquisition can involve iterative retrieval, query reformulation, evidence assessment, and sufficiency checking. We introduce DynaKRAG, a unified evidence-action framework that learns a shared state-conditioned policy for coordinating these operations. At each step, a deterministic validity layer constructs the executable action set, a learned continuation gate selects between answer generation and further evidence acquisition, and a learned advantage scorer ranks feasible evidence operations by their predicted gain relative to immediate answer generation. The selected operation updates the shared state and may enable additional operations. Across HotpotQA, 2Wiki, and MuSiQue with Qwen2.5-7B, GPT-4o-mini, and Llama-3.1-8B, Dy
    
[^62]: 推荐即生成：在工业规模上统一个性化视频生成与推荐

    Recommendation as Generation: Unifying Personalized Video Generation and Recommendation at Industrial Scale

    [https://arxiv.org/abs/2606.25496](https://arxiv.org/abs/2606.25496)

    提出了推荐即生成新范式，通过共享语义ID将视频表示解耦为内容语义与风格语义，并借助视频生成代理按需生成与用户兴趣精准对齐的个性化视频。

    

    传统的短视频推荐系统将用户兴趣与固定的预制作视频池进行匹配，这限制了其捕捉细粒度和动态偏好的能力。我们提出了推荐即生成，这是一种从推断的用户兴趣按需生成个性化视频的新范式。我们的框架通过共享语义标识符统一了生成式推荐与视频生成，将视频表示解耦为内容语义和创意风格语义，既能对用户兴趣进行细粒度建模，又能可控地生成与兴趣一致的视频。我们进一步开发了视频生成代理，其以推断出的SID为条件，驱动视频创作的分层规划与精化，包括视觉构图、音频对齐和艺术效果增强。为优化该框架，我们有效地引入了一种协同的跨域奖励机制。

    arXiv:2606.25496v2 Announce Type: replace  Abstract: Traditional short-video recommendation systems match user interest to a fixed pool of pre-produced videos, which limits their ability to capture fine-grained and dynamic preferences. We propose Recommendation-as-Generation (RaG), a new paradigm that generates personalized videos on demand from inferred user interest. Our framework unifies generative recommendation and video generation through shared semantic IDs (SIDs), which disentangle video representation into content semantics and creative style semantics, enabling both fine-grained modeling of user interest and controllable generation of interest-aligned videos. We further develop Video Generation Agents (VGAs) that are conditioned on inferred SIDs to drive hierarchical planning and refinement for video creation, including visual composition, audio alignment, and artistic effect enhancement. To optimize the framework, we effectively introduce a synergistic cross-domain reward le
    
[^63]: HoloRec：面向生成式推荐的整体编码与交错推理

    HoloRec: Holistic Encoding and Interleaved Reasoning for Generative Recommendation

    [https://arxiv.org/abs/2606.15331](https://arxiv.org/abs/2606.15331)

    HoloRec 提出了一种内生式思维链生成式推荐机制，通过多粒度嵌套残差量化构建层次化语义编码矩阵并统一表征、推理与生成，同时支持快速预测的非思考模式与交错推理的思考模式。

    

    将推荐任务表述为序列生成的生成式推荐模型，克服了传统级联架构的目标碎片化问题，但现有方法仍存在两方面不足：一是语义表征过于扁平，缺乏支持多步推理的层次化结构；二是依赖外部构建的思维链，这不仅需要高昂的标注成本，而且与生成目标相互脱节。我们提出 HoloRec，这是一种内生式思维链推荐机制，通过多粒度嵌套残差量化构建层次化语义编码矩阵，并以整体重构损失进行优化，从而将表征、推理与生成统一起来。HoloRec 支持两种推理模式：非思考模式利用轻量级的多粒度监督对齐实现快速预测；思考模式则采用交错推理方案来生成思维链序列

    arXiv:2606.15331v2 Announce Type: replace-cross  Abstract: Generative recommendation models that formulate the task as sequence generation overcome the objective fragmentation problem of traditional cascade architectures, yet existing approaches still suffer from flat semantic representations lacking hierarchical structure for multi-step reasoning and an externally constructed chain-of-thought (CoT) that requires expensive annotations and remains disconnected from the generation objective. We propose HoloRec, an endogenous chain-of-thought recommendation mechanism that unifies representation, reasoning, and generation by constructing a hierarchical semantic encoding matrix via multi-granularity nested residual quantization optimized by a holistic reconstruction loss. HoloRec supports two inference modes: a non-thinking mode that uses lightweight multi-granularity supervised alignment for fast prediction, and a thinking mode that employs an interleaved reasoning scheme to generate CoT s
    
[^64]: VERDI：通过分解推理实现基于验证的LLM裁判的单次调用置信度估计

    VERDI: Single-Call Confidence Estimation for Verification-Based LLM Judges via Decomposed Inference

    [https://arxiv.org/abs/2605.11334](https://arxiv.org/abs/2605.11334)

    VERDI无需额外推理调用，通过将验证式评估分解为子检查并从推理轨迹中提取三个结构性信号，实现了对LLM裁判判定结果的可靠单次调用置信度估计，解决了词元对数概率不可用或饱和的问题。

    

    LLM-as-Judge（大语言模型作为裁判）系统被广泛部署用于自动化评估，但实践者缺乏可靠的方法来判断何时应当信任裁判的判定结果。词元对数概率作为标准的事后置信度信号，在许多商业LLM中并不可用，即使可用，在结构化JSON输出下也会在0.999以上饱和，失去区分能力。我们提出了VERDI（验证-分解推理），这是一种从结构化裁判已经生成的推理轨迹中提取置信度的方法，无需任何额外的推理调用。VERDI将每次验证式评估分解为子检查，并从中导出三个结构性信号：步骤-判定一致性、声明级边距和证据接地分数。我们将这些信号与Platt缩放的逻辑回归相结合。在三个公开基准上，VERDI在GPT-4.1-mini上取得了0.72-0.91的AUROC，在GPT-5.4-mini上取得了0.66-0.80的AUROC。在Qwen3.5-4B/9B/27B上（这些模型的答案词元对数概率呈反向校准）……

    arXiv:2605.11334v2 Announce Type: replace-cross  Abstract: LLM-as-Judge systems are widely deployed for automated evaluation, yet practitioners lack reliable methods to know when a judge's verdict should be trusted. Token log-probabilities, the standard post-hoc confidence signal, are unavailable for many commercial LLMs and, even when accessible, saturate above 0.999 with structured JSON output.   We introduce VERDI (VERification-Decomposed Inference), a method that extracts confidence from the reasoning trace a structured judge already produces, with no additional inference calls. VERDI decomposes each verification-style evaluation into sub-checks and derives three structural signals: Step-Verdict Alignment, Claim-Level Margin, and Evidence Grounding Score. We combine them with Platt-scaled logistic regression.   On three public benchmarks, VERDI achieves AUROC 0.72-0.91 on GPT-4.1-mini and 0.66-0.80 on GPT-5.4-mini. On Qwen3.5-4B/9B/27B, where answer-token logprobs are anti-calibrat
    
[^65]: 智能体技能综合综述：分类体系、技术与Applications应用

    A Comprehensive Survey on Agent Skills: Taxonomy, Techniques, and Applications

    [https://arxiv.org/abs/2605.07358](https://arxiv.org/abs/2605.07358)

    该综述提出将“智能体技能”定义为在任务约束下协调工具、记忆与运行时上下文的可复用程序化构件，系统梳理了其分类体系、关键技术与实际应用，以解决LLM智能体在真实世界部署中从零推理带来的低效、易错和难维护问题。

    

    基于大语言模型（LLM）的智能体通过工具、记忆和结构化交互进行推理、规划与行动，正成为自动化复杂工作流的一种有前景的范式。诸如OpenClaw和Claude Code等近期系统体现了从被动响应生成向面向行动的任务执行这一更广泛的转变。然而，随着智能体走向开放式的真实世界部署，对每个任务都依赖从零开始的推理和底层工具调用变得日益低效、易出错且难以维护。本综述从“智能体技能”的视角审视这一挑战，我们将智能体技能定义为在任务特定约束下协调工具、记忆与运行时上下文的可复用程序化构件。在这一视角下，智能体与技能扮演互补角色：智能体负责高层推理与规划，而技能则构成支撑可靠、可复用、可组合执行的操作层。

    arXiv:2605.07358v4 Announce Type: replace  Abstract: Large language model (LLM)-based agents that reason, plan, and act through tools, memory, and structured interaction are emerging as a promising paradigm for automating complex workflows. Recent systems such as OpenClaw and Claude Code exemplify a broader shift from passive response generation to action-oriented task execution. Yet as agents move toward open-ended, real-world deployment, relying on from-scratch reasoning and low-level tool calls for every task become increasingly inefficient, error-prone, and hard to maintain. This survey examines this challenge through the lens of \emph{agent skills}, which we define as reusable procedural artifacts that coordinate tools, memory, and runtime context under task-specific constraints. Under this view, agents and skills play complementary roles: agents handle high-level reasoning and planning, while skills form the operational layer that enables reliable, reusable, and composable execut
    
[^66]: 开放制裁配对：基于大型语言模型的大规模实体匹配

    OpenSanctions Pairs: Large-Scale Entity Matching with LLMs

    [https://arxiv.org/abs/2603.11051](https://arxiv.org/abs/2603.11051)

    本文发布了首个大规模制裁数据实体匹配基准，并证明GPT-4o等大型语言模型显著优于传统规则方法。

    

    arXiv:2603.11051v2 公告类型：替换交叉 摘要：我们发布了OpenSanctions Pairs，这是首个针对制裁和开源情报数据的大规模公开实体匹配基准测试数据集。该数据集包含755,540个专家标注的配对，覆盖超过100万个实体，聚合自45个司法管辖区的293个源数据集。它捕捉了合规数据中的现实世界多样性，涵盖多种语言和书写系统（如拉丁、西里尔、阿拉伯文）、不一致的结构以及随时间变化的来源，比先前的实体匹配基准测试更具异质性。作为基线，我们评估了基于生产规则匹配器（nomenklatura RegressionV1）以及开源和闭源大型语言模型在零样本和少样本设置下的表现，每种情况均在有无MIPROv2提示优化的情况下进行测试，以控制提示敏感性。基于规则的基线达到91.3%的F1分数；GPT-4o以99.0%的F1分数获得最佳结果，而本地可部署的开源模型（DeepSeek-R1-Distill-Qwen-14B）也表现优异。

    arXiv:2603.11051v2 Announce Type: replace-cross  Abstract: We release OpenSanctions Pairs, the first large-scale public benchmark for entity matching on sanctions and OSINT data. The dataset includes 755,540 expert-labeled pairs over 1 million entities, aggregated from 293 source datasets across 45 jurisdictions. It captures real-world diversity in compliance data, spanning multiple languages and writing systems (e.g., Latin, Cyrillic, Arabic), inconsistent structure, and time-varying provenance, and is substantially more heterogeneous than prior entity matching benchmarks. As baselines, we evaluate the production rule-based matcher (nomenklatura RegressionV1) alongside open- and closed-source LLMs in both zero- and few-shot settings, each tested with and without MIPROv2 prompt optimization to control for prompt sensitivity. The rule-based baseline reaches 91.3\% F1; GPT-4o achieves the best result at 99.0\% F1, and a locally deployable open-source model (DeepSeek-R1-Distill-Qwen-14B) 
    
[^67]: KG20C：一个面向链接预测的精选学术知识图谱基准

    KG20C: A Curated Scholarly Knowledge Graph Benchmark for Link Prediction

    [https://arxiv.org/abs/2512.21799](https://arxiv.org/abs/2512.21799)

    本文提出了KG20C，一个从微软学术图谱构建的面向链接预测的精选学术知识图谱基准，具有挑战性且尚未饱和，可作为学术知识图谱研究的可复现资源。

    

    我们提出了KG20C，这是一个用于学术元数据链接预测的精选学术知识图谱基准。KG20C从微软学术图谱（Microsoft Academic Graph）构建而成，通过对顶级计算机科学会议的针对性选择、模式设计以及面向质量的实体和关系过滤。KG20C及早期实验结果源自作者的博士论文。本文将该数据集整合为一个专注于链接预测的基准，包括其设计理念、构建流程、统计数据以及可直接用于基准测试的训练/验证/测试划分。KG20C旨在成为学术知识图谱研究的可复现资源，其评估协议与现有成熟的链接预测基准保持一致。使用代表性嵌入模型进行的基线实验表明，KG20C具有挑战性且尚未饱和。除了作为链接预测基准的直接价值之外，KG20C还可以作为未来研究的基础。

    arXiv:2512.21799v3 Announce Type: replace  Abstract: We present KG20C, a curated scholarly knowledge graph benchmark for link prediction on academic metadata. KG20C is constructed from the Microsoft Academic Graph through targeted selection of leading computer science conferences, schema design, and quality-oriented filtering of entities and relations. KG20C and early experimental results originated in the author's doctoral thesis. This paper consolidates the dataset as a focused link prediction benchmark, including its design rationale, construction pipeline, statistics, and benchmark-ready train/validation/test splits. KG20C is intended as a reproducible resource for scholarly knowledge graph research, with evaluation protocols aligned with established link prediction benchmarks. Baseline experiments with representative embedding models show that KG20C is challenging and not saturated. Beyond its immediate value as a link prediction benchmark, KG20C can serve as a foundation for futu
    
[^68]: CLIP-PING：面向资源受限视觉-语言系统的基于邻近内在邻居引导的轻量级CLIP模型

    CLIP-PING: Lightweight CLIP Models with Proximus Intrinsic Neighbors Guidance for Resource-Constrained Vision-Language Systems

    [https://arxiv.org/abs/2412.03871](https://arxiv.org/abs/2412.03871)

    该论文提出CLIP-PING训练框架，通过自举预训练编码器提取的单模态特征并利用最近邻样本的内在引导来增强跨模态特征对齐，从而在降低GPU内存、计算成本和数据需求的同时提升轻量级视觉-语言模型的性能。

    

    在对比语言-图像预训练（CLIP）取得成功之后，近期的趋势日益转向面向资源受限系统的轻量级视觉-语言模型。然而，当仅依赖单一的图像-文本对比目标时，这类模型往往表现出次优的性能，这凸显了对更有效训练机制的需求，以保证稳健的跨模态特征对齐。在这项工作中，我们提出了CLIP-PING：带邻近内在邻居引导的对比语言-图像预训练，这是一个简单而有效的训练框架，旨在提升轻量级视觉-语言模型的性能，同时降低训练时的GPU内存占用、计算成本以及数据需求。具体而言，CLIP-PING通过对从任意预训练编码器中提取的单模态特征进行自举，利用邻近邻居样本（即最近邻居）的内在引导...

    arXiv:2412.03871v3 Announce Type: replace-cross  Abstract: Beyond the success of Contrastive Language-Image Pre-training (CLIP), recent trends have increasingly marked a shift toward lightweight vision-language models for resource-constrained systems. However, such models often exhibit suboptimal performance when relying solely on a single image-text contrastive objective, spotlighting the need for more effective training mechanisms that guarantee robust cross-modal feature alignment. In this work, we propose CLIP-PING: Contrastive Language-Image Pre-training with Proximus Intrinsic Neighbors Guidance, a simple yet effective training framework designed to improve the performance of lightweight vision-language models while reducing training-time GPU memory and computational cost, as well as data demands. Specifically, CLIP-PING bootstraps unimodal features extracted from arbitrary pre-trained encoders to leverage intrinsic guidance of proximus neighbor samples, i.e., nearest-neighbors (
    
[^69]: 利用文献计量学检测可疑的作者署名与机构归属行为及其对全球科研指标的影响：以14所大学为例

    Using bibliometrics to detect questionable authorship and affiliation practices and their impact on global research metrics: A case study of 14 universities

    [https://arxiv.org/abs/2407.18331](https://arxiv.org/abs/2407.18331)

    本研究通过文献计量学分析发现，14所发文量激增的大学存在第一作者署名率骤降、超高产作者与多机构署名论文激增等可疑署名行为，且这些行为同时推高了其顶级期刊发文和高被引论文比例，可能扭曲全球科研评价指标。

    

    2019年至2023年间，80所高产大学的科研产出增长超过100%，远高于20%的全球平均水平。其中，14所机构的第一作者署名率显著下降，引发了对其署名与机构归属行为的质疑。我们采用文献计量学分析方法，考察了这些大学署名与机构归属动态的变化。主要发现包括：总发文量增长234%，第一作者署名率下降23个百分点，超高产作者数量从23人增至177人。国际合作激增，多所大学的多机构署名论文急剧增加。此外，发表于前10%期刊的论文比例上升了11个百分点，跻身全球前10%高被引论文的比例增长了12个百分点。这些趋势引发了……

    arXiv:2407.18331v2 Announce Type: replace-cross  Abstract: From 2019 to 2023, a subset of 80 highly published universities demonstrated research output increases exceeding 100%, compared to the global average of 20%. Among these, 14 institutions showed significant declines in first authorship rates, raising questions about their authorship and affiliation practices. We employed bibliometric analysis to examine shifts in authorship and affiliation dynamics at these universities. Key findings include a 234% rise in total publications, a 23 percentage point drop in first authorship rates, and an increase in hyperprolific authors from 23 to 177. International collaborations surged, and several universities exhibited sharp rises in multiaffiliated publications. Additionally, the proportion of articles published in top 10% journals increased by 11 percentage points, and the proportion of articles ranked among the world's top 10% most cited grew by 12 percentage points. These trends raise con
    

