# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Q-PAIR: Questions as Predictions for Acquiring and Integrating Relational Evidence in Symbolic World Models](https://arxiv.org/abs/2612.45303) | 提出了Q-PAIR框架，让语言模型在构建符号世界模型时生成关于缺失信息的开放性问题并作为预测，以指导跨文档的证据获取与整合，从而提升多跳问答性能。 |
| [^2] | [Guaranteed Adaptive-K in Recommendations](https://arxiv.org/abs/2612.45122) | 该论文提出K-Adapt框架，能够高效地为每个用户确定动态自适应的推荐数量K，解决了传统固定K值忽视用户需求差异以及穷举搜索计算成本过高的问题。 |
| [^3] | [The Company You Keep: Modeling Product Context for Search Advertising Image Generation](https://arxiv.org/abs/2612.44931) | 该论文提出了一种上下文感知的电商广告图像生成范式，通过建模目标产品与历史共同展示产品所构成的竞争环境来指导图像生成，克服了现有方法仅基于目标产品本身而忽略上下文影响的局限。 |
| [^4] | [When Images Speak with Titles: Cooperative Diffusion and Autoregressive Models for Multimodal Advertisement Generation](https://arxiv.org/abs/2612.44930) | 提出 CoDiA——首个协同扩散-自回归广告生成范式，通过自回归规划器联合生成标题与视觉先验、再由扩散渲染器合成图像，并引入自评估协调机制增强图文协同，实现高点击率的多模态广告生成。 |
| [^5] | [Will This Answer Survive More Search? Forecasting Evidence Fragility in Generative Search](https://arxiv.org/abs/2612.44877) | 该论文提出了“方向性证据脆弱性预测”新任务，构建了基于竞争风险模型的 SIEVE-root 预测器与 SIEVE-Guard 资源分配方法，用于预测生成式搜索答案在进一步搜索后其正确性判定是否、何时及朝哪个方向翻转，并发布了包含 1,200 条声明的 EvidenceSurvivalBench 基准。 |
| [^6] | [K\'iL\'in: An Open Framework for Private AI Assistants](https://arxiv.org/abs/2612.44695) | K'iL'in是一个可完全离线运行的开源框架，让研究人员能够构建保护数据隐私、支持可追溯性和可重复性的私人AI科研助手，并可通过JSON配置和Python插件工具灵活适配不同科学任务。 |
| [^7] | [Retrieval Layers: Fast End-to-End Retrieval with Sparse Attention](https://arxiv.org/abs/2612.44477) | 该论文提出“检索层”——一种端到端可学习的稀疏交叉注意力层，可在潜空间中直接快速查找外部文本，从而取代传统RAG的文本预填充方式，实现更快且支持端到端训练的检索。 |
| [^8] | [Label-Efficient Semantic Annotation of Driving Behavior](https://arxiv.org/abs/2612.44468) | 该论文提出AutoLabel框架，通过知识引导的单一优化目标与大型语言模型的语义推理，直接从原始传感器数据中自动发现并标注驾驶行为，仅需一次性提供行为分类体系和专家规则，无需实例级人工标注。 |
| [^9] | [Weaving the Web at Scale: A Data Probing Study on Document Relations for Long-Context and Beyond](https://arxiv.org/abs/2612.44256) | 该论文构建了包含5.93亿文档和87亿次超链接的WebGraph，并用LLM裁判系统比较超链接与密集检索两种文档连接方式，发现仅约半数超链接提供真正互补信息、37%的检索邻居高度重叠，进而提出基于裁判标签训练的边评分器将高重叠比例降至14%，为长上下文模型的训练数据构建提供了更高质量的文档关系连接方案。 |
| [^10] | [Pushes in a Burst Share Their Clicks: Randomized Evidence from a Notification Filter](https://arxiv.org/abs/2612.44087) | 该论文通过推送过滤器中的随机留存实验首次量化了社交网络中突发推送之间的点击替代效应，发现一条推送实际新增的点击量仅为其被计入点击量的40%，且其对后续推送点击的挤占效应仅持续一到两小时，远短于朴素日志对比所得出的估计。 |
| [^11] | [Learning to Walk Knowledge Graphs for Long-Document Retrieval](https://arxiv.org/abs/2612.44061) | 该论文提出一种循环交叉编码器架构，通过在按主题组织文本块并捕获其语义关系的知识图谱上学习遍历策略，检索出因条件相关性而被稠密检索遗漏的证据，召回率比稠密检索和图增强基线高出30%。 |
| [^12] | [Blocking Is Not Enough: Real-Time Item Filtering for Generative Recommendation](https://arxiv.org/abs/2612.44000) | 提出一种无需训练的购买频率查找表方法，在束搜索中将分支得分乘以其最佳可用物品的占比，从而在大量物品不可用时将生成式推荐器的Recall@10平均提升10-23%，性能接近穷举搜索。 |
| [^13] | [Auditing RAG and Agent-Memory Evaluations with Measured Error Rates](https://arxiv.org/abs/2612.43880) | 本文提出开源审计工具ProvGauge，通过无文档准确率测量、评判器审计和同等token预算对比三个诊断模块来检测RAG与智能体记忆评估中的误导性问题，并在已知答案的案例上实测了各诊断的错误率。 |
| [^14] | [Responsible Consumption as an Information and Communication Problem for Search Engines](https://arxiv.org/abs/2612.43558) | 该进行中的研究将负责任消费“态度与行为脱节”的差距重新框定为搜索引擎面临的挑战，提出了信息问题（相关证据能否被找到）与传播问题（证据能否被理解、信任并用于决策）的双重框架，并探讨了对话式购物助手如何支持价值驱动的负责任消费搜索。 |
| [^15] | [Decision Models in Web Crawling: A Case Study on Low-Resource Languages](https://arxiv.org/abs/2612.43458) | 该论文构建了覆盖60种语言的 GlotCrawl-60 爬取基准，证明无需训练数据的通用决策模型可显著提升低资源语言聚焦爬虫的效果——找到的目标语言页面数量达广度优先爬虫的1.38倍，并揭示了廉价链接评分器在此类场景下的不足。 |
| [^16] | [Beyond Two-Tower, Back to Local: Reproducing and Benchmarking ContextGNN for Top-K Recommendation](https://arxiv.org/abs/2612.43341) | 本文复现并基准测试了 ContextGNN 在静态 Top-K 推荐上的性能，通过在更多数据集上分离评估其局部与全局分支，揭示了该模型在此任务上的局限及各分支的贡献。 |
| [^17] | [Mitigating Reward Hacking in LLM-based Recommendation: A Preference Optimization Approach](https://arxiv.org/abs/2612.43339) | 本文从梯度视角揭示了DPO等偏好优化方法中的ε-不敏感区域会导致奖励劫持与排序错位问题，并提出了一种利用伪负样本的模拟偏好优化方法SIRIUS来缓解基于大语言模型推荐系统中的奖励劫持。 |
| [^18] | [Small Vectors, Lost Meaning: Why Embedding Compression Reverses Fine-Grained Decisions that Benchmarks Miss](https://arxiv.org/abs/2612.43014) | 该论文揭示嵌入压缩虽在基准测试上几乎无损，却会翻转多达30%的细粒度语义决策（如否定判断），原因在于细粒度决策所依赖的间隔比粗粒度任务小10-100倍，是现有基准无法检测的隐性语义损伤。 |
| [^19] | [DriveMem: Graph Memory for Experience-Guided Trajectory Selection in Autonomous Driving](https://arxiv.org/abs/2612.42869) | 提出DriveMem图记忆框架，通过将历史成功选择经验组织为以驾驶条件索引的原型，结合残差评论家和风险门控机制，实现自动驾驶中多模态轨迹提案的经验引导式安全选择。 |
| [^20] | [The Shape of Robustness: Understanding and Mitigating Corpus Poisoning Through Embedding Geometry](https://arxiv.org/abs/2612.42831) | 本文揭示了检索器嵌入空间的几何特性（低内在维度、高均匀性、低中心性）与语料库投毒易感性之间的关联，并据此提出了训练时对比微调防御方法HEART，通过重塑嵌入空间来增强检索系统的鲁棒性。 |
| [^21] | [SAGE-I: Salience-Aware, Geometry-Free Compression of Multi-Vector Document Indexes](https://arxiv.org/abs/2612.42790) | SAGE-I提出了一个免几何信息、与查询无关的多向量文档索引压缩框架，通过从MaxSim归因中蒸馏训练轻量级显著性预测头来识别重要补丁，从而大幅降低迟交互视觉文档检索的索引与检索成本。 |
| [^22] | [SMARTool: Structured Memory-Augmented Retrieval for Realistic Multi-Turn Tool Selection](https://arxiv.org/abs/2612.42692) | 该论文提出SMARTool框架，将多轮交互历史组织为类型化、可独立选择的记录，并通过反事实效用学习（CUL）借助冻结教师模型衡量每条记录对目标工具召回的贡献来训练轻量检索模型，从而在长历史与易混淆工具的现实场景下实现更准确的多轮工具选择。 |
| [^23] | [FlowBD-R1: Ontology-guided evidence retrieval for redox flow-battery research](https://arxiv.org/abs/2612.42468) | FlowBD-R1是一种将本体引导知识图谱与混合文本检索相结合的检索增强生成系统，在氧化还原液流电池研究问答任务中以93.3%的自动评分通过率优于纯文本RAG和单独使用的语言模型。 |
| [^24] | [DriftSID-Bench: Measuring Semantic-ID Codebook Drift, Head-vs-Cold Trade-Offs, and Serving Physics in Generative Recommendation](https://arxiv.org/abs/2612.42339) | 该论文提出DriftSID-Bench——首个严格因果的开源生成式推荐基准，通过在评估窗口前冻结SID分词器消除了现有离线评估中的未来数据泄露问题，从而能够真实量化语义ID码本漂移、头部与冷启动权衡及线上服务特性。 |
| [^25] | [Enhancing Learned Relevance Eviction with Temporal Optimization and Semantic Decision Models](https://arxiv.org/abs/2612.42192) | 该论文通过中和长度偏差项、时序记录交换和基于部分会话视图的语义决策分数三种手段增强学习型相关性淘汰机制，在固定存储预算下显著提升了长时程智能体保留完整证据集的性能。 |
| [^26] | [Exposure-Aware Generative Creator Ranking](https://arxiv.org/abs/2612.42165) | REDS是一个曝光感知的分布塑形框架，通过基于KL散度的目标函数对生成式创作者排序进行正则化，在提升排序相关性的同时，将更多曝光量分配给知名度较低但相关的创作者，从而降低曝光集中度。 |
| [^27] | [Who Gets Seen? Creator Visibility from Ranking to Generation](https://arxiv.org/abs/2612.42157) | 该论文提出曝光感知排序框架，通过在成对学习中引入创作者先前关注度相对于查询特定突出度的信号，在不牺牲相关性的前提下控制创作者搜索中的曝光分配，并进一步揭示了排序阶段的可见性如何传播到下游生成阶段。 |
| [^28] | [A Chirp Never Sent: Virtual FMCW Sensing via Rainbow Beamforming for LEO Satellite ISAC](https://arxiv.org/abs/2612.42124) | 本文提出Rainbow-FMCW，巧妙地将宽带波束成形的波束斜视局限转化为感知机制，通过时变彩虹波束成形在接收端形成虚拟啁啾，从而在无法控制通信波形的低轨卫星ISAC场景中实现虚拟FMCW感知与宽角度同时覆盖。 |
| [^29] | [What Stays the Same in Generative Search? A 103-Day Study of Answer Content, Entity Rankings, and Cited Sources](https://arxiv.org/abs/2612.42011) | 本文通过对DeepSeek、Qwen和腾讯元宝三个生成式搜索平台长达103天、共27,304条回复的系统性追踪观测，首次量化了生成式搜索答案在文本内容、实体排名和引用来源上的稳定性随时间间隔增大而持续衰减的规律。 |
| [^30] | [Geo-Scenic Affect Coding: A Music Recommendation Method That Estimates the Atmosphere of a Scene from Location and Time](https://arxiv.org/abs/2612.41899) | 该论文提出Geo-Scenic Affect编码方法，仅利用位置和时间信息，通过景观地图、天气数据、场所情感质量与Hevner形容词簇五个映射步骤估计场景氛围，并推荐最接近该氛围目标点的歌曲。 |
| [^31] | [Rank-1 Fails First: Lower-Tail Margins in Dimension-Reduced Dense Retrieval](https://arxiv.org/abs/2612.41879) | 降维检索中排名第一的文档最先失效——截断到32维使Success@1下降50-66%，相关边际较小的查询最易失败，且PCA在保留首位排名方面优于截断和随机投影。 |
| [^32] | [GR-MARC: Group-Robust Multi-Attribution Reward Calibration for Long-Term User Retention in Short-Video Recommendation](https://arxiv.org/abs/2612.41843) | 该论文提出GR-MARC统一框架，通过群组鲁棒的多归因奖励校准来处理不同用户群体多样化的长期留存归因路径，并平衡延迟反馈标签的完整性与实时反馈的响应性，从而优化短视频推荐中的长期用户留存。 |
| [^33] | [What Does Personalization Buy a Small RAG Writer? Topic, Length and Judges in Personalized Long-Form Generation](https://arxiv.org/abs/2612.41820) | 该研究发现小型RAG写作模型的个性化增益主要来自目标用户自身文本而非主题匹配信息，表面收益很大程度上是长度效应，且智能体推理或训练并不能稳定超越简单的检索草稿。 |
| [^34] | [Sharp Bounds on Entity Counts from B-Cubed Scores](https://arxiv.org/abs/2612.41778) | 该论文推导出在给定B-Cubed精确率和召回率下真实实体数量的紧致上下界，并提出仅含十四个数字的报告规则即可可靠检测实体计数错误，实验表明即使F1超过0.90的系统仍可能产生超过5%的实体计数误差。 |
| [^35] | [AMScale-D Technical Report](https://arxiv.org/abs/2612.41739) | 提出AMScale-D师生蒸馏架构，通过参数/数据/特征扩展、多场景数据扩展和多轮训练三种互补策略构建三个差异化教师模型，在实际线上服务约束下显著提升广告推荐能力。 |
| [^36] | [AGE: Aggregating Generations as Evidence for Composed Image Retrieval](https://arxiv.org/abs/2612.41543) | 提出免训练的AGE流水线，通过将MLLM的多次生成结果作为证据进行采样与聚合——在查询阶段汇集多个目标描述的嵌入以检索候选，在候选阶段进行验证——从而提升零样本组合图像检索的准确性。 |
| [^37] | [A Hippocampus-Inspired Node Index for Biomedical RAG: What Helped and What Did Not on a Small, Lexically Strong Benchmark](https://arxiv.org/abs/2612.34231) | 受海马体索引理论启发，本文构建了融合词汇搜索、MeSH概念图谱、个性化PageRank与加权排序融合、并提供证据链的生物医学RAG检索系统，但消融实验表明节点索引仅带来边际提升，而PPR反而降低了检索效果。 |
| [^38] | [Large-scale Unified Integration and Structural Archive of Solid-State Electrolyte Databases Enabled by Retrieval-Augmented Generation (RAG)](https://arxiv.org/abs/2612.33421) | 本文利用检索增强生成（RAG）技术，将三个开放的实验性固态电解质电导率数据集与Materials Project数据库进行统一整合，建立了每条实验电导率数据与唯一晶体结构标识符相链接的大规模结构化数据库，解决了实验数据碎片化且难以与具体晶型关联的关键瓶颈。 |
| [^39] | [Vector length shifts MTEB classification rankings under a fixed-penalty probe](https://arxiv.org/abs/2612.23818) | 该论文发现MTEB分类任务的排名对向量长度敏感：将返回未归一化向量的模型以单位长度重新评分后，37个模型中有30个排名下降（最多下降58位），且共有715个模型对交换了顺序，表明向量长度会显著改变固定惩罚探针下的MTEB分类排名。 |
| [^40] | [FiGen: Fine-Grained Generation for Interaction-Enhanced Pre-Ranking in Short-Video Search](https://arxiv.org/abs/2612.22932) | 提出FiGen框架，将跨塔对齐重构为条件生成任务，通过双向Q2V/V2Q生成器合成细粒度候选表示并结合目标感知交叉注意力，增强了短视频搜索预排序中查询条件下的细粒度匹配与交互能力。 |
| [^41] | [Enhancing Transition Pattern Memorization and Generalization in Generative Recommendation](https://arxiv.org/abs/2612.21865) | 提出TMGRec框架，通过文本软token编码全局语义兴趣、以最近交互物品的SIDs作为条件前缀增强转移记忆，并引入协同检索增强生成模块CRAG，从而在生成式推荐中同时提升转移模式的记忆与泛化能力。 |
| [^42] | [Audio Event Retrieval using Latent Sparse Terms](https://arxiv.org/abs/2612.20996) | 本文提出一种事后方法，利用稀疏自编码器从冻结的音频-文本编码器中提取潜在稀疏词表，使音频事件检索能够使用标准BM25倒排索引实现，并通过自动字幕扩展与对比相关性损失微调，在三个基准上超越稠密检索骨干模型。 |
| [^43] | [KuaiRecV2: Benchmarking Large-Scale Continual Learning for Diversified and Multi-task Recommendation](https://arxiv.org/abs/2611.16795) | 该论文提出KuaiRecV2基准，针对推荐系统中离线评估与在线效果不一致的问题，从大规模持续学习、组合多样性和多任务奖励权衡三个关键因素出发，为多样化与多任务推荐提供了评测基准。 |
| [^44] | [BRIDGE: Bridging the Semantic Quantization Gap for Generative Recommendation](https://arxiv.org/abs/2611.07425) | 该论文揭示了生成式推荐中的一个被忽视的瓶颈——语义量化鸿沟（SQG），即解码器仅接收离散语义ID而丢失了量化过程中丰富的连续语义结构，并提出了BRIDGE方法从接地、邻域和难度三个方面弥合这一鸿沟。 |
| [^45] | [CST: Lightweight Risk Triage with Source-Grounded Evidence for Web Discussions](https://arxiv.org/abs/2611.01710) | CST是一个可在普通CPU上运行的轻量级风险分流系统，它通过结合字符模式与固定多语言模型的句子含义来评估消息风险，并将相关消息分组后从各组依次选取，为版主提供保留原始措辞与回复的、基于源文本的证据。 |
| [^46] | [Locate, Judge, Read: Role-Specialized Tool Agents over a Knowledge-Point Index for Open-Domain Multimodal Document QA](https://arxiv.org/abs/2610.13128) | 提出按职能分离的KnowForge流水线，通过知识点索引、仅能搜索的定位器、强制第二跳检索的桥接判断器和仅能阅读的深度阅读器等角色专门化工具代理，在开放域多模态文档问答上显著超越了现有检索增强方法。 |
| [^47] | [RIT-RAG: Navigating Document Corpora with Retrieval-Induced Trees](https://arxiv.org/abs/2610.11370) | RIT-RAG将内容检索与文档结构导航相结合，离线为每篇文档构建目录树，查询时先检索宽泛的文本块并利用其位置诱导出可跨多个文档的、规模可控的子树，再由LLM智能体在子树中导航，从而在保留结构感知优势的同时克服了现有方法无法扩展到大型语料库且选错文档后无法恢复的缺陷。 |
| [^48] | [Relevance-Resolution Transfer via Scale-Decomposable Fractional Diffusion for Multi-Length Cross-Modal Hash Retrieval](https://arxiv.org/abs/2609.34393) | 提出MultiBit方法，通过尺度可分解的分数阶扩散将相关性分辨从多标签结构迁移到多长度汉明空间，从而解决跨模态哈希检索中的相关性分辨瓶颈。 |
| [^49] | [CiteGuard-RAG: A Validation-Centered AI System for Evidence-Grounded Question Answering](https://arxiv.org/abs/2609.15830) | CiteGuard-RAG通过在运行时融合混合语义-词汇检索、引用约束生成、句子级依据验证与单次重新生成机制，实现了高准确率、引用有效且无幻觉的有据问答，在受控评估中达到98.3%的有据答案准确率和引用有效性。 |
| [^50] | [AlgoRAG: Retrieval-Augmented Generation for Theoretical Computer Science Education -- A Comprehensive Evaluation Framework for Algorithm Analysis and Complexity Theory](https://arxiv.org/abs/2609.14572) | AlgoRAG是一个将大语言模型与理论计算机科学专业知识库相结合的检索增强生成系统，通过数学实体识别、符号感知检索和教学重排序等领域优化，有效帮助学生按需学习算法分析与复杂性理论等抽象概念。 |
| [^51] | [SciLENS: RL-Driven Autonomous Agents for Scientific Localized Evidence Navigation and Synthesis](https://arxiv.org/abs/2609.03338) | SciLENS提出了一个完全本地化运行的强化学习驱动自主智能体框架，开创性地将结构化可视化集成到推理循环中以缓解上下文耗尽，并通过自动化的多跳子图合成流水线与跨模型共识验证实现无需人工标注的智能体训练，从而在约1200万条学术记录上实现科学证据的本地化导航与综合。 |
| [^52] | [CRAMER: Control via Request-Aware Masking for Editing Recommenders](https://arxiv.org/abs/2608.25370) | CRAMER通过将用户自然语言请求作为控制信号，利用掩码技术调制冻结的推荐模型参数，实现无需重训练或大语言模型推理的即时推荐行为调整。 |
| [^53] | [All Explanations are Wrong, But Many Are Useful: Exploring the Rashomon Explanation Set with Large Language Models](https://arxiv.org/abs/2607.09502) | 该论文提出Rashomon解释范式和RashomonLLM智能体工作流，证明准确性与可解释性的权衡并非根本性障碍——通过构建一组忠实且能指导预测的自然语言解释集合，使解释与预测相互耦合、彼此促进，从而同时提升模型性能与可解释性。 |
| [^54] | [Beyond Post-Quantization: Native Hash Learning with a Dedicated HASH Token](https://arxiv.org/abs/2607.03328) | 本文提出 HashViT 框架，通过在 Vision Transformer 中引入专用 HASH token 实现原生哈希学习，消除了传统后量化范式带来的特征-码差异，从而提升大规模图像检索的效率与效果。 |
| [^55] | [LASAR: Latent Adaptive Semantic Aligned Reasoning for Generative Recommendation](https://arxiv.org/abs/2605.10207) | LASAR 提出先 SFT 后 RL 的潜在自适应语义对齐推理框架，通过两阶段 SFT 夯实语义 ID 语义、将潜在推理步骤与 CoT 片段对齐并自适应调整推理深度，把高效的潜在推理引入生成式推荐，兼顾推荐质量与低延迟。 |
| [^56] | [StructMem: Structured Memory for Long-Horizon Behavior in LLMs](https://arxiv.org/abs/2604.21748) | StructMem 是一种结构增强的分层记忆框架，通过保留事件级绑定并建立跨事件连接，在提升大语言模型智能体时序推理与多跳问答性能的同时，大幅降低了 token 用量、API 调用次数和运行时间。 |
| [^57] | [Fusion and Alignment Enhancement with Large Language Models for Tail-item Sequential Recommendation](https://arxiv.org/abs/2604.03688) | 本文提出了一种融合与对齐增强框架，利用大语言模型有效融合协同信号与语义知识，并解决ID嵌入空间与大语言模型嵌入空间的结构不一致问题，从而提升尾部物品序列推荐的准确性。 |
| [^58] | [DeepImageSearch: Benchmarking Multimodal Agents for Context-Aware Image Retrieval in Visual Histories](https://arxiv.org/abs/2602.10809) | 该论文提出DeepImageSearch智能体范式，将图像检索重构为在视觉历史中基于隐式上下文线索进行多步推理的自主探索任务，并构建了DISBench基准以及利用视觉语言模型挖掘时空关联的人机协作查询生成流水线。 |
| [^59] | [Semantic Tokens Beat IDs in Large Ranking Models: A Scaling Law Perspective](https://arxiv.org/abs/2601.22694) | 论文提出TRM框架，从缩放定律视角证明语义词元比物品/查询ID具有更大的扩展潜力，在稀疏存储减少72%的同时AUC提升0.85%，且随模型容量增大持续超越现有最先进模型。 |
| [^60] | [SpecTran: Spectral-Aware Transformer-based Adapter for LLM-Enhanced Sequential Recommendation](https://arxiv.org/abs/2601.21986) | 提出SpecTran——一种光谱感知的Transformer适配器，通过在全频谱上自适应地转换LLM语义嵌入，同时克服了现有适配器方法的维度坍缩问题和SVD方法丢弃次要谱信息的僵化缺陷，从而增强序列推荐效果。 |
| [^61] | [When Should Retrieval Trust Its Imagination? From Generated Visual Queries to Retrieval Utility](https://arxiv.org/abs/2601.20391) | 该论文基于136万条的GA-VisDial语料库，提出文本锚定残差融合方法TARFuSE与可移植的多视角对齐目标，揭示了检索效用取决于图库中的竞争而非孤立的对话忠实度，并给出了在交互式文本到图像检索中何时融合生成视觉代理、何时回退文本或跳过生成的实用指导。 |
| [^62] | [MMSRARec: Summarization and Retrieval Augumented Sequential Recommendation Based on Multimodal Large Language Model](https://arxiv.org/abs/2512.20916) | 本文提出MMSRARec，一种基于多模态大语言模型的摘要与检索增强序列推荐框架，旨在解决现有方法物品表示可解释性差、多次推理计算成本高昂以及忽视协同信号整合的三大局限。 |
| [^63] | [On Efficiency-Effectiveness Trade-off of Diffusion-based Recommenders](https://arxiv.org/abs/2510.17245) | TA-Rec通过两阶段框架解决基于扩散模型的推荐系统中效率与效果的权衡问题：预训练阶段利用时间一致性正则化平滑去噪函数实现一步生成以提升效率，微调阶段对齐用户偏好以缓解轨迹偏差并保证推荐效果。 |
| [^64] | [LLM-Specific Utility for Retrieval-Augmented Generation](https://arxiv.org/abs/2510.11358) | 本文首次形式化并实证了检索增强生成中证据的LLM特定效用，证明其具有模型依赖性和不可转移性，为优化RAG系统提供了新视角。 |
| [^65] | [VQL: Decoupling Discrete Addressing from Continuous Aggregation for Fixed-Memory Long-Sequence Recommendation](https://arxiv.org/abs/2508.17125) | VQL通过仅键向量量化将离散寻址与连续聚合解耦，在固定内存的长序列推荐中实现相对于历史长度O(1)时间的精确目标注意力计算。 |
| [^66] | [LatentInteraction: Beyond-Pairwise Mixing through Aggregate and Broadcast for Scalable Recommendation](https://arxiv.org/abs/2508.11565) | 提出LatentInteraction（LIM）框架，通过“聚合-混合-广播”路径在紧凑令牌接口上实现超越三个成对路由表的联合混合建模，在严格服务预算下提升大规模推荐系统的可扩展性与交互能力。 |
| [^67] | [DeRAG: Black-box Adversarial Attacks on Multiple Retrieval-Augmented Generation Applications via Prompt Injection](https://arxiv.org/abs/2507.15042) | 本文提出DeRAG方法，利用无梯度的差分进化算法以黑盒方式优化对抗性提示后缀，攻击多种检索增强生成应用，仅用不超过5个token即可在稠密和稀疏检索器上取得与现有方法相当甚至更高的攻击成功率。 |
| [^68] | [DeepShop: A Benchmark for Deep Research Shopping Agents](https://arxiv.org/abs/2506.02839) | 本文提出了DeepShop基准，通过对真实用户查询进行多样性和复杂性演化，构建复杂真实的在线购物任务，以更全面地评估购物网络智能体的能力。 |
| [^69] | [Addressing Missing Data Issue for Diffusion-based Recommendation](https://arxiv.org/abs/2505.12283) | 该论文提出了一种基于双侧汤普森采样的扩散模型（TDM），通过在引导信号中模拟额外缺失数据，使扩散模型能够以外推方式处理推荐场景中不可预测的缺失数据，并借助物品连续性和序列稳定性两个概率模型保持用户偏好演化。 |
| [^70] | [MSL: Not All Tokens Are What You Need for Tuning LLM as a Recommender](https://arxiv.org/abs/2504.04178) | 本文提出掩码Softmax损失（MSL），通过识别并掩码会导致虚构物品描述的无效Token，解决了语言建模损失（LML）在LLM推荐微调中与推荐目标偏差大、且错误引入负样本信号这两大局限性。 |
| [^71] | [Unsupervised dense retrieval with conterfactual contrastive learning](https://arxiv.org/abs/2412.20756) | 该论文提出利用反事实对比学习增强无监督稠密检索模型对细粒度相关性信号的敏感性，从而提升模型在面对对抗攻击时的鲁棒性。 |
| [^72] | [Reinforced Prompt Personalization for Recommendation with Large Language Models](https://arxiv.org/abs/2407.17115) | 该论文提出强化提示个性化方法（RPP），通过句子级的实例化提示为每个用户自动定制个性化提示词，从而提升大语言模型对用户偏好的理解与推荐准确性。 |
| [^73] | [Multi-Modality is All You Need for Transferable Recommender Systems](https://arxiv.org/abs/2312.09602) | 该论文提出纯多模态推荐系统PMMRec，摆脱传统基于ID的范式，仅利用物品的文本和图像等多模态内容，并通过下一物品增强的跨模态对比学习目标对齐多模态表示，实现了可跨领域和跨平台迁移、且能缓解冷启动问题的推荐系统。 |
| [^74] | [AliCG: Fine-grained and Evolvable Conceptual Graph Construction for Semantic Search at Alibaba](https://arxiv.org/abs/2106.01686) | AliCG是阿里巴巴部署的概念图构建框架，通过对齐共识自举提取细粒度概念、低资源短语挖掘获取长尾概念，并基于用户行为估计概念分布以动态演化更新概念图，从而支撑语义搜索。 |

# 详细

[^1]: Q-PAIR：将问题作为预测以在符号世界模型中获取和整合关系证据

    Q-PAIR: Questions as Predictions for Acquiring and Integrating Relational Evidence in Symbolic World Models

    [https://arxiv.org/abs/2612.45303](https://arxiv.org/abs/2612.45303)

    提出了Q-PAIR框架，让语言模型在构建符号世界模型时生成关于缺失信息的开放性问题并作为预测，以指导跨文档的证据获取与整合，从而提升多跳问答性能。

    

    在多跳问答任务中，智能体必须组合来自不同段落的事实来回答用户的问题。当智能体基于这些段落构建世界模型时，其预测会影响它记录哪些事实。因此，预测与所记录事实之间更高的一致性可能反映出更好的预判能力或更具选择性的证据获取。我们提出了Q-PAIR，这是一个从连续文档中学习符号世界模型的框架。当语言模型构建知识图谱时，它会针对缺失信息生成自己的开放性问题。每个开放性问题都预测后续段落将提供该信息。在Q-PAIR中，这些问题通过确定应从后续段落中记录哪些事实来指导证据获取。为了回答新问题，模型通过链接共享同一实体的事实来整合跨段落证据。该模型按发表顺序阅读相同的609篇新闻文章两次，构建一个……（原文摘要到此截断）

    arXiv:2612.45303v1 Announce Type: new  Abstract: In multi-hop question answering, an agent must combine facts from different passages to answer a user's question. As the agent builds a world model from these passages, its predictions can influence which facts it records. Greater agreement between predictions and recorded facts may therefore reflect better anticipation or more selective evidence acquisition. We introduce Q-PAIR, a framework for learning symbolic world models from successive documents. As a language model builds a knowledge graph, it generates its own open questions about missing information. Each open question predicts that a later passage will supply that information. In Q-PAIR, these questions guide evidence acquisition by identifying which facts to record from later passages. To answer new questions, the model integrates evidence across passages by linking facts that share an entity. The model reads the same 609 news articles twice in publication order, building one 
    
[^2]: 推荐系统中具有性能保证的自适应K值

    Guaranteed Adaptive-K in Recommendations

    [https://arxiv.org/abs/2612.45122](https://arxiv.org/abs/2612.45122)

    该论文提出K-Adapt框架，能够高效地为每个用户确定动态自适应的推荐数量K，解决了传统固定K值忽视用户需求差异以及穷举搜索计算成本过高的问题。

    

    推荐系统（RS）在提供符合用户偏好的个性化建议方面至关重要。传统上，Top-K推荐方法被广泛用于构建推荐列表，但其对固定推荐数量的依赖忽视了用户的多样化需求，导致一些相关项目未被推荐，或者推荐了不相关的项目。尽管近期的研究取得了一定进展，但它们在推理阶段需要为每个用户搜索所有可能的推荐数量来确定K。在真实场景中，面对大规模数据集和众多具有多样化且广泛偏好的用户，这一过程在计算上变得不切实际。此外，个性化的K值在性能提升方面缺乏理论保证。在本文中，我们提出了一种新颖的框架K-Adapt，它能够高效且有效地为每个用户确定动态的K预测集大小。具体而言，它将每个用户的自适应Top-K推荐问题进行了重新表述……

    arXiv:2612.45122v1 Announce Type: cross  Abstract: Recommender systems (RS) are crucial in offering personalized suggestions tailored to user preferences. While conventionally, Top-K recommendation approach is widely adopted to constitute a recommendation list, its reliance on fixed recommendation sizes overlooks the diverse needs of users, leading to some relevant items not being recommended or vice versa. While recent work has made progress, they determine K by searching over all possible recommendation sizes for each user during inference. In real-world scenarios, with large datasets and numerous users with diverse and extensive preferences, this process becomes computationally impractical. Moreover, there is no theoretical guarantee of improved performance with the personalized K. In this paper, we propose a novel framework, K-Adapt, which determines dynamic K-prediction set size for each user efficiently and effectively. Specifically, it reformulates per-user adaptive Top-K recomm
    
[^3]: 近朱者赤：面向搜索广告图像生成的产品上下文建模

    The Company You Keep: Modeling Product Context for Search Advertising Image Generation

    [https://arxiv.org/abs/2612.44931](https://arxiv.org/abs/2612.44931)

    该论文提出了一种上下文感知的电商广告图像生成范式，通过建模目标产品与历史共同展示产品所构成的竞争环境来指导图像生成，克服了现有方法仅基于目标产品本身而忽略上下文影响的局限。

    

    在电商搜索系统中，广告图像是与竞争产品一同展示的——即它所处的“同伴环境”，然而现有方法仅从目标产品本身生成广告图像，忽略了上下文的影响。我们为电商搜索提出了一种上下文感知的广告图像生成范式，通过聚合历史上共同展示的产品来表示目标产品潜在的竞争环境，并以此指导图像生成。我们的框架首先引入了一个上下文建模模块，该模块对多模态上下文信息进行建模，预测依赖于目标产品的相关性得分，以对多模态上下文特征进行重加权与去噪，并将交互信息编码到上下文记忆中，随后以目标产品查询该记忆以提取目标特定的竞争特征。这些特征随后由上下文比较策略器进行处理，该策略器通过监督微调实现专业化，以做出两个基于上下文的决策：

    arXiv:2612.44931v1 Announce Type: cross  Abstract: In e-commerce search systems, an advertising image is displayed alongside competing products-the company it keeps, yet existing methods generate ad images from the target product alone, ignoring contextual impact. We formulate a context-aware advertising image generation paradigm for e-commerce search, where historically co-displayed products are aggregated to represent the target product's potential competitive environment and guide image generation. Our framework first introduces a Context Modeling Module that models multimodal context information, predicts target-dependent relevance scores to reweight and denoise multimodal context features, encodes interactions into a context memory, and queries the memory with the target product to extract target-specific competitive features. These features are then processed by a Context Comparative Strategist, specialized through supervised fine-tuning to make two context-conditioned decisions:
    
[^4]: 当图像与标题共同发声：用于多模态广告生成的协同扩散与自回归模型

    When Images Speak with Titles: Cooperative Diffusion and Autoregressive Models for Multimodal Advertisement Generation

    [https://arxiv.org/abs/2612.44930](https://arxiv.org/abs/2612.44930)

    提出 CoDiA——首个协同扩散-自回归广告生成范式，通过自回归规划器联合生成标题与视觉先验、再由扩散渲染器合成图像，并引入自评估协调机制增强图文协同，实现高点击率的多模态广告生成。

    

    多模态广告生成旨在合成协调一致且能吸引用户的广告图像-标题对。然而，现有的解耦范式往往存在多模态协同受限和单模态奖励偏差的问题。受“图像与标题共同发声”这一见解的启发，我们提出了 CoDiA，这是首个用于生成高点击率（high-CTR）图文广告的协同扩散-自回归范式。在该范式中，自回归语义规划器（AR planner）联合预测广告标题和视觉先验，在共享的多模态感知空间中组织文本信息与视觉语义。这些语义信号随后作为条件，引导基于扩散的视觉渲染器（DM renderer）合成语义对齐、高保真的广告图像。为增强多模态协同，我们引入了自评估协调机制，它复用 AR planner 来自评估生成内容的协调质量……

    arXiv:2612.44930v1 Announce Type: cross  Abstract: Multimodal advertisement generation aims to synthesize coordinated and user-engaging advertisement image-title pairs. However, existing decoupled paradigms often suffer from limited multimodal synergy and unimodal reward bias. Motivated by the insight that images speak with titles, we propose CoDiA, the first Cooperative Diffusion-Autoregressive paradigm for generating high-CTR image-text advertisements. Within this paradigm, an autoregressive semantic planner (AR planner) jointly predicts advertisement titles and visual priors, organizing textual messages and visual semantics within a shared multimodal perception space. These semantic signals then condition a diffusion-based visual renderer (DM renderer) to synthesize semantically aligned, high-fidelity advertisement images. To enhance multimodal synergy, we introduce Self-Evaluation Coordination (SEC). It reuses the AR planner to self-assess the coordination quality of the generated 
    
[^5]: 这个答案能经受住更多搜索吗？预测生成式搜索中的证据脆弱性

    Will This Answer Survive More Search? Forecasting Evidence Fragility in Generative Search

    [https://arxiv.org/abs/2612.44877](https://arxiv.org/abs/2612.44877)

    该论文提出了“方向性证据脆弱性预测”新任务，构建了基于竞争风险模型的 SIEVE-root 预测器与 SIEVE-Guard 资源分配方法，用于预测生成式搜索答案在进一步搜索后其正确性判定是否、何时及朝哪个方向翻转，并发布了包含 1,200 条声明的 EvidenceSurvivalBench 基准。

    

    生成式搜索基于少数排名靠前的页面回答问题，隐含地将检索到的上下文视为充分的证据。然而，网络证据只是一种经过筛选的视图：查询措辞、排名、内容重复以及来源的可访问性共同决定了哪些信息可见。我们提出了“方向性证据脆弱性预测”这一任务：基于当前答案和已有证据前缀，预测在固定的进一步搜索预算内，正确性判定是否、何时以及朝哪个方向首次翻转。EvidenceSurvivalBench 包含 1,200 条新闻与科学声明，以累积的“来源根”轨迹形式组织，另有一个包含 120 条声明的实时网络压力测试集合。仅依赖证据的 SIEVE-root 预测器将衍生页面收敛为来源根，并在一个里程碑式的竞争风险模型中，将独立来源根的立场构成与此前证据前缀判定的不稳定性相结合。在资源分配方面，SIEVE-Guard 将该证据预测与报告的……（原文摘要至此截断）

    arXiv:2612.44877v1 Announce Type: new  Abstract: Generative search answers questions from a handful of top-ranked pages, implicitly treating the retrieved context as sufficient evidence. Yet Web evidence is a selected view: query wording, ranking, duplication, and source accessibility determine what becomes visible. We formulate directional evidence fragility forecasting: from the current answer and evidence prefix, predict whether, when, and in which correctness direction the verdict will first flip within a fixed further-search budget. EvidenceSurvivalBench contains 1,200 news and scientific claims as cumulative provenance-root trajectories, plus a 120-claim live-Web stress-test collection. The evidence-only SIEVE-root forecaster collapses derivative pages into provenance roots and combines the stance composition of independent roots with prior-prefix verdict instability in a landmark competing-risk model. For resource allocation, SIEVE-Guard fuses this evidence forecast with reporte
    
[^6]: K'iL'in：一个用于私人AI助手的开源框架

    K\'iL\'in: An Open Framework for Private AI Assistants

    [https://arxiv.org/abs/2612.44695](https://arxiv.org/abs/2612.44695)

    K'iL'in是一个可完全离线运行的开源框架，让研究人员能够构建保护数据隐私、支持可追溯性和可重复性的私人AI科研助手，并可通过JSON配置和Python插件工具灵活适配不同科学任务。

    

    人工智能（AI）正在变革科学研究，但其对商业云服务日益增长的依赖引发了人们对数据隐私、可重复性、透明度和用户控制权的担忧。在此，我们介绍了K'iL'in，一个用于构建私人AI助手的开源框架。K'iL'in可以完全在研究人员的计算机上离线运行。研究人员可以根据自己的需求和偏好选择语言模型、定义项目类型并开发专用工具。答案中包含对用户提供文献来源的引用，同时执行轨迹记录了答案生成的步骤，从而支持可追溯性和可重复性。我们以两种项目类型为例——一种用于科学文献，另一种用于代码分析——展示了如何通过JSON配置和Python插件工具将K'iL'in适配到不同的科学任务中。通过让研究人员掌控自己的数据与模型，（摘要在此处被截断）

    arXiv:2612.44695v1 Announce Type: cross  Abstract: Artificial intelligence (AI) is transforming scientific research, but its growing reliance on commercial cloud services raises concerns about data privacy, reproducibility, transparency, and user control. Here, we introduce K\'iL\'in, an open-source framework for building private AI assistants. K\'iL\'in can run entirely offline on the researcher's computer. Researchers can select language models, define project types, and develop specialized tools according to their needs and preferences. Answers include references to user-provided sources, while execution traces record the steps through which they were generated, supporting traceability and reproducibility. We demonstrate how K\'iL\'in can be adapted to different scientific tasks through JSON configurations and Python plugin tools by using two project types as examples: one for scientific literature and one for code analysis. By placing researchers in control of their data, models, a
    
[^7]: 检索层：基于稀疏注意力的快速端到端检索

    Retrieval Layers: Fast End-to-End Retrieval with Sparse Attention

    [https://arxiv.org/abs/2612.44477](https://arxiv.org/abs/2612.44477)

    该论文提出“检索层”——一种端到端可学习的稀疏交叉注意力层，可在潜空间中直接快速查找外部文本，从而取代传统RAG的文本预填充方式，实现更快且支持端到端训练的检索。

    

    语言模型应用通常需要处理海量的外部信息，例如查询内部文档、在代码库上进行推理，或根据过去的用户交互历史来个性化响应。检索增强生成（RAG）是将模型锚定于此类外部信息的主流机制。然而，标准的RAG框架是围绕模型的事后附加结构，使用脆弱的查找机制，无法进行端到端训练。此外，RAG由于需要对大量文本进行预填充而产生显著的计算开销，并通过增加上下文长度减慢后续生成速度。为解决这些局限性，我们提出了检索层，这是一种端到端可学习的稀疏交叉注意力层，能够在潜空间中对外部文本进行快速查找，而不是将检索到的文本预填充到模型的上下文中。检索层可以集成到现有的语言模型中……

    arXiv:2612.44477v1 Announce Type: cross  Abstract: Language model applications commonly require handling massive amounts of external information such as when querying internal documentation, reasoning over codebases, or personalizing responses based on past user interaction history. Retrieval-augmented generation (RAG) is the dominant mechanism for grounding models in such external information. However, standard RAG frameworks are post-hoc scaffolds around the model, using a brittle lookup that cannot be trained end-to-end. Furthermore, RAG incurs significant computational overhead from prefilling large volumes of text, slowing down subsequent generation by increasing the context length. To address these limitations, we introduce Retrieval Layers, end-to-end learnable sparse cross-attention layers that conduct fast lookup of external text in latent space, rather than prefilling retrieved text into the model's context. Retrieval Layers can be integrated into existing language models wit
    
[^8]: 面向驾驶行为的标签高效语义标注

    Label-Efficient Semantic Annotation of Driving Behavior

    [https://arxiv.org/abs/2612.44468](https://arxiv.org/abs/2612.44468)

    该论文提出AutoLabel框架，通过知识引导的单一优化目标与大型语言模型的语义推理，直接从原始传感器数据中自动发现并标注驾驶行为，仅需一次性提供行为分类体系和专家规则，无需实例级人工标注。

    

    在自然驾驶环境中标注驾驶行为对道路安全和驾驶员监控系统至关重要，然而这一工作受到标注数据稀缺和人工标注成本的制约。驾驶数据记录了高频、多变量的传感器流，蕴含丰富的行为信息，但将这些数据转化为可解释的标签需要无法规模化扩展的专家标注。我们提出了AutoLabel，这是一个知识引导的框架，能够直接从原始传感器数据中标注驾驶行为，无需实例级标签；人类输入仅限于预先定义的行为分类体系和一小组专家规则，且只需指定一次。AutoLabel将行为发现表述为表征、聚类及其时间一致性上的单一目标。随后，语义接地由大型语言模型完成，该模型在专家规则的约束下对可解释的描述符进行对比推理，为每个发现的行为分配一个标签。

    arXiv:2612.44468v1 Announce Type: new  Abstract: Annotating driving behavior in naturalistic settings is critical for road safety and driver monitoring systems, yet it is constrained by the scarcity of labeled data and the cost of manual annotation. Driving data record high-frequency, multivariate sensor streams rich in behavioral information, but turning them into interpretable labels requires expert annotation that does not scale. We introduce AutoLabel, a knowledge-guided framework that annotates driving behavior directly from raw sensor data without instance-level labels; human input is limited to a predefined behavior taxonomy and a small set of expert rules, specified once. AutoLabel formulates behavior discovery as a single objective over representations, clusters, and their temporal coherence. Semantic grounding is then performed by a large language model that reasons comparatively over interpretable descriptors under the expert rules, assigning each discovered behavior a label
    
[^9]: 大规模编织网络：面向长上下文及更远应用的文档关系数据探测研究

    Weaving the Web at Scale: A Data Probing Study on Document Relations for Long-Context and Beyond

    [https://arxiv.org/abs/2612.44256](https://arxiv.org/abs/2612.44256)

    该论文构建了包含5.93亿文档和87亿次超链接的WebGraph，并用LLM裁判系统比较超链接与密集检索两种文档连接方式，发现仅约半数超链接提供真正互补信息、37%的检索邻居高度重叠，进而提出基于裁判标签训练的边评分器将高重叠比例降至14%，为长上下文模型的训练数据构建提供了更高质量的文档关系连接方案。

    

    文档可以通过人为撰写的引用（如超链接和引文）相互连接，也可以通过共享内容相互连接。这两种连接方式都已被用于构建训练序列，但大多数研究对它们是分开考察的，因此它们在大规模场景下的相对价值仍不清楚。我们从5.93亿条经过质量过滤、去重的网页文档及其语料内87亿次超链接出现构建了WebGraph，然后将其与同一文档集合上的密集检索图进行比较。一个带有重叠感知评分标准的LLM裁判发现，大多数超链接是语义性的，但只有一半的链接对提供了真正互补的上下文，其余的几乎没有或完全没有增益。检索到的邻居虽然相关，但常常是近似重复的，前3名检索对中有37%被判定为高度重叠。为了在语料库规模上区分相关性与新增信息，我们在裁判的标签上训练了一个边评分器，将高重叠检索对的比例降低至14%。我们的128K退火……（摘要在此处被截断）

    arXiv:2612.44256v1 Announce Type: new  Abstract: Documents can be connected by authored references, such as hyperlinks and citations, or by shared content. Both kinds of connection have been used to build training sequences, but most studies examine them separately, leaving their relative value at scale unclear. We construct WebGraph from 593M quality-filtered, deduplicated web documents and their 8.7B in-corpus hyperlink occurrences, then compare it with a dense retrieval graph over the same document collection. An LLM judge with an overlap-aware rubric finds that most hyperlinks are semantic, yet only half of linked pairs offer genuinely complementary context. The rest add little or nothing. Retrieval neighbors are relevant but often near-duplicates, with 37% of top-3 pairs judged to have high overlap. To separate relevance from added information at corpus scale, we train an edge scorer on the judge's labels, reducing the share of high-overlap retrieval pairs to 14%. Our 128K anneali
    
[^10]: 突发推送共享其点击量：来自通知过滤器的随机实验证据

    Pushes in a Burst Share Their Clicks: Randomized Evidence from a Notification Filter

    [https://arxiv.org/abs/2612.44087](https://arxiv.org/abs/2612.44087)

    该论文通过推送过滤器中的随机留存实验首次量化了社交网络中突发推送之间的点击替代效应，发现一条推送实际新增的点击量仅为其被计入点击量的40%，且其对后续推送点击的挤占效应仅持续一到两小时，远短于朴素日志对比所得出的估计。

    

    推送通知过滤器通过预测每条推送将获得的点击量来决定发送哪些推送。在社交网络上，推送以突发形式到达，同一突发中的推送互为替代品：对一条推送的点击往往是对另一条推送本会获得的点击。我们通过推送过滤器中的随机留存实验来测量这种替代效应：对于随机选取的一组用户，过滤器评分的每条推送都以一个较小的固定概率被扣留不发。当另一条推送在被扣留推送触发后一分钟内被触发时，被扣留推送本会获得的点击中有60%转移给了随后一小时内发送的推送，因此这类推送在实际发送时，其新增点击量仅占其被计入点击量的40%。而在所有候选推送中（包括其后一小时内没有其他候选推送的情况），仅有6%的损失点击得到恢复。我们还发现，一条已发送的推送仅会在一到两小时内降低下一条推送的点击量，而基于日志的简单对比则会将这一效应估计为许多小时。以上两项发现……

    arXiv:2612.44087v1 Announce Type: new  Abstract: Push notification filters decide which pushes to send by predicting the clicks each will receive. On a social network, pushes arrive in bursts, and pushes in a burst are substitutes: a click on one is often a click another would have received. We measure this substitution with a randomized holdout in a push filter: for a random set of users, every push the filter scores is withheld with a small fixed probability. When another push is triggered within a minute of a withheld push, 60% of the clicks the withheld push would have received go instead to the pushes that follow it within the hour, so such a push, when sent, adds only 40% of the clicks credited to it. Across all candidates, including those with no later candidate within the hour, only 6% of lost clicks are recovered. We also find that a sent push lowers clicks on the next push for only one to two hours, while a naive comparison in logs puts the effect at many hours. Both findings
    
[^11]: 学习遍历知识图谱以实现长文档检索

    Learning to Walk Knowledge Graphs for Long-Document Retrieval

    [https://arxiv.org/abs/2612.44061](https://arxiv.org/abs/2612.44061)

    该论文提出一种循环交叉编码器架构，通过在按主题组织文本块并捕获其语义关系的知识图谱上学习遍历策略，检索出因条件相关性而被稠密检索遗漏的证据，召回率比稠密检索和图增强基线高出30%。

    

    回答关于长文档的问题通常需要整合分布在多个页面、表格和图表中的证据。传统的稠密检索将文档切分为多个文本块，并根据各文本块与问题的向量相似度独立进行排序。这种方法忽视了条件相关性，即与问题相似度较低的文本块在其他支持证据的上下文中可能变得相关。我们通过构建一个知识图谱来解决这一局限，该图谱将文本块组织成主题分组，并捕获它们之间的语义关系。我们的研究问题是：在该图谱上学到的遍历策略能否检索出稠密检索所遗漏的证据。我们提出了一种循环交叉编码器架构，用于在图谱上遍历，每一步都以问题和当前已走过的路径为条件。在一个公开基准数据集上，我们的方法比稠密检索和图增强基线方法实现了高30%的召回率。

    arXiv:2612.44061v1 Announce Type: new  Abstract: Answering questions over long documents often requires combining evidence distributed across multiple pages, tables, and figures. Conventional dense retrieval partitions documents into chunks and ranks them independently based on their vector similarity to the question. This approach overlooks conditional relevance, where a chunk with low similarity to the question may become relevant in the context of other supporting evidence. We address this limitation by constructing a knowledge graph that organizes chunks into topical groups and captures semantic relationships between them. Our research question is whether a learned traversal policy over this graph can retrieve the evidence dense retrieval misses. We propose a recurrent cross-encoder architecture that walks the graph, conditioning each step on the question and the path so far. On a public benchmark, our approach achieves 30% higher recall than both dense retrieval and a graph-augmen
    
[^12]: 仅靠阻断还不够：面向生成式推荐的实时物品过滤

    Blocking Is Not Enough: Real-Time Item Filtering for Generative Recommendation

    [https://arxiv.org/abs/2612.44000](https://arxiv.org/abs/2612.44000)

    提出一种无需训练的购买频率查找表方法，在束搜索中将分支得分乘以其最佳可用物品的占比，从而在大量物品不可用时将生成式推荐器的Recall@10平均提升10-23%，性能接近穷举搜索。

    

    生成式推荐器通过束搜索逐位地写出下一个物品的语义ID。在生产环境中，物品随时可能售罄、关闭或离开商品目录，而推荐列表中绝不能包含这些物品。已部署的系统会阻断那些不含可用物品的分支，但存活的分支仍然保留着其不可用物品的概率，因此束搜索的预算被花费在错误的分支上，导致好的物品被遗漏。我们首先证明，一个简单的表格无需任何训练即可修复大部分损失。该表格存储每个物品被购买的频率，在搜索过程中，分支的得分会乘以其最佳可用物品的占比。在90%的物品不可用的情况下，该表格使六个生成式推荐器的Recall@10平均提升10-23%，并使TIGER达到接近穷举搜索所达到性能的98%。然而，一个表格服务于所有用户，而在现有码本中，同一组内的物品被不同用户所需要，因此模型……（摘要在此处截断）

    arXiv:2612.44000v1 Announce Type: new  Abstract: A generative recommender writes the semantic ID of the next item digit by digit with beam search. In production, items sell out, close or leave the catalog at any moment, and the list must not contain them. Deployed systems block the branches that hold no available item, but a surviving branch keeps the probability of its unavailable items, so the beam is spent on the wrong branches and good items are lost. We first show that a simple table repairs most of this loss without any training. It stores how often each item was purchased, and during the search the score of a branch is multiplied by the share of its best available item. With 90% of the items unavailable, the table raises the Recall@10 of six generative recommenders by 10-23% on average and brings TIGER to 98% of what a near-exhaustive search reaches. One table serves all users, however, and in existing codebooks the items of a group are wanted by different users, so the model st
    
[^13]: 用实测错误率审计RAG与智能体记忆评估

    Auditing RAG and Agent-Memory Evaluations with Measured Error Rates

    [https://arxiv.org/abs/2612.43880](https://arxiv.org/abs/2612.43880)

    本文提出开源审计工具ProvGauge，通过无文档准确率测量、评判器审计和同等token预算对比三个诊断模块来检测RAG与智能体记忆评估中的误导性问题，并在已知答案的案例上实测了各诊断的错误率。

    

    当检索增强生成（RAG）或智能体记忆系统的评估问题无需检索即可回答、其评判器或答案密钥评分出错，或对比实验给竞争系统分配了不同的token预算时，所报告的准确率可能会产生误导。ProvGauge是一个开源审计工具，可在团队自身的问题、语料库和日志上对上述每种情况进行检测：Regime在无文档情况下测量准确率，Grader Audit比较一组评判器并检查答案密钥，Lift在相同token预算下将系统与朴素检索进行对比。我们在已知答案的案例上测量了每个诊断工具的错误率。对于-10到+15分的植入差异，当Lift宣布某个系统更准确时，它识别的都是正确的那个系统；在200个问题的设置下，它在97%至100%的重复实验中检测到10分的性能提升，且仅在0.5%的情况下错误地判定为等效。答案密钥审计器标记了全部30个含植入错误的答案密钥，但其标记中有一半或更多……

    arXiv:2612.43880v1 Announce Type: new  Abstract: The accuracy reported for a retrieval-augmented generation or agent-memory system can mislead when its questions are answerable without retrieval, when its judge or answer key grades incorrectly, or when the comparison gives competing systems different token budgets. ProvGauge is an open-source audit that tests for each of these on a team's own questions, corpus, and logs: Regime measures accuracy without documents, Grader Audit compares a panel of judges and checks the answer key, and Lift compares the system with flat retrieval at equal tokens. We measured each diagnostic's error rates on cases with known answers. For planted differences from -10 to +15 points, when Lift declared one system more accurate, it was the correct one; with 200 questions it detected a 10-point gain in 97% to 100% of replicates, and falsely found equivalence in 0.5%. The answer-key auditor flagged all 30 keys with planted errors, but half or more of its flags 
    
[^14]: 负责任消费：搜索引擎面临的信息与传播问题

    Responsible Consumption as an Information and Communication Problem for Search Engines

    [https://arxiv.org/abs/2612.43558](https://arxiv.org/abs/2612.43558)

    该进行中的研究将负责任消费“态度与行为脱节”的差距重新框定为搜索引擎面临的挑战，提出了信息问题（相关证据能否被找到）与传播问题（证据能否被理解、信任并用于决策）的双重框架，并探讨了对话式购物助手如何支持价值驱动的负责任消费搜索。

    

    搜索引擎日益决定着哪些产品变得可见、可比较且可购买，然而负责任消费方面的关切往往未能转化为实际的购买行为。这篇进行中的研究论文认为，这一差距同时也是搜索领域的问题。基于问卷调查、任务实验、眼动追踪以及查询分类法的相关研究，本文区分了两个相互关联的挑战：一是信息问题，即相关证据能否被找到；二是传播问题，即这些证据能否被理解、被信任并被纳入购买决策。信息不对称、证据碎片化、词汇不匹配以及受商业因素塑造的排名都制约着检索效果，而仅靠信息披露并不能确保信息的情境化与意义建构。本文将负责任消费界定为一种价值驱动的搜索，并探讨了对话式购物助手如何帮助用户表达多元化的价值观、识别知识。

    arXiv:2612.43558v1 Announce Type: new  Abstract: Search engines increasingly shape which products become visible, comparable, and actionable, yet responsible-consumption concerns often fail to translate into purchase behaviour. This work-in-progress paper argues that this gap is also a problem of search. Drawing on survey, task-based, eye-tracking, and query-taxonomy work, it distinguishes two interlocking challenges: an information problem, concerning whether relevant evidence can be found, and a communication problem, concerning whether that evidence can be understood, trusted, and brought into a decision. Information asymmetries, fragmented evidence, vocabulary mismatches, and commercially shaped rankings constrain retrieval, while disclosure alone does not ensure contextualisation and sense-making. The paper frames responsible consumption as value-driven search and discusses how conversational shopping assistants could help users articulate heterogeneous values, recognize knowledge
    
[^15]: 网络爬虫中的决策模型：低资源语言的案例研究

    Decision Models in Web Crawling: A Case Study on Low-Resource Languages

    [https://arxiv.org/abs/2612.43458](https://arxiv.org/abs/2612.43458)

    该论文构建了覆盖60种语言的 GlotCrawl-60 爬取基准，证明无需训练数据的通用决策模型可显著提升低资源语言聚焦爬虫的效果——找到的目标语言页面数量达广度优先爬虫的1.38倍，并揭示了廉价链接评分器在此类场景下的不足。

    

    决策模型，也称为“系统1”模型，会针对关于文本的某一类问题返回一个经过校准的概率，并且正越来越多地被用于零样本分类与排序。聚焦爬虫对其发现的每一个链接都要回答这样一个问题：这个链接是否会通向我们想要的页面？我们研究了通用决策模型在何处以及为何能够帮助面向低资源语言的聚焦爬虫，以及廉价的链接评分器会遗漏什么。这些语言的网络文本集中在少数几个小型网站上，且大多夹杂在更大语言的页面之中（在我们研究的列兹金语网站上，54,351个页面中仅有7,347个是列兹金语页面），而且不存在可用于训练链接评分器的数据。在 GlotCrawl-60（我们构建的涵盖60种语言网站的新网络快照数据集）上，所有爬虫都从相同的种子URL出发、在相同的请求预算下重放相同的爬取过程。在40种测试语言上，商业决策模型 Jev 找到的目标语言页面数量是广度优先（BFS）爬虫的1.38倍，而开放权重……（原文摘要至此截断）

    arXiv:2612.43458v1 Announce Type: cross  Abstract: Decision models, also called System 1 models, return a calibrated probability for a typed question about a text, and they are increasingly used for zero-shot classification and ranking. A focused crawler faces such a question for every link it finds: does this link lead to a page that we want? We study where and why general decision models help a focused crawler for low-resource languages, and what a cheap link scorer misses. Web texts in these languages sit on a few small sites, mostly among pages in larger languages (on the Lezgian sites in our study, 7,347 of 54,351 pages are in Lezgian), and no data exist to train a link scorer. On GlotCrawl-60, our new web snapshots of sites in 60 languages, all crawlers replay the same crawl from the same seed URLs with the same request budget. On 40 test languages, the commercial decision model Jev finds 1.38 times as many target-language pages as a breadth-first (BFS) crawler and the open-weigh
    
[^16]: 超越双塔，回归局部：ContextGNN 在 Top-K 推荐中的复现与基准测试

    Beyond Two-Tower, Back to Local: Reproducing and Benchmarking ContextGNN for Top-K Recommendation

    [https://arxiv.org/abs/2612.43341](https://arxiv.org/abs/2612.43341)

    本文复现并基准测试了 ContextGNN 在静态 Top-K 推荐上的性能，通过在更多数据集上分离评估其局部与全局分支，揭示了该模型在此任务上的局限及各分支的贡献。

    

    ContextGNN 是近期提出的一种推荐框架，它通过显式引入上下文信息来扩展标准的双塔架构。该框架将基于采样用户上下文的局部成对评分，与覆盖整个物品空间的全局双塔评分相结合。尽管原始工作在关系型与时序性推荐任务上报告了较强的结果，但其在静态链接预测（即 Top-K 推荐）上的初步结果竞争力较弱。为理解这一局限性，本复现研究聚焦于静态 Top-K 设定。首先，我们复现了 ContextGNN 原始的静态 Top-K 评估，所得结果与原始研究报告中报道的结果接近。随后，我们将评估扩展到两个额外的数据集，并分别评估完整模型及其局部分支和全局分支，以理解二者对推荐性能的贡献。之后，我们进一步考察了这些贡献在……（原文摘要在此处截断）

    arXiv:2612.43341v1 Announce Type: new  Abstract: ContextGNN is a recent recommendation framework that extends standard two-tower architectures by explicitly incorporating contextual information. It combines local pair-wise scoring over sampled user contexts with global two-tower scoring across the full item space. Although the original work reports strong results on relational and temporal recommendation tasks, its preliminary results on static link prediction, i.e., top-K recommendation, are less competitive. To understand this limitation, we focus this replication study on the static top-K setting. First, we reproduce the original static top-K evaluation of ContextGNN, obtaining results close to those reported in the original study. Then, we extend the evaluation to two additional datasets and evaluate the full model and its local and global branches separately to understand their contributions to recommendation performance. After that, we examine how these contributions vary under d
    
[^17]: 缓解基于大语言模型推荐系统中的奖励劫持：一种偏好优化方法

    Mitigating Reward Hacking in LLM-based Recommendation: A Preference Optimization Approach

    [https://arxiv.org/abs/2612.43339](https://arxiv.org/abs/2612.43339)

    本文从梯度视角揭示了DPO等偏好优化方法中的ε-不敏感区域会导致奖励劫持与排序错位问题，并提出了一种利用伪负样本的模拟偏好优化方法SIRIUS来缓解基于大语言模型推荐系统中的奖励劫持。

    

    后训练适应已成为利用大语言模型（LLM）进行推荐的核心范式。虽然近期的偏好优化方法（如直接偏好优化DPO）能够增强成对偏好判别能力，但它们仍然容易受到奖励劫持的影响：模型会利用奖励信号中的缺陷，导致训练指标虚高而无法带来真正的推荐收益提升。我们从梯度角度分析了这一问题，并形式化了“ε-不敏感区域”的概念，即在该区域内成对更新对正样本与未采样负样本之间的排序几乎不产生影响。在Bradley-Terry模型下，我们进一步证明这些区域可能占据偏好空间的相当大一部分，不可避免地导致排序错位。为解决这一问题，我们提出了使用伪负样本进行奖励劫持缓解的模拟偏好优化方法（SIRIUS）。

    arXiv:2612.43339v1 Announce Type: new  Abstract: Post-training adaptation has become the central paradigm for leveraging large language models (LLMs) in recommendation. While recent preference optimization methods, such as Direct Preference Optimization (DPO), enhance pairwise preference discrimination, they remain vulnerable to reward hacking: models exploit imperfections in reward signals, leading to inflated training metrics without genuine recommendation gains. We analyze this issue from a gradient perspective and formalize the concept of the $\varepsilon$-insensitive region, where pairwise updates exert little influence on the ordering between positives and unsampled negatives. Under the Bradley-Terry model, we further show that these regions can occupy a substantial fraction of the preference space, inevitably leading to misaligned rankings. To address this issue, we propose Simulated Preference Optimization for Reward-hacking mitigation using Pseudo-negatives (SIRIUS). Our frame
    
[^18]: 小向量，大失真：为什么嵌入压缩会翻转基准测试所遗漏的细粒度决策

    Small Vectors, Lost Meaning: Why Embedding Compression Reverses Fine-Grained Decisions that Benchmarks Miss

    [https://arxiv.org/abs/2612.43014](https://arxiv.org/abs/2612.43014)

    该论文揭示嵌入压缩虽在基准测试上几乎无损，却会翻转多达30%的细粒度语义决策（如否定判断），原因在于细粒度决策所依赖的间隔比粗粒度任务小10-100倍，是现有基准无法检测的隐性语义损伤。

    

    嵌入索引通常通过截断和量化来压缩，其合理性往往由基准测试中的微小性能损失来论证。我们追问：基准测试是否掩盖了对细粒度语义的损害？在57种压缩设置下，我们对十个开源与商业编码器，针对否定、排除、否定辖域、数字和反义词等最小对立对进行评分，并将其与得分相同的粗粒度对照组进行对比。结果表明：二值编码保留了97%的基准测试性能，却翻转了30%的查询-文档否定决策，而对照组上最多只有7%，同时粗粒度准确率几乎不变；检索增强大语言模型的回答中也有八分之一因此发生改变。细粒度决策所依赖的决策间隔比粗粒度决策小10到100倍。编码的几何结构解释了哪些决策会翻转：符号编码度量角度，压缩了中等相似文本（如查询与文档）之间的差距，而标量编码则舍去了近乎相同的文本之间不共享的细微差异。

    arXiv:2612.43014v1 Announce Type: cross  Abstract: Embedding indexes are shrunk by truncation and quantization, justified by small benchmark losses. We ask whether benchmarks hide damage to fine-grained meaning. We score minimal pairs for negation, exclusion, negation scope, numbers and antonyms next to identically scored coarse controls, under 57 compression settings for ten open and commercial encoders. Binary codes keep 97% of benchmark performance yet reverse (flip) 30% of query--document negation decisions, against at most 7% on controls, while accuracy barely moves. One in eight answers of a retrieval-augmented LLM changes too. Fine-grained decisions are based on margins 10--100 times smaller than coarse ones. The geometry of the codes explains which decisions flip: sign codes measure angles, shrinking the gaps between moderately similar texts such as queries and documents, while scalar codes round away differences that near-identical texts do not share. Without fitting any param
    
[^19]: DriveMem：用于自动驾驶中经验引导轨迹选择的图记忆框架

    DriveMem: Graph Memory for Experience-Guided Trajectory Selection in Autonomous Driving

    [https://arxiv.org/abs/2612.42869](https://arxiv.org/abs/2612.42869)

    提出DriveMem图记忆框架，通过将历史成功选择经验组织为以驾驶条件索引的原型，结合残差评论家和风险门控机制，实现自动驾驶中多模态轨迹提案的经验引导式安全选择。

    

    自动驾驶规划器通常会针对同一场景生成多个合理的轨迹提案。当这些候选轨迹会导致不同的驾驶结果时，挑战在于如何选择最安全、最有效的提案。我们提出了DriveMem，这是一个用于从多模态轨迹提案中进行经验引导选择的图记忆框架。在离线候选评估过程中，DriveMem会评估所选轨迹及其替代方案。成功的选择和改进后的替代方案被组织成以可观测驾驶条件为索引的原型，并与相应的轨迹记录相关联。在推理阶段，一个有界的、稀有度感知的记忆模块检索相关原型，同时一个残差评论家将检索到的轨迹特征与规划器和场景特征相结合，以预测每个候选轨迹相对于原始选择的分数变化。风险门控机制仅在预测的总体收益超过校准阈值时才切换候选轨迹。

    arXiv:2612.42869v1 Announce Type: cross  Abstract: Autonomous driving planners often generate multiple plausible trajectory proposals for the same scene. The challenge is to select the safest and most effective proposal when these candidates lead to different driving outcomes. We introduce DriveMem, a graph-memory framework for experience-guided selection from multimodal trajectory proposals. During offline candidate evaluation, DriveMem evaluates the selected trajectory and its alternatives. Successful selections and improved alternatives are organized into prototypes indexed by observable driving conditions and linked to their trajectory records. At inference time, a bounded, rarity-aware memory retrieves related prototypes, while a residual critic combines retrieved trajectory features with planner and scene features to predict each candidate's score change relative to the original choice. A risk gate switches candidates only when the predicted aggregate gain exceeds a calibrated th
    
[^20]: 鲁棒性的形态：通过嵌入几何理解与缓解语料库投毒攻击

    The Shape of Robustness: Understanding and Mitigating Corpus Poisoning Through Embedding Geometry

    [https://arxiv.org/abs/2612.42831](https://arxiv.org/abs/2612.42831)

    本文揭示了检索器嵌入空间的几何特性（低内在维度、高均匀性、低中心性）与语料库投毒易感性之间的关联，并据此提出了训练时对比微调防御方法HEART，通过重塑嵌入空间来增强检索系统的鲁棒性。

    

    稠密文本嵌入支撑着从语义搜索到检索增强生成（RAG）等各类检索应用。此类系统容易受到语料库投毒攻击，即攻击者插入精心构造的恶意段落，使其在众多目标查询中获得靠前的排名。不同检索器对语料库投毒的易感性差异很大，但造成这种差异的原因至今仍知之甚少。此外，现有防御通常是事后的检索变换方法，会增加查询延迟并改变检索流程。在本工作中，我们将语料库投毒易感性与检索器嵌入空间的几何特性联系起来，并利用这些洞察设计了一种训练时防御方法，通过重塑嵌入空间来增强鲁棒性。首先，我们全面研究了40个检索器，发现鲁棒的嵌入空间通常表现出低内在维度、高均匀性和低中心性（hubness）。其次，我们提出了HEART，一种改进的对比微调防御方法……

    arXiv:2612.42831v1 Announce Type: cross  Abstract: Dense text embeddings underpin retrieval applications from semantic search to Retrieval-Augmented Generation (RAG). Such systems are vulnerable to corpus poisoning, where adversaries insert malicious passages crafted to rank highly for many target queries. Susceptibility to corpus poisoning varies substantially across retrievers, yet its causes remain poorly understood. Additionally, existing defenses are typically post-hoc retrieval transformations that add query latency and alter the retrieval pipeline. In this work, we connect corpus-poisoning susceptibility to the geometry of retriever embedding spaces, and leverage our insights to design a training-time defense that reshapes those spaces for robustness. First, we comprehensively study 40 retrievers, finding that robust embedding spaces typically exhibit low intrinsic dimensionality, high uniformity, and low hubness. Second, we propose HEART, a modified contrastive fine-tuning defe
    
[^21]: SAGE-I：面向多向量文档索引的显著性感知、免几何信息压缩方法

    SAGE-I: Salience-Aware, Geometry-Free Compression of Multi-Vector Document Indexes

    [https://arxiv.org/abs/2612.42790](https://arxiv.org/abs/2612.42790)

    SAGE-I提出了一个免几何信息、与查询无关的多向量文档索引压缩框架，通过从MaxSim归因中蒸馏训练轻量级显著性预测头来识别重要补丁，从而大幅降低迟交互视觉文档检索的索引与检索成本。

    

    诸如ColPali等迟交互视觉-语言检索器通过使用数百个补丁级向量来表示每个页面，实现了强大的视觉文档检索能力。然而，这种细粒度的表示使得索引构建和查询时打分的成本显著增加，而现有的压缩方法往往依赖于骨干网络微调或基于注意力的代理方法，这些方法与检索目标并不直接对齐。我们提出了SAGE-I，一个事后性的、与查询无关的迟交互文档索引压缩框架。SAGE-I由两个模块化组件构成。首先，一个轻量级的显著性预测头在冻结的骨干网络上进行训练，用于预测从MaxSim归因中蒸馏得到的补丁重要性，直接针对推理时所使用的检索操作。其次，一系列带预算约束的选择算子利用这些显著性分数，它们的区别仅在于对页面几何信息的利用程度不同，从局部空间约束到……

    arXiv:2612.42790v1 Announce Type: cross  Abstract: Late-interaction vision-language retrievers such as ColPali achieve strong visual document retrieval by representing each page with hundreds of patch-level vectors. This fine-grained representation, however, makes indexing and query-time scoring substantially more expensive, while existing compression methods often rely on backbone fine-tuning or attention-based proxies that are not directly aligned with the retrieval objective. We present SAGE-I, a post-hoc, query-agnostic framework for compressing late-interaction document indexes. SAGE-I consists of two modular components. First, a lightweight salience head is trained on a frozen backbone to predict patch importance distilled from MaxSim attribution, directly targeting the retrieval operation used at inference time. Second, a family of budgeted selection operators uses these salience scores while varying only in how much page geometry they exploit, from local spatial constraints to 
    
[^22]: SMARTool：面向现实多轮工具选择的结构化记忆增强检索

    SMARTool: Structured Memory-Augmented Retrieval for Realistic Multi-Turn Tool Selection

    [https://arxiv.org/abs/2612.42692](https://arxiv.org/abs/2612.42692)

    该论文提出SMARTool框架，将多轮交互历史组织为类型化、可独立选择的记录，并通过反事实效用学习（CUL）借助冻结教师模型衡量每条记录对目标工具召回的贡献来训练轻量检索模型，从而在长历史与易混淆工具的现实场景下实现更准确的多轮工具选择。

    

    大型工具库需要信息检索（IR）模型在大语言模型处理之前缩小工具候选范围。在现实的多轮工具使用交互中，当前用户请求可能省略工具调用所需的证据，这使得准确的工具检索依赖于完整上下文。现有的上下文检索方法并未针对多轮工具使用进行定制，而当前的基准测试由于具有较短的历史记录和容易区分的正确工具，使得这一局限性难以被发现。我们提出了SMARTool，这是一个将交互历史组织为类型化的、可独立选择的记录并按检索效用对其进行排序的上下文检索框架。为了使这种效用可以被观察，我们构建了一个结合长历史记录与易混淆、不可互相替代的工具的压力测试环境。我们的反事实效用学习（CUL）使用冻结的教师模型来衡量每条记录对目标工具召回率的影响，并将该信号蒸馏到一个轻量（模型中，原文在此处截断）。

    arXiv:2612.42692v1 Announce Type: new  Abstract: Large tool libraries require information retrieval (IR) models to narrow tool candidates before LLM processing. In realistic multi-turn tool-use interactions, the current user request may omit evidence needed for the tool call, making accurate tool retrieval depend on whole context. Existing context-retrieval methods are not tailored to multi-turn tool use, while current benchmarks, featuring short histories and easily distinguishable gold tools, make this limitation difficult to detect. We present SMARTool, a context retrieval framework that organizes interaction history into typed, independently selectable records and ranks them by retrieval utility. To make this utility observable, we construct a stress setting that combines long histories with confusable, non-substitutable tools. Our Counterfactual Utility Learning (CUL) uses a frozen teacher to measure each record's effect on target-tool recall and distills this signal into a lightw
    
[^23]: FlowBD-R1：面向氧化还原液流电池研究的本体引导证据检索

    FlowBD-R1: Ontology-guided evidence retrieval for redox flow-battery research

    [https://arxiv.org/abs/2612.42468](https://arxiv.org/abs/2612.42468)

    FlowBD-R1是一种将本体引导知识图谱与混合文本检索相结合的检索增强生成系统，在氧化还原液流电池研究问答任务中以93.3%的自动评分通过率优于纯文本RAG和单独使用的语言模型。

    

    氧化还原液流电池的文献涵盖多种化学体系，且在不同加工与运行条件下获得的结果不一定可以相互迁移。我们开发了FlowBD-R1，这是一种检索增强生成（RAG）系统，它将带有来源链接、本体引导的知识图谱与混合文本检索以及基于规则的图谱证据筛选相结合。我们在开发阶段使用的70个问题和20个保留的对抗性问题上测试了FlowBD-R1、纯文本混合RAG以及单独使用的语言模型，每个问题和设置下各有两个回答。基于自动评分标准的通过率分别为168/180（93.3%）、155/180（86.1%）和152/180（84.4%）。在保留的子集上，两种检索设置分别通过了36/40和30/40个回答（配对置换检验 p=0.125）。三位领域专家依据参考要点对90个第一轮FlowBD-R1回答进行了评分；在科学准确性、完整性和实用实用性方面的平均得分为……

    arXiv:2612.42468v1 Announce Type: cross  Abstract: Redox flow-battery literature spans several chemistries, and results obtained under different processing and operating conditions are not necessarily transferable. We developed FlowBD-R1, a retrieval-augmented generation (RAG) system that combines a source-linked, ontology-guided knowledge graph with hybrid text retrieval and rule-based screening of graph evidence. We tested FlowBD-R1, text-only hybrid RAG and a language model alone on 70 questions used during development and 20 held-out adversarial questions, with two responses per question and setting. Automated rubric-based pass rates were 168/180 (93.3%), 155/180 (86.1%) and 152/180 (84.4%), respectively. On the held-out subset, the two retrieval settings passed 36/40 and 30/40 responses (paired permutation p=0.125). Three domain experts rated the 90 first-round FlowBD-R1 answers with reference key points; mean scores for scientific accuracy, completeness and practical utility were
    
[^24]: DriftSID-Bench：度量生成式推荐中的语义ID码本漂移、头部与冷启动权衡及服务物理特性

    DriftSID-Bench: Measuring Semantic-ID Codebook Drift, Head-vs-Cold Trade-Offs, and Serving Physics in Generative Recommendation

    [https://arxiv.org/abs/2612.42339](https://arxiv.org/abs/2612.42339)

    该论文提出DriftSID-Bench——首个严格因果的开源生成式推荐基准，通过在评估窗口前冻结SID分词器消除了现有离线评估中的未来数据泄露问题，从而能够真实量化语义ID码本漂移、头部与冷启动权衡及线上服务特性。

    

    生成式推荐器以紧凑的 $L$ 令牌语义ID（SID）取代了扁平的百万级物品嵌入表，这些SID来自对预训练内容嵌入的残差量化。现有离线评估存在一个共同的结构性缺陷：SID分词器在留一法（leave-last-one-out）划分之前就在完整的多年物品目录上进行拟合，从而泄露了未来的物品分布并掩盖了纵向的码本漂移。我们提出DriftSID-Bench，这是一个开源、严格因果的12窗口基准，涵盖三个宽松许可领域（时尚、媒体、知识）中22,993名用户与12,259件物品的396,166条时序交互，其中57.3%的物品在 $T_4$ 分词器冻结之后才出现，产生了83,304个第0天冷启动事件。在三个随机种子下对四种分词器和六个序列推荐器进行评估，得出四项发现。第一，尺度感知的正交投影（SRQ-VAE）将层级间残差耦合 $|\cos(e_l, r_{l+1})|$ 降低了1.9……（摘要原文在此处截断）

    arXiv:2612.42339v1 Announce Type: cross  Abstract: Generative recommenders replace flat million-scale item embedding tables with compact $L$-token Semantic IDs (SIDs) from residual quantization of pretrained content embeddings. Existing offline evaluations share a structural flaw: the SID tokenizer is fit on the full multi-year item catalog before leave-last-one-out splitting, leaking future item distributions and hiding longitudinal codebook drift. We introduce DriftSID-Bench, an open-source, strictly causal 12-window benchmark of 396,166 chronological interactions across 22,993 users and 12,259 items in three permissively licensed domains (fashion, media, knowledge), where 57.3% of items arrive after the $T_4$ tokenizer freeze, yielding 83,304 Day-0 cold-start events. Evaluating four tokenizers and six sequential recommenders across three seeds yields four findings. First, scale-aware orthogonal projection (SRQ-VAE) reduces inter-level residual coupling $|\cos(e_l, r_{l+1})|$ by $1.9
    
[^25]: 通过时序优化与语义决策模型增强学习型相关性淘汰机制

    Enhancing Learned Relevance Eviction with Temporal Optimization and Semantic Decision Models

    [https://arxiv.org/abs/2612.42192](https://arxiv.org/abs/2612.42192)

    该论文通过中和长度偏差项、时序记录交换和基于部分会话视图的语义决策分数三种手段增强学习型相关性淘汰机制，在固定存储预算下显著提升了长时程智能体保留完整证据集的性能。

    

    arXiv:2612.42192v1 公告类型：cross。摘要：长时程智能体必须在未来查询未知的情况下，在固定存储预算下决定保留哪些记录。我们通过以下方式扩展了学习型相关性淘汰机制：中和其拟合的对数长度项、通过时序记录交换重新分配token预算，并利用来自部分会话视图的语义决策分数来调整局部排名。在SubtleMemory数据集上20%的WordPiece容量下，Length + Temporal LRE在1,522个完整证据集中保留了87个，而适应性原始LRE仅保留了55个（相对提升58.18%）。探索性的广义Jev融合（α=0.75）保留了85个（相对同一基线提升54.55%）。在预设权重（α=0.50）下，相对于长度中和LRE，广义Jev将有界混合检索返回的完整证据集从1,522中的32个增加到57个（提升78.13%），并将短证据保留从599个会话中的31个增加到88个（提升183.87%）。Shortest-First（最短优先）和Observable Length Control（可观测长度控制）则保留了更多的完整证据集……（摘要在此处被截断）

    arXiv:2612.42192v1 Announce Type: cross  Abstract: Long-horizon agents must decide which records to retain under a fixed storage budget before future queries are known. We extend Learned Relevance Eviction (LRE) by neutralizing its fitted log-length term, reallocating the token budget through temporal record exchanges, and using semantic decision scores from partial session views to adjust local rankings. At 20% WordPiece capacity on SubtleMemory, Length + Temporal LRE preserves 87 complete evidence sets of 1,522 versus 55 for Adapted Original LRE (+58.18% relative). Exploratory broad Jev fusion ($\alpha=0.75$) preserves 85 (+54.55% against the same baseline). At the prespecified weight ($\alpha=0.50$), broad Jev increases complete sets returned by bounded hybrid retrieval from 32 to 57 of 1,522 (+78.13%) and short-evidence preservation from 31 to 88 of 599 sessions (+183.87%) relative to Length-Neutralized LRE. Shortest-First and Observable Length Control preserve more complete sets t
    
[^26]: 曝光感知的生成式创作者排序

    Exposure-Aware Generative Creator Ranking

    [https://arxiv.org/abs/2612.42165](https://arxiv.org/abs/2612.42165)

    REDS是一个曝光感知的分布塑形框架，通过基于KL散度的目标函数对生成式创作者排序进行正则化，在提升排序相关性的同时，将更多曝光量分配给知名度较低但相关的创作者，从而降低曝光集中度。

    

    基于大语言模型（LLM）的生成式排序器可以根据项目描述生成有序的创作者标识符列表，但标准的下一词元预测方式对于如何在具有不同先前知名度的创作者之间分配曝光量几乎没有控制能力。我们提出了REDS，这是一个面向生成式创作者排序的曝光感知分布塑形框架。REDS通过基于KL散度的目标函数，在知名度感知的群体级和创作者级曝光目标上对项目局部的创作者分布进行正则化。在两个创作者排行榜上的实验表明，REDS提升了排序相关性，将曝光量向知名度较低但相关的创作者转移，并降低了创作者群体和个体创作者之间的知名度集中度。

    arXiv:2612.42165v1 Announce Type: cross  Abstract: LLM-based generative rankers can produce ordered creator identifiers from project descriptions, but standard next-token prediction provides little control over how exposure is allocated across creators with different levels of prior visibility. We propose \textsc{REDS}, an exposure-aware distribution shaping framework for generative creator ranking. \textsc{REDS} regularizes the project-local creator distribution using KL-based objectives over visibility-aware group and creator-level exposure targets. Experiments on two creator leaderboards show that \textsc{REDS} improves ranking relevance, shifts exposure toward less visible but relevant creators, and reduces visibility concentration across creator groups and individual creators.
    
[^27]: 谁被看见？从排序到生成中的创作者可见性

    Who Gets Seen? Creator Visibility from Ranking to Generation

    [https://arxiv.org/abs/2612.42157](https://arxiv.org/abs/2612.42157)

    该论文提出曝光感知排序框架，通过在成对学习中引入创作者先前关注度相对于查询特定突出度的信号，在不牺牲相关性的前提下控制创作者搜索中的曝光分配，并进一步揭示了排序阶段的可见性如何传播到下游生成阶段。

    

    生成式搜索日益塑造着在线可见性，它不仅决定哪些来源被检索和排序，还决定其中哪些最终被选中并呈现在生成的回复中。我们在创作者搜索场景中研究这一问题——在该场景中，先前的关注度在创作者层面累积，而相关性却因查询而异。这带来了一个可见性挑战：高知名度的创作者也可能高度相关，因此无法通过将知名度本身视为不利因素来控制曝光。我们提出了曝光感知排序，这是一个成对学习框架，它在保持相关性作为首要排序信号的同时，将相对于查询特定排序突出度的先前关注度纳入考量。随后，我们研究了由此产生的可见性模式如何传播到下游生成阶段。我们的研究结果表明，排序阶段的曝光可以在不牺牲相关性的情况下得到控制，但生成阶段仍然是……（原文摘要在此处截断）

    arXiv:2612.42157v1 Announce Type: new  Abstract: Generative search increasingly shapes online visibility by deciding not only which sources are retrieved and ranked, but also which of them are ultimately selected and presented in generated responses. We study this problem in creator search, where prior attention is accumulated at the creator level while relevance varies across queries. This creates a visibility challenge: highly prominent creators may also be highly relevant, so exposure cannot be controlled by treating prominence itself as undesirable. We introduce Exposure-Aware Ranking (EAR), a pairwise learning framework that incorporates prior attention relative to query-specific ranking prominence while preserving relevance as the primary ranking signal. We then study how the resulting visibility patterns propagate through downstream generation. Our findings show that ranking-stage exposure can be controlled without necessarily sacrificing relevance, but generation remains an ind
    
[^28]: 从未发送的啁啾：基于彩虹波束成形的低轨卫星ISAC虚拟FMCW感知

    A Chirp Never Sent: Virtual FMCW Sensing via Rainbow Beamforming for LEO Satellite ISAC

    [https://arxiv.org/abs/2612.42124](https://arxiv.org/abs/2612.42124)

    本文提出Rainbow-FMCW，巧妙地将宽带波束成形的波束斜视局限转化为感知机制，通过时变彩虹波束成形在接收端形成虚拟啁啾，从而在无法控制通信波形的低轨卫星ISAC场景中实现虚拟FMCW感知与宽角度同时覆盖。

    

    低轨（LEO）通信卫星可提供广域覆盖。在双基地低轨通信感知一体化（ISAC）中，地面雷达接收机利用卫星通信信号对空中目标产生的回波进行感知，无需专门的感知发射信号，但无法控制通信波形。本文提出了Rainbow-FMCW，使接收机能够在进行虚拟调频连续波（FMCW）感知的同时观测宽角度扇区。其核心思想是将宽带波束成形的两个固有局限转化为感知机制：首先，彩虹波束成形通过真时延元件和移相器利用波束斜视效应实现同时的多角度覆盖；其次，Rainbow-FMCW采用时变彩虹波束成形，沿三角轨迹扫描每个方向所观测的窄子带，从而形成一个虚拟啁啾。该虚拟啁啾产生延迟-多普勒……（摘要原文在此处被截断）

    arXiv:2612.42124v1 Announce Type: cross  Abstract: Low Earth orbit (LEO) communications satellites provide wide-area coverage. In bistatic LEO integrated sensing and communications (ISAC), a ground radar receiver exploits the echoes of the satellites communication signals from aerial targets without dedicated sensing transmissions, but cannot control the communication waveform. In this paper, we put forth Rainbow-FMCW, which enables virtual frequency-modulated continuous-wave (FMCW) sensing at the receiver while simultaneously observing a wide angular sector. The key idea is to turn two wideband beamforming limitations into a sensing mechanism. First, rainbow beamforming exploits the beam-squint effect through true-time-delay elements and phase shifters for simultaneous angular coverage. Second, Rainbow-FMCW uses time-varying rainbow beamforming to sweep the narrow subband observed in each direction along a triangular trajectory, forming a virtual chirp. The virtual chirp induces a del
    
[^29]: 生成式搜索中什么保持不变？——关于答案内容、实体排名与引用来源的103天研究

    What Stays the Same in Generative Search? A 103-Day Study of Answer Content, Entity Rankings, and Cited Sources

    [https://arxiv.org/abs/2612.42011](https://arxiv.org/abs/2612.42011)

    本文通过对DeepSeek、Qwen和腾讯元宝三个生成式搜索平台长达103天、共27,304条回复的系统性追踪观测，首次量化了生成式搜索答案在文本内容、实体排名和引用来源上的稳定性随时间间隔增大而持续衰减的规律。

    

    假设相隔一周的两个答案以完全相同的顺序列出了同十位歌手。如果从同一答案池中随机抽取的两个列表往往也能达到同样高的一致程度，那么这种一致还有多大信息量？我们对DeepSeek、Qwen（通义千问）和腾讯元宝进行了为期103天的追踪，每天针对12个固定的中文提示词各安排八次观测，经筛选共保留27,304条回复，其中27,303条为按计划时间采集。我们在不同时间间隔和日历窗口下对答案特征进行了比较。在所有三个平台上，连续12字符字符串集合的重叠度在四周间隔时均低于一周间隔时；无论是从同一时间起点向前比较，还是从同一终点向后追溯，这一模式均成立。在1,823个列表类提示的共同起点上，实体重叠度从3小时时的59.9%降至28天时的56.2%，首位列出项发生变化的可能性从36.3%升至52.0%，引用URL的重叠度从28.4%降至（原文摘要在此处截断）。

    arXiv:2612.42011v1 Announce Type: new  Abstract: Suppose two answers a week apart list the same ten singers in exactly the same order. How informative is that agreement if two lists drawn at random from the same pool of answers often agree just as closely? We followed DeepSeek, Qwen, and Tencent Yuanbao for 103 days, scheduling eight observations per day for each of 12 fixed Chinese prompts. Screening retained 27,304 responses, including 27,303 at scheduled times.   We compared answer features across time lags and calendar windows. On all three platforms, the overlap between sets of contiguous 12-character strings was lower at four weeks than at one week. The pattern held whether we compared responses from a common start or worked backward from a common endpoint. Across 1,823 common starts for list prompts, entity overlap fell from 59.9% at 3 hours to 56.2% at 28 days, the probability of a change in the first listed item rose from 36.3% to 52.0%, and cited URL overlap fell from 28.4% t
    
[^30]: 地理情景情感编码：一种仅凭位置和时间估计场景氛围的音乐推荐方法

    Geo-Scenic Affect Coding: A Music Recommendation Method That Estimates the Atmosphere of a Scene from Location and Time

    [https://arxiv.org/abs/2612.41899](https://arxiv.org/abs/2612.41899)

    该论文提出Geo-Scenic Affect编码方法，仅利用位置和时间信息，通过景观地图、天气数据、场所情感质量与Hevner形容词簇五个映射步骤估计场景氛围，并推荐最接近该氛围目标点的歌曲。

    

    人们会从某时某地的景观、天气、时刻和季节中感知其氛围，并想象与之相配的音乐。然而，当前的地图大多只包含静态属性，难以量化动态变化的氛围并将其与音乐联系起来。我们提出了地理情景情感编码，这是一种仅通过位置和时间就能估计场景氛围的音乐推荐方法，包含五个映射步骤：1）根据景观地图和天气数据构建由景观、天气、时刻和季节组成的场景；2）基于场所的情感质量，将该场景映射到愉悦-唤醒平面上；3）计算置于同一平面上的Hevner八个形容词簇的强度；4）在Hevner音乐元素空间中生成一个目标点；5）在由音频提取的音乐元素所表示的歌曲中，选择最接近目标点的歌曲。在一项12名参与者的评估中，所选歌曲……

    arXiv:2612.41899v1 Announce Type: new  Abstract: People sense the atmosphere of a time and place from its landscape, weather, time of day, and season and imagine music that fits it. However, current maps mostly hold static attributes, making it difficult to quantify the dynamically changing atmosphere and link it to music. We propose Geo-Scenic Affect Coding, a music recommendation method that estimates the atmosphere of a scene from location and time alone through five maps: 1) constructing a scene of landscape, weather, time of day, and season from a landscape map and weather data; 2) placing the scene on the pleasure-arousal plane based on the affective quality of places; 3) computing the strengths of Hevner's eight adjective clusters placed on the same plane; 4) generating a target point in a space of Hevner's musical elements; and 5) selecting the song closest to the target point among songs represented by audio-extracted musical elements. In a 12-participant evaluation, songs sel
    
[^31]: Rank-1首先失效：降维密集检索中的下尾相关边际

    Rank-1 Fails First: Lower-Tail Margins in Dimension-Reduced Dense Retrieval

    [https://arxiv.org/abs/2612.41879](https://arxiv.org/abs/2612.41879)

    降维检索中排名第一的文档最先失效——截断到32维使Success@1下降50-66%，相关边际较小的查询最易失败，且PCA在保留首位排名方面优于截断和随机投影。

    

    降低嵌入维度可以在保留候选检索的同时改变哪个文档排名第一。我们使用前缀截断、文档拟合主成分分析（PCA）和高斯随机投影，在三个嵌入模型中检验这种差异。在BEIR SciFact和NFCorpus数据集上，从全维度截断到32维使Success@1相对于其原始值下降了50-66%，而Success@100仅下降13-27%。在全维度相关边际为正的查询中，较小的边际与截断后更频繁的检索失败相关。在允许多个文档相关的NFCorpus上，相关边际比无标签的top-1/top-2分数差距更能预测这些失败。在相同维度下，PCA在SciFact上比截断或随机投影保留更多的rank-1成功率。一项单独的合成压力测试说明了指定目标的排序如何随维度变化。

    arXiv:2612.41879v1 Announce Type: new  Abstract: Reducing embedding dimensionality can preserve candidate retrieval while changing which document ranks first. We examine this difference in three embedding models using prefix truncation, document-fit principal component analysis (PCA), and Gaussian random projection. On the BEIR SciFact and NFCorpus collections, truncation from full width to 32 dimensions reduces Success@1 by 50-66% relative to its original value, compared with 13-27% for Success@100. Among queries with positive full-width relevance margins, smaller margins are associated with more frequent failures after truncation. On NFCorpus, where multiple documents can be relevant, the relevance margin predicts these failures better than the label-free top-1/top-2 score gap. At equal dimensionality, PCA retains more rank-1 success than truncation or random projection on SciFact. A separate synthetic stress test illustrates how designated-target ordering varies with dimensionality 
    
[^32]: GR-MARC：面向短视频推荐中长期用户留存的群组鲁棒多归因奖励校准

    GR-MARC: Group-Robust Multi-Attribution Reward Calibration for Long-Term User Retention in Short-Video Recommendation

    [https://arxiv.org/abs/2612.41843](https://arxiv.org/abs/2612.41843)

    该论文提出GR-MARC统一框架，通过群组鲁棒的多归因奖励校准来处理不同用户群体多样化的长期留存归因路径，并平衡延迟反馈标签的完整性与实时反馈的响应性，从而优化短视频推荐中的长期用户留存。

    

    长期用户留存是短视频推荐中的关键目标。然而，精确优化留存仍然具有挑战性，因为用户表现出多样化的行为模式，其通向长期参与 engagement 的路径各不相同。同一交互信号对不同用户可能反映不同程度的长期价值，这使得在统一建模范式下进行留存归因变得困难。此外，可靠的留存结果需要一个延迟的观察窗口，而实时交互提供的是新鲜但不完整的反馈，这在标签完整性与模型响应性之间造成了固有的权衡。为应对这些挑战，我们提出了 GR-MARC（Group-Robust Multi-Attribution Reward Calibration，群组鲁棒多归因奖励校准），一个用于长期留存优化的统一框架。GR-MARC 利用带有成熟回访标签的延迟反馈离线数据流来训练多归因奖励模型，以捕获互补……（原文摘要至此截断）

    arXiv:2612.41843v1 Announce Type: new  Abstract: Long-term user retention is a critical objective in short-video recommendation. However, accurately optimizing retention remains challenging because users exhibit diverse behavioral patterns with different pathways toward long-term engagement. The same interaction signal may reflect different levels of long-term value for different users, making retention attribution difficult under a unified modeling paradigm. Moreover, reliable retention outcomes require a delayed observation window, whereas real-time interactions provide fresh but incomplete feedback, creating an inherent trade-off between label completeness and model responsiveness. To address these challenges, we propose GR-MARC (Group-Robust Multi-Attribution Reward Calibration), a unified framework for long-term retention optimization. GR-MARC leverages a delayed-feedback offline data stream with mature revisit labels to train a multi-attribution reward model, capturing complement
    
[^33]: 个性化为小型RAG写作者带来了什么？个性化长文本生成中的主题、长度与评判者

    What Does Personalization Buy a Small RAG Writer? Topic, Length and Judges in Personalized Long-Form Generation

    [https://arxiv.org/abs/2612.41820](https://arxiv.org/abs/2612.41820)

    该研究发现小型RAG写作模型的个性化增益主要来自目标用户自身文本而非主题匹配信息，表面收益很大程度上是长度效应，且智能体推理或训练并不能稳定超越简单的检索草稿。

    

    个性化生成通常将用户检索到的过往写作放入提示中。我们研究了这种上下文对小型开放语言模型的贡献，以及智能体式推理或训练是否能改进针对特定用户的生成。在LongLaMP和LaMP数据集上，我们比较了目标用户档案、主题匹配的其他用户档案和无档案三种条件，并在真实文本上评估了LLM评判者与作者身份模型。首先，批判-修改、证据规划和草稿选择并不能稳定地超越简单的检索草稿。其次，在长文本LongLaMP任务上，主题匹配的其他用户档案在7B模型上似乎保留了目标用户METEOR增益的56-98%，但这一比例在很大程度上是长度效应：无档案的草稿要短得多，而一旦草稿长度匹配，或改用BERTScore或作者身份模型评分，大部分增益便来自目标用户自己的文本，这与短文本LaMP-4/5/7上的结果一致。第三，规模高达72B的LLM评判者主要追踪查询相关性……（原文摘要在此处截断）

    arXiv:2612.41820v1 Announce Type: new  Abstract: Personalized generation often places a user's retrieved past writing in the prompt. We study what this context contributes to small open language models and whether agentic inference or training improves user-specific generation. Across LongLaMP and LaMP, we compare target-user profiles, topic-matched other-user profiles and no-profile conditions, and we evaluate LLM judges and authorship models on real texts. First, critique-and-refine, evidence planning and draft selection do not reliably beat a retrieval draft. Second, on long-form LongLaMP a topic-matched other user's profile appears to retain 56-98% of the target user's METEOR gain at 7B, but this share is largely a length effect: no-profile drafts are much shorter, and once drafts are length-matched, or scored with BERTScore or authorship models, most of the gain comes from the target user's own texts, as on short-form LaMP-4/5/7. Third, LLM judges up to 72B track query relevance m
    
[^34]: 基于B-Cubed分数的实体数量紧致界限

    Sharp Bounds on Entity Counts from B-Cubed Scores

    [https://arxiv.org/abs/2612.41778](https://arxiv.org/abs/2612.41778)

    该论文推导出在给定B-Cubed精确率和召回率下真实实体数量的紧致上下界，并提出仅含十四个数字的报告规则即可可靠检测实体计数错误，实验表明即使F1超过0.90的系统仍可能产生超过5%的实体计数误差。

    

    实体解析系统按精确率和召回率进行评分，其输出随后被用于计数。我们展示了这些评分在多大程度上能反映真实的计数值。对于一个给定的已报告划分（具有按记录加权的B-cubed精确率和召回率），我们推导出真实实体数量的界限，这些界限在复制条件下是紧致的。当仅披露最大聚类规模和少量规模频率时，这些界限仍然保持紧致，因为缺失直方图的一种补全方式即可给出两个端点。第二个界限利用了单一文件上的计数必须为整数这一事实。在公开基准文件上，128个F1不低于0.90的匹配设置中，有46个对实体数量的计算误差超过5%。我们将这些界限转化为一条包含十四个数字的报告规则。在所有设置中，该规则证明了141次计数错误，而使用完整直方图则为149次。更新的匹配器并未缩小这一差距，谨慎地选择阈值也无济于事。在使用标注数据调节阈值的情况下，一个预训练……（摘要在此处截断）

    arXiv:2612.41778v1 Announce Type: cross  Abstract: Entity resolution systems are graded on precision and recall, and their output is then used to count. We show how much the grades say about the count. For a fixed reported partition with record-weighted B-cubed precision and recall, we derive bounds on the number of true entities that are sharp under replication. They stay sharp when only the largest cluster size and a few size frequencies are disclosed, because one completion of the missing histogram gives both endpoints. A second bound uses the fact that counts on a single file are integers. On public benchmark files, 46 of 128 matching settings with F1 of at least .90 miscount the entities by more than 5%. We turn the bounds into a reporting rule of fourteen numbers. Across all our settings it proves 141 miscounts, against 149 for the full histogram. Newer matchers do not close the gap, and a careful choice of threshold does not either. With thresholds tuned on labeled data, a pretr
    
[^35]: AMScale-D 技术报告

    AMScale-D Technical Report

    [https://arxiv.org/abs/2612.41739](https://arxiv.org/abs/2612.41739)

    提出AMScale-D师生蒸馏架构，通过参数/数据/特征扩展、多场景数据扩展和多轮训练三种互补策略构建三个差异化教师模型，在实际线上服务约束下显著提升广告推荐能力。

    

    在这篇论文中，我们提出了面向知识蒸馏的广告模型扩展（AMScale-D），这是一个全面的师生蒸馏架构，旨在探索如何在实际线上服务约束下获得更强的推荐能力。我们研究了三种互补的扩展策略来构建三个不同的教师模型。具体而言，我们首先在保持在线服务模型架构和训练范式不变的前提下，探索参数、数据和特征层面的模型扩展，构建了同域教师模型。为缓解标签稀疏性问题，我们随后引入来自多个场景的数据并研究场景扩展，构建了流式 LFM 教师。为更好地捕捉用户的长期偏好，我们用多轮训练取代传统的流式训练范式，构建了静态 LFM 教师。在此基础上，我们开发了一个实用的知识蒸馏框架，将教师与学生解耦……

    arXiv:2612.41739v1 Announce Type: new  Abstract: In this paper, we propose Advertising Model Scaling for Knowledge Distillation (AMScale-D), a comprehensive teacher-student distillation architecture that explores how to obtain stronger recommendation capability within practical serving constraints. We investigate three complementary scaling strategies to construct three distinct teachers. Specifically, we first explore model scaling in parameters, data, and features while keeping the architecture and training paradigm of the online-serving model unchanged, resulting in In-Domain Teacher. To alleviate label sparsity, we then incorporate data from multiple scenarios and investigate scenario scaling, resulting in Streaming LFM Teacher. To better capture users' long-term preferences, we replace the conventional streaming training paradigm with multi-epoch training, yielding Stationary LFM Teacher. We then develop a practical knowledge distillation framework that decouples teacher and stude
    
[^36]: AGE：将生成结果聚合为证据的组合图像检索

    AGE: Aggregating Generations as Evidence for Composed Image Retrieval

    [https://arxiv.org/abs/2612.41543](https://arxiv.org/abs/2612.41543)

    提出免训练的AGE流水线，通过将MLLM的多次生成结果作为证据进行采样与聚合——在查询阶段汇集多个目标描述的嵌入以检索候选，在候选阶段进行验证——从而提升零样本组合图像检索的准确性。

    

    零样本组合图像检索（ZS-CIR）旨在无需任务特定训练的情况下，根据参考图像和修改文本检索目标图像。一种常见的免训练流程是让多模态大语言模型（MLLM）生成目标描述，然后通过CLIP相似度检索图像。该流程存在两个误差来源：单次随机生成的描述可能遗漏或误解读修改所要求的细节；全局CLIP相似度也可能对检索到的候选图像排序不当，因为它并不直接验证所要求的修改。我们提出了用于组合图像检索的AGE（Aggregating Generations as Evidence，聚合生成结果作为证据），这是一种免训练的采样与聚合MLLM推理流水线。AGE将MLLM的每次生成视为部分证据而非最终决策。在查询阶段，它采样多个目标描述并汇集其嵌入向量以检索候选集合。在候选阶段，同一个MLLM产生重复的……

    arXiv:2612.41543v1 Announce Type: cross  Abstract: Zero-shot composed image retrieval (ZS-CIR) retrieves a target image from a reference image and modification text without task-specific training. A common training-free pipeline asks a multimodal large language model (MLLM) to generate a target description and then retrieves images by CLIP similarity. This pipeline has two sources of error. A single stochastic description may omit or misinterpret details required by the modification. Global CLIP similarity may also misorder retrieved candidates because it does not directly verify the requested change. We propose AGE (Aggregating Generations as Evidence) for Composed Image Retrieval, a training-free sample-and-aggregate MLLM inference pipeline. AGE treats each MLLM generation as partial evidence rather than a final decision. At the query stage, it samples target descriptions and pools their embeddings to retrieve a candidate set. At the candidate stage, the same MLLM produces repeated r
    
[^37]: 一种受海马体启发的生物医学RAG节点索引：在一个小型、词汇特征强的基准上什么有效、什么无效

    A Hippocampus-Inspired Node Index for Biomedical RAG: What Helped and What Did Not on a Small, Lexically Strong Benchmark

    [https://arxiv.org/abs/2612.34231](https://arxiv.org/abs/2612.34231)

    受海马体索引理论启发，本文构建了融合词汇搜索、MeSH概念图谱、个性化PageRank与加权排序融合、并提供证据链的生物医学RAG检索系统，但消融实验表明节点索引仅带来边际提升，而PPR反而降低了检索效果。

    

    面向生物医学文本的检索增强生成（RAG）系统必须找到正确的段落并展示其来源。受海马体索引理论的启发，我们在1390万个文本块（药品标签、临床试验记录、PubMed、PMC）上构建了一个检索系统，该系统结合了词汇搜索、以MeSH为锚点的概念图谱（290万个节点、860万条边）、个性化PageRank（PPR）扩散以及加权排序融合，并为每个答案列出证据链。我们在一个自建的小型50题基准（主要为药品、试验和数字类问题，这些类型有利于词汇搜索）上进行了累积消融实验，其相关性池通过两位LLM评审标注的548个问题-文本块对进行了扩展，覆盖了所有检索到的前5名文本块。在同一运行中，内存中的节点索引运行时间约为基准时间的0.55（可能被高估），并将hit@5改变了一道题（0.740对0.760）。添加PPR（使用我们的图和种子）则将hit@5降低到0.600（对基线0胜8负）……

    arXiv:2612.34231v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) over biomedical text must find the right passage and show where it came from. Inspired by hippocampal indexing theory, we built a retrieval system over 13.9M chunks (drug labels, trial records, PubMed, PMC) that combines lexical search, a MeSH-anchored concept graph (2.9M nodes, 8.6M edges), personalized PageRank (PPR) spreading, and weighted rank fusion, and that lists the evidence trail of every answer. We ablate it cumulatively on a small, self-built 50-question benchmark (mostly drug, trial and numeric questions, which favor lexical search) whose relevance pool, extended by 548 question-chunk pairs graded by two LLM judges, covers every retrieved top-5 chunk. An in-memory node index ran at about 0.55 of the base time within the same run (probably an overestimate) and changed hit@5 by one question (0.740 vs. 0.760). Adding PPR (with our graph and seeds) lowered hit@5 to 0.600 (0 wins, 8 losses agai
    
[^38]: 基于检索增强生成（RAG）实现固态电解质数据库的大规模统一集成与结构归档

    Large-scale Unified Integration and Structural Archive of Solid-State Electrolyte Databases Enabled by Retrieval-Augmented Generation (RAG)

    [https://arxiv.org/abs/2612.33421](https://arxiv.org/abs/2612.33421)

    本文利用检索增强生成（RAG）技术，将三个开放的实验性固态电解质电导率数据集与Materials Project数据库进行统一整合，建立了每条实验电导率数据与唯一晶体结构标识符相链接的大规模结构化数据库，解决了实验数据碎片化且难以与具体晶型关联的关键瓶颈。

    

    固态电解质（SSE）的发展日益受到以数据为中心的筛选方法和机器学习方法的推动，然而实验电导率数据记录仍然难以大规模复用，因为这些数据是碎片化的，且通常无法通过机器方式与特定的晶体结构进行关联。诸如Materials Project（MP）等通用数据库提供了经过整理的结构和计算描述符，但通常缺乏实验测量的离子电导率。相反，专门的SSE数据集虽然整理了电导率测量数据，但往往只提供粗糙或不一致的结构描述符（例如材料族标签、空间群），导致所报告的电导率对应于哪种晶型（多形体）并不明确。我们通过将三个开放的实验性SSE电导率数据集与MP进行协调统一来解决这一瓶颈，创建了一个合并数据集，其中每条保留的电导率测量数据都与唯一的MP标识符相关联并进行了标注……（摘要原文在此处截断）

    arXiv:2612.33421v1 Announce Type: cross  Abstract: The development of solid-state electrolytes (SSEs) is increasingly driven by data-centric screening and machine-learning approaches, yet the experimental conductivity record remains difficult to reuse at scale because it is fragmented and often not machine-linkable to a specific crystal structure. Generalist databases such as the Materials Project (MP) provide curated structures and computed descriptors, but typically lack experimentally measured ionic conductivities. Conversely, specialist SSE datasets curate conductivity measurements but frequently provide only coarse or inconsistent structural descriptors (e.g. family labels, space group), leaving it ambiguous which polymorph a reported conductivity pertains to.   We address this bottleneck by harmonizing three open experimental SSE conductivity datasets against MP, creating a merged corpus in which each retained conductivity measurement is linked to a unique MP identifier and annot
    
[^39]: 固定惩罚探针下向量长度会改变MTEB分类任务的排名

    Vector length shifts MTEB classification rankings under a fixed-penalty probe

    [https://arxiv.org/abs/2612.23818](https://arxiv.org/abs/2612.23818)

    该论文发现MTEB分类任务的排名对向量长度敏感：将返回未归一化向量的模型以单位长度重新评分后，37个模型中有30个排名下降（最多下降58位），且共有715个模型对交换了顺序，表明向量长度会显著改变固定惩罚探针下的MTEB分类排名。

    

    用于文档路由和筛选的文本嵌入模型通常通过大规模文本嵌入基准（MTEB）来选择。其分类任务通过在每个类别的少量冻结向量上训练带有固定 $\ell_2$ 惩罚的逻辑回归探针来为模型打分，而将向量缩放 $c$ 倍等价于将该惩罚除以 $c^2$。对所有包含分类分数的254个英语模型进行审计后发现，58个模型根据其配置返回未归一化的向量，另有7个模型可能也是如此。通过基准自身的流程对其中37个模型重新评分，将每个向量归一化为单位长度（83%的官方任务分数在半分以内复现）。在单位长度下，所有37个模型在Banking77上的准确率均下降，而35个模型在TweetSentimentExtraction上的准确率上升。在七任务分类排名中，Kendall's $\tau_b$ 为0.955，共有715个模型对交换了排名顺序。37个模型中有30个排名下降，最多下降58位。

    arXiv:2612.23818v1 Announce Type: new  Abstract: Text-embedding models for routing and filtering documents are often chosen with the Massive Text Embedding Benchmark (MTEB). Its classification tasks score a model by training a logistic-regression probe with a fixed $\ell_2$ penalty on a few frozen vectors per class, and rescaling the vectors by $c$ is equivalent to dividing that penalty by $c^2$. An audit of the 254 English models with all classification scores finds 58 that return unnormalised vectors by their configuration and 7 more that probably do. Thirty-seven of them were re-scored through the benchmark's own pipeline with each vector normalised to unit length (83% of official task scores reproduce within half a point). At unit length, Banking77 accuracy falls for all 37 models and TweetSentimentExtraction accuracy rises for 35. In the seven-task classification ranking, Kendall's $\tau_b$ is 0.955 and 715 model pairs swap order. Thirty of the 37 models fall, by up to 58 places, 
    
[^40]: FiGen：面向短视频搜索中交互增强预排序的细粒度生成

    FiGen: Fine-Grained Generation for Interaction-Enhanced Pre-Ranking in Short-Video Search

    [https://arxiv.org/abs/2612.22932](https://arxiv.org/abs/2612.22932)

    提出FiGen框架，将跨塔对齐重构为条件生成任务，通过双向Q2V/V2Q生成器合成细粒度候选表示并结合目标感知交叉注意力，增强了短视频搜索预排序中查询条件下的细粒度匹配与交互能力。

    

    短视频搜索的预排序需要在严格的延迟约束下，对每个查询的数千个候选视频进行打分。主流的双塔架构虽然高效，但缺乏早期的跨侧交互，难以捕捉以查询为条件的匹配信号。现有的交互增强方法大多遵循判别式对齐范式，即将一个塔拟合到平均表示上，这削弱了细粒度监督，并掩盖了相关视频之间固有的语义多样性。我们提出FiGen，一种细粒度生成式对齐框架，将跨塔对齐重新表述为条件生成任务。FiGen采用双向的Q2V和V2Q生成器来合成具有层间语义和层内变化的细粒度候选级表示，并结合目标感知的交叉注意力来聚合最具信息量的生成语义以用于后期交互，从而注入丰富的跨……

    arXiv:2612.22932v1 Announce Type: new  Abstract: Short-video search pre-ranking must score thousands of candidate videos per query under strict latency constraints. The prevailing two-tower architecture, though efficient, lacks early cross-side interaction and struggles to capture query-conditioned matching signals. Existing interaction-enhanced methods mostly follow a discriminative alignment paradigm that fits one tower toward averaged representations, which weakens fine-grained supervision and obscures the inherent semantic diversity among relevant videos. We propose FiGen, a Fine-grained Generative alignment framework that reformulates cross-tower alignment as conditional generation. FiGen employs bidirectional Q2V and V2Q generators to synthesize fine-grained candidate-level representations with Inter-Level semantics and Intra-Level variations, together with target-aware cross-attention to aggregate the most informative generated semantics for late interaction, injecting rich cros
    
[^41]: 增强生成式推荐中的转移模式记忆与泛化能力

    Enhancing Transition Pattern Memorization and Generalization in Generative Recommendation

    [https://arxiv.org/abs/2612.21865](https://arxiv.org/abs/2612.21865)

    提出TMGRec框架，通过文本软token编码全局语义兴趣、以最近交互物品的SIDs作为条件前缀增强转移记忆，并引入协同检索增强生成模块CRAG，从而在生成式推荐中同时提升转移模式的记忆与泛化能力。

    

    基于语义ID（SIDs）的自回归生成式推荐（AGR）通过共享token促进知识共享与泛化，但由于物品区分度较弱，可能阻碍对转移模式的记忆。与此同时，大多数推荐都涉及未见过的转移，而模型对这类转移的预测准确性远低于已见过的转移，因此泛化能力对整体性能至关重要。为此，我们提出TMGRec，由TMGRec-B和一个协同检索增强生成模块CRAG组成。在TMGRec-B中，我们使用文本软token对用户历史进行编码，并通过基于查询的聚合和语义对比学习，将其浓缩为一个可泛化的全局语义兴趣。在该兴趣的引导下，解码器以最近交互物品的SIDs作为条件前缀来建模局部协同转移，从而增强记忆能力。此外，CRAG将每个训练样本的语义兴趣、目标……（摘要原文在此处截断）

    arXiv:2612.21865v1 Announce Type: new  Abstract: Autoregressive generative recommendation (AGR) based on semantic IDs (SIDs) promotes knowledge sharing and generalization via shared tokens but may hinder transition pattern memorization due to weaker item distinctions. Meanwhile, most recommendations involve unseen transitions, which models predict far less accurately than seen ones, making generalization crucial to overall performance. To this end, we propose TMGRec, comprising TMGRec-B and a collaborative retrieval-augmented generation module CRAG. In TMGRec-B, we encode user histories with textual soft tokens and condense them into a generalizable global semantic interest driven by query-based aggregation and semantic contrastive learning. Guided by this interest, the decoder models local collaborative transitions using the SIDs of recently interacted items as its conditional prefix to enhance memorization. Furthermore, CRAG organizes each training sample's semantic interest, target 
    
[^42]: 基于潜在稀疏词项的音频事件检索

    Audio Event Retrieval using Latent Sparse Terms

    [https://arxiv.org/abs/2612.20996](https://arxiv.org/abs/2612.20996)

    本文提出一种事后方法，利用稀疏自编码器从冻结的音频-文本编码器中提取潜在稀疏词表，使音频事件检索能够使用标准BM25倒排索引实现，并通过自动字幕扩展与对比相关性损失微调，在三个基准上超越稠密检索骨干模型。

    

    文本到音频事件检索是将自然语言查询与音频录音进行匹配的任务。当前系统依赖于稠密嵌入，而标准的倒排索引搜索无法支持这种方式。我们提出了“基于潜在稀疏词项的音频检索”这一事后方法，可以从冻结的音频-文本编码器中提取共享的稀疏词表。我们在编码器的嵌入上训练一个top-k稀疏自编码器（SAE），并将每个激活的特征解读为用于BM25检索的潜在词项。尽管仅在文本上进行训练，所学到的词表能够泛化到音频嵌入上，并在Clotho、AudioCaps和MECAT三个音频事件检索基准上达到与稠密检索相当的表现。随后，我们使用自动生成的字幕对每段录音进行扩展，并仅使用对比相关性损失对SAE进行微调。所得的稀疏检索器在Clotho上最高超过其稠密骨干模型6.0%，在AudioCaps上超过3.1%，在MECAT上超过10.7%，并在所有数据集上超越了所有基线方法。

    arXiv:2612.20996v1 Announce Type: new  Abstract: Text-to-audio event retrieval matches natural-language queries against audio recordings. Current systems rely on dense embeddings, which standard inverted-index search cannot serve. We introduce Retrieval Over Audio using latent Sparse Terms, a post-hoc method that extracts a shared sparse vocabulary from a frozen audio-text encoder. We train a top-k sparse autoencoder (SAE) on the encoder's embeddings and read each active feature as a latent term for BM25 retrieval. Despite training only on text, the learned vocabulary generalizes to audio embeddings and matches dense retrieval on three audio event retrieval benchmarks: Clotho, AudioCaps, and MECAT. We then expand each recording with automatically generated captions and fine-tune only the SAE with a contrastive relevance loss. The resulting sparse retriever surpasses its dense backbone by up to 6.0% on Clotho, 3.1% on AudioCaps, and 10.7% on MECAT, and beats every baseline at every repo
    
[^43]: KuaiRecV2：面向多样化与多任务推荐的大规模持续学习基准测试

    KuaiRecV2: Benchmarking Large-Scale Continual Learning for Diversified and Multi-task Recommendation

    [https://arxiv.org/abs/2611.16795](https://arxiv.org/abs/2611.16795)

    该论文提出KuaiRecV2基准，针对推荐系统中离线评估与在线效果不一致的问题，从大规模持续学习、组合多样性和多任务奖励权衡三个关键因素出发，为多样化与多任务推荐提供了评测基准。

    

    推荐系统基于用户的交互历史检索其感兴趣的项目，近来受益于语义表示空间和模型-数据规模的扩展，取得了多项关键技术进步。然而，从业者与研究人员经常遇到简单的离线评估与复杂的在线结果之间的严重不一致，且这一差距在大模型时代依然存在。在这项工作中，我们解决了导致这种不一致性的几个关键因素：1）大规模持续学习挑战，即在实际需求中需要动态项目池和分布偏移下保持模型的长期有效性；2）组合多样性挑战，要求生成策略在更精细的token级别和整体项目级别上解决准确性与多样性之间的权衡；3）多任务奖励权衡挑战……（摘要不完整，在此处被截断）

    arXiv:2611.16795v2 Announce Type: replace  Abstract: Recommender systems, which retrieve items of interest to users based on their interaction histories, have recently witnessed several key technological advancements, benefiting from the semantic representation space and model-data scaling. Nevertheless, practitioners and researchers have frequently encountered critical inconsistencies between simple offline evaluations and complex online results, and this gap still exists in the era of large models. In this work, we address several key factors that contribute to this inconsistency: 1) the \textit{large-scale continual learning challenge} that assumes a practical demand to maintain long-term model effectiveness under dynamic item pools and distributional shifts; 2) the \textit{combinatorial diversity challenge} that requires the generation strategy to solve the accuracy-diversity trade-off in both the finer token level and the holistic item level; and 3) the \textit{multi-task reward b
    
[^44]: BRIDGE：弥合生成式推荐中的语义量化鸿沟

    BRIDGE: Bridging the Semantic Quantization Gap for Generative Recommendation

    [https://arxiv.org/abs/2611.07425](https://arxiv.org/abs/2611.07425)

    该论文揭示了生成式推荐中的一个被忽视的瓶颈——语义量化鸿沟（SQG），即解码器仅接收离散语义ID而丢失了量化过程中丰富的连续语义结构，并提出了BRIDGE方法从接地、邻域和难度三个方面弥合这一鸿沟。

    

    生成式推荐通过自回归地生成语义标识符（SID）来检索物品，其中RQ-VAE将每个物品量化为分层的语义ID序列，解码器逐层生成该序列。我们识别出该范式中的一个被忽视的瓶颈：语义量化鸿沟（SQG）。量化过程从丰富的连续信号中推导出语义ID，包括码本质心、局部邻域几何结构和逐层熵。然而，解码器仅接收离散标识符，丢失了塑造这些标识符的语义结构。这种不匹配体现在三个方面：一是接地鸿沟，即当目标侧信息有限时，解码器缺乏语义锚点；二是邻域鸿沟，即词元级别的监督丢弃了物品间的相似性并加剧了曝光偏差；三是难度鸿沟，即尽管生成难度随深度递减，计算资源却被均匀分配。为了弥合SQG，我们提出了BRIDGE。

    arXiv:2611.07425v1 Announce Type: new  Abstract: Generative recommendation retrieves items by autoregressively generating Semantic IDs(SIDs), where an RQ-VAE quantizes each item into a hierarchical SID sequence that the decoder generates level by level. We identify an overlooked bottleneck in this paradigm: the Semantic Quantization Gap(SQG). Quantization derives SIDs from rich continuous signals, including codebook centroids, local neighborhood geometry, and level-wise entropy. However, the decoder receives only discrete identifiers and loses the semantic structure that shaped them. This mismatch manifests in three ways: a grounding gap, where the decoder lacks semantic anchors when target-side information is limited; a neighborhood gap, where token-level supervision discards inter-item similarity and exacerbates exposure bias; and a difficulty gap, where computation is allocated uniformly despite generation difficulty diminishing with depth.   To bridge the SQG, we propose BRIDGE. Co
    
[^45]: CST：面向网络讨论的轻量级风险分流与基于源文本的证据系统

    CST: Lightweight Risk Triage with Source-Grounded Evidence for Web Discussions

    [https://arxiv.org/abs/2611.01710](https://arxiv.org/abs/2611.01710)

    CST是一个可在普通CPU上运行的轻量级风险分流系统，它通过结合字符模式与固定多语言模型的句子含义来评估消息风险，并将相关消息分组后从各组依次选取，为版主提供保留原始措辞与回复的、基于源文本的证据。

    

    网络社区依靠版主来发现诸如侮辱、仇恨言论和诈骗等有害消息，但没有人能读完全部消息。现有工具为每条消息给出一个风险分数，这能告诉版主该看哪里，却不能告诉他们该读什么或如何核实。然而，含义取决于上下文：同样的回复“我同意。”，既可能支持、也可能反对将某人移出群组。因此，版主需要基于源文本的证据，而不仅仅是分数：即保留原始措辞及其回复的少数关键消息。我们提出了CST，一个轻量级的分流流水线，它先决定该看哪里，再决定该展示什么。它通过将捕捉确切措辞的字符模式与来自固定多语言模型的句子含义相结合来评估风险，因此能够处理多种语言，并可在普通CPU上运行。随后，它将相关消息分组，并从每组中依次选取，使有限的阅读预算能够覆盖讨论的不同部分，并将每条被选中的消息（原文此处截断）

    arXiv:2611.01710v1 Announce Type: new  Abstract: Web communities rely on moderators to catch harmful messages such as insults, hate speech, and scams, but no one can read every message. Existing tools give each message a risk score, which tells moderators where to look but not what to read or how to check it. Yet meaning depends on context: the same reply, "I agree.", can support or oppose removing someone from a group. Moderators therefore need source-grounded evidence, not just scores: a few key messages kept with their original wording and replies. We present CST, a lightweight triage pipeline that first decides where to look, then what to show. It scores risk by pairing character patterns, which capture exact wording, with sentence meaning from a fixed multilingual model, so it handles several languages and runs on an ordinary CPU. It then groups related messages and picks from each group in turn, so a small reading budget covers different parts of a discussion, and links every pic
    
[^46]: 定位、判断、阅读：基于知识点索引的角色专门化工具代理用于开放域多模态文档问答

    Locate, Judge, Read: Role-Specialized Tool Agents over a Knowledge-Point Index for Open-Domain Multimodal Document QA

    [https://arxiv.org/abs/2610.13128](https://arxiv.org/abs/2610.13128)

    提出按职能分离的KnowForge流水线，通过知识点索引、仅能搜索的定位器、强制第二跳检索的桥接判断器和仅能阅读的深度阅读器等角色专门化工具代理，在开放域多模态文档问答上显著超越了现有检索增强方法。

    

    对大型异构文档集合进行问答需要先找到正确的段落再进行阅读，然而当前的检索增强代理将两类工具都交给同一个模型并让其自行调度。我们提出了KnowForge，一个按职能分离的流水线：一个混合检索的知识点索引；一个只能执行搜索的定位器代理；一个由代码调度的桥接判断器，强制执行缺失的第二跳检索；一个类型化、大小受限的证据池，用于合并每次搜索的排序结果；一个只能阅读文本、图像和表格的深度阅读器代理；以及一个带有格式检查器的综合器。通过自托管的Qwen3.6-35B-A3B（激活参数3B），KnowForge在完整的开放域M3DocVQA（2,441个问题、3,368个PDF）上达到F1 47.5，比已发布的M3DocRAG系统高出11.0，比在同一索引和模型上进行一次性检索回答高出7.1；使用DeepSeek-V4-Flash时达到53.5。在MultiHop-RAG上达到73.5的准确率，高于最强（摘要在此处截断）

    arXiv:2610.13128v1 Announce Type: new  Abstract: Question answering over large heterogeneous document collections requires first finding the right passages and then reading them, yet current retrieval-augmented agents give one model both kinds of tools and let it schedule itself. We present KnowForge, a pipeline separated by job: a hybrid-retrieval knowledge-point index; a Locator agent that can only search; a code-scheduled bridge judge that forces the missing second hop; a typed, size-bounded evidence pool that merges every search's ranking; a Deep Reader agent that can only read text, images and tables; and a synthesizer with a format checker. With a self-hosted Qwen3.6-35B-A3B (3B active), KnowForge reaches F1 47.5 on the full open-domain M3DocVQA (2,441 questions, 3,368 PDFs), +11.0 over the published M3DocRAG system and +7.1 over one-shot retrieve-and-answer on the same index and model, and 53.5 with DeepSeek-V4-Flash. On MultiHop-RAG it reaches 73.5 accuracy, above the strongest
    
[^47]: RIT-RAG：利用检索诱导树导航文档语料库

    RIT-RAG: Navigating Document Corpora with Retrieval-Induced Trees

    [https://arxiv.org/abs/2610.11370](https://arxiv.org/abs/2610.11370)

    RIT-RAG将内容检索与文档结构导航相结合，离线为每篇文档构建目录树，查询时先检索宽泛的文本块并利用其位置诱导出可跨多个文档的、规模可控的子树，再由LLM智能体在子树中导航，从而在保留结构感知优势的同时克服了现有方法无法扩展到大型语料库且选错文档后无法恢复的缺陷。

    

    检索增强生成（RAG）将语言模型建立在外部语料库之上。智能体式RAG（Agentic RAG）支持迭代式搜索，但使模型只能接触到缺乏文档结构的孤立文本块，难以区分真正相关的证据与仅在表面上与查询相似的文本块。诸如PageIndex之类的结构感知方法虽然能够导航文档结构，但无法扩展到大型语料库的结构，因为这些结构无法容纳于LLM的上下文中。因此，这类方法首先需要通过文档检索器确定单一文档，一旦选择错误便无法恢复。我们提出RIT-RAG（检索诱导树RAG），将内容检索与结构导航相结合。在离线阶段，RIT-RAG根据每个文档的目录或站点地图为其构建一棵树。在查询时，它检索一组宽泛的文本块，并利用这些文本块的位置来诱导出规模可控的子树，这些子树可能跨越多个文档。LLM智能体在这些子树中进行导航，有选择地……（原文摘要在此处截断）

    arXiv:2610.11370v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) grounds language models in external corpora. Agentic RAG enables iterative search, yet exposes the model to isolated chunks without document structure, making it difficult to distinguish relevant evidence from chunks that merely resemble the query. Structure-aware methods such as PageIndex navigate document structure but cannot scale to the structures of large corpora, which do not fit in the LLM context. Hence, they first commit to a single document using a document retriever and cannot recover from a wrong choice. We propose RIT-RAG (Retrieval-Induced Tree RAG), which combines content retrieval with structural navigation. Offline, RIT-RAG builds a tree for each document from its table of contents or sitemap. At query time, it retrieves a broad set of chunks and uses their positions to induce manageable sub-trees, potentially across multiple documents. An LLM agent navigates these sub-trees, selectiv
    
[^48]: 基于尺度可分解分数阶扩散的相关性分辨迁移，用于多长度跨模态哈希检索

    Relevance-Resolution Transfer via Scale-Decomposable Fractional Diffusion for Multi-Length Cross-Modal Hash Retrieval

    [https://arxiv.org/abs/2609.34393](https://arxiv.org/abs/2609.34393)

    提出MultiBit方法，通过尺度可分解的分数阶扩散将相关性分辨从多标签结构迁移到多长度汉明空间，从而解决跨模态哈希检索中的相关性分辨瓶颈。

    

    跨模态哈希通过将异构数据编码为紧凑的二进制码来实现高效检索。近期的方法利用了多标签训练结构中编码的细粒度关系，然而尚无方法约束这些关系如何在有限的、多长度的汉明空间中保持为一致的候选排序，我们将这一问题称为相关性分辨瓶颈（RRB）。为解决该瓶颈，我们提出MultiBit，将相关性分辨能力从多标签结构迁移到多长度汉明空间。MultiBit首先基于数据集级别的标签共现与标签特异性，构建尺度可分解的分数阶关系教师模型，并在连续的扩散尺度上建模从局部到长程的依赖关系。随后，它将离散化的扩散尺度及其求积权重映射到最大长度码的尺度感知比特子块中，将目标码长组织为嵌套前缀，并对齐它们的汉明……（原文摘要此处截断）

    arXiv:2609.34393v2 Announce Type: replace  Abstract: Cross-modal hashing enables efficient retrieval by encoding heterogeneous data into compact binary codes. Recent methods exploit fine-grained relations encoded in multi-label training structure, yet none of them constrains how those relations survive as consistent candidate rankings in finite, multi-length Hamming spaces, which we term the relevance resolution bottleneck (RRB). To address the RRB, we propose MultiBit, which transfers relevance resolution from multi-label structure to multi-length Hamming spaces. MultiBit first constructs a scale-decomposable fractional relation teacher from dataset-level label co-occurrence and label specificity, and models dependencies from local to long-range over continuous diffusion scales. It then maps the discretized diffusion scales and their quadrature weights to scale-aware bit subblocks of the maximum-length code, organizes the target code lengths as nested prefixes, and aligns their Hammin
    
[^49]: CiteGuard-RAG：一个以验证为中心的、面向有证据支撑问答的AI系统

    CiteGuard-RAG: A Validation-Centered AI System for Evidence-Grounded Question Answering

    [https://arxiv.org/abs/2609.15830](https://arxiv.org/abs/2609.15830)

    CiteGuard-RAG通过在运行时融合混合语义-词汇检索、引用约束生成、句子级依据验证与单次重新生成机制，实现了高准确率、引用有效且无幻觉的有据问答，在受控评估中达到98.3%的有据答案准确率和引用有效性。

    

    检索增强生成（RAG）可以改善对复杂信息的访问；然而，仅仅检索到证据并不能保证答案有据可依、引用有效，或能够适当地拒绝回答。本文介绍了CiteGuard-RAG，一个以验证为中心的、面向有证据支撑问答的AI系统。该系统集成了混合语义-词汇检索、引用约束生成、句子级依据验证和单次重新生成。验证在运行时用于判断候选答案在最终交付前应被接受、拒绝还是重新生成。CiteGuard-RAG在一个受控住房法数据集、PrivacyQA和CUAD的共400个问题上进行了评估。在受控评估中，它实现了99.1%的检索准确率、98.3%的有据答案准确率和98.3%的引用有效性，且未检测到验证可发现的幻觉。消融实验结果表明，移除相关组件后有据答案准确率急剧下降（原文此处内容截断）。

    arXiv:2609.15830v1 Announce Type: cross  Abstract: Retrieval-augmented generation (RAG) can improve access to complex information; however, retrieving evidence alone does not ensure that answers are grounded, citation-valid, or appropriately refused. This paper introduces CiteGuard-RAG, a validation-centered AI system for evidence-grounded question answering. The system integrates hybrid semantic-lexical retrieval, citation-constrained generation, sentence-level grounding validation, and single-pass regeneration. Validation is used at runtime to determine whether a candidate answer should be accepted, refused, or regenerated before final delivery.   CiteGuard-RAG is evaluated on 400 questions across a controlled housing-law dataset, PrivacyQA, and CUAD. In the controlled evaluation, it achieves 99.1% retrieval accuracy, 98.3% grounded-answer accuracy, and 98.3% citation validity, with no validation-detected hallucinations. Ablation results show that grounded-answer accuracy drops sharp
    
[^50]: AlgoRAG：面向理论计算机科学教育的检索增强生成——算法分析与复杂性理论的综合评估框架

    AlgoRAG: Retrieval-Augmented Generation for Theoretical Computer Science Education -- A Comprehensive Evaluation Framework for Algorithm Analysis and Complexity Theory

    [https://arxiv.org/abs/2609.14572](https://arxiv.org/abs/2609.14572)

    AlgoRAG是一个将大语言模型与理论计算机科学专业知识库相结合的检索增强生成系统，通过数学实体识别、符号感知检索和教学重排序等领域优化，有效帮助学生按需学习算法分析与复杂性理论等抽象概念。

    

    教授算法分析和复杂性理论等抽象的理论计算机科学（TCS）概念极具挑战性，因为学生必须处理形式化证明和渐近推理，而传统教学资源很少能以自适应、按需的方式解释这些内容。我们提出了AlgoRAG，这是一个专门的检索增强生成（RAG）系统，它将大语言模型（LLM）与精心构建的领域特定知识库相结合，以应对这些挑战。该知识库整合了权威教科书、847份课程讲义幻灯片、312道带解答的练习题、156个完整的证明模板以及89份复杂度工作表。AlgoRAG融合了多项领域特定优化，包括数学实体识别、符号感知检索和教学导向重排序。我们在179道精心挑选的考试风格题目上评估了AlgoRAG，这些题目涵盖渐近分析、递归关系、动态规划、图算法、NP完全性等领域。

    arXiv:2609.14572v1 Announce Type: cross  Abstract: Teaching abstract theoretical computer science (TCS) concepts such as algorithm analysis and complexity theory is challenging because students must handle formal proofs and asymptotic reasoning that conventional resources rarely explain in an adaptive, on-demand way. We present AlgoRAG, a specialized Retrieval-Augmented Generation (RAG) system that couples a large language model (LLM) with a curated, domain-specific knowledge base to address these challenges. The knowledge base integrates authoritative textbooks, 847 lecture slides, 312 practice problems with solutions, 156 worked proof templates, and 89 complexity worksheets. AlgoRAG incorporates domain-specific optimizations including mathematical entity recognition, notation-aware retrieval, and pedagogical re-ranking. We evaluate AlgoRAG on 179 curated exam-style questions spanning asymptotic analysis, recurrence relations, dynamic programming, graph algorithms, NP-completeness, so
    
[^51]: SciLENS：用于科学本地化证据导航与综合的强化学习驱动自主智能体

    SciLENS: RL-Driven Autonomous Agents for Scientific Localized Evidence Navigation and Synthesis

    [https://arxiv.org/abs/2609.03338](https://arxiv.org/abs/2609.03338)

    SciLENS提出了一个完全本地化运行的强化学习驱动自主智能体框架，开创性地将结构化可视化集成到推理循环中以缓解上下文耗尽，并通过自动化的多跳子图合成流水线与跨模型共识验证实现无需人工标注的智能体训练，从而在约1200万条学术记录上实现科学证据的本地化导航与综合。

    

    科学文献综合智能体日益依赖专有在线服务，这限制了系统的可复现性、隐私保护和离线部署能力。为应对这一挑战，我们提出了SciLENS（科学本地化证据导航与综合系统），一个完全本地化运行的自主智能体框架，其构建于索引约1200万条学术记录的双层基础设施之上。SciLENS开创性地将结构化可视化作为可操作工具集成到推理循环中，使智能体能够将复杂的引用拓扑结构压缩为经过验证的数据驱动图表，从而在宏观层面的文献综合过程中缓解上下文耗尽问题。为了在没有人工标注的情况下训练该智能体，我们开发了一个自动化数据合成流水线，从引用知识图谱中提取多跳子图，并通过20个前沿模型的跨模型共识进行验证。随后，智能体通过反向分解评分准则进行对齐训练。

    arXiv:2609.03338v1 Announce Type: new  Abstract: Scientific literature synthesis agents increasingly rely on proprietary online services, limiting reproducibility, privacy, and offline deployment. To address this challenge, we introduce SciLENS Scientific Localized Evidence Navigation and Synthesis), a fully local autonomous agent framework operating on a dual-tier infrastructure indexing approximately 12 million academic records. SciLENS pioneers the integration of structural visualization as an actionable tool within the reasoning loop, enabling the agent to compress complex citation topologies into validated data-driven charts and thereby mitigate context exhaustion during macro-level synthesis. To train the agent without human annotation, we develop an automated data synthesis pipeline that extracts multi-hop subgraphs from a citation knowledge graph, verified by cross-model consensus among 20 frontier models. The agent is subsequently aligned through a reverse-decomposition rubric
    
[^52]: 基于请求感知掩码的推荐系统编辑控制方法（CRAMER）

    CRAMER: Control via Request-Aware Masking for Editing Recommenders

    [https://arxiv.org/abs/2608.25370](https://arxiv.org/abs/2608.25370)

    CRAMER通过将用户自然语言请求作为控制信号，利用掩码技术调制冻结的推荐模型参数，实现无需重训练或大语言模型推理的即时推荐行为调整。

    

    摘要：arXiv:2608.25370v1 公告类型：交叉 摘要：顺序推荐模型虽然功能强大，但在响应用户即时请求方面灵活性有限，难以根据用户的实时兴趣调整推荐内容。不幸的是，现有的用户请求适应方法通常会产生高昂的计算开销，原因要么是1）重新训练整个骨干网络，要么是2）利用大型语言模型的推理能力（即提示工程），这限制了它们在大规模推荐服务中的适用性。本文提出了一种基于请求感知掩码的推荐系统编辑控制框架（CRAMER），该框架利用用户的自然语言请求来立即改变顺序推荐模型的行为。具体而言，受模型控制理论的启发，CRAMER将用户请求视为控制信号，通过掩码调制冻结的骨干参数，从而在避免昂贵成本的同时实现对多样化请求的即时适应。

    arXiv:2608.25370v1 Announce Type: cross  Abstract: Sequential recommendation models, while powerful, have limited flexibility in responding to immediate user requests, making it difficult to adapt their recommendations to the user's timely interests. Unfortunately, existing user request adaptation methods often incur high computational overhead due to either 1) retraining the entire backbone network or 2) leveraging the inference ability of large language models (a.k.a. prompt engineering), limiting their applicability in large-scale recommendation services. This paper presents Control via Request-Aware Masking for Editing Recommenders (CRAMER), a framework that takes users' natural-language requests to immediately change sequential recommendation models' behavior. Specifically, inspired by the model control theory, CRAMER treats user requests as control signals to modulate frozen backbone parameters through masking, achieving instant adaptation to diverse requests while avoiding costl
    
[^53]: 所有解释都是错误的，但许多是有用的：利用大语言模型探索Rashomon解释集

    All Explanations are Wrong, But Many Are Useful: Exploring the Rashomon Explanation Set with Large Language Models

    [https://arxiv.org/abs/2607.09502](https://arxiv.org/abs/2607.09502)

    该论文提出Rashomon解释范式和RashomonLLM智能体工作流，证明准确性与可解释性的权衡并非根本性障碍——通过构建一组忠实且能指导预测的自然语言解释集合，使解释与预测相互耦合、彼此促进，从而同时提升模型性能与可解释性。

    

    解释机器学习模型对于决策制定和消费者信任正变得越来越重要，但人们普遍认为这需要付出代价：现有的可解释人工智能（XAI）方法长期受制于准确性与可解释性之间的权衡。我们认为这种权衡并非根本性的，而是将解释与预测视为两个独立目标所造成的人为产物；当二者被恰当地耦合在一起时，它们会变得互补，因此让模型具备自我解释能力反而会提升而非降低其准确性。我们提出了Rashomon解释范式，该范式构建一组忠实的、能够指导预测的解释集合，而非单一解释，并证明该集合通常是非空的，且解释的保真度为其所指导的模型性能设定了界限。为了探索这一集合，我们提出了RashomonLLM，这是一个“解释-预测-反思”的智能体工作流，通过迭代对齐以自然语言生成解释……

    arXiv:2607.09502v2 Announce Type: replace-cross  Abstract: Explaining machine-learning models is increasingly important for decision-making and consumer trust, yet it is widely believed to come at a cost: existing Explainable AI (XAI) methods suffer from a persistent accuracy-explainability trade-off. We argue that this trade-off is not fundamental, but an artifact of treating explanation and prediction as separate objectives; when properly coupled, they become complementary, so that equipping a model to explain itself improves, rather than degrades, its accuracy. We introduce the Rashomon Explanation paradigm, which builds a set of faithful, prediction-guiding explanations rather than a single one, and prove that this set is generally non-empty and that explanation fidelity bounds the performance of the models it guides. To explore this set, we propose RashomonLLM, an Explanation-Prediction-Reflection agentic workflow that generates explanations in natural language by iteratively alig
    
[^54]: 超越后量化：基于专用 HASH Token 的原生哈希学习

    Beyond Post-Quantization: Native Hash Learning with a Dedicated HASH Token

    [https://arxiv.org/abs/2607.03328](https://arxiv.org/abs/2607.03328)

    本文提出 HashViT 框架，通过在 Vision Transformer 中引入专用 HASH token 实现原生哈希学习，消除了传统后量化范式带来的特征-码差异，从而提升大规模图像检索的效率与效果。

    

    高效的大规模图像检索需要在快速汉明空间搜索下仍能保持语义相似性的紧凑表示。深度哈希方法颇具吸引力，但大多数现有的基于 CNN 和 ViT 的方法仍然遵循后量化范式，即先学习连续的视觉特征，再通过末端哈希投影或二值化操作生成二进制码。这种延迟的码生成方式在连续优化的表示空间与用于检索的离散汉明空间之间造成了特征-码差异。为解决这一局限，我们提出了 HashViT，一个用于原生哈希 token 学习的 Vision Transformer 框架。HashViT 不再将哈希视为末端读出操作，而是引入一个专用的 HASH token，作为 transformer 内部持续存在的、面向哈希的检索状态。该 HASH token 在结构上被分解为一个 Hash Register，用于直接生成二进制码。

    arXiv:2607.03328v3 Announce Type: replace-cross  Abstract: Efficient large-scale image retrieval requires compact representations that preserve semantic similarity under fast Hamming-space search. Deep hashing is appealing, but most existing CNN- and ViT-based methods still follow a post-quantization paradigm, where continuous visual features are first learned and binary codes are then produced by a terminal hash projection or binarization operation. This late code generation creates a feature-to-code discrepancy between the continuously optimized representation space and the discrete Hamming space used for retrieval. To address this limitation, we propose HashViT, a Vision Transformer framework for native hash token learning. Instead of treating hashing as a terminal readout, HashViT introduces a dedicated HASH token that serves as a persistent, hash-oriented retrieval state inside the transformer. The HASH token is structurally decomposed into a Hash Register for direct binary code g
    
[^55]: LASAR：面向生成式推荐的潜在自适应语义对齐推理

    LASAR: Latent Adaptive Semantic Aligned Reasoning for Generative Recommendation

    [https://arxiv.org/abs/2605.10207](https://arxiv.org/abs/2605.10207)

    LASAR 提出先 SFT 后 RL 的潜在自适应语义对齐推理框架，通过两阶段 SFT 夯实语义 ID 语义、将潜在推理步骤与 CoT 片段对齐并自适应调整推理深度，把高效的潜在推理引入生成式推荐，兼顾推荐质量与低延迟。

    

    大语言模型通过思维链实现了强大的推理能力，但逐 token 的生成方式对于延迟敏感的推荐系统而言过于缓慢。潜在推理能够在连续的隐状态空间中以低得多的成本进行多步推理，但将其引入主流的语义 ID（SID）生成式推荐面临三个挑战：(1) 缺乏先验的 SID token 阻碍了与潜在推理的联合优化；(2) 连续轨迹在没有中间监督的情况下会出现表示漂移；(3) 全局固定的推理深度对于多样化的用户历史而言并非最优。我们提出 LASAR（潜在自适应语义对齐推理），这是一个先 SFT 后 RL 的框架。首先，两阶段 SFT 在引入循环潜在推理之前先夯实 SID 语义，从而实现快速收敛。其次，LASAR 在 SFT 阶段将每个潜在步骤与对应的 CoT 片段对齐，并切换到终端状态对齐……

    arXiv:2605.10207v3 Announce Type: replace  Abstract: Large Language Models (LLMs) achieve strong reasoning through Chain-of-Thought (CoT), yet token-by-token generation is too slow for latency-sensitive recommender systems. Latent reasoning performs multi-step inference in continuous hidden-state space at much lower cost, but bringing it to mainstream Semantic ID (SID) generative recommendation raises three challenges: (1) prior-less SID tokens hinder joint optimization with latent reasoning; (2) continuous trajectories suffer representation drift without intermediate supervision; and (3) a globally fixed reasoning depth is suboptimal across diverse user histories. We propose LASAR (Latent Adaptive Semantic Aligned Reasoning), an SFT-then-RL framework. First, two-stage SFT grounds SID semantics before introducing recurrent latent reasoning, enabling fast convergence. Second, LASAR aligns each latent step with a corresponding CoT segment during SFT and switches to terminal-state alignme
    
[^56]: StructMem：面向大语言模型长时程行为的结构化记忆

    StructMem: Structured Memory for Long-Horizon Behavior in LLMs

    [https://arxiv.org/abs/2604.21748](https://arxiv.org/abs/2604.21748)

    StructMem 是一种结构增强的分层记忆框架，通过保留事件级绑定并建立跨事件连接，在提升大语言模型智能体时序推理与多跳问答性能的同时，大幅降低了 token 用量、API 调用次数和运行时间。

    

    长期对话智能体需要能够捕捉事件之间关系（而不仅仅是孤立事实）的记忆系统，以支持时序推理和多跳问答。当前方法面临一个根本性的权衡：扁平化记忆虽然高效，但无法建模关系结构；而基于图的记忆虽然能支持结构化推理，却需要代价高昂且脆弱的构建过程。为解决这些问题，我们提出了 StructMem，一种结构增强的分层记忆框架，它能够保留事件级绑定并诱导跨事件连接。通过对双重视角进行时序锚定并执行周期性语义整合，StructMem 在 LoCoMo 基准上提升了时序推理和多跳问答性能，同时与现有记忆系统相比，显著降低了 token 用量、API 调用次数和运行时间。

    arXiv:2604.21748v2 Announce Type: replace-cross  Abstract: Long-term conversational agents need memory systems that capture relationships between events, not merely isolated facts, to support temporal reasoning and multi-hop question answering. Current approaches face a fundamental trade-off: flat memory is efficient but fails to model relational structure, while graph-based memory enables structured reasoning at the cost of expensive and fragile construction. To address these issues, we propose StructMem, a structure-enriched hierarchical memory framework that preserves event-level bindings and induces cross-event connections. By temporally anchoring dual perspectives and performing periodic semantic consolidation, StructMem improves temporal reasoning and multi-hop performance on LoCoMo, while substantially reducing token usage, API calls, and runtime compared to prior memory systems, see https://github.com/zjunlp/LightMem .
    
[^57]: 基于大语言模型融合与对齐增强的尾部物品序列推荐

    Fusion and Alignment Enhancement with Large Language Models for Tail-item Sequential Recommendation

    [https://arxiv.org/abs/2604.03688](https://arxiv.org/abs/2604.03688)

    本文提出了一种融合与对齐增强框架，利用大语言模型有效融合协同信号与语义知识，并解决ID嵌入空间与大语言模型嵌入空间的结构不一致问题，从而提升尾部物品序列推荐的准确性。

    

    序列推荐通过从用户的历史交互序列中学习用户偏好，并提供个性化推荐。在现实场景中，大多数物品的交互十分稀疏，这被称为尾部物品问题。该问题限制了模型准确捕捉物品转移模式的能力。为解决这一问题，大语言模型通过捕捉物品之间的语义关系提供了一种有前景的解决方案。尽管先前已有工作利用大语言模型衍生的嵌入来丰富尾部物品的表示，但它们仍存在以下局限：1）难以有效融合协同信号与语义知识，导致物品嵌入质量欠佳；2）现有方法忽略了ID嵌入空间与大语言模型嵌入空间之间的结构不一致性，导致信号冲突，降低了推荐准确率。在本工作中，我们提出了一个融合与对齐增强框架（摘要原文在此处截断）。

    arXiv:2604.03688v2 Announce Type: replace-cross  Abstract: Sequential Recommendation (SR) learns user preferences from their historical interaction sequences and provides personalized suggestions. In real-world scenarios, most items exhibit sparse interactions, known as the tail-item problem. This issue limits the model's ability to accurately capture item transition patterns. To tackle this, large language models (LLMs) offer a promising solution by capturing semantic relationships between items. Despite previous efforts to leverage LLM-derived embeddings for enriching tail items, they still face the following limitations: 1) They struggle to effectively fuse collaborative signals with semantic knowledge, leading to suboptimal item embedding quality. 2) Existing methods overlook the structural inconsistency between the ID and LLM embedding spaces, causing conflicting signals that degrade recommendation accuracy. In this work, we propose a Fusion and Alignment Enhancement framework wit
    
[^58]: DeepImageSearch：面向视觉历史中上下文感知图像检索的多模态智能体基准测试

    DeepImageSearch: Benchmarking Multimodal Agents for Context-Aware Image Retrieval in Visual Histories

    [https://arxiv.org/abs/2602.10809](https://arxiv.org/abs/2602.10809)

    该论文提出DeepImageSearch智能体范式，将图像检索重构为在视觉历史中基于隐式上下文线索进行多步推理的自主探索任务，并构建了DISBench基准以及利用视觉语言模型挖掘时空关联的人机协作查询生成流水线。

    

    现有的多模态检索系统在语义匹配方面表现出色，但隐含假设查询与图像的相关性可以被孤立地衡量。这一范式忽视了现实视觉流中固有的丰富依赖关系——在这些场景中，信息分布于时间序列之中，而非局限于单张快照。为弥合这一差距，我们提出了DeepImageSearch，这是一种新颖的智能体范式，将图像检索重新定义为自主探索任务。模型必须在原始视觉历史上进行规划并执行多步推理，以基于隐式上下文线索定位目标。我们构建了DISBench，一个建立在相互关联的视觉数据之上的高难度基准。为解决构建上下文相关查询的可扩展性难题，我们提出了一种人机协作流水线，利用视觉语言模型挖掘潜在的时空关联，从而有效分担繁重的上下文发现工作。

    arXiv:2602.10809v3 Announce Type: replace-cross  Abstract: Existing multimodal retrieval systems excel at semantic matching but implicitly assume that query-image relevance can be measured in isolation. This paradigm overlooks the rich dependencies inherent in realistic visual streams, where information is distributed across temporal sequences rather than confined to single snapshots. To bridge this gap, we introduce DeepImageSearch, a novel agentic paradigm that reformulates image retrieval as an autonomous exploration task. Models must plan and perform multi-step reasoning over raw visual histories to locate targets based on implicit contextual cues. We construct DISBench, a challenging benchmark built on interconnected visual data. To address the scalability challenge of creating context-dependent queries, we propose a human-model collaborative pipeline that employs vision-language models to mine latent spatiotemporal associations, effectively offloading intensive context discovery 
    
[^59]: 大型排序模型中语义词元胜过ID：从缩放定律的视角看

    Semantic Tokens Beat IDs in Large Ranking Models: A Scaling Law Perspective

    [https://arxiv.org/abs/2601.22694](https://arxiv.org/abs/2601.22694)

    论文提出TRM框架，从缩放定律视角证明语义词元比物品/查询ID具有更大的扩展潜力，在稀疏存储减少72%的同时AUC提升0.85%，且随模型容量增大持续超越现有最先进模型。

    

    近期关于扩展排序模型的研究已经为推荐系统和搜索引擎带来了显著提升。然而，大多数大规模排序系统依赖于物品和查询ID，即每个物品或查询都被视为一个独立的类别符号，并映射到一个可学习的嵌入。随着物品和查询的快速出现与消失，这些嵌入变得难以训练和维护。这种不稳定性阻碍了神经网络参数的有效学习，并限制了排序模型的可扩展性。在本文中，我们证明了语义词元相比物品和查询ID具有更大的扩展潜力。我们提出的框架TRM改进了词元的生成与应用流程，在稀疏存储减少72%的同时实现了0.85%的AUC提升。大量实验进一步表明，随着模型容量的扩展，TRM始终优于当前最先进的模型。最后，TRM已经……

    arXiv:2601.22694v2 Announce Type: replace  Abstract: Recent studies on scaling up ranking models have achieved substantial improvement for recommendation systems and search engines. However, most large-scale ranking systems rely on item and query IDs, where each item or query is treated as an independent categorical symbol and mapped to a learned embedding. As items and queries rapidly appear and disappear, these embeddings become difficult to train and maintain. This instability impedes effective learning of neural network parameters and limits the scalability of ranking models. In this paper, we show that semantic tokens possess greater scaling potential compared to item and query IDs. Our proposed framework TRM improves the token generation and application pipeline, leading to a 72% reduction in sparse storage while achieving a 0.85% increase in AUC. Extensive experiments further show that TRM consistently outperforms state-of-the-art models as model capacity scales.Finally, TRM has
    
[^60]: SpecTran：面向LLM增强序列推荐的光谱感知Transformer适配器

    SpecTran: Spectral-Aware Transformer-based Adapter for LLM-Enhanced Sequential Recommendation

    [https://arxiv.org/abs/2601.21986](https://arxiv.org/abs/2601.21986)

    提出SpecTran——一种光谱感知的Transformer适配器，通过在全频谱上自适应地转换LLM语义嵌入，同时克服了现有适配器方法的维度坍缩问题和SVD方法丢弃次要谱信息的僵化缺陷，从而增强序列推荐效果。

    

    arXiv:2601.21986v3 公告类型：替换。摘要：传统的序列推荐（SR）模型从用户-物品交互中学习低维的物品ID嵌入，往往忽略了物品标题或描述等文本信息。大语言模型（LLM）的最新进展催生了大量研究，这些研究利用高维语义嵌入对物品文本信息进行编码，并设计转换方法将此类嵌入注入到序列推荐模型中。这些嵌入转换策略可分为两类，且都存在明显缺陷：1）基于适配器的方法存在显著的维度坍缩问题，将信息集中到少数主导维度中；2）基于SVD的方法僵化且依赖人工设计，仅考虑少数主要谱分量，而丢弃了其余频谱中蕴含的丰富信息。为解决这些局限性，我们提出了SpecTran，一种光谱感知的基于Transformer的适配器（原文摘要至此处截断）

    arXiv:2601.21986v3 Announce Type: replace  Abstract: Traditional sequential recommendation (SR) models learn low-dimensional item ID embeddings from user-item interactions, often overlooking textual information such as item titles or descriptions. Recent advances in Large Language Models (LLMs) have inspired a surge of research that encodes item textual information with high-dimensional semantic embeddings, and designs transformation methods to inject such embeddings into SR models. These embedding transformation strategies can be categorized into two types, both of which exhibits notable drawbacks: 1) adapter-based methods suffer from pronounced dimension collapse, concentrating information into a few dominant dimensions; 2) SVD-based methods are rigid and manual, considering only a few principal spectral components while discarding rich information in the remaining spectrum.   To address these limitations, we propose SpecTran, a spectral-aware transformer-based adapter that operates 
    
[^61]: 检索何时该信任它的想象？从生成的视觉查询到检索效用

    When Should Retrieval Trust Its Imagination? From Generated Visual Queries to Retrieval Utility

    [https://arxiv.org/abs/2601.20391](https://arxiv.org/abs/2601.20391)

    该论文基于136万条的GA-VisDial语料库，提出文本锚定残差融合方法TARFuSE与可移植的多视角对齐目标，揭示了检索效用取决于图库中的竞争而非孤立的对话忠实度，并给出了在交互式文本到图像检索中何时融合生成视觉代理、何时回退文本或跳过生成的实用指导。

    

    交互式文本到图像检索通过多轮对话不断细化查询，以定位目标照片。将对话渲染为视觉代理能够提供互补线索，但逐轮图像生成带来的延迟约为文本搜索的近2000倍，且会迫使生成器虚构出未言明的细节，这些细节反而助推了竞争图像并损害排序效果。因此，构建可靠且低延迟的系统，关键在于对话忠实度能否预测检索效用，以及何时应当融合视觉代理、回退到文本检索或跳过生成。在我们构建的136万条VisDial语料库（GA-VisDial）上，我们提出了文本锚定残差融合（TARFuSE）以及一个可移植的多视角对齐目标，并在特征添加、我们先前的标量门控方法ADaFuSE和TARFuSE等方法上，跨标准监督与多视角监督进行对比，同时结合生成后路由与生成前调度策略。我们得到三条具有普适性的洞见。其一，检索效用反映的是图库中的竞争情况，而非孤立的忠实度，因为排名靠前（原文在此处截断）

    arXiv:2601.20391v2 Announce Type: replace  Abstract: Interactive text-to-image retrieval refines queries over dialogue turns to locate a target photograph. Rendering dialogues as visual proxies supplies complementary cues, yet per-turn synthesis incurs nearly 2,000-fold latency over text search and forces generators to invent unstated details that promote rivals and hurt ranking. Building reliable, low-latency systems therefore hinges on whether dialogue faithfulness predicts utility and when to fuse proxies, fall back to text, or skip synthesis. On our 1.36M VisDial corpus (GA-VisDial), we introduce Text-Anchored Residual Fusion (TARFuSE) and a portable multi-view alignment objective, crossing standard and multi-view supervision across feature addition, our prior scalar-gated ADaFuSE, and TARFuSE alongside post-generation routing and pre-generation schedules. Three generalizable insights emerge. First, utility reflects gallery competition rather than isolated faithfulness, because top
    
[^62]: MMSRARec：基于多模态大语言模型的摘要与检索增强序列推荐

    MMSRARec: Summarization and Retrieval Augumented Sequential Recommendation Based on Multimodal Large Language Model

    [https://arxiv.org/abs/2512.20916](https://arxiv.org/abs/2512.20916)

    本文提出MMSRARec，一种基于多模态大语言模型的摘要与检索增强序列推荐框架，旨在解决现有方法物品表示可解释性差、多次推理计算成本高昂以及忽视协同信号整合的三大局限。

    

    多模态大语言模型（MLLMs）的最新进展已在推荐系统中展现出巨大潜力。然而，如何将MLLMs有效应用于多模态序列推荐仍未被充分探索：A) 现有方法主要利用预训练MLLMs的多模态语义理解能力来生成物品嵌入或语义ID，从而增强传统推荐模型，但这些方法生成的物品表示可解释性有限，且在迁移至基于语言模型的推荐系统时面临挑战；B) 其他方法将用户行为序列转换为图文对，并通过多次MLLM推理来完成推荐，导致难以承受的计算和时间成本；C) 当前基于MLLM的推荐系统普遍忽视了协同信号的整合。（注：原文摘要在此处被截断，后续内容不完整）

    arXiv:2512.20916v2 Announce Type: replace  Abstract: Recent advancements in Multimodal Large Language Models (MLLMs) have demonstrated significant potential in recommendation systems. However, the effective application of MLLMs to multimodal sequential recommendation remains unexplored: A) Existing methods primarily leverage the multimodal semantic understanding capabilities of pre-trained MLLMs to generate item embeddings or semantic IDs, thereby enhancing traditional recommendation models. These approaches generate item representations that exhibit limited interpretability, and pose challenges when transferring to language model-based recommendation systems. B) Other approaches convert user behavior sequence into image-text pairs and perform recommendation through multiple MLLM inference, incurring prohibitive computational and time costs. C) Current MLLM-based recommendation systems generally neglect the integration of collaborative signals. To address these limitations while balanc
    
[^63]: 基于扩散模型的推荐系统中效率与效果的权衡研究

    On Efficiency-Effectiveness Trade-off of Diffusion-based Recommenders

    [https://arxiv.org/abs/2510.17245](https://arxiv.org/abs/2510.17245)

    TA-Rec通过两阶段框架解决基于扩散模型的推荐系统中效率与效果的权衡问题：预训练阶段利用时间一致性正则化平滑去噪函数实现一步生成以提升效率，微调阶段对齐用户偏好以缓解轨迹偏差并保证推荐效果。

    

    扩散模型已成为生成式序列推荐的一种强大范式，它通常在用户交互历史的引导下，通过多步去噪过程生成下一个待推荐的物品。然而，多步过程依赖于离散近似，引入了离散化误差，从而在计算效率与推荐效果之间产生了权衡。为解决这一权衡问题，我们提出了TA-Rec，这是一个两阶段框架，通过在预训练阶段平滑去噪函数来实现一步生成，同时在微调阶段通过与用户偏好对齐来缓解轨迹偏差。具体而言，为了在不牺牲推荐性能的前提下提升效率，TA-Rec在预训练阶段使用时间一致性正则化（TCR）来训练去噪模型，强制相邻步骤之间的去噪结果保持一致性，从而平滑去噪函数。

    arXiv:2510.17245v4 Announce Type: replace  Abstract: Diffusion models have emerged as a powerful paradigm for generative sequential recommendation, which typically generate next items to recommend guided by user interaction histories with a multi-step denoising process. However, the multi-step process relies on discrete approximations, introducing discretization error that creates a trade-off between computational efficiency and recommendation effectiveness. To address this trade-off, we propose TA-Rec, a two-stage framework that achieves one-step generation by smoothing the denoising function during pretraining while alleviating trajectory deviation by aligning with user preferences during fine-tuning. Specifically, to improve the efficiency without sacrificing the recommendation performance, TA-Rec pretrains the denoising model with Temporal Consistency Regularization (TCR), enforcing the consistency between the denoising results across adjacent steps. Thus, we can smooth the denoisi
    
[^64]: 面向检索增强生成的LLM特定效用

    LLM-Specific Utility for Retrieval-Augmented Generation

    [https://arxiv.org/abs/2510.11358](https://arxiv.org/abs/2510.11358)

    本文首次形式化并实证了检索增强生成中证据的LLM特定效用，证明其具有模型依赖性和不可转移性，为优化RAG系统提供了新视角。

    

    arXiv:2510.11358v3 公告类型：替换-交叉 摘要：检索增强生成（RAG）通常针对主题相关性进行优化，但其成功最终取决于检索到的段落是否有助于大型语言模型（LLM）生成正确且完整的答案。我们认为，这种效用往往是LLM特定的，而非普遍通用的，这归因于模型在知识、推理和利用证据能力方面的差异。我们将LLM特定效用形式化为，当提供某个段落时，目标LLM的性能相比无证据作答时的提升幅度。为系统研究LLM特定效用，我们构建了一个基准，针对四个LLM（Qwen3-8B/14B/32B和Llama 3.1-8B）在三个问答数据集（Natural Questions、TriviaQA和MS MARCO-FQA）上提供了LLM特定的黄金效用段落。我们的分析表明，效用段落具有模型依赖性和不可转移性：每个LLM在其自身的效用证据下表现最佳，而为其他模型优化的证据则表现不佳。

    arXiv:2510.11358v3 Announce Type: replace-cross  Abstract: Retrieval-augmented generation (RAG) is typically optimized for topical relevance, yet its success ultimately depends on whether retrieved passages are useful for a large language model (LLM) to generate correct and complete answers. We argue that such utility is often LLM-specific rather than universal, due to differences in models' knowledge, reasoning, and ability to leverage evidence. We formalize LLM-specific utility as the performance improvement of a target LLM when a passage is provided, compared to answering without evidence. To systematically study LLM-specific utility, we construct a benchmark of LLM-specific gold utilitarian passages for four LLMs (Qwen3-8B/14B/32B and Llama 3.1-8B) on three QA datasets (Natural Questions, TriviaQA, and MS MARCO-FQA). Our analysis shows that utilitarian passages are model-dependent and non-transferable: each LLM performs best with its own utilitarian evidence, while evidence optimiz
    
[^65]: VQL：面向固定内存长序列推荐的离散寻址与连续聚合解耦方法

    VQL: Decoupling Discrete Addressing from Continuous Aggregation for Fixed-Memory Long-Sequence Recommendation

    [https://arxiv.org/abs/2508.17125](https://arxiv.org/abs/2508.17125)

    VQL通过仅键向量量化将离散寻址与连续聚合解耦，在固定内存的长序列推荐中实现相对于历史长度O(1)时间的精确目标注意力计算。

    

    针对长用户历史的目标感知注意力执行两个耦合操作：候选键匹配决定从何处读取，得到的权重决定聚合哪些值。直接计算方式每次请求需扫描全部L个行为，而检索和固定内存等替代方案通常在寻址和聚合上强加了共同的瓶颈。我们提出VQL，一个通过仅键向量量化将离散寻址与连续聚合解耦的固定内存框架。历史键被映射到可复用的离散地址，同时全精度的值求和与计数在每个地址下进行累积。由此产生的缓存充分统计量查找，能够在相对于L的O(1)时间内精确重现对量化键的注意力计算。学习这样一个可复用的地址空间需要满足三个要求：候选敏感性、充足的容量和时间稳定性。目标注意力一致性使用候选……（摘要截断）

    arXiv:2508.17125v2 Announce Type: replace  Abstract: Target-aware attention over long user histories performs two coupled operations: candidate-key matching determines where to read, and the resulting weights determine what values to aggregate. Direct evaluation scans all L behaviors per request, while retrieval and fixed-memory alternatives typically impose a shared bottleneck on addressing and aggregation.   We propose VQL, a fixed-memory framework that decouples discrete addressing from continuous aggregation through key-only vector quantization. Historical keys are mapped to reusable discrete addresses, while full-precision value sums and counts are accumulated under each address. The resulting cached sufficient-statistic lookup reproduces attention over the quantized keys exactly in O(1) time with respect to L. Learning such a reusable address space raises three requirements: candidate sensitivity, sufficient capacity, and temporal stability. Target-attention consistency uses cand
    
[^66]: LatentInteraction：通过聚合与广播实现超越成对混合的可扩展推荐

    LatentInteraction: Beyond-Pairwise Mixing through Aggregate and Broadcast for Scalable Recommendation

    [https://arxiv.org/abs/2508.11565](https://arxiv.org/abs/2508.11565)

    提出LatentInteraction（LIM）框架，通过“聚合-混合-广播”路径在紧凑令牌接口上实现超越三个成对路由表的联合混合建模，在严格服务预算下提升大规模推荐系统的可扩展性与交互能力。

    

    大规模推荐系统必须在严格的服务预算下组合请求上下文、行为历史和多个优化目标。紧凑令牌骨干网络通过将原始令牌压缩成一个小型接口，使这种交互在计算上变得可行，但仅靠压缩并不能决定该接口应该学习什么。一个通用的混合器可能会将联合的紧凑库路由与已经由其上下文-行为、上下文-任务、行为-任务三个路由表所确定的结构纠缠在一起。我们探究的问题是：紧凑接口能否暴露出超出这三个成对表之外的路由变化。我们提出 LatentInteraction（LIM），它将信息聚合成类型化的紧凑库，针对超出这些成对表之外的联合路由变化进行建模，通过有限周期的残差机制精炼紧凑状态，并将更新广播回原始令牌。每个块遵循“聚合-混合-广播”的路径。聚合步骤将来自原始令牌的证据读取到类型化的紧凑库中。超越（原文摘要在此处截断）

    arXiv:2508.11565v3 Announce Type: replace  Abstract: Large-scale recommenders must combine request context, behavior history, and multiple objectives under strict serving budgets. Compact-token backbones make this interaction affordable by compressing original tokens into a small interface, yet compression alone does not determine what that interface should learn. A generic mixer may entangle joint compact-bank routing with structure already determined by its context-behavior, context-task, and behavior-task routing tables. We ask whether the compact interface can expose routing variation beyond those three pairwise tables.   We propose LatentInteraction (LIM), which aggregates into typed compact banks, targets joint routing variation beyond their pairwise tables, refines compact states via a finite-cycle residual, and broadcasts updates to original tokens. Each block follows an Aggregate-Mix-Broadcast path. Aggregate reads evidence from original tokens into typed compact banks. Beyond
    
[^67]: DeRAG：通过提示注入对多种检索增强生成应用进行黑盒对抗攻击

    DeRAG: Black-box Adversarial Attacks on Multiple Retrieval-Augmented Generation Applications via Prompt Injection

    [https://arxiv.org/abs/2507.15042](https://arxiv.org/abs/2507.15042)

    本文提出DeRAG方法，利用无梯度的差分进化算法以黑盒方式优化对抗性提示后缀，攻击多种检索增强生成应用，仅用不超过5个token即可在稠密和稀疏检索器上取得与现有方法相当甚至更高的攻击成功率。

    

    对抗性提示攻击可以通过重新排序使检索增强生成（RAG）系统产生错误输出，从而显著影响其可靠性。在本文中，我们提出了一种新颖的方法，将差分进化（DE）应用于优化基于RAG的问答系统的对抗性提示后缀。我们的方法是无梯度的，将RAG流程视为黑盒，并通过进化一群候选后缀来最大化目标错误文档的检索排名，使其更接近真实世界场景。我们在BEIR问答数据集上进行了实验，以评估在多种检索应用中特定检索排名阈值下的攻击成功率。我们的结果表明，基于差分进化的提示优化在稠密和稀疏检索器上都取得了与GGPP相当（在某些情况下更高）的成功率，同时对抗性提示中仅使用了少量token（不超过5个token）。

    arXiv:2507.15042v2 Announce Type: replace  Abstract: Adversarial prompt attacks can significantly alter the reliability of Retrieval-Augmented Generation (RAG) systems by re-ranking them to produce incorrect outputs. In this paper, we present a novel method that applies Differential Evolution (DE) to optimize adversarial prompt suffixes for RAG-based question answering. Our approach is gradient-free, treating the RAG pipeline as a black box and evolving a population of candidate suffixes to maximize the retrieval rank of a targeted incorrect document to be closer to real world scenarios. We conducted experiments on the BEIR QA datasets to evaluate attack success at certain retrieval rank thresholds under multiple retrieving applications. Our results demonstrate that DE-based prompt optimization attains competitive (and in some cases higher) success rates compared to GGPP on both dense and sparse retrievers, while using only a small number of tokens ($\leq 5$ tokens) in the adversarial 
    
[^68]: DeepShop：深度研究购物智能体基准

    DeepShop: A Benchmark for Deep Research Shopping Agents

    [https://arxiv.org/abs/2506.02839](https://arxiv.org/abs/2506.02839)

    本文提出了DeepShop基准，通过对真实用户查询进行多样性和复杂性演化，构建复杂真实的在线购物任务，以更全面地评估购物网络智能体的能力。

    

    面向在线购物的网络智能体在自动化用户与电子商务平台的交互方面展现出巨大潜力。然而，用于评估此类智能体的基准测试并未反映真实购物场景的复杂性，因为它们通常由路径确定的过于简单的查询组成，例如“查找iPhone 15”。真实的购物场景本质上更具层次性，涉及多维度的产品属性、搜索筛选器以及用户特定的排序偏好。为了填补这一空白，我们提出了DeepShop，一个旨在评估网络智能体在复杂且真实的在线购物环境中表现的基准测试。DeepShop包含三个关键组件：(1) 查询多样性演化：从真实用户查询出发，我们在五个流行的在线购物领域生成多样化查询；(2) 查询复杂性演化：我们进一步演化这些查询以提升复杂性，综合考虑产品属性、搜索筛选器和排序偏好等因素。

    arXiv:2506.02839v2 Announce Type: replace-cross  Abstract: Web agents for online shopping have shown great promise in automating user interactions across e-commerce platforms. Benchmarks for assessing such agents do not reflect the complexity of real-world shopping scenarios, as they often consist of overly simple queries with deterministic paths, such as "Find iPhone 15." Real shopping scenarios are inherently more layered, involving multi-dimensional product attributes, search filters, and user-specific sorting preferences. To address this gap, we introduce DeepShop, a benchmark designed to evaluate web agents in complex and realistic online shopping environments. DeepShop comprises three key components. (1) Query diversity evolution: Starting from real user queries, we generate diverse queries across five popular online shopping domains. (2) Query complexity evolution: We further evolve these queries to increase complexity, considering product attributes, search filters, and sorting
    
[^69]: 解决基于扩散模型的推荐中的缺失数据问题

    Addressing Missing Data Issue for Diffusion-based Recommendation

    [https://arxiv.org/abs/2505.12283](https://arxiv.org/abs/2505.12283)

    该论文提出了一种基于双侧汤普森采样的扩散模型（TDM），通过在引导信号中模拟额外缺失数据，使扩散模型能够以外推方式处理推荐场景中不可预测的缺失数据，并借助物品连续性和序列稳定性两个概率模型保持用户偏好演化。

    

    扩散模型在用户历史交互序列的引导下，在生成最匹配用户偏好的理想物品方面显示出巨大潜力。然而，观测序列中不可预测的缺失数据往往会损害引导信号的质量，导致物品生成效果欠佳。由于缺失数据在发生位置和内容上都存在不确定性，直接恢复这些数据是不切实际的，且可能引入额外的误差。为应对这一挑战，我们提出了一种新颖的双侧汤普森采样扩散模型（TDM），它在引导信号中模拟额外的缺失数据，使扩散模型能够通过外推来处理已有的缺失数据。为了在存在额外缺失数据的情况下仍能保持序列中用户偏好的演化，我们引入双侧汤普森采样，利用两个概率模型实现模拟，从物品连续性和序列稳定性两个维度挖掘用户偏好进行采样。

    arXiv:2505.12283v2 Announce Type: replace  Abstract: Diffusion models have shown significant potential in generating oracle items that best match user preference with guidance from user historical interaction sequences. However, the quality of guidance is often compromised by unpredictable missing data in observed sequence, leading to suboptimal item generation. Since missing data is uncertain in both occurrence and content, recovering it is impractical and may introduce additional errors. To tackle this challenge, we propose a novel dual-side Thompson sampling-based Diffusion Model (TDM), which simulates extra missing data in the guidance signals and allows diffusion models to handle existing missing data through extrapolation. To preserve user preference evolution in sequences despite extra missing data, we introduce Dual-side Thompson Sampling to implement simulation with two probability models, sampling by exploiting user preference from both item continuity and sequence stability.
    
[^70]: MSL：将大语言模型调优为推荐器时，并非所有Token都是你需要的

    MSL: Not All Tokens Are What You Need for Tuning LLM as a Recommender

    [https://arxiv.org/abs/2504.04178](https://arxiv.org/abs/2504.04178)

    本文提出掩码Softmax损失（MSL），通过识别并掩码会导致虚构物品描述的无效Token，解决了语言建模损失（LML）在LLM推荐微调中与推荐目标偏差大、且错误引入负样本信号这两大局限性。

    

    大语言模型（LLMs）因其强大的理解能力和丰富的知识，已被越来越多地应用于推荐系统（RS）。鉴于LLMs的机制与推荐系统需求之间存在根本性差距，研究人员致力于使用推荐领域特定数据对LLMs进行微调以提升其性能。语言建模损失最初是为语言生成任务设计的，目前被广泛采用。然而，我们发现了LML的两个关键局限性：1）它与推荐目标存在显著偏差；2）它错误地将所有虚构的物品描述视为负样本，从而引入了误导性的训练信号。为了解决这些局限性，我们提出了一种专门用于LLM推荐微调的新型掩码Softmax损失（MSL）。MSL通过在损失计算中识别并掩码那些可能导致虚构物品描述的无效Token，从而改进了LML。

    arXiv:2504.04178v5 Announce Type: replace  Abstract: Large language models (LLMs), known for their comprehension capabilities and extensive knowledge, have been increasingly applied to recommendation systems (RS). Given the fundamental gap between the mechanism of LLMs and the requirement of RS, researchers have focused on fine-tuning LLMs with recommendation-specific data to enhance their performance. Language Modeling Loss (LML), originally designed for language generation tasks, is commonly adopted. However, we identify two critical limitations of LML: 1) it exhibits significant divergence from the recommendation objective; 2) it erroneously treats all fictitious item descriptions as negative samples, introducing misleading training signals.   To address these limitations, we propose a novel Masked Softmax Loss (MSL) tailored for fine-tuning LLMs on recommendation. MSL improves LML by identifying and masking invalid tokens that could lead to fictitious item descriptions during loss 
    
[^71]: 基于反事实对比学习的无监督稠密检索

    Unsupervised dense retrieval with conterfactual contrastive learning

    [https://arxiv.org/abs/2412.20756](https://arxiv.org/abs/2412.20756)

    该论文提出利用反事实对比学习增强无监督稠密检索模型对细粒度相关性信号的敏感性，从而提升模型在面对对抗攻击时的鲁棒性。

    

    从大规模文档语料库中高效地检索出一组简洁的候选文档，仍然是信息检索（IR）领域的一个关键挑战。神经检索模型，特别是基于Transformer和预训练语言模型构建的稠密检索模型，因其卓越的性能而广受欢迎。然而，人们也对其缺乏可解释性以及易受对抗性攻击的弱点提出了批评。为应对这些挑战，我们提出通过增强稠密检索模型对细粒度相关性信号的敏感性来提高其鲁棒性。在这种语境下，具备这种敏感性的模型应当在文档中决定其与查询相关性的关键段落被修改时表现出较大的变化（高方差），而对于无关段落的其他变化则保持较小的变化（低方差）。这种敏感性使得稠密检索模型能够针对那些试图提升文档（排名）的攻击产生鲁棒的结果。

    arXiv:2412.20756v2 Announce Type: replace  Abstract: Efficiently retrieving a concise set of candidates from a large document corpus remains a pivotal challenge in Information Retrieval (IR). Neural retrieval models, particularly dense retrieval models built with transformers and pretrained language models, have been popular due to their superior performance. However, criticisms have also been raised on their lack of explainability and vulnerability to adversarial attacks. In response to these challenges, we propose to improve the robustness of dense retrieval models by enhancing their sensitivity of fine-graned relevance signals. A model achieving sensitivity in this context should exhibit high variances when documents' key passages determining their relevance to queries have been modified, while maintaining low variances for other changes in irrelevant passages. This sensitivity allows a dense retrieval model to produce robust results with respect to attacks that try to promote docum
    
[^72]: 基于大语言模型的强化提示个性化推荐

    Reinforced Prompt Personalization for Recommendation with Large Language Models

    [https://arxiv.org/abs/2407.17115](https://arxiv.org/abs/2407.17115)

    该论文提出强化提示个性化方法（RPP），通过句子级的实例化提示为每个用户自动定制个性化提示词，从而提升大语言模型对用户偏好的理解与推荐准确性。

    

    设计有效的提示词能够使大语言模型理解用户偏好，并借助意图理解与知识运用能力提供推荐。然而，近期的研究主要集中于任务级提示，即为特定推荐任务（如评分或排序）中的所有用户开发共享的固定提示模板。尽管方便，但任务级提示忽视了个体用户之间的差异，导致对用户兴趣的分析不够准确。在本工作中，我们引入了实例级提示的概念，旨在为个体用户定制个性化的离散提示。为此，我们提出了强化提示个性化以自动实现这一目标。为了提高效率和质量，RPP 在句子级别对提示进行个性化，而不是在庞大的词表中进行逐词搜索。具体而言，RPP 将提示分解为四种模式，并为每个用户定制模式组合……

    arXiv:2407.17115v3 Announce Type: replace  Abstract: Designing effective prompts can empower LLMs to understand user preferences and provide recommendations with intent comprehension and knowledge utilization capabilities. Nevertheless, recent studies predominantly concentrate on task-wise prompting, developing fixed prompt templates shared across all users in a given recommendation task (e.g., rating or ranking). Although convenient, task-wise prompting overlooks individual user differences, leading to inaccurate analysis of user interests. In this work, we introduce the concept of instance-wise prompting, aiming at personalizing discrete prompts for individual users. Toward this end, we propose Reinforced Prompt Personalization (RPP) to realize it automatically. To improve efficiency and quality, RPP personalizes prompts at the sentence level rather than searching in the vast vocabulary word-by-word. Specifically, RPP breaks down the prompt into four patterns, tailoring patterns base
    
[^73]: 多模态即可实现可迁移的推荐系统

    Multi-Modality is All You Need for Transferable Recommender Systems

    [https://arxiv.org/abs/2312.09602](https://arxiv.org/abs/2312.09602)

    该论文提出纯多模态推荐系统PMMRec，摆脱传统基于ID的范式，仅利用物品的文本和图像等多模态内容，并通过下一物品增强的跨模态对比学习目标对齐多模态表示，实现了可跨领域和跨平台迁移、且能缓解冷启动问题的推荐系统。

    

    基于ID的推荐系统（RecSys）中，每个物品被分配一个唯一的标识符，随后被转换为嵌入向量，这种范式主导了推荐系统的设计。尽管十分普遍，这种基于ID的范式并不适合开发可迁移的推荐系统，而且容易受到冷启动问题的影响。在本文中，我们突破了基于ID范式的边界，提出了一种纯多模态推荐系统（PMMRec），它仅依赖物品的多模态内容（如文本和图像），并学习足够通用的转移模式，从而能够跨领域、跨平台进行迁移。具体而言，我们设计了一个即插即用的框架架构，由多模态物品编码器、融合模块和用户编码器组成。为了对齐跨模态的物品表示，我们提出了一种新颖的下一物品增强的跨模态对比学习目标，该目标同时具备模态间和模态内的...

    arXiv:2312.09602v3 Announce Type: replace  Abstract: ID-based Recommender Systems (RecSys), where each item is assigned a unique identifier and subsequently converted into an embedding vector, have dominated the designing of RecSys. Though prevalent, such ID-based paradigm is not suitable for developing transferable RecSys and is also susceptible to the cold-start issue. In this paper, we unleash the boundaries of the ID-based paradigm and propose a Pure Multi-Modality based Recommender system (PMMRec), which relies solely on the multi-modal contents of the items (e.g., texts and images) and learns transition patterns general enough to transfer across domains and platforms. Specifically, we design a plug-and-play framework architecture consisting of multi-modal item encoders, a fusion module, and a user encoder. To align the cross-modal item representations, we propose a novel next-item enhanced cross-modal contrastive learning objective, which is equipped with both inter- and intra-mo
    
[^74]: AliCG：面向阿里巴巴语义搜索的细粒度可演化概念图构建

    AliCG: Fine-grained and Evolvable Conceptual Graph Construction for Semantic Search at Alibaba

    [https://arxiv.org/abs/2106.01686](https://arxiv.org/abs/2106.01686)

    AliCG是阿里巴巴部署的概念图构建框架，通过对齐共识自举提取细粒度概念、低资源短语挖掘获取长尾概念，并基于用户行为估计概念分布以动态演化更新概念图，从而支撑语义搜索。

    

    概念图是知识图谱的一种特殊类型，在语义搜索中发挥着重要作用。先前的概念图构建方法通常从正式文本中提取高频、粗粒度且时间不变的概念。然而在实际应用中，有必要提取低频、细粒度且随时间变化的概念知识，并以演化的方式构建分类体系。本文介绍了一种在阿里巴巴实施和部署概念图的方法。具体而言，我们提出了一个名为AliCG的框架，该框架能够：a) 通过新颖的对齐共识自举方法提取细粒度概念；b) 通过新颖的低资源短语挖掘方法挖掘长尾概念；c) 通过基于显式和隐式用户行为的概念分布估计方法动态更新图。该框架已部署于阿里巴巴UC浏览器。

    arXiv:2106.01686v3 Announce Type: replace  Abstract: Conceptual graphs, which is a particular type of Knowledge Graphs, play an essential role in semantic search. Prior conceptual graph construction approaches typically extract high-frequent, coarse-grained, and time-invariant concepts from formal texts. In real applications, however, it is necessary to extract less-frequent, fine-grained, and time-varying conceptual knowledge and build taxonomy in an evolving manner. In this paper, we introduce an approach to implementing and deploying the conceptual graph at Alibaba. Specifically, We propose a framework called AliCG which is capable of a) extracting fine-grained concepts by a novel bootstrapping with alignment consensus approach, b) mining long-tail concepts with a novel low-resource phrase mining approach, c) updating the graph dynamically via a concept distribution estimation method based on implicit and explicit user behaviors. We have deployed the framework at Alibaba UC Browser.
    

