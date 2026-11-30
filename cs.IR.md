# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [A Comparative Reproducibility Study of Jev and Leading Reranking Models](https://arxiv.org/abs/2611.37664) | 这项大规模可复现性研究表明，新型非生成式决策模型Jev的逐点分级模式在14个多样化数据集上以高达28倍的速度优势实现了与GPT-4o-mini相当的重排序效果。 |
| [^2] | [Exact Embedding Verification on an Edge NPU: Measurements and Deployment Constraints](https://arxiv.org/abs/2611.37400) | 本文证明在配备Hailo-8L NPU的树莓派5上，嵌入向量的精确验证仅需消耗并发语言模型1.3%的解码速度（相比CPU的23-31%），使边缘设备上的精确嵌入验证变得切实可行，但需针对INT8量化引入的嵌入偏差调整验证容差。 |
| [^3] | [Adaptable multimodal Key Information Extraction from Screenshots: Combining Vision and Language Information](https://arxiv.org/abs/2611.37351) | 本文比较了OCR方法、文档导向视觉模型与参数高效适配的多模态大语言模型三种范式用于截图关键信息提取，发现经LoRA适配的MLLM表现最佳，全槽位召回率达88.1%。 |
| [^4] | [Delegate or Pay: LLM Agents Navigating Knowledge Graphs with Decision Models](https://arxiv.org/abs/2611.37204) | 提出将知识图谱问答中琐碎的关系选择决策委托给轻量级决策模型，避免昂贵的LLM在处理简单选择时浪费token，从而兼顾答案质量与推理成本。 |
| [^5] | [Which Link Should I Look At First?: Automated Link Ranking in Code Reviews](https://arxiv.org/abs/2611.36967) | 该论文通过对48万余个GitHub PR的实证研究揭示超链接普遍存在且分布偏斜的问题，提出了一种基于学习排序（LTR）的自动化链接排序方法，按上下文相关性对PR描述中的链接排序，以减轻代码评审者的认知负担，且其LTR模型在人工标注数据集上取得了最佳排序性能。 |
| [^6] | [MT-STAR: Spatio-Temporally Aware Generative Recommendation for Meituan's Local-Life Services](https://arxiv.org/abs/2611.36946) | MT-STAR是面向美团本地生活服务的时空感知生成式推荐框架，通过协同地理空间语义标识符、渐进式上下文标记学习和束引导偏好优化三项创新，有效捕捉与位置和时间紧密相关的用户需求。 |
| [^7] | [Context-Triggered Associative Retrieval through Lexical Conditioning](https://arxiv.org/abs/2611.36936) | 该论文提出基于词汇条件化的联想检索方法（硬条件化优先低词汇得分候选、软条件化减去词汇基线），使与当前情境措辞迥异但蕴含有用干预经验的历史记录得以被召回，显著优于稠密检索与RRF等传统方法。 |
| [^8] | [CLASH: Detecting Contradictions in Multi-Document Policy Corpora with a Two-Stage LLM framework](https://arxiv.org/abs/2611.36774) | CLASH提出了一种两阶段大语言模型框架，通过上下文增强的检索与源文档内验证来高效检测多文档政策语料库中的规则矛盾，F1分数达0.840-0.921，远超传统NLI方法。 |
| [^9] | [ShieldRAG: A Robust RAG Defense Framework Against Complex Corpus-Poisoning Attacks](https://arxiv.org/abs/2611.36773) | 提出了ShieldRAG防御框架，通过过滤伪相关文档、独立生成候选答案并构建候选特定查询进行交叉验证，有效抵御结合多种攻击手段的复杂语料库投毒攻击。 |
| [^10] | [AI Crawler Access for AEO and GEO: How Startup Websites Treat AI Search and AI Training Crawlers in robots.txt](https://arxiv.org/abs/2611.36714) | 该研究通过分析 600 家 Y Combinator 支持的初创公司网站的 robots.txt 文件发现，初创公司很少屏蔽 AI 搜索爬虫（有利于 AEO/GEO 曝光），但更倾向于按名称屏蔽 AI 训练爬虫，显示出对搜索可见性开放与对训练数据收集限制的双重态度。 |
| [^11] | [Measuring AI Search Visibility for AEO and GEO: What Citation Metrics from ChatGPT, Google AI Overviews and Perplexity Measure](https://arxiv.org/abs/2611.36697) | 本文提出了AI搜索可见度的测量模型，指出所有引用指标本质上都是“来源在给定场合和抽取中经由特定捕获路径被展示”这一概率的平均值，并阐明了两个引用数字何时可比，以及如何区分来源的偶然缺失与彻底退出引擎集合。 |
| [^12] | [Tournament on Path: Global Relation Abstraction and Pair-wise Ranking for Knowledge Graph Reasoning](https://arxiv.org/abs/2611.36664) | 该论文提出ToP方法，通过将知识图谱抽象为与实体无关的关系路径实现全局推理，并引入锦标赛式成对排序策略，克服了现有逐步推理框架中剪枝短视和候选评分不稳定的问题。 |
| [^13] | [Accelerating experimental spintronics research through context provisioning for LLM agents](https://arxiv.org/abs/2611.36656) | 该论文通过模型上下文协议（MCP）为基于大语言模型的智能体提供科学文献、实验室内部文档和快速常规表征仪器三类上下文，以提升自旋电子学实验中每次实验所获得的信息量，从而在不增加实验次数的情况下加速研究进程。 |
| [^14] | [Unpacking Provider Exposure Unfairness: A Diagnostic Framework Based on the Generalized Entropy Index](https://arxiv.org/abs/2611.36599) | 本文提出了一种基于广义熵指数（GEI）的诊断框架，利用其可调参数和精确分解特性，从曝光水平侧重和组间/组内两个维度对提供者曝光不公平性进行细粒度分析，突破了单一评分评估的局限。 |
| [^15] | [Token-Level Diagnostics for Name-Bias Audits in Late-Interaction Retrieval](https://arxiv.org/abs/2611.36486) | 提出词元贡献差异（TCD）诊断方法，将晚期交互检索中姓名替换引起的分数差异分解为带符号的查询词元项，发现功能词元的响应约为内容词元的1.44倍且该响应可通过组标签和字符特征预测。 |
| [^16] | [WeightRec: Evolving Sequential Recommenders with LLM-Guided Weight Edits](https://arxiv.org/abs/2611.36398) | 提出WeightRec框架，利用LLM智能体检查模型参数和隐层表示，通过符号程序形式的直接权重编辑来持续更新序列推荐系统，避免了传统梯度微调的局限。 |
| [^17] | [InfiniSearch: Retrieval from LLM-Scale Corpora Beyond Lexical Matching](https://arxiv.org/abs/2611.36106) | 本文提出基于字节后缀数组的第一阶段检索器InfiniSearch，通过关键词扩展克服严格词汇匹配的局限并保持可扩展性，实现了对高达4.6T token的LLM规模语料库的高效检索。 |
| [^18] | [Beyond Post-hoc Rationales: Improving Reasoning SFT for LLM-based Recommendation](https://arxiv.org/abs/2611.36031) | 提出R$^2$-SFT框架，通过目标盲理由合成、基于SID困惑度且与推荐目标对齐的理由筛选，以及对目标SID的强化监督，解决了基于LLM的推荐中SFT阶段推理能力落后于直接预测的问题。 |
| [^19] | [CHiLLER: Calibrated Human-in-the-Loop Short-Answer Grading with Grounded Feedback](https://arxiv.org/abs/2611.36012) | CHiLLER是一个基于开放权重LLM的本地部署人机协同评分系统，通过校准置信度路由、可解释性归因和课程材料检索反馈，仅需人工审核16.1%的答案即可捕获75%的较大评分错误，兼顾了可靠性、透明度与隐私保护。 |
| [^20] | [Experience-Driven Online Learning for Agentic Recommender Systems](https://arxiv.org/abs/2611.36008) | 提出OEAR方法，将经验作为可复用的中间知识形式，使智能体推荐系统能够从部署后的交互中持续在线学习并不断改进。 |
| [^21] | [You CAN Teach an Old Model New Tricks: Domain Adaptation via Complementary Subspace Expansion](https://arxiv.org/abs/2611.35672) | CoSE 方法在冻结检索编码器旁附加互补子空间通道，实现领域自适应的同时保持通用检索性能和旧嵌入的兼容性，并可通过推理时权重灵活调节领域与通用的性能权衡。 |
| [^22] | [How Should We Rerank Multi-Constraint Video Search? Whole-Query Judgments, Frames, and Their Cost](https://arxiv.org/abs/2611.35666) | 该论文通过构建722个含静态视觉约束的查询数据集发现，将查询拆分为逐约束搜索无助于多约束视频重排，而读取整个查询的大语言模型判断和2B交叉编码器重排器均显著优于逐约束评分方法。 |
| [^23] | [When Popularity Fails: Fair and Equitable Long-Tail Recommendation with Fairness-Constrained Learning](https://arxiv.org/abs/2611.35573) | 该论文提出FA-BUHS框架，将公平性约束直接融入用户历史合成过程，在偏差表示形成之前进行干预，从而在长尾曝光与群体代表性之间取得平衡，实现公平且均衡的长尾推荐。 |
| [^24] | [From Visual Similarity to Exact Match: Joint Mining of Product and User Interactions for VLM Ranking in E-commerce Multimodal Search](https://arxiv.org/abs/2611.35508) | 该论文提出三阶段框架，通过联合挖掘商品内容与用户搜索筛选等交互行为来推断行为感知的商品属性，并以属性级兼容性证据实现电商多模态搜索中从视觉相似到精确匹配的重排序。 |
| [^25] | [FINDER: Studying and Repairing What Test-Time Learning Changes in Deep-Research Agents](https://arxiv.org/abs/2611.35455) | 该论文通过过程级分析发现，通用测试时学习虽能提升深度研究智能体的准确率，却无法可靠修复其主导失败模式，揭示了“经验覆盖了失败类别并不等于真正改变行为”的关键错配。 |
| [^26] | [DuoFormer: Parallel Shared and Task-Specific Modeling for Industrial Multi-Task Recommendation](https://arxiv.org/abs/2611.35395) | 提出DuoFormer双通道并行架构，使细粒度任务特定建模与共享特征建模同时进行，突破了传统顺序扩展范式中任务建模容量受限的瓶颈，提升了工业级多任务推荐的性能。 |
| [^27] | [UniCoRn: A Benchmark for Unified Compression and Reranking](https://arxiv.org/abs/2611.35302) | 该论文提出了UniCoRn——首个采用单元测试、集成测试和系统测试三层架构来统一评估检索增强生成中上下文压缩与重排序方法的基准，并引入了答案关键证据保留和重排序-剪枝对齐两项新指标。 |
| [^28] | [Granite Embedding Vision R2](https://arxiv.org/abs/2611.35217) | 该论文提出 7.48 亿参数的多语言视觉嵌入模型 granite-embedding-748m-vision-r2，无需 OCR 即可直接用文本查询检索文档页面图像，在单次前向传播中同时输出单向量与多向量嵌入，以更快的速度和更少的向量存储占据企业级视觉文档检索的速度-质量帕累托前沿。 |
| [^29] | [MoSAIC-X: Architecture-Aware Scheduling of Tiled Neural-Network Kernels on GPUs via Solver-Calibrated Priority Search](https://arxiv.org/abs/2611.35215) | MoSAIC-X通过将调度优先级表示为五个DAG结构特征的线性组合，并以CP-SAT求解器的最优解为校准参考进行分阶段随机搜索，为GPU上分块神经网络内核调度学习到兼顾架构约束、紧凑且可解释的启发式规则。 |
| [^30] | [Evaluating Prior Art Search with Large Language Models: Linguistic Complexity and Benchmark Challenges](https://arxiv.org/abs/2611.35201) | 本文通过对USPTO可解释AI挑战赛和MoZIP多语言基准两个案例的分析，指出专利检索中大语言模型的性能提升往往源于基准数据集构建方式的选择，而非检索能力的真正提升。 |
| [^31] | [Decision Models as Rerankers: Matching Commercial Rerank APIs at a Fraction of the Cost](https://arxiv.org/abs/2611.35121) | 该论文提出用廉价的决策模型（如Perplexity Decider）来替代商业重排序API进行搜索结果重排序，在仅为后者20%至45%的成本下实现了相当的重排序效果。 |
| [^32] | [Agentic Waterfall: An Intent-Driven Information Discovery Framework for Reclaiming User Control in the Attention Economy](https://arxiv.org/abs/2611.34407) | 该论文提出"Agentic Waterfall"新框架，让用户主动引导个性化信息发现，由语言模型控制器维护持久用户状态并协调检索、排序与状态更新，同时贡献了配套数据集与基于回放的评估协议，在传统推荐基准上保持竞争力的同时将控制权还给用户。 |
| [^33] | [STUN-Bench: Truly Unseen Tools for Evaluating Shared Tool Experience](https://arxiv.org/abs/2611.30034) | 该论文提出STUN-Bench基准，构建了经验池中完全不包含172个保留工具任何信息的数据分割，并揭示了共享经验会挤占工具描述排名、导致真正未见的工具从候选列表中消失的“拥挤”问题。 |
| [^34] | [Factorized MLLM Embeddings for Composed Image Retrieval](https://arxiv.org/abs/2611.05193) | 提出FactEmbed方法，通过因子化潜在变量和中间目标想象目标将组合查询理解与判别性嵌入构建解耦，从而更充分地利用MLLM的组合理解能力以提升组合图像检索性能。 |
| [^35] | [GARRET: Generative Feedback for Region Retrieval in Visual Documents](https://arxiv.org/abs/2610.27829) | GARRET通过可微的生成式反馈，仅利用（页面、问题、答案）三元组即可训练出视觉文档的区域级检索器，无需昂贵的区域标注。 |
| [^36] | [Checkpoints Are Not Enough: Trust Calibration in CoSLR, a Human-AI System for Systematic Literature Reviews](https://arxiv.org/abs/2609.22248) | 该论文提出了CoSLR——一个结合大型语言模型与检索增强生成的多智能体人机协作系统，通过在系统性文献综述流程中设置强制性人工检查点来校准用户对AI生成内容的信任，防止未经核实的AI综合内容以系统性综述的可信度进入学术记录。 |
| [^37] | [Semantic Layer Induction from Raw Telemetry via Hierarchical LLM and RAG Abstraction](https://arxiv.org/abs/2609.19615) | 提出了一种端到端框架，通过层次化LLM推理与两阶段语义抽象流水线，从嘈杂的原始遥测日志中全自动构建业务语义层，免除了人工解析和脆弱映射维护的负担。 |
| [^38] | [VikingRAG: Accurate and Token-efficient Retrieval-augmented Generation over Structured Documents](https://arxiv.org/abs/2609.11390) | VikingRAG通过将代理式多轮检索轨迹物化为可复用的经验边，并引入自适应升级策略在证据充分时采用单轮经验增强检索，在保持高准确率的同时大幅降低了结构化文档检索增强生成的令牌成本。 |
| [^39] | [Rethinking Semantic Alignment in LLM-Enhanced Collaborative Filtering: A Spectral Decoupling Approach](https://arxiv.org/abs/2608.24363) | 本文提出一种谱解耦方法，揭示大语言模型增强协同过滤中语义对齐过度集中于主分量，而非主语义分量虽在对齐下增益不稳定，却能持续提升推荐性能，从而重新思考了对齐策略的必要性。 |
| [^40] | [MultiGlobeQA: A Multilingual and Globally Diverse Benchmark for Geospatial Reasoning](https://arxiv.org/abs/2608.03882) | MultiGlobeQA是一个包含46,060个问答对、覆盖201个国家和地区、支持17种语言的多语言地理空间推理基准，其基于执行的标准答案揭示了LLMs在几何与拓扑空间计算上的严重不足。 |
| [^41] | [ViHoRec: A Quality-Controlled Vietnamese Hotel Recommendation Dataset and Short-History Benchmark](https://arxiv.org/abs/2607.12946) | 该论文发布了首个质量受控的越南语酒店推荐数据集ViHoRec，通过城市与类型感知的实体解析、可复现的质量审计和隐私保护假名处理，为越南语推荐系统研究提供了可靠的短历史用户行为基准。 |
| [^42] | [ADORE: Iterative Query Expansion with Retrieval-Grounded Relevance Feedback](https://arxiv.org/abs/2606.13905) | ADORE 提出了一种迭代式查询扩展框架，通过将检索结果转化为相关性反馈，指导 LLM 在每轮扩展中强化有效词项、补充覆盖不足的内容并抑制误导性词汇，从而显著提升检索质量。 |
| [^43] | [SciAtlas: A Computable Atlas of Science for Knowledge-Grounded AI Research](https://arxiv.org/abs/2605.22878) | SciAtlas提出了一个共享的、机器可操作的跨学科学术知识基础设施，通过在统一模式下整合多层次知识并采用统一的神经符号检索机制，为知识驱动的人工智能科学研究提供了可靠的科学知识支撑。 |
| [^44] | [RAGR: Review-Augmented Generative Recommendation](https://arxiv.org/abs/2605.17267) | 该论文提出RAGR框架，将用户评论与物品的语义ID按时序交错混合到生成式推荐的用户序列中，突破了传统仅基于物品交互的序列推荐的结构性瓶颈，从而既能捕捉用户“选择了什么”，也能解释用户“为什么选择”。 |
| [^45] | [Semantic Trimming and Auxiliary Multi-step Prediction for Generative Recommendation](https://arxiv.org/abs/2604.05329) | 本文提出STAMP框架，通过语义修剪和辅助多步预测的双端优化策略，解决生成式推荐中语义稀释效应导致的训练开销和性能不稳定问题。 |
| [^46] | [Cold-Starts in Generative Recommendation: A Reproducibility Study](https://arxiv.org/abs/2603.29845) | 该研究针对生成式推荐中的用户冷启动与物品冷启动问题，在统一的冷启动评估协议下开展系统性可复现性研究，以厘清基于预训练语言模型的生成式推荐器的真实性能表现。 |
| [^47] | [MATRI: Building and Evaluating a Safety-Aware Multilingual Maternal Health Assistan](https://arxiv.org/abs/2603.13168) | 本文提出了面向印度的孕产妇健康聊天机器人MATRI，通过阶段感知安全分诊、混合检索增强生成（RAG）和分层评估框架，在低资源多语言环境中实现了安全可信的孕产妇健康信息服务。 |
| [^48] | [VersionRAG: Version-Aware Retrieval-Augmented Generation for Evolving Documents](https://arxiv.org/abs/2510.08109) | VersionRAG通过将文档语料库建模为显式的版本谱系并依据查询意图路由到相关版本来解决RAG系统在版本化语料库中检索错误版本的问题，在软件和法律领域的问答任务中最高达到94.4%的准确率。 |

# 详细

[^1]: Jev与领先重排序模型的对比可复现性研究

    A Comparative Reproducibility Study of Jev and Leading Reranking Models

    [https://arxiv.org/abs/2611.37664](https://arxiv.org/abs/2611.37664)

    这项大规模可复现性研究表明，新型非生成式决策模型Jev的逐点分级模式在14个多样化数据集上以高达28倍的速度优势实现了与GPT-4o-mini相当的重排序效果。

    

    大语言模型在零样本文档重排序任务中达到了最先进的效果，但其对自回归文本生成的依赖使其在生产搜索环境中速度极慢且成本高昂。非生成式决策模型无需生成文本，即可在固定答案空间上返回校准后的概率，为这一问题提供了一种有前景的替代方案。在这项大规模可复现性研究中，我们在14个多样化数据集上，将新型决策模型Jev与成熟的神经重排序器和生成式大语言模型进行基准对比，这些数据集涵盖了网页段落搜索（TREC DL）、领域特定检索（BEIR）以及推理密集型检索（BRIGHT）。我们复现了既有的相关性评估范式（逐点二元评估、逐点分级评估和基于列表的选择），并将其映射到Jev的类型化原语上。我们发现，Jev的逐点分级模式（Score）实现了与GPT-4o-mini相当的效果，同时速度提升高达28倍（原文在此处截断）。

    arXiv:2611.37664v1 Announce Type: cross  Abstract: Large Language Models achieve state-of-the-art effectiveness in zero-shot document reranking, but their reliance on autoregressive text generation makes them prohibitively slow and expensive for production search environments. Non-generative decision models, which return calibrated probabilities over fixed answer spaces without generating text, offer a promising alternative. In this large-scale reproducibility study, we benchmark Jev, a novel decision model, against established neural rerankers and generative LLMs across 14 diverse datasets spanning web passage search (TREC DL), domain-specific retrieval (BEIR), and reasoning-intensive retrieval (BRIGHT). We reproduce established relevance evaluation paradigms (pointwise binary, pointwise graded, and list-based selection) and map them to Jev's typed primitives. We find that Jev's pointwise graded mode (Score) achieves effectiveness comparable to GPT-4o-mini while delivering up to a 28$
    
[^2]: 边缘NPU上的精确嵌入验证：测量与部署约束

    Exact Embedding Verification on an Edge NPU: Measurements and Deployment Constraints

    [https://arxiv.org/abs/2611.37400](https://arxiv.org/abs/2611.37400)

    本文证明在配备Hailo-8L NPU的树莓派5上，嵌入向量的精确验证仅需消耗并发语言模型1.3%的解码速度（相比CPU的23-31%），使边缘设备上的精确嵌入验证变得切实可行，但需针对INT8量化引入的嵌入偏差调整验证容差。

    

    arXiv:2611.37400v1 公告类型：cross 摘要：边缘设备上的离线检索增强生成（RAG）以签名的文本包和预计算嵌入向量的形式接收知识。先前的工作表明，签名并不能将向量与文本绑定在一起，任何接受在余弦容差范围内重新计算向量的验证器都会让出可预测比例的查询，并且在树莓派5上，精确检查所需的重计算会使并发运行的语言模型在CPU上的解码速度降低23-31%。本文探讨神经处理单元（NPU）是否能使精确验证变得实用。在配备Hailo-8L加速器的树莓派5上，以每秒8个文本-向量对的速度进行验证，仅使语言模型的解码速度降低1.3%，而非23-31%；对包含1,745个窗口的语料库进行重新嵌入只需3.4秒，而CPU上以FP32精度则需要72.9秒。NPU的INT8嵌入与浮点结果存在偏差（中位余弦相似度为0.917），因此在经验0.1%分位数处设置的容差……

    arXiv:2611.37400v1 Announce Type: cross  Abstract: Offline retrieval-augmented generation (RAG) on edge devices receives knowledge as signed packs of text and precomputed embedding vectors. Prior work showed that a signature does not bind the vectors to the text, that any verifier which accepts recomputed vectors within a cosine tolerance concedes a predictable share of queries, and that on a Raspberry Pi 5 the recomputation needed for exact checks costs a concurrently running language model 23-31% of its decoding speed on the CPU. Here we ask whether a neural processing unit (NPU) makes exact verification practical. On a Raspberry Pi 5 with a Hailo-8L accelerator, verifying 8 text-vector pairs per second costs the language model 1.3% of its decoding speed instead of 23-31%, and re-embedding a 1,745-window corpus takes 3.4 s instead of 72.9 s in FP32 on the CPU. The NPU's INT8 embeddings deviate from floating point (median cosine 0.917), so a tolerance set at the empirical 0.1% quantil
    
[^3]: 从截图中进行可适配的多模态关键信息提取：结合视觉与语言信息

    Adaptable multimodal Key Information Extraction from Screenshots: Combining Vision and Language Information

    [https://arxiv.org/abs/2611.37351](https://arxiv.org/abs/2611.37351)

    本文比较了OCR方法、文档导向视觉模型与参数高效适配的多模态大语言模型三种范式用于截图关键信息提取，发现经LoRA适配的MLLM表现最佳，全槽位召回率达88.1%。

    

    从视觉丰富的文档中提取结构化信息对于自动化以文档为中心的工作流越来越重要，其中相关信息通常嵌入在来自移动应用、可穿戴设备和机器界面的截图中。本文通过比较三种范式，研究了从异构的体育与健身截图中进行多模态关键信息提取：基于布局感知的OCR提取、面向文档的视觉编码器-解码器模型，以及参数高效适配的多模态大语言模型（MLLMs）。实验结果表明，与纯规则的OCR方法相比，融合视觉语义显著提高了提取的鲁棒性，而面向文档的生成模型实现了具有竞争力的免OCR提取。最佳性能由低秩适应（LoRA）适配的MLLM实现，达到88.1%的全槽位召回率，超越了基于OCR的方法和面向文档的模型。

    arXiv:2611.37351v1 Announce Type: cross  Abstract: Structured information extraction from visually rich documents is increasingly important for automating document-centric workflows, where relevant information is often embedded in screenshots from mobile applications, wearable devices, and machine interfaces. This paper investigates multimodal key information extraction from heterogeneous sports and fitness screenshots by comparing three paradigms: layout-aware OCR-based extraction, document-oriented vision encoder-decoder models, and parameter-efficiently adapted multimodal large language models (MLLMs). Experimental results show that incorporating visual semantics significantly improves extraction robustness over purely rule OCR-based approaches, while document-oriented generative models enable competitive OCR-free extraction. The best performance is achieved by a Low-Rank Adaptation (LoRA)-adapted MLLM, reaching $88.1\%$ All slots recall and outperforming both OCR-based and document
    
[^4]: 委托还是付费：利用决策模型导航知识图谱的LLM智能体

    Delegate or Pay: LLM Agents Navigating Knowledge Graphs with Decision Models

    [https://arxiv.org/abs/2611.37204](https://arxiv.org/abs/2611.37204)

    提出将知识图谱问答中琐碎的关系选择决策委托给轻量级决策模型，避免昂贵的LLM在处理简单选择时浪费token，从而兼顾答案质量与推理成本。

    

    在智能体式知识图谱问答（KGQA）中，LLM智能体通过逐步遍历图谱来寻找问题的答案，读取其访问的每个实体的关系以及这些关系所指向的事实。由于LLM既要引导搜索方向，又要读取搜索返回的所有内容，它独自承担了全部工作。然而，这些工作中有很大一部分造成了token的浪费，因为许多实体拥有数百个关系，而选择适合问题的关系往往过于琐碎，不值得动用昂贵的LLM。现有方法仍然将这些选择留给LLM，只是控制它读取的内容量——要么对候选关系进行剪枝（冒着丢弃答案的风险），要么全部展示并为此支付每一个token的费用。我们提出了第三种方案：将这些决策委托给一个决策模型。这类模型非常适合此项任务，因为它像LLM一样理解上下文，并在给定选项中做出选择，例如哪个关系合适，或者是否……（原文摘要在此处截断）

    arXiv:2611.37204v1 Announce Type: cross  Abstract: In agentic knowledge graph question answering (KGQA), an LLM agent finds the answer to a question by navigating the graph step by step, reading the relations of each entity it visits and the facts they lead to. Since the LLM both directs the search and reads everything it returns, it carries the whole load on its own. Yet much of this load results in wasted tokens, because many entities have hundreds of relations, and choosing the ones that fit the question is often too trivial to deserve an expensive LLM. Existing approaches still leave these choices to the LLM and only control how much it reads, either pruning the candidates at the risk of discarding the answer, or showing them all and paying for every token. We propose a third option and delegate the choices to a decision model. Such a model is well suited to this task, as it understands the context like an LLM and chooses among given options, such as which relation fits or whether 
    
[^5]: 我该先看哪个链接？：代码评审中的自动化链接排序

    Which Link Should I Look At First?: Automated Link Ranking in Code Reviews

    [https://arxiv.org/abs/2611.36967](https://arxiv.org/abs/2611.36967)

    该论文通过对48万余个GitHub PR的实证研究揭示超链接普遍存在且分布偏斜的问题，提出了一种基于学习排序（LTR）的自动化链接排序方法，按上下文相关性对PR描述中的链接排序，以减轻代码评审者的认知负担，且其LTR模型在人工标注数据集上取得了最佳排序性能。

    

    GitHub上的拉取请求（PR）通常包含指向问题（issue）、提交（commit）和文档的超链接，评审者需要手动检查这些链接，这可能导致上下文切换并增加认知负担。我们对来自50个热门GitHub仓库的486,423个PR进行了实证研究，发现超链接非常普遍，平均每个PR描述中包含4.69个链接，且分布高度偏斜。基于这些发现，我们提出了一种自动化方法，根据上下文相关性对PR描述中的链接进行排序。我们比较了涵盖词汇、语义和监督方法的多种技术，包括TF-IDF、基于大语言模型（LLM）的编码器、交叉编码器重排序器以及学习排序（LTR）。在一个包含700个高链接密度PR的人工标注数据集上，我们的LTR模型取得了最佳的排序性能。我们将该方法实现为GitHub Action工具——MonnetalX，它将排序后的链接连同摘要一起呈现给评审者。

    arXiv:2611.36967v1 Announce Type: cross  Abstract: Pull requests (PRs) on GitHub often include hyperlinks to issues, commits, and documentation that reviewers must manually inspect, which can lead to context switching and increased cognitive load. We conduct an empirical study of 486,423 PRs from 50 popular GitHub repositories and find that hyperlinks are pervasive, with an average of 4.69 links per PR description and a highly skewed distribution. Motivated by these findings, we propose an automated approach that ranks the links within a PR description by their contextual relevance. We compare techniques spanning lexical, semantic, and supervised methods, including TF-IDF, large language model (LLM)-based encoders, cross-encoder rerankers, and Learning-to-Rank (LTR). On a manually annotated dataset of 700 high-link-density PRs, our LTR model achieves the best ranking performance. We implement the approach as a GitHub Action, MonnetalX, which presents the ranked links together with summ
    
[^6]: MT-STAR：面向美团本地生活服务的时空感知生成式推荐

    MT-STAR: Spatio-Temporally Aware Generative Recommendation for Meituan's Local-Life Services

    [https://arxiv.org/abs/2611.36946](https://arxiv.org/abs/2611.36946)

    MT-STAR是面向美团本地生活服务的时空感知生成式推荐框架，通过协同地理空间语义标识符、渐进式上下文标记学习和束引导偏好优化三项创新，有效捕捉与位置和时间紧密相关的用户需求。

    

    生成式推荐（GR）的一个实际应用场景是本地生活服务，其中用户需求与位置和时间密切相关。在此场景下，语义标识符（SIDs）必须同时捕捉行为关系和地理关系，而生成器则需要考虑随位置和时间变化的用户偏好与可达性。为此，我们提出了MT-STAR，一个具备时空感知能力的生成式推荐框架，包含三个组件。第一，我们构建了协同地理空间语义标识符，其前缀同时反映地理邻近性以及从用户交互中推断出的关系。第二，我们设计了一种渐进式学习方法，将新的上下文标记与领域特定知识对齐，并增强生成器感知用户兴趣的能力。第三，我们引入了束引导偏好优化，基于行为偏好调整候选物品的相对排序。

    arXiv:2611.36946v1 Announce Type: new  Abstract: One practical application of generative recommendation (GR) is in local lifestyle services, where user needs are closely tied to location and time. In this context, semantic identifiers (SIDs) must capture both behavioral and geographic relationships, while the generator must account for preferences and accessibility that vary by location and time. Therefore, we present MT-STAR, a spatio-temporally aware generative recommendation framework with three components. First, we construct a collaborative geospatial SID (CoGeo-SID), whose prefixes reflect both geographic proximity and relationships inferred from user interactions. Second, we design a progressive learning method that aligns new contextual tokens with domain-specific knowledge and enhances the generator's ability to perceive user interests. Third, we introduce beam-guided preference optimization (BGPO), which adjusts the relative ranking of candidates based on behavioral preferenc
    
[^7]: 通过词汇条件化实现情境触发的联想检索

    Context-Triggered Associative Retrieval through Lexical Conditioning

    [https://arxiv.org/abs/2611.36936](https://arxiv.org/abs/2611.36936)

    该论文提出基于词汇条件化的联想检索方法（硬条件化优先低词汇得分候选、软条件化减去词汇基线），使与当前情境措辞迥异但蕴含有用干预经验的历史记录得以被召回，显著优于稠密检索与RRF等传统方法。

    

    一段过往经验即使与当前情境几乎没有相同的措辞，也可能提示一种有用的干预方法。如果措辞相似的候选占据了排名的最高位，全局嵌入排序可能会漏掉这样的经验。我们利用当前情境来触发联想检索，并将排序条件化于词汇相似度之上。硬条件化优先考虑词汇得分较低的候选，并在该组内按嵌入相似度进行排序。软条件化则从得分中减去一个由词汇得分估计出的基线。减法操作可能会颠倒原本有用的排序——如果排名较高的候选受到了较大的修正，且该修正量超过了其原本的领先优势。在使用冻结编码器、每个情境选取十个条目的设置下，硬条件化在覆盖两种干预模式的四个构造情境中，检索出了24个相关查询-历史配对中的21个。稠密排序和倒数排名融合（RRF）均未检索到任何相关配对，而逆BM25（摘要至此截断）

    arXiv:2611.36936v1 Announce Type: new  Abstract: A past experience can suggest a useful intervention even when it shares little wording with the current situation. A global embedding ranking may miss such an experience if candidates with similar wording occupy the highest ranks. We use the current situation to trigger associative retrieval and condition the ranking on lexical similarity. Hard conditioning gives priority to candidates with low lexical scores and ranks them by embedding similarity within that group. Soft conditioning subtracts a baseline estimated from lexical scores. Subtraction can reverse a useful ordering if the higher-ranked candidate receives a larger correction and the difference exceeds its original lead. With a frozen encoder and ten selections per context, hard conditioning retrieved 21 of 24 relevant query history pairs across four constructed contexts covering two intervention patterns. Dense ranking and reciprocal rank fusion retrieved none, and inverse BM25
    
[^8]: CLASH：使用两阶段大语言模型框架检测多文档政策语料库中的矛盾

    CLASH: Detecting Contradictions in Multi-Document Policy Corpora with a Two-Stage LLM framework

    [https://arxiv.org/abs/2611.36774](https://arxiv.org/abs/2611.36774)

    CLASH提出了一种两阶段大语言模型框架，通过上下文增强的检索与源文档内验证来高效检测多文档政策语料库中的规则矛盾，F1分数达0.840-0.921，远超传统NLI方法。

    

    不同的人员会在不同时间修订多份组织文件。因此，适用于同一员工的规则之间可能相互矛盾，而这些冲突往往在有人遵循一条规则的同时违反了另一条规则时才被发现。人工审查无法扩展规模——一个包含1,700条条款的语料库会产生超过150万种可能的条款对。我们提出了CLASH，这是一个基于大语言模型（LLM）的两阶段框架。首先，它使用上下文增强的嵌入和矛盾感知的重排序来检索潜在冲突的条款对，然后在源文档的上下文中验证每个剩余的条款对。在两个多文档政策语料库和一个合同语料库上，CLASH取得了介于0.840到0.921之间的F1分数，而在同等比较条件下，自然语言推理（NLI）和整文档提示方法最高只能达到0.340。这一性能提升来自于在两个阶段都为模型提供文档上下文。

    arXiv:2611.36774v1 Announce Type: cross  Abstract: Different individuals revise multiple organizational documents at different times. As a result, rules that apply to the same employee may contradict each other, and these conflicts often go unnoticed until someone follows one rule while violating another. Manual review is not scalable. A corpus of 1,700 clauses yields over 1.5 million possible pairs. We present CLASH, a framework based on large language models (LLM) that operates in two stages. First, it retrieves potentially conflicting clause pairs using context-enriched embeddings and contradiction-aware reranking, and then verifies each remaining pair within its source document. On two multi-document policy corpora and a contract corpus, CLASH achieves F1 scores between .840 and .921, while natural language inference (NLI) and whole-document prompting reach at most .340 in matched comparisons. The gain comes from giving the model document context at both stages. When applied unchan
    
[^9]: ShieldRAG：一个针对复杂语料库投毒攻击的鲁棒RAG防御框架

    ShieldRAG: A Robust RAG Defense Framework Against Complex Corpus-Poisoning Attacks

    [https://arxiv.org/abs/2611.36773](https://arxiv.org/abs/2611.36773)

    提出了ShieldRAG防御框架，通过过滤伪相关文档、独立生成候选答案并构建候选特定查询进行交叉验证，有效抵御结合多种攻击手段的复杂语料库投毒攻击。

    

    摘要：检索增强生成（RAG）通过将语言模型的回答建立在外部知识基础上来提升其事实性，但这也使其面临语料库投毒攻击的风险。现有的防御机制主要针对单一的投毒方法设计，由于这些防御严重依赖于最初检索到的文档，在面对结合多种攻击方法的复杂投毒时仍然脆弱。为了系统地评估针对此类复杂投毒的防御效果，我们引入了一个混合投毒评估框架，其中同时纳入了面向检索和面向生成的攻击方法。我们进一步提出了ShieldRAG，一个针对复杂语料库投毒攻击的防御框架。ShieldRAG首先从最初检索的文档中过滤掉伪相关文档，并使用每个保留的文档作为上下文独立生成候选答案，然后基于这些答案构建候选特定的查询以进行验证（摘要原文在此处截断）。

    arXiv:2611.36773v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) improves the factuality of language models by grounding their responses in external knowledge, but it also exposes them to corpus poisoning attacks. Existing defenses are mainly designed for individual poisoning methods. Because these defenses rely heavily on the initially retrieved documents, they remain vulnerable to complex poisoning that combines multiple attack methods. To systematically evaluate defenses against such complex poisoning, we introduce a mixed-poisoning evaluation framework that incorporates both retrieval-oriented and generation-oriented attack methods. We further propose ShieldRAG, a defense framework against complex corpus poisoning attacks. ShieldRAG first filters pseudo-relevant documents from the initially retrieved documents and generates candidate answers independently using each retained document as context. It then constructs candidate-specific queries from these answers a
    
[^10]: 面向 AEO 与 GEO 的 AI 爬虫访问：初创公司网站如何在 robots.txt 中对待 AI 搜索爬虫和 AI 训练爬虫

    AI Crawler Access for AEO and GEO: How Startup Websites Treat AI Search and AI Training Crawlers in robots.txt

    [https://arxiv.org/abs/2611.36714](https://arxiv.org/abs/2611.36714)

    该研究通过分析 600 家 Y Combinator 支持的初创公司网站的 robots.txt 文件发现，初创公司很少屏蔽 AI 搜索爬虫（有利于 AEO/GEO 曝光），但更倾向于按名称屏蔽 AI 训练爬虫，显示出对搜索可见性开放与对训练数据收集限制的双重态度。

    

    AI 搜索爬虫很少在初创公司网站的 robots.txt 文件中被屏蔽，而 AI 训练爬虫被屏蔽的频率更高，且大多通过名称明确指定。对于答案引擎优化（AEO）和生成式引擎优化（GEO）而言，robots.txt 是网站告知 AI 爬虫是否可以读取其内容的文件。主要 AI 厂商现在发布了用于不同目的的独立爬虫名称：用于搜索（例如 OAI-SearchBot）、用于响应用户请求获取页面，以及用于收集训练数据（例如 GPTBot）。在数据收集前确定的方法下，研究者从 Y Combinator 支持的 B2B、金融科技和开发者工具公司中分层随机抽取了 600 个网站，于 2026 年 10 月 7 日读取了每个主域名的 robots.txt 文件，并使用 RFC 9309 解析器解析了适用于六个常见路径上 22 个爬虫标识符的规则。在 569 个给出可读结果的网站中，有 102 个（17.9%；95% 区间为 15.0 至 21.3）明确列出了至少一个 AI 爬虫（摘要原文在此处截断）。

    arXiv:2611.36714v1 Announce Type: cross  Abstract: AI search crawlers are rarely blocked in the robots.txt files of startup websites, and AI training crawlers are blocked more often, mostly by name. For answer engine optimization (AEO) and generative engine optimization (GEO), robots.txt is the file where a website tells AI crawlers whether they may read it. The major AI vendors now publish separate crawler names for search (for example OAI-SearchBot), for fetching a page at a user's request, and for collecting training data (for example GPTBot). Under a method fixed before data collection, we drew a stratified random sample of 600 websites of Y Combinator-backed B2B, fintech and developer-tool companies and read the robots.txt file of each main host on 7 October 2026, resolving the rule that applies to 22 crawler tokens on six common paths with an RFC 9309 parser. Of the 569 sites that gave a readable answer, 102 (17.9 percent; 95 percent interval 15.0 to 21.3) name at least one AI cr
    
[^11]: 为AEO与GEO衡量AI搜索可见度：ChatGPT、Google AI Overviews和Perplexity的引用指标究竟衡量了什么

    Measuring AI Search Visibility for AEO and GEO: What Citation Metrics from ChatGPT, Google AI Overviews and Perplexity Measure

    [https://arxiv.org/abs/2611.36697](https://arxiv.org/abs/2611.36697)

    本文提出了AI搜索可见度的测量模型，指出所有引用指标本质上都是“来源在给定场合和抽取中经由特定捕获路径被展示”这一概率的平均值，并阐明了两个引用数字何时可比，以及如何区分来源的偶然缺失与彻底退出引擎集合。

    

    如今，AI搜索可见度的追踪方式是统计ChatGPT、Google AI Overviews和Perplexity等AI答案引擎引用了哪些来源，这通常服务于答案引擎优化（AEO）和生成式引擎优化（GEO）。本文解释了这些引用数字所衡量的内容，以及两个此类数字何时可以进行比较。每一个这样的数字——无论是引用率、引用稳定性数值还是品牌的AI可见度分数——都是同一个基础量的平均值：即在给定场合和给定抽取中，某一来源经由特定捕获路径针对某查询被展示的概率。两个这样的数字很少具有可比性，因为每个数字都是对不同抽取、场合、查询、捕获路径和引擎子查询的平均。我们提出了一个测量模型，该模型能够区分来源在某次抽取中偶然缺失与来源彻底离开引擎所使用的集合，定义了引用稳定性以及引用漏斗准入阶段应有的含义，并证明了……（摘要原文在此处截断）

    arXiv:2611.36697v1 Announce Type: cross  Abstract: AI search visibility is now tracked by counting which sources AI answer engines such as ChatGPT, Google AI Overviews and Perplexity cite, often for answer engine optimization (AEO) and generative engine optimization (GEO). This paper explains what those citation numbers measure and when two of them can be compared. Every such number, whether a citation rate, a citation stability figure or a brand's AI visibility score, is an average of one underlying quantity: the probability that a source is shown for a query, through a given capture path, on a given occasion and draw. Two such numbers are rarely comparable, because each averages over different draws, occasions, queries, capture paths and engine sub-queries. We give a measurement model that separates a source missing from one draw from a source leaving the set the engine uses, define what citation stability and the admission stage of the citation funnel should mean, and prove what a s
    
[^12]: 路径锦标赛：面向知识图谱推理的全局关系抽象与成对排序

    Tournament on Path: Global Relation Abstraction and Pair-wise Ranking for Knowledge Graph Reasoning

    [https://arxiv.org/abs/2611.36664](https://arxiv.org/abs/2611.36664)

    该论文提出ToP方法，通过将知识图谱抽象为与实体无关的关系路径实现全局推理，并引入锦标赛式成对排序策略，克服了现有逐步推理框架中剪枝短视和候选评分不稳定的问题。

    

    尽管将大语言模型（LLM）与知识图谱（KG）相结合的方法在多跳推理中展现出潜力，但现有的逐步推理框架存在剪枝决策目光短浅以及单个候选评分不稳定的问题。为了解决这些局限性，我们提出了路径锦标赛方法，该方法将图抽象为与实体无关的关系路径，从而实现全局推理，并引入锦标赛式的成对排序策略以实现更稳健的候选选择。在四个基准测试上的评估表明，ToP 持续优于强大的基线方法，并改善了不同基础模型上的扩展行为。

    arXiv:2611.36664v1 Announce Type: new  Abstract: While Large Language Models (LLMs) integrated with Knowledge Graphs (KGs) show promise in multi-hop reasoning, existing step-wise frameworks suffer from shortsighted pruning decisions and unstable individual candidate scoring. To address these limitations, we propose Tournament on Path (ToP), which abstracts graphs into entity-agnostic relation paths, enabling global reasoning, and introduces a tournament pair-wise ranking strategy for more robust candidate selection. Evaluated on four benchmarks, ToP consistently outperforms strong baseline and improves scaling behavior across different foundation models. Source code: https://github.com/yihanwu1024/top.
    
[^13]: 通过为大语言模型智能体提供上下文来加速实验性自旋电子学研究

    Accelerating experimental spintronics research through context provisioning for LLM agents

    [https://arxiv.org/abs/2611.36656](https://arxiv.org/abs/2611.36656)

    该论文通过模型上下文协议（MCP）为基于大语言模型的智能体提供科学文献、实验室内部文档和快速常规表征仪器三类上下文，以提升自旋电子学实验中每次实验所获得的信息量，从而在不增加实验次数的情况下加速研究进程。

    

    实验性自旋电子学结合了固态物理、薄膜沉积、纳米制造和自旋敏感表征。样品制备和表征依赖于定制化的设备。虽然目前已有自动化的沉积和测量系统，但每次实验运行仍然是资源密集且耗时的，因此通过运行更多实验来提高通量会按比例扩大这些需求。因此，我们寻求一个成本更低的杠杆——每次实验所获得的信息——通过聚焦于实验的规划和分析阶段，让基于大语言模型的智能体访问三种上下文来源：科学文献、内部实验室文档以及快速的常规表征仪器，每种来源均通过模型上下文协议进行暴露。两个本地部署的检索系统lit-RAG和wiki-RAG提供文献和文档上下文（包括图表）。在一个包含10,000份文档的物理语料库上，嵌入……（原文摘要在此处截断）

    arXiv:2611.36656v1 Announce Type: cross  Abstract: Experimental spintronics combines solid-state physics, thin-film deposition, nanofabrication, and spin-sensitive characterization. Sample fabrication and characterization rely on customized apparatus. Automated deposition and measurement systems exist, but each experimental run remains resource-intensive and time-consuming, so raising throughput by running more experiments scales these demands proportionally. We therefore pursue a lower-cost lever, the information gained per experiment, by targeting the planning and analysis stages and giving agents based on large language models access to three sources of context: the scientific literature, internal laboratory documentation, and fast, routine characterization instruments, each exposed through the Model Context Protocol. Two on-premise retrieval systems, lit-RAG and wiki-RAG, provide the literature and documentation context, including figures. On a 10,000-document physics corpus, embed
    
[^14]: 解析提供者曝光不公平性：基于广义熵指数的诊断框架

    Unpacking Provider Exposure Unfairness: A Diagnostic Framework Based on the Generalized Entropy Index

    [https://arxiv.org/abs/2611.36599](https://arxiv.org/abs/2611.36599)

    本文提出了一种基于广义熵指数（GEI）的诊断框架，利用其可调参数和精确分解特性，从曝光水平侧重和组间/组内两个维度对提供者曝光不公平性进行细粒度分析，突破了单一评分评估的局限。

    

    提供者曝光公平性对于健康的多利益相关方推荐生态系统至关重要。然而，现有的评估实践通常用单一分数来概括曝光不公平性，这使得具有不同曝光分布的方法显得同样公平。此类分数无法揭示当关注重点从曝光不足的提供者转向高曝光提供者时，方法排名是否保持稳定，也无法揭示剩余的不公平性主要存在于提供者组之间还是组内部。为解决这些局限性，我们提出了一个基于广义熵指数的诊断框架，这是一类源于福利经济学的不平等度量方法。其可调参数α可以在不同曝光水平之间转移关注重点，而其精确分解特性可以将总不公平性分离为组间成分和组内成分。所提出的框架通过四个诊断阶段来利用这些特性。配置阶段指定……

    arXiv:2611.36599v1 Announce Type: new  Abstract: Provider exposure fairness is essential to healthy multi-stakeholder recommender ecosystems. Yet existing evaluation practices often summarize exposure unfairness with a single score, making methods with different exposure distributions appear equally fair. Such scores cannot show whether method rankings remain stable as emphasis shifts from underexposed to highly exposed providers, or whether remaining unfairness lies mainly between or within provider groups. To address these limitations, we propose a diagnostic framework based on the \textbf{Generalized Entropy Index} (GEI), a family of inequality measures rooted in welfare economics. Its \textbf{tunable parameter}~$\alpha$ shifts emphasis across exposure levels, while its \textbf{exact decomposition} separates total unfairness into between-group and within-group components. The proposed framework leverages these properties through four diagnostic stages. \textbf{Configuration} specifi
    
[^15]: 晚期交互检索中姓名偏见审计的词元级诊断

    Token-Level Diagnostics for Name-Bias Audits in Late-Interaction Retrieval

    [https://arxiv.org/abs/2611.36486](https://arxiv.org/abs/2611.36486)

    提出词元贡献差异（TCD）诊断方法，将晚期交互检索中姓名替换引起的分数差异分解为带符号的查询词元项，发现功能词元的响应约为内容词元的1.44倍且该响应可通过组标签和字符特征预测。

    

    姓名替换审计用于测试当文档中一个人名被替换而其余内容保持不变时，检索分数是否发生变化。聚合分数只能显示这种响应的大小，却掩盖了其在查询中的分布情况。我们提出了词元贡献差异（Token Contribution Disparity, TCD），一种在晚期交互检索中将配对分数差异分解为带符号查询词元项的诊断方法。我们在已记录的输入格式下将其应用于ColBERTv2的投影嵌入，使用了涵盖33个职业、120个姓名对和14个模板的55,440次姓名替换。结果显示，功能词元的平均绝对响应是内容词元的1.44倍，但这一对比取决于查询的构成：相对于仅职业词元而言，该比率为1.14。另一组独立的扰动实验还显示，数字和虚构字符串编辑同样产生升高的比率。组标签和字符特征均能对功能词元响应实现正向的留出姓名预测，而未能隔离……

    arXiv:2611.36486v1 Announce Type: new  Abstract: Name-swap audits test whether retrieval scores change when a person's name changes while the rest of a document remains fixed. Aggregate scores show the size of that response but conceal its distribution across the query. We formulate token contribution disparity (TCD), a diagnostic that decomposes a paired score difference into signed query-token terms in late-interaction retrieval. We apply it to ColBERTv2's projected embeddings under a documented input format, using 55,440 name swaps across 33 professions, 120 name pairs and 14 templates. Function tokens show 1.44 times the mean absolute response of content tokens, but the contrast depends on query composition: relative to profession tokens alone, the ratio is 1.14. A separate perturbation panel also yields elevated ratios for numeral and invented-string edits. Group labels and character features both yield positive held-out-name prediction for function-token responses, without isolat
    
[^16]: WeightRec：利用LLM引导的权重编辑演化序列推荐系统

    WeightRec: Evolving Sequential Recommenders with LLM-Guided Weight Edits

    [https://arxiv.org/abs/2611.36398](https://arxiv.org/abs/2611.36398)

    提出WeightRec框架，利用LLM智能体检查模型参数和隐层表示，通过符号程序形式的直接权重编辑来持续更新序列推荐系统，避免了传统梯度微调的局限。

    

    随着新用户交互的到来、物品流行度的变化以及此前未见过的物品进入目录，序列推荐系统需要持续地进行适应。现有的更新方法通常依赖于基于梯度的微调或预定义的事后修正，而没有明确诊断哪些模型参数导致了性能下降。我们提出了WeightRec，这是一个由LLM引导的框架，通过直接权重编辑来更新已训练的序列推荐系统。WeightRec使LLM智能体能够检查模型参数、探测隐层表示并评估干预效果，从而识别有前景的参数级更新。每次更新都被表示为一个符号程序，该程序指定目标参数并根据反馈统计数据计算编辑值。为了减少对用于构建编辑的数据的过拟合，WeightRec在时间顺序上后续的交互数据上评估候选程序。被接受的程序形成编辑……（摘要原文在此处截断）

    arXiv:2611.36398v1 Announce Type: new  Abstract: Sequential recommenders require continual adaptation as new user interactions arrive, item popularity changes, and previously unseen items enter the catalog. Existing update methods typically rely on gradient-based fine-tuning or predefined post-hoc corrections, without explicitly diagnosing which model parameters contribute to performance degradation. We propose WeightRec, an LLM-guided framework that updates trained sequential recommenders through direct weight editing. WeightRec enables an LLM agent to inspect model parameters, probe hidden representations, and evaluate interventions to identify promising parameter-level updates. Each update is represented as a symbolic program that specifies the target parameters and computes edit values from feedback statistics. To reduce overfitting to the data used to construct edits, WeightRec evaluates candidate programs on chronologically subsequent interactions. Accepted programs form an edit 
    
[^17]: InfiniSearch：超越词汇匹配的LLM规模语料库检索

    InfiniSearch: Retrieval from LLM-Scale Corpora Beyond Lexical Matching

    [https://arxiv.org/abs/2611.36106](https://arxiv.org/abs/2611.36106)

    本文提出基于字节后缀数组的第一阶段检索器InfiniSearch，通过关键词扩展克服严格词汇匹配的局限并保持可扩展性，实现了对高达4.6T token的LLM规模语料库的高效检索。

    

    为了理解现代大型语言模型（LLM），我们需要能够探索其训练数据。泛化和数据归因研究的一个关键问题是，传统检索器无法扩展到LLM数据集的规模。字节后缀数组（BSA）提供了可扩展的快速检索，但存在严格的词汇n-gram匹配问题。我们提出了InfiniSearch，这是一种基于BSA的第一阶段检索器，通过关键词扩展解决了词汇匹配问题，同时保留了BSA的可扩展性。我们在一系列信息检索基准测试中，通过三阶段检索器设置验证了其性能，并通过一项针对4.6T token语料库的定性研究，展示了其支持LLM规模语料库研究的潜力。

    arXiv:2611.36106v1 Announce Type: new  Abstract: To understand modern Large Language Models (LLMs), we need to be able to explore their training data. A key problem for research on generalization and data attribution is that traditional retrievers do not scale to LLM dataset sizes. Byte Suffix Arrays (BSAs) offer fast retrieval that scales, but suffer from strict lexical n-gram matching. We introduce InfiniSearch a BSA-based first stage retriever that addresses the problem of lexical matching with keyword expansion, while preserving the scalability of BSAs. We validate its performance in a three-staged retriever setup on a range of information retrieval benchmarks, and we show its potential to support research on LLM-scale corpora in a qualitative study on a 4.6T token corpus.
    
[^18]: 超越事后理由：改进基于大语言模型的推荐中的推理式监督微调

    Beyond Post-hoc Rationales: Improving Reasoning SFT for LLM-based Recommendation

    [https://arxiv.org/abs/2611.36031](https://arxiv.org/abs/2611.36031)

    提出R$^2$-SFT框架，通过目标盲理由合成、基于SID困惑度且与推荐目标对齐的理由筛选，以及对目标SID的强化监督，解决了基于LLM的推荐中SFT阶段推理能力落后于直接预测的问题。

    

    配备语义ID的大语言模型通过将下一项预测构建为自回归的token生成，实现了基于LLM的生成式推荐。近期的系统开始在训练中引入思维链式的理由说明，但在监督微调阶段，其推理模式往往落后于直接预测。我们识别出三个原因：暴露目标信息的CoT合成会产生事后理由，使得学生模型在推理时难以复现；文本层面的CoT过滤标准不能很好地反映推荐质量；标准的SFT会因冗长的理由token而稀释对最终目标SID的监督。我们提出了R$^2$-SFT，一个面向推荐基础模型的推理增强SFT框架。R$^2$-SFT首先仅基于用户历史记录合成目标盲的理由说明，然后使用预热后的推荐模型作为SID困惑度评分器，在与推荐目标一致的准则下筛选理由，最后增加针对目标……（原文在此截断）

    arXiv:2611.36031v1 Announce Type: new  Abstract: Large language models equipped with Semantic IDs have enabled LLM-based generative recommendation by formulating next-item prediction as autoregressive token generation. Recent systems have begun to introduce CoT-style rationales into training, yet at the SFT stage their reasoning mode often lags behind direct prediction. We identify three causes: target-exposed CoT synthesis produces post-hoc rationales that are hard for the student to reproduce at inference; text-level CoT filters poorly reflect recommendation quality; and standard SFT dilutes supervision on the final target SID with long rationale tokens. We propose R$^2$-SFT, a reasoning-enhanced SFT framework for recommendation foundation models. R$^2$-SFT first synthesizes target-blind rationales from user history only, then uses a warm-up recommender as a SID-perplexity scorer to select rationales under a criterion aligned with the recommendation objective, and finally adds a targ
    
[^19]: CHiLLER：基于校准的人机协同简答题评分与有据反馈系统

    CHiLLER: Calibrated Human-in-the-Loop Short-Answer Grading with Grounded Feedback

    [https://arxiv.org/abs/2611.36012](https://arxiv.org/abs/2611.36012)

    CHiLLER是一个基于开放权重LLM的本地部署人机协同评分系统，通过校准置信度路由、可解释性归因和课程材料检索反馈，仅需人工审核16.1%的答案即可捕获75%的较大评分错误，兼顾了可靠性、透明度与隐私保护。

    

    大型语言模型（LLM）为自动化评分提供了有前景的能力，但其在教育评估中的应用引发了关于评分可靠性、透明度和学生数据隐私的担忧。我们提出了CHiLLER，一个基于开放权重LLM构建的本地部署、人机协同评分系统。该系统结合了基于校准置信度的路由机制（选择性地将不确定的预测转交给教师）以及基于梯度的词元归因和从课程材料中检索得到的有据反馈。教师可以检查预测结果、调整分数，并提供修正用于后续的模型适配。在180份留出的学生答案上进行评估，该系统仅将16.1%的答案路由至人工审核，同时捕获了75%的较大评分错误。通过在本地可部署架构中整合选择性评分、可解释性和有据反馈，CHiLLER为AI辅助评估提供了一种实用的方法……

    arXiv:2611.36012v1 Announce Type: new  Abstract: Large Language Models (LLMs) offer promising capabilities for automated grading, but their adoption in educational assessment raises concerns about grading reliability, transparency, and student data privacy. We present CHiLLER, an on-premise, human-in-the-loop grading system built on open-weight LLMs. The system combines calibrated confidence-based routing, which selectively defers uncertain predictions to teachers, with gradient-based token attribution and retrieval-grounded feedback from course materials. Teachers can inspect predictions, adjust grades, and provide corrections for subsequent model adaptation. Evaluated on 180 held-out student answers, the system routes only 16.1% of answers for human review while capturing 75% of large grading errors. By integrating selective grading, explainability, and source-grounded feedback in a locally deployable architecture, CHiLLER offers a practical approach to AI-assisted assessment that pr
    
[^20]: 面向智能体推荐系统的经验驱动在线学习

    Experience-Driven Online Learning for Agentic Recommender Systems

    [https://arxiv.org/abs/2611.36008](https://arxiv.org/abs/2611.36008)

    提出OEAR方法，将经验作为可复用的中间知识形式，使智能体推荐系统能够从部署后的交互中持续在线学习并不断改进。

    

    大语言模型催生了一代新型的智能体推荐系统，其中推荐过程可以被构建为一个交互式决策问题。然而，大多数现有方法要么从历史交互数据的离线训练中学习，要么通过奖励引导的优化进行学习，这使得模型难以在部署后从真实交互中持续学习。这一局限性在动态推荐环境中被进一步放大：不断演变的用户偏好和交互模式会产生丰富且结构化的反馈，而仅凭标量奖励代理难以忠实地捕捉这些反馈。这引出了一个根本性问题：如何将丰富的交互轨迹转化为可复用的知识，以实现持续改进？为了解决这一问题，我们提出了在线经验驱动的智能体推荐（OEAR），该方法引入经验作为一种中间形式的可复用知识，用以连接交互……（原文摘要在此处截断）

    arXiv:2611.36008v1 Announce Type: cross  Abstract: Large language models have enabled a new generation of agentic recommender systems, where recommendation can be formulated as an interactive decision-making process. However, most existing approaches learn either from offline training on historical interaction data or through reward-guided optimization, making it difficult to learn continually from post-deployment interactions. This limitation is amplified in dynamic recommendation environments, where evolving user preferences and interaction patterns generate rich and structured feedback that is difficult to faithfully capture with scalar reward proxies alone. This raises a fundamental question: how can rich interaction trajectories be transformed into reusable knowledge for continual improvement? To address this issue, we propose Online Experience-Driven Agentic Recommendation (OEAR), which introduces experience as an intermediate form of reusable knowledge that bridges interaction a
    
[^21]: 旧模型也能学新招：通过互补子空间扩展实现领域自适应

    You CAN Teach an Old Model New Tricks: Domain Adaptation via Complementary Subspace Expansion

    [https://arxiv.org/abs/2611.35672](https://arxiv.org/abs/2611.35672)

    CoSE 方法在冻结检索编码器旁附加互补子空间通道，实现领域自适应的同时保持通用检索性能和旧嵌入的兼容性，并可通过推理时权重灵活调节领域与通用的性能权衡。

    

    对已部署的检索编码器进行自适应调整可以提升领域质量，但同时会损害通用检索性能，并导致现有语料库嵌入不兼容。我们提出了互补子空间扩展，该方法保留冻结编码器的原始输出，并附加一个通过混合损失和独立检索损失训练的互补通道。推理时的混合权重可以控制领域与通用性能之间的权衡，其冻结端点能够完整保留所有旧有分数。在四个领域和三个随机种子的实验中，CoSE 仅训练 640 万参数，在等通道权重下，三个训练种子的所有通用基准均值保持在冻结模型 4.8 个百分点以内，而通过验证集选择的权重则使领域检索性能优于冻结模型。互补通道截断和部分分支技术提供了存储与编码成本方面的权衡选择。服务性能基准测试以及与双表替代方案的比较进一步刻画了该方法的特性。

    arXiv:2611.35672v1 Announce Type: cross  Abstract: Adapting a deployed retrieval encoder can improve domain quality while degrading general retrieval and making existing corpus embeddings incompatible. We introduce \textbf{Complementary Subspace Expansion (CoSE)}, which preserves the frozen encoder's output and appends a complementary channel trained with both blended and standalone retrieval losses. An inference-time blending weight controls the domain--general trade-off, with a frozen endpoint that preserves every legacy score. Across four domains and three seeds, CoSE trains $6.4$M parameters and keeps all reported general benchmark means across three training seeds within $4.8$ percentage points of Frozen at equal channel weighting, while validation-selected weights improve domain retrieval over Frozen. Complementary-channel truncation and partial branching provide storage and encoding-cost trade-offs. Serving benchmarks and comparisons with two-table alternatives characterize the 
    
[^22]: 我们应该如何对多约束视频搜索进行重排？整体查询判断、帧及其成本

    How Should We Rerank Multi-Constraint Video Search? Whole-Query Judgments, Frames, and Their Cost

    [https://arxiv.org/abs/2611.35666](https://arxiv.org/abs/2611.35666)

    该论文通过构建722个含静态视觉约束的查询数据集发现，将查询拆分为逐约束搜索无助于多约束视频重排，而读取整个查询的大语言模型判断和2B交叉编码器重排器均显著优于逐约束评分方法。

    

    arXiv:2611.35666v1 公告类型：cross 摘要：视频搜索通常依据视觉-语言模型在查询到来之前生成的简短描述对视频进行排序，而这种描述可能会遗漏区分完全匹配与近似匹配的关键信息。本文研究了将查询拆分是否有助于搜索，或者系统是否需要更丰富的证据。研究者在8,603个视频上构建了722个由大语言模型撰写、经人工校验的查询，包含静态视觉约束和难以区分的近似负例，并对两种方案进行了测试。结果表明，拆分查询对搜索没有帮助：逐约束搜索不敌整体查询搜索；在其顶部描述上，对整个查询进行一次大语言模型判断比逐约束评分高出约0.10 nDCG@10，而两者在帧上的表现相当。三个2B交叉编码器中表现最好的一个（同样读取整个查询）恢复了大语言模型相对于整体查询搜索增益的大约四分之三，并且优于逐约束评分方法。更丰富的视觉证据...

    arXiv:2611.35666v1 Announce Type: cross  Abstract: Video search often ranks videos by a short description that a vision-language model writes before any query arrives, and that description can omit what separates a full match from a near miss. This paper investigates whether splitting the query helps, or whether the system needs richer evidence. We build 722 LLM-written, human-checked queries over 8,603 videos, with static visual constraints and hard-negative near misses, and test both options. The results show that splitting does not help search: per-constraint search loses to one whole-query search; on its top descriptions one LLM judgment of the whole query outperforms our per-constraint grading by about 0.10 nDCG@10, while the two perform comparably on frames. The best-performing of three 2B cross-encoders, which also read the whole query, recovers about three quarters of the LLM's gain over whole-query search and outperforms our per-constraint grading. Richer visual evidence does 
    
[^23]: 当流行度失效时：基于公平约束学习的公平且均衡的长尾推荐

    When Popularity Fails: Fair and Equitable Long-Tail Recommendation with Fairness-Constrained Learning

    [https://arxiv.org/abs/2611.35573](https://arxiv.org/abs/2611.35573)

    该论文提出FA-BUHS框架，将公平性约束直接融入用户历史合成过程，在偏差表示形成之前进行干预，从而在长尾曝光与群体代表性之间取得平衡，实现公平且均衡的长尾推荐。

    

    推荐系统在现代数字平台中扮演着关键角色，但往往表现出强烈的流行度偏差，即一小部分高度流行的物品主导了用户的曝光机会，而大多数物品则长期处于曝光不足的状态。这种不平衡限制了内容的多样性，并引发了公平性方面的担忧，因为来自少数创作者或小众社区的物品常常落入长尾之中。现有的长尾推荐方法与公平感知方法通常是相互独立开发的，并且只在从有偏的交互日志中学到表示之后才对偏差进行处理。我们提出了公平感知的有偏用户历史合成框架（Fairness-Aware Biased User History Synthesis, FA-BUHS），该框架将公平性约束直接整合到用户历史合成过程中，在有偏表示形成之前就进行干预。我们的公平约束采样策略能够生成在长尾曝光与人口群体代表性之间取得平衡的合成交互历史，从而使模型……（原文摘要在此处截断）

    arXiv:2611.35573v1 Announce Type: new  Abstract: Recommendation systems play a critical role in modern digital platforms but often exhibit strong popularity bias, where a small subset of highly popular items dominates user exposure while the majority remain underrepresented. This imbalance limits content diversity and raises fairness concerns, as items from minority creators or niche communities frequently fall in the long tail. Existing long-tail and fairness-aware methods are typically developed independently and address bias only after representations have been learned from skewed interaction logs. We propose Fairness-Aware Biased User History Synthesis (FA-BUHS), a framework that integrates fairness constraints directly into the user history synthesis process, intervening before biased representations can form. Our fairness-constrained sampling strategy generates synthetic interaction histories that balance long-tail exposure with demographic group representation, enabling the mode
    
[^24]: 从视觉相似到精确匹配：面向电商多模态搜索中VLM排序的商品与用户交互联合挖掘

    From Visual Similarity to Exact Match: Joint Mining of Product and User Interactions for VLM Ranking in E-commerce Multimodal Search

    [https://arxiv.org/abs/2611.35508](https://arxiv.org/abs/2611.35508)

    该论文提出三阶段框架，通过联合挖掘商品内容与用户搜索筛选等交互行为来推断行为感知的商品属性，并以属性级兼容性证据实现电商多模态搜索中从视觉相似到精确匹配的重排序。

    

    基于图像的商品搜索往往检索出视觉相似但在关键规格上不同的商品。现有方法通常优化视觉相似性或基于预定义属性进行推理，却很少学习商品特定的、由行为信息引导的表征来用于查询理解与排序。我们将决策相关的属性表示为符合模式规范的键以及目录支持的值，并通过行为信号进行选取。查询与商品在这些属性上的一致性为精确匹配重排提供了因子级别的兼容性证据。我们提出了一个三阶段框架。首先，离线教师模型利用商品内容以及来自历史搜索和筛选交互的特权证据来训练一个仅使用内容的学生模型，使其在服务阶段无需交互特征即可推断出由行为信息引导的属性。这些属性会与多个目录来源进行校验以进行兼容性打分。其次，一个检索增强的多模……（摘要原文在此处截断）

    arXiv:2611.35508v1 Announce Type: cross  Abstract: Image-based product search often retrieves visually similar items that differ in identity-critical specifications. Existing methods optimize visual similarity or reason over predefined attributes, but rarely learn item-specific, behavior-informed representations for query interpretation and ranking. We represent decision-relevant attributes as schema-valid keys and catalog-supported values selected using behavioral signals. Query-product agreement on these attributes provides factor-level compatibility evidence for exact-match reranking. We propose a three-stage framework. First, an offline teacher uses product content and privileged evidence from historical search and filtering interactions to train a content-only student, which infers behavior-informed attributes without interaction features at serving time. These attributes are validated against multiple catalog sources for compatibility scoring. Second, a retrieval-augmented multim
    
[^25]: FINDER：研究并修复测试时学习在深度研究智能体中究竟改变了什么

    FINDER: Studying and Repairing What Test-Time Learning Changes in Deep-Research Agents

    [https://arxiv.org/abs/2611.35455](https://arxiv.org/abs/2611.35455)

    该论文通过过程级分析发现，通用测试时学习虽能提升深度研究智能体的准确率，却无法可靠修复其主导失败模式，揭示了“经验覆盖了失败类别并不等于真正改变行为”的关键错配。

    

    测试时学习（TTL）使冻结的语言模型智能体在部署后仍能持续改进，其方式是将自身经验转化为可从上下文中读取的自然语言经验教训。然而，其准确率的提升并不能揭示所学经验究竟改变了什么；对于深度研究任务而言，这一问题仍未得到充分探索——在深度研究中，智能体必须反复搜索、验证证据，并决定何时作答。我们在BrowseComp-Plus上开展了一项过程层面的研究：为来自三个冻结骨干模型的每条错误轨迹分配一个主要失败类别，并用同一类别体系对两种代表性TTL方法所学经验的行为目标进行分类。研究发现，失败模式是集中的，但具有模型特异性。通用型TTL虽然提升了准确率，却无法可靠地修复主导的失败类别，即便所学到的经验内容已经涵盖了这些类别。这种“覆盖-结果”的不匹配表明，在经验中点名某种失败并不足以真正改变……

    arXiv:2611.35455v1 Announce Type: new  Abstract: Test-time learning (TTL) lets a frozen language-model agent keep improving after deployment by turning its own experience into natural-language lessons read from its context. Its accuracy gains, however, do not reveal what the learned experience changes; this question remains under-explored for deep research, where an agent must repeatedly search, verify evidence, and decide when to answer. We present a process-level study on BrowseComp-Plus: we assign every incorrect trajectory from three frozen backbones a primary failure family and use the same families to classify the behavioral targets of experience learned by two representative TTL methods. Failures are concentrated but model-specific. General-purpose TTL raises accuracy without reliably repairing the dominant families, even though the learned artifacts already cover those families. This coverage-outcome mismatch shows that naming a failure in experience is not sufficient to change
    
[^26]: DuoFormer：面向工业级多任务推荐的并行共享与任务特定建模

    DuoFormer: Parallel Shared and Task-Specific Modeling for Industrial Multi-Task Recommendation

    [https://arxiv.org/abs/2611.35395](https://arxiv.org/abs/2611.35395)

    提出DuoFormer双通道并行架构，使细粒度任务特定建模与共享特征建模同时进行，突破了传统顺序扩展范式中任务建模容量受限的瓶颈，提升了工业级多任务推荐的性能。

    

    大规模Web平台使用多任务推荐系统来建模多样化的用户反馈和业务目标，这类系统通过扩展模型容量已取得了显著的性能提升。然而，现有的扩展方法通常遵循一种顺序范式，即先将输入特征编码为共享表示，然后再引入任务特定建模，且模型扩展主要集中于扩大共享编码器的容量。因此，即使共享容量不断增长，早期的特征交互仍然与任务无关。此外，这些方法依赖粗粒度的任务建模和任务不变的特征表示，限制了模型扩展时任务特定建模容量的增长。为了解决这些局限性，我们提出了DuoFormer，这是一种用于扩展多任务推荐的双通道架构，通过并行范式实现细粒度任务建模与共享特征建模同时进行（摘要在此处截断）。

    arXiv:2611.35395v1 Announce Type: new  Abstract: Large-scale Web platforms model diverse user feedback and business objectives using multi-task recommender systems, which have achieved substantial performance gains by scaling model capacity. However, existing scaling approaches typically follow a sequential paradigm where input features are first encoded into shared representations before task-specific modeling is introduced, with model scaling largely concentrated on expanding the shared encoder's capacity. Early feature interactions therefore remain task-agnostic even as shared capacity grows. Furthermore, these approaches rely on coarse-grained task modeling and task-invariant feature representations, constraining the growth of task-specific modeling capacity as models scale. To address these limitations, we introduce DuoFormer, a dual-channel architecture for scaling multi-task recommendation through a parallel paradigm where fine-grained task modeling proceeds alongside shared fea
    
[^27]: UniCoRn：统一压缩与重排序的基准测试

    UniCoRn: A Benchmark for Unified Compression and Reranking

    [https://arxiv.org/abs/2611.35302](https://arxiv.org/abs/2611.35302)

    该论文提出了UniCoRn——首个采用单元测试、集成测试和系统测试三层架构来统一评估检索增强生成中上下文压缩与重排序方法的基准，并引入了答案关键证据保留和重排序-剪枝对齐两项新指标。

    

    重排序和上下文压缩是检索增强生成中识别相关文档上下文的两种互补策略。尽管近期出现了一些结合两者的方法，但针对它们的联合评估仍然有限。现有基准测试仅在干净的检索环境中衡量最终任务的准确性，很少能揭示方法失败的原因以及压缩如何与重排序相互作用。我们提出了UniCoRn，一个用于统一评估压缩与重排序的三层基准测试。第一层是单元测试，在受控的、无检索的设置下隔离压缩的失败模式；第二层是集成测试，在覆盖17个数据集、10个领域和5种语言的固定检索池上评估重排序与压缩；最后一层是系统测试，在具有动态检索能力的搜索代理中衡量系统的鲁棒性。此外，我们还引入了用于衡量答案关键证据保留程度以及重排序与剪枝一致性的新指标。

    arXiv:2611.35302v1 Announce Type: cross  Abstract: Reranking and context compression are complementary strategies for identifying relevant document context in retrieval-augmented generation. Despite recent methods that combine both, their joint evaluation remains limited. Existing benchmarks measure end-task accuracy in clean retrieval settings, revealing little about why methods fail or how compression interacts with reranking. We introduce UniCoRn, a three-tier benchmark for unified evaluation of compression and reranking. The first tier, unit testing, isolates compression failure modes under controlled, retrieval-free settings. The second-tier, integration testing, evaluates reranking and compression over a fixed retrieval pool spanning 17 datasets, 10 domains, and 5 languages. The final, system testing, measures robustness inside search agents with dynamic retrieval. Further, we introduce metrics for preservation of answer-critical evidence and reranking-pruning alignment. We evalu
    
[^28]: Granite 视觉嵌入模型 R2

    Granite Embedding Vision R2

    [https://arxiv.org/abs/2611.35217](https://arxiv.org/abs/2611.35217)

    该论文提出 7.48 亿参数的多语言视觉嵌入模型 granite-embedding-748m-vision-r2，无需 OCR 即可直接用文本查询检索文档页面图像，在单次前向传播中同时输出单向量与多向量嵌入，以更快的速度和更少的向量存储占据企业级视觉文档检索的速度-质量帕累托前沿。

    

    我们推出了 granite-embedding-748m-vision-r2，这是一个拥有 7.48 亿参数的多语言嵌入模型，使视觉文档检索在企业级规模上切实可行。它无需 OCR 或版面分析，即可直接根据文本查询检索页面图像，并在一次前向传播中同时生成用于快速搜索单向量嵌入和用于精确后期交互的紧凑多向量嵌入。在八个视觉文档检索基准测试中，其平均 nDCG 达到 0.721，同时在单块 NVIDIA H200 GPU 上每秒可编码约 35 页，速度超过我们评估中的全部 20 个对比模型，使其位于速度-质量的帕累托前沿。在所有小于 10 亿参数的评估模型中，唯一检索质量更高的模型运行速度只有它的一半，且每页需存储约 1,500 个向量，而我们的模型仅需约 600 个。此外，该模型在多语言文本检索上的表现与纯文本模型 granite-embedding-311m-multilingual-r2 相当，并能够查询已构建的现有文本索引。

    arXiv:2611.35217v1 Announce Type: new  Abstract: We introduce granite-embedding-748m-vision-r2, a 748M-parameter multilingual embedding model that makes visual document retrieval practical at enterprise scale. It retrieves page images directly from text queries without OCR or layout analysis, producing both single-vector embeddings for fast search and compact multi-vector embeddings for accurate late interaction in one forward pass. Across eight visual document retrieval benchmarks, it averages 0.721 nDCG while encoding about 35 pages per second on one NVIDIA H200 GPU- faster than all 20 comparison models in our evaluation, placing it on the speed-quality Pareto front. The only evaluated model under 1B parameters with higher retrieval quality runs at half its speed and stores roughly 1,500 vectors per page, compared with about 600 for ours. The model also matches the text-only granite-embedding-311m-multilingual-r2 on multilingual text retrieval and can query existing text indexes buil
    
[^29]: MoSAIC-X：基于求解器校准优先级搜索的GPU上分块神经网络内核架构感知调度

    MoSAIC-X: Architecture-Aware Scheduling of Tiled Neural-Network Kernels on GPUs via Solver-Calibrated Priority Search

    [https://arxiv.org/abs/2611.35215](https://arxiv.org/abs/2611.35215)

    MoSAIC-X通过将调度优先级表示为五个DAG结构特征的线性组合，并以CP-SAT求解器的最优解为校准参考进行分阶段随机搜索，为GPU上分块神经网络内核调度学习到兼顾架构约束、紧凑且可解释的启发式规则。

    

    GPU加速的神经网络训练将计算分解为分块的矩阵运算，这些运算构成了包含数千个相互依赖内核的大型任务有向无环图（DAG）。有效调度这些DAG需要在任务优先级与GPU内存层次结构约束之间取得平衡；然而，经典启发式方法使用忽略硬件架构的固定规则，精确求解器无法扩展到大规模场景，而神经调度器则牺牲了可解释性。本文提出了MoSAIC-X，一个通过与精确求解器的解进行校准来学习紧凑且可解释的调度启发式方法的框架。MoSAIC-X将调度优先级表示为五个结构性DAG特征（向上秩、深度、扇出、入度和通信开销）的线性组合，并使用分阶段随机搜索来寻找最小化总完工时间的权重，其中CP-SAT约束求解器提供最优总完工时间作为校准参考。在PolyBench和MachSuite内核以及合成图族上……（原文摘要至此截断）

    arXiv:2611.35215v1 Announce Type: cross  Abstract: GPU-accelerated neural network training decomposes computation into tiled matrix operations that form large task DAGs with thousands of interdependent kernels. Scheduling these DAGs effectively requires balancing task priorities with GPU memory hierarchy constraints; yet classical heuristics use fixed rules that ignore architecture, exact solvers cannot scale, and neural schedulers sacrifice interpretability. This paper presents MoSAIC-X, a framework that learns compact, interpretable scheduling heuristics by calibrating against exact solver solutions. MoSAIC-X represents scheduling priority as a linear combination of five structural DAG features (upward rank, depth, fanout, indegree, and communication cost) and uses a staged stochastic search to find weights that minimize makespan, with the CP-SAT constraint solver providing optimal makespans as calibration references. Across PolyBench and MachSuite kernels, synthetic graph families, 
    
[^30]: 使用大语言模型评估现有技术检索：语言复杂性与基准测试挑战

    Evaluating Prior Art Search with Large Language Models: Linguistic Complexity and Benchmark Challenges

    [https://arxiv.org/abs/2611.35201](https://arxiv.org/abs/2611.35201)

    本文通过对USPTO可解释AI挑战赛和MoZIP多语言基准两个案例的分析，指出专利检索中大语言模型的性能提升往往源于基准数据集构建方式的选择，而非检索能力的真正提升。

    

    arXiv:2611.35201v1 公告类型：交叉 摘要：大语言模型（LLM）的最新进展重新激发了将人工智能（AI）应用于现有技术检索及其他专利信息检索任务的兴趣。尽管这些模型在众多自然语言处理（NLP）基准测试中表现出令人瞩目的性能，但它们在专利领域的有效性仍然与测试所用评估数据集的设计和假设密切相关。本文认为，专利检索中报告的性能提升往往反映了基准测试构建方式的选择，而非检索能力或对专利专业人员实用性的真正改进。我们通过两个案例研究来探讨这一问题：美国专利商标局（USPTO）面向专利专业人员的可解释人工智能Kaggle挑战赛，以及面向知识产权的MoZIP多语言基准测试。我们对USPTO挑战赛的调查表明，通过利用查询中的弱点即可获得极高的分数……

    arXiv:2611.35201v1 Announce Type: cross  Abstract: Recent advances in large language models (LLMs) have renewed interest in applying artificial intelligence (AI) to prior art search and other patent information retrieval tasks. While these models demonstrate impressive performance across many natural language processing (NLP) benchmarks, their effectiveness in the patent domain remains closely tied to the design and assumptions of the evaluation datasets on which they are tested. This paper argues that reported performance gains in patent retrieval often reflect benchmark construction choices rather than genuine improvements in retrieval capability or usefulness for patent professionals. We examine this issue through two case studies: the USPTO Explainable AI for Patent Professionals Kaggle challenge and the MoZIP multilingual benchmark for intellectual property. Our investigation of the USPTO challenge shows that extremely high scores can be achieved by exploiting weaknesses in query 
    
[^31]: 决策模型作为重排序器：以极低成本媲美商业重排序API

    Decision Models as Rerankers: Matching Commercial Rerank APIs at a Fraction of the Cost

    [https://arxiv.org/abs/2611.35121](https://arxiv.org/abs/2611.35121)

    该论文提出用廉价的决策模型（如Perplexity Decider）来替代商业重排序API进行搜索结果重排序，在仅为后者20%至45%的成本下实现了相当的重排序效果。

    

    聊天机器人和AI智能体通常从搜索结果排在最前面的少数段落中寻找答案，因此搜索结果的排序决定了它们能使用哪些内容，而重排序器正是负责设定这一顺序。决策模型是为单一类型任务构建的AI模型：给定一个关于某些输入的问题，它们回答是或否、从多个选项中做出选择或给出一个分数，并为每个答案提供相应的概率。由于它们不生成文本，因此速度快、成本低，通常每百万输入token仅需0.01至0.10美元，这使它们非常适合用于重排序任务。本文测试了两种变体：对每个段落提出一个是/否问题，或对每个查询提出一个多选题（候选段落作为选项）。研究在来自四个基准测试的35个测试集上，将基于12家厂商的19个决策模型构建的22种此类配置与9个专用重排序器进行了比较。表现最好的决策模型Perplexity Decider v1.2和v1.3取得了与所测试的最佳商业重排序器相当的效果，而成本仅为后者的20%至45%。

    arXiv:2611.35121v1 Announce Type: cross  Abstract: Chatbots and AI agents often answer from the few passages that a search puts on top, so the order of the search results decides what they can use. Rerankers set this order. Decision models are AI models built for one type of task: given a question about some input, they answer yes or no, pick one of several options or give a score, with a probability for each answer. Because they write no text, they are fast and cheap, typically \$0.01 to \$0.10 per million input tokens. This makes them suitable for reranking. This paper tests two variants, one yes/no question per passage or one multiple-choice question per query with the candidates as options. It compares 22 such setups, built on 19 decision models from 12 vendors, with nine dedicated rerankers on 35 test sets from four benchmarks. The best decision models, Perplexity Decider v1.2 and v1.3, score as well as the best commercial rerankers tested, at 20 to 45% of their cost. Averaged ove
    
[^32]: 智能体瀑布：一种意图驱动的信息发现框架，在注意力经济中重新夺回用户控制权

    Agentic Waterfall: An Intent-Driven Information Discovery Framework for Reclaiming User Control in the Attention Economy

    [https://arxiv.org/abs/2611.34407](https://arxiv.org/abs/2611.34407)

    该论文提出"Agentic Waterfall"新框架，让用户主动引导个性化信息发现，由语言模型控制器维护持久用户状态并协调检索、排序与状态更新，同时贡献了配套数据集与基于回放的评估协议，在传统推荐基准上保持竞争力的同时将控制权还给用户。

    

    我们形式化了"Agentic Waterfall Feed"（智能体瀑布信息流）这一新的个性化信息发现问题：在该问题中，用户主动引导推荐，而系统则根据从显式请求和浏览行为中推断出的不断演变的需求进行自适应调整。我们提出Agentic Waterfall框架来解决这一问题，该框架由语言模型控制器维护持久化的用户状态，并协调内容检索、排序和状态更新。为了在该任务上评估各系统，我们贡献了Agentic Waterfall数据集和一种基于回放的评估协议。该数据集将真实内容元数据与模拟交互历史相结合；该协议则在共享历史条件下比较各系统，使用相关性评分以及对推荐在多大程度上满足用户当前目标和约束的盲评判断。在五个公开基准的传统推荐任务上，Agentic Waterfall与强基线相比仍保持竞争力。在Agentic Waterfall数据集上……（摘要原文在此处截断）

    arXiv:2611.34407v1 Announce Type: new  Abstract: We formalize Agentic Waterfall Feed, a new problem of personalized information discovery in which users actively direct recommendations and the system adapts to evolving needs inferred from both explicit requests and browsing behavior. We address this problem with the Agentic Waterfall framework, whose language-model controller maintains persistent user state and coordinates content retrieval, ranking, and state updates. To evaluate systems on this task, we contribute the Agentic Waterfall Dataset and a replay-based evaluation protocol. The dataset combines real content metadata with simulated interaction histories. The protocol compares systems under shared histories using relevance scores and blind judgments of how well recommendations satisfy current user goals and constraints. Agentic Waterfall remains competitive with strong baselines on conventional recommendation tasks across five public benchmarks. On the Agentic Waterfall Datase
    
[^33]: STUN-Bench：用于评估共享工具经验的真正未见工具基准

    STUN-Bench: Truly Unseen Tools for Evaluating Shared Tool Experience

    [https://arxiv.org/abs/2611.30034](https://arxiv.org/abs/2611.30034)

    该论文提出STUN-Bench基准，构建了经验池中完全不包含172个保留工具任何信息的数据分割，并揭示了共享经验会挤占工具描述排名、导致真正未见的工具从候选列表中消失的“拥挤”问题。

    

    工具路由器为每个请求检索少量候选工具，并让语言模型进行选择。跨组织共享经验的方法会将关于每个工具的历史请求添加到路由器检索的内容中。StableToolBench 将其中某些测试组称为对“未见”工具的测试，然而检索器和经验共享方法从中学习的 ToolBench 指令池，却包含了这两个单工具测试组中的每一个测试查询，并标记了其中所有的黄金工具。我们发布了 STUN-Bench（StableToolBench, Truly UNseen），这是一个新的数据分割，其经验池中不存在任何标记或命名172个保留工具的条目。这里的“未见”指的是在共享经验和检索器训练数据中缺失，而非在预训练数据中缺失。在该分割数据集上，我们发现了“拥挤”现象：从五个模拟客户端汇集的经验被添加到工具描述索引后，其排名超过了没有任何客户端使用过的工具的描述，导致这些工具经常从候选列表中被淘汰。在 Jina-v2 检索器下……

    arXiv:2611.30034v1 Announce Type: cross  Abstract: A tool router retrieves a few candidate tools per request and lets a language model choose. Methods that share experience across organizations add past requests about each tool to what the router retrieves. StableToolBench calls some of its test groups tests on "unseen" tools, yet the ToolBench instruction pool, which retrievers and experience-sharing methods learn from, contains every test query and labels every gold tool of the two single-tool groups among them. We release STUN-Bench (StableToolBench, Truly UNseen), a split whose experience pool has no item that labels or names 172 held-out tools. Unseen here means absent from shared experience and retriever training data, not from pretraining. On the split we find crowding: experience pooled from five simulated clients, added to an index of tool descriptions, outranks the descriptions of tools no client has used, which then often drop out of the candidate list. Under the Jina-v2 ret
    
[^34]: 用于组合图像检索的因子化多模态大语言模型嵌入

    Factorized MLLM Embeddings for Composed Image Retrieval

    [https://arxiv.org/abs/2611.05193](https://arxiv.org/abs/2611.05193)

    提出FactEmbed方法，通过因子化潜在变量和中间目标想象目标将组合查询理解与判别性嵌入构建解耦，从而更充分地利用MLLM的组合理解能力以提升组合图像检索性能。

    

    组合图像检索旨在根据参考图像和修改文本检索目标图像。尽管近期利用多模态大语言模型（MLLM）的方法已取得显著进展，我们认为MLLM的组合理解能力仍未得到充分利用。这源于现有方法仅通过对比监督将组合查询直接映射到检索嵌入中，而未显式解析预期的视觉修改。在本工作中，我们提出了因子化MLLM嵌入，该方法将组合查询理解与判别性嵌入的构建解耦开来。FactEmbed不是在没有内部推理的情况下直接将组合查询投影为单一嵌入，而是采用一组因子化的潜在变量，通过中间目标想象目标来模拟预期的视觉修改。该过程促使这些潜在变量落地到目标（摘要在此处截断）……

    arXiv:2611.05193v2 Announce Type: replace-cross  Abstract: Composed Image Retrieval (CIR) aims to retrieve a target image given a reference image and a modification text. Although recent approaches leveraging Multimodal Large Language Models (MLLMs) have shown significant progress, we argue that the MLLM's compositional understanding remains underutilized. This stems from directly mapping composed queries into a retrieval embedding via contrastive supervision alone, without explicitly resolving the intended visual modifications. In this work, we introduce Factorized MLLM Embeddings (FactEmbed), which decouples compositional query comprehension from building discriminative embeddings. Rather than directly projecting the composed query into a single embedding without internal reasoning, FactEmbed employs a set of factorized latents that simulate the intended visual modifications via an intermediate target imagination objective. This process encourages the latents to ground into target se
    
[^35]: GARRET：面向视觉文档区域检索的生成式反馈

    GARRET: Generative Feedback for Region Retrieval in Visual Documents

    [https://arxiv.org/abs/2610.27829](https://arxiv.org/abs/2610.27829)

    GARRET通过可微的生成式反馈，仅利用（页面、问题、答案）三元组即可训练出视觉文档的区域级检索器，无需昂贵的区域标注。

    

    在视觉内容丰富的文档上进行多模态检索增强生成，需要比整页更细粒度的证据。现有的视觉检索器通常索引或返回完整页面，而训练区域级检索器往往需要代价高昂的查询-区域标注或带有噪声的模型生成标签。我们提出GARRET，一个通过可微生成式反馈、从（页面、问题、答案）三元组训练的区域检索框架。一个共享的上下文保持检索器生成页面和区域的多向量表示。在训练过程中，其检索得分定义了候选区域裁剪图块上的软路由分布。一个辅助视觉语言模型分别关注每个图块，利用路由权重聚合图块特定的上下文，并在下一词预测目标下先预测问题再预测答案。通过路由分布回传的梯度为查询条件分配信用（摘要在此处被截断）。

    arXiv:2610.27829v1 Announce Type: cross  Abstract: Multimodal retrieval-augmented generation over visually rich documents requires evidence at a finer granularity than entire pages. Existing visual retrievers typically index or return full pages, whereas training region-level retrievers often requires costly query-to-region annotations or noisy model-generated labels. We introduce GARRET, a region-retrieval framework trained from (page, question, answer) triplets through differentiable generative feedback. A shared context-preserving retriever produces page and region multi-vector representations. During training, their retrieval scores define a soft routing distribution over candidate region crops. An auxiliary vision-language model attends to each crop separately, aggregates crop-specific contexts using the routing weights, and predicts the question followed by the answer under a next-token prediction objective. Gradients through the routing distribution assign query-conditioned cred
    
[^36]: 检查点还不够：CoSLR——一个用于系统性文献综述的人机协作系统中的信任校准

    Checkpoints Are Not Enough: Trust Calibration in CoSLR, a Human-AI System for Systematic Literature Reviews

    [https://arxiv.org/abs/2609.22248](https://arxiv.org/abs/2609.22248)

    该论文提出了CoSLR——一个结合大型语言模型与检索增强生成的多智能体人机协作系统，通过在系统性文献综述流程中设置强制性人工检查点来校准用户对AI生成内容的信任，防止未经核实的AI综合内容以系统性综述的可信度进入学术记录。

    

    系统性文献综述（SLR）对于循证研究至关重要，但仍然非常耗时，需要研究人员在规划、筛选、分析和报告等各个阶段管理大量出版物。大型语言模型（LLM）如今能够生成流畅、结构良好的综述文本，这使得人们难以区分经过研究人员验证的综合内容与仅仅看起来权威的综合内容。这带来了未经核实的AI生成综合内容以系统性综述的可信度进入学术记录的风险。我们提出了CoSLR，这是一个人类与AI协作的多智能体系统，通过使用大型语言模型和检索增强生成（RAG）的模块化三阶段流程来支持SLR工作流程，并在生成输出与其被接受之间的路径上设置了明确的、强制性的检查点。在一项有63名参与者参与的基于调查的研究中，该系统被……

    arXiv:2609.22248v1 Announce Type: new  Abstract: Systematic Literature Reviews (SLRs) are essential for evidence-based research but remain time-consuming, requiring researchers to manage large volumes of publications across planning, screening, analysis, and reporting. Large language models (LLMs) can now produce fluent, well-structured review text, which makes it difficult to distinguish synthesis that was verified by a researcher from synthesis that merely appears authoritative. This raises the risk that unverified AI-generated synthesis enters the scholarly record carrying the credibility of a systematic review. We present CoSLR, a Human-AI collaborative multi-agent system that supports the SLR workflow through a modular three-phase pipeline using large language models and Retrieval-Augmented Generation (RAG), and that places explicit, mandatory human checkpoints on the path between generated output and its acceptance. In a survey-based study with 63 participants, the system was rec
    
[^37]: 基于层次化大语言模型与RAG抽象的原始遥测数据语义层自动归纳

    Semantic Layer Induction from Raw Telemetry via Hierarchical LLM and RAG Abstraction

    [https://arxiv.org/abs/2609.19615](https://arxiv.org/abs/2609.19615)

    提出了一种端到端框架，通过层次化LLM推理与两阶段语义抽象流水线，从嘈杂的原始遥测日志中全自动构建业务语义层，免除了人工解析和脆弱映射维护的负担。

    

    现代应用程序会产生海量的原始遥测数据，但如何将这些嘈杂、异构的事件流转化为可操作的商业洞察仍然是一个根本性挑战。数据工程师和分析师需要耗费大量精力来协调语义差异、手工编写解析逻辑，并维护原始数据与业务KPI之间脆弱的映射关系。本文提出了一个端到端框架，能够从应用程序原始日志中全自动地构建业务语义层。我们的方法引入了两阶段语义抽象：第一阶段，通过结合领域特定行业知识增强的大语言模型推理来识别高层业务特征；第二阶段，通过包含数据精炼、混合检索、多阶段过滤、语义聚类和规范命名的结构化流水线来推导细粒度业务节点。在生产规模遥测数据上的评估表明（摘要至此截断）

    arXiv:2609.19615v1 Announce Type: cross  Abstract: Modern applications generate massive volumes of raw telemetry data, but translating those noisy, heterogeneous event streams into actionable business insights remains a fundamental challenge. Data engineers and analysts expend substantial effort reconciling semantic discrepancies, hand-crafting parsing logics, and maintaining fragile mappings between raw data and business KPIs. In this paper, we present an end-to-end framework that fully automates the construction of a business semantic layer from application raw logs. Our approach introduces a two-stage semantic abstraction: first, high-level business features are identified via LLM inference augmented with domain-specific industry knowledge; second, fine-grained business nodes are derived through a structured pipeline comprising data refinement, hybrid retrieval, multi-stage filtering, semantic clustering, and canonical naming. Evaluation on production-scale telemetry demonstrates th
    
[^38]: VikingRAG：面向结构化文档的准确且令牌高效的检索增强生成

    VikingRAG: Accurate and Token-efficient Retrieval-augmented Generation over Structured Documents

    [https://arxiv.org/abs/2609.11390](https://arxiv.org/abs/2609.11390)

    VikingRAG通过将代理式多轮检索轨迹物化为可复用的经验边，并引入自适应升级策略在证据充分时采用单轮经验增强检索，在保持高准确率的同时大幅降低了结构化文档检索增强生成的令牌成本。

    

    最先进的检索增强生成（RAG）方法利用文档结构来获取充分的证据，但往往会产生高昂的令牌成本。为了在不损害高RAG准确性的前提下减少结构上下文令牌，我们提出了VikingRAG，一个目录感知的语义数据管理系统，它紧密集成语义与结构访问，以支持结构上下文高效、证据缺口驱动的多轮检索。为了进一步降低多轮交互的令牌开销，我们将代理式多轮检索轨迹物化为经验边，并对相似查询复用这些边，避免重复的多轮探索。此外，为了在无需代理式多轮检索时减少令牌成本，我们引入了一种自适应升级策略，当证据充分时从单轮经验增强检索中直接回答，仅在必要时才调用代理式多轮检索。

    arXiv:2609.11390v1 Announce Type: cross  Abstract: State-of-the-art retrieval-augmented generation (RAG) methods exploit document structures to acquire sufficient evidence, but often incur substantial token costs. To reduce structural-context tokens without compromising high RAG accuracy, we present {\sf VikingRAG}, a directory-aware semantic data management system that tightly integrates semantic and structural access to support structural-context-efficient, evidence-gap-driven multi-round retrieval. To further reduce token overhead of multi-round interaction, we materialize agentic multi-round retrieval traces as experience edges, and reuse these edges for similar queries, avoiding repeated multi-round exploration. To additionally reduce token costs when agentic multi-round retrieval is unnecessary, we introduce an adaptive escalation strategy that answers from one-round experience-augmented retrieval when the evidence is sufficient, and invokes agentic multi-round retrieval only oth
    
[^39]: 重新思考大语言模型增强协同过滤中的语义对齐：一种谱解耦方法

    Rethinking Semantic Alignment in LLM-Enhanced Collaborative Filtering: A Spectral Decoupling Approach

    [https://arxiv.org/abs/2608.24363](https://arxiv.org/abs/2608.24363)

    本文提出一种谱解耦方法，揭示大语言模型增强协同过滤中语义对齐过度集中于主分量，而非主语义分量虽在对齐下增益不稳定，却能持续提升推荐性能，从而重新思考了对齐策略的必要性。

    

    arXiv:2608.24363v1 公告类型：新 摘要：近期在大语言模型增强推荐系统中的进展，通常会在共享空间中将语义表示与协同嵌入进行对齐，然而这种对齐如何影响大语言模型编码的信息仍不清楚。在这项工作中，我们从谱的角度重新审视大语言模型增强推荐，并表明协同信号和语义信号受益于不同的谱部分。由于用户-物品的同质性，协同表示主要由平滑的低频分量主导，而语义嵌入则包含有用的非主奇异分量。通过分量级评估和训练动态分析，我们发现对齐逐渐将学习到的表示集中在主导协同和主语义子空间中，减少了与非主语义分量的重叠。受控比较表明，非主分量在对齐下提供不一致的增益，但始终能提升性能。

    arXiv:2608.24363v1 Announce Type: new  Abstract: Recent advances in LLM-enhanced recommendation commonly align semantic representations with collaborative embeddings in a shared space, yet how alignment affects LLM-encoded information remains unclear. In this work, we revisit LLM-enhanced recommendation from a spectral perspective and show that collaborative and semantic signals benefit from different spectral parts. While collaborative representations are dominated by smooth low-frequency components due to user-item homophily, semantic embeddings contain useful non-principal singular components. Through component-wise evaluation and training-dynamics analysis, we find that alignment increasingly concentrates learned representations in dominant collaborative and principal semantic subspaces, reducing overlap with non-principal semantic components. Controlled comparisons show that non-principal components provide inconsistent gains under alignment but consistently improve performance th
    
[^40]: MultiGlobeQA：一个面向地理空间推理的多语言、全球多样化基准

    MultiGlobeQA: A Multilingual and Globally Diverse Benchmark for Geospatial Reasoning

    [https://arxiv.org/abs/2608.03882](https://arxiv.org/abs/2608.03882)

    MultiGlobeQA是一个包含46,060个问答对、覆盖201个国家和地区、支持17种语言的多语言地理空间推理基准，其基于执行的标准答案揭示了LLMs在几何与拓扑空间计算上的严重不足。

    

    地理空间推理，即对现实世界实体计算距离、包含关系及其他空间关系，是导航和物流的核心，然而大型语言模型（LLMs）尽管拥有丰富的地理知识，却在所需的几何与拓扑计算上表现不佳。现有基准只能部分定位这些失败：它们是合成的或小规模的，基本为单语言，并且对地理覆盖范围的控制有限。我们提出了MultiGlobeQA，一个包含46,060个问答对的多语言基准，涵盖14个空间函数族和15种答案格式，并在三个知识图谱上提供基于执行的标准答案。它通过收入和密度分层抽样覆盖了201个国家和地区，提供英语以及另外16种高资源和低资源语言的平行问题。在参数化、推理和智能体等多种设置下，LLMs在需要网格索引的任务上表现崩溃……

    arXiv:2608.03882v2 Announce Type: replace-cross  Abstract: Geospatial reasoning, i.e., computing distances, containment, and other spatial relations over real-world entities, is central to navigation and logistics, yet large language models (LLMs) struggle with the required geometric and topological computation despite considerable geographic knowledge. Existing benchmarks localize these failures only partially: they are synthetic or small-scale, largely monolingual, and offer limited control over geographic coverage. We introduce MultiGlobeQA, a multilingual benchmark of 46,060 question-answer pairs spanning 14 spatial-function families and 15 answer formats, with execution-based ground truth over three knowledge graphs. It covers 201 countries and territories via income- and density-stratified sampling, with parallel questions in English and 16 additional high- and low-resource languages. Across parametric, reasoning, and agentic settings, LLMs collapse on tasks requiring grid indexi
    
[^41]: ViHoRec：一个质量受控的越南语酒店推荐数据集与短历史基准

    ViHoRec: A Quality-Controlled Vietnamese Hotel Recommendation Dataset and Short-History Benchmark

    [https://arxiv.org/abs/2607.12946](https://arxiv.org/abs/2607.12946)

    该论文发布了首个质量受控的越南语酒店推荐数据集ViHoRec，通过城市与类型感知的实体解析、可复现的质量审计和隐私保护假名处理，为越南语推荐系统研究提供了可靠的短历史用户行为基准。

    

    越南语的公开推荐系统研究资源稀缺，而酒店数据又带来两个构建难题：同一物业在不同预订平台上会以不同名称列出，且评论者仅通过简短的显示名暴露。我们发布了ViHoRec数据集，包含从Booking.com、Traveloka和Ivivu采集的17,911条交互记录，涉及6,822个评论者键和九个越南目的地的560家酒店，其中309家酒店附有内容元数据。该数据构建流水线通过城市与类型感知的键来解析房源列表，用可复现的检查来审计质量，并用HMAC-SHA256假名替换显示名以保护隐私。在426个分层候选对上，所发布的解析器没有产生任何错误合并，仅在22个重复项中遗漏了1个，而纠正这一遗漏并不会改变基准结果。由于键是显示名而非真实个人，短历史基准在发布的798键划分上报告，并在更严格的481键池上重复验证。

    arXiv:2607.12946v2 Announce Type: replace-cross  Abstract: Public recommendation resources for Vietnamese are scarce, and hotel data add two construction problems: one property is listed under different names on different booking platforms, and reviewers are exposed only through short display names. We release ViHoRec, 17,911 interactions between 6,822 reviewer keys and 560 hotels in nine Vietnamese destinations, collected from Booking.com, Traveloka, and Ivivu, with content metadata for 309 hotels. The pipeline resolves listings with a city- and type-aware key, audits quality with reproducible checks, and replaces display names with HMAC-SHA256 pseudonyms. On 426 stratified candidate pairs the released resolver makes no false merge and misses one of 22 duplicates, and correcting the miss leaves the benchmark unchanged. Because a key is a display name rather than a person, the short-history benchmark is reported on the released 798-key split and repeated on a stricter 481-key pool. All
    
[^42]: ADORE：基于检索证据的相关性反馈的迭代式查询扩展

    ADORE: Iterative Query Expansion with Retrieval-Grounded Relevance Feedback

    [https://arxiv.org/abs/2606.13905](https://arxiv.org/abs/2606.13905)

    ADORE 提出了一种迭代式查询扩展框架，通过将检索结果转化为相关性反馈，指导 LLM 在每轮扩展中强化有效词项、补充覆盖不足的内容并抑制误导性词汇，从而显著提升检索质量。

    

    基于 LLM 的查询扩展通过为查询补充额外上下文来提升检索效果。然而，大多数方法仍然是生成驱动的，在不检查目标语料库响应的情况下就产生看似合理的扩展。这可能引入检索漂移、放大误导性词汇，或遗漏能够区分相关文档与不相关文档的关键术语。我们认为，有效的查询扩展需要基于检索结果的反馈，而不仅仅是单次生成或未经验证的迭代。我们提出了 ADORE（ADapt、Observe、Relevance Evaluate，即自适应、观察、相关性评估），这是一个迭代框架，将检索结果转化为后续查询扩展的反馈。在每一轮中，LLM 生成伪段落，检索器揭示语料库的响应，相关性评估器则根据原始查询对检索到的文档进行评估。这些判断可以识别出应当强化的内容、仍然覆盖不足的内容以及应当抑制的内容。在 TREC Deep Learning、BEIR 等基准上进行了验证。

    arXiv:2606.13905v2 Announce Type: replace-cross  Abstract: LLM-based query expansion improves retrieval by enriching the query with additional context. Yet most methods remain generation-driven, producing plausible expansions without checking how the target corpus responds. This can introduce retrieval drift, amplify misleading vocabulary, or miss terms that distinguish relevant from non-relevant documents. We argue that effective query expansion requires retrieval-grounded feedback, not just single-pass generation or unverified iteration. We introduce ADORE (ADapt, Observe, Relevance Evaluate), an iterative framework that turns retrieval outcomes into feedback for subsequent query expansions. At each round, an LLM generates pseudo-passages, a retriever exposes the corpus response, and a relevance assessor evaluates retrieved documents against the original query. These judgments identify what to reinforce, what remains undercovered, and what to suppress. Across TREC Deep Learning, BEIR
    
[^43]: SciAtlas：面向知识驱动AI研究的可计算科学图谱

    SciAtlas: A Computable Atlas of Science for Knowledge-Grounded AI Research

    [https://arxiv.org/abs/2605.22878](https://arxiv.org/abs/2605.22878)

    SciAtlas提出了一个共享的、机器可操作的跨学科学术知识基础设施，通过在统一模式下整合多层次知识并采用统一的神经符号检索机制，为知识驱动的人工智能科学研究提供了可靠的科学知识支撑。

    

    人工智能正迅速进入科学研究的核心工作流程。然而，可靠的科学推理需要获取具有足够广度、深度和标准化程度的积累科学知识。当前的AI科学家通常通过针对特定工作流程和学科领域的管道来组装科学知识，这种方式覆盖不完整、关系隐含不明确，并导致知识获取路径碎片化。在此，我们提出了SciAtlas，一个共享的、机器可操作的跨学科学术知识基础设施，它在统一模式（schema）下整合了证据层、概念层、学科层、专业知识层和规范层。SciAtlas进一步实现了统一的神经符号检索机制，该机制能够将异构研究对象进行落地关联，在学术拓扑结构中传播相关性，并将产生的相关性场投射到每个科学工作流程所需的上下文中。

    arXiv:2605.22878v2 Announce Type: replace  Abstract: Artificial intelligence is rapidly entering the core workflows of scientific research. Yet reliable scientific reasoning requires access to accumulated scientific knowledge with sufficient breadth, depth, and standardization. Current AI scientists typically assemble scientific knowledge through workflow- and discipline-specific pipelines, which provide incomplete coverage, leave relations implicit, and make knowledge acquisition pathways fragmented. Here we present SciAtlas, a shared, machine-actionable cross-disciplinary scholarly knowledge infrastructure that integrates evidential, conceptual, disciplinary, expertise, and normative layers under a shared schema. SciAtlas further achieves a unified neuro-symbolic retrieval mechanism that grounds heterogeneous research objects, propagates relevance across the scholarly topology, and projects the resulting relevance field into the context required by each scientific workflow. Across th
    
[^44]: RAGR：评论增强的生成式推荐

    RAGR: Review-Augmented Generative Recommendation

    [https://arxiv.org/abs/2605.17267](https://arxiv.org/abs/2605.17267)

    该论文提出RAGR框架，将用户评论与物品的语义ID按时序交错混合到生成式推荐的用户序列中，突破了传统仅基于物品交互的序列推荐的结构性瓶颈，从而既能捕捉用户“选择了什么”，也能解释用户“为什么选择”。

    

    序列推荐（SR）传统上被定义为基于时序交互的下一个物品预测任务。尽管近期的生成式推荐（GR）方法引入了语义ID、自回归解码和统一的词元空间，但它们在很大程度上沿袭了这种仅基于物品的假设。我们认为这种设计构成了一个结构性瓶颈，因为用户的决策并非纯粹行为性的：物品交互揭示了用户选择了什么，而评论反馈往往通过暴露潜在的评估因素来解释用户为什么选择它。受此启发，我们提出了评论增强的生成式推荐（RAGR），这是一个将评论直接整合到生成式用户序列中、而非将其视为辅助旁信息的框架。具体而言，评论增强的用户序列建模将物品和评论的语义ID按时间顺序交错排列为混合的行为-语义序列，使评论词元能够参与（摘要在此处被截断）

    arXiv:2605.17267v3 Announce Type: replace  Abstract: Sequential recommendation (SR) is traditionally formulated as next-item prediction over chronological interactions. Although recent generative recommendation (GR) methods introduce semantic IDs, autoregressive decoding, and unified token spaces, they largely inherit this item-only assumption. We argue that this design constitutes a structural bottleneck, because user decision-making is not purely behavioral: while item interactions reveal what users choose, review feedback often explains why they choose it by exposing latent evaluative factors.   Motivated by this, we propose Review-Augmented Generative Recommendation (RAGR), a framework integrating reviews directly into the generative user sequence rather than treating them as auxiliary side information. Specifically, Review-Augmented User Sequence Modeling chronologically interleaves item and review semantic IDs into a mixed behavioral-semantic sequence, enabling review token to pa
    
[^45]: 语义修剪与辅助多步预测用于生成式推荐

    Semantic Trimming and Auxiliary Multi-step Prediction for Generative Recommendation

    [https://arxiv.org/abs/2604.05329](https://arxiv.org/abs/2604.05329)

    本文提出STAMP框架，通过语义修剪和辅助多步预测的双端优化策略，解决生成式推荐中语义稀释效应导致的训练开销和性能不稳定问题。

    

    生成式推荐（GR）最近从原子项目索引转向基于语义ID（SID）的框架，以捕捉内在项目关系并增强泛化能力。然而，采用高粒度SID带来了两个关键挑战：由于序列扩展导致的过高训练开销，以及以非单调精度波动为特征的不稳定性能可靠性。我们识别出这些看似不同的问题根本上源于语义稀释效应，其中冗余令牌浪费大量计算并稀释了推荐中本已稀疏的学习信号。为解决这一问题，我们提出STAMP（语义修剪与辅助多步预测），一个利用双端优化策略的框架。我们认为有效的SID学习需要同时解决低输入信息密度和稀疏输出监督的问题。在输入侧，我们引入语义自适应修剪机制。

    arXiv:2604.05329v2 Announce Type: replace  Abstract: Generative Recommendation (GR) has recently transitioned from atomic item-indexing to Semantic ID (SID)-based frameworks to capture intrinsic item relationships and enhance generalization. However, the adoption of high-granularity SIDs leads to two critical challenges: prohibitive training overhead due to sequence expansion and unstable performance reliability characterized by non-monotonic accuracy fluctuations. We identify that these disparate issues are fundamentally rooted in the Semantic Dilution Effect, where redundant tokens waste massive computation and dilute the already sparse learning signals in recommendation. To counteract this, we propose STAMP (Semantic Trimming and Auxiliary Multi-step Prediction), a framework utilizing a dual-end optimization strategy. We argue that effective SID learning requires simultaneously addressing low input information density and sparse output supervision. On the input side, Semantic Adapti
    
[^46]: 生成式推荐中的冷启动问题：一项可复现性研究

    Cold-Starts in Generative Recommendation: A Reproducibility Study

    [https://arxiv.org/abs/2603.29845](https://arxiv.org/abs/2603.29845)

    该研究针对生成式推荐中的用户冷启动与物品冷启动问题，在统一的冷启动评估协议下开展系统性可复现性研究，以厘清基于预训练语言模型的生成式推荐器的真实性能表现。

    

    冷启动推荐仍然是动态、开放世界平台中的核心挑战，它要求模型在交互信号稀疏或缺失的情况下，为新注册用户提供推荐（用户冷启动），并向现有用户推荐新引入的物品（物品冷启动）。近期基于预训练语言模型（PLM）构建的生成式推荐器，通常被认为能够通过利用物品语义信息（如标题和描述）以及在测试时基于有限的用户上下文进行条件化来缓解冷启动问题。然而，在现有研究中，冷启动很少被作为主要评估设置来对待，且所报告的性能提升难以解释，因为关键设计选择（如模型规模、标识符设计和训练策略）经常被同时更改。在本工作中，我们在一套统一的冷启动评估协议下，对生成式推荐进行了一项系统性的可复现性研究。

    arXiv:2603.29845v3 Announce Type: replace  Abstract: Cold-start recommendation remains a central challenge in dynamic, open-world platforms, requiring models to recommend for newly registered users (user cold-start) and to recommend newly introduced items to existing users (item cold-start) under sparse or missing interaction signals. Recent generative recommenders built on pre-trained language models (PLMs) are often expected to mitigate cold-start by using item semantic information (e.g., titles and descriptions) and test-time conditioning on limited user context. However, cold-start is rarely treated as a primary evaluation setting in existing studies, and reported gains are difficult to interpret because key design choices, such as model scale, identifier design, and training strategy, are frequently changed together. In this work, we present a systematic reproducibility study of generative recommendation under a unified suite of cold-start protocols.
    
[^47]: MATRI：构建并评估一个具备安全意识的多语言孕产妇健康助手

    MATRI: Building and Evaluating a Safety-Aware Multilingual Maternal Health Assistan

    [https://arxiv.org/abs/2603.13168](https://arxiv.org/abs/2603.13168)

    本文提出了面向印度的孕产妇健康聊天机器人MATRI，通过阶段感知安全分诊、混合检索增强生成（RAG）和分层评估框架，在低资源多语言环境中实现了安全可信的孕产妇健康信息服务。

    

    使用基于电话的聊天机器人提供可信的孕产妇健康信息可能产生重大影响，特别是在用户健康素养较低且医疗资源有限的低资源环境中。然而，部署此类系统在技术上具有挑战性：用户查询简短、描述不完整且存在跨语言混合；答案需要基于特定地区的信息；部分或缺失的症状上下文使安全分诊决策变得困难。我们提出了MATRI，一个面向印度的孕产妇健康聊天机器人，由学术机构、医疗健康技术公司、公共卫生非营利组织和医院合作伙伴共同开发。MATRI结合了阶段感知的安全分诊（将高风险查询路由至专家编写的模板）、基于精选孕产妇和新生儿健康指南的混合检索，以及通过RAG实现的证据条件化大语言模型生成。我们为专家监督有限的高风险部署引入了分层评估：（i）由专家策划的……（摘要至此截断）

    arXiv:2603.13168v2 Announce Type: replace  Abstract: The ability to provide trustworthy maternal health information using phone-based chatbots can have a significant impact, particularly in low-resource settings where users have low health literacy and limited access to care. However, deploying such systems is technically challenging: user queries are short, underspecified, and code-mixed across languages; answers require region-specific grounding; and partial or missing symptom context makes safe routing decisions difficult. We present MATRI, a maternal-health chatbot for India developed by academic, health-technology, public-health nonprofit, and hospital partners. MATRI combines stage-aware safety triage routing high-risk queries to expert-written templates, hybrid retrieval over curated maternal and newborn health guidelines, and evidence-conditioned LLM generation via RAG. We introduce layered evaluation for high-stakes deployment under limited expert supervision: (i) an expert-cu
    
[^48]: VersionRAG：面向演化文档的版本感知检索增强生成

    VersionRAG: Version-Aware Retrieval-Augmented Generation for Evolving Documents

    [https://arxiv.org/abs/2510.08109](https://arxiv.org/abs/2510.08109)

    VersionRAG通过将文档语料库建模为显式的版本谱系并依据查询意图路由到相关版本来解决RAG系统在版本化语料库中检索错误版本的问题，在软件和法律领域的问答任务中最高达到94.4%的准确率。

    

    版本化语料库将同一事实保存在相互矛盾的不同状态中，而版本标识符仅为嵌入相似度提供了微弱的信号来区分它们。因此，当检索增强生成（RAG）系统被问及某个特定版本时，通常会以相似的分数检索到所有版本，导致答案可能是任意的，而非正确的。为解决这一问题，我们提出了VersionRAG，它将文本语料库建模为显式的版本谱系，并根据查询意图将查询路由到相关版本。我们在两个新数据集上评估了该方法：VersionQA-Software（869个问题，882个文档版本）和VersionQA-Legal（547个问题，355个英国修订立法版本）。在四个大语言模型和四个基线方法的测试中，VersionRAG是两个领域中准确率最高的系统，在问答任务中最高达到94.4%的准确率。我们的消融实验表明，仅版本谱系本…

    arXiv:2510.08109v2 Announce Type: replace-cross  Abstract: Versioned corpora hold the same fact in mutually contradicting states, and the version identifier contributes only a weak signal for embedding similarity to separate them. Therefore, a Retrieval-Augmented Generation (RAG) system, when asked about a single version, usually retrieves all versions with similar scores. The result is that the answer can be arbitrary, rather than the correct one. To address this problem, we present VersionRAG, which models a text corpus as an explicit version lineage and routes queries to the relevant versions by intent. We evaluate our approach on two new datasets: VersionQA-Software (869 questions, 882 document versions) and VersionQA-Legal (547 questions, 355 versions of amended UK legislation). VersionRAG is the most accurate system in both domains across four LLMs and four baselines, reaching up to 94.4% accuracy in the question-answering task. Our ablations show that the version lineage alone c
    

