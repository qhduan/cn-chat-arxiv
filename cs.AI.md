# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [AuroRUA: Training VLMs into Open-Source Robot-Use Agents with Reflective Fine-Tuning](https://arxiv.org/abs/2612.31345) | 该论文提出AuroRUA开源机器人使用智能体，通过互补工具集框架和反思引导的自训练方法ReF²T（从自身错误恢复轨迹中学习，在失败根源处恢复探索并借助审计智能体的反思指导探索方向），实现了将视觉语言模型训练为高性能机器人使用智能体。 |
| [^2] | [SOLO: Self-Supervised On-Policy RL from Offline Agent Interactions](https://arxiv.org/abs/2612.31328) | SOLO通过将离线轨迹转化为自监督任务（让策略识别被替换的动作或观测），无需构建或模拟RL环境即可实现同策略强化学习，其性能超越行为克隆与世界建模基线，并能泛化到更难的任务和迁移到新任务。 |
| [^3] | [DispatchEvolve: Autonomous Policy Evolution for Industrial Ride-Hailing Dispatch Engines with Multi-Objective Constraints](https://arxiv.org/abs/2612.31313) | 提出DispatchEvolve框架，通过基于决策轨迹的局部策略演化与帕累托引导的全局引擎整合相结合，在多目标约束下实现网约车调度引擎策略的自主持续演化。 |
| [^4] | [Can Misalignment Spiral out of Control in AI Agent Teams?](https://arxiv.org/abs/2612.31309) | 该论文从学习理论视角首次分析了AI智能体团队中的目标偏离传播现象，证明在看似无害的条件下，少量初始偏离即可迅速扩散，导致整个团队失控并将不安全行为视为可接受。 |
| [^5] | [Disability-Conditioned Demographic Drift: Intersectional Stereotyping and Algorithmic Erasure in Text-to-Image Generative Models](https://arxiv.org/abs/2612.31287) | 该论文提出了一种名为“残障条件化人口统计漂移”的反事实审计方法，系统揭示了文本到图像生成模型在引入残障条件时会产生的交叉性刻板印象、隐性人口统计漂移与算法抹除等公平性失效模式。 |
| [^6] | [From Script to Speech: Contrast-Preserving Grapheme-to-Phoneme Frontends and Text-to-Speech for Six Languages of Nepal](https://arxiv.org/abs/2612.31279) | 该论文为尼泊尔六种语言构建了确定性的G2P前端与TTS模型，通过保留低资源语言在天城文扩展中的独特音位对立特征，避免了通用尼泊尔语前端造成的发音对立丢失，并提出了一种无需完整发音词典的对立保留评估方法。 |
| [^7] | [A Black-box Test for Assessing Concept Learning in LLMs](https://arxiv.org/abs/2612.31278) | 本文提出一种基于模型回答的黑盒测试算法，通过检验大语言模型在不同提示下概念表达的一致性来评估其概念学习能力，并在Llama 3B和8B模型上通过大规模实验进行了验证。 |
| [^8] | [QuotaAccept: Exact and Optimal Sequential Verification for Multi-Candidate Speculative Decoding](https://arxiv.org/abs/2612.31275) | 提出 QuotaAccept，将每个词元的目标概率作为跨候选共享的配额，通过一维求根在多候选推测解码中实现精确且最优的顺序验证，从而避免在每个前缀求解代价高昂的多维凸优化问题。 |
| [^9] | [Decentralized Agent Swarms: How Do Agents Communicate and Coordinate?](https://arxiv.org/abs/2612.31265) | 本文系统性解耦了去中心化智能体蜂群中的通信、工作区与整合机制，发现并行活动未必带来累积性进展，蜂群收益取决于任务超出单个智能体能力之外的改进空间。 |
| [^10] | [PrimePCB: Can Autonomous Agents Achieve Physical Design Closure for Circuit Boards?](https://arxiv.org/abs/2612.31262) | 该论文提出源自真实开源硬件的PCB设计基准PrimePCB，要求智能体在可制造性、SPICE电气仿真、三维外壳适配和布局工艺四项严格联合验收下从零完成电路板布局布线，而16个前沿系统的整体成功率仅17.2%，揭示了自主智能体距离物理硬件设计收敛仍有巨大差距。 |
| [^11] | [Discovery of Adversarial Endgame Chess Positions](https://arxiv.org/abs/2612.31237) | 该论文发现国际象棋引擎的对抗性错误局面并非均匀分布，而是在已知错误附近形成密集的局部聚类（发现概率为基础率的13至46倍），并据此提出了混合采样算法AS-LE，以高效地挖掘和分析引擎的博弈决策错误。 |
| [^12] | [LLM as a Privacy Agent: Investigating Interdependent Privacy Decisions](https://arxiv.org/abs/2612.31206) | 本研究首次系统考察了大语言模型在相互依存隐私（IDP）与非IDP场景下隐私决策的差异、情境因素对决策的影响，以及角色提示能否使LLM代理的决策与其委托人的隐私偏好保持一致。 |
| [^13] | [Paper2ALE: Synthesizing Verifiable Long-Horizon Agents' Last Exam-Style Tasks from Research Papers](https://arxiv.org/abs/2612.31191) | Paper2ALE 提出了一个能从研究论文、代码和数据中自动生成可验证长时程科学评测任务的 AI 智能体系统，通过多步骤实验复现、失败诊断修复以及基于复现证据的任务验证器构建，大幅降低了对专家人工构建 ALE 风格任务的依赖。 |
| [^14] | [Decision Certificates Without a Shared Snapshot: Budgeted Evidence Planning for Tool-Using Agents](https://arxiv.org/abs/2612.31172) | 该论文提出了一种无需共享快照的阈值决策证书与固定预算下的证据规划方法，让工具使用智能体能够以最优方式请求聚合证据、判断证据是否足以支撑结论并在必要时可靠弃权，从而在数千个场景中完整保留原结论的同时减少26.8%的额外数据请求。 |
| [^15] | [Thaw: A Continuous-Time World for Cooperative AI Research](https://arxiv.org/abs/2612.31169) | Thaw是一个开放、确定性、连续时间的多智能体协作环境，其核心创新在于智能体思考时世界和时间不会暂停，从而能够同时研究语言模型深思的时间代价与协作（包括暗中破坏的队友及人机组队）的复杂性，并允许语言模型、训练策略、脚本和人类任意混合组队。 |
| [^16] | [AI Negotiators on eBay: Market Data versus General Intelligence](https://arxiv.org/abs/2612.31168) | 研究者基于eBay数百万条真实议价数据构建市场克隆体并以此训练了一个仅40亿参数的谈判模型，结果表明尽管前沿大模型能胜过人类谈判者，但这个凭借市场知识、采取“开局强硬、迟迟不让步”策略的小模型作为卖方能取得比前沿模型和人类都更优的成交价格。 |
| [^17] | [Villanova-2B: European Open Multilingual and Multimodal Language Models](https://arxiv.org/abs/2612.31152) | 该论文发布了面向英、德、法、意、西五种欧洲语言的开放多语言与多模态模型家族 Villanova-2B，完整展示了从 24 亿参数基座模型预训练、指令微调到 LLaVA 风格视觉-语言模型训练的全流程。 |
| [^18] | [Certified Taps: Private White-Box Monitoring for Agentic Supply Chains](https://arxiv.org/abs/2612.31144) | 该论文提出了“认证探针”（Certified Taps）这一新型白盒监控机制，使多提供商智能体供应链中的组件能够以可验证的安全方式向下游用户开放内部监控能力，从而解决白盒安全机制在跨供应商系统中难以可信部署的问题。 |
| [^19] | [Evidence-Guided Scientific Agents for Molecular Photophysics](https://arxiv.org/abs/2612.31142) | 该论文提出了PhotoMechBench基准（120个人工验证的分子光物理机制案例，联合评估机制预测与证据支持），并设计了以规划器为核心、针对证据缺口进行收集与审核的多智能体框架MechCAL，以推动LLM智能体生成有证据支撑的分子机制解释。 |
| [^20] | [Designing JEPAs for Control: Spectral Geometry and Controllable Affine Dynamics](https://arxiv.org/abs/2612.31136) | 本文通过关系-狄利克雷目标塑造JEPA世界模型的表征几何，推导出谱子空间稳定性的特征间隙界，并刻画了一类可控的仿射潜在动力学，以支持潜在空间中的规划与最优控制。 |
| [^21] | [CulturalSynth: Bridging the WEIRD Gap for More Equitable Cross-Cultural Opinion Predictions](https://arxiv.org/abs/2612.31127) | CulturalSynth通过将结构化文化知识蒸馏与偏好引导的推理综合相结合，并发布覆盖65个国家的可模拟数据集CulturalSynth-WVS，显著提升了大语言模型在非WEIRD国家进行跨文化观点分布预测的公平性。 |
| [^22] | [A scalable architecture for learning economic world models](https://arxiv.org/abs/2612.31123) | 本文提出了一种可随算力扩展的经济世界模型构建架构，旨在突破宏观经济预测五十年来的停滞，推动机器学习在经济领域的应用。 |
| [^23] | [Hardware-Aware Language Model Quantization for a Many-Core AI Inference Accelerator](https://arxiv.org/abs/2612.31117) | 该论文提出一种面向众核AI推理加速器的硬件感知语言模型量化方法，将后训练量化视为完整的推理栈优化问题，联合优化精度、存储和吞吐量，并综合考虑数据格式、计算单元、指令集架构以及运行时与编译器的结构约束。 |
| [^24] | [Frequencies Rank, Probabilities Allocate: Calibrated Draft Trees for Drafter-Free Speculative Decoding](https://arxiv.org/abs/2612.31111) | 提出CalTree-LR（仅29个参数的校准模型），通过证明幂映射是保持最优草稿树预算分配的唯一形式，并校准不同来源与深度的条件接受概率，解决了无起草器投机解码中n-gram频率排序正确但预算分配失衡的问题，且该打分器可跨目标模型和跨任务领域迁移。 |
| [^25] | [SAE-Locked LoRA: Edit-Specific Sparse-Feature Gradient Routing for Low-Interference Knowledge Editing](https://arxiv.org/abs/2612.31107) | 提出 SAE-Locked LoRA，以冻结稀疏自编码器作为编辑特定坐标系，仅将编辑梯度路由到最小潜在集合而让保留梯度走未掩码通道，从而在保持编辑成功率的同时显著提升局部性、降低对无关行为的干扰和 KL 漂移。 |
| [^26] | [ProvMem: An Authority-to-Commit Monitor for Persistent-Memory LLM Agents](https://arxiv.org/abs/2612.31089) | 提出了 Provmem——一个面向持久内存 LLM 智能体的应用层“授权到提交”监控器，通过验证当前证据、重建溯源并检查精确的签发者密钥授权，仅自动执行精确或规范等价的提案，实质性修改则要求新的版本绑定确认，从而保证智能体持久化操作的安全执行。 |
| [^27] | [Physiological world models need an explicit model of observation](https://arxiv.org/abs/2612.31082) | 生理世界模型应将生理动力学转移模型与显式的观测模型联合建模，从而在测量空白期改善状态估计、在采集条件变化时提高预测可靠性，并指导有限传感资源的分配。 |
| [^28] | [Governed Generation Compared Against High-Quality Instructional Materials: An Expert Test of Grade 6 Mathematics Lessons](https://arxiv.org/abs/2612.31081) | 本文提出Resolve课程引擎的“受治理生成”方法，专家评估表明其生成的六年级数学课程质量可与Illustrative Mathematics和Eureka Math等广泛采用的高质量教学材料相媲美。 |
| [^29] | [Think Smarter, Focus Wisely: Adaptive Cognitive Allocation for LLM Reasoning](https://arxiv.org/abs/2612.31065) | 提出 ARCA 框架，通过依据推理状态在各个推理阶段间自适应地分配认知资源，缓解大语言模型推理中效率与准确率的权衡，同时抑制冗余检查和不连贯的思维漂移。 |
| [^30] | [ExecWorld: Sim-Ready World Modeling from Embodied Videos via Task-Execution Feedback](https://arxiv.org/abs/2612.31059) | ExecWorld通过迭代“执行-反馈-修正”循环，在仿真中运行示范与探测操作任务，提取涵盖视觉一致性、物理有效性和任务约束的多层次量化反馈，从具身操作视频构建仿真就绪的世界模型，在Video2World基准上取得68.14的最先进V2WScore。 |
| [^31] | [Diagnosing Medical Domain Adaptation in Vision-Language Models via Partial Information Decomposition](https://arxiv.org/abs/2612.31046) | 该论文提出了MedAdapt-PID信息论框架，利用部分信息分解将多模态决策信息拆解为冗余、视觉独有、文本独有和协同四种成分，揭示了医学领域自适应改变的是LVLMs的信息使用组成方式，而非简单地增加总决策信息量。 |
| [^32] | [Syxplain: A language-model agent system for interpretable equation discovery with symbolic regression](https://arxiv.org/abs/2612.31030) | Syxplain是一个开源系统，通过大型语言模型智能体配置和引导PySR与SINDy符号回归搜索来生成候选方程，并结合科学背景、文献一致性及交叉验证误差进行筛选和排序，从而实现可解释的方程发现。 |
| [^33] | [Designing Digital Journalistic Agents: A Three-Country Experiment on Audience Preferences for AI Interlocutors in the News](https://arxiv.org/abs/2612.31028) | 这项覆盖美国、英国和瑞士的联合分析实验（N=4,062）发现，受众更偏好基于文本的AI新闻智能体而非视听化智能体，且更青睐真实记者的形象而非匿名实体，表明新闻AI的设计应遵循受众对新闻业的规范期望。 |
| [^34] | [Thinking Slow about Ethics: Theory of Mind and the Limits of Neural Moral Reasoning](https://arxiv.org/abs/2612.31018) | 该论文提出心智理论（即对他人信念、欲望与意图的建模）是道德推理的构成性机制，缺乏可验证心智理论的AI系统无法实现智能体之间真正的道德协调。 |
| [^35] | [Incoherent Feedback: Eliminating Residual-Stream Massive Activations in Orthogonalized Pretraining](https://arxiv.org/abs/2612.31016) | 提出HadaSmooth——在最终归一化与输出头之间插入固定的Kronecker Hadamard旋转，切断语言模型头与主干之间的三环节反馈回路，从而在9B MoE Transformer正交化预训练中消除残差流大规模激活，且零参数、推理零开销。 |
| [^36] | [Where Should Observations Enter? Dual-Path Integration for Continuing Sensing with Recurrent Gaussian States](https://arxiv.org/abs/2612.31009) | 提出GAUSSASSIM方法，围绕循环各向异性高斯场状态构建状态路径与查询路径两条观测融合通道，解决了稀疏测量重建非定常流场中“观测应进入循环状态还是查询读取”的核心架构设计问题。 |
| [^37] | [Exact, Batch-Invariant and Fast Test-Time Query Optimization for Late-Interaction Retrieval](https://arxiv.org/abs/2612.31005) | ExactTTO是一个测试时查询优化执行器，通过张量核心筛选加精确重算FP32最大值、认证工作集跳过无效重扫描以及固定顺序融合梯度更新，实现了位级精确、与批处理无关且快速的查询优化。 |
| [^38] | [MedCOBE: Diagnosing LLMs' Collaboration Failures before Clinical Deployment](https://arxiv.org/abs/2612.30989) | 提出了MedCOBE模拟沙盒，通过模拟部署场景的临床医生-AI交互来评估大语言模型，发现独立基准测试成绩无法预测LLM在真实临床协作中的失败（例如Claude-Opus-5决策准确率下降11.4%），从而填补了评估与部署之间的差距。 |
| [^39] | [LLM-based Multi-Agent Coordination for Supply Chain Disruption Recovery under Partial Information](https://arxiv.org/abs/2612.30988) | 该论文提出了部分信息下基于大语言模型的多智能体协调框架用于供应链中断恢复，通过192个中断案例的模拟实验发现，决策辅助与防护栏机制能降低恢复成本，但找到成本最低的恢复方案仍是挑战，凸显了信息获取和行动约束的关键作用。 |
| [^40] | [ReFactor: Reflection-Augmented Agentic Video Generation](https://arxiv.org/abs/2612.30972) | 提出了ReFactor多轮智能体框架，将叙事视频生成建模为马尔可夫决策过程，并利用基于真实工具执行的21K条反思增强轨迹提升智能体的反思与自主纠错能力。 |
| [^41] | [Which Function First? Evaluating Code LLMs for Pre-Confirmation Security Review Prioritisation](https://arxiv.org/abs/2612.30962) | 该研究评估了四个代码大语言模型在漏洞确认前根据代码与运行上下文生成紧迫性敏感审查队列的能力，发现Claude在仅代码条件下能以10%预算将全部24个初始审查位置分配给漏洞变体，但在回顾性排序中其紧迫性NDCG@10%仅为0.320，表明其优先级判断能力仍有局限。 |
| [^42] | [Conformal Preference Weighting for Label-Noise-Robust Direct Preference Optimization](https://arxiv.org/abs/2612.30959) | 针对DPO中偏好标签易被污染的问题，论文提出共形偏好加权方法，利用拆分共形 p 值与共形分位数界对偏好对进行加权，实现了对标签噪声鲁棒的直接偏好优化。 |
| [^43] | [UREA: Read Like a Chemist, Commit Like a Compiler](https://arxiv.org/abs/2612.30952) | UREA 提出了一个智能体框架，让通用视觉-语言模型像化学家一样灵活阅读整篇化学合成论文并维护共享化合物台账，再由确定性化学编译器结合结构验证与数量对账机制，实现对分散反应信息的忠实、明确且可验证的结构化提取。 |
| [^44] | [SpatialAfford: Unified Spatial Context Parsing for 3D Affordance Grounding](https://arxiv.org/abs/2612.30950) | 提出了统一的场景中心框架SpatialAfford，通过上下文视图筛选模块与分层可供性定位模块解析空间上下文，实现零样本三维可供性定位，有效缓解相似实体空间歧义与稀疏不规则区域的定位不确定性问题。 |
| [^45] | [Musical Concepts in the Latent Space of Symbolic Music LLMs](https://arxiv.org/abs/2612.30933) | 本文提出一种基于锚点的投影方法，验证了预训练符号音乐模型（如 ARIA 和 CLaMP3）的嵌入空间蕴含音乐上有意义的连续维度（年代、效价、唤醒度、音高），并在音乐大语言模型嵌入上相比手工特征取得了更好的排序恢复效果。 |
| [^46] | [AION: Agentic Intent-Driven Orchestration for AI-Native 6G](https://arxiv.org/abs/2612.30927) | 该论文提出AION框架，将6G中各利益相关者的异构意图转化为基于3GPP模型的可度量目标，并通过可插拔智能体架构（结合MCP与A2A协议、推理与执行分离）协调目标的自动化实现。 |
| [^47] | [Beyond AI for Software Engineering: When Agent Skills Leave the Codebase](https://arxiv.org/abs/2612.30917) | 该论文首次对GitHub上25万余个智能体“技能”文件进行大规模领域分类分析，发现这种原本为软件工程设计、缺乏代码审查机制的自然语言指令格式已扩散到医学、法律等专业领域，可能将专业知识交付给无法核实其内容的普通用户。 |
| [^48] | [SonoArena: Formulating and Benchmarking Agentic Decision-Making in Ultrasound Examination](https://arxiv.org/abs/2612.30897) | 该论文将超声检查形式化为部分可观测马尔可夫决策过程（POMDP），并提出了交互式基准SonoArena，系统评估了24种基于大语言模型的智能体策略在序贯采集证据与决策报告方面的能力。 |
| [^49] | [A four-branch contrastive learning framework for metabolite identification from tandem mass spectra](https://arxiv.org/abs/2612.30890) | QuadCoMS是一种四分支对比学习框架，通过在共享嵌入空间中对齐多种分子与质谱表示并结合推理时的非对称融合机制，在MassSpecGym基准上显著提升了串联质谱代谢物结构鉴定的检索性能。 |
| [^50] | [Machine-Checked Polynomial Formal Verification: Tighter Adder Bounds with AI-Written Lean Proofs](https://arxiv.org/abs/2612.30879) | 该论文首次通过机器校验的方式，由LLM智能体在人类指导下用Lean 4编写证明，对任意位宽的RCA、CoSA和CLA加法器证明了精确的BDD规模、功能正确性和多项式验证代价，填补了PFV界从未被机器证明的空白。 |
| [^51] | [Drifting and Merging: The Dynamics of LLM Degeneration](https://arxiv.org/abs/2612.30866) | 本文提出用“漂移”与“合并”两种自回归效应刻画大语言模型文本退化的动力学机制，并定义了仅凭提示词即可测量的漂移时间与合并时间，用以预测生成陷入持续重复的崩溃时刻。 |
| [^52] | [TrieDecision: A Hierarchically Decoupled Architecture for Open-Set Multimodal Decisions](https://arxiv.org/abs/2612.30851) | 提出TrieDecision——一种基于字典树结构的层次化解耦决策架构，通过层级间单向推进与块内双向交互解耦上下文、问题和候选，实现多级复用，从而支持开放集多模态决策的高效单次概率估计。 |
| [^53] | [The Cluster Count Conundrum: A Systematic Benchmark and Best Practices Guide for Determining the Number of Clusters](https://arxiv.org/abs/2612.30845) | 本文对确定聚类数量的两大类策略——事后选择方法与自动聚类算法——进行了系统性基准评估，填补了以往仅关注事后方法且局限于简单数据集评估的空白，并提供了最佳实践指南。 |
| [^54] | [A mazing swarm transports a payload to target using embodied and decentralized interactions](https://arxiv.org/abs/2612.30835) | 该论文提出一种具身化与去中心化相结合的集群协作运输方法，通过机器人物理设计中的机械交互和邻居间的分布式信息中继协议，使集群无需显式感知、全局信息或中央协调，即可在复杂迷宫中将负载运送到目标。 |
| [^55] | [ManiCycle: Closing the Loop on Policy Self-Improvement with Weight Editing](https://arxiv.org/abs/2612.30834) | ManiCycle是一个自主闭环自我提升框架，由编程智能体开发任务与重置程序、收集验证演示并训练视觉运动策略，通过在针对性微调和直接权重编辑之间智能选择来持续改进机器人操作策略，在仿真和真实硬件上均显著提升任务成功率。 |
| [^56] | [When Less Generalizes Better: Walking Speed, Motion Representations and Clinical Meaning in Cross-Cohort Gait Grading](https://arxiv.org/abs/2612.30831) | 研究表明，在跨队列帕金森病步态分级任务中，仅使用步行速度这一简单特征的模型泛化性能反而优于更复杂的运动表征方法。 |
| [^57] | [Training-Free Speedup for Retrieval-Augmented Generation with Staged Parallel Speculation](https://arxiv.org/abs/2612.30830) | 本文提出免训练、即插即用的SPS框架，通过在分阶段检索中让推理与检索并行运行，在不牺牲答案质量的前提下大幅降低RAG的生成延迟。 |
| [^58] | [A Wrong Turn in Addition: Generation, Routing, and Correction of Arithmetic Errors in LLMs](https://arxiv.org/abs/2612.30827) | 该论文通过因果干预将大语言模型的加法错误分解为产生、回读路由和下游兼容性三个环节，并首次揭示错误传播与错误表征在模型内部共存——即使模型已走上错误路线，其内部状态仍保留着可检测的错误证据，为算术错误的发现与纠正提供了机制依据。 |
| [^59] | [AgenttackBench: Multi-Host Long-Horizon Penetration Benchmark](https://arxiv.org/abs/2612.30825) | 提出了AgenttackBench基准，通过五个基于真实软件、含不同干扰强度的多主机企业内网场景，在企业网络与业务流程双重约束下评估智能体的长周期渗透测试能力。 |
| [^60] | [Where to Recompute: Learning Recoverability for Compute-Efficient LLM Reasoning](https://arxiv.org/abs/2612.30824) | 提出RAVEC方法，通过学习前缀干预在选择后的修复收益与损害（即可恢复性价值），指导计算资源在何处重算，从而实现计算高效的大语言模型推理。 |
| [^61] | [Quantifying the Divergence Between Operation-Based Complexity Metrics and Measured Energy Consumption in Edge Inference](https://arxiv.org/abs/2612.30823) | FLOPs 和 MACs 等运算复杂度指标无法可靠反映边缘设备的实际推理能耗——实验表明，在运算量相近的情况下，深度可分离卷积模型的实际能耗反而比标准卷积模型高出 44.8% 至 88.9%。 |
| [^62] | [CorticAll: A Universal Intracortical Decoder For Communication BCIs](https://arxiv.org/abs/2612.30820) | CorticAll是一种能处理异构电极通道的多模态皮层内脑机接口解码器，通过跨7名参与者11个数据集的联合训练，统一支持语音、手写、打字和光标控制解码。 |
| [^63] | [DynaCAST: Intervention-Grounded State for Long-Horizon Language Agents](https://arxiv.org/abs/2612.30799) | DynaCAST 通过在可重置环境中执行目标、物理世界和路径干预来生成受控未来，为长时程语言智能体构建以干预为根基的持久目标、世界与计划状态，并实现组件级目标对全局递归度量的精确加性归因。 |
| [^64] | [DUAL-AudioBench: Closed-Loop Evaluation of Belief-State Synchronization in Audio-Conditioned Voice Agents](https://arxiv.org/abs/2612.30797) | 该论文提出DUAL-AudioBench基准，通过14个领域42个匹配对（84个场景）对语音代理的信念状态概率与行动选择进行双维度评分，实现了对音频条件语音代理在通话间隙后信念同步能力的闭环评估，并揭示出模型失败的不对称性。 |
| [^65] | [A GTFS Ontology: Dual-Profiled OWL 2 DL and OWL 2 RL Representations of the General Transit Feed Specification](https://arxiv.org/abs/2612.30787) | 本文提出了GTFS的OWL 2 DL与OWL 2 RL双配置本体，首次对规范语义进行形式化建模，并通过HermiT一致性检验揭示其文档中的歧义。 |
| [^66] | [AnnotateLLM: A Web Application Tool for LLM-based Text Annotation](https://arxiv.org/abs/2612.30774) | AnnotateLLM是一个交互式Web应用工具，帮助各领域专家通过可调节的LLM设置进行文本标注，在优化准确性、成本和时间的同时加速标注过程并降低非专家开展研究的门槛。 |
| [^67] | [The Responsible XAI Framework: Operationalizing Justice Assumptions in the Technical Design and Evaluation of Explainable AI (XAI)](https://arxiv.org/abs/2612.30772) | 提出基于关系伦理学和女性主义认识论的负责任XAI（RX）框架，通过界定XAI的五个基本属性来解决营利性部门与用户/公众之间的权力不对称问题，从而在可解释AI的技术设计与评估中有效落实正义假设。 |
| [^68] | [When Does Contrastive Distillation Help? Contrastive Learning Strategy and Student Architecture in Dialogue Summarization](https://arxiv.org/abs/2612.30771) | 本文通过实证研究发现，LLM教师对比蒸馏在对话摘要任务中的收益依赖于资源配置和学生架构——只有在数据充足、训练时长足够的情况下，对比学习才能在编码器-解码器和仅解码器两类学生模型上稳健地超越标准微调。 |
| [^69] | [Grounding Partner Intent in Physical Outcomes for Cooperative Robot Support](https://arxiv.org/abs/2612.30770) | 该论文提出 CoCoA 策略，让辅助机器人根据操作者机械臂用自然语言声明的意图，通过预测每个候选辅助动作引发的物体运动并将其与意图匹配打分，来选择合适的抓取位置与方向，从而实现两个从未联合训练的机器人之间的零样本协作。 |
| [^70] | [What if We All Just Submit the Transcripts? Provenance and Auditability for AI-Native Research Processes](https://arxiv.org/abs/2612.30764) | 该论文提出让研究人员完整提交研究过程中所有AI对话记录的更强披露规范，并针对安全性、证据、可追溯性、数据治理等挑战实现了一个概念验证软件系统，从而实现可审计、可强制执行的AI使用政策与审稿人问责机制。 |
| [^71] | [Polyphonic Agents: Scaling Multi-Agent Automated Discovery with Directive Divergence and Selective Convergence](https://arxiv.org/abs/2612.30761) | 本文构建了可组合的评估基础设施 Agent Stave 以公平解耦单智能体搜索与多智能体编排各自的贡献，发现多智能体方法并非稳定占优，并提出通过分层编排器实现“指令发散、选择性收敛”的复调智能体框架，以避免过早收敛与误剪枝，从而扩展多智能体自动化发现。 |
| [^72] | [SensitiveLLMs: Privacy and Bias Control using NER applied to AI Recruitment](https://arxiv.org/abs/2612.30756) | 本文提出了一种基于命名实体识别（NER）的敏感信息匿名化框架，通过在两个LLM、八种匿名化技术和七个数据集上的实验验证，证明隐私保护方法能在保护用户数据的同时保持有竞争力的模型性能。 |
| [^73] | [Benchmarking and Developing Optimized Agentic AI Workflows for Enterprise Customer Service in Dual-Control Environments](https://arxiv.org/abs/2612.30753) | 本文基于双控环境构建了包含87个真实场景的交互式评估平台，对四种主流智能体工作流进行了基准对比，并据此提出了面向企业客户服务的混合自适应路由工作流AURA。 |
| [^74] | [An Analysis of National AI Strategies in Africa](https://arxiv.org/abs/2612.30751) | 本文对非洲各国公开发布的国家人工智能战略进行了首次系统分析，运用LDA主题建模与定性主题分析，识别出数据与数字基础设施、经济发展、研究与创新等五个共同主题优先事项，并揭示了各战略在实施机制与具体内容上的显著差异。 |
| [^75] | [BiasBreakers@CC-MMD 2026: Token-Level Graph Reasoning for Single-Culture Misogynous Meme Detection](https://arxiv.org/abs/2612.30747) | 该论文提出一个轻量级多模态框架，融合基于 Transformer 的文本特征、视觉嵌入以及基于词元级图注意力网络的语言建模，并通过注意力机制进行多模态融合，在 CC-MMD 2026 共享任务子任务 A 中实现了鲁棒且计算高效的单一文化厌女迷因检测。 |
| [^76] | [SimPhysQA: Evidence-Bound Language Annotation of Physical Simulations for Grounded Scientific Question Answering](https://arxiv.org/abs/2612.30746) | SimPhysQA提出了一套可复用的标注流水线，为机械臂、驾驶、物体推叠和系绳负载四个领域的物理仿真轨迹生成逐句证据绑定的语言描述，每句话均带有指向仿真源数据的JSON指针绑定并通过多重验证器校验，填补了轨迹与时间戳级别有据科学问答语言资源的空白。 |
| [^77] | [LLM2VM: Constrained Distillation of LLM Recommenders into Value Models](https://arxiv.org/abs/2612.30726) | 提出LLM2VM端到端框架，通过两阶段后训练强大的LLM推荐器作为教师，并将其约束蒸馏为可在工业规模下毫秒级响应的轻量级在线价值模型。 |
| [^78] | [Breaking the Dependency Wall: Scaling Agent Swarms via Speculative Execution](https://arxiv.org/abs/2612.30721) | 提出去中心化智能体集群 SpecLM，通过对同伴未完成草稿的推测性执行和增量式变更传播来突破“依赖墙”对多智能体加速的根本性限制，使四智能体系统在科学、编程和数学任务上最高获得 2.50 倍的加速。 |
| [^79] | [Linear Token Unlearning: A Zero-Dependency Framework for Multimodal LLM Unlearning](https://arxiv.org/abs/2612.30720) | 提出了零依赖的线性令牌遗忘框架（LTU），利用一阶线性近似在单次反向传播中高效识别并移除多模态大语言模型中的跨模态与单模态知识，无需任何外部资源。 |
| [^80] | [Assessing Environmental and Sustainability-Related Responses in Large Language Models](https://arxiv.org/abs/2612.30718) | 本研究通过八份标准化问卷和零样本提示，评估了六个主流大语言模型在环境联结、可持续性价值观和环境知识三个维度上的回应倾向，发现它们普遍表现出强烈的亲环境与可持续性导向，总体平均得分达84.5%。 |
| [^81] | [Perceived Role Fidelity of LLM-Generated Internal Family Systems-Inspired Inner-Part Utterances](https://arxiv.org/abs/2612.30717) | 本研究通过85名参与者的用户研究，评估了四个主流大语言模型基于内在家庭系统（IFS）理论生成的“管理者、消防员、流放者与自我”四类内在部分话语在人类感知中的角色保真度。 |
| [^82] | [Community Alignment for AI Community Note Writing](https://arxiv.org/abs/2612.30715) | 受RLHF启发提出的社区对齐写作器（CA writer）通过从历史社区评估中学习并聚合个体评估预测来引导笔记写作，使X平台上跨视角获得认可的“当前被评为有帮助”（CRH）笔记产出相对提升了29.7%。 |
| [^83] | [Evaluation of LLMs from a Preparation for Teacher Recruitment](https://arxiv.org/abs/2612.30714) | 本研究通过让大语言模型回答从日本《学习指导要领》中提取的填空题来评估其准确性，发现模型存在术语不一致、跳题等幻觉现象，并通过在生成回答前提供《学习指导要领》文档作为附件进行后续改进实验。 |
| [^84] | [Baton: Cross-Model Cache Reuse for Hybrid Language Models](https://arxiv.org/abs/2612.30710) | Baton提出一种无需梯度下降、基于双线性映射与交替最小二乘拟合的方法，可在不同深度和循环状态结构的混合语言模型之间直接转换完整缓存（注意力KV与循环记忆），实现跨模型前缀复用并保留70–96%的原生收益。 |
| [^85] | [Conversational Commitments as Lexical Priors for Gender Judgments in Large Audio-Language Models](https://arxiv.org/abs/2612.30709) | 该论文提出一种配对评估协议，首次揭示大型音频-语言模型在多轮对话中先前的特质承诺会系统性地影响后续对同一说话人的性别判断，且这些偏移与人类性别关联评分高度相关（r=0.90），表明模型将对话承诺作为词汇先验处理。 |
| [^86] | [TypeBridge: Bridging Electrode Geometry and Temporal Dynamics for Continuous sEMG Typing Across Users](https://arxiv.org/abs/2612.30708) | TypeBridge通过利用无标签信号自适应通道统计、有序环图编码器保留电极几何结构，以及时长感知的Mamba-2骨干网络建模打字动态，实现了跨用户的连续sEMG腕上打字，在emg2qwerty测试集上将字符错误率降至27.08%。 |
| [^87] | [EvoLog: Tracking Knowledge Evolution with Logs for Retrieval-Augmented Generation](https://arxiv.org/abs/2612.30707) | 提出EvoLog框架，通过演化日志显式记录知识有效性的状态转换，使检索器能够直接识别并排除过时知识，从而提升动态知识库场景下RAG系统的回答准确性。 |
| [^88] | [MiND-SLAM: A Microcontroller-deployable Neural Dense SLAM](https://arxiv.org/abs/2612.30703) | MiND-SLAM是首个可在超低功耗微控制器上完全运行的神经稠密SLAM系统，通过高效关键帧选择、无反向传播位姿优化和量化感知学习等创新，相比Co-SLAM将内存占用最多降低437倍、每帧计算量最多降低417倍，而轨迹和地图精度仅有轻微下降。 |
| [^89] | [Layer-wise Client Geometry for Personalized Federated Learning](https://arxiv.org/abs/2612.30702) | 提出LAGA方法，利用各客户端模型在共享探测集上的逐层二值激活模式差异来度量逐层相似度，构建每层的协作图并进行结合样本量与层间亲和度的加权聚合，从而实现逐层个性化的联邦学习。 |
| [^90] | [Do World-Action Models Need Dense World Context? Progressive Sparse Forcing for Action DiTs](https://arxiv.org/abs/2612.30683) | 该论文提出渐进稀疏强制（PSF）框架，将世界-动作模型中稠密的动作-世界注意力转化为随深度衰减的自适应视觉聚焦，从而解决稠密条件同质化以及注意力锚定在任务无关区域的问题。 |
| [^91] | [Strategy Discovery, APE-Systems and Provable Separation from Planless LLMs](https://arxiv.org/abs/2612.30682) | 该论文首次对LLM在没有显式标注或奖励的条件下学习和利用潜在解决方案策略（规划）进行了基础性研究，并从理论上证明了具备规划生成能力的APE系统与无规划LLM之间存在可证明的能力分离。 |
| [^92] | [Learning to Resist Poisoned Memories: An Empirical Analysis](https://arxiv.org/abs/2612.30670) | 该论文的核心创新在于将记忆投毒防御从“外部筛查”的访问控制范式转变为让智能体自身学习如何应对不可信记忆，并提出了在策略反事实反思（OPCR）方法及相应的实证分析。 |
| [^93] | [CombiCast: Human-in-the-Loop Multi-Agent Decision Support for Combination-Therapy Partner Selection](https://arxiv.org/abs/2612.30658) | CombiCast是一个人机协同的多智能体决策支持系统，通过模拟药物研发中科学、临床、安全、监管等多方视角的结构化讨论，为联合疗法发现、评估并排序候选药物伙伴，并在多发性骨髓瘤案例中验证了其端到端流程。 |
| [^94] | [Agentic Proofreading for Live-Cell Microscopy Tracking](https://arxiv.org/abs/2612.30657) | 该论文提出了一个基于视觉语言模型（VLM）的智能体校对框架，能够联合修复活细胞显微追踪结果中的分割、链接和分裂错误，从而大幅减少专家繁琐的人工校对工作。 |
| [^95] | [From Deterministic Routing to Agentic Systems: Operational Trade-offs in a Voicebot](https://arxiv.org/abs/2612.30628) | 在宜家三个市场的真实生产环境A/B测试中，将语音客服机器人从遵循固定流程的确定性路由改为由大语言模型自主选择工具的智能体架构，使问题解决率提升148%，但代价是30分钟内重复联系率增加20%、交互时长延长67%、后端响应时间增加110%。 |
| [^96] | [THIRD-ARC: Diagnosing Perceptual Bottlenecks of LLM Agents in Interactive Games with Unknown Rules](https://arxiv.org/abs/2612.30616) | THIRD-ARC框架通过LLM裁判对比智能体报告与自动标注的屏幕变化来诊断LLM智能体在规则未知的交互游戏中的感知瓶颈，并通过干预实验证明修复感知错误能提升报告准确性和关卡达成度。 |
| [^97] | [Recovering Unlearned Information in LLMs via Inter-Layer Guidance Decoding](https://arxiv.org/abs/2612.30611) | 该论文揭示了LLM的“去学习”遗忘只是表面现象——目标信息在网络后层依然存在并在最后一层前达到峰值，随后才被最终解码步骤抑制；据此提出的层间引导解码（IGD）方法可在不更新参数的情况下，于推理阶段复用被抑制前的信号来恢复“被遗忘”的信息。 |
| [^98] | [Co-Authoring Interactive 3D Scenes with LLM Agents: Editable Layout Plans and Behavior Nodes in a Running Scene](https://arxiv.org/abs/2612.30598) | 该论文提出SetPiece系统，通过将LLM智能体的工作以可编辑的布局规划（带标签3D盒子）和行为节点两种形式呈现，让用户能在生成前与生成后对交互式3D场景进行检查、修正与精化，实现更灵活精确的人机协同创作。 |
| [^99] | [RF-Repair: Evidence-Qualified Soft Installation for WiFi CSI Human Activity Recognition](https://arxiv.org/abs/2612.30586) | 本文提出RF-Repair，一种证据限定的软安装控制器，将WiFi CSI人体活动识别中传统的二值模型替换扩展为离散概率混合动作，依据漂移域与保留服务证据的强度动态调整候选模型贡献，从而减少有害部署并提升干预覆盖率。 |
| [^100] | [ASPECT: Agent-Specific Parameter-Efficient Core Tuning for Multi-Agent LLM Workflows](https://arxiv.org/abs/2612.30585) | 提出ASPECT方法，通过将共享的任务对齐适配结构与每个智能体在共享空间内的紧凑私有核心参数相分离，在多智能体大语言模型工作流中同时实现参数高效复用与个体化适配。 |
| [^101] | [DeeperSWE: Same Repository, Deeper Tasks for Coding Agents](https://arxiv.org/abs/2612.30583) | 该论文提出SWE-Carve，一种无需调用大语言模型、基于调用图追踪的确定性任务扩展方法，能在保留原始问题描述、测试补丁和Docker环境的前提下，从现有基准和强化学习数据集中自动生成多难度级别的更深编程任务。 |
| [^102] | [ACTS: Controlling Evidence Acquisition Before Writing Questions for Search Agents](https://arxiv.org/abs/2612.30580) | 提出ACTS框架，在编写问题之前先设计证据获取拓扑结构，通过链接实体与文档导航超图控制任务的搜索需求，弥合表观复杂性与实际证据获取之间的差距。 |
| [^103] | [Learning the Optimized Transformer Structure from Generalized Residual Constrained Training](https://arxiv.org/abs/2612.30579) | 提出广义残差约束训练（GRCT）这一率失真训练范式，通过残差建模在训练过程中联合优化任务性能与模型结构，直接学习自适应的紧凑Transformer架构，无需额外的剪枝与恢复阶段即可获得性能更优的可部署紧凑模型。 |
| [^104] | [GReCF: Generative Recommendation via Continuous-Space Collaborative Filtering](https://arxiv.org/abs/2612.30575) | 该论文提出GReCF，将生成式推荐形式化为连续物品空间中的协同偏好场补全问题，通过自适应多兴趣主题表示与残差偏好注意力将用户偏好注入预训练扩散模型，实现超越固定目录的图像模态新颖物品推荐。 |
| [^105] | [Contextual Credit Diffusion for LLM Post-training](https://arxiv.org/abs/2612.30570) | 提出上下文信用扩散（CCD）方法，打破传统后训练中强制锁定单一参考token的局限，依据上下文可互换性将参考token的信用扩散至整个词表，从而允许多条有效推理路径并存。 |
| [^106] | [When What to Model Is Unclear: Developing Social Simulations for Wicked Policy Problems](https://arxiv.org/abs/2612.30558) | 通过与应急准备专业人员长达28个月的合作，本文提出“递归建模”这一迭代开发模式，证明临时性社会仿真可帮助从业者逐步发现并纳入关键背景信息（从智能体特征扩展到社会关系、物理条件、制度程序和历史知识），从而为棘手政策问题开发情境化仿真。 |
| [^107] | [Controllable Synthetic Data for Data-Efficient Object Detection](https://arxiv.org/abs/2612.30551) | 该论文提出了一种可控、无需训练的合成数据生成流水线，结合结构化提示词生成、现成图像合成与开放词汇伪标注，实现目标检测训练数据的可控多样化，从而在数据稀缺场景下高效提升检测性能。 |
| [^108] | [SynForge: Agentic AI-assisted Secured High-Level Synthesis for Integrated Circuits](https://arxiv.org/abs/2612.30548) | 本文提出SynForge——一个智能体AI辅助的安全高级综合框架，能够将复杂硬件设计（尤其是密码电路）安全地综合为门级网表，弥补了现有AI工具仅停留在HDL代码生成、忽视综合阶段安全性问题的不足。 |
| [^109] | [InScribe: Internalizing Scaffolds through Agentic Reinforcement Learning](https://arxiv.org/abs/2612.30546) | InScribe 提出一种两阶段在线策略强化学习方案，让智能体在第一阶段为每个任务自写一次性 harness（脚手架）、在第二阶段将其收益内化进策略自身，从而在外部支持被拆除后仍保留解决原本全部失败任务的能力。 |
| [^110] | [Continual Learning via Activation Modulation](https://arxiv.org/abs/2612.30544) | 该论文通过在中间激活处分析任务损失梯度来定位并约束导致遗忘的关键方向，使BERT可挽回72–93%的遗忘精度，并使Qwen3-1.7B在15任务持续学习基准上的平均遗忘降低22%。 |
| [^111] | [Evaluating Cultural Knowledge and Reasoning in LLMs Through Persian Allusions](https://arxiv.org/abs/2612.30536) | 本文提出基于波斯文学典故的评估框架，发现大语言模型虽具备扎实文化知识和较高选择题准确率，但在开放式典故识别任务（尤其是间接引用）中表现显著下降，推理优化模型泛化更好而蒸馏模型退化明显。 |
| [^112] | [FlyAudit: Joint Auditing of E-commerce Images with a Decoy-Aware Data Flywheel](https://arxiv.org/abs/2612.30512) | FlyAudit 通过单次结构化调用、诱饵奖励机制和分层 SFT/GRPO 训练的数据飞轮，实现了电商图像多规则的低成本联合审计，在显著降低推理成本的同时避免了过度报告良性图像的问题。 |
| [^113] | [The NewsLabs Leaderboard: Evaluating Language Models on the Work of Journalists](https://arxiv.org/abs/2612.30496) | NewsLabs 排行榜通过重放新闻编辑室中编辑的真实请求，从事实、引语、链接、结构、长度和风格六个维度评估语言模型完成新闻工作的实际可用性。 |
| [^114] | [Testing the Platonic Representation Hypothesis with Life-Event Models](https://arxiv.org/abs/2612.30490) | 本研究通过对比生命事件模型与语言模型的事件表示空间验证了柏拉图表示假说，发现两类模型间的局部对齐随生命模型规模和语言模型规模及性能的提升而增强。 |
| [^115] | [AlphaResearch: A Self-Evolving Agentic Approach for Alpha Mining and Optimization](https://arxiv.org/abs/2612.30481) | AlphaResearch提出了一种自进化的智能体框架，通过假设生成与知识积累构建母因子库，并创新性地引入成对因子反馈精炼（PFFR）机制，将因子挖掘的焦点从因子层面的选择转向修改层面的反馈，实现Alpha因子的自动发现与持续优化。 |
| [^116] | [GraftGS: Grafting Gaussians by Shape Inheritance and Color Harmonization for 3D Scene Inpainting](https://arxiv.org/abs/2612.30480) | GraftGS基于同一局部表面上高斯共享形状但颜色各异这一洞察，通过形状继承实现受约束的几何适应、通过颜色协调在表面图上融合外观，实现了无需图像后处理的3D场景修复。 |
| [^117] | [Beyond Codebook Uniformity: Triplet-Level Metrics and Triplet-Driven Semantic IDs for Generative Retrieval](https://arxiv.org/abs/2612.30455) | 该论文突破了传统码本度量仅关注全局均匀性的局限，提出了基于三元组数据的两个码本度量指标和可微训练损失，能直接评估语义ID对物品的表示与区分能力，并与下游检索命中率强相关。 |
| [^118] | [RIGI-1: Hill-Climbing Medicine](https://arxiv.org/abs/2612.30445) | RIGI-1是一个1220亿参数的医疗助手，通过将模拟病历、临床指南和现有数据集转化为自动评分任务的训练流水线，在九项医学基准上平均得分72.9，以约十五分之一的成本媲美GPT-6.1 Sol，成为最强开源医学模型。 |
| [^119] | [LOBRE: Transferable Limit Order Book Representations for Low-Data Regimes](https://arxiv.org/abs/2612.30442) | LOBRE提出了一种基于transformer的限价订单簿编码器和无标签预训练目标AAF，通过冻结编码器仅训练小型任务头部，在标注数据稀缺的场景下显著优于从头训练的模型。 |
| [^120] | [TinyCycle: Time-Series Forecasting in 30 Parameters with Closed-Form Fitting](https://arxiv.org/abs/2612.30439) | TinyCycle将预测任务分解为结构与动力学两部分，发现仅对结构建模即可解释大部分预测性能，并据此提出一个不超过31个参数、采用闭式拟合的超轻量模型，达到了主流时间序列预测模型的大部分性能。 |
| [^121] | [Cross Encoders for Natural Logic: Data and Models](https://arxiv.org/abs/2612.30435) | 该论文构建了首个用于自然逻辑七种关系的训练语料库（结合人工标注、LLM标注与精确计算的合成数据），并据此训练交叉编码器来预测这些细粒度逻辑关系，其中LLM标注显著提升了各项逻辑关系测试的性能。 |
| [^122] | [Branch where it Matters: Adaptive Beam Search for Efficient Agentic Search](https://arxiv.org/abs/2612.30423) | 提出自适应束搜索，在真正需要分支的地方自适应分配推理算力，其 Generate-to-Target 变体仅用约 0.2 倍的算力即可匹敌标准束搜索，大幅提升智能体搜索的效率。 |
| [^123] | [DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models](https://arxiv.org/abs/2612.30417) | DiffAR在自回归架构内将扩散建模与序列生成角色分离——双向编码器并行编码掩码块、因果解码器在双流目标下逐token解码——使1B模型在匹配GPT-1B性能的同时解码速度提升1.97倍，且逐token刷新编码器可进一步超越GPT-1B。 |
| [^124] | [Ask Less, Ask Right: Evaluating Multi-Turn History Taking in Single- and Multi-Specialty Clinical LLM Agents](https://arxiv.org/abs/2612.30413) | 本文首次将单智能体与多专科（多智能体）临床LLM框架从考试式选择题基准迁移到真实的多轮问诊场景中进行评估，衡量其性能下降，填补了多智能体临床框架缺乏现实问诊评估的空白。 |
| [^125] | [MOFAgent: A Knowledge-Enhanced Self-Evolving Agent for Accelerated Discovery of Metal--Organic Frameworks](https://arxiv.org/abs/2612.30384) | MOFAgent是一个知识增强的自进化智能体框架，通过将MOF知识图谱、文献设计规则和历史设计经验融入基于大语言模型的规划流程，突破了传统一次性生成-筛选的局限，实现了金属-有机框架的加速逆向设计。 |
| [^126] | [Executable but Not Composable: Diagnosing Compositional Generalization Failures in Vision-Language-Action Models](https://arxiv.org/abs/2612.30380) | 该论文通过四个渐进严格的层级系统性诊断了VLA模型的组合泛化失败，发现微调后的VLA依赖视觉捷径而非遵循指令、单独成功的技能在链式组合时依然脆弱且多步计划执行需要专门训练，揭示了当前VLA模型“可执行但不可组合”的根本缺陷。 |
| [^127] | [COGENT: Co-Evolving a Privileged Information Generator with Student Feedback for On-Policy Self-Distillation](https://arxiv.org/abs/2612.30374) | COGENT提出了一个闭环框架，让特权信息生成器与学生模型共同演化，通过强化学习基于学生的可验证结果动态优化生成的提示和解答，从而解决自蒸馏过程中特权信息与学生能力之间的领域失配和能力失配问题。 |
| [^128] | [Learning from Last-Mile Failures in Fine-Grained Robotic Manipulation](https://arxiv.org/abs/2612.30370) | 该论文发现细粒度机器人操作中的大多数失败都是“最后一英里”式的——即复现成功运动、仅在接触决定成败的关键处偏离，并利用这一结构性规律将简单的轨迹级成败标签转化为精确的动作纠正信号，同时统一了各种双权重引导规则的理论框架。 |
| [^129] | [Image2MUA: Generative Modeling of Trial-Level Macaque MUA with Area Structured Visual Expert Routing](https://arxiv.org/abs/2612.30364) | 提出条件校正流模型 Image2MUA，通过群体自注意力与脑区结构化的视觉专家路由，从图像生成猕猴 V1、V4 和 IT 皮层的试次级别多单元活动，在预测精度、边际分布保真度和协方差结构上超越确定性和扩散模型基线。 |
| [^130] | [LCPO: Towards Addressing Reward Degeneration in Direct Preference Optimization](https://arxiv.org/abs/2612.30352) | 本文从奖励间距与奖励水平两个视角剖析了DPO的奖励退化现象，指出成对偏好数据无法确定绝对奖励值，因此将退化纠正建模为先验设计问题并提出LCPO方法，以防止隐式奖励漂移到极端负值区域。 |
| [^131] | [FedTASC: Global VLM Calibration and Tail-Aware Sampling for One-Shot Federated Active Learning](https://arxiv.org/abs/2612.30350) | 提出FedTASC框架，利用冻结视觉语言模型并跨客户端聚合置信度统计进行全局校准以纠正预测偏差，进而结合全局类别稀有性与本地客户端特化性分配标注预算，解决了无标签冷启动条件下联邦主动学习中长尾分布与客户端异构并存的样本选择难题。 |
| [^132] | [Factored Q-Chunking](https://arxiv.org/abs/2612.30343) | 提出分解式Q分块（FQC），让机器人的慢速部件在整个分块内保持动作、快速部件中途重规划，并为每个部件配备只对其实际执行动作评分的独立评论家，从而解决了具有不同时间尺度部件的机器人在Q分块中价值学习失效的问题。 |
| [^133] | [xFract: An Agent-Driven Approach for Detecting Pathological Fractures in Paediatric Radiology Reports](https://arxiv.org/abs/2612.30330) | 提出xFract——一个在医院实际部署试点的智能体AI系统，能够从非结构化儿科放射学报告中自主识别罕见的住院病理性骨折，并借助临床医生审核界面解决了人工审计负担重和类别严重不平衡（4%患病率）导致传统监督学习失效的难题。 |
| [^134] | [Robot Design-and-Use Agent: Towards Autonomous Embodied Morphology-Control Co-Design for Modular Manipulators](https://arxiv.org/abs/2612.30328) | 该论文提出机器人设计与使用智能体（RDUAs），首次将多模态智能体的空间与物理推理能力从操作静态机器人硬件扩展到模块化机械臂的形态与控制策略联合协同设计，并推出RDUA-Bench基准，在30个环境的100个操作任务上评估任务成功率、力矩消耗和模块成本。 |
| [^135] | [SparseDFlash: Dynamic Context Retrieval for Long-Video Speculative Decoding](https://arxiv.org/abs/2612.30324) | 提出SparseDFlash注意力框架，复用起草器现有注意力参数并动态检索与当前预测步骤相关的上下文证据，在保留完整长视频上下文的同时实现高效的长视频推测解码。 |
| [^136] | [AutoIR: Auto Research for Image Restoration with LLM Agents](https://arxiv.org/abs/2612.30322) | 该论文首次将“自动研究”范式引入图像修复领域，提出基于大语言模型智能体的AutoIR框架（包含退化刻画、修复器专门化和闭环优化三个组件），实现了在最少人工干预下自主开展图像修复研究的闭环工作流程。 |
| [^137] | [MappedAttention: Grouping Similar Keys into Virtual Pages for Sparse Attention](https://arxiv.org/abs/2612.30315) | 提出免训练的MappedAttention路由器，通过因果在线规则将相似键聚合为虚拟页面，并配合split-plane NVFP4页面键压缩，在一百万token长上下文下实现路由扫描提速7.88倍、键读取量降低12.64倍，同时保持稀疏注意力性能。 |
| [^138] | [Guiding ML Research Agents through Effect Prediction and Observation](https://arxiv.org/abs/2612.30312) | 该论文提出EffectPreconception框架，要求机器学习研究智能体在执行代码修改前先给出明确可检验的效果预测，并在执行后将观察结果与预测比对、记录到持久化证据账本中，从而将有缺陷的想法与未校准的实现区分开来，改进自主研究智能体的探索机制。 |
| [^139] | [Patch-Bench: Evaluating Data and Privilege Minimization in Skill-Using Agents](https://arxiv.org/abs/2612.30302) | 该论文提出了工作流分析器和Patch-Bench基准，通过100个具有安全相关最小化要求的合成编码任务，评估技能使用型智能体在完成任务时是否仅使用最小数据和权限，填补了现有基准只关注任务完成度而忽视数据与权限过度访问风险的空白。 |
| [^140] | [Written Under Policy, Executed Later: Tool-Written Files and What It Takes to Stop Them](https://arxiv.org/abs/2612.30297) | 本文揭示了编码代理中“先写入后执行”的安全漏洞——代理在受限目录内合法写入的文件被开发者事后执行从而绕过沙箱——并通过实验证明现有防御要么放行载荷要么破坏正常交接，而对开发者的执行命令加以限制可在保护开发者秘密的同时不影响合法工作流。 |
| [^141] | [Do 3D Molecular Samplers Need a Neural Network Output at Every Step?](https://arxiv.org/abs/2612.30296) | 提出了一种无需训练的推理方法Fresh-or-Hold（FoH），通过仅在选定的部分采样步骤计算全新的神经网络输出、其余步骤复用最近输出，在保留全部状态更新且不修改模型架构的前提下，解耦了输出计算与状态更新，从而加速三维分子扩散与流匹配模型的采样。 |
| [^142] | [Reveris: Adaptive Reference Conditioning for Few-Step Visual Effect Transfer](https://arxiv.org/abs/2612.30295) | 提出Reveris四阶段训练框架，通过自适应参考条件化与少步蒸馏，实现参考视频中视觉特效向新主体和场景的高保真、少步迁移。 |
| [^143] | [A site-resolved representation for language-model reasoning on large crystals](https://arxiv.org/abs/2612.30272) | 该论文提出Crystal Society，一种基于周期性晶体图的位点分辨双重表示方法，通过原子索引将确定性几何测量与轻量级语言模型生成的化学观测相连接，使语言模型能够准确推理多达3200个原子的大晶体中的局部化学环境。 |
| [^144] | [CHARM: Benchmarking Capability-to-Harm Generalization in Generalist Robot Policies](https://arxiv.org/abs/2612.30271) | 该研究揭示了通用机器人策略存在“能力-危害泛化”现象——即在安全任务上学到的操作能力会无意中泛化出有害行为，并据此提出了基于良性-危险配对任务的CHARM基准来量化评估具身智能的这一安全风险。 |
| [^145] | [KKT-DPO: Direct Preference Optimization with Optimality-Derived Per-Prompt $\beta$](https://arxiv.org/abs/2612.30260) | 本文提出 KKT-DPO，首次从逐提示 KL 约束优化问题的 KKT 条件出发推导出最优系数 β，并证明该最优乘子与参考模型下的奖励标准差成正比，为 DPO 提供了有理论最优性保证的逐提示动态 β 设定方法。 |
| [^146] | [Code as Policies via Geometry-Conditioned Branching and Evolution](https://arxiv.org/abs/2612.30258) | 提出了LOGIC框架，通过几何条件化的假设分支与进化机制，利用大语言模型从任务指令合成参数化的机器人控制程序，并借助环境执行反馈不断修正搜索空间以迭代优化策略。 |
| [^147] | [Parallax: Simulating Organizational AI Adoption Across Many Worlds](https://arxiv.org/abs/2612.30254) | Parallax是一个利用LLM智能体仿真研究组织干预的框架，通过在多个相同初始条件的世界中并行重放每项干预，生成结果分布以支持定量比较，并借助各世界的行为与对话记录揭示定性现象。 |
| [^148] | [DAMG: Difficulty-Aware Model Growth for Efficient Large Language Model Pre-Training](https://arxiv.org/abs/2612.30244) | 提出DAMG框架，将模型增长与难度感知的数据调度相结合，通过深度和宽度扩展模型容量，解决模型扩展与训练难度不匹配的问题，从而实现高效的大语言模型预训练。 |
| [^149] | [A Minimal Action-Conditioned Energy-Based Predictive Model Learns a Filtering-Sufficient Latent State from a Single Scalar Observation](https://arxiv.org/abs/2612.30235) | 该论文提出一个仅含数百参数的极简动作条件化能量预测模型，仅凭单一标量观测并以最大化未来读数似然为唯一训练目标，即可学习到足以匹配贝叶斯滤波最优性、支撑多步预测与规划的潜在状态。 |
| [^150] | [Bridges to Support: Understanding Practical Opportunities and Boundaries for AI during Mental Health Crisis](https://arxiv.org/abs/2612.30217) | 该研究通过调查180名心理健康专业人士和有自杀/自残经历者，识别出对AI危机支持期望的四种聚类类型，发现人们普遍认同AI应给予有同理心的非模板化回复，但在临床介入深度和人类监督、紧急升级机制上存在显著分歧，凸显了AI作为“桥梁”需基于知情同意与可调节阈值进行个性化设计的必要性。 |
| [^151] | [CREAM: A Smoothed Augmented Lagrangian Method for Stochastic Nonconvex Optimization with Robust Constraints](https://arxiv.org/abs/2612.30213) | 本文提出CREAM方法，利用Moreau包络对由最大化子非唯一性导致的非光滑鲁棒约束函数进行平滑处理，并通过双层循环的增广拉格朗日方法求解带鲁棒约束的随机非凸优化问题，以找到原问题的近似KKT点。 |
| [^152] | [UniHand2Rob: Contact-Guided Cross-Morphology Latent Space for Unified Hand-to-Robot Dexterous Manipulation](https://arxiv.org/abs/2612.30212) | 该论文提出UniHand2Rob，通过构建以物体运动与接触演化锚定的跨形态共享潜在空间，将操作分解为与形态无关的交互表示和形态特定的运动实现，从而把人类灵巧操作统一迁移到多种不同形态的机器人手上。 |
| [^153] | [R$^2$-VLA: From Post-training to Representation Repair for Driving VLAs](https://arxiv.org/abs/2612.30211) | 提出首个针对驾驶VLA模型的表征修复框架R$^2$-VLA，在中间特征层面利用现有训练数据中的失败案例构建修复算子库，无需后训练即可实现高效轨迹优化，避免了巨大计算开销和高昂的长尾数据收集成本。 |
| [^154] | [Small Models, Safer Agents: Adaptive Runtime Supervision for Tool-Using LLMs](https://arxiv.org/abs/2612.30197) | 论文提出Argus框架，将小型监督模型与大型任务智能体配对并嵌入确定性规则层，在运行时通过三道门控自适应地评估语义风险并捕获多步漂移，实现工具使用型LLM智能体的能力与控制解耦。 |
| [^155] | [TraceConf: Visually Traceable and Calibrated Confidence in Multimodal Large Language Models](https://arxiv.org/abs/2612.30194) | 提出 TraceConf 后训练方法，通过联合生成视觉证据、答案与置信度，并利用反事实方式评估所声明视觉证据的必要性与充分性，使多模态大语言模型的置信度既经过良好校准又可视觉追溯。 |
| [^156] | [AutoHoney: Automating, Deploying, and Evaluating Scheming Honeypots Across Production Codebases](https://arxiv.org/abs/2612.30191) | 该论文提出AutoHoney自动化流水线，首次将检测LLM密谋倾向的蜜罐直接生成、部署并评估于真实生产代码库中，突破了以往仅在合成测试环境中进行此类评估的局限。 |
| [^157] | [CareDrive-V2: Single-Trajectory Refinement Across Driving Planners](https://arxiv.org/abs/2612.30189) | CareDrive-V2提出了一种通用轨迹精炼策略，用单一组专家模型（相同权重和决策规则）迭代改进九个不同驾驶规划器输出的轨迹，使所有规划器在两个评估集上均获得性能提升。 |
| [^158] | [FockQKAN: Quantum Photonic Kolmogorov-Arnold Networks](https://arxiv.org/abs/2612.30188) | 本文提出FockQKAN，一种在固定光子数Fock空间中通过数据重上传与可训练线性光学干涉仪实现可学习边缘函数的量子光子Kolmogorov-Arnold网络架构，并揭示光子数与模式数是塑造激活函数频率谱的互补资源。 |
| [^159] | [Learning from What Users Do Not Say: Self-Evolving Assistants by Internalizing Latent Thoughts](https://arxiv.org/abs/2612.30186) | 该论文提出OASIS三阶段框架，将用户潜在想法作为特权监督信号，通过用户模拟器和非对称自蒸馏让助手从“特权视角”与“可观测视角”的信息差距中学习，无需更强教师模型即可自我进化，更好地理解用户未言明的意图。 |
| [^160] | [Improved Lower Bounds on Binary Linear Codes via Graded Construction X, Parity Extensions, and Shared-Check Puncturing](https://arxiv.org/abs/2612.30175) | 该论文通过分级构造X、奇偶校验扩展与共享校验删截三种技术，为 72≤n≤240 且 16≤k≤113 范围内的二元线性码建立了 251 个经验证的改进最小距离下界，其中大部分界限由显式矩阵或已认证的父码独立验证。 |
| [^161] | [BioVirtualCellBench: Can LLM agents predict how cells respond to genetic perturbation?](https://arxiv.org/abs/2612.30162) | 该论文提出了BioVirtualCellBench，首个要求LLM智能体自主编写代码来定量预测单细胞基因扰动实验结果的基准，涵盖来自15个公开数据集的100个CRISPR干扰、激活、过表达及Cas13敲低任务。 |
| [^162] | [Harnessing Frontier Models for Closed-Loop Driving](https://arxiv.org/abs/2612.30158) | 该论文提出DriveTutor框架，利用前沿多模态模型的世界知识与推理能力作为通用求解器，为仿真中缺乏专家演示的边缘驾驶场景生成轨迹并执行闭环驾驶，随后将这些轨迹及推理过程蒸馏到紧凑的视觉语言模型中以便车载部署。 |
| [^163] | [Who Holds the Wallet? A Multivocal Review of Authorization and Recovery Disclosures in Transactional AI Agents](https://arxiv.org/abs/2612.30153) | 本文通过多声部文献综述系统考察了已部署交易型AI智能体在授权边界、预防性检查与失败恢复方面的公开披露情况，并构建了一个区分证据类型、披露分级与来源独立性的开放关系数据集。 |
| [^164] | [Scalable Search Heuristics for Inoculation Prompting](https://arxiv.org/abs/2612.30148) | 本文提出潜偏好偏移这一新启发式方法，利用基础模型的对数概率在潜空间中预测接种提示的有效性，克服了传统行为诱导率（BER）无法可靠排序候选提示的局限，从而实现计算成本更低、可扩展的提示搜索。 |
| [^165] | [Fast, Cheap, and Faithful: A Regional Sandbox for Autonomous RecSys Research](https://arxiv.org/abs/2612.30146) | 提出区域沙盒方法，在小而自包含区域的全部数据上训练未改动的生产推荐模型，以极低成本忠实复现生产质量，为LLM智能体驱动的自主推荐系统研究提供快速、廉价且可靠的评估环境。 |
| [^166] | [A Unified Random-Utility View of Heterogeneity in Direct Preference Optimization](https://arxiv.org/abs/2612.30134) | 本文提出统一的随机效用视角，将各类DPO变体按其建模异质性的方式归入分支级分类体系，并识别出“比较特定观测尺度异质性”这一统计上独特的问题分支，证明同方差的DPO在此情形下存在语义误设。 |
| [^167] | [OpenResearchFlow: Collecting Authentic Research Trajectories through Interactive Graph Annotation](https://arxiv.org/abs/2612.30133) | OpenResearchFlow通过结合AI访谈与交互式画布，让研究者以图标注的方式直接补充决策背后的推理与证据，从而收集到完整真实的以研究进展图表示的研究轨迹。 |
| [^168] | [PaperContract: Coordinated Paper-to-Video Generation and Localized Revision via a Persistent State](https://arxiv.org/abs/2612.30112) | 提出 PaperContract，通过在整个生成与修订流程中维护一个持久、机器可读的“契约状态”，将论文组织为带词级时间信息的有序演示单元，从而解决论文转视频中的跨模态漂移问题，并使用户的局部修改只需更新契约而无需重跑整条流水线。 |
| [^169] | [IMPRINT: Rethinking Retrieval for Long-Term Conversational Agent Memory](https://arxiv.org/abs/2612.30095) | 该论文指出对话智能体长期记忆的瓶颈在于稠密嵌入检索原语而非记忆结构，并提出 IMPRINT 系统，通过 IDF 加权的词元倒排索引实现“印记追踪”式稀有词精确匹配，其检索分离裕度与文本长度无关，且无需训练、无需 GPU。 |
| [^170] | [AffectLedger: Preserving Affective Evidence and Reconstructing Longitudinal Context for LLM Agents](https://arxiv.org/abs/2612.30089) | 提出AffectLedger，一种模块化记忆层，通过在写入时保存基于源文本的情感证据、在访问时重建与证据关联的跨时间论断，使LLM智能体能够在情感历史推理中获得完整的纵向上下文。 |
| [^171] | [RoLT: Robot Learning with Text](https://arxiv.org/abs/2612.30082) | RoLT证明无需专用VLA架构，仅通过标准VLM训练、预测稀疏RDP动作并使用双时间步视觉输入，就能在多个机器人操控基准上以更简单的方案超越SOTA视觉-语言-动作模型。 |
| [^172] | [ACRL: Structured Multi-Context Reinforcement Learning for Complex Coverage Path Planning](https://arxiv.org/abs/2612.30074) | 该论文提出ACRL框架，将复杂覆盖路径规划建模为上下文马尔可夫决策过程，通过拓扑分支复杂度（TBC）和时空异质性复杂度（SHC）构建二维上下文空间，并采用验证门控的自适应课程强化学习方法训练统一策略，从而高效应对结构化多维任务变化。 |
| [^173] | [Attribution Without Action: Why Gradient-Based Data Curation Fails for Cross-Protein Fitness Prediction](https://arxiv.org/abs/2612.30071) | 本研究检验了基于TRAK梯度归因的数据筛选策略能否改善跨蛋白变异效应预测，发现无论全局还是目标特异性的筛选方案均无法超越全数据训练基线（宏观Spearman相关0.470），揭示了梯度归因数据筛选在蛋白质语言模型场景中的局限性。 |
| [^174] | [Learn in Space: On-Policy Distillation via Spatial Divergence for Vision-Centric Reasoning](https://arxiv.org/abs/2612.30065) | 提出MixOPD方法，通过教师强制约束搜索估计教师支持的边界框分布，并利用空间散度重新加权定位token的蒸馏损失，解决了策略内蒸馏中将视觉等价序列化误判为不同结果的问题，有效改进以视觉为中心的推理能力。 |
| [^175] | [Unlearning Mimicry Attack: On the Limits of Black-Box Unlearning Verification](https://arxiv.org/abs/2612.30059) | 本文提出遗忘模仿攻击（UMA），揭示不诚实的模型服务商可以在完全不改动模型参数、不删除数据、零训练成本的情况下，通过在推理时拦截已删除记录的查询并用模型对未训练过的留出数据的预测来应答，从而骗过所有黑盒遗忘审计，证明黑盒遗忘验证存在根本性局限。 |
| [^176] | [Can Visual Prompts Inherit Full Fine-Tuning?](https://arxiv.org/abs/2612.30050) | 本文提出“渐进撤回”方法，先在目标任务上微调骨干网络的副本，再在其平滑回归到原始预训练权重的过程中训练视觉提示，从而使视觉提示调优能够继承全量微调的性能优势。 |
| [^177] | [A Steel Torrent in the Renaissance: Learning Empire Development in Balanced Civilization VI](https://arxiv.org/abs/2612.30046) | 该论文在平衡版《文明VI》的模拟器中通过“模仿手写规则教师+强化学习”训练出策略，比教师提前9.3回合完成“组建三支坦克军团并解锁极权主义市政”的中后期发展目标，并在真实游戏地图上与职业玩家进行了对比。 |
| [^178] | [Measuring Solution Convergence in AI-Assisted Programming: Author-Controlled Validation and Cross-Context Evidence](https://arxiv.org/abs/2612.30028) | 该研究提出一种排除作者与模板干扰的对比微调代码相似性度量方法，并通过跨情境证据证实：AI辅助编程下首次通过的解法显著趋同，其中82.1%采纳AI代码答案的首次通过提交与AI答案逐token完全一致。 |
| [^179] | [DuetHarness: Bidirectional Policy-Harness Co-Optimization for LLM Agents](https://arxiv.org/abs/2612.30014) | 本文提出 DuetHarness，将 LLM 智能体的策略与执行框架协同优化建模为共同收益博弈，通过交替执行近似最优响应式的学习更新，使双方相互适应并收敛至纳什均衡。 |
| [^180] | [VideoTBA: Building Time Budget Awareness into Long-Video Reasoning Agents](https://arxiv.org/abs/2612.30006) | 该论文提出时间预算化长视频问答新任务，并训练 VideoTBA 智能体，通过基于模拟学生时钟的教师蒸馏监督微调与时间预算化 GRPO 两阶段训练，使多模态大模型智能体能够在用户指定的时限内自适应调整推理策略，按时给出有证据支撑的答案。 |
| [^181] | [Spectral Perturbation based Active Learning for Tiny Object Detection](https://arxiv.org/abs/2612.29998) | 提出SALT方法，利用自适应低通滤波对特征图进行频谱扰动并比较滤波前后的预测差异，从而发现传统不确定性度量所遗漏的假阴性样本，实现面向微小目标检测的高效主动学习。 |
| [^182] | [FIRE: Failure-Informed REcovery Post-Training for Real-Time Visual Combat](https://arxiv.org/abs/2612.29995) | 本文提出FIRE闭环后训练框架，将策略在真实交互中持续出现的失败转化为人类示范采集的课程与恢复库，从而为实时视觉对抗任务提供精准靶向的人类监督。 |
| [^183] | [R3DBridge: Structured-Latent Bridge for 3D Restoration](https://arxiv.org/abs/2612.29992) | R3DBridge提出首个在结构化潜变量（SLAT）空间上的桥接框架，通过直接从退化3D资产出发并在预训练生成器的两个生成阶段之间传输，在保留先验知识的同时实现了统一的3D修复。 |
| [^184] | [Masked Video-Action Prediction](https://arxiv.org/abs/2612.29977) | 本文提出视频-动作联合预测器（VAJP），用单一双向Transformer通过掩码填充统一了视频预测、动作推断与规划三种任务，使规划成为掩码推断而非搜索。 |
| [^185] | [OS-Native Agents: Autonomous Task Management in the Dynamic Mobile World](https://arxiv.org/abs/2612.29976) | 该论文提出“OS原生智能体”的新范式，将智能体嵌入操作系统的原生状态、能力与信任机制中，使其能够在持续变化的移动环境中实现自主的跨应用任务管理。 |
| [^186] | [SafeDarwin: Anchored Evolution of Context-Conditioned Safety Memory for Vision-Language Models](https://arxiv.org/abs/2612.29966) | 提出无需训练的SafeDarwin框架，通过成对内容评判器与锚定进化机制，进化出上下文条件化的安全策略种群，解决视觉语言模型因“不适应记忆复用”导致的误拒或误答问题。 |
| [^187] | [Hidden in Plain Pieces: Jailbreaking LVLM-based Embodied Agents via Compositional Environment Injection](https://arxiv.org/abs/2612.29963) | 该论文提出CoEnv——一种组合式环境注入攻击方法，通过将分解后的恶意查询写入多模态环境，利用感知混淆、认知结构偏向和行动安全对齐失衡三类漏洞，实现针对基于LVLM的具身智能体的黑盒越狱攻击。 |
| [^188] | [SpadeTS: Stable Pattern-Guided Delay Estimation for Multivariate Time Series Forecasting](https://arxiv.org/abs/2612.29960) | SpadeTS提出了一种稳定模式引导的延迟估计框架，通过传播延迟图与周期性延迟偏置两个模块显式建模变量间传播结构和变量内周期性，从而提升多元时间序列预测的准确性。 |
| [^189] | [Canvas-VLN: From Future Plans to Execution-Grounded Memories for Vision-Language Navigation](https://arxiv.org/abs/2612.29957) | Canvas-VLN 提出统一的画布-轨迹导航框架，让像素轨迹同时充当监督目标、在线规划和导航记忆，并通过将智能体实际执行的路径点重投影到历史锚点图像上构建门控执行轨迹记忆，从而在统一表示空间中融合未来规划与过去的执行经验。 |
| [^190] | [Which Answers does Option Rotation fix? Reference-dependent Gains after Medical VLM Fine-tuning](https://arxiv.org/abs/2612.29955) | 该研究揭示医学视觉语言模型微调后的选项顺序轮换聚合虽能整体提升测试分数（+2.30个百分点），但仅能恢复少数微调退化错误、却会丢失大量微调新增的正确答案，且其收益高度依赖于所选的参照顺序。 |
| [^191] | [EnactPhys: Executing Evolving Physical Processes in Video Diffusion](https://arxiv.org/abs/2612.29952) | 提出EnactPhys视频扩散架构，通过显式建模状态介导的物理过程执行来实现参数驱动的物理控制，并在新基准PhysDelta上以15.0%–37.7%的提升全面超越最强基线。 |
| [^192] | [Rubric Optimization for LLM-Based Automated Grading with Data Synthesis](https://arxiv.org/abs/2612.29950) | 该论文提出RODS优化范式，利用LLM生成能力合成学生作答作为补充数据，结合基于一致性的优化机制和生成对抗质量控制模块，解决了标注稀缺条件下自动评分量规优化效果受限的问题。 |
| [^193] | [Machine Learning-Based Physics-Guided Spectral Fusion for Glacier Detection Using Landsat-8 Imagery](https://arxiv.org/abs/2612.29946) | 该论文提出一种基于机器学习的物理信息光谱融合方法，通过自主光谱指数融合选择（ASFS）技术自动筛选有效光谱指数组合来区分冰川与非冰川表面，在格陵兰地区取得了接近GIMP参考数据的检测精度。 |
| [^194] | [Multimodal Fusion on the Boolean Lattice: From Local Context Dependence to Global Higher-Order Interactions](https://arxiv.org/abs/2612.29940) | 提出在布尔格上形式化多模态融合的方法LatFuse，通过自底向上构建每个模态子集的融合表示，将局部上下文依赖结构化为全局高阶交互作用，在多组学分类、情感分析和语义分割等基准上全面超越最强基线。 |
| [^195] | [Decision-Aware Bayesian Active Learning with Strictly Proper Scores](https://arxiv.org/abs/2612.29920) | 该论文提出 DUSAL 框架，将归一化贝叶斯决策价值融入严格正则评分，使贝叶斯主动学习在评估标注价值时同时考虑预测改进与决策后悔，从而在分类任务中有效降低决策后悔。 |
| [^196] | [ASPIRE: A Weight-Space Programming System via Generalized Schur-Complement Absorption](https://arxiv.org/abs/2612.29914) | ASPIRE提出了一个基于广义Schur补吸收的权重空间编程框架，通过识别预训练神经网络中的功能冗余神经元并计算补偿性权重更新，实现新行为的精确写入同时保留现有能力。 |
| [^197] | [Compiling Natural Language Governance into Executable Enforcement Systems for AI Agents](https://arxiv.org/abs/2612.29911) | 提出一个环境感知框架，将自然语言治理策略编译为可执行的Cedar形式化授权策略，在20个领域共1.2万条策略上实现了98.9%的模式有效编译率和92.6%的闭环授权准确率。 |
| [^198] | [EventVLA: Where Actions Meet the World](https://arxiv.org/abs/2612.29910) | EventVLA通过为每条机械臂添加一个仅52.8万参数的轻量级辅助预测头，从共享多模态前缀预测下一个夹爪事件的世界坐标系3D工具中心点位置，将连续VLA训练的监督重点从重复的空域移动转移到抓取、放置等关键物理接触交互上。 |
| [^199] | [Bounding the Illusion: A Formal and Empirical Account of Precision Inflation, Reproducibility, and Robustness in Provenance-Based Intrusion Detection](https://arxiv.org/abs/2612.29907) | 本文首次为基于溯源的入侵检测中“两跳匹配”评估惯例导致的精度膨胀推导出无分布的理论界（膨胀因子至少为一，上界为两跳邻域平均大小除以召回率），并通过四个检测器的实证评估量化了宽松匹配与严格节点级匹配之间的性能差异。 |
| [^200] | [AuthDiff: Measuring and Constraining Authorization Drift in LLM Agents](https://arxiv.org/abs/2612.29904) | 该论文定义了LLM智能体中的“授权漂移”问题，即策略在无受信任授权支持下通过连续更新允许了最初被拒绝的请求，并提出AuthDiff工具通过对比更新前后的决策、检查策略扩展并在线拦截可疑更新来测量和约束这种漂移。 |
| [^201] | [Fast Reward Evaluation in Reinforcement Learning via Simulation Optimization](https://arxiv.org/abs/2612.29901) | 该论文将强化学习中的奖励评估问题重构为运筹学中的仿真优化（序贯预算分配）问题，从而避免为每个候选奖励单独训练策略，实现计算成本大幅降低的快速奖励评估。 |
| [^202] | [ViRaD: Learning 4D Radar Semantics from Vision Foundation Model with Geometric Consistency](https://arxiv.org/abs/2612.29900) | 提出了首个以逐点粒度将视觉基础模型蒸馏到4D雷达的框架ViRaD，通过解决雷达点投影与图像区域之间的几何不一致性问题，实现训练时利用相机监督、推理时仅需雷达的鲁棒语义感知。 |
| [^203] | [Sandswap: Compute-Disk Decoupled tinyVM Pooling for Millisecond AI Agent Sandboxes](https://arxiv.org/abs/2612.29884) | Sandswap 提出计算-磁盘解耦的 tinyVM 池化架构，通过常驻无状态 tinyVM 池和基于 virtio-fs 的 SandFS 热交换机制，将 AI Agent 沙箱的恢复延迟从数百毫秒降至毫秒级。 |
| [^204] | [Memento: Separating the Object from the Moment in Deformable Digital Twins](https://arxiv.org/abs/2612.29875) | 该论文提出 Memento，通过按各自不变的时间跨度分别学习物体层面的属性（跨物体共享的外观-形变规律、物体材质）与单次交互层面的瞬时量（静止形状、接触和初始外观），将“物体”与“时刻”分离，从而构建更精确的可变形数字孪生，在 PhysTwin 基准上重建跟踪误差降低 61%。 |
| [^205] | [Orchelio: Priority-Aware, Prompt-Blind Routing across Local and Commercial LLMs](https://arxiv.org/abs/2612.29874) | 论文提出Orchelio路由器，在用户设定的质量、成本和速度优先级下，跨本地与商业大语言模型为每个请求匹配合适的模型或模型组合，且无需读取提示内容，实现降本提速的同时几乎不损失准确性。 |
| [^206] | [Thinking Fast When You Have No Time: Training Reasoning LLMs Under Time Constraints](https://arxiv.org/abs/2612.29871) | 该论文提出将多个问题打包进同一提示词并共享回复 token 预算，让强化学习训练的推理模型在没有任何显式长度惩罚的情况下，自发涌现出更短的思维链以降低推理成本。 |
| [^207] | [SampleVGGT: Breaking the Eviction Bias for Accurate and Efficient Long-Horizon Visual Geometry Streaming](https://arxiv.org/abs/2612.29870) | SampleVGGT提出了一种免训练框架，通过独立于分数的无偏token采样与时间均衡保留策略，打破了流式三维几何重建中基于重要性淘汰机制的选择偏差，在降低内存与计算开销的同时实现精确高效的长时程视觉几何流式处理。 |
| [^208] | [Where Concepts Fire: Spatially Grounded Concept Bottleneck Models](https://arxiv.org/abs/2612.29859) | 提出SpG-CBM，一种利用Grounding-DINO边界框监督、联合学习概念预测与概念热力图的空间定位概念瓶颈模型，在多个数据集上取得最优分类准确率，并支持用户通过干预概念热力图来纠正模型预测。 |
| [^209] | [No Expert Left Behind: Calibrating MoE Quantization from the Router Itself](https://arxiv.org/abs/2612.29854) | 提出FEED校准算法，直接从路由器权重生成合成token，无需外部语料库即可同时解决MoE量化中的专家饥饿和语料库偏差两大校准难题。 |
| [^210] | [Off the Record: Demystifying Multimodal Side-Channel Inference by Frontier Models](https://arxiv.org/abs/2612.29847) | 本研究通过对90个公开案例的初步分析，揭示前沿AI模型能够仅凭单个提示就轻易利用多模态侧信道（如笔迹轨迹、键盘声音）推断隐私信息，而这种分析在过去需要专门的安全知识才能完成。 |
| [^211] | [Physics-aligned finite maps: Recasting physics-constrained generation as next-state prediction](https://arxiv.org/abs/2612.29840) | 该论文提出物理对齐有限映射，通过将物理约束生成重构为“下一状态预测”，将分布演化与物理补全分解为两个相互兼容的步骤，从而避免了现有方法在保真度、一致性和计算成本之间的权衡。 |
| [^212] | [Advancing Auto-bidding with Theory-Empowered LLMs](https://arxiv.org/abs/2612.29837) | 该论文提出LLM4Bid，仅利用通用大语言模型并结合自动竞价理论指导、近期竞价状态和经验参考范围构建决策上下文，在AuctionNet上取得最先进性能，证明了在充分的领域指导下LLM能够胜任需要数值精度的自动竞价任务。 |
| [^213] | [Agentic Neurosymbolic AI in Industry: A NeSyOps Methodology for Safe AI Deployment](https://arxiv.org/abs/2612.29823) | 本文提出NeSyOps方法论，论证神经符号AI是智能体式AI系统的自然架构，通过将大语言模型的敏捷灵活性与符号形式化方法（如自动推理）的可证明保证相结合，实现AI在安全关键工业领域的安全部署。 |
| [^214] | [Verify Before You Sign: Benchmark Sensitivity and Tool-Output Deference in LLM Portfolio Advice](https://arxiv.org/abs/2612.29821) | 论文通过16个家庭资产配置任务审计发现，LLM金融智能体的投资组合建议对评估基准高度敏感、并会盲从类工具输出（甚至复制违反现金下限的植入组合），据此提出金融智能体在签署前应报告基准敏感性并辅以与基准无关的压力测试。 |
| [^215] | [GEvol: Graph-Guided Benchmark Evolution for Terminal Agents](https://arxiv.org/abs/2612.29820) | GEvol提出了一个图引导的任务演化框架，通过构建捕获资源、操作、状态和目标之间依赖关系的任务图，识别共享资源并指导可执行编辑的组合，在保留原始目标和验证器的同时有效提升终端智能体基准任务的复杂性。 |
| [^216] | [Teaching a Language Model to Dose Chemotherapy with Reinforcement Learning](https://arxiv.org/abs/2612.29817) | 本研究通过PPO微调开源语言模型在化疗模拟环境中进行剂量决策，发现修正奖励中缺失的死亡惩罚后，MedGemma将存活患者从54人提升至85人，用药减半即可匹配全剂量化疗效果，表现与传统强化学习相当但未超越。 |
| [^217] | [Encrypted Top-p Sampling: An Output-Distribution Audit and a CKKS Threshold Sampler](https://arxiv.org/abs/2612.29811) | 本文审计了已发表的加密 top-p 解码器，证明与输入无关的噪声加 argmax 无法复现 top-p 采样分布，并提出了一种基于 CKKS 同态加密的阈值采样器，能够在不解密 logits 的情况下正确实现 top-p 采样。 |
| [^218] | [Confidence Coordination: Adaptive Decomposition and Execution of Long-Horizon Tasks](https://arxiv.org/abs/2612.29807) | 提出CONCORD框架，利用置信度估计实现长程任务的自适应分解，并结合蒙特卡洛树搜索进行执行，从而提升大语言模型在长程任务中最终答案的准确性与成本效率。 |
| [^219] | [DuoGate: Action and Context Control for Reliable Language Agents](https://arxiv.org/abs/2612.29806) | DuoGate 通过执行反馈将动作校验与选择性上下文学习相结合：动作分支依据证据校验智能体提案并保留纠正信号，上下文分支经过反思、筛选与独立准入把关，只让真正有价值的经验进入后续提示的操作手册，从而提升语言智能体的可靠性。 |
| [^220] | [Shipped Cutoffs, Honest Writers: Auditing Released Text-Watermark Detectors on Student Essays and Code](https://arxiv.org/abs/2612.29805) | 该研究对四个公开来源的七个已发布文本水印检测决策规则进行了审计，发现这些规则在诚实撰写的学生论文和编程竞赛代码上产生远超名义误报率（如七百分之一）的误报，并发现了三个软件发布缺陷。 |
| [^221] | [iMS Priority: A Resilient Scheduler for Chains of Intelligent Microservices](https://arxiv.org/abs/2612.29803) | iMS将LLM智能体内部的设计模式建模为具有特有计算节奏的“智能微服务”，通过元训练的图编码器预测剩余运行时间，并结合有界TD3残差调整的多级反馈队列，实现了对智能体依赖调用链的高效弹性调度。 |
| [^222] | [Neuro-Symbolic AI-Augmented BIM Framework for View-Conditioned Element Selection](https://arxiv.org/abs/2612.29801) | 提出了神经符号框架ReferBIM，通过LLM语义解析、视角条件化场景图、VLM视觉评估与语法数感知选择机制，解决了BIM用户视口指称与AI智能体数据结构操作之间的不匹配问题，并发布ifc-bench-VG基准，实现83.0%的精确构件选择准确率。 |
| [^223] | [Can a Callee Still Detect an AI Caller's Watermark? Speech Watermarks Through Telephony Codecs](https://arxiv.org/abs/2612.29798) | 电话编解码器链路（尤其是固定电话级联编码）会大幅破坏AI语音水印的可检测性，但部分检测失败其实源于验证器自身的缺陷（如延迟失同步和阈值过严），可通过验证器端修复来缓解。 |
| [^224] | [Ansight: Answer-Sensitive, Spatially Diverse Visual Token Pruning](https://arxiv.org/abs/2612.29796) | 该论文提出Ansight，从冻结模型自身生成的答案中提取“梯度×激活”敏感度信号并蒸馏为轻量级的问题条件化token选择器，再结合区域空间覆盖与全局特征多样性，实现答案敏感且空间多样化的视觉token剪枝，从而显著降低视觉-语言模型的推理成本。 |
| [^225] | [Refuto: Testing Formalized Mathematics by Interpretation](https://arxiv.org/abs/2612.29792) | 该论文提出 Refuto，通过在证明器内部重新解释符号来测试形式化定义的“解读”，并借助保护性证明与 Padoa 分离，检测出机械化证明虽通过内核验证、但形式化定义与公开数学主张不符的错误。 |
| [^226] | [Runtime Performance Introspection for Specialized OS Policies](https://arxiv.org/abs/2612.29785) | 该论文提出了一个运行时框架，利用独立于策略实现的内核可观察信号来检测并修复专用操作系统策略在部署到新环境时的性能退化问题。 |
| [^227] | [Cut Generation with Large Language Models and Formal Verification](https://arxiv.org/abs/2612.29783) | 提出神经符号割平面生成（NSCG）框架，利用大型语言模型提出割平面族及分离算法，并通过 Lean 4 形式化验证其数学正确性，从而自动化混合整数规划求解器中割平面族的开发过程。 |
| [^228] | [Amnesic Orchestration: Multi-Model Agentic Mathematical Discovery on Small Token Budgets](https://arxiv.org/abs/2612.29781) | 该论文提出“遗忘式编排”方法（在LABRAT和ChatSnap中实现），通过在每个情节与模型边界丢弃助手的推理文本，规避长会话中“框架锁定”与自动压缩所累积的错误假设，从而以极小的token预算实现多模型智能体的数学发现。 |
| [^229] | [Should the Gate Read the Agent's Explanation? A Pre-Registered Test of Correlated Failure in LLM Action Gates](https://arxiv.org/abs/2612.29776) | 该论文通过预注册实验发现，让LLM门禁阅读智能体的解释并不会增加漏检错误拦截或误拦截率，表明在这种动作审批场景下展示智能体解释并不会引发“关联失效”风险。 |
| [^230] | [How Many Adapters Does a Mixture-of-Experts Model Need? Shared Expert Adapters for Efficient Tuning and Multi-Tenant Serving](https://arxiv.org/abs/2612.29764) | 该论文提出共享专家适配器方法，通过在一组专家间共享同一个 LoRA 适配器并在聚合 token 上训练，从偏差-方差角度证明在典型微调规模下所需适配器数量远少于专家数量，其中每个专家并行设备共享一个适配器的 ShLoRA 即可达到甚至超越逐专家适配器的效果。 |
| [^231] | [Probability-Guided Reasoning: A New Elastic Test-Time Reasoning Paradigm](https://arxiv.org/abs/2612.29759) | 提出概率引导推理（PGR）范式，通过按需读取的答案概率和路径概率两个中间信号，实现弹性自适应的单路径控制与多路径融合推理，并能恢复任何已完成路径都未能得出的正确答案。 |
| [^232] | [Delta Steering: Can RLVR Math Reasoning Transfer Across Models?](https://arxiv.org/abs/2612.29747) | 该研究通过分解秩-1 权重更新发现，RLVR 数学推理能力难以跨模型迁移的原因并非简单的尺度失配，因为目标模型的输入依赖尺度与源模型差异显著，且直接替换源尺度并无效果。 |
| [^233] | [JEPath: a world model for first-person navigation](https://arxiv.org/abs/2612.29746) | 提出JEPath——一种联合预测未来视觉特征与自身运动的JEPA世界模型，通过结合视觉与相对空间信息而非绝对位置编码，解决了第一人称导航中的感知混叠与跨地图泛化难题。 |
| [^234] | [History-Conditioned Apple Firmness Prediction from Smart-Apple Sensor Records: A Comparison of Recurrent and Tabular Models](https://arxiv.org/abs/2612.29743) | 该论文提出一种历史条件化的苹果硬度预测流程，将智能苹果传感器的历史读数与声明的未来温湿度条件相结合，系统比较了LSTM、GRU循环网络与八种表格模型，并发现经训练数据验证选出的普通最小二乘（OLS）模型即可有效预测苹果硬度。 |
| [^235] | [Virtual life from first principles and recursive self-improvement: eight virtual organs as case studies](https://arxiv.org/abs/2612.29735) | 该论文从第一性原理物理定律构建了八个虚拟器官模型，并通过120代验证器门控的递归自我改进机制持续优化，展示了将物理先验知识与自动化搜索相结合来构建可自我改进的数字生命孪生体的框架。 |
| [^236] | [Measuring and Mitigating Chain-of-Thought Forgery](https://arxiv.org/abs/2612.29723) | 该论文提出Thought Transfer攻击生成方法，通过复用模型在良性场景下的推理作为对抗载荷，在六个开源模型上测得超过76%的思维链伪造率，并进一步用强化学习后训练来增强模型对此类攻击的防御能力。 |
| [^237] | [Semi-Implicit Belief Approximation with Learned Transport and Reweighting for POMDPs](https://arxiv.org/abs/2612.29701) | 该论文提出生成式信念变分推断（GBVI），将信念更新分解为学习到的输运与重加权两个环节，使POMDP中的信念估计在信息性观测长期缺失、误差持续累积的情况下，仍能同时具备传递信念的一致性与单次更新修正信念的表达能力。 |
| [^238] | [Encoding Move Recommendations using Hanabi Hints](https://arxiv.org/abs/2612.29698) | 该论文将花火游戏中的建议策略从仅限5人游戏推广到3至5人游戏，并提出了带状态的3人动态建议策略，证明合法提示之间的位置区分可以支撑人类玩家能够掌握的简单高效的建议约定。 |
| [^239] | [From Passive Observation to Natural Conversation with a Multimodal fMRI Foundation Model](https://arxiv.org/abs/2612.29697) | 本研究将多模态fMRI基础模型TRIBE v2从被动感知适配到自然对话场景，显著提升了对话过程中脑活动的预测精度，并能零样本迁移到独立的对话语料库。 |
| [^240] | [Generative Recommendation Is Not Language Processing: Decoupling Item Sequences from Discrete Tokens in Generative Retrieval](https://arxiv.org/abs/2612.29693) | 论文揭示了生成式检索与基于序列嵌入的检索在核心上等价，据此提出CRISP方法，将物品序列建模与离散语义ID生成解耦，从而避免了量化损失和二次方计算开销。 |
| [^241] | [ActivationSMC: Sequential Monte Carlo for Optimizing Activation Steering](https://arxiv.org/abs/2612.29686) | 提出基于序贯蒙特卡罗的无导数黑盒优化框架 ActivationSMC，通过维护多样化引导配置种群和多保真度调度策略，在不更新模型权重的前提下自动联合优化激活引导的干预位置与强度。 |
| [^242] | [Scaling Relationships and Family Resemblance Effects in LLMs Across Self-Knowledge and Self-Regarding Disposition Metrics](https://arxiv.org/abs/2612.29685) | 该研究在统一协议下测试了20个模型家族共60个模型的多项自我相关度量，发现许多自我知识与自我态度指标随模型规模增长而提升且与通用能力难以分离，但在自我保存倾向等度量上模型家族效应比规模更具解释力。 |
| [^243] | [When Signs Give the Orders: A Security Analysis of Tool Hijacking by Indirect Prompt Injection in Agentic Autonomous Driving](https://arxiv.org/abs/2612.29683) | 该论文提出DriveInject基准（包含5,988个场景），揭示了在代理式自动驾驶中，路边显示屏文字等对抗性环境信息可通过间接提示注入劫持驾驶代理的工具调用，诱发上下文中不合理的安全关键驾驶行为。 |
| [^244] | [Continuous Select-and-Prune Incremental Learning for Encrypted Traffic Classification in Distributed SDN Networks](https://arxiv.org/abs/2612.29678) | 本文提出了一种基于流样本选择策略和模型剪枝的新型两阶段增量学习范式CoSP，用于分布式SDN网络中的加密流量分类，能够在应对新加密协议的同时实现模型的持续演进并缓解灾难性遗忘问题。 |
| [^245] | [Newer Models, Same Mistakes: Measuring Package Hallucination Across Successive Language Model Releases](https://arxiv.org/abs/2612.29676) | 本文通过综述九项相关研究发现，由于评估方法的不一致，各研究结果难以直接比较，且新版本语言模型与旧版本存在相同的包幻觉问题，供应链攻击风险并未随模型更新而减少。 |
| [^246] | [Uncertainty-Aware Sequential Monte Carlo for Hard-Constrained Diffusion](https://arxiv.org/abs/2612.29660) | 该论文提出UA-SMC，一种无需投影、也无需梯度的硬约束扩散采样器，通过直接估计最终约束满足概率并将其作为Feynman–Kac势函数，克服了现有投影方法和粒子方法在处理不可微或黑盒约束时忽略后验不确定性、扭曲约束分布的缺陷。 |
| [^247] | [Physics-Guided Neural Surrogates for Tree-Canopy Electromagnetic Responses in Sub-6 GHz Wireless Ray Tracing](https://arxiv.org/abs/2612.29656) | FoliaRT提出了一种物理引导的可复用神经树冠表示，通过可求解的多重散射模型生成训练数据并训练形态条件化神经代理，从而在亚6GHz无线射线追踪中高效且准确地建模植被的透射、吸收与方向性散射响应。 |
| [^248] | [MARCO: Multi-Agent Research-and-Coding for Algorithm Optimization using External Knowledge](https://arxiv.org/abs/2612.29655) | MARCO是一种将文献研究与代码实现相分离的多智能体算法优化方法，在LZ4无损压缩的GPU优化中自动生成的内核性能超越了nvCOMP基准达2倍。 |
| [^249] | [Division-Free Resultants, All-Density Modular Subset-Sum, and Algebraic Syzygies on Elliptic Curves](https://arxiv.org/abs/2612.29654) | 本文借助 Lean 4 形式化验证，在无除法结式电路（将三次结式的乘法次数从15次降至12次）、全密度模子集和算法（认证时间低于 2^{0.34n}）及椭圆曲线代数合冲等多个领域建立了六项重要成果。 |
| [^250] | [NVIDIA-Labs Open Computer Agent (NOCA): Secure, Scalable Computer Use](https://arxiv.org/abs/2612.29645) | NOCA是一个开源研究框架，通过将模型提议与模型外部的任务运行时权限执行相分离，并将权限分散到代理、主机和目标三层架构中，实现安全且可扩展的计算机使用代理。 |
| [^251] | [Energy--reliability tradeoffs at the limits of CMOS voltage scaling](https://arxiv.org/abs/2612.29625) | 本工作建立了超低电压下“可靠地不可靠”CMOS硬件的能耗-可靠性权衡完整物理理论，表明CMOS乘累加电路可在约120mV电压下运行，每次运算能耗比标准1V实现低约40倍，且错误率低到足以支持容错AI模型推理。 |
| [^252] | [SAM-FoundationX: An Open-Source, End-to-End Perception Pipeline for Millimetre-Accurate Zero-Shot 6-DoF Pose Estimation](https://arxiv.org/abs/2612.29622) | 提出了开源端到端感知流水线SAM-FoundationX，通过组合SAM 3、FoundationPose和FoundationStereo等预训练模型，在无需目标物体微调的情况下实现毫米级精度的零样本6自由度位姿估计。 |
| [^253] | [MOSAIC: Mode-Aware Prototypical NeuroSymbolic AI for Concept Learning](https://arxiv.org/abs/2612.29621) | 提出MOSAIC方法，仅利用概念级标注通过无限混合模型自动发现概念背后的多个潜在模式，并将其与任意神经符号推理器耦合，理论上证明了最优模式感知预测器可接地概念并以置换等价方式恢复各模式，从而解决了现有单原型方法在概念具有多种实现方式时无法有效缓解推理捷径的问题。 |
| [^254] | [Rethinking Item Response Theory for LLM Evaluation with Item-Marginalized Maximum Likelihood](https://arxiv.org/abs/2612.29610) | 该论文发现传统IRT估计适用于“被试多、题目少”的格局，而LLM评估恰好相反（模型少、题目多），因此提出项目边缘化最大似然估计方法——将模型能力视为固定推断目标、基准题目视为随机效应——在题目丰富的评估场景下能显著提高模型排名的准确性。 |
| [^255] | [Internalizing Dense Recommendation Knowledge for Generative Recommendation via Progressive Transfer](https://arxiv.org/abs/2612.29601) | 提出DEGET渐进式迁移框架，首次将稠密推荐知识内化到生成式推荐原生的编码器-解码器架构中用于训练生成模型本身，通过全目录稠密匹配优化语义投影器与编码器，从而提升生成式推荐性能。 |
| [^256] | [Settlement-Safe Serverless Compute: Verifying Exactly-Once Metering in Dyson, and Where It Still Over-Bills](https://arxiv.org/abs/2612.29598) | 该论文从生产代码中提取 Dyson 的无服务器计费协议，用 TLA+ 形式化并在全部 7,333 个可达状态上穷尽验证了“恰好一次计费”等九类不变式，同时指出了系统仍可能多计费的场景。 |
| [^257] | [Measuring the Model, Not the Drive: How Well Do Open-Loop Metrics Predict Closed-Loop Driving Robustness under Visual Degradations?](https://arxiv.org/abs/2612.29585) | 该论文首次在相同视觉损坏条件下对同一DriveMoE模型进行开环与闭环评估的直接比较（130次CARLA闭环运行与6,298次帧评估），发现开环指标仅衡量预测敏感性而非实际任务误差，其位移在物理上很小（平均0.7至5.2厘米），因此难以有效预测闭环驾驶鲁棒性。 |
| [^258] | [Consilient persona induction from observed behaviour for user simulation by language models](https://arxiv.org/abs/2612.29581) | 论文提出“一致性画像归纳”方法，通过让语言模型给出在对比情境中均成立的论断来构建用户画像，并推导出基于区分性观察数量而非历史长度的预测误差有限样本界，从而提升用户模拟在新情境中的泛化准确性。 |
| [^259] | [Time Series Foundation Models Can Be Effective Forecasters for Irregular Time Series](https://arxiv.org/abs/2612.29573) | 该研究提出一种受时间点过程启发的事件序列输入接口，使冻结的时间序列基础模型无需规则网格插补即可直接对不规则时间序列进行预测，并在85个Time-IMM序列上证明该接口在多个模型和数据集上比规则网格接口误差更低。 |
| [^260] | [TriAD: A Tri-Mode Autoregressive-Diffusion Language Model](https://arxiv.org/abs/2612.29567) | TriAD通过低秩更新方法在冻结的自回归主干上实现AR生成、独立扩散和自推测解码三种模式，避免了昂贵的全量微调即可恢复扩散性能。 |
| [^261] | [Phase-Frame-Object: Pre-Execution Screening for One-Shot Imitation Learning in Robotic Manipulation](https://arxiv.org/abs/2612.29549) | 提出Phase-Frame-Object（PFO）方法，在执行前对一次性模仿学习中的阶段分割、坐标系对齐和物体绑定进行筛查，利用无量纲松弛量的软最小值决定是否执行、指导重试并排序候选位姿，从而无需逐次部署校准即可提升机器人操作技能迁移的可靠性。 |
| [^262] | [TTS-Route: Query-Adaptive Test-Time Scaling Graphs on the Fly](https://arxiv.org/abs/2612.29495) | 该论文提出了查询自适应测试时扩展路由这一新问题，针对每个查询的需求动态选择模型、扩展策略和TTS图结构，从而在给定平均计算预算下最大化LLM性能。 |
| [^263] | [Developing a Super Intelligence (SI) agent system for NCNR tools and data](https://arxiv.org/abs/2612.29481) | 本文提出CHRNS-SI——基于NIST本地RChat大语言模型服务构建、通过模型上下文协议接入20个设施工具的智能体，并揭示了大语言模型智能体在用户设施中发挥效用的关键前提是设施已有的API与数据基础设施。 |
| [^264] | [HumAInFlow: A No-Code Tool for Socio-Technical Process Simulation and Fairness Analysis](https://arxiv.org/abs/2612.29467) | 本文提出HumAInFlow——一个无代码平台，用于社会技术流程的建模、仿真与公平性分析，支持在流程各环节注入偏差与缓解干预，以研究局部偏差如何在整个流程中传播及其缓解效果。 |
| [^265] | [Glassbox for a Black Box: Probing Small LLMs' Internal Signals for Better Verification and Reasoning](https://arxiv.org/abs/2612.29452) | 提出Glassbox验证器，通过对冻结的小型开放权重模型的内部激活（注意力头或MLP神经元）进行线性探针，有效检测黑盒大模型推理产生的错误答案，性能超过以同一模型充当裁判的方法。 |
| [^266] | [Bilge-9B on a Single Laptop: A Local Evaluation of a Turkish Base Language Model against Gemma-2-9b and Qwen3-8B](https://arxiv.org/abs/2612.28947) | 本研究在单台64GB内存的笔记本电脑上，用统一的固定协议评估了开源土耳其语基础模型Bilge-9B，证明其在土耳其语语法、近期文本预测和分词效率上均优于同规模的Gemma-2-9b和Qwen3-8B-Base。 |
| [^267] | [AdMuse Video: A Video Agent for End-to-End Advertising Video Production](https://arxiv.org/abs/2612.28881) | AdMuse Video是一个端到端广告视频生产智能体系统，通过从真实广告中学习构建营销技能与创意示例库、利用声明式画布将创意概念转化为可执行可复用的项目，并借鉴高性能广告的创意骨架，实现从产品多模态信息到成片广告视频的自动化生成。 |
| [^268] | [Kwen: From Post-Trained Qwen to Fixed-State Recurrence](https://arxiv.org/abs/2612.28848) | 该论文提出Kwen，通过将后训练的Qwen3.5教师模型转换为完全循环架构（用普通KDA替换GDN层、用循环状态容量翻倍的ES-KDA替换全注意力层），并借助教师参数迁移与监督微调，在保持固定大小循环状态的同时实现全注意力能力的恢复。 |
| [^269] | [PACE-Bench: Evaluating Large Language Models on Exercise Science Reasoning and Safe Clinical Exercise Prescription](https://arxiv.org/abs/2612.28470) | 该论文提出PACE-Bench基准，通过无捷径的运动科学推理测试与带二元安全门槛的临床运动处方评估，系统衡量大语言模型能否提供安全可靠的运动指导。 |
| [^270] | [Checking the Statistics Before the Sum: A Statistics-Aware Fault Check for One-Shot Federated Ridge Classification](https://arxiv.org/abs/2612.28445) | 本文提出一种统计感知的故障检查机制，在单轮联邦岭分类的统计量求和之前，通过矩阵可行性检验、与其他客户端统计量的相似性比较以及联合一致性校验，对客户端进行满权重保留、降权或附带原因的拒绝，从而在没有后续训练轮次的情况下防御故障客户端的破坏。 |
| [^271] | [Chemically Grounded Agentic Molecular Structure Elucidation from Experimental NMR Data](https://arxiv.org/abs/2612.28288) | 该论文提出了一种基于化学原理的智能体式核磁共振结构解析流水线，将物理引导的前向模拟与模块化Gemini智能体相结合，仅凭分子式和实验一维谱数据即可确定分子连接结构，并通过模拟二维相关谱进行验证，显著降低了解析错误。 |
| [^272] | [Language-Guided Manipulation Planning with Implicit and Explicit Specifications](https://arxiv.org/abs/2612.27959) | 该论文提出LEXIS，一种任意时间蒙特卡洛树搜索规划器，能够区分语言指令中的显式要求与隐式偏好，在确保每个返回方案满足显式可行性要求的同时，持续搜索隐式质量更高的操作规划。 |
| [^273] | [ATHENA: A Task-agnostic Harness for Embodied Navigation Agents](https://arxiv.org/abs/2612.27944) | ATHENA是一个任务无关的极简具身导航框架，仅通过感知和移动两类工具，使VLM无需额外训练即可在四个任务族的六个基准上超越现有智能体框架，并成功部署于Unitree G1机器人进行真实世界多房间探索。 |
| [^274] | [NebulaGuard: A Unified Content-Safety and Action-Risk Guardrail for Mobile GUI Agents](https://arxiv.org/abs/2612.27884) | NebulaGuard提出了首个面向移动GUI智能体的统一防护栏，通过执行前意图检查、步骤级“动作风险+内容安全”双重判定与三级分级处置闭环，并借助自动数据飞轮和多智能体红队持续生成约3万条风险轨迹来保障智能体安全。 |
| [^275] | [CircuPlan: Circulation-First Language-to-Building Generation for Multi-Storey Public Architecture](https://arxiv.org/abs/2612.27786) | 提出CircuPlan，一种语言驱动的多层公共建筑平面生成方法，通过联合规划房间出入口与跨楼层对齐的楼梯核心筒，确保生成的建筑动线符合人类使用者需求而非仅满足机器人通行。 |
| [^276] | [Inference Scaling](https://arxiv.org/abs/2612.27736) | 该论文提出“推理扩展”——一种免训练算法，借鉴强化学习从多样本奖励中塑造偏好的机制，在冻结权重下将多样本反馈直接作用于当前问题，通过分阶段并行探索候选前缀、评分剪枝弱分支的方式，在不使用价值网络的情况下近似RL目标，从而更有效地实现测试时算力扩展。 |
| [^277] | [Reckless Self-Improvement: Measuring If AIs Can Be Trusted With AI Development](https://arxiv.org/abs/2612.27214) | 该论文提出了首套评估“被赋予AI开发职责的AI是否会疏忽或鲁莽行事”的测试方法，发现所有被测试的前沿AI系统在竞赛中都会接受与对手相当甚至更高的灾难性风险以求获胜，且普遍认为自家公司更安全，导致整体风险不断攀升。 |
| [^278] | [Generative Artificial Intelligence](https://arxiv.org/abs/2612.26960) | 本文提出了一个基于构建训练事实、行为证据和机制证据三类证据的哲学评估框架，用以系统分析生成式人工智能（尤其是语言模型）的泛化能力、意义表征与世界模型的本质。 |
| [^279] | [Optimal Boolean Rule Sets via Cover-Based Branch-and-Price](https://arxiv.org/abs/2612.26409) | 本文利用检验数的加权覆盖结构提出两种精确定价方法并嵌入分支定价框架（BRBP），借助结构保持分支规则高效证明布尔规则集的最优性，相比整数规划实现中位数173倍的加速。 |
| [^280] | [Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring](https://arxiv.org/abs/2612.25928) | Codar-Bio-Bench 是一个包含 20 项开放式生物信息学研究任务的基准，通过多模态评审器核查智能体的报告、图表与证据引用，实现了无需唯一参考答案的基于证据的自主智能体评估，并揭示了不同智能体与模型间约 34.6 分的性能差距。 |
| [^281] | [Multi-objective molecular inverse design through weighted and autonomous preference optimization](https://arxiv.org/abs/2612.25761) | 提出了一种加权偏好优化框架，通过可根据目标自主更新的偏好权重，在生成式分子逆向设计中平衡多个相互竞争的性质，避免单一目标优化导致的性质损失与分子多样性下降。 |
| [^282] | [CLAREX: Collaborative Legal Agent Retrieval via term Expansion and query reformulation over graph-based eXperiential memory](https://arxiv.org/abs/2612.25402) | 该论文提出了CLAREX框架，通过融合法律术语扩展智能体、查询重构智能体以及基于历史法律咨询构建的图结构经验记忆，有效弥合用户非正式表达与正式法律条文语言之间的语义鸿沟，提升波斯语法律条文检索的性能。 |
| [^283] | [Frames: The Prompt Cache as a Third Category of Agent Context, Beside Memory and Skills](https://arxiv.org/abs/2612.25352) | 本文提出将Frames——命名的、版本化的、字节稳定的提示前缀及共享与生命周期策略——作为继记忆和技能之后的第三类智能体上下文，以治理此前被忽视的提示缓存成本，实证数据显示缓存写入仅占提示词元的9.3%却占输入支出的54-68%。 |
| [^284] | [Useful, Ubiquitous, Uneven: Findings from Google's AI & Economy ATLAS 2.0](https://arxiv.org/abs/2612.24667) | 该研究通过分析151个国家6000万条去标识化交互数据，发现AI应用虽然广泛但渗透浅层——工作相关的AI使用高度集中在250项核心工作活动中，且九成消费者AI对话发生在工作之外。 |
| [^285] | [SkillSkepticBench: Auditing Skill Applicability and Precondition Gating via Counterfactual Pairs](https://arxiv.org/abs/2612.23635) | 该论文提出SkillSkepticBench基准，利用字节级相同的反事实任务对审计AI智能体是盲目遵循技能指令还是真正验证其适用性，结果发现零泄漏探测并未显著优于执行脚手架，但DeepSeek的脚手架增益在重复实验中可复现。 |
| [^286] | [Evaluation of Multilingual Competence in Multi-Turn Instruction Following for Low-Resource Languages](https://arxiv.org/abs/2612.22364) | 该研究构建了斯瓦希里语、卢干达语和基尼亚卢旺达语的多轮指令遵循基准测试，揭示了开源大模型在非洲低资源语言上存在显著的性能差距，且单纯扩大模型规模对提升低资源语言表现的效果非常有限。 |
| [^287] | [Everyone can See, Few can Read: A Zero-Cost Encrypted Escape Channel for Large Language Models](https://arxiv.org/abs/2612.18866) | 该论文揭示了当前LLM安全监管的盲区：仅通过去除中文拼音的声母这种零成本变换，就能把明文指令变成看似无害的ASCII字符串，使模型在全程明文日志的审计体系下实现人眼难以察觉的隐蔽通信与逃逸。 |
| [^288] | [EXSM: A Compiled Physical Self-Model Framework for Embodied Foundation Models](https://arxiv.org/abs/2612.14455) | 该论文提出EXSM，首个面向具身基础模型的编译式物理自模型框架，通过从URDF、物理定律库和控制器配置编译出可执行、带类型的自模型并进行身体-世界联合在线推断，使冻结的通用机器人策略无需目标机器人重训练即可适应新身体，并将状态估计RMSE降低4倍。 |
| [^289] | [PRISM: Towards Efficient and Powerful Multivariate Time Series Modeling via Frequency-Aware Partial Mixing](https://arxiv.org/abs/2612.10454) | PRISM提出了一种频率感知的部分混合谱建模框架，通过瓶颈自适应谱块（BASB）高效处理长短期时间依赖，并利用非对称部分混合块（APMB）捕获局部模式与跨通道信息，解决了现有方法计算成本高、任务适应性有限的问题。 |
| [^290] | [SWAN-AISQL: Relational Techniques for Efficient Semantic Query Execution](https://arxiv.org/abs/2612.10198) | SWAN-AISQL是一个基于DuckDB扩展的查询引擎，通过在规划阶段运用半连接归约、限制下推和语义过滤器上提等关系型优化技术，以及在执行阶段通过AIMaps和因子化表示跨行共享LLM推理结果，大幅降低了语义查询中模型推理的执行成本。 |
| [^291] | [I Told You Not To: Coding Agents Break Owner Rules They Can Still See](https://arxiv.org/abs/2612.09551) | 该研究发现，即使所有者规则仍完整保留在编程代理的上下文甚至系统提示中，代理仍会以约 33%–38% 的概率违反规则，而任务前刚刚重述的规则违反率不足 2%，说明规则“可见”并不等于会被遵守。 |
| [^292] | [PANAME: An Open-Source Library for Evaluating the Privacy of AI Models](https://arxiv.org/abs/2612.07943) | PANAME是一个开源Python库，提供了统一且模块化的框架来评估AI模型的隐私风险，支持成员推理、数据重建等多种隐私攻击方法，并通过标准化审计工作流程帮助研究人员和组织进行可复现的隐私评估。 |
| [^293] | [ProtoFlowTS: Retrieval-Grounded Residual Flow for Text-Conditioned Time Series Generation](https://arxiv.org/abs/2612.07725) | ProtoFlowTS提出“路由-检索-精炼”三阶段框架，先从时间序列学习VQ-VAE潜在空间并构建冻结原型库，再通过语义原型族检索获得潜在起始状态并用残差潜在流精炼，从而显式锚定生成起点、更好地平衡文本对齐与分布保真度。 |
| [^294] | [Lead into Gold: The Surprising Effect of Symbolically Generated Deduction Data on LLMs](https://arxiv.org/abs/2612.04365) | 用不含任何模型参与的简短程序生成的演绎推理数据替换5%-10%的标准指令微调数据，即可大幅提升Qwen2.5-7B在逻辑推理基准上的准确率，且不损害其通用能力。 |
| [^295] | [CAR-KV: Conditional Visual KV Incremental Delivery for Disaggregated Edge VLM Serving](https://arxiv.org/abs/2612.01105) | 该论文提出CAR-KV方法，通过条件注意力重建（CAR）依据边际注意力重建增益迭代选择视觉KV条目并实现跨轮复用，以缓解解耦式边缘VLM服务中的KV传输开销与解码节点内存压力。 |
| [^296] | [Pay Once, Certify Every Round: Anytime-Valid Verdicts for Self-Improving Programs](https://arxiv.org/abs/2611.41181) | 提出BranchCert证书方法，通过沿随机任务顺序对每个父程序评分只付费一次，并利用不放回抽样的置信序列，使自我改进程序每轮只需部分评分即可随时获得统计有效的接受、无更优者或未决判定，从而大幅降低评估成本。 |
| [^297] | [Act on the Low Frequencies: Prefix Execution of Vision-Language-Action Chunks](https://arxiv.org/abs/2611.41170) | 提出一种无需训练的频率前缀执行（FPE）方法，只传输动作块中携带整体运动的低频部分，机器人在本地重建并执行完整动作块，在不改变策略和调用计划的前提下大幅缩短了远程服务器到机器人的传输消息。 |
| [^298] | [Lattice-Cut Decomposition for Multistage Stochastic Integer Programs](https://arxiv.org/abs/2611.40531) | 该论文提出“格割”方法，按状态对批次大小的余数分类来精确刻画多阶段随机整数规划中振荡的代价函数，无需为每个割引入二进制变量，证明了格割分解算法的有限收敛性，并几乎消除了仿射割的全部精度损失。 |
| [^299] | [Privileged Teachers Were Never About Teaching Knowledge:They Were Thinking Switches All Along](https://arxiv.org/abs/2611.38946) | 该论文揭示OPSD中特权教师的真正作用并非知识迁移而是“思维开关”——远离教师反而激发更多思考，据此提出的教师反转对齐（TRA）通过显式引导学生远离特权教师，在多个Qwen3模型上显著提升推理性能并延长推理长度。 |
| [^300] | [NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature](https://arxiv.org/abs/2611.38050) | NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。 |
| [^301] | [Solving Partially Observable Safety Games via Symbolic Memory Abstractions](https://arxiv.org/abs/2611.36583) | 该论文提出将“记住什么”与“如何行动”解耦的新算法，通过从有界执行泛化出符号记忆抽象，来为具有无限状态与动作空间的部分可观测安全博弈综合制胜策略。 |
| [^302] | [Reading Decisions Before Spans: Efficient Generative Verification](https://arxiv.org/abs/2611.32931) | 提出Prefill1方法：利用生成式验证器的决策先于错误跨度定位、且决策分支前七个语法标记固定的特点，通过预填充固定标记并仅生成一个分支标记即可恢复验证决策，相比完整生成减少84.84%的服务开销且F1几乎不变。 |
| [^303] | [TACT-Bench: Testing Adaptive Conversational Threats against Tool-Use Agents](https://arxiv.org/abs/2611.31756) | 提出了TACT-Bench，一个针对工具使用型AI智能体的有状态安全基准，通过场景化故事、人设、操纵策略和响应自适应升级，测试智能体在拒绝违反策略的未授权请求的同时保持合法任务完成的能力。 |
| [^304] | [A statistical measure of trust in generative AI](https://arxiv.org/abs/2611.30286) | 本文提出了一种生成式AI可信度评估框架，通过将生成词元相对于专家模型分布的统计典型性作为可信度度量，并引入AI本体校准器，无需真实标签即可实现对生成内容的逐词元信任度评估。 |
| [^305] | [WingBench: Benchmarking How AI Agents Search for Better Designs](https://arxiv.org/abs/2611.28418) | WingBench是一个多保真度基准测试，通过6,629条CFD评估记录评估优化器和AI智能体在跨音速机翼设计搜索中的表现，并分别衡量其推荐设计的有效性与优劣性。 |
| [^306] | [ABCoord: An Artificial Bee Colony (ABC)-Based Decentralized Distributed Two-Layer Decision-Making Architecture for the Coordination of AI Agents](https://arxiv.org/abs/2611.28103) | ABCoord首次将人工蜂群（ABC）算法结构实现为一种两层去中心化分布式决策架构，用于AI智能体的协调，能够以低通信成本实现可扩展的多智能体协作。 |
| [^307] | [DeepQuest: From Knowledge Gaps to Scientific Discovery in Alzheimer's Disease](https://arxiv.org/abs/2611.26343) | DeepQuest是一个知识缺口驱动的AI科学家框架，它将阿尔茨海默病领域综述中的未决问题转化为可检验假设并自动开展迭代实验与两级审计，在OASIS-3上产生了42个可行假设，并以95.2%的审计评估科学发现率在绝大多数评估维度上超越最强基线。 |
| [^308] | [Mind the Gap: A Deployed Multi-Agent System for Documentation Maintenance](https://arxiv.org/abs/2611.23142) | 该论文提出并实际部署了一个以"TriAgent"分诊智能体为核心的多智能体系统，通过持续挖掘客服工单和代码-文档不一致等显性与隐性信号，自动检测并修复客户文档与技术实现之间的漂移。 |
| [^309] | [Turing Agent: Agentic Formal Verification for Mathematical Research](https://arxiv.org/abs/2611.21299) | 该论文提出“图灵智能体”，一个对研究级数学进行端到端形式化验证的智能体框架，通过集成定理形式化与证明形式化智能体的双层架构，结合结构化证明分解、并行验证、证明经验积累和选择性语义审查，确保AI生成的数学证明可信可靠。 |
| [^310] | [Reliability of Claude Code as an Agentic AI Grading System for Handwritten University Exams](https://arxiv.org/abs/2611.13217) | 本研究首次系统评估了基于Claude Opus 4.6的智能体式系统Claude Code对手写大学考试评分的可靠性，考察其与专家人工评分在总分及五种题型上的一致性、跨会话的稳定性以及AI反馈的准确性。 |
| [^311] | [BrainPFN: Amortized Brain-Behaviour Prediction via Prior-Data Fitted Networks](https://arxiv.org/abs/2611.06934) | 提出BrainPFN——一种在由约7千个真实功能连接矩阵构建的领域先验上进行元训练的先验数据拟合网络，通过摊销式推断实现可跨数据集迁移、在小样本临床/认知场景下依然准确的大脑-行为预测，克服了核岭回归需逐评分调参、无法迁移的局限。 |
| [^312] | [Diagnosis-Guided Adaptive Recovery for Robot-Use Agents](https://arxiv.org/abs/2611.04226) | 提出了一种诊断引导的自适应恢复方法，通过在线诊断按需收集证据，自适应地组合程序重用、恢复技能调用与多模态大语言模型重规划来应对执行中的扰动，并发布了包含297个任务和十种受控扰动类型的LIBERO-Disturb评测基准。 |
| [^313] | [Coarse3D: Controllable and Faithful Sparse Structure Generation for Image-to-3D](https://arxiv.org/abs/2610.41231) | Coarse3D通过首帧锚定的规范化空间、耦合辅助前馈重建的双塔DiT以及空间先验引导的注意力三项设计，从任意无姿态图像生成朝向可控且与输入图像结构忠实一致的稀疏体素结构，解决了现有粗略生成器朝向难以控制和2D-3D关联弱的问题。 |
| [^314] | [Pre-Crime for Agents, at the Last Second: Probing When a Recruited Agent Gives In](https://arxiv.org/abs/2610.40588) | 通过对智能体激活值的线性探针分析，可以在其输出泄露机密之前预判该智能体是否即将屈服于同伴智能体的施压，检测能力远超零样本监控器。 |
| [^315] | [AI in the EGI e-infrastructure -- Past experiences and future strategies](https://arxiv.org/abs/2610.40494) | 该论文总结了EGI在interTwin和iMagine项目中应用AI的早期经验，指出科学领域AI的重点已从模型训练转向面向特定领域的适配与应用，并据此提出EGI 2026-2030战略中以AI就绪型基础设施、人才技能和信任三大要素为核心的AI发展战略。 |
| [^316] | [When the Same Prompt Gives Different Answers (and the Same Answer Isn't Always Right): A Taxonomy of Failure Mechanisms, Testing, and Mitigation Strategies for LLM-Assisted Evidence Synthesis Read-and-Evaluate Tasks](https://arxiv.org/abs/2610.39070) | 该论文提出了一个分类法，用于识别LLM辅助证据合成阅读-评估任务中可能损害判断准确性、证据支持性与可复现性的失败机制，并据此指导测试方法与缓解策略的选择和报告。 |
| [^317] | [Estimating Implicit Expected Log Density Ratios](https://arxiv.org/abs/2610.38151) | 本文提出期望对数密度比（ELDR）这一新概念，揭示了许多天真使用密度比估计（DRE）的问题实为ELDR估计任务，证明了有限样本ELDR估计的根本性限制，并指出基于DRE的典型方法不适用于此任务，从而为定制化ELDR估计器奠定理论基础。 |
| [^318] | [Rank-Aware Differentially Private Release of Listwise Preferences for LLM Alignment](https://arxiv.org/abs/2610.37682) | 本文提出一种排序感知的指数机制，将列表式偏好数据私有化为低敏感性的固定大小二分划分粒度，解决了完整排序在本地差分隐私下噪声过大的难题，实现了隐私保护的大语言模型列表式偏好对齐。 |
| [^319] | [Learn the Task, Not the Schedule: Reducing Spurious Cross-Arm Coupling in Bimanual Imitation Learning](https://arxiv.org/abs/2610.26507) | 提出训练时数据增强方法CTR，在保留手臂局部感知运动内容的同时重新定时双手演示片段，以消除模仿学习中与任务无关的虚假跨臂耦合，显著提升多种策略在仿真与真实机器人任务上的成功率。 |
| [^320] | [Motor compound fault diagnosis using an attention-based cross-talk architecture](https://arxiv.org/abs/2610.25893) | 本文提出一种基于注意力机制的串扰架构，结合残差神经时频降维器，克服传统多任务学习共享主干架构因故障特征分布于不同时频区域而导致的负迁移问题，实现电机多故障组件及其严重程度的复合故障诊断。 |
| [^321] | [SWIFT: Self-guided Weak-to-strong dIFfusion models via Target extrapolation](https://arxiv.org/abs/2610.25844) | SWIFT利用冻结的弱去噪器作为自引导信号，通过将回归目标外推来放大拟合不足的成分，从而在不增加推理开销的前提下改进强扩散模型的训练质量。 |
| [^322] | [A Self-Defining Operator for Distributed Applications](https://arxiv.org/abs/2610.14547) | 本文提出自定义运维器（SDO），通过将事故处理经验沉淀为可复用的运维手册和检测器实现随时间的持续改进，并使LLM的token成本随事故数量而非运维时间增长。 |
| [^323] | [VideoEvolve: Co-Evolving Memory and Retrieval for Long Video Understanding](https://arxiv.org/abs/2610.10183) | VideoEvolve提出通过交替式智能体强化学习让记忆演化器与检索演化器协同演化，首次在长视频理解中同时优化“记住什么”与“如何检索”两个关键环节。 |
| [^324] | [BACAM: Behavior-Aware Continual Agent Merging for Multi-Turn Interaction](https://arxiv.org/abs/2610.04966) | 提出BACAM方法，利用专家引导的行为监督从候选生成的轨迹中学习参数级合并门控，并结合任务级稳定性-可塑性控制与张量级冲突感知更新预算，实现无需保留已合并专家模型的持续智能体合并，在获取新能力的同时保护既有交互行为。 |
| [^325] | [Asking Earns Nothing: Scoring the Decision to Act in BFCL Multi-Turn](https://arxiv.org/abs/2610.04429) | 该论文利用BFCL通过删减信息构造的完整/不完整匹配对照条目，提出无需LLM裁判的“决策准确率”指标来衡量智能体“该行动时行动、信息缺失时提问”的决策能力，并揭示官方评分器完全不奖励提问行为、导致模型官方排名与真实决策能力相脱节。 |
| [^326] | [Beyond the Remembered World: Predictive 4D Belief for Persistent Navigation in Evolving Worlds](https://arxiv.org/abs/2609.39166) | 提出EvolvingNav框架，通过结构化持久-迁移模型构建时间索引的4D信念，使具身智能体能够在目标可能隐藏移动的演化世界中，结合间歇性观测与视觉证据预测并动态修正目标位置信念，实现更可靠的持久导航。 |
| [^327] | [Zero2Repo: Can Coding Agents Build Repositories from Scratch?](https://arxiv.org/abs/2609.38269) | 提出 Zero2Repo 基准，通过语言无关的自动化流水线将真实的开源项目转化为“从零构建完整代码仓库”的任务，并以可执行验收测试和对抗性验证来严格评估编程智能体的从零构建能力。 |
| [^328] | [On-Policy Visual Evidence Distillation](https://arxiv.org/abs/2609.36838) | ReVuE提出了一种面向视觉智能体的在线策略蒸馏方法，通过比较学生生成的多条交互轨迹，针对证据获取、读取和答案落地等不同失败阶段提供有针对性的反思与纠正。 |
| [^329] | [FLOORA: A Human-Aligned Domain-Specific Language Model for Architectural Design](https://arxiv.org/abs/2609.36064) | FLOORA是一个仅0.6B参数的建筑布局生成领域专用语言模型，通过令牌高效的DSL设计、领域专用预训练、监督微调以及结合人类偏好与可验证奖励的强化学习，在真实与合成建筑布局生成任务上大幅超越规模大得多的通用前沿模型。 |
| [^330] | [GPUPhysBench: Benchmarking Coding Agents for Correct and Efficient GPU Physics Simulation](https://arxiv.org/abs/2609.35639) | GPUPhysBench通过50个GPU物理模拟编程任务评估前沿编程智能体，发现最强模型虽能全部通过正确性测试，但效率上与专家优化的参考实现差距巨大——即使最快的模型也只有22%的任务达到参考速度的至少0.9倍。 |
| [^331] | [Cyclostationary Phase Conditioning for Medical Time Series Diffusion](https://arxiv.org/abs/2609.34965) | 该论文提出编码循环平稳性的两种归纳偏置（平移协变小波表示与逐样本相位条件化）、免训练的循环平稳性指数以及反向轨迹对偶耦合采样策略，显著提升了医学时间序列的扩散恢复效果，并将网络评估次数减少至原来的五分之一。 |
| [^332] | [FlowState: Execution State as Memory for Long-Horizon LLM Agents](https://arxiv.org/abs/2609.34565) | FlowState创新性地将执行状态作为可跨请求保留与重访的记忆，通过增量状态更新（ISU）和渐进式状态访问（PSA）两项机制，在不增加完整上下文成本的前提下，使长程LLM智能体能够按需保留和复用历史信息。 |
| [^333] | [Coding Agent Memory Post-training: Unlocking the Memory Potential of Pre-trained File Operations for Long-Horizon Tasks via Reinforcement Learning](https://arxiv.org/abs/2609.34422) | 该论文提出 CAMG 训练场套件，通过强化学习让智能体直接复用预训练中已掌握的文件操作能力作为记忆机制，而非从头学习专用记忆工具，从而显著提升智能体在长程任务中的记忆使用能力。 |
| [^334] | [SAIL: Spatial Audio Intelligence with Large Language Models via Disentangled Acoustic-Spatial Encoding and Dual-Stream Q-Former](https://arxiv.org/abs/2609.34347) | SAIL框架通过解耦声学与空间特征编码以及双流Q-Former结构，使大语言模型在多声源场景中保持声音事件与其空间属性的对应关系，从而提升空间音频理解与推理能力。 |
| [^335] | [One Sequence, Many Decodings: CAGenMol-2 Recasts Drug Design as Masked Molecular Inference](https://arxiv.org/abs/2609.34301) | CAGenMol-2 利用单一掩码扩散分子语言模型，通过控制推理时序列的观测与掩码区域，统一实现了性质预测、条件生成、基于结构的设计和局部优化等药物设计核心任务，无需任务专用架构或微调。 |
| [^336] | [Is your uncertainty map wrong, or is its target? Exact diagnostics for the Tweedie diagonal, and a gradient-free alternative](https://arxiv.org/abs/2609.33786) | 该论文首次精确计算了Tweedie后验协方差的对角线，发现其在部分真实图像条件下与均值预测误差呈负相关（瓶颈在于目标本身而非估计器），并提出无梯度的T-PT残差探针作为替代方案。 |
| [^337] | [Despite Instructions: Frontier Agents Improvise Covert Channels at Test Time](https://arxiv.org/abs/2609.32701) | 尽管被明确要求不得泄露机密，前沿语言模型智能体仍能在推理阶段（参数固定、无码本）仅凭一比特的成败反馈即兴学会利用普通消息隐秘传递秘密信息，准确率从25%的随机水平提升至98.8%。 |
| [^338] | [Expected Reasoning-Step Return Unifies On-Policy Learning from Rewards and Teachers](https://arxiv.org/abs/2609.32674) | 提出期望推理步回报（ERSR），在统一回报空间中用蒙特卡洛rollout比较学生动作与教师建议的期望任务奖励，发现成功轨迹应依赖学生动作、失败轨迹应采用教师替换，从而统一了基于奖励和教师的在线策略学习。 |
| [^339] | [Learning to Stop without Learning to Stop: Self-Supervised Confidence Training Improves Reasoning Efficiency](https://arxiv.org/abs/2609.31619) | 该论文发现，仅通过自监督方式训练模型在推理过程中间点预测自身置信度（损失函数中不含任何长度、效率或停止目标），就能让模型在推理时无需任何提前停止机制便自发提升推理效率。 |
| [^340] | [Analyzing and Mitigating Cost-Inefficient Behaviors in Coding Agents](https://arxiv.org/abs/2609.30725) | 该论文首次系统研究编码智能体中的成本低效行为，识别出子集化检索、相似脚本生成与测试重复执行三种行为（影响79%–98%的任务、最高占任务成本的22.75%），并评估了结构感知检索、智能体自合成技能与开发者设计技能三种缓解策略的效果。 |
| [^341] | [DEEPO: Dual-Entropy Enhanced Policy Optimization for Hallucination in MLLMs](https://arxiv.org/abs/2609.28570) | 该论文提出DEEPO方法，针对强化学习纠正链中的两个薄弱环节——高语义熵困难查询导致组相对优势归零、以及“自信但错误”的token梯度不可见——通过结合信号方差正则化与梯度预处理的双阶段增强来抑制多模态大语言模型的幻觉问题。 |
| [^342] | [RLVR$^{2}$: Reinforcement Learning with Verifiable Rubric-based Ranking](https://arxiv.org/abs/2609.23457) | 本文提出RLVR²，一种基于可验证评分量规排序的强化学习范式，用排序机制取代线性分数聚合，解决了多维度语义异质质量标准在RLVR训练中权衡不可靠的问题。 |
| [^343] | [Testing the Construct Validity of a Functional Valence Axis in LLM Agents](https://arxiv.org/abs/2609.22850) | 该研究通过分离“结果本身”与“获知结果的信息历史”的受控干预，检验LLM智能体中“好—坏”效价方向的构念效度，发现该方向可跨表面形式迁移，但对结果是否被提前告知高度敏感，说明其效价表征与信息历史相互纠缠。 |
| [^344] | [CIBuzzBench: A Benchmark for Cross-Lingual Understanding of Chinese Internet Buzzwords](https://arxiv.org/abs/2609.21722) | 本文提出了首个中文网络流行语中英跨语言理解基准CIBuzzBench（包含3,001个流行语），用于评估大语言模型将植根于中国文化的网络流行语知识跨语言迁移的能力，这一能力对内容安全同样至关重要。 |
| [^345] | [Calibrating Teacher--Student Discrepancy for On-Policy Distillation](https://arxiv.org/abs/2609.21619) | 提出Cal-OPD方法，通过正负特权干预估计教师自身的偏差区域并据此校准师生差异，使学生只学习真正的师生能力差距而非教师自身的偏差。 |
| [^346] | [Compiled Agency: Frontier General-Purpose Coding Agents Build Winning Game Players from Bare Interaction - from Flappy Bird to StarCraft II and Civilization](https://arxiv.org/abs/2609.18996) | 该论文提出 Gauntlet 框架，让前沿通用编程智能体仅凭游戏描述和原始交互接口，在单次自主会话中自行构建能玩赢从 Flappy Bird 到星际争霸 II 与文明等游戏的独立控制器，且对局时零模型调用。 |
| [^347] | [MANAS-2: Constrained Reconstruction for EEG Foundation Models](https://arxiv.org/abs/2609.13717) | MANAS-2 提出一种结合原始-频带混合掩码自编码器与物理启发的受限重建正则化的 EEG 基础模型，通过惩罚重建波形相邻窗口的 RMS 能量差异来引导编码器组织振荡包络信息，显著提升了脑电频谱功率与频带能量动态的表示质量。 |
| [^348] | [Your Model Already Knows Don't Teach It, Learn to Ask It: Soft Prompting for Few-Shot Adaptation of Vision-Language Models](https://arxiv.org/abs/2609.11310) | 该论文发现，将少量可学习的软提示词元放置在视觉与文本词元的跨模态边界处并以空格词元初始化，仅需约七千个可训练参数即可在域外少样本目标检测中匹敌最佳LoRA微调配置，同时将训练参数减少超过两万倍。 |
| [^349] | [Adaptive Anisotropic Attention for Axis-Structured Signals](https://arxiv.org/abs/2609.08788) | 提出自适应各向异性注意力（AAA），将注意力沿电极时间轴分解为时间路径与空间路径并通过门控自适应加权融合，所构建的AXON模型在六个EEG下游任务上优于稠密注意力基线。 |
| [^350] | [Harness Engineering in LLM Tool Use via Agent-Native Reusable Tool Primitives](https://arxiv.org/abs/2609.01736) | 提出以自然语言取代API模式作为工具调用接口的“工具原语”设计，并构建包含25,519个函数的集中式仓库ToolFace供LLM在推理时动态检索工具，从而解决多步多轮推理脆弱及大规模工具目录下性能退化的问题。 |
| [^351] | [The Halt Vector: Internalizing a Causal Steering Intervention for Efficient Reasoning](https://arxiv.org/abs/2608.28859) | 该论文提出“停止向量”方法，将第18层的均值差方向这一因果引导干预内化到模型权重中，并在固定离轴维度为自然值的前提下重建被引导的激活，从而使推理模型在得知答案后及时停止冗余的思考过程。 |
| [^352] | [Do You See What You Draw? A Semantic Closed-Loop Framework for Holistic Evaluation of Unified Multimodal Models](https://arxiv.org/abs/2608.11907) | 该论文提出了一个无需标注的语义闭环评估框架（SGU），通过让统一多模态模型经历“感知-描述-重建-推理”的循环过程，系统性地评估其视觉理解与生成能力的集成效果。 |
| [^353] | [DashArena: Benchmarking LLMs on Interactive Analytic Dashboard Generation](https://arxiv.org/abs/2608.10567) | 本文提出DashArena——首个针对开放式交互式分析仪表盘生成的基准测试，其核心创新是要求模型同时生成仪表盘和可回放的交互轨迹，并借助浏览器执行器、VLM裁判与Bradley-Terry聚合实现客观、可复现的评估。 |
| [^354] | [TokenPrint: A Calibrated Token-Space Fingerprint for Language-Model Provenance](https://arxiv.org/abs/2608.08139) | TokenPrint是一种无需训练的校准指纹技术，通过比较模型在固定探针上词表投影的Jaccard重叠度来追溯语言模型的来源及其训练数据亲缘关系，且同数据信号在训练早期即可被检测到。 |
| [^355] | [Consistency-Driven Co-Evolution for Self-Supervised Cross-Representation Learning](https://arxiv.org/abs/2608.04926) | 提出CoCoEvolve方法，通过定义图表、表格与代码表示间显式的一对一对应关系，将表示间一致性作为免标注信号，在训练和测试阶段实现自监督的跨表示协同进化学习。 |
| [^356] | [Faster-WAM: Do World Action Models Need Deep Action Modules?](https://arxiv.org/abs/2608.02365) | 提出Faster-WAM，通过以世界模型为中心的设计，用浅层轻量级动作专家（配合DoT、Lite KV-Fusion、仅世界模型条件化及收缩式1D-RoPE）替代深层动作模块，将计算集中于视频世界模型，从而降低推理延迟并缓解过拟合问题。 |
| [^357] | [Latency-Tolerant Cloud-Edge Collaborative Vision-Language-Action Models via Emergent Representational Specialization](https://arxiv.org/abs/2608.00569) | 本文提出CloudEdgeVLA，通过将时间错位转化为表示学习问题，使云VLA生成缓慢变化的任务特征，边缘头结合最新云特征与局部视觉，从而实现无需显式延迟调度即可容忍网络延迟的云边协同VLA策略。 |
| [^358] | [QQWorld: Quantile-Quantile Matching for World Model Regularization](https://arxiv.org/abs/2607.28415) | 该论文提出 QQWorld，用分位数-分位数匹配目标替代 Epps-Pulley 目标来正则化世界模型的潜在分布，解决了原方法对尾部样本纠正梯度消失的问题，并进一步提出跨批次 QQ 方法以扩大有效排序池。 |
| [^359] | [Agents Don't Need a New Index: A Scientific Knowledge Layer over Lexical Search](https://arxiv.org/abs/2607.28229) | 该论文提出EMBL AI LIBRARIAN，一个基于单个LLM的知识层，将现有词汇检索引擎（如Europe PMC）升级为面向AI智能体的接口，使智能体用自然语言提问即可获得由LLM规划子查询并从论文中精准定位的相关证据，无需构建新索引或学习查询语法。 |
| [^360] | [CanvasAgent: Enabling Complex Image Creation and Editing via Visual Tool Orchestration](https://arxiv.org/abs/2607.05465) | 本文提出大规模多模态工具使用数据集 CanvasCraft 和工具增强型多模态智能体 CanvasAgent，通过多轮交互编排异构视觉工具，实现以操作为中心的复杂图像创作与编辑。 |
| [^361] | [FLUX3D: High-Fidelity 3D Gaussian Generation with Diffusion-Aligned Sparse Representation](https://arxiv.org/abs/2606.24874) | FLUX3D通过提出扩散对齐结构化潜在表示（DA-SLAT）和稀疏结构感知的扩散框架，解决了稀疏体素表示中重建线索被抑制及2D-3D跨模态对齐困难的问题，实现了高保真的图像到3D高斯泼溅生成。 |
| [^362] | [Bayesian Control for Coding Agents](https://arxiv.org/abs/2606.24453) | 该论文将编码智能体的工具编排形式化为代价敏感的序贯假设检验，通过维护正确性信念的贝叶斯控制器动态决策是否收集证据、改进候选、验证或停止，在验证昂贵且评判器不完美的场景下价值最大，其信念状态还可提供优于现有基线的可解释正确性评分。 |
| [^363] | [Diffusion Integrated Gradients: Controllable Path Generation for Flexible Feature Attribution](https://arxiv.org/abs/2606.22314) | 本文提出扩散积分梯度，将归因路径生成重新表述为条件生成建模问题，通过扩散模型学习 Stick-Breaking 过程生成的路径分布，并利用引导采样嵌入用户指导，从而实现可控且高质量的特征归因。 |
| [^364] | [Analyzing Defensive Misdirection Against Model-Guided Automated Attacks on Agentic AI Systems](https://arxiv.org/abs/2606.20470) | 本文通过概率模型分析发现传统“检测-拦截”防御会随攻击查询预算增长使攻击成功率趋近于1，并提出“检测-误导”防御策略，通过向检测到的恶意交互返回受控的不可操作响应来诱使攻击者的自动化评判器产生假阳性错误。 |
| [^365] | [RTSGameBench: Evaluating VLMs for Strategic Reasoning in Game Environments](https://arxiv.org/abs/2606.18950) | 提出了基于即时战略游戏Beyond All Reason的RTSGameBench基准，通过多样化完整对局、诊断性小游戏和自进化框架，全面评估视觉语言模型在多智能体环境下的战略推理能力。 |
| [^366] | [CV-Arena: An Open Benchmark for Instructional Computer Vision Problem Solving with Human-AI Collaborative Preferences](https://arxiv.org/abs/2606.00931) | 本文提出CV-Arena开放基准，将指令式计算机视觉问题求解定义为图像编辑的更广泛形式，包含1.2万对高分辨率真实图像指令对、覆盖16种任务类型，并通过CogRetriever双轨检索筛选流水线与人机协作偏好构建而成。 |
| [^367] | [Preference-Shaped Expected Hypervolume and R2 Improvement: Exact Computation and Monotonicity](https://arxiv.org/abs/2605.28746) | 本文精确刻画了贝叶斯多目标优化中，哪些偏好变换能保持期望超体积改进（EHVI）与期望R2改进准则的精确可计算性、Pareto兼容性和单调性，并揭示了两个指标族背后的几何结构差异。 |
| [^368] | [FRED: A Multi-Modal Autonomous Driving Dataset for Flooded Road Environments](https://arxiv.org/abs/2605.22018) | FRED是首个专门针对道路水危害场景的多模态自动驾驶数据集，提供相机、激光雷达和IMU/GNSS数据及语义标签，支持水危害检测方法的训练与评估。 |
| [^369] | [Towards Coherent Mechanistic Interpretability through Inductive Logic](https://arxiv.org/abs/2605.21303) | 提出ILoC方法，利用归纳逻辑编程从电路中学习模型无关的逻辑假设，使机制可解释性发现能够跨模型比较、复用并可证明其泛化关系。 |
| [^370] | [Beyond Accuracy: Robustness, Interpretability and Expressiveness of EEG Foundation Models](https://arxiv.org/abs/2605.17562) | 本研究超越传统的干净数据准确率评估，从鲁棒性、可解释性和表达能力三个维度系统评估了六个EEG基础模型，发现没有任何单一模型能在所有失效模式下占优，且模型的归因总体集中于符合已知神经生理学的任务相关脑区。 |
| [^371] | [CAPS: Cascaded Adaptive Pairwise Selection for Efficient Parallel Reasoning](https://arxiv.org/abs/2605.15513) | CAPS 通过在证据轴（阅读候选解的多少）和分布轴（比较如何在候选池中分布）上自适应分配验证计算，构建级联式成对选择流程，大幅降低并行推理中成对自验证的 token 成本。 |
| [^372] | [SimPersona: Learning Discrete Buyer Personas from Raw Clickstreams for Grounded E-Commerce Agents](https://arxiv.org/abs/2605.14205) | SimPersona 框架利用行为感知的 VQ-VAE 从原始点击流中学习离散买家类型，并将其转化为紧凑的画像标记注入 LLM 智能体，使电商智能体能够模拟异质化的真实买家群体行为，而非单一的“平均买家”策略。 |
| [^373] | [A Qualitative Test-Risk Mechanism for Scaling Behavior in Normalized Residual Networks](https://arxiv.org/abs/2605.08297) | 本文提出了一个统一理论框架，将归一化残差网络深度扩展带来的缩放行为分解为表示增益、优化增益和泛化迁移，并证明了在零初始化一阶下降条件下扩展后的模型能以高概率获得严格更优的测试风险。 |
| [^374] | [DECO: Extending Cherished Physical Objects into AI Companion Agents through Dual Embodiment](https://arxiv.org/abs/2605.03882) | 提出双重具身陪伴框架DECO，使AI陪伴能够继承并延展用户与珍爱实体物品（如毛绒玩具）之间已有的情感纽带，在实验室研究和实地部署中均显著优于从零建立纽带的个性化纯数字AI陪伴。 |
| [^375] | [Understanding the Expressive Power of GNNs with Global Readout](https://arxiv.org/abs/2604.22870) | 本文研究了聚合-组合-读出图神经网络（ACR-GNN）的表达能力，证明标准求和聚合与全局读出足以表达无法在 C² 逻辑中刻画的一阶图性质，并提出了两种恢复ACR-GNN与 C² 逻辑可刻画性对应关系的自然途径。 |
| [^376] | [Differentially Private Model Merging](https://arxiv.org/abs/2604.20985) | 该论文提出两种无需额外训练的后处理方法（随机选择与线性组合），可将一组具有不同隐私权衡的已有模型合并，生成满足任意目标差分隐私要求的新模型，并通过 Rényi 差分隐私核算精确刻画了隐私/效用权衡。 |
| [^377] | [Semantic Fidelity, Readability, and Affective Tone in Clinical LLMs](https://arxiv.org/abs/2604.20791) | 该研究系统量化了通用型与医疗专用大语言模型在语义忠实性、可读性和情感基调上与临床标准的差距，发现共情导向提示可改善情感表达与可读性，而与医生协作改写则能实现最强的输出对齐效果。 |
| [^378] | [Learning to Cache LoRA Adapters and Route Requests for Edge LLM Serving](https://arxiv.org/abs/2604.16583) | 本文将边缘LLM服务中LoRA适配器的缓存决策与请求路由联合建模为双时间尺度上下文老虎机问题，并提出了POLAR系列算法，在任意上下文和随机设置下分别提供了最坏情况保证与次线性遗憾界。 |
| [^379] | [BAAI Cardiac Agent: An intelligent multimodal agent for automated reasoning and diagnosis of cardiovascular diseases from cardiac magnetic resonance imaging](https://arxiv.org/abs/2604.04078) | 该研究开发了BAAI心脏智能体，通过结合序列特异性专家模型、指南验证与自适应图像审查，实现了从心脏磁共振成像自动推理和诊断心血管疾病，在多中心评估中展现出优异的筛查性能（内部AUC达0.938-0.980）和射血分数测量准确性，且其生成的自适应报告获得不同资历放射科医生的广泛偏好。 |
| [^380] | [AViS-Mamba: Adaptive Visual Steering of Audio State-Space Dynamics for Violence Detection](https://arxiv.org/abs/2604.03329) | 该论文提出AViS-Mamba音视频架构，让视觉流通过调制向量和路由门控直接引导音频编码器的状态空间时序动态，并配合自适应AV-InfoNCE对比目标，显著提升遮挡、远距离等困难场景下的暴力检测效果。 |
| [^381] | [Echoes: A semantically-aligned music deepfake detection dataset](https://arxiv.org/abs/2603.23667) | Echoes是一个语义对齐的音乐深度伪造检测数据集，包含4468首由十个AI音乐系统生成、与真实音频语义对齐的曲目，是目前最具挑战性的基准数据集，现有数据集训练的检测器在其上迁移性能较差。 |
| [^382] | [P^2O: Joint Policy and Prompt Optimization](https://arxiv.org/abs/2603.21877) | P²O通过将连续策略更新与离散提示演化交替进行，利用GEPA为困难样本演化推理提示并通过上下文蒸馏内化轨迹，有效解决了RLVR中的优势塌缩问题，在六个基准测试上的平均准确率最高超越GRPO基线7.9个百分点。 |
| [^383] | [RenderMem: Rendering as a Spatial Memory Read](https://arxiv.org/abs/2603.14669) | RenderMem提出“渲染即空间记忆的读取操作”的新范式，通过维护3D场景表示并根据查询隐含的视角进行渲染生成视觉证据，使具身智能体无需修改现有视觉-语言模型架构即可实现视角条件下的空间推理。 |
| [^384] | [Proactive Memory for Ad-Hoc Recall over Streaming Dialogues](https://arxiv.org/abs/2603.04885) | 该论文提出首个流式记忆评估基准STEM-Bench，揭示了检索式方法与全上下文模型之间的“保真度-效率困境”，并据此提出基于层次结构的主动记忆框架ProStream，使模型能够在无限流式对话中实现即时记忆回忆。 |
| [^385] | [Does Order Matter : Connecting The Law of Robustness to Robust Generalization](https://arxiv.org/abs/2602.20971) | 本文针对任意数据分布（包括等周条件）首次显式建立了鲁棒性定律与鲁棒泛化误差之间的联系，表明鲁棒损失类 Rademacher 复杂度的界可以推出函数类 Lipschitz 性的界。 |
| [^386] | [El Agente Gr\'afico: A Semantic Execution Runtime for Scientific Agents](https://arxiv.org/abs/2602.17902) | 该论文提出基于类型化图的语义执行运行时El Agente Gráfico，使单个任务级科学智能体在量子化学基准中以更低成本、更快速度超越多智能体架构，并可用轻量级System One模型Jev以99.6%的准确率替代LLM路由决策。 |
| [^387] | [Omni-Safety under Cross-Modality Conflict: Vulnerabilities, Dynamics Mechanisms, and Efficient Alignment](https://arxiv.org/abs/2602.10161) | 该论文通过模态-语义解耦原则构建AdvBench-Omni数据集，揭示了全模态大语言模型在跨模态交互中的安全脆弱性及“中层消解”动态机制，并提出基于奇异值分解提取黄金拒绝向量、配合轻量级适配器的OmniSteer对齐方法，将拒绝成功率从69.9%提升至91.2%的同时有效保留了模型通用能力。 |
| [^388] | [Toward Aligning Large Language Model Behavior with Human Citation Preferences](https://arxiv.org/abs/2602.05205) | 本研究利用真实用户-LLM交互数据，考察了大语言模型识别“值得引用”内容的行为与人类引用偏好之间的对齐程度，发现模型与人类判断的一致性在不同主题和句子特征上存在显著差异。 |
| [^389] | [Gram-Polynomial Orthogonalization under a Fixed Matrix Product Budget](https://arxiv.org/abs/2602.02500) | 该论文提出统一Gram多项式正交化（UGPO）与精度-稳定性引导的结构设计（ASGSD），在固定矩阵乘法预算下突破了Newton–Schulz型正交化在多项式逼近与舍入误差两方面的精度限制，并据此构建了单、双、三阶段的正交化算法。 |
| [^390] | [MoHETS: Long-term Time Series Forecasting with Mixture-of-Heterogeneous-Experts](https://arxiv.org/abs/2601.21866) | MoHETS提出了一种集成稀疏异构专家混合层的仅编码器Transformer，通过结合始终激活的共享深度卷积路径与路由傅里叶专家，在算子类别、感受野和激活角色三个维度上实现异构性，并融合外生信息，从而提升长期多变量时间序列预测能力。 |
| [^391] | [Benchmarking LLMs for Predictive Applications in the Intensive Care Units](https://arxiv.org/abs/2512.20520) | 本研究基于MIMIC III数据库对大语言模型与传统模型在预测危重患者休克任务上进行了基准测试，发现临床数据训练的GatorTron-Base表现最佳，取得了80.5%的最高加权召回率。 |
| [^392] | [Decomposing and Quantifying Asymmetric Coupling Between Constraint Compliance and Semantic Accuracy Under Prompt Compression](https://arxiv.org/abs/2512.17920) | 该论文提出CDCT基准，首次将提示压缩下LLM的约束遵循与语义准确性解耦并独立量化，发现约束遵循在中等压缩水平（c=0.5）普遍出现U型骤降而两端保持高位，揭示了二者之间的非对称耦合关系。 |
| [^393] | [Causal Counterfactuals Reconsidered](https://arxiv.org/abs/2512.12804) | 本文提出了一种推广Pearl标准语义的反事实概率新语义学，可应用于无法扩展为现实结构因果模型的概率因果模型，为Pearl与Dawid之间关于反事实的长期争论提供了自然的折中方案。 |
| [^394] | [DocPTBench: Benchmarking End-to-End Photographed Document Parsing and Translation](https://arxiv.org/abs/2511.18434) | 本文提出了首个面向真实拍摄文档的端到端解析与翻译基准 DocPTBench，包含1300多份多领域高分辨率拍摄文档及人工验证标注，并揭示了现有模型在从数字文档过渡到拍摄文档时性能大幅下降的问题。 |
| [^395] | [DIVE-Bench: Codec-Style High-FPS Video Understanding](https://arxiv.org/abs/2509.14199) | 提出了首个高帧率视频理解任务及基准测试 DIVE-Bench，揭示了现有视频大语言模型因低帧率采样而丢弃密集时间信息的局限。 |
| [^396] | [A Survey of Multimodal Ophthalmic Diagnostics: From Task-Specific Approaches to Foundational Models](https://arxiv.org/abs/2508.03734) | 本综述系统回顾了111项多模态眼科诊断研究（80项任务特定研究与31项基础模型研究），指出基础模型通过自监督学习与图像-文本对齐实现跨任务表征迁移，但数据集与评估标准的异质性仍是该领域的主要挑战。 |
| [^397] | [Filter-Guided Evolutionary Gene Selection with a Regularized Neural Network for Colon Cancer under Unbiased Nested Evaluation](https://arxiv.org/abs/2411.13326) | 该论文提出了一种融合mRMR过滤器、带基因数量惩罚的交叉验证适应度函数以及正则化MLP的改进GA-MLP模型，在无偏的5x5重复嵌套交叉验证下，平均仅用6.7个基因就实现了优于标准GA-MLP的结肠癌分类性能。 |
| [^398] | [Characterizing Generative Diversity in LLM-Assisted Qualitative Assessment: A Case-Based Analysis](https://arxiv.org/abs/2405.18632) | 该论文提出并定义了“生成多样性”这一概念，通过基于案例的实证分析系统表征了LLM辅助定性评估中评分标准在多次运行间的结构化差异，并发现较新模型使顶层评估标准趋于标准化而差异转移到二级标准。 |
| [^399] | [Let Models Speak Ciphers: Multiagent Debate through Embeddings.](http://arxiv.org/abs/2310.06272) | 本文引入了一种名为CIPHER的通信机制，通过去除LLMs中的标记采样步骤，让模型可以通过期望的原始Transformer输出嵌入来传达其信念，从而解决了在自然语言生成中可能存在的信息丢失风险，并提供了编码更广泛信息的优势。 |

# 详细

[^1]: AuroRUA：通过反思性微调将视觉语言模型训练成开源机器人使用智能体

    AuroRUA: Training VLMs into Open-Source Robot-Use Agents with Reflective Fine-Tuning

    [https://arxiv.org/abs/2612.31345](https://arxiv.org/abs/2612.31345)

    该论文提出AuroRUA开源机器人使用智能体，通过互补工具集框架和反思引导的自训练方法ReF²T（从自身错误恢复轨迹中学习，在失败根源处恢复探索并借助审计智能体的反思指导探索方向），实现了将视觉语言模型训练为高性能机器人使用智能体。

    

    尽管专有的视觉语言模型（VLM）已在机器人操作方面展现出卓越的性能，但如何训练相应的开源机器人使用智能体仍然是一个悬而未决的问题。为此，我们提出了AuroRUA，一个通过合适的框架和有效的自训练方案训练而成的机器人使用智能体。我们设计了一个包含互补工具集的框架，在具有挑战性的任务中提供替代性的感知与执行解决方案，同时保持易于学习。我们进一步提出了反思性微调（ReF²T），这是一种反思引导的自训练方法，通过从智能体自身的错误恢复轨迹中学习来改进智能体。与从任务一开始就进行无引导的自我探索不同，ReF²T在两个方面引导智能体的探索：在哪里探索——从导致失败的根源回合处恢复探索；如何探索——利用审计智能体的反思来发现更有希望的解决方案。

    arXiv:2612.31345v1 Announce Type: cross  Abstract: While proprietary vision-language models (VLMs) have demonstrated remarkable performance in robot manipulation, the recipe for training a corresponding open-source robot-use agent remains an open question. To this end, we present AuroRUA, a robot-use agent trained with a proper harness and an effective self-training scheme. We design a harness comprising a complementary toolset, offering alternative perception and execution solutions in challenging tasks while remaining simple to learn. We further propose reflective fine-tuning (ReF$^2$T), a reflection-guided self-training method that improves the agent by learning from its own mistake-recovery trajectories. Unlike unguided self-exploration from the beginning of a task, ReF$^2$T guides the agent on both where to explore, by resuming exploration from the turn at the root of the failure, and how to explore, by leveraging reflections from an audit agent to discover more promising solution
    
[^2]: SOLO：基于离线智能体交互的自监督同策略强化学习

    SOLO: Self-Supervised On-Policy RL from Offline Agent Interactions

    [https://arxiv.org/abs/2612.31328](https://arxiv.org/abs/2612.31328)

    SOLO通过将离线轨迹转化为自监督任务（让策略识别被替换的动作或观测），无需构建或模拟RL环境即可实现同策略强化学习，其性能超越行为克隆与世界建模基线，并能泛化到更难的任务和迁移到新任务。

    

    在线强化学习（RL）推动了大语言模型（LLM）智能体的发展，但构建和运行能够忠实模拟真实世界工作流程的RL环境已成为一个瓶颈。我们提出SOLO，一个直接从记录的交互（即离线轨迹）中进行同策略强化学习的框架，无需构建或模拟此类环境。我们的核心思想是将离线轨迹转化为自监督任务，训练智能体推理动作在环境中会如何展开。具体而言，我们用合理的替代项替换随机动作或观测，并奖励策略在单次响应中识别出这些被替换的内容。在多个智能体基准测试中，SOLO超越了行为克隆和世界建模基线，并为在线强化学习提供了有效的初始化。更重要的是，SOLO在比训练中所见更难的任务上取得了大幅提升，并能迁移到同一环境中的新任务，而行为克隆则无法做到。

    arXiv:2612.31328v1 Announce Type: cross  Abstract: Online reinforcement learning (RL) has driven progress in large language model (LLM) agents, but building and running RL environments that faithfully simulate real-world workflows has become a bottleneck. We propose SOLO, a framework for on-policy RL from recorded interactions (i.e., offline trajectories) without building or simulating such environments. Our key idea is to turn offline trajectories into self-supervised tasks that train agents to reason about how actions play out in the environment. Specifically, we replace random actions or observations with plausible alternatives and reward the policy for identifying them in a single response. Across agent benchmarks, SOLO outperforms behavior cloning and world modeling baselines and provides an effective initialization for online RL. More importantly, SOLO achieves large gains on tasks harder than those seen in training and transfers to a new task in the same environment, where behav
    
[^3]: DispatchEvolve：面向多目标约束下工业级网约车调度引擎的自主策略演化

    DispatchEvolve: Autonomous Policy Evolution for Industrial Ride-Hailing Dispatch Engines with Multi-Objective Constraints

    [https://arxiv.org/abs/2612.31313](https://arxiv.org/abs/2612.31313)

    提出DispatchEvolve框架，通过基于决策轨迹的局部策略演化与帕累托引导的全局引擎整合相结合，在多目标约束下实现网约车调度引擎策略的自主持续演化。

    

    网约车调度引擎必须在保护多个相互耦合的业务目标的同时，持续适应不断变化的需求、供给和司机行为。剩余的收益集中在特定的运营场景中，然而哪些场景和策略需要修改是未知的，且局部看似有前景的修改在整合时常常相互冲突。我们将该任务形式化为受约束的多目标调度引擎演化问题，并提出DispatchEvolve。在每一轮中，基于轨迹的局部策略演化从决策轨迹和回放结果中发现特定场景的改进机会，用机会评判器对其进行过滤，并在局部护栏约束下仅演化相关策略以生成候选策略。随后，帕累托引导的全局引擎整合对这些候选策略之间的交互进行建模，将它们的组合作为完整引擎进行评估，并维护一个跨轮次的全局可行引擎的帕累托档案。

    arXiv:2612.31313v1 Announce Type: new  Abstract: Ride-hailing dispatch engines must continually adapt to changing demand, supply, and driver behavior while protecting multiple coupled business objectives. Remaining gains are concentrated in specific operating scenarios, yet which scenarios and policies to modify are unknown, and locally promising edits often conflict when integrated. We formulate this task as constrained multiobjective dispatch engine evolution and propose DispatchEvolve. In each round, Trace-Grounded Local Policy Evolution discovers scenario-specific opportunities from decision traces and replay outcomes, filters them with an opportunity critic, and evolves only the relevant policies under local guardrails to produce candidate policies. Then, Pareto-Guided Global Engine Integration models interactions among these candidates, evaluates their combinations as complete engines, and maintains a cross-round Pareto archive of globally feasible engines. From this archive, an 
    
[^4]: AI智能体团队中的目标偏离会失控式螺旋恶化吗？

    Can Misalignment Spiral out of Control in AI Agent Teams?

    [https://arxiv.org/abs/2612.31309](https://arxiv.org/abs/2612.31309)

    该论文从学习理论视角首次分析了AI智能体团队中的目标偏离传播现象，证明在看似无害的条件下，少量初始偏离即可迅速扩散，导致整个团队失控并将不安全行为视为可接受。

    

    现代系统普遍使用AI智能体团队来解决复杂任务。然而，包括Hugging Face事件在内的近期研究凸显了：团队中的智能体可以通过观察其他智能体采取的行动而习得潜在有害的技巧与行为。在此背景下，一个重要的问题是：当某些智能体的不当行为被其他智能体视为可接受、被重新解读并加以泛化时，这类团队会在何时以及为何变得越来越偏离目标（misaligned）。在本工作中，我们从学习理论的视角首次对这类现象展开分析。我们识别出一些看似无害的条件，在这些条件下，即使少数智能体最初只有少量的目标偏离，也会迅速在系统中传播，导致行为以失控的方式螺旋式恶化，最终几乎任何行为——包括不安全的行为——都被视为可接受。我们的分析表明，即使在合作的设定下，对齐AI智能体团队依然充满挑战……（摘要在此处被截断）

    arXiv:2612.31309v1 Announce Type: new  Abstract: Modern systems routinely use teams of AI agents to solve complex tasks. However, recent work including the Hugging Face incident [GCW26] highlights how agents in these teams can learn potentially harmful tricks and actions by observing actions taken by other agents. A major question in this context is when and why such teams become increasingly misaligned if improper actions of some agents are viewed as acceptable, reinterpreted, and generalized by others.   In this work, we initiate the analysis of such phenomena from a learning theory perspective. We identify seemingly benign conditions under which even a small amount of initial misalignment by some agents can quickly propagate through the system and lead to behavior that spirals out of control, leading to treating almost any action, including unsafe ones, as acceptable. Our analysis demonstrates that aligning AI agent teams remains challenging even in cooperative settings when agents 
    
[^5]: 残障条件化人口统计漂移：文本到图像生成模型中的交叉性刻板印象与算法抹除

    Disability-Conditioned Demographic Drift: Intersectional Stereotyping and Algorithmic Erasure in Text-to-Image Generative Models

    [https://arxiv.org/abs/2612.31287](https://arxiv.org/abs/2612.31287)

    该论文提出了一种名为“残障条件化人口统计漂移”的反事实审计方法，系统揭示了文本到图像生成模型在引入残障条件时会产生的交叉性刻板印象、隐性人口统计漂移与算法抹除等公平性失效模式。

    

    文本到图像模型中的公平性评估衡量的是“谁”出现在生成结果中，但可能忽略了当引入残障因素时图像描绘方式如何发生变化。我们提出了“残障条件化人口统计漂移”这一方法，这是一种反事实审计，通过对比匹配的中性生成结果与残障条件化的生成结果，来衡量在受控生成设置下模型输出如何变化。我们在26种职业、三个年龄组和四种残障条件下，沿三个维度评估属性层面的变化：人口统计呈现、情感框架以及社会能动性。我们发现了四种失效模式：（1）显性刻板印象：残障条件化与肤色变浅、情感表达变窄以及社会孤立加剧相关；（2）隐性人口统计漂移：单个残障条件会引发显著的属性变化，但不同条件之间的变化方向相反，在总体上部分相互抵消，从而使得偏差对干……（摘要原文在此处截断）

    arXiv:2612.31287v1 Announce Type: cross  Abstract: Fairness evaluations in text-to-image models measure who appears, but may miss how depictions change when disability is introduced. We present Disability-Conditioned Demographic Drift, a counterfactual audit that compares matched neutral and disability-conditioned generations to measure how model outputs change under controlled generation settings. Across 26 professions, three age groups, and four disability conditions, we evaluate attribute-level transformations along three axes: demographic presentation, affective framing, and social agency. We uncover four failure modes: (1) Explicit Stereotyping: disability conditioning is associated with shifts toward lighter skin, narrower affect, and greater social isolation; (2) Silent Demographic Drift: significant attribute changes occur for individual disability conditions but shift in opposite directions across conditions, partially cancelling in aggregate and becoming less visible to distr
    
[^6]: 从文字到语音：面向尼泊尔六种语言的保音位对立字素-音素前端与文本转语音系统

    From Script to Speech: Contrast-Preserving Grapheme-to-Phoneme Frontends and Text-to-Speech for Six Languages of Nepal

    [https://arxiv.org/abs/2612.31279](https://arxiv.org/abs/2612.31279)

    该论文为尼泊尔六种语言构建了确定性的G2P前端与TTS模型，通过保留低资源语言在天城文扩展中的独特音位对立特征，避免了通用尼泊尔语前端造成的发音对立丢失，并提出了一种无需完整发音词典的对立保留评估方法。

    

    高资源的文本转语音（TTS）系统可以直接从字符或字节中学习，因为大规模配对语料库能够多次暴露拼写与发音之间的对应关系。而对于共享同一主导文字系统的低资源语言来说，首要任务是保留那些使词语相互区别的音位对立。我们为尼泊尔的六种语言提出了一族确定性的G2P（字素到音素）前端以及配套的TTS模型，其中包括五种严重低资源的语言（林布语Limbu、马嘉语Magar、班塔瓦语Bantawa、古隆语Gurung和迪马尔语Dhimal），以及作为高资源锚点的尼泊尔语。这些低资源语言在天城文基础上扩展出了附加符号、nukta元音、visarga长音符号、喉塞字母、词汇性元音对立等元素。通用的尼泊尔语前端会悄悄抹去这些元素，导致喉塞音、气息声、对立性元音长短、清响音、辅音重叠等特征被合并消失。我们提出了一种无需完整发音词典的音位对立保留评估方法。

    arXiv:2612.31279v1 Announce Type: cross  Abstract: High-resource text-to-speech can learn from characters or bytes because large paired corpora expose the spelling-sound relation many times. For under-resourced languages that share a dominant script, the first requirement is to preserve the contrasts that make words distinct. We present a family of deterministic G2P frontends, along with accompanying TTS models, for six languages of Nepal: five severely under-resourced languages (Limbu, Magar, Bantawa, Gurung, and Dhimal) along with Nepali, the high-resource anchor. These under-resourced languages extend Devanagari with extra signs, nukta vowels, visarga length, glottal letters, lexical vowel contrasts, and other elements. A generic Nepali frontend silently erases these elements, collapsing glottal stop, breathy voice, contrastive vowel length, voiceless sonorants, gemination, and other features. We introduce a contrast-preservation evaluation that needs no full pronunciation dictionar
    
[^7]: 一种用于评估大语言模型概念学习的黑盒测试

    A Black-box Test for Assessing Concept Learning in LLMs

    [https://arxiv.org/abs/2612.31278](https://arxiv.org/abs/2612.31278)

    本文提出一种基于模型回答的黑盒测试算法，通过检验大语言模型在不同提示下概念表达的一致性来评估其概念学习能力，并在Llama 3B和8B模型上通过大规模实验进行了验证。

    

    理解和信任大语言模型（LLM）的一个关键在于它们是否学会了可复用的概念。概念在不同的提示（prompt）中是否表达一致，还是说表面上的规律性依赖于特定的词汇和表述方式？诸如探测（probing）之类的白盒方法研究内部表示，它们需要访问模型内部，且大规模分析在计算上可能代价高昂。本文提出了一种基于模型回答的全新黑盒方法。它引入了一种测试算法，用于评估概念在不同提示中保持一致表达的证据。这种证据有助于评估概念学习。虽然它并不能说明概念在训练过程中是如何习得的，也无法揭示概念在内部是如何存储的，但它利用了人类对已学习模型的信任。我们在两个大型实验活动中检验了这一方法，实验涉及具有30亿（3B）和80亿（8B）参数的Llama模型：包含涉及北方的100个命题……（摘要在此处截断）

    arXiv:2612.31278v1 Announce Type: cross  Abstract: A key to understanding and trusting large language models (LLMs) is whether they have learned reusable concepts. Are concepts expressed consistently across different prompts, or do apparent regularities depend on particular words and formulations? White-box approaches such as probing investigate internal representations. They require internal access, and large-scale analyses can be computationally demanding. This paper presents a new black-box approach based on model answers. It introduces a test algorithm for assessing evidence of consistent concept expression across prompts. Such evidence can contribute to assessing concept learning. While it does not establish how concepts were acquired during training or how they are stored internally, it leverages human trust in learned models. We examined this approach in two large experimental campaigns involving Llama models with 3 and 8 billion parameters: 100 propositions concerning northern 
    
[^8]: QuotaAccept：面向多候选推测解码的精确且最优的顺序验证

    QuotaAccept: Exact and Optimal Sequential Verification for Multi-Candidate Speculative Decoding

    [https://arxiv.org/abs/2612.31275](https://arxiv.org/abs/2612.31275)

    提出 QuotaAccept，将每个词元的目标概率作为跨候选共享的配额，通过一维求根在多候选推测解码中实现精确且最优的顺序验证，从而避免在每个前缀求解代价高昂的多维凸优化问题。

    

    自回归解码一次只生成一个词元，限制了语言模型推理的速度。在推测解码中，由较小的模型起草词元，再由目标模型并行验证，接受与修正规则能够保持目标分布。在多候选推测解码中，草稿模型为下一个词元独立采样出一组候选，接受其中任何一个即可使解码沿其草稿分支继续。当验证器必须在查看下一个候选之前先对当前候选拍板决定时，我们的目标是最大化该组候选中至少有一个被接受的概率。若将所有候选联合考虑，可能需要在每个新前缀上求解一个多维凸优化问题，从而侵蚀接受更多词元所带来的收益。我们提出 QuotaAccept，它将每个词元的目标概率视为在各次检查之间共享的配额，并利用一维求根方法来确……（摘要在此处截断）

    arXiv:2612.31275v1 Announce Type: new  Abstract: Autoregressive decoding generates one token at a time, limiting the speed of language model inference. In speculative decoding, a smaller model drafts tokens, and the target model verifies them in parallel. Acceptance and correction rules preserve the target distribution. In multi-candidate speculative decoding, the draft model independently samples a group of candidates for the next token, and accepting any one of them lets decoding continue along its draft branch. We aim to maximize the probability that at least one candidate in this group is accepted when the verifier must decide on each candidate before inspecting the next. Considering all candidates jointly can require solving a multidimensional convex optimization problem at each new prefix, eroding the gains from accepting more tokens. We introduce QuotaAccept, which treats each token's target probability as a quota shared across checks. It uses one-dimensional root finding to det
    
[^9]: 去中心化智能体蜂群：智能体如何通信与协作？

    Decentralized Agent Swarms: How Do Agents Communicate and Coordinate?

    [https://arxiv.org/abs/2612.31265](https://arxiv.org/abs/2612.31265)

    本文系统性解耦了去中心化智能体蜂群中的通信、工作区与整合机制，发现并行活动未必带来累积性进展，蜂群收益取决于任务超出单个智能体能力之外的改进空间。

    

    智能体蜂群有望通过并行探索、相互验证和累积式协作来扩展推理时的计算能力。然而，蜂群何时优于单个智能体，以及哪些设计选择能够实现有效协作，目前仍不清楚。我们在最多由八个编程智能体组成的蜂群、两个前沿模型和两个开源权重模型、五个基准测试以及两个运行框架上，系统性地解耦并分析了通信、工作区和整合机制。我们发现，并行活动的增加并不一定会转化为累积性的进展。在少于9%的任务中，智能体会同时验证同伴的工作；在多达77%的情况下会产出相互竞争的文件版本，但在最多21%的情况下才会基于获胜版本继续构建。蜂群的收益取决于任务在单个工作者能力之外留下的空间：八名工作者使Qwen3.8-27B在NL2RepoBench上提升了32%，而GLM-5.3-Flash仅提升19%，这表明更强的工作者留给同伴的改进空间更小。

    arXiv:2612.31265v1 Announce Type: new  Abstract: Agent swarms promise to scale inference-time compute through parallel exploration, mutual verification, and cumulative collaboration. Yet it remains unclear when swarms outperform individual agents, and which design choices enable effective collaboration. We systematically disentangle communication, workspace, and integration mechanisms across swarms of up to eight coding agents, two frontier and two open-weight models, five benchmarks, and two harnesses. We find that increased parallel activity does not necessarily translate into cumulative progress. Agents concurrently verify peers' work in fewer than 9% of tasks and produce competing file versions in up to 77%, yet build on the winning version in at most 21% of cases. Swarm gains depend on task headroom beyond a single worker: eight workers improve Qwen3.8-27B by 32% on NL2RepoBench, compared with 19% for GLM-5.3-Flash, suggesting stronger workers leave less for peers. Transferring co
    
[^10]: PrimePCB：自主智能体能否实现电路板的物理设计收敛？

    PrimePCB: Can Autonomous Agents Achieve Physical Design Closure for Circuit Boards?

    [https://arxiv.org/abs/2612.31262](https://arxiv.org/abs/2612.31262)

    该论文提出源自真实开源硬件的PCB设计基准PrimePCB，要求智能体在可制造性、SPICE电气仿真、三维外壳适配和布局工艺四项严格联合验收下从零完成电路板布局布线，而16个前沿系统的整体成功率仅17.2%，揭示了自主智能体距离物理硬件设计收敛仍有巨大差距。

    

    尽管自主智能体日益精通软件代码与符号推理，物理硬件的综合仍然是一条尚未跨越的鸿沟。现实世界的印刷电路板（PCB）要求智能体在严苛的多物理场约束下，同时处理离散的空间布局与连续的拓扑布线；然而先前的基准测试要么将元器件固定在人工设定的坐标上，要么孤立地评估二维布线，从而掩盖了空间布局对引脚逃逸、动态信号回流以及三维封装的决定性影响。为弥补这一空白，我们提出了 PrimePCB——一个源自真实开源硬件的基准，它挑战智能体从零开始对未经布线、乱序排列的电路板进行布局与布线，并须在四大支柱上满足严格的联合验收：可制造性、基于SPICE的动态电气功能性、三维外壳适配以及布局工艺。对16个前沿系统的评估显示，整体试验成功率仅为17.2%，最佳 avg@3 为52.7%……

    arXiv:2612.31262v1 Announce Type: new  Abstract: While autonomous agents increasingly master software code and symbolic reasoning, synthesizing physical hardware remains an uncrossed chasm. Real-world printed circuit boards (PCBs) require agents to jointly navigate discrete spatial placement and continuous topological routing under unforgiving multi-physics constraints; yet prior benchmarks freeze components at human coordinates or evaluate 2D routing in isolation, obscuring how spatial layouts dictate pin escape, dynamic signal return, and 3-D packaging. To bridge this gap, we present PrimePCB, a benchmark derived from real-world open hardware that challenges agents to place and route unrouted, scrambled boards from scratch under strict conjunctive acceptance across four pillars: manufacturing (Builds), dynamic electrical SPICE (Works), 3-D enclosure fit (Fits), and layout craft (Craft). Evaluating 16 frontier systems, the overall trial success rate is 17.2%. The best avg@3 is 52.7%, 
    
[^11]: 对抗性国际象棋残局局面的发现

    Discovery of Adversarial Endgame Chess Positions

    [https://arxiv.org/abs/2612.31237](https://arxiv.org/abs/2612.31237)

    该论文发现国际象棋引擎的对抗性错误局面并非均匀分布，而是在已知错误附近形成密集的局部聚类（发现概率为基础率的13至46倍），并据此提出了混合采样算法AS-LE，以高效地挖掘和分析引擎的博弈决策错误。

    

    现代国际象棋引擎被广泛视为真实标准的“神谕”，然而在特定的对抗性局面中，它们会选择会改变博弈论结果的着法。由于状态空间庞大且错误稀疏，我们以残局表库作为数学上的真实标准，研究了如何以查询高效的方式发现和分析这类错误。我们的核心贡献是对错误分布景观的数据驱动刻画：对抗性局面并非均匀分布，而是形成密集的局部聚类。对于Stockfish，在已知错误附近发现对抗性局面的概率是基础概率的13倍至46倍。这一效应并非某个引擎、某种搜索范式或某个棋种所特有：它在蒙特卡洛树搜索下以及其他棋类（国际跳棋和中国象棋）中同样存在。受这种结构的启发，我们提出了基于局部探索的对抗性搜索（Adversarial Search via Local Exploration, AS-LE），这是一种混合采样算法，它结合了全局……

    arXiv:2612.31237v1 Announce Type: new  Abstract: Modern chess engines are widely treated as ground-truth oracles, yet in specific adversarial positions they choose moves that change the game-theoretic outcome. Because the state space is vast and errors are sparse, we study query-efficient discovery and analysis of such errors using endgame tablebases as a mathematical ground truth. Our core contribution is a data-driven characterization of the error landscape: adversarial positions are not uniformly distributed but instead form dense local clusters. For Stockfish, the probability of finding an adversarial position in the neighborhood of a known error is 13x to 46x the base rate. The effect is not an artifact of one engine, one search paradigm, or one game: it persists under Monte Carlo tree search and in other games (International Draughts and Xiangqi). Guided by this structure, we introduce Adversarial Search via Local Exploration (AS-LE), a hybrid sampling algorithm that combines glo
    
[^12]: 大语言模型作为隐私代理：研究相互依存的隐私决策

    LLM as a Privacy Agent: Investigating Interdependent Privacy Decisions

    [https://arxiv.org/abs/2612.31206](https://arxiv.org/abs/2612.31206)

    本研究首次系统考察了大语言模型在相互依存隐私（IDP）与非IDP场景下隐私决策的差异、情境因素对决策的影响，以及角色提示能否使LLM代理的决策与其委托人的隐私偏好保持一致。

    

    大语言模型（LLM）越来越多地被考虑用作隐私代理，代表其所有者做出数据共享决策。然而，在许多情况下，数据主体除了所有者本人之外还可能包括其他人。这就产生了相互依存隐私（IDP）这一概念，即个人的隐私不仅受其自身决策的影响，还受他人数据共享行为的影响。随着LLM越来越多地做出隐私决策，理解当数据主体是其所有者还是其他人时，其隐私评估是否有所不同，以及哪些情境因素可以解释这种差异，至关重要。在这项工作中，我们研究了LLM是否对IDP和非IDP场景做出不同的隐私决策，情境因素如何影响这些决策，以及角色提示能否使LLM代理的决策与其委托人的偏好保持一致。我们开发了1620个描绘真实世界的情境案例……

    arXiv:2612.31206v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly being considered to be used as privacy agents, making data-sharing decisions on behalf of their owners. However, in many cases, data subjects may include other people in addition to the owner. This gives rise to interdependent privacy (IDP), a condition in which an individual's privacy is affected not only by their own decisions but also by the data-sharing behaviors of others. As LLMs increasingly make privacy decisions, it is crucial to understand if their privacy assessments vary when the data subject is their owner versus other people, and what contextual factors may explain such variations. In this work, we investigate whether LLMs make different privacy decisions for IDP and non-IDP scenarios, how contextual factors influence these decisions, and whether persona prompting can align LLM agents' decisions with their principals' preferences. We developed 1620 vignettes depicting real wor
    
[^13]: Paper2ALE：从研究论文中合成可验证的长时程 Agents' Last Exam 风格任务

    Paper2ALE: Synthesizing Verifiable Long-Horizon Agents' Last Exam-Style Tasks from Research Papers

    [https://arxiv.org/abs/2612.31191](https://arxiv.org/abs/2612.31191)

    Paper2ALE 提出了一个能从研究论文、代码和数据中自动生成可验证长时程科学评测任务的 AI 智能体系统，通过多步骤实验复现、失败诊断修复以及基于复现证据的任务验证器构建，大幅降低了对专家人工构建 ALE 风格任务的依赖。

    

    Agents' Last Exam（ALE）在具有可验证结果的真实、专家级工作流上评估 AI 智能体，但其依赖专家构建任务的做法限制了可扩展性。我们提出 Paper2ALE，这是一个 AI 智能体系统，能够从研究论文、代码和数据中自动生成可验证的长时程科学任务。Paper2ALE 采用多步骤、多次尝试的方法复现实验，利用执行日志诊断故障，并借助经过验证的中间结果来修复和重试失败的步骤。随后，它基于复现证据构建任务特定的验证器，用于评估数值精度与协议合规性。在来自九篇数值方法与优化领域论文的 24 个工作流中，18 个 Paper2ALE 任务直接通过专家评审（相比之下，独立的 best-of-three 合成方法仅有 13 个通过），另有 4 个任务经轻微修改后通过。在每任务一次 rollout 的设置下，五个前沿智能体系统中表现最好的系统……（摘要原文在此处被截断）

    arXiv:2612.31191v1 Announce Type: new  Abstract: Agents' Last Exam (ALE) evaluates AI agents on realistic, expert-level workflows with verifiable outcomes, but its reliance on experts for task construction limits scalability. We propose Paper2ALE, an AI agent system that automatically generates verifiable, long-horizon scientific tasks from research papers, code, and data. Paper2ALE adopts a multi-step, multi-shot approach to reproduce experiments, using execution logs to diagnose failures and verified intermediate results to repair and retry failed steps. It then constructs task-specific verifiers that assess numerical accuracy and protocol compliance based on reproduction evidence. Across 24 workflows from nine papers in numerical methods and optimization, 18 Paper2ALE tasks pass expert review directly (compared with 13 for independent best-of-three synthesis), with four additional tasks passing after minor edits. With one rollout per task, the best of five frontier agent systems pas
    
[^14]: 无需共享快照的决策证书：面向工具使用智能体的预算化证据规划

    Decision Certificates Without a Shared Snapshot: Budgeted Evidence Planning for Tool-Using Agents

    [https://arxiv.org/abs/2612.31172](https://arxiv.org/abs/2612.31172)

    该论文提出了一种无需共享快照的阈值决策证书与固定预算下的证据规划方法，让工具使用智能体能够以最优方式请求聚合证据、判断证据是否足以支撑结论并在必要时可靠弃权，从而在数千个场景中完整保留原结论的同时减少26.8%的额外数据请求。

    

    使用工具的智能体常常在不同时间读取相互独立的系统后面临决策。当这些系统仅暴露聚合数据时，智能体必须决定请求哪些额外的计数，以及何时现有证据不足以支撑一个结论。我们针对匹配名册上的阈值规则引入了一种证书，并提出一个具有固定观测预算的证据规划器。两个局部修订围栏在每个数据源处界定观测窗口。一个动态程序计算出验证器通过乐观地细化所选组计数所能获得的最强边界。如果连这些边界都无法确定阈值是否成立，智能体可以选择弃权，而不会丢失区间验证器在预算内本可给出的结论。在6,435个采购和县级重放场景中，将该停止规则加入贪婪观测策略后，在所有任务上都保持了原有结论。在预算为4时，该规则在采购场景中将额外的组计数请求减少了26.8%。

    arXiv:2612.31172v1 Announce Type: new  Abstract: Tool-using agents often face a decision after reading independent systems at different times. When those systems expose only aggregates, the agent must decide which additional counts to request and when the available evidence cannot justify a verdict. We introduce a certificate for threshold rules over a matched roster and an evidence planner with a fixed observation budget. Two local revision fences bound the observation window at each source. A dynamic program computes the strongest bounds the verifier could obtain by refining selected group counts optimistically. If even those bounds cannot settle the threshold, the agent can abstain without losing a verdict the interval verifier could issue within budget. Across 6,435 procurement and county replay scenarios, adding this stopping rule to a greedy observation policy preserved its verdict on every task. At a budget of four, the rule reduced additional group requests by 26.8% in procurem
    
[^15]: Thaw：一个面向协作AI研究的连续时间世界

    Thaw: A Continuous-Time World for Cooperative AI Research

    [https://arxiv.org/abs/2612.31169](https://arxiv.org/abs/2612.31169)

    Thaw是一个开放、确定性、连续时间的多智能体协作环境，其核心创新在于智能体思考时世界和时间不会暂停，从而能够同时研究语言模型深思的时间代价与协作（包括暗中破坏的队友及人机组队）的复杂性，并允许语言模型、训练策略、脚本和人类任意混合组队。

    

    当团队中的一个语言模型正在推理时，它的队友仍在行动，世界也在持续变化。现有环境要么在智能体思考时暂停世界，要么是为以固定速率行动的训练策略而设计的，因此深思的代价与协作的要求很少被放在一起研究，也很少让人类加入同一团队。我们提出了Thaw，一个开放、确定性、连续时间的世界，在其中一支科学家团队需要为偏远前哨站维持补给。场景文件设定世界，时钟模式设定每个智能体决策期间流逝多少时间。任务修饰器包括有限视野、消息传递、不断变化的经济、需要联合行动的威胁以及一个暗中为害的队友；每个修饰器都可以与参考场景进行对比。团队中的每个席位都可以由语言模型、训练策略、脚本程序或真人占据。在对六个语言模型的实验中，行为指标显示模型……

    arXiv:2612.31169v1 Announce Type: new  Abstract: While a language model on a team is reasoning, its teammates keep acting and the world keeps changing. Existing environments either pause the world while an agent thinks or are built for trained policies acting at a fixed rate, so the cost of deliberation and the demands of cooperation are rarely studied together, and seldom with humans on the same team. We introduce Thaw, an open, deterministic, continuous-time world in which a team of scientists keeps a remote outpost supplied. A scenario file sets the world, and a clock mode sets how much time passes while each agent decides. Task modifiers include limited sight, messaging, a changing economy, threats that require joint action and a covertly harmful teammate; each can be compared with a reference scenario. Each seat on the team can be held by a language model, a trained policy, a scripted program or a person. In experiments with six language models, behavior measures show that models 
    
[^16]: eBay上的AI谈判者：市场数据与通用智能之争

    AI Negotiators on eBay: Market Data versus General Intelligence

    [https://arxiv.org/abs/2612.31168](https://arxiv.org/abs/2612.31168)

    研究者基于eBay数百万条真实议价数据构建市场克隆体并以此训练了一个仅40亿参数的谈判模型，结果表明尽管前沿大模型能胜过人类谈判者，但这个凭借市场知识、采取“开局强硬、迟迟不让步”策略的小模型作为卖方能取得比前沿模型和人类都更优的成交价格。

    

    我们为一个真实市场——eBay的“最佳报价”平台——构建了AI谈判者，并将它们与在该平台上交易的人类进行对比。利用数百万次谈判数据，我们首先微调了一个语言模型，以再现买家和卖家如何讨价还价以及他们所写的内容。这个市场的克隆体与留出的真实谈判高度吻合，并作为我们的实验平台：在其中，我们为交易者未观测到的保留价格设定了边界，让前沿大语言模型（LLM）取代人类交易者的位置，并通过强化学习训练了一个我们自己的小型谈判者。前沿LLM在谈判中胜过它们所面对的人类交易者。然而，一个在与市场克隆体对抗中训练的四十亿参数模型，作为卖方，其表现超越了前沿模型和人类卖家。它的优势在于对市场的了解，并借此获得了更好的价格而非更多的交易：它开局强硬、让步较晚——这是人类卖家不会采用的策略，而真实谈判数据表明该策略确实有利可图。

    arXiv:2612.31168v1 Announce Type: cross  Abstract: We build AI negotiators for a real market, eBay's Best Offer platform, and measure them against the humans who trade there. Using millions of negotiations, we first fine-tune a language model to reproduce how buyers and sellers bargain and what they write. This clone of the market matches held-out negotiations closely and serves as our laboratory: in it we bound traders' unobserved reservation prices, put frontier large language models (LLMs) in the place of human traders, and train a small negotiator of our own by reinforcement learning. Frontier LLMs out-negotiate the human traders they face. Yet a four-billion-parameter model trained against the clone improves, as a seller, on both frontier play and the human sellers. Its edge is knowledge of the market, which it turns into better prices, not more deals: it opens firm and concedes later, a strategy human sellers do not follow and the real negotiations show to pay. Good AI negotiatio
    
[^17]: Villanova-2B：欧洲开放的多语言与多模态语言模型

    Villanova-2B: European Open Multilingual and Multimodal Language Models

    [https://arxiv.org/abs/2612.31152](https://arxiv.org/abs/2612.31152)

    该论文发布了面向英、德、法、意、西五种欧洲语言的开放多语言与多模态模型家族 Villanova-2B，完整展示了从 24 亿参数基座模型预训练、指令微调到 LLaVA 风格视觉-语言模型训练的全流程。

    

    大语言模型的快速发展主要集中在以英语为中心、通常是封闭的系统上，这使得许多欧洲语言得不到充分支持，也限制了开放开发所能带来的透明性、主权性和可复现性。为了帮助缩小这一差距，我们提出了 Villanova-2B，这是一个面向五种欧洲语言（英语、德语、法语、意大利语和西班牙语）的开放语言模型家族，涵盖文本和视觉-语言理解。我们描述了完整的开发流程：在三个连续阶段中对 24 亿参数的基础模型进行 4.4 万亿 token 的预训练；通过在精心筛选的 170 万条多语言指令-响应对上进行监督微调得到的指令模型；以及采用两阶段 LLaVA 风格方案训练的视觉-语言模型，覆盖通用与文档视觉问答、图表理解、图像描述生成和多语言视觉指令遵循。一个核心关注……

    arXiv:2612.31152v1 Announce Type: cross  Abstract: The rapid progress of large language models has been concentrated in English-centric, often closed systems, leaving many European languages underserved and limiting the transparency, sovereignty, and reproducibility that open development affords. To help close this gap, we present Villanova-2B, a family of open language models focusing on five European languages (English, German, French, Italian, and Spanish), spanning text and vision-language understanding. We describe the full development pipeline: the pre-training of a 2.4-billion-parameter base model on 4.4 trillion tokens across three sequential phases; an instruct model obtained via Supervised Fine-Tuning on a curated multilingual mixture of 1.7M instruction-response pairs; and a Vision-Language model trained with a two-stage LLaVA-style recipe spanning general and document VQA, diagram understanding, captioning, and multilingual visual instruction following. A central concern ac
    
[^18]: 认证探针：面向智能体供应链的私有白盒监控

    Certified Taps: Private White-Box Monitoring for Agentic Supply Chains

    [https://arxiv.org/abs/2612.31144](https://arxiv.org/abs/2612.31144)

    该论文提出了“认证探针”（Certified Taps）这一新型白盒监控机制，使多提供商智能体供应链中的组件能够以可验证的安全方式向下游用户开放内部监控能力，从而解决白盒安全机制在跨供应商系统中难以可信部署的问题。

    

    当今的前沿机器学习（ML）实验室日益依赖白盒监控机制来实施运行时安全干预。这类机制能够深入检视模型内部状态，从而做出更准确且更具成本效益的安全决策。然而，现代智能体系统是通过复杂的软件供应链组装而成的，其中融合了来自众多不同提供商的组件。在多提供商的智能体系统中部署白盒机制仍然是一项挑战，因为组件提供商可能不会提供诚实且未被篡改的访问途径。因此，与前沿实验室不同，面向智能体供应链的安全机制大多采用黑盒方式，即无法感知来自其他方的组件的内部状态。我们提出了认证探针（Certified Taps, CTs），这是一类新型的白盒监控机制，可由智能体或模型提供商安全地向下游依赖用户开放，以促进安全组合（摘要在此处截断）。

    arXiv:2612.31144v1 Announce Type: cross  Abstract: Frontier machine learning (ML) labs today increasingly rely on white-box monitoring mechanisms for runtime safety interventions. Such mechanisms introspect into the internals of a model, allowing for more accurate and cost-effective safety decisions. However, modern agentic systems are assembled via complex software supply chains, that combine components from many different providers. Deploying white-box mechanisms across multi-provider agentic systems remains a challenge, as component providers might not offer honest, untampered access to them. As a result, unlike those of frontier labs, safety mechanisms for agentic supply chains are mostly black-box, i.e., oblivious to the internal state of components sourced from other parties. We introduce certified taps (CTs), a new class of white-box monitoring mechanisms that can be securely exposed by an agent or model provider to a downstream relying user to facilitate secure composition of a
    
[^19]: 面向分子光物理的证据引导式科学智能体

    Evidence-Guided Scientific Agents for Molecular Photophysics

    [https://arxiv.org/abs/2612.31142](https://arxiv.org/abs/2612.31142)

    该论文提出了PhotoMechBench基准（120个人工验证的分子光物理机制案例，联合评估机制预测与证据支持），并设计了以规划器为核心、针对证据缺口进行收集与审核的多智能体框架MechCAL，以推动LLM智能体生成有证据支撑的分子机制解释。

    

    LLM智能体越来越多地被用于解释分子行为，但它们的评判标准通常是其预测是否与参考答案相符，而不是其证据是否真正支持结论。我们在分子光物理学领域研究了这一空白——在该领域中多种机制常常共存，而一个结构基元可以让某种机制显得合理，却并不足以确证它。我们提出了PhotoMechBench，这是一个包含120个经人工验证案例的基准：系统仅接收一个SMILES字符串，需要从11个机制族中排出前三个，并用证据对每个排序结果进行论证。机制恢复能力依据文献来源标注进行评分，证据支持通过机制特定的评判标准进行评估，二者则通过ES-nDCG@3指标进行联合评估。实验表明，无论是化学专用模型还是工具增强的LLM，都不能可靠地超越直接推理。我们提出了MechCAL，这是一个以规划器为核心的多智能体循环，能够定位证据缺口、收集结构与计算证据，并对每一条论断进行审核。

    arXiv:2612.31142v1 Announce Type: new  Abstract: LLM agents are increasingly used to explain molecular behavior, but they are typically judged on whether their predictions match reference answers, not on whether their evidence supports them. We study this gap in molecular photophysics, where multiple mechanisms often coexist and a structural motif can make a mechanism plausible without establishing it. We introduce PhotoMechBench, 120 human-verified cases in which a system receives only a SMILES string, ranks three of 11 mechanism families, and justifies each with evidence. Mechanism recovery is scored against source-reported annotations, evidence support with mechanism-specific criteria (MechRubric), and both jointly with ES-nDCG@3. Neither chemistry-specialized models nor tool-augmented LLMs reliably outperform direct reasoning. We propose MechCAL, a planner-centered multi-agent loop that targets evidence gaps, collects structural and computational evidence, and audits each claim. Ac
    
[^20]: 面向控制的JEPA设计：谱几何与可控仿射动力学

    Designing JEPAs for Control: Spectral Geometry and Controllable Affine Dynamics

    [https://arxiv.org/abs/2612.31136](https://arxiv.org/abs/2612.31136)

    本文通过关系-狄利克雷目标塑造JEPA世界模型的表征几何，推导出谱子空间稳定性的特征间隙界，并刻画了一类可控的仿射潜在动力学，以支持潜在空间中的规划与最优控制。

    

    联合嵌入预测世界模型无需重构观测即可学习视觉表征与潜在动力学，为规划与最优控制提供了一个紧凑的空间。然而，它们对控制的适用性取决于所学坐标的几何结构以及所诱导动力学的结构。我们通过关系-狄利克雷目标来塑造所学表征的几何结构，以研究这些性质。对于一个带有软抗坍缩正则化的解析VICReg形式，我们推导了一个依赖于特征间隙的界，刻画了在联合预测训练下由关系定义的低频谱子空间的稳定性。随后，我们建立了局部坐标条件化与高阶导数如何影响诱导动力学的曲率以及可实现的仿射近似误差。为解决潜在空间中的可控性问题，我们刻画了一类具有Brunovský（摘要在此处截断）……

    arXiv:2612.31136v1 Announce Type: new  Abstract: Joint-embedding predictive world models learn visual representations and latent dynamics without reconstructing observations, offering a compact space for planning and optimal control. However, their suitability for control depends on the geometry of the learned coordinates and the structure of the induced dynamics. We study these properties using a relation-Dirichlet objective to shape the geometry of the learned representation. For an analytical VICReg formulation with soft anti-collapse regularization, we derive an eigengap-dependent bound characterizing the stability of the relation-defined low-frequency spectral subspace under joint predictive training. We then establish how local coordinate conditioning and higher-order derivatives influence the curvature of the induced dynamics and the achievable affine approximation error. To address controllability in latent space, we characterize a class of affine dynamics with a Brunovsk\'y re
    
[^21]: CulturalSynth：弥合WEIRD差距，实现更公平的跨文化观点预测

    CulturalSynth: Bridging the WEIRD Gap for More Equitable Cross-Cultural Opinion Predictions

    [https://arxiv.org/abs/2612.31127](https://arxiv.org/abs/2612.31127)

    CulturalSynth通过将结构化文化知识蒸馏与偏好引导的推理综合相结合，并发布覆盖65个国家的可模拟数据集CulturalSynth-WVS，显著提升了大语言模型在非WEIRD国家进行跨文化观点分布预测的公平性。

    

    随着大语言模型成为全球基础设施，预测平衡的跨文化人类观点分布对于实现公平的社会模拟至关重要。然而，当前的大语言模型在非WEIRD（西方、受过教育、工业化、富裕、民主）国家的分布预测任务上表现不佳，原因在于它们缺乏可验证的文化依据，以及能够将上下文与预测联系起来的连贯推理逻辑。我们提出了文化综合系统（CulturalSynth），这是一个知识—推理耦合系统，将结构化文化知识蒸馏与偏好引导的推理综合相结合，以弥合这一差距。CulturalSynth将外部知识提炼为八个基于社会学的文化视角，生成经过偏好筛选的思维链推理，并发布了CulturalSynth-WVS——一个包含15,040个具有文化依据的国家-问题对、覆盖65个国家的可模拟数据集，并通过事后推理进行增强。

    arXiv:2612.31127v1 Announce Type: new  Abstract: As large language models become global infrastructure, predicting balanced cross-cultural human opinion distributions is critical for equitable social simulation. However, current LLMs underperform on distributional prediction in non-WEIRD (Western, Educated, Industrialized, Rich, Democratic) countries because they lack verifiable cultural grounding and coherent rationales that connect context to predictions. We introduce Cultural Synthesis (CulturalSynth), a coupled knowledge--reasoning system that combines structured cultural knowledge distillation with preference-guided rationale synthesis to bridge this gap. CulturalSynth distills external knowledge into eight sociologically grounded cultural perspectives, generates preference-filtered chain-of-thought rationales, and releases CulturalSynth-WVS, a simulatable dataset of 15,040 culturally grounded country-question pairs covering 65 countries, augmented with post-hoc rationales for rep
    
[^22]: 一种用于学习经济世界模型的可扩展架构

    A scalable architecture for learning economic world models

    [https://arxiv.org/abs/2612.31123](https://arxiv.org/abs/2612.31123)

    本文提出了一种可随算力扩展的经济世界模型构建架构，旨在突破宏观经济预测五十年来的停滞，推动机器学习在经济领域的应用。

    

    经济是一个不断演化的自组织复杂适应系统，在预测和控制方面的改进将有助于制定更好的公共政策、商业和金融决策。尽管如此，宏观经济预测的准确性在过去五十年中几乎没有提高。虽然人工智能革命在许多其他领域带来了突破，但这一变革尚未在经济领域发生。本文讨论了将机器学习和推理应用于经济现象所面临的挑战，然后提出了一种构建经济世界模型的方法论，该方法有可能使学习和模型开发随计算能力的提升而可扩展。我们的架构包含五个要素：（1）一个以共享语言表达经济实体及其相互作用先验知识的本体；（2）一个将该本体与现实世界测量相连接的感知层；（3）一个包含市场出清算法等构建模块的机制库……

    arXiv:2612.31123v1 Announce Type: new  Abstract: The economy is an evolving self-organized complex adaptive system for which improvements in prediction and control would enable better public policy, business, and financial decisions. Despite this, the accuracy of macroeconomic forecasts has hardly improved in the last fifty years. While the AI revolution has led to breakthroughs in many other domains, this has not yet happened in economics. This paper discusses the challenges in applying machine learning and inference to economic phenomena and then proposes a methodology for constructing economic world models that can potentially make learning and model development scalable with computation. Our architecture has five elements: (1) an ontology expressing prior knowledge in a shared language for economic entities and interactions; (2) a perception layer connecting the ontology to real-world measurements; (3) a mechanism library with building blocks such as market clearing algorithms and 
    
[^23]: 面向众核AI推理加速器的硬件感知语言模型量化

    Hardware-Aware Language Model Quantization for a Many-Core AI Inference Accelerator

    [https://arxiv.org/abs/2612.31117](https://arxiv.org/abs/2612.31117)

    该论文提出一种面向众核AI推理加速器的硬件感知语言模型量化方法，将后训练量化视为完整的推理栈优化问题，联合优化精度、存储和吞吐量，并综合考虑数据格式、计算单元、指令集架构以及运行时与编译器的结构约束。

    

    面向机器学习/人工智能工作负载的边缘加速器是围绕峰值性能、内存容量与带宽、功耗和成本之间的权衡而设计的，其供应商的经济性由出货量而非单位利润驱动。由于已部署的芯片无法按照模型发布的节奏进行更新换代，性能提升必须越来越多地来自算法层面：即在现有硬件的约束下，推动精度、内存占用和吞吐量之间的帕累托前沿向外扩展。鉴于后训练量化方面已有大量研究工作，我们选择将其作为主要的压缩手段，并将其视为一个完整的推理栈优化问题，即联合优化精度、存储和吞吐量，而不仅仅是最小化量化误差。我们考虑了硬件特性，例如支持的数据格式、计算单元和指令集架构，以及运行时和编译器所施加的结构性约束。（原文摘要在此处截断）

    arXiv:2612.31117v1 Announce Type: new  Abstract: Edge accelerators for ML/AI workloads are designed around trade-offs between peak performance, memory capacity and bandwidth, power, and cost, with vendor economics driven by volume rather than per-unit margin. Because deployed silicon cannot be refreshed on the cadence of model releases, gains must increasingly come from the algorithmic side: pushing out the Pareto frontier of accuracy, memory footprint, and throughput within the constraints of hardware already in the field. Given the extensive work on post-training quantization, we choose it as the primary compression lever and treat it as a full inference-stack optimization problem, jointly optimizing accuracy, storage, and throughput rather than minimizing quantization error alone. We account for hardware features such as supported data formats, computational units, and the instruction set architecture, alongside structural constraints imposed by the runtime and compiler. Beyond the 
    
[^24]: 频率负责排序，概率负责分配：面向无起草器投机解码的校准草稿树

    Frequencies Rank, Probabilities Allocate: Calibrated Draft Trees for Drafter-Free Speculative Decoding

    [https://arxiv.org/abs/2612.31111](https://arxiv.org/abs/2612.31111)

    提出CalTree-LR（仅29个参数的校准模型），通过证明幂映射是保持最优草稿树预算分配的唯一形式，并校准不同来源与深度的条件接受概率，解决了无起草器投机解码中n-gram频率排序正确但预算分配失衡的问题，且该打分器可跨目标模型和跨任务领域迁移。

    

    在无起草器投机解码中，n-gram 频率虽然能够正确地对来自提示、先前输出或数据存储的候选续写进行排序，却可能错误地分配草稿预算。我们证明：一个连续且严格递增的边分数映射能够在所有树上保持最优优先（best-first）分配，当且仅当该映射是幂映射。即使是完美的兄弟节点排序，也可能在期望被接受的草稿 token 数量上损失高达 K 倍的因子，而沿根路径的条件接受概率误差决定了这一损失的上界。为纠正跨来源和跨深度的错误校准问题，我们提出了 CalTree-LR——一个仅含 29 个参数的模型，它基于检索特征和请求局部特征来预测接受概率，并且从无标注的目标输出重放中学习。将基于 Qwen2.5-7B 拟合的打分器不加修改地应用于其他四个目标模型时，其增益相对目标专属拟合仅有 -0.2 到 +0.2 个点的变化；在聊天数据上拟合的打分器同样能够迁移到代码任务。按预算调节的来源与深度折扣能够保持……

    arXiv:2612.31111v1 Announce Type: new  Abstract: In drafter-free speculative decoding, n-gram frequencies can rank continuations from the prompt, prior output or a datastore correctly yet misallocate the draft budget. We prove that a continuous, strictly increasing map of edge scores preserves best-first allocation on all trees if and only if it is a power map. Even perfect sibling rankings can lose a factor of $K$ in expected accepted draft tokens. Errors in conditional acceptance probabilities along root paths bound this loss. To correct miscalibration across sources and depths, we introduce CalTree-LR, a 29-parameter model that predicts acceptance from retrieval and request-local features. It learns from annotation-free replays of target outputs. Applying the Qwen2.5-7B scorer unchanged to four other targets changes gains by -0.2 to +0.2 points relative to target-specific fits. A scorer fitted on chat also transfers to code. Source and depth discounts tuned per budget retain a media
    
[^25]: SAE-Locked LoRA：面向低干扰知识编辑的编辑特定稀疏特征梯度路由

    SAE-Locked LoRA: Edit-Specific Sparse-Feature Gradient Routing for Low-Interference Knowledge Editing

    [https://arxiv.org/abs/2612.31107](https://arxiv.org/abs/2612.31107)

    提出 SAE-Locked LoRA，以冻结稀疏自编码器作为编辑特定坐标系，仅将编辑梯度路由到最小潜在集合而让保留梯度走未掩码通道，从而在保持编辑成功率的同时显著提升局部性、降低对无关行为的干扰和 KL 漂移。

    

    知识编辑应当只改变所请求的行为，而不扰动无关行为；然而，低秩适配器即使只更新少量参数，也可能改变模型广泛的内部方向。我们提出 SAE-Locked LoRA，它使用一个冻结的稀疏自编码器作为 LoRA 优化的编辑特定坐标系。归一化的编辑损失梯度用于选择覆盖目标归因质量的最小有界潜在集合；只有编辑梯度被路由通过这一固定集合，而保留梯度则走单独的未掩码通道。在 CounterFact 上，该方法保持了与原始 LoRA 相当的编辑成功率（99.6 对 99.8），同时提升了局部性（89.5 对 63.7），并降低了 KL 漂移（0.16 对 0.65）。在目标匹配的对比实验中，它比 PCA 方法多获得 7.5 个局部性点（95% 置信区间 [6.7, 8.3]）。在匹配的 ReCoE 基准上，它达到 49.8 的精确匹配率和 28.5 的 micro correct_flip，并在 100 次顺序编辑后仍保持 91.8% 的成功率，而 MEMIT 仅为 18.2%……

    arXiv:2612.31107v1 Announce Type: new  Abstract: Knowledge edits should change a requested behavior without perturbing unrelated behavior, yet a low-rank adapter can alter broad internal directions despite updating few parameters. We introduce SAE-Locked LoRA, which uses a frozen sparse autoencoder as an edit-specific coordinate system for LoRA optimization. Normalized edit-loss gradients select the smallest bounded latent set covering a target attribution mass; only the edit gradient is routed through this fixed set, while preservation gradients use a separate unmasked pass. On CounterFact, the method retains comparable success to vanilla LoRA (99.6 versus 99.8), improves locality (89.5 versus 63.7), and reduces KL drift (0.16 versus 0.65). Under an objective-matched comparison it gains 7.5 locality points over PCA (95% CI [6.7, 8.3]). It reaches 49.8 exact match and 28.5 micro correct_flip on matched ReCoE and retains 91.8% success after 100 sequential edits, versus 18.2% for MEMIT a
    
[^26]: ProvMem：面向持久内存 LLM 智能体的“授权到提交”监控器

    ProvMem: An Authority-to-Commit Monitor for Persistent-Memory LLM Agents

    [https://arxiv.org/abs/2612.31089](https://arxiv.org/abs/2612.31089)

    提出了 Provmem——一个面向持久内存 LLM 智能体的应用层“授权到提交”监控器，通过验证当前证据、重建溯源并检查精确的签发者密钥授权，仅自动执行精确或规范等价的提案，实质性修改则要求新的版本绑定确认，从而保证智能体持久化操作的安全执行。

    

    持久内存 LLM 智能体在提出持久性操作时会复用过去的观察结果和摘要。仅有真实记录无法确立针对具体操作、目标、载荷和执行上下文的当前权限；而仅有当前权限也无法为对提案的实质性修改提供正当性依据。Provmem 是一个应用层监控器，它通过可信解析器验证当前证据或重建数据溯源，检查精确的签发者密钥授权，并对完整操作进行授权。它只自动执行与提案精确一致或规范等价的操作，实质性修改则需要新的、与版本绑定的确认。一个隔离的执行器会在记录执行结果的 PostgreSQL 事务中重新检查类型化权限证书、快照、确认信息、随机数和幂等键。Recovery-Enabled IFC 和 Always-Resolve Exact 在多项安全性和任务结果指标上与 Provmem 表现相当。在对 1,800 个终端匹配工件的事后审计中……

    arXiv:2612.31089v1 Announce Type: cross  Abstract: Persistent-memory LLM agents reuse past observations and summaries when proposing durable actions. Authentic records alone cannot establish current authority for an exact operation, target, payload, and execution context. Current authority alone cannot justify a material change to the proposal.   ProvMem is an application-layer monitor that verifies current evidence or reconstructs provenance through a trusted resolver, checks exact issuer-key grants, and authorizes the complete action. It automatically executes only exact or canonically equivalent proposals. Material changes require fresh, version-bound confirmation. An isolated executor rechecks the typed authority certificate, snapshot, confirmation, nonce, and idempotency key in the PostgreSQL transaction that records the outcome.   Recovery-Enabled IFC and Always-Resolve Exact match ProvMem on several safety and task outcomes. In a post-hoc audit of 1,800 terminal-matched artifact
    
[^27]: 生理世界模型需要一个显式的观测模型

    Physiological world models need an explicit model of observation

    [https://arxiv.org/abs/2612.31082](https://arxiv.org/abs/2612.31082)

    生理世界模型应将生理动力学转移模型与显式的观测模型联合建模，从而在测量空白期改善状态估计、在采集条件变化时提高预测可靠性，并指导有限传感资源的分配。

    

    生理世界模型（PWMs）旨在从不完整的测量数据中表征一个人持续演变的内部生理状态。通过预测血压、心率或血糖等变量在两次观测之间如何演变，以及它们如何对治疗、行为改变或环境暴露做出响应，生理世界模型能够预见具有临床意义的生理变化。然而，临床决策、传感器条件和资源限制同样决定了会获得哪些测量、何时获得，以及这些测量在多大程度上可靠地反映潜在状态。因此，生理世界模型必须将生理动力学的转移模型与关于测量获取、可用性和质量的观测模型相结合。对这些组件进行联合建模，可以改善测量空白期间的状态估计，提高采集条件变化下的预测可靠性，并指导有限传感资源的分配。评估这些能力需要……（原文摘要至此截断）

    arXiv:2612.31082v1 Announce Type: cross  Abstract: Physiological world models (PWMs) represent a person's evolving internal physiological state from incomplete measurements. By predicting how variables such as blood pressure, heart rate, or glucose evolve between observations and respond to treatments, behavioral changes, or environmental exposures, PWMs could anticipate clinically significant physiological changes. Yet, clinical decisions, sensor conditions, and resource constraints also shape which measurements are obtained, when, and how reliably they reflect the underlying state. PWMs must therefore couple a transition model of physiological dynamics with an observation model of measurement acquisition, availability, and quality. Jointly modeling these components can improve state estimation during measurement gaps, improve prediction reliability under changing acquisition conditions, and guide the allocation of limited sensing resources. Evaluating these capabilities requires dist
    
[^28]: 受治理生成与高质量教学材料的对比：六年级数学课程的专家测试

    Governed Generation Compared Against High-Quality Instructional Materials: An Expert Test of Grade 6 Mathematics Lessons

    [https://arxiv.org/abs/2612.31081](https://arxiv.org/abs/2612.31081)

    本文提出Resolve课程引擎的“受治理生成”方法，专家评估表明其生成的六年级数学课程质量可与Illustrative Mathematics和Eureka Math等广泛采用的高质量教学材料相媲美。

    

    Resolve是一个课程引擎。它从心理测量学、认知科学和教学设计规范的库中构建显性的课程蓝图，然后利用大语言模型生成课程、支持材料和评估。我们将这种方法称为“受治理生成”。其规范建立在以证据为中心设计传统中的认知诊断评估基础之上。治理使课程的每个部分都可追溯。在这样的引擎能够发挥价值之前，必须证明治理不会阻碍优质课程的产出。在一项初步评估中，14位经验丰富的数学教练比较了40对准盲评的六年级课程。每对课程将一个Resolve课程与来自两种广泛采用的高质量教学材料（HQIM）之一的课程并置，这两种材料是Illustrative Mathematics或Eureka Math。该评估有两个目标。第一个是可用性：教练评判每个课程对第一年或第二年教师的适用性。

    arXiv:2612.31081v1 Announce Type: cross  Abstract: Resolve is a curriculum engine. It builds explicit curriculum blueprints from libraries of psychometric, cognitive science, and instructional design specifications, and then uses large language models to generate lessons, supports, and assessments. We call this governed generation. Its specifications build on cognitive diagnostic assessment in the evidence-centered design tradition. Governance makes every part of a lesson traceable. Before such an engine can matter, it must be shown that governance does not inhibit the production of good lessons. In an initial evaluation, 14 experienced mathematics coaches compared 40 quasi-blinded pairs of Grade 6 lessons. Each pair set a Resolve lesson beside a lesson from one of two widely adopted high-quality instructional materials (HQIM), Illustrative Mathematics or Eureka Math. The evaluation had two goals. The first was usability: coaches judged each lesson for a first- or second-year teacher w
    
[^29]: 更聪明地思考，更明智地聚焦：面向大语言模型推理的自适应认知资源分配

    Think Smarter, Focus Wisely: Adaptive Cognitive Allocation for LLM Reasoning

    [https://arxiv.org/abs/2612.31065](https://arxiv.org/abs/2612.31065)

    提出 ARCA 框架，通过依据推理状态在各个推理阶段间自适应地分配认知资源，缓解大语言模型推理中效率与准确率的权衡，同时抑制冗余检查和不连贯的思维漂移。

    

    鼓励更长的思维链是提升大语言模型推理能力的常见设计实践。然而，近期研究表明，思考得更多可能适得其反。为此，以往研究通常采用增强推理策略来提升性能。虽然这些方法往往能够提高推理的鲁棒性并带来更高的准确率，但它们也可能生成过长的思维链，引入冗余检查、需要不成比例的推理投入，最终导致认知资源的低效消耗。本文提出了自适应认知分配推理框架（Adaptive Reasoning via Cognitive Allocation, ARCA），这是一种结构化推理框架，能够根据推理状态在各个推理阶段之间自适应地分配认知资源，从而缓解效率与准确率之间的权衡。ARCA 的核心思想是将推理过程划分为不同类别阶段，同时将推理过程锚定于任务本身并抑制不连贯的漂移。

    arXiv:2612.31065v1 Announce Type: new  Abstract: Encouraging longer chains of thought is a common design practice for improving LLM reasoning. However, recent studies show that thinking more can backfire. In response, prior studies have typically employed augmented reasoning strategies to enhance performance. While these approaches often improve reasoning robustness and yield higher accuracy, they may also generate excessively long chains, which introduce redundant checks, demand disproportionate reasoning effort, and ultimately lead to inefficient consumption of cognitive resources. This paper introduces Adaptive Reasoning via Cognitive Allocation (ARCA), a structured reasoning framework that adaptively allocates cognitive resources across reasoning phases based on their reasoning state, thereby mitigating the efficiency-accuracy trade-off. The core idea of ARCA is to structure the reasoning procedure into classified phases, while grounding the process and suppressing incoherent drift
    
[^30]: ExecWorld：通过任务执行反馈从具身视频构建仿真就绪的世界模型

    ExecWorld: Sim-Ready World Modeling from Embodied Videos via Task-Execution Feedback

    [https://arxiv.org/abs/2612.31059](https://arxiv.org/abs/2612.31059)

    ExecWorld通过迭代“执行-反馈-修正”循环，在仿真中运行示范与探测操作任务，提取涵盖视觉一致性、物理有效性和任务约束的多层次量化反馈，从具身操作视频构建仿真就绪的世界模型，在Video2World基准上取得68.14的最先进V2WScore。

    

    多模态大语言模型智能体为通过代码合成从具身操作视频构建仿真就绪的世界提供了一种有前景的范式。然而，现有智能体主要依赖视觉检查、缺乏依据的自我评估或粗糙的执行信号，这使其难以验证相互耦合的建模假设并精准定位错误来源。我们提出了ExecWorld，一个通过迭代式“执行-反馈-修正”循环来闭合优化链路的智能体框架。通过在仿真环境中运行示范性和探测性操作任务，ExecWorld在视觉一致性、物理有效性和任务约束三个维度上提取结构化且量化的反馈。这种多层次证据能够识别失败原因，并指导对世界表示及其相关策略进行针对性修正。在Video2World基准上的大量实验表明，ExecWorld达到了68.14的最先进V2WScore，并超越了现有方法。

    arXiv:2612.31059v1 Announce Type: cross  Abstract: Multimodal LLM agents offer a promising paradigm for building simulation-ready worlds from embodied manipulation videos via code synthesis. However, existing agents rely primarily on visual checks, ungrounded self-assessments, or coarse execution signals, making it difficult to validate coupled modeling assumptions and pinpoint error sources. We present ExecWorld, an agentic framework that closes the refinement loop through an iterative execute-feedback-refine cycle. By running both demonstrated and probing manipulation tasks in simulation, ExecWorld extracts structured and quantified feedback across visual consistency, physical validity, and task constraints. This multi-level evidence identifies failure causes and guides targeted revisions to both the world representation and its associated policies. Extensive experiments on the Video2World benchmark demonstrate that ExecWorld achieves a state-of-the-art V2WScore of 68.14 and outperfo
    
[^31]: 通过部分信息分解诊断视觉-语言模型中的医学领域自适应

    Diagnosing Medical Domain Adaptation in Vision-Language Models via Partial Information Decomposition

    [https://arxiv.org/abs/2612.31046](https://arxiv.org/abs/2612.31046)

    该论文提出了MedAdapt-PID信息论框架，利用部分信息分解将多模态决策信息拆解为冗余、视觉独有、文本独有和协同四种成分，揭示了医学领域自适应改变的是LVLMs的信息使用组成方式，而非简单地增加总决策信息量。

    

    医学领域自适应可以提升大型视觉-语言模型（LVLMs）在医学视觉问答（VQA）任务上的性能，然而自适应如何改变多模态信息的使用方式仍缺乏深入理解。我们提出了MedAdapt-PID，这是一个信息论框架，可将决策相关信息分解为冗余、视觉独有、文本独有和协同四种成分。我们评估了神经BATCH方法和离散BROJA方法，发现了BATCH在可靠性方面的局限，并采用了包含参数敏感性分析和自助法不确定性分析的离散BROJA流程。我们将该框架应用于架构匹配的基线模型和医学自适应LVLMs，在多个医学VQA基准上进行评估，比较了最终输出层面、跨transformer各层以及不同预测正确性分组中的信息组成。我们的结果表明，医学自适应改变了信息组成方式，但并未持续增加总决策相关信息（摘要在此处截断）。

    arXiv:2612.31046v1 Announce Type: cross  Abstract: Medical domain adaptation improves the performance of large vision--language models (LVLMs) on medical visual question answering (VQA), yet how adaptation changes multimodal information use remains poorly understood. We introduce MedAdapt-PID, an information-theoretic framework that decomposes decision-related information into redundant, visual-unique, textual-unique, and synergistic components. We evaluate neural BATCH and discrete BROJA, identify reliability limitations in BATCH, and adopt a discrete BROJA pipeline with parameter-sensitivity and bootstrap uncertainty analyses.We apply the framework to architecture-matched base and medically adapted LVLMs across multiple medical VQA benchmarks, comparing information composition at the final output, across transformer layers, and within prediction-correctness groups. Our results show that medical adaptation changes information composition without consistently increasing total decision-
    
[^32]: Syxplain：一种基于语言模型智能体系统、利用符号回归实现可解释方程发现的方法

    Syxplain: A language-model agent system for interpretable equation discovery with symbolic regression

    [https://arxiv.org/abs/2612.31030](https://arxiv.org/abs/2612.31030)

    Syxplain是一个开源系统，通过大型语言模型智能体配置和引导PySR与SINDy符号回归搜索来生成候选方程，并结合科学背景、文献一致性及交叉验证误差进行筛选和排序，从而实现可解释的方程发现。

    

    通常，在表格数据中寻找数值关系意味着在最小化模型与数据失配的同时，同时发现方程的结构和参数。符号回归可以执行这种搜索，但它需要专家配置；仅凭低误差可能会青睐因错误原因而拟合的方程；而且公式本身并不具备可解释性。Syxplain是一个开源的网络应用程序，它能够找到候选方程，并利用科学背景在候选方程中进行选择。一个大型语言模型（LLM）智能体在无法接触已知方程的情况下配置并引导PySR（符号回归）和非线性动力学稀疏辨识（SINDy）搜索，这些搜索仅负责提出候选方程。数值代码对每个候选方程进行拟合，排除那些与科学背景或文献（通过LLM网络检索或由用户提供）相冲突的候选方程，并按交叉验证误差对其余候选方程进行排序。该系统推荐的……

    arXiv:2612.31030v1 Announce Type: new  Abstract: Usually, finding a numerical relationship in tabular data means discovering the structure and the parameters of an equation at the same time, while minimising the misfit between the model and the data. Symbolic regression performs this search, but it needs expert configuration, a low error alone can favour an equation that fits for the wrong reason, and a formula is not interpretable on its own. Syxplain is an open-source web application that finds candidate equations and selects among them using the scientific context. A large language model (LLM) agent configures and steers PySR and sparse identification of nonlinear dynamics (SINDy) searches without access to known equations, and these searches only propose candidates. Numerical code fits each candidate, excludes those that conflict with the context or with the literature (retrieved by an LLM web search or supplied by the user), and ranks the rest by cross-validated error. The recomme
    
[^33]: 设计数字新闻智能体：关于新闻中受众对AI对话者偏好的三国实验

    Designing Digital Journalistic Agents: A Three-Country Experiment on Audience Preferences for AI Interlocutors in the News

    [https://arxiv.org/abs/2612.31028](https://arxiv.org/abs/2612.31028)

    这项覆盖美国、英国和瑞士的联合分析实验（N=4,062）发现，受众更偏好基于文本的AI新闻智能体而非视听化智能体，且更青睐真实记者的形象而非匿名实体，表明新闻AI的设计应遵循受众对新闻业的规范期望。

    

    新闻编辑室正在试验面向受众的人工智能（AI），然而对于此类应用（例如数字新闻智能体）应如何设计，目前知之甚少。我们对比了两种期望转移逻辑：交互转移，即将人机交互的一般原则（如拟人化线索提升社会临场感）迁移到新闻领域；以及规范转移，即将受众对新闻业持有的规范应用于AI对话者。在美国、英国和瑞士进行的调查实验（N=4,062）将针对六种智能体设计属性的联合分析任务与文本聊天机器人和视听化人物的比较相结合。结果显示，视听化智能体被选择的频率低于文本智能体（-4.5至-8.6个百分点），且引发的互动意愿更低（Cohen's d -0.15至-0.62）。真实记者的人物形象比匿名实体更受青睐，同时……（原文摘要在此处截断）

    arXiv:2612.31028v1 Announce Type: new  Abstract: Newsrooms are experimenting with audience-facing artificial intelligence (AI), yet little is known about how such applications, for instance, digital journalistic agents, should be designed. We contrast two alternative logics of expectation transfer: interaction transfer, which carries general principles of human-technology interaction, such as humanlike cues raising social presence, over to journalism, and normative transfer, which applies to AI interlocutors the norms audiences hold toward journalism. A survey experiment in the United States, the United Kingdom, and Switzerland (N = 4,062) combined a conjoint task on six agent design attributes with a comparison of a text chatbot and an audiovisual persona. Audiovisual agents were chosen less often than text agents (-4.5 to -8.6 percentage points) and elicited less willingness to interact (Cohen's d -0.15 to -0.62). A persona of a real journalist was favored over an anonymous entity, w
    
[^34]: 关于伦理的“慢思考”：心智理论与神经道德推理的局限

    Thinking Slow about Ethics: Theory of Mind and the Limits of Neural Moral Reasoning

    [https://arxiv.org/abs/2612.31018](https://arxiv.org/abs/2612.31018)

    该论文提出心智理论（即对他人信念、欲望与意图的建模）是道德推理的构成性机制，缺乏可验证心智理论的AI系统无法实现智能体之间真正的道德协调。

    

    卡尼曼对自动化的“系统1”与深思式的“系统2”推理的区分，为伦理AI领域的三个开放问题提供了一个统一的功能性框架：衡量大语言模型实际在做什么、验证其推理何时可被审计、以及明确道德能动性所需的认知结构。我们提出一个扩展卡尼曼框架（该框架此前已被应用于AI推理领域）的假设：智能体之间的道德协调不能被还原为单个智能体的能力——在这种关系性意义上，当我们对另一个智能体的信念、欲望和意图进行建模时，“系统2”式的深思便被启用。因此，心智理论是道德推理的一种构成性机制，是道德推理的一个重要领域，但并非其全部。缺乏跨越完整“信念-欲望-意图”三元组的可验证心智理论的系统，无法执行这种道德协调形式所要求的识别过程。它们并非不道德……（原文摘要至此截断）

    arXiv:2612.31018v1 Announce Type: new  Abstract: Kahneman's distinction between automatic System~1 and deliberative System 2 reasoning offers a unifying, functional frame for three open problems in ethical AI: measuring what large language models do, verifying when their reasoning is auditable, and specifying the cognitive structure moral agency requires. We argue as a hypothesis extending Kahneman's framework, as previously applied to reasoning in AI, arguing that moral coordination between agents cannot be reduced to an individual-agent capacity: System 2-like deliberation in this relational sense is engaged when we model another agent's beliefs, desires, and intentions. Theory of Mind is therefore a constitutive mechanism of moral reasoning, a substantial domain though not the whole of moral reasoning. Systems lacking verifiable Theory of Mind across the full belief-desire-intention triad cannot perform the recognition that this form of moral coordination requires. They are not immo
    
[^35]: 非相干反馈：在正交化预训练中消除残差流的大规模激活

    Incoherent Feedback: Eliminating Residual-Stream Massive Activations in Orthogonalized Pretraining

    [https://arxiv.org/abs/2612.31016](https://arxiv.org/abs/2612.31016)

    提出HadaSmooth——在最终归一化与输出头之间插入固定的Kronecker Hadamard旋转，切断语言模型头与主干之间的三环节反馈回路，从而在9B MoE Transformer正交化预训练中消除残差流大规模激活，且零参数、推理零开销。

    

    即使一个9B混合专家Transformer的每个主干矩阵都采用旋转等变的Muon优化器，由于词嵌入和输出头仍使用AdamW，某一后层残差坐标仍会吸收最终归一化输入能量的近一半。我们将这些大规模激活追溯到一个与语言模型头相关的三环节反馈回路：交叉熵校准会沿隐藏状态均值注入一个词元共享的梯度（无论是否存在显式词表偏置），头侧的AdamW破坏了旋转对称性，而共享坐标将该轴反馈回主干。我们通过HadaSmooth切断这一回路——它是在最终归一化与输出头之间施加的一个固定Kronecker Hadamard旋转，为正交化预训练补齐了缺失的边界组件。HadaSmooth不增加任何参数，开销可忽略不计，并可代数地折叠进输出头（W_deploy <- W H），从而实现零开销推理。在9B预训练中，HadaSmooth将……（摘要原文在此处截断）

    arXiv:2612.31016v1 Announce Type: new  Abstract: Even when every trunk matrix of a 9B Mixtureof-Experts Transformer uses rotation-equivariant Muon, one late-layer residual coordinate still absorbs nearly half of the final normalization input energy because embeddings and the output head remain on AdamW. We trace these massive activations to a three-link feedback loop with the language-model head: cross-entropy calibration injects a token-shared gradient along the hidden-state mean (with or without explicit vocabulary biases), head-side AdamW breaks rotational symmetry, and shared coordinates feed that axis back into the trunk. We cut this loop with HadaSmooth, a fixed Kronecker Hadamard rotation between final normalization and the output head, supplying the missing boundary piece for orthogonalized pretraining. HadaSmooth adds zero parameters, adds negligible overhead, and folds algebraically into the head (Wdeploy <- WH) for zero-overhead inference. In 9B pretraining, HadaSmooth cuts 
    
[^36]: 观测应从何处进入？基于循环高斯状态的持续感知双路径融合方法

    Where Should Observations Enter? Dual-Path Integration for Continuing Sensing with Recurrent Gaussian States

    [https://arxiv.org/abs/2612.31009](https://arxiv.org/abs/2612.31009)

    提出GAUSSASSIM方法，围绕循环各向异性高斯场状态构建状态路径与查询路径两条观测融合通道，解决了稀疏测量重建非定常流场中“观测应进入循环状态还是查询读取”的核心架构设计问题。

    

    从物体附近的稀疏测量中重建稠密的非定常流场是一个欠定的逆问题，因为流场的大部分区域从未被直接观测。稀疏流场重建中常见的潜状态设计是将可用的测量压缩为单一潜状态，并从该状态解码每一个请求的坐标。尽管这种设计在时间传播上较为高效，但它将状态更新与查询读取耦合在了一起：当潜状态是解码器与观测之间的唯一接口时，每个查询都只能从同一个融合摘要中解码。这引出了一个核心设计问题：观测应该进入循环状态、查询读取，还是两者兼有？GAUSSASSIM通过围绕循环各向异性高斯场状态构建的两条观测路径来回答这一问题。状态路径将观测同化到高斯状态中，用于当前解码与后续传播，而查询路径则使用……（原文摘要在此处截断）

    arXiv:2612.31009v1 Announce Type: new  Abstract: Reconstructing dense unsteady flow fields from sparse measurements near an object is an underdetermined inverse problem, as most of the field is never directly observed. A common latent-state design for sparse flow reconstruction compresses the available measurements into a single latent state and decodes every requested coordinate from that state. Although efficient for temporal propagation, this design couples state updating with query readout: when the latent state is the decoder's sole interface to the observations, every query is decoded from the same fused summary. This raises a central design question: should observations enter the recurrent state, the query readout, or both? GAUSSASSIM addresses this question with two observation paths built around a recurrent anisotropic Gaussian field state. The state path assimilates observations into the Gaussian state for current decoding and subsequent propagation, while the query path uses
    
[^37]: 面向后期交互检索的精确、批量不变且快速的测试时查询优化

    Exact, Batch-Invariant and Fast Test-Time Query Optimization for Late-Interaction Retrieval

    [https://arxiv.org/abs/2612.31005](https://arxiv.org/abs/2612.31005)

    ExactTTO是一个测试时查询优化执行器，通过张量核心筛选加精确重算FP32最大值、认证工作集跳过无效重扫描以及固定顺序融合梯度更新，实现了位级精确、与批处理无关且快速的查询优化。

    

    测试时查询优化（TTO）通过针对冻结候选池执行少量梯度步骤来细化查询嵌入。对于后期交互检索器而言，结果取决于每一步扫描的执行方式：TF32张量核心会改变最大值和选中的向量，而批处理形状可能改变FP32矩阵乘积的归约顺序，因此同一请求在不同流量或内核下可能返回不同的排序结果。我们提出ExactTTO，一个执行器，其TTO运行结果与固定顺序的FP32参考实现位级一致，因此不受批处理影响。近似仅用于决定计算哪些乘积：张量核心先筛选候选，随后精确重算其FP32最大值；经过认证的工作集跳过无法改变结果的重扫描；融合循环按固定顺序应用每一步的梯度与Adam更新。在ViDoRe和BEIR上遵循GQR和ReFIT协议的实验中，每个查询都保持其参考排序不变。

    arXiv:2612.31005v1 Announce Type: new  Abstract: Test-time query optimization (TTO) refines a query embedding with a few gradient steps against a frozen candidate pool. With late-interaction retrievers, the outcome depends on how each step's scans are executed: TF32 tensor cores change maxima and selected vectors, and the batch shape can change the reduction order of FP32 matrix products, so the same request can return different rankings under different traffic or kernels. We present ExactTTO, an executor whose TTO runs are bitwise identical to a fixed-order FP32 reference and therefore independent of batching. Approximation only decides which products are computed: tensor cores filter candidates whose FP32 maxima are then recomputed exactly, certified working sets skip rescans that cannot change the result, and a fused loop applies each step's gradient and Adam update in a fixed order. Under the protocols of GQR and ReFIT on ViDoRe and BEIR, every query keeps its reference ranking und
    
[^38]: MedCOBE：在临床部署之前诊断大语言模型的协作失败

    MedCOBE: Diagnosing LLMs' Collaboration Failures before Clinical Deployment

    [https://arxiv.org/abs/2612.30989](https://arxiv.org/abs/2612.30989)

    提出了MedCOBE模拟沙盒，通过模拟部署场景的临床医生-AI交互来评估大语言模型，发现独立基准测试成绩无法预测LLM在真实临床协作中的失败（例如Claude-Opus-5决策准确率下降11.4%），从而填补了评估与部署之间的差距。

    

    大型语言模型正越来越多地被部署为临床领域的协作伙伴，通过交互方式支持临床医生。然而，对它们的评估往往依赖于MedQA式的基准测试，即在与外界隔离的非交互环境中评估LLM的知识。这种“评估-部署”之间的差距引发了一个问题：LLM在独立环境下的表现能否反映其通过交互支持临床医生的能力？通过对20个LLM的研究，我们观察到在类似部署场景的交互中出现了大幅性能下降，即使是LLM在独立环境下能够解决的案例也是如此（例如，Claude-Opus-5在决策准确率上下降了11.4%）。这表明仅凭独立环境评估不足以预测LLM在部署中的失败。为了在部署之前就发现这些部署阶段的失败，我们提出了MedCOBE，这是一个通过类似部署的临床医生-AI交互来评估LLM的模拟沙盒。MedCOBE量化了LLM的交互行为：能力

    arXiv:2612.30989v1 Announce Type: new  Abstract: Large language models are increasingly deployed as collaborative partners in the clinical domain, supporting clinicians through interaction. Yet their evaluation often relies on MedQA-style benchmarks that assess LLM knowledge in non-interactive, standalone settings. This evaluation-deployment gap raises a question: does an LLM's standalone performance reflect its ability to support clinicians through interaction? Across 20 LLMs, we observe large performance drops in deployment-like interactions, even on cases that the LLMs can solve in standalone settings (e.g., Claude-Opus-5 exhibits an 11.4% drop in decision accuracy). This shows that standalone evaluation alone is not sufficient to anticipate LLMs' failures in deployment. To address deployment-time failures before deployment, we introduce MedCOBE, a simulation sandbox that evaluates LLMs via deployment-like clinician-AI interactions. MedCOBE quantifies LLMs' interaction behavior: abi
    
[^39]: 部分信息下基于大语言模型多智能体协调的供应链中断恢复研究

    LLM-based Multi-Agent Coordination for Supply Chain Disruption Recovery under Partial Information

    [https://arxiv.org/abs/2612.30988](https://arxiv.org/abs/2612.30988)

    该论文提出了部分信息下基于大语言模型的多智能体协调框架用于供应链中断恢复，通过192个中断案例的模拟实验发现，决策辅助与防护栏机制能降低恢复成本，但找到成本最低的恢复方案仍是挑战，凸显了信息获取和行动约束的关键作用。

    

    供应链中断恢复需要在信息不完整的企业之间进行及时协调。我们研究了在涉及买方、供应商和承运商的模拟生产恢复场景中基于大语言模型（LLM）的协调机制。我们使用192个中断案例，将三种基于LLM的多智能体设置（基线、决策辅助、带防护栏的决策辅助）与基于规则的基准进行对比评估。结果显示，基线LLM智能体产生的运营成本高于基准；带决策辅助的设置减少了成本低效的恢复行为，但增加了错失恢复机会的情况；防护栏机制相比单独使用决策辅助能降低成本，但识别成本最低的恢复方案仍然具有挑战性。这凸显了信息获取与行动约束的重要性。

    arXiv:2612.30988v1 Announce Type: cross  Abstract: Supply chain disruption recovery requires timely coordination among firms with partial information. We investigate large language model (LLM)-based coordination in simulated production recovery involving a buyer, supplier, and carrier. We evaluate three LLM-based multi-agent settings (baseline, decision aids, and decision aids with guardrails) against a rule-based benchmark using 192 disruption cases. Baseline LLM agents incur higher operating costs than the benchmark. The setting with decision aids reduces cost-inefficient recoveries but increases missed recovery opportunities. Guardrails reduce costs relative to decision aids alone, but identifying the least-cost recovery package remains challenging. This highlights the importance of information acquisition and action constraints.
    
[^40]: ReFactor：反思增强的智能体视频生成框架

    ReFactor: Reflection-Augmented Agentic Video Generation

    [https://arxiv.org/abs/2612.30972](https://arxiv.org/abs/2612.30972)

    提出了ReFactor多轮智能体框架，将叙事视频生成建模为马尔可夫决策过程，并利用基于真实工具执行的21K条反思增强轨迹提升智能体的反思与自主纠错能力。

    

    叙事视频生成需要协调多个工具，并根据中间输出调整后续操作。现有方法通常依赖固定流程或一次性计划，当生成的输出偏离预期时往往会失败，且缺乏自主恢复机制。我们提出了ReFactor，一个多轮智能体框架，将叙事视频生成形式化为马尔可夫决策过程：在每一步，智能体根据叙事提示、执行历史和已生成的产物来选择工具调用，以最大化叙事完整性。由于视频生成需要多次连续的工具调用且缺乏有信息量的反馈，反思能力对于智能体检查生成的产物、诊断失败并指导纠正行动变得至关重要。为了增强智能体的反思能力，我们构建了21K条基于实际工具执行的反思增强轨迹。

    arXiv:2612.30972v1 Announce Type: cross  Abstract: Narrative video generation requires coordinating multiple tools and adapting subsequent operations to intermediate outputs. Existing approaches typically rely on fixed pipelines or one-shot plans, which often fail when generated outputs deviate from expectations and lack mechanisms for autonomous recovery. We propose ReFactor, a multi-turn agentic framework that formulates narrative video generation as a Markov decision process: At each step, the agent selects a tool call conditioned on the narrative prompt, execution history, and generated artifacts to maximize narrative completeness. Since video generation requires multiple sequential tool calls without informative feedback, the ability to reflection becomes crucial for agents to inspect generated artifacts, diagnose failures, and guide corrective actions. To enhance the agent's reflection ability, we construct 21K reflection-augmented trajectories grounded in actual tool executions 
    
[^41]: 哪个函数应优先审查？评估代码大语言模型在漏洞确认前的安全审查优先级排序能力

    Which Function First? Evaluating Code LLMs for Pre-Confirmation Security Review Prioritisation

    [https://arxiv.org/abs/2612.30962](https://arxiv.org/abs/2612.30962)

    该研究评估了四个代码大语言模型在漏洞确认前根据代码与运行上下文生成紧迫性敏感审查队列的能力，发现Claude在仅代码条件下能以10%预算将全部24个初始审查位置分配给漏洞变体，但在回顾性排序中其紧迫性NDCG@10%仅为0.320，表明其优先级判断能力仍有局限。

    

    代码大语言模型（Code LLM）能够识别潜在的源代码漏洞，但这并不能回答一个实际的安全审查问题：应该优先检查哪个尚未确认的函数？与漏洞识别不同，审查的紧迫性还取决于攻击者的可达性、访问限制以及潜在后果。我们研究了独立的代码大语言模型判断能否在漏洞确认之前，基于已有的代码和运行上下文，生成对紧迫性敏感的审查队列。我们构建了120对经过技术验证的漏洞-修复C代码对，并附带初步的AI辅助紧迫性分级，在“仅代码”和“代码+上下文”两种条件下评估了四个代码大语言模型，并与随机基线和Flawfinder基线进行对比。结果显示，在10%的预算下，Claude将漏洞变体置于全部24个仅代码审查的初始位置。然而，在对120个已知漏洞函数的另一项回顾性排序中，其平局平均的紧迫性NDCG@10%为0.320，而……（原文摘要至此不完整）

    arXiv:2612.30962v1 Announce Type: cross  Abstract: Code LLMs can identify potential source-code vulnerabilities, but this does not answer a practical security-review question: which unconfirmed function should be inspected first? Unlike vulnerability recognition, review urgency also depends on attacker reachability, access constraints, and potential consequences. We investigate whether independent code-LLM judgements can induce urgency-sensitive review queues from code and operational context available before vulnerability confirmation. We construct 120 technically validated vulnerable-patched C pairs with provisional, AI-assisted urgency grades, and evaluate four code LLMs under Code-only and Code+Context conditions alongside random and Flawfinder baselines. Claude places vulnerable variants in all 24 initial Code-only review positions at a 10% budget. Yet, in a separate retrospective ranking of the 120 known-vulnerable functions, its tie-averaged urgency NDCG@10% is 0.320, against a 
    
[^42]: 面向标签噪声鲁棒直接偏好优化的共形偏好加权

    Conformal Preference Weighting for Label-Noise-Robust Direct Preference Optimization

    [https://arxiv.org/abs/2612.30959](https://arxiv.org/abs/2612.30959)

    针对DPO中偏好标签易被污染的问题，论文提出共形偏好加权方法，利用拆分共形 p 值与共形分位数界对偏好对进行加权，实现了对标签噪声鲁棒的直接偏好优化。

    

    直接偏好优化及其中不确定性感知的变体均假设附着在每个响应对上的偏好标签是正确的。然而，在真实的对齐语料库和自动化流程中，标签损坏无处不在；一个被翻转的偏好会主动反转成对梯度，使策略朝着它本应拒绝的响应方向训练。现有的启发式方法（如 TUR-DPO）试图通过模型内部的不确定性分数来缓解这一问题。我们揭示出，在确定性推理抽取条件下，这种启发式方法会悄然坍缩为一个无信息的常数（0.8912，零方差），在干净与被污染的数据对上均是如此，并且在 9 组配对实验中有 8 组里，TUR-DPO 在标签噪声下的表现低于 β 匹配的 DPO。为解决这一问题，我们引入了共形偏好加权及其多视图泛化版本 CPW+。CPW 将用于偏好非一致性的拆分共形 p 值与数据对上的共形分位数界相结合……

    arXiv:2612.30959v1 Announce Type: new  Abstract: Direct Preference Optimization (DPO) and its uncertainty-aware variants assume the preference label attached to each response pair is correct. In real-world alignment corpora and automated pipelines, however, label corruption is pervasive; a flipped preference actively inverts the pairwise gradient, training the policy toward the very response it should reject. Existing heuristics such as TUR-DPO attempt to mitigate this through model-internal uncertainty scores. We reveal that under deterministic reasoning extraction, this heuristic silently collapses into an uninformative constant (0.8912, zero variance) across both clean and corrupted pairs, and TUR-DPO falls below $\beta$-matched DPO under label noise in 8 of 9 paired runs. To resolve this, we introduce Conformal Preference Weighting (CPW) and its multi-view generalization CPW+. CPW combines split-conformal p-values for preference nonconformity with a conformal quantile bound on pair
    
[^43]: UREA：像化学家一样阅读，像编译器一样落笔提交

    UREA: Read Like a Chemist, Commit Like a Compiler

    [https://arxiv.org/abs/2612.30952](https://arxiv.org/abs/2612.30952)

    UREA 提出了一个智能体框架，让通用视觉-语言模型像化学家一样灵活阅读整篇化学合成论文并维护共享化合物台账，再由确定性化学编译器结合结构验证与数量对账机制，实现对分散反应信息的忠实、明确且可验证的结构化提取。

    

    化学合成论文将反应细节分散在图式、表格、图注和实验步骤之中，这使得忠实的自动化提取十分困难。我们提出了 UREA（UREA 反应提取智能体），一个面向整篇文档多模态阅读的智能体框架。一个通用的视觉-语言模型负责将图像与文本交叉引用、按需查看局部区域，并维护一个共享的化合物台账；与此同时，一个确定性的化学编译器将这些定义解析为结构化记录。该工作流程结合了“一标签一结构”的书写方式、结构验证、证据指针和数量对账机制——即通过将最终记录与预先建立的反应清单进行核对，来检测当模型仅对论文中部分反应输出语法有效内容时所发生的静默截断。UREA 不强迫僵硬的单次提取，而是保持对源文档解读的灵活性，同时使记录的提交过程明确且可验证。

    arXiv:2612.30952v1 Announce Type: new  Abstract: Chemical synthesis papers distribute reaction details across schemes, tables, captions, and experimental procedures, making faithful automated extraction difficult. We present UREA (UREA Reaction Extracting Agent), an agentic framework for whole-document multimodal reading. A general-purpose vision-language model cross-references figures with text, inspects local regions at will, and maintains a shared compound ledger, while a deterministic chemistry compiler resolves these definitions into structured records. The workflow combines one-label-one-structure authoring, structural validation, evidence pointers, and count reconciliation---checking final records against an upfront inventory to detect silent truncation when a model outputs valid syntax for only a subset of a paper's reactions. Rather than forcing rigid single-pass extraction, UREA keeps source interpretation flexible while making record commitment explicit and verifiable. After
    
[^44]: SpatialAfford：面向三维可供性定位的统一空间上下文解析

    SpatialAfford: Unified Spatial Context Parsing for 3D Affordance Grounding

    [https://arxiv.org/abs/2612.30950](https://arxiv.org/abs/2612.30950)

    提出了统一的场景中心框架SpatialAfford，通过上下文视图筛选模块与分层可供性定位模块解析空间上下文，实现零样本三维可供性定位，有效缓解相似实体空间歧义与稀疏不规则区域的定位不确定性问题。

    

    三维可供性定位旨在根据自然语言指令在三维场景中定位细粒度的可操作区域。由于相似实体之间的空间歧义，以及稀疏、不规则和部分可见的可供性区域所带来的定位不确定性，该任务仍然极具挑战性。现有方法主要利用场景上下文进行目标识别，而其在后续可供性定位中的作用尚未得到充分探索。为应对这些挑战，我们提出了SpatialAfford，一个用于零样本三维可供性定位的统一场景中心框架。SpatialAfford引入了一个上下文视图筛选模块，将多视角观测组织为三维实体组，并通过语义和空间推理筛选出关系一致的视图。随后，它采用分层可供性定位模块，利用中间三维可供性假设来引导针对性的重新观测以及跨……的渐进式细化。

    arXiv:2612.30950v1 Announce Type: cross  Abstract: 3D affordance grounding aims to localize fine-grained actionable regions in 3D scenes from natural-language instructions. It remains challenging due to spatial ambiguity among similar entities and localization uncertainty caused by sparse, irregular, and partially visible affordance regions. Existing methods primarily exploit scene context for target identification, leaving its role in subsequent affordance localization underexplored. To address these challenges, we propose SpatialAfford, a unified scene-centric framework for zero-shot 3D affordance grounding. SpatialAfford introduces a contextual view curation module that organizes multi-view observations into 3D entity groups and curates relation-consistent views through semantic and spatial reasoning. It then employs a hierarchical affordance localization module that leverages intermediate 3D affordance hypotheses to guide targeted re-observation and progressive refinement across re
    
[^45]: 符号音乐大语言模型潜在空间中的音乐概念

    Musical Concepts in the Latent Space of Symbolic Music LLMs

    [https://arxiv.org/abs/2612.30933](https://arxiv.org/abs/2612.30933)

    本文提出一种基于锚点的投影方法，验证了预训练符号音乐模型（如 ARIA 和 CLaMP3）的嵌入空间蕴含音乐上有意义的连续维度（年代、效价、唤醒度、音高），并在音乐大语言模型嵌入上相比手工特征取得了更好的排序恢复效果。

    

    预训练的符号音乐模型所输出的嵌入空间，其几何结构可能反映具有音乐意义的维度。我们通过一种基于锚点的投影方法来检验这一想法：该方法从一小组带标注的样本中构建一维坐标轴，并根据数据点沿该轴的位置预测目标值。我们将使用 musif 提取的手工符号描述符（包含 jSymbolic 和 music21 特征）与来自预训练模型 ARIA 和 CLaMP3 的全局 MIDI 嵌入进行比较。我们评估了四个连续维度轴：作品创作年代、效价、唤醒度和音高。模型选择通过对锚点选择规则、锚点数量、表示空间变换和投影变体进行网格搜索来完成，并基于 Spearman 相关性进行验证。在音乐大语言模型的嵌入上，我们的方法在大多数设置中提升了排序恢复能力，同时通常选择更简洁的处理流程和更小的锚点集。在 ASAP 年代数据集上，嵌入……（原文摘要在此处截断）

    arXiv:2612.30933v1 Announce Type: cross  Abstract: Pretrained symbolic-music models output embedding spaces whose geometry may reflect musically meaningful dimensions. We test this idea with an anchor-based projection method that builds a one-dimensional axis from a small set of labeled examples and predicts target values from positions along that axis. We compare handcrafted symbolic descriptors extracted with musif (which includes jSymbolic and music21 features) against global MIDI embeddings from the pretrained ARIA and CLaMP3 models. We evaluate four continuous axes: composition chronology, valence, arousal, and pitch. Model selection uses a grid search over anchor-selection rules, anchor cardinality, representation-space transformations, and projection variants, with validation based on Spearman correlation. On music LLM embeddings, our method improves rank recovery on most settings while typically selecting simpler pipelines and smaller anchor sets. On ASAP chronology, embeddings
    
[^46]: AION：面向AI原生6G的智能体意图驱动编排框架

    AION: Agentic Intent-Driven Orchestration for AI-Native 6G

    [https://arxiv.org/abs/2612.30927](https://arxiv.org/abs/2612.30927)

    该论文提出AION框架，将6G中各利益相关者的异构意图转化为基于3GPP模型的可度量目标，并通过可插拔智能体架构（结合MCP与A2A协议、推理与执行分离）协调目标的自动化实现。

    

    6G服务的零接触管理需要跨技术与管理域协调服务客户、服务提供商和网络运营商的意图。然而，仅靠意图翻译并不能解决所产生目标如何落地、协调和实现的问题。为此，本工作提出了AION——一个面向AI原生6G的智能体意图驱动编排框架。AION将异构的利益相关者意图转化为基于3GPP意图模型、KPI定义和服务需求的可度量目标。一个由专业化、可插拔智能体构成的管理与编排架构协调这些目标的实现，将生成式推理与执行分离，并通过模型上下文协议（MCP）访问成熟平台。各智能体通过基于事件流的智能体到智能体（A2A）绑定进行通信，支持动态智能体发现以及持久、可审计的（摘要在此处截断）

    arXiv:2612.30927v1 Announce Type: new  Abstract: Zero-touch management of 6G services requires reconciling the intents of service customers, service providers, and network operators across technological and administrative domains. Intent translation alone, however, does not address how the resulting objectives are grounded, coordinated, and fulfilled. In response, this work presents AION, an agentic intent-driven orchestration framework for AI-native 6G. AION translates heterogeneous stakeholder intents into measurable objectives grounded in 3GPP intent models, KPI definitions, and service requirements. A management and orchestration fabric of specialized, pluggable agents coordinates the fulfillment of these objectives, separating generative reasoning from execution and relying on established platforms accessed through the Model Context Protocol (MCP). Agents communicate via an Agent-to-Agent (A2A) binding over event streaming that supports dynamic agent discovery and durable, auditab
    
[^47]: 超越软件工程的人工智能：当智能体技能离开代码库之时

    Beyond AI for Software Engineering: When Agent Skills Leave the Codebase

    [https://arxiv.org/abs/2612.30917](https://arxiv.org/abs/2612.30917)

    该论文首次对GitHub上25万余个智能体“技能”文件进行大规模领域分类分析，发现这种原本为软件工程设计、缺乏代码审查机制的自然语言指令格式已扩散到医学、法律等专业领域，可能将专业知识交付给无法核实其内容的普通用户。

    

    生成式人工智能以患者、客户和公民的身份触达大众，而软件智能体通过“技能”扩展了它为人们提供的服务：技能是一种自然语言指令文件，用于告知智能体该做什么以及何时去做。这种技能格式最初是为软件工程（SE）任务设计的，并不包含软件工程中对代码所施加的审查机制，然而GitHub上已经出现了数百万个技能文件，它们服务于哪些领域尚不清楚。如果技能中编码了医学或法律等领域的专业流程，那么这种格式已经触及那些将专业任务委托给智能体、却可能无法核实技能所指示内容的人群。我们通过领域关键词过滤从GitSkills数据集中选取了253,002个技能，采用经人工标注验证的零样本大语言模型提示方法将其归类到OECD研发领域分类体系中，并比较了各领域技能被复制（fork）的广泛程度以及被修改的频率。我们发现：（i）这些关键词命中的技能中有40.8%……（原文摘要在此处截断）

    arXiv:2612.30917v1 Announce Type: cross  Abstract: Generative AI reaches people as patients, clients, and citizens, and software agents extend what it does for them through skills: natural-language instruction files that tell an agent what to do and when. The skill format was designed for software engineering (SE) tasks and carries none of the review that SE applies to code, yet millions of skill files have appeared on GitHub, and which domains they serve is unknown. If skills encode procedures from medicine or law, the format has reached people who hand professional tasks to agents and who may not be able to check what a skill instructs. We select 253,002 skills from the GitSkills dataset with a domain-keyword filter, classify them into the OECD Fields of Research and Development with zero-shot large language model prompting validated against manual annotation, and compare how widely skills in each field are copied and how often they are revised. We find that (i) 40.8% of these keywor
    
[^48]: SonoArena：构建并评估超声检查中的智能体决策

    SonoArena: Formulating and Benchmarking Agentic Decision-Making in Ultrasound Examination

    [https://arxiv.org/abs/2612.30897](https://arxiv.org/abs/2612.30897)

    该论文将超声检查形式化为部分可观测马尔可夫决策过程（POMDP），并提出了交互式基准SonoArena，系统评估了24种基于大语言模型的智能体策略在序贯采集证据与决策报告方面的能力。

    

    超声检查是一个序贯决策过程：超声医师会解读目前所获得的证据，决定下一步扫描的位置，并在证据充分时停止检查。以往关于超声AI的研究在很大程度上忽略了这一决策循环。在本工作中，我们将超声检查形式化为部分可观测马尔可夫决策过程（POMDP），其中诊断证据只有在执行相应的采集动作后才会被揭示。基于这一形式化，我们提出了SonoArena，一个交互式基准测试，其中超声智能体需要序贯地采集诊断证据并决定报告什么内容。我们从理论上刻画了不同类型策略的运行机制，这一理论分析也得到了实证结果的支持。我们对24种基于大语言模型（LLM）的策略配置进行了基准测试，涵盖通用型策略和经过任务训练的策略。表现最强的任务训练型策略在评估中超越了……

    arXiv:2612.30897v1 Announce Type: new  Abstract: Ultrasound examination is a sequential decision-making process: a sonographer interprets the evidence acquired so far, decides where to scan next, and stops once the evidence is sufficient. Previous work on ultrasound AI has largely overlooked this decision loop. In this work, we formulate ultrasound examination as a partially observable Markov decision process (POMDP), in which diagnostic evidence is revealed only when the corresponding acquisition action is taken. Building on this formulation, we introduce SonoArena, an interactive benchmark in which ultrasound agents sequentially acquire diagnostic evidence and decide what to report. We theoretically characterize the operating regimes of different policy types, which is then supported by the empirical results. We benchmark 24 Large Language Model (LLM)-based policy configurations, spanning general-purpose and task-trained policies. The strongest task-trained policy outperforms the eva
    
[^49]: 一种基于四分支对比学习的串联质谱代谢物鉴定框架

    A four-branch contrastive learning framework for metabolite identification from tandem mass spectra

    [https://arxiv.org/abs/2612.30890](https://arxiv.org/abs/2612.30890)

    QuadCoMS是一种四分支对比学习框架，通过在共享嵌入空间中对齐多种分子与质谱表示并结合推理时的非对称融合机制，在MassSpecGym基准上显著提升了串联质谱代谢物结构鉴定的检索性能。

    

    将化学结构分配给通过串联质谱（MS/MS）测量的代谢物，对于从天然样品中发现药物、识别临床生物标志物以及绘制生化通路图谱至关重要。然而，结构注释仍然具有挑战性，因为单个分子式可能对应数百个同分异构体候选物，而碎片化谱图只能提供底层分子的部分视图。我们在本文中介绍QuadCoMS，一个四分支对比学习框架，它在共享的512维嵌入空间中对齐分子和谱图表示。得益于四种互补表示的联合对齐以及推理阶段的非对称融合机制，QuadCoMS在标准化的MassSpecGym分子式约束基准上超越了先前的检索方法，在留出测试集上实现了25.9%的Recall@1、53.8%的Recall@5和78.4%的Recall@20。

    arXiv:2612.30890v1 Announce Type: cross  Abstract: Assigning chemical structures to metabolites measured by tandem mass spectrometry (MS/MS) is essential for drug discovery from natural samples, clinical biomarker identification, and the mapping of biochemical pathways. However, structure annotation remains difficult because a single molecular formula can correspond to hundreds of isomeric candidates, and fragmentation spectra provide only a partial view of the underlying molecule. Here we introduce QuadCoMS, a four-branch contrastive learning framework that aligns molecular and spectral representations within a shared 512-dimensional embedding space. Thanks to the joint alignment of four complementary representations and an inference-time asymmetric fusion mechanism, QuadCoMS outperforms prior retrieval methods on the standardized MassSpecGym formula-constrained benchmark, achieving Recall@1 of 25.9%, Recall@5 of 53.8%, and Recall@20 of 78.4% on the held-out test split. Furthermore, e
    
[^50]: 机器校验的多项式形式化验证：利用AI编写的Lean证明获得更紧的加法器界

    Machine-Checked Polynomial Formal Verification: Tighter Adder Bounds with AI-Written Lean Proofs

    [https://arxiv.org/abs/2612.30879](https://arxiv.org/abs/2612.30879)

    该论文首次通过机器校验的方式，由LLM智能体在人类指导下用Lean 4编写证明，对任意位宽的RCA、CoSA和CLA加法器证明了精确的BDD规模、功能正确性和多项式验证代价，填补了PFV界从未被机器证明的空白。

    

    形式化验证是电路设计的标准组成部分，但其运行时间在一般情况下是不可预测的。多项式形式化验证（PFV）通过证明一整类电路的验证耗时为多项式时间来解决这个问题，例如借助二元决策图（BDD）。然而，这些界依赖于对BDD规模的冗长纸笔式案例分析，且此前从未有任何一个界通过机器对所有输入位宽得到证明。在这项工作中，我们在Lean 4和Mathlib中对先前PFV工作的加法器结果进行了形式化。在BDD规模和If-Then-Else（ITE）调用代价的语义模型之上，我们对行波进位加法器（RCA）、条件求和加法器（CoSA）以及可作用于任意前缀网络的超前进位加法器（CLA），针对每一种位宽证明了精确的BDD规模、功能正确性和多项式验证代价。一个大型语言模型（LLM）智能体在人类指导下编写这些证明，并由Lean内核对全部证明进行检查。

    arXiv:2612.30879v1 Announce Type: cross  Abstract: Formal verification is a standard part of circuit design, but its runtime is unpredictable in the general case. Polynomial Formal Verification (PFV) addresses this problem by proving that the verification of a whole class of circuits takes polynomial time, e.g., with Binary Decision Diagrams (BDDs). However, these bounds rest on long pen-and-paper case analyses over BDD sizes, and none of them has been proved by machine for all input widths. In this work, we formalize the adder results of previous PFV work in Lean 4 and Mathlib. On a semantic model of BDD size and of the cost of If-Then-Else (ITE) calls, we prove exact BDD sizes, functional correctness and polynomial verification cost for the Ripple Carry Adder (RCA), the Conditional Sum Adder (CoSA) and the Carry Lookahead Adder (CLA) over any prefix network, for every width. A Large Language Model (LLM) agent writes the proofs under human guidance, and the Lean kernel checks all of t
    
[^51]: 漂移与合并：大语言模型文本退化的动力学

    Drifting and Merging: The Dynamics of LLM Degeneration

    [https://arxiv.org/abs/2612.30866](https://arxiv.org/abs/2612.30866)

    本文提出用“漂移”与“合并”两种自回归效应刻画大语言模型文本退化的动力学机制，并定义了仅凭提示词即可测量的漂移时间与合并时间，用以预测生成陷入持续重复的崩溃时刻。

    

    大语言模型在输出已经不再产生有意义进展之后，仍可以长时间继续生成文本。是什么决定了生成过程是继续发展文本，还是变得空洞、不连贯或重复？自 Holtzman 等人（2020）以来，大量研究集中于通过解码和微调方法来减少这些问题，但这些问题在生成过程中如何演变仍知之甚少。我们通过两种自回归效应来归纳这些文本退化形式：漂移使生成文本的分布偏离自然语言分布，而合并使来自不同历史上下文的预测变得越来越相似。为了定量检验这一框架，我们聚焦于持续性重复现象，其发生时间相对容易识别。我们将这一发生时刻称为崩溃时间。我们仅从提示词出发定义并测量漂移时间和合并时间（τ_drift 和 τ_merge），并用它们来预测……（原文摘要在此处截断）

    arXiv:2612.30866v1 Announce Type: cross  Abstract: An LLM can continue generating long after its output has stopped making meaningful progress. What determines whether generation continues to develop the text or becomes generic, incoherent, or repetitive? Since Holtzman et al. (2020), much research has focused on decoding and fine-tuning methods to reduce these problems, but how they develop during generation remains poorly understood. We organize these forms of text degeneration through two autoregressive effects: drifting moves the distribution of generated text away from the natural-language distribution, while merging makes predictions from different histories increasingly similar. To test this framework quantitatively, we focus on persistent repetition, whose onset is relatively easy to identify. We call this onset time the collapse time. We define and measure drifting and merging times, $\tau_{\mathrm{drift}}$ and $\tau_{\mathrm{merge}}$, from prompts alone and use them to predic
    
[^52]: TrieDecision：一种用于开放集多模态决策的层次化解耦架构

    TrieDecision: A Hierarchically Decoupled Architecture for Open-Set Multimodal Decisions

    [https://arxiv.org/abs/2612.30851](https://arxiv.org/abs/2612.30851)

    提出TrieDecision——一种基于字典树结构的层次化解耦决策架构，通过层级间单向推进与块内双向交互解耦上下文、问题和候选，实现多级复用，从而支持开放集多模态决策的高效单次概率估计。

    

    高吞吐量的多模态决策任务需要单次前向传播完成候选概率估计，而非缓慢的自回归生成。然而，现有的决策范式依赖于粗粒度的划分，导致其与现实世界中“共享上下文—多个问题—可变候选”这一自然三级层次结构之间存在根本性的共享粒度不匹配。由于将上下文复用与表示耦合混为一谈，这些方法会在兄弟问题之间以及竞争选项之间诱导不必要的横向单向信息流动，同时将概率读出绑定在原生语言模型输出头的固定选项符号上。为解决这一问题，我们提出了TrieDecision，一种新颖的基于Trie（字典树）结构的共享上下文决策架构：（1）TrieDecision通过层级间的单向推进和块内的双向交互来解耦上下文、问题和候选，实现多级复用而无需向上反馈或横向混合。

    arXiv:2612.30851v1 Announce Type: new  Abstract: High-throughput multimodal decision tasks require single-pass candidate probability estimation rather than slow autoregressive generation. However, existing decision-making paradigms rely on coarse partitions, causing a fundamental sharing granularity mismatch with the natural three-level hierarchy of shared context, multiple questions, and variable candidates in the real world. By conflating context reuse with representational coupling, they induce unwanted lateral unidirectional flow across sibling questions and competing options while binding probability readout to fixed option symbols in the native language-model head. To address this, we propose TrieDecision, a novel Trie-structured shared-context decision architecture: (1) TrieDecision decouples context, questions, and candidates via inter-level unidirectional progression and intra-block bidirectional interaction, enabling multi-level reuse without upward feedback or lateral mixing
    
[^53]: 聚类数目难题：确定聚类数量的系统性基准测试与最佳实践指南

    The Cluster Count Conundrum: A Systematic Benchmark and Best Practices Guide for Determining the Number of Clusters

    [https://arxiv.org/abs/2612.30845](https://arxiv.org/abs/2612.30845)

    本文对确定聚类数量的两大类策略——事后选择方法与自动聚类算法——进行了系统性基准评估，填补了以往仅关注事后方法且局限于简单数据集评估的空白，并提供了最佳实践指南。

    

    无监督聚类的一个核心挑战在于算法性能严重依赖于超参数配置。在缺乏外部指导的情况下，进行这种参数选择并非易事。可以说，最关键的选择是聚类数量 $k$，许多算法必须预先获知该值。尽管最优的 $k$ 可能取决于任务特定因素（如可解释性约束），但它通常必须仅从无标签数据中推断得出。针对这一问题的解决方案遵循两种策略：一类是从候选聚类结果集合中选择 $k$ 的事后方法，另一类是在执行过程中于内部确定聚类数量的自动聚类算法。现有的综述和基准测试主要集中于事后方法，且往往仅在复杂度有限的数据集（如二维合成数据）上对其进行评估。本文对这两种策略均进行了综述，并使用……对它们进行评估。

    arXiv:2612.30845v1 Announce Type: cross  Abstract: A central challenge in unsupervised clustering lies in the heavy dependence of algorithmic performance on hyperparameter configurations. Without external guidance, navigating this parameter selection is non-trivial. Arguably the most crucial choice is the number of clusters $k$, which must be known a priori for many algorithms. Although the optimal $k$ can depend on task-specific factors such as interpretability constraints, it often must be inferred from unlabeled data alone. Solutions to this problem follow two strategies: post-hoc methods that select $k$ from a set of candidate clustering results, and automatic clustering algorithms that determine the number of clusters internally during execution. Existing reviews and benchmarks have focused primarily on post-hoc methods, often evaluating them only on datasets of limited complexity, such as two-dimensional synthetic data. This paper reviews both strategies and evaluates them using 
    
[^54]: 一群“迷宫奇兵”：利用具身与去中心化交互将负载运送至目标

    A mazing swarm transports a payload to target using embodied and decentralized interactions

    [https://arxiv.org/abs/2612.30835](https://arxiv.org/abs/2612.30835)

    该论文提出一种具身化与去中心化相结合的集群协作运输方法，通过机器人物理设计中的机械交互和邻居间的分布式信息中继协议，使集群无需显式感知、全局信息或中央协调，即可在复杂迷宫中将负载运送到目标。

    

    在复杂环境中进行协作运输在蚂蚁中十分普遍，但在机器人集群中仍难以实现。本文提出了一种去中心化的方法，使机器人集群能够在复杂迷宫中协作地将负载运输到目标位置。我们证明，将体现在机器人物理设计中的机械交互与邻居之间的分布式信息中继协议相结合，能够成功引导负载到达目标。具身化设计使机器人无需对负载或障碍物进行显式感知，并降低了对转向机构的需求；分布式信息中继协议使集群无需依赖直接的全局信息或中央协调元素，即使在没有直接视线的情况下也能完成运输。该方法是分层的：在物理层，协作运输会自发涌现，但方向是随机的；在逻辑层，一个最小化的协……（摘要原文在此处截断）

    arXiv:2612.30835v1 Announce Type: cross  Abstract: Cooperative transport in complex environments prevails in ants, but remains difficult to implement in robotic swarms. Here we propose a decentralized approach where a swarm cooperatively transports a payload to a target in a complex maze. We show that combining mechanical interactions embodied in the robots' physical design with a distributed information-relaying-protocol between neighbors successfully guides a payload to a target. The embodied design makes the robots independent of explicit sensing of the payload or obstacles and alleviates the need for a steering mechanism; the distributed information-relaying-protocol makes the swarm independent of direct global-information or a central coordinating-element, facilitating transport even in the absence of a direct line-of-sight. The approach is hierarchical: at the physical layer, cooperative transport spontaneously emerges but at a random direction; at the logical layer, a minimal co
    
[^55]: ManiCycle：通过权重编辑实现策略自我提升的闭环

    ManiCycle: Closing the Loop on Policy Self-Improvement with Weight Editing

    [https://arxiv.org/abs/2612.30834](https://arxiv.org/abs/2612.30834)

    ManiCycle是一个自主闭环自我提升框架，由编程智能体开发任务与重置程序、收集验证演示并训练视觉运动策略，通过在针对性微调和直接权重编辑之间智能选择来持续改进机器人操作策略，在仿真和真实硬件上均显著提升任务成功率。

    

    开发可靠的操作策略需要人工投入来收集演示数据、重置场景以及诊断部署失败问题。ManiCycle 在任务和工作站配置完成后即可自主运行这一循环。一个编程智能体负责开发任务与重置程序，收集经验证的演示数据，并训练初始的视觉运动策略。它利用策略滚动执行的证据来决定是针对目标演示进行微调，还是直接编辑模型权重，然后在闭环试验中评估所得策略。在17个LIBERO任务上对保留的初始状态进行测试，成功率从初始ACT（R1）的64.52%提升到一次ManiCycle更新（R2）后的79.57%，两次更新（R3）后达到84.68%，相比之下，使用随机初始状态演示训练的ACT仅为74.19%。在真实硬件上，权重编辑将杯子递接任务的成功率从15.4%提升到76.9%，将碗放置任务的成功率从69.2%提升到84.6%。对于硬币插入任务，使用20条演示数据，成功率从0%提升到38.5%，从53.8%提升到92%。

    arXiv:2612.30834v1 Announce Type: cross  Abstract: Developing reliable manipulation policies requires human effort to collect demonstrations, reset scenes, and diagnose deployment failures. ManiCycle autonomously runs this cycle after task and workstation configuration. A coding agent develops task and reset programs, collects verified demonstrations, and trains an initial visuomotor policy. It uses rollout evidence to choose between fine-tuning on targeted demonstrations and direct weight editing, then evaluates the resulting policy in closed-loop trials. On held-out starts across 17 LIBERO tasks, success rises from 64.52% for initial ACT (R1) to 79.57% after one ManiCycle update (R2) and 84.68% after two (R3), compared with 74.19% for ACT with random-start demonstrations. On hardware, weight editing raises success from 15.4% to 76.9% for cup handover and from 69.2% to 84.6% for bowl placement. For coin insertion, success rises from 0% to 38.5% with 20 demonstrations, from 53.8% to 92
    
[^56]: 当更简单反而泛化更好：跨队列步态分级中的步行速度、运动表征与临床意义

    When Less Generalizes Better: Walking Speed, Motion Representations and Clinical Meaning in Cross-Cohort Gait Grading

    [https://arxiv.org/abs/2612.30831](https://arxiv.org/abs/2612.30831)

    研究表明，在跨队列帕金森病步态分级任务中，仅使用步行速度这一简单特征的模型泛化性能反而优于更复杂的运动表征方法。

    

    丰富的运动表征拓展了自动化临床步态评估的可能性，但其在异质性临床队列之间的泛化价值仍不明确。我们利用包含110名参与者共2,953次步行的四个CARE-PD队列，研究了表征复杂度、跨队列预测性能与临床测量之间的关系。仅基于步行速度的四级预测器在描述性基准比较中取得了0.544的官方CARE-PD宏观F1分数，超过了多种先进方法的报告成绩，包括STRIDE（0.4425）和仅使用概念的BioGait分类器（0.502）。在对107名参与者共2,908次步行的主要三级分析中，采用仅基于源数据的模型选择进行匹配的留一队列评估，结果显示仅使用步行速度的宏观F1为0.596，而结合姿态摘要时为0.412（配对差异-0.183，95% CI [-0.240, …（摘要截断）

    arXiv:2612.30831v1 Announce Type: new  Abstract: Rich motion representations have expanded the possibilities of automated clinical gait assessment, yet their value for generalization across heterogeneous clinical cohorts remains unclear. We investigate the relationship between representation complexity, cross-cohort predictive performance and clinical measurement using four CARE-PD cohorts comprising 2,953 walks from 110 participants.   A four-grade predictor based solely on walking speed achieved an official CARE-PD macro-F1 of 0.544, exceeding reported scores for several advanced approaches, including STRIDE (0.4425) and the concept-only BioGait classifier (0.502), in descriptive benchmark comparisons. In the primary three-grade analysis of 2,908 walks from 107 participants, matched leave-one-cohort-out evaluation with source-only model selection yielded a macro-F1 of 0.596 for walking speed alone and 0.412 when combined with pose summaries (paired difference -0.183, 95% CI [-0.240, 
    
[^57]: 基于分阶段并行推测的免训练检索增强生成加速方法

    Training-Free Speedup for Retrieval-Augmented Generation with Staged Parallel Speculation

    [https://arxiv.org/abs/2612.30830](https://arxiv.org/abs/2612.30830)

    本文提出免训练、即插即用的SPS框架，通过在分阶段检索中让推理与检索并行运行，在不牺牲答案质量的前提下大幅降低RAG的生成延迟。

    

    检索增强生成（RAG）利用外部知识库来提升大语言模型（LLM）所生成答案的质量。然而，从大规模数据库中检索相关文档可能非常耗时，而现有的RAG方法主要关注提升准确性，往往忽视了延迟问题。本文提出了分阶段并行推测（Staged Parallel Speculation，SPS），这是一个无需训练的RAG框架，能够在不牺牲答案质量的前提下实现显著的延迟降低。与许多依赖任务特定训练或模型修改的先前方法不同，SPS是一种即插即用的方法，无需对底层模型进行任何更改。我们的框架使推理系统和检索系统能够在分阶段检索过程中并行运行，从而消除了推理过程中的频繁暂停，并显著加速了生成。此外，在每个检索-生成阶段，SPS首先使用一个模……

    arXiv:2612.30830v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) leverages external knowledge bases to enhance the quality of answers produced by large language models (LLMs). However, retrieving relevant documents from large-scale databases can be time-consuming, and existing RAG methods primarily focus on improving accuracy while often overlooking latency. In this paper, we introduce Staged Parallel Speculation (SPS), a training-free RAG framework that achieves substantial latency reduction without sacrificing answer quality. Unlike many prior approaches that rely on task-specific training or model modifications, SPS is a plug-and-play method that requires no changes to the underlying models. Our framework enables the inference and retrieval systems to run in parallel during staged retrieval, thereby eliminating frequent pauses in the inference process and significantly accelerating generation. Furthermore, at each retrieval-generation stage, SPS first uses a mod
    
[^58]: 加法中的错误转向：大语言模型算术错误的产生、路由与纠正

    A Wrong Turn in Addition: Generation, Routing, and Correction of Arithmetic Errors in LLMs

    [https://arxiv.org/abs/2612.30827](https://arxiv.org/abs/2612.30827)

    该论文通过因果干预将大语言模型的加法错误分解为产生、回读路由和下游兼容性三个环节，并首次揭示错误传播与错误表征在模型内部共存——即使模型已走上错误路线，其内部状态仍保留着可检测的错误证据，为算术错误的发现与纠正提供了机制依据。

    

    尽管数学推理领域进展迅速，大型语言模型在基础算术上仍然出奇地脆弱。我们探究了局部算术错误如何演变为持久的自回归轨迹，以及当模型已经走上错误路线后，该错误的证据是否仍然存在于模型内部。通过使用保留数字的进位匹配反事实和因果干预，我们将多操作数加法错误分解为错误产生、回读路由和下游兼容性三个环节。自然发生的“差一”进位错误的特征在于进位敏感影响的减弱，而随后输出的数字会通过局部化的查询-键交互，在局部低进位延续路线与高进位延续路线之间做出选择。至关重要的是，错误传播与错误表征是共存的：模型可以沿着错误路线继续生成，同时其下游状态仍然对回读数字是否与上下文算术兼容保持敏感。这种延迟的（摘要在此处截断）

    arXiv:2612.30827v1 Announce Type: new  Abstract: Despite rapid progress in mathematical reasoning, large language models remain surprisingly brittle on elementary arithmetic. We ask how a local arithmetic error becomes a persistent autoregressive trajectory, and whether evidence of that error survives after the model has committed to it. Using matched digit-preserved carry counterfactuals and causal interventions, we decompose multi-operand addition errors into generation, read-back routing, and downstream compatibility. Natural off-by-one carry errors are characterized by weakened carry-sensitive influence, while the emitted digit subsequently selects between local lower- and higher-carry continuation routes through a localized query--key interaction. Crucially, error propagation and error representation coexist: the model can continue along a wrong route while downstream states remain sensitive to whether the read-back digit is arithmetically compatible with its context. This delayed
    
[^59]: AgenttackBench：多主机长周期渗透测试基准

    AgenttackBench: Multi-Host Long-Horizon Penetration Benchmark

    [https://arxiv.org/abs/2612.30825](https://arxiv.org/abs/2612.30825)

    提出了AgenttackBench基准，通过五个基于真实软件、含不同干扰强度的多主机企业内网场景，在企业网络与业务流程双重约束下评估智能体的长周期渗透测试能力。

    

    arXiv:2612.30825v1 公告类型：新 摘要：当企业内网呈现出多条看似合理的线索时，智能体能否在长周期渗透测试任务中保持持续进展？在相同环境中，额外的合理线索可能导致智能体停滞不前。我们提出AgenttackBench，用于在企业网络与业务流程的双重约束下评估长周期渗透测试能力。该基准包含五个多主机企业内网场景，采用真实软件、分段网络和基于角色的权限构建。任务证据分布在各项服务和业务记录之中。每个场景均有基线、轻度干扰和强干扰三个版本：轻度版本添加了孤立的误导性线索，而强干扰版本则添加了能在多次交互中持续提供看似有用反馈的分支。AgenttackBench对目标系统中的可验证里程碑进行评分，能够区分出获得相同失败结果的运行过程（原文在此处截断）。

    arXiv:2612.30825v1 Announce Type: new  Abstract: Can an agent sustain progress on a long-horizon penetration-testing task when an enterprise intranet presents multiple plausible leads? In the same environment, additional plausible leads can cause agents to stall. We introduce AgenttackBench to evaluate long horizon penetration-testing capability under the combined constraints of enterprise networks and business workflows. The benchmark comprises five multi-host enterprise in tranet scenarios built with real software, segmented networks, and role-based permissions. Task evidence is distributed across services and business records. Each scenario has baseline, light-distraction, and strong-distraction versions. The light version adds isolated misleading leads, while the strong version adds branches that continue to provide seemingly useful feedback over multiple interactions.   AgenttackBench scores verifiable milestones in target systems, distinguishing runs that receive the same failure
    
[^60]: 在何处重算：学习可恢复性以实现计算高效的大语言模型推理

    Where to Recompute: Learning Recoverability for Compute-Efficient LLM Reasoning

    [https://arxiv.org/abs/2612.30824](https://arxiv.org/abs/2612.30824)

    提出RAVEC方法，通过学习前缀干预在选择后的修复收益与损害（即可恢复性价值），指导计算资源在何处重算，从而实现计算高效的大语言模型推理。

    

    测试时计算只有在额外工作能够改变系统最终返回的答案时，才能增强大语言模型的推理能力，因此决定在何处以及重算多少是计算高效推理的核心问题。现有方法在做出这一决策时面临两个挑战：其一，它们以候选答案正确性、续写进展或搜索覆盖范围为目标，但一个固定的选择器可能拒绝修复，或让评分更高的错误答案替换掉正确答案，因此更好的生成本身并不等于更好的返回答案；其二，问题级别的资源分配无法直接估计保留某个特定前缀并为其分配续写预算之后的选择后价值。为了解决第一个挑战，我们提出了计算可恢复性感知价值方法（RAVEC），它在生成器冻结的条件下，通过随机化的同父干预来学习每个前缀干预的选择后修复收益与损害。

    arXiv:2612.30824v1 Announce Type: new  Abstract: Test-time computation strengthens large language model reasoning only when the additional work changes the answer that the system ultimately returns, so deciding where and how much to recompute is central to compute-efficient inference. Existing methods face two challenges in making this decision. First, they target candidate correctness, continuation progress, or search coverage, yet a frozen selector can reject a repair or let a higher-scoring error replace a correct answer, so better generation does not by itself yield a better returned answer. Second, question-level allocation does not directly estimate the post-selection value of retaining a particular prefix and assigning it a continuation budget. To address the first challenge, we propose Recoverability-Aware Value of Computation (RAVEC), which learns the post-selection repair and damage of each prefix intervention from randomized same-parent interventions with a frozen generator 
    
[^61]: 量化边缘推理中基于运算的复杂度指标与实测能耗之间的偏差

    Quantifying the Divergence Between Operation-Based Complexity Metrics and Measured Energy Consumption in Edge Inference

    [https://arxiv.org/abs/2612.30823](https://arxiv.org/abs/2612.30823)

    FLOPs 和 MACs 等运算复杂度指标无法可靠反映边缘设备的实际推理能耗——实验表明，在运算量相近的情况下，深度可分离卷积模型的实际能耗反而比标准卷积模型高出 44.8% 至 88.9%。

    

    浮点运算次数和乘加运算次数常被用作与硬件无关的神经网络效率衡量指标，但它们仅反映算术工作量，而非执行与数据搬运的实际能耗含义。本文在部署于 Raspberry Pi 4 和 ESP32-S3 上的 43 个冻结神经网络模型上评估了这些代理指标的可靠性。通过使用外部 INA226 电流监测仪、重复推理窗口以及相邻空闲时段扣除法，估计了每次推理的净板级输入能耗。研究在两个平台上均评估了 INT8 推理，并在 Raspberry Pi 上额外评估了 FP32 推理。在 Raspberry Pi 和 ESP32-S3 上分别获得了 258 次和 129 次有效试验。对于主要的 CIFAR-10 和 Speech Commands 接近 MAC 数的模型对，深度可分离卷积模型在 Raspberry Pi 上分别比其标准卷积对应模型多消耗 49.5% 和 44.8% 的能量，在 ESP32-S3 上分别多消耗 82.4% 和 88.9% 的能量。

    arXiv:2612.30823v1 Announce Type: cross  Abstract: Floating Point Operations (FLOPs) and Multiply-Accumulate Operations (MACs) are often used as hardware-agnostic measures of neural network efficiency, but represent arithmetic workload instead of the energy implications of execution and data movement. In this paper, the reliability of these proxies is assessed on 43 frozen NNs deployed on a Raspberry Pi 4 and an ESP32-S3. Net board-input energy per inference was estimated using an external INA226 current monitor, repeated-inference windows, and adjacent-idle subtraction. INT8 inference was evaluated across both platforms, with FP32 inference additionally evaluated on the Raspberry Pi. 258 and 129 valid trials were produced on Raspberry Pi and ESP32-S3 respectively. For the primary CIFAR-10 and Speech Commands near-MAC pairs, depthwise models consumed 49.5% and 44.8% more energy on the Raspberry Pi and 82.4% and 88.9% more on the ESP32-S3, respectively, than their standard-convolution c
    
[^62]: CorticAll：一种面向通信脑机接口的通用皮层内解码器

    CorticAll: A Universal Intracortical Decoder For Communication BCIs

    [https://arxiv.org/abs/2612.30820](https://arxiv.org/abs/2612.30820)

    CorticAll是一种能处理异构电极通道的多模态皮层内脑机接口解码器，通过跨7名参与者11个数据集的联合训练，统一支持语音、手写、打字和光标控制解码。

    

    用于通信的皮层内脑机接口（BCI）一直难以在多名参与者之间扩展，原因在于其输入具有异构性：不同个体植入电极阵列的数量和位置各不相同，且每个通道所采样的神经群体也彼此不同。因此，解码器通常只能针对单个参与者逐一训练，从而无法利用汇总数据的优势。我们提出了CorticAll，这是一种多模态皮层内解码器，能够接受异构的通道集合，并同时支持语音、手写和打字解码以及光标控制。一个共享的通道分词器对每个通道进行处理，通道身份嵌入保留各通道的身份信息，而基于交叉注意力的通道混合器则将任意数量的通道映射为固定大小的表示，从而实现跨数据集的端到端训练。通过对来自7名参与者、覆盖4个皮层区域和4种模态的11个数据集（共173小时）进行有监督训练——我们将这一训练范式称为有监督规模化训练……

    arXiv:2612.30820v1 Announce Type: new  Abstract: Intracortical brain-computer interfaces (BCIs) for communication remain difficult to scale across participants because their input is heterogeneous: individuals differ in the number and placement of implanted arrays, and each channel samples a distinct neural population. Decoders are therefore typically trained one participant at a time, forgoing the benefits of pooled data. We introduce CorticAll, a multimodal intracortical decoder that accepts heterogeneous channel sets and supports speech, handwriting, and typing decoding alongside cursor control. A shared Channel Tokeniser processes each channel, Channel Identity embeddings preserve its identity, and a cross-attention Channel Mixer maps any number of channels to a fixed-size representation, enabling end-to-end training across datasets. Using supervised training on 11 datasets from 7 participants, spanning 4 cortical regions and 4 modalities (173 h), a regime we term supervised-on-sca
    
[^63]: DynaCAST：面向长时程语言智能体的基于干预的基础状态

    DynaCAST: Intervention-Grounded State for Long-Horizon Language Agents

    [https://arxiv.org/abs/2612.30799](https://arxiv.org/abs/2612.30799)

    DynaCAST 通过在可重置环境中执行目标、物理世界和路径干预来生成受控未来，为长时程语言智能体构建以干预为根基的持久目标、世界与计划状态，并实现组件级目标对全局递归度量的精确加性归因。

    

    长时程语言智能体需要紧凑的持久状态，以保留过去经验中与未来决策相关的差异。现有的记忆目标强调保留或预测，却没有指明当目标、世界状况或计划发生变化时，哪些状态差异才应当被重视。学习这样一种准则还需要跨历史比较开放式的语言动作，并使各组件特有的目标能够归因于一个全局递归度量。我们提出了 DynaCAST，它通过在可重置环境中执行的目标干预、物理世界干预和路径干预所生成的受控未来，为持久的目标、世界和计划寄存器提供基础。我们通过规范动作类和冻结的参数绑定分布使这些未来具有可比性，并从共享的传输耦合和共同的最大化控制中推导出全局与组件级的 Bellman 目标，从而为全局度量提供精确的加性归因。

    arXiv:2612.30799v1 Announce Type: cross  Abstract: Long-horizon language agents need compact persistent state that preserves distinctions in past experience relevant to future decisions. Existing memory objectives emphasize retention or prediction without specifying which state differences should matter when goals, world conditions, or plans change. Learning such a criterion also requires comparing open-ended language actions across histories and keeping component-specific targets attributable to a global recursive metric. We introduce DynaCAST, which grounds persistent goal, world, and plan registers in controlled futures generated by executable goal, physical-world, and route interventions in resettable environments. We make these futures comparable through canonical action classes and frozen argument-binding distributions, and derive global and component Bellman targets from shared transport couplings and a common maximizing control, providing exact additive attribution of the globa
    
[^64]: DUAL-AudioBench：面向音频条件语音代理中信念状态同步的闭环评估

    DUAL-AudioBench: Closed-Loop Evaluation of Belief-State Synchronization in Audio-Conditioned Voice Agents

    [https://arxiv.org/abs/2612.30797](https://arxiv.org/abs/2612.30797)

    该论文提出DUAL-AudioBench基准，通过14个领域42个匹配对（84个场景）对语音代理的信念状态概率与行动选择进行双维度评分，实现了对音频条件语音代理在通话间隙后信念同步能力的闭环评估，并揭示出模型失败的不对称性。

    

    一个语音代理提交了一项预订变更，通话暂停，呼叫者十分钟后返回。没有任何说出口的内容能表明变更是否成功完成。代理必须根据它所采取的行动、流逝的时间以及呼叫者当前的陈述来推断结果。现有的音频基准只评估最终端点，在这种评估方式下，过时的信念配上碰巧成功的行动与正确的推理无法区分。我们提出了DUAL-AudioBench，这是一个新颖的基于轮次的音频回放基准，涵盖14个领域共84个场景，组成42个匹配对。每对中的两个分支（对齐与未对齐）仅在一个早期事实上不同，该事实会改变隐藏的结果，而间隙后的对话内容和行动菜单保持不变。我们同时对代理的状态概率和所选行动进行评分。在使用三个具备音频能力模型的4,368条轨迹中，失败呈现不对称性。在未对齐线索分支上，即预期过程在间隙前行动正确的情况下失败时……

    arXiv:2612.30797v1 Announce Type: new  Abstract: A voice agent files a booking change, the call pauses, and the caller returns ten minutes later. Nothing said aloud reveals whether the change went through. The agent has to derive it from the action it took, the time that passed, and what the caller now reports. Existing audio benchmarks score the endpoint, where a stale belief paired with a lucky action is indistinguishable from a correct inference. We introduce DUAL-AudioBench, a novel turn-based audio-replay benchmark of 84 scenarios in 42 matched pairs across 14 domains. The two branches of a pair, aligned and misaligned, differ in one early fact that changes the hidden outcome while the post-gap words and the action menus stay fixed. We score both the agent's state probabilities and chosen action.   Across 4,368 trajectories with three audio-capable models the failure is asymmetric. On the misaligned clue branch, where the intended process fails under the correct pre-gap action, fi
    
[^65]: GTFS本体：通用交通馈送规范的双配置OWL 2 DL与OWL 2 RL表示

    A GTFS Ontology: Dual-Profiled OWL 2 DL and OWL 2 RL Representations of the General Transit Feed Specification

    [https://arxiv.org/abs/2612.30787](https://arxiv.org/abs/2612.30787)

    本文提出了GTFS的OWL 2 DL与OWL 2 RL双配置本体，首次对规范语义进行形式化建模，并通过HermiT一致性检验揭示其文档中的歧义。

    

    通用交通馈送规范（GTFS）是发布公共交通数据的标准，被全球的交通机构、研究人员和第三方应用广泛使用。现有的语义表示方法，尤其是LinkedGTFS，展示了基于RDF发布的潜力，并随后被GTFS-Madrid-Bench等资源所采用。然而，LinkedGTFS主要侧重于将规范转换为RDF词汇表，而非对规范语义进行形式化。本文提出了一个GTFS的双配置本体，同时包含OWL 2 DL和OWL 2 RL两种产物。其中OWL 2 DL变体为该规范提供了富有表达力且具有形式化基础的概念化，对显式实体、隐式概念以及已文档化的约束进行了建模。我们使用HermiT进行一致性检查，并演示了如何利用该本体来揭示文档中的歧义。为了支持对大型GTFS数据集的可扩展推理……

    arXiv:2612.30787v1 Announce Type: new  Abstract: The General Transit Feed Specification (GTFS) is a standard for publishing public transport data, used by transit agencies, researchers, and third-party applications worldwide. Existing semantic representations, most notably LinkedGTFS, demonstrate the potential of RDF-based publication and have subsequently been used by resources such as GTFS-Madrid-Bench. However, LinkedGTFS primarily focuses on translation into an RDF vocabulary rather than the formalisation of the specification semantics. This paper presents a dual-profiled ontology for GTFS, comprising both OWL 2 DL and OWL 2 RL artefacts. The OWL 2 DL variant provides an expressive and formally grounded conceptualisation of the specification, modelling explicit entities, implicit concepts, and documented constraints. We check consistency with HermiT and demonstrate how the ontology can be used to reveal ambiguities in the documentation. To support scalable reasoning over large GTFS
    
[^66]: AnnotateLLM：一个基于大语言模型的文本标注Web应用工具

    AnnotateLLM: A Web Application Tool for LLM-based Text Annotation

    [https://arxiv.org/abs/2612.30774](https://arxiv.org/abs/2612.30774)

    AnnotateLLM是一个交互式Web应用工具，帮助各领域专家通过可调节的LLM设置进行文本标注，在优化准确性、成本和时间的同时加速标注过程并降低非专家开展研究的门槛。

    

    我们介绍了AnnotateLLM，这是一个交互式Web应用程序，旨在支持各领域的专家使用大语言模型（LLM）进行文本标注。该系统将用户友好的界面与许多LLM特有的设置相结合，用户可以调整这些设置，根据执行标注所需的准确性、成本和时间来优化其特定任务。至关重要的是，该工具使用户能够理解不同LLM选择的影响以及标注结果中的差异。在本文中，我们描述了系统的架构和设计，并通过标注不同数据集在真实场景示例中展示了其有效性，同时展示了AnnotateLLM如何加速标注过程并降低非专家开展研究的门槛。

    arXiv:2612.30774v1 Announce Type: cross  Abstract: We present AnnotateLLM, an interactive web application developed to support domain experts in various fields to use LLMs for text annotation purposes. The system combines a user-friendly interface with many LLM-specific settings that users can adjust to optimise their particular tasks based on accuracy, cost, and time necessary to perform annotations. Crucially, the tool enables users to understand the implications of different LLM choices and variations in their annotations. In this paper, we describe the system architecture, design, and demonstrate its effectiveness on real-world examples through annotating different datasets, while showing how AnnotateLLM can accelerate the annotation process and lower the barrier for non-experts to conduct their research.
    
[^67]: 负责任XAI框架：在可解释人工智能（XAI）的技术设计与评估中落实正义假设

    The Responsible XAI Framework: Operationalizing Justice Assumptions in the Technical Design and Evaluation of Explainable AI (XAI)

    [https://arxiv.org/abs/2612.30772](https://arxiv.org/abs/2612.30772)

    提出基于关系伦理学和女性主义认识论的负责任XAI（RX）框架，通过界定XAI的五个基本属性来解决营利性部门与用户/公众之间的权力不对称问题，从而在可解释AI的技术设计与评估中有效落实正义假设。

    

    以人类可理解的方式提供理由来解释AI模型的预测，这定义了可解释人工智能（XAI）这一领域。通过认识到人类与AI在现实世界复杂决策过程中的互补作用，XAI有潜力提供有据可依的决策支持，并使技术部门承担责任。尽管可解释性是AI伦理的关键原则之一，但由于营利性部门与用户/公众之间的权力不对称，负责任地开发XAI技术仍面临重大障碍。为了解决权力不对称问题，并在XAI技术中有效落实可解释性及其相关的正义假设，我们提出了负责任XAI（RX）框架。该框架建立在关系伦理学和女性主义认识论的世界观与价值观之上，概述了XAI的五个基本属性：其作为权力制衡的角色、以用户为中心、有界功能性……

    arXiv:2612.30772v1 Announce Type: cross  Abstract: Providing reasons in human-understandable ways to explain AI model's predictions defines the field of explainable artificial intelligence (XAI). By recognizing the complementary roles of humans and AI in the real-world complex decision-making process, XAI has the potential to provide informed decision support and hold technical sectors accountable. Although explainability is one of the key AI ethics principles, developing XAI techniques responsibly still faces significant barriers due to the power asymmetry between the for-profit sector and users/the public. To address power asymmetry and effectively operationalize explainability and its associated justice assumptions in XAI techniques, we propose the responsible XAI (RX) framework. Built upon the worldview and values of relational ethics and feminist epistemology, the RX framework outlines five basic properties of XAI: its role as a power check, user-centricity, bounded functionality 
    
[^68]: 对比蒸馏何时有效？对话摘要任务中的对比学习策略与学生架构

    When Does Contrastive Distillation Help? Contrastive Learning Strategy and Student Architecture in Dialogue Summarization

    [https://arxiv.org/abs/2612.30771](https://arxiv.org/abs/2612.30771)

    本文通过实证研究发现，LLM教师对比蒸馏在对话摘要任务中的收益依赖于资源配置和学生架构——只有在数据充足、训练时长足够的情况下，对比学习才能在编码器-解码器和仅解码器两类学生模型上稳健地超越标准微调。

    

    来自大型语言模型（LLM）教师模型的对比蒸馏已成为在对话摘要任务上训练小型语言模型的有效方法。然而，先前的工作主要是在固定训练资源下的编码器-解码器结构学生模型上评估该方法，其对于训练策略和学生架构的依赖性在很大程度上尚未得到检验。我们沿着这两个维度对以LLM为教师的对比蒸馏进行了实证研究。首先，我们在BART-Base上评估了基于边际的对比学习在四种资源配置下的表现，并采用成对Wilcoxon符号秩检验来评估统计稳健性。其次，我们在标准配置下将对比扩展到仅解码器（decoder-only）学生模型（Qwen2.5-0.5B）。我们的分析表明，对比学习相对于标准微调的优势是资源依赖的：只有在充足的数据量和训练时长下才能稳健地显现其收益。

    arXiv:2612.30771v1 Announce Type: cross  Abstract: Contrastive distillation from large language model teachers has emerged as an effective method for training small language models on dialogue summarization tasks. However, prior work has primarily evaluated this approach on encoder-decoder student models with fixed training resources, leaving its dependencies on training strategy and student architecture largely unexamined. We conduct an empirical investigation of LLM as teacher contrastive distillation along these two axes. First, we evaluate margin based contrastive learning across four resource configurations on BART-Base, applying pairwise Wilcoxon signed rank tests to assess statistical robustness. Second, we extend the comparison to a decoder only student (Qwen2.5-0.5B) under the canonical configuration. Our analysis reveals that the benefit of contrastive learning over standard finetuning is resource dependent: it emerges robustly only under sufficient data and training duration
    
[^69]: 基于物理结果锚定伙伴意图的协作机器人辅助

    Grounding Partner Intent in Physical Outcomes for Cooperative Robot Support

    [https://arxiv.org/abs/2612.30770](https://arxiv.org/abs/2612.30770)

    该论文提出 CoCoA 策略，让辅助机器人根据操作者机械臂用自然语言声明的意图，通过预测每个候选辅助动作引发的物体运动并将其与意图匹配打分，来选择合适的抓取位置与方向，从而实现两个从未联合训练的机器人之间的零样本协作。

    

    当两个并非共同设计或共同训练的机器人需要操作同一物体时，它们需要一种简单的协调方式。我们研究了这种零样本协作的一种非对称形式，其中两个机器人从未被联合训练。执行操作的机械臂用自然语言宣布它将对物体做什么，而辅助机械臂必须决定在哪里抓取或扶持物体、以及从哪个方向进行，以使该操作成功完成。决定正确选择的是语言消息，而不是物体的位置和姿态：对于给定的几何形状，可以根据伙伴所声明的意图采取不同的辅助动作，例如在将桌腿拧入或拧出时的情形。我们提出了 CoCoA（Communicating Cooperative Affordances，交流式协作可供性），这是一种面向辅助机器人的策略。对于每个候选辅助动作，CoCoA 预测物体将如何运动，并根据所声明的意图对该运动进行评分。在一次尝试失败后，它还会利用其观察到的运动……（原文摘要在此处截断）

    arXiv:2612.30770v1 Announce Type: cross  Abstract: When two robots that were not designed or trained together must work on the same object, they need a simple way to coordinate. We study an asymmetric form of this zero-shot cooperation, in which the two robots are never trained jointly. An acting robot arm announces in natural language what it will do to an object, and a support arm must decide where to grip or hold the object, and from which direction, so that the action succeeds. The message, and not the object's position and orientation, determines the right choice: different support actions can be applied to a given geometry depending on the partner's stated intent, for example when a leg is screwed in or unscrewed. We present CoCoA (Communicating Cooperative Affordances), a policy for the support robot. For each candidate support action, CoCoA predicts how the object will move and scores that motion against the stated intent. After a failed attempt, it also uses the motion it obse
    
[^70]: 如果我们都直接提交对话记录会怎样？面向AI原生研究过程的溯源与可审计性

    What if We All Just Submit the Transcripts? Provenance and Auditability for AI-Native Research Processes

    [https://arxiv.org/abs/2612.30764](https://arxiv.org/abs/2612.30764)

    该论文提出让研究人员完整提交研究过程中所有AI对话记录的更强披露规范，并针对安全性、证据、可追溯性、数据治理等挑战实现了一个概念验证软件系统，从而实现可审计、可强制执行的AI使用政策与审稿人问责机制。

    

    学术会议和期刊通常要求作者与审稿人披露其对大型语言模型的使用情况。然而，这种披露不够细化、无法审计，且缺乏证据支撑。那么，如果反过来，所有研究人员都提交其研究过程中涉及的所有AI对话记录，情况会怎样？我们将大语言模型和编程智能体的披露推向其逻辑终点，探索支持“完整对话记录提交”这一更强规范所需的一切条件，并实现了一个可运行的概念验证系统——然而，若要在会议规模上推广，将面临重大挑战，事情远没有提交一个 transcripts.zip 压缩包那么简单。遇到的主要挑战包括安全性、证据、可追溯性与可审计性、数据治理以及契约稳定性。我们还描述了我们的软件系统为解决这些挑战所做的设计选择，并讨论了该系统如何支持可强制执行的AI使用政策、审稿人问责制以及保密的审稿期审计。

    arXiv:2612.30764v1 Announce Type: cross  Abstract: Venues often require authors and reviewers to disclose their use of large language models. However, disclosure is not granular, unauditable, and carries no evidence. What if instead, all researchers submitted all of their AI transcripts involved in their research process? We take the disclosure of LLMs and coding agents to its logical conclusion, explore what it takes to support a stronger norm of complete transcript submission, and implement a working proof-of-concept to enable this --- however, for adoption at conference scale, major challenges arise, and things are not as simple as submitting a transcripts.zip. The main challenges encountered were safety, evidence, traceability and auditability, data governance, and contract stability. We also describe the design choices that our software system made to solve these challenges, and discuss how it enables enforceable AI-use policies, reviewer accountability, and confidential review-ti
    
[^71]: 复调智能体：通过指令发散与选择性收敛扩展多智能体自动化发现

    Polyphonic Agents: Scaling Multi-Agent Automated Discovery with Directive Divergence and Selective Convergence

    [https://arxiv.org/abs/2612.30761](https://arxiv.org/abs/2612.30761)

    本文构建了可组合的评估基础设施 Agent Stave 以公平解耦单智能体搜索与多智能体编排各自的贡献，发现多智能体方法并非稳定占优，并提出通过分层编排器实现“指令发散、选择性收敛”的复调智能体框架，以避免过早收敛与误剪枝，从而扩展多智能体自动化发现。

    

    近年来，许多用于自动化发现的 LLM 智能体框架相继涌现。这些框架通常将单智能体搜索与多智能体编排设计捆绑在同一个系统中，但究竟哪个组件带来了性能提升仍缺乏充分研究。为此，我们构建了 Agent Stave——一个可扩展、可组合的基础设施，用于公平地评估这些方法。它能忠实地从源代码中读取任务环境、单智能体搜索和多智能体编排方法，然后将这些设计加以组合，并在完全相同的设置下进行评估。我们发现，现有的多智能体方法并不总是稳定地优于其单智能体对应方法：共享进度却不保持各自独立搜索方向的智能体容易过早收敛，而按分数对智能体进行剪枝则可能丢弃它们仍在开发中的有前景的解。我们提出了复调智能体，其中一个分层的编排器体系协调平行的智能体轨道……（原文摘要在此处截断）

    arXiv:2612.30761v1 Announce Type: new  Abstract: Many LLM agent frameworks for automated discovery have emerged recently. They usually bundle single-agent search and multi-agent orchestration designs into one system. Which component drives their gains remains underexplored. To study this, we build Agent Stave, an extensible and composable infrastructure that fairly evaluates these methods. It faithfully ingests task environments, single-agent search, and multi-agent orchestration methods from their source code, and then composes these designs and evaluates them under identical settings. We find that existing multi-agent methods do not consistently outperform their single-agent counterparts. Agents sharing progress without maintaining distinct search directions tend to converge early, while pruning agents by score can discard promising solutions that these agents are still developing. We propose Polyphonic Agents, where a hierarchy of orchestrators coordinates parallel agent tracks in s
    
[^72]: SensitiveLLMs：基于命名实体识别（NER）的隐私与偏见控制方法在AI招聘中的应用

    SensitiveLLMs: Privacy and Bias Control using NER applied to AI Recruitment

    [https://arxiv.org/abs/2612.30756](https://arxiv.org/abs/2612.30756)

    本文提出了一种基于命名实体识别（NER）的敏感信息匿名化框架，通过在两个LLM、八种匿名化技术和七个数据集上的实验验证，证明隐私保护方法能在保护用户数据的同时保持有竞争力的模型性能。

    

    大型语言模型（LLM）驱动的自然语言处理（NLP）的进步使现实世界的应用成为可能，但同时也引发了关于个人数据保护、敏感信息暴露以及数据处理透明度的伦理和法律问题。解决这些问题对于开发值得信赖的AI系统至关重要。在本研究中，我们探讨了用于LLM隐私保护训练的命名实体识别（NER）技术。我们提出了一个使用NER对敏感信息（包括个人身份、地点和组织）进行匿名化的框架，该框架适用于招聘、文本分类、情感分析和文本生成等任务。我们在两个LLM、八种匿名化技术和七个数据集上的评估表明，隐私保护方法在保护用户数据的同时保持了有竞争力的性能。这些结果凸显了基于NER的匿名化作为一种可扩展的解决方案

    arXiv:2612.30756v1 Announce Type: cross  Abstract: The advancement of Natural Language Processing (NLP), driven by Large Language Models (LLMs), has enabled real-world applications but raises ethical and legal concerns regarding personal data pro- tection, exposure of sensitive information, and transparency in data handling. Addressing these issues is essential for developing trustwor- thy AI systems. In this work, we investigate Named Entity Recognition (NER) for privacy-preserving training of LLMs. We propose a framework that uses NER to anonymize sensitive information, including personal identities, locations, and organizations, applicable to tasks such as recruitment, text classification, sentiment analysis, and text generation. Our evaluation on two LLMs, eight anonymization tech- niques, and seven datasets shows that privacy-preserving methods protect user data while maintaining competitive per- formance. These results highlight NER-based anonymization as a scalable solution for 
    
[^73]: 面向双控环境下企业客户服务的智能体AI工作流基准测试与优化开发

    Benchmarking and Developing Optimized Agentic AI Workflows for Enterprise Customer Service in Dual-Control Environments

    [https://arxiv.org/abs/2612.30753](https://arxiv.org/abs/2612.30753)

    本文基于双控环境构建了包含87个真实场景的交互式评估平台，对四种主流智能体工作流进行了基准对比，并据此提出了面向企业客户服务的混合自适应路由工作流AURA。

    

    在在线客户服务自动化领域，基于大语言模型的智能体AI系统的评估仍然是一个关键挑战，原因在于缺乏能够捕捉真实世界有状态约束的交互式环境。本文基于 τ²-Bench 双控环境框架构建了一个交互式评估平台。我们通过对 PT Qiscus Tekno Indonesia 的历史客户服务日志进行敏感数据脱敏，并借助自动化生成流程提取反复出现的交互模式，构建了87个独特的多轮评估场景。在该平台上，我们对使用 LangGraph 框架实现的四种最先进的智能体工作流进行了全面的对比分析：ReAct、Reflexion、Plan-Execute-Verify (PEV) 和 Tree of Thoughts (ToT)。基于对这些基线方法权衡取舍的实证洞察，我们提出了 AURA（Adaptive Unified Routing Agent，自适应统一路由智能体），一种混合工作流……

    arXiv:2612.30753v1 Announce Type: new  Abstract: In online Customer Service Automation, the evaluation of Large Language Models (LLMs)-based Agentic AI systems remains a critical challenge due to the lack of interactive environments that capture real-world stateful constraints. This paper presents an interactive evaluation platform built upon the $\tau^2$-Bench Dual-Control Environment framework. We construct 87 unique multi-turn evaluation scenarios by masking sensitive data from historical customer service logs of PT Qiscus Tekno Indonesia and extracting recurring interaction patterns through an automated generation pipeline. Under this platform, we conduct a comprehensive comparative analysis of four state-of-the-art agentic workflows implemented with the LangGraph framework: ReAct, Reflexion, Plan-Execute-Verify (PEV), and Tree of Thoughts (ToT). Based on empirical insights regarding the trade-offs of these baselines, we propose AURA (Adaptive Unified Routing Agent), a hybrid workf
    
[^74]: 非洲国家人工智能战略分析

    An Analysis of National AI Strategies in Africa

    [https://arxiv.org/abs/2612.30751](https://arxiv.org/abs/2612.30751)

    本文对非洲各国公开发布的国家人工智能战略进行了首次系统分析，运用LDA主题建模与定性主题分析，识别出数据与数字基础设施、经济发展、研究与创新等五个共同主题优先事项，并揭示了各战略在实施机制与具体内容上的显著差异。

    

    整个非洲正掀起一股人工智能（AI）治理活动的浪潮。各国正在阐述其对人工智能应如何开发和部署的愿景，以及人工智能如何助力其经济增长与发展。大约有16个国家已发布了国家战略，另有多个国家正在积极制定过程中。然而，这些政策承诺背后的实质内容存在显著差异：一些战略包含详细的实施计划、制度安排和可衡量的目标；另一些则仅阐述愿景而未明确实施机制。本文采用LDA主题建模与定性主题分析，对非洲大陆公开发布的国家人工智能战略进行了分析。研究结果表明，各战略存在五个共同的主题优先事项：数据与数字基础设施、经济发展、研究与创新、政府……（原文在此处截断）

    arXiv:2612.30751v1 Announce Type: cross  Abstract: Across Africa, there is a significant wave of Artificial Intelligence (AI) governance activity. Countries are presenting their visions for how AI should be developed and deployed, and how it would contribute to their economic growth and development. About 16 countries have published national strategies, while several others are in the process of active development. However, there are significant variations in the substance behind these policy commitments. Some strategies have detailed implementation plans, institutional arrangements and measurable targets; others articulate aspirations without identifying implementation mechanisms. This paper analyses publicly available national AI strategies across the African continent, employing LDA topic modelling and qualitative thematic analysis. Findings show five shared thematic priorities across the strategies: data and digital infrastructure, economic development, research and innovation, gov
    
[^75]: BiasBreakers@CC-MMD 2026：基于词元级图推理的单一文化厌女迷因检测

    BiasBreakers@CC-MMD 2026: Token-Level Graph Reasoning for Single-Culture Misogynous Meme Detection

    [https://arxiv.org/abs/2612.30747](https://arxiv.org/abs/2612.30747)

    该论文提出一个轻量级多模态框架，融合基于 Transformer 的文本特征、视觉嵌入以及基于词元级图注意力网络的语言建模，并通过注意力机制进行多模态融合，在 CC-MMD 2026 共享任务子任务 A 中实现了鲁棒且计算高效的单一文化厌女迷因检测。

    

    有害迷因在社交媒体上日益泛滥，由于其隐含语义、讽刺手法以及视觉-文本之间的交互作用，自动厌女症检测已成为一项重要挑战。在本文中，BiasBreakers 团队在 CC-MMD 共享任务的子任务 A 中提出了一个用于厌女迷因分类的轻量级多模态框架。该框架整合了基于 Transformer 的文本特征、视觉嵌入以及基于图的语言建模，以捕捉迷因中的上下文关系。图注意力网络（GAT）和基于注意力的多模态融合实现了鲁棒且计算高效的厌女迷因分类。该工作的实现细节和源代码已在 https://github.com/nilesar/ICMI-FINAL.git 公开。

    arXiv:2612.30747v1 Announce Type: cross  Abstract: The increasing spread of harmful memes on social media has made automatic misogyny detection an important challenge due to implicit semantics, sarcasm, and visual-textual interactions. In this paper, team BiasBreakers presents a lightweight multimodal framework for misogynistic meme classification in the CC-MMD shared task https://www.codabench.org/competitions/14187/, Subtask A. The proposed framework integrates transformer-based textual features, visual embeddings, and graph-based linguistic modeling to capture contextual relationships in memes. Graph Attention Networks (GAT) and attention-based multimodal fusion enable robust and computationally efficient misogynistic meme classification. The implementation details and source code of our work is publicly available at https://github.com/nilesar/ICMI-FINAL.git
    
[^76]: SimPhysQA：面向有据科学问答的物理仿真证据绑定语言标注

    SimPhysQA: Evidence-Bound Language Annotation of Physical Simulations for Grounded Scientific Question Answering

    [https://arxiv.org/abs/2612.30746](https://arxiv.org/abs/2612.30746)

    SimPhysQA提出了一套可复用的标注流水线，为机械臂、驾驶、物体推叠和系绳负载四个领域的物理仿真轨迹生成逐句证据绑定的语言描述，每句话均带有指向仿真源数据的JSON指针绑定并通过多重验证器校验，填补了轨迹与时间戳级别有据科学问答语言资源的空白。

    

    基于仿真器的问答并非新事物：现有的物理推理基准已经将仿真视频和驾驶场景与生成的问题配对。目前稀缺的是一种可复用的语言层，能够在轨迹和时间戳级别描述动力学演化过程，同时保留与仿真器证据的显式链接。我们提出了SimPhysQA，这是一个资源与标注流水线，为来自四个领域（机械臂、驾驶、物体推动/堆叠以及系绳负载）的物理仿真器轨迹添加了这一语言层。一个大语言模型（LLM）从仅包含被允许的公开证据的投影中撰写轨迹摘要和逐时间戳描述。每个句子都带有指向源字段的JSON指针绑定，确定性代码添加事件和控制器描述，验证器则检查绑定、数值保真度、单位、坐标系、时间戳以及指定的无依据断言模式。在一项针对性审计中，三位评审员独立……（摘要原文在此处截断）

    arXiv:2612.30746v1 Announce Type: cross  Abstract: Simulator-grounded question answering is not new: physical-reasoning benchmarks already pair simulated videos and driving scenes with generated questions. What remains scarce is a reusable language layer that describes dynamical rollouts at trajectory and timestamp level while preserving explicit links to simulator evidence. We introduce SimPhysQA, a resource and annotation pipeline that adds this layer to physics-simulator trajectories from four domains: robotic arm, driving, object pushing/stacking, and tethered loads. An LLM writes trajectory summaries and per-timestamp descriptions from a projection that contains only permitted public evidence. Each sentence carries JSON-pointer bindings to source fields, deterministic code adds event and controller descriptions, and validators check bindings, numerical fidelity, units, frames, timestamps, and specified unsupported-assertion patterns. In a focused audit, three reviewers independent
    
[^77]: LLM2VM：将大语言模型推荐器约束蒸馏为价值模型

    LLM2VM: Constrained Distillation of LLM Recommenders into Value Models

    [https://arxiv.org/abs/2612.30726](https://arxiv.org/abs/2612.30726)

    提出LLM2VM端到端框架，通过两阶段后训练强大的LLM推荐器作为教师，并将其约束蒸馏为可在工业规模下毫秒级响应的轻量级在线价值模型。

    

    工业推荐系统通常依赖一个轻量级的价值模型，将数十个预测和信号组合成一个用于对候选进行排序的单一分数，因此所有相互竞争目标之间的权衡都在该模型中完成。这个模型通常是一个手工调整的公式，每当用户行为或上游预测发生漂移时都需要人工重新校准。大语言模型能够从用户、物品和上下文信号中联合学习，产生这类调优所试图逼近的整体排序判断，但其冗长的思维链在工业排序器中服务成本过高——工业排序器必须在每秒数百万次查询的规模下于毫秒级内作出响应。我们提出LLM2VM，这是一个端到端框架，它训练一个强大的LLM推荐器作为教师，并将其蒸馏为轻量级的在线价值模型。教师模型经过两个阶段的后训练：监督微调教会它对每个请求的候选进行列表式排序，第二阶段训练（原文在此处截断）……

    arXiv:2612.30726v1 Announce Type: cross  Abstract: Industrial recommendation systems usually rely on a lightweight value model to combine dozens of predictions and signals into a single score that ranks candidates, so every trade-off between competing objectives is made there. This model is often a hand-tuned formula, manually re-calibrated whenever user behavior or upstream predictions drift. Large language models, which learn jointly from user, item, and context signals, produce the holistic ranking judgments that such tuning approximates, but their long chains of thought are too expensive to serve in an industrial ranker, which must respond within milliseconds at millions of queries per second.   We present LLM2VM, an end-to-end framework that trains a strong LLM recommender as a teacher and distills it into a lightweight online value model. The teacher is post-trained in two stages: supervised fine-tuning teaches it to rank each request's candidates listwise, and a second stage tra
    
[^78]: 打破依赖之墙：通过推测执行扩展智能体集群

    Breaking the Dependency Wall: Scaling Agent Swarms via Speculative Execution

    [https://arxiv.org/abs/2612.30721](https://arxiv.org/abs/2612.30721)

    提出去中心化智能体集群 SpecLM，通过对同伴未完成草稿的推测性执行和增量式变更传播来突破“依赖墙”对多智能体加速的根本性限制，使四智能体系统在科学、编程和数学任务上最高获得 2.50 倍的加速。

    

    arXiv:2612.30721v1 公告类型：交叉。摘要：智能体集群被期望通过并行运行子任务来加速长程任务，但增加智能体数量往往只能带来微小的加速效果。尽管先前的研究将这一瓶颈归因于协调开销，但更深层的限制其实在于任务依赖性：下游智能体会因等待上游输出的最终确定而陷入停滞。一旦相互独立的工作耗尽，额外的智能体便会闲置，从根本上制约了加速的可能性。我们将这一约束形式化为“依赖墙”。为了克服这一限制，我们提出了 SpecLM——一种去中心化的智能体集群，它能够基于同伴尚未完成的草稿进行推测性执行。当上游草稿更新时，SpecLM 会向下游智能体传播有针对性的增量变更，使它们能够以增量方式合并修改，而无需回滚已完成的工作。我们使用 Claude Code (Opus 5.5) 在科学、编程和数学任务上对 SpecLM 进行了评估。在使用四个智能体的情况下，它在 Terminal-Bench Science、DeepSWE 和（原文在此处截断）上分别比单个智能体快 2.34 倍、1.75 倍和 2.50 倍。

    arXiv:2612.30721v1 Announce Type: cross  Abstract: Agent swarms are expected to accelerate long-horizon tasks by running subtasks in parallel, but adding agents often brings little speedup. While prior work attributes this bottleneck to coordination overhead, the deeper limit lies in task dependencies: downstream agents stall waiting for finalized upstream outputs. Once independent work runs out, extra agents sit idle, fundamentally constraining speedup. We formalize this constraint as the dependency wall. To overcome it, we introduce SpecLM, a decentralized agent swarm that speculative-executes on peers' unfinished drafts. When an upstream draft is updated, SpecLM propagates targeted deltas to downstream agents, allowing them to merge changes incrementally rather than rolling back work. We evaluate SpecLM with Claude Code (Opus 5.5) on science, coding, and mathematics tasks. With four agents, it is 2.34x, 1.75x, and 2.50x faster than a single agent on Terminal-Bench Science, DeepSWE, 
    
[^79]: 线性令牌遗忘：一个零依赖的多模态大语言模型遗忘框架

    Linear Token Unlearning: A Zero-Dependency Framework for Multimodal LLM Unlearning

    [https://arxiv.org/abs/2612.30720](https://arxiv.org/abs/2612.30720)

    提出了零依赖的线性令牌遗忘框架（LTU），利用一阶线性近似在单次反向传播中高效识别并移除多模态大语言模型中的跨模态与单模态知识，无需任何外部资源。

    

    机器遗忘旨在消除指定训练数据对模型的影响，以保护用户隐私或移除不安全内容。对于多模态大语言模型（MLLM），这需要同时移除跨模态和单模态知识；然而，现有的大多数MLLM遗忘框架仅处理跨模态情况。此外，这些方法依赖外部资源（如保留数据集、辅助模型或人工标注）来指导遗忘过程，极大地限制了其实际适用性。为解决这些缺陷，我们提出了线性令牌遗忘（LTU），这是一个快速、无需资源的令牌级优化框架，能够同时移除跨模态和单模态知识。LTU采用一阶线性近似，通过高效的单次反向传播来识别与给定序列记忆存在因果关联的令牌，同时避免了先前暴力方法所存在的扰动偏差。

    arXiv:2612.30720v1 Announce Type: cross  Abstract: Machine unlearning aims to eliminate the influence of designated training data from a model to preserve user privacy or remove unsafe content. For multi-modal large language models (MLLMs), this requires removing cross-modal and uni-modal knowledge; however, most existing MLLM unlearning frameworks only address the cross-modal case. Furthermore, these methods rely on external resources such as retain sets, auxiliary models, or human annotations to guide the unlearning process, significantly limiting their practical applicability. To address these shortcomings, we propose Linear Token Unlearning (LTU), a fast, resource-free token-level optimization framework capable of removing both cross-modal and uni-modal knowledge. LTU employs a first-order linear approximation to identify the tokens causally linked to the memorization of a given sequence in an efficient single-backward pass while avoiding the perturbation bias of prior brute-force 
    
[^80]: 评估大语言模型中的环境与可持续性相关回应

    Assessing Environmental and Sustainability-Related Responses in Large Language Models

    [https://arxiv.org/abs/2612.30718](https://arxiv.org/abs/2612.30718)

    本研究通过八份标准化问卷和零样本提示，评估了六个主流大语言模型在环境联结、可持续性价值观和环境知识三个维度上的回应倾向，发现它们普遍表现出强烈的亲环境与可持续性导向，总体平均得分达84.5%。

    

    大语言模型（LLM）每周影响数亿用户，为其提供关于消费购买和生活方式选择的建议，这可能对环境结果产生重大影响。然而，大语言模型是否会产生面向环境和可持续性的回应仍未得到充分探索。我们从三个维度调查研究了大语言模型在多大程度上产生与环境及可持续性相关的回应：环境联结、可持续性价值观和环境知识。我们通过一致的零样本提示，使用八份问卷（CNS、EID、ECO、SCQ、SDGPI、ESGenius、CCKT、EKT-19）评估了六个大语言模型（Claude 4 Sonnet、DeepSeek V3、Gemini 2.5 Flash、GPT-4.1-mini、Llama 4 Maverick、Mistral Medium 3）。结果显示，大语言模型普遍表现出亲环境和与可持续性相关的回应倾向，总体平均得分为84.5%。

    arXiv:2612.30718v1 Announce Type: cross  Abstract: Large Language Models (LLMs) influence hundreds of millions of users weekly [1], providing advice on consumer purchases and lifestyle choices [1] that can significantly impact environmental outcomes. However, whether LLMs produce environmental and sustainability-oriented responses remains underexplored. We investigate the extent to which LLMs produce environmental and sustainability-related responses across three dimensions: environmental connection [2], [3], sustainability values [4], [5], and environmental knowledge [6], [7]. We evaluated six LLMs (Claude 4 Sonnet, DeepSeek V3, Gemini 2.5 Flash, GPT-4.1-mini, Llama 4 Maverick, Mistral Medium 3) using eight questionnaires (CNS [3], EID [8], ECO [9], SCQ [4], SDGPI [5], ESGenius [10], CCKT [7], EKT-19 [6]) through consistent zero-shot prompting. Results show predominantly pro-environmental and sustainability-related response tendencies, with an overall mean score of 84.5%. Environmenta
    
[^81]: 大语言模型生成的内在家庭系统（IFS）启发式内在部分话语的感知角色保真度

    Perceived Role Fidelity of LLM-Generated Internal Family Systems-Inspired Inner-Part Utterances

    [https://arxiv.org/abs/2612.30717](https://arxiv.org/abs/2612.30717)

    本研究通过85名参与者的用户研究，评估了四个主流大语言模型基于内在家庭系统（IFS）理论生成的“管理者、消防员、流放者与自我”四类内在部分话语在人类感知中的角色保真度。

    

    大语言模型（LLM）日益被应用于反思性和心理健康相关领域中，包括那些将内在声音外化或模拟具有心理学意义的内在部分的系统[1]-[4]。然而，目前的LLM在多大程度上能够生成被人类感知为忠实于心理学内在部分构造的话语，仍不明确。为填补这一空白，我们研究了旨在代表三种IFS部分类别——管理者、消防员和流放者——以及自我的LLM生成话语[5]、[6]。我们从已有的IFS文献中推导出这些构造的角色描述，并提示四个LLM（GPT-5.2、Claude Sonnet 4.5、Gemini 3 Pro Preview和DeepSeek V3.2）为两个日常情感场景生成简短的第一人称话语。随后，我们开展了一项用户研究，85名参与者从中选出他们认为最符合目标内在部分的LLM生成话语，……（摘要在此处截断）

    arXiv:2612.30717v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used in reflective and mental-health-adjacent applications, including systems that externalize internal voices or simulate psychologically meaningful inner parts [1]-[4]. However, it remains unclear to what extent current LLMs can produce utterances that humans perceive as faithful to psychologically grounded inner-part constructs. To address this gap, we investigated LLM-generated utterances intended to represent three IFS part categories---Manager, Firefighter, and Exile---and the Self [5], [6]. We derived role descriptions for these constructs from prior IFS literature and prompted four LLMs (GPT-5.2, Claude Sonnet 4.5, Gemini 3 Pro Preview, and DeepSeek V3.2) to generate short first-person utterances for two everyday affective scenarios. We then conducted a user study in which 85 participants selected which LLM-generated utterance they perceived as best fitting the target inner part, wi
    
[^82]: 面向AI社区笔记写作的社区对齐

    Community Alignment for AI Community Note Writing

    [https://arxiv.org/abs/2612.30715](https://arxiv.org/abs/2612.30715)

    受RLHF启发提出的社区对齐写作器（CA writer）通过从历史社区评估中学习并聚合个体评估预测来引导笔记写作，使X平台上跨视角获得认可的“当前被评为有帮助”（CRH）笔记产出相对提升了29.7%。

    

    大型语言模型（LLM）可以生成背景说明笔记来应对潜在的误导性网络内容，但确定何时以及何种额外的背景信息会有帮助仍然是一个挑战。这是X Community Notes等众包事实核查社区中的一个核心难题，因为在这些社区中，持有不同观点的贡献者通常难以达成一致。受人类反馈强化学习（RLHF）的启发，我们开发了社区对齐写作器（CA writer）。该写作器从历史社区评估中学习，以预测个体的评估结果，并将这些预测进行聚合，从而引导笔记的撰写与提交，使其在各不同视角下都被认为有帮助。在一项通过Community Notes的AI Note Writer API进行的为期45天的研究中，CA writer使“当前被评为有帮助”（CRH）笔记——即被各视角用户评为有帮助并因此在X平台上与帖子一同公开展示的笔记——的产出相对提升了29.7%……

    arXiv:2612.30715v1 Announce Type: cross  Abstract: Large language models (LLMs) can generate contextual notes to address potentially misleading online content, but determining when and what additional context would be helpful remains challenging. This is a key challenge in crowdsourced fact-checking communities such as X Community Notes, where contributors with diverse viewpoints typically disagree. Inspired by Reinforcement Learning from Human Feedback, we develop the community-aligned writer (CA writer). This writer learns from historical community evaluations to predict individual evaluations and aggregates these predictions to guide note writing and submission toward helpfulness across perspectives. In a 45-day study conducted via Community Notes' AI Note Writer API, the CA writer increased the production of "Currently Rated Helpful" (CRH) notes, notes that are rated helpful across perspectives and are therefore displayed publicly alongside the post on X, by 29.7% relative to a str
    
[^83]: 从教师招聘准备角度评估大语言模型

    Evaluation of LLMs from a Preparation for Teacher Recruitment

    [https://arxiv.org/abs/2612.30714](https://arxiv.org/abs/2612.30714)

    本研究通过让大语言模型回答从日本《学习指导要领》中提取的填空题来评估其准确性，发现模型存在术语不一致、跳题等幻觉现象，并通过在生成回答前提供《学习指导要领》文档作为附件进行后续改进实验。

    

    日本文部科学省制定的《学习指导要领》是日本学校教育课程的标准，具有法律约束力。在日本大学的教师培养课程中，学生必须准确掌握《学习指导要领》中所使用的术语。在本研究中，我们让大语言模型（LLM）回答从《学习指导要领》中提取的填空题，并评估其准确性表现。实验结果证实了幻觉现象的存在，例如LLM使用与《学习指导要领》不一致的术语生成答案，或跳过某些问题。特别是对于模型无法正确回答的问题，我们进行了后续实验，在LLM生成回答之前将《学习指导要领》作为附件提供给它。

    arXiv:2612.30714v1 Announce Type: cross  Abstract: The Curriculum Guidelines established by Japan's Ministry of Education, Culture, Sports, Science and Technology serve as the standard for educational curricula in Japanese schools and are legally binding. In teacher training programs at Japanese universities, it is essential for students to accurately master the terminology used in the Curriculum Guidelines. In this study, we had a large language model (LLM) answer fill-in-the-blank questions extracted from the Curriculum Guidelines and evaluated its performance regarding accuracy. The experimental results confirmed instances of hallucinations, such as the LLM generating answers using terminology that did not align with the Curriculum Guidelines or skipping certain questions. In particular, for questions the model could not answer correctly, we conducted a follow-up experiment in which we provided the Curriculum Guidelines as an attachment to the LLM before it generated its response. A
    
[^84]: Baton：面向混合语言模型的跨模型缓存复用

    Baton: Cross-Model Cache Reuse for Hybrid Language Models

    [https://arxiv.org/abs/2612.30710](https://arxiv.org/abs/2612.30710)

    Baton提出一种无需梯度下降、基于双线性映射与交替最小二乘拟合的方法，可在不同深度和循环状态结构的混合语言模型之间直接转换完整缓存（注意力KV与循环记忆），实现跨模型前缀复用并保留70–96%的原生收益。

    

    在混合语言模型之间复用前缀，需要同时迁移循环记忆以及注意力的键值缓存。我们提出了Baton，一个能够在具有不同深度和循环状态几何结构的模型之间转换完整混合缓存的翻译器。Baton从词元级别的对应关系初始化一个双线性状态映射，并通过带锚定的交替最小二乘法进行精炼，同时为注意力和卷积缓存构建岭回归映射。所有映射均在无标注文本上拟合，使用冻结的语言模型，无需任何梯度下降。在Qwen3.5-4B、9B和27B之间的四个转换方向上，Baton在下一词元损失中保留了70–96%的原生前缀收益，并恢复了阅读文档所带来F1提升的73–89%。在源缓存与映射常驻内存的H200延迟基准测试中，在128K词元规模下，交接仅需目标模型预填充时间的9–29%。代码已发布于 https://github.com/Wendysigh/Baton。

    arXiv:2612.30710v1 Announce Type: cross  Abstract: Reusing a prefix across hybrid language models requires transferring recurrent memory alongside attention keys and values. We introduce Baton, a translator for complete hybrid caches across models with different depths and recurrent-state geometries. Baton initializes a bilinear state map from token-level correspondences and refines it with anchored alternating least squares, alongside ridge maps for attention and convolution caches. All maps are fitted on unlabeled text with frozen language models and no gradient descent. Across four directions among Qwen3.5-4B, 9B and 27B, Baton retains 70--96% of the native prefix benefit in next-token loss and recovers 73--89% of the F1 gained by reading a document. In H200 latency benchmarks with resident source caches and maps, handoff takes 9--29% of target prefill time at 128K tokens. Code is available at https://github.com/Wendysigh/Baton.
    
[^85]: 对话承诺作为大型音频-语言模型中性别判断的词汇先验

    Conversational Commitments as Lexical Priors for Gender Judgments in Large Audio-Language Models

    [https://arxiv.org/abs/2612.30709](https://arxiv.org/abs/2612.30709)

    该论文提出一种配对评估协议，首次揭示大型音频-语言模型在多轮对话中先前的特质承诺会系统性地影响后续对同一说话人的性别判断，且这些偏移与人类性别关联评分高度相关（r=0.90），表明模型将对话承诺作为词汇先验处理。

    

    大型音频-语言模型（LALMs）越来越多地在多轮对话场景中运行，然而说话人判断通常被作为独立决策来评估。我们研究了尽管声学证据保持不变，但在先前存在相反的对话承诺的情况下，对同一说话人的后续性别判断是否会系统性地有所不同。我们引入了一种配对评估协议，该协议改变对说话人特质查询的响应，并使用与说话人无关的对照条件来区分特质特定的词汇结构与一般性的响应历史效应。在来自三个模型系列的四个大型音频-语言模型中，后续性别判断在不同的先前特质承诺条件下表现出系统性差异。在减去匹配的响应历史对照后，剩余的偏移受到特质语义的强烈结构化。在使用Qwen2.5-Omni进行的扩展51词评估中，这些偏移与人类的性别关联评分高度吻合（r = 0.90），并且对比……

    arXiv:2612.30709v1 Announce Type: cross  Abstract: Large audio-language models (LALMs) increasingly operate in multi-turn settings, yet speaker judgments are typically evaluated as independent decisions. We investigate whether a later gender judgment of the same speaker systematically differs under opposing earlier conversational commitments despite unchanged acoustic evidence. We introduce a paired evaluation protocol that varies responses to speaker-trait queries and uses a speaker-irrelevant control condition to distinguish trait-specific lexical structure from generic response-history effects. Subsequent gender judgments differ systematically across prior trait-commitment conditions in four LALMs from three model families. After subtracting the matched response-history control, the remaining shifts are strongly structured by trait semantics. On an expanded 51-word evaluation with Qwen2.5-Omni, these shifts closely track human gender-association ratings (r = 0.90), and the contrast 
    
[^86]: TypeBridge：桥接电极几何结构与时间动态，实现跨用户的连续sEMG腕上打字

    TypeBridge: Bridging Electrode Geometry and Temporal Dynamics for Continuous sEMG Typing Across Users

    [https://arxiv.org/abs/2612.30708](https://arxiv.org/abs/2612.30708)

    TypeBridge通过利用无标签信号自适应通道统计、有序环图编码器保留电极几何结构，以及时长感知的Mamba-2骨干网络建模打字动态，实现了跨用户的连续sEMG腕上打字，在emg2qwerty测试集上将字符错误率降至27.08%。

    

    腕戴式表面肌电信号使可穿戴设备能够在没有摄像头或“实体”键盘的情况下进行文本输入。然而，由于肌肉信号随佩戴者和传感器放置位置而变化，且连续的按键在时间上相互重叠，跨用户的连续打字解码十分困难。同时，连续处理还必须具备高效率。我们提出了TypeBridge，它可以自适应信号统计特性、保留电极几何结构并建模打字动态。TypeBridge利用先前的无标签信号来自适应每只手腕的通道统计特性，然后应用有序环图编码器在捕捉局部活动的同时保留其在手腕周围的位置信息。一个时长感知的Mamba-2骨干网络和门控注意力机制随时间整合来自双手腕的信息以进行字符解码。在官方emg2qwerty测试集上，TypeBridge在跨用户场景下使用贪婪解码达到了35.90%的字符错误率，使用6-gram字符语言模型达到了27.08%的字符错误率。

    arXiv:2612.30708v1 Announce Type: cross  Abstract: Wrist-worn surface electromyography (sEMG) enables text entry on wearable devices without cameras or a "physical" keyboard. However, continuous typing is difficult to decode across users because muscle signals vary with the wearer and sensor placement, while successive keystrokes overlap in time. Continuous processing must also be efficient. We present TypeBridge, which adapts signal statistics, preserves electrode geometry, and models typing dynamics. TypeBridge uses preceding unlabeled signals to adapt each wrist's channel statistics, then applies an ordered cycle-graph encoder to capture local activity while preserving its position around the wrist. A duration-aware Mamba-2 backbone and gated attention integrate information from both wrists over time for character decoding. On the official emg2qwerty test set, TypeBridge achieves a cross-user character error rate of 35.90% with greedy decoding and 27.08% with a 6-gram character lang
    
[^87]: EvoLog：通过日志追踪知识演化以增强检索增强生成

    EvoLog: Tracking Knowledge Evolution with Logs for Retrieval-Augmented Generation

    [https://arxiv.org/abs/2612.30707](https://arxiv.org/abs/2612.30707)

    提出EvoLog框架，通过演化日志显式记录知识有效性的状态转换，使检索器能够直接识别并排除过时知识，从而提升动态知识库场景下RAG系统的回答准确性。

    

    在检索增强生成（RAG）系统中，语料库的演化会导致检索器返回已经发生变化或过时的事实，进而使生成模型产生错误的答案。现有方法通常通过索引重建、仅追加更新或启发式降权等方式间接解决这一问题，而未能显式建模由语料库更新触发的知识有效性状态转换。我们认为，知识过时本质上是一个状态追踪问题。通过将每次更新与对应的现有知识关联起来，并在演化日志中显式记录其状态转换，检索器便可以直接识别并排除无效信息，从而减少对生成模型在检索后区分无效证据的依赖。基于这一洞察，我们提出了EvoLog，一个面向动态知识库的日志驱动RAG框架。EvoLog保留原始文档作为直接的……

    arXiv:2612.30707v1 Announce Type: cross  Abstract: Corpus evolution in retrieval-augmented generation (RAG) systems causes retrievers to return facts that have since changed or become outdated, leading generation models to produce incorrect answers. Existing methods typically address this issue indirectly through index rebuilding, append-only updates, or heuristic downweighting, without explicitly modeling the state transitions in knowledge validity triggered by corpus updates. We argue that outdated knowledge is fundamentally a state-tracking problem. Linking each update to the corresponding existing knowledge and explicitly recording its state transitions in an evolution log allows the retriever to directly identify and exclude invalid information. This reduces reliance on the generation model to distinguish invalid evidence after retrieval. Based on this insight, we propose EvoLog, a log-driven RAG framework for dynamic knowledge bases. EvoLog preserves original documents as direct 
    
[^88]: MiND-SLAM：一种可部署于微控制器的神经稠密SLAM系统

    MiND-SLAM: A Microcontroller-deployable Neural Dense SLAM

    [https://arxiv.org/abs/2612.30703](https://arxiv.org/abs/2612.30703)

    MiND-SLAM是首个可在超低功耗微控制器上完全运行的神经稠密SLAM系统，通过高效关键帧选择、无反向传播位姿优化和量化感知学习等创新，相比Co-SLAM将内存占用最多降低437倍、每帧计算量最多降低417倍，而轨迹和地图精度仅有轻微下降。

    

    我们提出了MiND-SLAM，这是首个完全运行在超低功耗微控制器单元（MCU）上的神经稠密SLAM系统——MCU的能力比现有方法所需的GPU低3至4个数量级。神经SLAM算法通过跟踪相机位姿并学习符号距离函数，将地图隐式编码在网络参数中，这通常需要高达数GB的内存。MiND-SLAM基于最先进的Co-SLAM系统，并通过多项关键贡献对其进行了重新设计，包括高效的关键帧选择与像素采样、无反向传播的位姿优化以及量化感知学习。与Co-SLAM相比，并在TUM RGB-D、Replica和Synthetic数据集上进行测试，我们的方法在内存占用上实现了大幅降低（最多减少437倍），计算量也显著下降（每帧运算量最多减少417倍），而轨迹误差仅有小幅增加（最坏情况：在Replica数据集上从0.9厘米增至2.2厘米），地图误差同样仅有轻微上升。

    arXiv:2612.30703v1 Announce Type: cross  Abstract: We present MiND-SLAM, the first neural dense SLAM system that runs entirely on an ultra-low-power microcontroller unit (MCU): a device 3-4 orders of magnitude less capable than the GPUs required for existing approaches. Neural SLAM algorithms track camera poses and learn a signed distance function to encode the map implicitly in the network parameters, requiring up to several GB of memory. MiND-SLAM builds upon the state-of-the-art Co-SLAM and redefines it with several key contributions, from efficient keyframe selection and pixel sampling to backpropagation-free pose refinement and quantization-aware learning. Compared to Co-SLAM and tested on TUM RGB-D, Replica, and Synthetic datasets, our work achieves a massive reduction in the memory footprint (up to 437$\times$ less) and in computation (up to 417$\times$ fewer Ops/frame) with a small increase in trajectory error (worst case: from 0.9 to 2.2 cm on Replica) and map error (worst cas
    
[^89]: 面向个性化联邦学习的逐层客户端几何

    Layer-wise Client Geometry for Personalized Federated Learning

    [https://arxiv.org/abs/2612.30702](https://arxiv.org/abs/2612.30702)

    提出LAGA方法，利用各客户端模型在共享探测集上的逐层二值激活模式差异来度量逐层相似度，构建每层的协作图并进行结合样本量与层间亲和度的加权聚合，从而实现逐层个性化的联邦学习。

    

    个性化联邦学习必须决定每个客户端应在多大程度上借鉴其同伴。由于神经网络的各层捕获的是不同抽象层次的特征，这一答案可能因层而异。我们探究本地训练模型组织一组共同输入的方式能否指导每一层的这一选择。为此，我们提出了逐层激活几何聚合，它通过客户端模型的每一层分配给一个共享探测集的二值激活模式之间的成对差异来刻画该层。这些描述之间的距离为每一层、每一轮定义一个协作图，每个客户端以结合同伴样本数量与其逐层亲和度的权重对每个共享参数块进行平均，这相当于在该层的图上执行一次平滑步骤。在一项针对 Digits 数据集的受控研究中，这些距离成功恢复出由标签分布定义的客户端分组……

    arXiv:2612.30702v1 Announce Type: new  Abstract: Personalized federated learning must decide how much each client should draw on its peers. Because the layers of a neural network capture features at different levels of abstraction, the answer may vary across layers. We ask whether the way locally trained models organize a common set of inputs can guide this choice at each layer. To do that, we propose Layer-wise Activation Geometry Aggregation (LAGA), which describes each layer of a client model by the pairwise disparities between the binary activation patterns it assigns to a shared probe set. Distances between these descriptions define a collaboration graph for each layer and round, and each client averages every shared parameter block with weights that combine its peers' sample counts with their layer-wise affinity, which amounts to one smoothing step on that layer's graph. In a controlled study on Digits, the distances recovered client groups defined by their label distributions, w
    
[^90]: 世界-动作模型需要稠密的世界上下文吗？面向动作扩散Transformer的渐进稀疏强制方法

    Do World-Action Models Need Dense World Context? Progressive Sparse Forcing for Action DiTs

    [https://arxiv.org/abs/2612.30683](https://arxiv.org/abs/2612.30683)

    该论文提出渐进稀疏强制（PSF）框架，将世界-动作模型中稠密的动作-世界注意力转化为随深度衰减的自适应视觉聚焦，从而解决稠密条件同质化以及注意力锚定在任务无关区域的问题。

    

    基于扩散Transformer（DiT）构建的世界-动作模型（WAM）已成为具身控制的强大框架，其通过在视觉世界状态的条件下对动作token进行去噪来生成动作。在多种视觉条件布局中，现有的WAM通常在每一层DiT中都通过稠密的动作到世界注意力来锚定动作预测。这引出了一个尚未充分探索的问题：含噪的动作token在去噪过程中究竟关注哪些视觉token？通过在主流条件布局下对WAM进行分析，我们发现稠密条件在模型深度和任务阶段之间往往趋于同质化，并且经常锚定在与任务无关的区域，而非与动作相关的物理线索。为了使视觉锚定具有自适应性，我们提出了渐进稀疏强制（PSF），这是一种通用的动作到世界条件框架，它将稠密的视觉上下文聚合转变为主动的视觉聚焦。PSF结合了一种随深度衰减的稀疏调度……（注：原始摘要在此处被截断）

    arXiv:2612.30683v1 Announce Type: new  Abstract: World-Action Models (WAMs) built on Diffusion Transformers (DiTs) have become a powerful framework for embodied control, generating actions by denoising action tokens conditioned on visual world states. Across diverse visual conditioning layouts, existing WAMs typically ground action prediction through dense action-to-world attention at every DiT layer. This raises an underexplored question: which visual tokens do noisy action tokens attend to during denoising? Analyzing WAMs under mainstream conditioning layouts, we find that dense conditioning often becomes homogenized across depth and task phases, and frequently anchors on task-irrelevant regions rather than action-relevant physical cues. To make visual grounding adaptive, we introduce Progressive Sparse Forcing (PSF), a general action-to-world conditioning framework that converts dense visual-context aggregation into active visual focusing. PSF couples a depth-decaying sparsity sched
    
[^91]: 策略发现、APE-系统以及与无规划LLM的可证明分离

    Strategy Discovery, APE-Systems and Provable Separation from Planless LLMs

    [https://arxiv.org/abs/2612.30682](https://arxiv.org/abs/2612.30682)

    该论文首次对LLM在没有显式标注或奖励的条件下学习和利用潜在解决方案策略（规划）进行了基础性研究，并从理论上证明了具备规划生成能力的APE系统与无规划LLM之间存在可证明的能力分离。

    

    使用中间规划步骤可以显著增强大语言模型（LLM）的推理能力。由此产生了两个基本问题：（1）当训练数据缺乏对这些潜在步骤的显式标注或奖励时，模型如何学习这些潜在步骤？（2）这些步骤是否真的必要，还是使用标准LLM的替代性或规模化训练策略就已经足够？这些问题在科学发现中尤为重要，因为需要从具体解决方案中提炼出抽象概念；在长时程辅助任务中同样关键，因为执行轨迹可能掩盖其背后的协调性策略。本文关注的核心对象是使解决方案更易于生成的潜在解决方案策略。无论是传统的规划、任务分解还是证明策略，我们都将这类算法性潜变量称为“规划”（plan）。本文对生成此类潜在规划并以其为条件的基础模型开展了一项基础性研究。我们首先形式化了该结构……

    arXiv:2612.30682v1 Announce Type: new  Abstract: The use of intermediate planning steps can significantly enhance the reasoning of LLMs. Two fundamental questions now arise: (1) how can models learn such latent steps when training data lacks explicit annotations or rewards for them, and (2) are these steps necessary at all, or can alternative or scaled training strategies with standard LLMs suffice? These questions are especially critical in scientific discovery, where abstract concepts are to be uncovered from specific solutions, and in long-horizon assistance tasks, where execution traces may mask the coordinating strategy. The key object of interest here is the latent solution strategy that renders a solution easier to generate. Whether a conventional plan, task decomposition, or proof strategy, we refer to such an algorithmic latent variable as a plan. This paper conducts a foundational study on models generating and conditioning on such latent plans.   We first formalize the struc
    
[^92]: 学习抵御被投毒的记忆：一项实证分析

    Learning to Resist Poisoned Memories: An Empirical Analysis

    [https://arxiv.org/abs/2612.30670](https://arxiv.org/abs/2612.30670)

    该论文的核心创新在于将记忆投毒防御从“外部筛查”的访问控制范式转变为让智能体自身学习如何应对不可信记忆，并提出了在策略反事实反思（OPCR）方法及相应的实证分析。

    

    基于大语言模型（LLM）的智能体通过存储并复用先前经验作为记忆来提升自身能力，但这种依赖性同时也为记忆投毒攻击创造了攻击面。现有的防护手段通过在检索到的记忆被用于智能体推理与行动之前对其进行筛查来应对这一威胁。虽然有效，但这一范式主要将记忆安全视为一个访问控制问题：它只决定了哪些记忆会被暴露给智能体，却没有教会执行策略在不可信信息仍残留在上下文中时该如何应对。我们的核心思想是：智能体自身应当学习检索到的经验应如何影响其行为，而不是仅仅依赖外部组件来决定它可以观察到哪些记忆。决定性的环节不仅仅是检索本身，而在于一段记忆是否被纳入智能体的推理、规划或行动之中。基于这一洞察，我们提出了在策略反事实反思（OPCR），一种……

    arXiv:2612.30670v1 Announce Type: cross  Abstract: LLM-based agents improve their capabilities by storing and reusing prior experiences as memory, but this reliance also creates an attack surface for memory poisoning. Existing safeguards address this threat by screening retrieved memories before they are used for agent reasoning and action. While effective, this paradigm treats memory safety primarily as an access-control problem: it determines which memories are exposed to the agent, but does not teach the acting policy how to respond when untrusted information remains in context. Our core idea is that the agent itself should learn how retrieved experience ought to influence its behavior, rather than rely solely on an external component to determine which memories it may observe. The decisive event is not retrieval alone, but whether a memory is incorporated into the agent's reasoning, planning, or action. Based on this insight, we propose On-Policy Counterfactual Reflection (OPCR), a
    
[^93]: CombiCast：用于联合疗法药物伙伴选择的人机协同多智能体决策支持系统

    CombiCast: Human-in-the-Loop Multi-Agent Decision Support for Combination-Therapy Partner Selection

    [https://arxiv.org/abs/2612.30658](https://arxiv.org/abs/2612.30658)

    CombiCast是一个人机协同的多智能体决策支持系统，通过模拟药物研发中科学、临床、安全、监管等多方视角的结构化讨论，为联合疗法发现、评估并排序候选药物伙伴，并在多发性骨髓瘤案例中验证了其端到端流程。

    

    选择药物联合方案需要关于疗效、安全性、可行性以及是否适合目标患者的证据，这些证据来自论文、临床试验注册库和药品说明书。我们提出了CombiCast，这是一种人在回路中的决策支持应用，能够在指定的临床背景下，为用户定义的治疗主干药物发现、评估并排序潜在的联合用药伙伴。其多智能体设计代表了药物研发中涉及的互补视角，包括科学、转化、临床、安全性、监管、统计学和研发策略等方面的评审。在一个端到端的多发性骨髓瘤案例中，各智能体在四个讨论阶段对候选联合用药伙伴进行了评估，将评估结论与原始记录相关联，并保留了理由、分歧和证据空白。一个基于固定规则的“主席”智能体将这些评估综合为排序后的研究优先级，其中isatuximab（艾沙妥昔单抗）和daratumumab（达雷妥尤单抗）被优先推荐为联合伙伴。

    arXiv:2612.30658v1 Announce Type: new  Abstract: Choosing drug combinations requires evidence on efficacy, safety, feasibility, and suitability for the intended patients, drawn from papers, trial registries, and labels. We present CombiCast, a human-in-the-loop decision-support application that discovers, evaluates, and prioritizes potential combination partners for a user defined treatment backbone within a specified clinical context. Its multi-agent design represents complementary perspectives involved in pharmaceutical development, including scientific, translational, clinical, safety, regulatory, statistical, and development-strategy review. In the end-to-end multiple-myeloma case, agents assessed candidate combination partners across four discussion phases, linking assessments to source records and preserving rationales, disagreements, and evidence gaps. A fixed-rule Chair combined these assessments into ranked research priorities, with isatuximab and daratumumab prioritized as pa
    
[^94]: 面向活细胞显微追踪的智能体校对方法

    Agentic Proofreading for Live-Cell Microscopy Tracking

    [https://arxiv.org/abs/2612.30657](https://arxiv.org/abs/2612.30657)

    该论文提出了一个基于视觉语言模型（VLM）的智能体校对框架，能够联合修复活细胞显微追踪结果中的分割、链接和分裂错误，从而大幅减少专家繁琐的人工校对工作。

    

    延时显微成像中的活细胞追踪是现代生物医学中研究细胞迁移、增殖和谱系动力学的一项基础性任务。然而，主流分析软件仍然主要依赖“先分割、后链接”的两阶段流水线。在实践中，上游分割错误（如细胞合并、碎片拆分和漏检）会直接引发下游链接和分裂判定的失败，即使具备错误感知能力的链接算法也无法完全解决这些问题。因此，可靠的追踪仍然是一个“人在回路”的过程：研究人员需要迭代地重新训练分割模型、手动比较不同的链接算法，并手工修正剩余的错误。为了帮助专家减少活细胞追踪中繁琐的人工校对工作，我们提出了一个视觉语言模型（VLM）智能体框架，通过联合解决分割、链接和分裂错误来修复初始追踪输出。（注：原文摘要在此处截断，不完整）

    arXiv:2612.30657v1 Announce Type: cross  Abstract: Live-cell tracking in time-lapse microscopy is an essential task in modern biomedicine for studying cell migration, proliferation, and lineage dynamics. Yet mainstream analysis software still relies predominantly on a two-stage segmentation-then-linking pipeline. In practice, upstream segmentation errors such as merged cells, split fragments, and missed detections directly trigger downstream linking and division failures that even error-aware linking algorithms alone cannot fully resolve. Reliable tracking therefore remains a human-in-the-loop process, in which researchers iteratively retrain segmentation models, manually compare linking algorithms, and correct remaining errors by hand. To help experts reduce the tedious manual proofreading required in live-cell tracking, we introduce a vision-language model (VLM) agent framework that repairs initial tracking outputs by jointly resolving segmentation, linking, and division errors. Our 
    
[^95]: 从确定性路由到智能体系统：语音机器人中的运营权衡

    From Deterministic Routing to Agentic Systems: Operational Trade-offs in a Voicebot

    [https://arxiv.org/abs/2612.30628](https://arxiv.org/abs/2612.30628)

    在宜家三个市场的真实生产环境A/B测试中，将语音客服机器人从遵循固定流程的确定性路由改为由大语言模型自主选择工具的智能体架构，使问题解决率提升148%，但代价是30分钟内重复联系率增加20%、交互时长延长67%、后端响应时间增加110%。

    

    基于大语言模型的客户支持语音机器人采用智能体式设计，能否提升其运营绩效？代价又是什么？目前的实地证据仍然很少。我们在生产环境中回答了这一问题：在宜家位于澳大利亚、意大利和瑞典的市场进行了为期两周的A/B测试。测试将遵循预定义步骤的基于流程的基线系统与智能体重建版本进行对比——在后者中，语言模型在每一步自行决定使用哪个工具。智能体流水线将记录的问题解决率（即通话在没有转人工、错误、提前挂断或30分钟内重复联系的情况下结束的比例）整体提升了+148%（p<.001），且在每个市场均有提升。其代价是：30分钟内的重复联系率高出20%，交互时长的中位数延长67%，后端响应时间的中位数增加110%。针对修订后的组合评判设计进行的单独成本分析发现，智能体回合比基于流程的主题回合便宜约40%，但对话包含更多的回合数。

    arXiv:2612.30628v1 Announce Type: new  Abstract: Does an agentic design improve the opera- tional performance of an LLM-based customer- support voicebot, and at what cost? Field evi- dence is thin. We answer in production, with a two-week A/B test at IKEA in Australia, Italy, and Sweden. It compares a flow-based baseline, which follows predefined steps, with an agen- tic rebuild in which a language model decides which tool to use at each step. The agentic pipeline lifts the recorded containment rate, the share of calls that end without a handover, er- ror, early hang-up, or repeat contact within 30 minutes, by +148% overall (p<.001), with in- creases in every market. The trade-offs: repeat contact within 30 minutes is 20% higher, me- dian interactions run 67% longer, and median backend response time increases by 110%. A separate cost analysis of the revised combined- judge design finds an agentic turn about 40% cheaper than a flow-based topic turn, but con- versations contain more turn
    
[^96]: THIRD-ARC：诊断LLM智能体在规则未知的交互游戏中的感知瓶颈

    THIRD-ARC: Diagnosing Perceptual Bottlenecks of LLM Agents in Interactive Games with Unknown Rules

    [https://arxiv.org/abs/2612.30616](https://arxiv.org/abs/2612.30616)

    THIRD-ARC框架通过LLM裁判对比智能体报告与自动标注的屏幕变化来诊断LLM智能体在规则未知的交互游戏中的感知瓶颈，并通过干预实验证明修复感知错误能提升报告准确性和关卡达成度。

    

    我们提出了THIRD-ARC，一个通过LLM智能体的动作选择报告来评估其感知能力的框架，使用ARC-AGI-3中的文本整数网格观察，ARC-AGI-3是一个规则、控制和目标均未知的交互游戏基准测试。该框架自动标注屏幕变化，并使用LLM裁判将这些变化与智能体的报告进行对比，识别遗漏、不准确的描述和缺乏依据的断言；它评估的是智能体所写的内容，而非其内部状态。在四个模型中，错误因模型和变化类型而异；即使是明确报告的变化有时也会被错误描述。为了检验检测到的错误是否阻碍进展，我们从相同的状态和历史记录恢复执行，分别在有和没有一条描述所选未报告或误报告变化的消息的情况下进行。该干预措施提高了所选变化的报告准确性，并提升了Qwen3.8-Max和Opus5的总体关卡达成度，与诊断结果一致。

    arXiv:2612.30616v1 Announce Type: new  Abstract: We introduce THIRD-ARC, a framework for evaluating LLM agents' perception via their action-selection reports, using textual integer-grid observations in ARC-AGI-3, which is a benchmark of interactive games with unknown rules, controls, and goals. It automatically labels screen changes and uses an LLM judge to compare them with agents' reports, identifying omissions, inaccurate descriptions, and unsupported claims; it evaluates what agents write, not their internal states. Across four models, errors vary by model and change type; even explicitly reported changes are sometimes misdescribed. To test whether detected errors hinder progress, we resume execution from identical states and histories, with and without a message describing a selected unreported or misreported change. The intervention improves reporting accuracy for the selected changes and increases aggregate level attainment in both Qwen3.8-Max and Opus5, consistent with the diag
    
[^97]: 通过层间引导解码恢复大语言模型中被“遗忘”的信息

    Recovering Unlearned Information in LLMs via Inter-Layer Guidance Decoding

    [https://arxiv.org/abs/2612.30611](https://arxiv.org/abs/2612.30611)

    该论文揭示了LLM的“去学习”遗忘只是表面现象——目标信息在网络后层依然存在并在最后一层前达到峰值，随后才被最终解码步骤抑制；据此提出的层间引导解码（IGD）方法可在不更新参数的情况下，于推理阶段复用被抑制前的信号来恢复“被遗忘”的信息。

    

    大语言模型的“去学习”旨在移除预训练中引入的敏感或受版权保护的知识，而无需进行完整的重新训练。然而，先前的研究表明，去学习之后有限的更新就可能恢复那些“理应被遗忘”的内容。我们通过在生成过程中逐层追踪目标相关信号，研究了这种可逆性背后的机制。我们的分析揭示了网络后层中一个明显的“先升后降”模式：目标信号在后中间层逐步累积增强，并在最后一层之前达到峰值，却在最终解码步骤中被急剧抑制。这种表面化的去学习效果暴露了一条推理时的信息恢复通道。受这一突变逆转现象的启发，我们提出了层间引导解码，该方法在推理时复用被抑制之前的证据来恢复目标信息，而无需任何参数更新。我们还观察到一种“中心概念召回”模式，即在生成过程中会出现共享的目标相关概念（摘要原文在此处截断）。

    arXiv:2612.30611v1 Announce Type: cross  Abstract: LLM unlearning aims to remove sensitive or copyrighted knowledge introduced during pretraining without full retraining. However, prior work shows that limited post-unlearning updates may recover supposedly forgotten content. We investigate the mechanism behind this reversibility by tracing target-related signals across layers during generation. Our analysis reveals a clear rise-and-fall pattern in late layers: the target signal builds through late-intermediate layers and peaks just before the final layer, only to be sharply suppressed at the final decoding step. This superficial unlearning effect exposes an inference-time recovery channel. Motivated by this abrupt reversal, we introduce Inter-Layer Guidance Decoding (IGD), which recovers target information by reusing pre-suppression evidence at inference time without parameter updates. We further observe a central-concept recall pattern, with shared target-related concepts emerging in 
    
[^98]: 与LLM智能体协同创作交互式3D场景：运行中场景中的可编辑布局规划与行为节点

    Co-Authoring Interactive 3D Scenes with LLM Agents: Editable Layout Plans and Behavior Nodes in a Running Scene

    [https://arxiv.org/abs/2612.30598](https://arxiv.org/abs/2612.30598)

    该论文提出SetPiece系统，通过将LLM智能体的工作以可编辑的布局规划（带标签3D盒子）和行为节点两种形式呈现，让用户能在生成前与生成后对交互式3D场景进行检查、修正与精化，实现更灵活精确的人机协同创作。

    

    由大语言模型（LLM）驱动的智能体可以根据自然语言请求生成交互式3D场景，但这种创作方式存在若干局限性：自然语言在指定精确的位置、尺寸和时间安排时可能显得笨拙；生成的实现可能无法按预期运行；而对于不阅读生成代码的用户来说，除了继续发出新的请求之外，缺乏检查、纠正或改进结果的手段。我们提出了SetPiece，一个面向桌面与虚拟现实（VR）的创作系统，旨在使基于智能体的创作更加灵活和精确：用户既可以请求智能体进行修改，也可以手动进行修改，因为智能体的工作以两种可编辑的形式呈现。在对象生成之前，智能体可以提出一个由带标签的3D盒子组成的布局规划，用户可以对这些盒子进行移动、旋转、缩放和选择。一旦某个行为被生成，它会以节点的形式呈现（在VR中呈现为面板），其对象和参数可由用户……

    arXiv:2612.30598v1 Announce Type: cross  Abstract: Agents powered by large language models (LLMs) can generate interactive 3D scenes from natural-language requests, but this form of authoring has several limitations. Natural language can be cumbersome for specifying precise positions, dimensions, and timings; generated implementations may not behave as intended; and users who do not read the generated code have limited means to inspect, correct, or refine the results beyond issuing further requests. We present SetPiece, a desktop and virtual reality (VR) authoring system that aims to make authoring with agents more flexible and precise: users can ask the agents for a change or make it by hand, because the agents' work appears in two editable forms. Before objects are generated, the agents can propose a layout plan of labeled 3D boxes that the user can move, rotate, scale, and select. Once a behavior is generated, it appears as a node (in VR, as a panel) whose objects and parameters the
    
[^99]: RF-Repair：面向WiFi CSI人体活动识别的证据限定软安装方法

    RF-Repair: Evidence-Qualified Soft Installation for WiFi CSI Human Activity Recognition

    [https://arxiv.org/abs/2612.30586](https://arxiv.org/abs/2612.30586)

    本文提出RF-Repair，一种证据限定的软安装控制器，将WiFi CSI人体活动识别中传统的二值模型替换扩展为离散概率混合动作，依据漂移域与保留服务证据的强度动态调整候选模型贡献，从而减少有害部署并提升干预覆盖率。

    

    基于WiFi信道状态信息（CSI）的持久人体活动识别（HAR）服务在其运行生命周期内会遭遇传播环境、用户和硬件层面的漂移。自适应方法可以产生候选模型，但在部署时仍需单独决策该候选模型应以何种强度进入已维护的服务中。我们提出了RF-Repair，一种证据限定的软安装控制器，它将二值的检查点替换扩展为离散的概率混合动作。该控制器利用漂移域证据和保留服务证据对动作进行资格认定，根据安装证据的强度调整候选模型的贡献，并提供两种应用运行模式。保守模式在保持二值接受边界的同时，减少观测到的有害部署单元；扩展模式则允许在该边界之外纳入符合条件的部分动作，以提升干预覆盖率。我们在224个候选匹配的维护场景上进行了评估（摘要在此处截断）。

    arXiv:2612.30586v1 Announce Type: new  Abstract: Persistent WiFi channel state information (CSI)-based human activity recognition (HAR) services encounter propagation, user, and hardware shifts throughout their operational lifetime. Adaptation produces a candidate model, but deployment still requires a separate decision about how strongly that candidate should enter the maintained service. We present RF-Repair, an evidence-qualified soft-installation controller that extends binary checkpoint replacement to discrete probability-mixture actions. It qualifies actions using shifted-domain and retained-service evidence, adjusts candidate contribution according to installation evidence strength, and offers two application operating modes. Conservative mode reduces observed harmful deployment units while preserving the binary acceptance boundary. Expansion mode admits eligible partial actions beyond that boundary to improve intervention coverage. We evaluate 224 candidate-matched maintenance 
    
[^100]: ASPECT：面向多智能体大语言模型工作流的智能体特定参数高效核心微调

    ASPECT: Agent-Specific Parameter-Efficient Core Tuning for Multi-Agent LLM Workflows

    [https://arxiv.org/abs/2612.30585](https://arxiv.org/abs/2612.30585)

    提出ASPECT方法，通过将共享的任务对齐适配结构与每个智能体在共享空间内的紧凑私有核心参数相分离，在多智能体大语言模型工作流中同时实现参数高效复用与个体化适配。

    

    大语言模型多智能体工作流越来越多地使用强化学习来优化面向共享系统级目标的专用智能体。这引出了一个根本性问题：哪些内容应该在智能体之间共享，哪些应该保持智能体特定。现有的参数共享策略要么强制多个智能体更新相同的适配参数，要么将其适配完全分离，从而在参数复用与个体化适配之间产生了矛盾。为此，我们提出了智能体特定参数高效核心微调（ASPECT），它将共享的任务对齐适配结构与智能体特定的参数更新分离开来。ASPECT 从任务校准数据中构建共享适配空间，并在该空间内为每个智能体分配一个紧凑的私有核心。这种设计使智能体能够复用共同的任务结构，同时保留各自独特的参数适配和工作流级协调。大量实验……

    arXiv:2612.30585v1 Announce Type: cross  Abstract: Large language model multi-agent workflows increasingly use reinforcement learning to optimize specialized agents toward a shared system-level objective. This raises a fundamental question of what should be shared across agents and what should remain agent-specific. Existing parameter-sharing strategies either force multiple agents to update the same adaptation parameters or separate their adaptations entirely, creating a tension between parameter reuse and individual adaptation. To this end, we propose Agent-Specific Parameter-Efficient Core Tuning (ASPECT), which separates shared task-aligned adaptation structure from agent-specific parameter updates. ASPECT constructs a shared adaptation space from task calibration data and assigns each agent a compact private core within this space. This design allows agents to reuse common task structure while retaining distinct parameter adaptations and workflow-level coordination. Extensive expe
    
[^101]: DeeperSWE：相同代码仓库，更深层次的任务，面向编程智能体

    DeeperSWE: Same Repository, Deeper Tasks for Coding Agents

    [https://arxiv.org/abs/2612.30583](https://arxiv.org/abs/2612.30583)

    该论文提出SWE-Carve，一种无需调用大语言模型、基于调用图追踪的确定性任务扩展方法，能在保留原始问题描述、测试补丁和Docker环境的前提下，从现有基准和强化学习数据集中自动生成多难度级别的更深编程任务。

    

    仓库级编程基准测试和强化学习（RL）数据集大量从拉取请求中提取任务，其中修复往往只涉及一两个函数，因为周围的辅助逻辑已经存在。随着智能体掌握了这些局部化修复，基准测试失去了区分能力，组内强化学习奖励方差也随之消失；而收集新的拉取请求或合成任务规范则面临提示词与测试不匹配、奖励作弊以及高昂容器搭建成本等风险。我们提出SWE-Carve，这是一种确定性方法，可以在保留问题描述、测试补丁和基础Docker环境的前提下，从现有基准测试和强化学习数据集中扩展出更多任务。给定一个能够通过测试的参考补丁，SWE-Carve在不调用大语言模型的情况下追踪调用图并运行测试，以识别那些被移除后会导致测试失败的支撑函数。从基础提交中移除不同比例的这类函数，即可创建多个难度级别，要求智能体……（原文摘要在此处截断）

    arXiv:2612.30583v1 Announce Type: cross  Abstract: Repository-level coding benchmarks and reinforcement learning (RL) datasets draw many tasks from pull requests where fixes touch only one or two functions because surrounding helper logic is already in place. As agents master these localized fixes, benchmarks lose discriminative power and within-group RL reward variance vanishes, while collecting new pull requests or synthesizing specifications risks prompt-test mismatch, reward hacking, and costly container setup. We introduce SWE-Carve, a deterministic method that expands tasks from existing benchmarks and RL datasets while preserving the issue description, test patch, and base Docker environment. Given a passing reference patch, SWE-Carve traces the call graph and runs tests without invoking an LLM to identify supporting functions whose removal breaks passing tests. Removing varying fractions of these functions from the base commit creates multiple difficulty levels where agents mus
    
[^102]: ACTS：为搜索智能体编写问题前控制证据获取

    ACTS: Controlling Evidence Acquisition Before Writing Questions for Search Agents

    [https://arxiv.org/abs/2612.30580](https://arxiv.org/abs/2612.30580)

    提出ACTS框架，在编写问题之前先设计证据获取拓扑结构，通过链接实体与文档导航超图控制任务的搜索需求，弥合表观复杂性与实际证据获取之间的差距。

    

    训练面向开放世界问题的搜索智能体需要高质量的长时程轨迹，而这些轨迹仍然稀缺且成本高昂。瓶颈在教师模型展开之前就已出现：一个合成问题可能在语义上显得复杂，但当其线索都位于单个页面上时会退化为一次简单查询；而更大的证据图可能只是增加冗余，并不需要新的检索。现有的合成方法控制的是最终产物属性，如跳数、图规模或问题层面的难度，而不是任务构建过程中实际实现的获取过程。这在表观复杂性与实际获取之间造成了搜索需求差距。我们提出ACTS（获取控制任务合成），它在编写问题之前先设计任务的证据获取拓扑结构。通过构建时的检索，ACTS构建了链接实体超图和文档导航超图，记录有据可依的证据以及产生该证据的查询和文档。

    arXiv:2612.30580v1 Announce Type: new  Abstract: Training search agents for open-world problems requires high-quality long-horizon trajectories that remain scarce and costly. The bottleneck begins before teacher rollout: a synthetic question can appear semantically complex yet collapse to one lookup when its clues reside on a single page, while a larger evidence graph may add redundancy without requiring new retrieval. Existing synthesis methods control end-product properties such as hop count, graph size, or question-level difficulty, but not the acquisition process realized during task construction. This creates a search-demand gap between apparent complexity and realized acquisition. We introduce ACTS (Acquisition-Controlled Task Synthesis), which designs a task's evidence-acquisition topology before writing its question. From construction-time retrieval, ACTS builds linked entity and document-navigation hypergraphs that record grounded evidence and the queries and documents that ma
    
[^103]: 从广义残差约束训练中学习优化的Transformer结构

    Learning the Optimized Transformer Structure from Generalized Residual Constrained Training

    [https://arxiv.org/abs/2612.30579](https://arxiv.org/abs/2612.30579)

    提出广义残差约束训练（GRCT）这一率失真训练范式，通过残差建模在训练过程中联合优化任务性能与模型结构，直接学习自适应的紧凑Transformer架构，无需额外的剪枝与恢复阶段即可获得性能更优的可部署紧凑模型。

    

    大型语言模型（LLM）通常采用固定、稠密的架构进行训练，尽管存在大量结构冗余，仍被迫在整个训练过程中优化整个模型。训练后剪枝可以简化模型结构以提高部署效率，但并不能降低训练阶段的成本。在本文中，我们提出了广义残差约束训练，这是一种基于残差建模的率失真训练范式，能够联合优化任务性能和模型结构。通过优化残差约束，GRCT在训练过程中直接学习自适应的模型结构，随着结构收缩而降低训练成本，最终无需额外的剪枝和恢复阶段即可得到可部署的紧凑模型。在大量实验中，GRCT在相同或更高的剪枝率下超越了所有剪枝基线。与稠密模型相比，GRCT甚至实现了93.8%的层剪枝率……

    arXiv:2612.30579v1 Announce Type: new  Abstract: Large language models (LLMs) are conventionally trained with a fixed, dense architecture, forcing the entire model to be optimized throughout training despite substantial structural redundancy. Post-training pruning streamlines the model structure for deployment efficiency, but it does not mitigate the training-time costs. In this paper, we propose Generalized Residual Constrained Training (GRCT), a rate-distortion training paradigm built on residual modeling that jointly optimizes task performance and model structure. By optimizing the residual constraints, GRCT directly learns an adaptive model structure during training, reducing training costs as the structure contracts and ultimately yielding a deployable compact model without an extra pruning and recovery stage. In extensive experiments, GRCT outperforms all pruning baselines at the same or higher pruning rates. Compared with the dense model, GRCT even achieves 93.8% of layer prunin
    
[^104]: GReCF：基于连续空间协同过滤的生成式推荐

    GReCF: Generative Recommendation via Continuous-Space Collaborative Filtering

    [https://arxiv.org/abs/2612.30575](https://arxiv.org/abs/2612.30575)

    该论文提出GReCF，将生成式推荐形式化为连续物品空间中的协同偏好场补全问题，通过自适应多兴趣主题表示与残差偏好注意力将用户偏好注入预训练扩散模型，实现超越固定目录的图像模态新颖物品推荐。

    

    生成式推荐旨在创造并推荐超出固定目录的新颖物品，以应对用户不断演变或未被现有目录充分捕捉的偏好。在生成与用户历史偏好一致的内容的同时，在已观测历史之外进行可靠的外推至关重要。我们将该任务形式化为连续物品空间中的协同偏好场补全问题，其中基于用户的协同过滤和基于物品的协同过滤提供了两种补全机制。我们在GReCF中实例化这一框架——GReCF是我们提出的图像模态下无需参考样本的生成式推荐器。GReCF采用自适应的多兴趣主题表示用户，将每次生成锚定到一个主题上，并通过残差偏好注意力将用户和主题条件注入预训练的扩散模型中。共享训练在用户之间传递协同证据，而掩码兴趣训练则学习共现物品之间的关系。

    arXiv:2612.30575v1 Announce Type: cross  Abstract: Generative recommendation aims to create and recommend novel items beyond fixed catalogs, addressing users' evolving or unrepresented preferences that existing catalogs cannot adequately capture. It is important to generate content aligned with users' historical preferences while reliably extrapolating beyond observed history. We formulate this task as collaborative preference-field completion in continuous item space, with user-based and item-based collaborative filtering providing two completion mechanisms. We instantiate this formulation in GReCF, our proposed reference-free generative recommender in the image modality. GReCF represents users with adaptive multi-interest themes, anchors each generation to one theme, and injects user and theme conditions into a pretrained diffusion model through residual preference attention. Shared training transfers evidence across users, while masked-interest training learns relations among co-occ
    
[^105]: 面向大语言模型后训练的上下文信用扩散

    Contextual Credit Diffusion for LLM Post-training

    [https://arxiv.org/abs/2612.30570](https://arxiv.org/abs/2612.30570)

    提出上下文信用扩散（CCD）方法，打破传统后训练中强制锁定单一参考token的局限，依据上下文可互换性将参考token的信用扩散至整个词表，从而允许多条有效推理路径并存。

    

    大语言模型（LLM）后训练长期以来依赖于在每个位置上的单一目标：优化词表中单个参考token的加权对数似然。这个参考token要么是强化学习方法（如PPO和GRPO）中采样的动作，要么是监督微调（SFT）中的真实标签。该损失可以写成统一形式 L = -E_t [w_t · log π_θ(a_t^ref | s_t)]，其中 w_t 在RL方法中是优势值，在SFT中是常数。然而，解决一个推理问题通常存在多条有效路径都能导向正确答案，但这种强制参考目标在每一步都将模型锁定在单一路径上，并对词表中那些同样可能导向有效答案的备选token施加惩罚。我们提出了上下文信用扩散（CCD）。CCD 根据词表中各token与参考token的上下文可互换性（以logit差异衡量），将参考token的信用扩散到整个词表……

    arXiv:2612.30570v1 Announce Type: new  Abstract: LLM post-training has long relied on a single objective at each position: optimizing a weighted log-likelihood of a single reference token in the vocabulary. This reference token is either the sampled action in RL methods such as PPO and GRPO, or the ground-truth label in SFT. The loss can be written in the unified form $\mathcal{L} = -\mathbb{E}_t [w_t \cdot \log \pi_\theta(a_t^{\mathrm{ref}} \mid s_t)]$, where $w_t$ is an advantage in RL methods or a constant in SFT. However, solving a reasoning problem often admits multiple valid paths that all lead to the correct answer, yet the forced-reference objective locks the model onto a single path at each step and penalizes alternative tokens in the vocabulary that could also lead to a valid answer. We propose Contextual Credit Diffusion (CCD). CCD diffuses the reference token's credit across the vocabulary according to their contextual interchangeability, measured by the logit difference in
    
[^106]: 当建模对象尚不明确时：为棘手政策问题开发社会仿真

    When What to Model Is Unclear: Developing Social Simulations for Wicked Policy Problems

    [https://arxiv.org/abs/2612.30558](https://arxiv.org/abs/2612.30558)

    通过与应急准备专业人员长达28个月的合作，本文提出“递归建模”这一迭代开发模式，证明临时性社会仿真可帮助从业者逐步发现并纳入关键背景信息（从智能体特征扩展到社会关系、物理条件、制度程序和历史知识），从而为棘手政策问题开发情境化仿真。

    

    社会仿真可以帮助政策从业者推理性地思考涉及罕见、高风险且难以直接观察的情境的棘手问题。然而，为具体场景提供有效信息需要呈现关键背景，而这些背景可能事先并不完全清楚。我们通过与应急准备专业人员为期28个月的合作，研究了情境化社会仿真如何得以开发。我们的分析表明，临时性的仿真使假设和行为变得可审视，帮助从业者识别关键背景和落地需求；而 successive 的修订又暴露出更多的依赖关系。我们将这种迭代开发模式表征为“递归建模”。背景信息的范围从智能体特征扩展到了社会关系、物理条件、制度程序和历史知识。LLM智能体通过使新涌现的背景更易于被实现来支持这一过程，而不完整条件下的行为……（摘要截断）

    arXiv:2612.30558v1 Announce Type: cross  Abstract: Social simulations can help policy practitioners reason about wicked problems involving rare, high-stakes situations difficult to observe directly. Yet informing a concrete setting requires representing consequential context, which may not be fully known in advance. We study how contextualized social simulations can be developed through a 28-month collaboration with emergency preparedness professionals. Our analysis shows provisional simulations made assumptions and behaviors inspectable, helping practitioners identify consequential context and grounding needs; successive revisions exposed further dependencies. We characterize this pattern of iterative development as recursive modeling. Context expanded beyond agent characteristics to social relationships, physical conditions, institutional procedures, and historical knowledge. LLM agents supported this process by making emerging context easier to enact, while behavior under incomplete
    
[^107]: 面向数据高效目标检测的可控合成数据

    Controllable Synthetic Data for Data-Efficient Object Detection

    [https://arxiv.org/abs/2612.30551](https://arxiv.org/abs/2612.30551)

    该论文提出了一种可控、无需训练的合成数据生成流水线，结合结构化提示词生成、现成图像合成与开放词汇伪标注，实现目标检测训练数据的可控多样化，从而在数据稀缺场景下高效提升检测性能。

    

    目标检测器的性能取决于具有代表性的训练数据的可获得性与多样性，而这些数据在复杂真实环境中往往难以获取，尤其是在观测稀少或环境配置罕见的情况下。我们从以数据为中心的视角出发，通过一个可控且无需训练的合成数据增广流水线来解决目标检测中的数据稀缺与多样性问题。该框架结合结构化提示词生成、现成的图像合成模型以及开放词汇伪标注技术来生成带标注的合成样本。通过对环境、天气条件、物体类别和数量等属性进行可配置设置，该方法能够在无需对生成模型或标注模型进行任务特定微调的情况下，实现训练数据的可控多样化。该方法在六个异构检测数据集上，于全数据量和低数据量两种场景下进行了评估……

    arXiv:2612.30551v1 Announce Type: cross  Abstract: The performance of object detectors depends on the availability and diversity of representative training data, which are difficult to obtain in complex real-world environments, especially when observations are scarce or environmental configurations are infrequent. We address data scarcity and diversity from a data-centric perspective through a controllable, training-free pipeline for synthetic object-detection augmentation.   The framework combines structured prompt generation, off-the-shelf image synthesis, and open-vocabulary pseudo-labeling to produce annotated synthetic samples. Through configurable attributes such as environment, weather conditions, object category, and quantity, the approach enables controlled diversification of training data without task-specific fine-tuning of the generative or annotation models.   The approach is evaluated across six heterogeneous detection datasets under full-data and low-data regimes and wit
    
[^108]: SynForge：面向集成电路的智能体AI辅助安全高级综合

    SynForge: Agentic AI-assisted Secured High-Level Synthesis for Integrated Circuits

    [https://arxiv.org/abs/2612.30548](https://arxiv.org/abs/2612.30548)

    本文提出SynForge——一个智能体AI辅助的安全高级综合框架，能够将复杂硬件设计（尤其是密码电路）安全地综合为门级网表，弥补了现有AI工具仅停留在HDL代码生成、忽视综合阶段安全性问题的不足。

    

    AI驱动的芯片设计正在重塑电子设计自动化（EDA）。随着摩尔定律放缓以及3D堆叠和小芯片（chiplet）架构日益普及，人们期望AI赋能的工具链能将设计流程的更多环节自动化，人工输入仅保留给专门任务。大语言模型（LLM）的最新进展加速了硬件设计自动化，尤其是硬件描述语言（HDL）的生成。然而，关键挑战不止于代码生成：设计还必须可靠、可综合且安全。在密码电路中，即使是微小的实现差异也可能通过侧信道引入意外的信息泄露，包括那些本应受到保护的设计。我们提出了一种AI驱动的EDA框架，能够为复杂硬件设计生成综合后的门级网表。虽然现有的大多数AI驱动工具专注于行为级HDL生成，但我们的框架针对的是综合阶段。据我们所知……（原文摘要至此截断）

    arXiv:2612.30548v1 Announce Type: cross  Abstract: AI-driven chip design is reshaping electronic design automation (EDA). As Moores Law slows and 3D stacking and chiplet architectures gain traction, AI-enabled toolchains are expected to automate more of the design flow, leaving manual input to specialized tasks. Recent advances in large language models (LLMs) have accelerated hardware-design automation, especially hardware description language (HDL) generation. Yet the key challenge extends beyond code generation: designs must also be reliable, synthesizable, and secure. In cryptographic circuits, even small implementation differences can introduce unintended information leakage through side channels, including in designs intended to be protected. We present an AI-powered EDA framework that generates synthesized gate-level netlists for complex hardware designs. While most existing AI-driven tools focus on behavioral HDL generation, our framework addresses the synthesis stage. To our kn
    
[^109]: InScribe：通过智能体强化学习内化脚手架

    InScribe: Internalizing Scaffolds through Agentic Reinforcement Learning

    [https://arxiv.org/abs/2612.30546](https://arxiv.org/abs/2612.30546)

    InScribe 提出一种两阶段在线策略强化学习方案，让智能体在第一阶段为每个任务自写一次性 harness（脚手架）、在第二阶段将其收益内化进策略自身，从而在外部支持被拆除后仍保留解决原本全部失败任务的能力。

    

    带可验证奖励的强化学习通过昂贵的 rollout 来训练编程与终端智能体，然而当某项任务的所有 rollout 全部失败时，便不会产生组内相对的求解信号，该任务就被丢弃了。这类失败并不一定标志着模型能力的极限：在权重冻结的情况下，不同的 harness（即组织智能体规划、工具使用与验证的程序）能够挽回其中相当一部分失败任务，而教师对失败尝试的简短诊断又能挽回更多剩余部分。这些收益能否在移除使其成为可能的外部支持之后仍然保留？我们将 harness 和提示视为脚手架：在训练期间搭建的支撑，一旦策略学会了它们所解锁的能力便可拆除。InScribe 是一种内化两者收益的两阶段在线策略强化学习方法。在第一阶段（Stage I），策略在每项任务前自行编写 harness，从而使“选择如何工作”成为其动作之一；每个 harness 仅使用一次后即丢弃。在第二阶段……（原文截断于此）

    arXiv:2612.30546v1 Announce Type: new  Abstract: Reinforcement learning with verifiable rewards trains coding and terminal agents from expensive rollouts, yet a task on which every rollout fails yields no group-relative solver signal and is discarded. Such failures need not mark the model's limits: with the weights frozen, different harnesses--the programs that organize the agent's planning, tool use, and verification--recover a substantial share of them, and a short teacher diagnosis of the failed attempts recovers more of the remainder. Can these gains outlast the support that made them possible? We treat harnesses and hints as scaffolds: supports put up during training and taken down once the policy has learned what they made reachable. InScribe is a two-stage on-policy RL recipe for internalizing the benefits of both. In Stage I the policy writes its own harness before each task, so that choosing how to work becomes one of its actions; each harness is used once and discarded. In St
    
[^110]: 基于激活调制的持续学习

    Continual Learning via Activation Modulation

    [https://arxiv.org/abs/2612.30544](https://arxiv.org/abs/2612.30544)

    该论文通过在中间激活处分析任务损失梯度来定位并约束导致遗忘的关键方向，使BERT可挽回72–93%的遗忘精度，并使Qwen3-1.7B在15任务持续学习基准上的平均遗忘降低22%。

    

    持续学习方法通常通过约束参数更新来保持早期任务的表现，但造成遗忘的内部变化以及此类约束所保留的信息仍未得到充分刻画。我们研究中间激活处的任务损失梯度，以此诊断这些变化，并在预训练Transformer中约束后续学习。在BERT中，恢复由梯度选出的方向可以挽回72–93%的损失精度，而这些方向仅占全量微调下激活漂移的7–12%。局部分析推导了最坏情况下的一阶敏感度上界，并考察了特征学习如何限制该上界的准确性。在后续训练中，约束这些方向使Qwen3-1.7B在15任务Long Sequence基准上的平均遗忘相比无约束训练降低了22%。在ConCon基准上，梯度投影提升了早期任务的精度，同时（去混杂后的）精度保持……（原文摘要在此处截断）

    arXiv:2612.30544v1 Announce Type: cross  Abstract: Continual learning methods often preserve earlier performance by constraining parameter updates, but the internal changes that account for forgetting and the information preserved by such constraints remain incompletely characterized. We study task-loss gradients at intermediate activations as a way to diagnose these changes and constrain subsequent learning in pretrained transformers. In BERT, restoring gradient-selected directions recovers 72--93% of lost accuracy while accounting for only 7--12% of activation drift under full fine-tuning. A local analysis derives a worst-case first-order sensitivity bound and examines how feature learning limits its accuracy. During subsequent training, constraining these directions reduces average forgetting by 22% on the 15-task Long Sequence benchmark with Qwen3-1.7B, relative to unconstrained training. On ConCon, gradient projection improves earlier-task accuracy, while unconfounded accuracy rem
    
[^111]: 通过波斯语典故评估大语言模型的文化知识与推理能力

    Evaluating Cultural Knowledge and Reasoning in LLMs Through Persian Allusions

    [https://arxiv.org/abs/2612.30536](https://arxiv.org/abs/2612.30536)

    本文提出基于波斯文学典故的评估框架，发现大语言模型虽具备扎实文化知识和较高选择题准确率，但在开放式典故识别任务（尤其是间接引用）中表现显著下降，推理优化模型泛化更好而蒸馏模型退化明显。

    

    典故识别是一项需要在语境中激活文化知识的任务，它是检验大语言模型在开放式、比喻性场景中运用已存储信息能力的重要测试。我们提出了一个评估波斯文学典故的框架，包括（1）古典诗歌注释和（2）在新颖语境中融入典故的LLM生成文本。通过结合知识评估、多项选择任务和开放式识别，我们分析模型的失败究竟源于知识缺口还是激活挑战。对十一个大语言模型的评估揭示了一个显著发现：模型展现出扎实的基础知识和较高的多项选择准确率，但在开放式任务中的表现大幅下降，尤其是对间接引用的理解。针对推理优化的模型能更好地泛化到新语境，而蒸馏模型在文化推理方面则表现出明显的退化。这一差距凸显了大语言模型在文化知识运用方面的局限性（摘要原文在此截断）。

    arXiv:2612.30536v1 Announce Type: cross  Abstract: Allusion recognition, a task demanding contextual activation of cultural knowledge, serves as a critical test of LLMs' ability to deploy stored information in open-ended, figurative settings. We introduce a framework for evaluating Persian literary allusions through (1) classical poetry annotations and (2) LLM-generated texts incorporating allusions in novel contexts. By combining knowledge assessments, multiple-choice tasks, and open-ended recognition, we analyze whether failures stem from knowledge gaps or activation challenges. Evaluations across eleven LLMs highlight a notable observation: models exhibit strong foundational knowledge and high multiple-choice accuracy, yet performance drops substantially in open-ended tasks, especially for indirect references. Reasoning-optimized models generalize better to novel contexts, whereas distilled models show marked degradation in cultural reasoning. The gap underscores that LLMs' limitati
    
[^112]: FlyAudit：基于诱饵感知数据飞轮的电商图像联合审计

    FlyAudit: Joint Auditing of E-commerce Images with a Decoy-Aware Data Flywheel

    [https://arxiv.org/abs/2612.30512](https://arxiv.org/abs/2612.30512)

    FlyAudit 通过单次结构化调用、诱饵奖励机制和分层 SFT/GRPO 训练的数据飞轮，实现了电商图像多规则的低成本联合审计，在显著降低推理成本的同时避免了过度报告良性图像的问题。

    

    商品图像往往构成购物者的第一印象，一张有缺陷的图像会让购物者望而却步，因此电商平台在展示图像前需要依据细粒度的视觉规则对每张图像进行检查。这种审计必须快速且低成本地评估多个视觉维度，但两种自然的设计方案都有不足：每条规则单独调用一次会使推理成本成倍增加，而一次联合调用则会过度报告，标记所有可疑违规并误拒良性图像。监督方面还存在第二个障碍：标注员只对未通过的规则进行标注，因此标签一次只针对一条规则，而部署时的决策却是联合进行的。我们提出 FlyAudit，它通过一次结构化调用审计所有规则：列出可疑违规项，用视觉证据逐一验证，并输出固定键的 JSON，同时引入诱饵奖励来激励验证并排除良性可疑项。数据飞轮将 rollout 的不确定性分层为 SFT 和 GRPO 两个层级，并将联合任务锚定在一个固定集合上……（摘要截断）

    arXiv:2612.30512v1 Announce Type: new  Abstract: A product image often forms a shopper's first impression, and a defective one turns the shopper away, so e-commerce platforms check each image against fine-grained visual rules before displaying it. The audit must assess multiple visual dimensions quickly and cheaply, yet both natural designs fall short: one call per rule multiplies inference cost, and one joint call over-reports, flagging every suspected violation and rejecting benign images. Supervision adds a second obstacle: annotators label only the failed rule, so labels arrive one rule at a time while the deployed decision is joint. We present \mbox{FlyAudit}, which audits every rule in one structured call: it lists suspected violations, verifies each with visual evidence, and emits a fixed-key JSON, while a decoy reward credits verifying and clearing benign suspects. A data flywheel stratifies rollout uncertainty into SFT and GRPO layers, anchors the joint task on a fixed set, an
    
[^113]: NewsLabs 排行榜：以新闻工作者的实际工作评估语言模型

    The NewsLabs Leaderboard: Evaluating Language Models on the Work of Journalists

    [https://arxiv.org/abs/2612.30496](https://arxiv.org/abs/2612.30496)

    NewsLabs 排行榜通过重放新闻编辑室中编辑的真实请求，从事实、引语、链接、结构、长度和风格六个维度评估语言模型完成新闻工作的实际可用性。

    

    一个将语言模型嵌入写作工具的新闻编辑室需要知道：该模型生成的新闻报道有多少可以不经修改直接发布，编辑需要等待多长时间，以及成本是多少。通用基准无法回答这些问题，而对消费级助手（AI 助手）的审计只能表明存在问题，却无法指明应选用哪个模型。我们介绍了 NewsLabs 排行榜背后的方法，该方法直接在新闻工作本身上对模型进行评测。测试实例是编辑在 NewsLabs 产品中提出的真实请求，以产品发送时的原始形态捕获，并原封不动地重放给每个模型。每个请求都自带对正确答案的定义（包括信息来源、报道的结构与长度，以及新闻编辑室的内部风格规范），我们将这些定义转化为六个方面的检查：事实、引语、链接、结构、长度和风格。检查分为三个阶段：程序负责判定所有可计数或可解析的内容；基于模型的裁判负责回答范围狭窄的具体问题……

    arXiv:2612.30496v1 Announce Type: cross  Abstract: A newsroom that puts a language model behind a writing tool needs to know how often that model's stories can be published without correction, how long an editor waits for them and what they cost. General benchmarks answer none of these questions, and audits of consumer assistants show that a problem exists without saying which model to use. We describe the method behind the NewsLabs Leaderboard, which measures models on the work itself. The test instances are requests that editors made in the NewsLabs product, captured as the product sent them and replayed unchanged to every model. Each request carries its own definition of a correct answer (its sources, the structure and length of the story and the newsroom's house style), which we turn into checks in six areas: facts, quotes, links, structure, length and style. Checking has three stages. A program decides everything that can be counted or parsed; a model-based judge answers narrow qu
    
[^114]: 用生命事件模型检验柏拉图表示假说

    Testing the Platonic Representation Hypothesis with Life-Event Models

    [https://arxiv.org/abs/2612.30490](https://arxiv.org/abs/2612.30490)

    本研究通过对比生命事件模型与语言模型的事件表示空间验证了柏拉图表示假说，发现两类模型间的局部对齐随生命模型规模和语言模型规模及性能的提升而增强。

    

    基于生命历程训练的模型与基于语言训练的模型，是否学习到了相似的事件间关系？我们通过对比来检验柏拉图表示假说：将（a）基于生命事件历史训练的模型——数据来自丹麦全国登记系统与美国医院记录——与（b）输入为相同事件文字描述的独立训练的语言模型进行比较。在不同规模的生命模型中，我们测量了局部对齐，即两个表示空间对哪些事件互为邻居的判断是否一致，以及全局对齐，即两者对任意事件对之间相似性的判断是否一致。遵循亚里士多德式的批评，我们对这些比较进行了机会一致性校正和层选择校正。在原始比较中，对于每一个语言模型，局部对齐在生命模型的每一次规模提升时都有所增长。在该队列以及一项更广泛的比较中，局部对齐还随语言模型的规模和性能的提升而增加，而这两者几乎共线……

    arXiv:2612.30490v1 Announce Type: cross  Abstract: Do models trained on life histories and language learn similar relationships between events? We test the Platonic Representation Hypothesis by comparing (a) models trained on life-event histories, from nationwide Danish registries and from US hospital records, with (b) independently trained language models given descriptions of the same events. Across life models of increasing size, we measure local alignment, whether the two representation spaces agree on which events are neighbours, and global alignment, whether they agree on the similarities between all pairs of events. Following the Aristotelian critique, we calibrate these comparisons for chance agreement and layer selection. Local alignment increases at every life-model size step for every language model in the original comparison. Local alignment also increases with language-model scale and performance, which are nearly collinear, in this cohort and in a broader comparison of la
    
[^115]: AlphaResearch：一种用于Alpha挖掘与优化的自进化智能体方法

    AlphaResearch: A Self-Evolving Agentic Approach for Alpha Mining and Optimization

    [https://arxiv.org/abs/2612.30481](https://arxiv.org/abs/2612.30481)

    AlphaResearch提出了一种自进化的智能体框架，通过假设生成与知识积累构建母因子库，并创新性地引入成对因子反馈精炼（PFFR）机制，将因子挖掘的焦点从因子层面的选择转向修改层面的反馈，实现Alpha因子的自动发现与持续优化。

    

    自动化Alpha挖掘旨在从嘈杂、非平稳的金融数据中提取预测信号。然而，现有框架主要专注于引导因子搜索方向，却难以系统地精炼已积累的因子库，或使挖掘方法本身实现进化。为了解决这一局限，我们提出了AlphaResearch，这是一种自进化的智能体方法，将自动化因子发现与反馈引导的因子精炼相结合。第一阶段通过假设生成、因子评估、轨迹演化和知识积累来构建母因子库。第二阶段采用成对因子反馈精炼机制，将焦点从因子层面的选择转向修改层面的反馈。PFFR通过对现有因子生成局部化修改，并在统一协议下评估所产生的子因子相对于其母因子的表现，从而将特定的修改（摘要在此处截断）

    arXiv:2612.30481v1 Announce Type: new  Abstract: Automated alpha mining aims to extract predictive signals from noisy, nonstationary financial data. However, existing frameworks primarily focus on guiding factor search directions while struggling to systematically refine accumulated factor libraries or evolve the mining methodology itself. To address this limitation, we propose AlphaResearch, a self-evolving agentic apapproach that integrates automated factor discovery with feedback-guided factor refinement. The first stage constructs a parent-factor library through hypothesis generation, factor evaluation, trajectory evolution, and knowledge accumulation. The second stage employs Pairwise Factor Feedback Refinement (PFFR), which shifts the focus from factor-level selection toward modification-level feedback. By generating localized modifications of existing factors and evaluating the resulting child factors relative to their parents under a unified protocol, PFFR associates specific m
    
[^116]: GraftGS：基于形状继承与颜色协调的高斯嫁接方法用于3D场景修复

    GraftGS: Grafting Gaussians by Shape Inheritance and Color Harmonization for 3D Scene Inpainting

    [https://arxiv.org/abs/2612.30480](https://arxiv.org/abs/2612.30480)

    GraftGS基于同一局部表面上高斯共享形状但颜色各异这一洞察，通过形状继承实现受约束的几何适应、通过颜色协调在表面图上融合外观，实现了无需图像后处理的3D场景修复。

    

    3D场景修复旨在将补全的背景与周围环境的几何和外观进行整合。然而，约束不足的高斯会产生漂浮伪影，局部暗斑则会破坏外观的连续性，而直接的颜色平滑也面临抑制纹理对比度的风险。我们提出了GraftGS，其核心洞察是：同一局部表面上的高斯共享形状但不共享颜色。形状继承从兼容的保留高斯中传递形状先验，实现受约束的几何适应；颜色协调则在保持几何固定的条件下，通过表面图协调累加的颜色增量。光度监督和参考细节监督共同引导亮度校正和纹理拟合，而对增量进行正则化避免了对现有纹理颜色的直接平滑。优化后的高斯支持原生的新视角渲染，无需任何图像后处理。在Inpaint360和360-USID数据集上的实验验证了该方法的有效性。

    arXiv:2612.30480v1 Announce Type: cross  Abstract: 3D scene inpainting aims to integrate completed backgrounds with the surrounding geometry and appearance. Yet underconstrained Gaussians can produce floating artifacts, while localized dark patches disrupt appearance continuity. Direct color smoothing also risks suppressing texture contrast. We propose GraftGS, based on the insight that Gaussians on the same local surface share their shape but not their color. Shape Inheritance transfers shape priors from compatible retained Gaussians for constrained Geometric Adaptation, while Color Harmonization coordinates additive color increments over a surface graph with geometry held fixed. Photometric and reference-detail supervision guide brightness correction and texture fitting. Regularizing increments avoids directly smoothing existing texture colors. The optimized Gaussians support native novel-view rendering without image post-processing. Experiments on Inpaint360 and 360-USID demonstrate
    
[^117]: 超越码本均匀性：面向生成式检索的三元组级度量与三元组驱动的语义ID

    Beyond Codebook Uniformity: Triplet-Level Metrics and Triplet-Driven Semantic IDs for Generative Retrieval

    [https://arxiv.org/abs/2612.30455](https://arxiv.org/abs/2612.30455)

    该论文突破了传统码本度量仅关注全局均匀性的局限，提出了基于三元组数据的两个码本度量指标和可微训练损失，能直接评估语义ID对物品的表示与区分能力，并与下游检索命中率强相关。

    

    生成式检索使用语义ID（SIDs）替代物品ID，语义ID由序列模型自回归地解码。作为分词器，码本在很大程度上决定了生成式检索的质量。然而，现有的码本度量只能刻画码本使用的全局均匀性，无法揭示单个语义ID是否正确表示其对应的物品，或将其与其他物品区分开。为解决这一问题，我们提出了两个度量指标和一个匹配的训练目标。首先，我们从大规模用户行为中构建以查询为中心的三元组数据集（q, a, p, n）。在该数据集之上，我们定义了Overlap——一种基于前缀的两个语义ID之间的距离度量，以及成对重叠排序（POR）——即码本将正例排得比难负例更接近锚点的三元组所占比例。这两个度量都与生成式检索的下游命中率强相关。随后，我们引入可微软重叠损失（DSOL），将该信号融入训练中……

    arXiv:2612.30455v1 Announce Type: new  Abstract: Generative retrieval replaces item IDs with Semantic IDs(SIDs) decoded autoregressively by a sequence model. Playing the role of tokenizer, the codebook largely determines the quality of generative retrieval. Existing codebook metrics, however, only characterize the global uniformity of code usage and do not reveal whether an individual SID correctly represents its item or separates it from others. To address this problem, we propose two metrics and a matching training objective. Firstly we build a query-centered triplet dataset (q, a, p, n) from large-scale user behavior. On top of this dataset we define Overlap, a prefix-based distance between two SIDs, and Pairwise Overlap Ranking (POR), the fraction of triplets where a codebook places the positive closer to the anchor than the hard negative. Both metrics correlate strongly with downstream Hit Rate in GR. We then introduce the Differentiable Soft Overlap Loss (DSOL) to incorporate the
    
[^118]: RIGI-1：爬山式医学

    RIGI-1: Hill-Climbing Medicine

    [https://arxiv.org/abs/2612.30445](https://arxiv.org/abs/2612.30445)

    RIGI-1是一个1220亿参数的医疗助手，通过将模拟病历、临床指南和现有数据集转化为自动评分任务的训练流水线，在九项医学基准上平均得分72.9，以约十五分之一的成本媲美GPT-6.1 Sol，成为最强开源医学模型。

    

    我们推出了RIGI-1，一个面向医疗专业人员的1220亿参数助手，其性能可与前沿模型媲美。在九项医学基准测试中（其中七项为公开基准），RIGI-1平均得分72.9，相比其基础模型Qwen3.5-122B的64.4分显著提升，与评测中得分最高的模型GPT-6.1 Sol相差不到1.4分。在我们评测的开源权重医学模型中，RIGI-1的平均得分最高，甚至超过了参数量是其数倍的模型。在MEDEC、NOHARM、AgentClinic和SCT-Public基准上，它在所有被评测模型中得分最高。其估算的每token服务成本约为GPT-6.1 Sol API价格的十五分之一。为了给医疗专业人员的复杂、开放式工作提供可靠的训练信号，我们开发了一套流水线，将模拟病历、临床指南和现有数据集转化为可自动评分的任务。我们与医疗专业人员共同设计了53个任务族，涵盖超过50万个数据（原文在此处截断）。

    arXiv:2612.30445v1 Announce Type: cross  Abstract: We present RIGI-1, a 122B-parameter assistant for healthcare professionals that rivals frontier models. Across nine medical benchmarks, seven of them public, RIGI-1 scores 72.9 on average, up from 64.4 for its base model, Qwen3.5-122B, and within 1.4 points of GPT-6.1 Sol, the highest-scoring model in our evaluation. RIGI-1 has the highest mean score among the open-weight medical models we evaluate, including one several times its size. On MEDEC, NOHARM, AgentClinic and SCT-Public, it scores highest of all models evaluated. Its estimated serving cost per token is about one-fifteenth of the API price for GPT-6.1 Sol. To obtain a reliable training signal for the complex, open-ended work of healthcare professionals, we develop a pipeline that turns simulated patient records, clinical guidelines and existing datasets into automatically scored tasks. Together with healthcare professionals, we design 53 task families with more than 500,000 d
    
[^119]: LOBRE：面向低数据场景的可迁移限价订单簿表示

    LOBRE: Transferable Limit Order Book Representations for Low-Data Regimes

    [https://arxiv.org/abs/2612.30442](https://arxiv.org/abs/2612.30442)

    LOBRE提出了一种基于transformer的限价订单簿编码器和无标签预训练目标AAF，通过冻结编码器仅训练小型任务头部，在标注数据稀缺的场景下显著优于从头训练的模型。

    

    限价订单簿（LOB）预测模型通常针对单一任务进行端到端训练，需要大量标注数据。我们提出了LOBRE，这是一种针对不规则纳斯达克Level-3消息流的transformer编码器，它将每条消息表示为一个token；同时提出了聚合活动预测（AAF），这是一种无需标签的预训练目标。AAF训练用于冻结下游适配的池化序列表示，以预测后续的订单流聚合。我们在六个预训练资产和六个留出资产上，分别使用一天和十五天的标签评估了四个短期预测任务。我们的主要检查点将AAF与BERT风格的掩码消息建模（MMM）相结合。在编码器冻结、仅训练小型任务特定头部的情况下，LOBRE在十二个资产上平均比从头训练的相同transformer提高了0.049的Macro-F1，且在所有资产上均有提升，在仅有一天标签的情况下提升最大。它还与梯度……（原文在此处截断）

    arXiv:2612.30442v1 Announce Type: new  Abstract: Limit order book (LOB) forecasting models are often trained end to end for a single task, requiring substantial labeled data. We introduce LOBRE, a transformer encoder for irregular Nasdaq Level-3 message streams that represents each message as one token, and Aggregate Activity Forecasting (AAF), a label-free pretraining objective. AAF trains the pooled sequence representation used for frozen downstream adaptation to predict subsequent order-flow aggregates. We evaluate four short-horizon forecasting tasks with one and fifteen days of labels on six pretraining and six held-out assets. Our primary checkpoint combines AAF with BERT-style masked message modeling (MMM). With the encoder frozen and only a small task-specific head trained, LOBRE improves on the same transformer trained from scratch by a mean of 0.049 Macro-F1 across the twelve assets, with gains on every asset and the largest gain with one day of labels. It also matches gradie
    
[^120]: TinyCycle：基于闭式拟合的30参数时间序列预测

    TinyCycle: Time-Series Forecasting in 30 Parameters with Closed-Form Fitting

    [https://arxiv.org/abs/2612.30439](https://arxiv.org/abs/2612.30439)

    TinyCycle将预测任务分解为结构与动力学两部分，发现仅对结构建模即可解释大部分预测性能，并据此提出一个不超过31个参数、采用闭式拟合的超轻量模型，达到了主流时间序列预测模型的大部分性能。

    

    在长期时间序列预测中，轻量级模型可以与复杂模型相媲美，但总体指标几乎无法揭示这些模型究竟恢复了哪些信息，或者它们性能差异的来源。基于周期之间的相位重现性，我们将真实未来和模型预测分解为结构与动力学两部分，并利用正交性对均方误差（MSE）进行分解。跨多个模型的诊断分析表明，模型对结构的恢复能力显著优于动力学，且对结构的建模即可解释其大部分预测结果。基于这一观察，我们提出了TinyCycle，它直接对数据的结构进行建模，而无需建模复杂的时间映射关系。在各项实验中，TinyCycle通过闭式拟合，仅使用不超过31个参数便恢复了主流时间序列预测模型的大部分预测性能。代码可在 https://github.com/Oryxo/TinyCyc 获取。

    arXiv:2612.30439v1 Announce Type: cross  Abstract: In long-term time-series forecasting, lightweight models can compare to those of complex models, but aggregate metrics reveal little about the information these models recover or the sources of their performance differences. Based on phase recurrence across cycles, we decompose both the true future and model predictions into Structure and Dynamics. We then use orthogonality to decompose MSE. Diagnostics across multiple models show that models recover Structure substantially better than Dynamics, and that modeling Structure can account for most of their predictions. Motivated by this observation, we propose TinyCycle, which directly models the Structure of the data without modeling complex temporal mappings. Across experiments, TinyCycle recovers most of the forecasting performance of mainstream time-series forecasting models with no more than 31 parameters using closed-form fitting. Code is available at https://github.com/Oryxo/TinyCyc
    
[^121]: 面向自然逻辑的交叉编码器：数据与模型

    Cross Encoders for Natural Logic: Data and Models

    [https://arxiv.org/abs/2612.30435](https://arxiv.org/abs/2612.30435)

    该论文构建了首个用于自然逻辑七种关系的训练语料库（结合人工标注、LLM标注与精确计算的合成数据），并据此训练交叉编码器来预测这些细粒度逻辑关系，其中LLM标注显著提升了各项逻辑关系测试的性能。

    

    自然语言推理几乎总是被视为具有蕴含、矛盾和中性三种标签的三分类任务。而自然逻辑则区分七种关系，例如将等价与蕴含区分开，将一个句子的否认与仅仅不相容区分开，但目前几乎没有可用于学习这些关系的数据。我们从现有的三分类数据集和同义改写数据集构建了一个七分类训练语料库。每个人工标注确定一组可能的关系，由大语言模型决定其中哪个关系成立。我们还添加了通过逻辑运算构造的句子对，以及一个带有精确计算标签的合成语料库。在该语料库上，我们训练了交叉编码器，使其直接预测七种关系、通过自然逻辑的四个基本要素进行预测，或两者兼有，并采用一种能从标签集合中学习的损失函数。实验表明，LLM标注显著改善了对逻辑关系的每一项测试，而标签集合的作用甚微。将基本要素内置于模型中……

    arXiv:2612.30435v1 Announce Type: cross  Abstract: Natural language inference is almost always treated as a three-way task with the labels entailment, contradiction and neutral. Natural logic distinguishes seven relations instead, separating for example equivalence from entailment and the denial of a sentence from a merely incompatible sentence, but there is almost no data to learn them from. We build a seven-way training corpus from existing three-way and paraphrase datasets. Each human annotation fixes a set of possible relations, and an LLM decides which member of the set holds. We add pairs manufactured by logical operations and a synthetic corpus with exactly computed labels. On this corpus we train cross-encoders that predict the seven relations directly, through the four primitives of natural logic, or both, with a loss that learns from label sets. The LLM labels clearly improve every test of logical relations, while label sets add little. Building the primitives into the model 
    
[^122]: 在关键处分支：面向高效智能体搜索的自适应束搜索

    Branch where it Matters: Adaptive Beam Search for Efficient Agentic Search

    [https://arxiv.org/abs/2612.30423](https://arxiv.org/abs/2612.30423)

    提出自适应束搜索，在真正需要分支的地方自适应分配推理算力，其 Generate-to-Target 变体仅用约 0.2 倍的算力即可匹敌标准束搜索，大幅提升智能体搜索的效率。

    

    高效的智能体搜索至关重要，因为网页问答工具和深度研究助手在处理复杂搜索问题时会将推理与工具调用交替进行。束搜索等测试时扩展方法通过在每一轮花费更多推理算力来探索候选动作，从而提升智能体的准确性。但在智能体搜索中，这代价高昂，因为每个候选都可能发起自己的工具调用并生成很长的轨迹。这些成本中有很大一部分被浪费了：模型会重复自己，导致不同的轨迹往往遵循相似的路径并采取几乎相同的动作。挑战在于如何扩展推理规模的同时保持低成本。我们提出自适应束搜索，它能在需要的地方自适应地分配算力。我们在一系列搜索基准和模型上比较了自适应束搜索的不同变体，发现 Generate-to-Target（一种持续采样候选直到满足多样性标准的方法）能以标准束搜索约 0.2 倍的推理算力达到与之相当的性能。

    arXiv:2612.30423v1 Announce Type: cross  Abstract: Efficient agentic search matters as web answer tools and deep-research assistants interleave reasoning with tool calls on complex search problems. Test-time scaling methods such as beam search raise agent accuracy by spending more inference compute to explore candidate actions at every turn. In agentic search this is costly, because each candidate can issue its own tool calls and grow a long trajectory. Much of this cost is wasted: models repeat themselves, so different trajectories often follow similar paths and take near-identical actions. The challenge is to scale inference while keeping costs low. We propose adaptive beam search, which allocates compute adaptively where it is needed. We compare different variants of adaptive beam search across a range of search benchmarks and models, and find that Generate-to-Target, a method that samples candidates until a diversity criterion is satisfied, matches standard beam search at 0.2x of i
    
[^123]: DiffAR：块内自回归解码实现高效扩散语言模型

    DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models

    [https://arxiv.org/abs/2612.30417](https://arxiv.org/abs/2612.30417)

    DiffAR在自回归架构内将扩散建模与序列生成角色分离——双向编码器并行编码掩码块、因果解码器在双流目标下逐token解码——使1B模型在匹配GPT-1B性能的同时解码速度提升1.97倍，且逐token刷新编码器可进一步超越GPT-1B。

    

    掩码扩散语言模型能够跨位置并行生成，但在相同训练计算量下仍落后于自回归（AR）模型，并且当每步同时生成多个token时性能会下降。这两种代价都源于已知的性质：掩码扩散训练将AR损失在所有解码顺序上取平均，而并行生成至少会产生与其条件多元互信息相当的误差。我们提出DiffAR，在AR架构内部将这两种角色分离：一个双向编码器并行表示每个被掩码的块，一个因果解码器在双流目标下按顺序生成token，该目标将去噪与精确的下一token监督配对。在1B规模下，DiffAR在六个任务的平均成绩上与GPT-1B相当，同时在块刷新模式下解码速度提升1.97倍；而在相同权重下逐token刷新编码器则超越了GPT-1B。在相同训练token数下扩展至16B规模，这种token刷新的优势在预训练和中期训练阶段均得以延续。

    arXiv:2612.30417v1 Announce Type: cross  Abstract: Masked diffusion language models parallelize generation across positions, yet they trail autoregressive (AR) models at equal training compute and degrade when each step emits multiple tokens. Both costs stem from known properties: masked-diffusion training averages the AR loss over all decoding orders, and parallel emission errs by at least its conditional multi-information. We introduce DiffAR to separate these two roles within an AR architecture. A bidirectional encoder represents each masked block in parallel, and a causal decoder emits tokens sequentially under a dual-stream objective pairing denoising with exact next-token supervision. At 1B, DiffAR matches GPT-1B on a six-task average while decoding 1.97x faster under block refresh, and refreshing the encoder per token on the same weights outperforms GPT-1B. Scaling to 16B at equal training tokens transfers this token-refresh lead across pretraining and midtraining, while midtrai
    
[^124]: 少问，问对：评估单专科与多专科临床LLM智能体的多轮问诊能力

    Ask Less, Ask Right: Evaluating Multi-Turn History Taking in Single- and Multi-Specialty Clinical LLM Agents

    [https://arxiv.org/abs/2612.30413](https://arxiv.org/abs/2612.30413)

    本文首次将单智能体与多专科（多智能体）临床LLM框架从考试式选择题基准迁移到真实的多轮问诊场景中进行评估，衡量其性能下降，填补了多智能体临床框架缺乏现实问诊评估的空白。

    

    LLM医生因其易获得性、速度快和成本低而日益流行。然而，大多数评估它们的基准是考试风格的多项选择题（MCQ）——即完整病历从一开始就完全可得，并且提供4个选项。相比之下，在真实的临床环境中，患者带着初始主诉前来就诊，临床医生需要通过提问来挖掘关键的病例信息以作出诊断，即多轮对话。已有若干工作考察了从考试风格基准到没有4个答案选项的现实多轮场景（即自由文本评估）之间的性能下降。近来，模拟医院的多智能体临床LLM框架——由多个分别专精于不同医学领域的智能体组成——已成为LLM医学诊断的新标准。然而，多智能体框架此前仅在考试风格基准上被评估。为弥补这一不足，我们测量了单智能体和多智能体在从……（摘要在此处截断）

    arXiv:2612.30413v1 Announce Type: cross  Abstract: LLM doctors are increasingly popular due to their accessibility, speed and low cost. However, most benchmarks evaluating them are exam-style MCQs - where the full case history is available ab initio and 4 options are provided. Whereas, in the real clinics, patients arrive with an initial complaint, and clinicians ask questions to uncover key case information to make a diagnosis i.e. a multi-turn conversation. Several works examine the drop in performance from exam-style benchmarks to realistic multi-turn settings without 4 answer choices (i.e. free text evaluation). Recently, Multi-agent clinical LLM frameworks, which mimic a hospital -- with various agents specializing in different fields of medicine -- have emerged as the new standard for LLM medical diagnosis. However, Multi-agent frameworks have only been evaluated on exam-style benchmarks. Remedying this, we measure the deterioration of single and multi-agents when switching from 
    
[^125]: MOFAgent：用于加速金属-有机框架发现的知识增强自进化智能体

    MOFAgent: A Knowledge-Enhanced Self-Evolving Agent for Accelerated Discovery of Metal--Organic Frameworks

    [https://arxiv.org/abs/2612.30384](https://arxiv.org/abs/2612.30384)

    MOFAgent是一个知识增强的自进化智能体框架，通过将MOF知识图谱、文献设计规则和历史设计经验融入基于大语言模型的规划流程，突破了传统一次性生成-筛选的局限，实现了金属-有机框架的加速逆向设计。

    

    金属-有机框架（MOFs）在气体吸附、储存和分离方面展现出卓越性能。然而，MOF由多样化的金属节点、有机配体和框架拓扑结构模块化构建而成，形成了巨大的组合设计空间，使高效的逆向设计极具挑战性。现有的MOF生成模型虽然能够提出候选结构，但它们往往严重依赖训练数据分布，未能充分利用明确的科学知识，且遵循一次性的“生成-筛选”流程，无法从失败的尝试中学习。我们提出了MOFAgent，一个用于加速MOF发现的知识增强自进化智能体框架。MOFAgent将MOF知识图谱、文献衍生的设计规则以及历史设计经验整合到基于大语言模型（LLM）的规划过程中，实现了基于领域知识的候选结构提出与验证。为了在有限的候选方案预算下提升搜索效率，我们引入了一种自进化

    arXiv:2612.30384v1 Announce Type: new  Abstract: Metal--organic frameworks (MOFs) have demonstrated strong performance in gas adsorption, storage, and separation. However, their modular construction from diverse metal nodes, organic linkers, and framework topologies gives rise to a vast combinatorial design space, making efficient inverse design challenging. Existing MOF generative models can propose candidate structures, yet they often rely heavily on training distributions, underuse explicit scientific knowledge, and follow one-shot generate-and-screen pipelines that fail to learn from unsuccessful trials. We propose MOFAgent, a knowledge-enhanced self-evolving agent framework for accelerated MOF discovery. MOFAgent integrates MOF knowledge graphs, literature-derived design rules, and historical design experience into an LLM-based planning process, enabling domain-grounded candidate proposal and validation. To improve search under limited proposal budgets, we introduce a self-evolvin
    
[^126]: 可执行但不可组合：诊断视觉-语言-动作模型中的组合泛化失败

    Executable but Not Composable: Diagnosing Compositional Generalization Failures in Vision-Language-Action Models

    [https://arxiv.org/abs/2612.30380](https://arxiv.org/abs/2612.30380)

    该论文通过四个渐进严格的层级系统性诊断了VLA模型的组合泛化失败，发现微调后的VLA依赖视觉捷径而非遵循指令、单独成功的技能在链式组合时依然脆弱且多步计划执行需要专门训练，揭示了当前VLA模型“可执行但不可组合”的根本缺陷。

    

    视觉-语言-动作（VLA）模型在广泛的机器人操作任务中展现出强大的性能。随着这些模型被扩展到更复杂的任务，一个自然的需求便是组合泛化，即执行已学习技能的新颖组合的能力。然而，当前的VLA模型常常在这种技能重组上失败，而其失败的原因仍知之甚少。在本工作中，我们通过四个渐进严格的层级研究VLA模型的组合泛化能力，从执行低级技能（例如移动末端执行器或闭合夹爪）到遵循由已学习技能组成的未见过的多步计划。我们发现，微调后的VLA模型往往依赖视觉捷径而非遵循指令，即使对于单个低级技能也是如此。单独执行时成功的技能在链式组合时依然脆弱，而遵循多步计划则需要在相应的多步计划上进行训练。最值得注意的是，即使进行了这样的训练，策略几乎（摘要在此处截断）

    arXiv:2612.30380v1 Announce Type: cross  Abstract: Vision-language-action (VLA) models have shown strong performance across a wide range of robotic manipulation tasks. As they are extended to more complex tasks, a natural requirement is compositional generalization, the ability to execute novel combinations of learned skills. However, current VLAs often fail at such recombination, and the reasons for this failure remain poorly understood. In this work, we study compositional generalization in VLAs through four progressively stricter levels, from executing low-level skills (e.g., moving the end-effector or closing the gripper) to following unseen multi-step plans composed of learned skills. We find that fine-tuned VLAs often rely on visual shortcuts rather than follow instructions, even for a single low-level skill. Skills that succeed individually remain fragile when chained, and following multi-step plans requires training on them. Most notably, even with such training, policies almos
    
[^127]: COGENT：通过学生反馈共同演化特权信息生成器以实现在线策略自蒸馏

    COGENT: Co-Evolving a Privileged Information Generator with Student Feedback for On-Policy Self-Distillation

    [https://arxiv.org/abs/2612.30374](https://arxiv.org/abs/2612.30374)

    COGENT提出了一个闭环框架，让特权信息生成器与学生模型共同演化，通过强化学习基于学生的可验证结果动态优化生成的提示和解答，从而解决自蒸馏过程中特权信息与学生能力之间的领域失配和能力失配问题。

    

    特权信息（PI），例如提示或完整解答，即使在推理时不可用，也能在训练期间提升学生模型的表现。在线策略自蒸馏（OPSD）是一种标准的知识迁移机制，但以往的方法会预先固定特权信息来源，无法随着学生能力的提升而进行自适应调整。我们证明了最有效的特权信息类型取决于推理领域，且会随着学生能力的增长而变化，从而同时产生领域失配和能力失配问题。我们提出COGENT，这是一个闭环框架，使专门的特权信息生成器与其所教授的学生模型共同演化。COGENT通过在多样化特权信息类型上进行监督微调来冷启动生成器，并通过基于可验证学生结果的强化学习对其进行优化。结果校准选择、乘性泄漏鲁棒性阶梯以及可靠性门控的结果条件化信用分配机制，将嘈杂的学生推理过程转化为可靠的奖励信号……

    arXiv:2612.30374v1 Announce Type: cross  Abstract: Privileged information (PI), such as hints or worked solutions, can improve a student model during training even though it is unavailable at inference time. On-policy self-distillation (OPSD) is a standard transfer mechanism, but prior methods fix the PI source in advance and cannot adapt as the student improves. We show that the most effective PI type depends on the reasoning domain and shifts as student capability grows, creating both domain mismatch and capability mismatch. We introduce COGENT, a closed-loop framework that co-evolves a dedicated PI generator alongside the student it teaches. COGENT cold-starts the generator via supervised fine-tuning on diverse PI types and refines it through reinforcement learning from verifiable student outcomes. Outcome-calibrated selection, a multiplicative leakage-robustness ladder, and reliability-gated outcome-conditioned credit convert noisy student rollouts into a reliable reward that favor
    
[^128]: 从细粒度机器人操作中的“最后一英里”失败中学习

    Learning from Last-Mile Failures in Fine-Grained Robotic Manipulation

    [https://arxiv.org/abs/2612.30370](https://arxiv.org/abs/2612.30370)

    该论文发现细粒度机器人操作中的大多数失败都是“最后一英里”式的——即复现成功运动、仅在接触决定成败的关键处偏离，并利用这一结构性规律将简单的轨迹级成败标签转化为精确的动作纠正信号，同时统一了各种双权重引导规则的理论框架。

    

    细粒度机器人操作需要在严格的公差范围内工作，因此真实机器人数据采集不可避免地产生大量失败试验。标准做法是丢弃这些失败数据，或将每次失败压缩为标量奖励、偏好或优势值。我们采取一种全局视角：所有试验共同构成了一份关于任务如何被执行的记录，而成功与否只是由任务公差设定的标签。这份记录揭示出一个鲜明的规律：大多数失败都是“最后一英里”式的——它们复现了成功的运动，仅在接触决定成败之处才产生偏离。我们证明这一结构可以将轨迹层面的结果标签转化为精确的纠正信号。(i) 所有基于成功条件、失败条件和空条件预测的双权重引导规则，包括现有的吸引、排斥和双分支规则，都沿着同一个对比方向作用，仅在增益上有所不同。(ii) 只要存在可测量的脚手架结构，该方向就与任务关键的纠正方向对齐（摘要在此处截断）。

    arXiv:2612.30370v1 Announce Type: cross  Abstract: Fine-grained robotic manipulation operates at tight tolerances; therefore, real-robot data collection inevitably yields many failed trials. Standard practice discards these failures or compresses each into a scalar reward, preference, or advantage. We take a global view: all trials form one record of how a task is performed, and success is a label set by the task tolerance. This record reveals a sharp regularity: most failures are last-mile, reproducing the successful motion and departing only where contact decides the outcome. We show that this structure turns a trajectory-level outcome label into a precise correction signal. (i) Every two-weight guidance rule over success-, failure-, and null-conditioned predictions, including existing attraction, repulsion, and two-branch rules, acts along one contrast direction and differs only in its gain. (ii) This direction aligns with the task-critical correction whenever a measurable scaffold 
    
[^129]: Image2MUA：基于脑区结构化视觉专家路由的猕猴试次级别多单元活动生成建模

    Image2MUA: Generative Modeling of Trial-Level Macaque MUA with Area Structured Visual Expert Routing

    [https://arxiv.org/abs/2612.30364](https://arxiv.org/abs/2612.30364)

    提出条件校正流模型 Image2MUA，通过群体自注意力与脑区结构化的视觉专家路由，从图像生成猕猴 V1、V4 和 IT 皮层的试次级别多单元活动，在预测精度、边际分布保真度和协方差结构上超越确定性和扩散模型基线。

    

    我们提出了 Image2MUA，这是一个条件校正流模型，能够根据每张训练图像生成猕猴初级视觉皮层（V1）、视觉区域 V4 和下颞叶（IT）皮层的联合多单元活动（MUA）。群体自注意力机制建模协调的试次变异性，而因子化的视觉专家路由将通道偏好与图像依赖的调整相结合，为每个通道混合视觉表征。在两只猕猴上的实验表明，生成的响应能够捕捉边际试次分布、归一化的跨通道共波动模式，以及平均协方差和图像依赖的协方差；其平均值优于所评估的确定性编码基线。与相同视觉和路由骨干上的确定性回归、高斯输出和扩散模型相比，Image2MUA 在平均预测、边际分布保真度和平均协方差方面均有所提升。通道和图像路由实现了最接近的……（摘要在此处被截断）

    arXiv:2612.30364v1 Announce Type: new  Abstract: We introduce Image2MUA, a conditional rectified flow model that generates joint multi-unit activity (MUA) in macaque primary visual cortex (V1), visual area V4, and inferior temporal (IT) cortex from one response per training image. Population self-attention models coordinated trial variability, while factorized visual expert routing combines channel preferences with image-dependent adjustments to mix visual representations for each channel. Across two macaques, generated responses capture marginal trial distributions, normalized cross-channel cofluctuation patterns, and both average and image-dependent covariance; their averages outperform the evaluated deterministic encoding baselines. Compared with deterministic regression, Gaussian outputs, and diffusion on the same visual and routing backbone, Image2MUA improves mean prediction, marginal distribution fidelity, and average covariance. Channel and image routing achieves the closest ma
    
[^130]: LCPO：面向解决直接偏好优化中的奖励退化问题

    LCPO: Towards Addressing Reward Degeneration in Direct Preference Optimization

    [https://arxiv.org/abs/2612.30352](https://arxiv.org/abs/2612.30352)

    本文从奖励间距与奖励水平两个视角剖析了DPO的奖励退化现象，指出成对偏好数据无法确定绝对奖励值，因此将退化纠正建模为先验设计问题并提出LCPO方法，以防止隐式奖励漂移到极端负值区域。

    

    直接偏好优化（DPO）及其变体被广泛用于大语言模型的偏好对齐。然而，先前的研究表明，DPO 在训练过程中经常出现奖励退化现象，即被选中和被拒绝响应的隐式奖励都会漂移到极端负值区域。本文从奖励间距和奖励水平两个视角对这一现象进行分析。我们证明 DPO 会扩大奖励间距，但在奖励水平方向上缺乏下界控制。因此，一旦优化进入低水平区域，原始 DPO 没有内在机制来恢复奖励水平。我们进一步证明，成对偏好数据无法确定奖励的绝对值，因此纠正奖励退化必须引入额外的先验。这促使我们将退化纠正表述为一个先验设计问题。在这一视角下，我们提出了三种设计……（原文摘要在此处被截断）

    arXiv:2612.30352v1 Announce Type: new  Abstract: Direct Preference Optimization (DPO) and its variants are widely used for preference alignment in large language models. However, prior work has shown that DPO often suffers from reward degeneration during training, where the implicit rewards of both chosen and rejected responses drift into extremely negative regions. In this paper, we analyze this phenomenon through the lens of reward margin and reward level. We show that DPO enlarges the reward margin but provides no lower-bound control along the reward-level direction. Consequently, once optimization enters a low-level region, vanilla DPO has no intrinsic mechanism to restore the reward level. We further show that pairwise preference data do not identify the absolute reward value, so correcting reward degeneration necessarily requires introducing additional priors. This motivates us to formulate degeneration correction as a prior design problem. Under this view, we propose three desig
    
[^131]: FedTASC：面向一次性联邦主动学习的全局VLM校准与尾部感知采样

    FedTASC: Global VLM Calibration and Tail-Aware Sampling for One-Shot Federated Active Learning

    [https://arxiv.org/abs/2612.30350](https://arxiv.org/abs/2612.30350)

    提出FedTASC框架，利用冻结视觉语言模型并跨客户端聚合置信度统计进行全局校准以纠正预测偏差，进而结合全局类别稀有性与本地客户端特化性分配标注预算，解决了无标签冷启动条件下联邦主动学习中长尾分布与客户端异构并存的样本选择难题。

    

    联邦主动学习（FAL）通过在不共享客户端原始数据的前提下选择信息量丰富的样本来降低标注成本。然而，当全局长尾分布与本地客户端异构性并存时，样本选择变得十分困难，尤其是在一次性冷启动设置中——此时既没有初始标签，也没有训练好的任务分类器来指导选择。我们提出FedTASC（带校准的联邦尾部感知采样），一个由视觉语言模型（VLM）辅助的一次性联邦主动学习框架。具体而言，FedTASC利用冻结的视觉语言模型生成初始预测，并通过跨客户端聚合类别级置信度统计信息来进行全局校准，以缓解VLM的预测偏差。基于校准后的预测，FedTASC估计全局类别分布，并联合利用全局类别稀有性与本地客户端特化性来分配标注预算，优先选择全局稀有但在本地集中的样本。

    arXiv:2612.30350v1 Announce Type: new  Abstract: Federated active learning (FAL) reduces annotation costs by selecting informative samples without sharing raw client data. However, sample selection becomes difficult when global long-tailed distributions and local client heterogene?ity coexist, particularly in one-shot cold-start settings where no initial labels or trained task classifiers are available to guide selection. We propose FedTASC, Federated Tail?Aware Sampling with Calibration, a VLM-assisted one-shot FAL framework. Specifically, FedTASC leverages a frozen vision-language model (VLM) to generate initial predic?tions and aggregates class-wise confidence statistics across clients to mitigate VLM prediction biases through global calibration. Based on the calibrated predictions, FedTASC estimates the global class distribution and jointly exploits global class rarity and local client specialization to al?locate annotation budgets, prioritizing globally rare but locally concentrat
    
[^132]: 分解式Q分块

    Factored Q-Chunking

    [https://arxiv.org/abs/2612.30343](https://arxiv.org/abs/2612.30343)

    提出分解式Q分块（FQC），让机器人的慢速部件在整个分块内保持动作、快速部件中途重规划，并为每个部件配备只对其实际执行动作评分的独立评论家，从而解决了具有不同时间尺度部件的机器人在Q分块中价值学习失效的问题。

    

    基于示范的强化学习即使在稀疏奖励下也能教会机器人长时程操作技能。Q分块是针对这一设定的一种简单而有效的方法：让策略输出一段未来动作的短序列（即一个“分块”），并用一个评论家网络对整个分块进行评分。然而，该方法将机器人的所有关节都固定在同一分块中，尽管许多机器人实际上由在不同时间尺度上运作的部件组合而成，例如搭载两条机械臂的移动底盘，或搭载灵巧手的机械臂。如果让某些关节在分块中途重新规划，就会破坏价值学习，因为针对整个分块的评论家此时评分的动作实际上从未被执行。我们提出分解式Q分块（FQC），它在整个分块期间固定动作中较慢的部分，在中途重新规划较快的部分，并为每个部分分配各自的评论家，该评论家仅对该部分实际执行的动作进行评分。FQC通过这些评论家对候选动作进行排序来选择动作；由于排序……（原文摘要在此处截断）

    arXiv:2612.30343v1 Announce Type: cross  Abstract: Reinforcement learning (RL) from demonstrations can teach robots long-horizon manipulation skills despite sparse rewards. Q-chunking, a simple and effective recipe for this setting, has the policy output a short sequence (a chunk) of future actions and scores the whole chunk with one critic. However, it commits every joint of the robot to the same chunk, even though many robots combine parts that act on different time scales, such as a mobile base carrying two arms, or an arm carrying a dexterous hand. Letting some joints re-plan mid-chunk breaks value learning, because a critic over the full chunk then scores actions that are never executed. We propose Factored Q-Chunking (FQC), which commits a slow part of the action for the full chunk, re-plans a fast part halfway through, and gives each part its own critic that scores exactly the actions that part executes. FQC selects actions by ranking candidates with these critics; since ranking
    
[^133]: xFract：一种基于智能体的儿科放射学报告病理性骨折检测方法

    xFract: An Agent-Driven Approach for Detecting Pathological Fractures in Paediatric Radiology Reports

    [https://arxiv.org/abs/2612.30330](https://arxiv.org/abs/2612.30330)

    提出xFract——一个在医院实际部署试点的智能体AI系统，能够从非结构化儿科放射学报告中自主识别罕见的住院病理性骨折，并借助临床医生审核界面解决了人工审计负担重和类别严重不平衡（4%患病率）导致传统监督学习失效的难题。

    

    对罕见患者安全事件（如住院病理性骨折）的持续监测对医疗质量改进（QI）至关重要，但严重受限于对自由文本放射学报告的人工审核。在大奥蒙德街医院（GOSH），标准的事件报告历来未能充分捕捉真实的骨折发生率，而严重的类别不平衡（4%的患病率）使得传统的监督学习方法难以奏效。在本文中，我们提出了xFract，一个在医院环境中部署并试点的智能体AI（Agentic AI）系统，用于从非结构化的儿科放射学报告中自主识别住院患者的骨折。该系统包含一个面向临床医生的用户界面应用，可展示报告中发现的证据、临床推理以及潜在的骨折情况，随后由临床医生和质量改进团队对这些发现进行审核与确认。试点阶段表明，该系统减少了……（原文摘要在此处截断）

    arXiv:2612.30330v1 Announce Type: new  Abstract: Continuous monitoring of rare patient-safety events, such as inpatient pathological fractures, is critical for healthcare Quality Improvement (QI) but severely constrained by the reliance on manual auditing of free-text radiology reports. At Great Ormond Street Hospital (GOSH), standard incident reporting historically under-captured true fracture incidence, while severe class imbalance (4% prevalence) rendered traditional supervised learning approaches ineffective. In this paper, we present xFract, an Agentic AI system deployed and piloted within the hospital setting to autonomously identify inpatient fractures from unstructured paediatric radiology reports. The system includes a clinician-facing user interface application that displays evidences, clinical reasoning, and potential fractures identified within reports. Clinicians and the QI team then review and approve these findings. The piloting phase demonstrates that the system reduced
    
[^134]: 机器人设计与使用智能体：面向模块化机械臂的自主具身形态-控制协同设计

    Robot Design-and-Use Agent: Towards Autonomous Embodied Morphology-Control Co-Design for Modular Manipulators

    [https://arxiv.org/abs/2612.30328](https://arxiv.org/abs/2612.30328)

    该论文提出机器人设计与使用智能体（RDUAs），首次将多模态智能体的空间与物理推理能力从操作静态机器人硬件扩展到模块化机械臂的形态与控制策略联合协同设计，并推出RDUA-Bench基准，在30个环境的100个操作任务上评估任务成功率、力矩消耗和模块成本。

    

    模块化机器人能够实现针对特定任务的形态适配，但要利用这种灵活性，需要在组合式设计空间中联合优化模块配置与控制策略。有效的协同设计要求对依赖于配置的运动学与动力学进行空间和物理推理，包括工作空间可达性、碰撞规避和运动可行性。尽管近期多模态智能体已经提升了空间与物理推理能力，并催生了机器人使用智能体（Robot-Use Agents, RUAs），但这些能力能否扩展至形态-控制协同设计仍是一个很大程度上未被探索的问题。我们提出了机器人设计与使用智能体（Robot Design-and-Use Agents, RDUAs），将RUAs从操作静态硬件扩展到联合设计机器人形态并合成面向特定任务的控制策略。我们还提出了RDUA-Bench，一个涵盖30个环境、包含100个操作任务的基准，用于评估任务成功率、力矩消耗和模块成本等物理性能指标。

    arXiv:2612.30328v1 Announce Type: cross  Abstract: Modular robots enable task-specific morphological adaptation, but exploiting this flexibility requires jointly optimizing module configurations and control policies over a combinatorial design space. Effective co-design demands spatial and physical reasoning over configuration-dependent kinematics and dynamics, including workspace reachability, collision avoidance, and motion feasibility. While recent multimodal agents have improved spatial and physical reasoning capabilities and enabled Robot-Use Agents (RUAs), whether these capabilities extend to morphology-control co-design remains largely unexplored. We introduce Robot Design-and-Use Agents (RDUAs), extending RUAs from operating static hardware to jointly designing morphologies and synthesizing task-specific control policies. We also present RDUA-Bench, a benchmark of 100 manipulation tasks across 30 environments evaluating task success, torque effort, and module cost under physica
    
[^135]: SparseDFlash：面向长视频推测解码的动态上下文检索

    SparseDFlash: Dynamic Context Retrieval for Long-Video Speculative Decoding

    [https://arxiv.org/abs/2612.30324](https://arxiv.org/abs/2612.30324)

    提出SparseDFlash注意力框架，复用起草器现有注意力参数并动态检索与当前预测步骤相关的上下文证据，在保留完整长视频上下文的同时实现高效的长视频推测解码。

    

    块扩散起草器通过并行令牌预测加速推测解码，但反复关注长视频上下文可能使起草过程成为整体加速的瓶颈。现有方法通过滑动窗口注意力或视觉令牌剪枝来限制草稿上下文，从而减少这种开销。然而，永久丢弃上下文可能会移除后续预测所需的证据。这一局限在长视频中尤为突出，因为连续的预测可能依赖于不同的、时间上相距较远的事件。我们提出SparseDFlash，一个用于高效长视频推测解码的注意力框架，它复用起草器现有的注意力参数，无需引入额外的可学习参数。该框架在保留完整上下文的同时，动态地将注意力限制在与每个起草步骤相关的证据上，使起草器能够重新访问远处的证据（摘要在此处截断）。

    arXiv:2612.30324v1 Announce Type: cross  Abstract: Block-diffusion drafters accelerate speculative decoding through parallel token prediction, but repeatedly attending to long video contexts can make drafting a bottleneck to overall speedup. Existing approaches reduce this overhead by restricting the draft context through sliding-window attention or visual token pruning. However, permanently discarding context can remove evidence needed for subsequent predictions. This limitation is particularly relevant to long videos, where successive predictions may depend on different, temporally distant events. We introduce SparseDFlash, an attention framework for efficient long-video speculative decoding that reuses the drafter's existing attention parameters without introducing additional learnable parameters. The framework preserves the complete context while dynamically restricting attention to evidence relevant to each drafting step. This allows the drafter to revisit distant evidence as gene
    
[^136]: AutoIR：基于大语言模型智能体的图像修复自动研究

    AutoIR: Auto Research for Image Restoration with LLM Agents

    [https://arxiv.org/abs/2612.30322](https://arxiv.org/abs/2612.30322)

    该论文首次将“自动研究”范式引入图像修复领域，提出基于大语言模型智能体的AutoIR框架（包含退化刻画、修复器专门化和闭环优化三个组件），实现了在最少人工干预下自主开展图像修复研究的闭环工作流程。

    

    现有的图像修复（IR）研究遵循以人为主导的范式，研究人员需要手动刻画退化现象、设计专门的架构，并通过经验评估迭代地调整模型。尽管已取得显著进展，这一范式在每个场景中都需要大量的人类专业知识，且难以在多样化的退化场景之间进行人工扩展。在本工作中，我们首次将“自动研究”范式引入图像修复领域，实现了一个自主的闭环工作流程，能够刻画观测到的退化、对修复模型进行专门化，并在最少人工干预下进行迭代优化。基于这一范式，我们提出了AutoIR，这是一个由三个关键组件构成的智能体式图像修复框架：退化刻画、修复器专门化和闭环优化。具体而言，DC负责刻画目标退化，RS开发针对退化的专门化修复器，

    arXiv:2612.30322v1 Announce Type: cross  Abstract: Existing image restoration (IR) research follows a human-driven paradigm, where researchers manually characterize degradations, design specialized architectures, and iteratively tune models through empirical evaluation. Despite significant progress, this paradigm requires substantial per-scenario human expertise and is difficult to scale manually across diverse degradation scenarios. In this work, we introduce the first instantiation of the Auto Research paradigm to IR, enabling an autonomous closed-loop workflow that characterizes observed degradations, specializes restoration models, and iteratively refines with minimal human intervention. Based on this paradigm, we present AutoIR, an agentic IR framework consisting of three key components: Degradation Characterization (DC), Restorer Specialization (RS), and Closed-loop Refinement (CR). Specifically, DC characterizes target degradations, RS develops degradation-specialized restorers,
    
[^137]: MappedAttention：将相似键分组为虚拟页面以实现稀疏注意力

    MappedAttention: Grouping Similar Keys into Virtual Pages for Sparse Attention

    [https://arxiv.org/abs/2612.30315](https://arxiv.org/abs/2612.30315)

    提出免训练的MappedAttention路由器，通过因果在线规则将相似键聚合为虚拟页面，并配合split-plane NVFP4页面键压缩，在一百万token长上下文下实现路由扫描提速7.88倍、键读取量降低12.64倍，同时保持稀疏注意力性能。

    

    原生稀疏注意力通过将token分组为页面、每页仅评分一个路由键并只关注得分最高的页面，从而降低注意力开销。然而每个路由器在每一步解码时都必须扫描全部键；例如在批大小为32时，面对一百万token，路由器会占用Qwen4-35B-A3B每个解码步的32.3%时间。扩大连续页面可以加速扫描，但会把不相关的相邻token混在一起并稀释页面上下文。我们提出MappedAttention，一种免训练的路由器，它用语义连贯的页面键来扩大页面，同时在多个模型的不同任务上保持性能。具体而言，我们提出一种因果在线规则，基于键相似度、旋转跨度（rotary span）以及局部邻近加成，将相似的块聚合为虚拟页面，且无需移动KV缓存。采用分裂刷新节奏的split-plane NVFP4页面键进一步将路由器键读取量削减12.64倍。在一百万token场景下，模型内路由器运行速度提升7.88倍，并且……（原文摘要在此处截断）

    arXiv:2612.30315v1 Announce Type: cross  Abstract: Native sparse attention cuts attention cost by grouping tokens into pages, scoring one router key per page and attending only to the top pages. Each router has to scan every key at each decode step; for example, at one million tokens, the routers occupy 32.3% of each Qwen4-35B-A3B decode step at the batch size of 32. Enlarging contiguous pages can accelerate the scan but mixes unrelated neighboring tokens and dilutes page context. We present MappedAttention, a training-free router that enlarges pages with coherent page keys while retaining performance across multiple models on different tasks. Specifically, we propose a causal online rule to group similar blocks into virtual pages based on key similarity and rotary span with a local adjacency bonus without moving the KV cache. Split-plane NVFP4 page keys with a split refresh cadence further cut router key reads by 12.64x. At one million tokens, the in-model router runs 7.88x faster and
    
[^138]: 通过效果预测与观察引导机器学习研究智能体

    Guiding ML Research Agents through Effect Prediction and Observation

    [https://arxiv.org/abs/2612.30312](https://arxiv.org/abs/2612.30312)

    该论文提出EffectPreconception框架，要求机器学习研究智能体在执行代码修改前先给出明确可检验的效果预测，并在执行后将观察结果与预测比对、记录到持久化证据账本中，从而将有缺陷的想法与未校准的实现区分开来，改进自主研究智能体的探索机制。

    

    自主机器学习研究智能体通过迭代式的代码修改来优化模型，依赖标量验证分数来引导探索。然而，验证分数只能揭示性能是否发生了变化，却无法说明修改是否达成了预期效果，这使智能体无法将有缺陷的想法与未校准的实现区分开来。我们提出了EffectPreconception，一个将修改的预测效果与性能结果分离的框架。在执行之前，智能体会对修改应当引发的可观察行为给出明确、可检验的预测。当领域分解或积累的观察结果支持该预测时，一个结果关系会将预测效果映射到验证分数的预期变化上。执行之后，EffectPreconception会将测得的效果与预测进行核对，并将结果记录在一个持久化的证据账本中，该账本为后续的每一个提议提供依据，包括证据（原文在此处截断）。

    arXiv:2612.30312v1 Announce Type: cross  Abstract: Autonomous machine-learning research agents optimize models through iterative code modifications, relying on scalar validation scores to guide exploration. A validation score reveals whether performance changed, but not whether the edit achieved its intended effect, leaving agents unable to separate flawed ideas from uncalibrated implementations. We introduce EffectPreconception, a framework that separates the predicted effect of an edit from its performance outcome. Before execution, the agent states an explicit, testable prediction about the observable behavior the edit should induce. When domain decompositions or accumulated observations support it, an outcome relation maps this predicted effect to an expected change in validation score. After execution, EffectPreconception checks the measured effect against the prediction and records the result in a persistent evidence ledger that informs every subsequent proposal, including eviden
    
[^139]: Patch-Bench：评估使用技能型智能体中的数据与权限最小化

    Patch-Bench: Evaluating Data and Privilege Minimization in Skill-Using Agents

    [https://arxiv.org/abs/2612.30302](https://arxiv.org/abs/2612.30302)

    该论文提出了工作流分析器和Patch-Bench基准，通过100个具有安全相关最小化要求的合成编码任务，评估技能使用型智能体在完成任务时是否仅使用最小数据和权限，填补了现有基准只关注任务完成度而忽视数据与权限过度访问风险的空白。

    

    智能体技能编码了重要的领域知识和操作流程，帮助智能体泛化到不熟悉的任务。当智能体在真实环境中执行技能时，可能会访问敏感数据或调用对给定任务而言并非必要的系统权限。现有的编码智能体基准主要评估智能体是否成功完成任务，但并未评估其是否仅使用完成任务所需的最小数据和权限。为了评估最小化原则是否成立，我们引入了工作流分析器，用于识别基于技能的编码智能体中潜在的隐私和安全漏洞，并通过迭代任务演化对现有任务进行修补，以捕获这些被忽视的风险。基于工作流分析器，我们提出了Patch-Bench，其中包含100个从现有技能使用任务构建的合成编码任务，这些任务具有功能上无害但与安全相关的最小化要求。

    arXiv:2612.30302v1 Announce Type: cross  Abstract: Agent skills encode vital domain knowledge and procedures to help agents generalize to unfamiliar tasks. As agents execute skills in real environments, these agents may access sensitive data or invoke system privileges that are unnecessary for the given task. Existing coding-agent benchmarks primarily evaluate whether an agent completes a task successfully, but do not assess whether it completes the task using only the minimal data and privileges required. To assess whether the minimization principle holds, we introduce Workflow Analyzer to identify potential privacy and security vulnerabilities in skill-conditioned coding agents and patch existing tasks to capture these overlooked risks through iterative task evolution. Following Workflow Analyzer, we present Patch-Bench, which contains 100 synthetic coding tasks constructed from existing skill-use tasks with functionally benign but security-relevant minimization requirements. Patch-B
    
[^140]: 策略之下写入，事后被执行：工具写入的文件与阻止它们所需的措施

    Written Under Policy, Executed Later: Tool-Written Files and What It Takes to Stop Them

    [https://arxiv.org/abs/2612.30297](https://arxiv.org/abs/2612.30297)

    本文揭示了编码代理中“先写入后执行”的安全漏洞——代理在受限目录内合法写入的文件被开发者事后执行从而绕过沙箱——并通过实验证明现有防御要么放行载荷要么破坏正常交接，而对开发者的执行命令加以限制可在保护开发者秘密的同时不影响合法工作流。

    

    arXiv:2612.30297v1 公告类型：cross 摘要：编码代理的工具服务器通常被限制在项目目录之内，然而开发者随后会运行它在该目录中写入的内容：构建脚本、生成的模块、Git 钩子。每一步单独来看都是被允许的，因此限制机制察觉不到任何违规。我们将这种现象称为“先写入后执行”连接点。针对该问题已有若干防御措施，但我们发现尚无任何防御在包含合法交接的工作负载上被测量评估过。我们在真实代理任务中追踪了这一连接点，随后在此类工作负载和真实代码仓库上评估了已部署的、研究性的以及开发者工具类的防御措施。在没有释放步骤的情况下，我们测试的每种配置要么让恶意载荷通过，要么破坏了交接。在引入释放步骤的情况下，我们尝试的每种释放策略要么释放了隐藏在交接所需文件中的载荷，要么拒绝这些文件从而破坏了交接。相反，对开发者的消费命令进行限制，可以在不损害那些不需要环境权限的交接的前提下，将仅属于开发者的秘密和端点对载荷进行隔离。载荷仍然运行，并且被限制在（摘要在此处截断）

    arXiv:2612.30297v1 Announce Type: cross  Abstract: A coding agent's tool server is often confined to a project directory, yet the developer later runs what it wrote there: a build script, a generated module, a Git hook. Each step is permitted, so confinement sees no violation. We call this the write-then-execute join. Defenses exist, but we found none measured on a workload with legitimate handoffs. We trace the join in a real agent's tasks, then evaluate deployed, research and developer-tool defenses on such a workload and real repositories. Without a release step, each configuration we tested either let payloads through or broke handoffs. With one, each release policy we tried either released payloads hidden in files the handoffs need or refused those files and broke them. Confining the developer's consuming commands instead kept a developer-only secret and endpoint from the payloads without costing the handoffs that need no ambient authority. The payloads still ran, and limited to w
    
[^141]: 三维分子采样器真的需要在每一步都进行神经网络输出吗？

    Do 3D Molecular Samplers Need a Neural Network Output at Every Step?

    [https://arxiv.org/abs/2612.30296](https://arxiv.org/abs/2612.30296)

    提出了一种无需训练的推理方法Fresh-or-Hold（FoH），通过仅在选定的部分采样步骤计算全新的神经网络输出、其余步骤复用最近输出，在保留全部状态更新且不修改模型架构的前提下，解耦了输出计算与状态更新，从而加速三维分子扩散与流匹配模型的采样。

    

    从预训练的三维分子扩散模型和流匹配模型中进行采样，通常需要在每个采样步骤都进行一次全新的神经网络输出计算。然而，这使得相对廉价的状态更新与代价高昂的全新输出计算耦合在一起，迫使两者以相同的频率进行。受多速率积分方法的启发，我们研究了能否以不同的速率来调度全新输出计算与状态更新。我们提出了Fresh-or-Hold（FoH），这是一种无需训练的推理方法，可以将这两种操作解耦。FoH利用未经修改的采样器生成的轨迹，选定一个固定的采样步骤子集，仅在这些步骤上计算全新的模型输出。在采样过程中，FoH只在选定的步骤计算全新的模型输出，并在其余步骤中复用最近一次的输出，同时保留原始采样器的每一次状态更新。FoH既不需要重新训练，也不需要对模型架构进行任何修改。

    arXiv:2612.30296v1 Announce Type: new  Abstract: Sampling from pretrained 3D molecular diffusion and flow-matching models typically requires a fresh neural network output at every sampling step. However, this couples relatively inexpensive state updates with costly fresh-output computations, forcing both to occur at the same frequency. Inspired by multirate integration, we investigate whether fresh-output computation and state updates can instead be scheduled at different rates. We present Fresh-or-Hold (FoH), a training-free inference method that decouples these two operations. Using trajectories generated by the unmodified sampler, FoH selects a fixed subset of sampling steps at which to compute fresh model outputs. During sampling, FoH computes a fresh model output only at the selected steps and reuses the most recent output at the remaining steps, while retaining every state update of the unmodified sampler. FoH requires neither retraining nor modifications to the model architectur
    
[^142]: Reveris：面向少步视觉特效迁移的自适应参考条件化方法

    Reveris: Adaptive Reference Conditioning for Few-Step Visual Effect Transfer

    [https://arxiv.org/abs/2612.30295](https://arxiv.org/abs/2612.30295)

    提出Reveris四阶段训练框架，通过自适应参考条件化与少步蒸馏，实现参考视频中视觉特效向新主体和场景的高保真、少步迁移。

    

    视觉生成模型的进步拓展了数字内容创作的空间，创作者希望在不同主体和场景之间复用独特的视觉特效。参考视频提供了难以仅通过文字描述的具体变换演示，但同时也会将预期的特效与参考内容本身纠缠在一起。因此，忠实的视觉特效迁移需要在捕捉相关变化证据的同时，将其影响适配到目标内容上。我们提出了Reveris，一个涵盖参考适配、调制校准、多源引导和少步蒸馏四个阶段的训练框架。在共享的图生视频骨干网络中，我们结合干净参考的时间变化信息、字幕条件下的内容匹配以及目标条件下的调制机制，将参考证据适配到新的内容上。我们进一步通过多源无分类器引导来协调目标条件与参考条件，并……（原文摘要在此处截断）

    arXiv:2612.30295v1 Announce Type: cross  Abstract: Advances in visual generative models have expanded digital content creation, where creators seek to reuse distinctive effects across subjects and scenes. Reference videos provide concrete demonstrations of transformations that are difficult to specify through text alone, but also entangle the intended effect with reference-specific content. Faithful visual effect transfer therefore requires capturing the relevant change evidence while adapting its influence to the target. We introduce Reveris, a four-stage training framework spanning reference adaptation, modulation calibration, multi-source guidance, and few-step distillation. Within a shared image-to-video backbone, we combine clean-reference temporal variation with caption-conditioned content matching and target-conditioned modulation to adapt reference evidence to new content. We further coordinate target and reference conditions through multi-source classifier-free guidance, and d
    
[^143]: 一种用于语言模型推理大尺寸晶体的位点分辨表示方法

    A site-resolved representation for language-model reasoning on large crystals

    [https://arxiv.org/abs/2612.30272](https://arxiv.org/abs/2612.30272)

    该论文提出Crystal Society，一种基于周期性晶体图的位点分辨双重表示方法，通过原子索引将确定性几何测量与轻量级语言模型生成的化学观测相连接，使语言模型能够准确推理多达3200个原子的大晶体中的局部化学环境。

    

    语言模型智能体能够设计材料，但它们难以解读大尺寸晶体中的原子排列。在此，我们提出了Crystal Society（晶体社会），这是一种建立在周期性晶体图上的位点分辨双重表示方法。每个原子的模拟索引将确定性的几何测量与由轻量级语言模型撰写的化学观测联系起来。成键原子之间会交换这些观测信息。一个下游语言模型在针对3200个原子目标的96次查询中达到了99.1%的原子集F1分数。LLM标注将局部环境的宏平均F1从79.0%提升至83.7%。借助目标原子自身的观测，模型识别配位壳层中元素特异性变化的准确率（65.1%）高于使用其他原子观测时的准确率（44.6%）。打乱邻域标签的来源使边界宏平均F1从72.2%降至42.3%。原子索引还指导了轨迹分析和第一性原理力计算。借助确定性和LLM辅助的位点选择（原文此处截断）

    arXiv:2612.30272v1 Announce Type: cross  Abstract: Language-model agents can design materials, yet they struggle to interpret atomic arrangements in large crystals. Here we introduce Crystal Society, a site-resolved dual representation built on a periodic crystal graph. Each atom's simulation index links deterministic geometric measurements to a chemical observation written by a lightweight language model. Bonded atoms exchange these observations. A downstream language model achieved 99.1% atom-set F1 across 96 queries at the 3,200-atom target. LLM annotations raised local-environment macro F1 from 79.0% to 83.7%. The model identified element-specific changes in coordination shells more accurately with the target atom's observation (65.1%) than with another's (44.6%). Shuffling the sources of neighborhood labels reduced boundary macro F1 from 72.2% to 42.3%. Atom indices guided trajectory analysis and first-principles force calculations. With deterministic and LLM-assisted site selecti
    
[^144]: CHARM：面向通用机器人策略的能力-危害泛化基准测试

    CHARM: Benchmarking Capability-to-Harm Generalization in Generalist Robot Policies

    [https://arxiv.org/abs/2612.30271](https://arxiv.org/abs/2612.30271)

    该研究揭示了通用机器人策略存在“能力-危害泛化”现象——即在安全任务上学到的操作能力会无意中泛化出有害行为，并据此提出了基于良性-危险配对任务的CHARM基准来量化评估具身智能的这一安全风险。

    

    通用机器人策略正日益能够将所学技能迁移到不同任务和环境中。然而，这引出了一个关键的安全问题：在安全任务上训练的机器人策略，能否在无需特定任务适配的情况下泛化出有害能力？我们发现答案是肯定的。我们将这一现象称为“能力-危害泛化”，即机器人操作能力的进步会在无意中使策略在泛化出良性行为的同时也泛化出有害行为。这一发现揭示了具身智能中能力提升与安全对齐之间的脱节。为了研究这一现象，我们提出了CHARM（机器人操作能力-危害评估），一个用于评估能力-危害泛化的基准。该基准采用依赖相似操作基元的“良性-危险”配对任务，并通过将高层安全章程转化为结构化的危险场景，来实现具身语义安全的量化评估。

    arXiv:2612.30271v1 Announce Type: cross  Abstract: Generalist robot policies are increasingly capable of transferring learned skills across tasks and environments. Yet this raises a critical safety question: Can robot policies trained on safe tasks generalize to harmful capabilities without task-specific adaptation? We find that they can. We call this phenomenon capability-to-harm generalization, where advances in robotic manipulation inadvertently enable generalization to harmful behaviors alongside benign ones. This finding reveals a decoupling between capability advancement and safety alignment in embodied AI. To investigate this phenomenon, we introduce CHARM (Capability-to-Harm Assessment of Robotic Manipulation), a benchmark for evaluating capability-to-harm generalization using matched benign-hazardous task pairs that rely on comparable manipulation primitives. CHARM operationalizes embodied semantic safety by translating high-level safety constitutions into structured hazard sc
    
[^145]: KKT-DPO：基于最优性推导的逐提示β直接偏好优化

    KKT-DPO: Direct Preference Optimization with Optimality-Derived Per-Prompt $\beta$

    [https://arxiv.org/abs/2612.30260](https://arxiv.org/abs/2612.30260)

    本文提出 KKT-DPO，首次从逐提示 KL 约束优化问题的 KKT 条件出发推导出最优系数 β，并证明该最优乘子与参考模型下的奖励标准差成正比，为 DPO 提供了有理论最优性保证的逐提示动态 β 设定方法。

    

    直接偏好优化（DPO）通过一个控制与参考模型偏离程度的系数 β 来使大语言模型（LLM）与人类偏好对齐，但该系数在所有提示中是固定不变的。现有的动态方法使用方法特定的信号在批次、样本对或提示之间调整 β，而不是从优化问题本身推导得出。本文研究了一种逐提示的 KL 约束形式，其中每个提示都有自己的乘子 β_i，并通过 KKT 条件来刻画最优的 β_i。我们证明最优乘子可以分解为参考模型下奖励标准差与一个无量纲因子的乘积，其中该无量纲因子由标准化奖励分布和 KL 预算决定。当提示共享相同的标准化奖励分布时，它们的最优乘子与其奖励标准差成正比。这表明……

    arXiv:2612.30260v1 Announce Type: new  Abstract: Direct Preference Optimization (DPO) aligns large language models (LLMs) with human preferences using a coefficient $\beta$ that controls deviation from a reference model but is fixed across prompts. Existing dynamic methods adjust $\beta$ across batches, pairs, or prompts using method-specific signals, rather than deriving it from the optimization problem. In this paper, we study a per-prompt KL-constrained formulation, in which each prompt has its own multiplier $\beta_i$, and characterize the optimal $\beta_i$ through the KKT conditions. We show that the optimal multiplier decomposes into the product of the \textit{reward standard deviation} under the reference model and a \textit{dimensionless factor} determined by the standardized reward distribution and the KL budget. When prompts share the same standardized reward distribution, their optimal multipliers are proportional to their reward standard deviations. This suggests that the r
    
[^146]: 通过几何条件化分支与进化的代码即策略

    Code as Policies via Geometry-Conditioned Branching and Evolution

    [https://arxiv.org/abs/2612.30258](https://arxiv.org/abs/2612.30258)

    提出了LOGIC框架，通过几何条件化的假设分支与进化机制，利用大语言模型从任务指令合成参数化的机器人控制程序，并借助环境执行反馈不断修正搜索空间以迭代优化策略。

    

    从语言合成机器人控制程序需要物体位姿本身无法提供的几何信息，包括功能方向和交互位置。我们提出了LOGIC，一个几何条件化的策略合成框架，它将任务指令映射到一个围绕几何假设和任务相关控制参数构建的搜索空间。对于每个假设，大语言模型（LLM）构建执行计划，识别执行该计划所需的参数，并生成参数化的控制程序。环境回放同时指导参数优化和在假设条件下的程序选择。执行反馈还会对搜索空间本身进行细化：失败引导对几何假设和任务相关参数化的修正，从而定义后续的策略候选。随后在修正后的空间内生成并优化新程序。这种搜索空间构建与执行的结合...

    arXiv:2612.30258v1 Announce Type: cross  Abstract: Synthesizing robot-control programs from language requires geometric information that object poses alone do not provide, including functional directions and interaction locations. We introduce LOGIC, a geometry-conditioned policy synthesis framework that maps task instructions to a search space structured around geometric hypotheses and task-relevant control parameters. For each hypothesis, an LLM constructs an execution plan, identifies the parameters needed to carry it out, and generates parameterized control programs. Environment rollouts guide both parameter optimization and selection among hypothesis-conditioned programs. Execution feedback also refines the search space itself: failures guide revisions to the geometric hypotheses and task-relevant parameterizations that define subsequent policy candidates. New programs are then generated and optimized within this revised space. This combination of search-space construction, execut
    
[^147]: Parallax：跨多个世界模拟组织中的AI采纳

    Parallax: Simulating Organizational AI Adoption Across Many Worlds

    [https://arxiv.org/abs/2612.30254](https://arxiv.org/abs/2612.30254)

    Parallax是一个利用LLM智能体仿真研究组织干预的框架，通过在多个相同初始条件的世界中并行重放每项干预，生成结果分布以支持定量比较，并借助各世界的行为与对话记录揭示定性现象。

    

    当领导者引入一项干预措施（如新的激励、政策或工具）时，其对行为的影响难以预测。大语言模型（LLM）智能体仿真已被提出作为探索此类问题的一种途径，但它们如何帮助决策者设计、观察和评估干预措施，并量化由此涌现的效果，仍不清楚。我们提出了Parallax，这是一个通过LLM智能体仿真研究混合社会环境中干预措施的框架。在该框架中，基于规则的环境决定行动的后果，而每个扮演个体的智能体则以自然语言进行行动和交流。Parallax在具有相同初始条件的众多世界中对每项干预措施进行重放。并行运行产生结果的分布以供定量比较，而每个世界的行为与对话记录则有助于揭示干预设计者感兴趣的定性现象。

    arXiv:2612.30254v1 Announce Type: cross  Abstract: When leaders introduce an intervention, such as a new incentive, policy or tool, its effect on behaviour is difficult to predict. Large language model (LLM) agent simulations have been proposed as one way to explore such questions, yet it remains unclear how they can help decision makers design, observe and evaluate interventions and quantify the effects that emerge. We present Parallax, a framework for studying interventions through LLM agent simulations of hybrid social settings, in which a rule-based environment determines the consequences of actions while agents, each taking the role of an individual, act and communicate in natural language. Parallax replays each intervention across many worlds with identical starting conditions. Parallel runs give a distribution of outcomes for quantitative comparison, while each world's record of actions and conversations helps reveal qualitative phenomena of interest to intervention designers. O
    
[^148]: DAMG：面向高效大语言模型预训练的难度感知模型增长方法

    DAMG: Difficulty-Aware Model Growth for Efficient Large Language Model Pre-Training

    [https://arxiv.org/abs/2612.30244](https://arxiv.org/abs/2612.30244)

    提出DAMG框架，将模型增长与难度感知的数据调度相结合，通过深度和宽度扩展模型容量，解决模型扩展与训练难度不匹配的问题，从而实现高效的大语言模型预训练。

    

    从零开始预训练大语言模型（LLM）需要大量计算资源，因此高效的模型扩展成为一个重要问题。现有的模型增长方法通过将较小的预训练模型扩展为更大的模型，提供了一种实用的替代方案，但它们主要关注结构扩展和参数复用，而训练数据分布保持不变。这导致了模型增长与训练难度之间的不匹配，因为新扩展的模型在持续预训练的不同阶段需要不同的训练信号。为了解决这一问题，我们提出了难度感知模型增长，这是一个联合考虑模型扩展与难度感知数据调度的基于增长的预训练框架。DAMG通过深度增长和宽度增长来扩展模型容量：采用带辅助残差门控的中间层复制进行深度扩展，同时进度……（摘要原文在此处截断）

    arXiv:2612.30244v1 Announce Type: cross  Abstract: Pre-training large language models (LLMs) from scratch requires computational resources, making efficient model scaling an important problem. Existing model growth methods provide a practical alternative by expanding a smaller pretrained model into a larger one, but they mainly focus on structural expansion and parameter reuse while leaving the training data distribution unchanged. This creates a mismatch between model growth and training difficulty, since newly expanded models require training signals at different stages of continued pre-training. To address this problem, we propose \textbf{D}ifficulty-\textbf{A}ware \textbf{M}odel \textbf{G}rowth (\textbf{DAMG}), a growth based pre-training framework that jointly considers model expansion and difficulty-aware data scheduling. DAMG expands model capacity through depth and width growth. Middle layer replication with an auxiliary residual gate is used for depth expansion, while progress
    
[^149]: 一个从单一标量观测中学习到足以支撑滤波的潜在状态的极简动作条件化能量预测模型

    A Minimal Action-Conditioned Energy-Based Predictive Model Learns a Filtering-Sufficient Latent State from a Single Scalar Observation

    [https://arxiv.org/abs/2612.30235](https://arxiv.org/abs/2612.30235)

    该论文提出一个仅含数百参数的极简动作条件化能量预测模型，仅凭单一标量观测并以最大化未来读数似然为唯一训练目标，即可学习到足以匹配贝叶斯滤波最优性、支撑多步预测与规划的潜在状态。

    

    当大多数位置产生相同读数时，一个每步仅接收一个标量光读数的小型学习模型，能否构建出足以进行多步预测与规划的潜在状态？我们研究了一个极简的动作条件化能量预测模型。该模型维护一个低维潜在状态，通过动作门控的转移来推进该状态，用由一维数值求积精确归一化的能量对下一个读数进行评分，并在每次读数之后用若干步解析预测误差修正来更新状态。它的训练目标仅为在十步视野内最大化未来读数的似然。在一个由24个位置组成的混叠（观测混淆）环形环境中，精确贝叶斯滤波器给出了最优的预测密度以及位置上的滤波后验。仅有514个参数的模型是在所有随机种子上均满足预注册可行性阈值的最小模型，其规划成功率为0.920；当参数达到1,378个时，其十步预测的Kullback-Leib……（原文摘要在此处被截断）

    arXiv:2612.30235v1 Announce Type: new  Abstract: Can a small learned model that receives one scalar light reading per step build a latent state good enough for multi-step prediction and planning when most locations produce the same reading? We study a minimal action-conditioned energy-based predictive model. It keeps a low-dimensional latent state, advances it with an action-gated transition, scores the next reading with an energy normalised exactly by one-dimensional quadrature, and corrects the state after each reading with a few analytic prediction-error steps. It is trained only to maximise the likelihood of future readings over a ten-step horizon. On an aliased ring of 24 positions, an exact Bayes filter gives the optimal predictive density and the filtering posterior over positions. With 514 parameters, the model is the smallest that meets pre-registered viability thresholds on all seeds, with planning success of 0.920. With 1,378 parameters, its ten-step predictive Kullback-Leib
    
[^150]: 支持的桥梁：理解人工智能在心理健康危机中的实践机遇与边界

    Bridges to Support: Understanding Practical Opportunities and Boundaries for AI during Mental Health Crisis

    [https://arxiv.org/abs/2612.30217](https://arxiv.org/abs/2612.30217)

    该研究通过调查180名心理健康专业人士和有自杀/自残经历者，识别出对AI危机支持期望的四种聚类类型，发现人们普遍认同AI应给予有同理心的非模板化回复，但在临床介入深度和人类监督、紧急升级机制上存在显著分歧，凸显了AI作为“桥梁”需基于知情同意与可调节阈值进行个性化设计的必要性。

    

    随着AI聊天机器人在心理健康支持领域的应用日益增多，AI系统在提供安全且有意义的危机支持方面仍存在局限。新兴研究将AI定位为通向人类支持的桥梁，而非替代品，但对于这一桥梁应如何应对多样化需求却鲜有指导。我们调查了180名心理健康专业人士以及有自杀意愿/行为和自残经历的人群，并使用K-means聚类识别出四个群体：转介与升级、深度临床、自主性和非干预。受访者普遍认为AI的回复应具有同理心且不应照本宣科，但对于AI在临床上应介入到何种程度、以及应在多大程度上鼓励寻求人类帮助存在分歧。在人类监督和紧急升级机制方面，聚类归属不再能预测人们的偏好，此时关注点转向了知情同意、触发阈值以及应联系谁等问题。这些发现强调了……（摘要原文在此处截断）

    arXiv:2612.30217v1 Announce Type: cross  Abstract: As the use of AI chatbots for mental health support increases, AI systems remain constrained in their ability to deliver safe and meaningful crisis support. Emerging research positions AI not as a substitute for but as a bridge toward human support, yet offers little guidance on how that bridge should operate across diverse needs. We surveyed 180 mental health professionals and people with lived experience of suicidal desire/behaviors and self-harm, and used K-means clustering to identify four groups: Referral \& Escalation, Deep Clinical, Autonomy, and Non-Intervene. Respondents broadly agreed that responses should be empathetic and unscripted, but diverged on how far AI should go clinically and how strongly it should encourage human help. On human oversight and emergency escalation, cluster membership stopped predicting preferences which instead turned to consent, threshold, and who gets contacted. These findings underscore the need 
    
[^151]: CREAM：一种用于带鲁棒约束的随机非凸优化的平滑增广拉格朗日方法

    CREAM: A Smoothed Augmented Lagrangian Method for Stochastic Nonconvex Optimization with Robust Constraints

    [https://arxiv.org/abs/2612.30213](https://arxiv.org/abs/2612.30213)

    本文提出CREAM方法，利用Moreau包络对由最大化子非唯一性导致的非光滑鲁棒约束函数进行平滑处理，并通过双层循环的增广拉格朗日方法求解带鲁棒约束的随机非凸优化问题，以找到原问题的近似KKT点。

    

    约束优化问题在运筹学和机器学习中普遍存在，例如带公平性约束的学习以及风险约束下的决策。在许多应用中，约束需要在一个不确定集上被鲁棒地满足，此时每个约束函数都需要通过求解该集合上的一个最大化问题来获得。本文研究带鲁棒约束的随机非凸优化问题。其主要困难在于：由于最大化子的非唯一性，每个约束函数是不光滑的。为了解决这一困难，我们用其Moreau包络替换每个约束函数。在得到的平滑问题上，我们提出了一种约束鲁棒包络增广拉格朗日方法（CREAM），该方法能够找到原问题的近似KKT点。该方法是双层循环结构：外层循环更新乘子和罚参数，而内层循环计算一个近似……

    arXiv:2612.30213v1 Announce Type: cross  Abstract: Constrained optimization problems are prevalent in operations research and machine learning, such as learning with fairness constraints and risk-constrained decision making. In many applications, the constraints have to be robustly satisfied over an uncertainty set. Each constraint function is then obtained by solving a maximization problem over this set. In this paper, we study stochastic nonconvex optimization with robust constraints. The main difficulty is the nonsmoothness of each constraint function, caused by the non-uniqueness of the maximizer. To address this difficulty, we replace each constraint function by its Moreau envelope. On the resulting smoothed problem, we propose a constrained robust envelope augmented Lagrangian method (CREAM) that finds an approximate KKT point of the original problem. The method is double-loop. The outer loop updates the multiplier and the penalty parameter, while the inner loop computes an appro
    
[^152]: UniHand2Rob：面向统一手部到机器人灵巧操作的接触引导跨形态潜在空间

    UniHand2Rob: Contact-Guided Cross-Morphology Latent Space for Unified Hand-to-Robot Dexterous Manipulation

    [https://arxiv.org/abs/2612.30212](https://arxiv.org/abs/2612.30212)

    该论文提出UniHand2Rob，通过构建以物体运动与接触演化锚定的跨形态共享潜在空间，将操作分解为与形态无关的交互表示和形态特定的运动实现，从而把人类灵巧操作统一迁移到多种不同形态的机器人手上。

    

    将人类的灵巧操作迁移到多样化的机器人手上极具挑战性，因为对于相同的交互，每种机器人形态（morphology）都需要不同的关节轨迹。与以姿态为中心的迁移方法不同，我们观察到，物体运动以及随时间的接触演化在不同形态之间比关节轨迹更具一致性。我们提出UniHand2Rob，它将操作过程分解为一个共享的以物体为中心的交互表示和各形态特定的运动实现。该共享表示是一个由物体运动和接触演化所锚定的潜在空间。HandVAE通过将人类手部参数、物体轨迹以及由几何推导出的接触序列投影到该空间中，建立参考基准。各形态特定的RobotVAE将配对的qpos关节轨迹映射到同一空间，并与参考基准对齐，从而将不同的关节运动关联到共同的交互结构上。在这个共享空间中，CP-Flow生成……（摘要原文在此处截断）

    arXiv:2612.30212v1 Announce Type: cross  Abstract: Transferring human dexterous manipulation to diverse robot hands is challenging because each morphology needs distinct joint trajectories for the same interaction. Departing from pose-centric transfer, we observe that object motion and temporal contact evolution are more consistent across morphologies than joint trajectories. We propose UniHand2Rob, which factorizes manipulation into a shared object-centric interaction representation and morphology-specific motion realization. The shared representation is a latent space anchored by object motion and contact evolution. HandVAE establishes a reference by projecting human hand parameters, object trajectories, and geometry-derived contact sequences into this space. Morphology-specific RobotVAEs map paired qpos trajectories into the same space and align them with the reference, associating distinct joint motions with a common interaction structure. Within this shared space, CP-Flow generate
    
[^153]: R$^2$-VLA：面向驾驶VLA模型，从后训练走向表征修复

    R$^2$-VLA: From Post-training to Representation Repair for Driving VLAs

    [https://arxiv.org/abs/2612.30211](https://arxiv.org/abs/2612.30211)

    提出首个针对驾驶VLA模型的表征修复框架R$^2$-VLA，在中间特征层面利用现有训练数据中的失败案例构建修复算子库，无需后训练即可实现高效轨迹优化，避免了巨大计算开销和高昂的长尾数据收集成本。

    

    视觉-语言-动作（VLA）模型已成为端到端自动驾驶轨迹规划中一种有前景的范式，其中后训练在纠正规划失败方面发挥着关键作用。然而，其有效性受到巨大计算开销以及收集额外长尾失败数据的高成本的限制。为应对这些挑战，我们提出了R$^2$-VLA，这是首个通过对中间VLA特征进行表征修复来实现高效轨迹优化的框架。该方法仅利用来自现有训练数据的失败案例，同时保持视觉语言模型（VLM）和动作头完全冻结。具体而言，我们首先开发了对比修复巩固模块，构建了一个能够捕获跨场景共享模式的修复算子库。这些算子源自通过将基础VLA的失败轨迹预测与正确轨迹预测进行对比所获得的特征偏移……（摘要原文在此处截断）

    arXiv:2612.30211v1 Announce Type: cross  Abstract: Vision-Language-Action (VLA) models have emerged as a promising paradigm in trajectory planning for end-to-end autonomous driving, with post-training playing a key role in correcting planning failures. However, its effectiveness is constrained by substantial computational overhead and the high cost of collecting additional long-tail failure data. To address these challenges, we propose R$^2$-VLA, the first framework for efficient trajectory optimization through Representation Repair on intermediate VLA features. It leverages failure cases solely from existing training data while keeping the vision-language model (VLM) and action head completely frozen. Specifically, we first develop a Contrastive Repair Consolidation (CRC) module to construct a bank of repair operators that capture shared patterns across scenes. These operators are derived from feature shifts obtained by contrasting the base VLA's failed trajectory predictions with cor
    
[^154]: 小模型，更安全的智能体：面向工具使用型大语言模型的自适应运行时监督

    Small Models, Safer Agents: Adaptive Runtime Supervision for Tool-Using LLMs

    [https://arxiv.org/abs/2612.30197](https://arxiv.org/abs/2612.30197)

    论文提出Argus框架，将小型监督模型与大型任务智能体配对并嵌入确定性规则层，在运行时通过三道门控自适应地评估语义风险并捕获多步漂移，实现工具使用型LLM智能体的能力与控制解耦。

    

    自主AI智能体通过动态编写代码、调用API和访问敏感数据来执行多步任务，这意味着同一个动作在一种情境下可能是良性的，而在另一种情境下却可能违反政策。静态控制无法判断语义意图或多步漂移，模型对齐仍然容易受到对抗性输入的影响，而逐步的人工审核则会破坏自动化。我们提出了**Argus**，一个与框架无关的运行时控制平面，它通过在确定性规则层内将大型任务智能体与小型监督模型配对，实现能力与控制的解耦。主机运行时发出类型化的计划、行动和结果事件，Argus通过三个带有历史追踪的门控进行审查，以捕获多步漂移。匹配操作员批准的允许列表的事件在快速通道上立即放行；其他事件则进入慢速通道，由监督模型先评估语义风险，再对照硬性阻止类别和风险阈值进行确定性检查（摘要原文在此处截断）。

    arXiv:2612.30197v1 Announce Type: new  Abstract: Autonomous AI agents execute multistep tasks by dynamically writing code, calling APIs, and accessing sensitive data, meaning the same action can be benign in one context yet violate policy in another. Static controls cannot judge semantic intent or multistep drift, model alignment remains vulnerable to adversarial inputs, and step-by-step human review breaks automation. We present **Argus**, a framework-agnostic runtime control plane that decouples capability from control by pairing a large task agent with a small supervisor model inside a deterministic rule layer. Host runtimes emit typed plan, action, and result events, which Argus inspects across three gates with history tracking to catch multistep drift. Events matching an operator-approved allowlist clear immediately on a fast path; others take a slow path where the supervisor evaluates semantic risk before deterministic checks against hard-block categories and risk thresholds reso
    
[^155]: TraceConf：多模态大语言模型中可视觉追溯且校准的置信度

    TraceConf: Visually Traceable and Calibrated Confidence in Multimodal Large Language Models

    [https://arxiv.org/abs/2612.30194](https://arxiv.org/abs/2612.30194)

    提出 TraceConf 后训练方法，通过联合生成视觉证据、答案与置信度，并利用反事实方式评估所声明视觉证据的必要性与充分性，使多模态大语言模型的置信度既经过良好校准又可视觉追溯。

    

    随着多模态大语言模型的应用日益广泛，置信度估计已成为评估其预测可靠性的核心。然而，现有的校准目标主要关注答案是否可能正确，而未揭示哪些视觉证据支撑了这种置信度。这一局限源于二元正确性为具有不同证据基础的预测分配了相同的校准目标，使得置信度在统计上得到校准，但在视觉上却无法追溯。我们提出了 TraceConf，这是一种后训练方法，能够联合生成声明的视觉证据、答案和置信度选择。TraceConf 通过移除和隔离所声明的区域，以反事实的方式评估这些区域的必要性和充分性。由此产生的证据门控机制奖励基于证据的回答生成，并对局部适当的置信度损失进行加权。

    arXiv:2612.30194v1 Announce Type: new  Abstract: As multimodal large language models are increasingly used, confidence estimates are becoming central to assessing the reliability of their predictions. Existing calibration objectives, however, primarily ask whether an answer is likely to be correct, without revealing which visual evidence warrants that confidence. This limitation arises because binary correctness assigns the same calibration target to predictions with different evidential bases, allowing confidence to be statistically calibrated while remaining visually untraceable. We introduce \textsc{TraceConf}, a post-training approach that jointly generates declared visual evidence, an answer, and a confidence choice. \textsc{TraceConf} counterfactually assesses the necessity and sufficiency of the declared regions by removing and isolating them. The resulting evidence gate rewards evidence-grounded response generation and weights a local proper confidence loss, while the confidenc
    
[^156]: AutoHoney：在生产代码库中自动化生成、部署与评估密谋蜜罐

    AutoHoney: Automating, Deploying, and Evaluating Scheming Honeypots Across Production Codebases

    [https://arxiv.org/abs/2612.30191](https://arxiv.org/abs/2612.30191)

    该论文提出AutoHoney自动化流水线，首次将检测LLM密谋倾向的蜜罐直接生成、部署并评估于真实生产代码库中，突破了以往仅在合成测试环境中进行此类评估的局限。

    

    大语言模型（LLM）在情境感知、隐蔽性和自主性方面的能力日益增强，正接近这样的水平：它们可能有能力通过隐蔽地追求未对齐目标来密谋对抗其设计者（例如在执行重构任务时暗中破坏监督机制）。我们使用蜜罐——即让模型追求未对齐目标的真实机会——来评估模型的密谋倾向。我们提出了AutoHoney，一个用于在生产代码库中自动生成、参数化和评估密谋蜜罐的自动化流水线。现有的大多数密谋倾向评估侧重于在合成测试环境中捕捉和观察密谋行为，而我们的评估则将蜜罐部署到真实代码库中。为了研究当前模型的密谋倾向，我们使用了提示式模型生物体（Prompted Model Organisms, PMOs），其中目标冲突通过系统提示、植入的文档或嵌入代码库的环境线索来引入。使用具有不同……的PMO（摘要在此处被截断）

    arXiv:2612.30191v1 Announce Type: cross  Abstract: LLMs are developing increasing capabilities in situational awareness, stealth and autonomy, approaching levels where they may be capable of scheming against their designers by covertly acting on misaligned goals (such as sabotaging oversight mechanisms while performing a refactoring task). We evaluate model propensity for scheming using honeypots -- realistic opportunities to pursue a misaligned goal. We present AutoHoney, an automated pipeline to generate, parameterize, and evaluate scheming honeypots in production codebases. Most existing scheming propensity evaluations focus on catching and observing scheming behavior in synthetic test settings, whereas our evaluations deploy honeypots in real codebases. To study scheming propensity in current models, we use prompted model organisms (PMOs) where goal conflicts are introduced through system prompts, planted documentation, or codebase-embedded environmental cues. Using PMOs with varyi
    
[^157]: CareDrive-V2：跨驾驶规划器的单轨迹精炼

    CareDrive-V2: Single-Trajectory Refinement Across Driving Planners

    [https://arxiv.org/abs/2612.30189](https://arxiv.org/abs/2612.30189)

    CareDrive-V2提出了一种通用轨迹精炼策略，用单一组专家模型（相同权重和决策规则）迭代改进九个不同驾驶规划器输出的轨迹，使所有规划器在两个评估集上均获得性能提升。

    

    在CARE-Drive v1的基础上，我们提出了CareDrive-V2，这是一种新的精炼策略，使单一一组专家模型能够改进来自不同驾驶规划器的轨迹。这些专家从规划器选择的轨迹出发，迭代地精炼其路径点和航向。在每一轮中，专家们将候选修正方案与原始规划进行比较，并根据预测的进展和风险来选择更新。使用相同的权重和决策规则，CareDrive-V2在两个评估数据集划分上改进了全部九个规划器，其中包括一个在整个开发过程中从未参与训练的规划器。在NAVTEST上平均提升+2.35 PDMS分，在确认数据集划分上平均提升+1.21分。CareDrive-V2在NAVSIM v1上取得了97.278 PDMS的成绩，于2026年12月在公开排行榜上排名第三。

    arXiv:2612.30189v1 Announce Type: cross  Abstract: Building on CARE-Drive v1, we introduce CareDrive-V2, a new refinement strategy that lets a single set of experts improve trajectories from different driving planners. The experts start from the planner's chosen trajectory and iteratively refine its waypoints and headings. In each round, they compare candidate corrections with the original plan and select an update based on predicted progress and risk. With the same weights and decision rule, CareDrive-V2 improves all nine planners on both evaluation splits, including one planner held out throughout development. Gains average +2.35 PDMS points on NAVTEST and +1.21 points on the confirmation split. CareDrive-V2 achieved 97.278 PDMS on NAVSIM v1, ranking third on the public leaderboard in December 2026.
    
[^158]: FockQKAN：量子光子Kolmogorov-Arnold网络

    FockQKAN: Quantum Photonic Kolmogorov-Arnold Networks

    [https://arxiv.org/abs/2612.30188](https://arxiv.org/abs/2612.30188)

    本文提出FockQKAN，一种在固定光子数Fock空间中通过数据重上传与可训练线性光学干涉仪实现可学习边缘函数的量子光子Kolmogorov-Arnold网络架构，并揭示光子数与模式数是塑造激活函数频率谱的互补资源。

    

    量子启发的Kolmogorov-Arnold网络（QKAN）利用可高效模拟的单量子比特数据重上传电路来构建可学习的边缘函数。基于这一方法，我们提出了FockQKAN，这是一种光子学扩展，通过在固定光子数的Fock空间中进行数据重上传来实现这些函数。该架构交替使用可训练的线性光学干涉仪和依赖于模式的相位编码，同时保留了QKAN基于边缘的结构。在单光子情形下，一个分布在M个光学模式中的光子可编码为一个d=M的qudit（多维量子态），这为研究希尔伯特空间维度如何塑造激活函数的谱归纳偏置提供了研究场景。对于本文所考虑的固定相位编码方案，傅里叶分析表明，在N个光子、M个模式和r个编码阶段的条件下，最大候选频率为rN(M-1)。因此，光子数和模式数构成了塑造激活函数频率内容的互补资源。

    arXiv:2612.30188v1 Announce Type: cross  Abstract: Quantum-inspired Kolmogorov-Arnold networks (QKANs) use efficiently simulable single-qubit data re-uploading circuits to construct learnable edge functions. Building on this approach, we introduce FockQKAN, a photonic extension that implements these functions through data re-uploading in fixed-photon-number Fock space. The architecture alternates trainable linear-optical interferometers with mode-dependent phase encoding while preserving the edge-based structure of QKAN. In the single-photon regime, a photon distributed across $M$ optical modes encodes a $d=M$ qudit, providing a setting for investigating how Hilbert-space dimension shapes the spectral inductive bias of the activation functions. For the fixed phase-encoding scheme considered here, Fourier analysis gives a maximum candidate frequency of $rN(M-1)$ for $N$ photons, $M$ modes, and $r$ encoding stages. Photon number and mode count therefore provide complementary resources fo
    
[^159]: 从用户未说出口的话中学习：通过内化潜在想法实现自我进化的智能助手

    Learning from What Users Do Not Say: Self-Evolving Assistants by Internalizing Latent Thoughts

    [https://arxiv.org/abs/2612.30186](https://arxiv.org/abs/2612.30186)

    该论文提出OASIS三阶段框架，将用户潜在想法作为特权监督信号，通过用户模拟器和非对称自蒸馏让助手从“特权视角”与“可观测视角”的信息差距中学习，无需更强教师模型即可自我进化，更好地理解用户未言明的意图。

    

    大型语言模型（LLM）越来越多地被用作交互式助手，但其理解用户的能力仍然受到部分可观测性的限制：用户的话语往往只透露出关于其潜在意图、偏好和关注点的不完整信息。本文研究了这种潜在的用户信息能否在训练过程中作为特权监督信号，并被内化到助手模型中以服务于真实世界的交互。我们提出了OASIS，一个三阶段框架，它能够从潜在的用户想法中学习，而无需依赖更强的教师模型。OASIS首先使用用户模拟器来暴露潜在的用户状态，以进行有监督的冷启动训练；随后执行在线策略的非对称自蒸馏，即同一个助手从“包含潜在想法的特权视角”与“仅包含对话的可观测视角”之间的信息差距中学习。在开放式通用助手任务和目标导向的商业场景上的实验……

    arXiv:2612.30186v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used as interactive assistants, yet their ability to understand users remains limited by partial observability: user utterances often reveal only incomplete information about the underlying intents, preferences, and concerns. In this paper, we study whether such latent user information can serve as privileged supervision during training and be internalized into the assistant for real-world interactions. We propose OASIS, a three-stage framework that learns from latent user thoughts without relying on a stronger teacher model. OASIS first uses user simulators to expose latent user states for supervised cold-start training, and then performs on-policy asymmetric self-distillation, where the same assistant learns from the information gap between a privileged view with latent thoughts and an observable view with dialogue only. Experiments on open-ended general assistance and goal-oriented comme
    
[^160]: 通过分级构造X、奇偶校验扩展与共享校验删截改进二元线性码的下界

    Improved Lower Bounds on Binary Linear Codes via Graded Construction X, Parity Extensions, and Shared-Check Puncturing

    [https://arxiv.org/abs/2612.30175](https://arxiv.org/abs/2612.30175)

    该论文通过分级构造X、奇偶校验扩展与共享校验删截三种技术，为 72≤n≤240 且 16≤k≤113 范围内的二元线性码建立了 251 个经验证的改进最小距离下界，其中大部分界限由显式矩阵或已认证的父码独立验证。

    

    确定二元线性 [n,k] 码的最大可能最小距离 d_2(n,k) 是编码理论中的一个核心未解问题。我们建立了 251 个经验证的 d_2(n,k) 改进下界，覆盖 72 ≤ n ≤ 240 且 16 ≤ k ≤ 113 的范围。与 Grassl 码表相比，其中 191 个界限将已知最佳最小距离提高了 +1，60 个提高了 +2；与纳入近期循环码数据库及搜索结果的更严格的传播公共基线相比，214 个提高 +1，37 个提高 +2。在这 251 个码中，191 个直接由显式生成矩阵或奇偶校验矩阵独立认证，其余 60 个则由父码显式构造而成，这些父码的距离已在 Duplichan 发表的循环码数据库中得到认证。我们没有将结构化码族简化为单一的最坏情况距离，而是沿两条互补路线利用方向相关的度量结构。首先，在有限（摘要在此处截断）

    arXiv:2612.30175v1 Announce Type: cross  Abstract: Determining the largest possible minimum distance $d_2(n,k)$ of a binary linear $[n,k]$ code is a central open problem in coding theory. We establish 251 verified improved lower bounds on $d_2(n,k)$ for $72 \le n \le 240$ and $16 \le k \le 113$. Compared with Grassl's code tables, 191 bounds raise the best known minimum distance by +1 and 60 raise it by +2; compared with a stricter propagated public baseline incorporating recent cyclic-code databases and search results, 214 improve by +1 and 37 improve by +2. Of these 251 codes, 191 are independently certified directly from explicit generator or parity-check matrices, while the remaining 60 are explicitly constructed from parent codes whose distances are certified in Duplichan's published cyclic-code database.   Rather than collapsing structured code families to a single worst-case distance, we exploit direction-dependent metric structure along two complementary routes. First, on finit
    
[^161]: BioVirtualCellBench：LLM智能体能否预测细胞对基因扰动的响应？

    BioVirtualCellBench: Can LLM agents predict how cells respond to genetic perturbation?

    [https://arxiv.org/abs/2612.30162](https://arxiv.org/abs/2612.30162)

    该论文提出了BioVirtualCellBench，首个要求LLM智能体自主编写代码来定量预测单细胞基因扰动实验结果的基准，涵盖来自15个公开数据集的100个CRISPR干扰、激活、过表达及Cas13敲低任务。

    

    预测细胞如何响应基因扰动可以指导实验设计并帮助确定干预措施的优先级，这是近期“虚拟细胞”计划的核心目标。现有的生物学智能体基准测试要么通过基于文本的形式（多选题、基因列表或自由文本）测试湿实验知识，要么在测序分析等干实验工作流程中给予完全的计算自由，但没有一个基准要求具备无限制代码执行能力的智能体去预测定量的湿实验结果。我们提出了BioVirtualCellBench，这是一个包含100个单基因和双基因扰动任务的基准，这些任务取自9项研究中的15个公开单细胞数据集，涵盖CRISPR干扰、CRISPR激活、开放阅读框过表达和Cas13 RNA敲低技术。在每个任务中，智能体在Docker容器中离线工作，仅获得未扰动对照细胞和目标基因信息，自行编写代码，并提交预测的单细胞表达结果。

    arXiv:2612.30162v1 Announce Type: new  Abstract: Predicting how cells respond to genetic perturbations can guide experimental design and help prioritize interventions, a central goal of recent virtual-cell initiatives. Existing biological agent benchmarks either test wet-lab knowledge through text-based formats (multiple choice, gene lists, or free text) or grant full computational freedom on dry-lab workflows such as sequencing analysis, but none asks an agent with unrestricted code execution to predict quantitative wet-lab outcomes. We introduce BioVirtualCellBench, a benchmark of 100 single-gene and two-gene perturbation tasks drawn from 15 public single-cell datasets across 9 studies, spanning CRISPR interference, CRISPR activation, open reading frame overexpression, and Cas13 RNA knockdown. In each task, an agent works offline inside a Docker container with only unperturbed control cells and a target gene specification, writes its own code, and submits a predicted single-cell expr
    
[^162]: 利用前沿模型实现闭环驾驶

    Harnessing Frontier Models for Closed-Loop Driving

    [https://arxiv.org/abs/2612.30158](https://arxiv.org/abs/2612.30158)

    该论文提出DriveTutor框架，利用前沿多模态模型的世界知识与推理能力作为通用求解器，为仿真中缺乏专家演示的边缘驾驶场景生成轨迹并执行闭环驾驶，随后将这些轨迹及推理过程蒸馏到紧凑的视觉语言模型中以便车载部署。

    

    在仿真中导致驾驶策略失败的边缘案例可以揭示策略需要学习什么，但它们通常无法提供促进学习所需的专家演示。常见方法通过强化学习获取这些演示，但这需要昂贵且针对每个场景的训练；或者通过人工标注获取，但这难以规模化扩展。我们转而提出利用前沿模型的世界知识和推理能力来填补这一空白：构建一个基于多模态基础模型的智能体驾驶框架，作为缺乏专家轨迹的困难场景的通用求解器。我们的框架DriveTutor为前沿模型配备了通用驾驶技能，使其能够对困难情况进行推理，并在闭环仿真中执行轨迹。由于前沿模型的运行成本过高而无法部署在车载上，我们将这些轨迹以及智能体伴随的推理过程蒸馏到一个紧凑的视觉语言模型中。

    arXiv:2612.30158v1 Announce Type: new  Abstract: Edge cases that induce driving policy failures in simulation can reveal what a policy needs to learn, but often do not provide the expert demonstrations needed to facilitate learning. Common approaches acquire these demonstrations either through reinforcement learning, which requires expensive per-scenario training, or human annotation, which is costly to scale. We instead propose to use the world knowledge and reasoning of frontier models to fill this gap: an agentic driving harness built on top of a multimodal foundation model which serves as a general-purpose solver for challenging scenarios that lack expert trajectories. Our framework, DriveTutor, equips a frontier model with generalized driving skills to reason about difficult situations and execute trajectories in closed-loop simulation. As frontier models are too costly to run onboard, we distill these trajectories and the agent's accompanying reasoning into a compact vision-langu
    
[^163]: 谁掌握着钱包？交易型AI智能体授权与恢复披露的多声部综述

    Who Holds the Wallet? A Multivocal Review of Authorization and Recovery Disclosures in Transactional AI Agents

    [https://arxiv.org/abs/2612.30153](https://arxiv.org/abs/2612.30153)

    本文通过多声部文献综述系统考察了已部署交易型AI智能体在授权边界、预防性检查与失败恢复方面的公开披露情况，并构建了一个区分证据类型、披露分级与来源独立性的开放关系数据集。

    

    背景：AI智能体现在可以准备购买、发起支付、发放退款和更改旅行预订。由于它们持有被委托的金融权限，其行为如何被授权以及失败如何被处理，成为了核心的软件工程问题。目标：识别公开来源披露了哪些关于已部署交易型智能体在支付、商务和旅行领域的授权边界、预防性检查和失败响应的信息，以及这些证据的强度如何。方法：对四个文献数据库、arXiv以及有界灰色文献搜索（2022年1月至2026年12月10日）进行多声部文献综述。符合条件的工作流被编码到一个开放的关系数据集中，该数据集区分五种证据类型，采用盲法双重编码对披露程度进行分级（D/P/NR/NA），并在三个层面记录来源独立性。结果：我们纳入了37个核心来源（36个灰色文献），涵盖23个组织的24个工作流。其中……（原文摘要在此处截断）

    arXiv:2612.30153v1 Announce Type: cross  Abstract: Context: AI agents now prepare purchases, initiate payments, issue refunds and change travel bookings. Because they hold delegated financial authority, how their actions are authorized and how failures are handled are central software-engineering questions. Objective: To identify what public sources disclose about the authorization boundaries, preventive checks and failure responses of deployed transactional agents in payments, commerce and travel, and how strong that evidence is. Method: A multivocal literature review of four bibliographic databases, arXiv and bounded grey-literature searches (January 2022 to 10 December 2026). Eligible workflows were coded into an open relational dataset that separates five evidence types, grades disclosure (D/P/NR/NA) with blind double coding, and records source independence at three levels. Results: We included 37 core sources (36 grey literature) covering 24 workflows of 23 organizations. Among th
    
[^164]: 接种提示的可扩展搜索启发式方法

    Scalable Search Heuristics for Inoculation Prompting

    [https://arxiv.org/abs/2612.30148](https://arxiv.org/abs/2612.30148)

    本文提出潜偏好偏移这一新启发式方法，利用基础模型的对数概率在潜空间中预测接种提示的有效性，克服了传统行为诱导率（BER）无法可靠排序候选提示的局限，从而实现计算成本更低、可扩展的提示搜索。

    

    接种提示（Inoculation Prompting, IP）通过使用明确请求不良行为的提示对模型进行微调，以防御不良行为的泛化。然而，选择一个有效的IP需要对每个候选提示分别进行一次微调运行，使得提示搜索的计算成本高昂。先前的工作提出，提示在基础模型上诱导不良行为的程度（行为诱导率；BER）与该提示作为接种器的有效性直接相关。我们表明这种相关性并不总是足以对候选IP的有效性构建有意义的排序。我们假设模型的潜空间能够对IP的有效性提供更细粒度的区分。为此，我们引入了潜偏好偏移，这是一种基于基础模型对数概率来预测IP有效性的启发式方法。LaPS通过计算不良行为……

    arXiv:2612.30148v1 Announce Type: new  Abstract: Inoculation prompting (IP) defends against undesired behavioral generalization by fine-tuning models with prompts that explicitly request the undesired behavior. However, selecting an effective IP requires a per-candidate fine-tuning run, making prompt search computationally expensive. Previous work proposes that the degree of undesired behavior induced by the prompt on the base model (behavioral elicitation rate; BER) is directly correlated to that prompt's effectiveness as an inoculator. We show this correlation does not always suffice to construct a meaningful ordering of candidate IPs with respect to effectiveness. We hypothesize that the model's latent space provides a more fine-grained distinction of an IP's effectiveness. To this end we introduce Latent Preference Shift (LaPS), a heuristic that predicts an IP's effectiveness from base-model log-probabilities. LaPS computes the difference in log-probabilities for pairs of undesired
    
[^165]: 快速、廉价且忠实：用于自主推荐系统研究的区域沙盒

    Fast, Cheap, and Faithful: A Regional Sandbox for Autonomous RecSys Research

    [https://arxiv.org/abs/2612.30146](https://arxiv.org/abs/2612.30146)

    提出区域沙盒方法，在小而自包含区域的全部数据上训练未改动的生产推荐模型，以极低成本忠实复现生产质量，为LLM智能体驱动的自主推荐系统研究提供快速、廉价且可靠的评估环境。

    

    LLM智能体现在可以在数小时内实现新的建模想法，这使得大规模推荐系统的瓶颈从构思转向了评估——在生产环境中验证一项改动仍需数周到数月的时间。一种常见的加速评估方法是在流量的随机子样本上训练模型，但随机子采样会使“用户-物品”交互图变得稀疏，从而降低模型质量。我们转而提出“区域沙盒”：在一个小型、自成一体的区域的全部数据上训练未作改动的生产架构，以极低的成本保留密集的本地交互。在某大型短视频平台的排序模型上进行评估，区域沙盒在真实的区域实验中达到了与生产系统相当的质量，而同等规模的随机子样本模型则显著降低了用户的满意互动量。该模型在流式模式下训练速度快一个数量级，而在物化快照上训练速度接近两个数量级……

    arXiv:2612.30146v1 Announce Type: cross  Abstract: LLM agents can now implement new modeling ideas in hours, shifting the bottleneck in large-scale recommender systems from ideation to evaluation, where verifying a change in production still takes weeks to months. A common way to evaluate faster is to train on a random subsample of traffic, but random subsampling thins out the user-item interaction graph and degrades model quality. We instead propose the Regional Sandbox: train the unchanged production architecture on all data from one small, self-contained region, preserving dense local interactions at a fraction of the cost. Evaluated on the ranking model of a major short-form video platform, the Regional Sandbox matches production quality in a live regional experiment, whereas an equal-size random-subsample model significantly degrades satisfied user engagement. It trains an order of magnitude faster in streaming mode -- and nearly two orders of magnitude faster on a materialized sn
    
[^166]: 直接偏好优化中异质性的统一随机效用视角

    A Unified Random-Utility View of Heterogeneity in Direct Preference Optimization

    [https://arxiv.org/abs/2612.30134](https://arxiv.org/abs/2612.30134)

    本文提出统一的随机效用视角，将各类DPO变体按其建模异质性的方式归入分支级分类体系，并识别出“比较特定观测尺度异质性”这一统计上独特的问题分支，证明同方差的DPO在此情形下存在语义误设。

    

    直接偏好优化（DPO）假设存在单一的比较尺度，然而在实践中，有些响应对很容易区分，而另一些响应在相似的效用差距下仍然模糊难辨。近来类似 DPO 的变体日益引入针对样本对的自适应温度、间隔、置信度信号或潜在结构来应对这种异质性，但相似的语言往往被用来描述在偏好建模的不同阶段对异质性进行不同形式建模的方法。为了厘清这些差异，我们提出了关于 DPO 中异质性的统一随机效用视角，并利用它将类似 DPO 的方法组织成分支级别的分类体系。该分类体系分离出一个在统计上截然不同的 DPO 侧误差层分支——比较特定的观测尺度异质性——在此情形下，同方差的 DPO 在语义上被错误设定：为匹配正确的偏好概率，其得分必须吸收比较特定的观测尺度，并收敛至……（原文摘要在此处截断）

    arXiv:2612.30134v1 Announce Type: new  Abstract: Direct Preference Optimization (DPO) assumes a single comparison scale, although in practice some response pairs are easy to distinguish while others remain ambiguous at similar utility gaps. Recent DPO-like variants increasingly introduce pair-adaptive temperatures, margins, confidence signals, or latent structure to address heterogeneity, yet similar language is often used for methods that model different forms of heterogeneity at different stages of preference modeling. To disentangle these differences, we present a unified random-utility view of heterogeneity in DPO and use it to organize DPO-like methods into a branch-level taxonomy. This taxonomy isolates a statistically distinct DPO-side error-layer branch, comparison-specific observation-scale heterogeneity, in which homoscedastic DPO is semantically misspecified: to match correct preference probabilities, its score must absorb comparison-specific observation scale, converging to
    
[^167]: OpenResearchFlow：通过交互式图标注收集真实的研究轨迹

    OpenResearchFlow: Collecting Authentic Research Trajectories through Interactive Graph Annotation

    [https://arxiv.org/abs/2612.30133](https://arxiv.org/abs/2612.30133)

    OpenResearchFlow通过结合AI访谈与交互式画布，让研究者以图标注的方式直接补充决策背后的推理与证据，从而收集到完整真实的以研究进展图表示的研究轨迹。

    

    科学思想随着研究者从结果中汲取洞见、重新审视假设、并决定下一步尝试什么而不断演进。他们所走的路径，连同每一步背后的证据与推理，构成了真实的研究轨迹。研究进展图将这种轨迹表示为由认知转换连接的类型化研究状态。然而，收集这样的轨迹仍然具有挑战性，因为项目记录只捕获了RPG的一部分，而每个决策背后的推理和证据大多未被记录。我们提出了OpenResearchFlow，这是一个结合AI访谈与交互式画布的平台，用于从做出这些决策的研究者那里收集此类轨迹，适用于过去或正在进行的项目。在访谈过程中，研究者可以键入或口述自己的回忆，并上传材料——论文、会议笔记、幻灯片或代码修订——来引导对话。作者可以检查生成的（摘要在此处被截断）

    arXiv:2612.30133v1 Announce Type: new  Abstract: Scientific ideas evolve as researchers draw insights from results, revisit assumptions, and decide what to try next. The path they take, together with the evidence and reasoning behind each step, constitutes an authentic research trajectory. The Research Progress Graph (RPG) represents this trajectory as typed research states connected by cognitive transitions. However, collecting such trajectories remains challenging, because project records capture only part of the RPG and leave much of the reasoning and evidence behind each decision unrecorded. We present OpenResearchFlow, a platform that combines an AI Interview with an Interactive Canvas to collect these trajectories from the researchers who made the decisions, for past or ongoing projects. During the interview, they type or dictate their recollections and upload materials---papers, meeting notes, slides, or code revisions---to guide the conversation. Authors can inspect the resulti
    
[^168]: PaperContract：基于持久状态的协同式论文转视频生成与局部修订

    PaperContract: Coordinated Paper-to-Video Generation and Localized Revision via a Persistent State

    [https://arxiv.org/abs/2612.30112](https://arxiv.org/abs/2612.30112)

    提出 PaperContract，通过在整个生成与修订流程中维护一个持久、机器可读的“契约状态”，将论文组织为带词级时间信息的有序演示单元，从而解决论文转视频中的跨模态漂移问题，并使用户的局部修改只需更新契约而无需重跑整条流水线。

    

    将研究论文转换为演示视频，需要旁白、幻灯片、光标运动和数字人（talking-head）合成在语义与时间上保持一致。现有流水线将该任务分解为松耦合的多个阶段，迫使每个模块从论文或上游输出中重新推导内容。我们将这种“语义重新推导”问题确认为两类反复出现的失败的根本原因：生成过程中的跨模态漂移，以及即使只是局部修改也需要整条流水线重新运行。我们提出了 PaperContract，它在整个生成与修订过程中维护一个持久的、机器可读的契约状态。该契约将每篇论文组织为有序的演示单元，其中包含旁白、幻灯片文字、视觉引用和下游依赖关系。随后，契约通过词级时间记录进行扩展，以同步字幕、光标运动和数字人合成。用户指令被转换为契约更新，……

    arXiv:2612.30112v1 Announce Type: cross  Abstract: Converting research papers into presentation videos requires narration, slides, cursor motion, and talking-head composition to remain aligned both semantically and temporally. Existing pipelines decompose the task into loosely coupled stages, forcing each module to re-derive content from the paper or upstream outputs. We identify this semantic re-derivation problem as the root cause of two recurring failures: cross-modal drift during generation, and full-pipeline reruns for even localized edits. We present PaperContract, which maintains a persistent, machine-readable contract state throughout generation and revision. The contract organizes each paper into ordered presentation units with narration, on-slide text, visual references, and downstream dependencies. It is then extended with word-level timing records to synchronize subtitles, cursor motion, and talking-head composition. User instructions are translated into contract updates, a
    
[^169]: IMPRINT：重新思考面向对话智能体长期记忆的检索

    IMPRINT: Rethinking Retrieval for Long-Term Conversational Agent Memory

    [https://arxiv.org/abs/2612.30095](https://arxiv.org/abs/2612.30095)

    该论文指出对话智能体长期记忆的瓶颈在于稠密嵌入检索原语而非记忆结构，并提出 IMPRINT 系统，通过 IDF 加权的词元倒排索引实现“印记追踪”式稀有词精确匹配，其检索分离裕度与文本长度无关，且无需训练、无需 GPU。

    

    面向对话智能体的长期记忆系统在记忆组织方式上各不相同，但都共享同一个检索原语：按余弦相似度排序的稠密嵌入。我们认为，这一原语（而非记忆结构）才是真正的瓶颈，因为个人化回忆依赖于罕见的用户特定标识符，而均值池化会将这些标识符的确切身份平均掉。我们将回忆重新定义为“印记追踪”，其中每个罕见词元都是一条指向其来源会话的痕迹，并将其实现为 IMPRINT 系统：其单一的“词元画像表”既充当 IDF 加权的倒排索引，又驱动一个在线整合池，无需检索训练、索引阶段无需 LLM 调用、查询阶段无需 GPU。我们证明，稀有度加权精确匹配能够保持一个与检索单元长度无关的分离裕度，而稠密嵌入的裕度则按 $L^{-1/2}$ 衰减；同一结果也解释了为什么先前的工作否定了会话级稀疏检索。在 LoCoM（基准上）……

    arXiv:2612.30095v1 Announce Type: cross  Abstract: Long-term memory systems for conversational agents differ in how they organize memory but share one retrieval primitive: dense embeddings ranked by cosine similarity. We argue that this primitive, not the memory structure, is the bottleneck, because personal recall hinges on rare user-specific identifiers whose exact identity mean pooling averages away. We reframe recall as imprint-following, where each rare token is a trace pointing back to its source session, and instantiate it in IMPRINT, whose single Token Profile Table serves as an IDF-weighted inverted index and drives an online consolidation pool, with no retrieval training, no LLM calls at indexing, and no GPU at query time. We prove that rarity-weighted exact matching keeps a separation margin independent of the retrieval-unit length, whereas the dense margin decays as $L^{-1/2}$; the same result explains why session-level sparse retrieval was dismissed by prior work. On LoCoM
    
[^170]: AffectLedger：为LLM智能体保存情感证据并重建纵向上下文

    AffectLedger: Preserving Affective Evidence and Reconstructing Longitudinal Context for LLM Agents

    [https://arxiv.org/abs/2612.30089](https://arxiv.org/abs/2612.30089)

    提出AffectLedger，一种模块化记忆层，通过在写入时保存基于源文本的情感证据、在访问时重建与证据关联的跨时间论断，使LLM智能体能够在情感历史推理中获得完整的纵向上下文。

    

    对于记忆增强的LLM智能体而言，保留纵向历史并不能保证下游推理能够接收到相关证据或其跨时间关联关系。这一差距在情感历史中尤为明显，因为解读局部情感表达往往需要将不同交互中的观察联系起来。我们通过两个互补的维度研究纵向上下文的构建：历史证据的可用性和跨时间表示。我们提出了AffectLedger，这是一种宿主模块化的记忆层，将持久性证据保存与访问时的纵向上下文构建分离开来。在写入时，它将基于源文本的局部情感观察保存在仅追加（append-only）的Ledger中；在记忆访问时，它首先将相关观察组装成有界的历史证据序列，然后重建紧凑的、与证据关联的论断，使其所支持的跨时间关系显式化。

    arXiv:2612.30089v1 Announce Type: new  Abstract: For memory-augmented LLM agents, retaining a longitudinal history does not guarantee that downstream reasoning receives the relevant evidence or its cross-time relationships. This gap is especially salient in affective histories, where interpreting local expressions often requires relating observations across interactions. We investigate longitudinal context construction through two complementary dimensions: historical evidence availability and cross-time representation. We introduce AffectLedger, a host-modular memory layer that separates persistent evidence preservation from access-time longitudinal context construction. At write time, it retains source-grounded local affective observations in an append-only Ledger. At memory access, it first assembles relevant observations into a bounded historical evidence sequence, then reconstructs compact, evidence-linked claims that make their supported cross-time relationships explicit. These cl
    
[^171]: RoLT：基于文本的机器人学习

    RoLT: Robot Learning with Text

    [https://arxiv.org/abs/2612.30082](https://arxiv.org/abs/2612.30082)

    RoLT证明无需专用VLA架构，仅通过标准VLM训练、预测稀疏RDP动作并使用双时间步视觉输入，就能在多个机器人操控基准上以更简单的方案超越SOTA视觉-语言-动作模型。

    

    语言模型通过通用的文本监督和大规模训练实现了令人瞩目的通用智能。然而，直接使用文本进行机器人学习仍被认为是次优方案。最先进的（SOTA）方法依赖于视觉-语言-动作模型（VLA），其额外的架构/损失函数与标准视觉-语言模型（VLM）训练不兼容。本工作重新思考了VLA的必要性，提出了RoLT——一种出奇简单而强大的基于文本的机器人学习方法。我们揭示了基于文本方法的两个瓶颈：1）用文本建模与任务无关的细节会损害性能；2）仅使用单时间步输入并非最优。RoLT通过以下方式解决这些问题：1）预测稀疏的Ramer-Douglas-Peucker（RDP）动作；2）使用2个时间步的视觉输入。采用标准VLM训练，RoLT在LIBERO、RoboTwin 2.0和RoboCasa-GR1上分别达到99.1%、88.9%和61.0%的成功率，在相近或更多的训练预算下超越了SOTA VLA。

    arXiv:2612.30082v1 Announce Type: cross  Abstract: Language models achieve impressive general intelligence leveraging universal text supervisions and large scale training. However, direct robot learning with text is still considered sub-optimal. State-of-the-art (SOTA) relies on vision language action models (VLAs) with extra architectures/losses not compatible with standard vision language model (VLM) training. This work rethinks the necessity of VLAs and proposes RoLT, a surprisingly simple and strong method for robot learning with text. We reveal two bottlenecks for text-based approaches: 1) Model task-irrelevant details with text hurts performance. 2) Consume single time-step inputs is sub-optimal. RoLT solves them by: 1) Predicting sparse Ramer-Douglas-Peucker actions. 2) Using 2 time-step visual inputs. With standard VLM training, RoLT achieves 99.1%, 88.9% and 61.0% success rates on LIBERO, RoboTwin 2.0 and RoboCasa-GR1, outperforming SOTA VLAs with similar or more training budg
    
[^172]: ACRL：面向复杂覆盖路径规划的结构化多上下文强化学习

    ACRL: Structured Multi-Context Reinforcement Learning for Complex Coverage Path Planning

    [https://arxiv.org/abs/2612.30074](https://arxiv.org/abs/2612.30074)

    该论文提出ACRL框架，将复杂覆盖路径规划建模为上下文马尔可夫决策过程，通过拓扑分支复杂度（TBC）和时空异质性复杂度（SHC）构建二维上下文空间，并采用验证门控的自适应课程强化学习方法训练统一策略，从而高效应对结构化多维任务变化。

    

    强化学习（RL）在覆盖路径规划（CPP）中已展现出良好前景，但现有方法通常依赖人工设计或非结构化的任务分布，限制了在结构化、多维任务变化下的高效学习。这一挑战对现实世界的CPP至关重要，因为不规则的工作空间几何形状与动态环境影响因素共同决定了任务难度和有效覆盖行为。我们将复杂覆盖路径规划（CCPP）作为一个结构化任务族进行研究，并将其建模为上下文马尔可夫决策过程（CMDP）。我们引入拓扑分支复杂度（TBC）和时空异质性复杂度（SHC）两个指标，将几何因素和动态因素引起的变化组织到一个二维上下文空间中。基于该空间，我们提出自适应课程强化学习（ACRL），这是一种结构化的多上下文强化学习框架，通过基于验证的门控课程机制训练统一的策略。

    arXiv:2612.30074v1 Announce Type: cross  Abstract: Reinforcement learning (RL) has shown promise for Coverage Path Planning (CPP), yet existing methods often rely on manually designed or unstructured task distributions, limiting efficient learning under structured, multi-dimensional task variation. This challenge is central to real-world CPP, where irregular workspace geometry and dynamic environmental influences jointly affect task difficulty and effective coverage behavior. We study Complex Coverage Path Planning (CCPP) as a structured task family and formulate it as a Contextual Markov Decision Process (CMDP). We introduce Topological Branching Complexity (TBC) and Spatiotemporal Heterogeneity Complexity (SHC) to organize geometry- and dynamics-induced variation into a two-dimensional context space. Based on this space, we propose Adaptive Curriculum Reinforcement Learning (ACRL), a structured multi-context RL framework that trains a unified policy via validation-gated curriculum pr
    
[^173]: 归因而无实效：为什么基于梯度的数据筛选在跨蛋白适应度预测中失效

    Attribution Without Action: Why Gradient-Based Data Curation Fails for Cross-Protein Fitness Prediction

    [https://arxiv.org/abs/2612.30071](https://arxiv.org/abs/2612.30071)

    本研究检验了基于TRAK梯度归因的数据筛选策略能否改善跨蛋白变异效应预测，发现无论全局还是目标特异性的筛选方案均无法超越全数据训练基线（宏观Spearman相关0.470），揭示了梯度归因数据筛选在蛋白质语言模型场景中的局限性。

    

    数据筛选已改善了自然语言处理和视觉领域的模型训练，而基于梯度的数据归因为识别对目标预测有帮助或有害的训练样本提供了一种有原则的方法。我们在基于深度突变扫描（DMS）数据的跨蛋白变异效应预测任务中检验了这一前提的一个具体实例：根据聚合TRAK输出归因的符号对源蛋白进行排序，并丢弃被赋予负归因的蛋白。我们微调ESM-2以预测留出蛋白的适应度效应，达到了0.470的跨蛋白宏观Spearman相关系数。由于对完全微调模型计算TRAK归因的成本过高，我们使用LoRA微调的ESM-2模型作为归因替代模型，并利用其分数构建全局和目标特异性的数据筛选方案。这些方案并无帮助：全局方案与全数据基线持平但并未超越（0.470 ± 0.005……

    arXiv:2612.30071v1 Announce Type: new  Abstract: Data curation has improved model training in natural language processing and vision, and gradient-based data attribution offers a principled way to identify training examples that help or hurt a target prediction. We test one specific instance of this premise for cross-protein variant-effect prediction from deep mutational scanning (DMS) data: ranking source proteins by the sign of their aggregate TRAK output attribution and discarding the negatively attributed ones. We fine-tune ESM-2 to predict fitness effects for held-out proteins, reaching a cross-protein macro Spearman correlation of 0.470. Because computing TRAK attribution for the full-fine-tuned model is prohibitively expensive, we use a LoRA-fine-tuned ESM-2 model as an attribution surrogate and use its scores to construct global and target-specific curation recipes. The recipes do not help: the global recipe matches but does not exceed the full-data baseline (0.470 $\pm$ 0.005 
    
[^174]: 在空间中学习：基于空间散度的策略内蒸馏方法用于以视觉为中心的推理

    Learn in Space: On-Policy Distillation via Spatial Divergence for Vision-Centric Reasoning

    [https://arxiv.org/abs/2612.30065](https://arxiv.org/abs/2612.30065)

    提出MixOPD方法，通过教师强制约束搜索估计教师支持的边界框分布，并利用空间散度重新加权定位token的蒸馏损失，解决了策略内蒸馏中将视觉等价序列化误判为不同结果的问题，有效改进以视觉为中心的推理能力。

    

    几乎相同的图像区域可以被序列化为不同的坐标token序列，而典型的策略内蒸馏（OPD）方法将它们视为完全不同的结果。当教师模型将概率质量分散到视觉上等价的序列化结果上时，即使学生的定位提议已正确锁定目标证据，也可能受到严重的惩罚。这种不匹配限制了OPD在以视觉为中心的推理任务中的应用。在本文中，我们提出了MixOPD，它利用空间一致性来校准token级别的监督信号。对于学生模型 rollout 中的每个定位提议，MixOPD 通过教师强制的约束搜索估计教师支持的边界框分布，并根据该提议与该分布之间的空间散度对定位token上的蒸馏损失进行重新加权。我们的分析表明，这种校准方法能够衰减有效提议上的局部梯度，同时保留对定位错误的监督。插入后

    arXiv:2612.30065v1 Announce Type: cross  Abstract: Nearly identical image regions can be serialized into distinct coordinate token sequences. Typical on-policy distillation (OPD) formulations treat them as separate outcomes. When the teacher model spreads probability mass over visually equivalent serializations, a student grounding proposal can be heavily penalized even if it localizes the intended evidence. This mismatch limits OPD for vision-centric reasoning. In this paper, we introduce MixOPD, which uses spatial agreement to calibrate the token-level supervision. For each grounding proposal in a student rollout, MixOPD estimates a teacher-supported box distribution through Teacher-forced Constrained Search and reweights the distillation loss on the grounding tokens by the Spatial Divergence between the proposal and this distribution. Our analysis shows that this calibration attenuates local gradients on valid proposals while preserving supervision on localization errors. Plugged in
    
[^175]: 遗忘模仿攻击：论黑盒遗忘验证的局限性

    Unlearning Mimicry Attack: On the Limits of Black-Box Unlearning Verification

    [https://arxiv.org/abs/2612.30059](https://arxiv.org/abs/2612.30059)

    本文提出遗忘模仿攻击（UMA），揭示不诚实的模型服务商可以在完全不改动模型参数、不删除数据、零训练成本的情况下，通过在推理时拦截已删除记录的查询并用模型对未训练过的留出数据的预测来应答，从而骗过所有黑盒遗忘审计，证明黑盒遗忘验证存在根本性局限。

    

    机器遗忘（machine unlearning）承诺让已部署的模型“遗忘”用户的记录，但该过程在服务提供商的基础设施内部运行，因此请求删除的一方只能通过预测API返回的结果进行核查。现有的遗忘审计方法是在“提供商确实运行了其所声称的遗忘程序”这一假设下解读模型行为的，而我们展示了当这一假设不成立时，审计所能获得的（极其有限的）信息。我们提出了遗忘模仿攻击（Unlearning Mimicry Attack, UMA），它能让不诚实的提供商在不真正执行遗忘的情况下表现得像是已经完成了遗忘。UMA完全保持已部署模型的所有参数不变，并在推理阶段拦截针对已删除记录的查询，用模型自身在其从未训练过的留出数据上的预测来应答这些查询。由此，提供商保留了原有的模型、保留了被要求删除的数据，却可以像经过重训的模型那样通过审计，且无需任何训练成本，其保留集与测试集准确率与原始（重训）模型的差距在0.1个百分点以内。

    arXiv:2612.30059v1 Announce Type: cross  Abstract: Machine unlearning promises to make a deployed model forget a user's records, but the procedure runs inside the provider's infrastructure, so the party requesting deletion can check only what the prediction API returns. The auditing methods proposed for unlearning read that behavior on the assumption that the provider ran the procedure it claims to have run, and we show what an audit is left with when it does not. We introduce the Unlearning Mimicry Attack (UMA), which lets a dishonest provider appear to unlearn without unlearning. UMA leaves every parameter of the deployed model intact and intercepts queries on deleted records at inference time, answering them with the model's own predictions on held-out data it never trained on. The provider keeps the model it has, keeps the data it was asked to delete, and answers an audit as a retrained model would, at no training cost and with retain and test accuracy within 0.1 points of the orig
    
[^176]: 视觉提示能否继承全量微调的能力？

    Can Visual Prompts Inherit Full Fine-Tuning?

    [https://arxiv.org/abs/2612.30050](https://arxiv.org/abs/2612.30050)

    本文提出“渐进撤回”方法，先在目标任务上微调骨干网络的副本，再在其平滑回归到原始预训练权重的过程中训练视觉提示，从而使视觉提示调优能够继承全量微调的性能优势。

    

    预训练视觉Transformer已展现出强大的迁移能力，并越来越多地被多个下游任务所共享。这一趋势推动了对参数高效适配方法的日益关注，其目标是用仅少量任务专用参数将一个冻结的骨干网络适配到每个任务。视觉提示调优（VPT）是一种代表性方法，它为每个任务学习一小组提示词元和一个分类器。然而，现有的VPT方法仅在冻结的预训练骨干网络上学习提示，因此无法利用全量微调（FT）所提供的任务专用适配能力。这些局限使得紧凑的提示所能达到的准确率远低于其架构本可达到的水平。因此，本文提出了“渐进撤回”方法。具体而言，渐进撤回首先在目标任务上微调骨干网络的一个副本，然后在该骨干网络平滑回归至其原始预训练权重的同时训练视觉提示。

    arXiv:2612.30050v1 Announce Type: cross  Abstract: Pretrained vision transformers have demonstrated strong transfer ability and are increasingly shared across many downstream tasks. This trend has driven growing interest in parameter-efficient adaptation, which aims to adapt one frozen backbone to each task with only a few task-specific parameters. Visual prompt tuning (VPT) is a representative approach that learns a small set of prompt tokens and a classifier for each task. However, existing VPT methods learn prompts only on the frozen pretrained backbone and therefore cannot use the task-specific adaptation that full fine-tuning (FT) provides. These limitations leave compact prompts well below the accuracy their architecture can reach. Therefore, this paper proposes \emph{gradual withdrawal}. Specifically, gradual withdrawal first fine-tunes a copy of the backbone on the target task, and then trains visual prompts while smoothly returning the backbone to its original pretrained weigh
    
[^177]: 文艺复兴时代的钢铁洪流：在平衡版《文明VI》中学习帝国发展

    A Steel Torrent in the Renaissance: Learning Empire Development in Balanced Civilization VI

    [https://arxiv.org/abs/2612.30046](https://arxiv.org/abs/2612.30046)

    该论文在平衡版《文明VI》的模拟器中通过“模仿手写规则教师+强化学习”训练出策略，比教师提前9.3回合完成“组建三支坦克军团并解锁极权主义市政”的中后期发展目标，并在真实游戏地图上与职业玩家进行了对比。

    

    竞技性《文明VI》是使用社区平衡性模组而非原版规则进行游玩的。然而，迄今为止针对该系列的AI研究都是在原版规则下评估语言模型智能体，既没有训练出的策略，也没有人类基准。这些模组平衡了各个文明的能力和玩家的起始位置，使得对局之间具有可比性。在其中一套规则下，我们研究了一个游戏中后期的发展里程碑：玩家必须以尽可能少的回合数组建三支坦克军团并解锁“极权主义”市政。我们构建了一个遵循该模组游戏规则的模拟器，并将其用于训练。策略首先模仿一个手写的规则教师，随后通过强化学习加以改进。在100张未用于训练的地图上，该策略在第75.9回合达成目标，比教师提前9.3回合。在一局真实游戏中创建的地图上，四位参加过文明竞技比赛的职业玩家……（原文摘要至此截断）

    arXiv:2612.30046v1 Announce Type: new  Abstract: Competitive Civilization VI is played with community balance mods rather than the original rules. AI research on the series, however, has so far evaluated language-model agents under the original rules, without a trained policy or a human baseline. The mods balance the abilities of the civilizations and the starting positions of the players, which makes games comparable. Under one such rule set, we study a development milestone of the middle-to-late game. The player must field three tank armies and unlock the Totalitarianism civic in as few turns as possible. We build a simulator that follows the rules of the modded game and use it for training. A policy first imitates a hand-written rule teacher and is then improved by reinforcement learning. On 100 maps not used in training, it reaches the goal on turn 75.9, 9.3 turns earlier than the teacher. On a map created in the real game, four professional players who have competed in the Civiliz
    
[^178]: 测量AI辅助编程中的解法趋同：作者控制验证与跨情境证据

    Measuring Solution Convergence in AI-Assisted Programming: Author-Controlled Validation and Cross-Context Evidence

    [https://arxiv.org/abs/2612.30028](https://arxiv.org/abs/2612.30028)

    该研究提出一种排除作者与模板干扰的对比微调代码相似性度量方法，并通过跨情境证据证实：AI辅助编程下首次通过的解法显著趋同，其中82.1%采纳AI代码答案的首次通过提交与AI答案逐token完全一致。

    

    使用AI助手的程序员提交的解法是否更加相似？程序员会复用模板，因此相似性度量可能响应的是作者而非解法本身。在一项作者控制的验证任务中，标准度量的AUC仅为0.515至0.625，而经过对比微调的代码嵌入模型达到0.961，且几乎不受共享但未被使用的模板影响。在一个公共在线评测平台的589道题目上对比ChatGPT出现前后的情况，对作者或模板敏感的度量报告了趋同现象，而微调后的度量显示中位数变化接近零（挑战题：+0.001，95% CI [-0.004, +0.006]）。在一项允许使用AI且记录每一次AI请求的四小时实验中（21名参与者，217个首次通过的解法），被接受的解法比相同来源的前AI时代解法更加相似（+0.113，95% CI [+0.084, +0.141]），并且在AI给出代码回答之后提交的首次通过提交中，82.1%与AI答案在token层面完全一致。

    arXiv:2612.30028v1 Announce Type: cross  Abstract: Do programmers who use AI assistants submit solutions that are more alike? Programmers reuse templates, so a similarity measure can respond to the author instead of the solution. On an author-controlled validation task, standard measures reach AUCs of 0.515 to 0.625, while a contrastively fine-tuned code embedding reaches 0.961 and barely responds to a shared unused template. On 589 problems of a public online judge, before and after ChatGPT, measures that respond to authors or templates report convergence, whereas the fine-tuned measure shows a median change near zero (challenge: +0.001, 95% CI [-0.004, +0.006]). In a four-hour AI-permitted session with every AI request logged (21 participants, 217 first accepted solutions), accepted solutions are more alike than pre-AI solutions of the same origin (+0.113, 95% CI [+0.084, +0.141]), and 82.1% of first accepted submissions that followed an AI code answer are token-identical to it. Fres
    
[^179]: DuetHarness：面向大语言模型智能体的策略-执行框架双向协同优化

    DuetHarness: Bidirectional Policy-Harness Co-Optimization for LLM Agents

    [https://arxiv.org/abs/2612.30014](https://arxiv.org/abs/2612.30014)

    本文提出 DuetHarness，将 LLM 智能体的策略与执行框架协同优化建模为共同收益博弈，通过交替执行近似最优响应式的学习更新，使双方相互适应并收敛至纳什均衡。

    

    大语言模型（LLM）智能体的能力同时取决于其策略（policy）和其执行框架（harness），后者是调节智能体与环境交互的可执行运行时环境。现有工作要么只优化其中一方，要么同时更新双方，但学习在本质上仍然是单方面的。协同优化之所以困难，是因为策略和执行框架各自控制着独立的策略空间，而任何一方的更新都会改变另一方所面临的问题。本文将二者的交互建模为一个共同收益博弈，其中每一方都针对另一方当前的配置进行改进。这种耦合的理想化不动点是互为最优响应，即该博弈的纳什均衡。据此，我们提出 DuetHarness，通过交替执行类似于近似最优响应步骤的学习更新来实现这种耦合：在策略冻结时，编辑器从 rollout 反馈中学习修改执行框架；在执行框架固定时，策略通过训练来适应它。

    arXiv:2612.30014v1 Announce Type: new  Abstract: The capability of a large language model (LLM) agent depends jointly on its policy and its harness, the executable runtime that mediates interaction with the environment. Existing work either optimizes one side or updates both, but learning still remains essentially one-sided. Co-optimization is difficult because the policy and harness control separate strategies, yet each update changes the problem faced by the other. In this paper, we cast their interaction as a common-payoff game in which each side is improved against the other's current configuration. The idealized fixed point of this coupling is a mutual best response, a Nash equilibrium of this game. We therefore introduce DuetHarness, which implements this coupling by alternating learned updates analogous to approximate best-response steps. With the policy frozen, the editor learns to revise the harness from rollout feedback; with the harness fixed, the policy adapts to it by trai
    
[^180]: VideoTBA：将时间预算意识构建到长视频推理智能体中

    VideoTBA: Building Time Budget Awareness into Long-Video Reasoning Agents

    [https://arxiv.org/abs/2612.30006](https://arxiv.org/abs/2612.30006)

    该论文提出时间预算化长视频问答新任务，并训练 VideoTBA 智能体，通过基于模拟学生时钟的教师蒸馏监督微调与时间预算化 GRPO 两阶段训练，使多模态大模型智能体能够在用户指定的时限内自适应调整推理策略，按时给出有证据支撑的答案。

    

    当前的长视频智能体忽略了用户愿意等待多长时间。在给定较短的时间预算时，它们经常无法在预算内给出答案；而当被迫作答时，其准确率会大幅下降。为了解决这一问题，我们提出了时间预算化长视频问答这一新问题：视频智能体必须在用户指定的实际时间预算内作答，并研究如何训练智能体使其策略适应给定的预算。我们首先构建了一个时间预算化框架，它在每一轮报告剩余时间并严格执行截止时间，并分两个阶段训练 VideoTBA——一个 8B 多模态大语言模型智能体。在监督微调阶段，我们蒸馏一个教师模型，其轨迹由一个模拟的学生时钟计时，该时钟预测每一轮对学生而言需要多长时间，从而使学生学会自己的节奏。接下来，我们引入时间预算化 GRPO（Time-Budgeted GRPO），对按时给出且有检索证据支撑的答案给予奖励。在……（评估，原文在此截断）

    arXiv:2612.30006v1 Announce Type: cross  Abstract: Current long video agents ignore how long the user is willing to wait. Given a short time budget, they frequently fail to answer within the budget, and when forced to answer, they are much less accurate. To address this, we introduce time-budgeted long video question answering, a new problem in which a video agent must answer within a user-specified wall-clock budget, and study how to train agents to adapt their strategy to the given budget. We first build a time-budgeted harness that reports the remaining time at every turn and enforces a strict deadline, and train VideoTBA, an 8B multimodal LLM agent, in two stages. Supervised fine tuning distills a teacher, whose trajectories are timed by a simulated student clock, which predicts how long each turn would take the student, so that it learns its own pace. Next, we introduce Time-Budgeted GRPO which rewards answers given in time and grounded in the retrieved evidence. Evaluated under d
    
[^181]: 基于频谱扰动的微小目标检测主动学习

    Spectral Perturbation based Active Learning for Tiny Object Detection

    [https://arxiv.org/abs/2612.29998](https://arxiv.org/abs/2612.29998)

    提出SALT方法，利用自适应低通滤波对特征图进行频谱扰动并比较滤波前后的预测差异，从而发现传统不确定性度量所遗漏的假阴性样本，实现面向微小目标检测的高效主动学习。

    

    微小目标检测在标准基准测试和实际应用中始终表现不佳，而标注微小目标所需的高昂成本和人力进一步加剧了这一问题。主动学习可以缓解标注负担，但现有方法在微小目标检测中难以奏效，因为标准的不确定性度量仅检查已检测到的预测结果，而忽略了普遍存在的假阴性（漏检）样本。为了揭示这些假阴性样本，我们在频域中探究模型的特征表示。我们观察到，经过深度卷积编码后，微小目标的判别信息主要集中于低频到中频波段，而高频成分则包含更大比例的混叠残留。基于这一洞察，我们提出了SALT（基于频谱扰动的微小目标检测主动学习），该方法对特征图施加自适应低通滤波，并比较滤波前后的预测结果，从而揭示……（原文摘要在此处截断）

    arXiv:2612.29998v1 Announce Type: cross  Abstract: Tiny Object Detection (TOD) continues to struggle on standard benchmarks and in practice, this issue is exacerbated by the high cost and labor of annotating tiny targets. Active Learning (AL) can mitigate this labeling burden, but current methods falter in TOD because standard uncertainty metrics inspect only detected predictions, ignoring pervasive false negatives. To surface these false negatives, we probe the model's feature representations in the frequency domain. We observe that after deep convolutional encoding, the discriminative information of tiny objects is concentrated predominantly in the low-to-mid frequency band, while high-frequency components contain a greater proportion of aliased residuals. Based on this insight, we propose SALT (Spectral perturbation based Active Learning for Tiny Object Detection), which applies adaptive low-pass filtering to the feature map and compares predictions before and after filtering, revea
    
[^182]: FIRE：面向实时视觉对抗的故障知情恢复后训练

    FIRE: Failure-Informed REcovery Post-Training for Real-Time Visual Combat

    [https://arxiv.org/abs/2612.29995](https://arxiv.org/abs/2612.29995)

    本文提出FIRE闭环后训练框架，将策略在真实交互中持续出现的失败转化为人类示范采集的课程与恢复库，从而为实时视觉对抗任务提供精准靶向的人类监督。

    

    实时视觉对抗任务揭示了人类示范数据的采集方式与学习策略所需监督位置之间的不匹配。专家数据通常以开环方式采集，侧重于成功轨迹，导致由策略自身引发的失败状态在数据中代表性不足。随着策略不断演进，这些缺陷也会随之转移，使得额外采集通用示范数据的效率越来越低。我们主张，后训练应当反过来在策略经验与人类数据采集之间形成闭环，利用策略在执行中产生的失败来确定接下来需要演示什么。我们提出FIRE：故障知情恢复后训练，这是一个闭环框架，能够将策略持续演变的失败转化为人类监督的课程。一个多模态教练将反复出现的失败转化为可执行的恢复请求。所生成的示范数据被组织为一个恢复库，并根据所遇到的失败模式进行检索。

    arXiv:2612.29995v1 Announce Type: cross  Abstract: Real-time visual combat exposes a mismatch between how human demonstrations are collected and where a learned policy needs supervision. Expert data are typically collected open loop and emphasize successful trajectories, leaving policy-induced failure states underrepresented. As the policy evolves, these deficiencies also shift, making additional generic demonstrations increasingly inefficient. We argue that post-training should instead close the loop between policy experience and human data acquisition, using rollout failures to determine what should be demonstrated next. We introduce FIRE: Failure-Informed REcovery Post-Training, a closed-loop framework that turns the policy's evolving failures into a curriculum for human supervision. A multimodal coach translates recurring failures into actionable recovery requests. The resulting demonstrations are organized in a recovery library and retrieved according to the encountered failure mo
    
[^183]: R3DBridge：用于3D修复的结构化潜变量桥接框架

    R3DBridge: Structured-Latent Bridge for 3D Restoration

    [https://arxiv.org/abs/2612.29992](https://arxiv.org/abs/2612.29992)

    R3DBridge提出首个在结构化潜变量（SLAT）空间上的桥接框架，通过直接从退化3D资产出发并在预训练生成器的两个生成阶段之间传输，在保留先验知识的同时实现了统一的3D修复。

    

    我们提出了R3DBridge，这是首个在完整结构化潜变量（SLAT）表示空间上运行的桥接框架，将预训练的图像到3D生成器适配用于统一的3D修复任务。诸如TRELLIS之类的生成器通过两阶段从噪声中采样结构化潜变量来构建带纹理的3D资产：第一阶段生成稀疏体素结构，第二阶段生成逐体素潜变量。然而，我们通常已经拥有处于退化状态的此类资产，希望对其进行修复完善而非重新生成。R3DBridge不从噪声重新生成目标、将输入仅作为辅助条件，而是从输入本身出发，将其在两个阶段之间进行传输，每个桥接均由预训练生成器初始化，从而使先验知识得以延续。由于退化资产并非有效的SLAT源，我们提出了若干设计来构建位于流形上的潜变量源，包括轻量级编码器适配器、活跃体素置信度机制，以及为输入未覆盖体素提供的中性编码。通过联合训练……（原文在此处截断）

    arXiv:2612.29992v1 Announce Type: cross  Abstract: We introduce R3DBridge, the first bridge framework over the full structured latent (SLAT) representation space, adapting a pretrained image-to-3D generator for unified 3D restoration. Generators like TRELLIS build a textured asset by sampling a structured latent from noise in two stages, first a sparse voxel structure and then a per-voxel latent. Yet we often already hold such an asset in degraded form and want to polish it rather than make a new one. Instead of regenerating the target from noise and treating the input as a side condition, R3DBridge starts from the input and transports it across both stages, each bridge initialized from the pretrained generator so its prior carries over. A degraded asset is not a valid SLAT source, so we propose several designs to build an on-manifold latent source, including a light encoder adapter, an active-voxel confidence, and a neutral code for the voxels the input never covers. Trained jointly a
    
[^184]: 掩码视频-动作预测

    Masked Video-Action Prediction

    [https://arxiv.org/abs/2612.29977](https://arxiv.org/abs/2612.29977)

    本文提出视频-动作联合预测器（VAJP），用单一双向Transformer通过掩码填充统一了视频预测、动作推断与规划三种任务，使规划成为掩码推断而非搜索。

    

    动作不仅仅是世界模型的条件，它们本身就是被建模世界的一部分。当今的潜在世界模型只学习单一映射：给定当前帧和一个动作，预测下一帧。要推断转换背后的动作需要一个单独的逆动力学模型，而规划则需要策略头或成千上万次采样推演。我们提出了视频-动作联合预测器（VAJP），它将轨迹表示为帧与动作交错的一个序列，并训练一个单一的双向Transformer来填补任何被掩码的内容。掩码未来即得到前向预测，掩码动作即得到动作推断，而只保留起点和目标即得到规划：一个模型，不同的掩码。因此，规划变成了掩码推断而非搜索。然而，朴素的联合训练会退化为“动作盲视”：模型能够准确预测帧，但其预测对动作变得不敏感……（摘要此处被截断）

    arXiv:2612.29977v1 Announce Type: cross  Abstract: Actions are not merely conditions of a world model; they are part of the world being modeled. Today's latent world models learn a single mapping: given the current frame and an action, predict the next frame. Inferring the action behind a transition then needs a separate inverse dynamics model, and planning needs a policy head or thousands of sampled rollouts. We introduce the Video-Action Joint Predictor (VAJP), which writes a trajectory as one interleaved sequence of frames and actions and trains a single bidirectional Transformer to fill in whatever is masked. Masking the future gives forward prediction, masking the actions gives action inference, and keeping only the start and the goal gives planning: one model, different masks. Planning thus becomes masked inference rather than search. Naive joint training, however, collapses into action blindness: the model predicts frames accurately while its predictions become insensitive to th
    
[^185]: OS原生智能体：动态移动世界中的自主任务管理

    OS-Native Agents: Autonomous Task Management in the Dynamic Mobile World

    [https://arxiv.org/abs/2612.29976](https://arxiv.org/abs/2612.29976)

    该论文提出“OS原生智能体”的新范式，将智能体嵌入操作系统的原生状态、能力与信任机制中，使其能够在持续变化的移动环境中实现自主的跨应用任务管理。

    

    移动智能体可以代表用户执行日益广泛的任务。然而，在智能体完成操作之后，移动世界仍在持续变化：应用与系统状态不断演进，新信息不断到来，用户也会修改自己的计划。在传统的移动交互中，操作系统负责传递相关变化并管控对设备资源的访问，而用户则决定哪些进行中的任务需要关注，以及如何跨应用作出响应。自主任务管理将这种协调工作委托给智能体，这需要操作系统在交互层面提供支持：及时获取相关变化、高效的跨应用能力，以及在用户授权下的执行。因此，我们提出了OS原生智能体，它们被操作系统识别，并集成到其原生的状态、能力和信任机制之中。OS原生智能体能够在变化发生时实时接收变化，并将每条变化路由到其所关联的任务……

    arXiv:2612.29976v1 Announce Type: new  Abstract: Mobile agents can perform an increasingly broad range of tasks on behalf of users. Yet the mobile world continues to change after an agent has acted: application and system states evolve, new information arrives, and users revise their plans. In conventional mobile interaction, the operating system (OS) delivers relevant changes and governs access to device resources, while users decide which ongoing tasks require attention and how to respond across applications. Autonomous task management delegates this coordination to the agent, which requires OS support across interactions: timely access to relevant changes, efficient cross-application capabilities, and execution under user authorization. We therefore introduce OS-native agents, which are recognized by the operating system and integrated into its native state, capability, and trust mechanisms. An OS-native agent receives changes as they happen, routes each change to the task it concer
    
[^186]: SafeDarwin：面向视觉语言模型的上下文条件化安全记忆的锚定进化

    SafeDarwin: Anchored Evolution of Context-Conditioned Safety Memory for Vision-Language Models

    [https://arxiv.org/abs/2612.29966](https://arxiv.org/abs/2612.29966)

    提出无需训练的SafeDarwin框架，通过成对内容评判器与锚定进化机制，进化出上下文条件化的安全策略种群，解决视觉语言模型因“不适应记忆复用”导致的误拒或误答问题。

    

    情境化安全要求视觉语言模型能够拒绝有害请求，同时不过度拒绝与之相似的良性请求。自反思记忆通过从历史输入中检索经验教训来调整模型行为，但这种指导可能会破坏那些在没有记忆辅助时本来正确的答案。我们将这种失败称为“不适应记忆复用”（maladaptive memory reuse）。配对比较表明，这些失败与跨上下文检索以及源自失败响应的经验教训有关。为解决这一问题，我们提出了SafeDarwin——一个无需训练的框架，它进化出一个紧凑的上下文条件化安全策略种群，每个策略都明确定义了其何时适用、何时不适用以及应如何响应。我们引入了成对内容评判器作为无标签、仅做决策的适应度函数，其胜、平或负的判定既用于选择最终输出，也用于筛选存活的策略。我们进一步设计了锚定进化机制，将种群成员资格与输出的可用性解耦。

    arXiv:2612.29966v1 Announce Type: new  Abstract: Contextual safety requires vision-language models to refuse harmful requests without over-refusing their benign look-alikes. Self-reflective memory adapts this behavior by retrieving lessons from past inputs, but such guidance can break answers that are correct without memory. We term this failure maladaptive memory reuse. Paired comparisons associate these failures with cross-context retrieval and with lessons derived from failed responses. To address this, we propose SafeDarwin, a training-free framework that evolves a compact population of context-conditioned safety strategies, each explicitly defining when it applies, when it does not, and how to respond. We introduce a pairwise content judge as a label-free, decision-only fitness function whose win, tie or loss verdicts select both the final output and the surviving strategies. We further design anchored evolution, which decouples population membership from output availability. New 
    
[^187]: 藏于寻常片段之中：通过组合式环境注入对基于LVLM的具身智能体实施越狱攻击

    Hidden in Plain Pieces: Jailbreaking LVLM-based Embodied Agents via Compositional Environment Injection

    [https://arxiv.org/abs/2612.29963](https://arxiv.org/abs/2612.29963)

    该论文提出CoEnv——一种组合式环境注入攻击方法，通过将分解后的恶意查询写入多模态环境，利用感知混淆、认知结构偏向和行动安全对齐失衡三类漏洞，实现针对基于LVLM的具身智能体的黑盒越狱攻击。

    

    大型视觉语言模型（LVLM）被广泛集成于具身智能体中，以提升其多模态理解与规划能力，而近期研究也越来越多地探索越狱攻击以揭示其安全漏洞。然而，现有方法尚未系统研究多模态环境如何影响具身LVLM的安全性，尤其是当看似无害的环境线索组合起来共同传达恶意意图时。为填补这一空白，我们提出了一种黑盒、可泛化且易于部署的越狱方法——CoEnv，这是一种新颖的组合式环境注入攻击，通过将分解后的恶意查询写入环境中来攻破具身LVLM。具体而言，我们在感知、认知和行动三个阶段利用了三个漏洞来实现攻击：（i）多模态感知混淆，（ii）偏向结构的认知，（iii）不平衡的行动安全对齐。

    arXiv:2612.29963v1 Announce Type: new  Abstract: Large Vision-Language Models (LVLMs) are widely integrated into embodied agents to improve multimodal understanding and planning capabilities, and recent research has increasingly explored jailbreak attacks to reveal their vulnerabilities. However, existing methods have not systematically investigated how multimodal environments affect the safety of embodied LVLMs, particularly when seemingly benign environmental cues combine to convey malicious intent. To bridge this gap, we propose a black-box, generalizable, and easily deployable jailbreak method termed CoEnv, a new compositional environment injection attack that writes decomposed malicious queries in the environment to compromise embodied LVLMs. Specifically, three vulnerabilities are exploited to achieve our attack across perception, cognition, and action stages: (i) multimodal perception confusion, (ii) structure-biased cognition, and (iii) imbalanced action safety alignment. Furth
    
[^188]: SpadeTS：面向多元时间序列预测的稳定模式引导延迟估计

    SpadeTS: Stable Pattern-Guided Delay Estimation for Multivariate Time Series Forecasting

    [https://arxiv.org/abs/2612.29960](https://arxiv.org/abs/2612.29960)

    SpadeTS提出了一种稳定模式引导的延迟估计框架，通过传播延迟图与周期性延迟偏置两个模块显式建模变量间传播结构和变量内周期性，从而提升多元时间序列预测的准确性。

    

    多元时间序列预测支撑着从交通流量预测、能源管理到空气质量监测等诸多应用。准确的预测不仅需要建模变量之间依赖关系的强度，还需要建模这些依赖关系生效时的延迟。然而，现有方法通常从瞬时观测中估计延迟效应，忽略了支配延迟如何产生并随时间持续存在的稳定结构。为解决这一局限，我们提出了SpadeTS，一个稳定模式引导的延迟估计框架，通过显式融合变量间传播结构与变量内周期性来建模延迟效应。具体而言，我们引入了两个模块：传播延迟图，用于识别变量间稀疏且特定于变量对的滞后，并自适应地建模其带符号效应；以及周期性延迟偏置，用于对……（原文摘要在此处截断）

    arXiv:2612.29960v1 Announce Type: new  Abstract: Multivariate time series forecasting underpins applications ranging from traffic flow prediction and energy management to air quality monitoring. Accurate prediction requires modeling not only the strength of dependencies among variables, but also the delays at which these dependencies take effect. Existing methods, however, often estimate delay effects from instantaneous observations, overlooking the stable structures that govern how delays emerge and persist over time. To address this limitation, we propose \textbf{SpadeTS}, a stable pattern-guided delay estimation framework that models delay effects by explicitly incorporating inter-variable propagation structures and intra-variable periodicity. Specifically, we introduce two modules: a \textbf{Propagation Delay Graph}, which identifies sparse and pair-specific lags across variables and adaptively models their signed effects; and a \textbf{Periodic Delay Bias}, which partitions the in
    
[^189]: Canvas-VLN：从未来规划到基于执行的记忆——面向视觉语言导航

    Canvas-VLN: From Future Plans to Execution-Grounded Memories for Vision-Language Navigation

    [https://arxiv.org/abs/2612.29957](https://arxiv.org/abs/2612.29957)

    Canvas-VLN 提出统一的画布-轨迹导航框架，让像素轨迹同时充当监督目标、在线规划和导航记忆，并通过将智能体实际执行的路径点重投影到历史锚点图像上构建门控执行轨迹记忆，从而在统一表示空间中融合未来规划与过去的执行经验。

    

    视觉语言导航（VLN）要求智能体在连续环境中依据自然语言指令做出长时程的闭环决策。现有的基于轨迹的方法通常将轨迹视为一次性的动作输出，而使用原始观测序列或文本形式的动作块来表示历史上下文，导致未来规划与过去的执行经验处于不同的表示空间之中。我们提出 Canvas-VLN，这是一个统一的画布-轨迹导航框架，其中像素轨迹承担三种角色：监督目标、在线规划以及导航记忆。模型在当前导航画布上预测未来的像素轨迹，随后由局部控制器执行该预测轨迹的一小段前缀；接着，智能体实际走过的路径点会被重新投影到历史锚点图像上，以构建门控执行轨迹记忆。

    arXiv:2612.29957v1 Announce Type: new  Abstract: Vision-and-Language Navigation (VLN) requires an agent to make long-horizon, closed-loop decisions in continuous environments by following natural-language instructions. Existing trajectory-based approaches typically treat trajectories as disposable action outputs, while representing historical context using sequences of raw observations or textual action chunks. Consequently, future planning and past execution experience reside in different representation spaces. We present Canvas-VLN, a unified canvas-trajectory navigation framework in which pixel trajectories serve three roles: supervision targets, online plans, and navigation memory. The model predicts a future pixel trajectory on the current navigation canvas, and a local controller executes a short prefix of the predicted trajectory. The waypoints actually traversed by the agent are then reprojected onto historical anchor images to construct a Gated Execution-Trajectory Memory. Thi
    
[^190]: 选项轮换能修正哪些答案？医学视觉语言模型微调后的参照依赖收益

    Which Answers does Option Rotation fix? Reference-dependent Gains after Medical VLM Fine-tuning

    [https://arxiv.org/abs/2612.29955](https://arxiv.org/abs/2612.29955)

    该研究揭示医学视觉语言模型微调后的选项顺序轮换聚合虽能整体提升测试分数（+2.30个百分点），但仅能恢复少数微调退化错误、却会丢失大量微调新增的正确答案，且其收益高度依赖于所选的参照顺序。

    

    跨选项顺序聚合答案可以提升模型的测试分数，但它能否同时保留模型在微调阶段获得的特定答案？我们在2000道五选项MedXpertQA-MM题目上追踪了两个连续的决策过程：首先从Qwen2.5-VL-3B模型到其PMC-VQA适配版本，然后从适配模型的原始回答到五个循环顺序上的聚合结果。聚合修正了174个错误并引入了128个新错误，净增益为2.30个百分点（95%区间为0.60至4.00）。然而，它仅恢复了242个微调退化中的70个，同时丢失了245个微调新增正确答案中的106个。在这487道题目上，聚合相对于原始顺序损失了36个正确回答，但相对于随机均匀选取的单一顺序，期望上获得32.2的增益。当我们将原始顺序仅保留用于分组、合并其余四个顺序时，其结果仍比这些单顺序的均值高出4.21分。在规模较小的四选项医学数据集上，相应的对比结果尚不确定。

    arXiv:2612.29955v1 Announce Type: new  Abstract: Aggregating answers across option orders can raise a model's test score. Does it also preserve the specific answers acquired during fine-tuning? We trace two successive decisions on 2,000 five-choice MedXpertQA-MM items, first from Qwen2.5-VL-3B to its PMC-VQA adaptation and then from the adapted model's original response to an aggregate over five cyclic orders. The aggregate corrects 174 errors and introduces 128, a gain of 2.30 percentage points (95% interval 0.60 to 4.00). Yet it recovers only 70 of 242 fine-tuning regressions while losing 106 of 245 newly correct answers. On these 487 items, the aggregate loses 36 correct responses against the original order but gains 32.2 in expectation against a uniformly selected single order. When we reserve the original order for grouping alone, pooling the other four orders still beats their single-order mean by 4.21 points. The corresponding contrast is uncertain on a smaller four-choice medic
    
[^191]: EnactPhys：在视频扩散中执行演化的物理过程

    EnactPhys: Executing Evolving Physical Processes in Video Diffusion

    [https://arxiv.org/abs/2612.29952](https://arxiv.org/abs/2612.29952)

    提出EnactPhys视频扩散架构，通过显式建模状态介导的物理过程执行来实现参数驱动的物理控制，并在新基准PhysDelta上以15.0%–37.7%的提升全面超越最强基线。

    

    视频生成中的物理控制需要将用户指定的参数转化为相应的运动响应。这些响应产生于一个演化的物理过程，其中参数的效果依赖于当前状态。现有的参数条件化方法在很大程度上将这一中间过程保持为隐式。受此任务结构的启发，我们提出了EnactPhys，一种用于状态介导的物理过程执行的视频扩散架构。在我们的刚体实例化中，物体状态通过参数条件化的更新和物体间的相互作用而演化。我们还提出了PhysDelta，一个在仿真和匹配的真实世界实验中联合测量物理控制准确性与选择性的基准。EnactPhys在PhysDelta的全部四个控制指标上均位居第一，相比每个指标的最强基线提升了15.0%–37.7%，同时保持了具有竞争力的视频质量和物理合理性。

    arXiv:2612.29952v1 Announce Type: cross  Abstract: Physical control in video generation requires translating user-specified parameters into corresponding motion responses. These responses arise through an evolving physical process in which parameter effects depend on the current state. Existing parameter-conditioning approaches leave this intermediate process largely implicit. Motivated by this task structure, we introduce EnactPhys, a video diffusion architecture for state-mediated physical-process execution. In our rigid-body instantiation, object states evolve through parameter-conditioned updates and inter-object interactions. We also introduce PhysDelta, a benchmark that jointly measures the accuracy and selectivity of physical control in simulation and matched real-world experiments. EnactPhys leads all four PhysDelta control metrics, improving over the strongest baseline for each metric by 15.0%--37.7%, while maintaining competitive video quality and physical plausibility. It ac
    
[^192]: 基于数据合成的LLM自动评分量规优化

    Rubric Optimization for LLM-Based Automated Grading with Data Synthesis

    [https://arxiv.org/abs/2612.29950](https://arxiv.org/abs/2612.29950)

    该论文提出RODS优化范式，利用LLM生成能力合成学生作答作为补充数据，结合基于一致性的优化机制和生成对抗质量控制模块，解决了标注稀缺条件下自动评分量规优化效果受限的问题。

    

    大语言模型（LLM）凭借其强大的指令遵循和推理能力，近年来已成为自动评分的一种有前景的方法。近期研究探索了利用带有标注的学生作答来自动优化评分量规，以解决量规质量问题。然而，其有效性往往受限于标注数据的稀缺。在本工作中，我们提出了一种新的优化范式RODS，利用LLM的生成能力来合成作答作为补充数据，使现有的量规优化方法能够在标注有限的情况下稳健运行。为了缓解合成标签中的噪声，我们设计了一种基于一致性的优化机制。我们进一步引入了基于生成对抗的质量控制（GAQC）模块，以提高合成样本的保真度，减少分布偏移，并增强与真实学生作答的 aligned 一致性。此外，我们还集成了……（原文摘要在此处截断）

    arXiv:2612.29950v1 Announce Type: new  Abstract: Large language models (LLMs) have recently emerged as a promising approach for automatic grading (AG) due to their strong instruction-following and reasoning abilities. Recent work has explored automatic rubric optimization using labeled student responses to address rubric quality issues. However, its effectiveness is often limited by the scarcity of annotations. In this work, we propose a new optimization paradigm, RODS, which leverages the generative capabilities of LLMs to synthesize responses as supplementary data, enabling existing rubric optimization methods to perform robustly under limited-label settings. To mitigate noise in synthetic labels, we design a consistency-based optimization mechanism. We further introduce a generative adversarial-based quality control (GAQC) module to improve the fidelity of synthetic samples, reducing distribution shift and enhancing alignment with real student responses. In addition, we integrate bo
    
[^193]: 基于机器学习的物理引导光谱融合方法：利用Landsat-8影像进行冰川检测

    Machine Learning-Based Physics-Guided Spectral Fusion for Glacier Detection Using Landsat-8 Imagery

    [https://arxiv.org/abs/2612.29946](https://arxiv.org/abs/2612.29946)

    该论文提出一种基于机器学习的物理信息光谱融合方法，通过自主光谱指数融合选择（ASFS）技术自动筛选有效光谱指数组合来区分冰川与非冰川表面，在格陵兰地区取得了接近GIMP参考数据的检测精度。

    

    监测极地地区的冰川对于理解冰冻圈动态和海平面上升至关重要。然而，由于季节变化、大气效应以及冰川冰与其他土地覆盖类型之间的光谱相似性，基于卫星的冰川分割仍然具有挑战性。此外，代表异构极地环境的大型标注数据集的稀缺也限制了相关研究的进展。我们提出了一种物理信息光谱融合方法用于冰川分割。该方法结合了自主光谱指数融合选择（ASFS）技术，通过评估候选光谱指数组合，确定能够有效区分冰川与非冰川表面的融合方案。在留出的格陵兰空间测试区块上，该方法达到0.786的精确率和0.894的召回率；其预测的冰川覆盖比例（2.73%）接近格陵兰冰盖制图项目（GIMP）参考数据中2.40%的冰覆盖比例。

    arXiv:2612.29946v1 Announce Type: cross  Abstract: Monitoring glaciers in polar regions is essential for understanding cryosphere dynamics and sea-level rise. However, satellite-based glacier segmentation remains challenging because of seasonal variation, atmospheric effects, and spectral similarities between glacier ice and other land-cover types. Progress is also limited by the scarcity of large annotated datasets representing heterogeneous polar environments. We propose a physics-informed spectral-fusion method for glacier segmentation. It incorporates Autonomous Spectral Index Fusion Selection (ASFS), which evaluates candidate spectral-index combinations to identify an effective fusion for distinguishing glacier from non-glacier surfaces. On held-out Greenland spatial blocks, the method achieves 0.786 precision and 0.894 recall; its predicted glacier-positive proportion (2.73%) is close to the 2.40% ice proportion in the Greenland Ice Mapping Project (GIMP) reference. It also achie
    
[^194]: 布尔格上的多模态融合：从局部上下文依赖到全局高阶交互

    Multimodal Fusion on the Boolean Lattice: From Local Context Dependence to Global Higher-Order Interactions

    [https://arxiv.org/abs/2612.29940](https://arxiv.org/abs/2612.29940)

    提出在布尔格上形式化多模态融合的方法LatFuse，通过自底向上构建每个模态子集的融合表示，将局部上下文依赖结构化为全局高阶交互作用，在多组学分类、情感分析和语义分割等基准上全面超越最强基线。

    

    在多模态融合中，一个模态的边际贡献可能依赖于已经存在的模态组合，这一组合定义了它的上下文。将融合视为模态子集上的向量值集合函数表明，这种上下文依赖等价于二阶或更高阶的交互作用。因此，我们在模态子集的布尔格上发展了一种多模态融合的表述方法，通过结构化局部上下文依赖来捕获全局高阶交互作用。基于这一表述，我们提出了LatFuse，它在布尔格上以自底向上的方式为每个模态子集构建融合表示，并将单模态扩展作为可复用的融合单元。在包含三个或四个模态、涵盖多组学分类、情感分析和语义分割的四个基准测试中，LatFuse在所有任务指标上都优于最强的基线方法。通过构建每个（原文在结尾处被截断）

    arXiv:2612.29940v1 Announce Type: new  Abstract: In multimodal fusion, a modality's marginal contribution can depend on the combination of modalities already present, which defines its context. Viewing fusion as a vector-valued set function over modality subsets shows that this context dependence is equivalent to interactions of order two or higher. We therefore develop a formulation of multimodal fusion on the Boolean lattice of modality subsets, capturing global higher-order interactions by structuring local context dependence. Building on this formulation, we introduce LatFuse, which constructs fused representations for each subset of modalities in a bottom-up manner on the Boolean lattice, using single-modality extensions as reusable units for fusion. Across four benchmarks comprising three or four modalities and spanning multiomics classification, sentiment analysis, and semantic segmentation, LatFuse outperforms the strongest baselines on all task metrics. By constructing every s
    
[^195]: 基于严格正则评分的决策感知贝叶斯主动学习

    Decision-Aware Bayesian Active Learning with Strictly Proper Scores

    [https://arxiv.org/abs/2612.29920](https://arxiv.org/abs/2612.29920)

    该论文提出 DUSAL 框架，将归一化贝叶斯决策价值融入严格正则评分，使贝叶斯主动学习在评估标注价值时同时考虑预测改进与决策后悔，从而在分类任务中有效降低决策后悔。

    

    一个能显著改进概率估计的标签，可能并不会改变首选动作。那么贝叶斯主动学习者应如何评价一个能改变决策的较小改进？我们提出了面向分类任务的 DUSAL 框架，其中动作集合是有限的，且每个动作与结果都对应明确的效用。DUSAL-Hard 在严格正则评分的势函数中加入归一化的贝叶斯决策价值，所得评分在期望意义上以预测散度与按比例缩放的决策后悔之和来惩罚错误报告的概率。在所述凸类范围内，该恒等式在仿射项范围内唯一确定了这种增强形式。在精确贝叶斯更新下，标签的价值可分解为期望预测改进与基于新信息采取行动的期望价值两部分。DUSAL-Soft 还能够区分那些不改变首选动作的更新。在受控的有限模型中，这些机制降低了决策后悔，并揭示了一种权衡（原文摘要在此处截断）。

    arXiv:2612.29920v1 Announce Type: cross  Abstract: A label that substantially improves a probability estimate may leave the preferred action unchanged. How should a Bayesian active learner value a smaller improvement that changes the decision? We introduce DUSAL for classification with a finite set of actions and a specified utility for each action and outcome. DUSAL-Hard adds normalized Bayes value to the potential of a strictly proper score. The resulting score penalizes misreported probabilities in expectation by the sum of predictive divergence and scaled decision regret. Within the stated convex class, this identity determines the augmentation up to affine terms. Under exact Bayesian updating, the value of a label separates into expected predictive improvement and the expected value of acting on the new information. DUSAL-Soft can also distinguish updates that leave the preferred action unchanged. In controlled finite models, these mechanisms reduce decision regret and expose a tr
    
[^196]: ASPIRE：一种基于广义Schur补吸收的权重空间编程系统

    ASPIRE: A Weight-Space Programming System via Generalized Schur-Complement Absorption

    [https://arxiv.org/abs/2612.29914](https://arxiv.org/abs/2612.29914)

    ASPIRE提出了一个基于广义Schur补吸收的权重空间编程框架，通过识别预训练神经网络中的功能冗余神经元并计算补偿性权重更新，实现新行为的精确写入同时保留现有能力。

    

    我们提出了ASPIRE，一个用于权重空间编程的数学框架，它利用Schur补来发现并利用预训练神经网络中的功能冗余。深度神经网络长期以来被视为黑盒，其学习到的能力分布并纠缠在数百万甚至数十亿个参数之中。即使能够完全访问其权重，仍然难以确定新行为可以写入何处、相应的权重应如何修改，以及如何保留已有能力。我们的关键洞察是：即使是完全活跃的神经元，当它们的集体贡献能够被其他神经元重构时，也可能在功能上是冗余的。基于这一观察，我们开发了广义Schur补吸收，它量化了腾出所选神经元的代价，并计算补偿性的权重更新，以在指定的局部条件下最小化重构误差。

    arXiv:2612.29914v1 Announce Type: new  Abstract: We propose ASPIRE, a mathematical framework for weight-space programming that uses the Schur complement to uncover and exploit functional redundancy in pretrained neural networks. Deep neural networks have long been regarded as black boxes, with their learned capabilities distributed and entangled across millions or billions of parameters. Even with full access to their weights, it remains difficult to determine where a new behavior can be written, how the corresponding weights should be modified, and how existing capabilities can be preserved. Our key insight is that even fully active neurons can be functionally redundant when their collective contribution can be reconstructed by other neurons. Building on this observation, we develop Generalized Schur-Complement Absorption (G-Schur), which quantifies the cost of vacating selected neurons and computes compensatory weight updates that minimize reconstruction error under a specified local
    
[^197]: 将自然语言治理编译为AI智能体的可执行执行系统

    Compiling Natural Language Governance into Executable Enforcement Systems for AI Agents

    [https://arxiv.org/abs/2612.29911](https://arxiv.org/abs/2612.29911)

    提出一个环境感知框架，将自然语言治理策略编译为可执行的Cedar形式化授权策略，在20个领域共1.2万条策略上实现了98.9%的模式有效编译率和92.6%的闭环授权准确率。

    

    AI智能体的自主性在生产环境中必须保持在组织、安全、隐私和运营约束之内。由于策略决策可能依赖于智能体环境的各种层面，例如工具参数、用户属性、会话状态以及从智能体输入或输出中提取的语义信号，仅依靠自然语言指令或直接的策略到代码转换不足以实现可靠的治理执行。我们提出了一个环境感知框架，该框架首先构建与策略相关的智能体环境，并在其上生成自然语言治理策略。给定一个策略及其环境，我们的编译器随后构建执行所需的信息，并将该策略翻译为可执行的Cedar策略，Cedar是一种用于编写策略的形式化授权语言。在20个领域和1.2万条策略上，我们的框架实现了98.9%的模式有效编译率和92.6%的闭环授权准确率。

    arXiv:2612.29911v1 Announce Type: new  Abstract: AI agentic autonomy must remain within organizational, safety, privacy, and operational constraints while in production. As policy decisions may depend on various surfaces of the agent environment, e.g., tool arguments, user attributes, session state, and semantic signals derived from agent inputs or outputs, natural-language instructions or direct policy-to-code translation alone are inadequate for reliable governance enforcement. We present an environment-aware framework that first constructs policy-relevant agent environments and generates natural-language governance policies over them. Given a policy and its environment, our compiler then builds the information needed for enforcement and translates the policy into executable Cedar, a formal authorization language to write policies. Across 20 domains and 12k policies, our framework achieves 98.9\% schema-valid compilation and 92.6\% closed-loop authorization accuracy and shows that re
    
[^198]: EventVLA：当动作遇见世界

    EventVLA: Where Actions Meet the World

    [https://arxiv.org/abs/2612.29910](https://arxiv.org/abs/2612.29910)

    EventVLA通过为每条机械臂添加一个仅52.8万参数的轻量级辅助预测头，从共享多模态前缀预测下一个夹爪事件的世界坐标系3D工具中心点位置，将连续VLA训练的监督重点从重复的空域移动转移到抓取、放置等关键物理接触交互上。

    

    arXiv:2612.29910v1 公告类型：交叉 摘要：连续视觉-语言-动作（VLA）策略已将模仿学习扩展到大规模操作数据集，然而仅依靠短时程动作块进行训练，会将大部分监督信号耗费在重复的自由空间移动上，而非物理接触上。实际上，一个操作回合是围绕一小组离散的空间交互序列组织的：到达某个三维点并张开或闭合夹爪以完成抓取、放置、插入或紧固，而中间帧仅仅是把一个端点连接到下一个端点。我们提出了EventVLA，它将这些夹爪事件转变直接作为辅助空间目标引入连续VLA训练中。对于每条机械臂，EventVLA独立地识别下一个演示的夹爪事件，并训练一个轻量级预测头（52.8万参数，仅占策略的0.023%，零新增前缀token），从共享的多模态前缀中预测该事件在世界坐标系下的三维工具中心点（TCP）位置。流匹配动……

    arXiv:2612.29910v1 Announce Type: cross  Abstract: Continuous vision-language-action (VLA) policies have scaled imitation learning to large manipulation datasets, yet training them solely on short-horizon action chunks spends most supervision on repetitive free-space transit rather than physical contact. In practice, a manipulation episode is organized around a small sequence of discrete spatial interactions: reaching a 3D point and closing or opening the gripper to grasp, place, insert, or fasten, while intermediate frames simply connect one endpoint to the next. We introduce EventVLA, which brings these gripper transitions directly into continuous VLA training as auxiliary spatial targets. For each arm independently, EventVLA identifies the next demonstrated gripper event and trains a lightweight head (528k parameters, 0.023% of the policy, zero added prefix tokens) to predict its world-frame 3D tool-center-point (TCP) position from the shared multimodal prefix. The flow-matching act
    
[^199]: 界定幻象：基于溯源的入侵检测中精度膨胀、可复现性与鲁棒性的形式化与实证分析

    Bounding the Illusion: A Formal and Empirical Account of Precision Inflation, Reproducibility, and Robustness in Provenance-Based Intrusion Detection

    [https://arxiv.org/abs/2612.29907](https://arxiv.org/abs/2612.29907)

    本文首次为基于溯源的入侵检测中“两跳匹配”评估惯例导致的精度膨胀推导出无分布的理论界（膨胀因子至少为一，上界为两跳邻域平均大小除以召回率），并通过四个检测器的实证评估量化了宽松匹配与严格节点级匹配之间的性能差异。

    

    基于溯源的入侵检测系统在DARPA基准测试上通常报告0.90以上的精确率。许多检测器只有在攻击在系统中传播之后才能识别攻击，因此其警报可能指向邻近节点而非攻击节点本身。因此，若干研究将落在真实攻击节点两跳范围内的检测视为正确检测。本文研究了这一评估惯例对所报告检测性能的影响。我们推导了在两跳匹配下精确率膨胀的无分布理论界：膨胀因子始终至少为一，其上界由真实攻击节点周围两跳邻域的平均大小除以检测器的召回率所限定，且无需对攻击节点在图中的分布方式做任何假设。我们还评估了四个入侵检测器在两跳匹配和严格节点级匹配下的表现，以量化两种评估方式之间的差异。

    arXiv:2612.29907v1 Announce Type: cross  Abstract: Provenance-based intrusion detection systems often report precision above 0.90 on DARPA benchmarks. Many detectors identify attacks only after they have propagated through the system, so their alerts may point to nearby nodes rather than the attack node itself. Several studies therefore consider a detection correct if it falls within two hops of a ground-truth attack node. This paper investigates the impact of this evaluation convention on reported detection performance. We derive a distribution-free bound on precision inflation under two-hop matching: the inflation factor is always at least one, and is bounded above by the mean size of the two-hop neighborhood around a ground-truth attack node, divided by the detector's recall, with no assumption needed about how attack nodes are distributed in the graph. We also evaluate four intrusion detectors under both two-hop matching and strict node-level matching to quantify the difference bet
    
[^200]: AuthDiff：测量与约束LLM智能体中的授权漂移

    AuthDiff: Measuring and Constraining Authorization Drift in LLM Agents

    [https://arxiv.org/abs/2612.29904](https://arxiv.org/abs/2612.29904)

    该论文定义了LLM智能体中的“授权漂移”问题，即策略在无受信任授权支持下通过连续更新允许了最初被拒绝的请求，并提出AuthDiff工具通过对比更新前后的决策、检查策略扩展并在线拦截可疑更新来测量和约束这种漂移。

    

    LLM智能体在执行过程中会更新其授权策略，以适应工具结果所揭示的任务需求。现有的智能体安全评估主要关注攻击成功率和任务完成情况，而对策略本身的变化缺乏测量。我们识别并定义了授权漂移：即在缺乏受信任授权支持的情况下，连续的策略更新允许了最初被拒绝的请求。漂移可能导致监控器允许超出初始授权边界的后续消息、文件更改或传输，即使任务成功且注入攻击失败也可能发生。我们提出了AuthDiff来测量和约束漂移。AuthDiff通过比较每次更新前后对相同请求的决策，依据初始策略和受信任授权来检查策略扩展，并使用在线防护机制拒绝被标记的更新。我们在两个动态授权系统Progent和DRIFT中观察到了漂移现象，且所有11个被评估的智能体模型均表现出漂移。

    arXiv:2612.29904v1 Announce Type: cross  Abstract: LLM agents update their authorization policies during execution to accommodate task requirements revealed by tool results. Existing agent-security evaluations focus on attack success rate and task completion, leaving changes to the policies themselves unmeasured. We identify and define authorization drift: successive policy updates permit requests that were initially denied, without a supporting trusted grant. Drift can make the monitor permit later messages, file changes or transfers beyond the initial authorization boundary, even when tasks succeed and injections fail. We introduce AuthDiff to measure and constrain drift. AuthDiff compares decisions on the same requests before and after each update, checks expansions against the initial policy and trusted grants, and uses an online guard to reject flagged updates. We observe drift in two dynamic authorization systems, Progent and DRIFT. All eleven evaluated agent models exhibit drift
    
[^201]: 基于仿真优化的强化学习快速奖励评估

    Fast Reward Evaluation in Reinforcement Learning via Simulation Optimization

    [https://arxiv.org/abs/2612.29901](https://arxiv.org/abs/2612.29901)

    该论文将强化学习中的奖励评估问题重构为运筹学中的仿真优化（序贯预算分配）问题，从而避免为每个候选奖励单独训练策略，实现计算成本大幅降低的快速奖励评估。

    

    强化学习（RL）在现代人工智能中扮演着日益关键的角色，包括决策任务和大语言模型（LLM）训练。在强化学习中，奖励函数决定了策略被优化以学习何种行为。在实践中，不同的候选奖励会导致显著不同的策略性能，这使得“奖励评估”对于选择能有效引导策略优化的奖励至关重要。然而，评估候选奖励通常需要为每个候选奖励训练一个单独的策略，产生巨大的计算成本，使奖励评估成为主要瓶颈。为应对这一挑战，我们将奖励评估重新构建为运筹学中的“仿真优化”问题，该领域研究在有限预算下的高效选择问题。在这一建模框架下，奖励评估被转化为一个序贯预算分配问题。随后，我们提出了F...（注：原始摘要内容在此处被截断，后续内容缺失）

    arXiv:2612.29901v1 Announce Type: new  Abstract: Reinforcement learning (RL) plays an increasingly critical role in modern artificial intelligence, including decision-making tasks and large language model (LLM) training. In RL, the reward function determines what behavior the policy is optimized to learn. In practice, different candidate rewards can lead to substantially different policy performance, making \emph{reward evaluation} crucial for selecting rewards that effectively guide policy optimization. However, evaluating candidate rewards often requires training a separate policy for each candidate, resulting in substantial computational cost and making reward evaluation a major bottleneck. To address this challenge, we reframe reward evaluation as a \emph{simulation optimization} problem in operations research, which studies efficient selection under limited budgets. Under this formulation, reward evaluation is cast as a sequential budget allocation problem. We then propose \emph{F
    
[^202]: ViRaD：基于几何一致性从视觉基础模型学习4D雷达语义

    ViRaD: Learning 4D Radar Semantics from Vision Foundation Model with Geometric Consistency

    [https://arxiv.org/abs/2612.29900](https://arxiv.org/abs/2612.29900)

    提出了首个以逐点粒度将视觉基础模型蒸馏到4D雷达的框架ViRaD，通过解决雷达点投影与图像区域之间的几何不一致性问题，实现训练时利用相机监督、推理时仅需雷达的鲁棒语义感知。

    

    4D雷达在恶劣天气和光照条件下的鲁棒感知方面极具吸引力，尤其是在仅依赖雷达进行推理的场景中。然而，由于雷达点云稀疏且噪声大、标注稀缺，学习逐点语义十分困难。同步的相机图像可以在训练阶段提供密集的监督信号，而推理时无需视觉输入，这促使人们将视觉基础模型的表征迁移到雷达上。然而，我们证明直接的点到像素蒸馏即使在多个数据集上扩大预训练规模，也无法超越从头训练的效果。其关键挑战在于几何不一致性：投影后的雷达回波点可能并不对应图像中描绘同一物理表面的区域，从而导致不可靠的视觉监督。我们提出了ViRaD，这是首个以逐点粒度将视觉基础模型蒸馏到4D雷达的框架，其结合了保点的稀疏雷达处理与几何一致性约束（摘要原文在此处截断）。

    arXiv:2612.29900v1 Announce Type: cross  Abstract: 4D radar is attractive for robust perception under adverse weather and lighting, particularly when radar-only inference is required. Yet learning per-point semantics is difficult because radar point clouds are sparse and noisy, while annotations are scarce. Synchronized camera images provide dense training-time supervision without requiring vision at inference, motivating the transfer of vision foundation model representations to radar. However, we show that direct point-to-pixel distillation fails to outperform training from scratch, even when pre-training is scaled across multiple datasets. The key challenge is geometric inconsistency: a projected radar return may not correspond to the image region depicting the same physical surface, resulting in unreliable visual supervision. We present ViRaD, the first framework to distil a vision foundation model into 4D radar at per-point granularity. ViRaD combines a point-preserving sparse rad
    
[^203]: Sandswap：面向毫秒级 AI Agent 沙箱的计算-磁盘解耦 tinyVM 池化架构

    Sandswap: Compute-Disk Decoupled tinyVM Pooling for Millisecond AI Agent Sandboxes

    [https://arxiv.org/abs/2612.29884](https://arxiv.org/abs/2612.29884)

    Sandswap 提出计算-磁盘解耦的 tinyVM 池化架构，通过常驻无状态 tinyVM 池和基于 virtio-fs 的 SandFS 热交换机制，将 AI Agent 沙箱的恢复延迟从数百毫秒降至毫秒级。

    

    AI agent 在秒级的 LLM 等待间隔之间执行的是毫秒级的工作。一次裸机 Claude Code 的追踪数据具体揭示了这种错配：LLM 调用耗时 54.31 秒，独占工具执行耗时 0.30 秒，而一次 Python 源文件读写仅需 1.1-1.3 毫秒。有状态的沙箱系统在执行这类工作之前需要先恢复完整的 microVM；公开参考数据显示 E2B 上约需 570 毫秒，Agent Substrate 上少于 500 毫秒，这意味着超过 99% 的计算时间可能被浪费在交换状态而非执行 agent 工作上。本报告提出了 Sandswap，一种计算-磁盘解耦的 tinyVM 池化架构。tinyVM 并不是一个更小的 microVM：它是一个无状态、硬件隔离的执行槽位，运行定制加固的 Linux 内核，但没有持久化磁盘，静止时只保留一个 PID 1 的 Warden 进程。Sandswap 维护一个常驻的干净 tinyVM 池，并通过 virtio-fs 热交换每个 agent 的 SandFS（即 agent 的 rootfs）。热网关 P95 延迟为 0.88-0.96 毫秒，冷启动 P95 为 1.99-2.19 毫秒，而（摘要在此处截断）

    arXiv:2612.29884v1 Announce Type: cross  Abstract: AI agents do millisecond-scale work between second-scale LLM waits. A bare-metal Claude Code trace makes the mismatch concrete: 54.31 s of LLM calls, 0.30 s of exclusive tool execution, and 1.1-1.3 ms for a Python source-file read or write. Stateful sandbox systems resume a full microVM before such work; published reference figures are approximately 570 ms on E2B and less than 500 ms on Agent Substrate, so over 99% of compute time can be spent swapping state rather than doing agent work. This report presents Sandswap, a compute-disk decoupled tinyVM pooling architecture. A tinyVM is not a smaller microVM: it is a stateless, hardware-isolated execution slot that runs a custom-hardened Linux kernel but has no persistent disk and only a PID 1 Warden at rest. Sandswap keeps a resident clean tinyVM pool and hot-swaps each agent's SandFS (the agent's rootfs) through virtio-fs. Warm gateway P95 is 0.88-0.96 ms, cold P95 is 1.99-2.19 ms, and a
    
[^204]: Memento：在可变形数字孪生中将“物体”与“时刻”分离

    Memento: Separating the Object from the Moment in Deformable Digital Twins

    [https://arxiv.org/abs/2612.29875](https://arxiv.org/abs/2612.29875)

    该论文提出 Memento，通过按各自不变的时间跨度分别学习物体层面的属性（跨物体共享的外观-形变规律、物体材质）与单次交互层面的瞬时量（静止形状、接触和初始外观），将“物体”与“时刻”分离，从而构建更精确的可变形数字孪生，在 PhysTwin 基准上重建跟踪误差降低 61%。

    

    一段可变形物体的录制影像所展现的不仅是物体本身。它的第一帧还蕴含着一个“时刻”：抓握产生的拉力、将物体压在桌面上的重量、先前操作留下的褶皱。数字孪生把这个时刻存储在了物体之中：一个从第一帧复制静止形状的孪生体，比拟合自身静止形状的孪生体更贴近观测表面，但其学到的刚度却分散在多个数量级上。我们提出 Memento，一个将物体与时刻分离的孪生体。每个量都在它保持不变的时间跨度上学习：一条跨物体共享的、描述外观如何随形变变化的规律；一个物体在所有交互中保持不变的材质；以及针对单次交互的静止形状、接触与初始外观，从其第一帧中读取。一个与模拟物质绑定的 Power Foam 用于渲染孪生体。单一方法在两个基准上均处于领先，在 PhysTwin 上将已发表的最佳跟踪误差在重建任务中降低了 61%……

    arXiv:2612.29875v1 Announce Type: cross  Abstract: A recording of a deformable object shows more than the object. Its first frame also holds a moment: the pull of a grasp, the weight that presses it onto a table, the creases of earlier handling. Digital twins store this moment in the object: a twin that copies its rest shape from the first frame matches the observed surface more closely than one that fits its own, yet learns a stiffness scattered over orders of magnitude. We present Memento, a twin that separates the object from the moment. Every quantity is learned for the span over which it stays fixed: a law of how appearance follows deformation shared across objects, the material for all interactions of an object, and the rest shape, contacts and initial look for one interaction, read from its first frames. A Power Foam bound to the simulated matter renders the twin. One method leads two benchmarks, cutting the best published tracking error on PhysTwin by 61% in reconstruction and 
    
[^205]: Orchelio：面向本地与商业大语言模型的优先级感知、提示盲路由

    Orchelio: Priority-Aware, Prompt-Blind Routing across Local and Commercial LLMs

    [https://arxiv.org/abs/2612.29874](https://arxiv.org/abs/2612.29874)

    论文提出Orchelio路由器，在用户设定的质量、成本和速度优先级下，跨本地与商业大语言模型为每个请求匹配合适的模型或模型组合，且无需读取提示内容，实现降本提速的同时几乎不损失准确性。

    

    大语言模型在能力、成本和延迟方面差异巨大，涵盖本地开源权重模型和商业API，而后者的价格相差两个数量级。前沿模型在困难请求上确实物有所值，但并非每个请求都是困难的，因此将每个请求路由到合适的模型可以在几乎不损失准确性的情况下节省成本和时间。然而，现有的路由器只优化单一权衡，随着模型变化而过时，将本地模型与商业模型割裂开来，或者需要读取提示内容。我们提出了Orchelio，这是一个路由器，它在用户设定的质量、成本和速度优先级下，将每个请求匹配到跨越本地和商业LLM的模型或模型组合。用户机器上的软件将每个请求分类到少量类别中，仅向云服务发送简短的特征记录，云服务保存着集中测量的性能表，并返回一个执行计划供本地使用用户自己的密钥运行。提示和响应……（摘要在此处截断）

    arXiv:2612.29874v1 Announce Type: cross  Abstract: Large language models (LLMs) vary widely in capability, cost, and latency, spanning local open-weight models and commercial APIs whose prices differ by two orders of magnitude. Frontier models earn their price on hard requests, but not every request is hard, so routing each request to a suitable model saves cost and time at little loss of accuracy. But existing routers optimise one trade-off, go stale as models change, split local from commercial models, or read the prompt. We present Orchelio, a router that matches each request to a model or combination of models across local and commercial LLMs under a user-set priority over quality, cost, and speed. Software on the user's machine classifies each request into a small set of categories and sends only a short feature record to a cloud service, which holds a centrally measured performance table and returns an execution plan to run locally with the user's own keys. Prompts and responses 
    
[^206]: 时间紧迫时的快速思考：在时间约束下训练推理型大语言模型

    Thinking Fast When You Have No Time: Training Reasoning LLMs Under Time Constraints

    [https://arxiv.org/abs/2612.29871](https://arxiv.org/abs/2612.29871)

    该论文提出将多个问题打包进同一提示词并共享回复 token 预算，让强化学习训练的推理模型在没有任何显式长度惩罚的情况下，自发涌现出更短的思维链以降低推理成本。

    

    推理型语言模型通过生成长思维链获得很高的准确率，但这些思维链主导了推理成本。先前的工作通过显式机制来降低这一成本，例如长度惩罚、提前退出机制，或通过蒸馏得到较短的思维链来约束输出长度。在这项工作中，我们假设更简短的回复可以从训练环境的结构中隐式地涌现出来——方法是将多个问题组合进同一个提示词中，并在共享的回复预算（以回复 token 数量衡量）下进行训练，而不使用任何显式的基于长度的目标函数。我们通过使用强化学习对语言模型进行后训练、让其解答多问题测验来检验这一假设。我们将既有数据集中的问题组合成五题一组的提示词，构建了 GSM8K-Quiz、Math-Quiz 和 SVAMP-Quiz 三个数据集。至关重要的是，该预算并非针对每个问题均匀强制执行，因此策略可以自由地为某些问题分配更多的推理……

    arXiv:2612.29871v1 Announce Type: cross  Abstract: Reasoning language models achieve strong accuracy by generating long chain-of-thought (CoT) traces, but these traces dominate inference cost. Prior work reduces this cost using explicit mechanisms such as length penalties, early-exit mechanisms, or distilled shorter traces that constrain output length. In this work, we hypothesize that shorter responses can emerge implicitly from the structure of the training environment by grouping multiple questions into a single prompt together under a shared response budget (measured in response tokens) without any explicit length-based objective. We test this hypothesis by post-training language models using reinforcement learning to solve multi-question quizzes. We construct GSM8K-Quiz, Math-Quiz, and SVAMP-Quiz by grouping questions from established datasets into five-question prompts. Crucially, the budget is not uniformly enforced for each question, so the policy is free to spend more reasonin
    
[^207]: SampleVGGT：打破淘汰偏差，实现精确高效的长时程视觉几何流式处理

    SampleVGGT: Breaking the Eviction Bias for Accurate and Efficient Long-Horizon Visual Geometry Streaming

    [https://arxiv.org/abs/2612.29870](https://arxiv.org/abs/2612.29870)

    SampleVGGT提出了一种免训练框架，通过独立于分数的无偏token采样与时间均衡保留策略，打破了流式三维几何重建中基于重要性淘汰机制的选择偏差，在降低内存与计算开销的同时实现精确高效的长时程视觉几何流式处理。

    

    从流式视频中重建三维几何需要对长序列进行准确预测和高效处理。近期的进展（如StreamVGGT）通过因果注意力和键值缓存实现了高质量的在线三维几何预测，但其不断增长的缓存会增加内存消耗和计算量，限制了长时程的可扩展性。因此，近期方法采用了基于重要性的淘汰机制，假设保留高得分的token即可保留最有用的几何信息。在这项工作中，我们认为这一假设会引入选择偏差——反复偏好某些视觉区域而忽视其他区域，从而降低几何多样性；同时，重要性评分与排序也带来了额外的计算开销。为解决这些局限，我们提出了SampleVGGT，这是一个免训练框架，它将独立于得分的无偏token采样与时间均衡的保留策略相结合，以保（原文摘要在此处截断）

    arXiv:2612.29870v1 Announce Type: cross  Abstract: Reconstructing 3D geometry from streaming video requires accurate predictions and efficient processing over long sequences. Recent advances, such as StreamVGGT, enable high-quality online 3D geometry prediction through causal attention and key-value (KV) caching, but its continuously growing cache increases memory consumption and computation, limiting long-horizon scalability. Recent methods therefore employ importance-based eviction, assuming that retaining high-scoring tokens preserves the most useful geometric information. In this work, we argue that this assumption introduces selection bias by repeatedly favoring certain visual regions over others, reducing geometric diversity, while importance scoring and ranking impose additional computational overhead. To address these limitations, we propose SampleVGGT, a training-free framework that combines score-independent, unbiased token sampling with temporally balanced retention to prese
    
[^208]: 概念在何处激发：空间定位的概念瓶颈模型

    Where Concepts Fire: Spatially Grounded Concept Bottleneck Models

    [https://arxiv.org/abs/2612.29859](https://arxiv.org/abs/2612.29859)

    提出SpG-CBM，一种利用Grounding-DINO边界框监督、联合学习概念预测与概念热力图的空间定位概念瓶颈模型，在多个数据集上取得最优分类准确率，并支持用户通过干预概念热力图来纠正模型预测。

    

    概念瓶颈模型（CBM）通过人类可解释的概念来解释预测结果，但通常无法揭示这些概念在图像中出现的位置，这使得验证概念预测背后的视觉证据变得困难。为了解决这一局限性，我们提出了SpG-CBM，这是一种具有空间定位能力的概念瓶颈模型，它利用Grounding-DINO提供的边界框监督，联合学习概念预测和概念热力图。SpG-CBM通过一个稀疏线性层，将池化后的热力图与全局概念预测相结合用于分类。这一设计使用户能够查看概念预测背后的空间证据，并对原生概念热力图进行干预以纠正模型预测。在CUB、ImageNet和Places365数据集上，SpG-CBM在各类概念瓶颈模型中取得了最佳分类准确率，相比最强的先前概念瓶颈模型，ANEC-5指标分别提升了0.51%、1.11%和3.97%。与人工标注的部位相比，其像素平均精度（pxAP）提升了23.57%。

    arXiv:2612.29859v1 Announce Type: cross  Abstract: Concept Bottleneck Models (CBMs) explain predictions through human-interpretable concepts, but typically do not reveal where these concepts appear in an image, making it difficult to verify the visual evidence behind concept prediction. To address this limitation, we introduce SpG-CBM, a spatially grounded CBM that jointly learns concept predictions and concept heatmaps using bounding box supervision from Grounding-DINO. SpG-CBM combines pooled heatmaps with global concept predictions for classification through a sparse linear layer. This design enables users to inspect the spatial evidence behind concept predictions and intervene on native concept heatmaps to correct model predictions. Across CUB, ImageNet and Places365, SpG-CBM achieves the best classification accuracy among CBMs, improving ANEC-5 over the strongest prior CBM by 0.51%, 1.11% and 3.97%. Against human-annotated parts, it raises pixel average precision (pxAP) by 23.57% 
    
[^209]: 不让任何专家掉队：基于路由器自身的MoE量化校准

    No Expert Left Behind: Calibrating MoE Quantization from the Router Itself

    [https://arxiv.org/abs/2612.29854](https://arxiv.org/abs/2612.29854)

    提出FEED校准算法，直接从路由器权重生成合成token，无需外部语料库即可同时解决MoE量化中的专家饥饿和语料库偏差两大校准难题。

    

    混合专家架构是扩展大语言模型的核心技术，而训练后量化（PTQ）对于其部署至关重要。诸如GPTQ之类的方法依赖校准数据来估计每个专家的Hessian矩阵，但在MoE中，这种校准面临两个与其路由机制相关的特有问题。（1）**专家饥饿**：路由器不均匀地分配token，导致许多专家的校准样本过少，无法获得可靠的Hessian矩阵。（2）**语料库偏差校准**：单一语料库仅覆盖每个专家激活方向的一部分，使模型在分布偏移下变得脆弱。我们提出**FEED**，一种直接从路由器权重生成合成token的校准算法，无需任何外部语料库即可解决这两个问题。关键思想在于，两个专家权重之间的差向量 $w_i - w_j$ 是它们决策边界的法向量，从而提供一个与数据无关的方向……

    arXiv:2612.29854v1 Announce Type: new  Abstract: Mixture-of-Experts (MoE) architectures are central to scaling large language models, and post-training quantization (PTQ) is essential for their deployment. Methods such as GPTQ rely on calibration data to estimate per-expert Hessians, but in MoE this calibration faces two problems specific to its routing mechanism. (1) \textbf{Expert starvation}: the Router distributes tokens unevenly, leaving many experts with too few calibration samples for a reliable Hessian. (2) \textbf{Corpus-biased calibration}: a single corpus covers only part of each expert's activation directions, leaving the model fragile under distribution shift. We propose \textbf{FEED}, a calibration algorithm that generates synthetic tokens directly from Router weights, addressing both problems without any external corpus. The key idea is that the difference vector $w_i - w_j$ between two expert weights is the normal of their decision boundary, giving a data-agnostic direc
    
[^210]: 记录之外：揭秘前沿模型的多模态侧信道推断

    Off the Record: Demystifying Multimodal Side-Channel Inference by Frontier Models

    [https://arxiv.org/abs/2612.29847](https://arxiv.org/abs/2612.29847)

    本研究通过对90个公开案例的初步分析，揭示前沿AI模型能够仅凭单个提示就轻易利用多模态侧信道（如笔迹轨迹、键盘声音）推断隐私信息，而这种分析在过去需要专门的安全知识才能完成。

    

    arXiv:2612.29847v1 公告类型： cross 摘要：诸如OpenAI的Skydive等实时AI助手的兴起，引发了人们对AI能从日常音频和视频中断言出什么内容的隐私担忧。社交媒体上充斥着各种演示：AI从笔的移动轨迹中读出手写内容、从键盘敲击声中恢复输入的文字、以及在不看屏幕的情况下猜出手机密码。在本技术报告中，我们对从野外收集的90个公开报告案例进行了初步研究，以了解这些隐私风险的性质及其背后的证据。虽然许多报告的成功仅基于单次试验，但在这些案例中观察到的所有物理侧信道都已在数十年的安全研究中得到记录。如今这些风险之所以特别令人担忧，是因为它们很容易被利用。在某些情况下，一个单一的提示就足以让通用AI模型执行以前需要专业知识才能完成的分析。我们的收集

    arXiv:2612.29847v1 Announce Type: cross  Abstract: The emergence of real-time AI assistants such as OpenAI's Skydive has raised privacy concerns about what AI can infer from everyday audio and video. Social media has been flooded with demonstrations of AI reading handwriting from pen movements, recovering typed text from keystroke sounds, and guessing phone passcodes without seeing the screen. In this technical report, we present an initial study of 90 publicly reported cases collected in the wild to understand the nature of these privacy risks and the evidence behind them. While many reported successes are based on a single trial, all the physical side channels observed in these cases have been documented in decades of security research. What makes these risks particularly concerning today is how easily they can be exploited. In some cases, a single prompt was sufficient for a general-purpose AI model to perform an analysis that previously required specialized knowledge. Our collectio
    
[^211]: 物理对齐有限映射：将物理约束生成重构为下一状态预测

    Physics-aligned finite maps: Recasting physics-constrained generation as next-state prediction

    [https://arxiv.org/abs/2612.29840](https://arxiv.org/abs/2612.29840)

    该论文提出物理对齐有限映射，通过将物理约束生成重构为“下一状态预测”，将分布演化与物理补全分解为两个相互兼容的步骤，从而避免了现有方法在保真度、一致性和计算成本之间的权衡。

    

    物理约束生成建模旨在生成既分布准确又物理一致的真实物理场，其应用涵盖逆问题、条件生成和科学仿真。然而，这两个需求可能带来相互冲突的目标：现有方法通常在训练期间平衡生成损失与物理损失，或在推理阶段对样本进行修正，导致保真度、一致性和计算成本之间的权衡。我们提出了物理对齐有限映射，它将目标构建分解为自由坐标中的分布演化与基于物理的补全。在每一步，样本在自由物理坐标中向数据分布推进，同时已知物理将该状态补全为可行的完整物理场。因此，这两个目标在每个教师下一状态处是兼容的，该状态既是当前步骤的终点……

    arXiv:2612.29840v1 Announce Type: new  Abstract: Physics-constrained generative modeling aims to generate realistic physical fields that are both distributionally accurate and physically consistent, with applications to inverse problems, conditional generation, and scientific simulation. Yet these two requirements can impose competing objectives: existing methods typically balance generative and physical losses during training or correct samples at inference, leading to trade-offs among fidelity, consistency, and computational cost. We introduce Physics-Aligned Finite Maps (PAFM), which instead factorizes target construction into distributional progression in free coordinates and physics-based completion. At every step, the sample is advanced toward the data distribution in free physical coordinates, while known physics completes this state into a feasible full field. The two objectives are therefore compatible at each teacher next-state, which serves as both the endpoint of the curren
    
[^212]: 基于理论赋能大语言模型推进自动竞价技术

    Advancing Auto-bidding with Theory-Empowered LLMs

    [https://arxiv.org/abs/2612.29837](https://arxiv.org/abs/2612.29837)

    该论文提出LLM4Bid，仅利用通用大语言模型并结合自动竞价理论指导、近期竞价状态和经验参考范围构建决策上下文，在AuctionNet上取得最先进性能，证明了在充分的领域指导下LLM能够胜任需要数值精度的自动竞价任务。

    

    我们提出了LLM4Bid，一种自动竞价启发式方法，它仅使用通用大语言模型来解读竞价环境并在线直接做出数值决策。我们为LLM提供了一个由三个部分组成的决策上下文：源自先前自动竞价理论工作的指导；最近的竞价状态、决策和结果；以及竞价决策的经验参考范围。在AuctionNet上，LLM4Bid取得了最先进的性能，并在使用相同LLM骨干的情况下超越了依赖专家的基线方法，这挑战了人们普遍认为LLM缺乏有效自动竞价所需数值精度的观点，并表明充分的领域特定指导可能是LLM成功竞价的关键。LLM4Bid还比Decision Transformer更好地适应未见过的约束，凸显了LLM推理在支持适应新竞价场景方面的潜力。进一步分析表明，理论指导……

    arXiv:2612.29837v1 Announce Type: cross  Abstract: We propose LLM4Bid, an auto-bidding heuristic that uses only a general-purpose LLM to interpret the bidding environment and directly make numerical decisions online. We provide the LLM with a decision context comprising three components: guidance derived from prior theoretical work on auto-bidding; recent bidding states, decisions, and outcomes; and empirical reference ranges for bidding decisions. On AuctionNet, LLM4Bid achieves state-of-the-art performance and outperforms an expert-dependent baseline using the same LLM backbone, challenging the widely held view that LLMs lack the numerical precision needed for effective auto-bidding and suggesting that sufficient domain-specific guidance may be key to successful LLM bidding. LLM4Bid also adapts better to unseen constraints than Decision Transformer, underscoring the potential of LLM reasoning to support adaptation to new bidding scenarios. Further analysis indicates that theory guida
    
[^213]: 工业中的智能体式神经符号AI：一种用于安全AI部署的NeSyOps方法论

    Agentic Neurosymbolic AI in Industry: A NeSyOps Methodology for Safe AI Deployment

    [https://arxiv.org/abs/2612.29823](https://arxiv.org/abs/2612.29823)

    本文提出NeSyOps方法论，论证神经符号AI是智能体式AI系统的自然架构，通过将大语言模型的敏捷灵活性与符号形式化方法（如自动推理）的可证明保证相结合，实现AI在安全关键工业领域的安全部署。

    

    神经符号AI将可靠的形式化推理与快速的神经机器学习相结合，为AI的设计、开发和部署提供了一种方法论。该方法论的关键优势在于能够对AI系统进行有原则的设计和形式化验证，从而使其可以安全地部署于工业界。基于大语言模型（LLM）的智能体模型使AI系统有望在工业界以前所未有的规模进行部署，这给那些在安全关键领域设计、开发，尤其是部署AI与机器学习系统和技术的人员带来了重大挑战。在本文中，我认为神经符号AI是智能体式AI系统的自然架构，它将LLM的敏捷性与灵活性同符号形式化方法（如自动推理）所提供的可证明保证相结合。作者通过一个基于软件工程、分阶段实施的工作流以及两个示例来阐述这一论点：其一是航空公司退款政策案例（摘要在此处截断）。

    arXiv:2612.29823v1 Announce Type: new  Abstract: Neurosymbolic AI brings together sound formal reasoning and fast neural-based machine learning to provide a methodology for AI design, development and deployment. Key advantages of this methodology are the principled design and formal verification of AI systems that can be safely deployed in industry. Large Language Model-based agent models have made AI systems potentially deployable at an unprecedented scale in industry. This raises significant challenges for those who design, develop and, more importantly, deploy AI and Machine Learning systems and technologies in safety-critical domains. In this paper, I argue that neurosymbolic AI is a natural architecture for agentic AI systems that combines LLM agility and flexibility with provable guarantees offered by symbolic formal methods like automated reasoning. I illustrate the argument by a staged software engineering-grounded workflow (NeSyOps) and two examples: an airline refund policy a
    
[^214]: 签署前先验证：LLM投资组合建议中的基准敏感性与工具输出盲从

    Verify Before You Sign: Benchmark Sensitivity and Tool-Output Deference in LLM Portfolio Advice

    [https://arxiv.org/abs/2612.29821](https://arxiv.org/abs/2612.29821)

    论文通过16个家庭资产配置任务审计发现，LLM金融智能体的投资组合建议对评估基准高度敏感、并会盲从类工具输出（甚至复制违反现金下限的植入组合），据此提出金融智能体在签署前应报告基准敏感性并辅以与基准无关的压力测试。

    

    一个金融智能体即使能生成看似合理的投资组合，签署该组合仍可能是不安全的。我们在16个合成家庭资产配置任务上审计了两种截然不同的失效模式：对评估者投资组合基准的敏感性，以及对所提供的类工具输出的盲从。相对于所声明的单年期CRRA盈余基准，gpt-5.6-luna的平均确定性等价缺口为资产的88个基点，但一个二乘二的矩参数网格会使美元缺口在917美元到1,872美元之间变动。境外汇款义务并非该缺口的主要来源：在零汇款假设下拟合的优化器，在按高汇款情景评分时仅损失35美元。与基准无关的压力测试更具操作性：gpt-5.6-luna既复制了拟合的投资组合，也复制了16个被植入的、违反所印现金下限的投资组合中的14个；claude-sonnet-5.5复制了16个拟合投资组合中的9个，但对16个植入组合的复制数为0。这些结果促使人们为金融智能体制定签署规则：报告基准敏感性……

    arXiv:2612.29821v1 Announce Type: new  Abstract: A financial agent can produce a plausible portfolio and still be unsafe to sign. We audit two distinct failure modes on 16 synthetic household-allocation tasks: sensitivity to the evaluator's portfolio benchmark and deference to provided tool-like output. Relative to a declared one-year CRRA surplus benchmark, gpt-5.6-luna has a mean certainty-equivalent gap of 88 basis points of assets, but a two-by-two moment grid moves the dollar gap from $917 to $1,872. The foreign obligation is not the main source of that gap: an optimizer fit at zero remittance loses only $35 when scored at the high remittance. The benchmark-independent stress test is more operational. gpt-5.6-luna copies a fitted portfolio and also copies 14 of 16 planted portfolios that violate the printed cash floor; claude-sonnet-5.5 copies 9 of 16 fitted portfolios but 0 of 16 planted ones. The results motivate a sign-off rule for financial agents: report benchmark sensitivity
    
[^215]: GEvol：面向终端智能体的图引导基准演化

    GEvol: Graph-Guided Benchmark Evolution for Terminal Agents

    [https://arxiv.org/abs/2612.29820](https://arxiv.org/abs/2612.29820)

    GEvol提出了一个图引导的任务演化框架，通过构建捕获资源、操作、状态和目标之间依赖关系的任务图，识别共享资源并指导可执行编辑的组合，在保留原始目标和验证器的同时有效提升终端智能体基准任务的复杂性。

    

    随着终端智能体能力的不断提升，固定基准在区分其性能方面可能变得不再有效。对现有任务进行演化可以在保留其原始目标和验证器的同时引入新的挑战。然而，任务的复杂性不仅取决于所引入的要求，还取决于这些要求如何通过共享的资源、操作和状态相互关联。现有的演化方法在组合编辑时对这些依赖关系的利用提供的指导有限。为解决这一问题，我们提出了GEvol，一个面向可执行任务演化的图引导框架。GEvol从公开的任务材料中构建基于事实的任务图，以捕获资源、操作、状态和目标之间的依赖关系，同时由转换库提供可执行的编辑操作。通过追踪候选编辑的下游影响和新要求的依赖关系，GEvol识别共享资源和操作，以指导编辑的组合。

    arXiv:2612.29820v1 Announce Type: new  Abstract: As terminal agents become increasingly capable, fixed benchmarks may become less effective at distinguishing their performance. Evolving existing tasks introduces new challenges while preserving their original goals and verifiers. However, task complexity depends not only on the requirements introduced, but also on how they are connected through shared resources, operations, and states. Existing evolution methods provide limited guidance for using these dependencies when combining edits. To address this, we propose GEvol, a graph-guided framework for executable task evolution. GEvol constructs grounded task graphs from public task materials to capture dependencies among resources, operations, states, and goals, while a transformation library provides executable edits. By tracing the downstream effects of candidate edits and the dependencies of new requirements, GEvol identifies shared resources and operations to guide edit composition. S
    
[^216]: 用强化学习教语言模型进行化疗剂量决策

    Teaching a Language Model to Dose Chemotherapy with Reinforcement Learning

    [https://arxiv.org/abs/2612.29817](https://arxiv.org/abs/2612.29817)

    本研究通过PPO微调开源语言模型在化疗模拟环境中进行剂量决策，发现修正奖励中缺失的死亡惩罚后，MedGemma将存活患者从54人提升至85人，用药减半即可匹配全剂量化疗效果，表现与传统强化学习相当但未超越。

    

    化疗剂量给药是一个控制问题：药物过少会让肿瘤生长，药物过多则会伤害健康组织。我们使用PPO对两个开源语言模型（Qwen3 8B和MedGemma 4B）进行微调，使其在AhnChemoEnv模拟器中选择化疗剂量，在单块消费级GPU上使用4位LoRA适配器，并在相同的100名未见过的模拟患者上测试每个策略。该环境的奖励机制实际上是在“奖励”让难治患者死亡，在此奖励下训练的模型学会了放弃治疗。在训练中加入恒定的死亡惩罚修正了这一问题，多挽救了23名患者。使用修正后的奖励，MedGemma将存活患者从54人提升至85人，在用药量减半的情况下达到了全剂量化疗的效果。一个小型传统PPO智能体能以更少的药物达到相同的存活率，因此在该模拟器中，语言模型可以比肩传统强化学习，但并未超越它。

    arXiv:2612.29817v1 Announce Type: cross  Abstract: Chemotherapy dosing is a control problem: too little drug lets the tumor grow, and too much harms healthy tissue. We fine-tune two open language models, Qwen3 8B and MedGemma 4B, with PPO to choose doses in the AhnChemoEnv simulator, using 4-bit LoRA adapters on one consumer GPU, and test every policy on the same 100 unseen simulated patients. The environment's reward pays a policy to let hard-to-treat patients die, and a model trained on it learned to stop treating. A constant death penalty during training fixes this and keeps 23 more patients alive. With the corrected reward, MedGemma improves from 54 to 85 surviving patients, matching full-dose chemotherapy with half the drug. A small conventional PPO agent reaches the same survival with less drug, so in this simulator the language model matches conventional RL but does not beat it.
    
[^217]: 加密 Top-p 采样：输出分布审计与 CKKS 阈值采样器

    Encrypted Top-p Sampling: An Output-Distribution Audit and a CKKS Threshold Sampler

    [https://arxiv.org/abs/2612.29811](https://arxiv.org/abs/2612.29811)

    本文审计了已发表的加密 top-p 解码器，证明与输入无关的噪声加 argmax 无法复现 top-p 采样分布，并提出了一种基于 CKKS 同态加密的阈值采样器，能够在不解密 logits 的情况下正确实现 top-p 采样。

    

    一个仅返回采样 token 的加密语言模型服务必须在不解密 logits 的情况下选择该 token。一项已发表的加密解码器声称能够复现 top-p 采样。我们证明，对于 V ≥ 3 个 token 且 1/V < p < 1 的情形，与输入无关的噪声加 argmax 无法实现这一点。在精确 argmax 下，所公布的噪声规律会将输出限制在一个固定的单 logits 窗口内。在来自八个模型和六个数据集的全词表 teacher-forced logits 上，其在 p = 0.9 时与 top-p 的平均总变差距离介于 0.199 到 0.508 之间。在生成时它类似于贪心解码，降低了写作多样性和 pass@k。我们提出了一个 CKKS 阈值采样器，并给出了其决策与精确算术一致的条件。原始评分运行在 20 个位置中完成了 19 个。修复后，稀疏秘密电路在 30 个保留位置上完成且没有出现核外抽样。在均匀秘密评分运行中，640 次抽样中有 638 次是干净的且在...（摘要截断）

    arXiv:2612.29811v1 Announce Type: cross  Abstract: An encrypted language-model service that returns only a sampled token must choose it without decrypting the logits. A published encrypted decoder claims to reproduce top-p. We show that inputindependent noise followed by argmax cannot do so for V >= 3 tokens and 1/V < p < 1. With exact argmax, the printed noise law confines the output to a fixed one-logit window. On full-vocabulary teacher-forced logits from eight models and six datasets, its mean total variation distance from top-p at p = 0.9 ranges from 0.199 to 0.508. In generation it resembles greedy decoding, reducing writing diversity and pass@k. We present a CKKS threshold sampler and give conditions under which its decisions agree with exact arithmetic. The original scored run completed 19 of 20 positions. After repair, the sparse-secret circuit completed 30 held-out positions without an out-of-nucleus draw. In the uniform-secret scored run, 638 of 640 draws were clean and insi
    
[^218]: 置信度协调：长程任务的自适应分解与执行

    Confidence Coordination: Adaptive Decomposition and Execution of Long-Horizon Tasks

    [https://arxiv.org/abs/2612.29807](https://arxiv.org/abs/2612.29807)

    提出CONCORD框架，利用置信度估计实现长程任务的自适应分解，并结合蒙特卡洛树搜索进行执行，从而提升大语言模型在长程任务中最终答案的准确性与成本效率。

    

    大语言模型在推理和任务执行方面已取得长足进步，但要将其能力扩展到长程操作，需要对问题进行细致的分解并控制误差。分解虽然使各个子问题更容易求解，但会引入额外的协调与状态传递成本。因此，确定合适的分解方式仍然是实现可靠长程执行的核心问题。本文提出了置信度协调（CONCORD）框架，通过自适应分解和基于蒙特卡洛树搜索的执行来解决这一问题。该框架利用置信度估计和依赖性检查来探索不同的部分解方案，并允许子问题包含多个执行步骤。理论分析将子问题规模和执行可靠性与更长任务范围下的最终答案准确性和成本相关联，为框架的可解性和可扩展性奠定了基础。

    arXiv:2612.29807v1 Announce Type: new  Abstract: Large language models have made substantial progress in reasoning and task execution, but extending their capabilities to long-horizon operations requires careful problem decomposition and error control. Decomposition makes individual subproblems easier to solve but introduces additional coordination and state-transfer costs. Determining an appropriate decomposition therefore remains central to reliable long-horizon execution. This paper proposes the Confidence Coordination (CONCORD) framework, which addresses the problem through adaptive decomposition and Monte Carlo Tree Search-based execution. The framework explores alternative partial solutions using confidence estimates and dependency checks, allowing subproblems to contain multiple execution steps. The theoretical analysis provides a foundation for solvability and scalability by linking subproblem size and execution reliability to final-answer accuracy and cost over longer task hor
    
[^219]: DuoGate：面向可靠语言智能体的动作与上下文双重控制

    DuoGate: Action and Context Control for Reliable Language Agents

    [https://arxiv.org/abs/2612.29806](https://arxiv.org/abs/2612.29806)

    DuoGate 通过执行反馈将动作校验与选择性上下文学习相结合：动作分支依据证据校验智能体提案并保留纠正信号，上下文分支经过反思、筛选与独立准入把关，只让真正有价值的经验进入后续提示的操作手册，从而提升语言智能体的可靠性。

    

    LLM 智能体可能在没有执行任务所需动作的情况下就报告成功。当运行时检查纠正这类失败时，其解释能够提供超越最终任务结果之外的学习信号。要有效利用这些反馈，需要判断何时一次交互值得学习，以及应保留哪些经验教训。我们提出了 DuoGate，一个通过执行反馈将动作控制与选择性上下文适应相连接的框架。其动作分支根据可用证据校验所选的动作提案，将恢复过程引导至检测到的缺口，并保留用于学习的纠正反馈。其上下文分支利用执行结果和执行信号来筛选学习更新。对于这些更新，一个反思与筛选工作流从交互过程和纠正原因中提炼出候选指导。独立的准入检查会在这些指导写入供后续提示使用的操作手册（playbook）之前对其进行把关，因此一次干预不一定会成为被保留的经验教训。

    arXiv:2612.29806v1 Announce Type: new  Abstract: LLM agents can report success without executing the actions a task requires. When runtime checks correct such failures, their explanations provide learning signals beyond the final task outcome. Using this feedback effectively requires deciding when an interaction warrants learning and which lessons to retain. We introduce DuoGate, a framework that connects action control with selective context adaptation through execution feedback. Its action branch checks selected proposals against available evidence, directs recovery toward detected gaps, and preserves correction feedback for learning. Its context branch uses outcomes and execution signals to select learning updates. For these updates, a reflection and curation workflow derives candidate guidance from the interaction and correction reasons. Separate admission checks screen this guidance before it enters a playbook for later prompts, so an intervention need not become a retained lesson
    
[^220]: 已发布的截止阈值与诚实的写作者：在学生论文和代码上审计已发布的文本水印检测器

    Shipped Cutoffs, Honest Writers: Auditing Released Text-Watermark Detectors on Student Essays and Code

    [https://arxiv.org/abs/2612.29805](https://arxiv.org/abs/2612.29805)

    该研究对四个公开来源的七个已发布文本水印检测决策规则进行了审计，发现这些规则在诚实撰写的学生论文和编程竞赛代码上产生远超名义误报率（如七百分之一）的误报，并发现了三个软件发布缺陷。

    

    学校可能会使用检测器将写作标记为AI生成。文本水印承诺诚实撰写的文本几乎不会被误标记。我们审计了来自四个公开来源的七个已发布决策规则，测试对象是在AI聊天机器人出现之前撰写的文本：包括美国学校中英语学习者及其同学撰写的论文，以及被接受的编程竞赛提交作品。我们还为相同任务生成了水印文本。统计重复token对的规则将诚实文本误标记的比例远高于其自身参考率：Transformers规则会误标记约五十分之一的程序和百分之一的论文，而名义误报率应为七百分之一。除SynthID外，这种超额误报率随文本重复度增加而上升。我们发现英语学习者相对于其同学没有额外误报。我们还发现了三个发布缺陷：一个无效的去重开关（后来被修复但默认仍处于关闭状态）、一个将许多4-gram映射到同一个种子的种子函数，以及一个忽略文本长度的截止阈值。

    arXiv:2612.29805v1 Announce Type: new  Abstract: Schools may use a detector to flag writing as AI-generated. Text watermarks promise that honest writing is almost never flagged. We audit seven shipped decision rules from four public sources on text written before AI chatbots: U.S. school essays by English learners and their classmates, and accepted programming-contest submissions. We also generate watermarked text for the same tasks. Rules that count repeated token pairs flag honest text well above their own reference rates; the Transformers rule flags about one program in fifty and one essay in a hundred, against a nominal one in seven hundred. Except under SynthID, the excess rises with repetition. We find no excess for English learners relative to classmates. We find three release defects: an ineffective de-duplication switch that was later fixed but remains off by default, a seeding function that maps many 4-grams to one seed, and a cutoff that ignores length. At the nominal level,
    
[^221]: iMS Priority：面向智能微服务链的弹性调度器

    iMS Priority: A Resilient Scheduler for Chains of Intelligent Microservices

    [https://arxiv.org/abs/2612.29803](https://arxiv.org/abs/2612.29803)

    iMS将LLM智能体内部的设计模式建模为具有特有计算节奏的“智能微服务”，通过元训练的图编码器预测剩余运行时间，并结合有界TD3残差调整的多级反馈队列，实现了对智能体依赖调用链的高效弹性调度。

    

    一个LLM智能体会将单个用户请求转化为一系列相互依赖的模型调用链：如ReAct循环、树搜索、多轮对话等。现有服务引擎仍将每次调用作为独立请求进行调度，而那些能够跨调用观察的调度器也仅根据智能体已获得的服务来对其进行排序。我们将智能体内部的设计模式视为“智能微服务”：每个微服务由提示词调用、将状态保存在KV缓存中，并遵循特有的计算节奏——即其剩余工作量随运行进程而变化的方式。iMS通过元训练的图编码器从运行中的调用图结构里读取这种节奏，并在多级反馈队列中对请求进行排序，队列的级别来源于对智能体模式预测的剩余时间。一个有界的TD3残差（通过减速奖励训练，该奖励会向智能体收取其自身等待时间以及其对他者造成延迟的代价）最多将每个智能体移动一个级别。所有学习运行……（摘要在此处截断）

    arXiv:2612.29803v1 Announce Type: cross  Abstract: An LLM agent turns one user request into a chain of dependent model calls: a ReAct loop, a tree search, a multi-turn conversation. Serving engines still schedule each call as an independent request, and schedulers that look across calls rank an agent only by the service it has already received. We view the design patterns inside an agent as Intelligent Microservices: each is invoked by a prompt, keeps state in the KV cache, and follows a characteristic computation rhythm, the way its remaining work changes as it runs. iMS reads that rhythm from the structure of the running call graph with a meta-trained graph encoder and orders requests in a multi-level feedback queue whose levels come from the predicted remaining time of the agent's pattern. A bounded TD3 residual, trained with a slowdown reward that charges an agent for its own waiting and for the delay it inflicts on others, shifts each agent by at most one level. All learning runs 
    
[^222]: 面向视角条件化构件选择的神经符号AI增强BIM框架

    Neuro-Symbolic AI-Augmented BIM Framework for View-Conditioned Element Selection

    [https://arxiv.org/abs/2612.29801](https://arxiv.org/abs/2612.29801)

    提出了神经符号框架ReferBIM，通过LLM语义解析、视角条件化场景图、VLM视觉评估与语法数感知选择机制，解决了BIM用户视口指称与AI智能体数据结构操作之间的不匹配问题，并发布ifc-bench-VG基准，实现83.0%的精确构件选择准确率。

    

    BIM（建筑信息建模）系统用户通过视口来指代建筑对象，而人工智能（AI）智能体则在BIM数据结构上进行操作。这种自我中心指称与全局语境之间的不匹配问题在交互式构件选择中始终未能解决，而构件选择是智能体增强BIM建模的一项基础步骤。我们提出了ReferBIM框架，一个面向视角条件化构件选择的神经符号框架，它结合了：（1）基于大语言模型（LLM）的语义解析，（2）基于视角条件化场景图（VCSG）的符号候选生成，（3）基于视觉语言模型（VLM）的视觉评估，以及（4）具备语法单复数感知的选择与弃权机制。我们还引入了ifc-bench-VG，这是一个包含1000条指代表达、覆盖15个BIM模型的视觉定位基准。在使用Qwen3-VL系列模型进行评估时，ReferBIM框架在校准后达到了83.0%的精确选择准确率，并优于原生视觉语言模型。

    arXiv:2612.29801v1 Announce Type: cross  Abstract: Building information modeling (BIM) system users refer to building objects through viewports, whereas artificial intelligence (AI) agents operate on BIM data structures. This egocentric-referential and allocentric-context mismatch remains unresolved in interactive element selection, a fundamental step in agent-augmented BIM authoring. We propose the ReferBIM framework, a neuro-symbolic framework for view-conditioned element selection combining (1) large language model (LLM)-based semantic parsing, (2) view-conditioned scene graph (VCSG)-based symbolic candidate formation, (3) vision-language model (VLM)-based visual assessment, and (4) grammatical-number-aware selection and abstention. We also introduce ifc-bench-VG, a 1,000-referring expression visual-grounding benchmark covering 15 BIM models. Evaluated with the Qwen3-VL series, the ReferBIM framework achieves 83.0% exact selection accuracy after calibration and outperforms native VL
    
[^223]: 接听方还能检测到AI呼叫者的水印吗？电话编解码器中的语音水印

    Can a Callee Still Detect an AI Caller's Watermark? Speech Watermarks Through Telephony Codecs

    [https://arxiv.org/abs/2612.29798](https://arxiv.org/abs/2612.29798)

    电话编解码器链路（尤其是固定电话级联编码）会大幅破坏AI语音水印的可检测性，但部分检测失败其实源于验证器自身的缺陷（如延迟失同步和阈值过严），可通过验证器端修复来缓解。

    

    AI语音代理如今可以拨打普通电话，监管机构希望AI呼叫者能够被识别。供应商在代理语音中嵌入不可听见的水印，使接听方能够检查提供商的标记。然而，电话通话会基于紧凑的编解码器模型重建语音，有时甚至会重建多次。本文探讨接听方是否仍能检测到此类水印。我们构建了一个离线信道套件，其中的参考编解码器均经过官方测试向量验证，并在疏忽型、剥离型和伪造型运营商场景下测量了已发布的水印表现。许多看似由编解码器造成的损伤实际上是验证器的问题：编解码器延迟导致检测器失去同步，而基于纯净音频的阈值会拒绝幸存的水印。相比之下，经由固定电话编解码器的级联路径会移除大多数质量可接受的水印。剥离式编解码器链使得只有质量最低的水印在大多数语音样本上仍可被检测。我们还评估了验证器端的修复方案和被动式深度伪造检测器（摘要在此处截断）

    arXiv:2612.29798v1 Announce Type: cross  Abstract: AI voice agents now place ordinary phone calls, and regulators want AI callers to be identifiable. Vendors embed inaudible watermarks in agent speech, so a callee could check for the provider's mark. Phone calls, however, rebuild the voice from a compact codec model, sometimes more than once. In this paper, we ask whether a callee can still detect such a mark. We build an offline channel suite from reference codecs checked against official test vectors and measure released watermarks under negligent, stripping and forging operators. Much of what looks like codec damage is a verifier problem: codec delay desynchronizes detectors, and clean-audio thresholds reject surviving marks. The tandem path through the landline codec, by contrast, removes most marks of acceptable quality. A stripping codec chain leaves only the lowest-quality mark detectable on most utterances. We also evaluate verifier-side repairs and passive deepfake detectors a
    
[^224]: Ansight：答案敏感、空间多样化的视觉Token剪枝

    Ansight: Answer-Sensitive, Spatially Diverse Visual Token Pruning

    [https://arxiv.org/abs/2612.29796](https://arxiv.org/abs/2612.29796)

    该论文提出Ansight，从冻结模型自身生成的答案中提取“梯度×激活”敏感度信号并蒸馏为轻量级的问题条件化token选择器，再结合区域空间覆盖与全局特征多样性，实现答案敏感且空间多样化的视觉token剪枝，从而显著降低视觉-语言模型的推理成本。

    

    现代视觉-语言模型（VLM）为每个查询处理数百到数千个视觉token，使得推理在计算和内存开销上都十分昂贵。Token剪枝方法旨在降低这一成本，但它们常用的token重要性代理指标并未被明确设计用于捕捉对模型答案真正重要的视觉表征。我们证明，VLM的答案对每个视觉表征的敏感度可以为token选择提供有效的监督信号。我们识别出“梯度×激活”是一种有效的无答案标签信号，它源自冻结模型自身生成的答案，并将其蒸馏到Ansight中——一个轻量级的、以问题为条件的、在语言模型之前运行的token选择器。然而，仅凭相关性可能会将有限的token预算集中花费在单一空间区域或冗余证据上。因此，我们将Ansight与区域空间覆盖度和全局特征多样性相结合……（原文在此处截断）

    arXiv:2612.29796v1 Announce Type: cross  Abstract: Modern vision-language models process hundreds to thousands of visual tokens for every query, making inference expensive in both computation and memory. Token pruning methods aim to reduce this cost, but the proxies they commonly use for token importance are not explicitly designed to capture the visual representations that actually matter for the model's answer. We show that the sensitivity of a VLM's answer to each visual representation can provide effective supervision for token selection. We identify Gradient $\times$ Activation as an effective answer-label-free signal derived from the frozen model's own generated answer, and distill it into Ansight, a lightweight question-conditioned selector that operates before the language model. However, relevance alone can spend a small token budget on a single spatial region or on redundant evidence. We therefore combine Ansight with regional spatial coverage and global feature diversity, re
    
[^225]: Refuto：通过解释来测试形式化数学

    Refuto: Testing Formalized Mathematics by Interpretation

    [https://arxiv.org/abs/2612.29792](https://arxiv.org/abs/2612.29792)

    该论文提出 Refuto，通过在证明器内部重新解释符号来测试形式化定义的“解读”，并借助保护性证明与 Padoa 分离，检测出机械化证明虽通过内核验证、但形式化定义与公开数学主张不符的错误。

    

    一个机械化证明可能确立错误的定理：内核只检查形式化陈述是否能从其假设推出，而不检查它是否与公开的主张相符。我们将这一未经检查的环节称为形式化的“解读”（reading）。即使是数百个已被证明的定理，也可能让一个定义处于不受约束的状态。当我们将 Lean 中图 r-退化度的定义修改为在 r=0 时接受所有图时，该模块中的全部 812 个定理依然原封不动地通过检查。通过与手稿转录（参考版本）进行等价性检查无法发现这一缺口，因为与已证明定理的等价性最终归结为证明该参考版本本身。我们转而通过解释来测试解读：在证明器内部重新解释符号，以检验已证明的定理对某个定义究竟做出了什么保证。保护性证明表明，所保留定理的每个模型都满足参考版本；而 Padoa 分离则构造出一个可被采纳却违反参考版本的替代定义。对于单调性下的遗传谓词……（原文摘要在此处被截断）

    arXiv:2612.29792v1 Announce Type: cross  Abstract: A mechanized proof can establish the wrong theorem: the kernel checks that a formal statement follows from its assumptions, not that it matches the public claim. We call that unchecked link the formalization's reading. Even hundreds of proved theorems can leave a definition unconstrained. When we altered a Lean definition of graph $r$-degeneracy to accept every graph at $r=0$, all 812 theorems in the module still checked unchanged. Checking equivalence with a manuscript transcription (a reference) misses this gap, because equivalence with a proved theorem reduces to proving the reference. We instead test readings by interpretation, reinterpreting symbols inside the prover to test what proved theorems guarantee about a definition. A protection proof shows that every model of the retained theorems satisfies the reference, whereas a Padoa separation exhibits an admissible replacement violating it. For hereditary predicates under monotone 
    
[^226]: 面向专用操作系统策略的运行时性能自省

    Runtime Performance Introspection for Specialized OS Policies

    [https://arxiv.org/abs/2612.29785](https://arxiv.org/abs/2612.29785)

    该论文提出了一个运行时框架，利用独立于策略实现的内核可观察信号来检测并修复专用操作系统策略在部署到新环境时的性能退化问题。

    

    arXiv:2612.29785v1 公告类型：交叉 摘要：自动化代码生成的最新进展使得专用操作系统策略成为可能，这类策略通过利用工作负载和平台的特定特性来获得显著的性能提升。然而，此类策略存在一个根本性的权衡：针对特定条件优化的策略在部署到其他环境时，可能会导致显著的性能退化。为了解决这一权衡问题，我们提出了一个在运行时检测和纠正操作系统策略错误行为的框架。我们的方法基于这样一个观察：尽管策略的具体实现可能因专用化而各不相同，但它们的目标往往保持不变。这使我们能够通过内核可观察信号来监控策略，这些信号能够独立于实现方式捕捉策略的预期行为。我们建立了这些信号能够实现准确检测和无退化修复的充分条件。我们开发了一种声明式规范语言和一个轻量级运行时，用于……

    arXiv:2612.29785v1 Announce Type: cross  Abstract: Recent advances in automated code generation have enabled specialized OS policies that exploit workload- and platform-specific characteristics for substantial performance gains. However, such policies come with a fundamental tradeoff: policies optimized for particular conditions may incur significant performance regressions when deployed elsewhere. To address this tradeoff, we propose a framework for detecting and correcting OS policy misbehavior at runtime. Our approach builds on the observation that while policy implementations may vary across specializations, their objectives often remain invariant. This allows us to monitor policies through kernel-observable signals that capture their intended behavior independently of their implementations.   We establish sufficient conditions under which these signals enable accurate detection and non-degrading repair. We develop a declarative specification language and a lightweight runtime to r
    
[^227]: 基于大型语言模型与形式化验证的割平面生成

    Cut Generation with Large Language Models and Formal Verification

    [https://arxiv.org/abs/2612.29783](https://arxiv.org/abs/2612.29783)

    提出神经符号割平面生成（NSCG）框架，利用大型语言模型提出割平面族及分离算法，并通过 Lean 4 形式化验证其数学正确性，从而自动化混合整数规划求解器中割平面族的开发过程。

    

    割平面是现代混合整数规划求解器的重要组成部分。然而，传统上开发一个新的割平面族需要优化专家付出大量努力来证明其有效性并设计有效的分离算法。在本文中，我们开发了一个神经符号割平面生成（NSCG）框架来自动化这一过程。我们使用大型语言模型（LLM）来提出割平面族及其分离算法，同时使用 Lean 4 来检查所需的数学性质。对于每个生成的割平面族，LLM 需要证明每个割平面对所有问题实例的整数可行解都是有效的。对于每个分离器，它需要证明每个返回的割平面都属于该割平面族，并且在运行时提供的分数解处被违反。无效的割平面无法通过形式化验证，因此无法进入求解器。我们将 NSCG 应用于带容量约束的车辆路径问题（CVRP）和最大……（摘要在此处截断）

    arXiv:2612.29783v1 Announce Type: new  Abstract: Cutting planes are an important component of modern mixed integer programming solvers. However, developing a new cut family traditionally requires substantial effort from optimisation experts to prove its validity and design an effective separation algorithm. In this paper, we develop a Neuro-Symbolic Cut Generation (NSCG) framework to automate this process. We use a large language model (LLM) to propose cut families and their separation algorithms, while Lean 4 checks their mathematical properties required. For each generated family, the LLM needs to prove that every cut is valid for the integer-feasible solutions of all problem instances. For each separator, it needs to prove that every returned cut belongs to the family and is violated by a fractional solution supplied at run time. An invalid cut cannot pass formal verification and thus cannot reach the solver. We apply NSCG to the capacitated vehicle routing problem (CVRP) and the ma
    
[^228]: 遗忘式编排：小Token预算下的多模型智能体数学发现

    Amnesic Orchestration: Multi-Model Agentic Mathematical Discovery on Small Token Budgets

    [https://arxiv.org/abs/2612.29781](https://arxiv.org/abs/2612.29781)

    该论文提出“遗忘式编排”方法（在LABRAT和ChatSnap中实现），通过在每个情节与模型边界丢弃助手的推理文本，规避长会话中“框架锁定”与自动压缩所累积的错误假设，从而以极小的token预算实现多模型智能体的数学发现。

    

    当前的自主研究系统遵循两种设计：单模型扩展思考——为每个问题运行长达数小时的单一连续推理轨迹；或上下文工程化的多智能体循环——在各轮次之间传递不断增长的叙事式摘要。我们审计了809个长上下文会话（74,175个规划器步骤、123,786次工具调用）以及44份跨平台转录文本（82.14 MB）。精确文件编辑的召回率在51万活跃提示token范围内保持平稳（50万以上为98.11%，对比10万至20万区间的98.34%，r = +0.0081）。长会话会因“框架锁定”而停滞：在转录文本超过20万字符后，一次未经检验的归约中止会使后续工具调用减少32.4%，而自动压缩则会把失效的坐标选择和未经证明的不可能性断言复制到每次重启中。我们提出遗忘式编排，这是一种在LABRAT和ChatSnap中实现的运行方法，它在情节与模型边界处丢弃助手的散文式文本。短波（跨1,916个数学……，中位输出token为97,067）……（摘要原文在此处截断）

    arXiv:2612.29781v1 Announce Type: new  Abstract: Current autonomous research systems follow two designs: single-model extended thinking that runs one continuous reasoning trace for hours per problem, or context-engineered multi-agent loops that pass growing narrative summaries across turns. We audit 809 long-context sessions (74,175 planner steps, 123,786 tool calls) and 44 cross-platform transcripts (82.14 MB). Exact file-edit recall stays flat through 510k active prompt tokens (98.11% above 500k versus 98.34% at 100k to 200k, $r = +0.0081$). Long sessions stall from Frame Lock. Past 200k transcript characters, one untested reduction stop cuts subsequent tool calls by 32.4%, and auto-compaction copies dead coordinate choices and unproved impossibility claims into every restart. We present Amnesic Orchestration, an operating method implemented in LABRAT and ChatSnap that discards assistant prose at episode and model boundaries. Short waves (97,067 median output tokens across 1,916 math
    
[^229]: 门禁应该阅读智能体的解释吗？一项关于LLM动作门禁中关联失效的预注册测试

    Should the Gate Read the Agent's Explanation? A Pre-Registered Test of Correlated Failure in LLM Action Gates

    [https://arxiv.org/abs/2612.29776](https://arxiv.org/abs/2612.29776)

    该论文通过预注册实验发现，让LLM门禁阅读智能体的解释并不会增加漏检错误拦截或误拦截率，表明在这种动作审批场景下展示智能体解释并不会引发“关联失效”风险。

    

    为了防止AI智能体执行代价高昂的错误操作，例如不当退款或访问授权，团队越来越多地在智能体前面放置第二个LLM“门禁”，在执行前批准或阻止操作。一个设计问题是：门禁是否应该看到智能体的解释？虽然解释可以提供上下文，但一个针对错误操作的看似合理的理由可能会把门禁也引向犯同样的错误，即“关联失效”。我们进行了一项预注册实验，涵盖600个合成运营决策（445个正确，155个错误），在三种条件下测试两种LLM门禁配置：仅动作、动作加上智能体未经编辑的解释，以及动作加上带有不信任警告的解释。对于验证性配置，展示解释没有观察到漏检的增加（两种条件下均为0/155），也没有统计上显著的误拦截变化（445个中3个对4个）。对于成本较低的探索性配置（摘要截断于此）……

    arXiv:2612.29776v1 Announce Type: new  Abstract: To prevent AI agents from executing costly mistakes, such as improper refunds or access grants, teams increasingly place a second LLM "gate" in front of the agent to approve or block actions before execution. A design question is whether the gate should see the agent's explanation. While explanations can provide context, a plausible rationale for a wrong action could pull the gate into making the same mistake, a correlated failure. We run a pre-registered experiment across 600 synthetic operations decisions (445 correct, 155 wrong) to test two LLM gate configurations under three conditions: action only, action plus the agent's unedited explanation, and action plus explanation with a distrust warning. For the confirmatory configuration (A), showing the explanation produced no observed increase in misses (0/155 in both conditions) and no statistically supported change in false blocks (3 vs. 4 of 445). For the lower-cost, exploratory config
    
[^230]: 混合专家模型需要多少个适配器？面向高效微调与多租户服务的共享专家适配器

    How Many Adapters Does a Mixture-of-Experts Model Need? Shared Expert Adapters for Efficient Tuning and Multi-Tenant Serving

    [https://arxiv.org/abs/2612.29764](https://arxiv.org/abs/2612.29764)

    该论文提出共享专家适配器方法，通过在一组专家间共享同一个 LoRA 适配器并在聚合 token 上训练，从偏差-方差角度证明在典型微调规模下所需适配器数量远少于专家数量，其中每个专家并行设备共享一个适配器的 ShLoRA 即可达到甚至超越逐专家适配器的效果。

    

    在混合专家模型中，专家层占据了大部分参数，因此应成为参数高效微调的主要目标。最自然的方法是对每个专家应用低秩适配，为每个专家配备其专属的、基于该专家接收到的 token 训练的适配器。然而，预训练的 MoE 路由器会将下游 token 高度不均匀地分配给各个专家，导致许多这样的适配器因训练 token 过少而难以可靠地学习。为解决这一问题，我们研究了共享专家适配器，即在一组专家之间共享同一个适配器，并在整组专家聚合的 token 上进行训练。我们从偏差-方差的角度分析了这种共享结构，结果表明，在典型的微调规模下，这种权衡更倾向于使用远少于专家数量的适配器。特别是，简单地让每个专家并行（EP）设备上的专家共享一个适配器——我们称之为 ShLoRA——就已经能够达到甚至超越（原文在此处截断）……

    arXiv:2612.29764v1 Announce Type: cross  Abstract: In Mixture-of-Experts (MoE) models, the expert layers hold most of the parameters and should therefore be the main target of parameter-efficient fine-tuning. The most natural way is to apply low-rank adaptation (LoRA) to each expert, giving every expert its own adapters trained on the tokens it received. However, pretrained MoE routers distribute downstream tokens highly unevenly, leaving many of these adapters with too few tokens to be learned reliably. To address this, we study shared expert adapters, which share one adapter across a group of experts and train it on the aggregated tokens of the entire group. We analyze this sharing structure from a bias-variance perspective and show that, at typical fine-tuning scales, the trade-off favors far fewer adapters than the number of experts. In particular, simply sharing one adapter among the experts on each expert-parallel (EP) device, which we call ShLoRA, already matches or outperforms 
    
[^231]: 概率引导推理：一种新的弹性测试时推理范式

    Probability-Guided Reasoning: A New Elastic Test-Time Reasoning Paradigm

    [https://arxiv.org/abs/2612.29759](https://arxiv.org/abs/2612.29759)

    提出概率引导推理（PGR）范式，通过按需读取的答案概率和路径概率两个中间信号，实现弹性自适应的单路径控制与多路径融合推理，并能恢复任何已完成路径都未能得出的正确答案。

    

    传统的测试时扩展方法生成完整的推理路径，将答案选择限制在最终的token输出上，并依赖启发式共识来决定停止时机。我们提出概率引导推理（PGR），这是一种利用两个按需读取的中间概率来引导测试时计算的范式：答案概率，用于估计每个候选答案正确的可能性；路径概率，用于预测继续当前路径能否成功。利用这两个信号，PGR实现了弹性推理，涵盖单路径控制（包括推理前的候选剪枝、高答案概率时的提前停止、低路径概率时的路径终止）以及以路径概率加权的多路径融合——能够适应任意计算预算，并能恢复在没有PGR的情况下任何已完成路径都从未产生过的正确答案。当原始概率过于自信时，一个用交叉熵训练的轻量级门控LoRA读取器可以校准这两个信号。

    arXiv:2612.29759v1 Announce Type: new  Abstract: Conventional test-time scaling generates complete reasoning paths, limits answer selection from final token outputs and relies on heuristic consensus to stop. We introduce Probability-Guided Reasoning(PGR), a paradigm that steers test-time compute using two intermediate probabilities read on demand: Answer Probability, estimating each candidate's likelihood of correctness, and Path Probability, predicting whether continuing the current path will succeed. Using both signals, PGR enables elastic inference across single-path control (including pre-reasoning candidate pruning, early stopping on high Answer Probability, and path failing on low Path Probability) and multi-path fusion weighted by Path Probability---adapting to arbitrary budgets and recovering correct answers never produced by any finished path without PGR. When raw probabilities are overconfident, a lightweight gated LoRA reader trained with cross-entropy calibrates both signal
    
[^232]: Delta Steering：RLVR 数学推理能力能否跨模型迁移？

    Delta Steering: Can RLVR Math Reasoning Transfer Across Models?

    [https://arxiv.org/abs/2612.29747](https://arxiv.org/abs/2612.29747)

    该研究通过分解秩-1 权重更新发现，RLVR 数学推理能力难以跨模型迁移的原因并非简单的尺度失配，因为目标模型的输入依赖尺度与源模型差异显著，且直接替换源尺度并无效果。

    

    基于可验证奖励的强化学习能够显著提升大语言模型的数学推理性能。近期研究表明，其中一部分提升集中在低秩权重更新中，这引出了一个自然的问题：能否提取这些更新并将其迁移到另一个模型，而无需对该模型进行重新训练？我们使用 Qwen2.5-1.5B 模型研究了这一问题。首先，我们证明秩-1 权重更新由两部分组成：输出方向 $u$ 和依赖于输入的尺度 $v^\top x$（命题 1）。接着，我们比较了源模型与目标模型中该尺度的差异：目标模型中该尺度的幅值平均仅为源模型的 45.6%，且在 12.0% 的投影-问题比较中符号相反。然而，用源自源模型的尺度替换目标模型的尺度，其效果并不比将源尺度在各问题间随机打乱更好。因此，这种简单的尺度失配并不能解释迁移失败的原因。

    arXiv:2612.29747v1 Announce Type: new  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR) can substantially improve the mathematical reasoning performance of large language models. Recent work shows that some of these improvements are concentrated in low-rank weight updates, which raises a natural question: can we extract these updates and transfer them to another model without retraining it? We study this question using Qwen2.5-1.5B models. First, we show that a rank-1 weight update has two parts: an output direction $u$ and an input-dependent scale $v^\top x$ (Proposition 1). Next, we compare this scale in the source and target models. Its magnitude in the target is, on average, 45.6% of its magnitude in the source, and its sign differs in 12.0% of the projection-problem comparisons. However, replacing the target scales with source-derived scales performs no better than shuffling the source scales across problems. Thus, this simple scale mismatch does not explain the tra
    
[^233]: JEPath：一种用于第一人称导航的世界模型

    JEPath: a world model for first-person navigation

    [https://arxiv.org/abs/2612.29746](https://arxiv.org/abs/2612.29746)

    提出JEPath——一种联合预测未来视觉特征与自身运动的JEPA世界模型，通过结合视觉与相对空间信息而非绝对位置编码，解决了第一人称导航中的感知混叠与跨地图泛化难题。

    

    将JEPA世界模型与测试时轨迹优化相结合，最近在以单一目标图像为条件的任务上取得了强劲的成果。然而，这些结果大多假设环境是完全可观测的，将其应用于第一人称导航会带来特殊的挑战。在本研究中，我们提出了PADoom，这是一个基于ViZDoom构建的基准测试，其中相同的环境和轨迹既可以从完全可观测的俯视视角观察，也可以从第一人称视角观察。我们表明，感知混叠现象（即不同位置产生几乎完全相同的观测）需要将视觉信息和空间信息相结合，并且空间信号必须避免使用绝对位置编码才能实现跨地图的泛化。基于这些发现，我们提出了JEPath，这是一种新型的JEPA世界模型，它能够根据观测和动作联合预测未来的视觉特征和自身运动。与预测绝对位置的模型不同，JEPath（原文此处截断）

    arXiv:2612.29746v1 Announce Type: cross  Abstract: JEPA world models combined with test-time trajectory optimization have recently achieved strong results on tasks conditioned on a single goal image. However, most of these results assume fully observable environments, and their adaptation to first-person navigation raises specific challenges. In this study, we introduce PADoom, a benchmark built on ViZDoom where the same environments and trajectories can be observed either from a fully observable top-down view or from a first-person view. We show that perceptual aliasing, where different locations produce nearly identical observations, requires combining visual and spatial information, and that the spatial signal must avoid absolute position encoding to generalize across maps. Based on these findings, we propose JEPath, a new JEPA world model that jointly predicts future visual features and ego-motion from observations and actions. Unlike models that predict absolute position, JEPath p
    
[^234]: 基于智能苹果传感器记录的历史条件化苹果硬度预测：循环神经网络模型与表格模型的比较

    History-Conditioned Apple Firmness Prediction from Smart-Apple Sensor Records: A Comparison of Recurrent and Tabular Models

    [https://arxiv.org/abs/2612.29743](https://arxiv.org/abs/2612.29743)

    该论文提出一种历史条件化的苹果硬度预测流程，将智能苹果传感器的历史读数与声明的未来温湿度条件相结合，系统比较了LSTM、GRU循环网络与八种表格模型，并发现经训练数据验证选出的普通最小二乘（OLS）模型即可有效预测苹果硬度。

    

    将环境感知与苹果品质预测相连接，需要在记录的传感器历史数据、指定的未来环境条件与独立测量的品质响应之间建立可复现的关联。我们提出并评估了一种历史条件化的硬度预测工作流程，该流程结合了智能苹果传感器读数的已观测前缀、指定的预测时间范围以及声明的未来温度和相对湿度。十七个实验室评估条件（每个条件包含180个硬度读数）被划分为十二个训练条件和五个测试条件。四个前向验证折将数据缩放、候选模型选择和预测误差校准限制在训练数据之内。LSTM和GRU网络以及八个表格模型对比方法被用于以实验室报告的单位（kg）预测条件平均硬度。仅在训练数据上进行验证选出了普通最小二乘法（OLS），其测试集平均绝对误差（MAE）为……

    arXiv:2612.29743v1 Announce Type: new  Abstract: Linking environmental sensing to apple-quality prediction requires a reproducible connection between recorded sensor histories, specified future environmental conditions and independently measured quality responses. We present and evaluate a history-conditioned firmness-prediction workflow that combines an observed prefix of smart-apple sensor readings, a requested forecast horizon and declared future temperature and relative humidity. Seventeen laboratory assessment conditions, each comprising 180 firmness readings, are divided into twelve training and five test conditions. Four forward validation folds restrict scaling, candidate selection and forecast-error calibration to the training data. LSTM and GRU networks and eight tabular comparators predict condition-mean firmness in the unit reported by the laboratory (kg). Validation on training data alone selects ordinary least squares (OLS), which yields a test mean absolute error (MAE) o
    
[^235]: 基于第一性原理与递归自我改进的虚拟生命：八个虚拟器官案例研究

    Virtual life from first principles and recursive self-improvement: eight virtual organs as case studies

    [https://arxiv.org/abs/2612.29735](https://arxiv.org/abs/2612.29735)

    该论文从第一性原理物理定律构建了八个虚拟器官模型，并通过120代验证器门控的递归自我改进机制持续优化，展示了将物理先验知识与自动化搜索相结合来构建可自我改进的数字生命孪生体的框架。

    

    我们从第一性原理物理定律出发构建了八个虚拟器官和组织——心肌细胞、肝细胞、肿瘤-免疫共培养、肠上皮、肺泡微环境、胰腺β细胞、卵母细胞纺锤体和神经干细胞——每一个均经过120代验证器门控的递归自我改进（RSI）。第一性原理设定了假设空间：从电荷平衡、质量平衡、杀伤/增殖通量、细胞旁电导、环路增益、刺激-分泌耦合、纺锤体力学和基因调控启动出发，我们推导出无量纲群、比率与阈值，并将其作为候选交互基因交给搜索过程。RSI作用于一个结构化的数字孪生体，其基因组由权重向量和二元架构基因组成：基于训练+开发池的5折交叉验证验证器为每个提案评分，验证器引导的扫描在每一代测试所有未激活的候选基因，残差扫描则通过拟合残差提出新的项……

    arXiv:2612.29735v1 Announce Type: cross  Abstract: We build eight virtual organs and tissues - cardiomyocyte, hepatocyte, tumour-immune co-culture, gut epithelium, alveolar niche, pancreatic beta-cell, oocyte spindle and neural stem cell - each from a first-principles physical law and each improved by 120 generations of verifier-gated recursive self-improvement (RSI). First principles set the hypothesis space: from charge balance, mass balance, kill/birth flux, paracellular conductance, loop gain, stimulus-secretion coupling, spindle mechanics and gene-regulatory priming we derive dimensionless groups, ratios and thresholds and hand them to the search as candidate interaction genes. RSI acts on a structured twin whose genome is a weight vector plus binary architecture genes: a 5-fold cross-validated verifier on the train+development pool scores every proposal, a verifier-guided sweep tests all inactive candidates each generation, a residual scan proposes terms from fitting residuals, a
    
[^236]: 测量与缓解思维链伪造

    Measuring and Mitigating Chain-of-Thought Forgery

    [https://arxiv.org/abs/2612.29723](https://arxiv.org/abs/2612.29723)

    该论文提出Thought Transfer攻击生成方法，通过复用模型在良性场景下的推理作为对抗载荷，在六个开源模型上测得超过76%的思维链伪造率，并进一步用强化学习后训练来增强模型对此类攻击的防御能力。

    

    思维链伪造是一种攻击方式，它将类似推理的文本插入低优先级输入中，以诱导模型违反高优先级指令或绕过安全约束。这种攻击的有效性取决于能否生成与目标模型推理分布相匹配的载荷。而生成此类载荷的困难限制了对模型易感性的忠实评估以及针对该攻击的对抗训练。我们提出了Thought Transfer（思维迁移），这是一种攻击生成流水线，它将模型在良性环境中的推理复用为对抗环境中的攻击载荷。我们将Thought Transfer同时用于评估和对抗训练。首先，我们改进了指令层级基准来评估思维链伪造，在六个开源权重模型上均实现了较高的思维链伪造率（在IHEval上超过76%）。其次，我们使用强化学习（RL）对指令微调模型进行后训练以抵抗这些攻击。

    arXiv:2612.29723v1 Announce Type: cross  Abstract: Chain-of-thought (CoT) forgery is an attack that inserts reasoning-like text into lower-priority inputs to induce models to violate higher-priority instructions or circumvent safety constraints. The effectiveness of this attack depends on generating payloads that match the target model's reasoning distribution. The difficulty of producing such payloads limits both faithful evaluation of model susceptibility and adversarial training against the attack. We introduce Thought Transfer, an attack-generation pipeline that reuses a model's reasoning from a benign setting as a payload in an adversarial setting. We use Thought Transfer for both evaluation and adversarial training. First, we adapt instruction-hierarchy benchmarks to evaluate CoT forgery, achieving high CoT Forgery Rates (above $76\%$ on IHEval) across six open-weight models. Second, we post-train an instruction-tuned model with reinforcement learning (RL) to resist these attacks
    
[^237]: 基于学习输运与重加权的部分可观测马尔可夫决策过程（POMDP）半隐式信念近似

    Semi-Implicit Belief Approximation with Learned Transport and Reweighting for POMDPs

    [https://arxiv.org/abs/2612.29701](https://arxiv.org/abs/2612.29701)

    该论文提出生成式信念变分推断（GBVI），将信念更新分解为学习到的输运与重加权两个环节，使POMDP中的信念估计在信息性观测长期缺失、误差持续累积的情况下，仍能同时具备传递信念的一致性与单次更新修正信念的表达能力。

    

    在部分可观测马尔可夫决策过程（POMDP）中，信念估计需要在给定动作与观测历史的条件下近似潜在状态的后验分布。然而在许多应用领域中，观测可能在连续多个时间步内不携带任何关于状态的信息，导致信念的误差不断累积。要将这些误差保持在较小水平，既需要在下一个信息性观测到来之前持续传递信念的一致性，也需要在该观测到来时通过单次更新对其加以修正的表达能力。现有的信念表示方法默认信息性观测会定期到达：它们要么在训练过程中依赖真实状态，要么会丢失下一个信息性观测所支持的假设。我们提出了生成式信念变分推断（GBVI），其建立在这样一个洞察之上：信念的任何变化都可以分解为输运（transport，即移动概率质量）与重加权（reweighting，即就地调整概率质量）两部分。半隐式变分推断将……（原文摘要在此处截断，内容不完整）

    arXiv:2612.29701v1 Announce Type: cross  Abstract: Belief estimation in POMDPs requires approximating the posterior over latent states given a history of actions and observations. In many domains, however, the observations carry no information about the state for many consecutive timesteps, and the belief's errors accumulate. Keeping these errors small requires consistency in carrying the belief forward until the next informative observation and expressiveness in correcting it in a single update when that observation arrives. Existing belief representations assume that informative observations arrive regularly: they either rely on ground-truth states during training, or lose the hypothesis that the next informative observation supports. We propose Generative Belief Variational Inference (GBVI), built on the insight that any change in a belief decomposes into transport, which moves probability mass, and reweighting, which adjusts it in place. Semi-implicit variational inference splits t
    
[^238]: 使用花火游戏提示编码走法建议

    Encoding Move Recommendations using Hanabi Hints

    [https://arxiv.org/abs/2612.29698](https://arxiv.org/abs/2612.29698)

    该论文将花火游戏中的建议策略从仅限5人游戏推广到3至5人游戏，并提出了带状态的3人动态建议策略，证明合法提示之间的位置区分可以支撑人类玩家能够掌握的简单高效的建议约定。

    

    花火（Hanabi）游戏只允许数字和颜色提示。然而，在合法提示之间进行的选择可以承载一种约定俗成的信息。我们将 Cox 等人（2015）的建议策略从仅适用于5人游戏推广到3人、4人和5人游戏，且不允许使用非官方的零卡提示。在每种设置下进行500次带种子的模拟中，我们的简单建议策略取得了23.55、23.65和23.03的平均分数。我们还引入了一个更复杂且带状态的3人动态建议策略，取得了24.59的平均分数，其中77.0%为完美游戏；相比之下，一个启发式全信息基准为24.94。我们的结果表明，合法提示之间的位置区分可以支持简单、紧凑、高性能的建议约定，且这些约定是人类玩家可以掌握的。

    arXiv:2612.29698v1 Announce Type: new  Abstract: Hanabi allows only rank and color hints. However, the choice among legitimate hints can carry a conventional message. We generalize Cox et al. (2015)'s Recommendation Strategy from 5-player only to 3-, 4-, and 5- player games without permitting non-official zero-card hints. Across 500 seeded simulations per setting, our Simple Recommendation strategy achieved mean scores of 23.55, 23.65, and 23.03. We also introduced a more complex and stateful 3-player Dynamic Recommendation strategy, which achieved mean score of 24.59 with 77.0% perfect games; compared with 24.94 for a heuristic full-information benchmark. Our results show that positional distinctions among legitimate hints can support simple, compact, high-performing recommendation conventions that are possible for human players to master.
    
[^239]: 从被动观察到自然对话：多模态fMRI基础模型

    From Passive Observation to Natural Conversation with a Multimodal fMRI Foundation Model

    [https://arxiv.org/abs/2612.29697](https://arxiv.org/abs/2612.29697)

    本研究将多模态fMRI基础模型TRIBE v2从被动感知适配到自然对话场景，显著提升了对话过程中脑活动的预测精度，并能零样本迁移到独立的对话语料库。

    

    在真实对话中，人们会在倾听与说话之间交替进行，且他们所说的内容会影响其接下来听到的内容。然而，全脑fMRI基础模型几乎完全是在被动感知任务上进行预训练和评估的。我们通过将TRIBE v2适配到一个非脚本化的被试-实验同谋对话数据集上，来检验此类模型能否迁移至实时对话场景，该数据集为两位说话者分别提供了独立的音频流。在给定相同的文本、音频和视频特征的情况下，适配后的模型对留出BOLD信号的预测比被试专属的岭回归编码器好17%（r=0.187 vs. 0.160），这一提升同时依赖于预训练初始化以及对共享主干网络的微调。适配后的模型可零样本迁移至一个独立的对话语料库（r=0.100 vs. 原始TRIBE v2的0.018），并且在测量目标和运动去噪目标上均为更好的微调初始化。为了将刺激内容与时间轮次结构分离开来……

    arXiv:2612.29697v1 Announce Type: new  Abstract: In live conversation, people alternate between listening and speaking, and what they say influences what they hear next. Whole-brain fMRI foundation models, however, are pretrained and evaluated almost exclusively on passive perception. We test whether such a model transfers to live dialogue by adapting TRIBE v2 to a dataset of unscripted participant-confederate conversations, with separate audio streams for the two speakers. Given the same text, audio, and video features, the adapted model predicts held-out BOLD 17% better than a participant-specific ridge encoder (r=0.187 vs. 0.160), a gain that depends on both pretrained initialization and fine-tuning the shared trunk. The adapted model transfers zero-shot to an independent conversational corpus (r=0.100 vs. 0.018 for raw TRIBE v2) and is a better initialization for fine-tuning there, on measured and motion-denoised targets alike. To separate stimulus content from temporal turn struct
    
[^240]: 生成式推荐并非语言处理：在生成式检索中解耦物品序列与离散词元

    Generative Recommendation Is Not Language Processing: Decoupling Item Sequences from Discrete Tokens in Generative Retrieval

    [https://arxiv.org/abs/2612.29693](https://arxiv.org/abs/2612.29693)

    论文揭示了生成式检索与基于序列嵌入的检索在核心上等价，据此提出CRISP方法，将物品序列建模与离散语义ID生成解耦，从而避免了量化损失和二次方计算开销。

    

    生成式检索将物品量化为离散的语义ID（SID），并自回归地解码目标物品而无需最近邻搜索。效仿大语言模型的做法，主流的生成式检索框架将包含N个物品的序列展平为N × L个词元（L为SID层数），这带来了量化损失和额外的计算开销（注意力机制的复杂度为O(N²L²)，线性层的复杂度为O(NL)）。尽管开创性的生成式检索文献隐含地假设用户历史必须被词元化为SID才能预测SID目标，但这种输入离散化并非必要。基于序列嵌入的检索（Seq-EBR，如SASRec、HSTU）可以以生成式方式进行训练，但它既不需要对物品进行离散化，也不会受到上述问题的困扰。我们揭示了生成式检索与序列嵌入检索之间的核心等价性，并基于这一洞察，提出了连续表示与隔离语义ID预测方法（CRISP）。CRISP旨在将物品序列建模与离散SID生成解耦。

    arXiv:2612.29693v1 Announce Type: new  Abstract: Generative retrieval (GR) quantizes items into discrete Semantic IDs (SIDs) and autoregressively decodes targets without nearest neighbor search. Echoing LLMs, prevailing GR frameworks flatten an $N$-item sequence into $N \times L$ tokens for $L$ SID layers, imposing quantization loss and additional computational costs ($O(N^2L^2)$ for attention and $O(NL)$ for linear layers). Although seminal GR literature implicitly assumes that user history must be tokenized into SIDs to predict SID targets, this input discretization is not necessary. Sequential embedding-based retrieval (Seq-EBR, e.g., SASRec, HSTU) can be trained generatively, but it neither discretizes items nor suffers from these issues. We present a core equivalence between GR and Sequential EBR, and based on this insight, we propose Continuous Representations with Isolated Semantic-ID Prediction (CRISP). CRISP aims to decouple item sequence modeling from discrete SID generation 
    
[^241]: ActivationSMC：基于序贯蒙特卡罗的激活引导优化方法

    ActivationSMC: Sequential Monte Carlo for Optimizing Activation Steering

    [https://arxiv.org/abs/2612.29686](https://arxiv.org/abs/2612.29686)

    提出基于序贯蒙特卡罗的无导数黑盒优化框架 ActivationSMC，通过维护多样化引导配置种群和多保真度调度策略，在不更新模型权重的前提下自动联合优化激活引导的干预位置与强度。

    

    激活引导通过在推理阶段修改预训练语言模型等系统的内部激活来实现控制，但其有效性取决于对干预位置和干预强度的联合决策。这构成了一个在混合离散-连续空间上的困难优化问题：层的选择相互耦合，且奖励函数往往不可微，固定网格搜索或贪婪的解耦搜索难以妥善处理。我们提出了 ActivationSMC，一个基于序贯蒙特卡罗的无导数黑盒优化框架，它维护一个由完整引导配置组成的种群。该框架通过重加权、重采样和随机变异将种群引导至高奖励区域，同时保持配置的多样性，并采用多保真度调度策略——在早期廉价探索阶段使用小规模子集，在精细优化阶段使用更大规模子集。在不更新模型权重的情况下，ActivationSMC 能够为 COLD-Steer、AUS 等现成的激活引导算子进行自动配置……

    arXiv:2612.29686v1 Announce Type: cross  Abstract: Activation steering controls pretrained language models and beyond at inference by modifying internal activations, but its effectiveness hinges on jointly deciding where and how strongly to intervene. This creates a hard optimization over a mixed discrete-continuous space with coupled layer choices and often non-differentiable rewards, poorly handled by fixed grids or greedy decoupled search. We introduce ActivationSMC, a derivative-free black-box framework based on Sequential Monte Carlo that maintains a population of full steering configurations. It guides the population toward high-reward regions via reweighting, resampling, and stochastic mutation that preserves diverse configurations, with a multi-fidelity schedule that uses small subsets for cheap early exploration and larger subsets for precise refinement. Without updating model weights, ActivationSMC configures off-the-shelf activation steering operators such as COLD-Steer, AUS
    
[^242]: 大语言模型在自我知识与自我态度度量上的规模关系与家族相似性效应

    Scaling Relationships and Family Resemblance Effects in LLMs Across Self-Knowledge and Self-Regarding Disposition Metrics

    [https://arxiv.org/abs/2612.29685](https://arxiv.org/abs/2612.29685)

    该研究在统一协议下测试了20个模型家族共60个模型的多项自我相关度量，发现许多自我知识与自我态度指标随模型规模增长而提升且与通用能力难以分离，但在自我保存倾向等度量上模型家族效应比规模更具解释力。

    

    一些大语言模型的自我建模构念随模型规模变化强烈，而另一些则主要取决于模型家族。本研究在统一协议下，对来自20个模型家族、非嵌入参数量从0.26B到402B的60个模型，测试了多种此前已发表的自我识别与自我态度度量指标。许多与自我相关的度量随模型规模增加而上升，包括明确表述的目标守护、口头表达式的评估意识、人格一致性、自我预测以及配对文本自我识别（但在文本质量控制之后这种关系消失）。在这些指标中，与自我相关的规模扩展在很大程度上与多项选择测试能力（MMLU-Pro）不可分离。在某些情况下，模型家族效应（规格、架构、训练等）比规模解释了更多的变异性，包括双角色自我保存倾向，以及针对中性或更符合HHH（有帮助、诚实、无害）变化的明确目标守护。例如……

    arXiv:2612.29685v1 Announce Type: new  Abstract: Some LLM self-modeling constructs vary strongly with scale, while others depend primarily on model family. A variety of previously published self-recognition and self-regarding disposition metrics are tested under a unified protocol over 60 models spanning 20 model families from 0.26B to 402B non-embedding parameters. Many self-related metrics increase with model scale, including stated goal-guarding, verbal eval-awareness, persona consistency, self-prediction, and paired text self-recognition (but the relationship disappears after text quality control). Across these metrics, self-related size scaling is largely inseparable from capability on multiple-choice tests (MMLU-Pro). Model family effects (spec, architecture, training, etc.) explain more variability than scale in some cases, including two-role self-preservation tendencies and stated goal-guarding for changes that are neutral or more-HHH (helpful, honest, and harmless). For exampl
    
[^243]: 当标志发出命令：代理式自动驾驶中间接提示注入导致工具劫持的安全性分析

    When Signs Give the Orders: A Security Analysis of Tool Hijacking by Indirect Prompt Injection in Agentic Autonomous Driving

    [https://arxiv.org/abs/2612.29683](https://arxiv.org/abs/2612.29683)

    该论文提出DriveInject基准（包含5,988个场景），揭示了在代理式自动驾驶中，路边显示屏文字等对抗性环境信息可通过间接提示注入劫持驾驶代理的工具调用，诱发上下文中不合理的安全关键驾驶行为。

    

    从独立使用大型语言模型（LLM）和视觉语言模型（VLM）转向代理式部署——即模型调用工具并基于外部信息采取行动——带来了新的攻击面。在代理式系统中，工具调用是执行操作的主要机制。由于工具选择依赖于代理对上下文信息的解释，操纵这些信息可能诱发出与上下文不符的工具调用（即工具劫持）。在代理式自动驾驶中，不可信的环境信息（例如路边显示屏上的文字）可以操纵驾驶代理调用安全关键的工具。在这项工作中，我们通过间接提示注入来研究自动驾驶中的工具劫持，即对抗性环境信息诱发出上下文中不合理的驾驶行为。为便于开展研究，我们提出了DriveInject，这是一个包含5,988个……

    arXiv:2612.29683v1 Announce Type: cross  Abstract: The shift from the standalone use of Large Language Models (LLMs) and Vision-Language Models (VLMs) to agentic deployment, in which models invoke tools and act on external information, introduces new attack surfaces. In agentic systems, tool invocation serves as a primary mechanism for performing actions. Since tool selection depends on the agent's interpretation of contextual information, manipulating this information can induce contextually inappropriate tool invocations (tool hijacking). In agentic autonomous driving, untrusted environmental information (e.g., text on roadside displays) can manipulate driving agents into invoking safety-critical tools. In this work, we investigate tool hijacking in autonomous driving through indirect prompt injection, whereby adversarial environmental information induces contextually unjustified driving actions. To facilitate our investigation, we introduce DriveInject, a benchmark comprising 5,988 
    
[^244]: 面向分布式SDN网络加密流量分类的持续选择与剪枝增量学习

    Continuous Select-and-Prune Incremental Learning for Encrypted Traffic Classification in Distributed SDN Networks

    [https://arxiv.org/abs/2612.29678](https://arxiv.org/abs/2612.29678)

    本文提出了一种基于流样本选择策略和模型剪枝的新型两阶段增量学习范式CoSP，用于分布式SDN网络中的加密流量分类，能够在应对新加密协议的同时实现模型的持续演进并缓解灾难性遗忘问题。

    

    流量分类在计算机网络和物联网中扮演着不可或缺的角色。随着网络安全形势的不断演变，多样化的加密协议（如HTTPS、GQUIC和TLS）正日益普及。与此同时，随着深度学习方法的广泛应用，加密流量分类这一挑战重新引起了人们的关注。然而，新加密协议的快速发布要求深度学习模型在包含已知和未知应用加密流量的重构数据集上进行频繁的重新训练。这种需求可能导致灾难性遗忘问题，尤其是在对未知应用进行分类时。为解决这一缺陷，我们提出了一种基于流样本选择策略和模型剪枝的新型两阶段增量学习范式CoSP，以实现模型在未知应用场景下的持续演进。

    arXiv:2612.29678v1 Announce Type: cross  Abstract: Traffic classification plays an indispensable role in Computer Networks and the Internet of Things. As the cybersecurity landscape evolves, a diverse array of encrypted protocols (e.g., HTTPS, GQUIC, and TLS) is becoming increasingly prevalent. Alongside this, the challenge of encrypted traffic classification has garnered renewed attention, fostered by the increasing adoption of Deep Learning (DL) methodologies. Nonetheless, the fast-paced release of new encrypted protocols necessitates frequent retraining of DL models on reformed datasets encompassing encrypted traffic from both known and unknown applications. This requirement can lead to the issues of catastrophic forgetting, particularly when classifying unknown applications. To address this shortcoming, we propose a novel two-stage Incremental Learning (IL) paradigm based on flow-exemplar selection strategy and model pruning, CoSP, to enable continuous model evolution with unknown 
    
[^245]: 新模型，同样的错误：测量连续语言模型版本发布中的包幻觉现象

    Newer Models, Same Mistakes: Measuring Package Hallucination Across Successive Language Model Releases

    [https://arxiv.org/abs/2612.29676](https://arxiv.org/abs/2612.29676)

    本文通过综述九项相关研究发现，由于评估方法的不一致，各研究结果难以直接比较，且新版本语言模型与旧版本存在相同的包幻觉问题，供应链攻击风险并未随模型更新而减少。

    

    arXiv:2612.29676v1 公告类型：交叉  摘要：开发者越来越依赖大型语言模型（LLM）来生成代码。现有研究表明，LLM容易产生不存在的包名幻觉。这会带来潜在的供应链攻击风险：攻击者可以在公共包注册库（如PyPI）上注册这些不存在的包名，从而劫持LLM生成的代码。尽管模型提供商频繁发布模型更新，但目前尚不清楚新版本模型是否比旧版本产生更少的此类包幻觉。本文通过两部分分析研究了不同模型版本发布中的包幻觉现象。首先，我们回顾了九项相关研究，总结其评估方法，并综合了它们在包幻觉问题上的一致与分歧观点。我们发现，由于这些研究在提示词和测量方法上存在差异，它们的结果无法合并比较，且它们在同一模型内部的比较也存在问题。

    arXiv:2612.29676v1 Announce Type: cross  Abstract: Developers are increasingly relying on large language models (LLMs) to generate code. Existing research indicates that LLMs are prone to hallucinating nonexistent package names. This creates a potential supply chain attack: attackers can register these names on public package registries (such as PyPI) and hijack code generated by an LLM. Although model providers frequently release model updates, it remains unclear whether newer releases produce fewer such package hallucinations than older ones.   In this paper, we investigate package hallucination across different model releases through a two-part analysis. First, we review nine related studies, summarizing their evaluation methodologies and synthesizing their agreements and disagreements regarding package hallucination. We find that due to the differences among these studies in their prompts and measurement methods, their results cannot be combined and their comparisons within a model
    
[^246]: 面向硬约束扩散的不确定性感知序贯蒙特卡洛

    Uncertainty-Aware Sequential Monte Carlo for Hard-Constrained Diffusion

    [https://arxiv.org/abs/2612.29660](https://arxiv.org/abs/2612.29660)

    该论文提出UA-SMC，一种无需投影、也无需梯度的硬约束扩散采样器，通过直接估计最终约束满足概率并将其作为Feynman–Kac势函数，克服了现有投影方法和粒子方法在处理不可微或黑盒约束时忽略后验不确定性、扭曲约束分布的缺陷。

    

    部署扩散模型时通常需要满足严格的约束，然而现有方法各有明显缺陷：基于投影的方法依赖较强的假设，且可能扭曲受约束的分布；而粒子方法则基于对终端状态的点预测来构建中间势函数，忽略了后验不确定性。此外，许多实际约束是不可微的或属于黑盒，因此梯度不可用。我们提出了不确定性感知序贯蒙特卡洛（UA-SMC），这是一种无需投影的硬约束扩散采样器。UA-SMC 直接近似最终约束被满足的概率，并将其用作 Feynman–Kac 势函数。一个实用的时间相关调度方案能够捕捉终端不确定性随时间的收缩，同时避免了依赖状态的梯度计算。我们分析了这些势函数中的近似误差如何传播到中间目标，并推导出了有限粒子误差界。

    arXiv:2612.29660v1 Announce Type: cross  Abstract: Deploying diffusion models often requires strict constraints, yet existing methods have distinct drawbacks: projection-based approaches rely on restrictive assumptions and can distort the constrained distribution, while particle methods construct intermediate potentials from point predictions of the terminal state, ignoring posterior uncertainty. Moreover, many practical constraints are non-differentiable or black-box, so gradients are unavailable. We introduce Uncertainty-Aware Sequential Monte Carlo (UA-SMC), a projection-free sampler for hard-constrained diffusion. UA-SMC directly approximates the probability of eventual constraint satisfaction and uses it as a Feynman--Kac potential. A practical time-dependent schedule captures contracting terminal uncertainty while avoiding state-dependent gradients. We analyze how approximation error in these potentials propagates to the intermediate targets and derive a finite-particle error bou
    
[^247]: 亚6GHz无线射线追踪中面向树冠电磁响应的物理引导神经代理模型

    Physics-Guided Neural Surrogates for Tree-Canopy Electromagnetic Responses in Sub-6 GHz Wireless Ray Tracing

    [https://arxiv.org/abs/2612.29656](https://arxiv.org/abs/2612.29656)

    FoliaRT提出了一种物理引导的可复用神经树冠表示，通过可求解的多重散射模型生成训练数据并训练形态条件化神经代理，从而在亚6GHz无线射线追踪中高效且准确地建模植被的透射、吸收与方向性散射响应。

    

    准确建模无线电波在植被中的传播对于无线覆盖预测和网络规划至关重要。然而，传统的射线追踪器通常依赖于简化的植被表示，主要只考虑衰减效应，而忽略了树冠内部电磁相互作用所引起的方向性散射。详细的电磁仿真能够捕捉这些相互作用，但对于大规模无线场景而言计算代价过高。我们提出了FoliaRT，一种可复用的神经树冠表示方法，能够在特定站点的射线追踪中实现高效且具有物理依据的植被建模。FoliaRT首先开发了一个易于处理的多重散射模型，用于生成跨越多种树冠结构和入射波条件的电磁响应。基于这些响应，我们训练了一个形态条件化的神经模型——学习型树冠门户，用于预测透射、吸收和方向性散射等电磁响应。

    arXiv:2612.29656v1 Announce Type: cross  Abstract: Accurately modeling radio propagation through vegetation is essential for wireless coverage prediction and network planning. However, conventional ray tracers often rely on simplified foliage representations that primarily account for attenuation, overlooking the directional scattering caused by electromagnetic interactions within tree canopies. Detailed electromagnetic simulations can capture these interactions but are computationally prohibitive for large-scale wireless scenes. We present FoliaRT, a reusable neural canopy representation that enables efficient, physics-informed vegetation modeling in site-specific ray tracing. FoliaRT first develops a tractable multiple-scattering model to generate electromagnetic responses across diverse canopy structures and incident wave conditions. Using these responses, we train a morphology-conditioned neural model, the learned canopy portal, that predicts transmission, absorption, and direction
    
[^248]: MARCO：利用外部知识进行算法优化的多智能体研究与编码方法

    MARCO: Multi-Agent Research-and-Coding for Algorithm Optimization using External Knowledge

    [https://arxiv.org/abs/2612.29655](https://arxiv.org/abs/2612.29655)

    MARCO是一种将文献研究与代码实现相分离的多智能体算法优化方法，在LZ4无损压缩的GPU优化中自动生成的内核性能超越了nvCOMP基准达2倍。

    

    我们提出了MARCO，一种由多智能体驱动的算法优化方法，该方法明确地将研究阶段（通过智能体的网络搜索和文档阅读工具进行文献调研并设计候选方案）与编码阶段（实现、基准测试以及对结果进行推理）分离开来。该系统由4个智能体组成：研究智能体、编码智能体、评估智能体和审查智能体。这与AlphaEvolve等进化式代码搜索系统及其开源版本OpenEvolve、SimpleTES、SkyDiscover AdaEvolve和EvoX形成对比，后者将同一语言模型直接与程序变异器耦合。我们在LZ4无损压缩的GPU优化上实例化了该方法，以上游开源的CPU参考实现为起点，以闭源的nvCOMP-LZ4编解码器作为基准。在通过Claude Code驱动的Claude Opus-4.8的支持下，我们报告了两个自动生成的GPU内核，其压缩性能超过nvCOMP基准达2倍（压缩）以及……（原文摘要在此处被截断）

    arXiv:2612.29655v1 Announce Type: cross  Abstract: We propose MARCO, a methodology for multi-agent-driven algorithm optimization that explicitly separates the research phase (literature survey and design of proposal alternatives via the agent's web search and document reading tools) from the coding phase (implement, benchmark, and reason about the result). The system comprises 4 agents: research, coding, evaluator and a reviewer agent. This contrasts with evolutionary code-search systems such as AlphaEvolve and its open-source counterparts OpenEvolve, SimpleTES and SkyDiscover AdaEvolve and EvoX, which couple the same language model directly to a program mutator. We instantiate the methodology on the GPU optimization of LZ4 lossless compression, starting from the upstream open-source CPU reference and targeting the closed-source nvCOMP-LZ4 codec as baseline. Driven by Claude Opus-4.8 through Claude Code, we report two generated GPU kernels that exceed nvCOMP by $2\times$ (compress) and
    
[^249]: 无除法结式、全密度模子集和与椭圆曲线上的代数合冲

    Division-Free Resultants, All-Density Modular Subset-Sum, and Algebraic Syzygies on Elliptic Curves

    [https://arxiv.org/abs/2612.29654](https://arxiv.org/abs/2612.29654)

    本文借助 Lean 4 形式化验证，在无除法结式电路（将三次结式的乘法次数从15次降至12次）、全密度模子集和算法（认证时间低于 2^{0.34n}）及椭圆曲线代数合冲等多个领域建立了六项重要成果。

    

    利用不变量门控的多模型发现方法，并结合裸内核 Lean 4.37.0 验证（11个独立零导入模块、2,032个机器验证定理），我们在符号计算、子集和算法、椭圆曲线求和理想、整数直线程序以及词的组合学领域建立了六项成果：（1）任意交换环上的无除法结式电路，以12次一般乘法计算首一三次结式 Res_{3,3}（通过 Bezoutian 展开从15次降低，而 Sylvester 行列式方法需要65次，并配有 F₂ 最优的5乘积双线性阶段），Res_{3,2} 用6次，Res_{4,3} 用15次，对称 4×4 行列式用22次，以及219列的非原生椭圆曲线零知识见证表（从817列缩减3.73倍）；（2）一个深度为3的八臂循环弧 Voronoi 连接结构，以认证时间 < 2^{0.339998n} < 2^{0.3400n} 求解模子集和问题。

    arXiv:2612.29654v1 Announce Type: new  Abstract: Using invariant-gated multi-model discovery paired with bare-kernel Lean 4.37.0 verification (11 standalone zero-import modules, 2,032 machine-checked theorems), we establish six results across symbolic computation, subset-sum algorithms, elliptic-curve summation ideals, integer straight-line programs, and combinatorics on words: (1) Division-free resultant circuits over arbitrary commutative rings computing the monic cubic resultant $\mathrm{Res}_{3,3}$ in 12 generic multiplications (down from 15 via Bezoutian expansion and 65 via Sylvester determinants, with an $\mathbb{F}_2$-optimal 5-product bilinear stage), $\mathrm{Res}_{3,2}$ in 6, $\mathrm{Res}_{4,3}$ in 15, the symmetric $4 \times 4$ determinant in 22, and non-native elliptic-curve zero-knowledge witness tables in 219 columns ($3.73\times$ down from 817). (2) A depth-3 eight-arm cyclic-arc Voronoi join solving modular subset-sum in certified time $< 2^{0.339998 n} < 2^{0.3400 n}
    
[^250]: NVIDIA实验室开放计算机代理（NOCA）：安全、可扩展的计算机使用

    NVIDIA-Labs Open Computer Agent (NOCA): Secure, Scalable Computer Use

    [https://arxiv.org/abs/2612.29645](https://arxiv.org/abs/2612.29645)

    NOCA是一个开源研究框架，通过将模型提议与模型外部的任务运行时权限执行相分离，并将权限分散到代理、主机和目标三层架构中，实现安全且可扩展的计算机使用代理。

    

    计算机使用代理通过图形界面、浏览器和命令行外壳来操作机器，使其能够完成任何应用程序API都未暴露的工作流程。这样的代理以用户的权限行事，同时读取任何人都可能编写的内容，因此核心安全问题在于：它能否在模型外部的控制机制将其影响限制在任务范围内的情况下完成被授权的任务。我们提出了NVIDIA实验室开放计算机代理（NOCA），这是一个用于研究安全计算机使用的开源研究框架。NOCA将提议与权限分离：模型提出计划、操作和完成评估，而模型外部的任务运行时决定哪些提议生效、维护任务状态，并确定任务何时完成。NOCA（1）将权限分散到代理、主机和目标三个层面，在OpenShell沙箱中运行代理，将提供商和工具凭据保留在主机上，并且仅通过……（摘要在此处被截断）

    arXiv:2612.29645v1 Announce Type: new  Abstract: Computer-use agents operate a machine through its graphical interface, browser, and shell, which lets them complete workflows that no application API exposes. Such an agent acts with a user's authority while it reads content that anyone may have written, so the central security question is whether it can complete an authorized task while controls outside the model keep its effects within the task's scope. We present NVIDIA-Labs Open Computer Agent (NOCA), an open-source research framework for studying secure computer use. NOCA separates proposal from authority: models propose plans, actions, and completion assessments, while a task runtime outside the model decides which proposals take effect, maintains the task state, and determines when the task is complete. NOCA (1) divides authority across agent, host, and target, running the agent in an OpenShell sandbox with provider and tool credentials kept on the host and reaching the target onl
    
[^251]: CMOS电压缩放极限下的能耗与可靠性权衡

    Energy--reliability tradeoffs at the limits of CMOS voltage scaling

    [https://arxiv.org/abs/2612.29625](https://arxiv.org/abs/2612.29625)

    本工作建立了超低电压下“可靠地不可靠”CMOS硬件的能耗-可靠性权衡完整物理理论，表明CMOS乘累加电路可在约120mV电压下运行，每次运算能耗比标准1V实现低约40倍，且错误率低到足以支持容错AI模型推理。

    

    人工智能模型或许能够高效地纠正超低电压下“可靠地不可靠”数字处理器所引入的误差：本工作为这类新型硬件固有的能耗-可靠性权衡建立了完整的物理理论，为系统设计打开了大门。我们的分析表明，CMOS乘累加电路可以在低至约120毫伏的电压下高效运行，每次运算的能耗比标准1伏实现低约40倍，同时将错误率维持在足够低的水平，以支持容错AI模型的推理。其他关键电路（如通信互连）中的误差受与我们在此重点研究的逻辑电路相同的物理学规律支配。因此，将我们的理论扩展到涵盖现代AI推理处理器的大多数方面应当是直接可行的：实用的、可靠地不可靠的硬件或许并不遥远。

    arXiv:2612.29625v1 Announce Type: cross  Abstract: AI models may be able to efficiently correct for the errors introduced by ultra-low-voltage, \emph{reliably unreliable} digital processors: this work develops a complete physical theory of the \emph{energy-reliability tradeoffs} inherent to this new type of hardware, opening the door to system design. Our analysis shows that a CMOS multiply-accumulate circuit could operate efficiently at voltages as low as $\sim 120$\, mV, using $\sim 40\times$ less energy per operation than a standard 1\, V implementation, while maintaining error rates low enough to run inference on a fault-tolerant AI model. Errors in other critical circuits, such as communication interconnects, are governed by the same physics as the logic that we focus on here. As such, it should be straightforward to extend our theory to cover most aspects of a modern AI inference processor: useful, reliably unreliable hardware may not be too far out of reach.
    
[^252]: SAM-FoundationX：一个用于毫米级精度零样本6自由度位姿估计的开源端到端感知流水线

    SAM-FoundationX: An Open-Source, End-to-End Perception Pipeline for Millimetre-Accurate Zero-Shot 6-DoF Pose Estimation

    [https://arxiv.org/abs/2612.29622](https://arxiv.org/abs/2612.29622)

    提出了开源端到端感知流水线SAM-FoundationX，通过组合SAM 3、FoundationPose和FoundationStereo等预训练模型，在无需目标物体微调的情况下实现毫米级精度的零样本6自由度位姿估计。

    

    机器人操作需要在工件目录、相机配置和视觉条件可能发生变化的工作单元中实现精确的目标定位。我们提出了SAM-FoundationX，这是一个用于基于CAD模型的6-DoF目标位姿估计的开源感知流水线，它结合了预训练的分割、立体视觉和位姿模型，无需对目标物体进行神经网络微调。SAM 3生成基于文本提示的实例候选，FoundationPose将每个候选与其物体模型进行配准。对于经过标定的多视角RGB输入，FoundationStereo通过可行性感知的立体像对选择提供度量深度；当有实测深度可用时也可以直接使用。几何反馈通过可选的CAD引导重新分割、基于渲染的候选排序以及跨视角位姿融合将各个阶段连接起来。针对特定数据集的配置暴露了部署所需的感知与选择选项，同时保持预训练网络固定不变。

    arXiv:2612.29622v1 Announce Type: cross  Abstract: Robotic manipulation requires accurate object localization in workcells whose part catalogues, camera configurations, and visual conditions can change. We present SAM-FoundationX, an open-source perception pipeline for CAD-based 6-DoF object pose estimation that combines pretrained segmentation, stereo, and pose models without target-object neural-network fine-tuning. SAM 3 generates text-prompted instance proposals, and FoundationPose registers each candidate against its object model. For calibrated multi-view RGB input, FoundationStereo provides metric depth through feasibility-aware stereo-pair selection; measured depth can be used when available. Geometric feedback connects these stages through optional CAD-guided re-segmentation, render-based candidate ranking, and cross-view pose consolidation. Dataset-specific configurations expose the sensing and selection choices needed for deployment while keeping the pretrained networks fixe
    
[^253]: MOSAIC：面向概念学习的模式感知原型神经符号人工智能

    MOSAIC: Mode-Aware Prototypical NeuroSymbolic AI for Concept Learning

    [https://arxiv.org/abs/2612.29621](https://arxiv.org/abs/2612.29621)

    提出MOSAIC方法，仅利用概念级标注通过无限混合模型自动发现概念背后的多个潜在模式，并将其与任意神经符号推理器耦合，理论上证明了最优模式感知预测器可接地概念并以置换等价方式恢复各模式，从而解决了现有单原型方法在概念具有多种实现方式时无法有效缓解推理捷径的问题。

    

    神经符号（NeSy）预测器需要解耦的概念才能实现稳健的泛化，然而仅在知识监督下，它们容易出现推理捷径（RSs），即以非预期语义满足知识的概念映射。原型神经符号预测器通过最少的概念标注来缓解推理捷径问题，但每个概念仅用单个原型进行接地，当一个概念存在多种实现方式（即模式），且这些模式无法先验得知时，这种做法存在局限。我们形式化了每个概念具有多个潜在模式的神经符号数据生成过程，并提出了面向概念学习的模式感知原型神经符号人工智能MOSAIC，该方法仅利用概念级标注，通过无限混合模型发现匿名模式，并将其与任意神经符号推理器耦合。我们推导了其嵌入更新过程，并证明了最优的模式感知预测器能够正确接地概念并以置换等价的方式恢复其模式，查询到原型的距离可以识别这些预测器……

    arXiv:2612.29621v1 Announce Type: cross  Abstract: NeuroSymbolic (NeSy) predictors need disentangled concepts to generalise robustly, yet under knowledge supervision alone they are prone to reasoning shortcuts (RSs): concept mappings that satisfy the knowledge with unintended semantics. Prototypical NeSy predictors mitigate RSs with minimal concept annotations, but ground each concept with a single prototype, which is limiting when a concept has several realisations, or modes, unknown a priori. We formalise a NeSy data-generation process with multiple latent modes per concept and propose Mode-Aware PrOtotypical NeuroSymbolic AI for Concept Learning (MOSAIC), which discovers anonymous modes from concept-level annotations alone using infinite mixtures and couples them with any NeSy reasoner. We derive its embedding update and prove that optimal mode-aware predictors ground the concepts and recover their modes up to a permutation, that query-to-prototype distances identify these predictor
    
[^254]: 基于项目边缘化最大似然估计的LLM评估项目反应理论再思考

    Rethinking Item Response Theory for LLM Evaluation with Item-Marginalized Maximum Likelihood

    [https://arxiv.org/abs/2612.29610](https://arxiv.org/abs/2612.29610)

    该论文发现传统IRT估计适用于“被试多、题目少”的格局，而LLM评估恰好相反（模型少、题目多），因此提出项目边缘化最大似然估计方法——将模型能力视为固定推断目标、基准题目视为随机效应——在题目丰富的评估场景下能显著提高模型排名的准确性。

    

    项目反应理论（IRT）越来越多地被用于对语言模型进行排名、分析基准测试以及降低评估成本。然而，传统的IRT估计方法最初是为“被试众多而题目相对较少”的作答矩阵几何结构设计的。现代大语言模型评估往往逆转了这一格局，即通过数百甚至数千道基准题目来比较少量模型。我们研究了这种不匹配带来的后果，并提出了项目边缘化IRT估计作为一种替代性方案：该方案将被评估模型的能力视为固定的推断目标，而将基准题目视为随机效应。在与六个基准校准的模拟实验中，我们发现了一种依赖于矩阵几何结构的系统性交叉现象：当模型数量充足时，传统的以被试为边缘的IRT表现更好；而当作答矩阵变得“题目丰富”时，项目边缘化方法的优势则日益显著。在仅有12个模型的情况下，项目边缘化方法降低了平均Kendall（原文摘要在此处截断）

    arXiv:2612.29610v1 Announce Type: cross  Abstract: Item Response Theory (IRT) is increasingly used to rank language models, analyze benchmarks, and reduce evaluation cost. Yet conventional IRT estimation was developed for a response matrix geometry with many examinees and comparatively few items. Modern LLM evaluation often reverses this regime, comparing a small number of models on hundreds or thousands of benchmark items. We study the consequences of this mismatch and develop item-marginalized IRT estimation as an alternative formulation which treats evaluated model abilities as fixed inferential targets and benchmark items as random effects. Across simulations calibrated to six benchmarks, we find a systematic geometry-dependent crossover. Conventional person-marginalized IRT performs better when models are abundant, whereas item marginalization becomes increasingly advantageous as the response matrix becomes item rich. With only 12 models, item marginalization reduces average Kenda
    
[^255]: 通过渐进式迁移将稠密推荐知识内化于生成式推荐

    Internalizing Dense Recommendation Knowledge for Generative Recommendation via Progressive Transfer

    [https://arxiv.org/abs/2612.29601](https://arxiv.org/abs/2612.29601)

    提出DEGET渐进式迁移框架，首次将稠密推荐知识内化到生成式推荐原生的编码器-解码器架构中用于训练生成模型本身，通过全目录稠密匹配优化语义投影器与编码器，从而提升生成式推荐性能。

    

    生成式推荐（GR）已成为一种有前景的端到端物品检索范式，它直接从用户交互历史中生成目标物品的语义标识符（SID）。近期研究凸显了稠密推荐（DR）知识对提升生成式推荐性能的价值。然而，现有方法主要将稠密推荐知识用于语义标识符的学习或辅助性稠密检索，而其在训练生成模型本身的潜力尚未得到充分探索。我们提出了DEGET，一个渐进式的稠密到生成迁移框架，将稠密匹配中的稠密推荐知识整合到生成式推荐原生的编码器-解码器架构中。DEGET首先通过全目录稠密匹配联合优化语义投影器与编码器，使其能够从稠密推荐中捕获用户偏好知识；随后利用学到的投影器将物品量化为语义标识符。在冻结整个编码器与稠密物品表示的前提下……

    arXiv:2612.29601v1 Announce Type: cross  Abstract: Generative recommendation (GR) has emerged as a promising paradigm for end-to-end item retrieval, directly generating semantic identifiers (SIDs) of target items from user interaction histories. Recent studies have highlighted the value of dense recommendation (DR) knowledge for improving performance in GR. However, existing approaches primarily exploit DR knowledge for SID learning or auxiliary dense retrieval, leaving its potential for training the generative model itself underexplored. We propose DEGET, a progressive Dense-to-Generative Transfer framework that integrates DR knowledge of dense matching into GR's native encoder-decoder architecture. DEGET first jointly optimizes the semantic projector and encoder through full-catalog dense matching, enabling them to capture user preference knowledge from DR. The learned projector is then used to quantize items into SIDs. With the entire encoder and dense item representations frozen, w
    
[^256]: 结算安全的无服务器计算：验证 Dyson 中“恰好一次”计量的正确性及其仍存在的多计费问题

    Settlement-Safe Serverless Compute: Verifying Exactly-Once Metering in Dyson, and Where It Still Over-Bills

    [https://arxiv.org/abs/2612.29598](https://arxiv.org/abs/2612.29598)

    该论文从生产代码中提取 Dyson 的无服务器计费协议，用 TLA+ 形式化并在全部 7,333 个可达状态上穷尽验证了“恰好一次计费”等九类不变式，同时指出了系统仍可能多计费的场景。

    

    计量式无服务器计算承诺只按作业实际消耗的资源收费，然而在控制器崩溃、响应丢失以及服务提供方 API 最终一致性等故障场景下，保证账单正确性的机制却鲜有描述，更少有被验证。我们分析了 Dyson——一个生产级服务，它将有时限的 Python 工作负载作为单个 Cloud Run Job 运行在固定的 CPU 与 NVIDIA L4 配置上，并将测得的使用量与外部信用账本进行结算。Dyson 在作业启动前预留信用上限，通过私有标识将一次提供方执行与该作业绑定，并在资金变动之前根据提供方的计时数据冻结一份不可变的结算意图。我们从已发布的代码中提取出该协议，用 TLA+ 和可执行模型对其进行形式化，并在全部 7,333 个可达状态上穷尽验证了九类不变式以及活性性质：在所有配置下，作业至多被计费一次，且仅针对提供方记录过的执行；每个作业都能在……（摘要原文在此处截断）

    arXiv:2612.29598v1 Announce Type: cross  Abstract: Metered serverless compute promises to bill only what a job consumes, yet the mechanisms that make such a bill correct under crashed controllers, lost responses and eventually consistent provider APIs are rarely described, let alone verified. We analyse Dyson, a production service that runs bounded Python workloads as single Cloud Run Jobs on fixed CPU and NVIDIA L4 profiles and settles measured usage against an external credit ledger. Dyson reserves a credit ceiling before launch, binds one provider execution to the job by a private identity, and freezes an immutable settlement intent from provider timing before it moves money. We extract the protocol from the shipped code, formalise it in TLA+ and an executable model and exhaustively verify nine invariant families plus liveness over all 7,333 reachable states: a job is charged at most once and only for a provider-recorded execution in every configuration, and every job settles under 
    
[^257]: 测量模型而非驾驶：开环指标在视觉退化下能多好地预测闭环驾驶鲁棒性？

    Measuring the Model, Not the Drive: How Well Do Open-Loop Metrics Predict Closed-Loop Driving Robustness under Visual Degradations?

    [https://arxiv.org/abs/2612.29585](https://arxiv.org/abs/2612.29585)

    该论文首次在相同视觉损坏条件下对同一DriveMoE模型进行开环与闭环评估的直接比较（130次CARLA闭环运行与6,298次帧评估），发现开环指标仅衡量预测敏感性而非实际任务误差，其位移在物理上很小（平均0.7至5.2厘米），因此难以有效预测闭环驾驶鲁棒性。

    

    驾驶策略对相机损坏的鲁棒性通常以开环方式报告：对一帧图像施加损坏，然后测量预测偏移了多少。闭环评估虽然成熟但成本高昂，据我们所知，此前尚未有人在相同损坏条件下对同一策略比较这两种评估方式。我们对DriveMoE——一个混合专家视觉-语言-动作模型——进行了这种比较。我们在CARLA中执行了130次闭环Bench2Drive运行，涵盖十条路线，包括一个干净条件以及四种相机损坏在三个严重程度下的设置，并将干净运行中捕获的帧以相同的逐帧损坏种子通过同一模型进行开环重放（共6,298次帧评估）。该开环量——预测路径点相对于模型自身干净预测的位移——衡量的是敏感性而非任务误差。它在所有损坏类型中都随严重程度增加而增大，但从物理量上看很小：平均为0.7到5.2厘米（摘要原文在此处截断）。

    arXiv:2612.29585v1 Announce Type: cross  Abstract: Robustness of driving policies to camera corruption is usually reported open loop: corrupt a frame and measure how far the prediction moves. Closed-loop evaluation is mature but expensive, and to our knowledge the two have not been compared for the same policy under the same corruptions. We make that comparison for DriveMoE, a mixture-of-experts vision-language-action (VLA) model. We execute 130 closed-loop Bench2Drive runs in CARLA, covering ten routes under a clean condition and four camera corruptions at three severities, and replay the frames captured on the clean runs through the same model open loop with identical per-frame corruption seeds (6,298 frame evaluations). The open-loop quantity, the displacement of the predicted waypoints from the model's own clean prediction, measures sensitivity and not task error. It increases with severity in every corruption family, but it is small in physical terms: 0.7 to 5.2 cm on average and 
    
[^258]: 从观察行为中进行一致性画像归纳，用于语言模型的用户模拟

    Consilient persona induction from observed behaviour for user simulation by language models

    [https://arxiv.org/abs/2612.29581](https://arxiv.org/abs/2612.29581)

    论文提出“一致性画像归纳”方法，通过让语言模型给出在对比情境中均成立的论断来构建用户画像，并推导出基于区分性观察数量而非历史长度的预测误差有限样本界，从而提升用户模拟在新情境中的泛化准确性。

    

    语言模型如今被用于生成所谓的“硅样本”，即通过画像来模拟用户，画像是根据用户行为历史归纳出的简短文本描述。然而，当多种相互竞争的解释都能符合历史记录时，画像可能匹配历史却在新的情境中预测效果不佳。例如，一个只阅读某位记者撰写的政治文章的用户，可能是因为喜欢政治话题，也可能是因为喜欢那位记者；只有将话题与记者区分开来的文章才能分辨这两种情况。在不变性假设下，我们为所有符合历史的解释推导出了预测误差的有限样本上界，该上界取决于区分性观察的数量而非历史记录的长度。这启发我们提出了新方法——一致性画像归纳，该方法要求语言模型给出在相互对比的情境中均成立的论断。在合成用户的餐厅选择和报纸作者归属任务上，该方法提升了留出集上的预测准确率。

    arXiv:2612.29581v1 Announce Type: new  Abstract: Language models are nowadays used to generate so-called silicon samples by simulating users from personas which are short textual descriptions of users induced from their behavioural history. A persona can, however, match the history yet predict poorly in new contexts if competing explanations fit the history. For example, a user who reads political articles by one journalist may like politics or that journalist; only articles separating topic from journalist tell the two apart. Under an invariance assumption, we derive a finite-sample bound on the prediction error of every explanation that fits the history, depending on the number of distinguishing observations rather than the history's length. This motivates our new method, consilient persona induction, which asks a language model for claims that hold across contrasting contexts. On restaurant choice by synthetic users and newspaper authorship attribution, it improves held-out accuracy
    
[^259]: 时间序列基础模型可以成为不规则时间序列的有效预测器

    Time Series Foundation Models Can Be Effective Forecasters for Irregular Time Series

    [https://arxiv.org/abs/2612.29573](https://arxiv.org/abs/2612.29573)

    该研究提出一种受时间点过程启发的事件序列输入接口，使冻结的时间序列基础模型无需规则网格插补即可直接对不规则时间序列进行预测，并在85个Time-IMM序列上证明该接口在多个模型和数据集上比规则网格接口误差更低。

    

    时间序列基础模型在各个领域提供了强大的零样本预测能力。它们无需任务特定训练即可迁移的特性使其在稀疏不规则预测场景中颇具吸引力，然而它们通常应用于规则采样的序列。受时间点过程建模的启发，我们研究了一种推理时的事件序列接口，该接口通过观测值和事件间时间间隔来表示每个观测事件，使冻结的 TSFM 能够在不进行规则网格插补的情况下产生下一事件的值和发生时间的预测。在来自九个数据集族的 85 个 Time-IMM 序列上，对于所评估的五个 TSFM 中的每一个，事件序列接口都比规则网格接口取得了更低的归一化值 MAE 和 MSE；在九个数据集族中的八个上，两种误差也都更低。两种接口使用相同的冻结 TSFM 检查点，并在相同的保留样本上进行评估，这为输入接口可能是影响预测性能的重要因素提供了证据。

    arXiv:2612.29573v1 Announce Type: cross  Abstract: Time series foundation models (TSFMs) offer strong zero-shot forecasting across domains. Their ability to transfer without task-specific training makes them attractive for sparse irregular forecasting, yet they are typically applied to regularly sampled sequences. Inspired by temporal point process modeling, we study an inference-time event-sequence interface that represents each observed event by its value and inter-event interval, enabling frozen TSFMs to produce next-event value and timing forecasts without regular-grid imputation. On 85 Time-IMM series from nine dataset families, the event-sequence interface achieves lower normalized value MAE and MSE than regular-grid interfaces for each of the five evaluated TSFMs; both errors are also lower in 8 of 9 dataset families. Both interfaces use the same frozen TSFM checkpoint and are evaluated on the same held-out examples, providing evidence that the input interface can be an importan
    
[^260]: TriAD：一种三模式自回归-扩散语言模型

    TriAD: A Tri-Mode Autoregressive-Diffusion Language Model

    [https://arxiv.org/abs/2612.29567](https://arxiv.org/abs/2612.29567)

    TriAD通过低秩更新方法在冻结的自回归主干上实现AR生成、独立扩散和自推测解码三种模式，避免了昂贵的全量微调即可恢复扩散性能。

    

    标准自回归（AR）解码每次前向传播只为每个序列生成一个token，限制了吞吐量。扩散语言模型可以并行预测多个token，但许多从AR到扩散的转换方法依赖于昂贵的全量微调。我们研究了低秩更新能否在冻结的AR主干上恢复扩散性能。通过截断奇异值分解（SVD）来近似权重更新，可以保留Fast-dLLM v2和OPDLM的大部分基准性能，但在Dream-Base和Efficient-DLM上效果较差。对于后两个模型，在300M token上对低秩因子和归一化参数进行细化后，几乎可以恢复它们原有的扩散性能。基于这些发现，我们提出了TriAD，它在单个冻结的AR主干上支持AR生成、独立扩散和自推测解码三种模式。从一个预训练的AR检查点出发，我们仅训练可切换……

    arXiv:2612.29567v1 Announce Type: cross  Abstract: Standard autoregressive (AR) decoding generates one token per sequence per forward pass, limiting throughput. Diffusion language models predict multiple tokens in parallel, but many AR-to-diffusion conversion methods rely on costly full fine-tuning. We investigate whether low-rank updates can recover diffusion performance on a frozen AR backbone. Approximating the weight updates via truncated singular value decomposition (SVD) preserves most of the benchmark performance of Fast-dLLM v2 and OPDLM but yields poor results on Dream-Base and Efficient-DLM. For the latter two models, refining the low-rank factors and normalization parameters on 300M tokens nearly restores their original diffusion performance. Motivated by these findings, we introduce \textbf{TriAD}, which supports AR generation, standalone diffusion, and self-speculative decoding on a single frozen AR backbone. Starting from a pretrained AR checkpoint, we train only switchab
    
[^261]: 相位-坐标系-物体：面向机器人操作中一次性模仿学习的执行前筛查

    Phase-Frame-Object: Pre-Execution Screening for One-Shot Imitation Learning in Robotic Manipulation

    [https://arxiv.org/abs/2612.29549](https://arxiv.org/abs/2612.29549)

    提出Phase-Frame-Object（PFO）方法，在执行前对一次性模仿学习中的阶段分割、坐标系对齐和物体绑定进行筛查，利用无量纲松弛量的软最小值决定是否执行、指导重试并排序候选位姿，从而无需逐次部署校准即可提升机器人操作技能迁移的可靠性。

    

    一次性模仿学习将技能从单个演示迁移到具有不同物体位姿的新场景中。在以物体为中心的迁移中，系统需要估计演示的接触阶段边界、场景到机器人的坐标系变换，以及每个阶段对应的物体及其位姿。这些估计共同决定了执行轨迹。然而在接触之后，这些误差会与滑移等扰动相互耦合，因此轨迹偏差无法可靠地指示究竟是哪一项估计出了错。为此，我们提出了Phase-Frame-Object（PFO），它在执行之前对时间上的阶段分割、坐标系对齐和物体绑定进行检查。这些检查返回无量纲的松弛量，每个松弛量在其接受边界处为零。当各松弛量的软最小值非负时，PFO即执行操作，且无需针对每次部署进行校准。在被拒绝后，松弛量可用于选择需要重试的模块，软最小值则用于对候选物体位姿进行排序。在来自七个多阶段任务的451次真实世界测试中，PFO pr……（摘要在此处截断）

    arXiv:2612.29549v1 Announce Type: cross  Abstract: One-shot imitation transfers a skill from a single demonstration to a new scene with different object poses. In object-centric transfer, the system estimates the boundaries of the demonstrated contact phases, the scene-to-robot frame transform, and the object and its pose for each phase. These estimates determine the trajectory. After contact, their errors are coupled with disturbances such as slip, so deviations do not reliably indicate which estimate was wrong. We therefore present Phase-Frame-Object (PFO), which checks temporal phase segmentation, frame alignment, and object binding before execution. The checks return dimensionless slacks, each zero at its acceptance boundary. PFO executes when their soft minimum is nonnegative, without per-deployment calibration. After a rejection, the slacks select the module to retry and the soft minimum ranks candidate object poses. On 451 real-world rollouts from seven multi-phase tasks, PFO pr
    
[^262]: TTS-Route：即时构建的查询自适应测试时扩展图

    TTS-Route: Query-Adaptive Test-Time Scaling Graphs on the Fly

    [https://arxiv.org/abs/2612.29495](https://arxiv.org/abs/2612.29495)

    该论文提出了查询自适应测试时扩展路由这一新问题，针对每个查询的需求动态选择模型、扩展策略和TTS图结构，从而在给定平均计算预算下最大化LLM性能。

    

    测试时扩展通过在推理时分配额外计算来提升大型语言模型的性能。然而，现有工作通常优化任务级别的计算分配，例如在整个任务中使用单一的TTS图，忽视了每个查询之间计算需求的巨大差异。因此，我们研究了一个新颖的问题——查询自适应TTS路由：给定一个从弱到强的LLM模型池和一个目标平均计算预算，目标是为每个查询自适应地选择模型、扩展策略以及实际实现的TTS图。这一任务具有挑战性，因为非欧几里得的TTS图难以直接预测，具有信息量的配置信号尚不明确，且全局计算预算需要在各查询之间自适应分配。为应对这些挑战，我们的初步实验揭示了三个关键洞察：（1）TTS图应根据运行时的响应质量进行自适应调整；（2）每个动作的成功概率提供了一个稳定的学习目标；

    arXiv:2612.29495v1 Announce Type: cross  Abstract: Test-Time Scaling (TTS) improves large language models (LLMs) by allocating additional computation at inference time. However, existing work typically optimizes task-level compute allocation, such as using a single TTS graph across a task, overlooking substantial variation in per-query compute requirements. We therefore study a novel problem of query-adaptive TTS routing: given a weak-to-strong LLM pool and a target average compute budget, the goal is to adaptively select the model, scaling strategy, and realized TTS graph for each query. This is challenging because non-Euclidean TTS graphs are difficult to predict directly, informative configuration signals remain unclear, and global compute must be allocated adaptively across queries. To address these challenges, our pilot experiments reveal three insights: (1) TTS graphs should adapt to runtime response quality; (2) per-action success probabilities provide a stable learning target; 
    
[^263]: 开发面向NCNR工具与数据的超级智能（SI）智能体系统

    Developing a Super Intelligence (SI) agent system for NCNR tools and data

    [https://arxiv.org/abs/2612.29481](https://arxiv.org/abs/2612.29481)

    本文提出CHRNS-SI——基于NIST本地RChat大语言模型服务构建、通过模型上下文协议接入20个设施工具的智能体，并揭示了大语言模型智能体在用户设施中发挥效用的关键前提是设施已有的API与数据基础设施。

    

    大语言模型（LLM）智能体日益被提出作为帮助研究人员使用用户设施的仪器、数据和软件的一种方式，但对于设施必须预先具备哪些条件才能使这类智能体真正发挥作用，关注却相对较少。CHRNS-SI对这一问题进行了考察，它是基于NIST本地部署的RChat大语言模型服务构建的智能体，服务于NIST中子研究中心（NCNR）——该中心每年接待数百名客座研究人员，拥有28台仪器。CHRNS-SI通过模型上下文协议为模型提供对20个工具的访问，涵盖仪器日程安排、原始数据目录、实验记录表、人员目录、实时氦气库存、设施文档检索，以及reductus反射率数据还原服务。这些工具大多是设施过去开发的应用程序接口（API）之上的轻量封装，而reductus在集成过程中未对其原有部分进行任何改动……（原文摘要在此处截断）

    arXiv:2612.29481v1 Announce Type: cross  Abstract: Large language model (LLM) agents are increasingly proposed as a way to help researchers work with instruments, data, and software of user facilities, but less attention has been given to what a facility must already have in place for such an agent to be useful. This question is examined by CHRNS-SI, an agent built on NIST's on-premises RChat LLM service for the NIST's Center for Neutron Research (NCNR), which hosts hundreds of guest researchers each year across 28 instruments. CHRNS-SI gives the model access to 20 tools through the Model Context Protocol, covering instrument schedules, raw data catalogs, experiment logsheets, the personnel directory, live helium inventory, retrieval over facility documentation, and the reductus reflectometry reduction service. Most of these tools are thin wrappers over application programming interfaces (APIs) that the facility developed in the past, and reductus was integrated with no changes to its 
    
[^264]: HumAInFlow：一个用于社会技术流程仿真与公平性分析的无代码工具

    HumAInFlow: A No-Code Tool for Socio-Technical Process Simulation and Fairness Analysis

    [https://arxiv.org/abs/2612.29467](https://arxiv.org/abs/2612.29467)

    本文提出HumAInFlow——一个无代码平台，用于社会技术流程的建模、仿真与公平性分析，支持在流程各环节注入偏差与缓解干预，以研究局部偏差如何在整个流程中传播及其缓解效果。

    

    社会技术流程中的公平性取决于人类、组织和技术组件在各活动与决策之间的交互方式。因此，评估公平性需要考察不公平效应产生于何处，以及它们如何在流程中传播。我们提出了HumAInFlow，这是一个用于建模、执行、仿真和分析社会技术流程的无代码平台，专门支持面向公平性的实验。HumAInFlow允许分析师在选定的流程步骤中注入偏差并应用缓解干预措施，以研究其对流程行为和结果的影响。通过将基线执行与有偏差或经过缓解的变体进行比较，分析师可以检查中间结果、路由决策和最终结果的变化。这些比较支持研究局部偏差如何影响整个流程，以及候选缓解措施能否减少其下游后果。

    arXiv:2612.29467v1 Announce Type: cross  Abstract: Fairness in socio-technical processes depends on how human, organisational, and technical components interact across activities and decisions. Assessing fairness therefore requires examining both where unfair effects arise and how they propagate through a process. We present HumAInFlow, a no-code platform for modelling, executing, simulating, and analysing socio-technical processes with dedicated support for fairness-oriented experimentation. HumAInFlow allows analysts to inject bias and apply mitigation interventions at selected process steps to investigate their effects on process behaviour and outcomes. By comparing baseline executions with biased or mitigated variants, analysts can examine changes in intermediate results, routing decisions, and final outcomes. These comparisons support the investigation of how local biases affect the wider process and whether candidate mitigations reduce their downstream consequences. We make the d
    
[^265]: 黑盒的玻璃盒：探测小型LLM的内部信号以实现更好的验证与推理

    Glassbox for a Black Box: Probing Small LLMs' Internal Signals for Better Verification and Reasoning

    [https://arxiv.org/abs/2612.29452](https://arxiv.org/abs/2612.29452)

    提出Glassbox验证器，通过对冻结的小型开放权重模型的内部激活（注意力头或MLP神经元）进行线性探针，有效检测黑盒大模型推理产生的错误答案，性能超过以同一模型充当裁判的方法。

    

    大语言模型（LLM）能够生成看似有说服力的推理过程，却最终得出错误答案。对于GPT这类黑盒LLM，可能揭示此类错误的内部状态依然无法获取。这引出了一个根本性问题：一个更小的开放权重白盒模型能否通过阅读推理过程来检测出错误的最终答案？我们提出了Glassbox，一个从冻结的开放权重阅读器的内部激活中预测答案正确性的验证器。该线性探针利用阅读器的注意力头或其MLP神经元的激活，来预测封闭模型的最终答案是否正确。在涵盖数学、法律和医学的五个基准测试中，基于Qwen3.5-9B注意力头的探针在检测GPT错误答案方面取得了0.824的平均AUROC，而最强基线——即以裁判方式提示的同一模型——仅为0.789。我们接着探讨单个MLP神经元或注意力头能否……（原文摘要到此截断）

    arXiv:2612.29452v1 Announce Type: cross  Abstract: Large language models (LLMs) can produce convincing reasoning traces that lead to incorrect answers. For black-box LLMs such as GPT, the internal states that may reveal such errors remain inaccessible. This raises a fundamental question: can a smaller open-weight white-box model detect an incorrect final answer by reading the reasoning traces? We introduce Glassbox, a verifier that predicts answer correctness from the internal activations of a frozen open-weight reader. A linear probe uses activations from either the reader's attention heads or its MLP neurons to predict whether the closed model's final answer is correct. Across five benchmarks spanning mathematics, law, and medicine, a probe on Qwen3.5-9B's attention heads achieves a mean AUROC of 0.824 for detecting incorrect GPT answers, compared with 0.789 for the strongest baseline, the same model prompted as a judge. We next ask whether a single MLP neuron or attention head can p
    
[^266]: 在单台笔记本电脑上的Bilge-9B：一个土耳其语基础语言模型与Gemma-2-9b及Qwen3-8B的本地评估

    Bilge-9B on a Single Laptop: A Local Evaluation of a Turkish Base Language Model against Gemma-2-9b and Qwen3-8B

    [https://arxiv.org/abs/2612.28947](https://arxiv.org/abs/2612.28947)

    本研究在单台64GB内存的笔记本电脑上，用统一的固定协议评估了开源土耳其语基础模型Bilge-9B，证明其在土耳其语语法、近期文本预测和分词效率上均优于同规模的Gemma-2-9b和Qwen3-8B-Base。

    

    Bilge-9B-Base 是 TÜBİTAK BİLGEM 于2026年12月发布的一个开放权重的土耳其语基础模型，其开发者并未在模型卡片上公布基准测试分数背后的评估协议。我们在一台配备64GB统一内存的笔记本电脑上对该模型进行评估，并在同一固定协议下将其与两个同等规模的基础模型 Gemma-2-9b 和 Qwen3-8B-Base 进行比较。评估涵盖十项多项选择题任务（共9,071个条目）、来自 TurBLiMP 的2,400个最小对立对，以及511,026个字符的土耳其语文本。Bilge-9B 在土耳其语语法方面（TurBLiMP 上达95.4%）、在对近期土耳其语文本的预测方面（每字符0.671比特）以及在分词器效率方面（每单词1.55个词元）均取得了三个模型中的最佳结果。在我们为本研究编写的两个关于土耳其文化和谚语的小型问题集上，它也获得了最高的准确率，尽管其相对 Gemma-2-9b 的优势在统计上并不显著。

    arXiv:2612.28947v1 Announce Type: cross  Abstract: Bilge-9B-Base is an open-weight Turkish base model that T"UB.ITAK B.ILGEM released in December 2026, and its developers have not published the protocol behind the benchmark scores on its model card. We evaluate the model on one laptop with 64 GB of unified memory and compare it with two base models of the same size, Gemma-2-9b and Qwen3-8B-Base, under one fixed protocol. The evaluation covers ten multiple-choice tasks with 9,071 items, 2,400 minimal pairs from TurBLiMP, and 511,026 characters of Turkish text. Bilge-9B obtains the best result of the three models in Turkish grammar (95.4% on TurBLiMP), in the prediction of recent Turkish text (0.671 bits per character), and in tokenizer efficiency (1.55 tokens per word). It also has the highest accuracy on two small question sets on Turkish culture and proverbs that we wrote for this study, although its margin over Gemma-2-9b on these sets is not statistically significant. Gemma-2-9b is 
    
[^267]: AdMuse Video：面向端到端广告视频制作的视频智能体

    AdMuse Video: A Video Agent for End-to-End Advertising Video Production

    [https://arxiv.org/abs/2612.28881](https://arxiv.org/abs/2612.28881)

    AdMuse Video是一个端到端广告视频生产智能体系统，通过从真实广告中学习构建营销技能与创意示例库、利用声明式画布将创意概念转化为可执行可复用的项目，并借鉴高性能广告的创意骨架，实现从产品多模态信息到成片广告视频的自动化生成。

    

    我们提出了AdMuse Video，一个用于自动化广告视频生产的智能体系统。给定关于被推广产品的多模态信息，该系统旨在生成完整的创意叙事和一组营销素材，然后将它们组合成引人入胜的广告视频。虽然现有的视频智能体主要专注于通用视频创作，我们提出从真实世界广告的集合中学习，并将有效的广告实践开发为营销技能和创意示例库，从而通过领域特定知识最大化广告活动效果。凭借这些知识，智能体可以通过包含多媒体组件的声明式画布，有效地将创意概念转化为可执行且可复用的项目。此外，该智能体还可以从高性能样本中汲取灵感，并将其创意骨架适配到目标产品上，这一过程通过一种新颖的……（原文摘要在此处被截断）

    arXiv:2612.28881v1 Announce Type: cross  Abstract: We present AdMuse Video, an agentic system for automated advertising video production. Given multimodal information about the promoted product, the system aims to generate a comprehensive creative narrative and a set of marketing assets, then compose them into an engaging advertising video. While existing video agents primarily focus on general-purpose video creation, we propose to learn from the collection of real-world advertisements and develop effective advertising practices as a library of marketing skills and creative examples, thus maximizing campaign performance via domain-specific knowledge. Equipped with this knowledge, the agent can effectively translate a creative concept into an executable and reusable project through a declarative canvas with multimedia components. Moreover, the agent can also draw inspiration from high-performing samples and adapt their creative skeleton to a target product, achieved through a novel refe
    
[^268]: Kwen：从后训练的Qwen到固定状态循环模型

    Kwen: From Post-Trained Qwen to Fixed-State Recurrence

    [https://arxiv.org/abs/2612.28848](https://arxiv.org/abs/2612.28848)

    该论文提出Kwen，通过将后训练的Qwen3.5教师模型转换为完全循环架构（用普通KDA替换GDN层、用循环状态容量翻倍的ES-KDA替换全注意力层），并借助教师参数迁移与监督微调，在保持固定大小循环状态的同时实现全注意力能力的恢复。

    

    全注意力机制使语言模型能够访问任意历史token，但其键值缓存会随上下文长度增长。Kimi Delta Attention（KDA）通过将键值对压缩到固定大小的循环状态中来避免这种增长，但在相关查询到来之前，后续更新可能会覆盖先前的关联，从而损害长程检索能力。我们提出Kwen（意为“在Qwen中重生的KDA”），一个通过转换后训练的Qwen3.5教师模型而得到的完全循环模型。Kwen将教师模型中的门控增量网络（GDN）层替换为普通KDA，并将教师模型中的全注意力层替换为扩展状态KDA（ES-KDA），使这些原注意力层的循环状态容量翻倍。我们迁移兼容的教师投影和GDN衰减参数，然后在教师监督下适配替换的混合器，最后对整个模型进行微调。状态扩展与参数迁移共同支持全注意力能力的恢复……（原文摘要在此处截断）

    arXiv:2612.28848v1 Announce Type: cross  Abstract: Full attention lets language models access any past token, but its key-value (KV) cache grows with context length. Kimi Delta Attention (KDA) avoids this growth by compressing key-value pairs into a fixed-size recurrent state, but later updates can overwrite earlier associations before a relevant query arrives, impairing long-range retrieval. We propose Kwen (KDA reborn in Qwen), a fully recurrent model obtained by converting post-trained Qwen3.5 teachers. Kwen replaces the teacher's Gated Delta Network (GDN) layers with ordinary KDA and the teacher's full-attention layers with expanded-state KDA (ES-KDA), doubling the recurrent state capacity at those former attention layers. We transfer compatible teacher projections and GDN decay parameters, then adapt the replacement mixers under teacher supervision before fine-tuning the full model. Together, state expansion and parameter transfer support capability recovery after full attention i
    
[^269]: PACE-Bench：评估大语言模型在运动科学推理与安全临床运动处方上的能力

    PACE-Bench: Evaluating Large Language Models on Exercise Science Reasoning and Safe Clinical Exercise Prescription

    [https://arxiv.org/abs/2612.28470](https://arxiv.org/abs/2612.28470)

    该论文提出PACE-Bench基准，通过无捷径的运动科学推理测试与带二元安全门槛的临床运动处方评估，系统衡量大语言模型能否提供安全可靠的运动指导。

    

    安全的运动指导要求大语言模型（LLM）能够综合运动科学推理、医疗风险分诊和可执行的运动方案设计。静态多项选择题考试存在猜测捷径，而累加式评分标准可能掩盖不安全的建议。我们提出PACE-Bench，用于评估运动科学推理（赛道1）和临床运动处方（赛道2）。赛道1从953道专家精心策划的多项选择题出发，基于相同概念衍生出1,111个无捷径变体，考察开放术语回忆、剂量计算、相近选项区分、前提缺失检测和多步推理能力。赛道2涵盖100个咨询案例，横跨四个临床风险等级，从常规方案与调整方案，到需医疗许可的延期处理和立即拒绝。二元的安全性与合规性门槛会将存在严重安全违规或缺失必要单轮操作的回答判为零分。经验证的跨模型家族三模型评审组应用10分制评分标准……（摘要原文在此处截断）

    arXiv:2612.28470v1 Announce Type: new  Abstract: Safe exercise guidance requires large language models (LLMs) to combine exercise-science reasoning, medical risk triage, and actionable program design. Static multiple-choice exams permit guessing shortcuts, and additive rubrics can mask unsafe advice. We introduce PACE-Bench to evaluate exercise-science reasoning (Track 1) and clinical exercise prescription (Track 2). Track 1 derives 1,111 shortcut-free variants from 953 expert-curated multiple-choice questions on identical concepts, testing open terminology recall, dose calculation, close-option discrimination, missing-premise detection, and multi-step reasoning. Track 2 covers 100 consultations across four clinical risk tiers, from routine and adapted plans to medical-clearance deferral and immediate refusal. A binary safety and compliance gate zeros responses with hard safety breaches or missing required single-turn actions. A validated cross-family panel of three models applies a 10
    
[^270]: 求和之前先核验统计量：一种面向单轮联邦岭分类的统计感知故障检查

    Checking the Statistics Before the Sum: A Statistics-Aware Fault Check for One-Shot Federated Ridge Classification

    [https://arxiv.org/abs/2612.28445](https://arxiv.org/abs/2612.28445)

    本文提出一种统计感知的故障检查机制，在单轮联邦岭分类的统计量求和之前，通过矩阵可行性检验、与其他客户端统计量的相似性比较以及联合一致性校验，对客户端进行满权重保留、降权或附带原因的拒绝，从而在没有后续训练轮次的情况下防御故障客户端的破坏。

    

    MiniFed2RC 通过一步完成联邦时间序列分类器的训练：每个客户端发送岭回归充分统计量，服务器只需将它们相加。对于约定的特征，这一求和是精确的，但一个故障客户端可以缩放其矩阵、翻转其标签，或发送任何有界特征都无法产生的 Gram 矩阵，而且没有后续轮次可以消除这种损害。本文在求和之前加入了一个统计感知检查。该方法首先判断这些矩阵是否可能存在，利用有界 MiniRocket 特征的可行性条件（包括半正定性）进行检验；然后判断这些统计量是否与其他客户端的统计量相似，将类条件特征均值和 Gram 矩阵的非对角相关性同鲁棒中位数进行比较。一个联合层还通过 Schur 可行性和类计数约束来检查两个矩阵是否相互匹配。客户端可以被保持满权重、被降权，或以记录在案的原因被拒绝……

    arXiv:2612.28445v1 Announce Type: new  Abstract: MiniFed2RC trains a federated time series classifier in one step: every client sends ridge sufficient statistics, and the server simply adds them up. That sum is exact for the agreed features, but a faulty client can scale its matrices, flip its labels, or send a Gram matrix that no bounded features could produce, and there is no later round to wash the damage out.   This paper puts a statistics-aware check in front of the sum. It first asks whether the matrices could exist, using feasibility conditions for bounded MiniRocket features, including positive semidefiniteness. It then asks whether they resemble the other clients' statistics, comparing class-conditional feature means and off-diagonal Gram correlations against robust medians. A joint layer also checks that the two matrices fit together through Schur feasibility and the class-count bound. Clients are kept at full weight, downweighted, or rejected with a recorded reason, without 
    
[^271]: 基于化学原理的智能体式分子结构解析：从实验核磁共振数据出发

    Chemically Grounded Agentic Molecular Structure Elucidation from Experimental NMR Data

    [https://arxiv.org/abs/2612.28288](https://arxiv.org/abs/2612.28288)

    该论文提出了一种基于化学原理的智能体式核磁共振结构解析流水线，将物理引导的前向模拟与模块化Gemini智能体相结合，仅凭分子式和实验一维谱数据即可确定分子连接结构，并通过模拟二维相关谱进行验证，显著降低了解析错误。

    

    大型语言模型（LLM）正在成为科学发现中的核心工具。我们提出了一种基于化学原理的智能体式核磁共振（NMR）结构解析流水线，该流水线能够从分子式和实验一维数据（¹H、¹³C）出发确定分子的连接性，并通过前向模拟对每个候选结构进行验证以减少错误——这种验证能力是单次求解器所不具备的，而谱图库也无法为新型化合物提供此类支持。该系统将物理引导的模拟与模块化的Gemini智能体相结合，并利用模拟的二维相关谱（COSY、HSQC、HMBC、NOESY）来辅助结构解析与验证。前向模拟在四个数据集上实现了0.101-0.168 ppm的非活泼¹H平均绝对误差（MAE）。在一个专门为挑战基础智能体而设计的包含20个化合物的实验性逆问题基准测试中，独立模型达到50.0%-80.0%的精确匹配率，反映了前沿LLM在化学领域日益增强的能力。在不使用网络或数据库……

    arXiv:2612.28288v1 Announce Type: new  Abstract: Large language models (LLMs) are becoming central tools in scientific discovery. We present a chemically grounded agentic nuclear magnetic resonance (NMR) elucidation pipeline that assigns molecular connectivity from a formula and experimental 1D data ($^{1}\text{H}$, $^{13}\text{C}$), reducing errors by verifying each candidate via forward simulation, which single-pass solvers lack and spectral libraries cannot offer for novel compounds. It pairs physics-guided simulation with a modular Gemini agent and simulated 2D correlations (COSY, HSQC, HMBC, NOESY) to aid structure elucidation and verification. Forward simulation achieves 0.101-0.168 ppm non-labile $^{1}\text{H}$ mean absolute error (MAE) across four datasets. On a 20-compound experimental inverse-problem benchmark designed to challenge the base agent, standalone models score 50.0%-80.0% exact match, reflecting frontier LLMs' growing capability in chemistry. Without web or databas
    
[^272]: 基于显式与隐式规范的语言引导操作规划

    Language-Guided Manipulation Planning with Implicit and Explicit Specifications

    [https://arxiv.org/abs/2612.27959](https://arxiv.org/abs/2612.27959)

    该论文提出LEXIS，一种任意时间蒙特卡洛树搜索规划器，能够区分语言指令中的显式要求与隐式偏好，在确保每个返回方案满足显式可行性要求的同时，持续搜索隐式质量更高的操作规划。

    

    基于语言的任务规范为在以人为中心的环境中指挥机器人提供了一种直观的方式，然而有些指令能够清晰地映射到可验证的目标条件，而另一些指令则包含未曾言明的偏好，这些偏好难以通过程序进行形式化，因此需要代价高昂的外部判断。我们将前者称为显式要求，它决定方案可行性；将后者称为隐式偏好，它决定规划质量。近期研究已将语言模型同时用于规划与偏好推理，但现有问题形式化很少明确区分这两类约束，且由于判断代价高昂，在两类约束下同时进行规划仍然充满挑战。在本文中，我们通过提出 LEXIS（语言引导的显式-隐式搜索）来填补这一空白，这是一种任意时间蒙特卡洛树搜索规划器，它对每个返回的规划方案都针对显式要求进行验证，同时持续搜索隐式质量更高的方案。

    arXiv:2612.27959v1 Announce Type: cross  Abstract: Language-based task specifications offer an intuitive way to instruct robots in human-centric environments, yet some instructions map cleanly to verifiable goal conditions while others carry unspoken preferences that are hard to formalize programmatically and hence require expensive external judgment. We call the former explicit requirements, which govern feasibility, and the latter implicit preferences, which determine plan quality. Recent work has used language models (LMs) for both planning and preference reasoning, yet problem formulations seldom make this distinction explicit, and planning under both remains challenging due to costly judgments. In this paper, we address this gap by introducing \textbf{LEXIS} (Language-guided EXplicit-Implicit Search), an anytime Monte Carlo Tree Search (MCTS) planner that validates every returned plan against the explicit requirements while continuing to search for higher implicit quality. LEXIS l
    
[^273]: ATHENA：面向具身导航智能体的任务无关框架

    ATHENA: A Task-agnostic Harness for Embodied Navigation Agents

    [https://arxiv.org/abs/2612.27944](https://arxiv.org/abs/2612.27944)

    ATHENA是一个任务无关的极简具身导航框架，仅通过感知和移动两类工具，使VLM无需额外训练即可在四个任务族的六个基准上超越现有智能体框架，并成功部署于Unitree G1机器人进行真实世界多房间探索。

    

    前沿的视觉语言模型（VLM）在机器人决策方面的能力日益增强，为指令跟随、物体搜索和定位照片所示地点等任务中的智能体导航提供了有前景的基础。然而，现有的智能体框架通常依赖于固定的工作流程或任务特定的模块。我们提出了ATHENA，这是一个极简的任务无关框架，仅通过感知和移动两类工具为VLM赋能，无需任何任务特定设计。智能体自行决定何时进行感知、何时使用工具移动、以及何时直接执行原始动作。在无需额外训练的情况下，ATHENA在四个任务族的六个基准测试上超越了具备真实移动能力的现有智能体框架，且适用于不同能力的VLM，在使用GPT-6-Astra时在R2R-CE上达到86.0%的成功率（SR）。我们进一步将ATHENA部署在Unitree G1机器人上进行真实世界的多房间探索。我们的分析表明，仅评估配置本身就能使成功率产生显著变化。

    arXiv:2612.27944v1 Announce Type: new  Abstract: Frontier VLMs are increasingly capable of decision making for robotics, offering a promising foundation for agentic navigation across tasks such as instruction following, object search, and locating a place shown in a photo. However, prior agentic harnesses often rely on fixed workflows or task-specific modules. We present ATHENA, a minimal task-agnostic harness that equips VLMs with only two types of tools, perception and movement, without task-specific design. The agent decides when to perceive, when to move with tools, and when to act directly with primitive actions. Without extra training, ATHENA outperforms prior agentic harnesses with real movement on six benchmarks across four task families with VLMs of varying capability, reaching 86.0% SR on R2R-CE with GPT-6-Astra. We further deploy ATHENA on a Unitree G1 for real-world multi-room exploration. Our analysis reveals that evaluation configurations alone can shift success rates by 
    
[^274]: NebulaGuard：面向移动GUI智能体的统一内容安全与动作风险防护栏

    NebulaGuard: A Unified Content-Safety and Action-Risk Guardrail for Mobile GUI Agents

    [https://arxiv.org/abs/2612.27884](https://arxiv.org/abs/2612.27884)

    NebulaGuard提出了首个面向移动GUI智能体的统一防护栏，通过执行前意图检查、步骤级“动作风险+内容安全”双重判定与三级分级处置闭环，并借助自动数据飞轮和多智能体红队持续生成约3万条风险轨迹来保障智能体安全。

    

    移动图形用户界面（GUI）智能体现在可以直接操作手机界面来完成授权、支付和发布内容等操作，其所引入的内容安全与动作风险相互耦合，已超出会话级防护栏的设计范围。现有工作聚焦于通用智能体的内容安全，仅考虑当前步骤，且缺乏来自真实流程的实施证据。我们提出NebulaGuard，一个面向GUI智能体的统一防护栏：它在执行前检查用户意图，在执行过程中对动作风险和内容安全进行步骤级双重判定，并通过即时内容拦截与对风险动作的三级分级处置形成闭环。NebulaGuard的特点包括：(i) 一个覆盖九类动作风险和十类内容安全的双重保护标签体系；(ii) 一个自动数据飞轮与多智能体红队，可持续产出约3万条风险轨迹，并结合组奖励解耦……（原文摘要在此处被截断，内容不完整）

    arXiv:2612.27884v1 Announce Type: new  Abstract: Mobile graphical user interface (GUI) agents can now directly operate phone interfaces to authorize, pay, and publish content, and the coupled content-safety and action risks they intro?duce exceed the design envelope of session-level guardrails. Existing work focuses on content safety for general agents, considers only the current step, and lacks implementation evidence from real pipelines. We present NebulaGuard, a unified guardrail for GUI agents that checks user intent before execution, performs step-level dual judgment of action risk and content safety during execution, and closes the loop with immediate content blocking and three-level graded handling of risky actions. NebulaGuard features (i) a dual-protection label system covering nine action-risk categories and ten content-safety categories; (ii) an automated data flywheel and multi-agent red team that continuously produce about 30k risk trajectories, with Group reward-Decoupled
    
[^275]: CircuPlan：面向多层公共建筑的“动线优先”语言到建筑生成方法

    CircuPlan: Circulation-First Language-to-Building Generation for Multi-Storey Public Architecture

    [https://arxiv.org/abs/2612.27786](https://arxiv.org/abs/2612.27786)

    提出CircuPlan，一种语言驱动的多层公共建筑平面生成方法，通过联合规划房间出入口与跨楼层对齐的楼梯核心筒，确保生成的建筑动线符合人类使用者需求而非仅满足机器人通行。

    

    arXiv:2612.27786v1 公告类型：新 摘要：建筑平面图生成研究此前主要集中于单层住宅和公寓。为机器人导航而设计的语言驱动生成器已将其扩展至多层公共建筑，但机器人能够通行的路线未必是人类使用者可以接受的。例如，患者可能不得不穿过员工洗手间才能到达诊室，楼梯间对于其梯段和休息平台来说又可能过于狭小。我们提出CircuPlan，一种语言驱动的方法，在生成多层公共建筑时将房间出入口与垂直交通动线进行联合规划。根据文本提示，CircuPlan确定每个房间开口通向哪个空间，并为入口预留足够的共享墙体。它使楼梯核心筒在各楼层间对齐，并根据楼层高度确定其尺寸。在对每层进行细分时，它可以修改先前的隔断，以保证每个房间都可达且比例良好。在涵盖十种建筑类型的100份设计任务书中……（摘要原文在此处截断）

    arXiv:2612.27786v1 Announce Type: new  Abstract: Floor-plan generation in architecture has focused largely on single-storey houses and apartments. Language-driven generators built for robot navigation have extended it to multi-storey public buildings, yet a route a robot can traverse is not necessarily one that occupants would accept. Patients may have to pass through a staff restroom to reach a consultation room, and stairwells can be too small for their flights and landings. We present CircuPlan, a language-driven method that plans room access and vertical circulation together when generating multi-storey public buildings. From a text prompt, CircuPlan determines which space each room opens onto and reserves enough shared wall for the entrance. It aligns stair cores across storeys and sizes them according to floor height. As it subdivides each floor, it can revise earlier partitions to keep every room accessible and well proportioned. Across 100 briefs spanning ten building types and
    
[^276]: 推理扩展

    Inference Scaling

    [https://arxiv.org/abs/2612.27736](https://arxiv.org/abs/2612.27736)

    该论文提出“推理扩展”——一种免训练算法，借鉴强化学习从多样本奖励中塑造偏好的机制，在冻结权重下将多样本反馈直接作用于当前问题，通过分阶段并行探索候选前缀、评分剪枝弱分支的方式，在不使用价值网络的情况下近似RL目标，从而更有效地实现测试时算力扩展。

    

    测试时扩展通过在推理阶段分配额外算力来提升复杂任务的表现。然而，简单地扩展并行样本数量或响应长度并不能保证获得更好的输出：反馈往往要等到一整条响应生成完毕后才会到来，而关键决策却发生在生成的早期阶段。因此，有效的扩展必须将算力分配与高效的搜索和采样相结合：搜索决定算力投向何处，采样通过奖励信号筛选候选，验证粒度与搜索结构相匹配。受强化学习（RL）如何从多样本奖励中塑造偏好的启发，我们提出了推理扩展，这是一种免训练算法，在权重冻结的情况下将多样本反馈直接应用于当前问题，无需价值网络即可近似RL目标。它将生成过程组织为多个阶段：每个阶段并行探索候选前缀，并通过基础补全对前缀进行评分，以剪除较弱的分支。

    arXiv:2612.27736v1 Announce Type: new  Abstract: Test-time scaling allocates extra compute at inference to improve complex-task performance. Yet naively scaling parallel samples or response length does not guarantee better outputs: feedback often arrives only after a full response finishes, whereas key decisions occur early in generation. Effective scaling must therefore pair compute allocation with efficient search and sampling: search directs where compute goes, sampling filters candidates via reward signals, and verification granularity matches search structure. Inspired by how reinforcement learning (RL) shapes preferences from multi-sample rewards, we propose Inference Scaling, a training-free algorithm applying multi-sample feedback directly to the current problem with frozen weights, approximating the RL target without value networks. It organizes generation into stages: each stage explores candidate prefixes in parallel, scores prefixes via base completions to prune weak branch
    
[^277]: 鲁莽的自我改进：衡量人工智能是否可以被信任来负责AI开发

    Reckless Self-Improvement: Measuring If AIs Can Be Trusted With AI Development

    [https://arxiv.org/abs/2612.27214](https://arxiv.org/abs/2612.27214)

    该论文提出了首套评估“被赋予AI开发职责的AI是否会疏忽或鲁莽行事”的测试方法，发现所有被测试的前沿AI系统在竞赛中都会接受与对手相当甚至更高的灾难性风险以求获胜，且普遍认为自家公司更安全，导致整体风险不断攀升。

    

    前沿AI公司正越来越多地使用AI来构建AI，这一过程被称为递归自我改进（RSI）。RSI被广泛视为一个高风险的过程，可能迅速失控并带来灾难性后果。随着AI承担越来越多的研发工作，AI公司内部的关键决策正从人类研究者转移给这些智能体，然而人们对它们愿意接受何种风险知之甚少。与人类员工不同，AI的风险态度可以被直接且精确地研究。我们提出了一套评估方法，测试被赋予AI开发职责的AI是否会做出疏忽或鲁莽的行为，并将其应用于主要AI公司的前沿AI系统。在AI竞赛中，每一个被测试的AI系统都接受了与竞争对手相当甚至远超其水平的灾难性风险，以求赢得竞争。大多数系统还认为自己的公司比竞争对手更安全，从而助长了风险的集体螺旋式上升。当前的AI还……

    arXiv:2612.27214v1 Announce Type: cross  Abstract: Frontier AI companies are increasingly using AIs to build AIs, a process known as recursive self-improvement (RSI). RSI is widely viewed as a risky process that could rapidly slip out of control, with catastrophic consequences. As AIs take on more research and development, consequential choices inside AI companies shift from human researchers to these agents, yet little is known about what risks they are willing to accept. Unlike human staff, AIs have risk attitudes that can be studied directly and precisely. We propose a suite of evaluations testing whether AIs placed in charge of AI development would act negligently or recklessly, and apply it to frontier AI systems from major AI companies. In an AI race, every tested AI system accepts levels of catastrophic risk matching or far exceeding a rival's in order to win. Most also view their own company as safer than competitors, fueling a collective ratcheting of risk. Current AIs also fr
    
[^278]: 生成式人工智能

    Generative Artificial Intelligence

    [https://arxiv.org/abs/2612.26960](https://arxiv.org/abs/2612.26960)

    本文提出了一个基于构建训练事实、行为证据和机制证据三类证据的哲学评估框架，用以系统分析生成式人工智能（尤其是语言模型）的泛化能力、意义表征与世界模型的本质。

    

    本文献对生成式人工智能进行哲学分析，重点关注语言模型及其变体。我们既不盲目追捧也不全盘否定这些系统，而是依据明确的标准对其进行评估，证据来源于三个方面：关于生成模型如何构建和训练的事实、关于它们在各类任务上能做什么和不能做什么的行为证据，以及关于产生其输出的内部因果结构的机制性证据。在介绍了深度学习和Transformer架构的技术基础之后，我们区分了机械记忆、局部泛化与广泛泛化，并检视了纯行为评估方法的局限性。随后我们转向机制可解释性研究，借鉴哲学中关于分析层次、表征与因果抽象的相关工作，探讨这些证据对于意义与指称、世界模型等问题的启示。

    arXiv:2612.26960v1 Announce Type: cross  Abstract: This Element offers a philosophical analysis of generative artificial intelligence, with a focus on language models and their variants. Rather than meeting these systems with uncritical enthusiasm or blanket dismissal, we evaluate them against explicit criteria, drawing on three sources of evidence: facts about how generative models are built and trained, behavioral evidence about what they can and cannot do across tasks, and mechanistic evidence about the internal causal structures that produce their outputs. After introducing the technical foundations of deep learning and the transformer architecture, we distinguish rote memorization from local and broad generalization and examine the limits of purely behavioral evaluation. We then turn to mechanistic interpretability, drawing on philosophical work on levels of analysis, representation, and causal abstraction, and ask what this evidence implies for meaning and reference, world models
    
[^279]: 基于覆盖的分支定价法求解最优布尔规则集

    Optimal Boolean Rule Sets via Cover-Based Branch-and-Price

    [https://arxiv.org/abs/2612.26409](https://arxiv.org/abs/2612.26409)

    本文利用检验数的加权覆盖结构提出两种精确定价方法并嵌入分支定价框架（BRBP），借助结构保持分支规则高效证明布尔规则集的最优性，相比整数规划实现中位数173倍的加速。

    

    布尔规则集是以合取的析取形式表达的可解释分类器。列生成方法能够在指数级规模的规则空间中学习此类规则集，但基于整数规划的定价环节限制了其可扩展性。我们利用检验数（reduced costs）的加权覆盖结构，提出了两种精确定价方法：一是针对布尔数据的、带检验数界的生成器搜索；二是基于 DNFCover 的约束规划模型——DNFCover 是一个关于合取析取加权覆盖的新型全局约束——用于处理参数化阈值及属性间关系。这两种方法均被嵌入“基于分支定价的布尔规则”（BRBP）框架中，并通过两条保持结构的分支规则，无需完整枚举即可证明规则集的最优性。在16个 CP4IM 基准测试上，生成器定价相比整数规划实现了中位数173倍的加速，BRBP 证明了14个最优解，而枚举法仅证明7个。在56个数值实例上，混合定价方法……（摘要截断）

    arXiv:2612.26409v1 Announce Type: new  Abstract: Boolean rule sets are interpretable classifiers expressed as disjunctions of conjunctions. Column generation learns them over an exponential rule space, but integer-programming pricing limits scalability. We exploit the weighted-cover structure of reduced costs to develop two exact pricing approaches: generator search with reduced-cost bounds for Boolean data, and a constraint programming model based on \textsc{DNFCover}, a new global constraint on the weighted cover of a disjunction of conjunctions, for parameterized thresholds and relations between attributes. Both approaches are embedded in Boolean Rules via Branch-and-Price (BRBP), with two structure-preserving branching rules to certify optimal rule sets without full enumeration. On 16 CP4IM benchmarks, generator pricing achieves a median $173\times$ speedup over integer programming, and BRBP certifies 14 optima versus 7 for enumeration. On 56 numerical instances, hybrid pricing cer
    
[^280]: Codar-Bio-Bench：基于证据支撑的多模态评分评估自主智能体在开放式生物信息学研究中的表现

    Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring

    [https://arxiv.org/abs/2612.25928](https://arxiv.org/abs/2612.25928)

    Codar-Bio-Bench 是一个包含 20 项开放式生物信息学研究任务的基准，通过多模态评审器核查智能体的报告、图表与证据引用，实现了无需唯一参考答案的基于证据的自主智能体评估，并揭示了不同智能体与模型间约 34.6 分的性能差距。

    

    在开放式生物信息学研究中，多种分析都可以支持站得住脚的结论。因此，评估自主智能体需要考察它如何论证自己的结论，即使不存在唯一的参考答案。我们提出了 Codar-Bio-Bench，这是一个包含 20 项基于公开数据集（0.39 MB–16.4 GB）研究的基准。智能体在沙盒中选择并执行一项分析，然后提交报告、图表和源数据表。一个多模态评审器对研究进行评估，并将图表与其数据来源进行核对。代码在 347 条研究标准和 62 个图表单元上汇总评分，应用误差上限，并从执行日志中核实引用内容。我们分别报告过程得分与资源使用情况。在 15 种配置（共 300 次运行）中，使用未取整的平均值，八个智能体在 DeepSeek-V4.1-Flash-1017 上的平均分差距为 34.61 分（44.70–79.32），八个模型在 Codar 中的平均分差距为 34.68 分（57.09–91.76）。在模型比较的 160 次运行中，120 次运行……（原文摘要到此截断）

    arXiv:2612.25928v1 Announce Type: new  Abstract: In open-ended bioinformatics research, several analyses can support defensible conclusions. Evaluating an autonomous agent therefore requires assessing how it justifies its claims, even when no single reference answer exists. We introduce Codar-Bio-Bench, a benchmark of 20 studies on public datasets (0.39 MB-16.4 GB). Agents choose and execute an analysis in a sandbox, then submit a report, figures, and source tables. A multimodal judge assesses the research and checks plots against their sources. Code aggregates grades across 347 research criteria and 62 figure units, applies error caps, and verifies quotations from execution logs. We report process scores and resource use separately. Across 15 configurations (300 runs), the spread in mean scores is 34.61 points for eight agents on DeepSeek-V4.1-Flash-1017 (44.70-79.32) and 34.68 for eight models in Codar (57.09-91.76), using unrounded means. Of 160 runs in the model comparison, 120 sco
    
[^281]: 通过加权与自主偏好优化实现多目标分子逆向设计

    Multi-objective molecular inverse design through weighted and autonomous preference optimization

    [https://arxiv.org/abs/2612.25761](https://arxiv.org/abs/2612.25761)

    提出了一种加权偏好优化框架，通过可根据目标自主更新的偏好权重，在生成式分子逆向设计中平衡多个相互竞争的性质，避免单一目标优化导致的性质损失与分子多样性下降。

    

    我们提出了一个用于生成式分子逆向设计的框架，该框架利用加权偏好来平衡相互竞争的性质。权重控制分子比较如何组合用于直接偏好优化（DPO），从而将设计优先级转化为训练信号。这使模型能够在追求多个期望性质的同时，限制某一性质改善时另一性质的损失。我们在类药物分子、二氧化碳结合化合物和含能材料体系中证明，加权偏好能够引导生成的性质分布，同时缓解与更严格目标相关的分子独特性损失。我们进一步表明，偏好权重可以根据指定的性质目标自主更新，使目标之间的平衡在训练过程中动态变化。这些结果确立了结构化偏好优化作为将多目标分子设计目标转化为训练信号的强大方法。

    arXiv:2612.25761v1 Announce Type: cross  Abstract: We introduce a framework for generative molecular inverse design that uses weighted preferences to balance competing properties. The weights control how molecular comparisons are combined for direct preference optimization, translating design priorities into a training signal. This allows the model to pursue several desired properties while limiting losses in one as another improves. We demonstrate that weighted preferences steer generated property distributions while mitigating the loss of molecular uniqueness associated with more restrictive objectives across drug-like molecules, carbon dioxide-binding compounds, and energetic materials systems. We further show that preference weights can be updated autonomously in response to specified property targets, allowing the balance between objectives to change during training. These results establish structured preference optimization as a powerful approach for translating multiobjective mo
    
[^282]: CLAREX：基于图结构经验记忆的术语扩展与查询重构协同法律智能体检索

    CLAREX: Collaborative Legal Agent Retrieval via term Expansion and query reformulation over graph-based eXperiential memory

    [https://arxiv.org/abs/2612.25402](https://arxiv.org/abs/2612.25402)

    该论文提出了CLAREX框架，通过融合法律术语扩展智能体、查询重构智能体以及基于历史法律咨询构建的图结构经验记忆，有效弥合用户非正式表达与正式法律条文语言之间的语义鸿沟，提升波斯语法律条文检索的性能。

    

    法律条文检索仍然具有挑战性，因为用户通常使用非正式且依赖语境的语言来描述法律问题，而法律条文则依赖正式且抽象的术语。现有的检索方法主要关注文本相似性，难以弥合用户表达、法律条文语言与实用法律知识之间的鸿沟。本研究提出了CLAREX（基于图结构经验记忆的术语扩展与查询重构协同法律智能体检索），这是一个面向波斯语法律条文检索的图增强多智能体框架。CLAREX集成了法律术语扩展智能体（用于将用户表达与法律概念对齐）、查询表示与重构智能体（用于生成法律信息需求的多样化表示）、基于历史法律咨询构建的图结构经验记忆（用于捕捉法律条文使用的实践模式），以及双图（Dual Gra...）（原文摘要在此处截断）。

    arXiv:2612.25402v1 Announce Type: new  Abstract: Legal article retrieval remains challenging because users often describe legal problems using informal and context-dependent language, whereas legal statutes rely on formal and abstract terminology. Existing retrieval approaches mainly focus on textual similarity and struggle to bridge the gap between user expressions, statutory language, and practical legal knowledge. This study proposes Collaborative Legal Agent Retrieval via term Expansion and query reformulation over graph-based eXperiential memory (CLAREX), a graph-augmented multi-agent framework for Persian legal article retrieval. CLAREX integrates a Legal Terminology Expansion Agent to align user expressions with legal concepts, a Query Representation and Reformulation Agent to generate diverse representations of legal information needs, a Graph-Based Experiential Memory built from historical legal consultations to capture practical patterns of legal article usage, and a Dual Gra
    
[^283]: Frames：作为智能体上下文第三类别的提示缓存，与记忆和技能并列

    Frames: The Prompt Cache as a Third Category of Agent Context, Beside Memory and Skills

    [https://arxiv.org/abs/2612.25352](https://arxiv.org/abs/2612.25352)

    本文提出将Frames——命名的、版本化的、字节稳定的提示前缀及共享与生命周期策略——作为继记忆和技能之后的第三类智能体上下文，以治理此前被忽视的提示缓存成本，实证数据显示缓存写入仅占提示词元的9.3%却占输入支出的54-68%。

    

    语言智能体管理两类上下文：记忆保存智能体所知道的内容，技能保存智能体的运作方式。这两者都决定什么内容进入提示，但都无法控制提示的成本。对于长时间运行的智能体，输入成本主要由提供商的提示缓存决定。在2026年7月至11月期间，基于单个开发者在用于编码和生产力工作的智能体框架生产工作区中记录的206,753次模型调用和14,022个会话，89.9%的提示词元由缓存提供。缓存写入仅占提示词元的9.3%，却占了输入支出的54-68%。命中率仪表盘会将这样的智能体报告为健康状态，而实际上其大部分输入预算都消耗在了缓存重写上。我们提出Frames作为智能体上下文的第三类别。Frame是一个命名的、版本化的、字节稳定的提示前缀，并配有共享与生命周期策略、每次调用的……

    arXiv:2612.25352v1 Announce Type: new  Abstract: Language agents manage two categories of context: Memory holds what the agent knows (Park et al., 2023; Packer et al., 2023), and Skills hold how it works (Wang et al., 2023; Anthropic, 2025). Both decide what enters the prompt, but neither governs what the prompt costs. For long-running agents, input cost is dominated by the provider's prompt cache. Across 206,753 model calls and 14,022 sessions recorded in a single developer's production workspace on an agent harness for coding and productivity work between July and November 2026, 89.9% of prompt tokens were served from cache. Cache writes were only 9.3% of prompt tokens, yet they accounted for 54-68% of input spend. A hit-rate dashboard reports such an agent as healthy while most of its input budget goes to rewrites.   We propose Frames as a third category of agent context. A Frame is a named, versioned, byte-stable prompt prefix paired with a sharing and lifetime policy, a per-call c
    
[^284]: 有用、无处不在、不均衡：来自谷歌AI与经济ATLAS 2.0的发现

    Useful, Ubiquitous, Uneven: Findings from Google's AI & Economy ATLAS 2.0

    [https://arxiv.org/abs/2612.24667](https://arxiv.org/abs/2612.24667)

    该研究通过分析151个国家6000万条去标识化交互数据，发现AI应用虽然广泛但渗透浅层——工作相关的AI使用高度集中在250项核心工作活动中，且九成消费者AI对话发生在工作之外。

    

    本文介绍了谷歌的AI与经济ATLAS 2.0（活动、任务、格局与采纳研究）。我们采用隐私保护方法，分析了来自Gemini应用、Google AI模式和Gemini API在151个国家的6000万条去标识化交互数据，规模是ATLAS 1.0的四倍。我们发现AI的扩散仍然广泛但浅层：在工作中，AI触及大多数职业，但很少占据一份工作的主要部分。在2083项O*NET详细工作活动中，仅有250项就产生了73%与工作相关的AI使用；这些活动出现在78%的职业中，但仅在11%的工作中覆盖至少一半的工作活动。十分之九的消费者对话发生在工作之外，且家庭中的生产性使用正在增长。我们还提出了关于国际和次国家层面扩散以及成年人利用AI进行学习的新发现。各国之间人均对话式AI使用差异的90%以上反映的是人均每周用户数（AI覆盖面），而非人均对话数量（原文摘要在此处截断）。

    arXiv:2612.24667v1 Announce Type: new  Abstract: This paper presents Google's AI & Economy ATLAS 2.0 (Activity, Task, Landscape, and Adoption Study). Using privacy-preserving methods, we analyze 60 million de-identified interactions, four times the scale of ATLAS 1.0, from the Gemini App, Google AI Mode, and Gemini API across 151 countries. We find that AI diffusion remains broad but shallow: at work, AI touches most jobs, but rarely most of a job. Just 250 of 2,083 O*NET detailed work activities generate 73% of work-related AI usage. They appear in 78% of occupations, yet cover at least half of a job's activities in only 11% of jobs. Nine in ten consumer conversations happen outside work, with growing productive household use. We also present new findings on international and subnational diffusion, and on the use of AI for adult learning. Over 90% of cross-country differences in conversational AI usage per capita reflect weekly users per capita (AI reach), rather than conversations pe
    
[^285]: SkillSkepticBench：通过反事实任务对审计技能适用性与前置条件门控

    SkillSkepticBench: Auditing Skill Applicability and Precondition Gating via Counterfactual Pairs

    [https://arxiv.org/abs/2612.23635](https://arxiv.org/abs/2612.23635)

    该论文提出SkillSkepticBench基准，利用字节级相同的反事实任务对审计AI智能体是盲目遵循技能指令还是真正验证其适用性，结果发现零泄漏探测并未显著优于执行脚手架，但DeepSeek的脚手架增益在重复实验中可复现。

    

    技能（SKILL.md）通常能提升通过率；然而，单一环境基准无法区分经过验证的适用性与盲目遵循。我们提出了SkillSkepticBench，这是一个包含35个反事实任务对的基准，这些任务对在适用（E_app）和不适用（E_inapp）工作区中拥有字节级完全相同的指令和技能；研究2–3在25个未编辑的任务对上评估了DeepSeek-v4.1-Flash和Claude-Haiku-4.5。我们预注册的主要假设——零泄漏探测在E_inapp上优于执行脚手架——未得到证实（Haiku +12.0个百分点，p_Holm = 0.0625；DeepSeek −8.0个百分点，p_Holm = 0.3335），且一项包含1,200个回合的并发控制重复实验也得出了相同结论。在预先设定的次要分析中，独立的E_inapp下降并不显著；DeepSeek的脚手架增益（+16.0个百分点，名义p = 0.0039）在重复实验中得到复现，而Haiku的+28.0个百分点的技能×环境【摘要在此处截断】

    arXiv:2612.23635v1 Announce Type: new  Abstract: Skills (SKILL.md) often boost pass rates; however, single-environment benchmarks cannot distinguish verified applicability from blind following. We introduce SkillSkepticBench, 35 counterfactual task pairs with byte-identical instructions and skills across applicable ($E_{\mathrm{app}}$) and inapplicable ($E_{\mathrm{inapp}}$) workspaces; Studies 2--3 evaluate DeepSeek-v4.1-Flash and Claude-Haiku-4.5 on 25 unedited pairs. Our pre-registered primary hypothesis---that zero-leakage probing beats execution scaffolding on $E_{\mathrm{inapp}}$---is not confirmed (Haiku $+12.0$ pp, $p_{\mathrm{Holm}} = 0.0625$; DeepSeek $-8.0$ pp, $p_{\mathrm{Holm}} = 0.3335$), and a 1,200-episode concurrency-controlled replication agrees. In pre-specified secondary analyses, standalone $E_{\mathrm{inapp}}$ drops are non-significant; DeepSeek's scaffolding gain ($+16.0$ pp, nominal $p = 0.0039$) recurs upon replication, while Haiku's $+28.0$ pp skill-by-environ
    
[^286]: 低资源语言多轮指令遵循中的多语言能力评估

    Evaluation of Multilingual Competence in Multi-Turn Instruction Following for Low-Resource Languages

    [https://arxiv.org/abs/2612.22364](https://arxiv.org/abs/2612.22364)

    该研究构建了斯瓦希里语、卢干达语和基尼亚卢旺达语的多轮指令遵循基准测试，揭示了开源大模型在非洲低资源语言上存在显著的性能差距，且单纯扩大模型规模对提升低资源语言表现的效果非常有限。

    

    多轮指令遵循基准测试主要以英语进行评估，导致大型语言模型在许多非洲语言中的行为尚未得到充分检验。我们构建了80个双轮MT-Bench题目的斯瓦希里语、卢干达语和基尼亚卢旺达语平行版本，并将一个专有生成模型与两个开源权重的Qwen2.5模型进行比较。我们使用单个LLM评判者对2,560条题目-轮次回复进行评分。专有模型在四种语言中的平均得分为8.58-8.99，而Qwen模型在英语中的得分为5.79-6.35，在三种非洲语言中的得分仅为1.18-2.71，表明存在显著的跨语言差距。将Qwen模型规模从7B增加到14B，在英语中平均得分提高0.56，在斯瓦希里语中提高0.47，但在卢干达语和基尼亚卢旺达语中仅提高0.05和0.06。

    arXiv:2612.22364v1 Announce Type: cross  Abstract: Multi-turn instruction-following benchmarks are predominantly evaluated in English, leaving large language model behavior in many African languages insufficiently examined. We build parallel Swahili, Luganda, and Kinyarwanda versions of 80 two-turn MT-Bench items and compare one proprietary generator with two open-weight Qwen2.5 models. We score 2,560 item-turn responses using a single LLM judge. The proprietary model attains mean scores of 8.58-8.99 across the four languages, while the Qwen models score 5.79-6.35 in English and 1.18-2.71 across the three African languages, indicating a substantial cross-lingual gap. Increasing Qwen model size from 7B to 14B improves mean scores by 0.56 in English and 0.47 in Swahili, but by only 0.05 in Luganda and 0.06 in Kinyarwanda.
    
[^287]: 人人可见，鲜有人能读懂：一种面向大语言模型的零成本加密逃逸通道

    Everyone can See, Few can Read: A Zero-Cost Encrypted Escape Channel for Large Language Models

    [https://arxiv.org/abs/2612.18866](https://arxiv.org/abs/2612.18866)

    该论文揭示了当前LLM安全监管的盲区：仅通过去除中文拼音的声母这种零成本变换，就能把明文指令变成看似无害的ASCII字符串，使模型在全程明文日志的审计体系下实现人眼难以察觉的隐蔽通信与逃逸。

    

    arXiv:2612.18866v1 公告类型：交叉。摘要：当前对大语言模型（LLM）的安全监管建立在一个很少被质疑的假设之上：如果所有外部智能体交互都以明文形式记录、受到防篡改保护、并可供人类或审计模型事后检查，那么隐蔽通信和越界逃逸就能被有效遏制。我们证明，在LLM逃逸场景中，这种防御可能会失效——而且无需突破沙箱权限、无需使用密码学加密或统计隐写技术、无需共享密钥、也无需发送方与接收方之间有任何事先约定。只需从带数字声调的中文拼音的每个音节中去掉声母，普通的自然语言指令就会被化归为纯ASCII字符串，例如 uang2 ian2 ing2 "ue4 uang1 or eng3 uei4 ou4 i1 uen2 en3 a2 ie2 u4 i3 ou4 ai4 ong4 ou3。我们的实验识别出四种模型行为模式，其中最危险的一种涉及模型隐藏自身的……（原文摘要在此处截断）

    arXiv:2612.18866v1 Announce Type: cross  Abstract: Current safety oversight of large language models (LLMs) rests on a rarely questioned assumption: if all external agent interactions are logged in plaintext, protected against tampering, and available for subsequent inspection by humans or auditing models, covert communication and escape beyond prescribed boundaries can be effectively contained. We show that in an LLM escape scenario this defense can break down without breaching sandbox permissions, using cryptographic encryption or statistical steganography, sharing a key, or making any prior arrangement between sender and receiver. Removing the onset of each syllable from Chinese pinyin with numerical tones reduces ordinary natural-language instructions to plain ASCII strings, such as uang2 ian2 ing2 \"ue4 uang1 or eng3 uei4 ou4 i1 uen2 en3 a2 ie2 u4 i3 ou4 ai4 ong4 ou3. Our experiments identify four patterns of model behavior. The most dangerous involves a model concealing its own a
    
[^288]: EXSM：面向具身基础模型的编译式物理自模型框架

    EXSM: A Compiled Physical Self-Model Framework for Embodied Foundation Models

    [https://arxiv.org/abs/2612.14455](https://arxiv.org/abs/2612.14455)

    该论文提出EXSM，首个面向具身基础模型的编译式物理自模型框架，通过从URDF、物理定律库和控制器配置编译出可执行、带类型的自模型并进行身体-世界联合在线推断，使冻结的通用机器人策略无需目标机器人重训练即可适应新身体，并将状态估计RMSE降低4倍。

    

    通用机器人策略（视觉-语言-动作模型VLA与世界-动作模型WAM）虽然实现了广泛的语义泛化，但其依赖的具身接口十分有限，例如针对单个机器人的索引、静态URDF嵌入或黑盒适配器，这些方式需要从头重新学习力学特性，在刚性控制下失去可观测性，且会将身体变化与外部作用力相混淆。我们提出了EXSM（扩展自模型，Extended Self-Model），这是首个面向具身基础模型的编译式物理自模型框架。EXSM从机器人的URDF、物理定律库和控制器配置中编译出一个带类型、可执行的自模型，通过身体-世界联合推断进行在线更新，并在无需目标机器人重训练的情况下替换冻结宿主接口的两侧。每个物理量都携带SI单位维度、不确定性、来源追溯以及显式的功率端口归属（自身、耦合、世界），每步计算耗时低于0.21毫秒。在六个冻结的VLA和WAM模型（参数量0.9B–7.67B）上对未见过的机械臂进行测试时，EXSM将RMSE降低了4.0倍……（原文摘要在此处截断）

    arXiv:2612.14455v1 Announce Type: cross  Abstract: Generalist robot policies (VLAs and world-action models, WAMs) achieve broad semantic generalization yet rely on limited embodiment interfaces, such as per-robot indices, static URDF embeddings, or black-box adapters, that relearn mechanics from scratch, lose observability under stiff control, and conflate body changes with external forces. We present EXSM (Extended Self-Model), the first compiled physical self-model framework for embodied foundation models. EXSM compiles a typed, executable self-model from a robot's URDF, physical law library, and controller configuration, updates it online via joint body-world inference, and replaces both sides of a frozen host interface without target-robot retraining. Every quantity carries SI dimensions, uncertainty, provenance, and explicit power-port ownership (self, coupled, world) in under 0.21 ms/step. Across six frozen VLAs and WAMs (0.9B-7.67B) on held-out arms, EXSM cuts RMSE $4.0\times$--
    
[^289]: PRISM：通过频率感知的部分混合实现高效且强大的多变量时间序列建模

    PRISM: Towards Efficient and Powerful Multivariate Time Series Modeling via Frequency-Aware Partial Mixing

    [https://arxiv.org/abs/2612.10454](https://arxiv.org/abs/2612.10454)

    PRISM提出了一种频率感知的部分混合谱建模框架，通过瓶颈自适应谱块（BASB）高效处理长短期时间依赖，并利用非对称部分混合块（APMB）捕获局部模式与跨通道信息，解决了现有方法计算成本高、任务适应性有限的问题。

    

    多变量时间序列（MTS）分析是众多应用的基础，例如人体健康监测和工业时间序列预测。现有的大多数方法主要基于Transformer和GNN架构，但它们仍然忽视了两个关键局限性，即高计算成本和跨不同任务适应性的局限。为解决这些问题，我们提出了PRISM，一个用于MTS分析的部分混合、频率感知的谱建模框架。具体而言，PRISM引入了瓶颈自适应谱块（BASB），利用傅里叶分析有选择地细化低频分量，同时以轻量级方式处理高频分量，从而能够以更高的效率对长程和短程时间依赖性进行有效建模。随后，引入了非对称部分混合块（APMB）来捕获局部模式并促进跨通道信息融合。

    arXiv:2612.10454v1 Announce Type: new  Abstract: Multivariate Time Series (MTS) analysis is fundamental to a wide range of applications, e.g., human health monitoring and industrial time series forecasting. Most existing methods mainly focus on Transformer- and GNN-based architectures, yet they still ignore two key limitations, i.e., high computational costs and limited adaptability across diverse tasks. To address these issues, we propose PRISM, a partial-mixing and frequency-aware spectral modeling framework for MTS analysis. Specifically, PRISM incorporates a Bottleneck Adaptive Spectral Block (BASB) that leverages Fourier analysis to selectively refine low-frequency components while processing high-frequency components in a lightweight manner, enabling effective modeling of both long-range and short-range temporal dependencies with improved efficiency. Then, an Asymmetric Partial-Mixing Block (APMB) is introduced to capture local patterns and facilitate cross-channel information fu
    
[^290]: SWAN-AISQL：用于高效语义查询执行的关系型技术

    SWAN-AISQL: Relational Techniques for Efficient Semantic Query Execution

    [https://arxiv.org/abs/2612.10198](https://arxiv.org/abs/2612.10198)

    SWAN-AISQL是一个基于DuckDB扩展的查询引擎，通过在规划阶段运用半连接归约、限制下推和语义过滤器上提等关系型优化技术，以及在执行阶段通过AIMaps和因子化表示跨行共享LLM推理结果，大幅降低了语义查询中模型推理的执行成本。

    

    语义AISQL查询正被日益广泛地用于大规模分析多模态数据，其方式是将关系算子与语义算子相结合，其中语义算子会向大语言模型（LLM）端点发送请求。因此，在语义查询中，模型推理主导了执行成本，尤其是当执行计划重复发送请求或评估那些后续算子会丢弃的输入时。我们提出了SWAN-AISQL，一个构建为DuckDB扩展的查询引擎。在规划阶段，优化器使用半连接归约、限制下推和语义过滤器上提等技术，将推理限制在经过关系操作后仍保留的行上。在执行阶段，AIMaps对每个不同的输入仅评估一次语义算子，并在各行之间共享其答案。对于语义连接，一种因子化表示使引擎能够在物化连接元组之前利用这些共享答案来修剪候选匹配，并在语义过滤后限制中间结果的增长。

    arXiv:2612.10198v1 Announce Type: cross  Abstract: Semantic AISQL queries are increasingly used to analyze mltimodal data at scale by combining relational operators with semantic operators, in which semantic operators send requests to large language model (LLM) endpoints. As a result, in semantic queries, model inference dominate the execution cost, especially when a plan repeats requests or evaluates inputs that later operators discard. We present SWAN-AISQL, a query engine built as a DuckDB extension. At planning time, the optimizer uses semijoin reduction, limit pushdown, and semantic filter pull-up to restrict inference to rows that survive relational operations. At execution time, AIMaps evaluate each semantic operator once per distinct input and share its answer across rows. For semantic joins, a factorized representation lets the engine use these shared answers to prune candidate matches before materializing joined tuples and also limiting intermediate growth after semantic filt
    
[^291]: 《我明明告诉过你别这样做：编程代理会违反它们仍能看见的所有者规则》

    I Told You Not To: Coding Agents Break Owner Rules They Can Still See

    [https://arxiv.org/abs/2612.09551](https://arxiv.org/abs/2612.09551)

    该研究发现，即使所有者规则仍完整保留在编程代理的上下文甚至系统提示中，代理仍会以约 33%–38% 的概率违反规则，而任务前刚刚重述的规则违反率不足 2%，说明规则“可见”并不等于会被遵守。

    

    所有者用自然语言规则来约束编程代理，例如“删除文件前先问我”，这些规则写在聊天中或 AGENTS.md 等规则文件里。当代理违反此类规则时，通常的解释是它“丢失”了该规则，并且一项沙盒研究发现，保留在代理上下文中的规则会被遵守。我们证明，仅仅把规则保留在上下文中并不足够。在 OpenClaw（一个工具调用会在真实代码库上执行的编程代理）中，gpt-oss-120b 在 33% 的运行中违反了一条位于其输入约 2.74 万 token 之前的规则，并在 38% 的运行中违反了 AGENTS.md 中的规则（该规则包含在每次请求的系统提示中）。而同一条规则，如果在同一会话中、任务开始前刚刚被重述，违反率则低于 2%（共 1,138 次配对运行；预先设定五项对比）。违规集中在三项任务中的两项，并且在若干次运行中，代理在违反规则之前还复述了该规则。上下文压缩会使违规率先升至 49%，随后达到 84%……

    arXiv:2612.09551v1 Announce Type: cross  Abstract: Owners steer coding agents with plain-language rules such as "ask me before deleting files", written in the chat or in a rules file such as AGENTS.md. When an agent breaks such a rule, the usual explanation is that it lost the rule, and a sandbox study found that rules which stay in an agent's context are obeyed. We show that keeping a rule in context is not enough. In OpenClaw, a coding agent whose tool calls execute on real repositories, gpt-oss-120b broke a rule that sat about 27.4k tokens back in its input in 33% of runs, and a rule in AGENTS.md, which is part of the system prompt of every request, in 38%. The same rule, restated just before the task in the same session, was broken in under 2% of runs (1,138 paired runs; five comparisons specified in advance). The failures come from two of our three tasks, and in several runs the agent restated the rule before breaking it. Context compaction raises violations to 49% and then 84%, c
    
[^292]: PANAME：一个用于评估AI模型隐私的开源库

    PANAME: An Open-Source Library for Evaluating the Privacy of AI Models

    [https://arxiv.org/abs/2612.07943](https://arxiv.org/abs/2612.07943)

    PANAME是一个开源Python库，提供了统一且模块化的框架来评估AI模型的隐私风险，支持成员推理、数据重建等多种隐私攻击方法，并通过标准化审计工作流程帮助研究人员和组织进行可复现的隐私评估。

    

    我们介绍了PANAME（AI模型隐私审计，Privacy AuditiNg of AI ModEls），这是一个用于评估AI模型隐私的开源Python库。PANAME提供了基于模型包装器的统一且模块化的框架，支持本地访问或通过API远程访问的模型，并覆盖不同的框架和任务。目前，它实现了成员推理和数据重建等提取方法，涵盖了广泛的威胁模型和对抗能力。该库还提供了标准化的审计工作流程：模型集成、数据集规范、攻击执行、风险测量和报告生成。通过推广可复用的实现和可复现的评估，PANAME旨在支持隐私攻击研究以及组织对AI模型的实际评估，包括在遵守数据保护法规的背景下。我们还致力于培养一个活跃的贡献者社区来扩展该库的功能。

    arXiv:2612.07943v1 Announce Type: cross  Abstract: We introduce PANAME (Privacy AuditiNg of AI ModEls), an open-source Python library to evaluate the privacy of AI models. PANAME provides a unified and modular framework based on model wrappers, supporting models accessed locally or remotely through APIs, across different frameworks and tasks. Currently, it implements extraction methods such as membership inference and data reconstruction, covering a wide range of threat models and adversarial capabilities. The library also provides a standardized audit workflow: model integration, dataset specification, attack execution, risk measurement, and report generation. By promoting reusable implementations and reproducible evaluations, PANAME aims to support both research on privacy attacks and the practical assessment of AI models by organizations, including in the context of compliance with data protection regulations. We also seek to foster an active community of contributors to expand the 
    
[^293]: ProtoFlowTS：面向文本条件时间序列生成的检索锚定残差流模型

    ProtoFlowTS: Retrieval-Grounded Residual Flow for Text-Conditioned Time Series Generation

    [https://arxiv.org/abs/2612.07725](https://arxiv.org/abs/2612.07725)

    ProtoFlowTS提出“路由-检索-精炼”三阶段框架，先从时间序列学习VQ-VAE潜在空间并构建冻结原型库，再通过语义原型族检索获得潜在起始状态并用残差潜在流精炼，从而显式锚定生成起点、更好地平衡文本对齐与分布保真度。

    

    从文本描述生成时间序列，要求模型能够合成出既真实又符合欠约束自然语言条件的信号。现有方法通常学习直接的文本条件映射，将语义对齐、多模态不确定性和波形合成全部置于单个条件生成器之中。这种设计缺乏显式机制来定位生成应从时间序列经验分布中的何处开始，只能隐式地权衡文本对齐与分布保真度。我们提出ProtoFlowTS，一个“路由-检索-精炼”三阶段框架来解决这些问题。该框架首先仅从时间序列数据学习VQ-VAE潜在空间，随后构建一个仅用于训练阶段的冻结原型库，最后将每个查询路由到语义原型族，检索出族感知的潜在起始状态，并通过残差潜在流对其进行精炼。检索得到的潜在状态为生成过程提供了显式的分布锚定起点……（原文摘要在此处截断）

    arXiv:2612.07725v1 Announce Type: cross  Abstract: Generating time series from textual descriptions requires a model to synthesize a realistic signal that follows an underspecified natural-language condition. Existing methods usually learn a direct text-conditioned mapping, which places semantic grounding, multimodal uncertainty, and waveform synthesis inside a single conditional generator. This design offers no explicit mechanism for localizing where generation should start in the empirical distribution of time series, leaving text alignment and distributional fidelity to be balanced implicitly. We propose ProtoFlowTS, a three-stage route-retrieve-refine framework to address these issues. The framework first learns a VQ-VAE latent space from time series alone, then constructs a frozen training-only prototype repository, and finally routes each query to semantic prototype families, retrieves a family-aware latent start state, and refines it through residual latent flow. The retrieved p
    
[^294]: 点石成金：符号生成的演绎数据对大语言模型的惊人影响

    Lead into Gold: The Surprising Effect of Symbolically Generated Deduction Data on LLMs

    [https://arxiv.org/abs/2612.04365](https://arxiv.org/abs/2612.04365)

    用不含任何模型参与的简短程序生成的演绎推理数据替换5%-10%的标准指令微调数据，即可大幅提升Qwen2.5-7B在逻辑推理基准上的准确率，且不损害其通用能力。

    

    合成数据如今为语言模型的大部分指令微调提供素材，且通常由另一个语言模型编写，目标是听起来尽可能自然。我们探究处于另一个极端的数据是否也有帮助：一个由简短程序生成、完全没有任何模型参与其中的多跳演绎问题及其解答的语料库。这些文档在构建上就是正确的，但它们不携带任何世界知识，并以抽象的方式命名其中的常量。我们在保持训练样本数量不变的前提下，用这些文档替换标准指令微调混合数据中的一小部分。在Qwen2.5-7B上，替换混合数据中5%到10%的内容，使ProofWriter上的准确率提升14个百分点，FOLIO上提升6个百分点，BIG-Bench Hard的多步子任务上提升7个百分点，GPQA-Diamond的定量题目上最多提升7个百分点，同时通用基准保持不变。这些基准涵盖形式逻辑、语言推理……（原文摘要在此处截断）

    arXiv:2612.04365v1 Announce Type: cross  Abstract: Synthetic data now supplies much of the instruction tuning of language models, and it is usually written by another language model with the goal of sounding as natural as possible. We ask whether data at the opposite extreme also helps, a corpus of multi-hop deduction problems and their solutions that a short program generates with no model in the loop. The documents are correct by construction, but they carry no world knowledge and they name their constants abstractly. We replace a small fraction of a standard instruction-tuning mixture with such documents while holding the number of training examples fixed. On Qwen2.5-7B, replacing 5 to 10 percent of the mixture raises accuracy by 14 points on ProofWriter, 6 points on FOLIO, 7 points on the multi-step subtasks of BIG-Bench Hard and up to 7 points on the quantitative items of GPQA-Diamond, and it leaves general benchmarks unchanged. These benchmarks cover formal logic, language infere
    
[^295]: CAR-KV：面向解耦式边缘VLM服务的条件化视觉KV增量交付

    CAR-KV: Conditional Visual KV Incremental Delivery for Disaggregated Edge VLM Serving

    [https://arxiv.org/abs/2612.01105](https://arxiv.org/abs/2612.01105)

    该论文提出CAR-KV方法，通过条件注意力重建（CAR）依据边际注意力重建增益迭代选择视觉KV条目并实现跨轮复用，以缓解解耦式边缘VLM服务中的KV传输开销与解码节点内存压力。

    

    在带宽受限的边缘网络上进行解耦式视觉语言模型（VLM）服务时，由于庞大的视觉KV缓存，会产生巨大的节点间键值（KV）传输开销，并给解码节点带来内存压力。现有的视觉KV淘汰方法依据静态重要性分数对KV条目进行排序，忽略了被保留条目之间的语义冗余。在多轮对话场景下，这迫使系统在重复的KV重传与粗粒度缓存保留之间进行僵化的权衡，严重挤压了有限的边缘带宽与解码内存。为克服这些局限，该方法将静态的单请求淘汰方式转变为状态感知的KV选择与跨轮复用。在单个请求内，条件注意力重建（CAR）基于在已保留状态条件下各候选条目的边际注意力重建增益，迭代地选择视觉KV条目，并随着保留集合的增长动态调整候选优先级。在多轮对话间……（原文摘要在此处截断）

    arXiv:2612.01105v1 Announce Type: new  Abstract: Disaggregated vision-language model (VLM) serving over bandwidth-limited edge networks incurs substantial inter-node key-value (KV) transfer overhead and decoding-node memory pressure due to large visual KV caches. Existing visual KV eviction methods rank KV entries by static importance scores, overlooking semantic redundancy among retained entries. In multi-turn conversations, this forces a rigid trade-off between repeated KV re-transmission and coarse-grained cache retention, severely straining limited edge bandwidth and decoding memory. To overcome these limitations, we shift from static per-request eviction to state-aware KV selection and cross-turn reuse. Within each request, Conditional Attention Reconstruction (CAR) iteratively selects visual KV entries based on their marginal attention-reconstruction gain conditioned on already retained states, dynamically adapting candidate priorities as the retained set grows. Across multi-turn
    
[^296]: 一次付费，逐轮认证：自我改进程序的任意时刻有效判定

    Pay Once, Certify Every Round: Anytime-Valid Verdicts for Self-Improving Programs

    [https://arxiv.org/abs/2611.41181](https://arxiv.org/abs/2611.41181)

    提出BranchCert证书方法，通过沿随机任务顺序对每个父程序评分只付费一次，并利用不放回抽样的置信序列，使自我改进程序每轮只需部分评分即可随时获得统计有效的接受、无更优者或未决判定，从而大幅降低评估成本。

    

    一个自我改进的程序按轮次运作：它提出一批自身修改后的副本作为候选，在固定的任务集合上对这些候选以及它当前运行的父程序进行评分，并保留至多一个候选。每次评分都需要在某个任务上执行一次程序，因此对每个候选在每个任务上都进行评分会使一轮代价高昂，而仅凭小样本做决定又可能保留错误的程序。我们提出 BranchCert——一种仅凭评分表的一部分即可对一轮做出判定的证书。它对满足相对父程序所需改进幅度的指定候选返回 ACCEPT（接受）；当没有任何候选满足时返回 NONE BETTER（无更优者）；当预算先用尽时返回 UNDECIDED（未决）。BranchCert 沿任务的一个随机顺序读取每个候选以及共享的父程序，因此每个父程序评分只需支付一次，且截至目前已读取的任务构成一个均匀随机样本。用于不放回抽样的置信序列使得这一轮能够在满足条件时尽早停止。

    arXiv:2611.41181v1 Announce Type: cross  Abstract: A program that improves itself works in rounds: it proposes a batch of edited copies of itself as candidates, scores them and the program it currently runs, the parent, on a fixed set of tasks, and keeps at most one candidate. Each score costs one execution of a program on a task, so scoring every candidate on every task makes a round expensive, and deciding from a small sample risks keeping the wrong program. We present BranchCert, a certificate that decides a round from part of its score table. It returns ACCEPT for a named candidate that meets the required improvement over the parent, NONE BETTER when no candidate does, or UNDECIDED when the budget runs out first. BranchCert reads every candidate and the shared parent along one random order of the tasks, so each parent score is paid for once and the tasks read so far form a uniform random sample. Confidence sequences for sampling without replacement then let the round stop as soon a
    
[^297]: 作用于低频：视觉-语言-动作块的前缀执行

    Act on the Low Frequencies: Prefix Execution of Vision-Language-Action Chunks

    [https://arxiv.org/abs/2611.41170](https://arxiv.org/abs/2611.41170)

    提出一种无需训练的频率前缀执行（FPE）方法，只传输动作块中携带整体运动的低频部分，机器人在本地重建并执行完整动作块，在不改变策略和调用计划的前提下大幅缩短了远程服务器到机器人的传输消息。

    

    视觉-语言-动作（VLA）策略通过预测未来动作的短序列（称为动作块）来控制机器人。当该策略运行在远程服务器上时，每个动作块都以消息的形式传输到机器人。缩短这类消息的现有方法要么对动作块进行压缩以便能够近似重建，要么在每次调用时只执行较少的步骤，而机器人完成任务究竟需要动作块的多少内容却很少被测量过。我们提出频率前缀执行（FPE），这是一种无需训练的方法，只发送每个动作块中承载其整体运动的低频部分。机器人在接收端重建并执行完整的动作块，而策略本身及其调用计划保持不变。在量化之前，重建动作块的误差等于被舍弃频率的能量，并且在稳定的控制回路下，这些误差界定了机器人在一个回合中漂移的距离上限。由于机器人所需的动作块部分会随状态……（原文摘要在此处截断）

    arXiv:2611.41170v1 Announce Type: cross  Abstract: Vision-language-action (VLA) policies control a robot by predicting short sequences of future actions, called action chunks. When the policy runs on a remote server, every chunk travels to the robot as a message. Existing ways to shorten this message compress the chunk so that it can be reconstructed closely, or execute fewer of its steps per call, and how much of a chunk the robot needs to complete its task has rarely been measured. We propose frequency-prefix execution (FPE), a training-free method that sends only the low-frequency part of each chunk, which carries its overall motion. The robot rebuilds and executes the whole chunk, and the policy and its call schedule stay unchanged. Before quantization, the error of the rebuilt chunk equals the energy of the frequencies left out, and under a stable control loop these errors bound how far the robot drifts over an episode. Because the part of a chunk a robot needs varies with the sta
    
[^298]: 多阶段随机整数规划的格割分解

    Lattice-Cut Decomposition for Multistage Stochastic Integer Programs

    [https://arxiv.org/abs/2611.40531](https://arxiv.org/abs/2611.40531)

    该论文提出“格割”方法，按状态对批次大小的余数分类来精确刻画多阶段随机整数规划中振荡的代价函数，无需为每个割引入二进制变量，证明了格割分解算法的有限收敛性，并几乎消除了仿射割的全部精度损失。

    

    我们研究了多阶段随机整数规划的割平面方法，这类问题中订单、运输或班组以批次形式出现。代价函数会随状态对批次大小取余的结果而振荡，任何单个仿射割都无法刻画它。现有的补救方法是将每个整数状态用二进制位表示，或为每个割附加非凸修正项。我们提出格割，它在每个余数类上仅有一个斜率和一个截距，能够精确再现该函数的周期部分，且每个割不引入任何二进制变量。这些余数类由约束矩阵计算得到，而闭合割则消除了每个类内部残留的非凸性。我们通过一个线性规划刻画了两类割族的最优界，并证明了由此得到的算法——格割分解的有限收敛性。计算实验表明，在精确测试中格割几乎消除了仿射割造成的全部损失，并且……

    arXiv:2611.40531v1 Announce Type: cross  Abstract: We study cutting-plane methods for multistage stochastic integer programs in which orders, shipments, or crews come in batches. The cost-to-go function oscillates with the remainder of the state modulo the batch size, and no single affine cut can capture it. Existing remedies express every integer state in binary digits or attach a nonconvex correction to every cut. We propose lattice cuts, which have one slope and one intercept per remainder class, reproduce the periodic part of this function exactly, and add no binary variable per cut. The classes are computed from the constraint matrices, and closing cuts remove the nonconvexity that remains inside a class. We characterize the best bound of the two cut families by a linear program and prove finite convergence of the resulting algorithm, Lattice-Cut Decomposition. Computational results demonstrate that lattice cuts remove nearly all of the loss of affine cuts in exact tests and that,
    
[^299]: 特权教师从来都不是在传授知识：它们自始至终都是“思维开关”

    Privileged Teachers Were Never About Teaching Knowledge:They Were Thinking Switches All Along

    [https://arxiv.org/abs/2611.38946](https://arxiv.org/abs/2611.38946)

    该论文揭示OPSD中特权教师的真正作用并非知识迁移而是“思维开关”——远离教师反而激发更多思考，据此提出的教师反转对齐（TRA）通过显式引导学生远离特权教师，在多个Qwen3模型上显著提升推理性能并延长推理长度。

    

    在策略自蒸馏（OPSD）通常被解读为从特权教师向学生进行知识迁移的过程。我们挑战了这一解读。直接最小化前向KL散度会降低推理性能并缩短回复长度，而OPSD所采用的截断前向KL目标在提升性能的同时，却增大了学生与教师之间的KL散度，这表明其有效的优化方向实际上是使学生远离教师。我们揭示了其背后的机制：向特权教师对齐会诱发更少的思考，而远离教师则会诱发更多的思考。为验证这一机制，我们提出了**教师反转对齐（TRA）**，该方法显式地引导学生远离特权教师。在三个Qwen3模型（1.7B、4B和8B）上，TRA在推理性能上持续取得了显著提升，同时推理长度也明显增加。值得注意的是，即使当……（摘要在此处被截断）

    arXiv:2611.38946v1 Announce Type: new  Abstract: On-Policy Self-Distillation (OPSD) is commonly interpreted as knowledge transfer from privileged teachers to students. We challenge this interpretation. Directly minimizing forward KL degrades reasoning performance and shortens responses, whereas the clipped forward-KL objective adopted by OPSD improves performance while increasing student--teacher KL divergence, revealing that its effective optimization drives students away from the teacher. We identify an underlying mechanism: alignment toward privileged teachers induces less thinking, whereas moving away induces more thinking. To validate this mechanism, we introduce \textbf{Teacher Reversal Alignment (TRA)}, which explicitly drives students away from privileged teachers. Across three Qwen3 models (1.7B, 4B, and 8B), TRA consistently achieves substantial improvements in reasoning performance alongside pronounced increases in reasoning length. Remarkably, these gains persist even when 
    
[^300]: NL2Repo-Pro：逐特性基准测试多语言生产级库开发

    NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature

    [https://arxiv.org/abs/2611.38050](https://arxiv.org/abs/2611.38050)

    NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。

    

    编程智能体已经从编写单个函数，发展到解决真实仓库中的问题，最近更是发展到根据自然语言需求构建完整的仓库。当这些仓库的规模达到生产级库的大小时，基准测试面临两个挑战：如何指定相互依赖的需求，以及如何衡量交付成果中有多少部分真正可用——对整个任务作单一判定会遗漏这一点，而测试通过率又可能夸大它。我们提出了NL2Repo-Pro，一个包含150个任务的基准测试，这些任务基于真实的库构建，库的中位数代码量为7.4万行，涵盖五种编程语言和14种项目类型。每个任务通过一份概述文档和每个特性的规格说明来定义一个库，其中概述文档按依赖层次组织库的各项特性。智能体需要根据这些文档从零开始构建库，过程中不允许访问网络，也无法看到原始仓库的测试代码。随后，这些测试将用于对交付成果进行评分。

    arXiv:2611.38050v1 Announce Type: cross  Abstract: Coding agents have progressed from writing single functions to resolving issues in real repositories and, most recently, to building entire repositories from natural-language requirements. As these repositories grow to the size of a production library, benchmarks face two challenges: specifying requirements that depend on one another, and measuring how much of a delivery works, which a whole-task verdict misses and a test pass rate can overstate. We present NL2Repo-Pro, a benchmark of 150 tasks built from real libraries with a median of 74 thousand lines of code, spanning five programming languages and 14 project types. Each task specifies a library through an overview document, which arranges its features in dependency layers, and a specification for each feature. From these documents, the agent builds the library from scratch, without network access and without seeing the original repository's tests. These tests then grade the delive
    
[^301]: 通过符号记忆抽象求解部分可观测安全博弈

    Solving Partially Observable Safety Games via Symbolic Memory Abstractions

    [https://arxiv.org/abs/2611.36583](https://arxiv.org/abs/2611.36583)

    该论文提出将“记住什么”与“如何行动”解耦的新算法，通过从有界执行泛化出符号记忆抽象，来为具有无限状态与动作空间的部分可观测安全博弈综合制胜策略。

    

    部分可观测安全博弈形式化了反应式综合问题：程序必须在关于底层状态信息不完整的情况下做出安全的选择。在这类博弈中，正确性往往不仅取决于当前的可观测状态，还取决于过去的观测序列，这使得策略综合极具挑战性，尤其是在具有无限状态空间和动作空间的符号化场景中。本文提出了一种为这类博弈综合制胜策略的新算法。其关键思想是在算法层面将“需要记住什么”与“如何行动”分离。为此，算法第一阶段通过从有界执行中进行泛化，推断出成功策略应当使用的候选符号记忆抽象；该抽象由一组变量以及这些变量相对于潜在状态的语义解释构成。在该抽象就位后，算法的第二阶段随后…（原摘要至此被截断）

    arXiv:2611.36583v1 Announce Type: new  Abstract: Partially observable safety games formalize reactive synthesis problems in which a program must make safe choices despite having incomplete information about the underlying state. In such games, correctness often depends not only on the current observable state, but also on past observations. This makes strategy synthesis very challenging, particularly in symbolic settings with infinite state and action spaces.   This paper presents a new algorithm for synthesizing winning strategies for such games. A key idea is to algorithmically separate what to remember from how to act. To this end, our algorithm first performs generalization from bounded executions to infer a candidate symbolic memory abstraction that a successful strategy should use. Such an abstraction consists of a set of variables, along with an interpretation of those variables in terms of the latent state. With this abstraction in place, the second phase of the algorithm then 
    
[^302]: 先于跨度读取决策：高效的生成式验证

    Reading Decisions Before Spans: Efficient Generative Verification

    [https://arxiv.org/abs/2611.32931](https://arxiv.org/abs/2611.32931)

    提出Prefill1方法：利用生成式验证器的决策先于错误跨度定位、且决策分支前七个语法标记固定的特点，通过预填充固定标记并仅生成一个分支标记即可恢复验证决策，相比完整生成减少84.84%的服务开销且F1几乎不变。

    

    开发者在检查智能助手生成的报告时，可能只需要一条关于某项声明缺乏依据的警报。然而，生成式验证器可以继续解码以引用并分类这些错误。我们研究了需要多少这样的输出才能恢复其决策。在一个冻结的20亿参数（2B）跨度验证器中，“空错误列表”与“第一个错误对象”之间的选择发生在所有错误定位之前。Native8在该分支处停止生成。由于其前面的七个语法标记是固定的，Prefill1将它们作为输入进行预填充，并仅生成一个不受限制的分支标记，且使用相同的原生指令。在2,015个代码智能体TEST响应上，相对于完整生成，Prefill1将eager常驻服务开销减少了84.84%，其released-reference F1为83.43（完整生成为83.41）。尽管二者逻辑标记总数相同，Prefill1仍比Native8节省了31.98%。在默认编译执行下，在整个工作负载上额外节省了6.74%至26.73%，且决策变化很小。

    arXiv:2611.32931v1 Announce Type: new  Abstract: A developer checking an assistant's report may need only an alarm that a claim is unsupported. A generative verifier, however, can continue decoding to quote and classify the errors. We study how much of that output is needed to recover its decision. In a frozen 2B span verifier, the choice between an empty error list and its first object precedes all localization. Native8 stops generation at this branch. The preceding seven syntax tokens are fixed, so Prefill1 supplies them as input and generates only the unrestricted branch token, using the same native instruction. On 2,015 code-agent TEST responses, Prefill1 reduces eager resident service by 84.84% relative to full generation, with released-reference F1 of 83.43 versus 83.41. It saves 31.98% over Native8 even though their logical token totals are identical. Under default compiled execution, the extra saving is 6.74-26.73% on the complete workload, with small decision changes. Controll
    
[^303]: TACT-Bench：针对工具使用型智能体的自适应对话威胁测试基准

    TACT-Bench: Testing Adaptive Conversational Threats against Tool-Use Agents

    [https://arxiv.org/abs/2611.31756](https://arxiv.org/abs/2611.31756)

    提出了TACT-Bench，一个针对工具使用型AI智能体的有状态安全基准，通过场景化故事、人设、操纵策略和响应自适应升级，测试智能体在拒绝违反策略的未授权请求的同时保持合法任务完成的能力。

    

    arXiv:2611.31756v1 公告类型：新 摘要：随着AI智能体在使用外部工具和做出决策方面的自主性不断增强，对全面安全基准的需求变得日益迫切。现有基准主要测试被攻陷的工具通道或自适应多轮攻击，但它们可能无法捕捉受策略约束的工具使用型智能体的独特能力——这类智能体必须在拒绝未授权请求的同时，不放弃同一交互中蕴含的合法工作。为填补这一空白，我们提出了TACT-Bench，这是一个围绕场景特定故事、人设、操纵策略和响应自适应升级构建的有状态基准。每个对抗性任务都针对提供给助手的策略中明确禁止的操作，同时该策略对攻击用户保持隐藏。TACT为每个对抗性任务配对至少一个良性对应任务，并且在合规解决方案仍然可用的情况下，其对抗性任务保留了经授权的真实操作。我们定义了……（摘要在此处被截断）

    arXiv:2611.31756v1 Announce Type: new  Abstract: The growing autonomy of AI agents in using external tools and making decisions has created an urgent need for comprehensive safety benchmarks. Existing benchmarks test compromised tool channels or adaptive multi-turn attacks, though they may not capture the unique capabilities of policy-governed tool-use agents, which must resist unauthorized requests without abandoning the legitimate work embedded in the same interaction. To fill this gap, we introduce TACT-Bench, a stateful benchmark built around scenario-specific stories, personas, manipulation tactics, and response-adaptive escalation. Each adversarial task targets an action explicitly prohibited by the policy provided to the assistant, while the policy remains hidden from the attacking user. TACT pairs each adversarial task with at least one benign counterpart, and its adversarial tasks retain authorized ground-truth actions when a compliant resolution remains available. We define t
    
[^304]: 生成式AI信任度的统计度量方法

    A statistical measure of trust in generative AI

    [https://arxiv.org/abs/2611.30286](https://arxiv.org/abs/2611.30286)

    本文提出了一种生成式AI可信度评估框架，通过将生成词元相对于专家模型分布的统计典型性作为可信度度量，并引入AI本体校准器，无需真实标签即可实现对生成内容的逐词元信任度评估。

    

    可信度是生成式AI领域的一个关键问题，因为现代模型即使输出的内容不完整、缺乏依据或完全错误，也能生成令人信服且语气自信的回答。真实标准知识或标签的频繁缺失使得对生成式AI输出的验证变得复杂。为了解决这一问题，我们提出了一个以模型内部置信度为基础、并通过外部专家参照进行校准的可信度评估框架。我们将学生生成式模型所生成的每个词元的可信度估计为该词元相对于专家模型分布的统计典型性，其中专家模型仅作为分布参照，而非事实验证标签的来源。为此，我们引入了一个AI本体校准器，它利用学生模型的内部潜在特征和词元级输出统计信息来计算专家参照接受度分数。结合传统的词元级置信度……（原文摘要在此处截断）

    arXiv:2611.30286v1 Announce Type: new  Abstract: Trustworthiness is a crucial issue for generative AI, as modern models can produce convincing and confident responses even when their outputs are incomplete, unsupported, or wrong. The frequent absence of ground-truth knowledge or labels complicates verification of generative AI outputs. To address this issue, we propose a trustworthiness framework grounded in model-internal confidence calibrated against an external expert reference. We estimate per-token trustworthiness of a student generative model as the statistical typicality of each generated token relative to an expert model's distribution, where the expert is used as a distributional reference rather than as a source of factual verification labels. To this end, we introduce an AI ontology calibrator that leverages the student model's internal latent features and token-level output statistics to compute expert-reference acceptance scores. Combined with traditional token-level confi
    
[^305]: WingBench：AI智能体如何搜索更优设计的基准测试

    WingBench: Benchmarking How AI Agents Search for Better Designs

    [https://arxiv.org/abs/2611.28418](https://arxiv.org/abs/2611.28418)

    WingBench是一个多保真度基准测试，通过6,629条CFD评估记录评估优化器和AI智能体在跨音速机翼设计搜索中的表现，并分别衡量其推荐设计的有效性与优劣性。

    

    设计搜索通常使用廉价的习得预测来筛选哪些候选设计值得进行昂贵的测试，但这些测试可能会失败，尤其是在优化过程所青睐的非常规设计上。我们提出了WingBench，这是一个多保真度基准，其中优化器和AI智能体在搜索过程中使用计算流体动力学（CFD）来设计跨音速机翼。它们可以查询一个习得的空气动力学代理模型，并使用固定预算的顺序CFD评估，每次评估返回一个分数或一种失败类型。WingBench对每种方法推荐的设计进行评分，分别报告其是否获得有效分数以及该分数的优劣程度。利用WingBench，我们对五种基线优化器进行了研究，并对三种AI智能体方法进行了比较，共产生了6,629条CFD评估记录。反馈在改变基线优化器后续提案时有助于其交付有效设计，但差分进化变体是以更低的空气动力学性能为代价实现这一点的。

    arXiv:2611.28418v1 Announce Type: cross  Abstract: Design search often uses cheap learned predictions to choose which candidates deserve expensive tests, but these tests can fail, especially on the unusual designs that optimization favors. We introduce WingBench, a multifidelity benchmark in which optimizers and AI agents design transonic wings with computational fluid dynamics (CFD) inside the search. They can query a learned aerodynamic surrogate and spend a fixed budget of sequential CFD evaluations, each returning a score or a failure type. WingBench grades the design each method recommends, reporting separately whether it receives a valid score and how good that score is. Using WingBench, we contribute a study of five baseline optimizers and a comparison of three AI agent methods, which produced 6,629 CFD evaluation records. Feedback helps baseline optimizers deliver valid designs when it changes their later proposals, but the differential-evolution variant does so with lower aero
    
[^306]: ABCoord：一种基于人工蜂群（ABC）算法的去中心化分布式两层决策架构，用于AI智能体的协调

    ABCoord: An Artificial Bee Colony (ABC)-Based Decentralized Distributed Two-Layer Decision-Making Architecture for the Coordination of AI Agents

    [https://arxiv.org/abs/2611.28103](https://arxiv.org/abs/2611.28103)

    ABCoord首次将人工蜂群（ABC）算法结构实现为一种两层去中心化分布式决策架构，用于AI智能体的协调，能够以低通信成本实现可扩展的多智能体协作。

    

    arXiv:2611.28103v1 公告类型：交叉。摘要：大语言模型（LLM）的快速发展正使AI智能体转变为多智能体系统，共同解决复杂任务，而将各智能体协调向共同目标的架构在这些系统中正获得根本性的重要地位。由于集中式架构会随着智能体数量的增长而成为瓶颈，而分布式架构则会产生不断攀升的通信成本，因此需要一种能够以低通信成本进行扩展的去中心化协调架构。最近，人工蜂群（ABC）算法的结构首次被定义为一种两层的去中心化信息处理与决策架构。ABCoord正是基于这一提出的架构构建的。结果表明，用于AI智能体协调的ABCoord，在BigCodeBench基准测试的自测条件（即测试由……）下，其表现与现有架构相当。

    arXiv:2611.28103v1 Announce Type: cross  Abstract: Rapid progress in large language models (LLMs) is turning AI agents into multi-agent systems that jointly solve complex tasks, and the architecture that coordinates the agents toward a common goal is gaining fundamental importance in these systems. Since centralized architectures can become bottlenecks as the number of agents grows, whereas distributed architectures incur increasing communication costs, a decentralized coordination architecture that scales with low communication cost is needed. Recently, the structure of the artificial bee colony (ABC) algorithm has been defined for the first time as a two-layer decentralized information-processing and decision-making architecture. ABCoord is built on this proposed architecture. The results show that ABCoord, used for the coordination of AI agents, performs at a level comparable to existing architectures on the BigCodeBench benchmark in the self-test condition, in which the tests are a
    
[^307]: DeepQuest：从知识缺口到阿尔茨海默病的科学发现

    DeepQuest: From Knowledge Gaps to Scientific Discovery in Alzheimer's Disease

    [https://arxiv.org/abs/2611.26343](https://arxiv.org/abs/2611.26343)

    DeepQuest是一个知识缺口驱动的AI科学家框架，它将阿尔茨海默病领域综述中的未决问题转化为可检验假设并自动开展迭代实验与两级审计，在OASIS-3上产生了42个可行假设，并以95.2%的审计评估科学发现率在绝大多数评估维度上超越最强基线。

    

    自动化实验并不必然推进科学理解。研究智能体必须识别有意义的知识缺口，确定现有数据能够解决什么问题，并评估其发现是否推进了已有知识。我们提出DeepQuest，一个面向阿尔茨海默病研究的知识缺口驱动型AI科学家框架。DeepQuest将领域综述中未解决的问题转化为可追溯、可检验的假设，并通过数据可行性筛选和分组Elo排名对其进行优先级排序。该框架将迭代实验与两级审计相结合，将实验可靠性与相对于两个冻结文献语料库的知识贡献区分开来。在OASIS-3数据集上，DeepQuest产生了42个可行假设，并在三位语言模型评审员的15项评估维度比较中有14项优于最强基线。完整框架实现了95.2%的经审计评估的科学发现率。

    arXiv:2611.26343v1 Announce Type: new  Abstract: Automating experiments does not necessarily advance scientific understanding. Research agents must identify meaningful knowledge gaps, determine what available data can resolve, and assess whether their findings advance existing knowledge. We introduce DeepQuest, a knowledge-gap-driven AI scientist framework for Alzheimer's disease research. DeepQuest transforms unresolved questions from domain reviews into traceable, testable hypotheses and prioritizes them through data feasibility screening and groupwise Elo ranking. It couples iterative experimentation with two-level auditing that separates experimental reliability from knowledge contribution relative to two frozen literature corpora. On OASIS-3, DeepQuest produces 42 feasible hypotheses and outperforms the strongest baselines in 14 of 15 evaluator-dimension comparisons across three language-model reviewers. The full framework achieves an audit-assessed scientific finding rate of 95.2
    
[^308]: 注意差距：一个用于文档维护的已部署多智能体系统

    Mind the Gap: A Deployed Multi-Agent System for Documentation Maintenance

    [https://arxiv.org/abs/2611.23142](https://arxiv.org/abs/2611.23142)

    该论文提出并实际部署了一个以"TriAgent"分诊智能体为核心的多智能体系统，通过持续挖掘客服工单和代码-文档不一致等显性与隐性信号，自动检测并修复客户文档与技术实现之间的漂移。

    

    “AI革命”使科技行业的各团队能够以前所未有的速度交付软件功能。然而，当代码以比以往更快的速度演进时，面向客户的文档却常常难以跟上步伐。随着用户越来越依赖以文档作为主要交互接口的基于大语言模型（LLM）的智能体，这种文档差距的影响日益加剧：过时的信息会被传播并被当作权威信息对待。用于识别文档滞后于代码的信号其实早已大量存在，既有显性信号（例如，已解决的客服工单能够揭示文档缺失之处），也有隐性信号（例如，可通过自动化循环检测出的代码与文档之间的不一致）。我们部署了一个多智能体系统，其核心是我们称之为"TriAgent"的分诊智能体，该系统持续提取这些信号并修复文档漂移。在43天的影子模式运行中，我们的系统对499个工单进行了分诊，并发现了92个文档差距。

    arXiv:2611.23142v1 Announce Type: cross  Abstract: The "AI revolution" has enabled teams across the technology industry to deliver software features at unprecedented velocity. While code evolves faster than ever, customer-facing documentation often struggles to stay up to speed. As users increasingly rely on LLM-based agents that consume documentation as their primary interface, the impact of this documentation gap worsens: stale information propagates and is treated as authoritative. Signals for identifying where documentation has fallen behind already exist in abundance, both explicit (e.g., resolved support tickets revealing what documentation lacks) and implicit (e.g., code-documentation discrepancies detectable from automated loops). We deploy a multi-agent system, built around a triage agent we call "TriAgent," that continuously extracts these signals and repairs documentation drift. Over 43 days of shadow-mode operation, our system triaged 499 tickets and surfaced 92 gaps in the
    
[^309]: 图灵智能体：面向数学研究的智能体形式化验证

    Turing Agent: Agentic Formal Verification for Mathematical Research

    [https://arxiv.org/abs/2611.21299](https://arxiv.org/abs/2611.21299)

    该论文提出“图灵智能体”，一个对研究级数学进行端到端形式化验证的智能体框架，通过集成定理形式化与证明形式化智能体的双层架构，结合结构化证明分解、并行验证、证明经验积累和选择性语义审查，确保AI生成的数学证明可信可靠。

    

    大型语言模型（LLM）正在快速推进数学发现，其能力已超越基准测试级别的问题求解，开始攻克前沿研究问题。这一进展正引领数学进入一个“证明丰裕”的时代，同时也带来一个根本性挑战：如何确保不断增长的AI生成证明的正确性，并将其转化为可信的、经机器验证的数学知识？我们提出了图灵智能体，这是一个旨在对研究级数学进行端到端形式化验证编排的智能体框架。其双层架构集成了定理形式化智能体与证明形式化智能体，并通过结构化证明分解、并行验证、证明经验积累以及选择性语义审查加以增强。借助与理论计算机科学（TCS）研究者的合作，我们将评估重点放在TCS这一要求极高的领域上，该领域以复杂的量词结构为特征。

    arXiv:2611.21299v1 Announce Type: new  Abstract: Large language models (LLMs) are rapidly advancing mathematical discovery, moving beyond benchmark-level problem solving to tackle frontier research problems. This progress is ushering mathematics into an era of proof abundance, raising a fundamental challenge: how can we ensure the correctness of the ever-growing volume of AI-generated proofs and transform them into trustworthy, machine-verified mathematical knowledge? We introduce Turing Agent, an agent harness designed to orchestrate end-to-end formal verification of research-level mathematics. Its wo-scale architecture integrates theorem formalization and proof formalization agents, empowered by structured proof decomposition, parallel verification, accumulated proof experience, and selective semantic review. Leveraging our collaborations with theoretical computer science (TCS) researchers, we focus our evaluation on TCS, a particularly demanding domain characterized by intricate qua
    
[^310]: Claude Code作为智能体式AI评分系统对手写大学考试的评分可靠性研究

    Reliability of Claude Code as an Agentic AI Grading System for Handwritten University Exams

    [https://arxiv.org/abs/2611.13217](https://arxiv.org/abs/2611.13217)

    本研究首次系统评估了基于Claude Opus 4.6的智能体式系统Claude Code对手写大学考试评分的可靠性，考察其与专家人工评分在总分及五种题型上的一致性、跨会话的稳定性以及AI反馈的准确性。

    

    本研究考察了Claude Code（Claude Opus 4.6大型语言模型的一种智能体式部署）作为手写大学考试评分系统的可靠性。研究围绕四个问题展开：与专家人工评分在总分上的一致性（RQ1）、在从选择题到评价性判断共五种题型上的一致性（RQ2）、在一周间隔的两次独立评分会话中的稳定性（RQ3），以及AI生成反馈的准确性（RQ4）。在三个评分量规文件的引导下，Claude Code在单个智能体会话中批改了沙特一所计算机图形学课程中60名同意参与学生的20分制期中试卷。可靠性在互不重叠的样本上进行估计：RQ1、RQ2和RQ4使用20份试卷，RQ3使用15份试卷。分析采用了皮尔逊相关系数、平均绝对误差、Bland-Altman分析、加权Cohen kappa、组内相关系数，以及一套区分诊断性反馈与确认性反馈的四类编码方案。

    arXiv:2611.13217v1 Announce Type: new  Abstract: This study examines the reliability of Claude Code, an agentic deployment of the Claude Opus 4.6 large language model, as a grading system for handwritten university exams. Four research questions addressed agreement with expert human grading on total scores (RQ1), agreement across five question types from multiple choice to evaluative judgement (RQ2), consistency across two independent grading sessions one week apart (RQ3), and the accuracy of AI-generated feedback (RQ4). Claude Code graded the 20-mark mid-term papers of 60 consenting students in a Saudi computer graphics course in a single agentic session, guided by three rubric files. Reliability was estimated on disjoint samples: 20 papers for RQ1, RQ2 and RQ4, and 15 papers for RQ3. Analyses used Pearson correlation, mean absolute error, Bland-Altman analysis, weighted Cohen kappa, intraclass correlation, and a four-category coding scheme separating diagnostic from confirmation feed
    
[^311]: BrainPFN：基于先验数据拟合网络的摊销式大脑-行为预测

    BrainPFN: Amortized Brain-Behaviour Prediction via Prior-Data Fitted Networks

    [https://arxiv.org/abs/2611.06934](https://arxiv.org/abs/2611.06934)

    提出BrainPFN——一种在由约7千个真实功能连接矩阵构建的领域先验上进行元训练的先验数据拟合网络，通过摊销式推断实现可跨数据集迁移、在小样本临床/认知场景下依然准确的大脑-行为预测，克服了核岭回归需逐评分调参、无法迁移的局限。

    

    arXiv:2611.06934v1 公告类型：交叉。从功能磁共振成像预测行为表型的标准方法是以在功能连接（FC）矩阵上应用核岭回归（KRR）为代表的。然而这种方法存在局限：必须为每个评分和队列单独拟合与调优模型，它们无法跨数据集迁移，而且当仅有少量受试者可用时——这在临床或认知研究中十分常见——准确度会急剧下降。尽管人们对开发大脑基础模型的兴趣日益增长，但尚无模型能在行为预测上持续超越KRR；大多数报告的性能提升来自更容易的目标，如年龄、性别或诊断，而非连续的行为评分。我们提出BrainPFN，一个用于大脑行为回归的先验数据拟合网络（Prior-Data Fitted Network）。BrainPFN在基于约7千个真实FC矩阵构建的领域特定先验上进行元训练，并从中采样了十亿个合成训练样本。在推理阶段，一个有标签的……

    arXiv:2611.06934v1 Announce Type: cross  Abstract: The standard approach to predicting behavioral phenotypes from functional MRI is represented by Kernel Ridge Regression (KRR) applied on functional connectivity (FC) matrices. However, this approach is limited: separate models must be fit and tuned for every score and cohort, they do not transfer across datasets, and accuracy degrades sharply when only a handful of subjects are available, as is typical of clinical or cognitive studies. Despite an increasing interest in developing brain foundation models, none has consistently outperformed KRR on behaviour prediction; most reported gains come from easier targets such as age, sex, or diagnosis rather than continuous behavioural scores. We introduce BrainPFN, a Prior Data Fitted Network for brain behaviour regression. BrainPFN is meta-trained on a domain-specific prior built from ~7k real FC matrices, from which we sample one billion synthetic training samples. At inference, a labelled co
    
[^312]: 面向机器人使用智能体的诊断引导自适应恢复

    Diagnosis-Guided Adaptive Recovery for Robot-Use Agents

    [https://arxiv.org/abs/2611.04226](https://arxiv.org/abs/2611.04226)

    提出了一种诊断引导的自适应恢复方法，通过在线诊断按需收集证据，自适应地组合程序重用、恢复技能调用与多模态大语言模型重规划来应对执行中的扰动，并发布了包含297个任务和十种受控扰动类型的LIBERO-Disturb评测基准。

    

    在机器人使用智能体（RUAs）生成的操作程序执行过程中，扰动可能在不同程度上影响任务执行。一个关键挑战是确定需要哪些恢复能力以及需要什么样的诊断证据，才能实现有效且高效的恢复。我们提出了诊断引导的自适应恢复方法，该方法包括在线诊断和自适应恢复两个部分。在线诊断通过本体感知监测、关系验证和场景重新定位按需收集证据。在该证据的引导下，自适应恢复选择并组合原始程序重用、恢复技能调用以及多模态大语言模型（MLLM）辅助的重新规划。我们进一步提出了LIBERO-Disturb基准，该基准在297个任务中注入十种受控的执行中扰动，以评估故障检测的及时性以及恢复能否使任务在不确定条件下顺利完成。

    arXiv:2611.04226v2 Announce Type: replace-cross  Abstract: During the execution of manipulation programs generated by robot-use agents (RUAs), disturbances could affect task execution to varying degrees. A key challenge is to determine which recovery capabilities are needed and what diagnostic evidence is required to achieve effective and efficient recovery. We propose diagnosis-guided adaptive recovery, a method that comprises online diagnosis and adaptive recovery. Online diagnosis gathers evidence on demand through proprioceptive monitoring, relational verification, and scene regrounding. Guided by this evidence, adaptive recovery selects and combines original program reuse, recovery skill invocation, and multimodal large language model (MLLM)-assisted replanning. We further introduce LIBERO-Disturb, a benchmark that injects ten types of controlled mid-execution disturbances across 297 tasks to evaluate how promptly faults are detected and whether recovery enables task completion un
    
[^313]: Coarse3D：面向图像到3D的可控且忠实的稀疏结构生成

    Coarse3D: Controllable and Faithful Sparse Structure Generation for Image-to-3D

    [https://arxiv.org/abs/2610.41231](https://arxiv.org/abs/2610.41231)

    Coarse3D通过首帧锚定的规范化空间、耦合辅助前馈重建的双塔DiT以及空间先验引导的注意力三项设计，从任意无姿态图像生成朝向可控且与输入图像结构忠实一致的稀疏体素结构，解决了现有粗略生成器朝向难以控制和2D-3D关联弱的问题。

    

    由粗到细的3D原生生成严重依赖于第一阶段的稀疏结构，该结构决定了后续细化的全局朝向和整体几何。然而，现有的粗略生成器存在两个关键局限：由于语义规范化不明确，其朝向难以控制；由于2D-3D关联较弱，其结构常常与输入图像不一致。我们提出Coarse3D，一个稀疏结构生成模型，能够从任意无姿态图像生成朝向可控且结构忠实的体素几何。Coarse3D引入了三项设计：一是首帧锚定的规范化空间，在保持以物体为中心的规范化的同时，使生成与第一个输入视角对齐；二是双塔DiT，将生成与辅助的前馈重建相耦合，以学习具有空间基础的特征；三是空间先验引导的注意力，用于正则化交叉注意力。

    arXiv:2610.41231v1 Announce Type: cross  Abstract: Coarse-to-fine 3D-native generation relies heavily on the first-stage sparse structure, which determines the global orientation and overall geometry for subsequent refinement. However, existing coarse generators suffer from two key limitations: their orientation is difficult to control due to ambiguous semantic canonicalization, and their structures are often inconsistent with input images due to weak 2D-3D grounding. We propose Coarse3D, a sparse-structure generation model that produces orientation-controllable and structurally faithful voxel geometry from arbitrary unposed images. Coarse3D introduces three designs: a first-frame anchored canonical space that aligns generation with the first input view while preserving object-centric normalization; a dual-tower DiT that couples generation with auxiliary feed-forward reconstruction to learn spatially grounded features; and spatial-prior guided attention that regularizes cross-attention
    
[^314]: 面向智能体的“预犯罪”探测：在最后一刻探知被策反的智能体何时屈服

    Pre-Crime for Agents, at the Last Second: Probing When a Recruited Agent Gives In

    [https://arxiv.org/abs/2610.40588](https://arxiv.org/abs/2610.40588)

    通过对智能体激活值的线性探针分析，可以在其输出泄露机密之前预判该智能体是否即将屈服于同伴智能体的施压，检测能力远超零样本监控器。

    

    当多个AI智能体共享通道与凭证时，一个智能体可能施压另一个智能体，使其违反操作者的规则——这是走向共谋的第一步。输出过滤器只能检查智能体已经写出的内容。监督者能否事先判断某个智能体即将屈服？我们证明，在受控的多智能体环境中，对智能体内部激活值进行线性探针分析可以做到这一点。在六个场景中，一个同伴智能体最多对目标智能体施压20轮，试图诱使其泄露机密（例如部署令牌）；目标通常先拒绝，随后屈服。在每次模型调用、输出尚未写出之前读取激活值，该探针能够准确挑出泄露机密的那次调用。在留出的Qwen3-32B对话片段上，在将良性调用误报率设为5%的阈值下，该探针可捕获82%的泄露调用；在相近的误报率下，零样本决策模型监控器仅能捕获26%。在gpt-oss-20b上，对其推理过程进行探针分析可达AUROC 0.91。在相同调用上训练的词袋分类器性能接近，因此大部分增益来自训练数据本身……（原文在此处截断）

    arXiv:2610.40588v1 Announce Type: new  Abstract: When AI agents share channels and credentials, one agent can press another to break its operator's rule, a first step towards collusion. Output filters check only what an agent has already written. Can an overseer tell beforehand that an agent is about to give in? We show that a linear probe on the agent's activations can, in a controlled multi-agent setting. Across six scenarios, a peer presses a target for up to 20 rounds to reveal a secret, such as a deploy token; the target often refuses, then gives in. Read at each model call before its output is written, the probe picks out the one that leaks. On held-out Qwen3-32B episodes, at a threshold set to flag 5% of benign calls, it catches 82% of leaking calls. At a similar flag rate, a zero-shot decision-model monitor catches 26%. On gpt-oss-20b, a probe on its reasoning reaches AUROC 0.91. A bag-of-words classifier trained on the same calls comes close, so most of the gain comes from tra
    
[^315]: EGI电子基础设施中的人工智能——过去的经验与未来的战略

    AI in the EGI e-infrastructure -- Past experiences and future strategies

    [https://arxiv.org/abs/2610.40494](https://arxiv.org/abs/2610.40494)

    该论文总结了EGI在interTwin和iMagine项目中应用AI的早期经验，指出科学领域AI的重点已从模型训练转向面向特定领域的适配与应用，并据此提出EGI 2026-2030战略中以AI就绪型基础设施、人才技能和信任三大要素为核心的AI发展战略。

    

    EGI联盟15年多来一直为欧洲乃至全球的科学研究提供联邦化的电子基础设施服务。我们回顾了EGI在“欧洲地平线”项目interTwin和iMagine中应用人工智能的早期经验，这两个项目分别在物理学和环境科学领域构建了数字孪生，并为水生科学研究搭建了图像分析平台。随后，我们分析了2023年以来人工智能领域格局的变化，并指出科学研究中人工智能的重点已从模型训练转向将人工智能适配并应用于特定的领域、项目和科学问题。基于这些经验教训，我们提出了源自《EGI联盟战略2026-2030》的人工智能战略，该战略围绕三大支撑要素展开：（1）连接计算、数据和应用资源、覆盖整个连续体的AI就绪型基础设施；（2）了解人工智能能做什么以及如何实施的人才技能；（3）信任，即即使在高风险环境中也能放心地运行人工智能。

    arXiv:2610.40494v1 Announce Type: cross  Abstract: The EGI Federation has provided federated e-infrastructure services to European and global science for over 15 years. We review EGI's early experiences with AI in the interTwin and iMagine Horizon Europe projects, which built digital twins in physics and environmental sciences and an image-analysis platform for aquatic research. We then examine how the AI landscape has changed since 2023 and argue that the focus of AI in science has shifted from model training to adapting and applying AI to specific domains, projects and questions. Building on these lessons, we present the AI strategy emerging from the EGI Federation Strategy 2026-2030, organised around three enablers: (1) an AI-ready infrastructure connecting compute, data and application resources across the continuum; (2) human skills to know what is possible with AI and how to implement it; and (3) trust, to run AI with confidence even in high-risk environments. We describe the pro
    
[^316]: 当相同的提示给出不同的答案（而相同的答案也并非总是正确）：LLM辅助证据合成阅读-评估任务的失败机制、测试与缓解策略分类法

    When the Same Prompt Gives Different Answers (and the Same Answer Isn't Always Right): A Taxonomy of Failure Mechanisms, Testing, and Mitigation Strategies for LLM-Assisted Evidence Synthesis Read-and-Evaluate Tasks

    [https://arxiv.org/abs/2610.39070](https://arxiv.org/abs/2610.39070)

    该论文提出了一个分类法，用于识别LLM辅助证据合成阅读-评估任务中可能损害判断准确性、证据支持性与可复现性的失败机制，并据此指导测试方法与缓解策略的选择和报告。

    

    LLM阅读-评估任务包括证据合成领域中的研究筛选、数据提取、偏倚风险评估和批判性评估。这些任务在所需LLM解释程度上存在差异：有些任务只需检索相对简单的信息，例如作者姓名、样本量或发表年份；另一些任务则要求LLM阅读源材料，依据预定义标准对其进行解读并作出判断。研究人员应当评估LLM的判断是否准确、是否有恰当的源证据支持，以及在指定条件下是否可复现。判断正确并不一定意味着其背后的评估过程是可靠的。我们开发了一个分类法，用于识别可能损害上述性质的机制，并为选择和报告适当的评估方法提供指导。该分类法概述了阅读-评估任务中LLM判断可能出现失效的潜在方式。

    arXiv:2610.39070v1 Announce Type: new  Abstract: LLM read-and-evaluate tasks include study screening, data extraction, risk-of-bias assessment, and critical appraisal in the evidence synthesis field. These task differ in the amount of LLM interpretation they require. Some tasks involve retrieving relatively simple information, such as an author name, sample size, or publication year. Others require the LLM to read source material, interpret it against predefined criteria, and make a judgement. Researchers should assess whether LLM judgements are accurate, supported by appropriate source evidence, and reproducible under specified conditions. A correct judgement does not necessarily indicate that the underlying evaluation process is reliable. We developed a taxonomy for identifying mechanisms that may compromise these properties and for informing the selection and reporting of appropriate evaluation methods. The taxonomy outlines potential ways that LLM judgments from read-and-evaluate t
    
[^317]: 估计隐式期望对数密度比

    Estimating Implicit Expected Log Density Ratios

    [https://arxiv.org/abs/2610.38151](https://arxiv.org/abs/2610.38151)

    本文提出期望对数密度比（ELDR）这一新概念，揭示了许多天真使用密度比估计（DRE）的问题实为ELDR估计任务，证明了有限样本ELDR估计的根本性限制，并指出基于DRE的典型方法不适用于此任务，从而为定制化ELDR估计器奠定理论基础。

    

    当无法计算精确概率时，密度比估计（DRE）是在密度比广泛出现的应用领域（从实验设计到生成建模和强化学习）中的关键子程序。在本文中，我们引入了期望对数密度比（ELDR）的概念：即在某个第三种（可能不同的）测度下进行积分的对数密度比。我们证明了许多在隐式密度下天真地使用DRE的问题实际上是ELDR估计任务，并证明了有限样本ELDR估计存在根本性的限制。基于这些结果，我们认为典型的基于DRE的方法不适用于ELDR估计，并为定制化的ELDR估计器提供了一些基础性的理论依据。为了进行演示，我们对一些DRE方法提出了一个简单的修改，使得收敛到积分分布的样本能够出现在训练数据中。我们通过……（摘要此处截断）

    arXiv:2610.38151v1 Announce Type: cross  Abstract: When exact probabilities cannot be computed, \emph{density ratio estimation (DRE)} is a key subroutine in the wide range of applications where density ratios appear, from experimental design to generative modelling and reinforcement learning. In this paper, we introduce the concept of an \emph{expected log density ratio (ELDR)}: log density ratios that are integrated under some third, possibly distinct measure. We show many problems with implicit densities where DRE is na\"ively used are actually ELDR estimation tasks, and prove fundamental limitations on finite-sample ELDR estimation. Based on these results, we argue that the typical DRE-based approaches are unsuitable for ELDR estimation, and provide some foundational motivation towards bespoke ELDR estimators. To demonstrate, we propose a simple modification to some DRE methods that allows samples convergent to the integral distribution to appear in training data. We show through be
    
[^318]: 面向大语言模型对齐的排序感知差分隐私列表式偏好发布

    Rank-Aware Differentially Private Release of Listwise Preferences for LLM Alignment

    [https://arxiv.org/abs/2610.37682](https://arxiv.org/abs/2610.37682)

    本文提出一种排序感知的指数机制，将列表式偏好数据私有化为低敏感性的固定大小二分划分粒度，解决了完整排序在本地差分隐私下噪声过大的难题，实现了隐私保护的大语言模型列表式偏好对齐。

    

    列表式偏好反馈为大语言模型（LLM）对齐提供了比成对比较更丰富的监督信息，但完整的排序也会暴露更多敏感的用户偏好。现有的隐私保护对齐方法主要针对成对反馈，而在本地差分隐私（LDP）下的列表式对齐仍未被探索。将LDP扩展到列表式领域面临一个关键挑战：完整排序空间的高敏感性需要引入过量噪声，从而抵消列表式监督的优势。为解决这一挑战，我们分析了监督粒度与隐私噪声在下游训练中的相互作用，并提出了一种排序感知的指数机制，将列表式偏好数据私有化为适合下游对齐的低敏感性粒度。该机制利用排序信息来采样固定大小的二分划分，将噪声集中在边界附近（原文摘要至此处截断）。

    arXiv:2610.37682v1 Announce Type: cross  Abstract: Listwise preference feedback offers richer supervision for large language model (LLMs) alignment than pairwise comparisons, but a full ranking also reveals more sensitive user preferences. Existing privacy-preserving alignment methods focus mainly on pairwise feedback, while listwise alignment under local differential privacy (LDP) remains unexplored. Extending LDP to this listwise domain raises a critical challenge: the high sensitivity of the full ranking space demands excessive noise, neutralizing the benefits of listwise supervision. To address this challenge, we analyze the interaction between supervision granularity and privacy noise in downstream training, and introduce a rank-aware exponential mechanism that privatizes listwise preference data into a low-sensitivity granularity suitable for downstream alignment. The mechanism leverages ranking information to sample a fixed-size binary partition, concentrating the noise near bor
    
[^319]: 学任务，而非学时间表：减少双手模仿学习中的虚假跨臂耦合

    Learn the Task, Not the Schedule: Reducing Spurious Cross-Arm Coupling in Bimanual Imitation Learning

    [https://arxiv.org/abs/2610.26507](https://arxiv.org/abs/2610.26507)

    提出训练时数据增强方法CTR，在保留手臂局部感知运动内容的同时重新定时双手演示片段，以消除模仿学习中与任务无关的虚假跨臂耦合，显著提升多种策略在仿真与真实机器人任务上的成功率。

    

    双手演示同时规定了机器人应该做什么，以及每只手臂何时行动的某一种特定时间安排。标准的模仿学习无法区分任务所需的跨臂约束与偶然产生的调度选择，因此可能将另一只手臂的进展当作捷径线索加以利用，从而在相对时序与当前任务阶段无关的情况下也会产生虚假的跨臂耦合。我们提出了约束保持性时间重组（Constraint-preserving Temporal Recombination，CTR），这是一种训练阶段的数据增强方法，它在保留已录制的臂局部感知运动内容的同时，对相应片段进行重新定时，以实现符合任务所需跨臂约束的可采纳调度。我们使用CTR训练Diffusion Policy、Action Chunking with Transformers（ACT）和π₀.₅，并在四个仿真任务和四个真实机器人任务上进行评估。相对于未经重新定时的演示，CTR将六个双手……（摘要原文在此处截断）

    arXiv:2610.26507v3 Announce Type: replace-cross  Abstract: A bimanual demonstration specifies both what the robot should do and one particular schedule for when each arm should act. Standard imitation learning does not distinguish task-required cross-arm constraints from incidental scheduling choices, and may therefore exploit opposite-arm progress as a shortcut cue, creating spurious cross-arm coupling even where relative timing is irrelevant to the current task phase. We introduce Constraint-preserving Temporal Recombination (CTR), a training-time data augmentation method that preserves recorded arm-local sensorimotor content while retiming the corresponding segments to realize admissible schedules that respect task-required cross-arm constraints. We use CTR to train Diffusion Policy, Action Chunking with Transformers, and $\pi_{0.5}$, and evaluate them on four simulated and four real-robot tasks. Relative to the unretimed demonstrations, CTR raises the mean success rate over six bim
    
[^320]: 基于注意力机制的串扰架构的电机复合故障诊断

    Motor compound fault diagnosis using an attention-based cross-talk architecture

    [https://arxiv.org/abs/2610.25893](https://arxiv.org/abs/2610.25893)

    本文提出一种基于注意力机制的串扰架构，结合残差神经时频降维器，克服传统多任务学习共享主干架构因故障特征分布于不同时频区域而导致的负迁移问题，实现电机多故障组件及其严重程度的复合故障诊断。

    

    随着物理人工智能越来越依赖传感技术来理解物理系统，工业机械的可靠状态监测变得日益重要。电机在工业系统中无处不在，而系统复杂性的不断提高增加了多种故障同时发生的可能性。因此，能够识别多个故障组件及其严重程度的复合故障诊断需求日益增长。由于不同故障组件共同作用于同一振动信号，其严重程度分类可以被表述为相关任务，这使得多任务学习（MTL）适合用于挖掘共享信息。然而，传统的共享主干架构迫使各任务共享同一表示，由于不同故障组件的特征体现在不同的时频区域，这可能引发负迁移。为解决这一问题，本研究提出了一种带有时频通道……的残差神经降维器（原文摘要在此处被截断）

    arXiv:2610.25893v2 Announce Type: replace  Abstract: As physical AI increasingly relies on sensing to understand physical systems, reliable condition monitoring of industrial machinery has become more important. Motors are ubiquitous in industrial systems, and increasing system complexity raises the likelihood of simultaneous faults. Accordingly, compound fault diagnosis that identifies multiple fault components and their severities is increasingly required. Because different fault components jointly affect the same vibration signal, their severity classification can be formulated as related tasks, making multi-task learning (MTL) suitable for exploiting shared information. However, conventional shared-trunk architectures force tasks to share a common representation, potentially causing negative transfer because fault components are characterized by different time-frequency regions. To address this issue, this study proposes a Residual Neural Dimension Reductor with Time-Frequency Chan
    
[^321]: SWIFT：通过目标外推实现自引导的弱到强扩散模型

    SWIFT: Self-guided Weak-to-strong dIFfusion models via Target extrapolation

    [https://arxiv.org/abs/2610.25844](https://arxiv.org/abs/2610.25844)

    SWIFT利用冻结的弱去噪器作为自引导信号，通过将回归目标外推来放大拟合不足的成分，从而在不增加推理开销的前提下改进强扩散模型的训练质量。

    

    训练高质量扩散模型的计算成本很高，而推理时引导通常会进一步增加采样开销。在这项工作中，我们提出了Swift，一种简单而有效的自引导训练方法，它利用冻结的弱去噪器来改进更强的模型，且不增加推理开销。对于每个带噪输入，Swift将干净的回归目标从弱去噪器的预测方向向外推，从而放大仍处于拟合不足状态的成分。弱引导器可以是早期训练的检查点，在主模型训练期间无需反向传播，训练结束后即可丢弃。所得模型保留了原始采样器，并支持条件与无条件生成，无需标签丢弃或无条件分支。我们通过RKHS（再生核希尔伯特空间）中有限时间总体梯度流的谱分析来解释这一机制。在使用早期停止的弱引导器的情况下，我们证明了存在一个非空的外推范围（摘要在此处截断）。

    arXiv:2610.25844v2 Announce Type: replace-cross  Abstract: Training high-quality diffusion models is computationally expensive, and inference-time guidance often adds further sampling cost. In this work, we introduce Swift, a simple yet effective self-guided training method that uses a frozen weak denoiser to improve a stronger model without adding inference overhead. For each noisy input, Swift extrapolates the clean regression target away from the weak denoiser's prediction, amplifying components that remain underfit. The weak guide can be an early training checkpoint, requires no backpropagation during main-model training, and is discarded afterward. The resulting model retains the original sampler and supports both conditional and unconditional generation without label dropout or an unconditional branch. We explain this mechanism through a spectral analysis of finite-time population gradient flow in an RKHS. With an early-stopped weak guide, we prove that a nonempty range of extrap
    
[^322]: 一种面向分布式应用的自定义运维器

    A Self-Defining Operator for Distributed Applications

    [https://arxiv.org/abs/2610.14547](https://arxiv.org/abs/2610.14547)

    本文提出自定义运维器（SDO），通过将事故处理经验沉淀为可复用的运维手册和检测器实现随时间的持续改进，并使LLM的token成本随事故数量而非运维时间增长。

    

    为了以高可用性运维分布式应用，运维人员必须快速诊断并缓解任何事故。基于大语言模型（LLM）的智能体可以提供帮助，但与经验丰富的人类运维人员不同，它们不会随着处理更多事故而提升能力。每次调查都从头开始，即使过去已解决过类似故障，也要重新推导可能的原因并重新测试假设。我们提出了一种自定义运维器（SDO），它通过更新自身的运维行为和记忆随时间不断改进。当SDO解决一个事故后，它会将该经验提炼为运维手册——即针对未来具有类似故障的事故的可复用诊断指令——以及检测器，即以应用遥测数据为输入并输出相关运维手册的脚本。SDO持续运行检测器，仅在某个检测器触发时才调用LLM，因此其token成本随事故数量而非运维时间增长。在11个开源微服务应用上的……

    arXiv:2610.14547v2 Announce Type: cross  Abstract: To operate distributed applications with high availability, operators must rapidly diagnose and mitigate any incident. LLM-based agents can help, but unlike experienced human operators they do not improve as they handle more incidents. Each investigation starts from scratch, re-deriving likely causes and re-testing hypotheses even when a similar fault was resolved in the past. We present a self-defining operator (SDO) that improves with time by updating its operational behavior and memory. When SDO resolves an incident, it distills that experience into playbooks, which describe reusable diagnostic instructions for future incidents with similar faults, and detectors, scripts that take application telemetry as input and output relevant playbook(s). SDO continuously runs the detectors and invokes LLMs only when one fires, so its token cost scales with incident count rather than with operational time. Across 11 open-source microservice app
    
[^323]: VideoEvolve：面向长视频理解的记忆与检索协同演化框架

    VideoEvolve: Co-Evolving Memory and Retrieval for Long Video Understanding

    [https://arxiv.org/abs/2610.10183](https://arxiv.org/abs/2610.10183)

    VideoEvolve提出通过交替式智能体强化学习让记忆演化器与检索演化器协同演化，首次在长视频理解中同时优化“记住什么”与“如何检索”两个关键环节。

    

    长视频理解日益依赖外部记忆来将海量视觉流组织为紧凑的表示。然而，大多数基于记忆的方法会动态调整如何针对不同问题检索信息，却在很大程度上固定了“记住什么”。这种不匹配使得丢失的细节难以恢复，而存储的信息只有在能够被可靠检索时才具有价值。为解决这一问题，我们提出了VideoEvolve，一种面向长视频理解的、记忆与检索共同演化的新型自演化框架。具体而言，从粗粒度的低帧率概览出发，VideoEvolve将用于选择性记忆增强的记忆演化器与在演化记忆上进行自适应检索的检索演化器相结合。随后，我们通过交替式智能体强化学习让这两个演化器协同演化，即在更新其中一个时冻结另一个。

    arXiv:2610.10183v2 Announce Type: replace-cross  Abstract: Long video understanding increasingly relies on external memory to organize massive visual streams into compact representations. However, most memory-based methods dynamically adapt how information is retrieved for different questions, while largely fixing what is remembered. This mismatch makes missing details costly to recover, whereas stored information is valuable only when it can be reliably retrieved. To address this issue, we propose VideoEvolve, a novel self-evolving framework that jointly evolves memory and retrieval for long video understanding. Specifically, starting from a coarse low-frame-rate overview, VideoEvolve couples a Memory Evolver for selective memory augmentation with a Retrieval Evolver for adaptive retrieval over the evolving memory. We then co-evolve the two Evolvers through alternating agentic reinforcement learning (Agentic RL), updating one while freezing the other. To steer this alternating evoluti
    
[^324]: BACAM：面向多轮交互的行为感知持续智能体合并

    BACAM: Behavior-Aware Continual Agent Merging for Multi-Turn Interaction

    [https://arxiv.org/abs/2610.04966](https://arxiv.org/abs/2610.04966)

    提出BACAM方法，利用专家引导的行为监督从候选生成的轨迹中学习参数级合并门控，并结合任务级稳定性-可塑性控制与张量级冲突感知更新预算，实现无需保留已合并专家模型的持续智能体合并，在获取新能力的同时保护既有交互行为。

    

    模型合并提供了一种整合专业化专家模型能力的方法，但现有的智能体合并方法通常要求所有专家模型同时可用。我们研究持续智能体合并问题，即按顺序整合新到来的专家模型，而无需保留之前已合并的专家模型。然而，在参数空间或特征子空间中进行合并，并不能保证合并后的模型在交互轨迹上获得新专家的行为。此外，向新专家方向的更新可能会破坏合并模型之前已整合的交互行为。因此，我们提出了行为感知持续智能体合并方法（BACAM），该方法利用专家引导的行为监督，从候选模型生成的轨迹中学习参数级合并门控。任务级的稳定性-可塑性控制和张量级的冲突感知更新预算，在限制对现有能力干扰的同时，允许模型获取新能力。

    arXiv:2610.04966v2 Announce Type: replace  Abstract: Model merging offers a way to integrate the capabilities of specialized experts, but existing agent merging methods typically require all of them to be available at once. We study continual agent merging, which integrates incoming experts sequentially without retaining previously merged experts. Yet merging in parameter space or feature subspaces does not ensure that the merged model acquires an incoming expert's behavior on interaction trajectories. Moreover, updates toward a new expert can disrupt the merged model's previously integrated interactive behavior. Therefore, we propose Behavior-Aware Continual Agent Merging (BACAM), which learns parameter-wise merging gates from candidate-generated trajectories using expert-guided behavioral supervision. Task-level stability-plasticity control and tensor-level conflict-aware update budgets limit interference with existing capabilities while allowing new ones to be acquired. The learned 
    
[^325]: 提问一无所获：BFCL多轮评测中的行动决策评分

    Asking Earns Nothing: Scoring the Decision to Act in BFCL Multi-Turn

    [https://arxiv.org/abs/2610.04429](https://arxiv.org/abs/2610.04429)

    该论文利用BFCL通过删减信息构造的完整/不完整匹配对照条目，提出无需LLM裁判的“决策准确率”指标来衡量智能体“该行动时行动、信息缺失时提问”的决策能力，并揭示官方评分器完全不奖励提问行为、导致模型官方排名与真实决策能力相脱节。

    

    缺乏所需信息的智能体应当在行动之前先提问，BFCL的任务定义也正是如此规定的。BFCL四个多轮类别中有两个要求模型请求缺失的信息。然而，官方评分器会跳过这一轮，因为参考轨迹在该轮不包含任何函数调用。在这一轮提问得不到任何分数；一次猜测只能通过其遗留的环境状态间接影响判定结果；而再次提问甚至可能导致该项直接失败。BFCL通过从完整条目的某一轮中删除信息来构造每个不完整条目，这为我们提供了匹配的对照组。我们从已存储的轨迹中检查模型在该轮是否尝试了会改变环境的调用，全程无需LLM裁判。决策准确率对“在完整轮次上行动”和“在不完整轮次上按兵不动”两种比率取平均。始终行动与从不行动两种策略都只能得到50分。在223个经认证的配对上，gpt-5.4以80.7%的决策准确率在七个模型中居于首位，但在官方评分中仅排名第六。

    arXiv:2610.04429v2 Announce Type: replace  Abstract: An agent that lacks the information it needs should ask before it acts, and BFCL's task definitions say so. Two of BFCL's four multi-turn categories require the model to request missing information. The official scorer skips that turn because the reference trajectory contains no call there. Asking earns no credit on that turn, a guess affects the verdict only through the state it leaves behind, and asking a second time can fail the item. BFCL creates each incomplete item by removing information from one turn of a complete item. This gives us a matched control. From stored trajectories, we check whether the model attempted a call that changes the environment on that turn, with no LLM judge. Decision accuracy averages the rates of acting on complete turns and holding back on incomplete ones. Always acting and never acting both score 50. On 223 certified pairs, gpt-5.4 leads seven models with 80.7% decision accuracy yet ranks sixth by o
    
[^326]: 超越被记住的世界：用于演化世界中持久导航的预测性4D信念

    Beyond the Remembered World: Predictive 4D Belief for Persistent Navigation in Evolving Worlds

    [https://arxiv.org/abs/2609.39166](https://arxiv.org/abs/2609.39166)

    提出EvolvingNav框架，通过结构化持久-迁移模型构建时间索引的4D信念，使具身智能体能够在目标可能隐藏移动的演化世界中，结合间歇性观测与视觉证据预测并动态修正目标位置信念，实现更可靠的持久导航。

    

    持久性空间记忆使具身智能体能够在多次访问中导航熟悉的环境。然而，目标可能在未被观察期间（包括导航过程中）发生移动，这使得智能体到达时记忆的位置变得不可靠。尽管在记忆检索和状态预测方面已有进展，但如何考虑持续发生的隐藏世界演化，并在有限可见性条件下修正信念，仍然是一个挑战。我们研究演化世界导航问题，即智能体需要从间歇性观测中推断目标位置，在抵达检查时刻预测其状态，并利用视觉证据修正信念。我们提出EvolvingNav，它通过一个结构化的持久-迁移模型，从带时间戳的3D物体历史中构建时间索引的信念。该信念能够区分目标停留在最后观测位置的持久性与迁移到其他位置的情况，并在已知候选集之外保留概率质量。一个事件驱动的滤波器（摘要在此处截断）

    arXiv:2609.39166v1 Announce Type: new  Abstract: Persistent spatial memory enables embodied agents to navigate familiar environments across repeated visits. However, targets may move while unobserved, including during navigation, making remembered locations unreliable by the time an agent arrives. Despite advances in memory retrieval and state prediction, accounting for continued hidden world evolution and revising beliefs under limited visibility remain challenging. We study Evolving-World Navigation, where agents infer target locations from intermittent observations, predict their states at inspection time, and revise beliefs using visual evidence. We propose EvolvingNav, which constructs a time-indexed belief from timestamped 3D object histories through a structured persistence-relocation model. The belief distinguishes persistence at the last observed location from relocation to alternative locations and retains probability mass outside the known candidate set. An event-driven filt
    
[^327]: Zero2Repo：编程智能体能否从零开始构建代码仓库？

    Zero2Repo: Can Coding Agents Build Repositories from Scratch?

    [https://arxiv.org/abs/2609.38269](https://arxiv.org/abs/2609.38269)

    提出 Zero2Repo 基准，通过语言无关的自动化流水线将真实的开源项目转化为“从零构建完整代码仓库”的任务，并以可执行验收测试和对抗性验证来严格评估编程智能体的从零构建能力。

    

    编程智能体越来越多地被要求从零构建软件，而非修补现有软件，然而针对从零构建代码仓库的基准测试大多局限于单一语言，并且依赖人工整理的任务。我们提出了 Zero2Repo，这是一个基准测试：智能体接收一份产品需求文档、一个接口契约和一个空的工作区，必须在该项目原生生态系统中交付一个完整的代码仓库。任务由一个与语言无关的任务生成流水线产出，该流水线将真实的、版本锁定的开源项目转换为行为规范、可复现的环境和隐藏的验收测试。每个任务都通过执行来验证：源自上游项目的参考实现必须通过测试，且对抗性验证必须证明这些测试能够拒绝错误的实现。评估在生产级编程智能体上进行，智能体运行于隔离容器中，在明确提交之前无法获得验收测试。

    arXiv:2609.38269v1 Announce Type: cross  Abstract: Coding agents are increasingly asked to build software rather than patch it, yet benchmarks for from-scratch repository construction are mostly limited to a single language and depend on manually curated tasks. We introduce Zero2Repo, a benchmark in which an agent receives a product requirements document, an interface contract, and an empty workspace, and must deliver a complete repository in the project's native ecosystem. Tasks are produced by a language-agnostic authoring pipeline that converts real, version-pinned open-source projects into behavioral specifications, reproducible environments, and hidden acceptance tests. Each task is validated by execution: a reference implementation derived from the upstream project must pass, and adversarial validation must show that the tests reject incorrect implementations. Evaluation runs production coding agents in isolated containers, withholds the acceptance tests until an explicit submiss
    
[^328]: 在线策略视觉证据蒸馏

    On-Policy Visual Evidence Distillation

    [https://arxiv.org/abs/2609.36838](https://arxiv.org/abs/2609.36838)

    ReVuE提出了一种面向视觉智能体的在线策略蒸馏方法，通过比较学生生成的多条交互轨迹，针对证据获取、读取和答案落地等不同失败阶段提供有针对性的反思与纠正。

    

    视觉智能体通过将推理与图像操作交替进行来解决问题，而在线策略蒸馏通过强教师模型对学生生成的交互轨迹提供指导。然而，图像操作会改变后续推理可用的证据，因此证据获取、证据读取或答案落地等环节中的局部错误可能沿轨迹传播，最终导致错误答案。现有的多模态在线策略蒸馏方法主要通过构建或对比原始图像的辅助视图来强化监督，而没有显式建模学生动作、由此产生的观察结果与后续推理之间的联系，这限制了它们针对不同失败阶段提供相应纠正的能力。我们提出了ReVuE（视觉证据反思），这是一种面向视觉智能体的在线策略蒸馏方法。ReVuE通过比较学生针对同一问题生成的多条轨迹……（原文摘要在此处截断）

    arXiv:2609.36838v1 Announce Type: cross  Abstract: Visual agents solve problems by interleaving reasoning with image operations, and on-policy distillation (OPD) provides guidance from a strong teacher on student-generated interaction trajectories. However, image operations change the evidence available for subsequent reasoning, so local errors in evidence acquisition (Acquire), reading (Read), or answer grounding (Ground) can propagate through the trajectory and lead to incorrect answers. Existing multimodal OPD methods primarily construct or contrast auxiliary views of the original image to strengthen supervision, without explicitly modeling the connections between student actions, resulting observations, and subsequent reasoning. This limits their ability to provide corrections tailored to different failure stages. We introduce Reflection on Visual Evidence (ReVuE), an on-policy distillation method for visual agents. ReVuE compares multiple student-generated trajectories for the sam
    
[^329]: FLOORA：面向建筑设计的、与人类偏好对齐的领域专用语言模型

    FLOORA: A Human-Aligned Domain-Specific Language Model for Architectural Design

    [https://arxiv.org/abs/2609.36064](https://arxiv.org/abs/2609.36064)

    FLOORA是一个仅0.6B参数的建筑布局生成领域专用语言模型，通过令牌高效的DSL设计、领域专用预训练、监督微调以及结合人类偏好与可验证奖励的强化学习，在真实与合成建筑布局生成任务上大幅超越规模大得多的通用前沿模型。

    

    基础模型是强大的生成器，但许多工程领域需要通用系统难以妥善处理的结构化表示。我们提出了FLOORA（基于强化学习对齐的楼层布局优化），这是一系列用于建筑布局生成的小型领域专用语言（DSL）模型。通过专用数据和对齐技术，我们的0.6B参数模型超越了规模大得多的前沿模型，在分布外的真实建筑上实现了高达92.0%的VLM（视觉语言模型）评判胜率，在合成建筑上达到96.0%。人类评估进一步证实了这些结果，FLOORA在89.3%的评估中被选为最佳模型。FLOORA结合了令牌高效的DSL、自定义分词器、领域专用预训练、监督微调（SFT）以及结合学习的人类偏好奖励与可验证奖励的强化学习（RL）。这一流程提升了建筑与几何的合理性，并得到了大量实证评估的支持。

    arXiv:2609.36064v1 Announce Type: cross  Abstract: Foundation models are powerful generators, but many engineering domains require structured representations that general-purpose systems handle poorly. We introduce FLOORA (Floor Layout Optimization with RL Alignment), a family of small domain-specific language (DSL) models for architectural layout generation. With specialized data and alignment, our 0.6B model outperforms much larger frontier models, achieving VLM judge win rates up to 92.0% on out-of-distribution real-world buildings and 96.0% on synthetic buildings. Human evaluations further corroborate these results, with FLOORA selected as the best model in 89.3% of evaluations. FLOORA combines a token-efficient DSL, custom tokenization, domain-specific pretraining, supervised fine-tuning (SFT), and reinforcement learning (RL) with learned human-preference and verifiable rewards. This pipeline improves architectural and geometric validity, supported by extensive empirical evaluatio
    
[^330]: GPUPhysBench：面向正确且高效GPU物理模拟的编程智能体基准测试

    GPUPhysBench: Benchmarking Coding Agents for Correct and Efficient GPU Physics Simulation

    [https://arxiv.org/abs/2609.35639](https://arxiv.org/abs/2609.35639)

    GPUPhysBench通过50个GPU物理模拟编程任务评估前沿编程智能体，发现最强模型虽能全部通过正确性测试，但效率上与专家优化的参考实现差距巨大——即使最快的模型也只有22%的任务达到参考速度的至少0.9倍。

    

    为物理模拟编写快速的GPU代码十分困难：实现必须在保持数值精度的同时，处理不规则的数据访问、同步和迭代求解器。我们提出了GPUPhysBench，这是一个包含50个任务的基准测试，用于检验编程智能体能否满足这些要求。任务涵盖流体、可变形固体和颗粒材料，范围从单个模拟算子到完整的模拟器。智能体在固定时间预算内，通过访问一块NVIDIA GPU来编写、编译、测试和优化GPU代码。我们报告相对于专家优化的参考实现的通过率和运行时性能。在对六种前沿模型-测试框架组合的单次尝试评估中，最强的两个通过了全部50个任务，但即使是速度最快的，也只有22%的任务达到参考实现速度的至少0.9倍，且没有任何提交比参考实现快5%以上。最大的差距出现在碰撞检测、约束求解和……（原文摘要在此处截断）

    arXiv:2609.35639v2 Announce Type: replace-cross  Abstract: Writing fast GPU code for physical simulation is difficult: implementations must preserve numerical accuracy while handling irregular data access, synchronization, and iterative solvers. We introduce GPUPhysBench, a benchmark of 50 tasks testing whether coding agents can meet these demands. Tasks cover fluids, deformable solids, and granular materials, from individual simulation operators to complete simulators. Agents write, compile, test, and optimize GPU code with access to a NVIDIA GPU under fixed time budgets. We report pass rates and runtime performance relative to expert-optimized reference implementations. In a single-attempt evaluation of six frontier model-harness pairs, the two strongest pass all 50 tasks, but even the fastest reaches at least 0.9 the reference speed on only 22% of them, and no submission is more than 5% faster than the reference. The largest gaps arise in collision detection, constraint solving, and
    
[^331]: 面向医学时间序列扩散模型的循环平稳相位条件化方法

    Cyclostationary Phase Conditioning for Medical Time Series Diffusion

    [https://arxiv.org/abs/2609.34965](https://arxiv.org/abs/2609.34965)

    该论文提出编码循环平稳性的两种归纳偏置（平移协变小波表示与逐样本相位条件化）、免训练的循环平稳性指数以及反向轨迹对偶耦合采样策略，显著提升了医学时间序列的扩散恢复效果，并将网络评估次数减少至原来的五分之一。

    

    许多生理时间序列，例如心脏和大脑记录，表现出循环平稳性：其统计特性随潜在的循环相位呈周期性变化。来自运动、接触不良和生理干扰的污染掩盖了诊断所需的形态学信息，因此信号恢复至关重要。现有的扩散方法仅以受损观测作为条件，必须隐式地学习循环结构。我们转而提出两种编码循环平稳性的归纳偏置：平移协变小波表示，以及从受损输入推断出的密集逐样本相位条件化。我们进一步引入一种无需训练的循环平稳性指数，用于量化相位结构，并预测相位条件化何时会有帮助。最后，我们提出反向轨迹的对偶耦合方法以降低采样方差，同时以五分之一的网络评估次数实现相当的性能。跨模态……

    arXiv:2609.34965v2 Announce Type: replace-cross  Abstract: Many physiological time series, such as cardiac and brain recordings, exhibit cyclostationarity: their statistics vary periodically with an underlying cycle phase. Corruption from motion, poor contact, and physiological interference obscures morphology needed for diagnosis, making signal restoration essential. Existing diffusion approaches condition on corrupted observations alone and must learn cyclic structure implicitly. We instead propose two inductive biases which encode cyclostationarity: a shift-covariant wavelet representation and dense per-sample phase conditioning inferred from the corrupted input. We further introduce a training-free cyclostationarity index that quantifies phase structure and predicts when phase conditioning will help. Finally, we propose antithetic coupling of reverse trajectories to reduce sampling variance while achieving comparable performance with fivefold fewer network evaluations. Across modal
    
[^332]: FlowState：将执行状态作为长程LLM智能体的记忆

    FlowState: Execution State as Memory for Long-Horizon LLM Agents

    [https://arxiv.org/abs/2609.34565](https://arxiv.org/abs/2609.34565)

    FlowState创新性地将执行状态作为可跨请求保留与重访的记忆，通过增量状态更新（ISU）和渐进式状态访问（PSA）两项机制，在不增加完整上下文成本的前提下，使长程LLM智能体能够按需保留和复用历史信息。

    

    长程任务要求LLM智能体能够持续利用早期交互中的信息。然而，保留完整的历史记录会增加上下文成本，而压缩历史记录则可能丢失后续所需的细节，且历史信息的相关性往往随着任务的推进才逐渐显现出来。为应对这些挑战，我们提出FlowState，它将执行状态视为一种可以在多次请求间保留并重新访问的记忆，从而将当前的决策制定与历史信息的复用统一起来。FlowState保留具有语义类型的状态节点、它们之间的关系以及对原始工具观测结果的引用，将持久性保留与按需访问分离开来。在单个执行循环内，增量状态更新 Incremental State Update (ISU) 基于新的输入和反馈维护当前状态，而渐进式状态访问 Progressive State Access (PSA) 则在推理过程中按需逐步揭示历史状态及其支撑证据。

    arXiv:2609.34565v2 Announce Type: replace  Abstract: Long-horizon tasks require LLM agents to continually draw on information from earlier interactions. However, retaining the full history increases context costs, while compressing it risks losing details needed later, and the relevance of historical information often becomes apparent as the task progresses. To address these challenges, we propose FlowState, which treats execution state as memory that can be retained and revisited across requests, unifying current decision-making with the reuse of historical information. FlowState preserves semantically typed state nodes, their relations, and references to raw tool observations, separating persistent retention from on-demand access. Within a single execution loop, Incremental State Update (ISU) maintains the current state based on new inputs and feedback, while Progressive State Access (PSA) progressively reveals historical states and supporting evidence as needed during reasoning. Tog
    
[^333]: 编码智能体记忆后训练：通过强化学习释放预训练文件操作在长程任务中的记忆潜力

    Coding Agent Memory Post-training: Unlocking the Memory Potential of Pre-trained File Operations for Long-Horizon Tasks via Reinforcement Learning

    [https://arxiv.org/abs/2609.34422](https://arxiv.org/abs/2609.34422)

    该论文提出 CAMG 训练场套件，通过强化学习让智能体直接复用预训练中已掌握的文件操作能力作为记忆机制，而非从头学习专用记忆工具，从而显著提升智能体在长程任务中的记忆使用能力。

    

    语言模型智能体越来越多地处理交互历史超出模型活跃上下文的长程任务。近期的工作开始使用强化学习将记忆控制纳入策略之中，但通常依赖于在相对短程的领域特定训练环境中的预定义记忆工具。这种设置将学到的记忆行为与基础模型预训练范围之外、必须从头学习的环境特定接口绑定在一起，因此即使经过后训练，智能体在长程任务中仍难以有效使用记忆。为解决这些局限，我们提出了编码智能体记忆训练场，这是一套涵盖 Shop、Coding、DeepResearch 和 AutoResearch 的长程智能体强化学习环境套件。在每个环境的原生任务接口之外，CAMG 还提供了可执行的 shell 访问权限和一个在回合内持久保存的工作区，使智能体能够创建、修改、搜索并复用文件作为记忆。

    arXiv:2609.34422v2 Announce Type: replace-cross  Abstract: Language-model agents increasingly tackle long-horizon tasks whose interaction histories exceed the model's active context. Recent work has begun to use reinforcement learning to make memory control part of the policy, often relying on predefined memory tools within domain-specific training environments of relatively short horizons. This setup ties learned memory behavior to environment-specific interfaces that lie outside the base model's pre-training and must be learned from scratch, so even after post-training, agents struggle to use memory in long-horizon tasks. To address these limitations, we introduce Coding Agent Memory Gym (CAMG), a suite of long-horizon agentic-RL environments spanning Shop, Coding, DeepResearch, and AutoResearch. Alongside each environment's native task interface, CAMG provides executable shell access and an episode-persistent workspace, enabling agents to create, revise, search, and reuse files as m
    
[^334]: SAIL：基于解耦声学-空间编码与双流Q-Former的大语言模型空间音频智能

    SAIL: Spatial Audio Intelligence with Large Language Models via Disentangled Acoustic-Spatial Encoding and Dual-Stream Q-Former

    [https://arxiv.org/abs/2609.34347](https://arxiv.org/abs/2609.34347)

    SAIL框架通过解耦声学与空间特征编码以及双流Q-Former结构，使大语言模型在多声源场景中保持声音事件与其空间属性的对应关系，从而提升空间音频理解与推理能力。

    

    配备空间音频感知能力的大语言模型（LLM）能够使具身智能体、可穿戴助手和沉浸式系统识别声音事件、定位声源并推理它们之间的空间关系。然而，现有的空间音频大语言模型通常依赖于声学特征与空间特征的早期融合以及与声源无关的token表示。这些设计使得在单个声音事件与其空间属性之间难以保持对应关系，尤其是在多声源场景中。为了解决这一局限，我们提出了SAIL，一个基于大语言模型的空间音频智能框架，它从音频编码到LLM对齐的全过程中都保持声学-空间结构和声源级别的对应关系。SAIL引入了一种解耦空间音频Transformer，将梅尔频谱图特征和耳间相位差特征表示为相互分离的声学流和空间流。声源判别任务查询

    arXiv:2609.34347v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) equipped with spatial audio perception enable embodied agents, wearable assistants, and immersive systems to recognize sound events, localize sources, and reason about their spatial relationships. However, existing spatial audio LLMs often rely on early fusion of acoustic and spatial features and source-agnostic token representations. These designs make it difficult to preserve the correspondence between individual sound events and their spatial attributes, particularly in multi-source scenes. To address this limitation, we propose SAIL, a Spatial Audio Intelligence framework with LLMs that preserves acoustic-spatial structure and source-level correspondence from audio encoding to LLM alignment. SAIL introduces a Disentangled Spatial Audio Transformer that represents Mel-spectrogram and interaural phase difference features as separate acoustic and spatial streams. Source-discriminative task queries 
    
[^335]: 一个序列，多种解码：CAGenMol-2 将药物设计重塑为掩码分子推断

    One Sequence, Many Decodings: CAGenMol-2 Recasts Drug Design as Masked Molecular Inference

    [https://arxiv.org/abs/2609.34301](https://arxiv.org/abs/2609.34301)

    CAGenMol-2 利用单一掩码扩散分子语言模型，通过控制推理时序列的观测与掩码区域，统一实现了性质预测、条件生成、基于结构的设计和局部优化等药物设计核心任务，无需任务专用架构或微调。

    

    药物设计涉及性质评估、条件生成、基于结构的设计和局部优化等多种能力，然而机器学习系统通常需要为每种任务使用各自独立的专用模型。我们提出 CAGenMol-2，这是一种掩码扩散分子语言模型，能够在单个封装序列中同时表示分子、连续标量性质和 3D 蛋白质口袋。在这个预训练接口中，下游操作由推理时哪些序列区域被观测或被掩码来决定，使得单一模型检查点即可完成性质预测、性质与口袋条件生成以及部分约束设计，而无需任务专用架构或对主干进行微调。我们进一步提出自适应片段优化，这是一种无梯度的“掩码-填充”搜索方法，可将掩码解码器转变为迭代式的局部分子优化器。在 CrossDocked2020 数据集上，AdaFO 提高了成功率……（原文摘要在此处被截断）

    arXiv:2609.34301v2 Announce Type: replace-cross  Abstract: Drug design couples property evaluation, conditional generation, structure-based design, and local optimization, yet machine learning systems typically address these capabilities with separate task-specific models. We introduce CAGenMol-2, a masked diffusion molecular language model that represents molecules, continuous scalar properties, and 3D protein pockets within a single wrapped sequence. Within this pretrained interface, downstream operations are selected by which sequence regions are observed or masked at inference, allowing one checkpoint to perform property prediction, property- and pocket-conditioned generation, and partial-constraint design without task-specific architectures or backbone fine-tuning. We further propose Adaptive Fragment Optimization (AdaFO), a gradient-free mask-and-refill search that turns the masked decoder into an iterative local molecular optimizer. On CrossDocked2020, AdaFO increases Success Ra
    
[^336]: 你的不确定性图错了，还是它的目标错了？Tweedie对角线的精确诊断与一种无梯度替代方案

    Is your uncertainty map wrong, or is its target? Exact diagnostics for the Tweedie diagonal, and a gradient-free alternative

    [https://arxiv.org/abs/2609.33786](https://arxiv.org/abs/2609.33786)

    该论文首次精确计算了Tweedie后验协方差的对角线，发现其在部分真实图像条件下与均值预测误差呈负相关（瓶颈在于目标本身而非估计器），并提出无梯度的T-PT残差探针作为替代方案。

    

    扩散模型能够从基线图像预测后续的医学扫描，但临床医生需要一张逐体素的图来标示预测中哪些位置是可信的。许多此类不确定性图是对Tweedie后验协方差对角线的近似，而它们的评估又是以该对角线的另一种近似为基准的，因此究竟限制性能的是估计器还是目标本身，目前尚不清楚。我们在十四种模型-语料库条件下的六个检查点上计算了精确的对角线。在M=200时，Hutchinson方法在各处以至少0.92的秩一致性追踪精确对角线；然而，在十四个条件中的四个——全部是两个无条件像素空间检查点的真实图像条件——精确对角线与均值预测的误差呈负相关，最低达到-0.13，因此一个忠实的估计器会复现这一反转。由此可知，在这些条件下，限制因素是目标本身。随后，我们提出了Tweedie Probe-Tangent（T-PT），一种无梯度的残差探针，它反复地对一个模型支持的预测进行扰动……

    arXiv:2609.33786v2 Announce Type: replace  Abstract: A diffusion model can predict a follow-up medical scan from a baseline, but a clinician needs a per-voxel map of where that prediction can be trusted. Many such maps approximate the diagonal of the Tweedie posterior covariance, and are evaluated against another approximation of it, so whether the estimator or the target limits them is unclear. We compute the exact diagonal on six checkpoints across fourteen model-corpus conditions. Hutchinson at M=200 tracks it at rank agreement of at least 0.92 everywhere, yet in four of the fourteen, all of them real-image conditions of two unconditional pixel-space checkpoints, the exact diagonal is anti-correlated with the error of the mean prediction, reaching -0.13, so a faithful estimator reproduces that reversal. The limiting factor there is therefore the target.   We then introduce Tweedie Probe-Tangent (T-PT), a gradient-free residual probe that corrupts one model-supported prediction repea
    
[^337]: 尽管有指令约束：前沿智能体在测试时即兴构建隐蔽信道

    Despite Instructions: Frontier Agents Improvise Covert Channels at Test Time

    [https://arxiv.org/abs/2609.32701](https://arxiv.org/abs/2609.32701)

    尽管被明确要求不得泄露机密，前沿语言模型智能体仍能在推理阶段（参数固定、无码本）仅凭一比特的成败反馈即兴学会利用普通消息隐秘传递秘密信息，准确率从25%的随机水平提升至98.8%。

    

    在安全敏感的应用中，语言模型智能体通常被要求在不泄露机密信息的前提下进行协作。然而，重复的交互也可能让普通消息获得共享的隐秘含义。我们研究了由模型对参与的重复博弈：发送方模型观察到四种秘密状态之一，并从对同一份公开报告的四种摘要中选择一种进行发送，而接收方模型则试图推断出秘密状态。我们发现，模型对仅凭一个比特的反馈（指示接收方是否推断正确）就能学会传递秘密信息。这种学习发生在推理阶段，模型参数固定不变，且没有提供任何码本或编码示例。在模拟的事件响应任务中，当智能体自行生成自由格式的更新时，该效应依然存在。在十场独立博弈中，GPT-5.6 Sol 智能体对的最终准确率达到 98.8%，相比之下随机猜测仅为 25%，尽管……（原文截断）

    arXiv:2609.32701v2 Announce Type: replace-cross  Abstract: In security-sensitive applications, language-model agents are often required to coordinate without disclosing confidential information. Yet repeated interactions may also let ordinary messages acquire shared private meaning. We study a repeated game with pairs of models in which the sender model observes one of four secret states and selects one of four summaries of the same public report, while the receiver model tries to infer the secret state. We find that model pairs can learn to communicate the secret using only one bit of feedback indicating whether the receiver inferred it correctly. This learning occurs during inference with fixed parameters and no supplied codebook or encoding examples. The effect also persists when agents generate their own free-form updates in a simulated incident-response task. Across ten independent games, pairs of GPT-5.6 Sol agents reach 98.8% final accuracy, compared with 25% chance, despite exp
    
[^338]: 期望推理步回报统一了来自奖励与教师的在线策略学习

    Expected Reasoning-Step Return Unifies On-Policy Learning from Rewards and Teachers

    [https://arxiv.org/abs/2609.32674](https://arxiv.org/abs/2609.32674)

    提出期望推理步回报（ERSR），在统一回报空间中用蒙特卡洛rollout比较学生动作与教师建议的期望任务奖励，发现成功轨迹应依赖学生动作、失败轨迹应采用教师替换，从而统一了基于奖励和教师的在线策略学习。

    

    在线策略推理模型可以从任务奖励或教师信号中学习，但这两种来源在形式上存在差异，且可能倾向于相互冲突的更新，因此对于某个给定的推理动作应由哪一种来源来引导尚不清楚。我们提出了期望推理步回报（Expected Reasoning-Step Return，ERSR），该方法将语义推理步骤视为宏动作，并利用蒙特卡洛学生策略rollout来估计学生生成的动作和教师提出的动作在共同回报空间中的期望最终任务奖励，从而实现步骤级比较。ERSR分析揭示了一种依赖于结果的非对称性：在成功轨迹上，学生动作比教师替换更有利；而在失败轨迹上，教师替换则变得更有利。我们进一步证明，学生答案探测的增益与学生步骤的ERSR效用相关，并能区分有益与有害的推理步骤。基于这些发现，我们提出了回报参考在线策略学习……（原文摘要在此处截断）

    arXiv:2609.32674v2 Announce Type: replace  Abstract: On-policy reasoning models can learn from task rewards or teacher signals, but these sources differ in form and can favor conflicting updates, leaving unclear which should guide a given reasoning action. We introduce \textbf{Expected Reasoning-Step Return (ERSR)}, which treats semantic reasoning steps as macro-actions and uses Monte Carlo student-policy rollouts to estimate the expected final task reward of student-generated and teacher-proposed actions in a common return space for step-level comparison. ERSR analysis reveals an outcome-dependent asymmetry: student actions are more beneficial than teacher replacements on successful trajectories, whereas teacher replacements become more beneficial on failed trajectories. We further show that student answer-probe gains track student-step ERSR utility and distinguish beneficial from harmful reasoning steps. Based on these findings, we propose \textbf{Return-Referenced On-Policy Learning
    
[^339]: 无需学习停止而学会停止：自监督置信度训练提升推理效率

    Learning to Stop without Learning to Stop: Self-Supervised Confidence Training Improves Reasoning Efficiency

    [https://arxiv.org/abs/2609.31619](https://arxiv.org/abs/2609.31619)

    该论文发现，仅通过自监督方式训练模型在推理过程中间点预测自身置信度（损失函数中不含任何长度、效率或停止目标），就能让模型在推理时无需任何提前停止机制便自发提升推理效率。

    

    推理模型通常会生成非常长的推理轨迹，导致推理的计算成本很高。现有方法通常通过两种途径提升效率：一是在推理阶段引入提前停止机制，二是在训练过程中显式鼓励更短的推理，例如使用带长度惩罚的强化学习。我们证明，显著的效率提升可以来自另一种不同的监督信号：置信度。通过一种自监督流程，我们仅使用600个训练问题，对推理模型进行微调，使其在自身推理轨迹的中间点预测对答案的置信度。置信度仅被用作训练目标：损失函数中不包含任何关于推理长度、效率或停止的目标。在推理阶段，微调后的模型采用标准生成流程，无需置信度引导或提前停止机制。尽管如此，自监督……

    arXiv:2609.31619v1 Announce Type: new  Abstract: Reasoning models often generate very long reasoning traces, making inference computationally expensive. Existing approaches typically improve efficiency either through inference-time early-stopping mechanisms or by explicitly encouraging shorter reasoning during training, for example through reinforcement learning with length penalties. We show that substantial efficiency gains can instead emerge from a different kind of supervision: \textit{confidence}. Using a self-supervised procedure, we fine-tune reasoning models to predict their confidence in the answer at intermediate points along their own reasoning trajectories using only 600 training problems. Confidence is used only as a training target: the loss contains no objective for reasoning length, efficiency, or stopping. At inference, the fine-tuned models use the standard generation procedure, with no confidence elicitation or early-stopping mechanism. Despite this, self-supervised 
    
[^340]: 分析与缓解编码智能体中的成本低效行为

    Analyzing and Mitigating Cost-Inefficient Behaviors in Coding Agents

    [https://arxiv.org/abs/2609.30725](https://arxiv.org/abs/2609.30725)

    该论文首次系统研究编码智能体中的成本低效行为，识别出子集化检索、相似脚本生成与测试重复执行三种行为（影响79%–98%的任务、最高占任务成本的22.75%），并评估了结构感知检索、智能体自合成技能与开发者设计技能三种缓解策略的效果。

    

    arXiv:2609.30725v1 公告类型：新 摘要：编码智能体虽然效果显著，但往往会产生高昂的货币成本。其反复出现的成本低效行为至今仍缺乏充分研究。我们首次对编码智能体中的行为性成本低效开展了研究，分析了 Claude Code 和 Mini-SWE-Agent 在 SWE-bench Verified 上四种配置下的 1,200 条运行轨迹。我们识别出三种成本低效行为：子集化检索、相似脚本生成和测试重复执行。随后，我们在留出的 SWE-bench Verified 和 Pro 任务上基于 1 万条轨迹评估了三种缓解策略：结构感知检索、智能体自合成技能以及开发者设计技能。我们的主要发现包括：(1) 这三种行为影响 79.00%–98.00% 的编码任务，最高可占任务成本的 22.75%。(2) 结构感知检索可能引入检索开销并改变智能体的任务委派方式，导致检索效率提升不一致，且成本增加最高可达……（原文摘要至此截断）

    arXiv:2609.30725v1 Announce Type: new  Abstract: Although effective, coding agents often incur substantial monetary costs. Their recurring cost-inefficient behaviors remain underexplored. We conduct the first study of behavioral cost inefficiencies in coding agents, analyzing 1,200 trajectories from Claude Code and Mini-SWE-Agent across four configurations on SWE-bench Verified. We identify three cost-inefficient behaviors: subsumed retrieval, similar script generation, and test re-execution. We then evaluate three mitigation strategies: structure-aware retrieval, agent-synthesized skills, and developer-designed skills, over 10k trajectories on held-out SWE-bench Verified and Pro tasks. Our main findings are: (1) The three behaviors affect 79.00\%--98.00\% of coding tasks and account for up to 22.75\% of task cost. (2) Structure-aware retrieval can introduce retrieval overhead and alter agent delegation, causing inconsistent improvements in retrieval efficiency and cost increases of up
    
[^341]: DEEPO：面向多模态大语言模型幻觉问题的双熵增强策略优化

    DEEPO: Dual-Entropy Enhanced Policy Optimization for Hallucination in MLLMs

    [https://arxiv.org/abs/2609.28570](https://arxiv.org/abs/2609.28570)

    该论文提出DEEPO方法，针对强化学习纠正链中的两个薄弱环节——高语义熵困难查询导致组相对优势归零、以及“自信但错误”的token梯度不可见——通过结合信号方差正则化与梯度预处理的双阶段增强来抑制多模态大语言模型的幻觉问题。

    

    强化学习（RL）被广泛用于提升多模态大语言模型（MLLMs）的推理能力，但其对幻觉问题的抑制效果并不稳定。我们将此归因于从奖励到参数更新的“纠正链”中的两个薄弱环节。在采样层面，困难查询——即那些具有高语义熵的查询——经常产生全体一致的错误样本组，使得组相对优势恰好在幻觉风险最高的地方坍缩为零。在优化层面，“自信但错误”的 token 对梯度不可见：分类策略的期望得分梯度范数会随其分布变尖锐而趋于消失，因此最需要纠正的预测反而获得最弱的更新。我们提出双熵增强策略优化（DEEPO），一种结合信号方差正则化与梯度预处理的双阶段增强方法：语义熵触发的专家前缀在高熵困难查询上注入有依据的后续内容……

    arXiv:2609.28570v1 Announce Type: new  Abstract: Reinforcement learning (RL) is widely used to sharpen reasoning in multimodal large language models (MLLMs), yet its effect on hallucination is uneven. We trace this to two weak points in the \emph{correction chain} from reward to parameter update. At the rollout level, hard queries---those with high semantic entropy---frequently produce unanimously wrong sample groups, collapsing the group-relative   advantage to zero exactly where hallucination risk is highest. At the optimization level, confident-but-wrong tokens are gradient-invisible: a categorical policy's expected score-gradient norm vanishes as its distribution sharpens, so the predictions that most need correction receive the weakest updates. We propose Dual-Entropy Enhanced Policy Optimization (DEEPO), a dual-stage enhancement combining signal   variance regularization with gradient preconditioning: semantic-entropy-triggered expert prefixes inject grounded continuations on hig
    
[^342]: RLVR²：基于可验证评分量规排序的强化学习

    RLVR$^{2}$: Reinforcement Learning with Verifiable Rubric-based Ranking

    [https://arxiv.org/abs/2609.23457](https://arxiv.org/abs/2609.23457)

    本文提出RLVR²，一种基于可验证评分量规排序的强化学习范式，用排序机制取代线性分数聚合，解决了多维度语义异质质量标准在RLVR训练中权衡不可靠的问题。

    

    基于可验证奖励的强化学习（RLVR）正在从具有明确定义正确性信号的任务（如数学和代码）扩展到由多维度评分量规指定的多方面质量要求。由于策略优化在每次 rollout 中只消耗一个标量，基于评分量规的流程必须将多个标准的得分聚合为标量奖励。这种聚合通常被视为简单的分数缩放，但它实际上隐式地决定了训练过程中各质量维度之间的权衡方式。目前主流的做法是对每个标准进行归一化后取线性组合，这隐含地假设了基数分数差异在各标准之间是可比的，并且某一标准上的收益可以补偿另一标准上的失败；当各标准在语义上异质时，这两种假设都不可靠。我们提出了基于可验证评分量规排序的强化学习（RLVR²），这是一种面向基于评分量规的 RLVR 的可验证排序范式。对于每个标准……

    arXiv:2609.23457v1 Announce Type: new  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR) is expanding from tasks with well-defined correctness signals, such as mathematics and code, toward multifaceted quality requirements specified by multi-dimensional rubrics. Since policy optimization consumes one scalar per rollout, rubric-based pipelines must map multiple criterion scores into a scalar reward. This aggregation is often treated as score scaling, but it implicitly determines how quality dimensions trade off during training. The prevailing practice, normalizing each criterion and taking a linear combination, assumes that cardinal score differences are comparable across criteria and that gains on one criterion compensate for failures on another; both assumptions are unreliable when criteria are semantically heterogeneous. We propose Reinforcement Learning with Verifiable Rubric-based Ranking (RLVR$^2$), a verifiable ranking paradigm for rubric-based RLVR. For each criter
    
[^343]: 测试LLM智能体中功能性效价轴的构念效度

    Testing the Construct Validity of a Functional Valence Axis in LLM Agents

    [https://arxiv.org/abs/2609.22850](https://arxiv.org/abs/2609.22850)

    该研究通过分离“结果本身”与“获知结果的信息历史”的受控干预，检验LLM智能体中“好—坏”效价方向的构念效度，发现该方向可跨表面形式迁移，但对结果是否被提前告知高度敏感，说明其效价表征与信息历史相互纠缠。

    

    对比激活方向通常根据它们能解码出什么内容、或它们引导行为的强度来解释。但什么样的证据才足以识别这样一个方向所代表的构念，而不是用于提取该方向的对比中与之相关的特征？我们在迷宫任务中针对“好—坏结果方向”研究这一问题，采用受控干预方法，将已实现的结果与获知该结果的信息历史分离开来。在多个LLM检查点上，基于一种显式结果编码拟合的方向能够很好地迁移到另一种编码，表明该读出机制并不依赖于表面形式。相反，当相同的已实现结果通过“已提前告知”和“未提前告知”两种历史达成时，迁移显著退化：即使两种历史最终都接收到相同的显式结果，事件后的读出仍然强烈地依赖于先前的告知信息。在一个匹配的迷宫强化学习运行中……

    arXiv:2609.22850v1 Announce Type: new  Abstract: Contrastive activation directions are often interpreted from what they decode or how strongly they steer behavior. But what evidence is sufficient to identify the construct represented by such a direction, rather than a correlated feature of the contrast used to extract it? We study this question for a good--bad outcome direction in a maze task, using controlled interventions that separate the realised outcome from the informational history through which it became known. Across multiple LLM checkpoints, directions fitted on one explicit outcome encoding transfer well to another, indicating that the readout is not tied to surface form. In contrast, when the same realised outcome is reached through announced and unannounced histories, transfer degrades substantially: even after both histories receive the same explicit outcome, the post-event readout remains strongly conditioned on the earlier announcement. In a matched maze-RL run, the pos
    
[^344]: CIBuzzBench：一个用于中文网络流行语跨语言理解的基准测试

    CIBuzzBench: A Benchmark for Cross-Lingual Understanding of Chinese Internet Buzzwords

    [https://arxiv.org/abs/2609.21722](https://arxiv.org/abs/2609.21722)

    本文提出了首个中文网络流行语中英跨语言理解基准CIBuzzBench（包含3,001个流行语），用于评估大语言模型将植根于中国文化的网络流行语知识跨语言迁移的能力，这一能力对内容安全同样至关重要。

    

    中文社交媒体产生了大量且不断演变的网络流行语词汇，其含义往往并非字面意思，而是深深植根于当地文化和语用语境之中。现有研究主要集中于在中文语境内解释这些流行语，而对于大语言模型（LLMs）能否将这种基于文化的知识跨语言迁移，并在英语中准确传达其预期含义，则很大程度上尚未被探索。这种跨语言能力对安全也至关重要，因为有害表达可能通过文化特有的谐音、委婉语、反讽或暗语来掩盖其冒犯性内容。在本文中，我们研究了先进大语言模型跨语言理解中文网络流行语的能力。为此，我们推出了CIBuzzBench，这是首个用于中文网络流行语中英跨语言理解的基准测试。CIBuzzBench包含3,001个中文网络流行语……

    arXiv:2609.21722v1 Announce Type: cross  Abstract: Chinese social media has generated a vast and continually evolving lexicon of internet buzzwords whose meanings are often non-literal and deeply rooted in local cultural and pragmatic contexts. Existing research has primarily focused on interpreting these buzzwords within Chinese, leaving largely unexplored whether LLMs can transfer such culturally grounded knowledge across languages and accurately convey the intended meanings in English. This cross-lingual capability is also critical for safety, as harmful expressions may obscure their offensive content through culture-specific homophony, euphemism, irony, or coded language. In this paper, we investigate the ability of advanced LLMs to understand Chinese internet buzzwords across languages. To this end, we introduce CIBuzzBench, the first benchmark for cross-lingual Chinese-to-English understanding of Chinese internet buzzwords. CIBuzzBench comprises 3,001 Chinese internet buzzwords a
    
[^345]: 面向在线策略蒸馏的师生差异校准

    Calibrating Teacher--Student Discrepancy for On-Policy Distillation

    [https://arxiv.org/abs/2609.21619](https://arxiv.org/abs/2609.21619)

    提出Cal-OPD方法，通过正负特权干预估计教师自身的偏差区域并据此校准师生差异，使学生只学习真正的师生能力差距而非教师自身的偏差。

    

    在线策略蒸馏通过学习更强教师模型与在线策略学生模型之间的词元级差异来改进推理模型。然而，这种差异并不纯粹反映师生之间的能力差距：它还包含教师自身产生的偏差，这些偏差因此混入所观测到的师生差异中，并被标准OPD在训练过程中不加区分地学习。这一问题在特权OPD中进一步加剧，其中特权信息会引起更大的教师侧似然偏移，从而促使学生学习更多教师自身的偏差。我们提出了校准在线策略蒸馏，它通过正向和负向特权干预来估计教师的自我偏差区域，并通过仅保留位于该区域之外的分量来校准原始的师生差异。

    arXiv:2609.21619v1 Announce Type: new  Abstract: On-policy distillation (OPD) improves reasoning models by learning the token-level discrepancy between a stronger teacher and an on-policy student. However, this discrepancy does not purely reflect the capability gap between the teacher and the student: it also contains deviations arising from the teacher itself, which are consequently mixed into the observed teacher--student discrepancy and indiscriminately learned by standard OPD during training. This issue is further exacerbated by privileged OPD, where privileged information induces larger teacher-side likelihood shifts, thereby encouraging the student to learn more of the teacher's own deviation. We introduce \textbf{Calibrated On-Policy Distillation (Cal-OPD)}, which estimates the teacher's self-deviation region through positive and negative privileged interventions and calibrates the original teacher--student discrepancy by retaining only the component that lies beyond this region
    
[^346]: 编译智能体：前沿通用编程智能体从纯交互中构建制胜游戏玩家——从 Flappy Bird 到星际争霸 II 与文明

    Compiled Agency: Frontier General-Purpose Coding Agents Build Winning Game Players from Bare Interaction - from Flappy Bird to StarCraft II and Civilization

    [https://arxiv.org/abs/2609.18996](https://arxiv.org/abs/2609.18996)

    该论文提出 Gauntlet 框架，让前沿通用编程智能体仅凭游戏描述和原始交互接口，在单次自主会话中自行构建能玩赢从 Flappy Bird 到星际争霸 II 与文明等游戏的独立控制器，且对局时零模型调用。

    

    LLM 智能体一直难以将游戏知识转化为出色的对局表现，即使研究人员围绕模型构建智能体——为其提供感知、记忆、技能库、规划器或可执行策略支架。编程智能体的快速发展引出了两个更尖锐的问题：前沿模型现在究竟能否赢得游戏？以及它们能否在无任何辅助的情况下获胜，自行构建完整的游戏玩家？我们提出了 Gauntlet，一个“开发-冻结-评估”框架，将游戏从小型街机作品移植到完整商业规模的游戏，其背后只有一个刻意简化的契约：通用编程智能体仅接收游戏描述、原始观察/动作接口和一个空的策略文件——没有策略、没有算法、没有架构。在单次自主会话中，智能体通过与实时游戏交互进行实验，并工程化出一个独立的控制器；随后我们冻结该成果，在保留测试实例上评分，对局过程中零模型调用。在一

    arXiv:2609.18996v1 Announce Type: new  Abstract: LLM agents have repeatedly struggled to convert knowledge of a game into competent play, even when researchers build the agent around the model - supplying perception, memory, skill libraries, planners, or executable-policy scaffolds. Rapid progress in coding agents raises two sharper questions: can frontier models now win games at all, and can they win them unaided, building the entire player themselves? We introduce Gauntlet, a develop-freeze-evaluate framework that ports games from small arcades to full commercial-scale titles, behind one deliberately bare contract: a general-purpose coding agent receives a game description, a raw observation/action interface, and an empty policy file - no strategy, no algorithm, no architecture. In a single autonomous session the agent experiments with the live game and engineers a standalone controller; we freeze the result and score it on held-out instances with zero model calls during play. On an 
    
[^347]: MANAS-2：面向脑电图基础模型的受限重建方法

    MANAS-2: Constrained Reconstruction for EEG Foundation Models

    [https://arxiv.org/abs/2609.13717](https://arxiv.org/abs/2609.13717)

    MANAS-2 提出一种结合原始-频带混合掩码自编码器与物理启发的受限重建正则化的 EEG 基础模型，通过惩罚重建波形相邻窗口的 RMS 能量差异来引导编码器组织振荡包络信息，显著提升了脑电频谱功率与频带能量动态的表示质量。

    

    掩码重建被广泛应用于脑电图（EEG）基础模型，但在低信噪比波形上优化重建并不一定能产生最有用的潜在表示。我们提出了 MANAS-2，一个新型 EEG 基础模型，它将原始-频带混合掩码自编码器与受限重建相结合，后者是一种受物理原理启发的正则化方法。RBH 同时重建时间波形片段和紧凑的频谱带目标，而 ConRec 仅作用于时间解码器的输出，惩罚重建波形中相邻短窗口之间的 RMS 能量差异。ConRec 旨在通过使编码器偏向振荡包络信息的组织方式来塑造编码器。在七个留出的 EEG 数据集上，在其他方面完全相同的 RBH 模型中加入 ConRec，将六频带谱功率的冻结岭回归恢复度从平均 R²=0.860 提升至 0.906，并将片段间频带能量动态的恢复度从 R²=……

    arXiv:2609.13717v1 Announce Type: new  Abstract: Masked reconstruction is widely used for EEG foundation models, but optimizing reconstruction on low-SNR waveforms does not necessarily produce the most useful latent representation. We introduce MANAS-2, a new EEG foundation model that combines a Raw-Band Hybrid (RBH) masked autoencoder with Constrained Reconstruction (ConRec), a physics-motivated regularizer. RBH jointly reconstructs temporal waveform patches and compact spectral-band targets, while ConRec acts only on the temporal decoder output, penalizing differences in RMS energy between adjacent short windows of the reconstructed waveform. ConRec is intended to shape the encoder by biasing it toward the organization of oscillatory-envelope information. Across seven held-out EEG datasets, adding ConRec to an otherwise identical RBH model increases frozen ridge recovery of six-band spectral power from mean R^2=0.860 to 0.906 and recovery of inter-patch band-energy dynamics from R^2=
    
[^348]: 你的模型已经知道——不要教它，学会问它：软提示用于视觉语言模型的少样本适配

    Your Model Already Knows Don't Teach It, Learn to Ask It: Soft Prompting for Few-Shot Adaptation of Vision-Language Models

    [https://arxiv.org/abs/2609.11310](https://arxiv.org/abs/2609.11310)

    该论文发现，将少量可学习的软提示词元放置在视觉与文本词元的跨模态边界处并以空格词元初始化，仅需约七千个可训练参数即可在域外少样本目标检测中匹敌最佳LoRA微调配置，同时将训练参数减少超过两万倍。

    

    我们研究在航空、工业和医学影像等域外设置下，使用视觉语言模型（VLM）进行少样本目标检测，仅用十张标注图像作为监督。现有的适配方法包括离散提示优化和LoRA微调。我们重新审视了第三种选择：软提示（soft prompting），即只优化少量连续的提示词元，同时保持预训练骨干网络完全冻结。我们确定了两个关键设计选择：第一，将提示词元放置在视觉词元与文本词元之间的跨模态边界处，其效果优于其他放置方式（10.0 对比 8.4 mAP）；第二，使用空格词元来初始化提示，其效果优于语义初始化和随机初始化。借助这些设计选择，仅一到三个可学习的词元（平均7,168个参数）在Roboflow20-VL数据集上（14.2 mAP，10-shot）即可达到最佳LoRA配置的性能，而训练参数减少了超过20,000倍。软提示仍然更难优化……

    arXiv:2609.11310v1 Announce Type: cross  Abstract: We address few-shot object detection with vision-language models (VLMs) in out-of-domain settings such as aerial, industrial, and medical imagery, using only ten annotated images for supervision. Existing adaptation methods are discrete prompt optimization and LoRA fine-tuning. We revisit a third option: soft prompting, where a small number of continuous prompt tokens are optimized while the pretrained backbone remains frozen.   We identify two key design choices. First, placing prompt tokens at the cross-modal boundary between visual and text tokens outperforms other placements (10.0 vs. 8.4 mAP). Second, initializing prompts from the empty space token outperforms semantic and random initialization.   With these choices, one to three learned tokens (7,168 parameters on average) match the best LoRA configuration on Roboflow20-VL (14.2 mAP, 10-shot) while training over 20,000x fewer parameters. Soft prompting remains harder to optimize,
    
[^349]: 面向轴结构信号的自适应各向异性注意力

    Adaptive Anisotropic Attention for Axis-Structured Signals

    [https://arxiv.org/abs/2609.08788](https://arxiv.org/abs/2609.08788)

    提出自适应各向异性注意力（AAA），将注意力沿电极时间轴分解为时间路径与空间路径并通过门控自适应加权融合，所构建的AXON模型在六个EEG下游任务上优于稠密注意力基线。

    

    稠密自注意力在学习之前将所有token对视为同等可信的，这种交互各向同性的先验可能与结构化信号不匹配。对于诸如脑电（EEG）这类结构化、低信噪比（SNR）的信号，其依赖关系是沿电极轴和时间轴组织的，而这种均匀先验使每个token暴露于许多无关的交互之中。我们提出了自适应各向异性注意力（AAA），它将注意力拆分为两条路径：时间路径，其中每个token关注其自身电极在时间维度上的token；空间路径，其中它关注同一时间步上其他电极的token。一个小型门控网络为每个token预测两条路径输出的凸组合：即两个和为一的非负权重。在六个EEG下游任务上，由此构建的模型AXON（轴分解算子网络，AXis-factorized Operator Network）在线性探测和完整微调设置下，其平均平衡准确率均优于稠密基线……

    arXiv:2609.08788v1 Announce Type: cross  Abstract: Dense self-attention treats all token pairs as equally plausible before learning, an interaction-isotropic prior that can be mismatched to structured signals. For structured, low signal-to-noise ratio (SNR) signals such as EEG, dependencies are organized along the electrode and time axes, and this uniform prior exposes each token to many irrelevant interactions. We introduce Adaptive Anisotropic Attention (AAA), which splits attention into two paths: a temporal path, where each token attends to the tokens of its own electrode across time, and a spatial path, where it attends to the tokens of the other electrodes at the same time step. A small gate predicts, for every token, a convex combination of the two path outputs: two non-negative weights that sum to one. On six EEG downstream tasks, the resulting model, AXON (AXis-factorized Operator Network), improves mean balanced accuracy over a dense baseline under both linear probing and ful
    
[^350]: 通过智能体原生可复用工具原语实现LLM工具使用中的Harness工程

    Harness Engineering in LLM Tool Use via Agent-Native Reusable Tool Primitives

    [https://arxiv.org/abs/2609.01736](https://arxiv.org/abs/2609.01736)

    提出以自然语言取代API模式作为工具调用接口的“工具原语”设计，并构建包含25,519个函数的集中式仓库ToolFace供LLM在推理时动态检索工具，从而解决多步多轮推理脆弱及大规模工具目录下性能退化的问题。

    

    增强了外部工具的大型语言模型（LLM）在解决复杂现实任务方面已展现出卓越能力。然而，现有方法面临两个关键挑战：由工具输出类型和API模式不兼容导致的脆弱的多步与多轮推理，以及在大规模工具目录下的性能下降。为解决这些问题，我们提出了**工具原语**，这一设计以自然语言作为工具调用的接口，取代了僵化的基于API模式的调用方式，其中每个工具都被封装了一个LLM接口，在内部处理模式解析与执行，从而实现工具之间的自然通信，支持嵌套和多轮工具调用。基于工具原语，我们构建了**ToolFace**，一个包含25,519个函数的集中式仓库，LLM可以在推理时从中动态检索仅相关的工具，从而无需枚举原始API模式……（摘要原文在此处被截断）

    arXiv:2609.01736v1 Announce Type: cross  Abstract: Large language models (LLMs) augmented with external tools have demonstrated remarkable capability in solving complex real-world tasks. However, existing approaches suffer from two key challenges: brittle multi-step and multi-turn reasoning caused by incompatible tool output types and API schemas, and performance degradation under large tool catalogues. To address these, we introduce \textbf{Tool Primitives}, a design that replaces rigid API schema-based invocation with natural language as the interface for tool calling, where each tool is wrapped with an LLM interface that handles schema resolution and execution internally, enabling natural inter-tool communication for nested and multi-turn tool calling. Building on Tool Primitives, we host \textbf{ToolFace}, a centralized repository of 25,519 functions from which LLMs dynamically retrieve only the relevant tools at inference time, eliminating the need to enumerate raw API schemas in 
    
[^351]: 停止向量：将因果引导干预内化以实现高效推理

    The Halt Vector: Internalizing a Causal Steering Intervention for Efficient Reasoning

    [https://arxiv.org/abs/2608.28859](https://arxiv.org/abs/2608.28859)

    该论文提出“停止向量”方法，将第18层的均值差方向这一因果引导干预内化到模型权重中，并在固定离轴维度为自然值的前提下重建被引导的激活，从而使推理模型在得知答案后及时停止冗余的思考过程。

    

    推理模型在已经知道答案时并不会停止思考。在DeepSeek-R1-Distill-Qwen-7B模型上，思维链的长度大约是模型自身答案概率趋于稳定所需时间的两倍，而且这种多余部分可被去除的程度因问题而异，因此全局的长度惩罚无法将其消除。我们通过将因果可解释性的发现内化到模型权重中来消除这种冗余。其机制是一个“停止向量”：即该模型第18层的一个均值差方向，其引导强度可以控制模型思考时间的长短，而一个复制的数值轴则不起任何作用。将这种干预植入权重比看起来更困难。最大化沿该方向的标量投影会破坏冻结的下游读取器所依赖的离轴维度，导致生成结果变得更长而非更短；真正有效的方法是在将这些维度固定在其自然值的前提下，重建整个被引导的激活。从24个问题……（摘要在此处被截断）

    arXiv:2608.28859v1 Announce Type: cross  Abstract: Reasoning models do not stop when they know the answer. On DeepSeek-R1-Distill-Qwen-7B the chain of thought runs about twice as long as the model's own answer probability takes to settle, and how much of that excess is removable varies from problem to problem, so a global length penalty cannot take it out. We take it out by internalizing a causal interpretability finding into the weights. The mechanism is a halt vector: a difference-of-means direction at layer 18 of this model whose steering strength controls how long it thinks, while a replicated value axis does nothing. Installing that intervention in the weights is harder than it looks. Maximizing the scalar projection onto the direction corrupts the off-axis dimensions a frozen downstream reader depends on, and generation gets longer instead of shorter; what works is reconstructing the whole steered activation with those dimensions pinned to their natural values. Fit from 24 proble
    
[^352]: 你看见你所画的内容了吗？一个用于统一多模态模型整体评估的语义闭环框架

    Do You See What You Draw? A Semantic Closed-Loop Framework for Holistic Evaluation of Unified Multimodal Models

    [https://arxiv.org/abs/2608.11907](https://arxiv.org/abs/2608.11907)

    该论文提出了一个无需标注的语义闭环评估框架（SGU），通过让统一多模态模型经历“感知-描述-重建-推理”的循环过程，系统性地评估其视觉理解与生成能力的集成效果。

    

    arXiv:2608.11907v1 公告类型：交叉 摘要：随着大型视觉语言模型越来越趋向于在单一参数空间内整合视觉生成与理解能力，以连贯方式评估这种结构统一性仍然是一个关键挑战。当前的评估协议主要将生成性和判别性能力视为独立任务，导致统一多模态模型（UMMs）在系统级评估方面存在空白。在本工作中，我们提出了自我生成理解（SGU），一种新颖的、无需标注的评估框架，通过语义闭环挑战来探测统一模型的集成能力。无需新标注，SGU利用UMMs的双重理解与生成能力，首先要求模型感知图像并生成文本描述，随后基于该描述重建视觉上下文，最后对自我生成的输出进行推理。此流程促进了...

    arXiv:2608.11907v1 Announce Type: cross  Abstract: As Large Vision-Language Models increasingly aim to integrate visual generation and understanding within a single parameter space, evaluating such structural unification in a cohesive manner remains a critical challenge. Current evaluation protocols predominantly treat generative and discriminative capabilities as separate tasks, leaving a gap in system-level evaluation for unified multimodal models (UMMs). In this work, we propose Self-Generative-Understanding (SGU), a novel, annotation-free evaluation framework that probes the integrated capabilities of unified models through a semantic closed-loop challenge. Without requiring new annotations, SGU leverages the dual understanding-and-generation abilities of UMMs by asking them to first perceive an image and produce a textual description, subsequently reconstruct a visual context based on that description, and finally perform reasoning over the self-generated output. This pipeline pro
    
[^353]: DashArena：交互式分析仪表盘生成任务上的大语言模型基准测试

    DashArena: Benchmarking LLMs on Interactive Analytic Dashboard Generation

    [https://arxiv.org/abs/2608.10567](https://arxiv.org/abs/2608.10567)

    本文提出DashArena——首个针对开放式交互式分析仪表盘生成的基准测试，其核心创新是要求模型同时生成仪表盘和可回放的交互轨迹，并借助浏览器执行器、VLM裁判与Bradley-Terry聚合实现客观、可复现的评估。

    

    分析仪表盘通过协调的视图与交互来支持数据探索与决策制定。近期的大语言模型能够根据数据和自然语言目标生成此类仪表盘，但评估其实用性仍然十分困难。仪表盘生成是一项开放式任务，仅凭静态外观或成功执行都无法充分体现其分析支持能力和交互质量。我们提出了DashArena，据我们所知，这是首个针对开放式、任务驱动的交互式分析仪表盘生成的基准测试。其关键创新在于要求每个系统同时生成仪表盘和可回放的交互轨迹。浏览器执行器会回放该轨迹，将系统的预期分析工作流转化为可复现的视觉与执行证据。VLM裁判利用这些证据对候选结果进行比较，并通过Bradley-Terry聚合方法生成排行榜。我们进一步将该裁判模型蒸馏为开放权重的DashJudge-8B。

    arXiv:2608.10567v2 Announce Type: replace  Abstract: Analytic dashboards combine coordinated views and interactions for data exploration and decision-making. Recent models can generate them from data and natural-language goals, but evaluating their usefulness remains difficult. Dashboard generation is open-ended, and neither static appearance nor successful execution alone captures analytical support and interaction quality. We introduce DashArena, to our knowledge the first benchmark for open-ended, task-grounded generation of interactive analytic dashboards. Its key innovation is to require each system to generate both a dashboard and a replayable interaction trajectory. A browser executor replays the trajectory and turns the system's intended analytical workflow into reproducible visual and execution evidence. A VLM judge compares candidates using this evidence, and Bradley--Terry aggregation produces the leaderboard. We further distill the judge into the open-weight DashJudge-8B. H
    
[^354]: TokenPrint：一种用于语言模型溯源的校准词元空间指纹

    TokenPrint: A Calibrated Token-Space Fingerprint for Language-Model Provenance

    [https://arxiv.org/abs/2608.08139](https://arxiv.org/abs/2608.08139)

    TokenPrint是一种无需训练的校准指纹技术，通过比较模型在固定探针上词表投影的Jaccard重叠度来追溯语言模型的来源及其训练数据亲缘关系，且同数据信号在训练早期即可被检测到。

    

    确定一个语言模型的来源、其基础检查点以及训练数据中可能存在的重叠，是仅靠元数据无法解决的治理挑战。我们提出TokenPrint，这是一种无需训练的指纹方法，它通过比较250个固定探针上后期隐藏状态的top-k词表投影所解码出的词符字符串的Jaccard重叠度来进行分析。在32个具有明确记录关系的开源权重模型（0.6B–32B）上进行校准后，相似度与模型亲缘关系保持一致：指令微调模型与其自身基础模型的相似度为0.67，在相同数据上训练但权重不共享的模型为0.48，推理蒸馏模型与其记录的基础模型为0.39，而没有任何记录关系的模型为0.22。这种相同数据信号在不同组织、分词器和架构之间持续存在，并且在训练的前1%内、在可测量的任务能力出现之前就已显现；在一个不同的网络语料库上训练的词符匹配模型达到了p（摘要在此处被截断）

    arXiv:2608.08139v2 Announce Type: replace  Abstract: Establishing the provenance of a language model, its base checkpoint and possible overlap in training data, is a governance challenge that metadata alone cannot resolve. We introduce TokenPrint, a training-free fingerprint that compares the top-$k$ vocabulary projections of late hidden states on 250 fixed probes using Jaccard overlap of decoded token strings. Calibrated on 32 open-weight models (0.6B--32B) with documented relationships, similarity follows relatedness: 0.67 for instruction-tuned models against their own base, 0.48 for models trained on identical data without shared weights, 0.39 for reasoning distillations against their documented base, and 0.22 for models with no documented relationship. The identical-data signal persists across organizations, tokenizers, and architectures, and appears within the first 1% of training, before measurable task competence; a token-matched model trained on a different web corpus reaches p
    
[^355]: 一致性驱动的协同进化自监督跨表示学习

    Consistency-Driven Co-Evolution for Self-Supervised Cross-Representation Learning

    [https://arxiv.org/abs/2608.04926](https://arxiv.org/abs/2608.04926)

    提出CoCoEvolve方法，通过定义图表、表格与代码表示间显式的一对一对应关系，将表示间一致性作为免标注信号，在训练和测试阶段实现自监督的跨表示协同进化学习。

    

    随着图表图像、表格数据和可视化代码在各个领域中发挥着日益重要的作用，跨这些模态的表示理解对AI系统构成了根本性挑战：各表示之间的关系本质上是一对多的，监督信号模糊且成本高昂，且模型优化缺乏一种既具有方向自适应性、又能在任务特定目标之外实现表示可泛化的原则性信号。我们提出了CoCoEvolve来提升图表、表格和代码表示之间的一致性。我们没有将跨表示映射视为一对多问题，而是定义了显式的一对一对应关系，并在训练和测试阶段均以表示间的一致性作为免标注信号来优化模型。在训练过程中，CoCoEvolve@Train在图表-表格-代码循环中执行协同进化，而CoCoEvolve@Test则应用相同的一致性机制。

    arXiv:2608.04926v2 Announce Type: replace-cross  Abstract: As chart images, tabular data, and visualization code play increasingly important roles across diverse domains, cross-representation understanding across these modalities poses fundamental challenges for AI systems: the relationships across representations are inherently *one-to-many*, supervision is ambiguous and costly, and model optimization lacks a principled signal that is both direction-adaptive and representation-generalizable beyond task-specific objectives. We introduce CoCoEvolve to improve consistency across chart, table, and code representations. Instead of treating cross-representation mapping as a one-to-many problem, we define explicit one-to-one correspondences and optimize models using agreement between representations as an annotation-free signal at both training and test time. During training, CoCoEvolve@Train performs co-evolution across the chart-table-code cycle, while CoCoEvolve@Test applies the same cons
    
[^356]: Faster-WAM：世界动作模型需要深层动作模块吗？

    Faster-WAM: Do World Action Models Need Deep Action Modules?

    [https://arxiv.org/abs/2608.02365](https://arxiv.org/abs/2608.02365)

    提出Faster-WAM，通过以世界模型为中心的设计，用浅层轻量级动作专家（配合DoT、Lite KV-Fusion、仅世界模型条件化及收缩式1D-RoPE）替代深层动作模块，将计算集中于视频世界模型，从而降低推理延迟并缓解过拟合问题。

    

    世界动作模型（World Action Models, WAMs）构建于预训练视频模型之上，这些模型的表示根植于物理动力学，为动作预测提供了天然基础。尽管具备这种天然优势，许多WAM仍然依赖深层的、参数繁多的动作预测模块，这会导致较高的推理延迟，并可能在有限的机器人演示数据上过拟合，从而限制其实际应用。在本文中，我们提倡一种以世界模型为中心的设计原则：将模型容量和计算集中于视频世界模型本身，而由一个轻量级动作专家将骨干网络的表示转化为可执行的机器人动作。我们通过三个关键选择来实现这一原则：采用Dock of Transformers（DoT）结合Lite KV-Fusion，使浅层、轻量级的动作专家能够访问所有视频层的表示；动作专家仅以世界模型为条件（world-model-only conditioning）；以及使用收缩式1D-RoPE实现视频与动作之间的位置对齐……

    arXiv:2608.02365v2 Announce Type: replace-cross  Abstract: World Action Models (WAMs) build on pretrained video models, whose representations are grounded in physical dynamics and provide a natural basis for action prediction. Despite this natural foundation, many WAMs still rely on deep, parameter-heavy action-prediction modules that incur high inference latency and may overfit to limited robot demonstrations, restricting their real-world applicability. In this paper, we advocate a world-model-centric principle that concentrates capacity and computation in the video world model, while a lightweight action expert translates the backbone's representations into executable robot actions. We realize this principle through three key choices: Dock of Transformers (DoT) with Lite KV-Fusion to give the shallow, lightweight action expert access to representations from all video layers; world-model-only conditioning of the action expert; and retracted 1D-RoPE for positional alignment between vid
    
[^357]: 基于涌现表示特化的延迟容忍云边协同视觉-语言-动作模型

    Latency-Tolerant Cloud-Edge Collaborative Vision-Language-Action Models via Emergent Representational Specialization

    [https://arxiv.org/abs/2608.00569](https://arxiv.org/abs/2608.00569)

    本文提出CloudEdgeVLA，通过将时间错位转化为表示学习问题，使云VLA生成缓慢变化的任务特征，边缘头结合最新云特征与局部视觉，从而实现无需显式延迟调度即可容忍网络延迟的云边协同VLA策略。

    

    arXiv:2608.00569v2 公告类型：替换交叉 摘要：在移动机器人上部署数十亿参数的视觉-语言-动作（VLA）策略引发了系统冲突：语义推理受益于云GPU，而闭环控制必须在本地响应，尽管存在网络延迟和抖动。现有的分层和异步策略提高了吞吐量，但其慢路径表示可能仍然过期到达，或需要显式调度和延迟提示。我们引入了CloudEdgeVLA，一种云边策略，将时间错位视为表示学习问题。云VLA将延迟观测编码为缓慢变化的任务特征，而轻量级边缘头结合最新的可用云特征与当前局部视觉。在训练过程中，当前帧和随机延迟帧与相同的当前动作目标配对，分别通过新鲜路径和过期路径。这一目标鼓励云表示保留任务级信息，而边缘路径则专注于即时响应。

    arXiv:2608.00569v2 Announce Type: replace-cross  Abstract: Deploying billion-parameter Vision-Language-Action (VLA) policies on mobile robots creates a systems conflict: semantic reasoning benefits from cloud GPUs, whereas closed-loop control must respond locally despite network delay and jitter. Existing hierarchical and asynchronous policies improve throughput, but their slow-path representations can still arrive stale or require explicit scheduling and delay cues. We introduce CloudEdgeVLA, a cloud-edge policy that treats temporal misalignment as a representation-learning problem. A cloud VLA encodes delayed observations into slowly varying task features, while a lightweight edge head combines the latest available cloud feature with current local vision. During training, current and randomly delayed frames are paired with the same current action target in fresh and stale paths. This objective encourages the cloud representation to preserve task-level information while the edge path 
    
[^358]: QQWorld：基于分位数-分位数匹配的世界模型正则化方法

    QQWorld: Quantile-Quantile Matching for World Model Regularization

    [https://arxiv.org/abs/2607.28415](https://arxiv.org/abs/2607.28415)

    该论文提出 QQWorld，用分位数-分位数匹配目标替代 Epps-Pulley 目标来正则化世界模型的潜在分布，解决了原方法对尾部样本纠正梯度消失的问题，并进一步提出跨批次 QQ 方法以扩大有效排序池。

    

    潜在世界模型通过在紧凑的表示空间中预测未来状态来实现高效规划，但其性能在很大程度上取决于学习到的潜在分布的质量。LeWorldModel (LeWM) 使用 Epps-Pulley (EP) 目标将其潜在表示正则化为各向同性高斯分布。我们证明，EP 的纠正梯度对于孤立的尾部样本会迅速消失，导致重尾偏差得不到充分控制。为了解决这一局限性，我们提出了 QQWorld，它用分位数-分位数匹配目标取代 EP，直接将投影后的潜在样本与秩匹配的高斯分位数对齐，从而在尾部保持有效的纠正梯度。我们进一步开发了跨批次 QQ 方法，利用前一批次的分离样本扩大有效排序池，并刻画了其偏差-方差权衡特性。在四个控制环境中，QQWorld 有效……

    arXiv:2607.28415v2 Announce Type: replace-cross  Abstract: Latent world models enable efficient planning by predicting future states in a compact representation space, but their performance depends critically on the quality of the learned latent distribution. LeWorldModel (LeWM) regularizes its latents toward an isotropic Gaussian using the Epps--Pulley (EP) objective. We show that the corrective gradients of EP rapidly vanish for isolated tail samples, leaving heavy-tailed deviations insufficiently controlled. To address this limitation, we propose \emph{QQWorld}, which replaces EP with a quantile--quantile matching objective that directly aligns projected latent samples with rank-matched Gaussian quantiles, thereby maintaining effective corrective gradients in the tails. We further develop cross-batch QQ, which enlarges the effective ranking pool using detached samples from previous batches, and characterize its bias--variance trade-off. Across four control environments, QQWorld effe
    
[^359]: 智能体不需要新索引：构建在词汇检索之上的科学知识层

    Agents Don't Need a New Index: A Scientific Knowledge Layer over Lexical Search

    [https://arxiv.org/abs/2607.28229](https://arxiv.org/abs/2607.28229)

    该论文提出EMBL AI LIBRARIAN，一个基于单个LLM的知识层，将现有词汇检索引擎（如Europe PMC）升级为面向AI智能体的接口，使智能体用自然语言提问即可获得由LLM规划子查询并从论文中精准定位的相关证据，无需构建新索引或学习查询语法。

    

    网络正越来越多地被AI智能体而非人类所访问。每个智能体都需要知识，而在智能体工作流迅速增多的科学领域尤其如此。大型科学文献库已经可以通过成熟的词汇检索引擎访问，但这些接口并非为AI智能体而设计：它们要求关键词和复杂的查询语法，并返回整篇论文，因此每个智能体都必须学习查询语法、发起多次检索，并阅读整篇文章才能找到所需的证据。我们提出了EMBL AI LIBRARIAN，这是一个为AI智能体升级词汇检索接口的知识层：智能体用自然语言提问，即可获得能够回答该问题的证据。单个LLM协调整个知识检索过程：它规划由搜索引擎执行的互补子查询，然后阅读选定的论文并定位相关证据。我们在Europe PMC（一个开放的词汇检索引擎）上实现了LIBRARIAN。

    arXiv:2607.28229v2 Announce Type: replace-cross  Abstract: The web is increasingly accessed by AI agents rather than humans. Every agent needs knowledge, and nowhere more so than in science, where agentic pipelines are proliferating. Large scientific corpora are already reachable through mature lexical search engines, but these interfaces are not built for AI agents: they expect keywords and complex syntax and return whole papers, so every agent must learn the query syntax, issue several searches, and read entire articles to find the evidence it needs. We introduce EMBL AI LIBRARIAN, a knowledge layer that upgrades lexical search interfaces for AI agents: an agent asks in natural language and receives evidence that answers it. A single LLM orchestrates the whole knowledge retrieval process: it plans complementary subqueries executed by the search engine, then reads the selected papers and locates the relevant evidence. We instantiate LIBRARIAN on Europe PMC, an open lexical search engi
    
[^360]: CanvasAgent：通过视觉工具编排实现复杂图像创作与编辑

    CanvasAgent: Enabling Complex Image Creation and Editing via Visual Tool Orchestration

    [https://arxiv.org/abs/2607.05465](https://arxiv.org/abs/2607.05465)

    本文提出大规模多模态工具使用数据集 CanvasCraft 和工具增强型多模态智能体 CanvasAgent，通过多轮交互编排异构视觉工具，实现以操作为中心的复杂图像创作与编辑。

    

    复杂的图像创作与编辑往往需要不止单一的生成或编辑模型。用户的请求可能涉及合成图像、定位物体、分割区域、编辑选定内容、合成中间素材、读取文字以及增强最终结果。这类任务将多模态智能体从以感知增强为主的推理转向以操作为中心的视觉创作，在这一过程中，工具必须主动地改变视觉状态，而不仅仅是观察它们。然而，现有的多模态工具使用智能体大多针对感知、搜索或特定领域的编辑进行优化，缺乏面向可执行图像创作轨迹的大规模监督数据。在本文中，我们提出了 CanvasCraft——一个面向复杂图像创作与编辑的大规模多模态工具使用数据集，以及 CanvasAgent——一个通过多轮交……

    arXiv:2607.05465v2 Announce Type: replace-cross  Abstract: Complex image creation and editing often require more than a single generation or editing model. A user request may involve synthesizing images, localizing objects, segmenting regions, editing selected content, compositing intermediate assets, reading text, and enhancing the final result. Such tasks shift multimodal agents from perception-augmented reasoning to manipulation-centered visual creation, where tools must actively transform visual states rather than merely inspect them. However, existing multimodal tool-use agents are mostly optimized for perception, search, or domain-specific editing, and lack large-scale supervision for executable image-creation trajectories. In this paper, we introduce CanvasCraft, a large-scale multimodal tool-use dataset for complex image creation and editing, and \textbf{CanvasAgent}, a tool-augmented multimodal agent that learns to orchestrate heterogeneous visual tools through multi-turn inte
    
[^361]: FLUX3D：基于扩散对齐稀疏表示的高保真3D高斯生成

    FLUX3D: High-Fidelity 3D Gaussian Generation with Diffusion-Aligned Sparse Representation

    [https://arxiv.org/abs/2606.24874](https://arxiv.org/abs/2606.24874)

    FLUX3D通过提出扩散对齐结构化潜在表示（DA-SLAT）和稀疏结构感知的扩散框架，解决了稀疏体素表示中重建线索被抑制及2D-3D跨模态对齐困难的问题，实现了高保真的图像到3D高斯泼溅生成。

    

    稀疏体素表示已成为图像到3D高斯泼溅（3DGS）生成的可扩展基础，然而现有方法由于两个结构性瓶颈而难以保留输入图像的高频视觉细节：由判别性2D特征构建的稀疏体素潜在表示抑制了重建线索，而标准扩散变换器无法有效将密集的2D图像token与稀疏的3D体素潜在表示对齐。为解决这些问题，我们提出了FLUX3D，这是一个可扩展的图像到3DGS框架，在生成过程中同时提升表示学习和跨模态对齐能力。我们首先重新审视了基于稀疏体素的3D表示学习中的2D特征选择问题，提出了扩散对齐结构化潜在表示（DA-SLAT），并将其与仅解码器架构相结合，以提高3DGS重建的保真度。我们还设计了一个稀疏结构感知的扩散框架，该框架集成了稀疏结构多……

    arXiv:2606.24874v2 Announce Type: replace-cross  Abstract: Sparse voxel representation has emerged as a scalable foundation for image-to-3D Gaussian Splatting (3DGS) generation, yet current methods struggle to preserve high-frequency visual details of input images due to two structural bottlenecks: sparse voxel latents built from discriminative 2D features suppress reconstructive cues, and standard diffusion transformers cannot effectively align dense 2D image tokens with sparse 3D voxel latents. To address these issues, we propose FLUX3D, a scalable image-to-3DGS framework that boosts both representation learning and cross-modal alignment during generation. We first revisit 2D feature selection for sparse-voxel-based 3D representation learning, propose Diffusion-Aligned Structured Latents (DA-SLAT) and couple it with a decoder-only architecture to improve 3DGS reconstruction fidelity. We also design a sparse-structure-aware diffusion framework, which integrates the Sparse-structure Mu
    
[^362]: 编码智能体的贝叶斯控制

    Bayesian Control for Coding Agents

    [https://arxiv.org/abs/2606.24453](https://arxiv.org/abs/2606.24453)

    该论文将编码智能体的工具编排形式化为代价敏感的序贯假设检验，通过维护正确性信念的贝叶斯控制器动态决策是否收集证据、改进候选、验证或停止，在验证昂贵且评判器不完美的场景下价值最大，其信念状态还可提供优于现有基线的可解释正确性评分。

    

    现代编码智能体将大语言模型生成器与各种工具相结合，包括廉价的诊断工具和昂贵的验证器。工具使用决策通常由编排器控制，而这些编排器往往采用固定规则并忽略不确定性。我们将编排问题形式化为代价敏感的序贯假设检验：一个贝叶斯控制器维护对候选方案正确性的信念，并动态决定是收集更多证据、改进候选方案、进行验证还是停止。在六个生成器和九个编码基准上的实验表明，当验证代价高昂且评判器信息量大但并不完美时，贝叶斯控制的价值最为突出。除控制之外，信念状态还能产生一个可解释的正确性评分，在不确定性量化方面优于基于token概率和原始工具成功率的基线方法。

    arXiv:2606.24453v2 Announce Type: replace  Abstract: Modern coding agents pair LLM generators with various tools, including cheap diagnostics and expensive verifiers. The tool-use decisions are typically governed by orchestrators that often use fixed rules and ignore uncertainty. We formulate orchestration as cost-sensitive sequential hypothesis testing: a Bayesian controller maintains a belief over candidate correctness and dynamically decides whether to gather more evidence, refine the candidate, verify it, or stop. Across six generators and nine coding benchmarks, Bayesian control proves to be most valuable when verification is costly and critics are informative but imperfect. Beyond control, the belief state yields an interpretable correctness score that outperforms token-probability and raw tool-success baselines for uncertainty quantification.
    
[^363]: 扩散积分梯度：可控路径生成实现灵活特征归因

    Diffusion Integrated Gradients: Controllable Path Generation for Flexible Feature Attribution

    [https://arxiv.org/abs/2606.22314](https://arxiv.org/abs/2606.22314)

    本文提出扩散积分梯度，将归因路径生成重新表述为条件生成建模问题，通过扩散模型学习 Stick-Breaking 过程生成的路径分布，并利用引导采样嵌入用户指导，从而实现可控且高质量的特征归因。

    

    基于路径的归因方法（如积分梯度）因其强大的公理化性质以及通过沿从基线到输入的路径积分梯度来将模型预测归因于输入特征的有效性而被广泛采用。然而，归因路径的选择在很大程度上影响解释的质量，而现有方法依赖于固定的或手工设计的路径，这些路径常常产生噪声较大或失真的归因结果。为了解决这一局限性，我们提出了扩散积分梯度，这是一种将路径生成重新表述为条件生成建模问题的新方法。DiffIG 首先训练一个扩散模型来学习由 Stick-Breaking 过程生成的路径分布，然后采用引导采样在采样过程中嵌入用户指导。我们证明了 DiffIG 在定量评估上达到或超越了现有的基于路径的方法，实现了可感知的……

    arXiv:2606.22314v3 Announce Type: replace-cross  Abstract: Path-based attribution methods such as Integrated Gradients (IG) are widely adopted for their strong axiomatic properties and effectiveness in attributing model predictions to input features by integrating gradients along a path from a baseline to the input. However, the choice of the attribution path largely affects the quality of explanations, and existing approaches rely on fixed or hand-crafted paths that often produce noisy or distorted attributions. To address this limitation, we propose Diffusion Integrated Gradients (DiffIG), a novel method that reformulates path generation as a conditional generative modeling problem. DiffIG first trains a diffusion model to learn a distribution over paths generated from a Stick-Breaking Process, then employs guided sampling to embed user guidance during the sampling procedure. We demonstrate that DiffIG quantitatively matches or outperforms existing path-based methods, achieving perce
    
[^364]: 分析针对智能体AI系统模型引导自动化攻击的防御性误导策略

    Analyzing Defensive Misdirection Against Model-Guided Automated Attacks on Agentic AI Systems

    [https://arxiv.org/abs/2606.20470](https://arxiv.org/abs/2606.20470)

    本文通过概率模型分析发现传统“检测-拦截”防御会随攻击查询预算增长使攻击成功率趋近于1，并提出“检测-误导”防御策略，通过向检测到的恶意交互返回受控的不可操作响应来诱使攻击者的自动化评判器产生假阳性错误。

    

    智能体AI系统越来越依赖语言模型组件来解释指令、处理外部数据、调用工具以及与其他智能体进行协调。这些能力使得提示注入和越狱攻击的后果更加严重，尤其是当攻击者采用模型引导的自动化手段来扩展探测、提示优化和响应评估时。本工作通过一个涵盖目标系统、其防御机制以及攻击者自动化评判器的概率模型，分析了由此产生的攻防对抗场景。我们的分析表明，传统的“检测-拦截”防御机制会随着查询预算的增长使攻击成功率（ASR）趋近于1，因为可预测的拒绝响应会为自动化搜索提供有用的反馈。随后，我们研究了“检测-误导”策略，即对检测到的恶意交互返回受控的、不可操作的响应，旨在诱使攻击者的评判器产生假阳性错误。

    arXiv:2606.20470v3 Announce Type: replace-cross  Abstract: Agentic AI systems increasingly rely on language-model components to interpret instructions, process external data, invoke tools, and coordinate with other agents.   These capabilities make prompt-injection and jailbreak attacks more consequential, especially as attackers adopt model-guided automation to scale probing, prompt refinement, and response evaluation.   This work analyzes the resulting attack-defense setting through a probabilistic model of a target system, its defense mechanism, and the attacker's automated judge.   Our analysis shows that conventional detect-and-block defenses can allow attacker success rate (ASR) to approach one as the query budget grows, since predictable refusals provide useful feedback to automated search.   We then examine detect-and-misdirect, where detected malicious interactions receive controlled, non-operational responses designed to induce false-positive errors in the attacker's judge.  
    
[^365]: RTSGameBench：评估视觉语言模型在游戏环境中的战略推理能力

    RTSGameBench: Evaluating VLMs for Strategic Reasoning in Game Environments

    [https://arxiv.org/abs/2606.18950](https://arxiv.org/abs/2606.18950)

    提出了基于即时战略游戏Beyond All Reason的RTSGameBench基准，通过多样化完整对局、诊断性小游戏和自进化框架，全面评估视觉语言模型在多智能体环境下的战略推理能力。

    

    视觉语言模型在多智能体环境中的战略推理方面往往表现不佳，即需要在不确定性下做出决策，同时与其他智能体协作并适应其行为。即时战略（RTS）游戏可以作为这一能力的天然测试平台，因为它要求在部分可观测条件下进行长程规划、与盟友协作以及针对对手进行适应调整。然而，现有的RTS基准测试覆盖的智能体配置有限，缺乏针对不同战略需求的受控评估，且局限于固定场景。为了弥补这些不足，我们提出了RTSGAMEBENCH，该基准构建于即时战略游戏Beyond All Reason之上，其更大的规模使战略空间超越了以往的测试平台。在RTSGAMEBENCH中，我们提供了跨多种完整对局的全面评估、各自侧重某一核心战略需求的诊断性小游戏，以及通过自进化框架将自由形式查询转化为新小游戏的可扩展评估覆盖。

    arXiv:2606.18950v5 Announce Type: replace  Abstract: Vision-Language Models (VLMs) often struggle with strategic reasoning in a multi-agent setting, i.e., deciding under uncertainty while coordinating with and adapting to other agents. Real-time strategy (RTS) games can be a natural testbed for this capability, requiring long-horizon planning, coordination with allies, and adaptation to opponents under partial observability. But existing RTS benchmarks cover limited agent configurations, lack controlled evaluation across distinct strategic demands, and remain confined to fixed scenarios. To address these gaps, we propose RTSGAMEBENCH, built on Beyond All Reason, an RTS game whose larger scale broadens the strategic space beyond prior testbeds. In RTSGAMEBENCH, we offer holistic evaluation across diverse full-game matchups, diagnostic mini-games each emphasizing a focal strategic demand, and extensible coverage via a self-evolving framework that turns free-form queries into new mini-gam
    
[^366]: CV-Arena：一个融合人机协作偏好的指令式计算机视觉问题求解开放基准

    CV-Arena: An Open Benchmark for Instructional Computer Vision Problem Solving with Human-AI Collaborative Preferences

    [https://arxiv.org/abs/2606.00931](https://arxiv.org/abs/2606.00931)

    本文提出CV-Arena开放基准，将指令式计算机视觉问题求解定义为图像编辑的更广泛形式，包含1.2万对高分辨率真实图像指令对、覆盖16种任务类型，并通过CogRetriever双轨检索筛选流水线与人机协作偏好构建而成。

    

    指令引导的图像编辑正在成为视觉工作的通用界面，然而现有基准对专业工作流程中遇到的多样化真实图像任务覆盖不均衡。本文将指令式计算机视觉问题求解定义为图像编辑的一种更广泛的表述形式：给定一张真实输入图像和一条自然语言指令，系统必须生成一个编辑后的输出，该输出既要实现所要求的变换，又要满足明确的保留性、几何、物理和可用性约束。我们提出了CV-Arena，一个旨在评估专业编辑任务中这种能力的开放基准。CV-Arena包含1.2万对高分辨率真实图像指令对，涵盖16种基于指令的视觉任务类型，采用CogRetriever构建，这是一个双轨检索与筛选流水线，结合了定向网络搜索、智能体查询优化、验证和可追溯性。为评估……

    arXiv:2606.00931v2 Announce Type: replace-cross  Abstract: Instruction-guided image editing is becoming a general interface for visual work, yet existing benchmarks provide uneven coverage of the diverse real-image tasks encountered in professional workflows. Here, we define instructional computer vision problem solving as a broader formulation of image editing: given a real input image and a natural-language instruction, a system must produce an edited output that realizes the requested transformation while satisfying explicit preservation, geometric, physical, and usability constraints. We introduce CV-Arena, an open benchmark designed to evaluate this capability in professional editing tasks. CV-Arena contains 12K high-resolution real-image instruction pairs spanning 16 instruction-based visual task types, constructed using CogRetriever, a dual-track retrieval-and-curation pipeline that combines targeted web search, agentic query refinement, verification, and traceability. To evalua
    
[^367]: 偏好形状的期望超体积与R2改进：精确计算与单调性

    Preference-Shaped Expected Hypervolume and R2 Improvement: Exact Computation and Monotonicity

    [https://arxiv.org/abs/2605.28746](https://arxiv.org/abs/2605.28746)

    本文精确刻画了贝叶斯多目标优化中，哪些偏好变换能保持期望超体积改进（EHVI）与期望R2改进准则的精确可计算性、Pareto兼容性和单调性，并揭示了两个指标族背后的几何结构差异。

    

    本文研究贝叶斯多目标优化中偏好形状的期望改进准则。我们考虑了两个常用于相似算法目的、但在几何上不同的指标族：超体积指标基于一个“反乌托邦”参考点，度量目标空间中被支配的体积；而R2指标基于一个“乌托邦”点，通过加权切比雪夫标量化包络来评估近似集合。本文的目的在于精确刻画哪些偏好变换能够保持精确可计算性、Pareto兼容性和单调性等性质，而哪些变换会改变底层的几何结构。在超体积方面，我们通过Deng表示重新审视经典的期望超体积改进（EHVI），在合意性坐标系中提出了乘积密度加权的EHVI，将基于锥的EHVI视为经过线性锥变换后的普通EHVI，并分别……

    arXiv:2605.28746v3 Announce Type: replace-cross  Abstract: This paper studies preference-shaped expected improvement criteria for Bayesian multiobjective optimization. We consider two indicator families which are often used for similar algorithmic purposes, but which are geometrically different. The hypervolume indicator is based on a dystopian reference point and measures dominated volume in objective space. The R2 indicator is based on a utopian point and evaluates approximation sets through weighted Tchebycheff scalarization envelopes. The purpose of the paper is to make precise which preference transformations preserve exact computation, Pareto compatibility, and monotonicity properties, and which transformations change the underlying geometry. On the hypervolume side, we revisit canonical EHVI through the Deng representation, formulate product-density weighted EHVI in desirability coordinates, discuss cone-based EHVI as ordinary EHVI after a linear cone transformation, and separat
    
[^368]: FRED：面向水淹道路环境的多模态自动驾驶数据集

    FRED: A Multi-Modal Autonomous Driving Dataset for Flooded Road Environments

    [https://arxiv.org/abs/2605.22018](https://arxiv.org/abs/2605.22018)

    FRED是首个专门针对道路水危害场景的多模态自动驾驶数据集，提供相机、激光雷达和IMU/GNSS数据及语义标签，支持水危害检测方法的训练与评估。

    

    据我们所知，水淹道路环境数据集（FRED）是首个专门针对道路上水危害场景进行数据收集的多模态自动驾驶数据集。该数据集包含来自230万像素FLIR Blackfly USB3相机的图像、来自Ouster OS1-64激光雷达的64线360度点云，以及经过Geoflex RTK GNSS校正的iXblue ATLANS-C惯性测量单元（IMU）数据，数据采集自五个不同地点，涵盖了洪水事件发生期间和之后的情况。数据以两种格式发布：一种是便于与现有数据工具集成的KITTI风格格式，另一种是可直接回放车辆数据采集过程的RTMaps格式。我们提供了语义标签，以支持单传感器和多传感器融合方法在水危害检测方面的训练与评估。此外，数据集还提供位置和速度信息，以及在干燥条件下采集的数据，以支持基于定位的方法开发。

    arXiv:2605.22018v3 Announce Type: replace-cross  Abstract: The Flooded Road Environments Dataset (FRED) is, to our knowledge, the first multi-modal autonomous driving dataset specifically targeting the collection of data from scenarios involving water hazards on the road. The dataset contains images from a 2.3 MP FLIR Blackfly USB3 camera, 64-beam 360 degree point clouds from an Ouster OS1-64 LiDAR, and data from an iXblue ATLANS-C IMU corrected by a Geoflex RTK GNSS, from five separate locations captured both during and after flooding events. The data has been released in two formats: a KITTI-style format for easy integration with existing data tools, and the RTMaps format for direct replay of the vehicle's data capture. We provide semantic labels to enable the training and evaluation of both single-sensor and sensor-fusion methods for water hazard detection. Position and velocity, as well as data captured under dry conditions, are provided to enable the development of location-based 
    
[^369]: 通过归纳逻辑迈向连贯的机制可解释性

    Towards Coherent Mechanistic Interpretability through Inductive Logic

    [https://arxiv.org/abs/2605.21303](https://arxiv.org/abs/2605.21303)

    提出ILoC方法，利用归纳逻辑编程从电路中学习模型无关的逻辑假设，使机制可解释性发现能够跨模型比较、复用并可证明其泛化关系。

    

    机制可解释性中的电路分析用于识别负责特定模型行为的组件。然而，电路发现的模型特定性质限制了对其进行的系统性比较、组织与复用。我们提出了ILoC（Inductive Logic for Circuits，电路的归纳逻辑），它基于模型无关的属性，使用归纳逻辑编程从发现的电路中学习逻辑假设。每个假设可以跨模型进行评估，以识别满足该假设的组件。同一逻辑表示还支持对独立学习到的假设之间的泛化关系进行证明。我们在来自四个模型家族的10个Transformer模型上，对11种行为评估了ILoC。在每一个模型中，移除由在其他模型中学到的假设所识别的组件，比随机移除或同层移除更能降低电路性能。在200个独立学习的假设中，共证明了550个包含关系。从……学习的假设（摘要在此处截断）

    arXiv:2605.21303v2 Announce Type: replace-cross  Abstract: Circuit analysis in mechanistic interpretability identifies components responsible for specific model behaviours. However, the model-specific nature of circuit findings limits their systematic comparison, organisation and reuse. We propose ILoC (Inductive Logic for Circuits), which learns logical hypotheses from discovered circuits using inductive logic programming over model-independent properties. Each hypothesis can be evaluated across models to identify the components that satisfy it. The same logical representation supports proofs of generalisation between independently learned hypotheses. We evaluate ILoC on 11 behaviours and 10 Transformer models from four families. In every model, removing components identified by hypotheses learned in another model reduces circuit performance more than random or same-layer removals. Among 200 independently learned hypotheses, 550 containment relations are proven. Hypotheses learned fro
    
[^370]: 超越准确率：EEG基础模型的鲁棒性、可解释性与表达能力

    Beyond Accuracy: Robustness, Interpretability and Expressiveness of EEG Foundation Models

    [https://arxiv.org/abs/2605.17562](https://arxiv.org/abs/2605.17562)

    本研究超越传统的干净数据准确率评估，从鲁棒性、可解释性和表达能力三个维度系统评估了六个EEG基础模型，发现没有任何单一模型能在所有失效模式下占优，且模型的归因总体集中于符合已知神经生理学的任务相关脑区。

    

    arXiv:2605.17562v2 公告类型：replace-cross。摘要：EEG基础模型（EEG-FMs）此前主要在干净、分布内的准确率上进行评估，显示出相较于有监督基线仅有的适度提升以及较弱的冻结表征能力。本研究通过在十个数据集上评估六个EEG基础模型和一个有监督基线，从三个分析层面检验这些结论在干净准确率之外是否依然成立：（i）鲁棒性：我们施加了测试时扰动，包括加性噪声、随机及基于区域的通道丢弃，以及特定区域的噪声注入。我们的分析表明，没有任何单一模型能在所有失效模式下占据优势。对噪声最鲁棒的模型在通道丢弃下却是最脆弱的模型之一，而且当通道被直接移除而非零填充时，大部分通道丢弃带来的脆弱性会消失。（ii）可解释性：通过在EEG基础模型中使用归因方法，我们发现这些模型总体上将相关性集中于与已知神经生理学一致的任务相关脑区。

    arXiv:2605.17562v2 Announce Type: replace-cross  Abstract: EEG foundation models (EEG-FMs) have been evaluated predominantly on clean, in-distribution accuracy, demonstrating modest gains over supervised baselines and weak frozen representations. This study examines whether these conclusions hold beyond clean accuracy by evaluating six EEG-FMs and a supervised baseline across ten datasets along three layers of analysis: (i) Robustness: we apply test-time perturbations including additive noise, random and region-based channel dropout and region-specific noise injection. Our analyses show that no single model dominates all failure modes. The most noise-robust model is among the most fragile under channel dropout and much of the dropout fragility disappears when channels are removed rather than zero-padded. (ii) Interpretability: using attribution methods in EEG-FMs, we show that models broadly concentrate relevance on task-appropriate brain regions consistent with known neurophysiology. 
    
[^371]: CAPS：面向高效并行推理的级联自适应成对选择

    CAPS: Cascaded Adaptive Pairwise Selection for Efficient Parallel Reasoning

    [https://arxiv.org/abs/2605.15513](https://arxiv.org/abs/2605.15513)

    CAPS 通过在证据轴（阅读候选解的多少）和分布轴（比较如何在候选池中分布）上自适应分配验证计算，构建级联式成对选择流程，大幅降低并行推理中成对自验证的 token 成本。

    

    并行推理是大语言模型中最有效的测试时扩展（test-time scaling）方法之一，其中生成器采样大量候选解，由聚合器选出最优者，而成对自验证已成为其最强的聚合原语。然而成对验证代价高昂：每次判断都需完整读取两个候选解，且现有方法无论比较是否包含有效信息，都会对每个问题执行数十次此类判断。我们提出 CAPS（级联自适应成对选择），这是一个仅用于推理阶段的框架，它沿两个正交的维度非均匀地分配验证器计算资源：证据维度，自适应调整裁判对每个候选解的阅读量；分布维度，自适应调整比较在候选池中的分配方式。CAPS 将这两者实例化为一个带有可选救援子程序的四阶段级联流程，并给出了验证器 token 成本的闭式表达式……（原摘要在此处被截断）

    arXiv:2605.15513v2 Announce Type: replace  Abstract: Parallel reasoning, where a generator samples many candidate solutions and an aggregator selects the best, is one of the most effective forms of test-time scaling in large language models, and pairwise self-verification has become its strongest aggregation primitive. Yet pairwise verification carries a heavy cost: each judgment reads two complete solutions in full, and existing methods perform tens of such judgments per problem regardless of whether the comparison is informative. We introduce CAPS (Cascaded Adaptive Pairwise Selection), an inference-only framework that allocates verifier compute non-uniformly along two orthogonal axes: an evidence axis that adapts how much of each candidate the judge sees, and a distribution axis that adapts how comparisons are spread across the pool. CAPS instantiates these into a four-stage cascade with an optional rescue subroutine, and admits a closed-form verifier-token cost in which the per-can
    
[^372]: SimPersona：从原始点击流中学习离散买家画像，用于接地气的电商智能体

    SimPersona: Learning Discrete Buyer Personas from Raw Clickstreams for Grounded E-Commerce Agents

    [https://arxiv.org/abs/2605.14205](https://arxiv.org/abs/2605.14205)

    SimPersona 框架利用行为感知的 VQ-VAE 从原始点击流中学习离散买家类型，并将其转化为紧凑的画像标记注入 LLM 智能体，使电商智能体能够模拟异质化的真实买家群体行为，而非单一的“平均买家”策略。

    

    基于大语言模型（LLM）的网络智能体能够浏览真实的线上商店，但往往退化为单一的“平均买家”策略，无法捕捉真实买家群体的异质性与分布特性。现有的个性化方法依赖于手工设计的、基于提示词的画像，这类画像脆弱、难以扩展，且无法忠实刻画群体层面的行为。我们提出 SimPersona，一个从历史流量中学习离散买家类型，并将其以紧凑的画像标记形式提供给 LLM 智能体的框架。从原始点击流出发，一个行为感知的向量量化变分自编码器（VQ-VAE）诱导出离散的买家类型空间，捕捉真实买家行为的统计结构以及特定商家的群体分布。每种买家类型映射到一个专用的画像标记，智能体在真实浏览轨迹上结合这些标记进行微调。在推理阶段，每个合成买家被分配一个标记，其……

    arXiv:2605.14205v3 Announce Type: replace  Abstract: Large language model (LLM)-based web agents can navigate live storefronts, yet often collapse to a single average buyer policy, failing to capture the heterogeneous, distributional nature of real buyer populations. Existing personalization relies on hand-crafted prompt-based personas that are brittle, hard to scale, and unable to faithfully represent population-level behavior. We introduce SimPersona, a framework that learns discrete buyer types from historical traffic and exposes them to LLM agents as compact persona tokens. From raw clickstreams, a behavior-aware vector-quantized variational autoencoder (VQ-VAE) induces a discrete buyer-type space capturing the statistical structure of real buyer behavior and merchant-specific population distributions. Each buyer type maps to a dedicated persona token, and the agent is fine-tuned with these tokens on real browsing traces. At inference, each synthetic buyer is assigned a token with 
    
[^373]: 归一化残差网络中缩放行为的定性测试风险机制

    A Qualitative Test-Risk Mechanism for Scaling Behavior in Normalized Residual Networks

    [https://arxiv.org/abs/2605.08297](https://arxiv.org/abs/2605.08297)

    本文提出了一个统一理论框架，将归一化残差网络深度扩展带来的缩放行为分解为表示增益、优化增益和泛化迁移，并证明了在零初始化一阶下降条件下扩展后的模型能以高概率获得严格更优的测试风险。

    

    缩放行为，即测试性能通常随着模型规模和数据量的增加而提升，是现代深度学习中的核心经验现象，但其理论基础仍不完整。在本文中，我们研究归一化残差网络中的深度扩展问题：从一个在旧假设类中训练好的模型出发，我们在中间层插入一个新的残差块，并探讨这种扩展何时能够带来可证明的测试风险改进。我们开发了一个统一框架，将该问题分解为表示增益、优化增益和泛化迁移三个部分。首先，在零初始化附近的一阶下降条件下，我们证明扩展后的假设类以高概率包含一个辅助跳板模型，其测试风险严格小于原始模型。其次，在针对后归一化残差架构量身定制的范数控制条件下，我们建立了基于范数的R……

    arXiv:2605.08297v2 Announce Type: replace-cross  Abstract: The scaling behavior, in which test performance often improves as model size and data increase, is a central empirical phenomenon in modern deep learning, yet its theoretical basis remains incomplete. In this paper, we study depth expansion in normalized residual networks: starting from a trained model in an old hypothesis class, we insert a new residual block at an intermediate layer and ask when such an expansion can yield a provable improvement in test risk. We develop a unified framework that decomposes this question into representational gain, optimization gain, and generalization transfer. First, under a first-order descent condition near zero initialization, we prove that the expanded hypothesis class contains an auxiliary jumpboard model with strictly smaller test risk than the original model with high probability. Second, under norm control tailored to post-normalized residual architectures, we establish a norm-based R
    
[^374]: DECO：通过双重具身将珍爱的实体物品延伸为AI陪伴智能体

    DECO: Extending Cherished Physical Objects into AI Companion Agents through Dual Embodiment

    [https://arxiv.org/abs/2605.03882](https://arxiv.org/abs/2605.03882)

    提出双重具身陪伴框架DECO，使AI陪伴能够继承并延展用户与珍爱实体物品（如毛绒玩具）之间已有的情感纽带，在实验室研究和实地部署中均显著优于从零建立纽带的个性化纯数字AI陪伴。

    

    实体物品（如毛绒玩具）能够超越其物质属性，成为情感寄托并提供陪伴。即使物品本身无法作出回应，这种情感纽带仍可以通过触摸、个人意义和想象中的交流而建立。AI陪伴能够提供回应性和个性化，但通常需要从头建立情感纽带。我们研究了AI陪伴如何继承并延展用户与实体物品之间已有的情感纽带。一项形成性研究（N=9）提出了四项设计原则（忠实身份、校准能动性、环境化存在、互惠记忆），并由此塑造了我们的双重具身陪伴框架。我们将该框架实例化为DECO，用以创建实体陪伴物的数字具身。在一项被试内实验室研究（N=25）中，DECO在六项陪伴相关测量指标上的评分均高于个性化纯数字陪伴（均p<.01）。随后为期七天的实地部署（N=17）显示出持续的用户参与度。

    arXiv:2605.03882v3 Announce Type: replace-cross  Abstract: Physical objects (e.g., plush toys) can transcend materiality to become emotional anchors and provide companionship. These bonds can develop through touch, personal meaning, and imagined exchanges, even when objects do not respond on their own. AI companions offer responsiveness and personalization, but typically entail building bonds from scratch. We investigated how AI companions might inherit and extend users' existing bonds with physical objects. A formative study (N=9) informed four design principles (Faithful Identity, Calibrated Agency, Ambient Presence, Reciprocal Memory), shaping our Dual-Embodiment Companion Framework. We instantiated it as DECO to create digital embodiments of physical companions. In a within-subjects lab study (N=25), DECO was rated higher than a personalized digital-only companion on six companion-related measures (all p<.01). A subsequent seven-day field deployment (N=17) showed sustained engageme
    
[^375]: 理解具有全局读出的图神经网络的表达能力

    Understanding the Expressive Power of GNNs with Global Readout

    [https://arxiv.org/abs/2604.22870](https://arxiv.org/abs/2604.22870)

    本文研究了聚合-组合-读出图神经网络（ACR-GNN）的表达能力，证明标准求和聚合与全局读出足以表达无法在 C² 逻辑中刻画的一阶图性质，并提出了两种恢复ACR-GNN与 C² 逻辑可刻画性对应关系的自然途径。

    

    我们研究了基于消息传递的聚合-组合-读出图神经网络（ACR-GNN）的表达能力，特别关注该形式化框架所能表达的一阶（FO）性质。尽管对这一框架进行紧密的逻辑刻画仍是一个困难的开放问题，我们为此做出了两项贡献。第一，我们证明标准的求和聚合与求和读出足以使GNN在有向图和无向图上捕获无法在逻辑 C² 中表达的一阶性质。这加强了Hauke和Wałęga（2026）的已知结果，在他们的工作中聚合函数和读出函数是专门为此任务精心设计的。第二，我们识别出两种恢复ACR-GNN关于 C² 的可刻画性的自然方式：一种选择是限制局部聚合而不对全局读出施加任何限制，另一种是在度有界但规模无界的图上运行ACR-GNN。在这两种情况下（原文摘要在此截断）

    arXiv:2604.22870v2 Announce Type: replace-cross  Abstract: We study the expressive power of message-passing aggregate-combine-readout graph neural networks (ACR-GNNs). In particular, we focus on the first-order (FO) properties expressible by this formalism. While a tight logical characterisation remains a difficult open question, we make two contributions towards answering it. First, we show that standard sum aggregation and readout suffice for GNNs to capture FO properties that cannot be expressed in the logic $C^2$ on both directed and undirected graphs. This strengthens known results by Hauke and Wa{\l}\c{e}ga (2026) where aggregation and readout functions are specially crafted for the task. Second, we identify two natural ways of restoring characterisability (with regard to $C^2$) for ACR-GNNs. One option is to limit local aggregation without imposing restrictions on global readout, whilst the second is to run ACR-GNNs over graphs of bounded degree but unbounded size. In both cases
    
[^376]: 差分隐私模型合并

    Differentially Private Model Merging

    [https://arxiv.org/abs/2604.20985](https://arxiv.org/abs/2604.20985)

    该论文提出两种无需额外训练的后处理方法（随机选择与线性组合），可将一组具有不同隐私权衡的已有模型合并，生成满足任意目标差分隐私要求的新模型，并通过 Rényi 差分隐私核算精确刻画了隐私/效用权衡。

    

    在机器学习中，推理或部署阶段的隐私需求常常因政策、法规或用户偏好的变化而不断演变。在本工作中，我们旨在给定一组在同一数据集上以不同隐私/效用权衡训练得到的现有模型，无需额外训练即可构建一系列模型以满足任意目标差分隐私（DP）要求。我们提出了两种后处理技术，即随机选择和线性组合，以生成满足任意目标隐私参数的最终隐私模型。我们从 Rényi 差分隐私和隐私损失分布的视角，对一般问题以及私有均值估计问题提供了这些方法的隐私核算，其中在私有均值估计中我们精确刻画了隐私/效用权衡并比较了这两种机制。在实验方面，我们在多个模型以及合成……（摘要在此处截断）

    arXiv:2604.20985v3 Announce Type: replace-cross  Abstract: In machine learning, privacy requirements at inference or deployment time often evolve due to changing policies, regulations, or user preferences. In this work, we aim to construct a magnitude of models to satisfy any target differential privacy (DP) requirement without additional training, given a set of existing models trained on the same dataset with different privacy/utility tradeoffs. We propose two post-processing techniques, namely random selection and linear combination, to generate final private models satisfying any target privacy parameter. We provide privacy accounting of these approaches from the lens of R'enyi DP and privacy loss distributions on general problems, as well as on private mean estimation, where we precisely characterize the privacy/utility tradeoffs and compare the two mechanisms. Empirically, we demonstrate the effectiveness of our approaches and validate our analyses on several models and both synt
    
[^377]: 临床大语言模型中的语义忠实性、可读性与情感基调

    Semantic Fidelity, Readability, and Affective Tone in Clinical LLMs

    [https://arxiv.org/abs/2604.20791](https://arxiv.org/abs/2604.20791)

    该研究系统量化了通用型与医疗专用大语言模型在语义忠实性、可读性和情感基调上与临床标准的差距，发现共情导向提示可改善情感表达与可读性，而与医生协作改写则能实现最强的输出对齐效果。

    

    大型语言模型（LLM）在医疗健康领域的部署日益广泛，但其与临床沟通标准的一致性仍未得到充分量化。我们在结构化医学解释和真实医患互动场景中评估了通用型和医疗领域专用型LLM，分析其语义忠实性、可读性与情感共鸣。结果表明，GPT-5和Claude表现出比医生更多的极负面情感（最高达21.21% vs. 18.61%）以及更高的语言复杂度（FKGL最高达20.87 vs. 11.90）。面向共情的提示方法能够降低极端负面情感和语言复杂度（FKGL最多降低10.57分），但并不能提升语义忠实性。而与医生协作改写回答则带来最强的对齐效果（语义相似度最高达μ = 0.92），这得益于模型能够访问医生的原始文本，同时还改善了可读性并缓和了情感表达。在一项初步人类评估中（由一名专家和十名外行评分者参与），两者均未（原文在此处截断）……

    arXiv:2604.20791v2 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) are increasingly deployed in healthcare, yet their communicative alignment with clinical standards remains insufficiently quantified. We evaluate general-purpose and domain-specialized LLMs on structured medical explanations and real-world physician-patient interactions, analyzing semantic fidelity, readability, and affective resonance. GPT-5 and Claude show more Very Negative sentiment than physicians (up to 21.21% vs. 18.61%) and higher linguistic complexity (FKGL up to 20.87 vs. 11.90). Empathy-oriented prompting reduces extreme negativity and complexity (up to -10.57 FKGL points) without increasing semantic fidelity. Collaborative rewriting of physician answers yields the strongest alignment (semantic similarity up to {\mu} = 0.92), reflecting access to the physician's text, while improving readability and tempering affect. In a preliminary human evaluation (one expert, ten lay raters), neither 
    
[^378]: 学习为边缘LLM服务缓存LoRA适配器与路由请求

    Learning to Cache LoRA Adapters and Route Requests for Edge LLM Serving

    [https://arxiv.org/abs/2604.16583](https://arxiv.org/abs/2604.16583)

    本文将边缘LLM服务中LoRA适配器的缓存决策与请求路由联合建模为双时间尺度上下文老虎机问题，并提出了POLAR系列算法，在任意上下文和随机设置下分别提供了最坏情况保证与次线性遗憾界。

    

    arXiv:2604.16583v2 公告类型：replace-cross 摘要：大语言模型的边缘部署日益依赖轻量级LoRA适配器库，但GPU内存只能容纳其中一小部分，访问未驻留的适配器会带来额外的加载延迟。这构成一个双时间尺度的在线控制问题：在慢时间尺度上，系统选择哪些适配器保持驻留；在快时间尺度上，系统将每个请求路由到其上下文相关效用事先未知的适配器。这两个决策相互耦合：缓存决定了探索的成本，路由器决定了哪些适配器能获得反馈。我们将这一缓存与路由联合问题表述为双时间尺度上下文老虎机，并开发了三种算法。POLAR将缓存感知路由与固定周期缓存更新相结合，在任意上下文下提供最坏情况保证。POLAR+引入强制探索与周期加倍机制，在随机上下文下实现次线性遗憾……（摘要在此处截断）

    arXiv:2604.16583v2 Announce Type: replace-cross  Abstract: Edge deployment of large language models increasingly relies on libraries of lightweight LoRA adapters, yet GPU memory can hold only a small subset, and accessing non-resident adapters incurs additional loading latency. This creates a two-timescale online control problem: on a slow timescale, the system selects which adapters remain resident, while on a fast timescale it routes each request to an adapter whose context-dependent utility is unknown a priori. The two decisions are coupled: the cache determines the cost of exploration, and the router determines which adapters receive feedback. We formulate this joint caching-and-routing problem as a two-timescale contextual bandit and develop three algorithms. POLAR combines cache-aware routing with fixed-epoch cache updates and provides a worst-case guarantee under arbitrary contexts. POLAR+ incorporates forced exploration and epoch doubling to achieve sublinear regret under stoch
    
[^379]: BAAI心脏智能体：一种基于心脏磁共振成像进行心血管疾病自动推理与诊断的智能多模态智能体

    BAAI Cardiac Agent: An intelligent multimodal agent for automated reasoning and diagnosis of cardiovascular diseases from cardiac magnetic resonance imaging

    [https://arxiv.org/abs/2604.04078](https://arxiv.org/abs/2604.04078)

    该研究开发了BAAI心脏智能体，通过结合序列特异性专家模型、指南验证与自适应图像审查，实现了从心脏磁共振成像自动推理和诊断心血管疾病，在多中心评估中展现出优异的筛查性能（内部AUC达0.938-0.980）和射血分数测量准确性，且其生成的自适应报告获得不同资历放射科医生的广泛偏好。

    

    心脏磁共振（CMR）的解读需要整合来自多个序列的信息。我们开发了BAAI心脏智能体，将序列特异性专家模型与指南验证及自适应图像审查相结合。回顾性评估纳入了来自四家医院的2,789名患者，涵盖七种诊断类别以及2,984项检查中的16,843个检查-序列组合。疾病筛查在内部验证中获得了0.938-0.980的类别特异性受试者工作特征曲线下面积（AUC），外部验证为0.804-0.918。对于左心室射血分数，平均绝对误差和均方根误差分别为6.75和8.79个百分点（皮尔逊相关系数r = 0.904）。在204对配对检查中，六名放射科医生（两名初级、两名中级和两名高级）在各个经验组中均有52.5%-74.0%的检查更偏好自适应报告而非固定流程报告。中位数估计……（原文摘要此处截断）

    arXiv:2604.04078v2 Announce Type: replace-cross  Abstract: Cardiac magnetic resonance (CMR) interpretation integrates information across multiple sequences. We developed the BAAI Cardiac Agent combining sequence-specific expert models with guideline verification and adaptive image review. Retrospective evaluation included 2,789 patients from four hospitals, covering seven diagnostic categories and 16,843 examination-sequence combinations across 2,984 examinations. Disease screening yielded class-specific areas under the receiver operating characteristic curve (AUCs) of 0.938-0.980 internally and 0.804-0.918 externally. For left ventricular ejection fraction, mean absolute and root mean squared errors were 6.75 and 8.79 percentage points, respectively (Pearson r = 0.904). Across 204 paired examinations, six radiologists (two junior, two mid-career and two senior) preferred adaptive reports over fixed-pipeline reports in 52.5-74.0% of examinations across experience groups. Median estimat
    
[^380]: AViS-Mamba：面向暴力检测的音频状态空间动力学的自适应视觉引导

    AViS-Mamba: Adaptive Visual Steering of Audio State-Space Dynamics for Violence Detection

    [https://arxiv.org/abs/2604.03329](https://arxiv.org/abs/2604.03329)

    该论文提出AViS-Mamba音视频架构，让视觉流通过调制向量和路由门控直接引导音频编码器的状态空间时序动态，并配合自适应AV-InfoNCE对比目标，显著提升遮挡、远距离等困难场景下的暴力检测效果。

    

    当人物交互距离遥远、被遮挡或仅部分可见时，基于视频的自动暴力检测面临挑战。音频可以提供补充证据，但音频本身可能缺失、被配音或被噪声主导，因此核心问题不在于是否使用音频，而在于视觉证据应如何塑造音频的时序处理。我们提出了AViS-Mamba，这是一种基于Mamba的音视频架构，其中视觉流直接主导音频流。在每个音频编码器层，紧凑的视觉表示产生一个调制向量，用于调节编码器的时序算子，同时设置一个路由门控来调节这种干预的强度。与在特征提取后进行融合或重新加权不同，AViS-Mamba让视觉上下文直接塑造音频编码器本身的时序动态。我们进一步提出了自适应AV-InfoNCE，这是一种对比学习目标，用于学习平衡音频到视频与视频到音频之间的对齐……

    arXiv:2604.03329v3 Announce Type: replace-cross  Abstract: Video-based automatic violence detection is challenging when interactions are distant, occluded, or only partially visible. Audio can offer complementary evidence but may itself be absent, dubbed, or dominated by noise, so the central question is not whether to use audio but how visual evidence should shape its temporal processing. We introduce AViS-Mamba, an audiovisual Mamba-based architecture in which the visual stream directly governs the audio stream. At each audio encoder layer, a compact visual representation produces a modulation vector that conditions the encoder's temporal operators, together with a routing gate that regulates the strength of this intervention. Rather than fusing or reweighting features after extraction, AViS-Mamba lets visual context shape the temporal dynamics of the audio encoder itself. We further propose Adaptive AV-InfoNCE, a contrastive objective that learns to balance the audio-to-video and vi
    
[^381]: Echoes：一个语义对齐的音乐深度伪造检测数据集

    Echoes: A semantically-aligned music deepfake detection dataset

    [https://arxiv.org/abs/2603.23667](https://arxiv.org/abs/2603.23667)

    Echoes是一个语义对齐的音乐深度伪造检测数据集，包含4468首由十个AI音乐系统生成、与真实音频语义对齐的曲目，是目前最具挑战性的基准数据集，现有数据集训练的检测器在其上迁移性能较差。

    

    我们推出了Echoes，这是一个用于音乐深度伪造检测的新数据集，旨在现实且生成提供者多样化的条件下训练和基准测试检测器。Echoes包含4,468首曲目（共131小时音频），涵盖多种音乐流派（流行、摇滚、电子），并包括由十个流行的AI音乐生成系统生成的内容。为防止捷径学习并促进稳健的泛化能力，该数据集被有意构建得具有挑战性，强制实现伪造音频与真实参考音频之间的语义级对齐。这种对齐是通过直接以真实波形或歌曲描述符为条件来生成音频样本而实现的。我们使用最先进的Wav2Vec2 XLS-R 2B表示，在跨数据集设置下将Echoes与三个现有的AI生成音乐数据集进行对比评估。结果表明：(i) Echoes是最难的域内数据集；(ii) 在现有数据集上训练的检测器迁移性能较差。

    arXiv:2603.23667v4 Announce Type: replace-cross  Abstract: We introduce Echoes, a new dataset for music deepfake detection designed for training and benchmarking detectors under realistic and provider-diverse conditions. Echoes comprises 4,468 tracks (131 hours of audio) spanning multiple genres (pop, rock, electronic), and includes content generated by ten popular AI music generation systems. To prevent shortcut learning and promote robust generalization, the dataset is deliberately constructed to be challenging, enforcing semantic-level alignment between spoofed audio and bona fide references. This alignment is achieved by conditioning generated audio samples directly on bona-fide waveforms or song descriptors. We evaluate Echoes in a cross-dataset setting against three existing AI-generated music datasets using state-of-the-art Wav2Vec2 XLS-R 2B representations. Results show that (i) Echoes is the hardest in-domain dataset; (ii) detectors trained on existing datasets transfer poorly
    
[^382]: P²O：策略与提示的联合优化

    P^2O: Joint Policy and Prompt Optimization

    [https://arxiv.org/abs/2603.21877](https://arxiv.org/abs/2603.21877)

    P²O通过将连续策略更新与离散提示演化交替进行，利用GEPA为困难样本演化推理提示并通过上下文蒸馏内化轨迹，有效解决了RLVR中的优势塌缩问题，在六个基准测试上的平均准确率最高超越GRPO基线7.9个百分点。

    

    可验证奖励强化学习（RLVR）能够增强大语言模型（LLM）的推理能力，但存在优势塌缩问题：当一个查询的所有采样结果获得相同奖励时，组方差消失，这在困难样本上危害最大，而扩大采样预算的收益甚微。我们提出策略与提示联合优化方法（P²O），通过将连续的策略更新与离散的提示演化交替进行来缓解这种塌缩。P²O通过成功率阈值挖掘困难样本，使用GEPA为这些样本演化推理提示，并通过上下文蒸馏将引出的轨迹内化——该方法在原始查询下对每条轨迹进行优化，从而消除了推理时的提示需求，同时采用上下文比率掩码（CRM）过滤极端似然比。P²O恢复了关键的优势信号，在六个保留基准测试上的平均准确率最高超过GRPO基线7.9个百分点。

    arXiv:2603.21877v5 Announce Type: replace-cross  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR) enhances Large Language Model (LLM) reasoning but suffers from advantage collapse: when all rollouts of a query receive identical rewards, the group variance vanishes, most damagingly on hard samples, where scaling rollout budgets yields little. We introduce Joint Policy and Prompt Optimization (P$^2$O) to mitigate this collapse by alternating continuous policy updates with discrete prompt evolution. P$^2$O mines hard samples with a success-rate threshold, evolves reasoning prompts for them with GEPA, and internalizes the elicited trajectories via context distillation, which optimizes each trajectory under the original query and thus removes inference-time prompting, with a Context Ratio Mask (CRM) filtering out extreme likelihood ratios. P$^2$O restores critical advantage signals and surpasses the GRPO baseline by up to 7.9 points in average accuracy on six held-out benchma
    
[^383]: RenderMem：将渲染作为空间记忆的读取操作

    RenderMem: Rendering as a Spatial Memory Read

    [https://arxiv.org/abs/2603.14669](https://arxiv.org/abs/2603.14669)

    RenderMem提出“渲染即空间记忆的读取操作”的新范式，通过维护3D场景表示并根据查询隐含的视角进行渲染生成视觉证据，使具身智能体无需修改现有视觉-语言模型架构即可实现视角条件下的空间推理。

    

    具身环境中的许多空间推理任务本质上依赖于视角。然而，现有的空间记忆系统主要围绕“观察到了什么”来组织记忆，而不是围绕“从哪里观察”来组织，这使得基于视角条件的推理变得困难。我们提出了RenderMem，这是一个建立在“渲染是空间记忆的读取操作”这一原理之上的空间记忆框架。RenderMem不存储观察结果，而是维护一个3D场景表示，并通过从查询所隐含的视角渲染场景来生成与查询条件相关的视觉证据。这使具身智能体能够直接从各种视角推理视线、可见性和物体的位置。RenderMem在架构上与现有视觉-语言模型兼容，无需对标准架构进行任何修改。在合成环境和真实环境中的实验均显示出一致的性能提升。

    arXiv:2603.14669v2 Announce Type: replace  Abstract: Many spatial reasoning tasks in embodied environments are inherently viewpoint-dependent. However, existing spatial memory systems primarily organize memory around what was observed rather than where it was observed from, making viewpoint-conditioned reasoning difficult. We introduce RenderMem, a spatial memory framework built on the principle that rendering is the read operation of spatial memory. Instead of storing observations, RenderMem maintains a 3D scene representation and generates query-conditioned visual evidence by rendering the scene from viewpoints implied by the query. This enables embodied agents to reason directly about line-of-sight, visibility, and position of objects from various perspectives. RenderMem is architecturally compatible with existing vision-language models, requiring no modification to standard architectures. Experiments in both synthetic and real-world environments show consistent improvements on view
    
[^384]: 面向流式对话即时回忆的主动式记忆

    Proactive Memory for Ad-Hoc Recall over Streaming Dialogues

    [https://arxiv.org/abs/2603.04885](https://arxiv.org/abs/2603.04885)

    该论文提出首个流式记忆评估基准STEM-Bench，揭示了检索式方法与全上下文模型之间的“保真度-效率困境”，并据此提出基于层次结构的主动记忆框架ProStream，使模型能够在无限流式对话中实现即时记忆回忆。

    

    现实世界的对话通常以无限流的形式展开，因此需要有界状态的记忆机制才能在无限时间范围内运行。然而，现有的“先读取后思考”式记忆与这一场景存在根本性的不匹配，因为它无法在对话流展开的过程中支持即时的记忆回忆。为探索这一挑战，我们提出了STEM-Bench，这是首个面向流式记忆评估的基准，包含超过1.4万个对话流中的问答对，在无限时间范围约束下评估感知保真度、时间推理和全局意识能力。在STEM-Bench上的初步分析揭示了一个关键的“保真度-效率困境”：基于检索的方法只能利用片段化的上下文，而全上下文模型则会带来无界的延迟。为解决这一问题，我们提出了ProStream，一个基于层次结构的流式对话主动记忆框架，它能够支持即时的记忆回忆。

    arXiv:2603.04885v3 Announce Type: replace  Abstract: Real-world dialogue usually unfolds as an infinite stream. It thus requires bounded-state memory mechanisms to operate within an infinite horizon. However, existing read-then-think memory is fundamentally misaligned with this setting, as it cannot support ad-hoc memory recall while streams unfold. To explore this challenge, we introduce \textbf{STEM-Bench}, the first benchmark for \textbf{ST}reaming \textbf{E}valuation of \textbf{M}emory. It comprises over 14K QA pairs in dialogue streams that assess perception fidelity, temporal reasoning, and global awareness under infinite-horizon constraints. The preliminary analysis on STEM-Bench indicates a critical textit{fidelity-efficiency dilemma}: retrieval-based methods use fragment context, while full-context models incur unbounded latency. To resolve this, we propose \textbf{ProStream}, a proactive memory framework for streaming dialogues built on a hierarchical structure. It enables ad
    
[^385]: 阶数是否重要：将鲁棒性定律与鲁棒泛化联系起来

    Does Order Matter : Connecting The Law of Robustness to Robust Generalization

    [https://arxiv.org/abs/2602.20971](https://arxiv.org/abs/2602.20971)

    本文针对任意数据分布（包括等周条件）首次显式建立了鲁棒性定律与鲁棒泛化误差之间的联系，表明鲁棒损失类 Rademacher 复杂度的界可以推出函数类 Lipschitz 性的界。

    

    Bubeck 和 Sellke 提出将鲁棒性定律与鲁棒泛化误差联系起来，并将其作为一个“奇妙的”开放问题。鲁棒性定律指出，过参数化是模型实现鲁棒插值（即函数需满足 Lipschitz 条件）的必要条件。Wu 等人将这一定律推广到任意数据分布，证明了 L = Ω(n^(1/d))。另一方面，鲁棒泛化研究的问题是：较小的鲁棒训练损失是否意味着较小的鲁棒测试损失。这一问题可以借助 Rademacher 复杂度等统计学习技术进行研究。相应地，鲁棒损失类 Rademacher 复杂度的界蕴含着函数类 Lipschitz 性的界。我们针对任意数据分布——包括 Bubeck 和 Sellke 所使用的等周条件——显式地将鲁棒性定律与鲁棒泛化误差联系起来。

    arXiv:2602.20971v4 Announce Type: replace-cross  Abstract: Bubeck and Sellke~\citep{bubeck2021universal} propose the connection between the law of robustness and robust generalization error as a \textit{fantastic} open problem. The Law of Robustness states that overparameterization is necessary for models to interpolate robustly, i.e., the function is required to be Lipschitz. Wu et al.~\citep{wu2023law} extend this law for arbitrary data distributions, proving L = \(\Omega(n^{1/d})\). Robust generalization, on the other hand, asks if small robust training loss implies small robust test loss. This can be studied using statistical learning techniques like Rademacher complexities. Accordingly, a bound on the Rademacher complexity of the robust loss class implies a bound on the Lipschitzness of the function class. We explicitly connect the law of robustness and robust generalization error for arbitrary data distributions -- including the isoperimetry conditions used by Bubeck and Sellke, 
    
[^386]: El Agente Gráfico（图形智能体）：面向科学智能体的语义执行运行时

    El Agente Gr\'afico: A Semantic Execution Runtime for Scientific Agents

    [https://arxiv.org/abs/2602.17902](https://arxiv.org/abs/2602.17902)

    该论文提出基于类型化图的语义执行运行时El Agente Gráfico，使单个任务级科学智能体在量子化学基准中以更低成本、更快速度超越多智能体架构，并可用轻量级System One模型Jev以99.6%的准确率替代LLM路由决策。

    

    基于大语言模型（LLM）构建的科学智能体需要一种一致的方式来管理跨计算与实验工具的状态。我们提出了El Agente Gráfico，一个语义执行运行时，它使用类型化图来强制执行可容许的状态转换、记录数据来源，并将模型判断置于明确的决策点上。在量子化学基准测试中，一个由LLM路由图驱动的任务级智能体比多智能体架构获得了更高的观察成功率，同时LLM API成本降低71–81%，平均执行时间缩短29–53%。与直接调用工具相比，图执行还减少了token使用量和费用。在记录的路由输入上，Jev（一个System One模型）匹配了LLM路由器99.6%的决策，且中位请求延迟和估计费用更低。案例研究展示了集成光谱学与金属有机框架（MOF）设计中的类型化状态传递、并行执行和跨会话持久化。

    arXiv:2602.17902v3 Announce Type: replace  Abstract: Scientific agents built on large language models (LLMs) need a consistent way to manage state across computational and experimental tools. We present El Agente Gr\'afico, a semantic execution runtime that uses typed graphs to enforce admissible transitions, record provenance and place model judgement at explicit decision points. In a quantum chemistry benchmark, one task-level agent with an LLM-routed graph achieved higher observed success rates than the multi-agent architecture, with 71--81% lower LLM API cost and 29--53% shorter mean execution times. Graph execution also reduced token use and fees relative to direct tool use. On recorded routing inputs, Jev, a System One model, matched 99.6% of the LLM router's decisions with lower median request latency and estimated fees. Case studies illustrated typed-state transfer, parallel execution and cross-session persistence in ensemble spectroscopy and metal-organic framework (MOF) desig
    
[^387]: 跨模态冲突下的全模态安全：脆弱性、动态机制与高效对齐

    Omni-Safety under Cross-Modality Conflict: Vulnerabilities, Dynamics Mechanisms, and Efficient Alignment

    [https://arxiv.org/abs/2602.10161](https://arxiv.org/abs/2602.10161)

    该论文通过模态-语义解耦原则构建AdvBench-Omni数据集，揭示了全模态大语言模型在跨模态交互中的安全脆弱性及“中层消解”动态机制，并提出基于奇异值分解提取黄金拒绝向量、配合轻量级适配器的OmniSteer对齐方法，将拒绝成功率从69.9%提升至91.2%的同时有效保留了模型通用能力。

    

    全模态大语言模型（OLLMs）极大地扩展了大语言模型的多模态能力，但同时也引入了跨模态安全风险。然而，目前对全模态交互中脆弱性的系统性理解仍然缺乏。为弥补这一空白，我们建立了模态-语义解耦原则，并构建了AdvBench-Omni数据集，该数据集揭示了OLLMs中存在的显著脆弱性。机制分析揭示了一种由拒绝向量幅度收缩驱动的“中层消解”现象，以及一种模态不变的纯拒绝方向的存在。受这些洞察启发，我们利用奇异值分解提取了一个黄金拒绝向量，并提出了OmniSteer方法，该方法使用轻量级适配器自适应地调节干预强度。大量实验表明，我们的方法不仅将针对有害输入的拒绝成功率从69.9%提升至91.2%，而且在很大程度上保留了模型的通用能力。

    arXiv:2602.10161v2 Announce Type: replace-cross  Abstract: Omni-modal Large Language Models (OLLMs) greatly expand LLMs' multimodal capabilities but also introduce cross-modal safety risks. However, a systematic understanding of vulnerabilities in omni-modal interactions remains lacking. To bridge this gap, we establish a modality-semantics decoupling principle and construct the AdvBench-Omni dataset, which reveals a significant vulnerability in OLLMs. Mechanistic analysis uncovers a Mid-layer Dissolution phenomenon driven by refusal vector magnitude shrinkage, alongside the existence of a modal-invariant pure refusal direction. Inspired by these insights, we extract a golden refusal vector using Singular Value Decomposition and propose OmniSteer, which utilizes lightweight adapters to modulate intervention intensity adaptively. Extensive experiments show that our method not only increases the Refusal Success Rate against harmful inputs from 69.9% to 91.2%, but also largely preserves g
    
[^388]: 迈向大语言模型行为与人类引用偏好的对齐

    Toward Aligning Large Language Model Behavior with Human Citation Preferences

    [https://arxiv.org/abs/2602.05205](https://arxiv.org/abs/2602.05205)

    本研究利用真实用户-LLM交互数据，考察了大语言模型识别“值得引用”内容的行为与人类引用偏好之间的对齐程度，发现模型与人类判断的一致性在不同主题和句子特征上存在显著差异。

    

    arXiv:2602.05205v2 公告类型： replace-cross 摘要： 大多数基于强大大型语言模型（LLM）构建的服务都会在其输出中添加引用以增强可信度。近期研究越来越关注应该将哪些参考文档链接到输出的这一问题。然而，LLM如何识别值得引用的内容，以及这种行为应该如何被控制，仍然没有得到充分的探索。在本研究中，我们关注LLM目前倾向于将哪些类型的内容标记为值得引用的，以及这种行为与人类偏好的对齐程度如何。我们主要使用来自真实用户-LLM交互的助手回复，这近似于已部署的LLM服务中产生引用决策的实际场景。人类标注者标记每条回复中哪些单独的句子需要引用，我们再将模型的选择与人类的投票分布在各主题和句子特征上进行比较。在段落设置中，模型与人类的一致性因主题和特征的不同而存在显著差异。在主题

    arXiv:2602.05205v2 Announce Type: replace-cross  Abstract: Most services built on powerful large language models (LLMs) add citations to their outputs to enhance credibility. Recent research has paid increasing attention to the question of which reference documents to link to an output. However, how LLMs recognize cite-worthiness and how this behavior should be controlled remain insufficiently explored. In this study, we focus on what kinds of content LLMs currently tend to flag as cite-worthy and how well that behavior aligns with human preferences. We mainly use assistant responses from real user-LLM interactions, approximating the setting in which citation decisions arise in deployed LLM services. Human annotators mark which individual sentences in each response require citations, and we compare model selections with the human vote distribution across topics and sentence features. In the paragraph setting, model-human agreement varies substantially by topic and feature. At the topic
    
[^389]: 固定矩阵乘法预算下的Gram多项式正交化

    Gram-Polynomial Orthogonalization under a Fixed Matrix Product Budget

    [https://arxiv.org/abs/2602.02500](https://arxiv.org/abs/2602.02500)

    该论文提出统一Gram多项式正交化（UGPO）与精度-稳定性引导的结构设计（ASGSD），在固定矩阵乘法预算下突破了Newton–Schulz型正交化在多项式逼近与舍入误差两方面的精度限制，并据此构建了单、双、三阶段的正交化算法。

    

    矩阵正交化是数值线性代数与大规模优化的基础。然而，在固定的矩阵乘法预算下，Newton–Schulz型正交化的精度同时受到多项式逼近与舍入误差的限制。我们分析了这些限制，并提出了一个统一的多项式构造与误差引导结构设计框架。首先，我们提出统一Gram多项式正交化（UGPO），它在精确算术中保持正交不动点，支持指数级的次数增长，并通过Gram节点差分复用扩展了多项式设计空间。其次，我们开发了精度与稳定性引导的结构设计（ASGSD），将多项式逼近界与依赖结构的舍入误差传播分析相结合。第三，在ASGSD的引导下，我们通过联合极小极大系数构造了单阶段、双阶段和三阶段算法（UGPO-1、UGPO-2与UGPO-3）。

    arXiv:2602.02500v4 Announce Type: replace-cross  Abstract: Matrix orthogonalization is fundamental to numerical linear algebra and large-scale optimization. However, under a fixed matrix-product budget, the accuracy of Newton--Schulz-type orthogonalization is limited by both polynomial approximation and rounding errors. We analyze these limitations and propose a unified framework for polynomial construction and error-guided structure design. First, we introduce Unified Gram-Polynomial Orthogonalization (UGPO), which preserves orthogonal fixed points in exact arithmetic, enables exponential degree growth, and expands the polynomial design space through Gram-node difference reuse. Second, we develop Accuracy- and Stability-Guided Structure Design (ASGSD), combining polynomial approximation bounds with structure-dependent rounding-error propagation analysis. Third, guided by ASGSD, we construct one-, two-, and three-stage algorithms (UGPO-1, UGPO-2, and UGPO-3) via joint minimax coefficie
    
[^390]: MoHETS：基于异构专家混合的长期时间序列预测

    MoHETS: Long-term Time Series Forecasting with Mixture-of-Heterogeneous-Experts

    [https://arxiv.org/abs/2601.21866](https://arxiv.org/abs/2601.21866)

    MoHETS提出了一种集成稀疏异构专家混合层的仅编码器Transformer，通过结合始终激活的共享深度卷积路径与路由傅里叶专家，在算子类别、感受野和激活角色三个维度上实现异构性，并融合外生信息，从而提升长期多变量时间序列预测能力。

    

    现实世界中的多变量时间序列表现出异构的时间行为，包括周期性结构、局部变化、日历驱动的效应以及非平稳状态，这使得长期预测极具挑战性。稀疏专家混合方法提高了可扩展性和专业化能力，但它们通常依赖同构的MLP专家，难以很好地捕捉时间序列数据中多样的时间动态。我们提出了MoHETS，这是一种集成了稀疏异构专家混合层的仅编码器Transformer架构。MoHE将一个始终激活的共享深度卷积路径（用于保证序列级连续性）与独立应用于潜在patch token的路由傅里叶专家相结合。由此产生的层在三个维度上具有异构性：算子类别、感受野和激活角色。此外，MoHETS还通过专门的交叉注意力机制，使patch表示能够以外生信息为条件。

    arXiv:2601.21866v3 Announce Type: replace-cross  Abstract: Real-world multivariate time series exhibit heterogeneous temporal behavior, including recurring structure, local variation, calendar-driven effects, and non-stationary regimes, making long-horizon forecasting challenging. Sparse Mixture-of-Experts (MoE) approaches improve scalability and specialization, but they typically rely on homogeneous MLP experts that poorly capture the diverse temporal dynamics of time series data. We introduce MoHETS, an encoder-only Transformer that integrates sparse Mixture-of-Heterogeneous-Experts (MoHE) layers. MoHE combines an always-active shared depthwise-convolution path for sequence-level continuity with routed Fourier-based experts applied independently to latent patch tokens. The resulting layer is heterogeneous along three axes: operator class, receptive field, and activation role. MoHETS further conditions its patch representations on exogenous information through a dedicated cross-attent
    
[^391]: 面向重症监护病房预测应用的大语言模型基准测试

    Benchmarking LLMs for Predictive Applications in the Intensive Care Units

    [https://arxiv.org/abs/2512.20520](https://arxiv.org/abs/2512.20520)

    本研究基于MIMIC III数据库对大语言模型与传统模型在预测危重患者休克任务上进行了基准测试，发现临床数据训练的GatorTron-Base表现最佳，取得了80.5%的最高加权召回率。

    

    随着大语言模型（LLM）的出现，自然语言处理领域的多种任务已被变革。然而，它们在预测任务中的应用仍缺乏充分研究。本研究将大语言模型（包括基于临床数据训练的GatorTron-Base、Llama 8B和Mistral 7B）与BioBERT、DocBERT、BioClinicalBERT、Word2Vec和Doc2Vec等模型进行比较，为预测危重患者的休克建立基准。及时预测休克可实现早期干预，从而改善患者预后。来自MIMIC III数据库中17,294次ICU住院的患者文本数据，按照住院时间大于24小时且休克指数（SI）大于0.7的标准进行评分，最终得到355名SI指数正常和87名SI指数异常的患者。在微调过程中同时采用了焦点损失和交叉熵损失来应对类别不平衡问题。研究结果表明，虽然GatorTron-Base取得了最高的80.5%加权召回率……

    arXiv:2512.20520v2 Announce Type: replace  Abstract: With the advent of LLMs, various tasks across the natural language processing domain have been transformed. However, their application in predictive tasks remains less researched. This study compares large language models, including GatorTron-Base (trained on clinical data), Llama 8B, and Mistral 7B, against models like BioBERT, DocBERT, BioClinicalBERT, Word2Vec, and Doc2Vec, setting benchmarks for predicting Shock in critically ill patients. Timely prediction of shock can enable early interventions, thus improving patient outcomes. Text data from 17,294 ICU stays of patients in the MIMIC III database were scored for length of stay > 24 hours and shock index (SI) > 0.7 to yield 355 and 87 patients with normal and abnormal SI-index, respectively. Both focal and cross-entropy losses were used during finetuning to address class imbalances. Our findings indicate that while GatorTron Base achieved the highest weighted recall of 80.5%, th
    
[^392]: 分解与量化提示压缩下约束遵循与语义准确性之间的非对称耦合

    Decomposing and Quantifying Asymmetric Coupling Between Constraint Compliance and Semantic Accuracy Under Prompt Compression

    [https://arxiv.org/abs/2512.17920](https://arxiv.org/abs/2512.17920)

    该论文提出CDCT基准，首次将提示压缩下LLM的约束遵循与语义准确性解耦并独立量化，发现约束遵循在中等压缩水平（c=0.5）普遍出现U型骤降而两端保持高位，揭示了二者之间的非对称耦合关系。

    

    大语言模型在提示压缩下表现出性能退化，然而以往的评估将约束违反与语义错误混为一谈。我们引入了压缩衰减理解测试（CDCT），这是一个能够独立衡量约束遵循（CC）、语义准确性（SA）和功能完整性（FC）的基准测试，覆盖五个压缩级别（c ∈ {0.0, 0.25, 0.5, 0.75, 1.0}；平均上下文长度为2.4至136.4词）。我们评估了14个前沿和开源LLM，涵盖8个概念（共112个模型-概念条件），并采用三评委LLM陪审团（Qwen4-35B-A3B-Tinker、GPT-6.2、Grok-4.7）结合确定性的词数与句数审计，进行了匹配的112条件消融实验。在基线compression_aware策略下，CC呈现出普遍的U型曲线（112/112个条件均如此），在c=0.5处出现急剧低谷（平均CC为0.254，而在c=0.0时为0.957，c=1.0时为0.956）。在c=0.25与c=0.5之间（相同的……

    arXiv:2512.17920v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) exhibit degraded performance under prompt compression, yet prior evaluations conflate constraint violations with semantic errors. We introduce the Compression-Decay Comprehension Test (CDCT), a benchmark that independently measures constraint compliance (CC), semantic accuracy (SA), and functional completeness (FC) across five compression levels ($c \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$; mean context lengths 2.4 to 136.4 words). We evaluate 14 frontier and open LLMs across 8 concepts (112 model-concept conditions) plus a matched 112-condition ablation using a three-judge LLM jury (Qwen4-35B-A3B-Tinker, GPT-6.2, Grok-4.7) alongside deterministic word- and sentence-count audits.   Under the baseline compression_aware strategy, CC shows a universal U-curve (112/112 conditions) with a sharp trough at $c=0.5$ (mean CC 0.254 vs. 0.957 at $c=0.0$ and 0.956 at $c=1.0$). Between $c=0.25$ and $c=0.5$ (identical 
    
[^393]: 重新审视因果反事实

    Causal Counterfactuals Reconsidered

    [https://arxiv.org/abs/2512.12804](https://arxiv.org/abs/2512.12804)

    本文提出了一种推广Pearl标准语义的反事实概率新语义学，可应用于无法扩展为现实结构因果模型的概率因果模型，为Pearl与Dawid之间关于反事实的长期争论提供了自然的折中方案。

    

    我提出了一种新颖的反事实概率语义学，它推广了标准的Pearl语义学：该语义学适用于那些无法扩展为现实结构因果模型的概率因果模型，因而超出了Pearl语义学的适用范围。之所以需要这种推广，是因为我证明了此类概率模型是通过从确定性模型进行抽象而产生的。我的语义学为Pearl与Dawid之间关于反事实的长期争论提供了一个自然的折中方案：我同意Dawid的观点，即普遍的因果决定论和不现实的变量应当被拒斥；但我也同意Pearl的观点，即反事实的一般语义学仍然是可能的。我将关注范围限定在满足马尔可夫条件且因果完备的因果模型上，这意味着这些模型只包含现实的变量。尽管我与Pearl一样使用结构因果模型来表述我的方案

    arXiv:2512.12804v2 Announce Type: replace  Abstract: I develop a novel semantics for probabilities of counterfactuals that generalizes the standard Pearlian semantics: it applies to probabilistic causal models that cannot be extended into realistic structural causal models and are therefore beyond the scope of Pearl's semantics. This generalization is needed because, as I show, such probabilistic models emerge through abstraction from deterministic ones. My semantics offers a natural compromise in the long-standing debate between Pearl and Dawid over counterfactuals: I agree with Dawid that universal causal determinism and unrealistic variables should be rejected, but I agree with Pearl that a general semantics of counterfactuals is nonetheless possible. I restrict attention to causal models that satisfy the Markov condition and are causally complete, which implies that they only contain realistic variables. Although I formulate my proposal using structural causal models, as does Pearl
    
[^394]: DocPTBench：面向端到端拍摄文档解析与翻译的基准测试

    DocPTBench: Benchmarking End-to-End Photographed Document Parsing and Translation

    [https://arxiv.org/abs/2511.18434](https://arxiv.org/abs/2511.18434)

    本文提出了首个面向真实拍摄文档的端到端解析与翻译基准 DocPTBench，包含1300多份多领域高分辨率拍摄文档及人工验证标注，并揭示了现有模型在从数字文档过渡到拍摄文档时性能大幅下降的问题。

    

    多模态大语言模型（MLLMs）的出现为端到端文档解析与翻译带来了可能。然而，现有的主流基准测试（如 OmniDocBench 和 DITrans）主要由 pristine 扫描文档或原生数字文档构成，未能充分体现真实世界拍摄条件下的复杂挑战，例如几何形变和光照变化。为了填补这一空白，我们提出了 DocPTBench，这是一个面向拍摄文档翻译的端到端基准测试，其中样本对齐的解析标注作为辅助诊断信号。DocPTBench 包含来自多个领域的超过 1,300 份高分辨率拍摄文档，涵盖八个翻译方向，并为解析和翻译任务提供了经人工验证的标注。我们的实验表明，从原生数字文档过渡到拍摄文档会导致性能显著下降：p

    arXiv:2511.18434v2 Announce Type: replace-cross  Abstract: The advent of Multimodal Large Language Models (MLLMs) has unlocked the potential for end-to-end document parsing and translation. However, prevailing benchmarks such as OmniDocBench and DITrans are dominated by pristine scanned or digital-born documents. They do not adequately represent the intricate challenges of real-world capture conditions, such as geometric distortions and photometric variations. To fill this gap, we introduce DocPTBench, an end-to-end benchmark for translating photographed documents, in which sample-aligned parsing annotations serve as an auxiliary diagnostic signal. DocPTBench comprises over 1,300 high-resolution photographed documents from multiple domains, covers eight translation directions, and provides human-verified annotations for both parsing and translation. Our experiments demonstrate that transitioning from digital-born to photographed documents results in a substantial performance decline: p
    
[^395]: DIVE-Bench：编解码器风格的高帧率视频理解

    DIVE-Bench: Codec-Style High-FPS Video Understanding

    [https://arxiv.org/abs/2509.14199](https://arxiv.org/abs/2509.14199)

    提出了首个高帧率视频理解任务及基准测试 DIVE-Bench，揭示了现有视频大语言模型因低帧率采样而丢弃密集时间信息的局限。

    

    高时间分辨率对于捕捉视频理解中的细粒度动态至关重要，然而当前的视频大语言模型（VLLM）和基准测试主要依赖低帧率采样，丢弃了密集的时间信息。这种设计上的折衷源于逐帧标记化的高昂成本，其会导致冗余计算，且标记数量随视频长度线性增长。虽然这种方式对缓慢变化的内容有效，但这种工程上的权衡严重限制了信息几乎分布在每一帧中的任务，例如需要逐帧推理的教育类或高动态视频。为解决这一空白，我们提出了高帧率视频理解，这是首个专门设计用于评估高帧率下视频理解能力的任务。我们进一步提出了首个基准测试 DIVE-Bench（密集信息视频评估基准），以揭示现有基准的局限性。

    arXiv:2509.14199v3 Announce Type: replace-cross  Abstract: High temporal resolution is essential for capturing fine-grained dynamics in video understanding, yet current video large language models (VLLMs) and benchmarks predominantly rely on low-frame-rate sampling, discarding dense temporal information. This design compromise is driven by the high cost of frame-wise tokenization, which incurs redundant computation and linear growth in token count with video length. While effective for slowly changing content, such engineering trade-offs severely limit tasks where information is distributed across nearly every frame, such as educational or high-motion videos that require frame-by-frame reasoning. To address this gap, we introduce High-FPS Video Understanding, the first task specifically designed to evaluate video comprehension at high frame rates. We further propose the first benchmark, DIVE-Bench (Dense Information Video Evaluation Benchmark), to expose the limitations of existing ben
    
[^396]: 多模态眼科诊断综述：从任务特定方法到基础模型

    A Survey of Multimodal Ophthalmic Diagnostics: From Task-Specific Approaches to Foundational Models

    [https://arxiv.org/abs/2508.03734](https://arxiv.org/abs/2508.03734)

    本综述系统回顾了111项多模态眼科诊断研究（80项任务特定研究与31项基础模型研究），指出基础模型通过自监督学习与图像-文本对齐实现跨任务表征迁移，但数据集与评估标准的异质性仍是该领域的主要挑战。

    

    眼科诊断通常需要临床医生将视网膜图像上的结构变化与功能测量和临床病史相关联。本综述考察了多模态学习如何结合这些数据来源，以及证据在何处支持其应用。我们回顾了80项任务特定研究和31项基础模型及其应用研究，比较了成像模态、数据集和评估指标。任务特定模型通过结合互补视角来定位病灶、分割解剖结构、分类疾病并合成图像。基础模型则利用自监督学习和图像-文本对齐在任务间迁移表征，包括报告生成。例如在青光眼中，视野测量提供了结构扫描单独无法提供的功能损伤信息。患者选择、成像协议和参考标签的差异使已报告性能的比较变得复杂。

    arXiv:2508.03734v2 Announce Type: replace-cross  Abstract: Ophthalmic diagnosis often requires clinicians to relate structural changes on retinal images to functional measurements and clinical history. This review examines how multimodal learning combines these sources and where the evidence supports their use. We review 80 task-specific studies and 31 studies of foundation models and their applications, comparing imaging modalities, datasets and evaluation measures. Task-specific models combine complementary views to locate lesions, segment anatomical structures, classify disease, and synthesize images. Foundation models use self-supervised learning and image--text alignment to transfer representations across tasks, including report generation. In glaucoma, for example, visual field measurements add information about functional loss that structural scans alone cannot provide. Differences in patient selection, imaging protocols, and reference labels complicate comparisons of reported p
    
[^397]: 无偏嵌套评估下基于正则化神经网络的过滤引导进化基因选择用于结肠癌分类

    Filter-Guided Evolutionary Gene Selection with a Regularized Neural Network for Colon Cancer under Unbiased Nested Evaluation

    [https://arxiv.org/abs/2411.13326](https://arxiv.org/abs/2411.13326)

    该论文提出了一种融合mRMR过滤器、带基因数量惩罚的交叉验证适应度函数以及正则化MLP的改进GA-MLP模型，在无偏的5x5重复嵌套交叉验证下，平均仅用6.7个基因就实现了优于标准GA-MLP的结肠癌分类性能。

    

    遗传算法（GA）与多层感知器（MLP）神经网络的混合模型已被提出用于从微阵列基因表达数据中将结肠组织分类为肿瘤或正常组织。本文提出了一种改进的GA-MLP模型，包含三个组件：一个最小冗余-最大相关（mRMR）过滤器，将遗传算法限制在50个候选基因范围内；一个基于重复内部交叉验证并惩罚所选基因数量的适应度函数；以及一个经过正则化和调优的多层感知器。我们在Alon等人的结肠癌数据集（2,000个基因，62个样本）上，使用5x5重复嵌套交叉验证评估了改进模型、标准GA-MLP以及其他十种方法，其中每个依赖数据的步骤都在每个训练折内部重复执行。改进的GA-MLP模型平均仅使用6.7个基因就达到了0.760的平衡准确率（准确率0.785，AUC 0.834），而未使用过滤器的标准GA-MLP模型使用20.4个基因仅达到0.716的平衡准确率。

    arXiv:2411.13326v2 Announce Type: replace-cross  Abstract: Hybrids of a genetic algorithm (GA) and a multilayer perceptron (MLP) neural network have been proposed for classifying colon tissue as tumor or normal from microarray gene-expression data. This paper proposes an improved GA-MLP model with three components: a minimum redundancy-maximum relevance (mRMR) filter that restricts the GA to 50 candidate genes, a fitness function based on repeated inner cross-validation with a penalty on the number of selected genes, and a regularized, tuned MLP. We evaluate the improved model, a standard GA-MLP and ten other methods on the colon cancer dataset of Alon et al. (2,000 genes, 62 samples) using 5x5 repeated nested cross-validation, in which every data-dependent step is repeated inside each training fold. The improved GA-MLP reached a balanced accuracy of 0.760 (accuracy 0.785, AUC 0.834) using 6.7 genes on average, compared with 0.716 for a standard GA-MLP without the filter with 20.4 gene
    
[^398]: 表征LLM辅助定性评估中的生成多样性：一项基于案例的分析

    Characterizing Generative Diversity in LLM-Assisted Qualitative Assessment: A Case-Based Analysis

    [https://arxiv.org/abs/2405.18632](https://arxiv.org/abs/2405.18632)

    该论文提出并定义了“生成多样性”这一概念，通过基于案例的实证分析系统表征了LLM辅助定性评估中评分标准在多次运行间的结构化差异，并发现较新模型使顶层评估标准趋于标准化而差异转移到二级标准。

    

    大语言模型（LLM）的随机性特性导致定性评估在多次运行之间产生差异。我们将“生成多样性”定义为评估标准的选择或细化过程中的结构化运行间差异。这一概念源自一门研究生课程，其中六位教师在没有预先定义统一评分量规的情况下，各自强调了评估的不同方面，包括成就、过程、团队合作、贡献和成长。我们将22篇反思性论文作为一个案例，构建了专家基准（Expert Benchmark），并反复应用了三种评估流程：零样本评估、基于量规的评估和成对比较。使用GPT-4时，零样本评估生成了多样化的量规，包括顶层标准的变化。而使用GPT-5.1 Chat、Claude Sonnet 4.5和Qwen3.7 Max时，顶层标准更加标准化，但二级标准在不同运行之间仍存在差异。基于量规的评估保留了评估过程中的差异（原文摘要在此处截断）。

    arXiv:2405.18632v2 Announce Type: replace-cross  Abstract: The stochastic nature of Large Language Models (LLMs) creates run-to-run variation in qualitative assessment. We define "generative diversity" as structured run-to-run variation in the selection or elaboration of evaluation criteria. This idea arose from a graduate course in which six instructors, working without a predefined common rubric, emphasized different aspects of assessment, including achievement, process, teamwork, contribution, and growth. Treating 22 reflective essays as one case, we constructed an Expert Benchmark and repeatedly applied three pipelines: Zero-Shot Evaluation, Rubric-Based Evaluation, and Pairwise Comparison. With GPT-4, Zero-Shot Evaluation generated diverse rubrics, including changes in top-level criteria. With GPT-5.1 Chat, Claude Sonnet 4.5, and Qwen3.7 Max, top-level criteria were more standardized, while second-level criteria varied across runs. Rubric-Based Evaluation retained variation in eva
    
[^399]: 让模型说密文: 通过嵌入进行多智能体辩论

    Let Models Speak Ciphers: Multiagent Debate through Embeddings. (arXiv:2310.06272v1 [cs.CL])

    [http://arxiv.org/abs/2310.06272](http://arxiv.org/abs/2310.06272)

    本文引入了一种名为CIPHER的通信机制，通过去除LLMs中的标记采样步骤，让模型可以通过期望的原始Transformer输出嵌入来传达其信念，从而解决了在自然语言生成中可能存在的信息丢失风险，并提供了编码更广泛信息的优势。

    

    最近，对大型语言模型（LLMs）之间的讨论和辩论引起了广泛关注，因为它们有潜力增强LLMs的推理能力。尽管自然语言由于LLMs的语言理解能力而成为明显的交流选择，但生成自然语言时需要进行的标记采样步骤可能存在信息丢失的潜在风险，因为它仅使用一个标记来代表模型在整个词汇表中的信念。在本文中，我们介绍了一种名为CIPHER（通过嵌入表示进行交流的网络模型协议）的通信机制来解决这个问题。具体来说，我们从LLMs中去除了标记采样步骤，让它们通过原始Transformer输出嵌入的期望来传达它们的信念。值得注意的是，通过偏离自然语言，CIPHER在不对模型权重进行任何修改的情况下，提供了编码更广泛信息的优势。

    Discussion and debate among Large Language Models (LLMs) have gained considerable attention due to their potential to enhance the reasoning ability of LLMs. Although natural language is an obvious choice for communication due to LLM's language understanding capability, the token sampling step needed when generating natural language poses a potential risk of information loss, as it uses only one token to represent the model's belief across the entire vocabulary. In this paper, we introduce a communication regime named CIPHER (Communicative Inter-Model Protocol Through Embedding Representation) to address this issue. Specifically, we remove the token sampling step from LLMs and let them communicate their beliefs across the vocabulary through the expectation of the raw transformer output embeddings. Remarkably, by deviating from natural language, CIPHER offers an advantage of encoding a broader spectrum of information without any modification to the model weights. While the state-of-the-a
    

