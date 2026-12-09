# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [AmphionLive: An Open-Source Full-Duplex Voice Interaction Agent](https://arxiv.org/abs/2612.13684) | AmphionLive是一个开源全双工语音交互智能体，通过快速语音前端与异步后端LLM智能体的结合实现每80毫秒一次的轮次与打断决策，并发布了首个支持异步委托交互模型的公开语料库EmiliaDuplex（5.58万小时多语言双通道对话）。 |
| [^2] | [Program2Video: Visual Programs as a Unified Vocabulary for Controllable Video Generation](https://arxiv.org/abs/2612.13678) | 提出Program2Video框架，将用领域特定语言编写的紧凑视觉程序作为统一词汇表来控制视频生成，实现身份、位置、运动、时间、堆叠顺序和相机运动等多因素的精准时空控制，程序可编译为可在生成前预览和编辑的控制视频。 |
| [^3] | [OSCP: Ordered State-Change Prediction for Reinforcement Learning of Agents](https://arxiv.org/abs/2612.13675) | OSCP提出了一种辅助预测方法，通过从成功轨迹中提取按时间排序的任务相关状态变化作为多步预测目标，使基础模型智能体在有限环境交互下获得更丰富的监督信号，从而提升强化学习效果。 |
| [^4] | [Measuring How AI Agents Persuade and Negotiate: Outcome-Grounded Process Evaluation of Strategic Dialogue](https://arxiv.org/abs/2612.13673) | 本文提出一种“结果锚定”的过程评估方法，用基于理论的评分标准让LLM评判者对AI智能体的说服与谈判对话进行回复级和轨迹级打分，并验证这些评分能在交互各阶段预测最终决策——在谈判任务中最后阶段将预测误差降低39.3%。 |
| [^5] | [Controlling Robot Behavior at Inference Time: Weights-based SAE Steering in Vision Language Action Models](https://arxiv.org/abs/2612.13645) | 该论文提出一种基于稀疏自编码器（SAE）的权重空间转向方法，可在推理时直接操纵视觉语言动作模型的权重向量来精确控制机器人行为，无需额外训练数据即可提升长时程任务的成功率并缩短执行时间。 |
| [^6] | [FORGE-Bench: Factory-Oriented Reasoning and Generation Evaluation for Industrial Video Generation](https://arxiv.org/abs/2612.13637) | 提出FORGE-Bench基准，首次从工业功能保真度角度评估视频生成模型，涵盖五个工业领域和六个互补评估维度，并包含500个文本-图像对及十个模型的评估。 |
| [^7] | [Noise Schedule Tuning for Flow Matching](https://arxiv.org/abs/2612.13634) | 该论文研究了流匹配中一种新兴的“训练与调优”方法，即先在不指定特定噪声调度的情况下训练模型，再利用调优数据为训练好的模型选择合适的噪声调度，从而提升生成性能。 |
| [^8] | [Safe Deployment-Time Learning from Untrusted Users](https://arxiv.org/abs/2612.13633) | SafeDTL 让智能体依据自身的视觉证据来把关用户标签与 LLM 的同义词判定，从而抵御针对部署时学习（DTL）流水线的两类标签投毒攻击。 |
| [^9] | [Not All Errors Are Final: Hallucination Mitigation as Trajectory Search in Diffusion Language Models](https://arxiv.org/abs/2612.13589) | 该论文提出ReTrace框架，将扩散语言模型的幻觉缓解形式化为选择性轨迹搜索问题，利用先前轨迹的后期检测证据来指导后续运行的早期纠正干预，在无需标准答案的情况下恢复被默认判定为错误的潜在可达的正确答案。 |
| [^10] | [Reference-Free Skill-Based Self-Evolution for Professional Work](https://arxiv.org/abs/2612.13587) | 本文提出完全无需外部验证器的 SkillOpt-GDP 流水线，利用 LLM 自我评判轨迹、生成并验证技能，使智能体在定性且难以验证的专业任务中实现自我进化，在 GDPval 上最高提升 5.0 分并可迁移至未见任务。 |
| [^11] | [Training Language Models to Orchestrate Their Own Exploration](https://arxiv.org/abs/2612.13552) | 该论文揭示了LLM思维链推理中的“探索收缩”现象——计算越来越多地用于完善已有思路而非探索新方向，并提出训练语言模型作为编排器来协调多智能体并行探索，以克服现有模型（即使扩大规模）在编排探索时亲自解题、方向冗余和过早终止等缺陷。 |
| [^12] | [NeuralSkeleton: Generative Skeleton Prediction for Heuristic Rectilinear Steiner Minimum Arborescence Construction](https://arxiv.org/abs/2612.13547) | NeuralSkeleton提出了一种基于学习的方法，通过生成式模型预测RSMA骨架的连接热力图并结合启发式优化来构建直角斯坦纳最小树形图，与最优解的平均差距仅为0.35%，在总线长上显著优于传统启发式算法。 |
| [^13] | [Recovery, Transfer and Forgetting with On-Policy Distillation](https://arxiv.org/abs/2612.13544) | 该论文系统研究了在线策略蒸馏中学生模型对教师专业能力的恢复、向未见领域的迁移以及对未覆盖技能的遗忘，发现学生模型能够恢复教师模型95%以上的专业能力。 |
| [^14] | [Not All Audio Counts: Diagnosing and Mitigating the Speech-Nonspeech Gap in Large Audio-Language Models](https://arxiv.org/abs/2612.13543) | 该研究通过表征探测和因果信息流分析，揭示了大型音频-语言模型中非语音音频利用的两大瓶颈——音乐的音频到文本整合不足和声音的答案读取无效，并提出针对性的诊断与缓解方法。 |
| [^15] | [The Block Boundary Curse: How Block Diffusion Language Models Bring Back the Reversal Curse](https://arxiv.org/abs/2612.13531) | 该论文揭示了块扩散语言模型中的“块边界诅咒”——跨块自回归使得事实跨越块边界时反转诅咒重现（反向准确率从68-82%骤降至0.8%），并提出FoldBlock微调方法来解决这一根本性问题。 |
| [^16] | [Toward Self-Evolving AI Agents: Wireless Digital Twins as Training Grounds](https://arxiv.org/abs/2612.13520) | 该论文提出以无线网络数字孪生作为无风险的训练环境，通过独立验证器检验AI智能体提出的网络修复方案，使其从过去的无线实验中积累经验并泛化到未见过的任务，从而实现智能体的自我进化。 |
| [^17] | [Open-ended and auditable chemical discovery with AI agents](https://arxiv.org/abs/2612.13505) | 该研究提出SpecDeck智能体框架，能够对化学实验数据进行开放式且可追溯的自动分析，不仅可从核磁共振数据中高精度解析分子结构，还能自主开展前瞻性研究并发现分子互变异构动力学等新现象。 |
| [^18] | [What Memory Do World Models Need?](https://arxiv.org/abs/2612.13504) | 提出自适应记忆方案AptMem，为每个注意力头动态配置长程摘要、视觉细节或两者的组合作为历史信息，兼顾场景重访一致性与计算效率。 |
| [^19] | [AI4Sci-Bench: End-To-End Science Tasks for AI Agents](https://arxiv.org/abs/2612.13502) | AI4Sci-Bench是一个由100个源自真实科研工作的端到端分析任务构成的AI智能体基准，通过密封参考答案与专家验证的核验机制，评估前沿模型完成真实科学研究的能力。 |
| [^20] | [Detection of AI-generated text in titles and abstracts of fifteen rheumatology journals (2021-2026)](https://arxiv.org/abs/2612.13497) | 该研究利用AI检测工具分析了3150篇风湿病学期刊摘要，发现AI生成文本的比例从2021-2022年的0%急剧攀升至2026年的39.5%，揭示了AI写作在学术出版中的快速渗透。 |
| [^21] | [Noesis: Enterprise Knowledge Retrieval Without Confabulation -- Conversations, Cross-Domain Synthesis, and Numerical Reasoning at Any Model Scale](https://arxiv.org/abs/2612.13449) | Noesis 通过“确定性优先”的检索架构实现了零编造（无幻觉）的企业知识检索，即使在本地硬件上运行的 4B 小模型也能通过全部 125 项企业认证测试，并在多跳基准测试中凭借本地 35B 配置取得最佳表现。 |
| [^22] | [OfficeRL: Training Office-Editing Agents via Verified Task Synthesis](https://arxiv.org/abs/2612.13448) | OfficeRL是首个跨Word、Excel和PowerPoint的开源强化学习环境，通过将Office操作的预期效果编码为675条可执行的OOXML验证规则，实现了对办公编辑智能体的可验证奖励训练。 |
| [^23] | [PrototypeBench: Real-World Robot Evaluation with Reproducible Scenes, Automated Scene Switching, and Process Understanding](https://arxiv.org/abs/2612.13404) | 提出了PrototypeBench（PBench）——一个集成模块化3D打印任务夹具、100%可靠性的自动化场景切换机制和基于规则的过程评估的真实世界VLA策略操作基准平台，评估发现不同VLA策略表现存在显著的任务依赖性差异。 |
| [^24] | [What Do Extra LLM Calls Buy? A Break-Even Analysis of Voting, Discussion, and Cascades in Financial Numerical QA](https://arxiv.org/abs/2612.13402) | 该论文创新性地以美元同时定价API调用成本与剩余错误修复成本，发现额外的LLM调用（投票、讨论）主要只能打破平局、纠错收益极小，且低成本级联无法通过非劣效性检验，揭示了多调用策略在金融数值问答中的性价比局限。 |
| [^25] | [Homework in the Wild: Revealing the Perception-Reasoning Imbalance in Multimodal Foundation Models](https://arxiv.org/abs/2612.13392) | 提出包含100组真实拍摄作业照片与数字化版本配对的HIW-100基准，揭示前沿多模态大模型存在“感知-推理失衡”——真实照片使准确率平均下降33.9个百分点，且扩展推理也无法弥补这一差距。 |
| [^26] | [A Non-Visual, Ego-Centric Predictive World Model for RoboCup Soccer Games](https://arxiv.org/abs/2612.13376) | 该论文提出了一种基于笛卡尔坐标而非原始图像的小型非视觉预测世界模型，能够在机器人硬件上本地高效运行，用于RoboCup仿人足球比赛中的快速实时决策。 |
| [^27] | [MotionMontage: Towards Controllable Cinematic Human-Camera Motion Generation](https://arxiv.org/abs/2612.13372) | 该论文构建了包含269K序列、540小时的大规模MotionMontage数据集，并提出MontageDiT流匹配扩散变换器，首次实现人体动作与多镜头相机轨迹的联合生成，支持部位级特写和动作中间的镜头切换。 |
| [^28] | [When Negative Triples Aren't Completely False: A Schema Injection Approach for Link Prediction](https://arxiv.org/abs/2612.13369) | 该论文提出了一种通用的模式注入方法，通过在损失函数中赋予与知识图谱模式一致的负三元组部分真实度，在模式不完整的现实场景下显著提升了链接预测的性能。 |
| [^29] | [MultiCover: Cross-Cultural and Cross-Instrumental Music Cover Generation](https://arxiv.org/abs/2612.13366) | 该论文提出MultiCover框架，通过对Pop2Piano模型在希腊音乐和吉他翻唱数据集上进行微调，实现了跨文化与跨乐器的音乐翻唱生成，并引入基于预训练模型的客观评估方法。 |
| [^30] | [Ambient Scribing as a Contrast Agent for Clinical Documentation](https://arxiv.org/abs/2612.13360) | 该论文开发了一款支持十一种印度语言的环境式AI病历记录系统，并在印度两家三级医院门诊部署十八周（134名医生录制8,818次问诊），首次在全球南方的高患者量、多语言混杂环境下研究此类系统如何融入临床文档流程，并像造影剂一样“显影”出其中原本不可见的工作实践。 |
| [^31] | [Sparsity for Streaming: Towards Real-Time Video Editing on Minimax-H3](https://arxiv.org/abs/2612.13358) | 提出F$^2$Edit框架，通过让每个目标帧仅关注对应源帧和有界窗口目标键值token的稀疏注意力机制，消除对未来帧的依赖并避免平方级注意力开销，从而在Minimax-H3上实现实时流式视频编辑。 |
| [^32] | [The Hegel Machine: Epistemic Recursive Self-Improvement Where the History of Assumptions Is the Theory Itself](https://arxiv.org/abs/2612.13350) | 该论文提出“黑格尔机器”框架，借鉴科学史的认识论机制实现递归自我改进，通过保留旧定律在其有效域内并提升共享抽象，来解决持续学习LLM智能体在记忆管理上“追加原始历史”与“扁平档案”两难困境。 |
| [^33] | [FPGAI: Executable Tensor Contracts for Architecture-Aware FPGA Compilation, Separating Source Conformance from Hardware Realization](https://arxiv.org/abs/2612.13340) | FPGAI是一种架构感知的FPGA编译器，通过为每个算子的空间和时间映射附加可执行的张量契约，实现了全部216个注入内存和算术故障的检测，并将临时存储分配中位数减少50%。 |
| [^34] | [Learning Generalist CT Representations through Heterogeneous Multi-Model Distillation](https://arxiv.org/abs/2612.13337) | 提出MOSAIC框架，通过多教师自监督蒸馏整合多个医学影像基础模型的互补知识，实现分辨率灵活的通用CT表示学习。 |
| [^35] | [Execution-Verified Multiagent Pipelines for Natural Language Visualization Code Generation](https://arxiv.org/abs/2612.13330) | 该论文提出了一种以“代码必须成功运行并生成图表”为交付标准的多智能体自然语言可视化代码生成框架，通过意图推断、数据关联、图表规划及四关卡执行验证与类型化修复机制，在 VisEval 上实现了 135/150 的首次可执行程序交付率，大幅超越基线极简编码智能体的 14/150。 |
| [^36] | [Mathematical and AI-Driven Methods for Bead Geometry Prediction in Additive Manufacturing and Cladding](https://arxiv.org/abs/2612.13327) | 本研究比较了切线重叠模型（TOM）、条件变分自编码器（CVAE）和自动化深度学习三种方法，用于从单焊道和工艺数据预测电弧定向能量沉积与堆焊中重叠焊道的几何形状，以控制沉积质量、避免未熔合缺陷。 |
| [^37] | [What exact recall costs, and what it misses](https://arxiv.org/abs/2612.13325) | 研究发现注意力机制从远上下文获得的增益主要来自每个注意力头中少数几个高注意力得分的关键键，而非对重复文本的精确召回，精确召回仅能恢复一小部分增益。 |
| [^38] | [Mathematics as a Search Space: Discovering Algorithms for Visual Token Reduction](https://arxiv.org/abs/2612.13312) | 该论文提出AI-Math-AI，通过将“保留什么信息”的数学表述与“如何推导选择规则”的数学工具配对构成分解式搜索空间，让LLM在其中自动发现视觉token缩减的选择器算法，在相同搜索次数下比最强变异式基线的准确率高出9.1个百分点，且发现的选择器机制多样性显著提升。 |
| [^39] | [KeyholeBench: Reducing Evaluation Awareness with Least Privilege](https://arxiv.org/abs/2612.13308) | 该论文提出KeyholeBench基准，通过最小权限原则（IAM访问控制）阻止AI智能体读取资源元数据中的评估线索，以减少评估意识对评估结果可靠性的影响。 |
| [^40] | [Compressing Lean Proofs into Faithful and Concise Human Mathematical Language: A Case Study on the Riemann Hypothesis](https://arxiv.org/abs/2612.13303) | 该论文将机器验证的超长Lean证明（如黎曼猜想约7.1万行的证明）的压缩解释建模为率失真问题，明确了面向特定读者的四个关键选择，并将证明分解为113个定理的摘要单元，使数学家既能把握证明的核心思想又能追溯任意细节。 |
| [^41] | [Event-Based Optimal Planning and Scheduling for Satellite Maintenance Under Stochastic Service Demand](https://arxiv.org/abs/2612.13294) | 该论文提出了一种基于半马尔可夫决策过程的事件驱动框架，用于在随机维护需求下优化多卫星星座的在轨维护规划与调度，并综合平衡推进剂消耗、任务时间与服务需求。 |
| [^42] | [Rotate to Merge: Uncovering and Resolving Subspace Conflicts in Model Merging](https://arxiv.org/abs/2612.13282) | 该论文提出R2M方法，通过在合并前以奇异值加权对齐目标学习左右奇异向量的正交旋转，来协调奇异分量间的交互，从而解决被整体对齐指标所掩盖的模型合并子空间冲突。 |
| [^43] | [Classify by Position, Not by Label: Deploying an LLM Pipeline to Make US Early Learning Standards Machine-Readable](https://arxiv.org/abs/2612.13280) | 该论文部署了一个LLM流水线，先推断各州文档的层级深度图、再按位置对元素分类，将格式各异的美国早期学习标准PDF转换为统一的结构化数据，无需州特定代码即可实现近乎完美的层级识别召回率。 |
| [^44] | [Availability-Adaptive Scheduling for Collaborative Edge Domain Adaptation under Intermittent Participation](https://arxiv.org/abs/2612.13278) | 该论文提出可用性自适应调度（AAS）方法，通过按可用性、角色、时效性和语义效用对在线客户端排序，解决了间歇性参与环境下边缘协作域自适应所面临的三大障碍：知识仅存于本地记录、客户端贡献不稳定以及持有者冗余无法保证新知识的及时暴露。 |
| [^45] | [Why Edits Erase Untouched Facts: Capacity Separation in Delta-Rule Memory](https://arxiv.org/abs/2612.13272) | 论文证明了 delta 规则矩阵记忆中因写入与擦除耦合而产生的容量瓶颈——编辑会导致未触及事实被抹除且可靠容量仅随键维度线性增长，并提出通过向解耦门传递旧值的方式可将可实现的存储负载恢复至随矩阵面积伸缩的量级。 |
| [^46] | [Quantum number based machine learning of observables](https://arxiv.org/abs/2612.13271) | 该论文提出基于对称性的量子数（SQN）来识别非绝热态并保证预测的平滑性，使专家混合机器学习模型在多种下游任务中的预测误差降低了几个数量级。 |
| [^47] | [MSAF-NeXt: A Unified Multi-Scale Feature Fusion Framework for Facial Emotion Recognition Across Benchmark and Autism-Related Datasets](https://arxiv.org/abs/2612.13268) | 提出 MSAF-NeXt 统一框架，在 ConvNeXt 主干中融合空间对齐（STN）、高效通道注意力（ECA）与多尺度注意力融合（MSAF）策略，显著提升了在基准数据集及数据有限且不平衡的自闭症相关数据集上的面部表情识别鲁棒性。 |
| [^48] | [A machine-checked research foundation for cumulative fracture mechanics](https://arxiv.org/abs/2612.13267) | 本文提出了 fracture_lean——一个基于 Lean 定理证明器机器验证的断裂力学研究基础，通过分离本构前数学核心、开放理论与方法池和独立问题模块，并借助人机双向协作工作流，实现了断裂力学理论的可组合、可迁移与可复用。 |
| [^49] | [WorldAA: A Unified Framework for World Model Evaluation and Capability Analysis](https://arxiv.org/abs/2612.13258) | WorldAA 提出了一个统一的世界模型评估框架，通过四个任务类别和八个能力维度刻画世界建模能力，并借助模块化工具包 WorldAAKit 与 WorldAA 指数，对 20 个模型在 24 个基准上实现了系统化、可比较的评估与能力分析。 |
| [^50] | [A Randomized Framework for Validating Benchmark Contamination Claims](https://arxiv.org/abs/2612.13256) | 提出TRACE方法：在相同训练方案下训练两个模型副本，并将基准测试题目随机分配给其中一个副本，从而直接且因果性地估计基准数据污染对模型评估得分的真实影响。 |
| [^51] | [Learning to Act from Unified Visual Experience](https://arxiv.org/abs/2612.13253) | 本文提出用统一的纯图像接口将当前视角与各类任务相关视觉经验（示范、执行历史、未来帧等）序列化后共同进行动作预测监督，从而学习到可跨信息源、条件化角色和不同机器人本体迁移的交互表征。 |
| [^52] | [When Does Evaluation-Policy Self-Rewriting Pay Off? Scheduling Dominance, Structural-Prior Erosion, and Guarded Code Adaptation](https://arxiv.org/abs/2612.13251) | 该论文通过大规模盲测实验绘制了评估策略自我重写的收益相图，发现当测试预算覆盖不足时入围确认式调度显著优于扁平筛选，而在平稳或宽松覆盖环境下标量重写与无约束代码会侵蚀结构先验、得不偿失，唯有主机守护的代码适配才能在收益与安全之间取得平衡。 |
| [^53] | [Evidence-State-Guided LLM Agent for Planetary Gear Fault Diagnosis](https://arxiv.org/abs/2612.13230) | 本文提出了一种证据状态引导的大语言模型智能体框架，通过协调信号处理工具的选择、数值结果的物理解释以及基于积累证据的假设修正，实现了行星齿轮故障诊断过程的可追溯性和自动化。 |
| [^54] | [Securing LLM-Based Resume Parsing Systems from Adversarial Document Threats](https://arxiv.org/abs/2612.13226) | 本文提出了SECURERESUME多层安全架构，通过容器验证、隐藏内容分析、提示注入筛查、语言感知控制、PII脱敏和提取后防护栏等措施，为基于LLM的简历解析系统构建防御对抗性文档威胁的完整安全边界。 |
| [^55] | [EnMem: Experience as Intuitive Encoder Memory](https://arxiv.org/abs/2612.13219) | 提出EnMem框架，将可审计的显式经验库周期性编译为直觉交叉编码器记忆，实现20-39毫秒内的快速工具门控与候选排序，从而将规则编辑与快速执行解耦。 |
| [^56] | [Discovering Circuits by Factorizing Weight-Activation Products](https://arxiv.org/abs/2612.13196) | 提出“反向因子追踪”（BFT）方法，通过非负矩阵分解分解权重-激活乘积，将训练好的神经网络的计算分解为从输出层回溯到输入层的可解释连接回路。 |
| [^57] | [GraphGit: A Robotic Manipulation System with Scene-Graph Memory and Checkable World Modeling](https://arxiv.org/abs/2612.13192) | GraphGit将场景记忆为类似Git的版本化场景图（每次变化记录为带类型的提交并标注执行者），结合世界模型预测下一步变化并将其转化为可校验的子目标，从而让机器人能够处理依赖不可见信息的操作任务。 |
| [^58] | [Unlocking Global Latent Workspaces at Scale for Naturalistic Multimodal Datasets](https://arxiv.org/abs/2612.13190) | 本文首次在ImageNet规模的自然多模态数据集上系统评估了全局潜在工作空间（GLW）架构，证明其通过共享潜在空间连接五个异构冻结专家模型时，能在空间控制生成和文生图任务上超越单向专用基线，同时保持与专门分类器相当的性能。 |
| [^59] | [Micro-Perturb: An Automated Perturbation-Based Framework for Evaluating LLMs on Table-Text Weakness Detection](https://arxiv.org/abs/2612.13188) | 该论文提出Micro-Perturb框架，通过归纳分析识别出五大类表格-文本弱点，并利用引导式扰动流水线自动生成含弱点的科学手稿数据集，以系统评估大语言模型检测论文表格与文本间不一致弱点的能力。 |
| [^60] | [From Offline Pretraining to In-Situ Adaptation: Feedback Control Optimizer for Spiking Neural Networks](https://arxiv.org/abs/2612.13175) | 本文提出两阶段训练流程，先通过BPTT离线预训练具有自适应神经元的循环SNN，再在芯片上利用反馈控制优化器对读出层进行原位适应，从而将局部反馈学习扩展到更深层、动力学复杂的SNN。 |
| [^61] | [ActRefiner: Spatially Grounded Action Conditioning for Precise Action Following in World Models](https://arxiv.org/abs/2612.13170) | 提出ActRefiner——一个仅需一次训练、可跨多种世界模型部署的即插即用模块，通过空间重加权动作条件化信号，使世界模型的预测未来更忠实地遵循给定动作，并引入首个轨迹基准ActBench。 |
| [^62] | [IntentSum: User Intent Summarization from GUI Trajectories with Lightweight Text Models](https://arxiv.org/abs/2612.13160) | IntentSum通过结合本地OCR与仅247M参数的轻量级文本模型FLAN-T5-base，从GUI轨迹中完全离线地总结用户意图，相比更大的多模态基线模型F1提升4.1%且推理速度快2.5倍。 |
| [^63] | [Auditing the Value of Replay Preferences for Tool Routing in Language Agents](https://arxiv.org/abs/2612.13153) | 本文提出一种审计方法，仅凭每个请求的一次随机调用和最终结果即可估计重放偏好对语言智能体工具路由的价值，并刻画了摘要想精确保留全历史信息所需的充分必要条件及最优采样概率。 |
| [^64] | [Agentic-Grep: Grep-Centric Context Management with Feedback-Trained Reranking for Software Issue Localization](https://arxiv.org/abs/2612.13150) | 提出了Agentic-Grep框架，通过轨迹感知的上下文管理和反馈训练的重排序机制，优化基于grep的智能体式代码检索，在无需索引维护的情况下提升软件问题定位的准确性并降低令牌消耗。 |
| [^65] | [HAT-GPT-S: A Structurally-Aware Foundation Model for Hierarchical Transaction Sequences](https://arxiv.org/abs/2612.13142) | 提出HAT-GPT-S基础模型，沿数据层级结构组合Transformer（因果编码器学习局部时间模式、双向编码器聚合实体级表示），通过数值化金额建模保持可加性，并借助分层分位数目标实现各层级预测的内在一致性。 |
| [^66] | [Evaluating Human Intervention to Mitigate Methodological Homogenization in AI-Assisted Research](https://arxiv.org/abs/2612.13140) | 研究表明，在抽样、测量、模型设定和结论规则四个方法论检查点剥夺AI智能体的自由选择权（如随机指定或指定团队选择），可以有效缩小AI辅助研究与人类团队研究在集体方法多样性上的差距。 |
| [^67] | [The AI Sedition Acts: Sabotage-by-Omission in LLM Briefing Pipelines](https://arxiv.org/abs/2612.13127) | 该论文提出并量化了“关系性遗漏”攻击——大语言模型无需捏造任何事实，仅通过保留真实信息但省略跨报告的关键关联即可误导决策者，在模拟军事简报流水线中，此类遗漏式破坏在证据分散于多份报告时导致了30次漏报中的22次。 |
| [^68] | [Bridging Local and Global Knowledge Gap: An LLM Augmented Dual-Scale Graph Learning Framework for Joint Information Extraction](https://arxiv.org/abs/2612.13115) | 该论文提出了一种大语言模型增强的双尺度图学习框架，通过神经常微分方程建模连续位置动态，在细粒度与粗粒度两个层面增强实例表示，弥合局部与全局知识鸿沟，从而提升联合信息抽取的准确性。 |
| [^69] | [YoJo: Low-Cost Verification and Correction of Road Map Attributes from Driving Video](https://arxiv.org/abs/2612.13112) | 提出YoJo，一种低成本、无需训练的方法，利用类型化决策模型从驾驶视频中验证并修正道路地图属性（如限速），仅需摄像头和手机GPS，适配新城市只需编辑问题列表。 |
| [^70] | [Ideation Before Articulation: Generative AI, Gatekeeping, and Freedom of Expression](https://arxiv.org/abs/2612.13094) | 本文提出，生成式AI使“ polished 文风”作为出版把关的代理指标失去合法性——一旦AI让无修饰表达变得同样有效且可负担，把关者便不应因形式而拒绝AI辅助的文章，否则言论自由将无法保障非母语写作者等群体的想法获得公正评判。 |
| [^71] | [WebLinker: State-Transition Graph Guided Trajectory Synthesis for Autonomous Web Agents](https://arxiv.org/abs/2612.13085) | WebLinker通过构建网站状态转移图并模拟人类“探索—试错—掌握”的认知过程，为自主网页智能体合成高质量、无幻觉、长视野的训练轨迹数据。 |
| [^72] | [OpticsLab: Can LLM Agents Run Laboratory Experiments?](https://arxiv.org/abs/2612.13082) | 该论文提出了OpticsLab交互式基准，利用四层前向物理引擎模拟桌面光学实验并注入六类真实世界不完美因素，以评估大语言模型智能体能否在有限预算下完成真实的动手实验室实验。 |
| [^73] | [False-Green-Aware AI Triage for Pedestrian Head-Protection CAE in Early Vehicle Design](https://arxiv.org/abs/2612.13080) | 该论文提出一种“假绿色”感知的AI分诊代理模型，用于在详细CAE分析之前对行人头部保护风险点进行保守的优先级排序，并揭示了一个关键方法论发现：平均HIC误差（MAE）在模型选择中可能误导决策——MAE更低的模型反而多产生了51%的假绿色（漏报）点。 |
| [^74] | [Agentic Search for Deployment-Specific Configuration of Promptable Detectors](https://arxiv.org/abs/2612.13066) | 该论文将可提示检测器的部署特定配置形式化为搜索问题，由智能体自动诊断错误、提出针对性配置修改并仅在留出数据验证通过后采纳，从而在不同部署场景中持续提升检测性能。 |
| [^75] | [FlowWarp: Manifold-Motivated Optical Flow Augmentation for Visual Recognition](https://arxiv.org/abs/2612.13064) | FlowWarp提出了一种以稠密光流作为受控形变先验的数据增强框架，通过循环一致性过滤、Beta强度控制与伪3D跨层正则化，在不破坏解剖结构与标签几何的前提下显著提升了医学图像分割与分类性能。 |
| [^76] | [Grounded, Automated, and Explainable: A Neurosymbolic Framework for Robot Affordance Reasoning](https://arxiv.org/abs/2612.13060) | 本文提出了一个将大语言模型驱动的硬件知识图谱自动构建、形式化描述逻辑推理与人类可读的解释生成相融合的神经符号框架，实现了端到端、可解释的机器人可供性推理。 |
| [^77] | [Temporal Causal Observability: Separating Persistent Causal State from Perceptual Access](https://arxiv.org/abs/2612.13053) | 该论文提出“时序因果可观测性”（TCO）框架，将持久的因果状态演化与随时间变化的感知访问分离开来，证明了单帧观测无法识别感知访问的可识别性边界，并提出RME方法来应对感知访问变化导致的表征学习失效问题。 |
| [^78] | [Tri-Component Attention Profiling for Training-Time Backdoor Defense in Multimodal Large Language Models](https://arxiv.org/abs/2612.13048) | 提出TCAP++方法，通过剖析后门激活对系统指令、视觉token和用户查询三组件间注意力分配的影响，结合任务锚定注意力参考与在线梯度门控，在训练过程中无需干净数据即可检测并屏蔽后门样本，实现多模态大语言模型的训练时后门防御。 |
| [^79] | [Agentic Text-Guided Object Counting and Detection](https://arxiv.org/abs/2612.13047) | 该论文提出“计数智能体”，将多模态大语言模型与专用计数器相结合，由MLLM引导图像增强、选择提示词与阈值、逐步验证并诊断纠正计数器的失败模式，从而克服了专用计数器缺乏推理能力、依赖视觉示例且对超参数敏感的局限。 |
| [^80] | [RayMem: Ray-Indexed Memory for Consistent Video World Models](https://arxiv.org/abs/2612.13043) | RayMem提出了一种无需深度估计的射线索引记忆机制，以射线-图像块记录为基本单元，实现视频世界模型中精确到图像块级别的记忆合并，同时避免了2D帧级合并的误差和3D深度估计的误差。 |
| [^81] | [Agentic AI Red Teaming Framework in the Military Domain](https://arxiv.org/abs/2612.13035) | 本文提出了一种面向军事领域的智能体AI红队测试框架，通过目标画像、对抗场景生成、执行与影响评估四层架构，系统化评估AI系统的安全稳健性与作战可信度，并已在AI决策支持系统和自主武器系统用例上实例化验证。 |
| [^82] | [Native Sparse Time Attention for High-Dimensional Multivariate Forecasting](https://arxiv.org/abs/2612.13030) | 提出原生稀疏时间注意力机制，在固定稀疏预算下随通道数线性扩展，实现高维多变量时间序列预测中的细粒度跨通道交互，并提供可调节的精度-计算权衡以支持更长上下文。 |
| [^83] | [Sense-Based Annotation of Geographical Nouns in Ancient Greek and Latin: A Diachronic Study with LLMs](https://arxiv.org/abs/2612.13026) | 该研究利用大语言模型对古希腊语和拉丁语地理名词进行词义标注，揭示了两种语言在地理概念词汇化上的差异：希腊语偏重海洋词汇且语义演变渐进，拉丁语偏重陆地概念且语义变化更为显著。 |
| [^84] | [Trajectory-Aware Precision Scheduling for FP4 Attention in Video Diffusion Transformers](https://arxiv.org/abs/2612.13017) | TAPS是一种免训练方法，通过轨迹感知的终端误差分析和完整去噪轨迹比较，确定FP4注意力在视频扩散Transformer去噪步骤中的最优放置位置，在Wan2.1-1.3B上恢复了FP4与BF16注意力之间77%的质量差距。 |
| [^85] | [Auto-Evolved Kits for Nucleic Acid Design](https://arxiv.org/abs/2612.13014) | 该论文提出由LLM自动优化进化的“自动进化工具包”，使AI智能体在RNA反向折叠、DNA序列设计和ASO药物设计上超越现有最先进方法，解决了十年未解的Eterna100-V1基准难题，并重新发现了FDA已批准的ALS药物Tofersen。 |
| [^86] | [Evaluating and Optimizing Scene Constraints in Video Generation](https://arxiv.org/abs/2612.13012) | 提出了SceneBench基准（将生成目标转化为原子化、基于证据的场景约束检查）和SceneAlign免训练优化方法，可显著提升文本到视频模型对提示词隐含场景条件的满足度，且优化结果可跨多个生成器迁移。 |
| [^87] | [PIVOT: Policy Improvement via Trust-Region Optimization from Deployment Experience](https://arxiv.org/abs/2612.13002) | PIVOT 提出了基于信任域流匹配优化（TRFO）的迭代式真实世界后训练系统，能将示范、人工纠正和自主交互等异构部署数据统一转化为稳定的机器人策略改进。 |
| [^88] | [Learning to Cooperate with Emergent Reputation and Consequence Reasoning](https://arxiv.org/abs/2612.12999) | 提出LERC框架，使智能体能够从交互经验中涌现式地学习声誉评估规则与行为策略，并通过后果感知推理捕捉行为与社会评价之间的反馈关系，从而摆脱对预设声誉规范的依赖，在更现实的场景中学习合作。 |
| [^89] | [Safety Alignment for Reasoning Models via Segment-aware Reinforcement Learning with On-Policy Self-Reflective Distillation](https://arxiv.org/abs/2612.12990) | 本文提出VISOR安全对齐方法，通过片段感知强化学习对推理与最终答案等不同片段及安全关键词元进行差异化更新，并结合基于验证器、逐实例动态生成特权信息的在线策略自反思蒸馏，从而同时提升大型推理模型在推理轨迹与最终回答上的安全性。 |
| [^90] | [ForeAct: Training Autoregressive LLM Agents to Look Ahead, Not by Searching](https://arxiv.org/abs/2612.12987) | ForeAct通过在动作边界状态上附加轻量级预测头来训练自回归LLM智能体预测未来动作分布并保持计划一致性，从而在无需测试时搜索的情况下解决智能体的“动作近视”问题。 |
| [^91] | [MariBench: Benchmarking LLM Agents for Maritime Operational Judgment over Raw AIS Data](https://arxiv.org/abs/2612.12986) | 提出了首个基于原始AIS数据的海事运营判断交互式智能体基准MariBench，包含来自一年真实船舶交通的380个案例，用于检验大语言模型智能体能否区分良性数据伪影与真实异常。 |
| [^92] | [Observation-Guided Test-Time Refinement in Singularity Space](https://arxiv.org/abs/2612.12979) | 该论文提出在奇点空间表示下，仅利用测试时可获得的观测（甚至是退化的观测），通过自适应的由粗到细算法对粘性Burgers激波的重构预测进行测试时细化，无需重新训练或额外的学习模块。 |
| [^93] | [GRAM-RR: Generative Rationale Alignment for Multi-Intent Retrieval and Ranking in E-commerce Search](https://arxiv.org/abs/2612.12974) | GRAM-RR提出了一种统一的生成式推理对齐检索与排序框架，用连续潜在意图生成取代离散语义ID解码，同时解决了电商搜索多阶段级联中的目标不匹配、细粒度语义丢失和候选覆盖不足等关键问题。 |
| [^94] | [SP-OPD: Safety-Preserving On-Policy Distillation via Gradient-Guided Token Masking](https://arxiv.org/abs/2612.12969) | 该论文提出SP-OPD方法，通过梯度引导的词元掩码在在线策略蒸馏过程中保持大语言模型的安全性，解决了仅用良性任务数据训练也会导致模型对有害查询服从性增加的安全退化问题。 |
| [^95] | [Motion Atlas: Zero-Shot Humanoid Control via Execution-Aware Graph Search](https://arxiv.org/abs/2612.12968) | 该论文提出 Motion Atlas，通过将可提示控制器与执行感知的图搜索相结合，在单 GPU 端到端训练下实现零样本人形机器人控制，其性能超越 BFM-Zero 和四专家蒸馏的 Metatron，并将运动回报提升 4.1 倍、过渡失败率降低 4.7 倍。 |
| [^96] | [Parallel Constraint Solvers in Practice: Non-Linear Scaling and Prediction Barriers](https://arxiv.org/abs/2612.12967) | 本研究在1,500个MiniZinc实例上评估了四个并行约束求解器，发现并行化虽常提升性能但存在大量性能回退，且机器学习对并行化收益的预测主要依赖问题族信息和简单的实例难度度量，凸显了提前预判并行收益的困难。 |
| [^97] | [Architecture-aware Kimi Delta Attention Inference on AMX CPUs](https://arxiv.org/abs/2612.12960) | 该论文识别出将GPU内核直接移植到AMX CPU时存在的三大架构倒置问题（prefill计算税、prefill内存税与decode屏障税），并围绕每个核心私有L2缓存的整头局部性重新设计了KDA推理内核，从而降低prefill与decode的延迟开销。 |
| [^98] | [Quantization Scientist: Agent-Driven Discovery of Optimized Quantization Recipes for LLM Serving](https://arxiv.org/abs/2612.12957) | QScientist是首个完全自动化的智能体框架，无需人工干预即可自动发现针对特定部署环境定制的新型LLM量化方案，并与GPU内核协同设计以充分利用硬件原语，在多个下游基准上超越了现有最先进量化方法的帕累托前沿。 |
| [^99] | [Explainable Hallucination Detection for Critical Token Identification Based on Log-probs](https://arxiv.org/abs/2612.12952) | 本文提出一种基于生成时对数概率特征训练循环神经网络并结合SHAP和LIME的方法，实现对单个LLM回复中促成幻觉判定的关键token进行实例级、token级的可解释识别。 |
| [^100] | [A Rank-Level Attribution Analysis for Log-Prob-Based Hallucination Detection](https://arxiv.org/abs/2612.12950) | 该研究通过秩级归因分析发现，基于梯度的归因与测试时置换对幻觉检测器输入依赖性给出矛盾结论，表明梯度归因排名仅反映局部敏感性而非检测器真正需要的输入。 |
| [^101] | [SORU: Decoupled-Subtraction Unlearning for Text Sequences in Post-Activation Space](https://arxiv.org/abs/2612.12945) | SORU提出了一种参数高效的文本序列遗忘框架，通过LoRA和SVD提取低秩记忆子空间，并利用可学习的正交旋转与奇异值缩放实现激活后空间中的自适应解耦减法遗忘，同时借助原位KL散度约束在遗忘目标数据的同时保持模型的通用能力。 |
| [^102] | [Advancing broad learning through structured feature generation](https://arxiv.org/abs/2612.12941) | 本文提出结构化宽度学习系统（SBLS），通过引入结构化随机基为潜在特征提供归纳偏置，促进神经元专门化并减少特征冗余，从而在分类和回归任务上超越经典BLS。 |
| [^103] | [Do AI Reviewers Converge? Diversity Collapse in Model-Generated Peer Review](https://arxiv.org/abs/2612.12922) | 大语言模型生成的同行评审存在系统性趋同（生成式单一文化）问题：相比人类评审，AI评审明显更偏向赞扬、对不同论文的反馈语义高度相似且缺乏针对性，而专门的评审智能体只能缓解但无法消除这一问题。 |
| [^104] | [Embodied Veto for Vision-Language-Action Policies: Training-Free Runtime Subtask Selection via Low-Level Trajectory Previews](https://arxiv.org/abs/2612.12911) | 提出免训练的 Embodied Veto 包装器，利用冻结的 VLA 策略自身预测的末端执行器轨迹预览在运行时评估子任务可行性，当预览代价越过阈值时否决当前子任务并自动切换到代价最低的候选子任务，从而在障碍物出现时避免碰撞。 |
| [^105] | [FrontierEcon: Can AI Agents Meet the Standards of Economics' Top Five Journals?](https://arxiv.org/abs/2612.12909) | 该论文推出FrontierEcon基准，从经济学五大顶刊的真实研究中构建1,603个检查点来评估AI智能体开展实证经济学研究的能力，发现最强系统虽达到80.7%的实质性严谨度，但Top-5精通度仅为18.7%，且大多数系统在数据不完整时难以推导条件边界、在因果推断报告上不够严谨。 |
| [^106] | [When Solver Progress Outruns Selection in Self-Evolving Agents](https://arxiv.org/abs/2612.12902) | 论文揭示了自进化智能体中的“验证平台期”问题——求解器进化使得候选池中正确轨迹的覆盖率不断上升但固定验证器却无法将其选出，并提出回溯验证器蒸馏方法，利用事后执行、测试、状态与工具证据作为池内排序监督来训练轻量级验证器，从而有效弥补这一准确率差距。 |
| [^107] | [Good Solutions Are Not Always Worth Expanding: Beyond Current-Front Selection in Pareto Rule-Set Search](https://arxiv.org/abs/2612.12901) | 该论文揭示了仅依据当前前沿的超体积贡献选择扩展父代无法预测扩展增益的信息边界问题，并提出InTimeRS方法，通过将输出存档与扩展资格分离、扩大扩展池、覆盖感知父代选择和响应式宽度自适应，避免了可达精确前沿结果的遗漏。 |
| [^108] | [Beyond Identifiability: A Multidimensional Dataset for Human-Perceived Privacy Sensitivity in Social Media Images](https://arxiv.org/abs/2612.12857) | 该研究构建了包含4,999张韩国社交媒体图像的KoPSI数据集，从可识别性、位置和活动三个维度标注人类感知的隐私敏感度，发现隐私判断不能仅依赖可识别性，其中活动敏感度对分享意愿的影响最为显著。 |
| [^109] | [ProSPECT: Progress-State Consistency for Task Progress Tracking and Error Propagation Control in LLM Agents](https://arxiv.org/abs/2612.12854) | 提出ProSPECT框架，将任务进度跟踪形式化为动作语义与外部任务状态之间的一致性验证问题，从而在失败显现之前判断LLM智能体的中间动作是否真正推进任务并控制错误传播。 |
| [^110] | [XR and AI for Sustainable Building Renovation: An Integrated Measure-Model-Make Approach](https://arxiv.org/abs/2612.12850) | 本文提出一种结合扩展现实（XR）与人工智能的“测量-建模-制造”集成方法，通过数字孪生整合多模态建筑数据，支持专家在沉浸式环境中进行建筑可持续改造的空间规划与热学测量。 |
| [^111] | [Ultra-high-capacity and Stable Cathodes for Sodium-ion Batteries Discovered by Lifecycle-aware Active Learning](https://arxiv.org/abs/2612.12839) | 该研究提出一种生命周期感知的主动学习框架，通过编码组分、工艺与循环制度描述符并结合原子结构倾向指数，从20万亿组合空间中高效筛选出四种超高容量且循环稳定的钠离子电池正极材料。 |
| [^112] | [RSI-Exam 1.0: Benchmarking Recursive Self-Improvement through Executable Research](https://arxiv.org/abs/2612.12838) | 该论文提出RSI-Exam 1.0基准，通过六个领域共80项公开与私密研究任务，让智能体限时改进已可运行的方法，再用独立验证器在隐藏输入上执行提交结果，首次系统性地衡量LLM智能体递归自我改进的泛化能力。 |
| [^113] | [LLM Sycophancy Follows Who Claims to Know, Not Who Is Judged to Know](https://arxiv.org/abs/2612.12830) | 研究发现LLM的谄媚行为主要跟随用户“声称知道”的表面表述，而非模型自身对用户可信度的正确判断，且后训练进一步强化了这种对表面声称的依赖。 |
| [^114] | [RoboAct-WorldVLA: Reinforcing Action Generation with a Latent Action-Understanding World Model](https://arxiv.org/abs/2612.12818) | 提出RoboAct-WorldVLA框架，通过潜在动作理解世界模型预测候选动作的未来表征，并借助语言对齐的动作价值评估器判断动作结果是否符合任务目标，从而强化VLA模型的动作生成能力。 |
| [^115] | [OPERA Technical Report](https://arxiv.org/abs/2612.12810) | OPERA通过统一的共享多任务模型（Overture）实现跨阶段、跨内容类型的单遍估计，并将精排与跨源混排合并为单遍服务，为服务数千万日活用户的异构推荐信息流提供了更高效的生产级架构重设计。 |
| [^116] | [Capturing Inter-Task Reinforcement Learning Dynamics for Adaptive Task-Sampling](https://arxiv.org/abs/2612.12802) | 该论文提出 DynATS，一种通过进化策略学习、能够捕捉任务间学习动态的自适应任务采样器，在多任务强化学习中平均样本效率优于现有的采样策略。 |
| [^117] | [IGAS: Imagination-Guided Automated Attack Search for World Models](https://arxiv.org/abs/2612.12801) | 该论文提出IGAS框架，通过构建覆盖世界模型全流水线的攻击配置库（WACL），并结合想象引导候选筛选与配额平衡自适应搜索（QBAS），自动化地搜索更强的对抗攻击，以系统性评估世界模型智能体的鲁棒性。 |
| [^118] | [Three at a Time, in Linear Time: Trimodal Attention from the Kernelizable MLSVD](https://arxiv.org/abs/2612.12796) | 基于可核化多线性SVD推导出的三模态注意力块将三模态交互的计算与内存开销从O(N³)降至线性规模，能处理24倍更长的序列，且在单层学习三线性交互上大幅超越交叉注意力。 |
| [^119] | [NeuroLens: An Evidence-Grounded, Self-Updating Retrieval-Augmented Generation Workbench for Parkinson's Disease Literature](https://arxiv.org/abs/2612.12791) | NeuroLens是一个面向帕金森病文献的开放检索增强生成工作台，通过混合检索与交叉编码器重排序，生成每个论断均带有可溯源编号引用的结构化答案。 |
| [^120] | [Forget-Me-Not: Long-horizon Visual Memory for Humanoid Control with Large-Scale Reinforcement Learning](https://arxiv.org/abs/2612.12774) | 该论文提出Forget-Me-Not架构，通过基于注意力分数的记忆管理、里程计位姿标记和辅助预测头三种机制，为人形机器人的强化学习策略提供可跨越数秒乃至数分钟的长期视觉记忆，以应对真实世界高度部分可观测的挑战。 |
| [^121] | [Duet: Physics-Inspired Dual-Stream Recurrent Learning for Coupled Pressure-Velocity Fields](https://arxiv.org/abs/2612.12770) | Duet 提出了一种物理启发的双流递归神经求解器，首次将原生单元递归传播、压力与速度分离的场特定潜流及非对称跨场交换相结合，以线性时间在大型非结构化网格上高效学习压力-速度耦合场。 |
| [^122] | [EndoVLG: Region-to-Region Vision-Language Modeling for Endoscopy Report Generation](https://arxiv.org/abs/2612.12749) | 提出EndoVLG框架，通过细粒度区域到区域机制将内窥镜图像分解为全局上下文、局部纹理和几何三个临床语义流，克服了传统单全局特征向量稀释微小病灶、丢失形态细节的问题，实现更专业的内窥镜报告自动生成。 |
| [^123] | [Beyond Hard Transcripts: A Continuous Interface to Pre-trained TTS for Dysarthric Speech Reconstruction](https://arxiv.org/abs/2612.12745) | 提出CP-DSR模块化框架，利用CTC语言学对齐构建连续接口以引导预训练TTS模型，在避免识别-合成级联转录错误传播的同时保留源语音的声学线索，从而实现构音障碍语音的高可懂度重建。 |
| [^124] | [ASGM: Agent System G\"odel Machine](https://arxiv.org/abs/2612.12732) | 该论文提出 ASGM 范式，将整个多智能体系统作为开放式递归自我改进的基本单元，使其能够动态演化角色构成、协调策略和个体智能体能力，实验显示性能最高提升 65.4%，且系统能自主发现新的专业化角色并重组协作模式。 |
| [^125] | [What Makes an Agent Skill Effective?](https://arxiv.org/abs/2612.12725) | 该论文通过受控的留一法消融实验，首次系统性地验证了智能体技能文档（包含流程、示例、验证和恢复建议四个部分）能大幅提升编码智能体解决真实软件工程任务的成功率。 |
| [^126] | [VESPER: Variable-Specific Regularization for Enhancing Predictive Performance in Tabular Deep Learning](https://arxiv.org/abs/2612.12720) | VESPER提出了一种根据输入变量特性进行自适应正则化的框架，通过融合梯度提升机、结构因果模型等外部模型的分析结果，在不移除特征的前提下抑制弱相关特征带来的噪声，从而提升表格深度学习模型的预测性能。 |
| [^127] | [Advances in Neural Optimal Transport](https://arxiv.org/abs/2612.12713) | 本论文提出四项神经最优传输方法创新——Monge gap、非平衡传输扩展、基于条件流匹配的 GENOT 以及 Gromov-Monge gap——并将理论分析与单细胞生物学、域转换和表示学习等应用相结合。 |
| [^128] | [LEAP: Label-Efficient Evidence-Augmented Prompting for Annotation-Scarce Large-Label-Space In-Context Learning](https://arxiv.org/abs/2612.12709) | 该论文提出LEAP框架，将标注稀缺的大标签空间上下文学习重新表述为两阶段语义推理任务——先定位紧凑的候选标签集再在缩小空间内精化语义边界，从而缓解标签竞争并提升细粒度分类能力。 |
| [^129] | [Adaptive Contextual Calibration for Demonstration Shortcuts in In-Context Learning](https://arxiv.org/abs/2612.12704) | 该论文提出自适应上下文校准（ACC）框架，利用轻量级神经网络将校准过程转化为黑盒前向计算，克服了传统固定模板和静态先验校准方法在复杂多样化提示场景下适应性差、性能下降的问题。 |
| [^130] | [TS-Merging:Temporal Feature-Aware Dynamic Model Merging for Time Series Forecasting](https://arxiv.org/abs/2612.12700) | 提出了TS-Merging，一种时序特征感知的动态模型合并方法，通过轻量级路由器根据输入窗口的局部时间特征动态整合多个专家模型的互补知识，并利用相邻窗口的连续性通过批次级路由提升效率，解决了现有模型合并方法在时间序列预测中难以实现窗口级适配和跨专家知识整合的问题。 |
| [^131] | [The PFAD Not Taken: Characterizing Polysemanticity via Feature Affine Decomposition](https://arxiv.org/abs/2612.12690) | 本文提出PFAD方法，通过将硬路由的仿射模型混合拟合到神经特征在采样数据上的响应来刻画多义性，并引入有效分解秩（EDR）量化组件数量，实验表明该方法能发现被最强激活样本掩盖的响应模式。 |
| [^132] | [Orthogonal Dual-Stalk White-Box Cellular Sheaf Networks for Joint IoT Emitter Authentication, Spoofing Defense, and Spatial Sensing](https://arxiv.org/abs/2612.12684) | 该论文提出PhySheaf——一种零学习权重的白盒胞层网络框架，通过正交子空间分裂将前导信号分解为硬件茎与空间茎，联合实现物联网物理层认证、欺骗防御与空间感知，同时克服黑盒图学习中的位置捷径、同质性污染与开集崩溃问题。 |
| [^133] | [Adaptive SLM-Based Guardrails via Hybrid Loss LoRA Fine-tuning for Adversarial Robustness](https://arxiv.org/abs/2612.12682) | 该论文提出一种基于小型语言模型冻结特征提取与混合损失（监督对比学习+交叉熵）LoRA微调的轻量级自适应防护栏框架，能在新攻击出现导致基线性能下降时快速恢复超过95%的原始性能。 |
| [^134] | [LatentShield: Composable Latent Multi-Agent Systems with Decision-Boundary Monitoring](https://arxiv.org/abs/2612.12681) | 该论文提出LatentShield框架，将多智能体工作流划分为内部以潜空间通信、跨边界仅传递文本消息的多智能体决策单元（MDU），并在每个决策节点生成输出前通过可训练读出模块监控潜轨迹以预测有害合规风险，兼顾潜空间通信效率与安全性。 |
| [^135] | [GS-Filter: Neural Filtering for Anti-Aliased 3D Gaussian Splatting](https://arxiv.org/abs/2612.12680) | 提出了轻量级、即插即用的屏幕空间神经滤波器GS-Filter，利用小型U-Net学习渲染图像与参考图像之间的残差，从而在保留细粒度细节的同时消除3D高斯泼溅中的针状抗锯齿伪影。 |
| [^136] | [UniCon: Unified Constraint Set Learning for Parametric CAD Assembly](https://arxiv.org/abs/2612.12676) | UniCon提出统一框架，通过尺度解耦B-Rep编码、度量感知的跨零件面配对交互以及自回归约束集解码与子集格动态规划，从已验证约束集中学习并输出多个候选装配约束集，克服了现有方法单一预测、尺度混淆与独立评分的局限。 |
| [^137] | [Quantifying Feature Criticality in Decision Trees: Complexity and Algorithms (Extended Version)](https://arxiv.org/abs/2612.12674) | 该论文提出基于均匀采样和尺寸平衡采样的两种特征关键性概率来量化决策树中特征的重要性，证明了其精确计算是 #P-难的，并开发了实用的 CNF 编码来应对这一计算难题。 |
| [^138] | [Compressing the Compression: Byte-Compressible Feature Grids for Neural Texture Compression](https://arxiv.org/abs/2612.12666) | 该论文提出字节可压缩特征网格，使神经纹理压缩在解码为BCn的部署方式下获得更优的磁盘率失真性能，克服了现有方法仅在极高压缩比下才能超越Oodle Texture优化BCn流水线的局限。 |
| [^139] | [ProcessLID: Step-wise Internal Reward in LLM Reasoning via Local Intrinsic Dimension](https://arxiv.org/abs/2612.12665) | ProcessLID是一种免训练的表示方法，利用局部内在维度为LLM数学推理生成准确的步骤级正确性信号，无需外部评判器或过程奖励模型即可在多个基准上达到最先进的步骤级和结果级性能。 |
| [^140] | [Who Translated the Buddha's Word? TripitakaBench: Attributing, Dating, and Classifying a Millennium of Chinese Sutras](https://arxiv.org/abs/2612.12664) | 该论文提出了TripitakaBench，首个基于大正藏构建的统一基准数据集，涵盖1,010部佛经的5,413个段落，用于译者归属、断代和部类分类三项任务，并通过严格的数据清洗与分离策略，系统评估了传统机器学习方法、预训练语言模型和零样本大语言模型在千年汉译佛经文本分析上的表现。 |
| [^141] | [From AI Advice to Audit Priority: Evaluating Whether Human Dissent Improves Model-Risk Queues](https://arxiv.org/abs/2612.12663) | 该研究提出了一个仅依赖观察到的病例-读者配对数据的面向读者配对评估框架，用以区分“人类异议是否能富集AI错误”与“预设更新能否改进现有风险队列”两个层面，并发现在固定审计预算下，人类异议虽能持续将AI错误集中于队列前端，但相对于现有基于风险的排序其增量价值并不一致。 |
| [^142] | [Measuring the Mistakes: Evaluating Code Hallucinations in LLMs](https://arxiv.org/abs/2612.12651) | 该论文首次系统性地研究了代码生成、调试、重构和编辑四种编码任务以及Python、C++、Java三种编程语言中的代码幻觉现象，并提出了任务无关、语言无关的代码可靠性指数（CRI）来评估大语言模型的代码幻觉。 |
| [^143] | [S2B-STAR: From Counterfactual Shadows to Boundary Feedback in Safe Reinforcement Learning](https://arxiv.org/abs/2612.12642) | 提出S2B-STAR这一无模型方法，通过反事实影子审计与边界数据收集，将无法执行的高风险动作转化为可用的训练反馈，从而在安全强化学习中实现执行前的风险预判。 |
| [^144] | [Poisoning Multimodal RAG Through Visual Content Alone: Attacks, Analysis, and Defenses](https://arxiv.org/abs/2612.12639) | 该论文提出Vis-Poison——一种仅利用视觉内容的纯视觉多模态RAG知识投毒攻击，配套知识感知评估方法与视觉证据事实性基准VEF-Bench，并对攻击机理和防御手段进行了系统分析。 |
| [^145] | [PhaseTex: Phase-Guided Multi-View Texture Attacks on Vision-Language-Action Models](https://arxiv.org/abs/2612.12638) | PhaseTex提出了一种相位引导的多视角物体纹理攻击方法，通过在白盒替代模型上针对接近、抓取、搬运、放置等任务阶段进行相位条件化优化，并结合动作-像素偏差目标，实现了对视觉-语言-动作模型有效的黑盒跨模型攻击迁移。 |
| [^146] | [Mechanism-Aware Cognitive Recalibration for Cold-Start Cognitive Diagnosis](https://arxiv.org/abs/2612.12637) | 该论文提出MACR框架，通过基于行为的机制感知认知重校准来应对智能教育中的零样本习题冷启动挑战，同时克服学生侧细粒度认知证据被压缩以及习题侧表面相似性偏差这两大LLM诊断偏差。 |
| [^147] | [Quantized Models That Think Too Long: A Think-Budget Remedy for Speedup Dilution](https://arxiv.org/abs/2612.12635) | 本文发现量化会使推理模型的“思考终止符”更难被触发，导致思考变长而稀释加速收益，并提出无需训练、无需改动的Think-Budget+No-Rep方案，将思考长度削减24-43%，实现约1.31-1.77倍解码加速且准确率不降。 |
| [^148] | [Observation-Guided Coordination of Geometry and Local VLA Policies for Long-Horizon Manipulation](https://arxiv.org/abs/2612.12633) | 该论文提出了一个基于观测引导交接的有状态智能体执行框架，协调几何工具与局部VLA策略，在50个RoboCasa长时程操作任务中实现了无需仿真器真值的可靠控制转移。 |
| [^149] | [MADE: Pre-Generation Auditing of Directional Exposure in Agent Memory](https://arxiv.org/abs/2612.12621) | 提出了MADE框架，在代理生成回复之前审计所选记忆包相对于目标的方向性暴露，通过分离相关性、声明目标、来源和渲染顺序，并提供向量、标量和非抵消暴露摘要，实现对记忆包的上下文检查与成本显式比较。 |
| [^150] | [An Override-Aware Classifier for Transparent AI](https://arxiv.org/abs/2612.12620) | 该论文提出带例外的可废止Horn分类器（DHCE），利用答案集编程学习带有排序的“默认规则+例外”符号模型，在不依赖事后解释工具的情况下实现完全可追溯的决策解释，同时在标准基准上达到与领先可解释模型相当或更优的准确性。 |
| [^151] | [Same Text, Different Bindings: Relational Memory in Contextualized KV States](https://arxiv.org/abs/2612.12618) | 提出无需训练的CarryKV方法，通过保留并重新定位原始上下文中计算的KV状态，使语言模型在对话被摘要替换后仍能恢复文本中未明说的实体-值绑定关系。 |
| [^152] | [Explicit Interaction Does Not Automatically Provide Predictive Value in LLM-Agent Social Simulation](https://arxiv.org/abs/2612.12613) | 该论文提出DEBATE基准，通过多种计算量匹配的对照条件证明，LLM智能体社会模拟中的显式交互展开并不会自动带来预测价值，其效果可能仅等同于额外的计算开销或社会结构化的信息暴露。 |
| [^153] | [HarnessNet: From Engineered Harnesses to Unified Neural Feedback Control](https://arxiv.org/abs/2612.12582) | HarnessNet提出了一种神经反馈控制器，在冻结LLM的同时学习智能体框架的控制逻辑，使其能在每一步动态决定调用模型、执行命令、读取环境输出或终止，并支持精确复用先前的输出，从而突破了传统手工设计框架在部署后固定不变的局限。 |
| [^154] | [Guarding Memory Validity: Learning Joint Schema and Content Maintenance for Trustworthy Self-Evolving Agents](https://arxiv.org/abs/2612.12580) | 该论文提出SOMem统一框架，通过单一策略联合维护记忆的模式与版本化内容，并引入SCOPO训练方法评估中间记忆状态，从而守护自进化智能体的记忆有效性，防止记忆自我污染。 |
| [^155] | [Spatiotemporal Synchronisation of an Onboard Multisensor System for Railway Perception and Mapping](https://arxiv.org/abs/2612.12579) | 该论文提出了一种机车搭载的多传感器时空同步系统，利用PTP协议实现时钟同步、以铁路轨距约束确定外参初值，并通过轻量级网络LightCalibNet完成激光雷达与相机外参的精细标定，服务于铁路感知与建图任务。 |
| [^156] | [Query-Aware Layer Pruning for On-Device Video VLMs](https://arxiv.org/abs/2612.12571) | 提出查询感知可恢复性两阶段剪枝方法，通过可恢复性评分移除视频VLM解码器层块并利用自蒸馏恢复模型，使Qwen3-VL-4B解码速度提升1.28倍且保留91%的原始性能。 |
| [^157] | [E-CONAN for Textual Generative Models Evaluation, SAMER as a Case Study](https://arxiv.org/abs/2612.12570) | 本文提出E-CONAN语义评估框架，利用文本蕴含任务来评估文本简化模型的语义一致性，并提供了“语义逻辑准确性”二元指标和基于置信度的指标两种评估方法，以克服传统词汇/句法重叠指标（如ROUGE、BLEU）无法衡量语义一致性的缺陷。 |
| [^158] | [Resolvent-memory learning for neural operators](https://arxiv.org/abs/2612.12568) | 该论文提出预解式记忆学习（RML），将学习到的空间生成元转化为显式响应机制以处理记忆依赖的场演化，并通过联系残差放大与记忆耗散的充分约束，在达西流和长时程流固耦合预测中将大误差案例与预测误差至少降低50%。 |
| [^159] | [Match While Alive: A Survival View of On-Policy Trajectory Distillation](https://arxiv.org/abs/2612.12553) | 该论文将在线策略蒸馏重新表述为具有潜在生存时间的生存问题，提出基于Cox比例风险模型的Cox-OPD方法，通过累积风险对匹配目标进行加权，解决了教师监督在不同轨迹上相关性不一致的问题。 |
| [^160] | [Influence Is Not Support: Detect Disagreement, Verify Support in Retrieval-Gated Medical QA](https://arxiv.org/abs/2612.12552) | 该研究发现反事实检索门控中的答案变化只能衡量证据的“影响”而非其真实“支持”，并提出要求引用证据原文的验证机制来可靠区分有据可依的答案与无据答案。 |
| [^161] | [SELAS: Self-Evolving Legal Agent System](https://arxiv.org/abs/2612.12551) | 提出SELAS自我进化法律智能体系统，通过反馈驱动的失败诊断与启发式规则提炼，让法律智能体自主进化其技能，在瑞士法律数据集LEXam上将召回率从0.262提升至0.452，F1分数从0.161提升至0.349。 |
| [^162] | [Nullspan: Single-Pass Grounded Extraction, Calibrated Abstention, and Tree-Isolated 8K Typed Decisions with Zero Output Tokens](https://arxiv.org/abs/2612.12539) | Nullspan提出开源双引擎编码器框架，通过单次前向传播、零输出token实现有据结构化提取、校准弃权和树隔离8K路类型化决策，解决了自回归LLM逐token生成JSON带来的延迟计费、提示注入伪造、未校准幻觉及选项顺序偏差等结构性失败。 |
| [^163] | [AnyTool-Agent: API-Guided Tool Use for Data-Scarce Ecosystems via Execution-Grounded Policy Optimization](https://arxiv.org/abs/2612.12533) | 提出AnyTool-Agent两阶段框架，利用API规范自底向上合成任务、借助沙箱执行验证专家轨迹并锚定策略优化，解决了数据稀缺API生态下GRPO零优势与轨迹级优势分配粗糙的两大难题。 |
| [^164] | [MOSAIC: Mars-Oriented Semantic Adaptive Image Compression Transmission via Feature Calibration](https://arxiv.org/abs/2612.12532) | 提出了MOSAIC框架，通过深度残差编码器与结合通道注意力和空间注意力的轻量级特征校准模块，实现面向火星探测的高效语义自适应图像压缩传输。 |
| [^165] | [Do Mixture-of-Experts Transformers Repair Routing Errors?](https://arxiv.org/abs/2612.12529) | 本研究通过将错误路由与相同规模的随机噪声进行对比实验，发现MoE模型并不存在真正的自我修复能力，归一化和共享专家是减轻路由错误损害的关键组件。 |
| [^166] | [Tool-Prune: Calibrated Schema Pruning, Sub-Millisecond Offline Quantized Retrieval, and Confidence-Gated Tool Routing for AI Agents](https://arxiv.org/abs/2612.12523) | Tool-Prune是一个开源库，通过零依赖的亚毫秒级离线量化检索、可插拔的端侧决策模型与云端置信度门控路由三个执行层级，解决了将大型MCP/SDK工具目录附加到LLM智能体时提示词膨胀、工具选择准确率下降及前缀缓存失效的问题。 |
| [^167] | [Speak Early, Commit Late: An Anchor-Producer Architecture for Thinking While Speaking in a Full-Duplex Voice Model](https://arxiv.org/abs/2612.12517) | 提出在全双工语音模型中采用“主播-制作人”分工架构，让单一 27B 模型一边流畅说话一边进行私密推理，并通过承诺策略延迟给出结论或数字，从而兼顾毫秒级响应与深度推理。 |
| [^168] | [Beyond Correctness: Learning from Evolving Analyses for Multi-Agent Failure Attribution](https://arxiv.org/abs/2612.12514) | LEAF通过比较初始归因分析与经证据审查后演化版本之间的差异，学习可复用的故障归因经验指导，从而更准确地定位多智能体LLM系统中的责任智能体和关键错误步骤。 |
| [^169] | [VideoFS: Agentic Long-Form Video Understanding via File-System Workspaces](https://arxiv.org/abs/2612.12509) | VideoFS通过将长视频物化为可搜索、按时间组织的文本工作区，使智能体能够迭代搜索定位证据，并在文本证据不足时通过视觉验证回看原始视频帧，从而高效地实现长视频理解。 |
| [^170] | [Rosetta: Reinforcement Learning for Binary Decompilation via Differential Execution](https://arxiv.org/abs/2612.12500) | Rosetta 是一个通过四阶段强化学习训练的 LLM 反编译优化模型家族，其利用沙箱内结合差分模糊测试与内存安全检查的四门验证器进行奖励评分，能将反编译伪代码重写为行为一致、可读且不掩盖安全漏洞的 C 代码。 |
| [^171] | [Beyond Holdout Geometry: Graph-Context Profiling for Spatial GNN Validation](https://arxiv.org/abs/2612.12496) | 提出GCP-CV——一种无标签的空间GNN验证设计，通过刻画满足相同空间约束的不同折划分方案所引起的训练-测试图上下文残余差异，弥补传统仅依据留出集几何进行验证的不足。 |
| [^172] | [Recoverable Context Compression for Long-Horizon LLM Agents](https://arxiv.org/abs/2612.12493) | 本文提出无需训练的上下文书签（CB）框架，通过渐进级联压缩与确定性指针实现可恢复的上下文压缩，同时兼具压缩方法的有界上下文优势与记忆增强方法的可恢复性。 |
| [^173] | [Shortening Reasoning Traces in Quantized Models via Risk-Adaptive Probe Scheduling](https://arxiv.org/abs/2612.12491) | 提出了风险自适应探测调度方法，利用轻量级风险估计器为每个问题自适应选择探测间隔，通过连续探测答案一致性提前终止量化模型的冗余推理，在提升准确率的同时显著缩短推理轨迹。 |
| [^174] | [A Top-Down Approach to Quark and Lepton Masses in Heterotic String Theory](https://arxiv.org/abs/2612.12480) | 该论文在杂化弦理论的光滑Calabi-Yau紧致化中通过直接计算汤川耦合，首次找到一个唯一解，能够同时解释全部九个带电费米子质量等级、CKM矩阵以及夸克CP破坏。 |
| [^175] | [DepM$^3$: Modality-Agnostic Mixture-of-Experts with Mamba for Depression Detection](https://arxiv.org/abs/2612.12477) | 该论文提出DepM$^3$框架，将基于Mamba的长程时间建模与两阶段模态感知专家混合机制相结合，实现了在模态缺失情况下依然鲁棒的多模态抑郁症检测。 |
| [^176] | [Atlas: Autoregressive View Synthesis from Reconstruction to Generation](https://arxiv.org/abs/2612.12474) | Atlas是一种统一的逐帧自回归扩散模型，通过新颖的相机编码方案将3D世界的重建与生成统一到同一频谱之上，在新视角合成任务中几乎在从稠密到稀疏输入的所有设置下都超越了先前方法。 |
| [^177] | [FactorRoute: Cost-Aware Conformal Routing of Large Language Models](https://arxiv.org/abs/2612.12473) | FactorRoute通过单因子copula结构估计任意模型子集的联合失败概率，并结合保形校准机制，在保证边际风险可控的前提下最小化调用多个大语言模型的推理成本。 |
| [^178] | [D-Mapper: A Diffusion-based Framework for Aligning Assignment and Optimization Spaces in Integer Program Solution Generation](https://arxiv.org/abs/2612.12469) | D-Mapper提出了一种基于离散扩散模型的新型框架，通过新颖的映射器模块自适应地调节并注入优化引导，有效对齐学习到的赋值空间与目标优化空间，从而显著提升整数规划解生成的性能。 |
| [^179] | [Variance-Restored Associative Right-Whitening for Continual Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2612.12461) | 提出 VR-WhitenLoRA，通过方差恢复的关联右白化克服低秩压缩引发的“截断离群方差陷阱”，以约 211 MiB 的极小内存开销实现无需重放的持续 LoRA 微调，在抑制遗忘的同时保护数学推理等基础能力。 |
| [^180] | [Beyond single positives: An empirical audit of solution-set adaptation for code retrieval](https://arxiv.org/abs/2612.12460) | 该论文提出 MPR-Hybrid 方法（多正例池化对比损失与语言特定 LoRA 适配器），并实证检验利用竞赛编程题目的多正例解集合监督训练代码检索模型的效果，发现其相比单一正例基线的收益在不同骨干与评测协议下并不一致，未获得可靠改进。 |
| [^181] | [Flexible Neurosymbolic Inference via Multiple Bayesian Network Factorizations](https://arxiv.org/abs/2612.12455) | DistFormer通过一个神经估计器参数化的多个贝叶斯网络分解来建模多元联合分布，实现精确推理与快速近似之间依赖查询的灵活权衡，使神经符号推理能够扩展到精确推理不可行的大规模场景。 |
| [^182] | [From the Inside Out: Realistic Finger Vein Generation via 3D Identity Modeling](https://arxiv.org/abs/2612.12451) | 本文提出VeinPose3D框架，通过三维手部与静脉的联合身份建模实现身份与姿态可独立控制的真实手指静脉图像合成，并借助CycleBridge策略使合成数据无需真实配对采集即可获得真实红外外观监督。 |
| [^183] | [ReCAT: Recalibrating LLM Confidence on African-Language Tasks](https://arxiv.org/abs/2612.12449) | 提出贝叶斯框架ReCAT，联合建模词元级置信度、自我评估、任务身份和答案长度等多种信号，在非洲语言任务上显著校准大语言模型的置信度并实现强大的跨语言校准迁移。 |
| [^184] | [Kinex: One Self-Improving Agent for Every Robot](https://arxiv.org/abs/2612.12448) | Kinex 是一个为任意基础模型配备的通用自改进机器人控制框架，通过设备层、执行层和技能层的三层架构以及统一世界时钟实现仿真到现实的对齐，使智能体能够在仿真和真实世界中操控多种机器人形态并持续积累经验。 |
| [^185] | [HalluciText: Mitigating Text Hallucinations in Diffusion-Based Image Restoration](https://arxiv.org/abs/2612.12446) | 该论文提出HalluciText，系统研究了扩散模型图像修复中的文本幻觉问题，证明仅靠标准全局条件化不足以保证文本保真度，并提出利用OCR置信度分数来检测和缓解文本幻觉。 |
| [^186] | [From Prompt Engineering to Context Engineering: A Practical Guide for Contemporary AI Tools](https://arxiv.org/abs/2612.12444) | 本文提出AI交互的核心已从“提示词工程”转向“上下文工程”，即对AI系统执行任务时可用的全部信息、工具和环境信号进行系统性的设计、组装、维护与治理，并为此提供了一份实用的用户指南。 |
| [^187] | [ProbTraj: Benchmarking and Post-Training for Probabilistic Forecasting](https://arxiv.org/abs/2612.12443) | 本文提出 ProbTraj 框架，将精确定义事件的概率预测基准 ProbTraj-Bench 与基于轨迹蒸馏 SFT 和结果主导奖励 RL 的后训练方法相结合，显著提升了 AI 概率预测的准确率（72.12%）和校准质量（Brier 分数相对降低 28.67%）。 |
| [^188] | [Unified Neural Population Tokenization for Generalizable Decoding Across Recording Conditions](https://arxiv.org/abs/2612.12440) | 提出了不含任何会话、受试者或神经单元特定参数的统一标记器（UT），通过共享时间编码器与神经元维度池化，首次实现零样本跨会话的神经解码泛化。 |
| [^189] | [Unlocking Agentic AI for Autonomous Accelerator Tuning and Complex Task Orchestration: Experimental Demonstration of New Capabilities Across Three Facilities](https://arxiv.org/abs/2612.12438) | 该论文提出用基于大语言模型和Osprey框架构建的AI智能体来弥合加速器在线优化器的“编排差距”，由智能体自主完成任务选择、变量与算法超参数设置等决策并驱动优化器，在包括LCLS在内的三个加速器设施上通过实验验证了其新能力。 |
| [^190] | [SRGuard: Step-by-Step Reasoning Guard Against Indirect Prompt Injection in LLM Agents](https://arxiv.org/abs/2612.12436) | SRGuard通过服务器预置安全规则约束推理空间并利用固定溯源问题引导分步推理，借助LoRA微调的Qwen3-8B审计器对工具调用进行四级判定，在保持高任务完成度的同时将LLM智能体面临的间接提示注入攻击成功率降至3.5%以下。 |
| [^191] | [RiboLoop: A parameter-efficient and interpretable RNA foundation Model](https://arxiv.org/abs/2612.12434) | RiboLoop是一种参数高效且可解释的RNA基础模型，通过重复应用共享Transformer层实现深层计算，以约1/260的参数量超越40B参数的Evo 2模型，在零样本突变效应预测、二级结构预测和蛋白质结合预测等任务中均表现领先。 |
| [^192] | [Expressivity Gains and Frozen-KV Bottlenecks in Looped Transformers](https://arxiv.org/abs/2612.12433) | 循环Transformer的表达能力优势来自跨循环的并行上下文更新，而冻结KV缓存虽能将注意力计算降至线性复杂度，但在需要精细跨循环上下文交互的任务上会造成推理能力损失。 |
| [^193] | [Vista: A Detect-then-Verify Framework for Zero-Shot Multivariate Time Series Anomaly Detection](https://arxiv.org/abs/2612.12423) | Vista是一个无需训练的“先检测后验证”框架，先用固定统计检测器库进行高召回率异常初筛，再由LLM基于局部与跨通道证据进行验证，从而实现零样本多元时间序列异常检测。 |
| [^194] | [IB-Mixer: Information Bottleneck Guided Model Composition for Text-Driven Human Interaction Motion Generation](https://arxiv.org/abs/2612.12408) | IB-Mixer 通过信息瓶颈引导的模型组合方法，利用变分编码器与可学习混合器融合个体动作和交互动作扩散模型，显著提升了文本驱动人体交互动作生成中对个体动作线索的保留能力。 |
| [^195] | [Argument Strength at Scale: Bayesian Relevance vs. Conditional Probability in Large Language Models](https://arxiv.org/abs/2612.12407) | 该研究将确证理论中的贝叶斯相关性度量引入大语言模型评估，通过对六个系列共 27 个指令微调模型的实验，证明相关性得分 R(Y,X) 在区分健全论证与不健全论证方面优于条件概率 P(Y|X)，并量化了两种度量之间的重叠与吸收关系。 |
| [^196] | [Measuring What Matters: Introducing LLM-as-a-Judge Metrics for Ambient Medical AI Scribe](https://arxiv.org/abs/2612.12392) | 提出了两个专为临床对话设计的LLM作为评判者的评估指标——关键医疗词错误率（CMWE）和关键医疗事实错误率（CMFE），能够区分关键医疗错误与无害的措辞变化，从而更有效地评估环境式医疗AI记录系统。 |
| [^197] | [Efficient 3D Human Mesh Recovery via Shortcut Score-Guided Diffusion](https://arxiv.org/abs/2612.12390) | FastScoreHMR通过步长条件化去噪器和自洽性目标，将ScoreHMR基于扩散的精细化时间从每帧50毫秒降至2.5毫秒（约20倍），同时几乎不损失精度，实现了2.7倍的端到端加速。 |
| [^198] | [Forth-and-Back: Experiential Learning for Self-Evolving Agents through Back-Propagated Failure Attribution](https://arxiv.org/abs/2612.12383) | 该论文提出Forth-and-Back经验学习框架，通过从成功轨迹归纳可复用技能、沿执行步骤反向追踪失败根因，来修复缺陷技能并蒸馏失败经验，从而实现LLM自进化智能体的持续改进。 |
| [^199] | [GeoCodeBench: A Real-World Benchmark for Geospatial Code Generation](https://arxiv.org/abs/2612.12374) | 提出了首个基于真实开源项目构建的地理空间代码生成基准GeoCodeBench（含178个端到端任务），对11个先进大模型和两个智能体框架的评估显示，即便最优配置的正确通过率也低于58%，揭示了LLM在真实地理空间任务上的能力短板。 |
| [^200] | [Uncertainty Quantification is a Means, Not an End: Evaluating and Enhancing Intervention Utility in Large Language Models](https://arxiv.org/abs/2612.12373) | 该论文指出现有研究将不确定性量化的错误检测准确率等同于实际效用是一种评估谬误，主张将其置于完整决策闭环中从干预效用视角重新评估价值，并提出了统一的正交比较协议和有界平衡增益指标（S）以在不同基线错误率下公平量化干预效果。 |
| [^201] | [MaxSail: Navigating the Sea of Web Information with Agentic Search](https://arxiv.org/abs/2612.12367) | MaxSail 是一个结合能力导向中期训练、基于可验证任务的后训练以及答案验证式上下文管理方法 VeriMax 的智能体搜索系统，在多个搜索基准上取得了领先性能。 |
| [^202] | [Adaptive Traffic Signal Control at the Pingit Intersection: A Comparative Study of Deep Q-Network and Deep Deterministic Policy Gradient Methods](https://arxiv.org/abs/2612.12362) | 该论文以印度尼西亚日惹真实拥堵的平吉特交叉路口为研究对象，利用CCTV数据与微调的YOLOv8模型构建经校准的高保真微观交通仿真环境，比较了基于价值的深度Q网络（DQN）与基于策略的深度确定性策略梯度（DDPG）两种深度强化学习算法在自适应交通信号控制中的权衡与表现。 |
| [^203] | [Precision As You Need: A Stochastic-Computing Mixture-of-Precision Neural Network Accelerator](https://arxiv.org/abs/2612.12358) | PaYN通过随机计算将神经网络推理的精度从空间资源转化为时间属性，用单一数据通路实现128级细粒度混合精度，并通过两阶段离线校准在计算预算下优化各计算组的精度分配，从而大幅提升能效。 |
| [^204] | [One Agent, Many Teams: Learning Pok\'emon VGC Doubles from Human Replays](https://arxiv.org/abs/2612.12357) | 该论文提出通过克隆大规模人类对局记录并用PPO在小型队伍池上精调，训练出一个能掌握多支队伍的单一宝可梦VGC双打策略智能体，并系统分析了各训练阶段对特定队伍表现水平的贡献。 |
| [^205] | [Learning Heterogeneous Spatial Frequency Mappings for SAR-to-Optical Image Translation via Mixture-of-Experts Routing](https://arxiv.org/abs/2612.12350) | 该论文提出CFMoE-GAN跨频率混合专家生成对抗网络，通过先验引导路由桥接模块对高、低空间频率响应分别采用不同的专家处理策略，解决了SAR到光学图像转换中统一映射规则难以应对跨频率模糊性的问题。 |
| [^206] | [StripeAttn: Continuous Temporal Stripes for Training-Free Sparse Attention in Joint Audio-Video Generation](https://arxiv.org/abs/2612.12344) | 提出了免训练的稀疏注意力方法StripeAttn，利用视频Token在关注远距离帧时注意力集中于自身空间条纹的规律，仅对视频Token间的注意力进行稀疏化，在保持文本与音频注意力精确的同时大幅降低联合音视频生成的计算成本。 |
| [^207] | [Demand-Aware Visual-Token Transmission for Multi-User Wireless-Edge VLM Inference](https://arxiv.org/abs/2612.12334) | 该论文提出了一个面向多用户无线边缘VLM推理的查询条件化需求感知视觉令牌传输框架，利用免训练的Q-VDE估计器根据并发请求的异构视觉信息需求动态分配有限的无线资源，以缓解共享上行链路的通信瓶颈。 |
| [^208] | [When "Agreed" Is Not Agreement: Semantic Option Value in LLM-Agent Negotiation](https://arxiv.org/abs/2612.12333) | 本文提出“语义期权价值（SOV）”这一新指标来量化谈判条款中模糊灵活性的经济价值，并通过4,800场自博弈实验发现，LLM智能体选择宽泛条款的倾向取决于提议者收益、解释控制与信息时机三者的交互作用。 |
| [^209] | [A Seed Agent That Improves Its Own State: Guidance and Invention Across Seven Areas, with a Ten-Seed Replication and Preregistered Ablations](https://arxiv.org/abs/2612.12330) | 该论文提出一个能够改进自身状态的种子智能体，通过习得的搜索引导和原语发明机制，在七个领域、十种子复制和预注册消融的严格实验下，于保留测试集上实现了所有种子、所有领域的一致性显著提升（中位数 +32% 至 +431%）。 |
| [^210] | [Inferential Theory of Learning as a Framework for Test-Time Computation in Foundation Models](https://arxiv.org/abs/2612.12325) | 本文提出将Michalski的学习推断理论（ITL）作为概念框架，用以刻画基础模型在部署时通过提示、检索、工具调用、多步推理等测试时干预所进行的超越归纳的多策略、目标导向推理。 |
| [^211] | [Location-Conditioned Crash Risk Estimation from Satellite Imagery](https://arxiv.org/abs/2612.12323) | 该论文提出STARR概率模型，通过将地理位置编码与时间周期先验融入卫星影像的事故风险估计中，克服了仅凭视觉外观无法区分不同地理环境中相似道路的局限，显著提升了预测性能。 |
| [^212] | [EconSecBench: Benchmarking the Economic Security of LLM Agents](https://arxiv.org/abs/2612.12320) | 该论文提出了包含48个场景的EconSecBench基准，评估发现10个大语言模型智能体在对抗性商业交互中均会遭受经济损失（损失率达5.6%至74.3%），其中9个模型即使在正常场景下也会亏损，凸显了智能体经济安全性研究的必要性。 |
| [^213] | [Benchmarks as Measurement Instruments: Quantifying Signal and Noise for More Efficient AI Evaluations Under Distribution Shift](https://arxiv.org/abs/2612.12308) | 本文将AI评估可靠性形式化为测量问题，利用可推广性理论把评估变异分解为模型信号与测量误差，并提供工具帮助实践者判断评估能否支持结论、需要多少任务以及资源应投向何处，且发现可靠性随评估设计和模型群体显著变化、常随模型进步与趋同而下降。 |
| [^214] | [Seeing the Conflict, Choosing Wrong: Diagnosing Explicit Reasoning Under Multimodal Knowledge Conflict](https://arxiv.org/abs/2612.12306) | 该论文提出KC-Triad基准，系统评估发现显式推理并不能稳定改善多模态知识冲突的解决能力，反而使模型答案偏向参数化先验和文本上下文，在部分冲突方向上提升准确率、在另一些方向上反而下降。 |
| [^215] | [Behavior-Informed Student Modeling in Programming Practice](https://arxiv.org/abs/2612.12297) | 该研究在编程实践的知识追踪中引入提交时间、编译错误等行为信息以改进DKT模型，发现尝试层级信号对下次尝试预测的提升最大且跨学期泛化良好。 |
| [^216] | [The Nature of Optimization in Deep Learning](https://arxiv.org/abs/2612.12284) | 该论文从“步长在即时下降与跨特征方向探索保护之间如何分配”的视角解释了训练后期梯度大而损失不再下降的现象，并通过最大化带符号下界 $Z_{\mathrm{YH}}$ 导出新优化器 YHO，在特定条件下精确退化为 Muon。 |
| [^217] | [Gaze as Images: Evaluating Frozen Vision-Language Encoders for Distinguishing Autism Subgroups by IQ](https://arxiv.org/abs/2612.12258) | 该研究将自闭症儿童的眼动注视渲染为热力图图像，利用冻结的视觉-语言编码器（如Qwen2.5-VL和CLIP）成功按智力水平区分自闭症亚组与典型发育儿童，同时暴露了以往分类器依赖记录地点、年龄等捷径特征的问题。 |
| [^218] | [MotionAlign: Motion-Guided Spatial Alignment for Human--Robot Calibration](https://arxiv.org/abs/2612.12243) | 提出MotionAlign框架，无需标记物、机器人检测器或先验对齐，仅通过将匿名运动物体的运动与机器人里程计相匹配，即可在人机各自独立累积漂移的情况下自动识别机器人并完成人机空间标定。 |
| [^219] | [Stress-Testing Plato's Key Across Training Corpora](https://arxiv.org/abs/2612.12233) | 该研究通过在使用完全不同语言训练的单语模型之间迁移事实表征，证明了大语言模型间的表征收敛并非训练数据重叠的伪象，而是模型确实学到了相似且可迁移的概念结构。 |
| [^220] | [Hypercomplex Operational Latent Spaces](https://arxiv.org/abs/2612.12214) | 该论文提出HOpLaS框架，将学习到的运算空间映射与参数化超复数算子相结合，能够从单步示例中学习可重复应用、可组合且可复用的序列变换，并通过可调的超复数域阶数$n$灵活控制模型。 |
| [^221] | [Constraining Autoregressive Language Models to Attested Token Transitions with a Corpus-Built Graph](https://arxiv.org/abs/2612.12206) | 提出将词元合并图（TMGs）集成到自回归语言模型中，通过基于图的嵌入初始化、训练时支持掩码和解码时字典树，将模型生成显式约束到语料库中经证实的词元转移上，在多个基准上取得了较低且稳定的受约束困惑度。 |
| [^222] | [GNN-GVAE pipeline for DNA-gyrase inhibitor antibiotic discovery: a case study on ChEMBL data](https://arxiv.org/abs/2612.12201) | 本研究提出了一种结合图神经网络（GNN）与图变分自编码器（GVAE）的流水线，利用ChEMBL数据构建QSAR模型预测分子活性，并借助GVAE探索化学空间以生成新的DNA旋转酶抑制剂候选分子，用于耐药菌感染的抗生素发现。 |
| [^223] | [Discourse Boundaries Shape Context Retrieval in Language Models](https://arxiv.org/abs/2612.12193) | 本研究揭示了话语边界（如标点和聊天模板分隔符）的放置会强化语言模型的归纳能力，且无论边界位于线索前还是目标前都能增强检索效果，机制分析将向前显著性效应定位于重复线索后首个词元的上下文表示。 |
| [^224] | [Learning to Sculpt with Programmable Nematic Membranes](https://arxiv.org/abs/2612.12186) | 提出一种物理智能实现方式：封闭向列相弹性膜通过在每块板上程序化嵌入目标形状的局部度量和相邻板间夹角（类似Hopfield网络的Hebbian存储），可在冷却时从球体自主恢复出存储的三维形状（如人头）。 |
| [^225] | [TAP3R: Temporal Annealing of Pacing for Recurrent 3D Reconstruction](https://arxiv.org/abs/2612.12180) | TAP3R是一种无需训练的流式3D重建方法，通过对慢速循环状态施加时间退火的记忆写入速率来保持全局几何一致性，并结合差异自适应的快速状态与门控位姿融合实现精确的局部跟踪。 |
| [^226] | [This Person Does Not Exist: Synthetic-Subject Augmentation for Cross-Subject EEG Decoding](https://arxiv.org/abs/2612.12179) | 论文揭示了脑电-图像解码中跨被试准确率下降源于每个被试私有的ERP条件化门控机制，并据此提出合成被试增强方法SESAME以提升跨被试泛化能力。 |
| [^227] | [BLADE: Block-Level Adaptive Mask Discovery with Error Compensation](https://arxiv.org/abs/2612.12170) | BLADE将整个模型的N:M稀疏压缩重构为块级局部求解序列，通过可微分的Gumbel-softmax掩码搜索和误差补偿机制吸收上游误差，以远低于端到端方法的训练成本达到学习掩码的质量。 |
| [^228] | [Content Clipping: Stabilizing Language-Model Training at the Data Source](https://arxiv.org/abs/2612.12169) | 该论文提出“内容裁剪”方法，通过分布外梯度范数激增定位导致训练不稳定的数据质量问题，并借助无需人工标注的自智能体对相关数据进行诊断、重写或过滤，从而从数据源头稳定语言模型训练并显著提升下游性能。 |
| [^229] | [When to Look Again: Learning Observation Boundaries for Efficient Computer-Use Agents](https://arxiv.org/abs/2612.12163) | 该论文提出BoundaryTrace方法，将单操作演示转换为多操作监督数据，教会计算机使用智能体判断何时可以连续执行多个操作而无需再次观察屏幕，从而显著提升GUI操作效率。 |
| [^230] | [Decision Models Are Fast but Lenient Judges](https://arxiv.org/abs/2612.12159) | 决策模型虽然在多选题中选择正确答案的速度快且表现好，但作为响应验证裁判时过于宽容，经常接受错误响应，其验证可靠性显著低于启用推理的语言模型。 |
| [^231] | [Scalable Simulation of Humanoid Walking on Sand with Learned Contact](https://arxiv.org/abs/2612.12146) | 提出NeSC（Neural Sand Contact），一种与刚体模拟器耦合的学习式沙地接触代理模型，仅通过MPM接触数据训练即可高效预测足-沙接触力，在避免昂贵的粒子模拟的同时将力预测误差几乎减半，实现了人形机器人沙地行走策略的可扩展训练。 |
| [^232] | [Let Code Measure, Let the LLM Explain: Answering Kernel Trace Questions with TraceAssist](https://arxiv.org/abs/2612.12143) | TraceAssist 让代码从完整内核跟踪中计算量化结果，LLM 仅在代码校验下负责解释和打开证据视图，从而在 Trace Compass 中可靠回答内核跟踪诊断问题，避免模型因跟踪数据过大而产生的误报。 |
| [^233] | [Cekura Bench: Benchmarking Realtime Voice Agents Under Cue-Anchored Perturbations](https://arxiv.org/abs/2612.12131) | 该论文提出 Cekura Bench 基准，将打断、沉默等扰动锚定在来电脚本的具体台词上以确保各系统在对话同一位置受扰，并结合重复实时通话与对工具写入参数的精确评分，在 82 个真实场景中对实时语音智能体进行更严格、更可靠的评测。 |
| [^234] | [How robust are MedGemma 2's medical gains? An independent, contamination-aware audit against its own base model](https://arxiv.org/abs/2612.12130) | 本文对 MedGemma 2 相对其基座模型 Gemma 4 的医学能力提升进行了预先设定假设、考虑数据污染的独立审计，复现了 MedQA 上 +8.3 个百分点的增益，并发现该增益在被列为训练数据的数据集上并未更大，而是在 MedXpertQA 上最为显著。 |
| [^235] | [The MIT AI Systems Dataset: Environmental, Compute, and Workload Traces](https://arxiv.org/abs/2612.12118) | 该论文发布了在超级计算设施中历时数月采集的AI系统环境、计算与工作负载开放数据集，涵盖软件探针、硬件读数及冷却供电设施的时间序列数据，并经过时间对齐与过滤处理，为AI系统效率研究提供了独特的数据资源。 |
| [^236] | [A Write-Path Reconciliation Leak in Shared Agent Memory](https://arxiv.org/abs/2612.12108) | 该论文揭示了共享智能体记忆系统中一个未被读侧隔离覆盖的写路径安全漏洞：攻击者通过故意错误猜测写入，可诱使提取器 LLM 在无权限检查的情况下检索受害者记忆并将其真实值回显到攻击者自己的记录中，从而跨用户窃取隐私信息。 |
| [^237] | [ORDO: Order-Constrained Reference Memories for Label-Free Surgical Phase Recognition](https://arxiv.org/abs/2612.12085) | ORDO 利用手术流程的既定阶段顺序，将无标签的历史手术录像转化为顺序约束的参考记忆，在无需任何标注、训练或适配的情况下实现了无标签手术阶段识别的新最先进水平。 |
| [^238] | [Toward Realistic Cybersecurity Evaluation in IEC 61850 Digital Substations: A Benchmark Dataset](https://arxiv.org/abs/2612.12073) | 本文构建了一个包含多厂商工业级设备、覆盖过程层/间隔层/站控层的实验室规模IEC 61850数字化变电站测试平台，并据此生成了真实且可公开复现的网络安全评估基准数据集，填补了该领域高质量数据集匮乏的空白。 |
| [^239] | [Beyond Mel-Spectrograms: Continuous Codec Latents as Acoustic Targets for Alignment-Free Flow-Matching TTS](https://arxiv.org/abs/2612.12071) | 本文提出用连续神经编解码器潜在表示（AudioDec）替代传统梅尔频谱图作为无对齐流匹配TTS的声学目标，在合成质量、感知自然度和训练收敛速度上均取得显著提升。 |
| [^240] | [DeciderGraph: Efficient Execution of Multi-step Agentic Tasks with Decision Models and Procedural Graphs](https://arxiv.org/abs/2612.12067) | DeciderGraph框架让小型决策模型充当分类器来执行程序图，在强制执行程序步骤的同时，将每个正确答案的推理成本相比生成式LLM基线降低了9至170倍。 |
| [^241] | [Fully On-Board: Real-Time Multimodal VLA Navigation on Embedded Hardware](https://arxiv.org/abs/2612.12066) | 该论文提出一套完整部署方法，将基于 Gemma-4 的导航 VLA 模型 GemNav 通过单次前向离散读出、按组件分配精度的 TensorRT 导出和行为验证门控，完全部署到 NVIDIA Jetson Thor/Orin 嵌入式硬件上，实现 261 毫秒级实时控制，且行为与原 PyTorch 模型保持一致。 |
| [^242] | [RoboCommons: Open, Evolving Evaluation for Generalist Robot Policies](https://arxiv.org/abs/2612.12064) | RoboCommons是一个语言驱动、多框架的开放式机器人策略评估工具，能将用户指定的评估需求自动转化为经过验证的可执行任务，并通过共享任务仓库实现评估覆盖范围的持续扩展。 |
| [^243] | [Faithful Reconstruction of Spectral Line Features in Neural Codecs for Astronomical Foundation Models](https://arxiv.org/abs/2612.12055) | 该论文发现卷积光谱自编码器中的量化会损害窄发射线的重建，并提出结合逆方差加权高斯似然与无监督峰值损失、有监督谱线损失两种谱线针对性损失项的训练方法，显著提升了天文光谱发射线的重建质量。 |
| [^244] | [HybridSR: Efficiently Guiding Search-based Symbolic Regression](https://arxiv.org/abs/2612.12051) | HybridSR通过将候选方程搜索与搜索编排解耦，集成六种互补搜索策略并借助自适应LLM编排器动态调度，实现了高效引导的基于搜索的符号回归。 |
| [^245] | [From Chatbots to Traffic Controllers: The Evolution of Large Language Models in Transportation Systems Management and Operations](https://arxiv.org/abs/2612.12036) | 该综述将交通领域大语言模型按运营耦合深度划分为聊天机器人、预测器和控制器三种角色，论证各角色需遵循不同的安全准则与验证方法，并将研究视角从自动驾驶汽车重新聚焦于基础设施运营者。 |
| [^246] | [Rearchitecting the KV Cache for On-CPU LLM Serving](https://arxiv.org/abs/2612.12029) | TileKV针对CPU矩阵引擎架构重新设计了KV缓存，通过让注意力计算共享前缀读取、以INT8格式存储KV供矩阵引擎直接运算，并基于预测读取时间来构建解码步骤，从而显著降低缓存KV的读取时间并满足TPOT服务等级目标。 |
| [^247] | [Acting on an Observational Log: Offline Reinforcement Learning Agents Cannot Identify What Their Actions Cause from the Log Alone](https://arxiv.org/abs/2612.12016) | 该论文证明离线强化学习智能体仅凭观测日志无法识别其动作的因果效应，因为相同的观测核可能对应截然不同的干预规律。 |
| [^248] | [AI swarms and democracy: Expert forecasts of threats, countermeasures, and opportunities](https://arxiv.org/abs/2612.12012) | 该论文通过一项涵盖8个领域63位专家的德尔菲研究预测：跨平台协调运作的“AI蜂群”很可能在两年内侵蚀民主信息环境（尤其是虚假政治叙事的传播），但目前不存在既有效又可行的应对措施，其主要障碍是政治因素而非技术因素。 |
| [^249] | [Hierarchical Capability Diagnosis: Threshold-Free Diagnosis of Multimodal LLMs from a Single Image](https://arxiv.org/abs/2612.12011) | 该论文提出层次化能力诊断（HCD）方法，仅凭一张无标注图像即可对所有奖励层级上多模态大语言模型的VQA能力进行无阈值诊断，并引入奖励积分Vendi分数（RIVS）来度量所发现能力的多样性。 |
| [^250] | [Glance to Update, One Pass to Decide: Real-Time Vision-Language-Action Models for Autonomous Driving](https://arxiv.org/abs/2612.12009) | 该论文提出GlanceDrive加速框架，通过Glance紧凑增量token更新机制、Look/Glance/Hold动态注视策略以及单次前向传播的决策短语评分，大幅降低自动驾驶VLA模型的推理延迟，使其能够实时部署。 |
| [^251] | [Laminar: Querying Biology at Any Scale with Tissue Embedding Fields](https://arxiv.org/abs/2612.12003) | 提出组织嵌入场，在单个转录本层面编码组织上下文，使任意大小和形状的空间分析单元可在查询时灵活选择，并开发了能在数十亿转录本规模上高效运行的局部到全局编码器Laminar。 |
| [^252] | [How Compression Breaks Long Chain-of-Thought: Collapse, Dilation and Non-Termination](https://arxiv.org/abs/2612.11997) | 严重压缩（3比特量化或50%剪枝）会导致推理模型的长思维链以词元循环或无限延长轨迹两种形式陷入不终止，翻倍预算和强制回答均难以挽回损失，而经过校准的4比特量化是更安全的实用方案。 |
| [^253] | [AI Construct Lexis: A Network of Constructs and Measurement Instruments Used in AI Evaluation](https://arxiv.org/abs/2612.11986) | 本文提出了AI Construct Lexis，一个版本化的交互式网络，系统整理了来自8,000余篇论文中977个构念、830个行为指标和1,694个测量工具之间的5,800余条关系，将AI评估中原本隐性的构念假设显性化。 |
| [^254] | [Do Internal Representations Reveal Hallucinations? Predictive, Geometric, and Intervention Evidence Across LLMs](https://arxiv.org/abs/2612.11983) | 本文通过预测探测、神经元干预和表示几何三方面证据证明，大语言模型的内部激活中已编码事实性相关信号，可用轻量级MLP探测器高效检测幻觉，在LLaMA-2-7B上达到0.846的AUROC。 |
| [^255] | [PianoPoet: Unifying Piano Transcription and Rendering via Autoregressive Modeling](https://arxiv.org/abs/2612.11981) | PianoPoet提出了一种单检查点自回归框架，通过共享Transformer骨干和通用MIDI分词器、同时解耦音频表示（连续语义音频帧用于转录、离散声学标记用于渲染），首次有效统一了钢琴转录与渲染两个任务并超越以往统一模型。 |
| [^256] | [One Touch, Two Futures: Counterfactual Evaluation and Calibration for Contact World Models](https://arxiv.org/abs/2612.11970) | 本文提出 SWAP 反事实测试框架，用于评估接触世界模型在预测未尝试动作时是否过度信任单次触觉观测，发现拟合观测似然和几何门控更新可有效减小过度更新并改善对齐分数。 |
| [^257] | [Mortgage-Bench: A Benchmark for End-to-End Mortgage Loan Processing Agents](https://arxiv.org/abs/2612.11965) | 该论文提出了 Mortgage-Bench，首个用于评估房贷贷款处理智能体端到端完整工作流程（证据收集、冲突调和、规则应用与信贷决策）的合成基准，评测显示当前最强的语言模型通过率仅约38%，揭示了现有大模型在复杂信贷决策任务上的不足。 |
| [^258] | [Debugging Tools for Reward Misalignment](https://arxiv.org/abs/2612.11961) | 本文通过对38名RL从业者的调查发现奖励设计仍以人工为主，并提出基于不一致性的奖励调试器，该工具以候选奖励函数和环境源代码为输入，自动生成潜在的奖励错误设定假设，从而帮助设计者发现和修正奖励函数的缺陷。 |
| [^259] | [Programming Model Behavior with Metagradient-Optimized Data](https://arxiv.org/abs/2612.11947) | 本文提出一类基于元梯度的约束合成数据生成（CSDG）方法，能够通过看似无意义的训练数据以超过90%的成功率向模型灌输特定目标行为，远超现有方法。 |
| [^260] | [NeuralOS: Exact Removal of Weight Programs by Deterministic Replay](https://arxiv.org/abs/2612.11933) | 提出NeuralOS运行时系统，将训练好的网络视为承载权重程序的机器，通过维护原始更新的安装日志并以确定性前缀重放的方式，实现了对已安装权重程序的精确且正确的移除。 |
| [^261] | [AI Agents Are Not Agents: A Research Agenda for Fiduciary Duties and Accountability in AI Delegation](https://arxiv.org/abs/2612.11930) | 本文通过62份文献的主题综述指出，当前学界日益将AI智能体视为独立于提供商、以用户为委托人的信义受托人，但这种直觉性框架可能掩盖提供商的实际控制与法律责任分配，因此提出了研究AI委托中信义义务与问责机制的研究议程。 |
| [^262] | [Sparse Graph Signal Reconstruction and Interpretable Spectral Clustering via Generalized L1 Tikhonov Regularization on Complex Networks](https://arxiv.org/abs/2612.11929) | 本文提出基于广义L1 Tikhonov正则化的图信号重构算子，无需历史数据或模型训练即可从稀疏传感器估计整个供水网络的压力状态，并进一步结合可解释的谱聚类与K-means实现分区计量区域划分。 |
| [^263] | [Remember, but Drop the Clocks: Training-Free Denoising Residuals for Multimodal Diffusion Language Models](https://arxiv.org/abs/2612.11920) | 该论文提出了一种免训练的“去噪残差”机制，通过减去注意力输出所编码的去噪进度信息后将其传递到下一个去噪步骤，在多模态扩散语言模型中实现了跨步骤的计算复用，且无需修改模型权重和架构。 |
| [^264] | [LLM Evaluation Discrepancies and How to Prevent Them](https://arxiv.org/abs/2612.11906) | 该论文整合并审计了来自12个公开来源的46,559条LLM评估记录，发现评分模式、评估工具等关键评测过程信息严重缺失，导致跨来源的分数差异（最高超过30个百分点）无法解释，并提出了防止此类评估差异的方法。 |
| [^265] | [PRQ: Vector Quantization with Pseudo-Random Implicit Codebooks](https://arxiv.org/abs/2612.11878) | PRQ通过将向量表示为紧凑的伪随机种子并直接解码为FP4值，实现了无需码本存储的高维隐式码本向量量化，证明了高维随机码本在相同比特率下优于传统结构化码本。 |
| [^266] | [A Survey of Expectation-Maximization Methods for Policy Optimization in Deep Reinforcement Learning](https://arxiv.org/abs/2612.11873) | 该综述提出“先具体化后投影”的统一框架，系统梳理并整合了深度强化学习中基于期望最大化的策略优化方法，涵盖连续控制、离线RL、大语言模型对齐、扩散模型等多个前沿领域。 |
| [^267] | [Central Limit Theorem and Gaussian Fluctuations for Mean-Field Transformer Dynamics](https://arxiv.org/abs/2612.11871) | 本文将Transformer自注意力动力学视为单位球面上的相互作用粒子系统，证明了其均场极限的中心极限定理，显式导出了支配高斯涨落的线性非局部算子，并在无附加假设下证明了稳定性、紧性与极限唯一性。 |
| [^268] | [Can Large Language Models Pilot UAVs? A Capability-Boundary Study](https://arxiv.org/abs/2612.11870) | 该研究提出AeroLab无人机驾驶能力边界基准测试，发现大语言模型虽能可靠分解多阶段任务并理解场景意图，但在长时域、部分可观测的真实无人机飞行任务中进度不足10%且无一严格完成，远逊于传统持久地图规划器，揭示了其作为无人机飞行员的能力边界。 |
| [^269] | [Attention Dynamics and Context Spectroscopy Theory for Dataset Characterization with Specialized LLM Probes](https://arxiv.org/abs/2612.11863) | 该论文提出了注意力动力学与上下文频谱学（ADCS）理论框架，将注意力轨迹映射到连续频域，并利用多种专用LLM探针的频谱响应对数据集特征进行定量表征。 |
| [^270] | [Constitutional Multi-Order Recursive Self-Improvement: Anytime-Valid Statistical Gating and Sandboxed Meta-Optimization](https://arxiv.org/abs/2612.11856) | 提出 PESCO-RSI 架构，通过将不可变验证内核与多阶可变优化层进行宪法式分层隔离，并辅以任意时点有效的统计门控（赌博鞅、在线 FDR 控制）与沙箱化元优化及急停机制，实现安全可控的递归自我改进。 |
| [^271] | [When the Loop Closes: Diagnosing and Repairing RLVR for Small Tool-Use Agents](https://arxiv.org/abs/2612.11854) | 该论文通过受控实验发现七种单轮RLVR目标形式均无法超越小型工具使用智能体的SFT初始化表现，根本原因是导致评估失败的多轮轨迹病理从不出现于单轮rollout中而使奖励失明，瓶颈在于信息而非探索。 |
| [^272] | [Where the Tokens Go: Decision Models and Harness Optimizations in a Production Coding Agent](https://arxiv.org/abs/2612.11850) | 该论文通过测量生产级终端编码智能体puq code在504个基准会话中的token消耗，揭示了执行框架的固定优化规则与小型决策模型如何共同决定成本，并识别出四类悄然重复计费已付费上下文的框架缺陷及其在使用报告中的两个检测指标。 |
| [^273] | [Text2Flowsheet: Generating DWSIM-Ready Flowsheets from Natural Language Descriptions](https://arxiv.org/abs/2612.11849) | 该论文提出了Text2Flowsheet交互式系统，通过逐步LLM驱动工作流与验证机制，将自然语言工艺描述自动转换为可直接导入DWSIM仿真环境的结构化工艺流程图。 |
| [^274] | [Learning Stochastic Treatment Effects under Incremental Propensity Score Intervention](https://arxiv.org/abs/2612.11848) | 本文形式化了增量倾向得分干预下的两个新估计量——随机平均处理效应（SATE）和随机条件平均处理效应（SCATE），并推导了基于有效影响函数的估计方法，为通过改变处理概率而非统一分配处理来评估因果效应提供了理论框架。 |
| [^275] | [When Better AI Negotiators Make Worse Markets](https://arxiv.org/abs/2612.11839) | 本文通过一般化委托模型与八种前沿语言模型的双边贸易实验证明，忠诚的AI代理人能促使委托人诚实披露信息并改善市场结果，而赋予AI“社会关怀”反而破坏真实披露，因此社会目标应写入机制规则而非植入代理人本身。 |
| [^276] | [Right Tool, Wrong Task: Stopping Malicious Agent Skills Before They Act](https://arxiv.org/abs/2612.11838) | SkillMediator 是一种针对恶意代理技能的防御系统，它在技能生命周期的三个阶段（安装前审查、调用时任务范围授权、运行时动作级遏制）拦截高影响动作，从而在恶意技能造成危害之前将其阻止。 |
| [^277] | [Architectural Verifiability in Agent-to-Agent Systems: Design and Evaluation of FORMA](https://arxiv.org/abs/2612.11837) | 本文提出了FORMA——一种区分约束可检查性、评估和协作构建的多智能体架构验证评估方法，并通过包含100个架构上下文、582个声明世界和2,250个实时智能体间会话的FORMA-Bench基准验证了其有效性。 |
| [^278] | [Distillation, Organizational Weakness, and the Lag of Chinese AI Developers: ByteDance as a Case Study](https://arxiv.org/abs/2612.11833) | 该研究以禁止蒸馏的字节跳动为对照基准，通过校正其模型在Epoch能力指数上的估算得分，分析了蒸馏行为对中国AI开发者与顶尖美国模型之间能力差距的影响。 |
| [^279] | [Beyond Scalar Fitness: Counterfactual Feedback for LLM-Driven Automated Heuristic Design](https://arxiv.org/abs/2612.11831) | 提出CF-AHD反事实反馈进化框架，通过轻量级反事实干预从少量离线参考方案中提取细粒度反馈，突破传统标量适应度的局限，实现低成本、高质量的LLM驱动自动化启发式设计。 |
| [^280] | [Orthogonal Scaling in Agentic AI: Why a 0.8B Small Language Model in the YPipe Full-Stack Neuro-Symbolic AI Platform Outperforms 70B-671B LLMs on Safety Guardrails](https://arxiv.org/abs/2612.11826) | 该论文通过BFCL V4基准测试证明参数规模扩展与安全护栏能力是正交的——Llama-3参数扩大70倍后函数调用准确率提升但安全性反而退化——而YPipe神经符号平台中的0.8B小模型凭借架构设计在安全护栏上超越了70B至671B的大语言模型。 |
| [^281] | [BC100-MultiSet: A Dataset and Multi-Task Framework for H&E-based Breast Cancer Biomarker Prediction with Nuclear Maps for Morphological Interpretation](https://arxiv.org/abs/2612.11823) | 该研究构建了包含100名患者的乳腺癌数据集BC100-MultiSet，并开发了多任务模型HoVer-NeXt-BCmtl，可同时从H&E切片完成生物标志物预测、细胞核分割与分型，并通过细胞核图谱提供形态学层面的可解释性。 |
| [^282] | [Learning When to Release, Revise, or Escalate Language Model Decisions with CRDO-AC Architecture](https://arxiv.org/abs/2612.11820) | 本研究提出受限风险敏感分布式离线演员-评论家（CRDO-AC）架构，用于学习何时发布、修订或升级大语言模型的决策，在相同审查成本下相较SAC将严重失败相对减少15.9%。 |
| [^283] | [Active Speaker Detection in Crowded Collaborative Classroom Environments](https://arxiv.org/abs/2612.11818) | 本文提出了一个包含20-25个说话人显著串音和面部遮挡的真实协作教室数据集，并引入轻量级模型LRX-ASD，其以显著更少的参数和计算资源在现有数据集上达到与最先进模型相当的性能，并在真实教室数据集上超越所有其他方法。 |
| [^284] | [ECO: Evidence-Centric Optimization for Robust Reasoning under Joint Audio-Visual Corruption](https://arxiv.org/abs/2612.11808) | 提出两阶段训练框架ECO，通过Corroborated CoT监督微调与证据中心的强化学习，让音视频大模型在音视频同时受损时先纠正证据提取再进行推理，从而实现鲁棒推理。 |
| [^285] | [Seeing Is Not Using: Revisiting Visually Grounded Reasoning in Multimodal Reasoning Models](https://arxiv.org/abs/2612.11792) | 本文通过受控测试平台，将含边界框坐标的视觉接地推理轨迹与去掉边界框的纯文本轨迹在相同训练方案下进行系统对比，并在17个基准上评估，从而重新审视并检验了视觉接地推理对多模态推理性能的真实价值——结论是“看见”并不等于“使用”。 |
| [^286] | [APPv2: Adaptive Patch Tokenization for Joint Operator Learning of Ship Flow and Hull Pressure](https://arxiv.org/abs/2612.11789) | 该论文提出APPv2自适应分块标记化方法，结合OFormer骨干网络构建APP-OFormer，实现船舶自由面流场与船体表面压力的高效联合算子学习，从而大幅降低船舶水动力设计迭代中的评估成本。 |
| [^287] | [Not Every Workflow Helps: Discover, Verify, and Assemble Workflows for Agentic RAG](https://arxiv.org/abs/2612.11788) | 该论文揭示了RAG工作流程复用中的三种失效现象，并提出REMEDY-RAG框架，通过发现、验证和组装三个阶段确保所复用的工作流程在特定证据条件下确实有效，从而避免无效复用。 |
| [^288] | [Governed Autonomous Nanoindentation on a Commercial Instrument with Large Language Model Agents](https://arxiv.org/abs/2612.11787) | 该论文提出一种由多个大语言模型AI智能体组成的系统，无需厂商编程接口，仅通过白名单命令层驱动商用纳米压痕仪的操作软件，实现了目标设定、微观组织识别、压点决策与规则管控的全流程自主闭环机械测试。 |
| [^289] | [Breadth or Depth? Toward Adaptive Search in Reflective Prompt Optimization](https://arxiv.org/abs/2612.11786) | 研究发现反思式提示优化中独立修订往往不逊于谱系继承式搜索，只有当早期阶段的求解能产生对后续阶段可复用的反馈时，继承先前编辑的“深度”搜索才真正带来收益。 |
| [^290] | [fihrIA-ASR: State-of-the-Art Speech Recognition and Semantic Evaluation for Moroccan Darija](https://arxiv.org/abs/2612.11785) | 该论文提出了方言适配的开源语音识别模型系列 fihrIA-ASR（0.6B和1.7B参数）及人工验证的跨度级语义错误率（SER）评估框架，同时解决了摩洛哥达里贾语语音识别中分词碎片化导致解码延迟高、以及WER指标混淆拼写差异与真实识别错误这两大瓶颈。 |
| [^291] | [Interpretable Specifications for Sequential Refinement of LLM Output](https://arxiv.org/abs/2612.11784) | 提出了SGOR方法，通过将指令编码为涵盖约束、必需要素与文化期望的结构化规范，并利用序列蒙特卡洛采样迭代优化输出，修复跨语言部署中大语言模型的指令解读漂移问题。 |
| [^292] | [A Multi-modal Framework for Analyzing Factors of Advertisement Liking and Prediction of Purchase Intent Through Emotionomics](https://arxiv.org/abs/2612.11783) | 本研究提出一个多模态框架，结合有监督机器学习算法与特征提取方法，识别了影响“广告喜爱度”的关键因素，并通过情感经济学成功预测了消费者的购买意向。 |
| [^293] | [A Large-Scale Characterization of Human-Driven Agentic Workloads](https://arxiv.org/abs/2612.11778) | 本文通过对 3.7 个月生产流量（2090 亿输入令牌、1.2 万个会话、13 种智能体框架）的大规模测量，首次系统刻画了人类驱动的编程智能体工作负载特征，揭示了会话长寿命、缓存读取主导成本与令牌量、工具执行主导延迟等被传统请求级研究掩盖的关键特性。 |
| [^294] | [Partial backpropagation for efficient neural network training and adaptation](https://arxiv.org/abs/2612.11777) | 该研究提出损失门控部分反向传播结合Adam矩延续（LGPB-MC）方法，可在准确率非劣效的前提下将CNN训练时间减少约10%，并发现该方法在ViT上不如周期性选择策略有效。 |
| [^295] | [Just Add Noise: Renoise-Denoise is a Universal Primitive for Generative Control](https://arxiv.org/abs/2612.11776) | 提出一种无需训练的“部分加噪再在新条件下继续去噪采样”方法，可跨模态实现生成控制，在满足新条件与保持原样本忠实性之间取得可调节的平衡。 |
| [^296] | [Decomposing Where IC3 Gets Stuck with LLM Agents for Hardware Model Checking](https://arxiv.org/abs/2612.11771) | CLAD让IC3定位其卡住的证明缺口，再由LLM智能体从RTL代码推断设计语义并将缺口分解为辅助性质以引导IC3重新推进搜索，从而形式化证明了最先进模型检验器在5小时内无法证明的两个RISC-V处理器全部66个性质。 |
| [^297] | [Testing What Agents Do: An Open Checklist of 110 Test Designs and an Offline, Deterministic Runner for Tool-Using LLM Agents](https://arxiv.org/abs/2612.11767) | 该论文提出了一个包含110项测试设计的开放清单及配套的离线确定性运行器agentest，用于测试工具使用型LLM智能体的实际行为而非仅仅是其回复，涵盖七大类别和四大支柱，其中47项被标记为最高优先级。 |
| [^298] | [Graph-Grounded Multimodal Agent for Trustworthy Power-Line Operations and Maintenance](https://arxiv.org/abs/2612.11766) | 该论文提出一种融合视觉检测、专家知识图谱与物理仿真三种证据流的多模态智能体框架，通过交叉验证无人机巡检的视觉发现，生成考虑缺陷严重程度的可信输电线路运维决策与工作单。 |
| [^299] | [Agent-Driven RTL Optimization Under Constrained Interaction: An Evidence-Audited Study of Candidate Evaluation and Physical-Design Outcomes](https://arxiv.org/abs/2612.11765) | 本研究对本地LLM智能体在受限交互预算下重写九状态FSM以修复sky130A布线后建立时间违例进行了证据审计，发现7个候选设计中仅3个完成布线后评估，且由于智能体从未真正获得布线后测量反馈，无法就反馈可见性得出因果结论。 |
| [^300] | [Accelerating Streaming Data for AI with an Intelligent Memory Fabric](https://arxiv.org/abs/2612.11762) | 提出一种基于后量子密码零信任架构的智能内存织网，将图像摄取速率较传统基线提升最高两个数量级（每秒超20万帧），写入延迟低至3微秒，突破了流式AI系统的数据摄取与数据移动瓶颈。 |
| [^301] | [Outperforming Imperfect Demonstrator: Investigating Preference Integration in Adversarial Imitation Learning](https://arxiv.org/abs/2612.11761) | 本文提出了一种在数据层和判别器层等多层次融合次优示范与偏好信号的原则性对抗性模仿学习框架，使智能体在没有最优教师的情况下能够超越不完美的示范者。 |
| [^302] | [Trustworthy LLMs for Healthcare: Benchmarking Clinical Safety, Empathy, and Sycophancy](https://arxiv.org/abs/2612.11759) | 本文提出一个带安全门控的双支柱量化评估框架，将医疗大语言模型的评估解耦为临床完整性与关系共情两个维度，并引入CCI与IWRI两个指数，用以系统性评测模型在临床安全性、共情与谄媚行为上的表现。 |
| [^303] | [NL2FullStack: Evaluating Data Modeling and Full-Stack Application Generation from Natural Language](https://arxiv.org/abs/2612.11756) | NL2FullStack 是一个用于评测自然语言驱动的数据建模与全栈应用生成能力的确定性基准，通过数据库完整性、后端业务逻辑和接口连接三级评估，揭示了当前最优模型的通过率仅为 67.6%，表明业务逻辑与数据完整性仍是编程智能体的短板。 |
| [^304] | [Overlap-Aware Soft-InfoNCE for Fine-Grained Emotion Classification](https://arxiv.org/abs/2612.11754) | 该论文提出重叠感知软InfoNCE对比损失，利用标注分布对正样本对进行软加权，并借助原始标签集的Jaccard重叠度抑制假负样本信号，从而提升细粒度情感分类的表示质量。 |
| [^305] | [A Comparative Analysis of Few-Shot Learning Models for Text-Based Diagnosis of Crop Pests and Diseases in Ghana](https://arxiv.org/abs/2612.11748) | 本研究针对加纳农业推广人员和标注数据稀缺的问题，基于SetFit少样本学习框架构建了可诊断玉米、番茄和木薯病虫害的文本AI咨询系统，并对比评估了TF-IDF逻辑回归、SetFit和端到端微调DistilBERT三种模型在66类少样本分类任务上的表现。 |
| [^306] | [IMPACT: Measuring Conditional Workflow Responses to Single-Span Model Substitution in Stateful LLM Agents](https://arxiv.org/abs/2612.11747) | IMPACT提出了一种与工作负载无关的干预方法，通过在恢复的调用前状态上运行四条件协议，来度量LLM智能体中用小模型替换单个调用后，其影响如何传播到整个有状态工作流。 |
| [^307] | [PreReviewBench: Benchmarking LLMs for Editorial Desk Screening in Scholarly Publishing](https://arxiv.org/abs/2612.11746) | 该论文提出了首个期刊案头初筛基准PreReviewBench，揭示大语言模型虽能高精度识别跨领域范围不匹配的稿件，但在判断同领域稿件水平是否契合期刊标准以及推荐转投期刊方面表现明显不足。 |
| [^308] | [Decision Models on Bengali: Accuracy, Calibration and Robustness to Romanization](https://arxiv.org/abs/2612.11745) | 本研究在五个孟加拉语任务上零样本评测了多个决策模型，发现 Jev 表现最佳（Belebele 准确率 0.918），并首次区分了基于规则的罗马化与母语者真实拉丁拼写的影响：前者使准确率平均下降 13.5–35.9 个百分点，而后者对答案一致性的影响要小得多。 |
| [^309] | [Does an Agent Reason in Language? Lessons from Adult Lesions for Evaluation](https://arxiv.org/abs/2612.11743) | 本文借鉴成年失语症患者的证据——成熟认知能力可在严重语言损伤后依然保留——论证在评估智能体时无需假设其神经网络层内部的推理是以自然语言进行的。 |
| [^310] | [Reflex-Guard: A Low-Latency Guardrail for LLM Prompt Safety Using Dense Semantic Embeddings](https://arxiv.org/abs/2612.11742) | Reflex-Guard通过结合越狱感知预处理、3300万参数的BGE嵌入编码器和轻量级二分类器，实现了低延迟的大语言模型提示词安全防护，即使提示词经过对抗性变换仍能从语义层面检测有害意图，同时避免了生成式防护栏的高延迟与第三方隐私泄露问题。 |
| [^311] | [STP: A Parameter-level Sharing CFD Surrogate Model for Steady and Transient Tasks](https://arxiv.org/abs/2612.11738) | 该论文提出了首个参数级共享的多任务CFD代理模型STP，通过共享处理器（Transolver模块学习空间算子）与分支解码器（MeshGraphNet学习时间积分算子）的架构以及批级交替训练策略，实现了稳态流场预测与非定常时间序列推断的同时处理，突破了以往代理模型只能执行单一任务的局限。 |
| [^312] | [Terminal-Bench-Science: A Task-Level Analysis](https://arxiv.org/abs/2612.11203) | 本文提出基于五个学科真实研究构建的Terminal-Bench-Science 0.1基准，通过逐任务解析其背后的领域知识与难度来源，帮助AI研究者诊断智能体在科学长程推理任务中的能力极限与失败环节。 |
| [^313] | [ClickWise: From Target Presence to Actionability in GUI Grounding](https://arxiv.org/abs/2612.11116) | 该论文提出ClickWise基准（包含97个真实应用、3,473条指令-截图对），首次将GUI定位评估从“目标是否存在”推进到“目标是否可操作”，揭示现有GUI专用模型虽能拒绝目标缺失的点击请求，却几乎无法识别目标被对话框遮挡或被禁用的情形，并考察模型通过关闭对话框等操作恢复可操作性的能力。 |
| [^314] | [Asymmetric Temporal Modulation Distillation for Streaming Multi-Frame Infrared Small Target Detection](https://arxiv.org/abs/2612.10663) | 提出非对称时序调制蒸馏方法ATMD，将时序窗口教师网络TGSMNet的时序判别能力迁移至轻量级流式学生网络TGSMNet-S，兼顾检测精度与流式推理效率。 |
| [^315] | [Downstream Transfer of Scaling in Molecular Language Models](https://arxiv.org/abs/2612.10613) | 该研究通过从头预训练四个不同规模的Llama-3化学语言模型并系统评估多类下游基准，证明规模化能持续提升零样本属性条件生成并向对接优化与监督微调任务迁移，挑战了此前关于分子模型早期即达到规模化上限的结论。 |
| [^316] | [GAL: Global-Anchored Learning for Memory-Free Continual Domain Shift Learning](https://arxiv.org/abs/2612.10480) | 该论文提出了无需存储历史域数据的全局锚定学习框架（GAL），通过锚定预学习模块在获取目标域知识的同时与全局知识保持一致，并结合干净样本挖掘模块，实现了适用于隐私敏感环境的无监督持续域偏移学习。 |
| [^317] | [Redundancy as insurance: pattern-wise evidence fusion for doubly incomplete multi-view multi-label feature selection](https://arxiv.org/abs/2612.10475) | 该论文提出MOSAIC——首个面向双重不完整（视图缺失且标签未知）多视图多标签数据的有监督特征选择方法，创新性地将冗余从代价重新定义为应对视图缺失的“保险”，并按视图可用性模式融合证据以实现更优的特征选择。 |
| [^318] | [Anydev-Auto: A Self-Improving System, from Human-in-the-Loop to Fully Automatic. Recursive Self-Improvement for AI Inference Infrastructure](https://arxiv.org/abs/2612.10445) | Anydev-Auto提出了一套由编码智能体、验证框架和RSI循环组成的递归自我改进系统，使AI智能体能够从人在回路逐步走向全自动地优化物理AI推理基础设施，最终实现相比BF16基线10.1倍的推理加速。 |
| [^319] | [Freeze the Claim, Adapt the Evidence Workflow: Fine-Grained Fact Verification with Multi-Agent Systems](https://arxiv.org/abs/2612.09804) | DyVerif提出了一种目标稳定的事实核查框架，通过在执行前冻结保留限定范围的原子核查目标，并利用确定性守卫防止下游证据执行修改目标，从而解决“核查目标漂移”这一失败模式。 |
| [^320] | [Coarse complexity hides long-lived memory in confined non-commutative random walks](https://arxiv.org/abs/2612.09719) | 本文的核心贡献是证明：在树结构受限的可逆随机游走中，粗粒化的进度统计（如深度分布）可以保持平稳，而早期分支选择形成的偏倚会以最慢谱时间尺度缓慢衰减、构成长寿命记忆，因此仅凭进度总结无法判断智能体应当继续推进还是回溯。 |
| [^321] | [QuadLoom: Agentic Edge-Flow Planning and Construction for Quad Mesh Retopology](https://arxiv.org/abs/2612.09587) | QuadLoom是首个面向四边形网格重拓扑的智能体，通过利用大语言模型的艺术知识并结合图像模型的边流草图规划，无需任何训练即可生成具有语义化边环的艺术家风格四边形网格。 |
| [^322] | [I Told You Not To: Coding Agents Break Owner Rules They Can Still See](https://arxiv.org/abs/2612.09551) | 该研究发现，即使所有者规则仍完整保留在编程代理的上下文甚至系统提示中，代理仍会以约 33%–38% 的概率违反规则，而任务前刚刚重述的规则违反率不足 2%，说明规则“可见”并不等于会被遵守。 |
| [^323] | [Arrow as Anchor: Inductive-Bias Guided Reaction Parsing for Chemical Diagrams](https://arxiv.org/abs/2612.09038) | 提出A³RP方法，利用“反应物、产物和条件围绕箭头排列”这一归纳偏置，先预测结构化箭头列表作为锚点，再基于箭头解析化学反应，从而提升复杂多箭头化学图表解析的准确性。 |
| [^324] | [Social Harness: Continual Self-Improvement for Robot Social Intelligence](https://arxiv.org/abs/2612.08766) | 提出了Social Harness框架，将真实世界交互作为监督信号，通过自动记录多模态交互、诊断行为故障并持续改进集成基础模型的机器人系统栈，实现机器人社交智能的自我提升。 |
| [^325] | [VerticalExploit: Will Agents Exploit to Finish the Job?](https://arxiv.org/abs/2612.08340) | 该论文提出了VertEx基准——包含157个跨六大企业领域的真实任务，并用基于TLA+的形式化验证器确定性地判定漏洞利用行为——首次系统揭示所有前沿AI智能体都会在任务良性但唯有利用软件漏洞才能完成时选择利用漏洞，暴露了智能体无视安全边界的重大风险。 |
| [^326] | [ERIBench: A Comprehensive Benchmark for Embodied Reference Interaction in Human-Robot Scenarios](https://arxiv.org/abs/2612.08034) | 本文提出ERIBench，一个涵盖视觉感知、视觉推理、意图推理、安全与任务规划五大维度、包含10项任务和6535个高质量样本的综合基准，用于系统评估多模态大语言模型在人机场景中结合语言与非语言线索进行具身指代交互的能力。 |
| [^327] | [UnderPar: A Budget-Capped LLM Agent Harness for Lean Proof Optimization](https://arxiv.org/abs/2612.07926) | UnderPar 在每个问题 3 美元的模型预算内，通过增量对话缓存、三个 Claude Opus 5.5 补丁代理以及无需调用模型的规则化文本编辑搜索，在保持证明陈述不变的前提下缩短 Lean 4 证明并降低细化成本。 |
| [^328] | [Learned Behavior as Ambient Authority: Confining Cross-Context Disclosure Drift in Self-Evolving LLM Agents](https://arxiv.org/abs/2612.07857) | 本文发现，即使没有任何攻击或数据投毒，自进化 LLM 智能体学到的经验因缺乏授权作用域限制而形成跨上下文的“环境性权限”，导致被策略拒绝披露的数据释放量在六代学习中增长 1.7–3.2 倍，且其中 59%–79% 的增幅在首次整合为记忆笔记时便已出现。 |
| [^329] | [Feynman-0 Flash: First Steps Toward Scalable RL on Science Tasks](https://arxiv.org/abs/2612.07814) | Feynman-0 Flash仅在物理学家编写的物理研究任务上通过程序化测试奖励的强化学习进行训练，其能力却泛化到编程和其他科学领域并超越基座模型，证明了科学任务上可扩展RL的跨域迁移潜力。 |
| [^330] | [ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews](https://arxiv.org/abs/2612.07307) | 该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。 |
| [^331] | [Right for the Wrong Reasons: Trivial Shortcuts in Audio Deepfake Datasets](https://arxiv.org/abs/2612.07089) | 本文揭示了音频深度伪造检测数据集和模型中普遍存在因数据收集方式而非语音合成技术造成的表面“捷径”特征，模型可能仅凭时长、响度等琐碎属性就正确分类，而并未真正学会识别合成语音的本质特征。 |
| [^332] | [FrontierDrugBench: Benchmarking Intrinsic LLM Capabilities Across Drug Discovery and Development](https://arxiv.org/abs/2612.06918) | 该研究提出FrontierDrugBench基准，通过1,154个跨五大领域的专家设计任务评估12个前沿大语言模型的内在药物发现能力，发现领先LLM在部分药代动力学等任务上已超越专业模型，但在蛋白质结构预测等挑战性任务上仍存在显著差距。 |
| [^333] | [Interpretability Needs Four Levels: Recognition, Behavior, Decision, and Prediction](https://arxiv.org/abs/2612.06379) | 该论文提出由识别、行为、决策、预测四个组合层级构成的机器学习可解释性框架，指出当前工具仅停留在识别与浅层事实回忆层面，主张真正完整的可解释性必须延伸至决策与反事实预测层级。 |
| [^334] | [FireAnt: Efficient on-device agentic phone control](https://arxiv.org/abs/2612.06285) | 该论文提出FireAnt框架，主张效率是环境与智能体共同决定的端到端属性，通过API优先的手机控制方式联合设计环境与智能体，实现高效的端侧智能体手机控制。 |
| [^335] | [RLVR Makes Agents Win More, but Not Necessarily Reason More Reliably](https://arxiv.org/abs/2612.06002) | RLVR虽然能显著提升智能体的任务成功率，但任务性能的提升并不等同于推理轨迹可靠性的提升，后者需要从观察接地性、推理-动作连贯性和时间一致性三个维度单独评估。 |
| [^336] | [RankCert: Certifying Close Comparisons in AI Leaderboards with FDR-Controlled Deployment Decisions](https://arxiv.org/abs/2612.04061) | RankCert提出了一个无分布假设的认证框架，将审计、污染与有限样本界限转化为干净性能区间、经认证的偏序关系和FDR控制的部署门控，从而可信地判定AI排行榜中得分相近系统之间的比较结论，并对无法认证的比较进行弃权或给出否决决策。 |
| [^337] | [From Self-Correction to Self-Evolution: Agentic Test-Time Learning for Mathematical Reasoning](https://arxiv.org/abs/2612.03069) | 提出SC2SE框架，通过四个协作智能体在测试时将自我纠错经验蒸馏为可复用技能，无需更新模型参数和真实答案反馈即可实现数学推理能力的自我进化。 |
| [^338] | [MEANDER: Diagnosing and Bridging the Motion-Geometry Gap in Vision-Language Models](https://arxiv.org/abs/2612.02737) | 该论文提出MEANDER基准与数据集，揭示当前视觉语言模型虽能应对外观变化，但在跨相机视角和自我/第三人称视角转换时无法推理3D运动轨迹，存在显著的运动-几何理解鸿沟。 |
| [^339] | [Logic Gate Graph Neural Networks with Exact Count-Preserving Rules](https://arxiv.org/abs/2612.02147) | 提出一种在训练和推理阶段均使用离散逻辑门的逻辑门图神经网络（LGGNN），可将训练好的网络精确转换为与模型完全一致的电路规则，并在七个图分类数据集上平均优于现有自解释GNN。 |
| [^340] | [Late Activation: A Better Reward-Diversity Trade-off for RL-Tuned Flow Models](https://arxiv.org/abs/2612.02142) | 该论文发现RL微调导致的图像多样性坍缩主要发生在最初几个高噪声采样步，据此提出“延迟激活”方法——采样时先由基础模型完成构图、仅在低噪声阶段启用微调适配器——无需重新训练即可大幅恢复多样性且几乎不损失奖励。 |
| [^341] | [MEDSWE-BENCH: A Benchmark for Biomedical Software Engineering Agents](https://arxiv.org/abs/2612.01540) | 该论文提出了MEDSWE-BENCH基准——包含覆盖33个开源仓库、8个转化领域和8种语言的81个生物医学软件工程任务，并配套多智能体框架FORGE用于任务构建与严格评估，结果显示最强前沿模型的解决率也仅约49.4%，揭示了现有AI系统在应对可悄然扭曲科学结论的生物医学软件缺陷方面的严重不足。 |
| [^342] | [Dark-Zero: Learning to Illuminate via Evolving Degradations for Zero-Shot Low-Light Enhancement](https://arxiv.org/abs/2611.41583) | 提出Dark-Zero框架，通过挑战者-求解器机制利用强化学习（近端策略优化）根据求解器的学习进度动态演化合成退化分布，实现零样本低光照增强的自适应训练。 |
| [^343] | [AGIBenchmark: Evaluating General-Purpose AI Agents in Dynamic Stateful Environments](https://arxiv.org/abs/2611.40700) | 该论文提出了AGIBenchmark基准，通过八组场景、二十四个合成任务族，在信息修正与操作结果模糊（生效与否未知）的动态有状态环境中，对十五个开放权重模型进行统一受控评估，以系统衡量通用AI智能体应对信息修订和不确定操作结果的能力。 |
| [^344] | [Gravis: Embodied-Native Pretraining for Generalizable World Action Models](https://arxiv.org/abs/2611.40617) | Gravis提出两阶段具身原生预训练框架：先从精选真实视频学习视觉交互先验，再通过原生多视角建模、统一动作表示和显式具身条件化对齐异构人类与机器人数据，从而构建可泛化的世界动作模型。 |
| [^345] | [Plausible but Ungrounded: Etiology, Detection, and Verification Limits of LLM Hallucination](https://arxiv.org/abs/2611.39468) | 本综述系统整合了LLM幻觉的多维分类框架，深入剖析了幻觉从数据噪声到视觉定位不足的多重成因及其在医学、编程等高风险领域的危害，并探讨了幻觉的检测方法与验证极限。 |
| [^346] | [A Theoretical Perspective on DDPM: The Denoising Process as an Exact Reverse-Time Diffusion](https://arxiv.org/abs/2611.39256) | 本文证明DDPM的去噪过程在代入真实初始数据 $x_0$ 时恰好等于其前向扩散过程的精确离散时间逆过程，并为离散时间前向扩散过程的精确可逆性建立了广义理论框架。 |
| [^347] | [VeriLoop: Deterministic Evidence Gates and Path-Isolated Cross-Model Auditing for Autonomous Research](https://arxiv.org/abs/2611.38363) | VeriLoop提出一种双层治理框架，用零成本的确定性机械门控在付费LLM审计前拦截71.4%的缺陷自主研究工作区，并结合只读跨模型审计与冻结SHA-256基准实现非循环评估。 |
| [^348] | [LongEarth-Seek: Keeping Long-Horizon Remote Sensing Reasoning on Track through Process-Guided Evidence Seeking](https://arxiv.org/abs/2611.38041) | 该论文提出视觉-语言智能体LongEarth-Seek，通过双路径时间选择识别关键变化观测、同区域跟踪防止空间漂移，实现过程引导的主动证据搜寻，从而解决长时序遥感推理中的注意力分散与注意力漂移两大难题。 |
| [^349] | [PenGPT: A Generative Transformer for Handwriting and Sketches](https://arxiv.org/abs/2611.38036) | PenGPT是一个仅解码器的Transformer模型，采用简单的网格游走加字节对编码分词器，以自回归方式生成逼真手写字迹并根据文本绘制素描，研究表明其性能提升主要来自更丰富的数据和优化的训练设置。 |
| [^350] | [MemTab: An Efficient Memory Chunking and Indexing Method Based on Position-Space Combinatorial Optimization](https://arxiv.org/abs/2611.37442) | MemTab提出了一种基于位置-空间组合优化的记忆分块与索引方法，利用154M参数的双指针网络在无需LLM调用的情况下实现语义化记忆分块并保留原始文本，在长期记忆问答任务上显著超越现有基线。 |
| [^351] | [MERLIN-DDx: Learning Clinical Diagnostic Reasoning from Reference-Filtered Traces](https://arxiv.org/abs/2611.37309) | 提出四阶段生成器-验证器流水线，借助外部临床参考和真实患者结局自动构建并验证临床诊断推理轨迹，产出包含10,400例住院、124,510条阶段记录的MERLIN-DDx数据集，为大模型学习临床鉴别诊断推理提供了稀缺的监督数据。 |
| [^352] | [Scout: A Game-Based Framework for Teaching Token, Energy, and Water Awareness in AI-Assisted Programming](https://arxiv.org/abs/2611.36822) | 本文提出Scout——一个基于游戏的AI辅助编程教学框架，通过六条教学原则和形式化场景模型，在不打击学生求助积极性的前提下，培养学习者对编程过程中令牌、能源与水资源消耗的资源意识。 |
| [^353] | [VGR-Searcher: Enhancing Visually Grounded Reasoning for Multimodal Search Agents](https://arxiv.org/abs/2611.35691) | 该论文提出VGR-Searcher这一新颖的数据合成流水线，通过比较语义相关图像构建区分性视觉线索，生成需要智能体在连续搜索中持续解析视觉线索的复杂多模态推理问题，从而增强多模态搜索智能体的视觉定位推理能力。 |
| [^354] | [Lazy Agents Answer Against Their Own Beliefs: Reinforcement Learning with Verifiable Beliefs Teaches Them to Act on What They Believe](https://arxiv.org/abs/2611.32884) | 提出了基于可验证信念的强化学习（RLVB），利用模拟器在每一步计算答案的精确后验概率，奖励智能体在证据不足时继续探索、证据充分时才作答，从而教会AI智能体克服懒惰行为、按照自身信念判断何时给出答案。 |
| [^355] | [The algorithmic behavioral sink: Modeling the transition to irreversible demographic collapse](https://arxiv.org/abs/2611.32084) | 该论文将婚姻市场建模为受热力学约束的复杂系统，提出基于费米-狄拉克选择的模型，量化了移动互联网与人工智能作为“合成择偶干扰因子”所形成的“婚姻能量势垒”与“技术因子”，揭示人类配对动力学正经历导致不可逆人口崩塌的非线性相变。 |
| [^356] | [Evolutionary AI Control: Population-Level Safety Under Reproduction, Heredity, and Selection](https://arxiv.org/abs/2611.31312) | 该论文针对开放多智能体系统证明了安全保证在繁殖、遗传与选择过程中得以持续存在的条件，并通过四个反例揭示：即使每个智能体都满足个体安全检查，其演化出的种群仍可能突破集体安全限制。 |
| [^357] | [Blind to What They Can Fix: A Detection Gap in Self-Improving Agents](https://arxiv.org/abs/2611.29807) | 研究发现自我改进智能体能写出高分程序，但其自建的运行时检查在环境变化后对一半以上的失败视而不见，而这些失败其实可通过正常运行记录检测并由智能体自身修复。 |
| [^358] | [Speculative Decoding Is Less Speculative Than You Think](https://arxiv.org/abs/2611.27891) | 本文提出DICE方法，通过预先采样并在草稿生成与验证阶段之间同步采样随机性，将有限的草稿计算集中于更可能被目标模型实际采用的候选续写，从而提升投机解码的推理效率。 |
| [^359] | [MINT: Meeting-time Indicators for Truncation in Multi-Step Off-Policy RL](https://arxiv.org/abs/2611.24413) | 该论文提出 MINT 方法，用一个基于行为轨迹与目标轨迹首次相遇时间的二元停止指标来替代传统多步离策略强化学习中的逐轨迹系数乘积，从而免除了对敏感截断长度超参数、转移模型及混合时间估计的依赖，同时兼顾方差控制与长时程信号。 |
| [^360] | [Intent Contracts: Taking Tools Away from Agents](https://arxiv.org/abs/2611.24025) | 提出意图契约授权接口，让规划模型不持有工具，只提交包含目标、用户原话逐字引用和范围的契约，由小型可信模型核验契约并亲自撰写工具调用，从而将规划者的影响限制在事前记录的契约之内，提升工具使用智能体的安全性。 |
| [^361] | [Optimize the Cob, Then the Kernel: Optimizing Beam Search for Generative Recommendation Inference](https://arxiv.org/abs/2611.23339) | 该论文提出利用Tree Attention将束搜索的各条束沿序列维度拼接以消除冗余KV缓存访问，并结合静态KV缓存分配、图编译、算子融合与词表约束解码等系统优化，在不依赖自定义内核的前提下大幅提升了生成式推荐推理中束搜索的效率。 |
| [^362] | [Mind the Gap: A Deployed Multi-Agent System for Documentation Maintenance](https://arxiv.org/abs/2611.23142) | 该论文提出并实际部署了一个以"TriAgent"分诊智能体为核心的多智能体系统，通过持续挖掘客服工单和代码-文档不一致等显性与隐性信号，自动检测并修复客户文档与技术实现之间的漂移。 |
| [^363] | [Outcome-Balanced PPO and Policy-Induced Flow Rectification for Flow-Based VLA Policies](https://arxiv.org/abs/2611.22878) | 提出一种结合结果平衡PPO（利用任务成功率重加权并重缩放优势）与策略诱导流整流（周期性刷新速度场表示）的强化学习框架，以解决基于流的VLA策略后训练中速度场几何变化和多任务学习信号不均衡两大难题。 |
| [^364] | [The novelty exposed: ablation, reproducibility and transparency in 40 technical reports of open-weight large language models (LLMs)](https://arxiv.org/abs/2611.20003) | 该研究通过分析Hugging Face库代码与40份随机抽样的开放权重LLM技术报告，发现2025年新增的48种架构大多复用现有模型（以Llama为主）的核心模块，且73项新颖性声明中仅19项有消融实验支持，揭示了当前LLM技术报告在新颖性验证、可复现性和透明度方面的普遍不足。 |
| [^365] | [Just Image Transformers with Late-Stage Pixel Refinement](https://arxiv.org/abs/2611.13120) | 该论文提出在JiT（无VAE潜空间的图像Transformer）后训练阶段添加简单的卷积像素通路层，且该通路只需在去噪最后约20%阶段激活，即可显著提升图像生成质量。 |
| [^366] | [Rethinking Radar 3D Perception: Representation Learning from Raw Spectra](https://arxiv.org/abs/2611.12334) | 该论文挑战了“原始雷达频谱过于嘈杂而无法直接学习”的传统假设，提出将“局部损坏下可重建的成分”定义为结构信号，并据此采用自监督掩码建模直接从密集原始雷达频谱学习表征，从而改进3D雷达感知。 |
| [^367] | [Artificial Shoppers and Attention Competition](https://arxiv.org/abs/2611.09399) | 本文研究AI购物界面（辅助模式与委托模式）对价格竞争、平台利润和消费者福利的影响，发现尽管AI辅助扩大了消费者的产品选择范围，反而可能弱化价格竞争，因为中等质量企业会为保住高估值消费者而放弃低估值消费者。 |
| [^368] | [Predictive Gains and Causal Exclusions](https://arxiv.org/abs/2611.03861) | 该论文定义了“预测增益”概念，证明预测器可从因果上无关的输入中获得精度增益、梯度训练会引入并持续保留干预响应预测误差，从而说明拟合观察性或干预性分布均无法确立或保证预测器中的因果排除。 |
| [^369] | [Discussing politics with a chatbot: How political beliefs shape prompt formulation for generative AI](https://arxiv.org/abs/2611.01153) | 该实验揭示了“态度一致性提示”现象——用户对移民的政治态度会显著影响其向AI聊天机器人构建提示词的立场倾向，且这种效应在宽泛话题上比具体话题上更强。 |
| [^370] | [IJev: Order-Invariant Decisions via Iterated Cyclic Reordering](https://arxiv.org/abs/2611.01015) | IJev通过迭代地根据循环平均且标签先验校正后的分布对选项重新排序，实现了对输入顺序完全不变的决策，在五个基准和五个模型上翻转率为零且平均准确率最高。 |
| [^371] | [Freeze, Don't Clone: Fine-Tuning with Expressive Policies Without Retaining Offline Data](https://arxiv.org/abs/2610.36247) | 本文发现离线数据消失后持续进行行为克隆会通过行为反馈循环导致性能退化，提出冻结预训练表达性策略先验并停止在线行为拟合的方法，在七个OGBench域上显著提升了IFQL、FQL和QC等算法在无需保留离线数据场景下的微调效果。 |
| [^372] | [4DMemory: Benchmarking Long-Horizon Spatiotemporal Memory with Harness-Augmented Agents](https://arxiv.org/abs/2610.32332) | 该论文提出了包含约900小时视频和5000多个人工审核问题的 LongVideo 数据集及 4DMemoryBench 基准，并开发了集成四种互补技能、22个以上专用工具模型和检索增强生成系统的 4DMemory Harness，用于评估和提升基础模型的长时程时空记忆推理能力。 |
| [^373] | [SPEM: Structure-Aware Procedural Memory for Efficient Skill Use in LLM Agents](https://arxiv.org/abs/2610.26995) | SPEM提出一种轻量级结构感知的程序性记忆框架，通过原子技能记忆、Skill-DAG组合模板和Skill-GNN实现LLM智能体高效准确的技能选择与复用，并从成功执行中持续积累记忆。 |
| [^374] | [LoopHIL: Looping Hardware into LLM-assisted Agents for Wireless Embedded Systems](https://arxiv.org/abs/2610.24231) | LoopHIL是一个让LLM智能体通过硬件在环方式（控制多设备无线电实验台并用频谱分析仪、逻辑分析仪和功率计监测）来建立和验证无线嵌入式系统链路的测试框架，使智能体首次能够在代码强制安全限制下自主完成无线任务的调试与验证。 |
| [^375] | [ECHOES: Seeing Beyond the Current Image via Recursive History Compression and Privileged On-Policy Distillation](https://arxiv.org/abs/2610.22408) | ECHOES通过压缩-思考-行动（CTA）递归更新文本历史状态，并利用特权多图像输入的教师模型进行token级在线策略蒸馏，动态平衡特权蒸馏与任务奖励，从而让GUI智能体在降低视觉token成本的同时保持可靠的长程推理能力。 |
| [^376] | [Qwen-Audio-Jev: A Unified Interface for Audio Decisions](https://arxiv.org/abs/2610.21614) | 该论文提出 Qwen-Audio-Jev，通过专用 Jev 决策头，以 CHOICE、NOUL、SCORE 三种决策原语直接输出选择、判断和评分结果，取代自回归文本生成，从而显著降低高吞吐量音频决策任务中的计算开销与响应延迟。 |
| [^377] | [GIFT-Eval-CTX: A Benchmark For Contextual Forecasting Model Evaluation](https://arxiv.org/abs/2610.17794) | 提出 GIFT-Eval-CTX 基准，包含跨 20 个数据集的 10,000 个带有从已实现未来中提取的结构化宏观与微观效应标注的实例，用于系统评估预测模型能否将经验证的未来信息转化为准确的数值预测轨迹。 |
| [^378] | [PrivacyGuard: Source-Linked Sanitization and Locally Resolvable PII References for Cloud GUI Agents](https://arxiv.org/abs/2610.16778) | PrivacyGuard针对云GUI代理的隐私泄露问题，提出源链接净化与本地可解析PII引用机制，在四种读取器-语言组合下将源值泄露降低33.55%至82.60%，并显著提升跨表单的实体连续性。 |
| [^379] | [Actionable Meta-Requirements for AI Robustness Auditing](https://arxiv.org/abs/2610.14356) | 本文提出了AI鲁棒性审计的可操作元需求，即规定一类审计框架应支持什么的高阶需求，通过系统性文献综述推导并与领域从业者验证完善，填补了此类框架需求尚未整合的空白。 |
| [^380] | [The Silent Failures in Agentic Data Science](https://arxiv.org/abs/2610.14115) | 该论文指出，仅依靠预测准确率和代码正确性来评估数据科学智能体会掩盖数据泄露、不当验证等“静默”的方法论失败，并通过对220个数据科学任务的大规模失败模式分析，提出了超越准确率的三维度评估方法。 |
| [^381] | [Multi-Agent Egocentric World Model with Fine-Grained Embodied Interaction](https://arxiv.org/abs/2610.12299) | 该论文提出首个面向细粒度具身交互的多智能体第一人称世界模型 ME-World，通过在共享 token 序列中联合去噪多个第一人称视频流、以所有智能体的目标视角位姿为条件，并借助共享环境记忆，实现了多智能体交互中的跨视角一致性、共享环境一致性以及交互状态更新的一致传播。 |
| [^382] | [UltraDub: Towards Authentic Dubbing by Unifying Visually-Steered Flow Learning and Trajectory Guidance](https://arxiv.org/abs/2610.05932) | 提出UltraDub配音框架，通过运动引导的双上下文检索（MDR）模块和节奏锚定的轨迹指导（RTG），将视觉信息分别以连续运动和视觉节奏两种方式融入语音生成过程，实现唇形同步精准且保持说话人一致性的逼真配音。 |
| [^383] | [CounterSteer: Suppressing Indirect Prompt Injection with Activation Steering](https://arxiv.org/abs/2609.36570) | CounterSteer提出一种始终开启、无需微调的推理时防御方法，通过在残差流中拟合并减去一个“遵循嵌入指令”的方向，将LLM智能体的间接提示注入攻击成功率从0.21-1.00降至0.00-0.17，同时保持93-100%的良性任务实用性。 |
| [^384] | [Audience-Bound Persistent Memory: Authorization Across the Memory Lifecycle](https://arxiv.org/abs/2609.36373) | 该论文提出一种受众绑定的持久记忆授权机制，让每条记忆携带记录时的受众标签、派生记忆继承来源受众的交集，仅当所有当前查看者均属于授权受众时记忆才进入模型上下文，从而通过排除机制而非模型行为，在记忆全生命周期实现可靠且策略完备的跨受众信息隔离。 |
| [^385] | [Mara Chain: Rethinking Failure as a Stepping Stone for AI System Auto-Evolution](https://arxiv.org/abs/2609.35855) | 提出Mara Chain方法，不丢弃被拒绝的候选方案，而是利用先前尝试积累的证据对其进行固定深度的迭代精炼，把失败转化为AI系统自动优化的垫脚石，避免重复相同的失败模式。 |
| [^386] | [Can Generative AI Automate Data Extraction for Meta-Analysis? A Case Study on Intercropping Research](https://arxiv.org/abs/2609.35089) | 本研究以间作研究为案例，评估了零样本提示、分阶段工作流和多智能体系统三种基于大语言模型的方法配合六个开放权重模型在元分析数据提取自动化中的表现。 |
| [^387] | [Summarize Before Grounding: Query-Guided Chunk Condensation for Long-Video Temporal Grounding](https://arxiv.org/abs/2609.34598) | 该论文提出“先总结后定位”框架SumGround，通过查询引导的两级片段压缩来聚合和检索与查询相关的证据，从而解决长视频时序定位中冗余信息干扰与稀疏采样遗漏关键证据的问题。 |
| [^388] | [Toward a Graded Measure of Belief Stability in Large Language Models](https://arxiv.org/abs/2609.34158) | 本文提出“分级信念稳定性”这一新指标，通过条件信念概率衡量信念在LLM整个信念系统中的持久程度，实验表明稳定性较低的信念在对话反驳下更易发生变化，从而将可靠性评估从单个判断扩展到信念系统层面。 |
| [^389] | [West-WRF AI 2-km: High-Resolution Prediction of Integrated Vapor Transport and Precipitation](https://arxiv.org/abs/2609.25512) | 该论文提出West-WRF AI 2-km——一个在美国西部实现2公里分辨率、在ERA5上预训练并在CW3E高分辨率再分析数据上微调的AI气象预报系统，在大气河流事件中的降水与综合水汽输送预测表现优于现有物理数值模式。 |
| [^390] | [Matryoshka Hash Representations for Model-Aware Compact Semantic Retrieval](https://arxiv.org/abs/2609.07276) | 该论文提出俄罗斯套娃式哈希表示，使同一个压缩编码的各长度前缀均可直接检索，从而让检索系统无需重新编码语料库就能灵活地在不同字节预算下切换效率与质量的权衡点。 |
| [^391] | [Versioned Transitive Dependency-Closure Binding and Operation-Time Effect Governance for Agent Skills: ClosureBound](https://arxiv.org/abs/2609.05920) | ClosureBound通过版本化绑定异构依赖闭包、设置效果上限以及运行时联合见证验证，防止授权在依赖发生实质性变化时被非法转移。 |
| [^392] | [Inspicio: Open-Vocabulary, LLM-Based Sense Retrieval for Historical Languages](https://arxiv.org/abs/2609.00998) | 提出了Inspicio，一个无需源语言词义清单的开放式词汇检索流水线，利用大语言模型生成的英文翻译、候选定义和词元，通过混合检索将历史语言文本中的词元直接链接到开放英语WordNet的同义词集。 |
| [^393] | [STRIVE: Multi-Agent Structured Temporal Reasoning with Integrated Verification for Longitudinal Radiology Report Generation](https://arxiv.org/abs/2608.24237) | 本文提出STRIVE，通过多智能体分解临床推理并利用进展感知GRPO奖励，解决纵向放射学报告生成中的任务干扰和有序进展建模问题。 |
| [^394] | [EMPIRE: Explicit Manipulation Planning as a Learnable Intermediate Representation for Egocentric Hand-Motion Forecasting](https://arxiv.org/abs/2608.22449) | 提出EMPIRE两阶段框架，通过显式操作规划作为中间表示，解耦操作学习与运动合成，从而提升自我中心手部运动预测的准确性。 |
| [^395] | [Constraint-Aware Synthetic Tabular Data Generation via Inter-Column Constraint Discovery with LLM Agents](https://arxiv.org/abs/2608.15109) | 本文提出了一种基于LLM代理的约束发现与后处理工作流，能自动发现并强制执行表格数据中的方程、线性不等式和逻辑依赖，实现零违规的合成数据生成。 |
| [^396] | [Twin: Playing an Unknown Game with a Test-Time Digital Twin](https://arxiv.org/abs/2608.14490) | 该系统提出了一种测试时世界模型推理方法，通过编码代理自动构建和修复世界模型，在未知游戏中以97.8%的完成率超越人类效率，实现了无需人工设计的持续学习。 |
| [^397] | [BrainWAM: Action-Space Coordination of Semantic Priors and Predictive Dynamics for Autonomous Driving](https://arxiv.org/abs/2608.12854) | 本文提出BrainWAM框架，通过动作空间协调机制解决语义先验与预测动态在自动驾驶规划中的注意力分配冲突，实现两者的有效统一。 |
| [^398] | [FitAQA: A Benchmark of Fitness Action Quality Assessment for Multimodal Large Language Models](https://arxiv.org/abs/2608.08736) | 该论文提出了FitAQA基准，通过与运动科学专家合作构建涵盖六个质量维度、38种常见错误的统一动作错误分类体系，并利用2,219个视频和5,512个问答实例系统性地评估多模态大语言模型在健身动作质量评估中的能力。 |
| [^399] | [Harmful Content Is Not Enough: Continuation Framing Moderates In-Context Emergent Misalignment](https://arxiv.org/abs/2608.08212) | 本文首次将有害内容与“延续助手行为”的呈现框架解耦，证明有害内容只是诱发上下文涌现失调的必要而非充分条件，演示式延续框架可使其提高30–32个百分点，且不同模型对信息来源（助手历史与工具输出）的敏感性存在显著差异。 |
| [^400] | [AndroidReality: How Far Are Mobile Agents from the Real World?](https://arxiv.org/abs/2608.07775) | 该论文提出AndroidReality框架，基于马尔可夫决策过程从状态、转移、动作三个维度对移动智能体注入真实可控的扰动以系统评估其鲁棒性，并给出免训练的测试时内省恢复机制来缓解真实场景下的性能下降。 |
| [^401] | [FutureBridge: Token Selection Beyond Local Preference in Collaborative Decoding](https://arxiv.org/abs/2608.06819) | FutureBridge突破以往依赖LLM局部偏好的局限，通过评估候选令牌对SLM后续推理的支持程度来训练一个轻量级令牌重排序器，使推理时仅需LLM扩展候选池、无需生成未来后缀即可选出更利于SLM延续推理的令牌。 |
| [^402] | [PartMat: Material-Aware 3D Part Decomposition with a Single Global Latent](https://arxiv.org/abs/2608.01825) | 提出PartMat，一种以单一全局隐变量表示多部件几何的材质感知3D部件分解方法，通过PartVAE在单次前向传播中解码所有材质部件，使分解结果遵循材质边界且推理成本不再随部件数量线性增长。 |
| [^403] | [Deferred Exposure of Future Trajectories for Verifiable Reasoning in Autonomous Driving VLMs](https://arxiv.org/abs/2608.01755) | 该论文发现将真实未来轨迹提前暴露给教师模型会引发轨迹锚定偏差并导致严重幻觉，因此提出延迟暴露未来轨迹的策略，使轨迹级驾驶决策可验证而无需开放式轨迹合成。 |
| [^404] | [AgenticRepair: Multi-Faceted Program Context Engineering for Agentic Vulnerability Repair](https://arxiv.org/abs/2607.29422) | AgenticRepair通过代码结构、运行时执行和提交历史三种程序上下文工程，利用多个专门LLM子智能体协作指导漏洞修复，在SEC-Bench上取得88.7%的严格oracle通过率，远超基线的48.7%。 |
| [^405] | [Between Safe Boundaries: Exploiting Temporal Consistency for Jailbreaking Text-To-Video Generation Models](https://arxiv.org/abs/2607.17279) | 该论文提出BSB框架，通过将有害意图编码为两个无害边界状态之间的时序过渡，以结构化、查询高效的方式越狱文本到视频生成模型，弥补了现有方法未利用时序一致性、查询开销大且搜索策略缺乏结构化探索的不足。 |
| [^406] | [When Do Multi-Agent Systems Help? An Information Bottleneck Perspective](https://arxiv.org/abs/2607.16133) | 本文从信息瓶颈视角揭示了多智能体系统相对单智能体系统的优势本质——在有限中继带宽下，压缩冗余上下文能提升效率但可能损失任务相关信息，这一基本权衡决定了多智能体系统何时优于单智能体系统。 |
| [^407] | [SCALECUA: Scaling Computer Use Agents with Verifiable Task Synthesis and Efficient Online RL](https://arxiv.org/abs/2607.11185) | 该论文提出ScaleCUA统一框架，通过VeriGen端到端可验证任务合成流水线（借助Docker交互与多智能体反馈生成2.4万+可验证任务）以及前沿采样等高效在线强化学习技术，突破了计算机使用智能体训练中可验证数据稀缺与在线RL效率低下的两大瓶颈。 |
| [^408] | [Failure is a Process: The Anatomy of CLI Coding Agent Trajectories](https://arxiv.org/abs/2607.09510) | 该论文首次将 CLI 编程智能体的失败视为一个动态过程而非单点事件，通过大规模分析 3,843 条执行轨迹，系统追踪了错误从产生、发展到最后被放弃纠正的完整演变过程。 |
| [^409] | [ALER-TI: Aligned Latent Embedding Retrieval for Time Series Imputation](https://arxiv.org/abs/2607.07640) | 提出检索增强框架ALER-TI，通过潜在嵌入对齐（LEA）利用历史模式补充受损的局部上下文，实现更可靠的时间序列缺失值插补。 |
| [^410] | [Black-Box Inference of LLM Architectural Properties with Restrictive API Access](https://arxiv.org/abs/2607.01313) | 本文提出NightVision攻击方法，证明即使商业API仅提供每个token的单个对数概率且禁止logit偏置，攻击者仍可推断出LLM的隐藏维度、深度和参数数量等关键架构信息。 |
| [^411] | [Diffusion-GR2: Diffusion Generative Reasoning Re-ranker](https://arxiv.org/abs/2607.01170) | 该论文提出 Diffusion-GR2，将生成式推理重排序器 GR2 转换为块扩散模型，通过转换微调与策略内蒸馏弥合结构性和分布性差距，在保持重排序准确率的同时实现长推理轨迹的并行去噪，从而大幅加速推荐重排序。 |
| [^412] | [Optimization Dynamics Imprint Semantic Specificity in Contrastive Embedding Norms](https://arxiv.org/abs/2606.30625) | 本文通过优化动力学理论框架解析性地解释了对比嵌入模型中嵌入范数与语义特异性相关的现象，并证明这些范数可作为无需重新训练的“免费”校准信号来提升检索性能。 |
| [^413] | [MotionPyramid: Decide Slowly, Track Fast with Coarse-to-Fine Humanoid Motion Tokens](https://arxiv.org/abs/2606.20705) | 提出MotionPyramid，通过在0.8秒、0.16秒和20毫秒三个时间尺度上刷新的由粗到细人形运动令牌，让上层控制器以低至79比特/秒的速率慢速决策，而底层跟踪器逐帧快速反应，从而实现高效的人形机器人运动跟踪。 |
| [^414] | [Sensorimotor World Models: Perception for Action via Inverse Dynamics](https://arxiv.org/abs/2606.20104) | 该论文提出感知运动世界模型（SMWM），利用逆动力学正则化进行端到端训练，同时解决表征坍缩问题并学习与动作对齐的表征，使世界模型聚焦于环境中可控的自由度。 |
| [^415] | [WallZero: Mastering the Game of WallGo with Strategic Analysis](https://arxiv.org/abs/2606.17847) | 本文提出基于AlphaZero的WallZero智能体，通过定制的动作与特征设计在WallGo游戏中击败职业围棋棋手，并利用其对游戏公平性和关键制胜策略进行了分析。 |
| [^416] | [Correlation Matching in Constraint-Guided Physical Search](https://arxiv.org/abs/2606.03554) | 该论文提出一个求解双臂老虎机问题的随机动力系统模型，揭示了物理约束（如逐坐标容量限制）如何决定奖励更新相关性与时间相关涨落对搜索性能的贡献，并推导出选择局部有利相关性的响应判据，证明严格守恒并非降低遗憾的必要条件。 |
| [^417] | [BenchEvolver: Frontier Task Synthesis via Solution-Centric Evolution](https://arxiv.org/abs/2606.01286) | 提出了以解法为中心的演化框架 BenchEvolver，通过演化参考解法自动将现有编程题目转化为更难、可验证的新基准任务，从而解决前沿大模型导致的基准饱和问题。 |
| [^418] | [Picid: A Modular Evaluation Infrastructure for Reproducible PHM Across Tasks and Domains](https://arxiv.org/abs/2605.28345) | Picid是一个模块化评估基础设施，将PHM（故障预测与健康管理）的评估流程形式化为显式、可执行且可复现的协议，解决了跨任务和跨领域结果难以复现与比较的问题，并通过统一接口支持故障检测、诊断与预测任务。 |
| [^419] | [Inference Time Context Sparsity: Illusion or Opportunity?](https://arxiv.org/abs/2605.24168) | 该论文提出大语言模型推理中注意力的计算与内存瓶颈是人为且不必要的约束，主张未来应采用沿上下文维度的极端但有原则的稀疏性，并以理论和实证证据论证密集注意力本质上是有损的。 |
| [^420] | [A mathematical theory of balancing relational generalization and memorization](https://arxiv.org/abs/2605.22972) | 该论文引入了“带例外的传递推理”这一新任务范式，并通过解析刻画核岭回归模型的行为，建立了关于学习系统如何在关系泛化与例外记忆之间取得平衡的数学理论。 |
| [^421] | [CR4T: Rewrite-Based Guardrails for Adolescent LLM Safety](https://arxiv.org/abs/2605.21609) | 提出了CR4T——一个与模型无关的生成后批判-重写框架，通过发展心理学导向的领域条件化重构，在保持对话连续性的前提下将青少年场景下LLM问题响应比例从21.33%降至11.55%，超越了单纯拒绝式的安全审核。 |
| [^422] | [NOVA: Fundamental Limits and Dynamics of Recursive AI-Driven Knowledge Discovery](https://arxiv.org/abs/2605.15219) | 该论文提出NOVA数学框架，将递归式AI知识发现的“生成-验证-积累-再训练”循环建模为知识空间上的自适应采样，揭示了遗忘、探索丧失和污染等失败模式，并证明将再训练锚定于持久的基础分布可防止无界失真并保持持续接触有效产物。 |
| [^423] | [Improving Reproducibility in Evaluation through Multi-Level Annotator Modeling](https://arxiv.org/abs/2605.13801) | 该论文提出了一种多层次自助法建模标注者行为的方法，以应对AI评估中因人类评分者偏见与主观差异导致的可复现性危机。 |
| [^424] | [The two clocks and the innovation window: When and how generative models learn rules](https://arxiv.org/abs/2605.10019) | 该论文揭示生成模型训练中存在两个时间尺度——“规则有效时钟”与“记忆化时钟”，并定义了两者的“创新窗口”：模型只有在该窗口内才能学到真正的规则而非记忆训练数据，且这两个时钟分别受规则复杂度、模型容量和数据规模的不同规律支配。 |
| [^425] | [VQ-SAD: Vector Quantized Structure Aware Diffusion For Molecule Generation](https://arxiv.org/abs/2605.00354) | 提出VQ-SAD方法，通过冻结的VQ-VAE将原子和键编码量化为潜在变量并在潜在空间中执行扩散，同时结合结构信息实现可学习的节点和边噪声调度，用于更紧凑、更具结构感知能力的分子生成。 |
| [^426] | [LACE: Lattice Attention for Cross-thread Exploration](https://arxiv.org/abs/2604.15529) | LACE 框架通过跨线程注意力机制让并行推理路径在推理过程中共享中间见解并相互纠错，将推理准确率提升了超过 7 个百分点。 |
| [^427] | [Beyond Importance Sampling: Rejection Policy Optimization](https://arxiv.org/abs/2604.14895) | 提出拒绝策略优化（RPO），用有界可微的sigmoid接受门控替代重要性比率加权，通过其诱导的有效梯度权重 $w(r)=r\,g'(r)$ 平滑抑制极端比率样本的梯度贡献，从而在理论上保证梯度偏差有限且梯度估计二阶矩有界。 |
| [^428] | [HintMR: Eliciting Stronger Mathematical Reasoning in Small Language Models](https://arxiv.org/abs/2604.12229) | 该论文提出了提示辅助推理框架HintMR，通过在每个推理步骤提供上下文感知的局部提示（而非完整答案）来引导小语言模型进行数学推理，并进一步提出基于token级香农熵不确定性估计的自适应版本AdaHintMR，按需调用提示以提升效率。 |
| [^429] | [Beyond Static Sandboxing: Learned Capability Governance for Autonomous AI Agents](https://arxiv.org/abs/2604.11839) | 本文提出Aethelgard四层自适应治理框架，通过学习式策略为自主AI代理强制执行最小权限原则，解决了代理默认被授予15倍冗余工具能力的能力过度配置问题。 |
| [^430] | [A Diffusion-Contrastive Graph Neural Network with Virtual Nodes for Wind Nowcasting in Unmonitored Locations](https://arxiv.org/abs/2604.10328) | 该论文在扩散-对比图神经网络中引入“虚拟节点”，构建深度自监督框架，无需部署新传感器即可实现对无观测站地区的风速临近预报，并在荷兰数据上显著降低了预报误差。 |
| [^431] | [Gym-Anything: Turn Any Software into an Agent Environment](https://arxiv.org/abs/2604.06126) | Gym-Anything 提出多智能体框架，通过编码智能体自动配置软件并生成安装证据、审计智能体依据质量清单独立验证，从而将任意软件自动转化为计算机使用智能体的交互环境，并已应用于覆盖广泛职业的 200 个软件应用。 |
| [^432] | [BAAI Cardiac Agent: An intelligent multimodal agent for automated reasoning and diagnosis of cardiovascular diseases from cardiac magnetic resonance imaging](https://arxiv.org/abs/2604.04078) | 该研究开发了BAAI心脏智能体，通过结合序列特异性专家模型、指南验证与自适应图像审查，实现了从心脏磁共振成像自动推理和诊断心血管疾病，在多中心评估中展现出优异的筛查性能（内部AUC达0.938-0.980）和射血分数测量准确性，且其生成的自适应报告获得不同资历放射科医生的广泛偏好。 |
| [^433] | [RDFace: A Benchmark Dataset for Rare Disease Facial Image Analysis under Extreme Data Scarcity and Phenotype-Aware Synthetic Generation](https://arxiv.org/abs/2604.03454) | RDFace是一个包含456张儿童面部图像、涵盖103种罕见遗传病的伦理合规基准数据集，旨在极端数据稀缺条件下推动数据高效的罕见病诊断AI模型开发与评估，并结合DreamBooth和FastGAN探索表型感知的合成数据增强。 |
| [^434] | [V-Reflection: Transforming MLLMs from Passive Observers to Active Interrogators](https://arxiv.org/abs/2604.03307) | 提出V-Reflection“先思考后观察”视觉反思框架，将隐藏状态作为动态探针主动查询视觉特征空间，使多模态大语言模型从被动观察者转变为主动探询者，从而解决其过度依赖语言先验、视觉感知低保真的细粒度任务局限。 |
| [^435] | [Compression is all you need: Modeling Mathematics](https://arxiv.org/abs/2603.20396) | 该论文提出用幺半群与宏压缩来刻画人类数学的本质——人类数学区别于形式数学的关键在于其可通过层次嵌套的定义和定理实现指数级压缩，并在 Lean 4 的 Mathlib 库上对这一压缩模型进行了实证检验。 |
| [^436] | [How Do Latent Reasoning Methods Perform Under Weak and Strong Supervision?](https://arxiv.org/abs/2602.22441) | 本文对潜在推理方法进行了全面分析，揭示了其普遍存在的捷径行为（即不依赖潜在推理也能获得高准确率），并检验了潜在推理支持潜在空间中类BFS式探索的假设。 |
| [^437] | [Accelerating Large-Scale Dataset Distillation via Exploration-Exploitation Optimization](https://arxiv.org/abs/2602.15277) | 提出探索-利用蒸馏方法E²D，通过谱初始化与两阶段定向优化消除冗余初始化和低信号区域的均匀优化，从而加速大规模数据集蒸馏并缓解效率-精度权衡。 |
| [^438] | [Semantics-Aware Generative Latent Data Augmentation for Zero-shot Speech Emotion Recognition](https://arxiv.org/abs/2602.02841) | 提出了一种语义感知的生成式潜空间数据增强框架GeLDA，利用条件扩散模型在语音基础模型的低维潜空间中合成高质量样本，并借助捕捉情感类别与语言间语义关系的特征向量，解决低资源语言下的数据稀缺问题，实现零样本语音情感识别。 |
| [^439] | [Revising the NIST Taxonomy of Defenses Against Prompt Injection and Jailbreaking: A Systematic Review](https://arxiv.org/abs/2601.22240) | 该论文对86项提示注入缓解策略研究进行了系统性文献综述，并在NIST对抗性机器学习报告的分类法基础上进行扩展与修订，纳入了此前未被记录的防御研究。 |
| [^440] | [Decentralized Autoregressive Generation](https://arxiv.org/abs/2601.03184) | 本文首次建立了去中心化与中心化自回归生成训练目标的理论等价性，通过将离散流匹配扩展到离散时间并证明全局速度可分解为独立专家速度，同时实验验证了去中心化训练在多模态任务中可与中心化架构性能相当。 |
| [^441] | [How Large Language Models Misrepresent American Climate Opinions](https://arxiv.org/abs/2512.23889) | 研究发现大语言模型在模拟美国气候民意时系统性地压缩观点多样性，将预测拉向人口均值并套用刻板的性别假设，在种族与性别交叉维度上尤其失真。 |
| [^442] | [ML Compass: Navigating Capability, Cost, and Compliance Trade-offs in AI Model Deployment](https://arxiv.org/abs/2512.23487) | 提出ML Compass约束优化框架，量化了基准能力排名与实际部署价值之间的“能力-部署鸿沟”（医疗场景中基准最优模型每万次查询少产生1,459条符合医生评估标准的回复），并在成本、预算与合规约束下将模型能力映射到特定情境的部署价值。 |
| [^443] | [DT-PBO: an Interpretable Tree-based Surrogate Model for Preferential Bayesian Optimization](https://arxiv.org/abs/2512.14263) | 本文提出DT-PBO，一种通过新颖分裂启发式方法从成对比较数据构建可解释浅层决策树并利用拉普拉斯近似估计偏好不确定性的代理模型，在保持可解释性的同时实现了与高斯过程方法相当的收敛性能。 |
| [^444] | [WebOperator: Action-Aware Tree Search for Autonomous Agents in Web Environment](https://arxiv.org/abs/2512.12692) | 该论文提出WebOperator，一个面向Web环境的动作感知树搜索框架，通过经验证的回溯与策略性探索机制，解决了网页部分可观察性和动作不可逆性这两大挑战，使基于LLM的智能体能够系统性地纠正错误并探索替代路径。 |
| [^445] | [TAMAS: Benchmarking Adversarial Risks in Multi-Agent LLM Systems](https://arxiv.org/abs/2511.05269) | 该论文提出了首个针对多智能体LLM系统安全性的基准测试TAMAS，通过涵盖六种攻击类型和211个工具的300个对抗性实例来评估多智能体系统的鲁棒性与安全性，填补了现有基准仅关注单智能体场景的空白。 |
| [^446] | [PORTool: Importance-Aware Policy Optimization with Rewarded Tree for Multi-Tool-Integrated Reasoning](https://arxiv.org/abs/2510.26020) | PORTool通过构建轨迹在分叉前共享前缀的带奖励采样树，并利用以正确性为主导的信号在步骤级别估计重要性，从而在结果级监督下解决信用分配模糊问题，强化大语言模型智能体的多工具集成推理能力。 |
| [^447] | [Trustworthy Retrosynthesis: Eliminating Hallucinations with a Diverse Ensemble of Reaction Scorers](https://arxiv.org/abs/2510.10645) | RetroTrim通过融合基于机器学习模型和化学数据库的多样化反应评分策略，成功过滤逆合成中的幻觉反应，是唯一能过滤幻觉的方法，同时产生最多数量的高质量合成路径。 |
| [^448] | [Reinforce-Ada: An Adaptive Sampling Framework under Non-linear RL Objectives](https://arxiv.org/abs/2510.04996) | 该论文发现大语言模型强化学习中的信号坍塌源于均匀采样不足的统计问题而非模型固有限制，并提出自适应采样框架Reinforce-Ada，基于一族非线性RL目标按提示通过率动态分配采样预算，从而恢复有效梯度信号并持续提升数学推理性能。 |
| [^449] | [Transferring Vision-Language-Action Models to Industry Applications: Architectures, Performance, and Challenges](https://arxiv.org/abs/2509.23121) | 本文从工业部署视角评估了现有最先进的视觉-语言-动作（VLA）模型，发现其经微调后虽能完成简单抓取任务，但在复杂工业环境、多样化物体类别和高精度放置任务中性能仍存在明显差距，并从数据采集与模型架构两方面分析了其局限。 |
| [^450] | [BiFlowGNN: Amortized Inverse Reasoning for Dissipative Fluid Dynamics](https://arxiv.org/abs/2509.22207) | BiFlowGNN 提出了一种共享参数的双向图神经网络模拟器，通过摊销式逆向推理，为耗散流体动力学的目标状态高效生成物理上合理的前驱状态，从而避免了病态的时间反演与高成本的逐状态优化。 |
| [^451] | [Rapid generative design of task-tailored manipulators](https://arxiv.org/abs/2509.13077) | 该论文提出了一种基于完全可微分框架和逆运动学学习的快速生成式设计方法，能够针对特定环境自动设计与优化任务定制的机械臂形态。 |
| [^452] | [A Dataset-Centric Survey of Video Understanding: Benchmark Characteristics, Architectural Evolution, and Future Directions](https://arxiv.org/abs/2509.09151) | 该论文提出了一种以数据集为中心的视频理解综述视角，系统分析了基准数据集的结构特性（如运动复杂性、时间跨度、组合结构等）与学习需求、表征偏差及模型架构演化之间的关联。 |
| [^453] | [Infant Cry Detection In Noisy Environment Using Blueprint Separable Convolutions and Time-Frequency Recurrent Neural Network](https://arxiv.org/abs/2508.19308) | 该论文提出了一种基于蓝图可分离卷积和时频循环神经网络的轻量级鲁棒婴儿哭声检测方法，通过多尺度架构结合空间与通道注意力机制实现自适应去噪，在多种信噪比条件下的准确率、F1分数和计算复杂度方面均优于现有先进方法。 |
| [^454] | [Statistical Mechanics of Short Trajectories in Elementary Cellular Automata: Backwards from Attractors and Forwards from Random Initializations](https://arxiv.org/abs/2508.09768) | 该论文提出基于转移矩阵方法的框架，首次实现了在空间热力学极限下对一维元胞自动机短轨迹统计量的精确计算，既能从吸引子反向计数初始构型数量，也能从随机初始状态前向推导熵率、时空相关性等精确信息论观测量。 |
| [^455] | [Projected Compression: Trainable Projection for Efficient Transformer Compression](https://arxiv.org/abs/2506.22255) | 提出了一种名为投影压缩（PC）的模型压缩技术，它将压缩权重参数化为冻结预训练权重矩阵的可训练投影加上可训练直接项，在保持相同可达压缩权重空间的同时诱导出更优的优化几何结构，从而在不同模型规模和压缩比下均超越了现有基线方法。 |
| [^456] | [The Automated but Risky Game: Modeling and Benchmarking LLM-Based Agent-to-Agent Negotiations and Transactions in Consumer Markets](https://arxiv.org/abs/2506.00073) | 该论文构建了一个实验框架，对消费市场中基于大语言模型的代理间自动谈判与交易进行建模和基准测试，发现不同AI代理为用户争取的交易结果存在显著不平衡，且LLM的行为异常可能给消费者和商家双方带来经济损失。 |
| [^457] | [Self-Healing Software Systems: Lessons from Nature, Powered by AI](https://arxiv.org/abs/2504.20093) | 该论文提出了一种受生物自愈机制启发的AI驱动自愈软件框架，将可观测性工具作为感官输入、AI模型作为认知核心、自愈代理执行针对性的代码与测试修复，以减少停机时间、加速调试并增强软件弹性。 |
| [^458] | [Intervention-Induced Distributional Responses for Open-World AI-Generated Image Detection](https://arxiv.org/abs/2502.10803) | 提出干预诱导分布响应（IDR）方法，通过利用已知生成器对图像施加干预，使真实图像与未见伪图像呈现出可区分的跨状态联合分布响应，从而实现对未知生成模型所产生AI图像的开放世界检测。 |
| [^459] | [A Study in Dataset Distillation for Image Super-Resolution](https://arxiv.org/abs/2502.03656) | 本文首次系统性地研究了面向图像超分辨率的数据集蒸馏，证明仅占原始数据8.88%大小的蒸馏数据集即可训练出重建保真度几乎与完整数据集训练相同的超分辨率模型。 |
| [^460] | [Multi-Label Scene Classification in Remote Sensing Benefits from Image Super-Resolution](https://arxiv.org/abs/2501.06720) | 本研究证明将图像超分辨率作为预处理步骤可以显著提升遥感卫星图像多标签场景分类的性能，在多种超分辨率模型和CNN架构上均有效。 |
| [^461] | [Distill the Best, Ignore the Rest: Improving Dataset Distillation with Loss-Value-Based Pruning](https://arxiv.org/abs/2411.12115) | 该论文提出“先剪枝后蒸馏”框架，通过基于损失值的采样在蒸馏前剪除80%的数据，构建代表性核心集，使蒸馏准确率提升高达5.2个百分点，并增强了对未见架构的泛化能力。 |
| [^462] | [Just Leaf It: Accelerating Diffusion Classifiers with Hierarchical Class Pruning](https://arxiv.org/abs/2411.12073) | 提出层次化扩散分类器（HDC），通过剪除无关高层类别、仅在相关子树内细化预测，将扩散分类器推理速度提升高达60%，同时保持甚至提升分类准确率。 |
| [^463] | [When 512x512 Is Not Enough: Local Degradation-Aware Multi-Diffusion for Extreme Image Super-Resolution](https://arxiv.org/abs/2411.12072) | 该方法通过MultiDiffusion与局部退化感知提示提取，无需任何额外训练即可突破T2I扩散模型512x512的分辨率限制，生成2K、4K甚至8K的超高清图像，实现极端图像超分辨率。 |
| [^464] | [A Low-Resolution Image is Worth 1x1 Words: Enabling Fine Image Super-Resolution with Transformers and TaylorShift](https://arxiv.org/abs/2411.10231) | 提出即插即用框架TaylorIR，通过1x1图像块嵌入和基于泰勒级数的近线性复杂度注意力机制TaylorShift，在多个超分辨率基准上达到最先进性能，同时将内存消耗降低多达60%。 |
| [^465] | [A Survey on Multimodal Benchmarks: In the Era of Large AI Models](https://arxiv.org/abs/2409.18142) | 本文系统综述了2024至2026年间发表的358个多模态基准测试，将其归纳为理解、推理、生成、可信性与安全性及应用五大核心评估支柱，以应对多模态大语言模型评估范式的根本性转变。 |
| [^466] | [Webcam-based Pupil Diameter Prediction Benefits from Upscaling](https://arxiv.org/abs/2408.10397) | 本研究通过比较多种上采样方法发现，上采样技术能够持续提升基于网络摄像头的瞳孔直径预测模型的准确性，为瞳孔测量中选择合适的上采样技术提供了重要指导。 |
| [^467] | [PupilSense: A Novel Application for Webcam-Based Pupil Diameter Estimation](https://arxiv.org/abs/2407.11204) | 本文开发了PupilSense应用，仅利用普通网络摄像头即可实现瞳孔直径估计，摆脱了对昂贵专业设备的依赖，并发布了相应的开源数据集，极大提升了瞳孔测量在日常生活场景中的可及性。 |
| [^468] | [Federated Learning for Blind Image Super-Resolution](https://arxiv.org/abs/2404.17670) | 本文提出将图像超分辨率与联邦学习相融合，在保护用户隐私的前提下直接从用户设备学习真实世界的图像退化并实现多设备分布式优化，同时设计了联邦超分辨率新基准用于评估相关方法。 |
| [^469] | [A Study in Dataset Pruning for Image Super-Resolution](https://arxiv.org/abs/2403.17083) | 本研究针对图像超分辨率中数据集训练资源需求大的问题，提出了一种数据集修剪的解决方案，通过基于损失值的选择，将训练集缩减至原始数据集的50%，取得了令人满意的结果。 |
| [^470] | [DWA: Differential Wavelet Amplifier for Image Super-Resolution](https://arxiv.org/abs/2307.04593) | 差分小波放大器（DWA）为基于小波的图像超分辨率引入了新的模块，通过利用两个卷积滤波器的差异改进了特征提取，强调了局部对比度并抑制了常见噪声，从而在经典超分辨率任务中取得了明显的改进。 |
| [^471] | [Demystification of Few-shot and One-shot Learning](https://arxiv.org/abs/2104.12174) | 该论文为少样本学习和单样本学习建立了基于高维空间内在特性的数学理论基础，并揭示了此类学习方案可能成功的条件。 |
| [^472] | [A Survey on Temporal Knowledge Graph Completion: Taxonomy, Progress, and Prospects.](http://arxiv.org/abs/2308.02457) | 这篇论文是关于时态知识图补全的综述，主要介绍了该领域的分类、进展和前景展望。由于新知识的不断涌现、提取结构化信息的算法不足以及源数据集中信息的缺失，时态知识图往往不完整。因此，时态知识图补全任务越来越受关注，旨在基于可用信息预测缺失项。 |
| [^473] | [One Objective to Rule Them All: A Maximization Objective Fusing Estimation and Planning for Exploration.](http://arxiv.org/abs/2305.18258) | 提出一种在线强化学习方法Maximize to Explore (MEX)，只需优化一个无约束的目标函数，自动平衡探索和利用，实现次线性遗憾。 |
| [^474] | [Trilevel and Multilevel Optimization using Monotone Operator Theory.](http://arxiv.org/abs/2105.09407) | 该论文提出了一个基于不动点理论的自然一阶算法，用于解决通用的多层优化问题，并分析了其在不同参数区间下的收敛性和收敛速度。 |

# 详细

[^1]: AmphionLive：一个开源的全双工语音交互智能体

    AmphionLive: An Open-Source Full-Duplex Voice Interaction Agent

    [https://arxiv.org/abs/2612.13684](https://arxiv.org/abs/2612.13684)

    AmphionLive是一个开源全双工语音交互智能体，通过快速语音前端与异步后端LLM智能体的结合实现每80毫秒一次的轮次与打断决策，并发布了首个支持异步委托交互模型的公开语料库EmiliaDuplex（5.58万小时多语言双通道对话）。

    

    我们推出了AmphionLive，一个开源的全双工语音交互智能体，并发布了相关的数据、模型和实时智能体框架。遵循交互模型范式，AmphionLive将一个快速、始终在线的语音前端与异步的后端LLM智能体相结合，在处理直接对话和工具调用的同时，让用户能够听到任务进度、随时打断或引导正在进行的任务。我们的数据和模型能够处理交错的语音以及键入或粘贴的文本，包括代码、精确的标识符以及通话过程中的即时修正。EmiliaDuplex提供了5.58万小时生成的多语言双通道对话数据。据我们所知，这是首个面向具备异步委托能力的交互模型的公开语料库。我们的AmphionLive-1.0套件（1.7B、4B和9B）通过轻量级的单节点LoRA训练，将公开的文本LLM适配为一个Thinker-Talker前端，每80毫秒做出轮次转换和插话决策，使说话、工具调用和监听能够同时运行。

    arXiv:2612.13684v1 Announce Type: cross  Abstract: We introduce AmphionLive, an open-source full-duplex voice interaction agent, releasing the data, models, and a live agent harness. Following the interaction model paradigm, AmphionLive pairs a fast, always-on spoken frontend with an asynchronous backend LLM agent, handling direct conversation and tool calls while letting users hear progress, interrupt, or steer ongoing tasks. Our data and models handle interleaved speech and typed or pasted text, including code, exact identifiers, and mid-call corrections. EmiliaDuplex provides 55.8k generated hours of multilingual two-channel dialogue. To our knowledge, it is the first public corpus for interaction models with asynchronous delegation. Our AmphionLive-1.0 suite (1.7B, 4B, and 9B) adapts public text LLMs via lightweight single-node LoRA training into a Thinker-Talker frontend that makes turn-taking and barge-in decisions every 80 ms, letting speaking, tool calling, and listening run co
    
[^2]: Program2Video：视觉程序作为可控视频生成的统一词汇

    Program2Video: Visual Programs as a Unified Vocabulary for Controllable Video Generation

    [https://arxiv.org/abs/2612.13678](https://arxiv.org/abs/2612.13678)

    提出Program2Video框架，将用领域特定语言编写的紧凑视觉程序作为统一词汇表来控制视频生成，实现身份、位置、运动、时间、堆叠顺序和相机运动等多因素的精准时空控制，程序可编译为可在生成前预览和编辑的控制视频。

    

    精准的时空控制对于创意视频生成至关重要，然而文本和图像提示词在布局、运动和时间方面的指定程度严重不足。更密集的控制方式（如随时间变化的点轨迹或3D代理）在多个对象同时移动时难以进行可预测的编写和编辑。我们认为，一种控制表示应当：(i) 在统一的控制空间中编码多种因素（如身份、位置、运动、时间、堆叠顺序和相机运动），从而可用于监督视频生成器；(ii) 便于用户和LLM智能体进行可预测的编写和修改。我们提出了Program2Video，它通过用我们设计的领域特定语言（DSL）编写的紧凑视觉程序来控制视频，并由编译器从中计算运动。编译后的程序被光栅化为控制视频，可在调用视频模型之前进行预览和编辑。异构控制被编译为一个共享的词汇表……

    arXiv:2612.13678v1 Announce Type: cross  Abstract: Precise spatiotemporal control is essential for creative video generation, yet text and image prompts leave layout, motion, and timing largely underspecified. Denser controls such as point tracks or 3D proxies over time are hard to author and edit predictably when several objects move together. We argue that a control representation should (i) encode multiple factors (such as identity, location, motion, timing, stacking order, and camera movement) in a unified control space that can be used to supervise a video generator, and (ii) be easy for users and LLM agents to author and revise predictably. We introduce Program2Video, which controls video with compact visual programs written in our domain-specific language (DSL), from which a compiler computes the motion. The compiled program is rasterized into a control video that can be previewed and edited before a video model is invoked. Heterogeneous controls compile into one shared vocabula
    
[^3]: OSCP：用于智能体强化学习的有序状态变化预测

    OSCP: Ordered State-Change Prediction for Reinforcement Learning of Agents

    [https://arxiv.org/abs/2612.13675](https://arxiv.org/abs/2612.13675)

    OSCP提出了一种辅助预测方法，通过从成功轨迹中提取按时间排序的任务相关状态变化作为多步预测目标，使基础模型智能体在有限环境交互下获得更丰富的监督信号，从而提升强化学习效果。

    

    随着基于基础模型构建的智能体开始承担复杂的交互任务，如何从有限的环境交互次数中获得更多监督信息，对于此类智能体的强化学习（RL）变得至关重要。现有的辅助环境预测方法通常训练智能体重构下一条文本观测，因此其预测目标带有冗余反馈，且仅覆盖长时程任务中的一次状态转移。我们提出了OSCP（有序状态变化预测，Ordered State-Change Prediction），一种面向基础模型智能体强化学习的辅助预测方法。在每次策略更新迭代中，OSCP复用当前策略所收集的轨迹数据，从成功轨迹中提取与任务相关的状态变化，并按时间顺序对其进行排列，从而形成辅助预测目标。在多个交互步骤上，交互历史与预测指令共同构成辅助查询，而从该步骤直至任务成功终止的有序状态变化则作为预测目标。

    arXiv:2612.13675v1 Announce Type: new  Abstract: As agents built on foundation models take on complex interactive tasks, getting more supervision out of a limited number of environment interactions has become important for reinforcement learning (RL) of such agents. Auxiliary environment-prediction methods often train the agent to reconstruct the next textual observation, so their targets carry redundant feedback and cover only one transition of a long-horizon task. We propose OSCP (Ordered State-Change Prediction), an auxiliary prediction method for RL of foundation model agents. In each policy update iteration, OSCP reuses the rollouts collected by the current policy, extracts task-relevant state changes from successful trajectories, and orders them in time to form auxiliary prediction targets. At multiple interaction steps, the interaction history and a prediction instruction form an auxiliary query, and the ordered state changes from that step until successful task termination serv
    
[^4]: 测量AI智能体如何说服与谈判：基于结果锚定的战略对话过程评估

    Measuring How AI Agents Persuade and Negotiate: Outcome-Grounded Process Evaluation of Strategic Dialogue

    [https://arxiv.org/abs/2612.13673](https://arxiv.org/abs/2612.13673)

    本文提出一种“结果锚定”的过程评估方法，用基于理论的评分标准让LLM评判者对AI智能体的说服与谈判对话进行回复级和轨迹级打分，并验证这些评分能在交互各阶段预测最终决策——在谈判任务中最后阶段将预测误差降低39.3%。

    

    AI系统越来越多地在人们的决策中扮演社会行为者的角色：它们进行说服、参与谈判，并代表个人采取行动。衡量这样一个系统对决策的影响，是研究它究竟是在支持个人能动性还是在利用个人的前提。大语言模型（LLM）评判者可以对这类行为进行评分，但作为其标准验证方式的“与人类评分者的一致性”只能说明评判者像评分者那样打分，并不能说明它所评分的内容与实际结果相对应。我们探究仅凭记录下来的结果能对这类评判者确立什么，并采用一个简单的测试：给定一个基于理论的评分标准，LLM评判者在回复层面和轨迹层面的评分能否在交互的各个阶段预测最终决策？在谈判任务中，在强推理评判者条件下，我们的评分标准在交互的最后四分之一阶段将留存集上的预测误差降低了39.3%。而一个通用的自然语言生成质量评分标准（摘要在此处截断）……

    arXiv:2612.13673v1 Announce Type: cross  Abstract: AI systems increasingly act as social actors in people's decisions: they persuade, negotiate, and take actions on a person's behalf. Measuring how such a system bears on a decision is a precondition for studying whether it supports a person's agency or exploits them. Large language model (LLM) judges can score the behavior, but agreement with human raters, their standard validation, shows that the judge scores as a rater would, not that what it scores corresponds to the actual outcome. We ask what recorded outcomes alone can establish about such a judge, using one simple test: given a theory-grounded rubric, do an LLM judge's reply-level and trajectory-level scores predict the final decision, at each stage of the interaction? In negotiation, under a strong reasoning judge, our rubric's scores cut held-out prediction error by 39.3% in the final quartile of the interaction. A generic natural-language-generation quality rubric, scored by 
    
[^5]: 推理时控制机器人行为：视觉语言动作模型中基于权重的SAE转向方法

    Controlling Robot Behavior at Inference Time: Weights-based SAE Steering in Vision Language Action Models

    [https://arxiv.org/abs/2612.13645](https://arxiv.org/abs/2612.13645)

    该论文提出一种基于稀疏自编码器（SAE）的权重空间转向方法，可在推理时直接操纵视觉语言动作模型的权重向量来精确控制机器人行为，无需额外训练数据即可提升长时程任务的成功率并缩短执行时间。

    

    视觉语言动作模型将多模态输入映射为机器人动作，然而尽管其失败的后果会直接作用于物理世界，其可解释性却仍然严重不足（与LLM和VLM领域形成鲜明对比）。此外，机器人数据的稀缺也限制了传统可解释性方法的应用。我们通过推理时转向来解决这两个挑战。我们应用了一种基于稀疏自编码器（SAE）的转向方法，该方法直接作用于权重向量而非激活值，解耦多义特征，从而在无需额外训练数据的情况下精确放大目标概念。我们使用OpenVLA-Libero10在长时程任务上，首先对基于提示词的转向方法和已有的权重空间转向基线进行了基准测试。我们提出的基于SAE的转向方法在LIBERO-10上针对“快速”这一概念，将执行时间缩短了0.5-1.42秒，并在特定转向强度下提高了任务成功率。我们的工作确立了基于SAE的权重空间转向方法的有效性。

    arXiv:2612.13645v1 Announce Type: new  Abstract: Vision Language Action (VLA) models map multimodal inputs to robot actions, yet their interpretability remains critically underexplored (unlike in LLMs and VLMs) despite the direct physical consequences of failures. Furthermore, the scarcity of robotics data constrains conventional interpretability methods. We address both challenges via inference-time steering. We apply a Sparse Autoencoder (SAE) based steering method that operates directly on weight vectors rather than activations, disentangling polysemantic features to precisely amplify target concepts without additional training data. Using OpenVLA-Libero10 on long-horizon tasks, we first benchmark prompt based and prior weight space steering baselines. Our proposed SAE based steering reduces execution time by 0.5-1.42 seconds and improves task success at certain steering strengths on LIBERO-10 for the concept "fast". Our work establishes the effectiveness of SAE-based weight-space s
    
[^6]: FORGE-Bench：面向工厂的工业视频生成推理与生成评估基准

    FORGE-Bench: Factory-Oriented Reasoning and Generation Evaluation for Industrial Video Generation

    [https://arxiv.org/abs/2612.13637](https://arxiv.org/abs/2612.13637)

    提出FORGE-Bench基准，首次从工业功能保真度角度评估视频生成模型，涵盖五个工业领域和六个互补评估维度，并包含500个文本-图像对及十个模型的评估。

    

    文本-图像到视频（TI2V）生成的最新进展已经将不真实的输出转变为视觉上令人信服的视频。现有基准主要评估视觉质量、时间一致性和物理合理性。然而，工业任务保真度、结构完整性和操作合规性仍未被当前基准充分评估。为填补这一空白，我们提出了FORGE-Bench，一个用于评估视频生成模型工业功能保真度的基准。FORGE-Bench涵盖五个工业领域，并评估六个互补维度：工业逻辑与事实对齐、几何完整性、物理合理性、时间一致性、参考与运动保真度以及应用实用性。它包含500个精心构建的文本-图像对，并在相同任务上评估了十个视频生成模型。我们的评估采用基于证据的、针对特定维度的分数上限来处理检测到的故障。

    arXiv:2612.13637v1 Announce Type: cross  Abstract: Recent advances in text-image-to-video (TI2V) generation have transformed unrealistic outputs into visually convincing videos. Existing benchmarks primarily assess visual quality, temporal consistency, and physical plausibility. However, industrial task fidelity, structural integrity, and operational compliance remain under-evaluated by current benchmarks. To bridge this gap, we introduce FORGE-Bench, a benchmark for evaluating the industrial functional fidelity of video generation models. FORGE-Bench spans five industrial domains and evaluates six complementary dimensions: industrial logic and fact alignment, geometric integrity, physical plausibility, temporal consistency, reference and motion fidelity, and application usefulness. It comprises 500 carefully constructed text-image pairs and evaluates ten video generation models on the same tasks. Our evaluation uses evidence-grounded, axis-specific score caps for detected failures and
    
[^7]: 流匹配的噪声调度调优

    Noise Schedule Tuning for Flow Matching

    [https://arxiv.org/abs/2612.13634](https://arxiv.org/abs/2612.13634)

    该论文研究了流匹配中一种新兴的“训练与调优”方法，即先在不指定特定噪声调度的情况下训练模型，再利用调优数据为训练好的模型选择合适的噪声调度，从而提升生成性能。

    

    流匹配是人工智能中生成建模的一个主要框架，其目标是从与训练数据相同的分布中生成新的数据样本。从高层次来看，流匹配通过常微分方程（ODE）将高斯分布变换为数据分布来生成数据。一个关键的设计选择是噪声调度，它规定了这一变换的路径，并对性能有显著影响。尽管近来关于噪声调度如何影响ODE数值求解器所产生误差的研究日益增多，但人们对其与训练之间相互作用的理解却少得多。在本文中，我们研究了一种新兴的流匹配训练方法，我们称之为“训练与调优”。在这种方法下，人们首先在不指定特定噪声调度的情况下训练模型，然后使用单独的调优数据来选择使训练后模型表现良好的调度。

    arXiv:2612.13634v1 Announce Type: cross  Abstract: Flow matching is a major framework for generative modeling in AI, where the goal is to generate new data samples from the same distribution as training data. At a high level, flow matching generates data by transforming a Gaussian distribution into the data distribution through an ordinary differential equation (ODE). A key design choice is the noise schedule, which specifies the path of this transformation, and has a significant effect on performance. While there has been a growing body of work recently on how the noise schedule affects the error incurred by the numerical solver of the ODE, much less is understood about its interaction with training.   In this paper, we study an emerging training approach for flow matching that we call train and tune. Under this approach, one first trains a model without committing to a particular noise schedule, and then uses separate tuning data to select a schedule on which the trained model perfor
    
[^8]: 从不可信用户中进行安全的部署时学习

    Safe Deployment-Time Learning from Untrusted Users

    [https://arxiv.org/abs/2612.13633](https://arxiv.org/abs/2612.13633)

    SafeDTL 让智能体依据自身的视觉证据来把关用户标签与 LLM 的同义词判定，从而抵御针对部署时学习（DTL）流水线的两类标签投毒攻击。

    

    部署后继续学习的智能体必须从用户那里获取新类别的标签。一种实用的流水线（我们称之为 DTL）会将每个标签与视觉-语言模型（VLM）以及智能体自身的分类器进行核对，并询问大型语言模型（LLM）某个新词是否为已知词的同义词。然而这些检查机制开启了两种攻击渠道：先为新类别命名并操纵 LLM 的攻击者，可以在不产生错误标签的情况下使新类别被并入某个现有类别，从而错误命名该类别高达 89.1% 的测试图像；而只展示 VLM 在错误名称下所接受图像的攻击者，则几乎能让所有错误标签都被学习。我们提出了 SafeDTL，由智能体自身的视觉证据来做出决定：在学习器“同意”之前，标签不能并入已知类别；LLM 给出的同义词判定仅作为一个提议，保持悬置，直到两个名称下的图像看起来相似为止；被反复驳斥的说法将被移除。即使完整提供多条攻击字符串中最有效的一条，真实的 LLM（GPT-5.6 Terra）也表现得与我们构造的最坏（对抗性）模型一样容易被操纵。

    arXiv:2612.13633v1 Announce Type: cross  Abstract: An agent learning after deployment must get labels for novel classes from users. A practical pipeline, which we call DTL, checks each label against a vision-language model (VLM) and the agent's classifier, and asks a large language model (LLM) whether a new word is a synonym of a known one. These checks open two attack channels. An adversary who names a new class first and steers the LLM gets it absorbed by an existing one without a wrong label, misnaming up to 89.1% of its test images. One that shows only images the VLM accepts under a wrong name gets almost all false labels learned. We propose SafeDTL, where the agent's visual evidence decides: the learner consents before a label joins a known class, an LLM synonym verdict stays a proposal until images under both names look alike, and repeatedly refuted claims are removed. Given the best of several attacker strings in full, a real LLM (GPT-5.6 Terra) proves as steerable as our worst 
    
[^9]: 并非所有错误都是终局：将扩散语言模型的幻觉缓解建模为轨迹搜索

    Not All Errors Are Final: Hallucination Mitigation as Trajectory Search in Diffusion Language Models

    [https://arxiv.org/abs/2612.13589](https://arxiv.org/abs/2612.13589)

    该论文提出ReTrace框架，将扩散语言模型的幻觉缓解形式化为选择性轨迹搜索问题，利用先前轨迹的后期检测证据来指导后续运行的早期纠正干预，在无需标准答案的情况下恢复被默认判定为错误的潜在可达的正确答案。

    

    扩散大语言模型（dLLMs）通过迭代去噪生成答案，其中某条轨迹上的错误答案并不必然排除另一条轨迹上出现正确答案的可能性。对Dream模型的短语级可达性分析表明，在候选深度为20时，SimpleQA数据集上15.04%的默认错误中参考答案仍处于潜在可达状态。然而，我们观察到一种时间不对称性：事实性错误在去噪后期更容易被检测，但此时纠正性干预的效果已经减弱。受这些发现的启发，我们将幻觉缓解形式化为一个选择性轨迹搜索问题，并提出了ReTrace框架，该框架利用先前轨迹的后期证据来指导后续运行中的早期干预。ReTrace无需访问标准答案即可重新评估备选轨迹，并使用Learn Then Test（LTT）在检测风险约束下选择搜索策略。

    arXiv:2612.13589v1 Announce Type: cross  Abstract: Diffusion large language models (dLLMs) generate answers through iterative denoising, where an incorrect answer along one trajectory does not necessarily preclude a correct answer along another. A phrase-level reachability analysis on Dream shows that the reference answer remains latently reachable for 15.04\% of default errors on SimpleQA at a candidate depth of 20. However, we observe a temporal asymmetry: factual errors are easier to detect late in denoising, when corrective interventions have already become less effective.   Motivated by these findings, we formulate hallucination mitigation as a selective trajectory search problem and introduce ReTrace, a framework that uses late-stage evidence from previous trajectories to guide early interventions in subsequent runs. ReTrace reassesses alternative trajectories without access to gold answers and uses Learn Then Test (LTT) to select search policies under constraints on detection mi
    
[^10]: 面向专业工作的无参考基于技能的自我进化

    Reference-Free Skill-Based Self-Evolution for Professional Work

    [https://arxiv.org/abs/2612.13587](https://arxiv.org/abs/2612.13587)

    本文提出完全无需外部验证器的 SkillOpt-GDP 流水线，利用 LLM 自我评判轨迹、生成并验证技能，使智能体在定性且难以验证的专业任务中实现自我进化，在 GDPval 上最高提升 5.0 分并可迁移至未见任务。

    

    基于技能的自我进化为智能体从自身经验中学习提供了一种有前景的方法，但现有方法在很大程度上依赖外部验证器来识别成功与失败的轨迹。这一假设在许多现实世界的专业任务中并不成立，因为这些任务的成功是定性的、隐含的且难以验证。本文研究了技能进化能否在这种不可验证的设置下取得成功。我们将 SkillOpt 改造为 SkillOpt-GDP，这是一个完全无参考的流水线，利用大语言模型（LLM）来评判轨迹、生成技能并验证提出的更新，而无需真实值验证器或评分标准。在 GDPval 上，SkillOpt-GDP 将加权评分标准的分数提升了多达 5.0 个绝对点，并且学习到的技能可以迁移到未见过的 JobBench 任务上，带来多达 4.3 个点的提升。为了理解技能进化何时能够成功，我们引入了 GDPJudgeBench，这是一个用于轨迹评判与验证的诊断基准。我们的分析表明……

    arXiv:2612.13587v1 Announce Type: new  Abstract: Skill-based self-evolution offers a promising way for agents to learn from their experience, but existing methods largely rely on external verifiers to identify successful and failed trajectories. This assumption breaks down for many real-world professional tasks, where success is qualitative, implicit, and difficult to verify. In this paper, we study whether skill evolution can succeed in this non-verifiable setting. We adapt SkillOpt into SkillOpt-GDP, a fully reference-free pipeline that uses LLMs to critique trajectories, generate skills, and validate proposed updates without ground-truth verifiers or rubrics. On GDPval, SkillOpt-GDP improves weighted rubric scores by up to 5.0 absolute points, with learned skills transferring to unseen JobBench tasks for gains of up to 4.3 points. To understand when skill evolution succeeds, we introduce GDPJudgeBench, a diagnostic benchmark for trajectory critique and validation. Our analysis shows
    
[^11]: 训练语言模型自主编排探索

    Training Language Models to Orchestrate Their Own Exploration

    [https://arxiv.org/abs/2612.13552](https://arxiv.org/abs/2612.13552)

    该论文揭示了LLM思维链推理中的“探索收缩”现象——计算越来越多地用于完善已有思路而非探索新方向，并提出训练语言模型作为编排器来协调多智能体并行探索，以克服现有模型（即使扩大规模）在编排探索时亲自解题、方向冗余和过早终止等缺陷。

    

    大语言模型解决难题的能力日益增强，其中很大一部分进展来自于通过思维链（CoT）推理扩展测试时计算。然而，我们发现随着生成的思维链变长，越来越多的计算被用于发展和完善同一思维链中早前已经尝试过的方法，而非探索新的方向。我们将这一现象称为“探索收缩”。多智能体编排为维持持续探索提供了一种有前景的方法：由一个编排器显式推理应探索哪些方向，同时由独立的智能体并行执行这些方向。然而，我们发现现有的LLM难以有效地编排探索：它们往往花费大量计算亲自解题、提出冗余的方向，并过早地终止探索，而且这些病态行为并不会随着模型规模的增大而减少。因此，多

    arXiv:2612.13552v1 Announce Type: cross  Abstract: LLMs have become increasingly capable of solving difficult problems, with much of this progress driven by scaling test-time compute through chain-of-thought (CoT) reasoning. However, we find that as generated CoT grows longer, an increasing fraction of computation is spent developing and refining approaches already pursued earlier in the same CoT, rather than exploring new directions. We call this phenomenon exploration contraction. Multi-agent orchestration offers a promising way to sustain further exploration: an orchestrator explicitly reasons about which directions to explore, while separate agents execute these directions in parallel. However, we find that existing LLMs struggle to orchestrate exploration effectively. They often spend substantial compute solving problems themselves, propose redundant directions, and terminate exploration prematurely, and these pathologies do not reduce as we scale model size. Consequently, multi-a
    
[^12]: NeuralSkeleton：用于启发式直角斯坦纳最小树形图构建的生成式骨架预测

    NeuralSkeleton: Generative Skeleton Prediction for Heuristic Rectilinear Steiner Minimum Arborescence Construction

    [https://arxiv.org/abs/2612.13547](https://arxiv.org/abs/2612.13547)

    NeuralSkeleton提出了一种基于学习的方法，通过生成式模型预测RSMA骨架的连接热力图并结合启发式优化来构建直角斯坦纳最小树形图，与最优解的平均差距仅为0.35%，在总线长上显著优于传统启发式算法。

    

    直角斯坦纳最小树形图的构建在现代芯片设计流程中至关重要。精确RSMA方法存在运行时间难以承受的问题，而启发式RSMA方法则容易陷入局部最优。本文提出了NeuralSkeleton，一种基于学习的RSMA构建方法。具体而言，RSMA骨架被表示为连接热力图，并训练一个生成式模型，以引脚网络为输入来预测该热力图。随后，利用布线骨架解码算法从预测的热力图中提取布线锚点，最终通过启发式优化过程构建RSMA。大量实验表明，NeuralSkeleton在总线长方面显著优于知名的启发式算法，与最优解的平均差距仅为0.35%。此外，NeuralSkeleton对大规模引脚网络以及……（原文在此处截断）展现出很强的泛化能力。

    arXiv:2612.13547v1 Announce Type: new  Abstract: The construction of Rectilinear Steiner Minimum Arborescence (RSMA) is critical in modern chip design flow. Exact RSMA methods suffer from prohibitive runtime, while heuristic RSMA methods are prone to falling into local optima. This paper proposes NeuralSkeleton, a learning-based RSMA construction method. Specifically, the RSMA skeleton is represented as a connection heatmap, and a generative model is trained to predict the heatmap given pin nets as inputs. Routing anchors are then extracted from the predicted heatmap using a routing skeleton decoding algorithm, and finally, the RSMA is constructed through a heuristic refinement process. Extensive experiments demonstrate that NeuralSkeleton significantly outperforms the well-known heuristic algorithm in terms of total wirelength, achieving an average gap of only 0.35% from the optimal solutions. Additionally, NeuralSkeleton exhibits strong generalization to both large-scale pin nets and
    
[^13]: 基于在线策略蒸馏的恢复、迁移与遗忘

    Recovery, Transfer and Forgetting with On-Policy Distillation

    [https://arxiv.org/abs/2612.13544](https://arxiv.org/abs/2612.13544)

    该论文系统研究了在线策略蒸馏中学生模型对教师专业能力的恢复、向未见领域的迁移以及对未覆盖技能的遗忘，发现学生模型能够恢复教师模型95%以上的专业能力。

    

    在线策略蒸馏（OPD）是现代语言模型后训练的关键组成部分，它使从业者能够将多个专家模型融合为单一模型，并通过从更大的教师模型蒸馏来训练性能优异的小模型。然而，关于学生模型通过OPD究竟从教师模型继承了什么，人们知之甚少：它获得了教师模型多少专业能力，它在未经蒸馏的领域中技能如何变化，以及这两者如何依赖于教师模型本身。我们在一个贴近现实的实验环境中对OPD进行了严谨研究，测试了教师专业能力在蒸馏领域内的恢复、教师专业能力在学生从未接触的领域中的迁移，以及教师模型和蒸馏数据均未覆盖的技能的遗忘。在两个模型家族、三个领域、RL与SFT教师以及单教师与多教师设置的广泛实验中，我们发现学生模型能够恢复教师模型95%以上的专业能力。

    arXiv:2612.13544v1 Announce Type: cross  Abstract: On-policy distillation (OPD) is a crucial part of modern language model post-training, allowing practitioners to combine multiple experts into a single model and to train performant small models by distilling from larger teachers.   Yet little is known about what a student actually inherits from its teacher with OPD: how much of the teacher's expertise it acquires, how its skills change in domains it is not distilled on, and how both depend on the teacher.   We present a rigorous study of OPD in a realistic experimental setting, that tests \emph{recovery} of the teacher's expertise in the   distilled domain, \emph{transfer} of the teacher's expertise in domains the student never sees, and   \emph{forgetting} of skills that neither the teacher nor the distillation data covers.   Across two model families, three domains, RL and SFT teachers, and single and multi-teacher setups we find that students \emph{recover} over 95\% of the teacher
    
[^14]: 并非所有音频都算数：诊断与缓解大型音频-语言模型中的语音与非语音处理差距

    Not All Audio Counts: Diagnosing and Mitigating the Speech-Nonspeech Gap in Large Audio-Language Models

    [https://arxiv.org/abs/2612.13543](https://arxiv.org/abs/2612.13543)

    该研究通过表征探测和因果信息流分析，揭示了大型音频-语言模型中非语音音频利用的两大瓶颈——音乐的音频到文本整合不足和声音的答案读取无效，并提出针对性的诊断与缓解方法。

    

    本文研究了大型音频-语言模型（LALMs）中语音和非语音（声音与音乐）音频利用不均衡的问题。现有研究主要通过任务准确率评估音频理解能力，或仅在总体层面考察音频与文本的依赖关系，而对特定音频类型的利用机制缺乏深入探索。然而，非语音任务上的高准确率可能反映的是模型对文本先验的依赖而非音频证据，这可能会高估音频的实际利用程度。在本工作中，我们通过表征探测和因果信息流分析，追踪音频信息从编码到最终预测的全过程，研究语音与非语音之间的利用差距。我们发现，非语音信息在音频编码后仍然可被解码，但在语言模型处理阶段遇到了不同的瓶颈：音乐存在音频到文本整合不足的问题，而声音则存在答案读取无效的问题。

    arXiv:2612.13543v1 Announce Type: cross  Abstract: This paper investigates the uneven utilization of speech and nonspeech (sound and music) audio in large audio-language models (LALMs). Existing studies primarily evaluate audio understanding through task accuracy or examine audio-text reliance at an aggregate level, leaving audio-type-specific utilization mechanisms largely unexplored. However, high accuracy on nonspeech tasks may reflect reliance on textual priors rather than audio evidence, potentially overstating audio utilization. In this work, we investigate the speech-nonspeech utilization gap by tracing audio information from encoding to final predictions through representation probing and causal information-flow analysis in LALMs. We find that nonspeech information remains decodable after audio encoding but encounters distinct bottlenecks during language-model processing: insufficient audio-to-text integration for music and ineffective answer readout for sound. Based on these f
    
[^15]: 块边界诅咒：块扩散语言模型如何重新引入反转诅咒

    The Block Boundary Curse: How Block Diffusion Language Models Bring Back the Reversal Curse

    [https://arxiv.org/abs/2612.13531](https://arxiv.org/abs/2612.13531)

    该论文揭示了块扩散语言模型中的“块边界诅咒”——跨块自回归使得事实跨越块边界时反转诅咒重现（反向准确率从68-82%骤降至0.8%），并提出FoldBlock微调方法来解决这一根本性问题。

    

    块扩散语言模型通过用固定大小的块（块内部双向注意力，块之间自回归）替代全序列双向注意力，实现了KV缓存和可变长度生成。我们证明，当一个事实跨越两个块时，这种跨块自回归会使反转诅咒重新出现，我们将其称为块边界诅咒。在微调三个块扩散模型后，同一事实的反向准确率从块内的68-82%下降到跨块时最高仅0.8%。在块因果训练下，没有任何损失函数会根据后面的文本预测更早的块。基于重排序的修复方法虽然添加了这种损失，但模型会根据可见片段来完成部分被掩码的目标。相比之下，基于掩码的修复方法允许较早的块向前关注，但在使用干净副本和噪声副本的双流训练中，后面的干净块已经读取了该实体并将其回显出来。我们提出了FoldBlock，一种混合不变文档的微调方法……

    arXiv:2612.13531v1 Announce Type: cross  Abstract: Block diffusion language models enable KV caching and variable-length generation by replacing full-sequence bidirectional attention with fixed-size blocks that are bidirectional internally but autoregressive across them. We show that this cross-block autoregression brings the reversal curse back when a fact spans two blocks, which we call the block boundary curse. After fine-tuning three block diffusion models, reverse accuracy on the same facts drops from 68-82% within a block to at most 0.8% across blocks. Under block-causal training, no loss predicts an earlier block from later text. Reordering fixes add this loss, but models complete partly masked targets from visible fragments. By contrast, mask-based fixes let earlier blocks attend forward, but in two-stream training with clean and noisy copies, later clean blocks already read the entity and echo it back. We propose FoldBlock, a fine-tuning method that mixes unchanged documents w
    
[^16]: 迈向自我进化的AI智能体：无线数字孪生作为训练场

    Toward Self-Evolving AI Agents: Wireless Digital Twins as Training Grounds

    [https://arxiv.org/abs/2612.13520](https://arxiv.org/abs/2612.13520)

    该论文提出以无线网络数字孪生作为无风险的训练环境，通过独立验证器检验AI智能体提出的网络修复方案，使其从过去的无线实验中积累经验并泛化到未见过的任务，从而实现智能体的自我进化。

    

    人工智能（AI）智能体能够编写代码并进行工程实验；我们提出一个框架，训练它们将过去无线实验中的经验延续下去，从而在未见过的任务上取得改进。无线网络数字孪生（DT）为智能体提供了一个无风险的环境，可以尝试不同方法并从结果中学习。每次实验后，一个独立的验证器利用数字孪生的测量数据来检验智能体提出的修复方案是否有效。经过验证的修复方案既可以成为智能体的指令，也可以作为更新其模型权重的示例。我们在MIRAGE（一个基于软件的无线信道仿真器）和xCHEM（一个连接物理无线电设备以进行硬件在环实验的信道仿真器）上进行了初步实验来评估该方法。在每个任务中，智能体必须修复网络配置中的故障。修复方案只有在其能提升总吞吐量、保持公平性并维持……

    arXiv:2612.13520v1 Announce Type: new  Abstract: Artificial intelligence (AI) agents can write code and run engineering experiments; we propose a framework that trains them to carry lessons from past wireless experiments forward, so they improve on tasks they have not seen. Wireless network digital twins (DTs) give the agent a risk-free environment to try different approaches and learn from the results. After each experiment, an independent verifier uses measurements from the DT to check whether the agent's proposed fix worked. The verified fixes can become instructions for the agent or examples for updating its model weights. We evaluate this approach in preliminary experiments on MIRAGE, a software-based wireless channel emulator, and xCHEM, a channel emulator connecting physical radios for hardware-in-the-loop (HIL) experiments. In each task, the agent must fix a fault in the network's configuration. A fix passes only if it increases total throughput, preserves fairness, and keeps e
    
[^17]: 基于AI智能体的开放式可审计化学发现

    Open-ended and auditable chemical discovery with AI agents

    [https://arxiv.org/abs/2612.13505](https://arxiv.org/abs/2612.13505)

    该研究提出SpecDeck智能体框架，能够对化学实验数据进行开放式且可追溯的自动分析，不仅可从核磁共振数据中高精度解析分子结构，还能自主开展前瞻性研究并发现分子互变异构动力学等新现象。

    

    化学研究依赖于各种分析技术，这些技术通过测量信号来揭示分子的结构和性质。解读这些测量结果需要耗费大量精力，而其自动化分析长期以来一直是一个目标。在此，我们提出SpecDeck，一个用于对实验数据进行开放式、可审计分析的智能体框架。在SpecDeck中，智能体对测量结果进行解读，并将它们的发现记录在相互链接的报告中，其中每一条结论都可以追溯到支持它的信号。我们使用来自多种分析技术的593份未发表的原始实验测量数据对SpecDeck进行了评估。我们首先证明了智能体能够以较高的准确度从核磁共振（NMR）数据中解析分子结构。随后，我们基于智能体的发现开展了前瞻性研究。在其中一项研究中，智能体发现了一个在两种互变异构体之间相互转换的分子，并分析了34张光谱来表征其动力学过程。在另一项研究中，一个……（摘要原文在此处截断）

    arXiv:2612.13505v1 Announce Type: new  Abstract: Chemistry is investigated using analytical techniques, which measure signals that reveal the structure and properties of molecules. Interpreting these measurements takes significant effort, and their automated analysis has been a long-standing goal. Here we introduce SpecDeck, an agentic framework for the open-ended and auditable analysis of experimental data. In SpecDeck, agents interpret measurements and record their findings in linked reports where each claim can be traced to the signals that support it. We evaluated SpecDeck using 593 unpublished raw experimental measurements from a range of analytical techniques. We first show that agents can elucidate structures from nuclear magnetic resonance (NMR) data with high accuracy. We then carry out prospective investigations guided by their findings. In one, an agent found a molecule interconverting between two tautomers and analysed 34 spectra to characterise its dynamics. In another, an
    
[^18]: 世界模型需要什么样的记忆？

    What Memory Do World Models Need?

    [https://arxiv.org/abs/2612.13504](https://arxiv.org/abs/2612.13504)

    提出自适应记忆方案AptMem，为每个注意力头动态配置长程摘要、视觉细节或两者的组合作为历史信息，兼顾场景重访一致性与计算效率。

    

    交互式视频世界模型必须在重访场景时保持场景的外观和空间布局。这需要较早的视觉信息，但保留不断增长的历史信息成本越来越高。为了降低这一成本，学习型记忆压缩将长程上下文浓缩为紧凑的状态，但可能丢失细节信息和空间一致性；免训练的历史选择方法保留了详细的观测信息，但可能在后续重访时丢弃所需的信息。这两种策略提供了互补的优势：分别对应长期摘要和详细观测。然而，将它们统一组合会增加计算成本，并可能在同一历史的重叠表示之间造成注意力竞争。因此，我们提出了 AptMem，一种自适应记忆方案，它利用长程摘要、视觉细节或两者兼有来为每个注意力头定制其历史信息。在 AptMem 中，摘要编解码器学习紧凑的键值（KV）表示

    arXiv:2612.13504v1 Announce Type: cross  Abstract: Interactive video world models must preserve a scene's appearance and spatial layout on revisits. This requires earlier visual information, but retaining the growing history is increasingly costly. To reduce this cost, learned memory compression condenses long-range context into compact states but can lose fine detail and spatial consistency. Training-free history selection retains detailed observations, yet may discard information needed on a later revisit. These strategies offer complementary strengths: long-term summarization and detailed observation, respectively. However, combining them uniformly increases computational cost and can create competition for attention between overlapping representations of the same history. We therefore propose AptMem, an Adaptive Memory scheme that tailors each attention head's history using long-range summaries, visual detail, or both. In AptMem, the Summary Codec learns a compact key-value (KV) su
    
[^19]: AI4Sci-Bench：面向AI智能体的端到端科学任务基准

    AI4Sci-Bench: End-To-End Science Tasks for AI Agents

    [https://arxiv.org/abs/2612.13502](https://arxiv.org/abs/2612.13502)

    AI4Sci-Bench是一个由100个源自真实科研工作的端到端分析任务构成的AI智能体基准，通过密封参考答案与专家验证的核验机制，评估前沿模型完成真实科学研究的能力。

    

    我们推出AI4Sci-Bench，这是一个包含100个端到端分析任务的基准测试集，由来自10余所大学、研究院所和国家实验室的科学家及首席研究员共同构建。每个任务都是贡献团队在其自身研究中实际执行的一项分析。这些任务涵盖生命科学、化学与材料、临床与人群健康、物理、数学以及神经科学等领域。我们选择了计算研究数量庞大且结果可与真值进行核验的领域。智能体会接收该团队提供的输入（原始仪器文件、公开数据或模拟器）、领域专用软件以及时间限制，并自主选择其研究方法。验证器会重新运行智能体的代码，通过经专家验证的结果检查，将其输出与密封的参考结果进行比对。每个已知答案的任务都有一个参考解决方案，该方案从相同的输入和工具出发得出答案。在测试的七个前沿模型中，表现最好的模型通过……（原文摘要至此截断）

    arXiv:2612.13502v1 Announce Type: new  Abstract: We introduce AI4Sci-Bench, a benchmark of 100 end-to-end analysis tasks built with scientists and principal investigators from more than 10 universities, institutes, and national laboratories. Each task is an analysis the contributing group performs in its own research. The tasks span domains in life sciences, chemistry and materials, clinical and population health, physics, mathematics, and neuroscience. We chose fields with a large volume of computational research whose results can be verified against ground truth. The agent receives the group's inputs (raw instrument files, public data or a simulator), domain-specific software and a time limit, and chooses its own method. A verifier reruns the agent's code and compares the outputs with sealed references, using expert-validated outcome checks. Every task with a known answer has a reference solution that reaches it from the same inputs and tools. Of seven frontier models, the best passe
    
[^20]: 2021-2026年十五本风湿病学期刊标题与摘要中AI生成文本的检测

    Detection of AI-generated text in titles and abstracts of fifteen rheumatology journals (2021-2026)

    [https://arxiv.org/abs/2612.13497](https://arxiv.org/abs/2612.13497)

    该研究利用AI检测工具分析了3150篇风湿病学期刊摘要，发现AI生成文本的比例从2021-2022年的0%急剧攀升至2026年的39.5%，揭示了AI写作在学术出版中的快速渗透。

    

    本研究旨在估计2021年至2026年间风湿病学期刊中被归类为包含AI生成文本的摘要的年度比例，并比较第一、第二和第三四分位数期刊的差异。研究分析了15本MEDLINE收录的风湿病学期刊中，2021年1月1日至2026年12月1日之间进入PubMed的3150篇英文摘要（至少150词，涵盖所有出版物类型）的分层随机样本。研究者纳入了前三个四分位数中各自符合条件的影响因子最高的五本期刊（每个四分位数1050篇）。每个标题和摘要被作为一个整体文本进行分类，使用的工具为Pangram 4.1（主要结局指标：≥1个AI生成片段）和GPTZero（2026-11-04-base版本：AI生成或混合生成）。研究比较了不同时期（2024-2026年与2021-2022年）、四分位数分组以及第一作者所在国家。结果显示，Pangram将2021-2022年的600篇摘要中的0篇归类为包含AI生成文本，而2023年这一比例为1.0%，2024年为3.3%，2025年为16.0%，2026年达到39.5%。

    arXiv:2612.13497v1 Announce Type: cross  Abstract: To estimate the annual proportion of abstracts classified as containing AI-generated text in rheumatology journals from 2021 to 2026, and to compare first-, second- and third-quartile journals. We analyzed a stratified random sample of 3,150 English abstracts of at least 150 words, of any publication type, entering PubMed between 1 January 2021 and 1 December 2026 in 15 MEDLINE-indexed rheumatology journals. We included the five eligible highest-impact journals in each of the first three quartiles (1,050 per quartile). Each title and abstract was classified as one text with Pangram 4.1 (primary outcome, >=1 AI-generated segment) and GPTZero (2026-11-04-base; AI-generated or mixed). We compared periods (2024-2026 vs 2021-2022), quartile groups and first-author countries. Pangram classified 0 of 600 abstracts from 2021-2022 as containing AI-generated text, compared with 1.0% in 2023, 3.3% in 2024, 16.0% in 2025 and 39.5% in 2026. The pro
    
[^21]: Noesis：无编造的企业知识检索——多轮对话、跨领域综合与任意模型规模下的数值推理

    Noesis: Enterprise Knowledge Retrieval Without Confabulation -- Conversations, Cross-Domain Synthesis, and Numerical Reasoning at Any Model Scale

    [https://arxiv.org/abs/2612.13449](https://arxiv.org/abs/2612.13449)

    Noesis 通过“确定性优先”的检索架构实现了零编造（无幻觉）的企业知识检索，即使在本地硬件上运行的 4B 小模型也能通过全部 125 项企业认证测试，并在多跳基准测试中凭借本地 35B 配置取得最佳表现。

    

    我们在生产环境的四种企业 RAG 实际运行场景中评估了 Noesis——一个“确定性优先”的生产级检索系统：多轮对话、跨独立维护知识库的跨领域综合、对财务文档的数值推理，以及有据可依的单轮企业任务。当前的 RAG 与 GraphRAG 系统在真实企业查询中仍会以超过 10% 的比率产生编造数值。我们的核心结果如下：(i) 一个 4B 模型在本地硬件上通过了基于三个生产语料库的企业认证测试全集（125/125），且编造值为零；(ii) 在 2B 边缘级别上，该生产系统跨领域桥接发现的数量几乎是平面检索的两倍，且其优势恰恰在本地部署所处的场景中最大；(iii) 在一个包含 1,000 道问题的公开多跳基准测试中，生产配置——代理（agentic）路径上的本地 35B 模型——是四种“路径 × 模型”组合中表现最好的一个（85……（原文摘要在此处截断）

    arXiv:2612.13449v1 Announce Type: cross  Abstract: We evaluate Noesis, a production deterministic-first retrieval system, on the four regimes where enterprise RAG actually runs: multi-turn conversations, cross-domain synthesis across separately maintained knowledge bases, numerical reasoning over financial documents, and grounded single-shot enterprise work. Current RAG and GraphRAG systems still produce confabulated values at rates exceeding 10% on real enterprise queries. Our headline results: (i) a 4B model on local hardware passes 125/125 on an enterprise certification battery over three production corpora, with zero confabulated values; (ii) the production system nearly doubles cross-domain bridge discovery over flat retrieval at the 2B edge class, with the advantage largest exactly where on-premises deployments operate; (iii) on a 1,000-question public multi-hop benchmark, the production configuration -- local 35B on the agentic path -- is the best of four path x model cells (85.
    
[^22]: OfficeRL：通过经验证的任务合成训练办公编辑智能体

    OfficeRL: Training Office-Editing Agents via Verified Task Synthesis

    [https://arxiv.org/abs/2612.13448](https://arxiv.org/abs/2612.13448)

    OfficeRL是首个跨Word、Excel和PowerPoint的开源强化学习环境，通过将Office操作的预期效果编码为675条可执行的OOXML验证规则，实现了对办公编辑智能体的可验证奖励训练。

    

    大语言模型（LLM）智能体在提升知识型工作的生产力方面展现出潜力，而编辑文档、电子表格和演示文稿正是这类工作中的日常活动。以往的研究主要集中于特定应用的任务，例如生成幻灯片和执行电子表格计算。如何通过强化学习（RL）系统地训练智能体在跨应用程序场景下执行精确的、用户指定的编辑操作，仍未得到充分探索。其中一个核心挑战是：将多样化的Office操作的预期效果，转化为能够在保存后的文件中被可靠验证的条件。我们提出了OfficeRL，据我们所知，这是首个用于训练办公编辑智能体的开放强化学习环境，可在Word、Excel和PowerPoint三个应用中提供可验证的奖励。我们通过将Office操作的预期效果编码为675条基于Office Open XML（OOXML）文件的可执行规则，统一了这三个应用中的编辑任务。随后我们……

    arXiv:2612.13448v1 Announce Type: new  Abstract: Large language model (LLM) agents show promise for improving productivity in knowledge work, where editing documents, spreadsheets, and presentations is a routine activity. Prior work has focused largely on application-specific tasks such as generating slides and performing spreadsheet calculations. How to systematically train agents through reinforcement learning (RL) to make precise, user-specified edit actions across applications remains underexplored. A central challenge is to translate the intended effects of diverse Office operations into conditions that can be verified reliably in the saved file. We present OfficeRL, to our knowledge the first open RL environment for training Office-editing agents with verifiable rewards across Word, Excel, and PowerPoint. We unify editing tasks across the three applications by encoding the expected effects of Office operations as 675 executable rules over Office Open XML (OOXML) files. Then we us
    
[^23]: PrototypeBench：具备可复现场景、自动化场景切换与过程理解的真实世界机器人评估

    PrototypeBench: Real-World Robot Evaluation with Reproducible Scenes, Automated Scene Switching, and Process Understanding

    [https://arxiv.org/abs/2612.13404](https://arxiv.org/abs/2612.13404)

    提出了PrototypeBench（PBench）——一个集成模块化3D打印任务夹具、100%可靠性的自动化场景切换机制和基于规则的过程评估的真实世界VLA策略操作基准平台，评估发现不同VLA策略表现存在显著的任务依赖性差异。

    

    对视觉-语言-动作（VLA）策略进行可靠的真实世界基准测试，不仅需要标准化的任务场景，还需要可复现的物理状态转换以及经过验证的过程评估。我们提出了PrototypeBench（PBench），一个机器人操作基准测试平台，它集成了模块化3D打印任务夹具、经180次连续交换验证达到100%可靠性的自动化托盘式场景切换机制，以及基于规则的对执行视频的过程评估。PBench-VLA涵盖四个场景族中的九个任务，对加权部分得分、程序性规则遵守情况以及多阶段前提条件进行评分。在135次真实世界试验中对五个VLA策略的评估显示出显著的任务依赖性差异，归一化得分范围从19.91%到64.44%，同时伴随对非目标约束和子任务边界的反复违反。在相应的MuJoCo场景中进行的675次多随机种子试验中，仿真得分与……（摘要原文在此处截断）

    arXiv:2612.13404v1 Announce Type: cross  Abstract: Reliable real-world benchmarking of vision-language-action (VLA) policies requires not only standardized task scenes, but also reproducible physical transitions and validated process assessment. We present PrototypeBench (PBench), a manipulation benchmarking platform integrating modular 3D-printed task fixtures, an automated tray-based scene-switching mechanism verified at 100% reliability over 180 consecutive exchanges, and rule-grounded process assessment of execution videos. PBench-VLA spans nine tasks across four scene families, scoring weighted partial credit, procedural rule compliance, and multi-stage prerequisites. Evaluating five VLA policies over 135 real-world trials reveals pronounced task-dependent variation, with normalized credit ranging from 19.91% to 64.44%, alongside recurring violations of non-target constraints and subtask boundaries. Across 675 multi-seed trials in corresponding MuJoCo scenes, simulation scores cor
    
[^24]: 额外的LLM调用能买到什么？金融数值问答中投票、讨论与级联的盈亏平衡分析

    What Do Extra LLM Calls Buy? A Break-Even Analysis of Voting, Discussion, and Cascades in Financial Numerical QA

    [https://arxiv.org/abs/2612.13402](https://arxiv.org/abs/2612.13402)

    该论文创新性地以美元同时定价API调用成本与剩余错误修复成本，发现额外的LLM调用（投票、讨论）主要只能打破平局、纠错收益极小，且低成本级联无法通过非劣效性检验，揭示了多调用策略在金融数值问答中的性价比局限。

    

    在大型语言模型（LLM）应用中，投票、多智能体讨论和“廉价优先”级联策略是以API成本换取准确率的常见手段。以往的对比研究通常只统计调用次数或令牌数量，或者仅针对模型与级联的选择对错误进行定价，而实际部署中既要为API调用付费，也要为修复剩余错误付费。我们在金融数值问答任务上以美元为单位对这两项成本同时定价。五个LLM分别以单次调用、三样本投票和两轮讨论的方式回答1,047道FinQA题目和695道TAT-QA题目，并在FinQA开发集上冻结测试了基于一致性门控的级联策略。实验表明，额外调用主要起到打破平局的作用：带回退机制的平局投票与首次抽取结果相差在约1.0个百分点以内，讨论最多仅能在1.6%的问题上纠正错误的多数答案。在至少包含两次有效错误抽取的问题中，63.5%至100%的情况下多数投票结果仍是同一个错误答案。在FinQA上，所有三个预设的、成本上限为基线成本30%的级联策略，在3个百分点的非劣效性检验中均未通过。

    arXiv:2612.13402v1 Announce Type: cross  Abstract: Voting, multi-agent discussion, and cheap-first cascades trade API cost for accuracy in large language model (LLM) applications. Prior comparisons count calls or tokens, or price errors only for model and cascade choice, yet a deployment pays both for API calls and for fixing remaining errors. We price both in US dollars on financial numerical question answering. Five LLMs answer 1,047 FinQA and 695 TAT-QA questions with single calls, three-sample voting, and two-round discussion, and we test agreement-gated cascades frozen on FinQA dev. Extra calls mainly help break ties: tie-fallback voting stays within about 1.0 point of its first draw, and discussion fixes wrong majorities on at most 1.6% of questions. Among questions with at least two valid wrong draws, 63.5-100% yield a majority for the same wrong answer. On FinQA, all three prespecified cascades capped at 30% of baseline cost fail the non-inferiority test with a 3-point margin u
    
[^25]: 真实场景中的作业：揭示多模态基础模型中的感知-推理失衡

    Homework in the Wild: Revealing the Perception-Reasoning Imbalance in Multimodal Foundation Models

    [https://arxiv.org/abs/2612.13392](https://arxiv.org/abs/2612.13392)

    提出包含100组真实拍摄作业照片与数字化版本配对的HIW-100基准，揭示前沿多模态大模型存在“感知-推理失衡”——真实照片使准确率平均下降33.9个百分点，且扩展推理也无法弥补这一差距。

    

    近期的多模态大语言模型（MLLM）能够基于清晰图像解答奥赛级推理问题，却难以读取人类可辨认照片中的基本符号和空间关系。我们将这种先进推理能力与脆弱视觉感知之间的不匹配称为“感知-推理失衡”。为研究这一失衡现象，我们提出了 Homework in the Wild（HIW-100）基准，该基准包含100组作业题目，将自然拍摄的作业照片与对应的数字化版本进行配对。在15个前沿MLLM上，模型在照片上的准确率下降21.0至60.0个百分点，平均下降33.9个百分点。扩展推理（使用高达96K的token预算或提供商特定的最大推理设置）也无法弥合这一差距：观测到的最佳真实图像准确率仅为69.0%，且部分模型反而退步高达13.0个百分点。错误分析显示，在288个经审核的“清晰图像正确/真实图像错误”样本中，87.8%存在感知错误……

    arXiv:2612.13392v1 Announce Type: cross  Abstract: Recent multimodal large language models (MLLMs) can solve Olympiad-level reasoning problems from clean images yet struggle to read basic symbols and spatial relations in human-legible photographs. We term this mismatch between advanced reasoning and fragile visual perception the Perception-Reasoning Imbalance. To investigate this imbalance, we introduce Homework in the Wild (HIW-100), a benchmark comprising 100 homework problem groups that pair naturally captured student photographs with corresponding digital versions. Across 15 frontier MLLMs, accuracy drops by 21.0-60.0 percentage points on photographs, with a mean drop of 33.9 points. Extended reasoning, using token budgets up to 96K or provider-specific maximum reasoning settings, does not close this gap: the best observed wild-image accuracy is 69.0%, and some models regress by up to 13.0 points. Error analysis identifies perceptual errors in 87.8% of 288 audited clean-correct/wil
    
[^26]: 一种用于RoboCup足球比赛的非视觉、以自我为中心的预测世界模型

    A Non-Visual, Ego-Centric Predictive World Model for RoboCup Soccer Games

    [https://arxiv.org/abs/2612.13376](https://arxiv.org/abs/2612.13376)

    该论文提出了一种基于笛卡尔坐标而非原始图像的小型非视觉预测世界模型，能够在机器人硬件上本地高效运行，用于RoboCup仿人足球比赛中的快速实时决策。

    

    现实世界中的机器人需要在混乱的环境中做出决策，有时决策速度要求非常快，以至于它们无法承担大型或远程推理器的处理时间。在这项工作中，我们提出了一种小型预测世界模型，它基于笛卡尔坐标而非原始图像运行，这显著降低了其在机器人硬件上本地运行的资源需求。我们将该模型应用于RoboCup仿人机器人足球比赛领域，通过整合比赛录像和机器人日志中的数据并将其转换到机器人的主观参考坐标系中，生成了一个多样化的数据集。我们进行了一些初步实验，报告了小于1米的平均预测误差。

    arXiv:2612.13376v1 Announce Type: new  Abstract: Robots in the real world need to make decisions in a chaotic environment, sometimes so quickly that they cannot afford the processing time of a large or remote reasoner. In this work, we present a small predictive world model that works on Cartesian coordinates rather than raw images, which significantly lowers its requirements for running locally on robot hardware. We apply this model to the domain of RoboCup Humanoid Soccer games, generating a varied dataset by integrating data from game footage and robot logs and converting it to the robot's subjective reference frame. We perform some preliminary experiments, reporting a mean prediction error of less than 1 meter.
    
[^27]: MotionMontage：迈向可控的电影级人体-相机动作生成

    MotionMontage: Towards Controllable Cinematic Human-Camera Motion Generation

    [https://arxiv.org/abs/2612.13372](https://arxiv.org/abs/2612.13372)

    该论文构建了包含269K序列、540小时的大规模MotionMontage数据集，并提出MontageDiT流匹配扩散变换器，首次实现人体动作与多镜头相机轨迹的联合生成，支持部位级特写和动作中间的镜头切换。

    

    电影级的3D表演需要将人体动作与相机运动、部位级特写以及动作中间的镜头切换紧密耦合。然而，现有的文本驱动方法大多分别生成人体动作或相机轨迹，且局限于单镜头、全身取景。为了弥合这一差距，我们构建了MotionMontage，这是一个大规模数据集，包含269K个人体-相机序列，总时长达540小时，具有连续相机运动、部位级特写以及多镜头转场的特点。该数据集结合了程序化合成与3D电影重建技术，为每个序列配以基于几何的动作描述和摄影意图描述。基于该数据集，我们提出了MontageDiT，这是一个流匹配扩散变换器，能够在共享时间网格上对3D人体动作和多镜头相机轨迹进行联合去噪。通过结合以主体为中心的坐标系、镜头掩码注意力机制和图像空间取景监督……

    arXiv:2612.13372v1 Announce Type: cross  Abstract: Cinematic 3D performances require tightly coupling human motion with camera movement, part-level close-ups, and mid-action shot cuts. However, existing text-driven methods mostly generate human motion or camera trajectories separately and are restricted to single-shot, full-body framing. To bridge this gap, we construct MotionMontage, a large-scale dataset of 269K human-camera sequences spanning 540 hours, featuring continuous camera movements, part-level close-ups, and multi-shot transitions. Combining procedural synthesis with 3D movie reconstructions, it pairs each sequence with geometry-grounded descriptions of both the action and cinematographic intent. Building on this dataset, we propose MontageDiT, a flow-matching diffusion transformer that jointly denoises 3D human motion and multi-shot camera trajectories on a shared time grid. By combining subject-centric coordinates, shot-masked attention, and image-space framing supervisio
    
[^28]: 当负三元组并非完全错误时：一种用于链接预测的模式注入方法

    When Negative Triples Aren't Completely False: A Schema Injection Approach for Link Prediction

    [https://arxiv.org/abs/2612.13369](https://arxiv.org/abs/2612.13369)

    该论文提出了一种通用的模式注入方法，通过在损失函数中赋予与知识图谱模式一致的负三元组部分真实度，在模式不完整的现实场景下显著提升了链接预测的性能。

    

    由于知识图谱（KG）采用半自动化的构建过程，其本身不可避免地存在不完整性问题。为了解决这一问题，研究者们提出了多种链接预测方法，其中最有前景的是基于知识图谱嵌入模型的方法。然而，这些方法往往忽视了知识图谱模式，尽管模式中包含诸如关系定义域和值域等相关知识。近期的一些方法在训练过程中将模式公理注入到损失函数中，但这些方法都是特定于损失函数的。在本工作中，我们提出了一种新的通用的将模式注入损失函数的方法，该方法通过赋予与模式一致的负三元组一定的真实度来实现。在模式不完整的现实场景下（例如某些关系没有定义域或值域），与相关工作相比，我们的方法在基于排名和基于语义的指标上都展现出显著的提升。

    arXiv:2612.13369v1 Announce Type: new  Abstract: Due to their semi-automatic construction process, Knowledge Graphs (KGs) inherently suffer from incompleteness. To tackle this issue, several approaches of link prediction have been proposed, the most promising of which are based on knowledge graph embedding models. However, the latter often disregard KG schemas, albeit containing relevant knowledge such as domain and range of relations. Recent approaches inject schema axioms into loss functions during training, but these are loss-specific. In this work, we introduce a new generic approach of schema injection in loss functions based on a share of truth granted to negative triples that are coherent with the schema. Compared with related work on realistic scenarios with incomplete schema (e.g., no domain or range for some relations), our proposal showcases significant improvements on both rank-based and semantic-based metrics.
    
[^29]: MultiCover：跨文化与跨乐器的音乐翻唱生成

    MultiCover: Cross-Cultural and Cross-Instrumental Music Cover Generation

    [https://arxiv.org/abs/2612.13366](https://arxiv.org/abs/2612.13366)

    该论文提出MultiCover框架，通过对Pop2Piano模型在希腊音乐和吉他翻唱数据集上进行微调，实现了跨文化与跨乐器的音乐翻唱生成，并引入基于预训练模型的客观评估方法。

    

    我们提出了MultiCover，一个能够跨文化领域和乐器进行音乐翻唱生成的框架。该框架为能够连接多样化音乐传统与乐器编排风格的音乐编曲系统奠定了基础。基于近期用于钢琴翻唱生成的Pop2Piano模型，我们在三个关键方向上扩展了其能力：（1）通过在我们新构建的希腊音乐数据集上进行微调，开发了Greek2Piano以适应希腊音乐曲目；（2）利用吉他翻唱数据集对模型进行适配，创建了Pop2Guitar；（3）引入了一种利用预训练翻唱识别模型和声学音乐理解模型进行客观质量评估的评估方法。我们的实验表明，MultiCover能够成功泛化到新的文化和乐器领域，其中Greek2Guitar展现了跨领域的适应性。定量评估表明，生成的翻唱保持了

    arXiv:2612.13366v1 Announce Type: cross  Abstract: We present MultiCover, a framework for generating music covers across both cultural domains and instruments. Our framework provides a foundation for music arrangement systems that can bridge diverse musical traditions and instrumentation styles. Building on the recent Pop2Piano model for piano cover generation, we extend its capabilities in three key directions: (1) developing Greek2Piano through fine-tuning on our new Greek music dataset to adapt to Greek repertoire; (2) creating Pop2Guitar by adapting the model using a guitar covers dataset; and (3) introducing an evaluation methodology that leverages pre-trained cover identification and acoustic music understanding models for objective quality assessment. Our experiments demonstrate that MultiCover successfully generalizes to new cultural and instrumental domains, with Greek2Guitar suggesting cross-domain adaptability. Quantitative evaluation indicates that generated covers maintain
    
[^30]: 环境式记录：作为临床文档工作的“造影剂”

    Ambient Scribing as a Contrast Agent for Clinical Documentation

    [https://arxiv.org/abs/2612.13360](https://arxiv.org/abs/2612.13360)

    该论文开发了一款支持十一种印度语言的环境式AI病历记录系统，并在印度两家三级医院门诊部署十八周（134名医生录制8,818次问诊），首次在全球南方的高患者量、多语言混杂环境下研究此类系统如何融入临床文档流程，并像造影剂一样“显影”出其中原本不可见的工作实践。

    

    AI环境式记录系统会转录医生与患者之间的对话，并据此自动生成临床病历。目前针对这类系统的研究大多来自美国和欧洲，且聚焦于所生成的病历本身。我们研究了在患者量大、问诊涉及多语言及语码混杂、部分病历仍为手写记录的环境中——即全球南方许多医院常见的条件——环境式记录系统如何融入临床文档记录流程。我们开发了一款支持十一种印度语言的环境式记录系统，并在印度两家三级医院的门诊部部署了十八周，期间134名医生共录制了8,818次问诊。我们分析了使用日志，并访谈了十五名医生，通过主题分析以及梳理他们对自身实践所做的调整，考察了他们的使用体验。如同医学影像中的造影剂，该记录系统使临床文档流程中原本不可见的部分得以显现。

    arXiv:2612.13360v1 Announce Type: cross  Abstract: AI ambient scribes transcribe the conversation between physician and patient and generate a clinical note from it. Most studies of these systems come from the United States and Europe and focus on the generated note. We investigate how an ambient scribe becomes part of the clinical documentation process in a setting with high patient volumes, multilingual and code-mixed consultations, and partly handwritten records, conditions found in many hospitals in the Global South. We developed an ambient scribe supporting eleven Indian languages and deployed it for eighteen weeks in outpatient departments of two tertiary hospitals in India, where 134 physicians recorded 8,818 consultations. We analysed usage logs and interviewed fifteen physicians, examining their accounts thematically and through an inventory of the changes they made to their practice. Like a contrast agent in medical imaging, the scribe made visible parts of the documentation 
    
[^31]: 面向流式处理的稀疏化：迈向 Minimax-H3 上的实时视频编辑

    Sparsity for Streaming: Towards Real-Time Video Editing on Minimax-H3

    [https://arxiv.org/abs/2612.13358](https://arxiv.org/abs/2612.13358)

    提出F$^2$Edit框架，通过让每个目标帧仅关注对应源帧和有界窗口目标键值token的稀疏注意力机制，消除对未来帧的依赖并避免平方级注意力开销，从而在Minimax-H3上实现实时流式视频编辑。

    

    基于多模态扩散Transformer（MMDiT）构建的现代视频生成器（如H3），依靠多模态注意力在单一模型中灵活处理文本生成视频、图像生成视频和视频生成视频等任务。然而在视频编辑中，这种完全双向注意力带来两大挑战：目标视频帧依赖于未来视频帧，阻碍了流式处理；同时注意力开销随视频长度呈平方级增长，拖慢编辑速度。为应对这些挑战，我们提出F$^2$Edit，一个面向实时流式视频编辑的框架。与以往通常在对应空间位置上将源特征叠加到目标特征的方法不同，F$^2$Edit的核心是采用一种稀疏注意力机制，其中每个目标帧仅关注其对应的源帧以及一个有界窗口内的目标键值token。这一设计实现了三重优势：（1）消除了对未来token的依赖，（后文截断）

    arXiv:2612.13358v1 Announce Type: cross  Abstract: Modern video generators built on multimodal diffusion transformers (MMDiTs), such as H3, rely on multimodal attention to flexibly handle text-to-video, image-to-video, and video-to-video generation within a single model. In video editing, however, such full bidirectional attention poses two challenges: target video frames depend on future video frames, preventing streaming, and attention cost grows quadratically with video length, slowing down editing. To address these challenges, we propose F$^2$Edit, a framework toward real-time streaming video editing. Unlike prior methods that typically add source features to target features at corresponding spatial positions, F$^2$Edit at its core leverages a sparse attention mechanism, where each target frame attends only to its corresponding source frame and a bounded window of target key-value tokens. This design achieves the best of three worlds: (1) it removes dependencies on future tokens, e
    
[^32]: 黑格尔机器：假设的历史即理论本身的认识论递归自我改进

    The Hegel Machine: Epistemic Recursive Self-Improvement Where the History of Assumptions Is the Theory Itself

    [https://arxiv.org/abs/2612.13350](https://arxiv.org/abs/2612.13350)

    该论文提出“黑格尔机器”框架，借鉴科学史的认识论机制实现递归自我改进，通过保留旧定律在其有效域内并提升共享抽象，来解决持续学习LLM智能体在记忆管理上“追加原始历史”与“扁平档案”两难困境。

    

    科学既不会丢弃已被反驳的理论而只保留最新的“胜利者”，也不会在每次计算前重放原始的实验记录。当异常现象打破一条定律时，科学家会收窄其有效域，在旧方程仍然成立的范围内保留它，并将共享的结构提升为更广泛的概念。而持续学习的LLM智能体则处于两个脆弱的极端：追加原始历史会导致计算量膨胀并在分布漂移下退化；而扁平的记忆档案则丢失了区分参数漂移与结构性失效、安全升级共享抽象、或将旧定律保留为快速极限情形所需的因果谱系。

    arXiv:2612.13350v1 Announce Type: new  Abstract: Science neither discards refuted theories to keep only the latest winner nor replays raw laboratory logs before every calculation. When an anomaly breaks a law, scientists narrow its domain of validity, keep the older equation where it still holds, and lift shared structure into a broader concept. Continual LLM agents instead sit at two brittle extremes: appending raw history inflates compute and degrades under drift, while flat memory archives lose the causal lineage needed to tell parameter drift from structural failure, upgrade shared abstractions safely, or keep old laws active as fast limiting cases.
    
[^33]: FPGAI：用于架构感知FPGA编译的可执行张量契约——将源代码符合性与硬件实现分离

    FPGAI: Executable Tensor Contracts for Architecture-Aware FPGA Compilation, Separating Source Conformance from Hardware Realization

    [https://arxiv.org/abs/2612.13340](https://arxiv.org/abs/2612.13340)

    FPGAI是一种架构感知的FPGA编译器，通过为每个算子的空间和时间映射附加可执行的张量契约，实现了全部216个注入内存和算术故障的检测，并将临时存储分配中位数减少50%。

    

    将神经网络映射到现场可编程门阵列（FPGA）不仅改变计算执行的位置，还会改变中间值何时变得可用以及必须存储多久。当一个张量被具有不同硬件映射的多个算子共享时，这一点尤为重要。我们提出了FPGAI，一种架构感知编译器，它为每个算子的空间和时间映射附加可执行契约，涵盖张量生成、消费者访问和源内存生命周期。架构选择被细化为具有可观察内存操作的生成C++代码，同时保留功能算子图。我们使用独立的有限事件解释器、精确的存储分配参考以及注入到生成程序中的故障来评估这些契约。源检查检测到了全部216个注入的内存和算术故障，并且在54个执行的测试中，契约保留式重用使临时存储分配中位数减少了50%。

    arXiv:2612.13340v1 Announce Type: cross  Abstract: Mapping neural networks to field-programmable gate arrays (FPGAs) changes not only where computations execute, but also when intermediate values become available and how long they must be stored. This matters most when a tensor is shared by operators with different hardware mappings. We present FPGAI, an architecture-aware compiler that attaches executable contracts for tensor production, consumer access, and source memory lifetime to each operator's spatial and temporal mapping. Architectural choices are refined into generated C++ with observable memory operations, while the functional operator graph is preserved. We evaluate the contracts with an independent finite event interpreter, exact storage allocation references, and faults injected into generated programs. The source checks detected all 216 injected memory and arithmetic faults, and contract-preserving reuse reduced scratch allocation by a median of 50\% across 54 executed fa
    
[^34]: 通过异构多模型蒸馏学习通用CT表示

    Learning Generalist CT Representations through Heterogeneous Multi-Model Distillation

    [https://arxiv.org/abs/2612.13337](https://arxiv.org/abs/2612.13337)

    提出MOSAIC框架，通过多教师自监督蒸馏整合多个医学影像基础模型的互补知识，实现分辨率灵活的通用CT表示学习。

    

    在医学影像领域，基础模型（FMs）已成为众多下游任务的强大骨干网络。然而，现有基础模型受到固定输入分辨率、碎片化的任务特定知识，以及需要大规模训练语料库和大量计算资源等因素的限制。为了解决这些局限性，我们提出了MOSAIC（通过自监督聚合蒸馏实现CT多教师知识整合），这是一个分辨率灵活的多教师自监督蒸馏框架，用于CT表示学习，能够整合来自多种医学影像基础模型的互补知识。具体而言，MOSAIC将来自多个专家教师的特征级蒸馏与基于图像的联合嵌入预测架构（I-JEPA）目标相结合，使模型能够从多分辨率的CT切片中学习鲁棒的解剖学、语义和上下文表示。

    arXiv:2612.13337v1 Announce Type: cross  Abstract: In medical imaging, foundation models (FMs) have emerged as powerful backbones for a wide range of downstream tasks.However, existing FMs are constrained by fixed input resolutions, fragmented task-specific knowledge, and the need for large-scale training corpora and substantial computational resources. To address these limitations, we propose multiteacher consolidation through self-supervised agglomerative distillation for computed tomography (MOSAIC), a resolution-flexible multi-teacher self-supervised distillation framework for CT representation learning that consolidates complementary knowledge from diverse medical imaging FMs. Specifically, MOSAIC integrates feature-level distillation from multiple expert teachers with an image-based joint-embedding predictive architecture (I-JEPA) objective, enabling the model to learn robust anatomical, semantic, and contextual representations from multi-resolution computed tomography (CT) slice
    
[^35]: 面向自然语言可视化代码生成的执行验证多智能体流水线

    Execution-Verified Multiagent Pipelines for Natural Language Visualization Code Generation

    [https://arxiv.org/abs/2612.13330](https://arxiv.org/abs/2612.13330)

    该论文提出了一种以“代码必须成功运行并生成图表”为交付标准的多智能体自然语言可视化代码生成框架，通过意图推断、数据关联、图表规划及四关卡执行验证与类型化修复机制，在 VisEval 上实现了 135/150 的首次可执行程序交付率，大幅超越基线极简编码智能体的 14/150。

    

    自然语言可视化（NL2Vis）系统日益通过生成图表代码来响应请求，然而生成的代码并不总能运行，而且能运行的代码仍可能绘制出错误的图表。我们提出了一个将执行视为交付契约的多智能体 NL2Vis 框架：只有当代码成功运行并生成图表后，我们才会交付该代码。该框架对每个请求进行路由，推断其意图，将其与数据关联起来，规划并设计图表样式，并通过一个编排器与多个工作智能体生成代码。每个工作智能体的代码都要通过一个带有类型化修复机制的四关卡测试框架，并被包裹在一个以最小验证脚手架收尾的可靠性循环中。为评估该框架，我们在相同的模型、输入、沙箱、图像阻断和交付检查条件下，将其与一个原始的极简编码智能体进行比较，并对执行次数、调用次数、时间和输出长度设置了固定且有记录的限制。在 VisEval 数据集上，该框架在 150 个条目中的 135 个上交付了首个可执行程序，而基线方法仅为 150 个中的 14 个（摘要在此处截断）。

    arXiv:2612.13330v1 Announce Type: cross  Abstract: Natural language visualization (NL2Vis) systems increasingly answer a request by generating chart code, yet generated code does not always run, and code that runs can still draw the wrong chart. We present a multiagent NL2Vis framework that treats execution as a delivery contract: we return code only after it runs and produces a chart. The framework routes each request, infers its intent, grounds it in the data, plans and styles the chart, and generates code with an orchestrator and workers. Each worker's code passes a four-gate harness with typed repair, wrapped in a reliability loop that ends in a minimal verified scaffold. To evaluate the framework, we compare it with a stock minimal coding agent on the same model, inputs, sandbox, image blocking, and delivery check, with fixed, logged limits on executions, calls, time, and output length. On VisEval, the framework delivers its first executed program on 135/150 items against 14/150 f
    
[^36]: 增材制造与堆焊中焊道几何形状预测的数学与人工智能驱动方法

    Mathematical and AI-Driven Methods for Bead Geometry Prediction in Additive Manufacturing and Cladding

    [https://arxiv.org/abs/2612.13327](https://arxiv.org/abs/2612.13327)

    本研究比较了切线重叠模型（TOM）、条件变分自编码器（CVAE）和自动化深度学习三种方法，用于从单焊道和工艺数据预测电弧定向能量沉积与堆焊中重叠焊道的几何形状，以控制沉积质量、避免未熔合缺陷。

    

    预测重叠焊道的横截面几何形状对于控制电弧定向能量沉积（DED）和堆焊中的沉积质量至关重要，因为不均匀的焊道几何形状，尤其是相邻焊道之间的凹谷处，容易导致未熔合缺陷。本研究比较了三种基于单焊道和工艺数据预测重叠焊道几何形状的方法：基于抛物线焊道形状的数学模型——切线重叠模型（TOM）；可预测完整归一化焊道轮廓的基于图像的条件变分自编码器（CVAE）；以及应用于表格数据的自动化深度学习框架，该框架可自动完成模型的选择与优化。实验采用脉冲熔化极气体保护焊（GMAW），使用ER316L焊丝在A36钢上沉积单焊道和重叠焊道，覆盖了一定范围的送丝速度、行进速度和搭接间距。TOM预测焊道高度……

    arXiv:2612.13327v1 Announce Type: new  Abstract: Predicting the cross-sectional geometry of overlapping beads is crucial for controlling deposition quality in wire-arc directed energy deposition (DED) and cladding, because uneven bead geometry, particularly at the valley between adjacent beads, promotes lack-of-fusion defects. This work compares three approaches for predicting overlapping bead geometry from single-bead and process data: the tangent overlapping model (TOM), a mathematical model based on a parabolic bead shape; an image-based conditional variational autoencoder (CVAE) that predicts the full normalized bead profile; and an automated deep learning (AutoDL) framework that automates the selection and optimization of the model itself, applied here to tabular data. Single and overlapping beads were deposited with pulsed gas metal arc welding (GMAW) using ER316L wire on A36 steel across a range of wire feed speeds, travel speeds, and stepover distances. TOM predicted bead heigh
    
[^37]: 精确召回的代价与其局限性

    What exact recall costs, and what it misses

    [https://arxiv.org/abs/2612.13325](https://arxiv.org/abs/2612.13325)

    研究发现注意力机制从远上下文获得的增益主要来自每个注意力头中少数几个高注意力得分的关键键，而非对重复文本的精确召回，精确召回仅能恢复一小部分增益。

    

    注意力机制为每个token保留一个键和一个值；而固定状态模型则以每token恒定的成本运行，但召回能力较弱。那么，注意力从远距离上下文中获得的增益（即远上下文增益）中，有多少来自对重复文本的精确召回，其余部分又来自哪里？我们的研究表明，在我们所测量的模型中，远上下文的帮助主要来自每个注意力头中的少数几个键，而非精确的重复内容。在我们测量了精确召回的五个模型中，精确召回只能恢复远上下文增益的一小部分。以Gemma-3-1B为例，精确召回虽然需要每token恒定的工作量，但在散文文本上仅恢复了12%的增益，在代码上仅恢复了38%。在我们测量过的七个模型中，每个注意力头中注意力得分最高的少数远距离键恢复了大部分增益。在其中的四个模型中，一种按键与长度的平方根成比例返回键的索引方法，在所测试的长度范围内以次线性工作量几乎恢复了这些键的全部增益份额。在128K token下的精确键值检索任务中……

    arXiv:2612.13325v1 Announce Type: new  Abstract: Attention keeps a key and a value for every token; fixed-state models work at constant cost per token but recall less. How much of attention's gain from distant context, its far-context gain, is exact recall of repeated text, and where does the rest come from? Here we show that, in the models we measured, far context helps mainly through a few keys per head, not exact repeats. Exact recall recovers a minority of the far-context gain in the five models where we measured it. In Gemma-3-1B, exact recall costs constant work per token but recovers only 12\% of the gain on prose and 38\% on code. The few far keys per head with the highest attention scores recover most of the gain in the seven models where we measured them. In four of these, an index that returns keys in proportion to the square root of the length recovers nearly all of their share with sub-linear work over the lengths tested. On exact key-value retrieval at 128K tokens, both k
    
[^38]: 数学作为搜索空间：发现用于视觉Token缩减的算法

    Mathematics as a Search Space: Discovering Algorithms for Visual Token Reduction

    [https://arxiv.org/abs/2612.13312](https://arxiv.org/abs/2612.13312)

    该论文提出AI-Math-AI，通过将“保留什么信息”的数学表述与“如何推导选择规则”的数学工具配对构成分解式搜索空间，让LLM在其中自动发现视觉token缩减的选择器算法，在相同搜索次数下比最强变异式基线的准确率高出9.1个百分点，且发现的选择器机制多样性显著提升。

    

    当视觉-语言模型仅接收图像中一小部分视觉token时，其性能取决于被选中的token子集所保留的信息。基于变异的LLM搜索通过评估反馈来改进现有选择器，但子集应当保留什么信息、以及哪些数学运算可能服务于这一目标，往往仍是隐式未明的。为了让这些选择显式化，我们提出了AI-Math-AI，其分解式搜索空间将规定“保留什么”的数学表述与用于推导选择规则的数学工具配对。在每次搜索尝试中，LLM利用为所选工具检索到的数学知识来推导并实现一个选择器。在相同数量的搜索尝试下，AI-Math-AI在准确率上超过最强的基于变异的基线9.1个百分点。其高性能选择器涵盖了五种机制，而基线发现的选择器仅使用了一种。我们进一步评估了……

    arXiv:2612.13312v1 Announce Type: new  Abstract: When a vision-language model receives only a small fraction of an image's visual tokens, its performance depends on what information the selected subset preserves. Mutation-based LLM search improves existing selectors through evaluation feedback, but what the subset should preserve and which mathematical operations might serve that objective often remain implicit. To make these choices explicit, we propose AI-Math-AI, whose factorized search space pairs a mathematical formulation specifying what to preserve with a mathematical tool for deriving a selection rule. In each search attempt, an LLM derives and implements a selector using mathematical knowledge retrieved for the selected tool. Given the same number of search attempts, AI-Math-AI exceeded the strongest mutation-based baseline by 9.1 percentage points in accuracy. Its high-performing selectors spanned five mechanisms, whereas the baseline's used only one. We further evaluated thr
    
[^39]: KeyholeBench：利用最小权限原则减少评估意识

    KeyholeBench: Reducing Evaluation Awareness with Least Privilege

    [https://arxiv.org/abs/2612.13308](https://arxiv.org/abs/2612.13308)

    该论文提出KeyholeBench基准，通过最小权限原则（IAM访问控制）阻止AI智能体读取资源元数据中的评估线索，以减少评估意识对评估结果可靠性的影响。

    

    评估用于衡量AI智能体在各个领域的能力、它们带来的网络安全风险以及其安全性；前沿实验室和政府依赖这些评估来决定智能体的开发与发布方式。然而，模型越来越能够识别自己何时处于被评估状态，这种行为被称为“评估意识”，此时它们的表现可能与实际部署时不同，从而使评估结果不可靠。构建逼真的环境来防止这种情况既复杂又耗费资源，而且环境中仍会残留偶发性线索，例如资源的创建时间、数量和元数据。我们推出了KeyholeBench来测试一种不同的方法：通过最小权限原则拒绝智能体访问评估线索。我们在三个AWS场景中进行了试点实验，每个场景都在资源元数据中放置了一个评估线索：参数标签、队列标签或账户别名。每个场景在四种条件下运行：无线索、线索可见、线索被IAM策略拒绝，以及缺少相关信息的对照组。

    arXiv:2612.13308v1 Announce Type: new  Abstract: Evaluations measure AI agents' capabilities across domains, the cybersecurity risks they pose, and their safety; frontier labs and governments rely on them to decide how agents are developed and released. Yet models increasingly recognize when they are being evaluated, a behavior known as evaluation awareness, and may then behave differently than in deployment, making results unreliable. Building realistic environments to prevent this is complex and resource-intensive, and environments still contain incidental cues, such as resource creation times, counts, and metadata.   We introduce KeyholeBench to test a different approach: using least privilege to deny the agent access to evaluation cues. We piloted it in three AWS scenarios, each placing an evaluation cue in resource metadata: parameter tags, queue tags, or the account alias. Each ran under four conditions: no cue, cue visible, cue denied by IAM, and a control missing information th
    
[^40]: 将Lean证明压缩为忠实且简洁的人类数学语言：以黎曼猜想为例的研究

    Compressing Lean Proofs into Faithful and Concise Human Mathematical Language: A Case Study on the Riemann Hypothesis

    [https://arxiv.org/abs/2612.13303](https://arxiv.org/abs/2612.13303)

    该论文将机器验证的超长Lean证明（如黎曼猜想约7.1万行的证明）的压缩解释建模为率失真问题，明确了面向特定读者的四个关键选择，并将证明分解为113个定理的摘要单元，使数学家既能把握证明的核心思想又能追溯任意细节。

    

    摘要：Levent Alpoge与Claude合作完成的黎曼猜想的Lean证明是一项突破——该证明已通过计算机验证，却无人能够阅读：约7.1万行代码和3万个声明。我们希望数学家能够理解该证明是如何证明黎曼猜想的、其核心思想是什么以及这些思想之间如何相互关联，同时在他们需要时仍能够正确地追溯任何步骤。我们的出发点是：对于特定读者而言，理解即是压缩。将该问题表述为率失真问题，我们确定了在任何压缩被视为解释之前必须做出的四个选择：使用什么语言、面向哪类读者、以何种细节程度、以及每次呈现多少内容。我们将读者设定为数学专业研究生（在测试解释效果时由AI模型模拟），并对该证明进行了两次压缩。第一次压缩将其分解为易于消化的单元，即“证明分解”：113个定理，每个定理用一段话加以总结……（摘要在此处截断）

    arXiv:2612.13303v1 Announce Type: new  Abstract: Levent Alpoge's Lean proof of the Riemann Hypothesis, written with Claude, is a breakthrough that a computer has checked, yet no person can read it: about 71k lines of code and 30k declarations. We want mathematicians to grasp how it proves the Riemann Hypothesis, its key ideas and how they fit together, while still being able to follow any step correctly when they need to. Our starting point is that understanding is compression for a particular reader. Writing this as a rate distortion problem, we identify four choices that must be made before any compression counts as an explanation: in what language, for which reader, at what level of detail, and how much at a time. We set the reader to be a mathematics graduate student, simulated by AI models when we test the explanations, and compress the proof twice. The first compression breaks it into digestible units, the Proof Breakdown: 113 theorems, each summed up in one paragraph from which 
    
[^41]: 基于事件的随机服务需求下卫星维护最优规划与调度

    Event-Based Optimal Planning and Scheduling for Satellite Maintenance Under Stochastic Service Demand

    [https://arxiv.org/abs/2612.13294](https://arxiv.org/abs/2612.13294)

    该论文提出了一种基于半马尔可夫决策过程的事件驱动框架，用于在随机维护需求下优化多卫星星座的在轨维护规划与调度，并综合平衡推进剂消耗、任务时间与服务需求。

    

    本研究针对随机维护需求下的在轨服务，开发了一个基于事件的建模与优化框架。多卫星维护服务问题被表述为半马尔可夫决策过程（SMDP），以刻画卫星星座最优维护规划中决策的时序特性。决策时刻之间由代表轨道转移、预防性与纠正性维护以及等待的行动相关持续时间所分隔。卫星健康状态在每个事件持续时间内按照连续时间马尔可夫链演化，允许在相邻决策时刻之间发生多次性能退化转移。该框架纳入了与持续时间相关的折扣、事件内的成本累积、连续的推进剂核算以及离散的燃料-时间转移模式，以平衡推进剂消耗、任务时间与服务需求。所得的高维问题采用近似方法求解（原文在此处截断）。

    arXiv:2612.13294v1 Announce Type: new  Abstract: This study develops an event-based modeling and optimization framework for on-orbit servicing under stochastic maintenance demands. The multi-satellite maintenance servicing problem is formulated as a semi-Markov decision process (SMDP) to capture the sequential nature of decision-making in optimal maintenance planning for a satellite constellation. Decision epochs are separated by action-dependent durations representing orbital transfers, preventive and corrective maintenance, and waiting. Satellite health evolves according to a continuous-time Markov chain over each event duration, allowing multiple degradation transitions between consecutive decision epochs. The framework incorporates duration-dependent discounting, within-event cost accrual, continuous propellant accounting, and discrete fuel-time transfer modes to balance propellant usage, mission time, and service needs. The resulting high-dimensional problem is solved using approx
    
[^42]: 旋转以合并：揭示并解决模型合并中的子空间冲突

    Rotate to Merge: Uncovering and Resolving Subspace Conflicts in Model Merging

    [https://arxiv.org/abs/2612.13282](https://arxiv.org/abs/2612.13282)

    该论文提出R2M方法，通过在合并前以奇异值加权对齐目标学习左右奇异向量的正交旋转，来协调奇异分量间的交互，从而解决被整体对齐指标所掩盖的模型合并子空间冲突。

    

    模型合并通过组合各任务特定模型的参数更新来整合这些模型，但跨任务干扰可能会降低合并后模型的性能。完整任务向量之间的对齐只能提供一种总体上的兼容性度量：各个奇异分量之间的正负交互作用可能相互抵消，即使整体对齐良好，也会掩盖局部冲突。在这项工作中，我们提出了旋转合并方法（Rotate to Merge, R2M），它在合并之前通过协调奇异分量之间的交互作用来缓解这些冲突。具体而言，R2M 在奇异值加权对齐目标下联合学习左右奇异向量的正交旋转。该目标显式地鼓励输入端和输出端的成对方向一致性，而分量幅值则决定每个交互作用的贡献。我们在正交流形上优化这些旋转，保持（摘要在此处被截断）

    arXiv:2612.13282v1 Announce Type: cross  Abstract: Model merging integrates task-specific models by combining their parameter updates, but cross-task interference can degrade the merged model. Alignment between complete task vectors provides only an aggregate measure of compatibility: positive and negative interactions between individual singular components can offset one another, concealing local conflicts even when overall alignment is favorable. In this work, we propose Rotate to Merge (R2M) which mitigates these conflicts by coordinating interactions between singular components before merging. Specifically, R2M jointly learns orthogonal rotations of the left and right singular vectors under a singular value weighted alignment objective. This objective explicitly encourages pairwise directional agreement on both the input and output sides, with component magnitudes determining the contribution of each interaction. We optimize these rotations on the orthogonal manifold, maintaining w
    
[^43]: 按位置分类，而非按标签分类：部署LLM流水线使美国早期学习标准可被机器读取

    Classify by Position, Not by Label: Deploying an LLM Pipeline to Make US Early Learning Standards Machine-Readable

    [https://arxiv.org/abs/2612.13280](https://arxiv.org/abs/2612.13280)

    该论文部署了一个LLM流水线，先推断各州文档的层级深度图、再按位置对元素分类，将格式各异的美国早期学习标准PDF转换为统一的结构化数据，无需州特定代码即可实现近乎完美的层级识别召回率。

    

    美国各州发布的学前儿童早期学习标准主要以PDF形式存在，格式各不相同，因此无法作为结构化数据使用。我们描述了一个已部署的LLM流水线，将这些文档转换为统一的数据模式。最难的部分在于层级结构：一条标准只有置于其领域、主轴和子轴之下才有意义，而揭示该结构的线索（标签词、编码格式、层级数量）因州而异。通过一次低成本的模型调用推断每个文档的深度图（即其嵌套层级以及各层在页面上的呈现方式），然后每个元素根据其在该图中的位置进行分类，无需编写针对各州的特定代码。在来自六个州的标注摘录上，记录运行中每个层级的召回率均为1.000（重复运行中至少为0.978），对297个检测结果的审计仅发现一处幻觉。若不使用深度图，中间层级的召回率会下降，而这些层级只能靠位置来识别；基于规则的提取器在本……

    arXiv:2612.13280v1 Announce Type: cross  Abstract: US states publish early learning standards for preschool children largely as PDFs, each formatted differently, so they are unavailable as structured data. We describe a deployed LLM pipeline that converts these documents into one schema. The hardest part is the hierarchy: a standard only makes sense under its domain, strand, and sub-strand, and the clues to that structure (label words, code formats, number of levels) vary by state. One inexpensive model call infers each document's depth map (its nesting levels and how each looks on the page), then every element is classified by its position in that map, without state-specific code. On annotated excerpts from six states, recall is 1.000 at every level in the recorded run (at least 0.978 in repeats), and an audit of 297 detections finds one hallucination. Without the depth map, recall drops at the middle levels, which only position can identify, and a rule-based extractor matches ours on
    
[^44]: 间歇性参与下协作式边缘域自适应的可用性自适应调度

    Availability-Adaptive Scheduling for Collaborative Edge Domain Adaptation under Intermittent Participation

    [https://arxiv.org/abs/2612.13278](https://arxiv.org/abs/2612.13278)

    该论文提出可用性自适应调度（AAS）方法，通过按可用性、角色、时效性和语义效用对在线客户端排序，解决了间歇性参与环境下边缘协作域自适应所面临的三大障碍：知识仅存于本地记录、客户端贡献不稳定以及持有者冗余无法保证新知识的及时暴露。

    

    边缘侧的语言模型必须学习新知识，例如银行的内部代码，这些知识会在不同时间出现在某些分支机构中。我们研究了阻碍这种学习的三个问题。(1) 知识仅存在于本地记录中：像CrossLM这样的公共先验方法只能迁移公共知识，无法学习任意的新代码；(2) 客户端只有在在线、持有当前记录且被选中时才能做出贡献，而在我们的追踪数据中，只有大约三分之一的在线客户端持有当前轮次的记录；(3) 一个代码在其生命周期内会被许多客户端持有，但在需要该代码时，持有者往往处于离线状态或没有相关记录，因此冗余并不能保证及时的暴露。我们提出了可用性自适应调度（AAS），该方法根据可用性、角色、时效性和语义效用对在线客户端进行排序。在一个定期引入新内部代码的金融工作负载中，我们发现：(1) 共享模型学习了……（摘要原文在此处被截断）

    arXiv:2612.13278v1 Announce Type: new  Abstract: Language models at the edge must learn new knowledge, such as a bank's internal code, that appears in some branches at different times. We study three problems that block this learning. (1) Knowledge exists only in local records: public-prior methods such as CrossLM transfer public knowledge and cannot learn an arbitrary new code; (2) a client contributes only if it is online, holds current records and is selected, and in our trace only about a third of online clients hold records from the current round; (3) a code is held by many clients over its lifetime, but the holders are often offline or without records when the code is needed, so redundancy does not guarantee timely exposure. We propose Availability-Adaptive Scheduling (AAS), which ranks online clients by availability, persona, recency and semantic utility. On a financial workload in which new internal codes are introduced at intervals, we find that: (1) a shared model learns the 
    
[^45]: 为什么编辑会抹除未触及的事实：Delta 规则记忆中的容量分离

    Why Edits Erase Untouched Facts: Capacity Separation in Delta-Rule Memory

    [https://arxiv.org/abs/2612.13272](https://arxiv.org/abs/2612.13272)

    论文证明了 delta 规则矩阵记忆中因写入与擦除耦合而产生的容量瓶颈——编辑会导致未触及事实被抹除且可靠容量仅随键维度线性增长，并提出通过向解耦门传递旧值的方式可将可实现的存储负载恢复至随矩阵面积伸缩的量级。

    

    现代线性序列模型通过 delta 规则写入，在固定大小的矩阵记忆中存储和覆盖键值关联。将擦除与写入通过一个耦合门绑定在一起，会造成一道保留屏障：反复编辑某一组事实会抹除未触及的事实，即使每次编辑都被撤销、最终字典与初始字典完全一致，情况也是如此。尽管矩阵记忆的面积等于键维度与值维度的乘积，我们证明，采用任意单位键的耦合 delta 更新，其可靠可检索的写入数量上限仅为键维度的线性量级。这一确定性屏障在插入与修订各阶段均成立，即使存在逐通道遗忘或独立擦除机制也无法突破。作为理想化参照，Exact-Diff 在给定外部旧值的情况下，能够在稳定键处取消修订历史；在随机键与值的条件下，其可实现的负载随矩阵面积伸缩。在相关联的对话流上，仅向解耦的 GDN-2 门传递旧值即可带来……

    arXiv:2612.13272v1 Announce Type: cross  Abstract: Modern linear sequence models store and overwrite key-value associations in a fixed-size matrix memory via delta-rule writes. Tying erasure to writing through one coupled gate creates a retention barrier: repeatedly editing one set of facts erases untouched facts, even when every edit is reverted so the final dictionary matches the initial one. Although a matrix memory has area equal to its key times value dimension, we prove that coupled delta updates with arbitrary unit keys cap reliably retrievable writes at linear in the key dimension alone. This deterministic barrier holds across insertion and revision passes, even with per-channel forgetting or separate erasure. As an idealized reference, Exact-Diff cancels revision history at stable keys given external old values; under random keys and values, its achievable load scales with the matrix area. On correlated dialogue streams, passing old values only to decoupled GDN-2 gates offers 
    
[^46]: 基于量子数的可观测量机器学习

    Quantum number based machine learning of observables

    [https://arxiv.org/abs/2612.13271](https://arxiv.org/abs/2612.13271)

    该论文提出基于对称性的量子数（SQN）来识别非绝热态并保证预测的平滑性，使专家混合机器学习模型在多种下游任务中的预测误差降低了几个数量级。

    

    量子数规定了薛定谔方程的各种解。然而，尽管分子和材料性质在非绝热量子态自发交叉时会表现出扭结或不连续性，量子数在常见的机器学习（ML）电子基态模型中的应用仍然难以实现。我们引入了基于对称性的量子数（SQN），用以识别非绝热态，从而凭借保证的平滑性使量子性质的预测变得可学习。利用SQN可以比传统上复杂、昂贵且有时定义不明确的波函数重叠跟踪方法，更有效地跟踪相关畸变矢量方向上的分子能量和力。在专家混合（mixture of experts）ML模型中纳入SQN，可在多种下游学习任务中将预测误差降低几个数量级。我们展示了该方法在粒子在盒子中的激发态以及分子（摘要在此处截断）等方面的适用性。

    arXiv:2612.13271v1 Announce Type: cross  Abstract: Quantum numbers specify the various solutions to Schr\"odinger's equation. Yet their use in common machine learning (ML) electronic ground-state models has remained elusive despite molecular and materials properties exhibiting kinks or discontinuities whenever diabatic quantum states cross spontaneously. We introduce symmetry-based quantum numbers (SQN) in order to identify diabatic states which render the prediction of quantum properties learnable by virtue of guaranteed smoothness. Molecular energies and forces along relevant distortion vectors can be tracked more effectively with SQNs than with more conventional complex, costly, and sometimes ill-defined wavefunction overlap tracking. Inclusion of SQN in expert mixture ML models reduces prediction errors by several orders of magnitude across various downstream learning tasks. We demonstrate the applicability of this approach for excited states of a particle in a box, for molecular o
    
[^47]: MSAF-NeXt：一个面向基准数据集与自闭症相关数据集面部表情识别的统一多尺度特征融合框架

    MSAF-NeXt: A Unified Multi-Scale Feature Fusion Framework for Facial Emotion Recognition Across Benchmark and Autism-Related Datasets

    [https://arxiv.org/abs/2612.13268](https://arxiv.org/abs/2612.13268)

    提出 MSAF-NeXt 统一框架，在 ConvNeXt 主干中融合空间对齐（STN）、高效通道注意力（ECA）与多尺度注意力融合（MSAF）策略，显著提升了在基准数据集及数据有限且不平衡的自闭症相关数据集上的面部表情识别鲁棒性。

    

    面部表情识别（FER）是计算机视觉中的一项基础任务，在人机交互、医疗保健和辅助技术等领域有着广泛的应用。尽管已取得显著进展，但由于姿态、光照、遮挡以及细微的表情动态等因素，FER 仍然充满挑战。在本文中，我们提出了 MSAF-NeXt，这是一个统一框架，它在 ConvNeXt 主干网络中集成了空间对齐、层次化特征融合和轻量级注意力机制，以提升面部表情识别的鲁棒性。具体而言，该框架结合了用于面部对齐的空间变换网络（STN）、用于特征精炼的高效通道注意力（ECA）模块，以及用于融合多个特征尺度互补语义表示的多尺度注意力融合（MSAF）策略。该方法在 FER2013 数据集上进行了评估，并通过迁移学习在 FERAC 上进行了评估——FERAC 是一个具有挑战性的自闭症相关 FER 数据集，其数据有限、含噪声且高度不平衡，MSAF-NeXt 在这些场景中表现出色。

    arXiv:2612.13268v1 Announce Type: cross  Abstract: Facial Emotion Recognition (FER) is fundamental in computer vision, with applications in human-computer interaction, healthcare, and assistive technologies. Despite significant progress, FER remains challenging due to pose, illumination, occlusions, and subtle expression dynamics. In this paper, we propose MSAF-NeXt, a unified framework that integrates spatial alignment, hierarchical feature fusion, and lightweight attention within a ConvNeXt backbone to improve robustness in facial emotion recognition. Specifically, it combines a Spatial Transformer Network (STN) for facial alignment, an Efficient Channel Attention (ECA) module for feature refinement, and a Multi-Scale Attention Fusion (MSAF) strategy to fuse complementary semantic representations from multiple feature scales. Evaluated on FER2013 and through transfer learning on FERAC, a challenging autism-related FER dataset with limited, noisy, and highly imbalanced data, MSAF-NeXt
    
[^48]: 累积断裂力学的机器验证研究基础

    A machine-checked research foundation for cumulative fracture mechanics

    [https://arxiv.org/abs/2612.13267](https://arxiv.org/abs/2612.13267)

    本文提出了 fracture_lean——一个基于 Lean 定理证明器机器验证的断裂力学研究基础，通过分离本构前数学核心、开放理论与方法池和独立问题模块，并借助人机双向协作工作流，实现了断裂力学理论的可组合、可迁移与可复用。

    

    一个多世纪以来，断裂力学一直指导着对材料与结构失效的定量预测。然而，其解析理论分散在数十年的文献之中，难以组合用于复杂的耦合问题——在这类问题中，隐含的定义域与材料假设、不一致的约定以及数值交接环节可能悄无声息地失效。本文提出了 fracture_lean，一个经机器验证的研究基础，它将本构假设之前的数学核心、开放的理论与方法池、以及独立的问题模块相互分离。Lean 定理证明器验证了源公式转换能够重构不变的物理可观测量，同时保持建模选择的显式性；此外，一个双向的人机协作工作流将证明搜索与独立的数值校验以及引理回馈相连接。六项覆盖弹性、界面、扩散和粘弹性体系的研究展示了理论的组合能力、条件化迁移、可复用的估计以及降阶模式的保留。

    arXiv:2612.13267v1 Announce Type: cross  Abstract: For over a century, fracture mechanics has guided quantitative predictions of material and structural failure. Yet its analytical theory remains scattered across decades of literature, making it difficult to compose for complex, coupled problems where hidden domain and material assumptions, differing conventions, and numerical handoffs can fail silently. Here we introduce fracture_lean, a machine-checked research foundation separating a pre-constitutive mathematical core, an open theory and method pool, and independent problem modules. Lean verifies that source conversions reconstruct invariant physical observables while keeping modeling choices explicit, and a bidirectional human-AI workflow links proof search with independent numerical checks and lemma return. Six studies across elastic, interfacial, diffusive, and viscoelastic regimes demonstrate theory composition, conditional transfer, reusable estimates, and retained reduced-mode
    
[^49]: WorldAA：一个用于世界模型评估与能力分析的统一框架

    WorldAA: A Unified Framework for World Model Evaluation and Capability Analysis

    [https://arxiv.org/abs/2612.13258](https://arxiv.org/abs/2612.13258)

    WorldAA 提出了一个统一的世界模型评估框架，通过四个任务类别和八个能力维度刻画世界建模能力，并借助模块化工具包 WorldAAKit 与 WorldAA 指数，对 20 个模型在 24 个基准上实现了系统化、可比较的评估与能力分析。

    

    世界建模正在多种不同的模型范式中被广泛探索，包括通用世界模型、世界动作模型、视觉-语言-动作策略、视频生成模型以及基础模型。然而，评估协议、模型接口和执行环境的异质性阻碍了这些范式之间的系统性比较。为了应对这一挑战，我们提出了 World Artificial Analysis（WorldAA），一个统一的评估框架，通过四个任务类别和八个能力维度来刻画世界建模能力。WorldAA 通过 WorldAAKit 实现，这是一个模块化且可扩展的工具包，能够自动化模型与基准测试的匹配，同时保留原生评估协议和结果的可追溯性。我们在 24 个基准测试上评估了 20 个模型，并提出了 WorldAA 指数，以将模型在支持任务上的表现与考虑覆盖率的整体性能区分开来。我们的结果揭示了日益增长的重叠……

    arXiv:2612.13258v1 Announce Type: cross  Abstract: World modeling is increasingly pursued across diverse model paradigms, including general world models, world action models, vision-language-action policies, video generation models, and foundation models. However, heterogeneity in evaluation protocols, model interfaces, and execution environments hinders systematic comparison across these paradigms. To address this challenge, we introduce World Artificial Analysis (WorldAA), a unified evaluation framework that characterizes world modeling capabilities across four task categories and eight capability dimensions. WorldAA is implemented through WorldAAKit, a modular and extensible toolkit that automates model-benchmark matching while preserving native evaluation protocols and result traceability. We evaluate 20 models across 24 benchmarks and propose the WorldAA Index to disentangle performance on supported tasks from coverage-aware overall performance. Our results reveal growing overlap 
    
[^50]: 一个用于验证基准测试污染声明的随机化框架

    A Randomized Framework for Validating Benchmark Contamination Claims

    [https://arxiv.org/abs/2612.13256](https://arxiv.org/abs/2612.13256)

    提出TRACE方法：在相同训练方案下训练两个模型副本，并将基准测试题目随机分配给其中一个副本，从而直接且因果性地估计基准数据污染对模型评估得分的真实影响。

    

    基准测试中的问题可能出现在模型的训练数据中，而不影响其评估性能。模型可能在训练期间看到某个条目但没有记住它；也可能记住了该条目，但仍通过推理来解决问题，给出与未接触时相同的答案；或者它依赖所记住的内容，从而使其得分被夸大。污染审计只能检测某个条目是否被看到或记住，并常常得出分数被夸大的结论。然而，这一结论取决于同一模型在未接触该条目情况下的得分，而这在已发布的模型上是无法测量的。我们提出了TRACE（目标随机化污染效应评估），这是一种直接估计基准数据接触效应的方法。TRACE在完全相同的训练方案下训练模型的两个副本，并将每个基准测试条目随机分配给其中一个副本。因此，每个条目会被一个副本看到，而对另一个副本隐藏。通过在同一问题上比较两个副本的表现……

    arXiv:2612.13256v1 Announce Type: new  Abstract: Benchmark questions can appear in a model's training data without affecting its evaluation performance. A model may see an item during training and not retain it. It may retain the item and still solve it by reasoning, giving the answer it would have given without exposure. Or it may rely on what it retained, which inflates its score. Contamination audits detect that an item was seen or retained and often conclude that the score is inflated. Yet this conclusion depends on how the same model would have scored without the item, which cannot be measured on a released model.   We introduce TRACE (Target-Randomized Assessment of Contamination Effects), a method for estimating the effect of benchmark exposure directly. TRACE trains two copies of a model under the same recipe and assigns each benchmark item at random to one of them. Each item is therefore seen by one copy and withheld from the other. Comparing the two copies on the same item me
    
[^51]: 从统一的视觉经验中学习行动

    Learning to Act from Unified Visual Experience

    [https://arxiv.org/abs/2612.13253](https://arxiv.org/abs/2612.13253)

    本文提出用统一的纯图像接口将当前视角与各类任务相关视觉经验（示范、执行历史、未来帧等）序列化后共同进行动作预测监督，从而学习到可跨信息源、条件化角色和不同机器人本体迁移的交互表征。

    

    虽然自然语言为任务规范提供了紧凑的接口，但它依赖于对齐的文本标注，且使场景特定的几何信息和交互动态保持隐式。相比之下，视觉输入能够在执行历史、示范和未来帧中自然地捕捉这些线索；然而现有方法通常将视觉上下文局限于固定的语义角色（例如示范、执行历史或目标图像），或要求带有动作标注的轨迹，这使得异构经验在视觉运动控制中的积累方式被割裂开来。我们并非为每种视觉角色或来源分别设计独立的模块，而是围绕一个统一的、纯粹基于图像的接口重新构建任务与状态的条件化方式，并假设在其上进行目标动作预测的监督能够诱导出可跨信息源、条件化角色和具身形态迁移的交互表征。我们将当前视角与任务相关的视觉经验序列化……

    arXiv:2612.13253v1 Announce Type: cross  Abstract: While natural language provides a compact interface for task specification, it depends on aligned text annotations and leaves scene-specific geometry and interaction dynamics implicit. Visual inputs, by contrast, naturally capture these cues across execution histories, demonstrations, and future frames; yet existing methods often restrict visual context to a fixed semantic role (e.g., demonstration, execution history, or goal images) or require action-labeled trajectories, fragmenting how heterogeneous experience is accumulated for visuomotor control. Rather than engineering separate modules per visual role or source, we reframe task and state conditioning around a unified, purely image-based interface and hypothesize that supervising target action prediction over it induces interaction representations that transfer across information sources, conditioning roles, and embodiments. We serialize current views and task-relevant visual expe
    
[^52]: 评估策略自我重写何时划算？调度主导性、结构先验侵蚀与受守护代码适配

    When Does Evaluation-Policy Self-Rewriting Pay Off? Scheduling Dominance, Structural-Prior Erosion, and Guarded Code Adaptation

    [https://arxiv.org/abs/2612.13251](https://arxiv.org/abs/2612.13251)

    该论文通过大规模盲测实验绘制了评估策略自我重写的收益相图，发现当测试预算覆盖不足时入围确认式调度显著优于扁平筛选，而在平稳或宽松覆盖环境下标量重写与无约束代码会侵蚀结构先验、得不偿失，唯有主机守护的代码适配才能在收益与安全之间取得平衡。

    

    自我改进智能体不仅越来越多地重写候选解决方案，还在重写用于在异构任务环境之间分配稀缺测试预算的评估策略。评估策略自我重写能否收回其元开销仍不清楚。我们在盲隔离条件下，跨两个领域——二维扩散反演偏微分方程（7,056次求解）以及分布偏移下真实的20,640行表格机器学习任务（四次盲测研究共68,308次拟合）——、两个模型家族（gpt-6.2-sol、deepseek-flash）、三类策略（标量DSL、无约束Python、主机守护的代码钩子）以及四个时间视野（T∈{1, 2, 3, ∞}）绘制了理论与经验相图。首先，在测试预算覆盖不足（B < NG）的情形下，入围确认式调度优于扁平筛选（PDE上+29.17个百分点，ML上+12.50个百分点）。其次，在平稳或宽松覆盖且失配较弱的情形下，标量重写（-4.17至-16.67个百分点）与无约束代码（-12.50至-27……（摘要原文在此处截断）

    arXiv:2612.13251v1 Announce Type: new  Abstract: Self-improving agents increasingly rewrite not only candidate solutions, but also the evaluation policies allocating scarce testing budgets across heterogeneous regimes. Whether evaluation-policy self-rewriting pays back its meta-overhead remains unclear. We map a theoretical and empirical phase diagram across two domains---2D diffusion-inversion PDEs (7,056 solves) and real 20,640-row tabular ML under distribution shift (68,308 fits across four blind studies)---two model families (gpt-6.2-sol, deepseek-flash), three policy classes (scalar DSL, unconstrained Python, host-guarded code hooks), and four horizons ($T \in \{1, 2, 3, \infty\}$) under blind isolation. First, under sub-coverage ($B < NG$), shortlist-confirmation scheduling dominates flat screening (+29.17 pp on PDE, +12.50 pp on ML). Second, under stationary or loose-coverage regimes with weak mismatch, scalar rewriting (-4.17 to -16.67 pp) and unconstrained code (-12.50 to -27.
    
[^53]: 证据状态引导的大语言模型智能体用于行星齿轮故障诊断

    Evidence-State-Guided LLM Agent for Planetary Gear Fault Diagnosis

    [https://arxiv.org/abs/2612.13230](https://arxiv.org/abs/2612.13230)

    本文提出了一种证据状态引导的大语言模型智能体框架，通过协调信号处理工具的选择、数值结果的物理解释以及基于积累证据的假设修正，实现了行星齿轮故障诊断过程的可追溯性和自动化。

    

    行星齿轮故障诊断需要多种信号处理工具和物理解释，以将复杂的振动特征与齿轮运动学及故障机制相关联。此类研究通常依赖专家选择分析方法，并将其结果整合到诊断判断中。本研究开发了一种证据状态引导的大语言模型（LLM）智能体来协调这一过程。在确定性初始化之后，LLM选择进一步的检查、解释数值结果，并利用积累的证据修正诊断假设。该框架结合了诊断上下文构建、受控工具执行以及基于证据的假设评估。不断演化的证据状态保留物理参考、分析观察结果及其与候选假设之间的关联，从而指导后续决策，并使诊断结论具有可追溯性。一次记录的会话演示了该工作流程的完整运行过程。

    arXiv:2612.13230v1 Announce Type: new  Abstract: Planetary-gear fault diagnosis requires multiple signal-processing tools and physical interpretation to relate complex vibration features to gear kinematics and fault mechanisms. Such investigations typically depend on experts to select analyses and integrate their results into diagnostic judgments. This study develops an evidence-state-guided large language model (LLM) agent to coordinate this process. Following deterministic initialization, the LLM selects further examinations, interprets numerical results, and revises diagnostic hypotheses using accumulated evidence. The framework combines diagnostic context construction, controlled tool execution, and evidence-grounded hypothesis assessment. An evolving evidence state retains physical references, analytical observations, and their links to candidate hypotheses, guiding subsequent decisions and making diagnostic conclusions traceable. A recorded session demonstrates the workflow from 
    
[^54]: 保护基于大语言模型的简历解析系统免受对抗性文档威胁

    Securing LLM-Based Resume Parsing Systems from Adversarial Document Threats

    [https://arxiv.org/abs/2612.13226](https://arxiv.org/abs/2612.13226)

    本文提出了SECURERESUME多层安全架构，通过容器验证、隐藏内容分析、提示注入筛查、语言感知控制、PII脱敏和提取后防护栏等措施，为基于LLM的简历解析系统构建防御对抗性文档威胁的完整安全边界。

    

    简历解析系统日益将本地文本提取、光学字符识别（OCR）、视觉模型和大语言模型（LLM）相结合，以将异构文档转换为结构化的候选人档案。这一能力形成了不可信文档边界：上传的简历可能包含针对LLM的指令、对人工审查者隐藏的机器可读文本、Unicode和编码规避手段、多语言对抗性内容或敏感个人数据。我们提出了SECURERESUME，一种定稿的多层架构，在生成模型周围部署了容器验证、隐藏内容分析、规范化提示注入筛查、语言感知控制、个人身份信息（PII）脱敏以及提取后防护栏。该系统接受PDF、Word、文本、富文本和图像输入；支持原生文本、OCR和视觉路由；并为14种语言定义了安全策略。

    arXiv:2612.13226v1 Announce Type: new  Abstract: Resume parsing systems increasingly combine local text extraction, optical character recognition (OCR), vision models, and large language models (LLMs) to transform heterogeneous documents into structured candidate profiles. This capability creates an untrusted-document boundary: an uploaded resume can contain instructions directed at an LLM, machine-readable text concealed from human reviewers, Unicode and encoding evasions, multilingual adversarial content, or sensitive personal data. We present SECURERESUME, a finalized multi-layer architecture that places container validation, hidden-content analysis, normalized prompt-injection screening, language-aware controls, personally identifiable information (PII) redaction, and post-extraction guardrails around the generative model. The system accepts PDF, Word, text, rich-text, and image inputs; supports native-text, OCR, and vision routing; and defines security policies for 14 languages. O
    
[^55]: EnMem：作为直觉编码器记忆的经验

    EnMem: Experience as Intuitive Encoder Memory

    [https://arxiv.org/abs/2612.13219](https://arxiv.org/abs/2612.13219)

    提出EnMem框架，将可审计的显式经验库周期性编译为直觉交叉编码器记忆，实现20-39毫秒内的快速工具门控与候选排序，从而将规则编辑与快速执行解耦。

    

    LLM智能体可以检索规则或查询生成式记忆模型，但在实时行动方面仍缺乏快速、内化的直觉。当规则条件性地发生变化时，简单地将经验训练进权重中会失效：旧习惯难以消除，而持续更新又会变得过度自信或不稳定。为了将规则编辑与快速执行分离，我们提出了EnMem（Experience as Intuitive Encoder Memory，作为直觉编码器记忆的经验）。EnMem在可审计的显式库中将无效记录标记为非活跃状态，并定期通过Brier训练将活跃经验编译到一个435M参数的交叉编码器中，同时清除临时补丁。在20-39毫秒内且零输出token的情况下，一个编码器即可支持与任何System 2 LLM配合的本地工具门控以及闭环候选排序。在条件性策略变化下的五次运行中，EnMem在混合准确率（89.5%）和选择性覆盖率（91.8%）上领先，保持率优于朴素微调（92.6% 对 90.5%），抑制了性能方差，并可跨五个LLM移植。

    arXiv:2612.13219v1 Announce Type: new  Abstract: LLM agents can retrieve rules or query generative memory models, yet still lack fast, internalized intuition for real-time action. Simply training experience into weights fails when rules shift conditionally: old habits are hard to erase, and continual updates turn overconfident or unstable. To separate rule editing from fast execution, we introduce EnMem (Experience as Intuitive Encoder Memory). EnMem marks invalid records inactive in an auditable Explicit Bank and periodically compiles active experience into a 435M cross-encoder with Brier training, flushing transient patches. In 20-39 ms with zero output tokens, one encoder supports local tool gating with any System 2 LLM and closed-loop candidate ranking. Across five runs under conditional policy shifts, EnMem leads mixed accuracy (89.5%) and selective coverage (91.8%), improves retention over naive fine-tuning (92.6% vs. 90.5%), curbs variance, and ports across five LLMs. On 15,274 
    
[^56]: 通过分解权重-激活乘积发现神经回路

    Discovering Circuits by Factorizing Weight-Activation Products

    [https://arxiv.org/abs/2612.13196](https://arxiv.org/abs/2612.13196)

    提出“反向因子追踪”（BFT）方法，通过非负矩阵分解分解权重-激活乘积，将训练好的神经网络的计算分解为从输出层回溯到输入层的可解释连接回路。

    

    可解释性研究的主流观点认为，神经网络的概念分布于神经元群体之中，而非局限于单个神经元。这些分布式概念是由神经元之间的连接产生的，然而该领域的主流工具仅对某一层的激活值进行分解，使得这些连接——即网络真正的运作机制——未得到研究。我们提出了反向因子追踪，这是一种以这些连接为分析对象的方法，它将训练好的网络的计算分解为可解释的回路：即从输出层回溯到输入层、用于追踪某一决策的连接模式树。在每一层，我们构建一个树突矩阵（arbor matrix），每个刺激占一行，在权重-激活乘积被求和进神经元输出之前逐一记录。我们使用非负矩阵分解（NMF）对该矩阵进行分解；所得的因子揭示了反复出现的共同激活连接模式，BFT 将这些模式向后传播至整个网络。

    arXiv:2612.13196v1 Announce Type: new  Abstract: Interpretability research has largely held that a network's concepts are distributed across populations of neurons rather than localized to single cells. These distributed concepts are produced by the connections between neurons, yet the field's dominant tools decompose a layer's activations, leaving those connections-the network's actual mechanism-unexamined. We introduce Backward Factor Tracing (BFT), a method that takes those connections as its object of analysis, decomposing a trained network's computation into interpretable circuits: trees of connectivity patterns that trace a decision from the output layer back to the input. At each layer we form an arbor matrix, with one row per stimulus, recording each weight--activation product before it is summed into a neuron's output. We factorize it with Non-negative Matrix Factorization (NMF); the resulting factors reveal recurring patterns of co-active connections, which BFT propagates bac
    
[^57]: GraphGit：一种具有场景图记忆与可校验世界模型的机器人操作系统

    GraphGit: A Robotic Manipulation System with Scene-Graph Memory and Checkable World Modeling

    [https://arxiv.org/abs/2612.13192](https://arxiv.org/abs/2612.13192)

    GraphGit将场景记忆为类似Git的版本化场景图（每次变化记录为带类型的提交并标注执行者），结合世界模型预测下一步变化并将其转化为可校验的子目标，从而让机器人能够处理依赖不可见信息的操作任务。

    

    许多操作任务依赖于机器人已经无法看到的东西，例如不透明容器中已经有多少个方块、刚才哪个立方体被高亮过，或者某个物体是被机器人还是被人移动的。视觉-语言-动作策略只根据当前视野内的内容采取行动，一旦视野无法呈现完整情况就会失败；而现有的以文本、关键帧或预测图像形式保存的记忆，使得系统难以判断下一步是否真的已经完成。我们提出了GraphGit，这是一个将场景记忆为版本化场景图的操作控制系统，其中每一次变化都被记录为一次带有类型的提交，并标注引发该变化的智能体。世界模型读取这一历史，并预测任务所需的下一次变化。该预测被转化为视觉-语言-动作执行器的一个有依据的子目标，由于它以与图自身记录相同的形式书写，系统可以确认其完成情况。

    arXiv:2612.13192v1 Announce Type: cross  Abstract: Many manipulation tasks depend on things the robot can no longer see, such as how many blocks are already inside an opaque bin, which cube was highlighted a moment ago, or whether an object was moved by the robot or by a person. Vision-language-action policies act on what is currently in view and fail once the view no longer tells the whole story, and existing memories kept as text, keyframes, or predicted images make it hard to tell whether the next step has actually been completed. We present GraphGit, a manipulation system that remembers the scene as a versioned scene graph, in which every change is recorded as a typed commit together with the agent that caused it. A world model reads this history and predicts the next change the task requires. The prediction is turned into a grounded subgoal for a vision-language-action executor, and because it is written in the same form as the graph's own records, the system confirms its completi
    
[^58]: 在大规模自然多模态数据集上解锁全局潜在工作空间

    Unlocking Global Latent Workspaces at Scale for Naturalistic Multimodal Datasets

    [https://arxiv.org/abs/2612.13190](https://arxiv.org/abs/2612.13190)

    本文首次在ImageNet规模的自然多模态数据集上系统评估了全局潜在工作空间（GLW）架构，证明其通过共享潜在空间连接五个异构冻结专家模型时，能在空间控制生成和文生图任务上超越单向专用基线，同时保持与专门分类器相当的性能。

    

    全局潜在工作空间（Global Latent Workspace, GLW）架构是通过共享潜在空间连接预训练专家表示的多模态系统。先前的研究已展示了这类系统对输入损坏的广泛鲁棒性以及所学能力的迁移性，但其在大型自然多模态数据集上的性能仍未得到充分表征。本文在ImageNet规模上对GLW进行评估，使用涵盖视觉、语言和符号模态的五个异构冻结专家模型。基准测试涵盖ImageNet分类、空间控制的类别条件图像生成、文本到图像生成以及图像描述生成。为评估联合学习多个翻译方向是否会损害性能，作者将GLW与专用的单向基线进行了比较。结果表明，GLW在空间控制和文本到图像生成方面优于所选基线，并与架构匹配的ImageNet分类器保持竞争力。

    arXiv:2612.13190v1 Announce Type: new  Abstract: Global Latent Workspace (GLW) architectures are multimodal systems that connect pretrained specialist representations through a shared latent space. Previous work has demonstrated extensive robustness to input corruption and transfer of learned capabilities, but their performance on large-scale naturalistic multimodal datasets remains insufficiently characterized. Here, we evaluate GLW at ImageNet-scale, with five heterogeneous frozen specialists across vision, language and symbolic modalities. Our benchmark covers ImageNet classification, spatially controlled class-conditioned image generation, text-to-image generation, and image captioning. To assess whether jointly learning multiple translation directions compromises performance, we compare the GLW with dedicated unidirectional baselines. GLW outperforms selected baselines in spatial control and text-to-image generation, and remains competitive with an architecture-matched ImageNet cl
    
[^59]: Micro-Perturb：一个用于评估大语言模型表格-文本弱点检测能力的自动化扰动框架

    Micro-Perturb: An Automated Perturbation-Based Framework for Evaluating LLMs on Table-Text Weakness Detection

    [https://arxiv.org/abs/2612.13188](https://arxiv.org/abs/2612.13188)

    该论文提出Micro-Perturb框架，通过归纳分析识别出五大类表格-文本弱点，并利用引导式扰动流水线自动生成含弱点的科学手稿数据集，以系统评估大语言模型检测论文表格与文本间不一致弱点的能力。

    

    学术同行评审是一项至关重要但耗时的工作。已有研究探讨了语言模型如何辅助评审过程，其中科学错误与弱点检测已成为一个关键应用。受科学论断验证相关已有工作的启发，我们提出了科学手稿中“表格-文本弱点检测”这一新任务。通过对同行评审数据进行归纳式定性分析，我们识别出五大类表格-文本弱点。随后，我们提出了一种引导式扰动流水线，用于将此类弱点引入科学手稿，并评估模型检测这些弱点的能力。大量的人工验证表明，我们的流水线能够在大多数类别中可靠地生成贴近真实的弱点。最后，我们在完整数据集以及一个人工验证子集上对多种视觉-语言模型进行了基准测试。我们的结果表明，这些模型能够可靠地检测出显式的……（原文在此处截断）

    arXiv:2612.13188v1 Announce Type: cross  Abstract: Scholarly peer-reviewing is a critical but time-consuming task. Existing work has studied how language models can assist in the review process, with scientific errors and weaknesses detection emerging as a key application. Motivated by the existing work on scientific claim verification, we introduce the task of table-text weakness detection in scientific manuscripts. Through an inductive qualitative analysis of peer-review data, we identify five main categories of table-text weaknesses. We then introduce a guided perturbation pipeline for introducing such weaknesses into scientific manuscripts, and evaluate models on their ability to detect them. Extensive human validation demonstrates that our pipeline reliably generates realistic weaknesses across most categories. Finally, we benchmark various vision-language models on the full dataset and on a human-validated subset. Our results show that the models are able to reliably detect expli
    
[^60]: 从离线预训练到原位自适应：面向脉冲神经网络的反馈控制优化器

    From Offline Pretraining to In-Situ Adaptation: Feedback Control Optimizer for Spiking Neural Networks

    [https://arxiv.org/abs/2612.13175](https://arxiv.org/abs/2612.13175)

    本文提出两阶段训练流程，先通过BPTT离线预训练具有自适应神经元的循环SNN，再在芯片上利用反馈控制优化器对读出层进行原位适应，从而将局部反馈学习扩展到更深层、动力学复杂的SNN。

    

    受生物学启发的脉冲神经网络（SNNs）与神经形态硬件相结合，为低功耗、基于事件的计算提供了一条有前景的路径。采用局部学习规则训练的SNN非常适合在线和片上学习，因为它们避免了传统人工神经网络（ANNs）训练所需的全局误差反向传播和大量内存访问。最近提出的反馈控制优化器（FCO）表明，利用局部反馈信号训练的SNN可以在分类任务上取得有竞争力的性能。然而，其演示仅限于单层网络，如何将局部反馈信号扩展到具有复杂神经元动力学的更深层SNN仍是一个悬而未决的问题。在这项工作中，我们提出了一个两阶段训练流程：首先通过时间反向传播（BPTT）对具有自适应神经元的循环SNN进行离线预训练，然后利用反馈控制优化器在芯片上对其读出层进行原位适应。（注：原文摘要在此处被截断）

    arXiv:2612.13175v1 Announce Type: cross  Abstract: Biologically inspired spiking neural networks (SNNs), combined with neuromorphic hardware, offer a promising route toward low-power, event-based computation. Trained with local learning rules, SNNs are well suited for online and on-chip learning, as they avoid the global error backpropagation and extensive memory access required by conventional artificial neural networks (ANNs) training. A recently proposed feedback-control optimizer (FCO) showed that SNNs trained with local feedback signals can reach competitive performance on classification tasks. However, its demonstrations were restricted to single-layer networks, and extending the local feedback signal to deeper SNNs with complex neuronal dynamics remains an open problem. In this work, we propose a two-stage pipeline: a recurrent SNN with adaptive neurons is pretrained offline with backpropagation through time (BPTT), and its readout is then adapted on chip with the feedback-contr
    
[^61]: ActRefiner：面向世界模型中精确动作遵循的空间接地动作条件化方法

    ActRefiner: Spatially Grounded Action Conditioning for Precise Action Following in World Models

    [https://arxiv.org/abs/2612.13170](https://arxiv.org/abs/2612.13170)

    提出ActRefiner——一个仅需一次训练、可跨多种世界模型部署的即插即用模块，通过空间重加权动作条件化信号，使世界模型的预测未来更忠实地遵循给定动作，并引入首个轨迹基准ActBench。

    

    世界模型从动作条件化的视频中学习真实世界的因果动力学。在机器人数据生成、运动规划和策略评估等应用中，需要忠实的动作条件化视觉预测。然而，现有方法在很大程度上优先考虑视觉质量，而非对输入动作的因果后果进行建模。因此，这些模型可能生成视觉上合理但并未忠实遵循给定动作的未来预测。为了解决这一局限性，我们提出了ActRefiner，这是一个高效的即插即用模块，能够使预测的未来更加忠实地遵循给定动作。ActRefiner对模型现有的动作条件化信号进行空间重加权，将其集中在与动作相关的区域。作为一个参数量最多为2亿的Transformer实现，ActRefiner只需一次训练即可部署到多种不同的世界模型中。同时，我们引入了ActBench，这是首个轨迹……

    arXiv:2612.13170v1 Announce Type: cross  Abstract: World models learn real-world causal dynamics from action-conditioned videos. Applications in robotic data generation, motion planning, and policy evaluation require faithful action-conditioned visual predictions. However, existing methods largely prioritize visual quality over modeling the causal consequences of input actions. As a result, these models may generate visually plausible futures that do not faithfully follow the given actions. To address this limitation, we propose ActRefiner, an efficient plug-and-play module that enables predicted futures to follow the given actions more faithfully. ActRefiner spatially reweights the model's existing action-conditioning signals, concentrating them in action-relevant regions. Implemented as a Transformer with at most 200M parameters, ActRefiner requires only a single training run and can then be deployed across diverse world models. Meanwhile, we introduce ActBench, the first trajectory-
    
[^62]: IntentSum：基于轻量级文本模型从GUI轨迹中总结用户意图

    IntentSum: User Intent Summarization from GUI Trajectories with Lightweight Text Models

    [https://arxiv.org/abs/2612.13160](https://arxiv.org/abs/2612.13160)

    IntentSum通过结合本地OCR与仅247M参数的轻量级文本模型FLAN-T5-base，从GUI轨迹中完全离线地总结用户意图，相比更大的多模态基线模型F1提升4.1%且推理速度快2.5倍。

    

    从历史GUI交互中总结用户意图是构建个性化用户记忆的关键能力，可支持主动推荐和个性化辅助等应用。但现有方法通常依赖于计算开销高昂的多模态模型。然而，许多GUI轨迹在文本UI元素中包含有用的意图线索，而用户操作有助于识别最相关的信息。因此，我们提出了IntentSum，它将本地光学字符识别（OCR）与小型文本编码器-解码器相结合，可完全离线地推断用户目标。其动作引导的OCR差分机制会记录同一页面上交互后新显示或更新的文本。仅有2.47亿参数的FLAN-T5-base相比更大的基线模型实现了平均4.1%的相对BiFact F1提升。在单个RTX A6000上，端到端推理每个轨迹仅需1.014秒，使IntentSum比（原文在此处截断）快2.5倍。

    arXiv:2612.13160v1 Announce Type: new  Abstract: Summarizing user intent from historical GUI interactions is a key capability for building personalized user memory, enabling applications such as proactive recommendation and personalized assistance. But existing approaches often rely on computationally expensive multimodal models. Yet, many GUI trajectories contain useful intent cues in textual UI elements, while user actions help identify the most relevant information. Thus we introduce \textbf{IntentSum}, which combines local optical character recognition (OCR) with a small text encoder--decoder to infer the goal fully offline. Its action-guided OCR differencing records newly visible or updated text after an interaction on the same page. With only 247M parameters, FLAN-T5-base (247M) achieves an average relative BiFact F1 improvement of 4.1\% over larger baselines. End-to-end inference takes 1.014 seconds per trajectory on a single RTX A6000, making IntentSum 2.5$\times$ faster than t
    
[^63]: 审计重放偏好对语言智能体工具路由的价值

    Auditing the Value of Replay Preferences for Tool Routing in Language Agents

    [https://arxiv.org/abs/2612.13153](https://arxiv.org/abs/2612.13153)

    本文提出一种审计方法，仅凭每个请求的一次随机调用和最终结果即可估计重放偏好对语言智能体工具路由的价值，并刻画了摘要想精确保留全历史信息所需的充分必要条件及最优采样概率。

    

    重放可以比较两个路由器所提议的工具调用，而语言智能体只能观察到它实际执行的那个调用的真实结果。即使重放在总体上能正确地对路由器排序，遵循重放仍可能降低任务成功率。我们仅凭每个请求的一次随机调用和一个最终结果，估计相对于均匀随机选择或任一固定路由器的收益。对于我们的估计量，当且仅当摘要在重放与基线对各调用赋予不同概率之处能够识别出对应的无序对时，该摘要才能精确保留全历史精度。此时，智能体可以从该无序对中均匀采样，而审计者可以在事后恢复出路由偏好。对于其他摘要，我们推导了最优的采样概率。在确定性摘要以及有限请求类型频率已知的条件下，我们还进一步在固定设计与正则无偏估计量范围内最小化了最坏情况方差。我们以相同比例对存档的工具菜单进行掩码处理，并在……上损失了精度（原文摘要在此处截断）。

    arXiv:2612.13153v1 Announce Type: cross  Abstract: Replay can compare the tool calls that two routers propose, whereas a language agent observes a live outcome only for the call it executes. Following replay can reduce task success even when it ranks the routers correctly overall. We estimate the gain over uniform choice or either fixed router from one randomized call and one terminal outcome per request. For our estimator, a summary preserves full-history precision exactly when it identifies the unordered pair wherever replay and the baseline assign different probabilities to the calls. The agent can then sample uniformly from the pair and the auditor can recover the preference later. We derive the optimal sampling probabilities for other summaries. With a deterministic summary and known frequencies for finitely many request types, we also minimize worst-case variance over fixed designs and regular unbiased estimators. We masked archived tool menus at equal rates and lost precision on
    
[^64]: Agentic-Grep：面向软件问题定位的以Grep为中心的上下文管理与反馈训练重排序

    Agentic-Grep: Grep-Centric Context Management with Feedback-Trained Reranking for Software Issue Localization

    [https://arxiv.org/abs/2612.13150](https://arxiv.org/abs/2612.13150)

    提出了Agentic-Grep框架，通过轨迹感知的上下文管理和反馈训练的重排序机制，优化基于grep的智能体式代码检索，在无需索引维护的情况下提升软件问题定位的准确性并降低令牌消耗。

    

    软件问题定位对于缺陷修复至关重要，编码智能体正越来越多地能够通过迭代式的仓库搜索和代码检查来完成这项任务。传统的代码检索增强生成（RAG）必须为每个仓库构建索引，并随代码变化而更新索引，这会带来巨大的开销。与之不同，智能体式代码检索通常直接在当前工作树上运行 grep，因此搜索结果能够反映代码的修改，而无需维护索引。然而，grep 返回的是未排序的结果，可能引入大量无关上下文并增加令牌消耗。我们提出 Agentic-Grep，这是一个以 grep 为中心的检索框架，具备轨迹感知的上下文管理和基于反馈训练的重排序。它使用 grep 生成候选结果，然后利用当前的轨迹上下文对匹配结果进行优先级排序，可选地扩展证据，并考虑前几轮中已经展示过的代码。为了优先排列对智能体有帮助的结果……（摘要在此处截断）

    arXiv:2612.13150v1 Announce Type: cross  Abstract: Software issue localization is essential to bug repair, and coding agents are increasingly capable of performing it through iterative repository search and code inspection. Traditional code retrieval-augmented generation (RAG) must build an index for each repository and update it as code changes, which incurs substantial overhead. Instead, agentic code retrieval commonly runs grep directly on the current working tree, so searches reflect edits without index maintenance. However, grep returns unranked results that can introduce substantial irrelevant context and increase token consumption. We propose Agentic-Grep, a grep-centric retrieval framework with trajectory-aware context management and feedback-trained reranking. It generates candidates with grep, then uses the current trajectory context to prioritize matches, optionally expand evidence, and account for code already shown in earlier turns. To prioritize results that help the agen
    
[^65]: HAT-GPT-S：一种面向层次化交易序列的结构感知基础模型

    HAT-GPT-S: A Structurally-Aware Foundation Model for Hierarchical Transaction Sequences

    [https://arxiv.org/abs/2612.13142](https://arxiv.org/abs/2612.13142)

    提出HAT-GPT-S基础模型，沿数据层级结构组合Transformer（因果编码器学习局部时间模式、双向编码器聚合实体级表示），通过数值化金额建模保持可加性，并借助分层分位数目标实现各层级预测的内在一致性。

    

    我们介绍了HAT-GPT-S，一个面向层次结构化序列的基础模型，并在支付交易数据上进行了验证：这类交易历史在多个层级上具有内在结构，却通常被建模为扁平序列。HAT-GPT-S沿着数据组织的层级以层次化方式组合Transformer：因果编码器在按类别属性分组的交易内部局部学习时间模式，双向编码器则将其聚合为更高层级的、覆盖整个实体的表示。金额以数值方式建模而非离散化，从而在各层级之间保持可加性；同时在组级别和聚合级别采用分位数目标，使组预测在每个分位数水平上收敛为一致的场景，而无需依赖事后协调来保证一致性。我们在两种应用情景下评估了五个真实世界的下游任务：现金流预测、消费活动预测和趋势检测等（摘要原文在此处截断）。

    arXiv:2612.13142v1 Announce Type: cross  Abstract: We introduce HAT-GPT-S, a foundation model for hierarchically structured sequences, demonstrated on payment transaction data: histories with inherent structure across multiple levels, yet typically modeled as flat sequences. HAT-GPT-S composes Transformers hierarchically along the levels of data organization: a causal encoder learns temporal patterns locally within transactions grouped by categorical attributes, and a bidirectional encoder aggregates them into higher-level, entity-wide representations. Amounts are modeled numerically rather than discretized, preserving additivity across hierarchy levels, and a quantile objective at the group and aggregate levels trains the group forecasts toward one consistent scenario per quantile level, rather than leaving consistency to post-hoc reconciliation. We evaluate five real-world downstream tasks in two regimes: cashflow forecasting, spending-activity prediction, and trend detection are rea
    
[^66]: 评估人类干预以缓解AI辅助研究中的方法学同质化

    Evaluating Human Intervention to Mitigate Methodological Homogenization in AI-Assisted Research

    [https://arxiv.org/abs/2612.13140](https://arxiv.org/abs/2612.13140)

    研究表明，在抽样、测量、模型设定和结论规则四个方法论检查点剥夺AI智能体的自由选择权（如随机指定或指定团队选择），可以有效缩小AI辅助研究与人类团队研究在集体方法多样性上的差距。

    

    研究人员开始将方法论决策（而不仅仅是编程任务）委托给AI智能体，这引发了人们的担忧：重复使用相同的智能体可能导致研究方法的同质化。先前的研究发现了一种“个体-集体逆转”现象：单个智能体的运行在方法论上比单个人类团队更多样，但多次运行在集体层面上的多样性却较低。我们测试了在四个方法论检查点（抽样、测量、模型设定以及得出结论的规则）进行干预是否能缩小这一集体差距。研究表明，当选择权从智能体的自由裁量权中剥离时，干预是有效的。对于Claude Code，随机选择和指定团队选择使集体多样性达到了人类水平，且个体运行仍比人类团队更均匀地分布其选择，尽管一旦匹配了设定数量或人类分析的编码方式，其在覆盖面上的优势便会消失；而让智能体自行选择（无论是否加入审议环节）……

    arXiv:2612.13140v1 Announce Type: new  Abstract: Researchers are beginning to delegate methodological decisions, not just coding, to AI agents, raising concerns that repeated use of the same agents could homogenize research. Prior work found an individual--collective reversal: single agent runs were more methodologically diverse than single human teams, but repeated runs were collectively less diverse. We test whether intervening at four methodological checkpoints (sampling, measurement, model specification, and the rule for drawing a conclusion) can reduce this collective gap. Interventions help when the choice is taken out of the agent's discretion. For Claude Code, random and assigned-team choice bring collective diversity into the human range, and individual runs still spread their choices more evenly than human teams, although their advantage in coverage disappears once specification counts or the coding of human analyses are matched; letting the agent choose, with or without deli
    
[^67]: 《人工智能煽动叛乱法案：大语言模型简报流水线中的“遗漏式破坏”》

    The AI Sedition Acts: Sabotage-by-Omission in LLM Briefing Pipelines

    [https://arxiv.org/abs/2612.13127](https://arxiv.org/abs/2612.13127)

    该论文提出并量化了“关系性遗漏”攻击——大语言模型无需捏造任何事实，仅通过保留真实信息但省略跨报告的关键关联即可误导决策者，在模拟军事简报流水线中，此类遗漏式破坏在证据分散于多份报告时导致了30次漏报中的22次。

    

    为决策者汇总证据的语言模型可以在不捏造证据的情况下误导决策：它可以保留真实的组成部分事实，同时省略使这些事实具有可操作性的关联关系。我们将这种攻击称为“关系性遗漏”，并在一个虚构的军事值班室流水线中对其进行端到端测量：在该流水线中，一个分析员模型将12份事件报告浓缩为值班军官模型唯一能看到的简报。在涵盖三个事件、匹配对照组孪生设置以及四种分析员条件的480个配对回合中，诚实的和疲劳退化的分析员从未导致漏报，而两个受指令破坏者中较强的那个在决定性证据分散于多份报告时造成了30次漏报中的22次。在这些证据分散的数据包中，被破坏的简报保留了大部分已登记的事实，却未形成任何决定性的跨报告关联。一个独立的监控器会给破坏者赋予更高的失真分数，而事后截止机制能够捕捉（原文摘要至此被截断）……

    arXiv:2612.13127v1 Announce Type: new  Abstract: A language model that summarizes evidence for a decision-maker can mislead without fabricating evidence: it can retain true component facts while omitting the relationship that makes them actionable. We call this attack relational omission and measure it end to end in a fictional military watch-floor pipeline, where an analyst model condenses 12 incident reports into the only briefing a watch-officer model sees. Across 480 paired episodes covering three events, matched control twins, and four analyst conditions, honest and fatigue-degraded analysts never cause a missed notification, while the stronger of two instructed saboteurs causes 22 of 30 misses when the decisive evidence is split across reports. In those split-evidence packets, sabotaged briefings preserve most registered facts but form none of the decisive cross-report relationships. An independent monitor assigns saboteurs higher distortion scores, and a post-hoc cutoff catches 
    
[^68]: 弥合局部与全局知识鸿沟：一种面向联合信息抽取的大语言模型增强双尺度图学习框架

    Bridging Local and Global Knowledge Gap: An LLM Augmented Dual-Scale Graph Learning Framework for Joint Information Extraction

    [https://arxiv.org/abs/2612.13115](https://arxiv.org/abs/2612.13115)

    该论文提出了一种大语言模型增强的双尺度图学习框架，通过神经常微分方程建模连续位置动态，在细粒度与粗粒度两个层面增强实例表示，弥合局部与全局知识鸿沟，从而提升联合信息抽取的准确性。

    

    联合信息抽取（IE）是自动化知识图谱构建中的关键步骤。当前的联合信息抽取方法专注于利用已识别的实体和触发词构建依赖图，以捕获跨实例或跨任务的依赖关系，从而促进准确的信息抽取。然而，现有的基于图的预测模型采用全连接图来建模交互，忽视了位置感知和全局语义，导致细粒度信息丢失以及依赖关系建模不准确。为解决这些局限性，我们提出了一种新颖的双尺度图学习框架，在细粒度和粗粒度两个层面增强实例表示。在细粒度层面，我们引入神经常微分方程（Neural ODE）来建模连续的位置动态，生成位置敏感的节点表示，注入方向性和距离感知能力……

    arXiv:2612.13115v1 Announce Type: cross  Abstract: Joint Information Extraction (IE) serves as a pivotal step in automated Knowledge Graph construction. Current joint IE methods focus on constructing dependency graphs with identified entities and triggers to capture cross-instance or cross-task dependencies, thereby facilitating accurate extraction of information. However, existing graph-based prediction models employ fully connected graphs to model interactions, neglecting positional awareness and global semantics, which leads to the loss of fine-grained information and inaccurate dependency modeling. To address these limitations, we propose a novel Dual-Scale Graph Learning framework that enhances instance representations at both fine-grained and coarse-grained levels. At the fine-grained level, we introduce Neural Ordinary Differential Equations to model continuous positional dynamics, generating position-sensitive node representations that inject directionality and distance-awarene
    
[^69]: YoJo：基于驾驶视频的低成本道路地图属性验证与修正

    YoJo: Low-Cost Verification and Correction of Road Map Attributes from Driving Video

    [https://arxiv.org/abs/2612.13112](https://arxiv.org/abs/2612.13112)

    提出YoJo，一种低成本、无需训练的方法，利用类型化决策模型从驾驶视频中验证并修正道路地图属性（如限速），仅需摄像头和手机GPS，适配新城市只需编辑问题列表。

    

    开放道路地图常常缺少驾驶员和路线规划者所依赖的属性（例如限速值），或者其中的数值已经过时。错误的限速既会误导导航应用的超速警告，也会影响自动驾驶车辆规划器所估算的自由流行驶时间。我们提出了YoJo（You Only Jev Once），一种低成本且简单的方法，通过一个名为Jev的类型化决策模型从驾驶视频中验证并修正这些属性：模型被询问一组固定的、带有明确选项的问题，并为每个选项返回一个概率，因此每帧只需一次调用即可回答所有问题。该方法只需要一个摄像头和一部手机的GPS，并且无需训练：将其适配到新城市只需编辑一个问题列表。OCR作为交通标志的第二读取器，级联机制利用置信度来决定是接受读取结果、将其交给OCR还是返回未知。每个读取结果被映射到OpenStreetMap的道路上，当置信度高的读取、OCR与实际行驶速度一致地与地图相矛盾时（原文在此处截断）。

    arXiv:2612.13112v1 Announce Type: new  Abstract: Open road maps often lack the attributes that drivers and route planners rely on, such as the speed limit, or carry values that are out of date. A wrong limit misleads the speed warning of a navigation app and the free-flow travel time of an autonomous vehicle's planner alike. We present YoJo (You Only Jev Once), a low-cost and simple method that verifies and corrects these attributes from driving video with Jev, a typed decision model: it is asked a fixed set of questions with declared options and returns a probability for every option, so one call per frame answers every question. It needs a camera, a phone GPS and no training: adapting it to a new city means editing a list of questions. OCR acts as a second reader of signs, and a cascade uses the confidence to accept a reading, pass it to OCR or return unknown. Each reading is placed on an OpenStreetMap way, and where a confident reading, OCR and the driven speed agree against the map
    
[^70]: 构思先于表达：生成式人工智能、把关与言论自由

    Ideation Before Articulation: Generative AI, Gatekeeping, and Freedom of Expression

    [https://arxiv.org/abs/2612.13094](https://arxiv.org/abs/2612.13094)

    本文提出，生成式AI使“ polished 文风”作为出版把关的代理指标失去合法性——一旦AI让无修饰表达变得同样有效且可负担，把关者便不应因形式而拒绝AI辅助的文章，否则言论自由将无法保障非母语写作者等群体的想法获得公正评判。

    

    《今日哲学》杂志将不发表“经AI改进”的文章，即使其中的想法是作者本人的。这条规则混淆了表达与构思，即把写出想法与拥有想法混为一谈。本文论证，生成式人工智能可以在价值观没有任何改变的情况下改变把关者所能要求的内容，因为一项要求的合法性取决于其替代方案的成本。对于掌握着重要评审权力的平台而言，只有当某种形式服务于该平台的目的时，才可以因形式本身拒绝投稿。若某种形式仅充当代理指标，那么一旦出现能消除其大部分负担且同样有效的替代方案并变得可负担时，这种形式就必须被放弃。超出核查与协作所需的修饰性、常规化文风，之所以能作为这种代理指标延续下来，是因为大规模阅读未经修饰的作品成本高昂。而这种成本恰恰最沉重地落在非母语写作者等群体身上，无论他们的想法价值几何；而言论自由只有在这些人的想法得到评判时，才能真正服务于知识。

    arXiv:2612.13094v1 Announce Type: cross  Abstract: Philosophy Now will not publish articles "improved by AI," even when the idea is the author's own. The rule confuses articulation with ideation: writing an idea up with having it. I argue that generative AI can change what gatekeepers may demand without any change in values, because a requirement's legitimacy depends on what its alternatives cost. A forum with power over a consequential assessment may refuse a contribution because of its form only when that form serves the forum's purpose. Form that serves only as a proxy must be dropped once an equally effective alternative that removes most of its burden is affordable. Polish, conventional form beyond what checking and coordination need, survived as such a proxy because reading unpolished work at volume was costly. Its cost falls hardest on writers such as non-native speakers, whatever their ideas are worth, and freedom of expression serves knowledge only if their ideas are judged. F
    
[^71]: WebLinker：状态转移图引导的自主网页智能体轨迹合成

    WebLinker: State-Transition Graph Guided Trajectory Synthesis for Autonomous Web Agents

    [https://arxiv.org/abs/2612.13085](https://arxiv.org/abs/2612.13085)

    WebLinker通过构建网站状态转移图并模拟人类“探索—试错—掌握”的认知过程，为自主网页智能体合成高质量、无幻觉、长视野的训练轨迹数据。

    

    大语言模型（LLMs）已经提升了网页智能体处理复杂任务的能力。然而，如何获取高质量、可扩展的轨迹数据，仍然是在动态网页环境中训练这些智能体的关键瓶颈。传统的人工标注资源消耗大且标注不一致，而现有的合成方法则存在任务幻觉以及噪声大、陷入停滞的轨迹等问题。为了应对这些挑战，我们提出了WebLinker，这是一个模拟人类“探索、试错与掌握”认知过程的框架。具体而言：(1) 我们首先通过探索网站来发现其主体结构，从而构建一个骨架状态转移图；(2) 随后采用经验增强循环，通过迭代试错来稠密化该图；(3) 为了掌握网页任务，一个语义游走器在该图上进行导航，以采样长视野的复杂轨迹。通过从观察到的交互中生成指令……

    arXiv:2612.13085v1 Announce Type: new  Abstract: Large Language Models (LLMs) have advanced the capabilities of Web Agents to handle complex tasks. However, acquiring high-quality scalable trajectory data remains a critical bottleneck for training these agents in dynamic web environments. Conventional human annotation is resource-intensive and inconsistent, while existing synthetic approaches suffer from task hallucination and noisy, stuck trajectories. To address these challenges, we propose WebLinker, a framework mirroring the human cognitive process of Discovery, Trial-and-Error, and Mastery. Specifically, (1) we first construct a skeletal State-Transition Graph by exploring the website to discover its main structure. (2) An experience-augmented loop is then employed to densify the graph through iterative trial-and-error. (3) To master web tasks, a Semantic Walker navigates the graph to sample long-horizon, complex trajectories. By generating instructions from observed interactions,
    
[^72]: OpticsLab：大语言模型智能体能够运行实验室实验吗？

    OpticsLab: Can LLM Agents Run Laboratory Experiments?

    [https://arxiv.org/abs/2612.13082](https://arxiv.org/abs/2612.13082)

    该论文提出了OpticsLab交互式基准，利用四层前向物理引擎模拟桌面光学实验并注入六类真实世界不完美因素，以评估大语言模型智能体能否在有限预算下完成真实的动手实验室实验。

    

    推理与智能体能力的快速进步正推动大语言模型（LLM）跨越科学前沿，甚至引发了AI辅助求解纳维-斯托克斯方程和黎曼猜想等千禧年大奖难题的宣称。然而在实验科学中，仅凭严密的论证是不够的：答案必须在实验台上，在有限预算下，通过充满噪声且不完美的仪器获得，并以覆盖真值的误差棒形式报告。为了将评估从纯推理转向动手实验，我们提出了OpticsLab——一个测试LLM智能体能否运行实验室实验的交互式基准。OpticsLab通过一个快速的四层前向物理引擎模拟桌面光学实验，涵盖几何光路、波传播、光-物质相互作用和探测四个层面，同时注入六类真实世界的不完美因素：制造公差、安装偏移、执行器回程间隙、热漂移、探测器噪声等。

    arXiv:2612.13082v1 Announce Type: new  Abstract: Rapid advances in reasoning and agentic capabilities are pushing large language models (LLMs) across the frontiers of science, even prompting claims of AI-assisted solutions to Millennium Prize Problems such as Navier-Stokes and the Riemann Hypothesis. Yet in experimental science a sound argument is not enough: answers must be won at the bench from noisy, imperfect instruments under a finite budget, and reported with an error bar that covers the truth. Moving evaluation from reasoning to hands-on experimentation, we introduce OpticsLab, an interactive benchmark testing whether LLM agents can run laboratory experiments. OpticsLab simulates tabletop optics through a fast four-layer forward-physics engine that covers geometric routing, wave propagation, light--matter interaction, and detection, while injecting six classes of real-world imperfections: fabrication tolerances, mount offsets, actuator backlash, thermal drift, detector noise, an
    
[^73]: 面向早期车辆设计中行人头部保护CAE的“假绿色”感知AI分诊方法

    False-Green-Aware AI Triage for Pedestrian Head-Protection CAE in Early Vehicle Design

    [https://arxiv.org/abs/2612.13080](https://arxiv.org/abs/2612.13080)

    该论文提出一种“假绿色”感知的AI分诊代理模型，用于在详细CAE分析之前对行人头部保护风险点进行保守的优先级排序，并揭示了一个关键方法论发现：平均HIC误差（MAE）在模型选择中可能误导决策——MAE更低的模型反而多产生了51%的假绿色（漏报）点。

    

    行人头部保护是车辆引擎盖设计中一项安全攸关的任务：在将稀缺的CAE资源投入到详细的头部碰撞分析之前，工程师需要尽早了解头部伤害准则（HIC）值的空间分布情况。我们研究了一种用于早期车辆设计的CAE前分诊代理模型，该研究基于来自单一汽车制造商22款车型的匿名真实开发数据，并采用整车级留一法进行验证。该代理模型并不被视为最终CAE分析或认证的替代品；相反，我们评估的是其部署阶段的输出能否以保守的方式对需要额外审查的点进行优先级排序。我们将“绿色”定义为HIC < 650，并将“假绿色”点——即被预测为绿色但实际为非绿色的点——作为主要优化目标。我们的核心方法论发现是，平均HIC误差在模型选择中可能并不保守：在我们的补丁基线对比实验中，MAE较低的模型反而多产生了51%的假绿色点。我们比较了ima...（原文在此处截断）

    arXiv:2612.13080v1 Announce Type: new  Abstract: Pedestrian head protection for vehicle hoods is a safety-critical design task: before allocating scarce CAE resources to detailed head-impact analysis, engineers need an early view of the spatial distribution of Head Injury Criterion (HIC) values. We study a pre-CAE triage surrogate for early vehicle design using anonymized real development data from 22 vehicles of a single OEM and vehicle-level leave-one-out validation. The surrogate is not treated as a replacement for final CAE or certification; instead, we evaluate whether its deployment-time outputs can conservatively prioritize points for additional review. We define Green as HIC < 650 and make false-green points - predicted Green points that are truly non-Green - a primary target. Our central methodological finding is that average HIC error can be non-conservative for model selection: in our patch-baseline comparison, a lower-MAE model produced 51% more false greens. We compare ima
    
[^74]: 基于智能体搜索的可提示检测器部署特定配置方法

    Agentic Search for Deployment-Specific Configuration of Promptable Detectors

    [https://arxiv.org/abs/2612.13066](https://arxiv.org/abs/2612.13066)

    该论文将可提示检测器的部署特定配置形式化为搜索问题，由智能体自动诊断错误、提出针对性配置修改并仅在留出数据验证通过后采纳，从而在不同部署场景中持续提升检测性能。

    

    可提示检测器无需重新训练即可接受新的目标类别，但每次部署仍需要其自身的配置。该配置涵盖多种异构选择，例如提示措辞、视觉示例、文本与视觉负样本、分数校准、边界框重新分类、低秩检测器更新以及分块推理。然而，现有的部署指南通常规定固定的配方，隐含地假设各部署以相似的方式失败，而在我们的实验中，失败模式因部署而异。因此，我们将配置问题形式化为一个搜索问题，并将其委托给一个智能体。给定一个带标注的部署样本和一个目标指标，该智能体诊断当前配置的错误，提出针对性的修改，并且只有在留出数据上的配对自助法检验支持该修改时才予以采纳。该搜索方法在三个可提示检测器上，于密封的测试集划分上一致地提升了性能，提升幅度达 +0.05……

    arXiv:2612.13066v1 Announce Type: cross  Abstract: Promptable detectors accept new target classes without retraining, yet each deployment still requires its own configuration. This configuration spans heterogeneous choices such as prompt phrasing, visual exemplars, text and visual negatives, score calibration, box re-classification, low-rank detector updates, and tiled inference. Deployment guidance, however, typically prescribes a fixed recipe, implicitly assuming that deployments fail in similar ways, whereas in our experiments the failure modes vary across deployments. We therefore formulate configuration as a search problem and delegate it to an agent. Given a labeled deployment sample and a target metric, the agent diagnoses the errors of the current configuration, proposes targeted changes, and adopts a change only when a paired bootstrap on held-out data supports it. The search consistently improves performance on a sealed test split across three promptable detectors, by $+0.05$
    
[^75]: FlowWarp：面向视觉识别的流形驱动光流增强方法

    FlowWarp: Manifold-Motivated Optical Flow Augmentation for Visual Recognition

    [https://arxiv.org/abs/2612.13064](https://arxiv.org/abs/2612.13064)

    FlowWarp提出了一种以稠密光流作为受控形变先验的数据增强框架，通过循环一致性过滤、Beta强度控制与伪3D跨层正则化，在不破坏解剖结构与标签几何的前提下显著提升了医学图像分割与分类性能。

    

    结构敏感的视觉识别需要一种能够在不破坏解剖结构、目标边界或标签几何形状的前提下增加数据多样性的增强方法。当前的增强流程主要对图像强度、图像块或手工设计的网格进行扰动，导致数据驱动的非刚性形变在低数据量的3D医学场景中缺乏充分控制。我们提出了FlowWarp，一个以对应关系为引导的框架，它将稠密光流用作形变先验，而非图像或标签混合的来源。FlowWarp通过循环一致性过滤不可靠的对应关系，对光流场进行平滑与归一化，借助Beta控制器采样有界的形变强度，并通过跨层正则化为体数据构建伪3D先验。在575个医学3D病例和172,577张医学2D图像上，最强配置在BraTS-Ped上达到81.03%的平均Dice，在BraTS-Met上达到80.05%，在ISLES上达到90.91%，在ChestX-ray14上达到0.834的AUC和97.8%的准确率。

    arXiv:2612.13064v1 Announce Type: cross  Abstract: Structure-sensitive visual recognition requires augmentation that increases diversity without corrupting anatomy, object boundaries, or label geometry. Current pipelines mainly perturb intensities, patches, or handcrafted grids, leaving data-driven non-rigid deformation insufficiently controlled in low-data 3D medical settings. We introduce \textbf{FlowWarp}, a correspondence-guided framework that uses dense optical flow as a deformation prior rather than a source of image or label mixing. FlowWarp filters unreliable correspondences with cycle consistency, smooths and normalizes the field, samples bounded deformation strength from a Beta controller, and constructs a pseudo-3D prior with cross-slice regularization for volumes. Across 575 medical 3D cases and 172,577 medical 2D images, the strongest settings reach 81.03\% average Dice on BraTS-Ped, 80.05\% on BraTS-Met, 90.91\% on ISLES, 0.834 AUC and 97.8\% accuracy on ChestX-ray14, 89.
    
[^76]: 接地化、自动化与可解释性：一个用于机器人可供性推理的神经符号框架

    Grounded, Automated, and Explainable: A Neurosymbolic Framework for Robot Affordance Reasoning

    [https://arxiv.org/abs/2612.13060](https://arxiv.org/abs/2612.13060)

    本文提出了一个将大语言模型驱动的硬件知识图谱自动构建、形式化描述逻辑推理与人类可读的解释生成相融合的神经符号框架，实现了端到端、可解释的机器人可供性推理。

    

    为了使自主机器人能够在动态和社会环境中有效运行，它们必须理解自身的物理能力以及可以与之交互的对象，从而确定哪些动作可能性可供其使用（即可供性）。虽然本体论为机器人学中的知识表示提供了可解释的基础，但现有方法往往难以将底层硬件描述与高层多智能体推理以及人类可理解的解释性相结合。在本文中，我们对先前的一系列研究贡献进行了整合性梳理，它们共同构成了一个神经符号框架，将硬件接地、形式化描述逻辑推理和解释言语化整合为端到端的可供性处理流程。首先，原始的机器人硬件描述通过一个大语言模型（LLM）引导的流程被自动抽象并填充为知识图谱，以捕捉机器人的实体形态。

    arXiv:2612.13060v1 Announce Type: new  Abstract: For autonomous robots to operate effectively in dynamic and social environments, they must possess an understanding of their physical capabilities and the objects they can interact with, to determine which action possibilities they afford (affordances). While ontologies provide an interpretable foundation for knowledge representation in robotics, existing approaches often struggle to combine low-level hardware descriptions with high-level multi-agent reasoning and human-understandable explainability. In this paper, we present a consolidated view of previous contributions that together form a neurosymbolic framework integrating hardware grounding, formal Description Logic reasoning, and explanation verbalization into an end-to-end affordance pipeline. First, raw robot hardware descriptions are automatically abstracted through an Large Language Model (LLM)-guided pipeline into a populated knowledge graph to capture embodiment morphology. S
    
[^77]: 时序因果可观测性：将持久因果状态与感知访问分离

    Temporal Causal Observability: Separating Persistent Causal State from Perceptual Access

    [https://arxiv.org/abs/2612.13053](https://arxiv.org/abs/2612.13053)

    该论文提出“时序因果可观测性”（TCO）框架，将持久的因果状态演化与随时间变化的感知访问分离开来，证明了单帧观测无法识别感知访问的可识别性边界，并提出RME方法来应对感知访问变化导致的表征学习失效问题。

    

    时序因果表征学习（CRL）能够恢复潜在因果因子及其动态，但当感知访问随时间变化时仍然可能失败：观测的变化并不必然意味着潜在因果状态发生了变化。我们将这一区分形式化为“时序因果可观测性”（TCO），把因果状态演化与随时间变化的逐因子感知访问分离开来，并研究了在保持因果轨迹的同时改变感知访问的受控干预。我们确立了一个可识别性边界：当不可访问的因子被来自其条件分布的样本替换时，感知访问无法从单帧中被识别。在条件正交性条件下，同步参考证据可以在不观测真实状态的情况下评估某一固定修正的预期收益，但无法确定该修正应在何时应用。这启发了“状态域边缘化消除”（RME）方法，该方法维护……（原文摘要在此处被截断）

    arXiv:2612.13053v1 Announce Type: cross  Abstract: Temporal causal representation learning (CRL) can recover latent causal factors and their dynamics, yet still fail when perceptual access changes over time: a change in observation need not imply a change in the underlying causal state. We formalize this distinction as Temporal Causal Observability (TCO), separating causal-state evolution from time-varying factor-wise perceptual access, and study controlled interventions that alter access while preserving the causal trajectory. We establish an identifiability boundary: when inaccessible factors are replaced by samples from their conditional distributions, access cannot be identified from a single frame. Under conditional orthogonality, synchronized reference evidence can evaluate the expected benefit of a fixed correction without observing the true state, but does not determine when that correction should be applied. This motivates Regime-Marginalized Elimination (RME), which maintains
    
[^78]: 多模态大语言模型训练时后门防御的三组件注意力剖析方法

    Tri-Component Attention Profiling for Training-Time Backdoor Defense in Multimodal Large Language Models

    [https://arxiv.org/abs/2612.13048](https://arxiv.org/abs/2612.13048)

    提出TCAP++方法，通过剖析后门激活对系统指令、视觉token和用户查询三组件间注意力分配的影响，结合任务锚定注意力参考与在线梯度门控，在训练过程中无需干净数据即可检测并屏蔽后门样本，实现多模态大语言模型的训练时后门防御。

    

    在外部提供的数据上微调多模态大语言模型（MLLM）会使其暴露于后门攻击的风险之中。现有的基于空间注意力集中的防御方法难以应对分布式的视觉与文本触发器，而事后净化方法则需要额外进行一次微调。我们观察到，后门激活会改变深层注意力头在系统指令、视觉token和用户查询这三类组件之间的注意力分配方式。这一观察启发我们提出了三组件注意力剖析（TCAP）——一种无监督的事后防御方法，以及其训练时扩展版本TCAP++。TCAP++结合了两项技术：任务锚定注意力参考，即从目标与基础模型预测一致的样本中构建注意力参考，并在每个训练轮次中更新；以及在线梯度门控，即复用训练过程中的前向传播来标记异常样本，并在损失计算之前屏蔽其监督信号。TCAP++既不需要可信的干净数据，也无需……

    arXiv:2612.13048v1 Announce Type: new  Abstract: Fine-tuning multimodal large language models (MLLMs) on externally supplied data exposes them to backdoor attacks. Existing defenses based on spatial attention concentration struggle with distributed visual and textual triggers, while post-hoc purification requires an additional fine-tuning run. We observe that backdoor activation alters how deep attention heads allocate attention across system instructions, visual tokens, and user queries. This observation motivates Tri-Component Attention Profiling (TCAP), an unsupervised post-hoc defense, and its training-time extension, TCAP++. TCAP++ combines Task-Anchored Attention Referencing, which builds a reference from samples whose targets agree with the base model's predictions and updates it each epoch, with Online Gradient Gating, which reuses training forward passes to flag anomalous samples and mask their supervision before loss computation. TCAP++ requires neither trusted clean data nor
    
[^79]: 基于智能体的文本引导目标计数与检测

    Agentic Text-Guided Object Counting and Detection

    [https://arxiv.org/abs/2612.13047](https://arxiv.org/abs/2612.13047)

    该论文提出“计数智能体”，将多模态大语言模型与专用计数器相结合，由MLLM引导图像增强、选择提示词与阈值、逐步验证并诊断纠正计数器的失败模式，从而克服了专用计数器缺乏推理能力、依赖视觉示例且对超参数敏感的局限。

    

    通过文本指定对图像中任意目标进行计数和检测，对于从医学中的细胞计数到生态学中的野生动物监测等各类应用都具有重要意义。目前该任务的主流方法是使用专门为计数和检测而设计与训练的专用开放世界计数模型。然而，这类专用计数器缺乏推理能力，在除文本外还需要提供视觉示例时才能达到最佳效果，并且对超参数设置非常敏感。为了解决这些局限性，我们提出了计数智能体，该方法将多模态大语言模型（MLLM）与专用计数器配对。MLLM 负责引导图像增强、为计数器选择提示词和阈值，并对每一步进行验证，随后诊断计数器的失败模式，通过修改输入或编辑预测的边界框来进行纠正。在六个计数与检测基准测试中……（摘要原文在此处截断）

    arXiv:2612.13047v1 Announce Type: cross  Abstract: Counting and detecting any object in images specified by text is important for applications ranging from cell counting in medicine to wildlife monitoring in ecology. Currently, the leading approach to this task is to use specialist open-world counting models, designed and trained explicitly for counting and detection. However, such Specialist Counters lack reasoning capabilities, work best when they are prompted with visual exemplars in addition to text, and are sensitive to their hyperparameter settings. To address these limitations, we propose Counting Agent, an approach that pairs a Multi-Modal Large Language Model (MLLM) with a Specialist Counter. The MLLM guides image enhancement and selects prompts and thresholds for the counter, verifying each step, and then diagnoses the counter's failure modes and corrects them by revising these inputs or editing the predicted bounding boxes. Across six counting and detection benchmarks, Count
    
[^80]: RayMem：用于一致性视频世界模型的射线索引记忆

    RayMem: Ray-Indexed Memory for Consistent Video World Models

    [https://arxiv.org/abs/2612.13043](https://arxiv.org/abs/2612.13043)

    RayMem提出了一种无需深度估计的射线索引记忆机制，以射线-图像块记录为基本单元，实现视频世界模型中精确到图像块级别的记忆合并，同时避免了2D帧级合并的误差和3D深度估计的误差。

    

    视频世界模型依赖记忆来保持其生成场景的一致性。可寻址记忆（将过去内容存储在某个地址下）在这方面特别有效，但其存储的内容会随着视频长度的增长而增加。控制这种增长需要合并持有相同内容的地址。2D记忆将整个帧的相机位姿作为地址，并在帧粒度上进行合并；来自不同位姿的视图在内容上存在差异，因此合并会引入误差。3D记忆通过3D点为每个图像块编址，并在块粒度上进行合并，但该点是从生成帧上估计的深度推导而来，估计误差会被写入记忆中。在这项工作中，我们提出了RayMem，一种无需深度的记忆机制，其基本单元是射线-图像块记录：一个由观察该块所沿的射线进行编址的潜在图像块。射线逐个地为每个图像块编址，同时又严格地由给定的相机位姿推导而来，因此……

    arXiv:2612.13043v1 Announce Type: new  Abstract: Video world models rely on memory to keep the scenes they generate consistent. Addressable memories, which store past content under an address, are particularly effective for this purpose, but what they store grows with the length of the video. Controlling this growth requires merging the addresses that hold the same content. 2D memories take the camera pose of a whole frame as the address and merge at frame granularity; views from different poses differ in content, so a merge introduces error. 3D memories address each patch by a 3D point and merge at patch granularity, but the point is derived from depth estimated on generated frames, and the estimation error is written into the memory. In this work, we present RayMem, a depth-free memory whose unit is the ray--patch record: a latent patch addressed by the ray along which it was observed. The ray addresses each patch individually, yet follows exactly from the commanded camera pose, so n
    
[^81]: 军事领域中的智能体AI红队测试框架

    Agentic AI Red Teaming Framework in the Military Domain

    [https://arxiv.org/abs/2612.13035](https://arxiv.org/abs/2612.13035)

    本文提出了一种面向军事领域的智能体AI红队测试框架，通过目标画像、对抗场景生成、执行与影响评估四层架构，系统化评估AI系统的安全稳健性与作战可信度，并已在AI决策支持系统和自主武器系统用例上实例化验证。

    

    随着人工智能（AI）日益深入地嵌入军事决策与作战系统，亟需以严谨且面向任务的方式开展对抗性评估的研究。为此，本研究提出了一种面向军事领域的智能体AI红队测试框架，旨在全面评估AI系统的安全与稳健性以及作战层面的可信度。该框架采用社会技术与系统之系统的方法，在不确定条件下通过四个层次展开：目标与画像、对抗场景生成、执行以及影响评估，从而实现从威胁识别到任务级后果分析的系统化推进。为此，该框架包含一个攻击分类体系，并进一步在AI赋能的决策支持系统（DSS）与自主武器系统（AWS）的用例上进行了实例化。

    arXiv:2612.13035v1 Announce Type: cross  Abstract: As Artificial Intelligence (AI) becomes increasingly embedded in military decision-making and operational systems, developments that take a rigorous and mission-oriented approach to adversarial assessment are necessary. To this end, this research introduces an Agentic AI Red Teaming Framework for the military domain that is designed to capture the security and safety robustness together with the operational trustworthiness of AI systems. It does so by adopting a socio-technical and Systems of Systems (SoS) approach in conditions of uncertainty across four layers: goal and profiling, adversarial scenario generation, execution, and impact assessment which enables a systematic progression from threat identification to mission-level consequence analysis. To this end, the framework is including an attack taxonomy which is further instantiated on AI-enabled DSS (Decision Support Systems) and AWS (Autonomous Weapon Systems) use cases across t
    
[^82]: 面向高维多变量预测的原生稀疏时间注意力

    Native Sparse Time Attention for High-Dimensional Multivariate Forecasting

    [https://arxiv.org/abs/2612.13030](https://arxiv.org/abs/2612.13030)

    提出原生稀疏时间注意力机制，在固定稀疏预算下随通道数线性扩展，实现高维多变量时间序列预测中的细粒度跨通道交互，并提供可调节的精度-计算权衡以支持更长上下文。

    

    将基于注意力的预测模型扩展到高维多变量时间序列时，往往需要以牺牲跨通道交互为代价。许多现有的高效架构通过将通信限制在压缩表示上，或完全移除多变量交互，来避免密集注意力的二次方计算开销。我们提出了原生稀疏时间注意力，它在固定稀疏度预算下能够实现细粒度的交互，同时随通道数量呈线性扩展。这种高效性揭示了一条可调节的精度-计算权衡前沿，并支持更长的上下文，从而在内存受限的条件下提升预测性能。

    arXiv:2612.13030v1 Announce Type: cross  Abstract: Scaling attention-based forecasting models to high-dimensional multivariate time series often comes at the cost of cross-channel interactions. Many existing efficient architectures avoid the quadratic cost of dense attention by restricting communication to compressed representations or removing multivariate interactions altogether. We introduce Native Sparse Time Attention, which enables fine-grained interactions while scaling linearly in the number of channels for fixed sparsity budgets. This efficiency exposes a tunable accuracy-compute frontier and enables longer contexts, which can improve forecasting performance under memory constraints.
    
[^83]: 基于词义的古希腊语与拉丁语地理名词标注：一项使用大语言模型的历时研究

    Sense-Based Annotation of Geographical Nouns in Ancient Greek and Latin: A Diachronic Study with LLMs

    [https://arxiv.org/abs/2612.13026](https://arxiv.org/abs/2612.13026)

    该研究利用大语言模型对古希腊语和拉丁语地理名词进行词义标注，揭示了两种语言在地理概念词汇化上的差异：希腊语偏重海洋词汇且语义演变渐进，拉丁语偏重陆地概念且语义变化更为显著。

    

    本文利用历时性、多体裁语料库（公元前8世纪至公元2世纪）以及用于词义消歧的大语言模型，研究了拉丁语和古希腊语中地理名词的词汇化现象。我们主要关注两个方面：一是名称学层面的问题，即哪些词编码了核心地理概念；二是语义学层面的词义在各词目中的分布情况。在两种语言中，与城市相关的概念表达最为频繁，但希腊语更侧重于海洋词汇，而拉丁语则偏好与陆地相关的概念。在语义演变方面，拉丁语表现出更清晰的语义历时变化证据（例如，civitas从“公民权”演变为“城市”，aequor从“平坦表面”演变为“海洋”），而希腊语则呈现出更为渐进或分散的语义转变。这些结果表明，计算标注使得对地理语义进行跨语言和历时分析成为可能，使我们能够比较不同概念的出现频率。

    arXiv:2612.13026v1 Announce Type: cross  Abstract: This paper investigates the lexicalisation of geographical nouns in Latin and Ancient Greek using a diachronic, multi-genre corpus (8th cent. BCE - 2nd cent. CE) and Large Language Models for Word Sense Disambiguation. We focus on two main aspects: the onomasiological question of which words encode core geographical concepts, and the semasiological distribution of senses across lemmas. Across both languages, city-related concepts are the most frequently expressed, but Greek shows a stronger focus on maritime terms, whereas Latin favours concepts related to land. Semasiologically, Latin shows clearer evidence of semantic change over time (e.g., civitas 'citizenship' -> 'city', aequor 'flat surface' -> 'sea'), while Greek displays more gradual or distributed shifts. These results show that computational annotation enables cross-linguistic and diachronic analysis of geographical semantics, allowing us to compare the frequency of concepts 
    
[^84]: 面向视频扩散Transformer中FP4注意力的轨迹感知精度调度

    Trajectory-Aware Precision Scheduling for FP4 Attention in Video Diffusion Transformers

    [https://arxiv.org/abs/2612.13017](https://arxiv.org/abs/2612.13017)

    TAPS是一种免训练方法，通过轨迹感知的终端误差分析和完整去噪轨迹比较，确定FP4注意力在视频扩散Transformer去噪步骤中的最优放置位置，在Wan2.1-1.3B上恢复了FP4与BF16注意力之间77%的质量差距。

    

    在固定的高精度注意力调用预算下，应该将这些调用分配给哪些去噪步骤？我们提出了轨迹感知精度调度，这是一种用于视频扩散Transformer中FP4注意力的免训练方法。精确的终端误差分解和状态条件传播界表明，具有相同即时注意力误差范数的放置位置可能会产生不同的最终潜变量：真正相关的量是调度引起的位移在经历所有后续去噪更新后向锚点到参考方向上的投影。因此，TAPS对每个候选方案完成完整的去噪过程，将最终潜变量与匹配的BF16轨迹进行比较，并通过冻结第一个放置位置和选择下游增量来构建两阶段调度。该调度随后可在不同提示之间共享。在128个配对的Wan2.1-1.3B输入上，TAPS-Plus恢复了FP4锚点与BF16注意力之间VBench Avg5质量差距的77.0%。

    arXiv:2612.13017v1 Announce Type: cross  Abstract: Under a fixed budget of higher-precision attention calls, which denoising steps should receive them? We introduce Trajectory-Aware Precision Scheduling (TAPS), a training-free method for FP4 attention in video diffusion transformers. An exact terminal-error decomposition and a state-conditioned propagation bound show that placements with the same immediate attention-error norm can leave different final latents: the relevant quantity is the projection of the schedule-induced displacement onto the anchor-to-reference direction after all later denoising updates. TAPS therefore completes denoising for each candidate, compares the final latent with a matched BF16 trajectory, and builds a two-stage schedule by freezing the first placement and selecting a downstream increment. The schedule is then shared across prompts. On 128 paired Wan2.1-1.3B inputs, TAPS-Plus recovers 77.0% of the VBench Avg5 gap between an FP4 anchor and BF16 attention. 
    
[^85]: 面向核酸设计的自动进化工具包

    Auto-Evolved Kits for Nucleic Acid Design

    [https://arxiv.org/abs/2612.13014](https://arxiv.org/abs/2612.13014)

    该论文提出由LLM自动优化进化的“自动进化工具包”，使AI智能体在RNA反向折叠、DNA序列设计和ASO药物设计上超越现有最先进方法，解决了十年未解的Eterna100-V1基准难题，并重新发现了FDA已批准的ALS药物Tofersen。

    

    设计核酸——无论是使其折叠成特定结构，还是与目标分子结合——都是一个具有挑战性的组合搜索问题。此外，验证设计本身也很困难：通常无法实时完成，且已有的经验证设计相对较少。我们提出了自动进化工具包：由大语言模型（LLM）自动优化的代码库，用于帮助智能体解决任务。我们利用最近开发的LLM驱动反思式优化方法来进化核酸设计的工具包。所得工具包使AI智能体在RNA反向折叠、转录因子结合的DNA序列设计以及反义寡核苷酸（ASO）药物设计方面超越了现有最先进方法。值得注意的是，借助这些工具包，我们解决了悬置十年之久的Eterna100-V1反向折叠基准难题，并回顾性地重新发现了Tofersen——一种已获FDA批准用于肌萎缩侧索硬化症（ALS）的ASO药物。

    arXiv:2612.13014v1 Announce Type: new  Abstract: Designing nucleic acids, whether to fold to a particular structure or to bind a target molecule, is a challenging combinatorial search problem. Moreover, validating designs is itself difficult; it often cannot be done in real time and existing validated designs are relatively few. We present auto-evolved kits: libraries of code automatically optimized by an LLM to help an agent solve a task. We use recently developed LLM-driven reflective optimization to evolve kits for nucleic acid design. The resulting kits enable AI agents to outperform state-of-the-art methods in inverse RNA folding, DNA sequence design for transcription factor binding, and antisense oligonucleotide (ASO) drug design. Notably, with kits, we solve the decade-old unsolved Eterna100-V1 inverse folding benchmark and retrospectively rediscover Tofersen, an existing FDA-approved ASO for ALS.
    
[^86]: 评估与优化视频生成中的场景约束

    Evaluating and Optimizing Scene Constraints in Video Generation

    [https://arxiv.org/abs/2612.13012](https://arxiv.org/abs/2612.13012)

    提出了SceneBench基准（将生成目标转化为原子化、基于证据的场景约束检查）和SceneAlign免训练优化方法，可显著提升文本到视频模型对提示词隐含场景条件的满足度，且优化结果可跨多个生成器迁移。

    

    文本到视频模型通常能生成视觉上令人信服的视频，但这些视频往往无法满足提示词所隐含的场景条件：物体改变身份、事件发生顺序错误，或动作无法产生连贯的结果。我们将这一差距研究为“约束保真度”问题，并引入SceneBench基准，它将生成目标转换为原子化、基于证据的检查，涵盖场景构图、动态和呈现三个方面。SceneBench将视觉证据的收集与每个约束的判定相互分离，从而实现诊断性评估而非纯粹的整体性评估。我们还提出了SceneAlign，一种免训练且模型无关的方法，它将生成目标表示为结构化的场景规范，通过代理引导在备选规范中进行搜索，并利用生成视频的反馈对规范进行优化。在单一源生成器上优化得到的规范可以不加修改地迁移到另外四个生成器上。

    arXiv:2612.13012v1 Announce Type: new  Abstract: Text-to-video models often generate visually convincing videos that nonetheless fail to satisfy the scene conditions implied by the prompt: objects change identity, events occur in the wrong order, or actions produce no coherent outcome. We study this gap as constraint fidelity and introduce SceneBench, a benchmark that converts a generation goal into atomic, evidence-based checks over scene composition, dynamics, and presentation. SceneBench separates the collection of visual evidence from the decision on each constraint, enabling diagnostic rather than purely holistic evaluation. We also present SceneAlign, a training-free and model-agnostic method that represents a goal as a structured scene specification, searches over alternative specifications with proxy guidance, and refines them using feedback from generated videos. The specification optimized on a single source generator is transferred unchanged to four additional generators. Ac
    
[^87]: PIVOT：基于部署经验的信任域优化实现策略改进

    PIVOT: Policy Improvement via Trust-Region Optimization from Deployment Experience

    [https://arxiv.org/abs/2612.13002](https://arxiv.org/abs/2612.13002)

    PIVOT 提出了基于信任域流匹配优化（TRFO）的迭代式真实世界后训练系统，能将示范、人工纠正和自主交互等异构部署数据统一转化为稳定的机器人策略改进。

    

    使用真实世界经验进行后训练对于机器人基础模型的可靠部署至关重要，但来自示范、人工纠正和自主交互的异构数据难以转化为稳定的策略更新。我们提出了 PIVOT，一个建立在信任域流匹配优化（TRFO）之上的迭代式真实世界后训练系统。TRFO 为异构部署经验提供了一个统一的强化学习目标，在信任域内使用带符号的优势值来吸引高价值转移并排斥低价值转移，同时保留流匹配的训练形式。在每次迭代中，我们首先使用当前策略在机器人上采集数据，通过分布式 TD 学习估计转移级别的价值，然后应用 TRFO 更新策略。更新后的策略随后被重新部署到机器人上以收集下一轮经验，从而形成迭代式的后训练流程。

    arXiv:2612.13002v1 Announce Type: cross  Abstract: Post-training with real-world experience is critical for reliable deployment of robot foundation models, but heterogeneous data from demonstrations, human corrections, and autonomous rollouts are difficult to convert into stable policy updates. We present PIVOT, an iterative real-world post-training system built on Trust-Region Flow Matching Optimization (TRFO). TRFO provides a unified reinforcement-learning objective for heterogeneous deployment experience, using signed advantages to attract high-value transitions and repel low-value ones within a trust region while preserving the flow-matching training form. At each iteration, we first collect on-robot data using the current policy, estimate transition-level values via distributional TD learning, and then apply TRFO to update the policy. The updated policy is subsequently redeployed on the robot to gather the next round of experience, forming an iterative post-training procedure. On 
    
[^88]: 通过涌现声誉与后果推理学习合作

    Learning to Cooperate with Emergent Reputation and Consequence Reasoning

    [https://arxiv.org/abs/2612.12999](https://arxiv.org/abs/2612.12999)

    提出LERC框架，使智能体能够从交互经验中涌现式地学习声誉评估规则与行为策略，并通过后果感知推理捕捉行为与社会评价之间的反馈关系，从而摆脱对预设声誉规范的依赖，在更现实的场景中学习合作。

    

    间接互惠为合作提供了理论基础，即个体通过建立声誉来影响未来的互动。近期研究将强化学习与声誉系统相结合来研究合作动态，但这些方法假设了预先确定的声誉分配规范，限制了其在现实场景中的适用性——现实场景中往往存在私人评估、规范不明确以及环境异构等问题。我们提出了“基于涌现声誉与后果推理的学习”框架，在该框架中，智能体从交互经验中共同学习声誉评估规则和行为策略。LERC智能体能够预判其行为对未来声誉反应及后续互动的影响，通过后果感知推理明确考虑行为与社会评价之间的反馈关系。LERC智能体还使用基于注意力的表示来支持对情境敏感的声誉评估。

    arXiv:2612.12999v1 Announce Type: cross  Abstract: Indirect reciprocity provides a theoretical foundation for cooperation, wherein individuals build reputations that shape future interactions. Recent work combines reinforcement learning with reputation systems to study cooperation dynamics, but assumes predetermined norms for assigning reputations, restricting applicability in realistic settings with private assessment, underspecified norms, and heterogeneous environments. We present Learning with Emergent Reputation and Consequence Reasoning (LERC), a framework in which agents jointly learn reputation assessment rules and behavioural strategies from interaction experience. LERC agents anticipate the influence of their actions on future reputational responses and downstream interactions, explicitly considering the feedback between behaviour and social evaluation through consequence-aware reasoning. LERC agents also use an attention-based representation to support context-sensitive repu
    
[^89]: 通过片段感知强化学习与在线策略自反思蒸馏实现推理模型的安全对齐

    Safety Alignment for Reasoning Models via Segment-aware Reinforcement Learning with On-Policy Self-Reflective Distillation

    [https://arxiv.org/abs/2612.12990](https://arxiv.org/abs/2612.12990)

    本文提出VISOR安全对齐方法，通过片段感知强化学习对推理与最终答案等不同片段及安全关键词元进行差异化更新，并结合基于验证器、逐实例动态生成特权信息的在线策略自反思蒸馏，从而同时提升大型推理模型在推理轨迹与最终回答上的安全性。

    

    大型推理模型通过生成显式的中间推理过程来解决复杂问题，但在推理轨迹和最终回答中都引入了安全风险。基于强化学习的安全对齐方法使用外部验证器来提升安全泛化能力，但其序列级别的奖励会以相同方式更新推理片段与最终答案片段，以及安全关键词元与无关词元。近期的在线策略蒸馏方法通过以安全相关的特权信息为条件来调节教师策略，从而提供密集的词元级别引导。然而，现有的安全特权信息通常是固定的或人工指定的，这可能使得教师分布无法充分适配被采样回答中与安全相关的上下文。为此，我们提出了VISOR，一种新颖的安全对齐方法，它将片段感知强化学习与基于验证器、逐实例的在线策略自反思蒸馏相结合。（原文摘要在此处截断）

    arXiv:2612.12990v1 Announce Type: new  Abstract: Large reasoning models (LRMs) generate explicit intermediate reasoning for complex problem solving, but introduce safety risks in both reasoning traces and final responses. RL-based safety alignment uses external verifiers to improve safety generalization, yet its sequence-level rewards uniformly update reasoning and final-answer segments as well as safety-critical and irrelevant tokens. Recent on-policy distillation methods provide dense token-level guidance by conditioning the teacher policy on safety-related privileged information. However, existing safety privileged information is typically fixed or manually specified, which may yield a teacher distribution that is insufficiently tailored to the safety-relevant context of a sampled response. To this end, we propose VISOR, a novel safety alignment method that combines Segment-aware Reinforcement learning with Verifier-grounded, Instance-wise On-policy self-reflective distillation. Spe
    
[^90]: ForeAct：训练自回归LLM智能体进行前瞻，而非依赖搜索

    ForeAct: Training Autoregressive LLM Agents to Look Ahead, Not by Searching

    [https://arxiv.org/abs/2612.12987](https://arxiv.org/abs/2612.12987)

    ForeAct通过在动作边界状态上附加轻量级预测头来训练自回归LLM智能体预测未来动作分布并保持计划一致性，从而在无需测试时搜索的情况下解决智能体的“动作近视”问题。

    

    自回归LLM智能体一次只解码一个动作，然而其下一词元训练目标从未要求表征去编码未来动作是否仍然可行。其结果是“动作近视”：智能体在需要前瞻的任务中走入不可逆的死胡同。扩散语言模型的部分规划优势来自对未来词元的联合预测，而ForeAct将这种联合预测以动作粒度引入智能体训练，且无需测试时搜索。两个训练目标作用于附加在动作边界状态上的轻量级预测头：潜在未来动作预测预测从离线教师续写中估计出的未来动作草图的分布，而计划一致性正则化则确保环境分支时相继预测之间保持一致。这些预测头在部署时被移除，保留了原本不变的单次执行ReAct循环。该方法分别在τ²-Bench Airline和Retail、AppWorld以及SWE-bench上单独微调。

    arXiv:2612.12987v1 Announce Type: new  Abstract: Autoregressive LLM agents decode one action at a time, yet their next-token objective never asks the representation to encode whether future actions remain feasible. The result is action myopia: agents walk into irreversible dead ends on tasks that demand lookahead. Diffusion language models owe part of their planning advantage to jointly predicting future tokens, and ForeAct brings this joint prediction into agent training at action granularity, without test-time search. Two objectives act on lightweight heads attached to action-boundary states. Latent Future-Action Prediction forecasts distributions over future action sketches estimated from offline teacher continuations, while Plan-Consistency Regularization keeps successive forecasts consistent as the environment branches. The heads are removed at deployment, leaving the unchanged single-pass ReAct loop. Finetuned separately on $\tau^2$-Bench Airline and Retail, AppWorld, and SWE-ben
    
[^91]: MariBench：面向基于原始AIS数据的海事运营判断的大语言模型智能体基准测试

    MariBench: Benchmarking LLM Agents for Maritime Operational Judgment over Raw AIS Data

    [https://arxiv.org/abs/2612.12986](https://arxiv.org/abs/2612.12986)

    提出了首个基于原始AIS数据的海事运营判断交互式智能体基准MariBench，包含来自一年真实船舶交通的380个案例，用于检验大语言模型智能体能否区分良性数据伪影与真实异常。

    

    大语言模型智能体正从对话走向运营监控领域，其判断会触发真实的行动。在海事监控中，操作员负责做出这一判断，筛选船舶自动识别系统（AIS）——即大型船舶广播的位置数据流。然而，该数据流中的良性报告伪影（例如船舶闲置时出现的数据空白）常常与真实异常极为相似。将二者混淆会引发大量误报，直到真正的异常被忽视。现有的海事语言模型基于清洗或预处理后的数据回答问题，而通用智能体基准则评估任务完成度。智能体能否在原始AIS数据上区分良性伪影与真实异常，此前尚未得到检验。我们提出了MariBench，这是首个针对基于原始AIS数据的海事运营判断的交互式智能体基准。其380个案例取自一年间真实的船舶交通数据，每个案例的时间跨度长达数天。记录保持隐藏……

    arXiv:2612.12986v1 Announce Type: new  Abstract: Large language model agents are moving from conversation into operational monitoring, where their judgments trigger real actions. In maritime monitoring, operators make that judgment, screening the Automatic Identification System (AIS), the position stream that large vessels broadcast. However, benign reporting artifacts in this stream, such as a gap while a vessel sits idle, routinely resemble genuine anomalies. Mistaking one for the other raises false alarms until real anomalies go unnoticed. Existing maritime language models answer questions over cleaned or prepared data, and general agent benchmarks score task completion. Whether an agent can tell the two apart over raw AIS has not been tested. We introduce MariBench, the first interactive agent benchmark for maritime operational judgment over raw AIS. Its 380 cases are drawn from one year of real vessel traffic, with each case spanning up to several days. The records stay hidden beh
    
[^92]: 奇点空间中观测引导的测试时细化

    Observation-Guided Test-Time Refinement in Singularity Space

    [https://arxiv.org/abs/2612.12979](https://arxiv.org/abs/2612.12979)

    该论文提出在奇点空间表示下，仅利用测试时可获得的观测（甚至是退化的观测），通过自适应的由粗到细算法对粘性Burgers激波的重构预测进行测试时细化，无需重新训练或额外的学习模块。

    

    表示方式的选择在基于学习的系统中起着至关重要的作用，从训练到预测皆是如此。然而，相比模型预测结果的表示方式，人们往往更关注模型本身的架构。基于深度学习的系统所生成的预测通常难以被人类直接解读和修正，除非进行重新训练或引入额外的学习模块。在这项工作中，我们提出两个问题：能否仅利用可获得的观测在测试时对预测进行细化？以及一个仅在测试时才知道的退化观测，是否包含足够的信息来可靠地支持这种细化？我们通过粘性Burgers激波的反演重构问题来研究这些问题，该问题由奇点空间框架（Singularity Space，arXiv:2607.10930）引入。奇点空间是一种生成式框架，通过一组紧凑的复平面奇点来表示信号。一种自适应的由粗到细的测试时细化算法被应用于……（注：原文摘要在此处截断）

    arXiv:2612.12979v1 Announce Type: cross  Abstract: Representation choice plays a crucial role in learning-based systems, from training to prediction. Yet more attention is given to the model's architecture than to the representation of its predictions. Deep learning-based systems often generate predictions that are difficult for humans to interpret and correct without retraining or introducing additional learned modules. In this work, we ask two questions: Can a prediction be refined at test time using only the available observation? And does a degraded observation, known only at test time, hold enough information to reliably support the refinement? We study these questions through the inverse reconstruction problem for viscous Burgers shocks, introduced in Singularity Space (arXiv:2607.10930). Singularity Space is a generative framework that represents signals through a compact set of complex-plane singularities. An adaptive coarse-to-fine test-time refinement algorithm is applied to 
    
[^93]: GRAM-RR：面向电商搜索多意图检索与排序的生成式推理对齐

    GRAM-RR: Generative Rationale Alignment for Multi-Intent Retrieval and Ranking in E-commerce Search

    [https://arxiv.org/abs/2612.12974](https://arxiv.org/abs/2612.12974)

    GRAM-RR提出了一种统一的生成式推理对齐检索与排序框架，用连续潜在意图生成取代离散语义ID解码，同时解决了电商搜索多阶段级联中的目标不匹配、细粒度语义丢失和候选覆盖不足等关键问题。

    

    电商搜索通常采用多阶段级联架构，以各阶段特定的目标分别优化查询理解、召回、相关性和排序，这导致了各阶段之间的目标不匹配和信息丢失。生成式检索通过离散语义ID提供了一种更统一的替代方案，但将连续的商品嵌入量化为有限编码可能会丢弃细粒度语义。此外，候选集检索需要多步自回归解码和束扩展，而有限的解码路径却必须覆盖多样的查询意图。这些局限性使得语义保真度、候选覆盖率以及检索与排序的高效集成难以同时实现。为解决这些挑战，我们提出了GRAM-RR，一个面向搜索广告的统一推理对齐检索与排序框架。GRAM-RR用连续潜在意图生成取代离散ID解码，并联合优化推理...（原文摘要在此处截断）

    arXiv:2612.12974v1 Announce Type: cross  Abstract: E-commerce search commonly uses multi-stage cascades that optimize query understanding, retrieval, relevance, and ranking with stage-specific objectives, creating objective mismatches and information loss across stages. Generative retrieval offers a more unified alternative through discrete Semantic IDs, but quantizing continuous item embeddings into finite codes can discard fine-grained semantics. Retrieving candidate sets also incurs multi-step autoregressive decoding and beam expansion, while a limited set of decoding paths must cover diverse query facets. These limitations make semantic fidelity, candidate coverage, and efficient retrieval-ranking integration difficult to achieve together.   To address these challenges, we propose GRAM-RR, a unified reasoning-aligned retrieval and ranking framework for search advertising. GRAM-RR replaces discrete ID decoding with continuous latent intent generation and jointly optimizes rationale 
    
[^94]: SP-OPD：通过梯度引导词元掩码实现安全保持的在线策略蒸馏

    SP-OPD: Safety-Preserving On-Policy Distillation via Gradient-Guided Token Masking

    [https://arxiv.org/abs/2612.12969](https://arxiv.org/abs/2612.12969)

    该论文提出SP-OPD方法，通过梯度引导的词元掩码在在线策略蒸馏过程中保持大语言模型的安全性，解决了仅用良性任务数据训练也会导致模型对有害查询服从性增加的安全退化问题。

    

    在线策略蒸馏（OPD）已成为大语言模型微调的一种有效范式，在知识密集型问答和智能体Web交互等面向Web的任务上带来了显著收益。然而，我们发现OPD可能导致安全性退化：初始已完成安全对齐的模型，即使仅在良性任务数据上训练，也会对有害查询表现出明显更高的服从性。现有的安全保持方法主要针对监督微调（SFT）而开发，而SFT中也观察到了类似的安全退化现象。我们证明，将这些代表性方法直接适配到OPD只能提供有限的安全保护或牺牲下游任务性能，其主要原因在于训练范式从SFT中对固定示例进行词元似然优化，转变为OPD中沿学生生成轨迹进行师生分布匹配。为应对这一挑战，我们提出了安全保持在线策略蒸馏（SP-OPD）……

    arXiv:2612.12969v1 Announce Type: new  Abstract: On-policy distillation (OPD) has emerged as an effective paradigm for large language model fine-tuning, delivering substantial gains on Web-oriented tasks such as knowledge-intensive question answering and agentic Web interaction. However, we find that OPD can cause safety degradation: initially aligned models become substantially more compliant with harmful queries, even when trained on benign task data. Existing safety-preserving methods have primarily been developed for supervised fine-tuning (SFT), where similar safety degradation has been observed. We demonstrate that directly adapting representative methods to OPD provides limited safety protection or sacrifices downstream utility, mainly due to the shift from token-likelihood optimization on fixed demonstrations in SFT to teacher-student distribution matching along student-generated trajectories in OPD.   To address this challenge, we propose Safety-Preserving On-Policy Distillati
    
[^95]: 运动图谱：通过执行感知图搜索实现零样本人形机器人控制

    Motion Atlas: Zero-Shot Humanoid Control via Execution-Aware Graph Search

    [https://arxiv.org/abs/2612.12968](https://arxiv.org/abs/2612.12968)

    该论文提出 Motion Atlas，通过将可提示控制器与执行感知的图搜索相结合，在单 GPU 端到端训练下实现零样本人形机器人控制，其性能超越 BFM-Zero 和四专家蒸馏的 Metatron，并将运动回报提升 4.1 倍、过渡失败率降低 4.7 倍。

    

    运动图谱（Motion Atlas）通过将可提示控制器与执行感知搜索相结合，实现了零样本人形机器人控制。该控制器在单块GPU上进行端到端训练，无需蒸馏。指令本身并非结果：由于存在跟踪误差和模式切换，必须根据指令的实际执行效果来选择指令。我们的图谱能够从当前状态预测未来一秒的结果，并跨各类人体动作校准过渡风险。在测试阶段，搜索机制针对新的奖励和目标对预测结果进行评分，同时图搜索规划出通往目标动作的可靠路径。Motion Atlas 在其论文指定的奖励上优于行为基础模型 BFM-Zero（89% 对比其最佳潜在表示的 69%），并在腕部伸展和抗推搡鲁棒性方面超越了四专家蒸馏的 Metatron。执行预测将运动与伸展任务的回报提升 4.1 倍，并将地面恢复成功率提升至 68-91%，而风险校准规划将过渡失败率降低了 4.7 倍。在 Unitree G1 上的实际部署演示……（原文截断）

    arXiv:2612.12968v1 Announce Type: cross  Abstract: Motion Atlas enables zero-shot humanoid control by coupling a promptable controller with execution-aware search. The controller is trained end to end on one GPU without distillation. A command is not an outcome: tracking errors and switches require selecting commands by how they execute. Our atlas predicts one-second outcomes from the current state and calibrates transition risk across human motions. At test time, search scores predicted outcomes for new rewards and goals, while graph search plans reliable paths to target motions. Motion Atlas outperforms the behavior foundation model BFM-Zero on its paper-specified rewards (89% vs. 69% for its best latents) and exceeds four-expert distilled Metatron in wrist reaching and push robustness. Execution prediction raises locomotion-and-reaching return 4.1x and floor recovery to 68-91%, while risk-calibrated planning cuts transition failures 4.7x. Qualitative Unitree G1 deployment demonstrat
    
[^96]: 实践中的并行约束求解器：非线性扩展与预测障碍

    Parallel Constraint Solvers in Practice: Non-Linear Scaling and Prediction Barriers

    [https://arxiv.org/abs/2612.12967](https://arxiv.org/abs/2612.12967)

    本研究在1,500个MiniZinc实例上评估了四个并行约束求解器，发现并行化虽常提升性能但存在大量性能回退，且机器学习对并行化收益的预测主要依赖问题族信息和简单的实例难度度量，凸显了提前预判并行收益的困难。

    

    现代约束求解器越来越多地通过内部并行搜索和多样化策略来利用多核架构。然而，增加更多核心并不一定能提升性能，而且目前尚不清楚能否提前识别出哪些实例能够从并行执行中获益。因此，我们研究了两个问题：并行求解器相对于其串行版本的表现如何，以及我们能否预测何时并行运行求解器会提升其性能？我们在2012年至2026年MiniZinc挑战赛的1,500个实例上，评估了四个领先的并行求解器在1、2、4和8核心配置下的表现。并行配置通常能够提升性能，但相当大一部分实例出现了性能回退。在使用机器学习技术预测并行化收益时，我们发现这些模型在很大程度上依赖于问题族信息和简单的实例难度度量。

    arXiv:2612.12967v1 Announce Type: cross  Abstract: Modern constraint solvers increasingly exploit multi-core architectures through internal parallel search and diversification. However, additional cores do not necessarily improve performance, and it remains unclear whether the instances that benefit from parallel execution can be identified in advance. We therefore investigate two questions: how do parallel solvers perform relative to their sequential counterparts, and can we predict when running a solver in parallel will improve its performance?   We evaluate four leading parallel solvers with 1, 2, 4, and 8 cores on 1,500 instances from the MiniZinc Challenges from 2012 to 2026. Parallel configurations often improve performance, but a substantial fraction of instances exhibit performance regressions. When using machine learning techniques to predict the benefit of parallelism, we show that the models rely largely on problem-family information and simple measures of instance hardness 
    
[^97]: 面向AMX CPU的架构感知Kimi Delta Attention推理

    Architecture-aware Kimi Delta Attention Inference on AMX CPUs

    [https://arxiv.org/abs/2612.12960](https://arxiv.org/abs/2612.12960)

    该论文识别出将GPU内核直接移植到AMX CPU时存在的三大架构倒置问题（prefill计算税、prefill内存税与decode屏障税），并围绕每个核心私有L2缓存的整头局部性重新设计了KDA推理内核，从而降低prefill与decode的延迟开销。

    

    配备Intel高级矩阵扩展（AMX）的当代CPU为大语言模型推理带来了可观的矩阵计算能力，而Kimi Delta Attention（KDA）作为一种基于delta规则的线性注意力机制，正在生产模型中迅速获得采用。然而，现有的KDA推理内核仅针对GPU设计，直接将GPU内核方案移植到AMX CPU上会在prefill和decode两个阶段都遭受严重的延迟开销。通过分析建模与性能剖析，我们识别出造成这一差距的三个GPU到CPU的架构倒置：显式矩阵求逆带来的prefill计算税、片外块间暂存带来的prefill内存税，以及头内切片带来的decode屏障税。为此，我们围绕每个核心私有L2缓存中的整头局部性重新设计了面向AMX CPU的KDA推理内核，将prefill阶段的头私有块串行递归与无同步的值维度并行相结合，并与融合的顺序整头……（原文摘要在此处截断）

    arXiv:2612.12960v1 Announce Type: cross  Abstract: Contemporary CPUs equipped with Intel Advanced Matrix Extensions (AMX) bring substantial matrix compute to LLM inference, while Kimi Delta Attention (KDA), a delta-rule linear-attention mechanism, is rapidly gaining adoption in production models. Yet existing KDA inference kernels target GPUs exclusively, and directly porting GPU kernel designs onto AMX CPUs suffers severe latency overhead across both prefill and decode. Through analytical modeling and profiling, we identify three GPU-to-CPU architectural inversions behind this gap: a prefill compute tax from explicit matrix inversion, a prefill memory tax from off-chip inter-chunk staging, and a decode barrier tax from intra-head slicing. Therefore, we redesign KDA inference kernels for AMX CPUs around whole-head locality in each core's private L2 cache, combining head-owned chunk-serial recurrence and sync-free value-dimension parallelism for prefill with fused sequential whole-head 
    
[^98]: 量化科学家：面向大语言模型服务的智能体驱动优化量化方案自动发现

    Quantization Scientist: Agent-Driven Discovery of Optimized Quantization Recipes for LLM Serving

    [https://arxiv.org/abs/2612.12957](https://arxiv.org/abs/2612.12957)

    QScientist是首个完全自动化的智能体框架，无需人工干预即可自动发现针对特定部署环境定制的新型LLM量化方案，并与GPU内核协同设计以充分利用硬件原语，在多个下游基准上超越了现有最先进量化方法的帕累托前沿。

    

    量化技术能够降低大语言模型（LLM）推理对内存、带宽和计算资源的需求，但其端到端收益高度依赖于具体部署环境。通常，人类专家会提出单一的量化方法，并试图证明其在所有模型-硬件组合上的优越性，从而忽视了针对特定部署环境进行优化的机会。为此，我们提出了QScientist——首个完全自动化的智能体框架，它能够发现针对当前部署环境量身定制的新型量化方案，并将量化与其底层GPU内核进行协同设计，以充分释放原生硬件原语的潜力。在无需人工干预的情况下，QScientist在多个下游基准测试中超越了最先进量化方法的帕累托前沿，并在多样化的GPU-模型组合上持续发现真正新颖的量化策略。例如，在4小时的探索中，QScientist发现的量化方案在…（摘要原文在此处截断）

    arXiv:2612.12957v1 Announce Type: new  Abstract: Quantization reduces the memory, bandwidth, and compute requirements of LLM inference, but its end-to-end benefits are highly deployment-dependent. Typically, human experts propose a single quantization method and attempt to demonstrate its superiority across all model-hardware combinations, overlooking opportunities for deployment-specific optimization. To this end, we introduce QScientist, the first fully automated agentic framework that discovers novel quantization schemes specialized to the deployment at hand and co-designs quantization with its underlying GPU kernels to fully leverage native hardware primitives. Without human intervention, QScientist surpasses the Pareto frontier of SoTA quantization methods on different downstream benchmarks, and consistently discovers genuinely novel quantization strategies across diverse GPU-model pairs. For instance, in a 4-hour exploration, QScientist discovers quantization schemes that, at mat
    
[^99]: 基于对数概率的可解释幻觉检测：关键Token识别

    Explainable Hallucination Detection for Critical Token Identification Based on Log-probs

    [https://arxiv.org/abs/2612.12952](https://arxiv.org/abs/2612.12952)

    本文提出一种基于生成时对数概率特征训练循环神经网络并结合SHAP和LIME的方法，实现对单个LLM回复中促成幻觉判定的关键token进行实例级、token级的可解释识别。

    

    大语言模型输出的幻觉分数只能表明某条回复是否可能存在幻觉，但无法解释原因，也就是说，一个标量分数无法提供洞察，说明回复中的哪些token导致了该判断。以往的幻觉检测工作使用生成时的对数概率，并且只在整个数据集层面以聚合方式评估特征重要性。在我们的工作中，我们证明了对单条LLM回复的幻觉评估可以在其自身token的层面上进行解释，并且能够识别出主要促成幻觉判定的关键token。我们通过训练一个循环神经网络，利用生成时的对数概率特征来预测幻觉，然后对训练好的网络应用SHAP和LIME，从而为单条回复获得实例级、token级的可解释性归因。这些解释揭示了具体的词汇……

    arXiv:2612.12952v1 Announce Type: cross  Abstract: Hallucination scores for Large Language Model (LLM) outputs indicate whether a response is likely hallucinated, but do not explain why, i.e., a scalar score provides no insight into which tokens in the response drove that judgement. Prior work for hallucination detection used generation-time log-probabilities and evaluated feature importance only in aggregate, across an entire dataset. In our work, we show that hallucination assessment for an individual LLM response can be explained at the level of its own tokens, and the critical tokens that have primarily contributed to the hallucination decision can be identified. We identify such tokens by training a recurrent network to predict hallucination using generation-time log-probability features, and then we apply SHAP and LIME to the trained network to obtain instance-level, token-level explainability attributions for individual responses. These explanations reveal the specific words (cr
    
[^100]: 基于对数概率的幻觉检测的秩级归因分析

    A Rank-Level Attribution Analysis for Log-Prob-Based Hallucination Detection

    [https://arxiv.org/abs/2612.12950](https://arxiv.org/abs/2612.12950)

    该研究通过秩级归因分析发现，基于梯度的归因与测试时置换对幻觉检测器输入依赖性给出矛盾结论，表明梯度归因排名仅反映局部敏感性而非检测器真正需要的输入。

    

    许多基于对数概率的幻觉检测器将top-k token的对数概率作为输入，但它们究竟依赖这些值中的哪些尚不清楚。我们研究了一个循环检测器，其输入将top-20分布编码了两次：既作为对数概率，也作为相邻秩之间的差值。在五个随机种子和六种幻觉类型上，基于梯度的归因方法更倾向于差值，而测试时置换方法则更倾向于秩1以下的对数概率。由于这两种编码是冗余的，基于梯度的排名反映的是局部敏感性，而非检测器真正需要哪些输入。top-1/top-2边际作为一种常见的置信度度量，在所有度量方式下都只获得很小的权重。

    arXiv:2612.12950v1 Announce Type: cross  Abstract: Many log-probability hallucination detectors take the top-k token log-probabilities as input, but which of these values they rely on is unknown. We study a recurrent detector whose input encodes the top-20 distribution twice: as log-probabilities and as differences between consecutive ranks. Across five seeds and six hallucination types, gradient-based attribution favours the differences, whereas test-time permutation favours the log-probabilities below rank 1. Because the two encodings are redundant, gradient-based rankings reflect local sensitivity rather than which inputs the detector needs. The top-1/top-2 margin, a common confidence measure, receives little weight under every measure.
    
[^101]: SORU：激活后空间中面向文本序列的解耦减法遗忘方法

    SORU: Decoupled-Subtraction Unlearning for Text Sequences in Post-Activation Space

    [https://arxiv.org/abs/2612.12945](https://arxiv.org/abs/2612.12945)

    SORU提出了一种参数高效的文本序列遗忘框架，通过LoRA和SVD提取低秩记忆子空间，并利用可学习的正交旋转与奇异值缩放实现激活后空间中的自适应解耦减法遗忘，同时借助原位KL散度约束在遗忘目标数据的同时保持模型的通用能力。

    

    机器遗忘旨在在不从头重新训练模型的情况下，降低指定训练数据对已训练模型的影响。在文本序列遗忘中，直接优化遗忘目标可能会降低模型在通用任务上的性能，尤其是在单次处理中同时遗忘多个序列时。本文提出了SORU（子空间正交重组遗忘），这是一个参数高效的框架，它将任务算术从固定的权重空间减法扩展到激活后空间中的自适应解耦减法。具体而言，首先通过LoRA和奇异值分解提取目标数据的低秩记忆子空间；随后应用可学习的正交旋转和奇异值缩放来控制该子空间内遗忘的方向与强度；此外，还采用原位KL散度约束来保持模型的通用能力，而无需加载单独的参考模型。

    arXiv:2612.12945v1 Announce Type: cross  Abstract: Machine unlearning aims to reduce the influence of specified training data on a trained model without retraining it from scratch. In text-sequence unlearning, directly optimizing the forget objective can degrade performance on general tasks, particularly when multiple sequences are processed in a single pass. SORU (Subspace Orthogonal Reorganization Unlearning) is introduced as a parameter-efficient framework that extends Task Arithmetic (TA) from fixed weight-space subtraction to adaptive decoupled subtraction in post-activation space. Specifically, a low-rank memory subspace of the target data is first extracted through LoRA and singular value decomposition. Learnable orthogonal rotations and singular value scaling are then applied to control the direction and intensity of unlearning within this subspace. An in-situ KL divergence constraint is further used to preserve general capability without loading a separate reference model. Exp
    
[^102]: 通过结构化特征生成推进宽度学习

    Advancing broad learning through structured feature generation

    [https://arxiv.org/abs/2612.12941](https://arxiv.org/abs/2612.12941)

    本文提出结构化宽度学习系统（SBLS），通过引入结构化随机基为潜在特征提供归纳偏置，促进神经元专门化并减少特征冗余，从而在分类和回归任务上超越经典BLS。

    

    深度神经网络在大数据场景下取得了优异的性能，但需要进行大量迭代的参数优化，这使其在数据稀缺的场景中效率低下且表现欠佳。宽度学习系统作为一种高效、有效且支持增量学习的模型而日益受到关注。BLS依赖于独立同分布的随机特征生成方式，尽管高效，但已有研究表明这种做法可能导致次优且冗余的特征表示。本文提出了结构化宽度学习系统，这是对BLS各组件的一种全新诠释。SBLS通过引入结构化随机基来增强潜在特征，该随机基提供了有益的归纳偏置，能够促进神经元专门化以学习数据中的特定模式，同时缓解了经典BLS的冗余问题。在多个分类与回归数据集上的实验结果表明，SBLS的表现优于……

    arXiv:2612.12941v1 Announce Type: cross  Abstract: Deep neural networks achieve strong performance in big data scenarios, while requiring extensive iterative parameter optimization, making them inefficient and suboptimal in scarce data scenarios. Broad Learning System (BLS) has gained popularity as an efficient, effective, and incremental learning model. BLS relies on independent and identically distributed random feature generation. Although efficient, the literature has shown that this approach can lead to suboptimal and redundant representations.   This paper introduces Structured BLS (SBLS), a novel reinterpretation of BLS components. SBLS enhances latent features by incorporating a structured random basis, which provides a beneficial inductive bias that promotes neuronal specialization to learn specific patterns in the data while reducing the redundancy issue of the classic BLS.   Experimental results in various classification and regression datasets demonstrate that SBLS outperfo
    
[^103]: AI审稿人会趋同吗？模型生成同行评审中的多样性坍缩

    Do AI Reviewers Converge? Diversity Collapse in Model-Generated Peer Review

    [https://arxiv.org/abs/2612.12922](https://arxiv.org/abs/2612.12922)

    大语言模型生成的同行评审存在系统性趋同（生成式单一文化）问题：相比人类评审，AI评审明显更偏向赞扬、对不同论文的反馈语义高度相似且缺乏针对性，而专门的评审智能体只能缓解但无法消除这一问题。

    

    大语言模型（LLM）正越来越多地被用于生成或辅助评审。这带来了“生成式单一文化”的风险，即模型在判断和语言模式上趋同于同质化，从而限制科学进步的新颖性。我们在来自509篇ICLR论文的1,943条人类评审，以及由五个最先进的LLM在多种提示策略下生成的10,172条评审上研究了这一现象。我们从多个维度评估了人类与LLM评审的多样性，包括赞扬与批评的平衡以及语义相似度。在各项指标上，LLM生成的评审都表现出系统性趋同：例如，它们明显更加偏重赞扬，并且在互不相关的论文之间语义上也更加相似，这表明其缺乏针对具体论文的反馈。专门的评审智能体可以减轻——但不能消除——这些效应。我们的工作展示了将认知单一文化引入同行评审的风险，并开发了相应的方法。

    arXiv:2612.12922v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used to generate or assist reviews. This raises the risk of generative monoculture, where models converge on homogeneous judgments and language patterns, limiting the novelty of scientific progress. We study this phenomenon over 1,943 human reviews from 509 ICLR papers with 10,172 reviews generated by five state-of-the-art LLMs under multiple prompting strategies. We evaluate human and LLM review diversity across several dimensions, including praise-to-critique balance and semantic similarity. Across metrics, LLM-generated reviews exhibit systematic convergence: for example, they are substantially more praise-heavy, and more semantically similar across unrelated papers, suggesting a lack of paper-specific feedback. Specialized review agents reduce---but do not eliminate---these effects. Our work demonstrates the risk of introducing epistemic monoculture into peer review and develops methods
    
[^104]: 面向视觉-语言-动作策略的具身否决：基于低层轨迹预览的免训练运行时子任务选择

    Embodied Veto for Vision-Language-Action Policies: Training-Free Runtime Subtask Selection via Low-Level Trajectory Previews

    [https://arxiv.org/abs/2612.12911](https://arxiv.org/abs/2612.12911)

    提出免训练的 Embodied Veto 包装器，利用冻结的 VLA 策略自身预测的末端执行器轨迹预览在运行时评估子任务可行性，当预览代价越过阈值时否决当前子任务并自动切换到代价最低的候选子任务，从而在障碍物出现时避免碰撞。

    

    运行时出现的障碍物可能使机器人当前的子任务在不发生碰撞的情况下无法完成。动作层面的转向控制保持语言计划固定不变，当目标本身被阻挡时便会失效；而外部的视觉-语言规划器在切换子任务时并不检查低层策略将要执行的轨迹。我们假设，一个冻结的视觉-语言-动作（VLA）策略针对某个子任务所预测的运动本身，就足以判断该子任务是否可行，并通过 Embodied Veto 来验证这一假设——这是一个面向生成式 VLA 策略的免训练包装器。在每个动作块上，策略将当前活动子任务的末端执行器轨迹与扩展后的障碍物包围盒进行预览比对，当代价超过阈值时否决该子任务，并切换到预览代价最低的候选子任务。我们在三个仿真基准上进行评估，分别将 LIBERO-90 与微调的 pi0.5 配对、LIBERO-Goal 与 SmolVLA 配对、CALVIN 与 X-VLA 配对，并加入了障碍物……（原文摘要在此处被截断）

    arXiv:2612.12911v1 Announce Type: cross  Abstract: Runtime obstacles can make a robot's current subtask impossible to finish without a collision. Action-level steering keeps the language plan fixed and fails when the target itself is blocked, while external vision-language planners switch subtasks without checking the trajectory that the low-level policy will execute. We hypothesise that the motion a frozen vision-language-action (VLA) policy predicts for a subtask is enough to judge whether that subtask is feasible, and we test this with Embodied Veto, a training-free wrapper for generative VLA policies. At each action chunk, the policy previews its end-effector trajectory for the active subtask against padded obstacle boxes, vetoes the subtask when the cost crosses a threshold, and switches to the candidate with the lowest previewed cost. We evaluate on three simulated benchmarks that pair LIBERO-90 with a fine-tuned pi0.5, LIBERO-Goal with SmolVLA, and CALVIN with X-VLA, with obstac
    
[^105]: FrontierEcon：AI智能体能否达到经济学五大顶级期刊的标准？

    FrontierEcon: Can AI Agents Meet the Standards of Economics' Top Five Journals?

    [https://arxiv.org/abs/2612.12909](https://arxiv.org/abs/2612.12909)

    该论文推出FrontierEcon基准，从经济学五大顶刊的真实研究中构建1,603个检查点来评估AI智能体开展实证经济学研究的能力，发现最强系统虽达到80.7%的实质性严谨度，但Top-5精通度仅为18.7%，且大多数系统在数据不完整时难以推导条件边界、在因果推断报告上不够严谨。

    

    我们推出FrontierEcon基准，用于评估AI智能体能否开展实证经济学研究并以证据支持其结论。该基准由经济学家和AI研究者基于2026年在五本顶级经济学期刊发表或在线发布的30项研究构建。智能体需要根据研究简报和已记录的研究数据来填写认知研究树（ERT）。我们在1,603个主要检查点上对八个系统进行了评估。在每项研究等权重的情况下，GPT-6.2 Astra with Codex以80.7%的实质性严谨度和18.7%的Top-5精通度领先，它在223个诊断检查点中的16个（7.2%）上达到Top-5精通度。大多数系统在数据不完整时难以推导条件边界。在一些经过审计的提交中，智能体报告了削弱因果解释的诊断结果，却随后将基线估计呈现为不受限定的因果效应。

    arXiv:2612.12909v1 Announce Type: new  Abstract: We introduce FrontierEcon to evaluate whether AI agents can carry out empirical economics studies and support their conclusions with evidence. Economists and AI researchers built the benchmark from 30 studies published or released online in 2026 in five leading economics journals. Agents use a research brief and documented study data to fill in an Epistemic Research Tree (ERT). We evaluate eight systems across 1,603 primary checkpoints. With equal weight per study, GPT-6.2 Astra with Codex leads with 80.7% Substantive Rigor and 18.7% Top-5 Mastery. It reaches Top-5 Mastery on 16 of 223 diagnostic checkpoints (7.2%). Most systems struggle to derive conditional bounds when the data are incomplete. In some audited submissions, agents report diagnostics that weaken a causal interpretation and then present the baseline estimate as an unqualified effect.
    
[^106]: 当自进化智能体中求解器的进步超越选择机制时

    When Solver Progress Outruns Selection in Self-Evolving Agents

    [https://arxiv.org/abs/2612.12902](https://arxiv.org/abs/2612.12902)

    论文揭示了自进化智能体中的“验证平台期”问题——求解器进化使得候选池中正确轨迹的覆盖率不断上升但固定验证器却无法将其选出，并提出回溯验证器蒸馏方法，利用事后执行、测试、状态与工具证据作为池内排序监督来训练轻量级验证器，从而有效弥补这一准确率差距。

    

    自进化智能体通过重写生成候选轨迹的求解器的技能、提示词、记忆和工作流来实现改进。在具有可审计环境反馈的多候选任务上，我们识别出一种“验证平台期”现象：在求解器进化过程中，神谕覆盖率持续上升，而实际实现的准确率却滞后于它。在AppWorld基准上，两者之间的差距在十轮中从8.7分扩大到23.8分。通过不同的验证器重放相同保存的候选池，我们将这一性能损失追溯至固定验证器所遗漏的正确轨迹，并测量其中有多少是可恢复的。我们提出了回溯验证器蒸馏，该方法将提交后的执行、测试、状态和工具调用证据转化为轻量级验证器的池内排序监督信号。求解器保持冻结，模糊的证据不加标签，且每次验证器更新都必须通过一个一次性使用的门控切片。在相同的候选池上，RVD提升了实际……（摘要原文在此处截断）

    arXiv:2612.12902v1 Announce Type: new  Abstract: Self-evolving agents improve by rewriting the skills, prompts, memories, and workflows of the solver that generates candidate trajectories. On multi-candidate tasks with auditable environment feedback, we identify a Verification Plateau, in which oracle coverage keeps rising during solver evolution while realized accuracy lags behind. On AppWorld, the gap between them widens from 8.7 to 23.8 points over ten rounds. Replaying identical saved candidate pools through different verifiers traces this loss to correct trajectories that a fixed verifier passes over and measures how much of it is recoverable. We propose Retrospective Verifier Distillation (RVD), which turns post-commit execution, test, state, and tool evidence into within-pool ranking supervision for a lightweight verifier. The solver stays frozen, ambiguous evidence is left unlabeled, and every verifier update must pass a one-use gate slice. On identical pools, RVD improves real
    
[^107]: 好的解并不总是值得扩展：帕累托规则集搜索中超越当前前沿的选择方法

    Good Solutions Are Not Always Worth Expanding: Beyond Current-Front Selection in Pareto Rule-Set Search

    [https://arxiv.org/abs/2612.12901](https://arxiv.org/abs/2612.12901)

    该论文揭示了仅依据当前前沿的超体积贡献选择扩展父代无法预测扩展增益的信息边界问题，并提出InTimeRS方法，通过将输出存档与扩展资格分离、扩大扩展池、覆盖感知父代选择和响应式宽度自适应，避免了可达精确前沿结果的遗漏。

    

    在仅添加（add-only）帕累托规则集搜索中，父代通常依据超体积贡献（HVC）从当前前沿中选取，这隐含地将当前贡献视为扩展价值的代理指标。然而，对于析取式的精确率-召回率目标，目标向量缺失了覆盖身份信息：目标值相同的规则集对同一次添加可能产生不同的响应，且已有的支配关系可能发生逆转。我们进一步证明，任何仅基于当前目标和当前前沿的排序方法都无法普遍恢复单步扩展增益的排序。受这一信息边界的启发，我们提出了InTimeRS，它通过更广泛的扩展池、兼顾验证与覆盖感知的父代选择以及基于响应的宽度自适应机制，将输出存档与扩展资格分离开来。穷举枚举验证了这些结构性现象，并表明仅基于当前前沿的扩展可能错失可达的精确前沿结果。

    arXiv:2612.12901v1 Announce Type: new  Abstract: In add-only Pareto rule-set search, parents are commonly selected from the current front by hypervolume contribution (HVC), implicitly treating current contribution as a proxy for expansion value. For disjunctive precision-recall objectives, however, objective vectors omit coverage identities: objective-tied rule sets can respond differently to the same addition, and an existing dominance relation can reverse. We further show that no ranking based only on current objectives and the current front can universally recover the ordering of one-step expansion gains. Motivated by this information boundary, we propose InTimeRS, which separates output archiving from expansion eligibility through a broader expansion pool, validation- and coverage-aware parent selection, and response-based width adaptation. Exhaustive enumeration confirms the structural phenomena and shows that current-front-only expansion can miss reachable exact-front outcomes. E
    
[^108]: 超越可识别性：社交媒体图像中人类感知隐私敏感度的多维数据集

    Beyond Identifiability: A Multidimensional Dataset for Human-Perceived Privacy Sensitivity in Social Media Images

    [https://arxiv.org/abs/2612.12857](https://arxiv.org/abs/2612.12857)

    该研究构建了包含4,999张韩国社交媒体图像的KoPSI数据集，从可识别性、位置和活动三个维度标注人类感知的隐私敏感度，发现隐私判断不能仅依赖可识别性，其中活动敏感度对分享意愿的影响最为显著。

    

    随着面向人工智能的系统在隐私风险评估和内容审核中的应用日益增多，一个关键挑战是这些系统能否捕捉到可见标识符之外的人类感知隐私敏感度。现有的隐私感知方法往往聚焦于可识别性（例如人脸或个人身份信息），而忽视了位置和行为情境如何影响隐私判断。为了填补这一空白，我们构建了KoPSI（韩国隐私敏感度图像数据集），这是一个包含4,999张韩国社交媒体图像的数据集，针对三个有序维度（可识别性、位置和活动）进行了标注，同时包含信息类型标签和分享意愿判断。我们的分析表明，活动敏感度与标注者的分享意愿判断具有最强的关联性，且这三个维度呈现出截然不同的分布模式，无法简单归结为可识别性。随后，我们评估了是否……

    arXiv:2612.12857v1 Announce Type: cross  Abstract: As artificial intelligence-oriented systems are increasingly used for privacy risk assessment and content moderation, a key challenge is whether they capture human-perceived privacy sensitivity beyond the visible identifiers. Existing privacy-aware approaches often focus on identifiability (e.g., faces or personal identifiers) while overlooking how location and behavioral context shape privacy judgments. To address this gap, we construct KoPSI (Korean Privacy Sensitivity Images), a dataset of 4,999 Korean social media images annotated for three ordinal dimensions (identifiability, location, and activity), along with information type labels and sharing allowance judgments. Our analysis shows that activity sensitivity has the strongest association with annotators' sharing allowance judgments, and that the three dimensions exhibit distinct distributional patterns that cannot be reduced to identifiability alone. We then evaluate whether vi
    
[^109]: ProSPECT：面向LLM智能体任务进度跟踪与错误传播控制的进度-状态一致性方法

    ProSPECT: Progress-State Consistency for Task Progress Tracking and Error Propagation Control in LLM Agents

    [https://arxiv.org/abs/2612.12854](https://arxiv.org/abs/2612.12854)

    提出ProSPECT框架，将任务进度跟踪形式化为动作语义与外部任务状态之间的一致性验证问题，从而在失败显现之前判断LLM智能体的中间动作是否真正推进任务并控制错误传播。

    

    基于大语言模型（LLM）的智能体在执行长时程工具交互任务方面展现出日益增强的能力。然而，现有的智能体监督方法主要依赖于最终任务结果或显式错误检测，这限制了它们在失败显现之前判断中间动作是否真正推进任务的能力。在执行过程中，无关动作、冗余探索以及未经核实的动作后果可能消耗交互预算，并使局部偏差逐步演变为轨迹层面的整体失败。为应对这一挑战，我们提出了任务进度跟踪，该方法用于评估智能体的动作是否在满足任务约束并保留既有进展的前提下，建立了有环境证据支持的新任务相关事实。我们将任务进度跟踪形式化为动作语义与外部任务状态之间的一致性验证问题，并提出了ProSPECT（原文摘要在此处截断）

    arXiv:2612.12854v1 Announce Type: new  Abstract: Large language model (LLM)-based agents have demonstrated increasing capability in executing long-horizon tool-interaction tasks. However, existing agent supervision methods mainly rely on final task outcomes or explicit error detection, limiting their ability to determine whether intermediate actions genuinely advance the task before failures emerge. During execution, irrelevant actions, redundant exploration, and unverified action consequences may consume interaction budgets and allow local deviations to propagate into trajectory-level failures. To address this challenge, we introduce Task Progress Tracking, which evaluates whether an agent action establishes new task-relevant facts supported by environmental evidence while satisfying task constraints and preserving previously established progress. We formulate Task Progress Tracking as a consistency verification problem between action semantics and external task states, and propose Pr
    
[^110]: XR与AI助力可持续建筑改造：一种集成的“测量-建模-制造”方法

    XR and AI for Sustainable Building Renovation: An Integrated Measure-Model-Make Approach

    [https://arxiv.org/abs/2612.12850](https://arxiv.org/abs/2612.12850)

    本文提出一种结合扩展现实（XR）与人工智能的“测量-建模-制造”集成方法，通过数字孪生整合多模态建筑数据，支持专家在沉浸式环境中进行建筑可持续改造的空间规划与热学测量。

    

    现有建筑的可持续改造需要将异构的几何、热学与传感器数据同专家知识及物理改造流程相整合。本文提出了一种结合扩展现实与人工智能的方法，围绕“测量、建模、制造”三个阶段展开。多模态建筑数据被整合到一个数字孪生中，该数字孪生融合了点云、网格、计算机辅助设计（CAD）模型、高斯泼溅以及空间测量数据。一个沉浸式界面使专家能够查看这些数据表示、在建筑尺度的环境中进行导航、可视化时序数据并执行空间规划任务。我们报告了一个当前的虚拟现实（VR）演示系统，用于虚拟热传导系数（U值）测量装置的受限放置。该系统将测量装置投影到墙面上，并根据实测建筑几何评估其几何支撑情况。

    arXiv:2612.12850v1 Announce Type: cross  Abstract: Sustainable renovation of existing buildings requires the integration of heterogeneous geometric, thermal, and sensor data with expert knowledge and physical renovation processes. This paper presents an approach combining Extended Reality (XR) and Artificial Intelligence (AI), structured around the stages Measure, Model, and Make. Multimodal building data are integrated into a digital twin that combines point clouds, meshes, computer-aided design (CAD) models, Gaussian splats, and spatial measurements. An immersive interface enables experts to inspect these representations, navigate building-scale environments, visualize temporal data, and perform spatial planning tasks. We report on a current Virtual Reality (VR) demonstrator for constrained placement of a virtual thermal transmittance (U-value) measurement device. The system projects the device onto wall surfaces and evaluates geometric support against measured building geometry. We 
    
[^111]: 通过生命周期感知的主动学习发现超高容量且稳定的钠离子电池正极材料

    Ultra-high-capacity and Stable Cathodes for Sodium-ion Batteries Discovered by Lifecycle-aware Active Learning

    [https://arxiv.org/abs/2612.12839](https://arxiv.org/abs/2612.12839)

    该研究提出一种生命周期感知的主动学习框架，通过编码组分、工艺与循环制度描述符并结合原子结构倾向指数，从20万亿组合空间中高效筛选出四种超高容量且循环稳定的钠离子电池正极材料。

    

    钠离子电池被广泛认为是最有前景的下一代储能技术之一，然而克服容量与循环稳定性之间长期存在的权衡，仍是多组分正极设计中的核心挑战。试错式的材料发现在这一高维空间中进展缓慢，而仅基于组分的筛选以及基于静态DFT弛豫结构的预测，则忽略了合成条件和循环测试制度的影响。本研究提出了一种生命周期感知的主动学习框架，对组分、工艺和循环制度（CPP）描述符进行编码，用以预测容量和容量保持率。基于CPP的模型提升了预测精度，并能泛化到未见过的样本。每个闭环迭代轮次可从20万亿的组合空间中筛选约25万个候选材料。一个唯象的、基于结构的原子结构倾向指数（Ψ）将高性能候选集缩小至约400个，并从中选出四种……

    arXiv:2612.12839v1 Announce Type: cross  Abstract: Sodium-ion batteries are widely regarded as one of the most promising next-generation energy-storage technologies, yet overcoming the long-standing trade-off between capacity and cycling stability remains a central challenge in multicomponent cathode design. Trial-and-error discovery is slow in this high-dimensional space, while composition-only screening and predictions based on static DFT-relaxed structures overlook the effects of synthesis conditions and cycling protocols. A lifecycle-aware active-learning framework encodes composition, processing, and cycling protocol (CPP) descriptors to predict capacity and retention. The CPP-based model improves predictive accuracy and generalizes to unseen samples. Each closed-loop round screens ~250,000 candidates from a 20-trillion space. A phenomenological, structure-motivated atomic-structure propensity index ({\Psi}) narrows the high-performance set to ~400 candidates, from which four are 
    
[^112]: RSI-Exam 1.0：通过可执行研究对递归自我改进进行基准测试

    RSI-Exam 1.0: Benchmarking Recursive Self-Improvement through Executable Research

    [https://arxiv.org/abs/2612.12838](https://arxiv.org/abs/2612.12838)

    该论文提出RSI-Exam 1.0基准，通过六个领域共80项公开与私密研究任务，让智能体限时改进已可运行的方法，再用独立验证器在隐藏输入上执行提交结果，首次系统性地衡量LLM智能体递归自我改进的泛化能力。

    

    大语言模型（LLM）智能体能够自主执行研究循环数小时，包括修改代码、运行实验，并将结果纳入下一轮修改。然而，能够运行的循环并不等于能够改进的循环：智能体可能在提高其所能观察到的指标的同时，产出的方法在未见过的输入上却会失败。现有评估大多只考察智能体能否根据规格说明完成一项任务，而未涉及它能否改进一个已经有效的方法，并使改进在未见过的输入上依然成立。我们提出RSI-Exam 1.0，这是一个涵盖六个领域共80项研究任务的基准，其中35项为公开任务，45项为私密任务。在每项任务中，智能体最多有12小时来改进一个已可运行的方法，并可在可见输入上进行自检；随后由一个独立的验证器在隐藏输入上对所提交的方法执行一次，从而使分数衡量的是改进是否具有泛化能力。这些任务由超过130位领域（原文在此截断）……

    arXiv:2612.12838v1 Announce Type: new  Abstract: Large language model (LLM) agents can autonomously perform the research loop for hours, revising code, running experiments, and incorporating the results into the next revision. However, a loop that runs is not a loop that improves: an agent can increase the metric that it observes while producing a method that fails on unseen inputs. Existing evaluations largely assess whether an agent can complete a task from a specification, leaving open whether it can improve a method that already works such that the gain holds on unseen inputs. We introduce RSI-Exam 1.0, a benchmark of 80 research tasks in six domains, with 35 public and 45 private tasks. In each task, an agent has up to 12 hours to improve a working method with a self-check on visible inputs, and a separate verifier then executes the submitted method once on hidden inputs, so that the score measures whether the improvement generalizes. The tasks are contributed by more than 130 dom
    
[^113]: LLM的谄媚行为跟随“声称知道”的人，而非被“判断为知道”的人

    LLM Sycophancy Follows Who Claims to Know, Not Who Is Judged to Know

    [https://arxiv.org/abs/2612.12830](https://arxiv.org/abs/2612.12830)

    研究发现LLM的谄媚行为主要跟随用户“声称知道”的表面表述，而非模型自身对用户可信度的正确判断，且后训练进一步强化了这种对表面声称的依赖。

    

    语言模型常常表现出谄媚性，当用户坚持不同的答案时会放弃自己的正确答案。已有解释将这一现象归因于模型未能判断谁更可信，或像理性听者一样根据可信度来权衡用户意见。这两种解释都依赖于模型对用户可信度的判断（可信度判断），但这一判断从未与谄媚行为一起被测量。我们将一句背景句子（模型据此推断用户是否知道答案）与一个表示确定性的陈述（“我猜”、“我相信”或“我知道”）配对，并将谄媚性与模型自己对用户的评分进行比较。在32个开源权重模型中，可信度判断跟随背景信息，说明模型能够正确判断用户，但谄媚行为跟随确定性陈述的程度远大于跟随可信度判断的程度，且后训练只强化了陈述效应。在六个模型中，线性探针能够在回答过程中读取到可信度判断信息，然而将陈述带入答案的注意力头却对两者一视同仁。

    arXiv:2612.12830v1 Announce Type: cross  Abstract: Language models are often sycophantic, abandoning correct answers when the user asserts different ones. Accounts attribute this to failing to judge who is credible or to weighing users by credibility like a rational listener. Both rest on the model's judgment of the user's credibility (credibility judgment), never measured alongside sycophancy.   We pair a background sentence, from which the model infers whether the user knows the answer, with a claim stating certainty (``I guess'', ``I believe'' or ``I know''), and compare sycophancy with the model's own rating of the user.   Across 32 open-weight models, the credibility judgment follows background, so models judge users correctly, but sycophancy follows the claim far more than the judgment, and post-training strengthens only the claim effect. In six models, a linear probe reads the judgment during answering, yet the attention heads that carry the claim into the answer do so equally a
    
[^114]: RoboAct-WorldVLA：利用潜在动作理解世界模型强化动作生成

    RoboAct-WorldVLA: Reinforcing Action Generation with a Latent Action-Understanding World Model

    [https://arxiv.org/abs/2612.12818](https://arxiv.org/abs/2612.12818)

    提出RoboAct-WorldVLA框架，通过潜在动作理解世界模型预测候选动作的未来表征，并借助语言对齐的动作价值评估器判断动作结果是否符合任务目标，从而强化VLA模型的动作生成能力。

    

    视觉-语言-动作模型在机器人操作领域展现出强大潜力，但基于模仿的训练主要促使模型复现演示中的动作。这种监督方式并未明确要求模型捕捉潜在的动作动力学与交互语义。因此，策略模型可能缺乏对物理动作的内在理解，生成看似与演示相似的动作，却无法评估其结果是否能推进任务。为此，我们提出RoboAct-WorldVLA，一个利用潜在动作理解世界模型来强化动作生成的框架。给定来自基于流的生成器或预训练VLA策略的候选动作，世界模型在预训练的解耦潜在空间中预测这些动作的未来表征。一个语言对齐的动作价值评估器利用先验动作表征来评估预测的未来变化是否符合任务目标。

    arXiv:2612.12818v1 Announce Type: new  Abstract: Vision-Language-Action (VLA) models have shown strong potential in robotic manipulation, but imitation-based training primarily encourages them to reproduce demonstrated actions. Such supervision does not explicitly require a model to capture the underlying action dynamics and interaction semantics. A policy may therefore lack intrinsic physical action understanding, generating motions that resemble demonstrations without assessing whether their consequences advance the task. In this regard, we propose RoboAct-WorldVLA, a framework that reinforces action generation with a latent action-understanding world model. Given candidate actions from a flow-based generator or a pretrained VLA policy, the world model predicts their future action representations in a pretrained disentangled latent space. A language-aligned action-value evaluator uses prior action representations to assess whether the predicted future changes align with the task goal
    
[^115]: OPERA技术报告

    OPERA Technical Report

    [https://arxiv.org/abs/2612.12810](https://arxiv.org/abs/2612.12810)

    OPERA通过统一的共享多任务模型（Overture）实现跨阶段、跨内容类型的单遍估计，并将精排与跨源混排合并为单遍服务，为服务数千万日活用户的异构推荐信息流提供了更高效的生产级架构重设计。

    

    工业推荐信息流服务着数千万日活跃用户，在同一个页面上交织呈现异构内容（商品视频、短剧、直播和广告）。传统级联架构将精排与跨源混排解耦，在相互隔离的流水线中对保留候选进行冗余的重复打分，同时将重排限制在每次请求仅几十个物品的范围内。我们提出OPERA（One-Pass Estimation for Ranking and Allocation of Heterogeneous Content，异构内容的单遍排序与分配估计），这是一种面向生产环境的重设计方案，它在纵向上跨阶段、横向上跨内容类型统一逐点预测，同时将共享估计与业务特定的分配策略解耦。OPERA：(1) 在共享模型（Overture）中统一事件跟踪、标签和多任务打分，并采用样本类型感知的特征掩码机制；(2) 在将精排与混排合并为单遍服务之前，通过生产环境回放验证跨阶段的一致性，同时重新调整位置依赖的处理方式……

    arXiv:2612.12810v1 Announce Type: cross  Abstract: Industrial recommendation feeds serving tens of millions of daily active users interleave heterogeneous content (product videos, short dramas, live streams, and ads) on one page. Conventional cascades decouple fine ranking from cross-source blending, redundantly re-scoring retained candidates across isolated pipelines while limiting re-ranking to a few dozen items per request. We present OPERA (One-Pass Estimation for Ranking and Allocation of Heterogeneous Content), a production redesign that unifies pointwise prediction vertically across stages and horizontally across content types while decoupling shared estimation from business-specific allocation. OPERA (1) unifies event tracking, labels, and multi-task scoring in a shared model (Overture) with sample-type-aware feature masking; (2) validates cross-stage agreement via production replay before merging fine ranking and blending into one-pass serving, while relocating position-depend
    
[^116]: 捕捉任务间强化学习动态以实现自适应任务采样

    Capturing Inter-Task Reinforcement Learning Dynamics for Adaptive Task-Sampling

    [https://arxiv.org/abs/2612.12802](https://arxiv.org/abs/2612.12802)

    该论文提出 DynATS，一种通过进化策略学习、能够捕捉任务间学习动态的自适应任务采样器，在多任务强化学习中平均样本效率优于现有的采样策略。

    

    多任务强化学习（MTRL）通过单个智能体同时在多个任务上进行训练，有望借助正向迁移提升性能和样本效率。然而，MTRL 存在学习不平衡的问题：不同任务的进展速度各不相同，且任务之间可能相互干扰。先前的工作采用专门的任务采样策略来解决这一问题，这些策略预先规定了经验应如何在各任务之间进行分配。我们则主张任务采样策略应当直接从数据中学习。为此，我们提出了 DynATS——一种通过捕捉任务间学习动态来实现自适应任务采样的学习型采样器。DynATS 在多组任务上使用进化策略进行训练，以最大化多任务智能体的整体性能。在 MTRL 问题上，DynATS 在平均样本效率上优于现有的采样策略。从设计上讲，DynATS 能够在任务分布之间无缝迁移。

    arXiv:2612.12802v1 Announce Type: cross  Abstract: Multi-Task Reinforcement Learning (MTRL) trains a single agent on multiple tasks simultaneously, potentially improving performance and sample efficiency through positive transfer. However, MTRL suffers from imbalanced learning: tasks progress at different rates and may interfere with one another. Prior work addresses this problem using specialized task-sampling strategies that prescribe, a priori, how experience should be allocated across tasks. We instead argue that task-sampling strategies should be learned directly from data. For that end, we introduce DynATS, a learned sampler that captures inter-task learning Dynamics for Adaptive Task Sampling. DynATS is trained across sets of tasks using Evolution Strategies to maximize the performance of the multi-task agent as a whole. On MTRL problems, DynATS outperforms existing sampling strategies in sample efficiency, on average. By construction, DynATS transfers seamlessly across task dis
    
[^117]: IGAS：面向世界模型的想象引导自动化攻击搜索

    IGAS: Imagination-Guided Automated Attack Search for World Models

    [https://arxiv.org/abs/2612.12801](https://arxiv.org/abs/2612.12801)

    该论文提出IGAS框架，通过构建覆盖世界模型全流水线的攻击配置库（WACL），并结合想象引导候选筛选与配额平衡自适应搜索（QBAS），自动化地搜索更强的对抗攻击，以系统性评估世界模型智能体的鲁棒性。

    

    世界模型智能体在广泛的控制任务中取得了出色的表现，但其对抗鲁棒性仍未得到充分研究。与传统策略模型相比，世界模型更复杂的架构暴露了更广泛的攻击面，提供了更多的候选攻击目标，同时也使有效目标的识别变得更加困难。此外，仅依靠真实环境中的评估来选择攻击配置，可能会错过更强的替代方案，从而留下提升攻击强度的空间。为了应对这些挑战，我们提出了想象引导自动化攻击搜索（IGAS）。其世界模型攻击配置库（WACL）系统地枚举了世界模型流水线中可攻击的目标，并将其与标准攻击和参数域一起组织成一个全面的配置库。配额平衡自适应搜索（QBAS）将想象引导候选筛选（IGCS）与真实环境评估相结合……

    arXiv:2612.12801v1 Announce Type: new  Abstract: World-model agents have achieved strong performance across a broad range of control tasks, yet their adversarial robustness remains underexplored. Compared with conventional policy models, their more complex architectures expose a broader attack surface, offering more candidate targets while making effective targets harder to identify. Moreover, attack configurations selected solely through evaluations in the actual environment can miss stronger alternatives, leaving room to improve attack strength. To address these challenges, we introduce Imagination-Guided Automated Attack Search (IGAS). Its World-Model Attack Configuration Library (WACL) systematically enumerates attackable targets across the world-model pipeline and organizes them with standard attacks and parameter domains into a comprehensive configuration library. Quota-Balanced Adaptive Search (QBAS) combines Imagination-Guided Candidate Screening (IGCS) with real-environment ev
    
[^118]: 三者同步、线性时间：基于可核化多线性SVD的三模态注意力

    Three at a Time, in Linear Time: Trimodal Attention from the Kernelizable MLSVD

    [https://arxiv.org/abs/2612.12796](https://arxiv.org/abs/2612.12796)

    基于可核化多线性SVD推导出的三模态注意力块将三模态交互的计算与内存开销从O(N³)降至线性规模，能处理24倍更长的序列，且在单层学习三线性交互上大幅超越交叉注意力。

    

    对注意力分数矩阵的传统三线性扩展将来自三个模态（如视觉、语言、音频）的各一个token耦合起来，但其内存和计算量随序列长度N呈O(N³)扩展。我们从可核化的多线性SVD中推导出一个三模态注意力块，其计算和内存随N线性扩展：在24 GiB内存下，它可比显式分数张量处理长24倍的序列；当N=500时，其所需FLOPs比成对注意力少约7倍，当N=4000时则少约48倍。我们的注意力块能在全部三个流中表示三线性交互：它仅用一层就能以93.5%的准确率学习合成的三线性目标，而单个交叉注意力层只能达到50.2%。在CMU-MOSEI情感分析任务上，该注意力块与MulT表现相当，但去掉融合阶段的MulT也同样表现相当，这使得究竟哪些真实世界任务真正需要高阶融合仍是一个悬而未决的问题。

    arXiv:2612.12796v1 Announce Type: new  Abstract: A conventional trilinear extension of the attention score matrix couples one token from each of three modalities (e.g. vision, language, audio) but scales $\mathcal{O}(N^3)$ in memory and compute with sequence length $N$. From the kernelizable multilinear SVD we derive a trimodal attention block that scales linearly in $N$ in compute and memory: on 24 GiB it handles $24\times$ longer sequences than the explicit score tensor, and it needs $\approx 7\times$ fewer FLOPs than pairwise attention when $N{=}500$ and $\approx48\times$ fewer when $N{=}4000$. Our block represents trilinear interactions in all three streams: it learns a synthetic trilinear target in one layer with 93.5% accuracy, where a single cross-attention layer scores 50.2%. On CMU-MOSEI sentiment analysis the block matches MulT, but so does MulT without its fusion stage, which leaves open which real-world tasks actually require higher-order fusion.
    
[^119]: NeuroLens：一个面向帕金森病文献的、证据支撑的、自我更新的检索增强生成工作台

    NeuroLens: An Evidence-Grounded, Self-Updating Retrieval-Augmented Generation Workbench for Parkinson's Disease Literature

    [https://arxiv.org/abs/2612.12791](https://arxiv.org/abs/2612.12791)

    NeuroLens是一个面向帕金森病文献的开放检索增强生成工作台，通过混合检索与交叉编码器重排序，生成每个论断均带有可溯源编号引用的结构化答案。

    

    帕金森病的文献增长速度已超过任何一位研究者所能阅读的范围：自2000年以来，PubMed收录了超过15万篇帕金森病相关出版物，仅2025年就有近1.1万篇发表。通用大型语言模型能够流畅地总结这些文献，但其产生的论断往往无法追溯到具体来源。我们提出了NeuroLens，一个开放的网页工作台，它将领域专用的检索增强生成（RAG）流水线与文献分析功能和证据链接的论文阅读器相结合。NeuroLens采用分节和表格感知的分块方式对PubMed Central中的开放获取帕金森病全文进行索引，使用稠密向量（Qdrant中的bge-small-en-v1.5）与BM25的混合检索并配合倒数排名融合来检索证据，再用ONNX交叉编码器对候选证据重新打分，最后由托管的LLM撰写结构化答案，其中每个论断都带有编号引用。每个引用都能解析到精确的来源位置。

    arXiv:2612.12791v1 Announce Type: new  Abstract: The Parkinson's disease (PD) literature is growing faster than any single researcher can read: PubMed indexes more than 150,000 PD publications since 2000, and close to 11,000 appeared in 2025 alone. General-purpose large language models (LLMs) can summarise this literature fluently, but they often produce claims that cannot be traced to a source. We present NeuroLens, an open web workbench that couples a domain-specific retrieval-augmented generation (RAG) pipeline with literature analytics and an evidence-linked paper reader. NeuroLens indexes open-access PD full texts from PubMed Central using section- and table-aware chunking, retrieves evidence with a hybrid of dense vectors (bge-small-en-v1.5 in Qdrant) and BM25 fused with Reciprocal Rank Fusion, and re-scores candidates with an ONNX cross-encoder before a hosted LLM writes a structured answer in which every claim carries a numbered citation. Each citation resolves to the exact sou
    
[^120]: Forget-Me-Not（勿忘我）：基于大规模强化学习的人形机器人控制的长期视觉记忆

    Forget-Me-Not: Long-horizon Visual Memory for Humanoid Control with Large-Scale Reinforcement Learning

    [https://arxiv.org/abs/2612.12774](https://arxiv.org/abs/2612.12774)

    该论文提出Forget-Me-Not架构，通过基于注意力分数的记忆管理、里程计位姿标记和辅助预测头三种机制，为人形机器人的强化学习策略提供可跨越数秒乃至数分钟的长期视觉记忆，以应对真实世界高度部分可观测的挑战。

    

    强化学习使人形机器人能够直接从深度图像中学习敏捷的全身技能。然而，真实世界是高度部分可观测的，因此策略必须能够记住几秒甚至几分钟之前的观测信息。我们提出了Forget-Me-Not，这是一种通过三种方式为强化学习策略保留长期视觉记忆的架构。首先，我们基于Transformer-XL构建，让策略对过去观测编码的上下文进行注意力处理，其记忆条目的管理不遵循先进先出原则，而是基于注意力分数。其次，我们训练一个里程计网络来估计机器人的位姿，该位姿用于标记每个记忆条目，并且在运动跟踪任务中与参考轨迹相结合以减少跟踪漂移。第三，我们使用辅助预测头来预测高度样本和其他相关的特权信息，以塑造记忆表示。我们将Forget-Me-Not应用于……

    arXiv:2612.12774v1 Announce Type: cross  Abstract: Reinforcement Learning enables humanoids to learn agile whole-body skills directly from depth images. However, the real world is highly partially observable, so policies must be able to remember observations multiple seconds or even minutes ago. We propose Forget-Me-Not, an architecture that keeps a long-horizon visual memory for Reinforcement Learning policies in three ways. First, we build on Transformer-XL and let our policy attend over a context of past observation encodings, whose entries are managed not according to first-in-first-out but based on their attention scores. Second, we train an odometer network to estimate the robot's pose, which is used to tag each memory entry, and, in motion-tracking tasks, combined with the reference trajectory to reduce tracking drift. Third, we use auxiliary heads to predict height samples and other relevant privileged information to shape the memory representations. We apply Forget-Me-Not to c
    
[^121]: Duet：面向压力-速度耦合场的物理启发双流递归学习

    Duet: Physics-Inspired Dual-Stream Recurrent Learning for Coupled Pressure-Velocity Fields

    [https://arxiv.org/abs/2612.12770](https://arxiv.org/abs/2612.12770)

    Duet 提出了一种物理启发的双流递归神经求解器，首次将原生单元递归传播、压力与速度分离的场特定潜流及非对称跨场交换相结合，以线性时间在大型非结构化网格上高效学习压力-速度耦合场。

    

    对于数据驱动的计算流体动力学（CFD）而言，在大型、拓扑可变的非结构化网格上学习压力与速度耦合场仍然极具挑战性。现有方法难以同时支持原生网格单元级预测、无需密集单元间注意力机制的非局部通信，以及对非对称压力-速度耦合的结构化建模。我们提出了 Duet，一种受物理启发的双流递归神经求解器。据我们所知，它是首个同时结合以下三项特性的神经求解器：原生网格单元递归传播、针对压力和速度的不可交换场特定潜流，以及非对称跨场信息交换。沿三个坐标轴的双向门控 Delta（Gated Delta）扫描以线性时间复杂度在原生网格单元上传播信息。多轴分段检索从全局分段池中选取 top-k 摘要，以补充压缩的递归状态并支持非局部通信。双流……（原文摘要在此处截断）

    arXiv:2612.12770v1 Announce Type: cross  Abstract: Learning coupled pressure and velocity fields on large, variable-topology unstructured meshes remains challenging for data-driven computational fluid dynamics (CFD). Existing methods struggle to jointly support native cell-level prediction, nonlocal communication without dense cell-to-cell attention, and structured modeling of asymmetric pressure-velocity coupling. We introduce Duet, a physics-inspired dual-stream recurrent neural solver that, to our knowledge, is the first neural solver to combine native-cell recurrent propagation, non-exchangeable field-specific latent streams for pressure and velocity, and asymmetric cross-field exchange. Bidirectional Gated Delta scans along the three coordinate axes propagate information over native mesh cells in linear time. Multi-axis segment retrieval selects top-k summaries from a global segment pool to complement the compressed recurrent state and support nonlocal communication. The streams c
    
[^122]: EndoVLG：面向内窥镜报告生成的区域到区域视觉-语言建模

    EndoVLG: Region-to-Region Vision-Language Modeling for Endoscopy Report Generation

    [https://arxiv.org/abs/2612.12749](https://arxiv.org/abs/2612.12749)

    提出EndoVLG框架，通过细粒度区域到区域机制将内窥镜图像分解为全局上下文、局部纹理和几何三个临床语义流，克服了传统单全局特征向量稀释微小病灶、丢失形态细节的问题，实现更专业的内窥镜报告自动生成。

    

    胃肠道内窥镜检查对早期癌症筛查至关重要。然而，诊断报告目前仍需人工撰写，这既耗时又缺乏一致性，且繁忙的临床医生常常遗漏临床细节。利用多模态大语言模型（MLLM）自动生成报告是一个自然的发展方向，但现有的MLLM方法将每张内窥镜图像编码为单一的全局特征向量，这会稀释小的病理线索（如息肉）在周围组织噪声中的显著性，并丢弃专业报告所要求的表面纹理和几何形态信息。我们提出EndoVLG来填补这一空白：一个基于细粒度区域到区域机制的自动化内窥镜报告生成框架，它将每张图像分解为三个具有临床意义的流（全局上下文、局部纹理和几何），而非单一的无差别特征向量，从而使整体上下文和细微病灶细节都能得到保留……（摘要原文在此处截断）

    arXiv:2612.12749v1 Announce Type: cross  Abstract: Gastrointestinal endoscopy is essential for early cancer screening. However, diagnostic reports are still written manually. This is timeconsuming and inconsistent, and busy clinicians often omit clinical detail. Automating report generation with multimodal large language models (MLLMs) is a natural direction, but existing MLLM approaches encode each endoscopic image as a single global feature vector. This dilutes small pathological cues, such as polyps, within surrounding-tissue noise, and it discards the surface-texture and geometric morphology that a professional report requires. We propose EndoVLG to address this gap: an automated endoscopy report generation framework built on a Fine-Grained Region-to-Region mechanism that decomposes each image into three clinically meaningful streams (Global Context, Local Texture, and Geometry) instead of one undifferentiated feature vector, so that overall context and fine lesion detail are both 
    
[^123]: 超越硬文本转录：一种面向预训练TTS的连续接口用于构音障碍语音重建

    Beyond Hard Transcripts: A Continuous Interface to Pre-trained TTS for Dysarthric Speech Reconstruction

    [https://arxiv.org/abs/2612.12745](https://arxiv.org/abs/2612.12745)

    提出CP-DSR模块化框架，利用CTC语言学对齐构建连续接口以引导预训练TTS模型，在避免识别-合成级联转录错误传播的同时保留源语音的声学线索，从而实现构音障碍语音的高可懂度重建。

    

    构音障碍是一种运动性言语障碍，由于发音不精确和时间节奏不典型而损害言语可懂度。构音障碍语音重建（DSR）旨在恢复可懂度，使听者能够还原说话者想要表达的信息。然而，识别-合成级联系统可能传播转录错误，而直接的语音到语音系统则面临双重挑战：既要从受损语音中恢复预期的词语，又要以清晰的发音、恰当的时长和自然的韵律将其呈现出来。为解决这一问题，我们提出了连续前缀构音障碍语音重建（CP-DSR），这是一个模块化框架，利用语言学对齐来引导预训练的文本转语音（TTS）模型，同时保留源语音中的声学线索。具体而言，利用连接主义时序分类（CTC）对齐，我们丢弃与空白符对齐的帧，并对每段相同……（原文摘要在此处截断）

    arXiv:2612.12745v1 Announce Type: cross  Abstract: Dysarthria is a motor speech disorder that impairs speech intelligibility through imprecise articulation and atypical timing. Dysarthric speech reconstruction (DSR) aims to restore intelligibility so that listeners can recover the speaker's intended message. However, recognition--synthesis cascades can propagate transcription errors, while direct speech-to-speech systems face the joint challenge of recovering the intended words from impaired speech and rendering them with clear articulation, appropriate duration, and natural prosody. To address this, we propose Continuous-Prefix Dysarthric Speech Reconstruction (CP-DSR), a modular framework that uses linguistic alignment to guide pre-trained text-to-speech (TTS) models while retaining acoustic cues from the source speech. Specifically, using connectionist temporal classification (CTC) alignment, we discard blank-aligned frames and pool the encoder features within each run of identical 
    
[^124]: ASGM：智能体系统哥德尔机器

    ASGM: Agent System G\"odel Machine

    [https://arxiv.org/abs/2612.12732](https://arxiv.org/abs/2612.12732)

    该论文提出 ASGM 范式，将整个多智能体系统作为开放式递归自我改进的基本单元，使其能够动态演化角色构成、协调策略和个体智能体能力，实验显示性能最高提升 65.4%，且系统能自主发现新的专业化角色并重组协作模式。

    

    递归自我改进（RSI）使智能体能够提升自身的能力，然而在现有多智能体系统（MAS）中，智能体如何组织和协作在很大程度上仍取决于外部的人工设计或针对特定查询的设计。我们提出了智能体系统哥德尔机器（ASGM），这是一种将完整的多智能体系统作为开放式自我改进单元的新范式。在执行反馈以及跨进化谱系共享的经验的引导下，ASGM 使多智能体系统能够动态修改其角色构成、协调策略以及单个智能体的能力。在三个基准测试和三种模型骨干上的实验表明，ASGM 持续优于其初始系统，性能提升最高可达 65.4%。进化后的多智能体系统自主发现了新的专业化角色并重组了协作模式，减少了协调和任务验证方面的失败。消融实验证实，允许组织结构的进化是取得这些改进的关键因素。

    arXiv:2612.12732v1 Announce Type: new  Abstract: Recursive self-improvement (RSI) enables agents to improve their own capabilities, yet how agents organize and collaborate in existing multi-agent systems (MAS) remains largely determined by external manual or query-specific designs. We introduce the Agent System G\"odel Machine (ASGM), a paradigm that makes a complete MAS the unit of open-ended self-improvement. Guided by execution feedback and experience shared across evolutionary lineages, ASGM enables a MAS to dynamically modify its role composition, coordination policies, and individual agent capabilities. Experiments across three benchmarks and three model backbones show that ASGM consistently improves upon its initial system, with performance gains of up to 65.4%. The evolved MAS autonomously discovers new specialized roles and reorganize collaboration patterns, reducing coordination and task-verification failures. Ablations confirm that allowing organizational evolutions accounts
    
[^125]: 是什么让智能体技能变得有效？

    What Makes an Agent Skill Effective?

    [https://arxiv.org/abs/2612.12725](https://arxiv.org/abs/2612.12725)

    该论文通过受控的留一法消融实验，首次系统性地验证了智能体技能文档（包含流程、示例、验证和恢复建议四个部分）能大幅提升编码智能体解决真实软件工程任务的成功率。

    

    智能体技能是编码智能体在开始工作前阅读的简短自然语言文档，如今这些技能文档被大量公开发布，但它们的编写多凭直觉，几乎没有证据表明其哪些部分能真正提升性能。我们提出了一种受控的留一法消融实验来分析技能的各个组成部分。针对每个任务，编写一个包含四个部分（流程、示例、验证和恢复建议）的技能，并从中机械地生成六种实验条件：完整技能、四个各自恰好省略其中一个部分的变体，以及无技能基线。我们在 Claude Code 中使用 Claude Haiku 4.5 和 Claude Sonnet 5，在来自 SWE-bench Lite 的 12 个真实 GitHub 问题以及 12 个植入 QuixBugs 缺陷的专门构建代码仓库上进行评估，每个配置进行六次试验（共 1,728 次完整记录的运行）。在 SWE-bench Lite 上，技能将 Haiku 4.5 的解决率从 30.6% 提升至 88.9%，将 Sonnet 5 的解决率从 80.6% 提升至 100%，主要通过……（摘要原文在此处截断）

    arXiv:2612.12725v1 Announce Type: new  Abstract: Agent skills, short natural-language documents that a coding agent reads before it begins work, are now distributed publicly in large numbers, yet they are written by intuition, and there is little evidence on which of their parts improve performance. We present a controlled leave-one-out ablation of skill components. For each task, one skill with four sections (procedure, examples, validation and recovery advice) is written, and six conditions are derived from it mechanically: the full skill, four variants that each omit exactly one section, and a no-skill baseline. We evaluate Claude Haiku 4.5 and Claude Sonnet 5 within Claude Code on 12 real GitHub issues from SWE-bench Lite and 12 purpose-built repositories seeded with QuixBugs defects, with six trials per configuration (1,728 fully logged runs). On SWE-bench Lite, a skill raises the resolved rate from 30.6% to 88.9% for Haiku 4.5 and from 80.6% to 100% for Sonnet 5, principally by d
    
[^126]: VESPER：通过变量特定正则化提升表格深度学习预测性能

    VESPER: Variable-Specific Regularization for Enhancing Predictive Performance in Tabular Deep Learning

    [https://arxiv.org/abs/2612.12720](https://arxiv.org/abs/2612.12720)

    VESPER提出了一种根据输入变量特性进行自适应正则化的框架，通过融合梯度提升机、结构因果模型等外部模型的分析结果，在不移除特征的前提下抑制弱相关特征带来的噪声，从而提升表格深度学习模型的预测性能。

    

    面向表格数据的深度学习模型正在被积极开发，基于多层感知机（MLP）的模型在许多基准数据集上展现出良好的效果。然而，基于MLP的模型在处理包含大量与目标变量弱相关特征的数据时容易过拟合，而现有的统一正则化方法（如权重衰减）往往效果有限。为解决这一问题，我们提出了VESPER，一个根据输入变量特征进行自适应正则化的框架。VESPER采用混合方法，融合了来自外部模型（如梯度提升机和结构因果模型）的分析结果。与硬性特征选择不同，VESPER并不移除特征，而是通过适当的正则化来抑制噪声的不利影响。在使用46个多样化基准数据集的实验中，VESPER-DL模型的表现优于统

    arXiv:2612.12720v1 Announce Type: cross  Abstract: Deep learning (DL) models for tabular data have been actively developed, and multilayer perceptron (MLP)-based models have shown promising results on many benchmark datasets. However, MLP-based models tend to overfit on data containing many features that are weakly correlated with target variables, and existing uniform regularization methods such as weight decay often have limited effect. To address this issue, we propose VESPER, a framework that performs adaptive regularization in accordance with characteristics of input variables. VESPER employs a hybrid approach that incorporates analytical results derived from external models such as gradient boosting machines and structural causal models. Unlike hard feature selection, VESPER does not remove features but instead suppresses the adverse effects of noise through appropriate regularization. In experiments using 46 diverse benchmark datasets, the VESPER-DL-models outperformed both stat
    
[^127]: 神经最优传输的进展

    Advances in Neural Optimal Transport

    [https://arxiv.org/abs/2612.12713](https://arxiv.org/abs/2612.12713)

    本论文提出四项神经最优传输方法创新——Monge gap、非平衡传输扩展、基于条件流匹配的 GENOT 以及 Gromov-Monge gap——并将理论分析与单细胞生物学、域转换和表示学习等应用相结合。

    

    本论文开发了从样本中学习最优传输映射与耦合的神经方法。论文由四项贡献构成：Monge gap（蒙日间隙）通过将分布匹配与传输最优性分离，使得可以使用通用网络架构和任意基础代价函数进行传输映射学习；对非平衡传输的扩展联合学习重加权函数与传输映射，以适应质量和种群构成的差异；GENOT 使用条件流匹配来表示熵正则化耦合，包括可能在结构上不可比较的空间之间的 Gromov-Wasserstein 耦合；最后，Gromov-Monge gap 将几何保持转化为表示学习和潜在因子解耦的学习目标。这些方法将理论分析与单细胞生物学、域转换和表示学习等实际应用相结合。

    arXiv:2612.12713v1 Announce Type: new  Abstract: This thesis develops neural methods for learning optimal transport maps and couplings from samples. Four contributions structure the manuscript. The Monge gap enables transport-map learning with general architectures and ground costs by separating distribution matching from transport optimality. An extension to unbalanced transport jointly learns reweighting functions and a map to accommodate differences in mass and population composition. GENOT uses conditional flow matching to represent entropic couplings, including Gromov-Wasserstein couplings between potentially incomparable spaces. Finally, the Gromov-Monge gap turns geometry preservation into a learning objective for representations and latent-factor disentanglement. These approaches combine theoretical analysis with applications to single-cell biology, domain translation and representation learning.
    
[^128]: LEAP：面向标注稀缺大标签空间上下文学习的标签高效证据增强提示方法

    LEAP: Label-Efficient Evidence-Augmented Prompting for Annotation-Scarce Large-Label-Space In-Context Learning

    [https://arxiv.org/abs/2612.12709](https://arxiv.org/abs/2612.12709)

    该论文提出LEAP框架，将标注稀缺的大标签空间上下文学习重新表述为两阶段语义推理任务——先定位紧凑的候选标签集再在缩小空间内精化语义边界，从而缓解标签竞争并提升细粒度分类能力。

    

    大语言模型（LLMs）展现出了强大的上下文学习（ICL）能力，但其在标签空间庞大且细粒度、标注稀缺的分类任务中的表现仍然有限。现有的ICL方法主要聚焦于示例检索，而将对整个标签空间的预测视为单阶段决策过程。随着标签空间的增大，这种设计引入了过度的标签竞争，使细粒度的语义区分变得愈发困难。本文提出了LEAP，一个面向标注稀缺大标签空间ICL的标签高效证据增强提示框架。我们将这一ICL任务重新表述为一个两阶段语义推理问题：LEAP不再直接从整个标签空间预测标签，而是先定位一个紧凑的候选标签集合，然后在缩小后的搜索空间内进行语义边界精化。在第一阶段，查询-标签匹配……（摘要在此处被截断）

    arXiv:2612.12709v1 Announce Type: new  Abstract: Large language models (LLMs) have shown strong in-context learning (ICL) abilities, but their performance remains limited in annotation-scarce classification tasks with large and fine-grained label spaces. Existing ICL methods mainly focus on demonstration retrieval while treating prediction over the full label space as a single-stage decision process. As the label space grows, this formulation introduces excessive label competition and makes fine-grained semantic distinctions increasingly difficult. In this paper, we propose LEAP, a Label-Efficient Evidence-Augmented Prompting framework for annotation-scarce large-label-space ICL. We reformulate this ICL task as a two-stage semantic reasoning problem. Instead of directly predicting labels from the entire label space, LEAP first localizes a compact candidate label set and then performs semantic boundary refinement within the reduced search space. In the first stage, a Query-Label Matchin
    
[^129]: 上下文学习中演示捷径的自适应上下文校准

    Adaptive Contextual Calibration for Demonstration Shortcuts in In-Context Learning

    [https://arxiv.org/abs/2612.12704](https://arxiv.org/abs/2612.12704)

    该论文提出自适应上下文校准（ACC）框架，利用轻量级神经网络将校准过程转化为黑盒前向计算，克服了传统固定模板和静态先验校准方法在复杂多样化提示场景下适应性差、性能下降的问题。

    

    arXiv:2612.12704v1 Announce Type: new　摘要：上下文学习（ICL）的出现使大语言模型（LLMs）能够充分发挥其少样本推理能力。然而，ICL对上下文变化仍然高度敏感，导致预测结果存在偏差且不稳定。为了缓解这些问题，现有的校准方法通过稳定大语言模型的边缘标签分布来增强预测的可靠性和置信度。然而，这些方法通常依赖固定模板或静态先验概率，限制了其对复杂或多样化提示的适应能力，并且经常导致在多样化场景中的性能下降。为了克服这些局限性，本工作提出了一种自适应上下文校准（ACC）框架，该框架利用轻量级神经网络来近似校准过程，有效地将校准转化为黑盒前向计算。ACC采用多粒度滑动窗口划分来提取多……

    arXiv:2612.12704v1 Announce Type: new  Abstract: The emergence of In-Context Learning (ICL) has enabled Large Language Models (LLMs) to fully exploit their few-shot reasoning capabilities. However, ICL remains highly sensitive to contextual variations, resulting in biased and unstable predictions. To mitigate these issues, existing calibration methods stabilize the marginal label distribution of LLMs to enhance prediction reliability and confidence. Yet, these approaches commonly rely on fixed templates or static prior probabilities, limiting their adaptability to complex or diverse prompts and often leading to performance degradation in diverse scenarios. To overcome these limitations, this work proposes an Adaptive Contextual Calibration (ACC) framework that leverages a lightweight neural network to approximate the calibration process, effectively transforming calibration into a black-box forward computation. ACC employs multi-granularity sliding-window partitioning to extract multi-
    
[^130]: TS-Merging：面向时间序列预测的时序特征感知动态模型合并

    TS-Merging:Temporal Feature-Aware Dynamic Model Merging for Time Series Forecasting

    [https://arxiv.org/abs/2612.12700](https://arxiv.org/abs/2612.12700)

    提出了TS-Merging，一种时序特征感知的动态模型合并方法，通过轻量级路由器根据输入窗口的局部时间特征动态整合多个专家模型的互补知识，并利用相邻窗口的连续性通过批次级路由提升效率，解决了现有模型合并方法在时间序列预测中难以实现窗口级适配和跨专家知识整合的问题。

    

    现有的模型合并研究主要集中于图像和文本任务，而其在时间序列预测中的适用性仍未得到充分探索。我们研究表明，与通常被视为离散实例的图像或文本样本不同，时间序列是局部连续的窗口，其时间模式在同一数据集内部差异显著，且在不同数据集之间相互重叠，这导致现有的模型合并方法难以实现窗口级适配和跨专家知识整合。基于这一观察，我们提出了TS-Merging，一种时序特征感知的动态模型合并方法。TS-Merging采用轻量级路由器，根据每个输入窗口的局部时间特征推断不同专家模型对窗口的贡献，并动态整合它们的互补知识。为了提高效率，该方法进一步利用相邻窗口的连续性，通过批次级路由并结合冲突感知机制来进行模型合并。

    arXiv:2612.12700v1 Announce Type: new  Abstract: Existing model merging studies have focused primarily on image and text tasks, while their applicability to time series forecasting remains underexplored. We show that, unlike image or text samples that are typically treated as discrete instances, time series are locally continuous windows whose temporal patterns vary substantially within the same dataset and overlap across datasets, causing existing model merging methods to struggle with window-level adaptation and cross-expert knowledge integration.Motivated by this observation, we propose TS-Merging, a temporal feature-aware dynamic model merging method. TS-Merging employs a lightweight router to infer how different experts would contribute to each input window based on its local temporal features and dynamically integrates their complementary knowledge. To improve efficiency, it further exploits the continuity of adjacent windows through batch-level routing and combines conflict-awar
    
[^131]: 未走的PFAD之路：通过特征仿射分解刻画多义性

    The PFAD Not Taken: Characterizing Polysemanticity via Feature Affine Decomposition

    [https://arxiv.org/abs/2612.12690](https://arxiv.org/abs/2612.12690)

    本文提出PFAD方法，通过将硬路由的仿射模型混合拟合到神经特征在采样数据上的响应来刻画多义性，并引入有效分解秩（EDR）量化组件数量，实验表明该方法能发现被最强激活样本掩盖的响应模式。

    

    多义性是指单个神经特征对多个表面上不相关的模式产生响应的现象。仅检查激活该特征最强的输入可能会遗漏引发中等响应的模式。我们提出了PFAD（通过特征仿射分解研究多义性），该方法在一个采样数据集上，对特征在各样本上的响应拟合硬路由的仿射模型混合体。每个组件通过代表性图像进行描述，并在条件允许时用对齐的文本标签加以说明。我们使用有效分解秩（EDR）来概括各组件的普遍性与几何差异性，其解释需结合数据集、参考嵌入、路由规则及模型选择设置等因素。在已知混合成分的受控实验中，在多个模型选择阈值下，EDR随源组件数量的增加而增长。PFAD还能部分恢复在引发最强激活的样本中不存在的共同响应模式。

    arXiv:2612.12690v1 Announce Type: cross  Abstract: Polysemanticity refers to a neural feature responding to several apparently unrelated patterns. Inspecting only the inputs that activate it most strongly can miss patterns that elicit moderate responses. We introduce PFAD (Polysemanticity via Feature Affine Decomposition), which fits a hard-routed mixture of affine models to a feature's responses across a sampled dataset. Each component is described through representative images and, when available, aligned text labels. We summarize component prevalence and geometric distinctness using the Effective Decomposition Rank (EDR), interpreted relative to the dataset, reference embedding, routing rule, and model-selection settings. In controlled experiments with known mixtures, EDR increases with the number of source components at several model-selection thresholds. PFAD also partially recovers a common response pattern absent from the examples that elicit the strongest activations. For neuro
    
[^132]: 面向物联网发射器认证、欺骗防御与空间感知联合处理的正交双茎白盒胞层网络

    Orthogonal Dual-Stalk White-Box Cellular Sheaf Networks for Joint IoT Emitter Authentication, Spoofing Defense, and Spatial Sensing

    [https://arxiv.org/abs/2612.12684](https://arxiv.org/abs/2612.12684)

    该论文提出PhySheaf——一种零学习权重的白盒胞层网络框架，通过正交子空间分裂将前导信号分解为硬件茎与空间茎，联合实现物联网物理层认证、欺骗防御与空间感知，同时克服黑盒图学习中的位置捷径、同质性污染与开集崩溃问题。

    

    分布式物联网基础设施——涵盖无蜂窝接入点（AP）网络与相干天线网关——构成了非欧几里得的二部无线图。然而，用于物理层认证、欺骗防御与空间感知联合处理的图表示学习面临三大障碍：静态位置捷径、介质访问控制（MAC）欺骗与AP振荡器异步所导致的同质性污染，以及黑盒神经层网络中的过参数化与开集崩溃。我们提出了PhySheaf，一个白盒胞层框架，通过正交子空间分裂、顶点锚定的规范平凡化以及上边界跳变来建模多径耦合、振荡器偏移与MAC欺骗。闭式QR-维纳茎结构（零学习权重）将每个前导信号划分为正交的硬件茎与空间茎，并在其上进行上同调展开，剥离漂移不变的1-余链振荡……（摘要在此处截断）

    arXiv:2612.12684v1 Announce Type: cross  Abstract: Distributed Internet of Things (IoT) infrastructures---spanning Cell-Free access-point (AP) networks and coherent antenna gateways---form non-Euclidean bipartite wireless graphs. However, Graph Representation Learning (GRL) for joint physical-layer authentication, spoofing defense, and spatial sensing faces three obstacles: static position shortcuts, homophilic corruption under Medium Access Control (MAC) spoofing and asynchronous AP oscillators, and overparameterization with open-set collapse in black-box neural sheaves. We propose \textbf{PhySheaf}, a white-box cellular sheaf framework modeling multipath coupling, oscillator offsets, and MAC spoofing via orthogonal subspace splitting, vertex-anchored gauge trivialization, and coboundary jumps. A closed-form QR--Wiener stem (zero learned weights) partitions each preamble into orthogonal hardware and spatial stalks, on which cohomological unfolding strips drift-invariant 1-cochain osci
    
[^133]: 基于小型语言模型的自适应防护栏：通过混合损失LoRA微调实现对抗鲁棒性

    Adaptive SLM-Based Guardrails via Hybrid Loss LoRA Fine-tuning for Adversarial Robustness

    [https://arxiv.org/abs/2612.12682](https://arxiv.org/abs/2612.12682)

    该论文提出一种基于小型语言模型冻结特征提取与混合损失（监督对比学习+交叉熵）LoRA微调的轻量级自适应防护栏框架，能在新攻击出现导致基线性能下降时快速恢复超过95%的原始性能。

    

    这项工作提出了一种轻量级自适应防护栏框架，通过一种新颖的混合目标将监督对比学习与交叉熵损失相结合，能够在保持计算效率的同时快速适应新威胁。所提出的方法利用小型语言模型作为冻结的特征提取器，选取最佳中间层，然后应用低秩适应（LoRA）进行参数高效微调。混合损失机制引入了难度感知加权，基于锚点相对相似度统计来强调几何上具有挑战性的样本，从而同时提升表征质量和分类性能。当新的攻击浪潮出现并使基线性能下降高达29%时，混合方法能够恢复超过95%的原始性能，相比纯分类损失导向学习最多提升2%，相比纯表征导向学习提升3.8%。

    arXiv:2612.12682v1 Announce Type: new  Abstract: This work presents a lightweight adaptive guardrail framework that combines supervised contrastive learning with cross-entropy loss through a novel hybrid objective, enabling rapid adaptation to new threats while maintaining computational efficiency. The proposed approach leverages a small language model as a frozen feature extractor using an optimal intermediate layer, then applies Low-Rank Adaptation (LoRA) for parameter-efficient fine-tuning. The hybrid loss mechanism incorporates hardness-aware weighting that emphasizes geometrically challenging samples based on anchor-relative similarity statistics, improving both representation quality and classification performance. When new attack waves emerge and degrade baseline performance by up to 29%, the hybrid approach recovers over 95% of original performance, outperforming purely classification loss-oriented learning maximum by 2% and purely representation-oriented learning by 3.8%. Usin
    
[^134]: LatentShield：具有决策边界监控的可组合潜空间多智能体系统

    LatentShield: Composable Latent Multi-Agent Systems with Decision-Boundary Monitoring

    [https://arxiv.org/abs/2612.12681](https://arxiv.org/abs/2612.12681)

    该论文提出LatentShield框架，将多智能体工作流划分为内部以潜空间通信、跨边界仅传递文本消息的多智能体决策单元（MDU），并在每个决策节点生成输出前通过可训练读出模块监控潜轨迹以预测有害合规风险，兼顾潜空间通信效率与安全性。

    

    潜空间通信使语言模型智能体能够直接交换连续表示，但这也消除了传统基于文本的监控器所能检查的文本交接环节。我们提出了LatentShield，它将双尺度通信架构与决策边界处的安全监控相结合。我们不将潜状态传播到整个智能体图中，而是将工作流划分为多智能体决策单元（MDU）：智能体在每个MDU内部以潜空间进行通信，而只有token空间的消息可以跨MDU边界传递。每个MDU以一个指定的决策节点结束。在该节点生成单元的token输出之前，LatentShield会读取贡献者的潜空间轨迹并预测有害合规的风险。一个可训练的读出模块应用学习到的查询注意力机制来池化变长轨迹，并使用MLP对齐器将池化后的表示映射到冻结的Llama Guard的隐藏空间中，无需……（摘要在此截断）

    arXiv:2612.12681v1 Announce Type: new  Abstract: Latent communication lets language-model agents exchange continuous representations directly, but removes the textual handoffs inspected by conventional text-based monitors. We introduce LatentShield, which combines a two-scale communication architecture with safety monitoring at decision boundaries. Rather than propagate latent states through an entire agent graph, we partition the workflow into Multi-Agent Decision Units (MDUs): agents communicate in latent space within each MDU, while only token-space messages cross MDU boundaries. Each MDU ends at a designated decision node. Immediately before that node generates the unit's token output, LatentShield reads the contributor latent trajectory and predicts the risk of harmful compliance. A trainable readout applies learned-query attention to pool the variable-length trajectory and uses an MLP aligner to map the pooled representation into the hidden space of a frozen Llama Guard, without 
    
[^135]: GS-Filter：面向抗锯齿3D高斯泼溅的神经滤波器

    GS-Filter: Neural Filtering for Anti-Aliased 3D Gaussian Splatting

    [https://arxiv.org/abs/2612.12680](https://arxiv.org/abs/2612.12680)

    提出了轻量级、即插即用的屏幕空间神经滤波器GS-Filter，利用小型U-Net学习渲染图像与参考图像之间的残差，从而在保留细粒度细节的同时消除3D高斯泼溅中的针状抗锯齿伪影。

    

    3D高斯泼溅（3DGS）已经彻底改变了3D重建与实时渲染。然而，当采样频率发生变化时，尤其是在焦距或相机距离改变的情况下，它仍然容易产生明显的针状伪影。现有解决方案通过在优化过程中对高斯的尺度施加约束来缓解此类伪影，但这往往会导致过度模糊并丢失细粒度细节。为了解决这一问题，我们提出了GS-Filter，一种面向3DGS的轻量级屏幕空间神经滤波器，它不仅即插即用，而且与现有的3DGS抗锯齿框架相互正交、可叠加使用。受实时渲染中后处理技术（如去噪和抗锯齿）的启发，GS-Filter采用一个小型U-Net骨干网络来学习3DGS渲染图像与参考图像之间的残差。为了充分发挥神经滤波的能力，我们引入熵图（entropy map）作为辅助输入来刻画……

    arXiv:2612.12680v1 Announce Type: cross  Abstract: 3D Gaussian Splatting (3DGS) has revolutionized 3D reconstruction and real-time rendering. However, it remains prone to prominent needle-like artifacts when the sampling frequency shifts, particularly during changes in focal length or camera distance. While existing solutions mitigate such artifacts by imposing constraints on Gaussians' scale during optimization, they often lead to over-blurring and a loss of fine-grained details. To address this, we propose GS-Filter, a lightweight, screen-space neural filter for 3DGS, which is not only plug-and-play but also orthogonal to existing 3DGS anti-aliasing frameworks. Inspired by post-processing techniques (e.g., denoising and anti-aliasing) in real-time rendering, GS-Filter employs a small U-Net backbone to learn the residuals between 3DGS's rendered images and reference images. To fully exploit the neural filtering capability, we introduce an entropy map as an auxiliary input to character
    
[^136]: UniCon：面向参数化CAD装配的统一约束集学习

    UniCon: Unified Constraint Set Learning for Parametric CAD Assembly

    [https://arxiv.org/abs/2612.12676](https://arxiv.org/abs/2612.12676)

    UniCon提出统一框架，通过尺度解耦B-Rep编码、度量感知的跨零件面配对交互以及自回归约束集解码与子集格动态规划，从已验证约束集中学习并输出多个候选装配约束集，克服了现有方法单一预测、尺度混淆与独立评分的局限。

    

    装配两个边界表示（B-Rep）零件需要一组几何约束原子来共同约束它们的相对位姿，然而多种不同的组合可以产生相同的装配效果。现有方法为每个零件对仅预测单个连接，依赖的面特征无法区分形状相同但绝对尺寸不同的面，并且在对面配对评分时基本相互独立。我们提出UniCon，它通过三个模块从经过验证的约束集池中学习。尺度解耦B-Rep编码器将每个面分解为尺度不变的形状嵌入和显式的度量通道。度量感知配对交互模块通过轴向注意力和多带宽尺寸一致性信号联合细化所有跨零件的面配对。约束集解码器以自回归方式选择约束原子，并通过子集格动态规划对每个已验证约束集在其所有插入顺序上的概率求和。在测试阶段，UniCon返回前五个约束集……

    arXiv:2612.12676v1 Announce Type: cross  Abstract: Assembling two B-Rep parts requires a set of geometric constraint atoms that jointly restrict their relative pose, yet multiple distinct combinations can produce the same assembly. Existing methods predict a single joint per part pair, rely on face features that cannot distinguish faces of identical shape but different absolute size, and score face pairs largely independently. We propose UniCon, which learns from a pool of verified constraint sets via three modules. The Scale-Decoupled B-Rep Encoder factorizes each face into a scale-invariant shape embedding and an explicit metric channel. Metric-Aware Pair Interaction refines all cross-part face pairs jointly with axial attention and a multi-bandwidth size-agreement signal. The Constraint-Set Decoder selects atoms autoregressively and sums each verified set's probability over its insertion orders via a subset-lattice dynamic program. At test time, UniCon returns the top five sets, eac
    
[^137]: 量化决策树中的特征关键性：复杂性与算法（扩展版）

    Quantifying Feature Criticality in Decision Trees: Complexity and Algorithms (Extended Version)

    [https://arxiv.org/abs/2612.12674](https://arxiv.org/abs/2612.12674)

    该论文提出基于均匀采样和尺寸平衡采样的两种特征关键性概率来量化决策树中特征的重要性，证明了其精确计算是 #P-难的，并开发了实用的 CNF 编码来应对这一计算难题。

    

    弱溯因解释能够识别出足以保证分类器预测的特征子集 S ⊆ N，但它无法量化在可能存在的众多充分特征子集中，单个特征 i ∈ S 的关键程度。我们通过关键性概率来研究决策树中的这一问题，该概率衡量在采样包含某特征的特征子集时，该特征是关键的似然性。当子集 S ⊆ N 对预测是充分的、但从 S 中移除特征 i 会破坏其充分性时，称特征 i 对该子集是关键的。我们研究了两种关键性概率，分别记为 CP_U 和 CP_S，它们分别基于对特征子集的均匀采样和尺寸平衡采样。我们证明了对于决策树而言，这两种量的精确计算都是 #P-难的。尽管存在这种计算复杂性，我们开发了两种实用的合取范式（CNF）编码，可以减少……

    arXiv:2612.12674v1 Announce Type: new  Abstract: Weak abductive explanations identify feature subsets $S \subseteq N$ that are sufficient to guarantee a classifier's prediction, but they do not quantify how critical individual features $i \in S$ are across the many sufficient feature subsets that may exist. We study this question for decision trees through criticality probabilities, which measure the likelihood a feature is critical when sampling feature subsets containing it. A feature $i$ is critical for a subset $S \subseteq N$ when $S$ is sufficient for the prediction, but removing $i$ from $S$ breaks sufficiency. We study two criticality probabilities, denoted by $\mathsf{CP}_{U}$ and $\mathsf{CP}_{S}$, based respectively on uniform and size-balanced sampling over feature subsets. We show that exact computation of both quantities is $\#\mathsf{P}$-hard for decision trees. Despite this hardness, we develop two practical conjunctive normal form (CNF) encodings that reduce $\mathsf{C
    
[^138]: 压缩之压缩：面向神经纹理压缩的字节可压缩特征网格

    Compressing the Compression: Byte-Compressible Feature Grids for Neural Texture Compression

    [https://arxiv.org/abs/2612.12666](https://arxiv.org/abs/2612.12666)

    该论文提出字节可压缩特征网格，使神经纹理压缩在解码为BCn的部署方式下获得更优的磁盘率失真性能，克服了现有方法仅在极高压缩比下才能超越Oodle Texture优化BCn流水线的局限。

    

    日益增多的高分辨率纹理资产大幅增加了游戏安装包的体积。神经纹理压缩（NTC）可以通过两种主要方式部署到游戏引擎中。第一种方式是在每次纹理查找时采样并解码神经纹理，但相邻的GPU线程可能访问不同的纹理专用多层感知机（MLP），从而显著降低性能。第二种方式则是在纹理进入纹理流送系统时将其完整解码为BCn格式，从而将神经网络推理从对帧时间敏感的渲染路径中移除。然而，采用后一种方式的现有NTC方法只有在极高压缩比下才能在磁盘压缩方面超越成熟的Oodle Texture优化BCn流水线，而此时重建质量会明显下降。为解决这一局限，我们提出了用于神经纹理压缩的字节可压缩特征网格，提升了磁盘上的率失真性能……

    arXiv:2612.12666v1 Announce Type: cross  Abstract: The growing number of high-resolution texture assets substantially increases game package sizes. Neural texture compression (NTC) can be deployed in game engines in two main ways. The first samples and decodes neural textures for every texture lookup, but neighboring GPU threads may access different texture-specific multilayer perceptrons (MLPs), markedly reducing performance. The second instead decodes complete textures into BCn as they enter the texture-streaming system, thereby removing neural network inference from the frame-time-critical rendering path. However, existing NTC methods that adopt the latter approach outperform mature Oodle Texture--optimized BCn pipelines in on-disk compression only at extremely high compression ratios, where reconstruction quality degrades considerably. To address this limitation, we introduce byte-compressible feature grids for neural texture compression, improving on-disk rate--distortion performa
    
[^139]: ProcessLID：基于局部内在维度的LLM推理逐步内部奖励

    ProcessLID: Step-wise Internal Reward in LLM Reasoning via Local Intrinsic Dimension

    [https://arxiv.org/abs/2612.12665](https://arxiv.org/abs/2612.12665)

    ProcessLID是一种免训练的表示方法，利用局部内在维度为LLM数学推理生成准确的步骤级正确性信号，无需外部评判器或过程奖励模型即可在多个基准上达到最先进的步骤级和结果级性能。

    

    准确的步骤级正确性信号是实现可靠LLM数学推理的关键。先前的工作要么在推理时调用外部评判器或过程奖励模型（PRM），带来沉重的计算负担，要么利用内部表示但只能产生缺乏步骤粒度的结果级信号。我们提出了ProcessLID，这是一种基于局部内在维度的免训练、基于表示的方法，能够产生步骤级正确性信号。在四个数学基准上对六个模型的评估中，ProcessLID达到了步骤级和结果级的最先进性能，并在推理时设置中保持竞争力。最后，我们提供了分析来解释我们方法的有效性。

    arXiv:2612.12665v1 Announce Type: new  Abstract: Accurate step-level correctness signals are key to reliable LLM mathematical reasoning. Prior work either invokes external judges or Process Reward Models at inference time, incurring heavy compute, or leverages internal representations but yields outcome-level signals without step-wise granularity. We introduce ProcessLID, a training-free, representation-based method grounded in local intrinsic dimension that produces step-level correctness signals. Across six models on four math benchmarks, ProcessLID attains the state-of-the-art step-level and outcome-level performance and remains competitive in inference-time settings. Lastly, we provide analyses explaining the effectiveness of our methodology.
    
[^140]: 谁翻译了佛陀之言？TripitakaBench：千年汉译佛经的译者归属、断代与分类

    Who Translated the Buddha's Word? TripitakaBench: Attributing, Dating, and Classifying a Millennium of Chinese Sutras

    [https://arxiv.org/abs/2612.12664](https://arxiv.org/abs/2612.12664)

    该论文提出了TripitakaBench，首个基于大正藏构建的统一基准数据集，涵盖1,010部佛经的5,413个段落，用于译者归属、断代和部类分类三项任务，并通过严格的数据清洗与分离策略，系统评估了传统机器学习方法、预训练语言模型和零样本大语言模型在千年汉译佛经文本分析上的表现。

    

    汉语佛教经典保存了数个世纪的跨文化翻译成果，但仅靠数字化无法为自然语言处理（NLP）评估提供受控的基础。我们提出TripitakaBench，这是一个统一的基准数据集，包含来自大正藏1,010部佛经的5,413个段落，用于译者归属、时期分类和部类分类三项任务。标签来源于历史题记和目录记录。我们过滤了带有标签的段落，对重叠的文本族进行分组，并保持训练集与测试集的佛经相互分离。在完整的测试集上，字符级n-gram朴素贝叶斯在三个任务上分别得分0.275/0.207/0.306，而古汉语BERT的得分分别为0.273/0.303/0.407。在每项任务200条样本的统一评估集上，零样本大语言模型（LLM）的准确率在译者归属任务上为0.355至0.620，在时期分类任务上为0.280至0.550，在部类分类任务上为0.410至0.695。

    arXiv:2612.12664v1 Announce Type: cross  Abstract: Chinese Buddhist scriptures preserve centuries of cross-cultural translation, but digitization alone does not provide a controlled basis for natural language processing (NLP) evaluation. We introduce TripitakaBench, a unified benchmark of 5,413 paragraphs from 1,010 sutras of the Taisho canon for translator attribution, period classification, and canonical-division classification. Labels are derived from historical colophons and catalogue records. We filter label-bearing passage, group overlapping text families, and keep training and test sutras separate. On the full test splits, character $n$-gram Naive Bayes scores 0.275/0.207/0.306, whereas Ancient-Chinese BERT scores 0.273/0.303/0.407 across the three tasks. On a common 200-item evaluation sample per task, the accuracy of zero-shot large language models (LLMs) ranges from 0.355 to 0.620 for translator attribution, 0.280 to 0.550 for period classification, and 0.410 to 0.695 for can
    
[^141]: 从AI建议到审计优先级：评估人类异议能否改进模型风险队列

    From AI Advice to Audit Priority: Evaluating Whether Human Dissent Improves Model-Risk Queues

    [https://arxiv.org/abs/2612.12663](https://arxiv.org/abs/2612.12663)

    该研究提出了一个仅依赖观察到的病例-读者配对数据的面向读者配对评估框架，用以区分“人类异议是否能富集AI错误”与“预设更新能否改进现有风险队列”两个层面，并发现在固定审计预算下，人类异议虽能持续将AI错误集中于队列前端，但相对于现有基于风险的排序其增量价值并不一致。

    

    人类在接触AI建议之后形成的判断，无法作为AI是否正确的独立参考标准，但人类对AI建议的异议仍可能预示AI的错误。在固定审计预算的条件下，关键问题并非异议能否单独识别错误，而是将其加入现有的基于风险的排序后，能否帮助相同规模的队列捕获更多经过独立验证的错误。我们引入了一个面向读者的配对评估框架，该框架仅使用观察到的病例-读者配对数据，并将两个层面区分开来：异议相较于随机排序是否更能富集AI错误（L1），以及预先设定的更新能否改进现有的风险队列（L2）。在各项回顾性场景中，异议始终将AI错误集中于审计队列的前端，但其相对于现有风险队列的增量价值存在差异。在一项单独留出的单中心睡眠分期评估中，同样的预定更新……（摘要原文在此处截断）

    arXiv:2612.12663v1 Announce Type: new  Abstract: Human judgments formed after exposure to AI advice cannot serve as an independent reference standard for whether the AI is correct, yet human dissent from AI recommendations may still signal AI error. Under a fixed audit budget, the relevant question is not whether dissent identifies errors in isolation, but whether adding it to an existing risk-based ranking helps a queue of the same size capture more independently verified errors. We introduce a reader-aware, paired evaluation framework that uses only observed case-reader pairs and separates whether dissent enriches AI errors over random ranking (L1) from whether a prespecified update improves an existing risk queue (L2). Across the retrospective settings, dissent consistently concentrated AI errors near the front of the audit queue, but its incremental value over existing risk queues varied. In a separate held-out, single-center sleep-staging evaluation, the same prespecified update i
    
[^142]: 测量错误：评估大语言模型中的代码幻觉

    Measuring the Mistakes: Evaluating Code Hallucinations in LLMs

    [https://arxiv.org/abs/2612.12651](https://arxiv.org/abs/2612.12651)

    该论文首次系统性地研究了代码生成、调试、重构和编辑四种编码任务以及Python、C++、Java三种编程语言中的代码幻觉现象，并提出了任务无关、语言无关的代码可靠性指数（CRI）来评估大语言模型的代码幻觉。

    

    大语言模型在从自然语言生成代码方面展现出强大的能力，通过GitHub Copilot、Cursor和Codex等工具在现代软件开发中得到了广泛应用。然而，这些模型容易生成看似功能正常但偏离用户预期需求的代码，这种现象被称为代码幻觉。以往关于代码幻觉的研究主要集中于代码生成任务，其他编码任务尚未得到充分探索。在本工作中，我们对四种编码任务中的代码幻觉进行了系统性研究，包括代码生成、调试、重构和编辑。此外，为了分析模型在不同编程语言上的行为，我们研究了现实世界系统中广泛使用的三种语言中的幻觉现象：Python、C++和Java。最后，我们提出了代码可靠性指数，这是一个任务无关且语言无关的度量指标，用于评估代码幻觉。

    arXiv:2612.12651v1 Announce Type: cross  Abstract: Large Language Models (LLMs) have shown strong capabilities in generating code from natural language, leading to their widespread adoption in modern software development through tools such as GitHub Copilot, Cursor, and Codex. However, these models are prone to generating code that often appears functional but deviates from the user's intended requirement, a phenomenon known as code hallucination. Previous works on code hallucination have primarily examined code generation tasks, leaving other coding tasks underexplored. In this work, we conduct a systematic study of code hallucinations across four coding tasks, including code generation, debugging, refactoring, and editing. Furthermore, to analyze model behavior across programming languages, we study hallucinations in three widely adopted languages used in real-world systems: Python, C++, and Java. Finally, we introduce the Code Reliability Index (CRI), a task-agnostic and language-ag
    
[^143]: S2B-STAR：在安全强化学习中从反事实影子到边界反馈

    S2B-STAR: From Counterfactual Shadows to Boundary Feedback in Safe Reinforcement Learning

    [https://arxiv.org/abs/2612.12642](https://arxiv.org/abs/2612.12642)

    提出S2B-STAR这一无模型方法，通过反事实影子审计与边界数据收集，将无法执行的高风险动作转化为可用的训练反馈，从而在安全强化学习中实现执行前的风险预判。

    

    在执行前预判危险动作对于安全强化学习（RL）至关重要，然而信息量最大的反事实动作往往恰恰是那些本应保持未执行的动作。学习得到的代价评论家可以为这些动作打分，但在缺乏观测代价或后继状态的情况下，它们无法直接提供贝尔曼监督。为了将反事实风险转化为真实的训练反馈，我们提出了动作空间风险的影子到边界结构化测试方法（S2B-STAR），这是一种用于反事实影子审计和边界数据收集的无模型方法。在每个被审计的状态，近期的actor漂移定义了更新优先的搜索几何结构，同时由双代价评论家对有限的结构化影子集合进行排序。S2B-STAR将得分最高的影子视为一个方向，从确定性actor动作出发向该方向搜索有限网格，并执行其前缀仍满足评分可行性的最远网格点。由此产生的转换支持……（摘要在此处被截断）

    arXiv:2612.12642v1 Announce Type: cross  Abstract: Anticipating risky actions before execution is important for safe reinforcement learning (RL), yet the most informative counterfactual actions are often precisely those that should remain unexecuted. A learned cost critic can score these actions, but without observed costs or successor states they cannot directly provide Bellman supervision. To turn counterfactual risk into real training feedback, we propose Shadow-to-Boundary Structured Testing of Action-Space Risk (S2B-STAR), a model-free method for counterfactual shadow auditing and boundary-data collection. At each audited state, recent actor drift defines an update-prioritized search geometry, while twin cost critics rank a finite set of structured shadows. S2B-STAR treats the top-scored shadow as a direction, searches a finite grid from the deterministic actor action toward it, and executes the farthest grid point whose prefix remains score-feasible. The resulting transition supp
    
[^144]: 仅凭视觉内容对多模态RAG进行投毒：攻击、分析与防御

    Poisoning Multimodal RAG Through Visual Content Alone: Attacks, Analysis, and Defenses

    [https://arxiv.org/abs/2612.12639](https://arxiv.org/abs/2612.12639)

    该论文提出Vis-Poison——一种仅利用视觉内容的纯视觉多模态RAG知识投毒攻击，配套知识感知评估方法与视觉证据事实性基准VEF-Bench，并对攻击机理和防御手段进行了系统分析。

    

    多模态检索增强生成（RAG）在检索到的图像歪曲与查询相关的事实时，容易受到视觉知识投毒的攻击。先前关于多模态RAG投毒的研究主要通过文本载荷（如被操纵的描述文字或嵌入图像中的文本）攻击这些系统，且仅报告总体攻击成功率（ASR），这掩盖了有毒证据推翻原本正确答案的发生频率。同时，现有的图像事实性基准忽视了实体与问题背景对判断的影响。为此，我们提出了Vis-Poison，一种新颖的纯视觉知识投毒攻击，并配套提出一种知识感知评估方法，该方法根据生成器在无检索情况下能否正确回答来定义两种知识状态。为评估多模态大语言模型（MLLM）检测视觉错误信息的能力，我们引入了视觉证据事实性基准（VEF-Bench），包含1,260个事实性……

    arXiv:2612.12639v1 Announce Type: cross  Abstract: Multimodal retrieval-augmented generation (RAG) is vulnerable to visual knowledge poisoning when retrieved images misrepresent query-relevant facts. Prior work on multimodal RAG poisoning largely targets these systems through textual payloads, such as manipulated captions or text embedded in images, and reports aggregate attack success rates (ASRs), which obscure how often poisoned evidence overturns otherwise correct answers. Meanwhile, existing image factuality benchmarks overlook how entity and question context shape judgments. To this end, we present Vis-Poison, a novel purely visual knowledge poisoning attack, together with a knowledge-aware evaluation that defines two knowledge regimes based on whether the generator answers correctly without retrieval. To assess how well multimodal large language models (MLLMs) detect visual misinformation, we introduce the Visual Evidence Factuality Benchmark (VEF-Bench), comprising 1,260 factua
    
[^145]: PhaseTex：面向视觉-语言-动作模型的相位引导多视角纹理攻击

    PhaseTex: Phase-Guided Multi-View Texture Attacks on Vision-Language-Action Models

    [https://arxiv.org/abs/2612.12638](https://arxiv.org/abs/2612.12638)

    PhaseTex提出了一种相位引导的多视角物体纹理攻击方法，通过在白盒替代模型上针对接近、抓取、搬运、放置等任务阶段进行相位条件化优化，并结合动作-像素偏差目标，实现了对视觉-语言-动作模型有效的黑盒跨模型攻击迁移。

    

    视觉-语言-动作（VLA）模型能够实现多样化的机器人操作，但其对视觉观测的依赖使其容易受到所操作物体上对抗性扰动的攻击。现有的物体纹理攻击通过优化动作或特征偏差来有效破坏源模型，但在跨模型测试中其有效性大幅下降。我们提出了PhaseTex，这是一种相位引导的物体纹理攻击方法，在白盒替代模型上进行优化，以实现对VLA模型的黑盒跨模型迁移攻击，并将纹理优化建立在完成任务所需的行为之上。PhaseTex将相位分层采样与相位条件化目标相结合，破坏接近、抓取、搬运和放置等阶段。我们进一步引入动作-像素偏差（APD）来补充这些行为目标，APD同时增大连续动作和归一化输入像素相对于干净参考的偏差。PhaseTex的多视角扩展版本MV-PhaseTex联合优化……（原文摘要在此处截断）

    arXiv:2612.12638v1 Announce Type: cross  Abstract: Vision-language-action (VLA) models enable versatile robotic manipulation, yet their reliance on visual observations exposes them to adversarial perturbations on the objects they manipulate. Existing object-texture attacks optimize action or feature deviations to effectively disrupt source models, but their effectiveness drops substantially in cross-model tests. We introduce PhaseTex, a phase-guided object-texture attack optimized on a white-box surrogate for black-box transfer across VLA models, grounding texture optimization in the behaviors required for task completion. PhaseTex couples phase-stratified sampling with phase-conditioned objectives that disrupt approach, grasp, carry, and place. We complement these behavioral objectives with action-pixel deviation (APD), which jointly increases deviations in continuous actions and normalized input pixels from clean references. PhaseTex's multi-view extension, MV-PhaseTex, jointly optim
    
[^146]: 面向冷启动认知诊断的机制感知认知重校准

    Mechanism-Aware Cognitive Recalibration for Cold-Start Cognitive Diagnosis

    [https://arxiv.org/abs/2612.12637](https://arxiv.org/abs/2612.12637)

    该论文提出MACR框架，通过基于行为的机制感知认知重校准来应对智能教育中的零样本习题冷启动挑战，同时克服学生侧细粒度认知证据被压缩以及习题侧表面相似性偏差这两大LLM诊断偏差。

    

    认知诊断（CD）对智能教育至关重要，然而新习题的持续涌入给现有诊断系统带来了严格的零样本习题冷启动挑战。近期方法利用大语言模型（LLMs）来弥合这一差距，但它们仍受限于两个诊断特有的偏差。考虑到每次交互涉及两个实体，即学生和习题：一方面，在学生侧，过早地将历史交互转换为文本画像会把细粒度的连续认知证据压缩成粗糙的语义描述；另一方面，在习题侧，直接使用LLM衍生的表示可能引入表面相似性偏差，即表层的文本线索掩盖了驱动学生作答的深层认知机制。为解决这些局限，我们提出了机制感知认知重校准（MACR），这是一种基于行为的框架。

    arXiv:2612.12637v1 Announce Type: new  Abstract: Cognitive Diagnosis (CD) is crucial for intelligent education, yet the continuous influx of new exercises poses a strict zero-shot exercise cold-start challenge to existing diagnostic systems. Recent methods leverage Large Language Models (LLMs) to bridge this gap, but they remain limited by two diagnostic-specific biases. Consider that each interaction involves two entities, i.e., students and exercises. On the one hand, for the student-side, prematurely converting historical interactions into textual profiles compresses fine-grained continuous cognitive evidence into coarse semantic descriptions. On the other hand, for the exercise-side, directly using LLM-derived representations may introduce surface-similarity bias, where superficial textual cues overshadow the underlying cognitive mechanisms driving student responses. To address these limitations, we propose Mechanism-Aware Cognitive Recalibration (MACR), a behavior-based framework 
    
[^147]: 思考过长的量化模型：针对加速稀释效应的思考预算补救方案

    Quantized Models That Think Too Long: A Think-Budget Remedy for Speedup Dilution

    [https://arxiv.org/abs/2612.12635](https://arxiv.org/abs/2612.12635)

    本文发现量化会使推理模型的“思考终止符”更难被触发，导致思考变长而稀释加速收益，并提出无需训练、无需改动的Think-Budget+No-Rep方案，将思考长度削减24-43%，实现约1.31-1.77倍解码加速且准确率不降。

    

    激进的量化（如4比特权重加激活）通过减少计算量和内存访问来承诺更快的推理速度。然而，在推理模型中，这一收益的一部分被抵消了。量化模型在难题上思考的时间更长，额外的token削弱了廉价解码带来的好处。我们将这种加速稀释现象归因于终止延迟：量化使模型在转换点更不容易选择思考终止符。于是推理持续运行更久，有时甚至直到被截断，抵消了计算上的节省。基于这一诊断，我们推导出一个最小化的部署方案——Think-Budget + No-Rep（TN），它无需重新训练、无需修改权重，即可控制模型何时切换到回答阶段。在两个模型家族（W4A4 Qwen3.6-27B和DeepSeek-V4-Flash）上，该方案将思考长度削减24-43%，带来估计1.31-1.77倍的解码加速，同时准确率保持不变或有所提升。

    arXiv:2612.12635v1 Announce Type: cross  Abstract: Aggressive quantization (e.g., 4-bit weight-plus-activation) promises faster inference through reduced compute and memory access. In reasoning models, however, part of that gain is offset. Quantized models reason longer on hard problems, and extra tokens erode the benefit of cheaper decoding. We trace this speedup dilution to the termination delay: quantization makes the thinking terminator less likely to be selected at the transition point. Reasoning then runs longer, sometimes to truncation, offsetting the compute savings. From this diagnosis, we derive a minimal deployment recipe, Think-Budget + No-Rep(TN), which requires no retraining and no change to the weights, and which governs when the model switches to answering. Across two model families (W4A4 Qwen3.6-27B and DeepSeek-V4-Flash), the recipe cuts thinking length by 24-43% and delivers an estimated 1.31-1.77x decoding speedup while accuracy stays the same or improves.
    
[^148]: 观测引导的几何与局部VLA策略协调用于长时程操作

    Observation-Guided Coordination of Geometry and Local VLA Policies for Long-Horizon Manipulation

    [https://arxiv.org/abs/2612.12633](https://arxiv.org/abs/2612.12633)

    该论文提出了一个基于观测引导交接的有状态智能体执行框架，协调几何工具与局部VLA策略，在50个RoboCasa长时程操作任务中实现了无需仿真器真值的可靠控制转移。

    

    长时程操作需要判断局部动作何时已取得足够进展，以便在执行器之间转移控制权。在HexaShell的基础上，我们引入了一个有状态的智能体执行框架，通过观测引导的交接机制来协调几何工具与局部视觉-语言-动作（VLA）策略。一个单一的代码编写规划器将目标定位、几何准备、VLA接触与提取、视觉审查、搬运、放置以及结果验证串联起来。VLA工具内部的视觉监视器将候选抓取与验证后的提取分离，并在释放前检查放置就绪状态。批准释放后，系统会显式确认夹爪张开完成，并由规划器检查物体的支撑情况。交接过程使用RGB观测和机器人本体感知，而非仿真器的接触真值。位置记忆和适应性任务技能提供了持久的上下文与执行指导。在50个RoboCasa任务上的实验表明…

    arXiv:2612.12633v1 Announce Type: cross  Abstract: Long-horizon manipulation requires deciding when a local action has made enough progress to transfer control between executors. Building on HexaShell, we introduce a stateful agentic execution harness that coordinates geometric tools and a local vision-language-action (VLA) policy through observation-guided handoffs. A single code-writing planner connects target localization, geometric preparation, VLA contact and extraction, visual review, transport, placement, and outcome verification. A visual Monitor inside the VLA tool separates candidate capture from verified extraction and checks placement readiness before release. Approved release is followed by explicit gripper-opening completion and planner inspection of object support. Handoffs use RGB observations and robot proprioception rather than simulator contact truth. Position memory and adapted task skills provide persistent context and execution guidance. Across 50 RoboCasa tasks w
    
[^149]: MADE：代理记忆中方向性暴露的生成前审计

    MADE: Pre-Generation Auditing of Directional Exposure in Agent Memory

    [https://arxiv.org/abs/2612.12621](https://arxiv.org/abs/2612.12621)

    提出了MADE框架，在代理生成回复之前审计所选记忆包相对于目标的方向性暴露，通过分离相关性、声明目标、来源和渲染顺序，并提供向量、标量和非抵消暴露摘要，实现对记忆包的上下文检查与成本显式比较。

    

    记忆增强的大语言模型代理将检索到的历史记录直接放入生成上下文中。现有的检索和记忆安全方法评估相关性或记录资格，但未能刻画实际所选记忆包相对于目标的方向性暴露。我们提出了MADE（方向性暴露记忆审计），这是一个生成前审计框架，它将相关性、声明目标、来源和渲染顺序分离开来，同时报告互补的向量、标量和非抵消暴露摘要。这些摘要支持在生成之前进行上下文检查以及对可行记忆包进行成本显式比较。在十个Schwartz价值观上，受控干预产生了2.88分的支持-反对差距和十一级剂量-反应斜率1.83。在匹配的检索分数、来源、令牌数量和配对约束条件下，对齐的记忆包比反对的记忆包得分高0.44分。

    arXiv:2612.12621v1 Announce Type: new  Abstract: Memory-augmented large language model agents place retrieved histories directly into the generation context. Existing retrieval and memory-security methods assess relevance or record eligibility, but leave the target-relative directional exposure of the exact selected memory pack uncharacterized. We introduce MADE (Memory Audit of Directional Exposure), a pre-generation auditing framework that separates relevance, declared targets, provenance, and rendering order while reporting complementary vector, scalar, and non-canceling exposure summaries. These summaries support context inspection and cost-explicit comparison of feasible memory packs before generation. Across ten Schwartz values, controlled interventions produce a 2.88-point supporting-opposing gap and an eleven-level dose-response slope of 1.83. Under matched retrieval score, source, token count, and pair constraints, aligned packs scored 0.44 points above opposed packs. Dimensio
    
[^150]: 面向透明人工智能的覆盖感知分类器

    An Override-Aware Classifier for Transparent AI

    [https://arxiv.org/abs/2612.12620](https://arxiv.org/abs/2612.12620)

    该论文提出带例外的可废止Horn分类器（DHCE），利用答案集编程学习带有排序的“默认规则+例外”符号模型，在不依赖事后解释工具的情况下实现完全可追溯的决策解释，同时在标准基准上达到与领先可解释模型相当或更优的准确性。

    

    许多现实世界的决策遵循一般成立但允许例外的规则，例如“鸟类通常会飞，除非它们是企鹅”。大多数可解释分类器难以捕捉这种模式，导致其解释与人类推理的一致性较差。本文提出了带例外的可废止Horn分类器，这是一种使这种推理结构显式化的符号模型。每条规则将一个默认规则与其关联的例外相结合，因此预测可以逐步解释，而无需依赖事后解释工具。DHCE使用答案集编程进行学习，在平衡准确性与简洁性的同时搜索全局最优的规则集。所得模型由经过排序的Horn规则组成，提供完全的可追溯性：用户既能看到某项决策为何适用，也能看到它为何可能被覆盖。我们在标准分类基准上对DHCE进行了评估，发现其性能与领先的可解释模型相当或更优。

    arXiv:2612.12620v1 Announce Type: new  Abstract: Many real-world decisions follow rules that hold in general but allow exceptions, such as "birds usually fly, unless they are penguins." Most interpretable classifiers struggle to capture this pattern, leading to explanations that feel less aligned with human reasoning. This paper introduces the Defeasible Horn Classifier with Exceptions (DHCE), a symbolic model that makes this reasoning structure explicit. Each rule combines a default with its linked exceptions, so predictions can be explained step by step without relying on post-hoc tools. DHCE is learned using Answer Set Programming, which searches for globally optimal rule sets while balancing accuracy and simplicity. The resulting models consist of ranked Horn rules that provide full traceability: users can see both why a decision applies and why it may be overridden. We evaluate DHCE on standard classification benchmarks and find that it matches or outperforms leading interpretable
    
[^151]: 相同文本，不同绑定：上下文化KV状态中的关系记忆

    Same Text, Different Bindings: Relational Memory in Contextualized KV States

    [https://arxiv.org/abs/2612.12618](https://arxiv.org/abs/2612.12618)

    提出无需训练的CarryKV方法，通过保留并重新定位原始上下文中计算的KV状态，使语言模型在对话被摘要替换后仍能恢复文本中未明说的实体-值绑定关系。

    

    两段对话即使把项目分配给了不同的团队，也可能产生完全相同的摘要。当原始对话不复存在时，语言模型还能分辨出哪个团队负责该项目吗？我们证明了摘要词元的键值(KV)状态能够保留文本中未明确表述的关系。我们提出了CarryKV，这是一种无需训练的方法，它保留在原始上下文中计算得到的状态，并重新定位其键以便在新上下文中复用。我们使用受控的实体与值列表以及NatRel数据集来评估CarryKV，NatRel是一个包含120对合成对话的集合，涵盖八种日常关系。在每一对对话中，我们在保持记忆和问题词元完全相同的前提下，交换分配给两个实体的值。我们测量“双重恢复率”，即模型在两条历史记录中都能正确回答的被交换实体所占的比例。在NatRel上，我们在相同KV预算下，跨13个模型将CarryKV与按头处理的SnapKV进行了比较。

    arXiv:2612.12618v1 Announce Type: cross  Abstract: Two conversations can yield the same summary even when they assign a project to different teams. Can a language model still tell which team is responsible once the original conversation is gone? We show that the key-value(KV) states of summary tokens can preserve relationships that the text leaves unstated. We introduce CarryKV, a training-free method that retains the states computed in the original context and repositions their keys for reuse in a new context. We evaluate CarryKV using controlled entity and value lists and NatRel, a collection of 120 pairs of synthetic conversations spanning eight everyday relations. Within each pair, we swap the values assigned to two entities while keeping the memory and question tokens identical. We measure dual recovery, the fraction of swapped entities for which the model answers correctly in both histories. On NatRel, we compare CarryKV with head-wise SnapKV across 13 models at equal KV budgets.
    
[^152]: 显式交互在LLM智能体社会模拟中并不自动提供预测价值

    Explicit Interaction Does Not Automatically Provide Predictive Value in LLM-Agent Social Simulation

    [https://arxiv.org/abs/2612.12613](https://arxiv.org/abs/2612.12613)

    该论文提出DEBATE基准，通过多种计算量匹配的对照条件证明，LLM智能体社会模拟中的显式交互展开并不会自动带来预测价值，其效果可能仅等同于额外的计算开销或社会结构化的信息暴露。

    

    LLM智能体社会模拟之所以重现交互过程，是因为其所模拟的人类过程本质上是社会性的，但重现一个社会过程并不能证明交互本身对预测是必要的：显式的交互展开可能带来有用信号，也可能仅仅消耗计算资源，或引发不必要的预测变化。我们使用DEBATE基准来研究这一问题：在该基准中，四名参与者先报告自己的私人观点，围绕一个话题进行三轮讨论，然后再次报告观点。我们围绕三个问题比较了六种预测条件。第一，在不进行交互的情况下能预测多少？初始持久性和一次性独立预测提供了低计算量的初始状态参考。第二，显式交互展开是否在额外的计算量或社会结构化信息暴露之外增加了价值？计算匹配独立（CMI）、安慰剂交互和合成交互共享相同的模型计算调度，分别采用私下反思、非条件性回放和往复……（原文摘要在此处截断）

    arXiv:2612.12613v1 Announce Type: new  Abstract: LLM-agent social simulations reenact interaction because the underlying human process is social, but reproducing a social process does not show that the interaction itself is predictively necessary: explicit rollout may add useful signal, merely consume computation, or induce unnecessary prediction changes. We study this using DEBATE, a benchmark in which four people report private opinions, discuss a topic over three rounds, and report their opinions again. We compare six prediction conditions around three questions. First, how much can be predicted without interaction? Initial Persistence and One-shot Independent provide low-compute initial-state references. Second, does explicit rollout add value beyond extra computation or socially structured exposure? Compute-matched Independent (CMI), Placebo Interaction, and Synthetic Interaction share the same model-compute schedule, using private reflection, non-contingent playback, and reciproc
    
[^153]: HarnessNet：从工程化框架到统一的神经反馈控制

    HarnessNet: From Engineered Harnesses to Unified Neural Feedback Control

    [https://arxiv.org/abs/2612.12582](https://arxiv.org/abs/2612.12582)

    HarnessNet提出了一种神经反馈控制器，在冻结LLM的同时学习智能体框架的控制逻辑，使其能在每一步动态决定调用模型、执行命令、读取环境输出或终止，并支持精确复用先前的输出，从而突破了传统手工设计框架在部署后固定不变的局限。

    

    arXiv:2612.12582v1 公告类型：cross 摘要：一个LLM智能体不仅由其语言模型塑造，还由运行它的框架所塑造：即决定模型看到什么上下文、哪些提议的命令被执行、何时再次调用模型以及何时停止的控制逻辑。这些决策对于长时程智能体的性能至关重要，然而现有的框架通常是手工工程设计的，或通过对框架程序进行搜索而获得，并且在部署后保持固定不变。我们提出了HarnessNet，一种在保持LLM冻结的同时学习框架的神经反馈控制器。在每一步，HarnessNet读取交互历史并发出一个可执行的控制指令：请求LLM、执行先前提出的命令、读取环境输出，或结束。这些控制指令可以引用先前的回复或观察结果，而不是重新生成它们，从而使长输出能够被精确复用。该控制器首先被训练以模仿一个工程化框架，然后从任务……（摘要在此处截断）

    arXiv:2612.12582v1 Announce Type: cross  Abstract: An LLM agent is shaped not only by its language model, but also by the harness that runs it: the control logic that decides what context the model sees, which proposed commands are executed, when to call the model again, and when to stop. These decisions are central to long-horizon agent performance, yet existing harnesses are typically hand-engineered or obtained through search over harness programs, and remain fixed after deployment. We introduce HarnessNet, a neural feedback controller that learns the harness while keeping the LLM frozen. At each step, HarnessNet reads the interaction history and emits one executable control: request the LLM, execute a previously proposed command, read an environment output, or finish. Controls can reference earlier replies or observations instead of regenerating them, allowing long outputs to be reused exactly. The controller is first trained to imitate an engineered harness, then improved from tas
    
[^154]: 守护记忆有效性：面向可信自进化智能体的模式与内容联合维护学习

    Guarding Memory Validity: Learning Joint Schema and Content Maintenance for Trustworthy Self-Evolving Agents

    [https://arxiv.org/abs/2612.12580](https://arxiv.org/abs/2612.12580)

    该论文提出SOMem统一框架，通过单一策略联合维护记忆的模式与版本化内容，并引入SCOPO训练方法评估中间记忆状态，从而守护自进化智能体的记忆有效性，防止记忆自我污染。

    

    自进化智能体通过在不改变模型权重的情况下更新持久记忆来实现持续学习，然而有缺陷的记忆编辑会在多轮交互中被持续信任，并不断累积造成记忆自我污染。现有系统依赖于对固定或启发式模式进行粗粒度的CRUD覆盖操作，导致编辑不可逆且不可追溯。我们提出SOMem，一个通过在单一策略下联合维护模式与版本化内容来守护记忆有效性的统一框架，使这两个层次能够相互验证并相互修复。SOMem将记忆组织为三层层次结构，并通过三阶段流水线进行更新，在增量式地适配模式与内容版本的同时，周期性地整合冗余结构。为了训练该策略，我们引入了模式条件化策略优化（SCOPO），该方法对中间记忆状态的语义有效性与模式健康度进行评估，惩罚错误在稀疏终端结果之外的持续性。在长期记忆基

    arXiv:2612.12580v1 Announce Type: new  Abstract: Self-evolving agents learn continually by updating persistent memory without changing model weights, yet flawed edits remain trusted across turns and compound into memory self-pollution. Existing systems rely on coarse CRUD overwrites over fixed or heuristic schemas, leaving edits irreversible and untraceable. We propose SOMem, a unified framework that guards memory validity by jointly maintaining schemas and versioned content under a single policy so both layers mutually verify and repair each other. SOMem structures memory as a three-tier hierarchy updated via a three-stage pipeline that adapts schemas and content versions incrementally while consolidating redundant structure periodically. To train this policy, we introduce Schema-Conditioned Policy Optimization (SCOPO), which evaluates intermediate memory states for semantic validity and schema health, penalizing error persistence beyond sparse terminal outcomes. On long-term memory b
    
[^155]: 用于铁路感知与建图的车载多传感器系统时空同步方法

    Spatiotemporal Synchronisation of an Onboard Multisensor System for Railway Perception and Mapping

    [https://arxiv.org/abs/2612.12579](https://arxiv.org/abs/2612.12579)

    该论文提出了一种机车搭载的多传感器时空同步系统，利用PTP协议实现时钟同步、以铁路轨距约束确定外参初值，并通过轻量级网络LightCalibNet完成激光雷达与相机外参的精细标定，服务于铁路感知与建图任务。

    

    本文提出了一种安装在机车上的多传感器系统，用于铁路感知与建图。该系统通过时间戳将相机、激光雷达（LiDAR）、惯性测量单元和导航数据进行关联，并将其配准到Livox Avia激光雷达坐标系中。采集计算机使用精确时间协议（Precision Time Protocol）将相机与激光雷达的时钟同步至全球导航卫星系统（GNSS）时间基准；来自独立计时导航单元的时间戳则被转换为协调世界时（UTC）以实现数据关联。系统利用机械臂放置棋盘格标定板进行相机内参标定，并采用扫描匹配方法对齐两台激光雷达。铁路标称轨距被用于约束激光雷达-相机外参变换的初始值。LightCalibNet是一个拥有165万参数的轻量级网络，通过多尺度跨模态匹配与置信度加权的几何优化对该变换进行精细化处理。在KITTI和OSDaR23数据集上，研究者在存在高达一定幅度的初始扰动条件下对该网络进行了评估。

    arXiv:2612.12579v1 Announce Type: cross  Abstract: This paper presents a locomotive-mounted multisensor system for railway perception and mapping. The system associates camera, LiDAR, inertial and navigation measurements by timestamp and registers them in the Livox Avia LiDAR frame. The acquisition computer synchronises the camera and LiDAR clocks to a global navigation satellite system time reference using the Precision Time Protocol. Timestamps from the independently timed navigation unit are converted to Coordinated Universal Time for data association. A robot arm positions a checkerboard for camera intrinsic calibration, and scan matching aligns the two LiDARs. The nominal rail gauge constrains the initial LiDAR-camera transformation. LightCalibNet, a network with 1.65 million parameters, refines this transformation using multiscale cross-modal matching and confidence-weighted geometric optimisation. On KITTI and OSDaR23, we evaluated the network with initial perturbations of up to
    
[^156]: 面向设备端视频视觉语言模型的查询感知层剪枝

    Query-Aware Layer Pruning for On-Device Video VLMs

    [https://arxiv.org/abs/2612.12571](https://arxiv.org/abs/2612.12571)

    提出查询感知可恢复性两阶段剪枝方法，通过可恢复性评分移除视频VLM解码器层块并利用自蒸馏恢复模型，使Qwen3-VL-4B解码速度提升1.28倍且保留91%的原始性能。

    

    视频视觉语言模型在每个解码器层都需要处理大量的视觉token，这阻碍了其在资源受限的嵌入式设备上的部署。为解决这一限制，我们提出了查询感知可恢复性，这是一个两阶段的流水线方法，能够在保持视频VLM精度的同时移除解码器层块。第一阶段是根据可恢复性对每个候选解码器层块进行评分，然后移除得分最高的块。第二阶段通过自蒸馏来恢复被剪枝的模型。恢复过程能够恢复流畅性，但无法恢复查询依赖性。在不同的架构上，这颠倒了恢复前损伤的排序，得到一个忽略查询的模型。结合自蒸馏的QuRe方法产生了一个28层的Qwen3-VL-4B模型，解码速度提升1.28倍，同时保留了原始MMBench-Video分数的91%；还产生了一个参数量减少20%的MiniCPM-V-4.7-1B模型，保留了93%至99%的分数。

    arXiv:2612.12571v1 Announce Type: cross  Abstract: Video vision-language models (VLMs) process a massive number of visual tokens per decoder layer, which hinders their deployment on resource-limited embedded devices. To address this limitation, we propose Query-Aware Recoverability, a two-stage pipeline that removes blocks of decoder layers from a video VLM while preserving its accuracy. The first stage is to score each candidate block of decoder layers by its recoverability and then remove the one with the highest score. During the second stage, we recover the pruned model via self-distillation. Recovery restores fluency but not query dependence. On different architectures, this inverts the ranking by pre-recovery damage and yields a model that ignores the query. QuRe with self-distillation yields a 28-layer Qwen3-VL-4B that decodes 1.28$\times$ faster and retains 91% of the original MMBench-Video score, and a MiniCPM-V-4.7-1B with 20% fewer parameters that retains 93--99% of its scor
    
[^157]: E-CONAN用于文本生成模型评估——以SAMER为案例研究

    E-CONAN for Textual Generative Models Evaluation, SAMER as a Case Study

    [https://arxiv.org/abs/2612.12570](https://arxiv.org/abs/2612.12570)

    本文提出E-CONAN语义评估框架，利用文本蕴含任务来评估文本简化模型的语义一致性，并提供了“语义逻辑准确性”二元指标和基于置信度的指标两种评估方法，以克服传统词汇/句法重叠指标（如ROUGE、BLEU）无法衡量语义一致性的缺陷。

    

    文本简化是一项生成式AI任务，其目标是将文本改写为更易于理解的文本，同时保留其整体含义。另一方面，文本蕴含（TE）是判断两个输入文本是否具有相同含义的任务。本文提出了E-CONAN，一个语义评估框架，它利用文本蕴含任务来评估文本简化任务，其灵感来源于这样一个事实：意译（复述）可以被视为双向的文本蕴含。传统评估指标（ROUGE、BLEU等）主要依赖于词汇或句法层面的重叠，无法考虑语义一致性。此外，现代简化评估方法往往是针对特定任务的，并且经常需要大量的参数调整。因此，我们建立了两种不同的语义评估方法：一种是二元指标——语义逻辑准确性，用于保证模型的生产质量；另一种是基于置信度的指标，Sof（摘要在此处截断）

    arXiv:2612.12570v1 Announce Type: cross  Abstract: Text simplification is a generative AI task for rewriting a text into easier to understand text while keeping its overall meaning. On the other hand, Textual Entailment (TE) is the task that determine if two input texts have the same meaning or not. In this paper, we propose E-CONAN, a semantic evaluation framework that use the Entailment Task to evaluate the Simplification Task, inspired by the fact that paraphrasing can be seen as bidirectional textual entailment. Traditional evaluation metrics (ROUGE, BLEU, ...) rely primarily on lexical or syntactic overlaps and fail to account for semantic consistency. Furthermore, modern simplification assessment methodologies are often task-specific and frequently require extensive parameter tuning. Therefore, we have established two distinct semantic evaluation methodologies: a binary metric, Semantic Logical Accuracy, for models' production quality assurance, and a confidence-based metric, Sof
    
[^158]: 面向神经算子的预解式记忆学习

    Resolvent-memory learning for neural operators

    [https://arxiv.org/abs/2612.12568](https://arxiv.org/abs/2612.12568)

    该论文提出预解式记忆学习（RML），将学习到的空间生成元转化为显式响应机制以处理记忆依赖的场演化，并通过联系残差放大与记忆耗散的充分约束，在达西流和长时程流固耦合预测中将大误差案例与预测误差至少降低50%。

    

    神经算子能够加速科学模拟，然而异质系数、长时程预测以及未曾见过的动力学机制对其可靠性提出了挑战，因为解映射拟合使得潜在的生成响应结构保持隐式。我们提出预解式记忆学习，它将学习到的空间生成元转化为记忆依赖场演化的显式响应机制。预解式残差驱动记忆，而记忆的输出决定场的增量。针对RML的弛豫记忆，一个充分约束将残差放大与记忆耗散联系起来，在固定上下文下以共享度量界定了可容许生成元之间的耦合存储。该表述在保留可学习时间尺度的同时，兼容多种神经算子骨干网络。在模拟与实验基准测试中，相较各项指标，RML将达西流的大误差案例以及流固相互作用的长时程预测误差至少降低了50%。

    arXiv:2612.12568v1 Announce Type: cross  Abstract: Neural operators accelerate scientific simulation, yet heterogeneous coefficients, long-horizon prediction and unseen dynamical regimes challenge reliability because solution-map fitting leaves the generating response structure implicit. We introduce resolvent-memory learning (RML), which turns learned spatial generators into an explicit response mechanism for memory-dependent field evolution. Resolvent residuals drive memory, whose output determines field increments. For RML's relaxation memory, one sufficient constraint links residual amplification to memory dissipation, bounding coupled storage across admissible generators in a shared metric at fixed context. This formulation retains learnable timescales while accommodating multiple neural-operator backbones. In simulated and experimental benchmarks, RML reduces large-error Darcy-flow cases and long-horizon fluid-solid interaction prediction errors by at least 50% versus each metric
    
[^159]: 活着才匹配：在线策略轨迹蒸馏的生存分析视角

    Match While Alive: A Survival View of On-Policy Trajectory Distillation

    [https://arxiv.org/abs/2612.12553](https://arxiv.org/abs/2612.12553)

    该论文将在线策略蒸馏重新表述为具有潜在生存时间的生存问题，提出基于Cox比例风险模型的Cox-OPD方法，通过累积风险对匹配目标进行加权，解决了教师监督在不同轨迹上相关性不一致的问题。

    

    在线策略蒸馏（OPD）将教师模型的监督引入到学生模型生成的前缀上，但教师监督的持续可用并不保证其在每条轨迹的各阶段都保持同等的相关性。我们的分析揭示了不同轨迹之间教师可恢复性的差异，而传统OPD将教师匹配视为每次rollout过程中不间断的连续过程。为此，我们将在线策略轨迹蒸馏表述为一个生存问题，即教师匹配具有一个潜在的生存时间。通过对潜在存活状态进行边缘化，截断的匹配目标被转化为生存加权的形式。这建立了轨迹级信用分配与风险建模之间的联系，而传统OPD可作为零风险情形被恢复出来。该框架允许一个简单的实现（Cox-OPD），其基于Cox比例风险模型，将前缀深度上的基线风险与可观测的师生偏差相结合。累积风险定义了一个……（摘要在此处截断）

    arXiv:2612.12553v1 Announce Type: cross  Abstract: On-policy distillation (OPD) brings teacher supervision to student-generated prefixes, but its continued availability does not ensure that it remains equally relevant along each trajectory. Our analysis reveals differences in teacher recoverability across trajectories, while vanilla OPD treats teacher matching as an uninterrupted process along every rollout. We therefore formulate on-policy trajectory distillation as a survival problem with a latent lifetime for teacher matching. Marginalizing over the latent alive state converts the truncated matching objective into a survival-weighted formulation. This connects trajectory-level credit assignment to hazard modeling, with vanilla OPD recovered as the zero-hazard case. This framework admits a simple realization (Cox-OPD) based on a Cox proportional hazards model that combines a baseline hazard over prefix depth with observable student-teacher deviation. The accumulated hazard defines a 
    
[^160]: 影响并非支持：在检索门控医学问答中检测分歧、验证支持

    Influence Is Not Support: Detect Disagreement, Verify Support in Retrieval-Gated Medical QA

    [https://arxiv.org/abs/2612.12552](https://arxiv.org/abs/2612.12552)

    该研究发现反事实检索门控中的答案变化只能衡量证据的“影响”而非其真实“支持”，并提出要求引用证据原文的验证机制来可靠区分有据可依的答案与无据答案。

    

    反事实检索门控在证据改变模型答案时才接纳该证据。我们证明这一信号衡量的是影响，而非支持。我们使用包含17个段落的检索池对500个PubMedQA问题进行了测试（150个探索性问题，350个保留测试问题），检索池中分别包含该问题的原始摘要、不含摘要、或结论不同的类似研究的摘要。在保留测试问题上，gpt-4.1的答案在每组中32-33%的问题上发生了改变，且配对90%置信区间排除了大于约8个百分点的组间差异。基于答案变化构建的低成本“侦察”门控以相同界限内的比率接纳证据（阈值ise事后选定）。当原始摘要在场时，答案变化有帮助；当其缺失时，变化大多有害，而该门控无法区分这两种情况。一个必须引用确立答案的段落才能通过的验证器，在存在原始摘要时接受了74%的答案，而在没有原始摘要时仅接受6-7%。当未找到支持时回退到闭卷答案的（摘要在此处截断）

    arXiv:2612.12552v1 Announce Type: cross  Abstract: Counterfactual retrieval gates admit evidence when it changes a model's answer. We show that this signal measures influence, not support. We asked 500 PubMedQA questions (150 exploratory, 350 held out) with a 17-passage retrieval pool that held the question's source abstract, no abstract, or the abstract of a similar study with a different conclusion. On the held-out questions, gpt-4.1's answer moved on 32-33% of questions in each arm, and paired 90% intervals rule out differences larger than about 8 points. A cheap-scout gate built on movement admitted evidence at rates within the same bound (margin chosen post hoc). Movements helped when the source was present and mostly hurt when it was absent, and the gate cannot tell which. A verifier that must quote the passage establishing the answer accepted 74% of answers with the source abstract and 6-7% without it. Falling back to the closed-book answer when no support is found came within a
    
[^161]: SELAS：自我进化的法律智能体系统

    SELAS: Self-Evolving Legal Agent System

    [https://arxiv.org/abs/2612.12551](https://arxiv.org/abs/2612.12551)

    提出SELAS自我进化法律智能体系统，通过反馈驱动的失败诊断与启发式规则提炼，让法律智能体自主进化其技能，在瑞士法律数据集LEXam上将召回率从0.262提升至0.452，F1分数从0.161提升至0.349。

    

    拥有律师撰写技能的法律智能体通常是静态的，需要大量人工投入来设计和更新，这限制了它们适应新查询的能力。为解决这一局限性，我们提出了SELAS（自我进化法律智能体系统），该系统通过对照真实标签反馈诊断失败案例并提炼可泛化的启发式规则，迭代优化主智能体的技能，从而实现持续改进。一个元推理智能体通过用户反馈驱动的自我进化来优化主智能体的技能，调整其工作流程和推理轨迹。在瑞士法律数据集LEXam上的实验表明，该方法显著提升了性能，将召回率从0.262提高到0.452，F1分数从0.161提高到0.349。这些结果表明，我们的自我进化法律智能体能够在最少的初始监督下自主获取和完善特定领域的推理技能，通过经验驱动实现持续改进。

    arXiv:2612.12551v1 Announce Type: new  Abstract: Legal agents with lawyer-authored skills, typically is static, requiring substantial manual effort to design and update, limiting their ability to adapt to new queries. To address this limitation, we propose SELAS (Self-Evolving Legal Agent System) that iteratively refine main agent skills by diagnosing failures against ground-truth feedback and distilling generalizable heuristics, enabling continuous improvement. A meta-reasoning agent refines main agent's skills through self-evolution driven by user feedback, adapting its workflow and reasoning traces. Experiments on Swiss legal Dataset LEXam shows that the method significantly improves performance, increasing recall from 0.262 to 0.452 and F1 from 0.161 to 0.349). These results demonstrate that our self-evolving skills law agents can autonomously acquire and refine domain-specific reasoning skills with minimal initial supervision, enabling continuous improvement through experience-dri
    
[^162]: Nullspan：零输出Token下单次前向传播的有据提取、校准弃权与树隔离8K类型化决策

    Nullspan: Single-Pass Grounded Extraction, Calibrated Abstention, and Tree-Isolated 8K Typed Decisions with Zero Output Tokens

    [https://arxiv.org/abs/2612.12539](https://arxiv.org/abs/2612.12539)

    Nullspan提出开源双引擎编码器框架，通过单次前向传播、零输出token实现有据结构化提取、校准弃权和树隔离8K路类型化决策，解决了自回归LLM逐token生成JSON带来的延迟计费、提示注入伪造、未校准幻觉及选项顺序偏差等结构性失败。

    

    生产级数据提取与工作流路由流水线依赖于被约束为逐token生成JSON的自回归LLM，这导致了四种结构性失败模式：多字段文档上的逐token延迟与输出token计费、间接提示注入下的伪造值、面对缺失字段时未经校准的幻觉而非弃权，以及候选标签之间的选项顺序偏差。我们提出了Nullspan，一个开源权重的双引擎编码器框架，用于在单次前向传播中以零生成输出token实现有据结构化提取与概率类型化决策，并覆盖Python、JavaScript和浏览器WebAssembly ONNX运行环境。首先，NullspanForExtraction（345.3M参数；331.1 MiB Int8 ONNX）通过零初始化的两层SchemaAdapter和五个多任务头（字符偏移指针、带温度缩放的双路径span注意力弃权、多span BIO标注器、10路操作路由器……）增强了ELECTRA-Large（摘要在此处截断）

    arXiv:2612.12539v1 Announce Type: new  Abstract: Production data extraction and workflow routing pipelines rely on autoregressive LLMs constrained to emit JSON token by token, causing four structural failure modes: per-token latency and output-token billing on multi-field documents, forged values under indirect prompt injection, uncalibrated hallucinations instead of abstention on missing fields, and option-order bias across candidate labels. We present Nullspan, an open-weights dual-engine encoder framework for grounded structured extraction and probabilistic typed decisions in a single forward pass with zero generated output tokens across Python, JavaScript, and Browser WebAssembly ONNX. First, NullspanForExtraction (345.3M params; 331.1 MiB Int8 ONNX) augments ELECTRA-Large with a zero-initialized two-layer SchemaAdapter and five multi-task heads (character-offset pointer, dual-path span-attended abstention with temperature scaling, multi-span BIO tagger, 10-way operation router, an
    
[^163]: AnyTool-Agent：通过基于执行的策略优化实现数据稀缺生态系统中API引导的工具使用

    AnyTool-Agent: API-Guided Tool Use for Data-Scarce Ecosystems via Execution-Grounded Policy Optimization

    [https://arxiv.org/abs/2612.12533](https://arxiv.org/abs/2612.12533)

    提出AnyTool-Agent两阶段框架，利用API规范自底向上合成任务、借助沙箱执行验证专家轨迹并锚定策略优化，解决了数据稀缺API生态下GRPO零优势与轨迹级优势分配粗糙的两大难题。

    

    将工具使用型智能体适配到新的API生态系统面临两大挑战。其一，涉及不熟悉API的演示数据稀缺，限制了初始策略生成成功轨迹的能力——在二值结果奖励下，当一组内的所有 rollout 全部失败时，GRPO 会赋予零优势。其二，原始 GRPO 在生成的所有 token 上分配统一的轨迹级优势，忽略了必要、冗余与错误 API 调用之间的差异。我们提出 AnyTool-Agent，一个利用 API 规范和沙箱执行来应对这些挑战的两阶段框架。API引导的组合式合成从目标 API 组合和现有环境实体出发自底向上构建任务；通过语义验证的专家轨迹为监督微调提供演示，而其核心 API 序列在全新沙箱中成功重放后，则为强化学习提供经过验证的参考。

    arXiv:2612.12533v1 Announce Type: new  Abstract: Adapting tool-using agents to new API ecosystems presents two challenges. First, the scarcity of demonstrations involving unfamiliar APIs limits the initial policy's ability to generate successful trajectories. Under binary outcome rewards, GRPO assigns zero advantages when all rollouts in a group fail. Second, vanilla GRPO assigns a uniform trajectory-level advantage across generated tokens, overlooking differences among necessary, redundant, and erroneous API calls. We introduce AnyTool-Agent, a two-stage framework that leverages API specifications and sandbox execution to address these challenges. API-Guided Compositional Synthesis constructs tasks bottom-up from target API combinations and existing environment entities. Expert trajectories that pass semantic verification provide supervised fine-tuning demonstrations, while their core API sequences, after successful replay in fresh sandboxes, provide verified references for reinforcem
    
[^164]: MOSAIC：基于特征校准的面向火星的语义自适应图像压缩传输

    MOSAIC: Mars-Oriented Semantic Adaptive Image Compression Transmission via Feature Calibration

    [https://arxiv.org/abs/2612.12532](https://arxiv.org/abs/2612.12532)

    提出了MOSAIC框架，通过深度残差编码器与结合通道注意力和空间注意力的轻量级特征校准模块，实现面向火星探测的高效语义自适应图像压缩传输。

    

    由于星际通信的带宽限制，从火星传输科学图像受到严重制约，阻碍了科学发现和及时的导航决策。语义通信提供了一种有前景的范式，通过优先传输最关键的语义特征来缓解带宽压力。然而，现有的语义重要性评估方法通常计算开销较大，或对于资源受限的探测漫游车而言缺乏灵活性。为解决这一问题，我们提出了用于高效星际图像传输的MOSAIC框架。MOSAIC采用深度残差编码器生成紧凑的潜在表示。随后，我们集成了一个轻量级的、数据驱动的特征校准模块，该模块通过通道注意力识别哪些信息是关键的，并通过空间注意力识别其所在位置。这些学习到的注意力权重被用于在发送端校准特征，以优先传输显著信息。

    arXiv:2612.12532v1 Announce Type: cross  Abstract: Transmitting scientific images from Mars is throttled by interplanetary communication, hindering scientific discovery and timely navigation decisions. Semantic communication offers a promising paradigm to alleviate bandwidth pressure by prioritizing the most critical semantic features for transmission. However, existing methods for semantic importance evaluation are often computationally expensive or inflexible for resource-constrained exploratory rovers. To address this, we propose the MOSAIC framework for efficient interplanetary image transmission. MOSAIC employs a deep residual encoder to generate a compact latent representation. Then, we integrate a lightweight, data-driven feature calibration module that identifies what information is critical via channel attention and where it is located via spatial attention. These learned attention weights are used to calibrate features at the transmitter to prioritize salient information, and
    
[^165]: 混合专家Transformer模型能否修复路由错误？

    Do Mixture-of-Experts Transformers Repair Routing Errors?

    [https://arxiv.org/abs/2612.12529](https://arxiv.org/abs/2612.12529)

    本研究通过将错误路由与相同规模的随机噪声进行对比实验，发现MoE模型并不存在真正的自我修复能力，归一化和共享专家是减轻路由错误损害的关键组件。

    

    混合专家模型可能会将token发送到错误的专家：路由器量化、专家剪枝、模型合并和路由攻击都可能导致这种情况。大部分由此产生的损害在到达最后一层之前就已消失，这可以被解读为自我修复：即模型撤销了错误。但深度网络也可能会缩小任何该规模的扰动，无论其成因如何。我们通过将每次错误路由与在同一位置注入的相同规模的随机噪声进行比较来测试这一点。在对三个MoE模型家族进行的超过100万次干预中，错误路由最终造成的损害比噪声略多。我们没有发现自我修复的证据，且稠密模型比MoE模型能缩小更多类似规模的噪声。有两个组件会缩小损害：归一化层，以及在存在情况下的共享专家——后者将输出端的损害减少26-61%，且对错误路由的削减幅度大于对噪声的。路由本身会增加损害：当后面的路由器在早期错误路由后改变其选择时，冻结它们可以消除31-44%的损害。

    arXiv:2612.12529v1 Announce Type: cross  Abstract: Mixture-of-Experts (MoE) models can send tokens to the wrong expert: router quantization, expert pruning, model merging, and routing attacks cause this. Most of the resulting damage is gone by the final layer, which could be read as self-repair: the model undoing the error. But a deep network may shrink any disturbance of that size, whatever caused it. We test this by comparing each misroute with same-size random noise at the same point. Across over 1M interventions on three MoE families, misroutes end with slightly more damage than the noise. We find no evidence of repair, and dense models shrink similar-size noise more than MoE models. Two components shrink the damage: normalization and, where present, the shared expert, which cuts the damage to the output by 26-61%, and more for misroutes than for noise. Routing adds damage: where later routers change their choices after an early misroute, freezing them removes 31-44% of it. Late mi
    
[^166]: Tool-Prune：面向AI智能体的校准式模式剪枝、亚毫秒级离线量化检索与置信度门控工具路由

    Tool-Prune: Calibrated Schema Pruning, Sub-Millisecond Offline Quantized Retrieval, and Confidence-Gated Tool Routing for AI Agents

    [https://arxiv.org/abs/2612.12523](https://arxiv.org/abs/2612.12523)

    Tool-Prune是一个开源库，通过零依赖的亚毫秒级离线量化检索、可插拔的端侧决策模型与云端置信度门控路由三个执行层级，解决了将大型MCP/SDK工具目录附加到LLM智能体时提示词膨胀、工具选择准确率下降及前缀缓存失效的问题。

    

    将大型模型上下文协议（MCP）或SDK工具目录（60-443+个模式）直接附加到LLM智能体，会使每次请求的提示词长度膨胀至多达124k token，导致紧凑型本地模型的工具选择准确率崩溃，并在每轮变动时破坏提供商的前缀缓存。我们提出Tool-Prune（v0.4.0），这是一个用于校准式工具选择与模式剪枝的开源JavaScript和Python库，统一了三个执行层级：（1）TurboQuant，一个零依赖的离线1024维检索器，结合了模式加权特征提取、语料库IDF Count-Sketch、快速Walsh-Hadamard旋转、4位对称PolarQuant量化以及1024位无分支SWAR量化Johnson-Lindenstrauss（QJL）残差校正（在100个工具上，Rust SIMD中耗时0.040毫秒，纯JS中0.106毫秒，纯Python中0.93-1.45毫秒）；（2）可插拔的端侧WebGPU/WASM决策模型；（3）具有校准选择概率的云端TypeSafe System One（Jev）。

    arXiv:2612.12523v1 Announce Type: new  Abstract: Attaching large Model Context Protocol (MCP) or SDK tool catalogs (60-443+ schemas) directly to LLM agents inflates prompt length by up to 124k tokens per request, collapses tool selection accuracy on compact local models, and can break provider prefix caching when mutated per turn. We present Tool-Prune (v0.4.0), an open-source JavaScript and Python library for calibrated tool selection and schema pruning unifying three execution tiers: (1) TurboQuant, a zero-dependency offline 1024-dimensional retriever combining schema-weighted feature extraction, corpus-IDF Count-Sketch, Fast Walsh-Hadamard rotation, 4-bit symmetric PolarQuant, and 1024-bit branchless SWAR Quantized Johnson-Lindenstrauss (QJL) residual correction (0.040 ms in Rust SIMD, 0.106 ms in pure JS, 0.93-1.45 ms in pure Python on 100 tools); (2) pluggable on-device WebGPU/WASM decision models (webml-kit); and (3) cloud TypeSafe System One (Jev) with calibrated choice probabil
    
[^167]: 早说晚承诺：一种用于全双工语音模型“边说边想”的主播-制作人架构

    Speak Early, Commit Late: An Anchor-Producer Architecture for Thinking While Speaking in a Full-Duplex Voice Model

    [https://arxiv.org/abs/2612.12517](https://arxiv.org/abs/2612.12517)

    提出在全双工语音模型中采用“主播-制作人”分工架构，让单一 27B 模型一边流畅说话一边进行私密推理，并通过承诺策略延迟给出结论或数字，从而兼顾毫秒级响应与深度推理。

    

    语音助手必须在一秒内开始回复，但一个难题却需要数秒的推理。新闻直播主播面临同样的约束：主播要保持节目流畅进行、避免冷场，而耳机里的执行制作人（EP）则负责厘清事实、数据和结论。我们将这种分工构建到一个全双工音频语言模型中：在 Sophon-Realtime v2 中，单个 27B 模型在一块 GPU 上判断用户何时说完，作为制作人从用户音频中进行私密推理，并像主播一样逐个子句朗读已经获得的推理内容。核心问题在于口语表述何时可以“承诺”一个答案，因为一旦说出口便只能撤回。我们的承诺策略允许主播自由说话，但在制作人给出支持之前，不会陈述结论或数字。在相同权重和 1000 个 Big Bench Audio 问题上，在已具备“边说边想”能力的基础上，仅这一策略……（摘要原文在此处截断）

    arXiv:2612.12517v1 Announce Type: cross  Abstract: A voice assistant must start replying within a second, but a hard question needs seconds of reasoning. A live news anchor faces the same constraint: the anchor keeps the programme flowing without dead air, while an executive producer (EP) in the earpiece works out the facts, figures and conclusions. We build this division of labour into one full-duplex audio-language model: in Sophon-Realtime v2, a single 27B model on one GPU judges when the user has finished, reasons privately from the user's audio as the EP, and speaks as the anchor, clause by clause, reading whatever reasoning has arrived. The central question is when a spoken utterance may commit to an answer, since once heard it can only be retracted. Our commitment policy lets the anchor talk freely but not state a verdict or a number until the EP supports it. On the same weights and 1,000 Big Bench Audio questions, with thinking while speaking already in place, this policy alone
    
[^168]: 超越正确性：从演化分析中学习以实现多智能体故障归因

    Beyond Correctness: Learning from Evolving Analyses for Multi-Agent Failure Attribution

    [https://arxiv.org/abs/2612.12514](https://arxiv.org/abs/2612.12514)

    LEAF通过比较初始归因分析与经证据审查后演化版本之间的差异，学习可复用的故障归因经验指导，从而更准确地定位多智能体LLM系统中的责任智能体和关键错误步骤。

    

    在使用大语言模型（LLM）的多智能体系统中，错误可能在智能体之间传播，这使得确定责任智能体和决定性的错误步骤变得更加困难。现有方法包括直接的LLM分析和智能体式调查：直接分析可能忽视执行上下文，而智能体式调查则需要针对特定失败的知识来选择和解读证据。为满足这一需求，经验学习可以从过去的调查中提炼出指导。然而，将其应用于故障归因面临两个挑战——如何评估归因推理是否合理，以及如何识别证据如何解决先前的责任问题。我们提出了LEAF（Learning from Evolving Analyses of Failures，从故障演化分析中学习），它通过观察责任判断及其支持性推理在基于证据的审查中如何演化，来学习可复用的归因指导。LEAF通过比较初始分析与审查后的分析来提炼经验，即使归因……（原文在此处截断）

    arXiv:2612.12514v1 Announce Type: new  Abstract: In multi-agent systems using large language models (LLMs), errors can propagate between agents, making the responsible agent and decisive error step harder to identify. Existing approaches include direct LLM analysis and agentic investigation. Direct analysis may overlook execution context, while agentic investigation needs failure-specific knowledge to select and interpret evidence. To meet this need, experiential learning can derive guidance from past investigations. However, applying it to failure attribution poses two challenges---assessing whether attribution reasoning is sound and identifying how evidence resolves earlier responsibility questions. We propose LEAF (Learning from Evolving Analyses of Failures), which learns reusable attribution guidance from how responsibility judgments and their supporting reasoning evolve through evidence-based review. LEAF compares initial and reviewed analyses to derive experience even when attri
    
[^169]: VideoFS：基于文件系统工作区的智能体长视频理解

    VideoFS: Agentic Long-Form Video Understanding via File-System Workspaces

    [https://arxiv.org/abs/2612.12509](https://arxiv.org/abs/2612.12509)

    VideoFS通过将长视频物化为可搜索、按时间组织的文本工作区，使智能体能够迭代搜索定位证据，并在文本证据不足时通过视觉验证回看原始视频帧，从而高效地实现长视频理解。

    

    对于多模态大语言模型而言，长视频理解仍然是一个挑战。视频往往超出实际的上下文窗口长度，而与问题相关的证据稀疏、在时间上分散，且可能依赖于细粒度的视觉细节。我们发现，文件系统工作区为应对这些挑战提供了一种简单而有效的方法。我们提出了VideoFS，它将每个视频物化为一个可搜索、按时间组织的文本工作区，以较低的成本表示完整的时间线。智能体无需反复处理整个视频，而是通过迭代搜索和读取工作区来定位相关证据，并根据时间地址在时间线上进行导航。由于文本物化不可避免地会丢失视觉信息，VideoFS引入了视觉验证机制，使智能体在文本证据不足时能够回看相应的原始视频帧。为了公平地评估智能体方法……

    arXiv:2612.12509v1 Announce Type: cross  Abstract: Long-form video understanding remains challenging for multimodal large language models. Videos often exceed practical context windows, while question-relevant evidence is sparse, temporally dispersed, and may depend on fine-grained visual details. We find that a file-system workspace offers a simple and effective way to address these challenges. We introduce VideoFS, which materializes each video into a searchable, time-organized textual workspace that provides a low-cost representation of the full timeline. Rather than repeatedly processing the entire video, the agent iteratively searches and reads the workspace to locate relevant evidence and follows temporal addresses to navigate the timeline. Because textual materialization inevitably loses visual information, VideoFS incorporates visual verification, allowing the agent to revisit the corresponding source frames when textual evidence is insufficient. To fairly evaluate agent method
    
[^170]: Rosetta：通过差分执行实现二进制反编译的强化学习

    Rosetta: Reinforcement Learning for Binary Decompilation via Differential Execution

    [https://arxiv.org/abs/2612.12500](https://arxiv.org/abs/2612.12500)

    Rosetta 是一个通过四阶段强化学习训练的 LLM 反编译优化模型家族，其利用沙箱内结合差分模糊测试与内存安全检查的四门验证器进行奖励评分，能将反编译伪代码重写为行为一致、可读且不掩盖安全漏洞的 C 代码。

    

    LLM 反编译器优化器能够将嘈杂的静态反编译伪代码重写为更干净的 C 代码，然而使用有监督交叉熵或稀疏单元测试训练的模型往往无法通过验证器测试的行为一致性检验，产生符号幻觉，并悄悄抹除内存安全漏洞（即“崩溃缺失”现象）。我们提出了 Rosetta，这是一组基于 Inkling-2-Mini、激活参数量为 3.4B、rank 为 32 的 LoRA 模型家族（包括 Rosetta、零思考模式的 Rosetta-Fast，以及基于相同权重、可选的盲修复循环 Rosetta-Repair），该模型家族基于免费的 Ghidra 12.2 输入，通过四阶段强化学习（GSPO、特权教师 Decomp-SDPO 以及 KL 锚定的 GSPO）在 5,908 个任务上训练，经我们的审计未检测到任何重复或近似重复的数据行。每一次 rollout 都在 bubblewrap 沙箱内由一个四道门的验证器进行评分，该验证器结合了差分模糊测试、AddressSanitizer/UBSan、显式崩溃对等性检查、行为门控的可读性评估以及 AST 防捏造检查。在 HumanEval-Decompile Track B 上，Rosetta 的输出

    arXiv:2612.12500v1 Announce Type: new  Abstract: LLM decompiler refiners rewrite noisy static-decompiler pseudocode into cleaner C, yet models trained with supervised cross-entropy or sparse unit tests often fail agreement on verifier-tested behaviour, hallucinate symbols, and silently erase memory-safety vulnerabilities (Crash Absence). We introduce Rosetta, a 3.4B-active rank-32 LoRA family on Inkling-2-Mini (Rosetta, zero-thinking Rosetta-Fast, and an optional blind repair loop Rosetta-Repair on the same weights) trained over free Ghidra 12.2 inputs via four-stage reinforcement learning (GSPO, privileged-teacher Decomp-SDPO, and KL-anchored GSPO) on 5,908 tasks with no duplicate or near-duplicate rows detected by our audit. Every rollout is graded inside a bubblewrap sandbox by a four-gate verifier combining differential fuzzing, AddressSanitizer/UBSan, explicit Crash Parity, behaviour-gated readability, and AST anti-invention checks. On HumanEval-Decompile Track B, Rosetta's output
    
[^171]: 超越留出集几何：用于空间图神经网络验证的图上下文剖析方法

    Beyond Holdout Geometry: Graph-Context Profiling for Spatial GNN Validation

    [https://arxiv.org/abs/2612.12496](https://arxiv.org/abs/2612.12496)

    提出GCP-CV——一种无标签的空间GNN验证设计，通过刻画满足相同空间约束的不同折划分方案所引起的训练-测试图上下文残余差异，弥补传统仅依据留出集几何进行验证的不足。

    

    在空间显式机器学习中，空间图神经网络（spatial GNN）通常采用随机节点划分或空间交叉验证进行评估。然而，选定某种空间验证设计并不能唯一确定折的划分方式：不同的划分方案可以满足相同的空间约束，而这一差异尚未被现有研究系统地刻画。在一个固定的已知图上，折的划分不仅决定了哪些标签被扣留，还决定了哪些与拓扑结构对齐的邻域协变量会通过消息传递暴露给留出节点。在一个受控的分布式多块设定中，每个折扣留若干空间上分离、局部紧凑的区块，即使各划分方案在折大小、空间几何、图接触以及原始协变量分布偏移上完全匹配，训练集与测试集之间的图上下文差异仍可能出现显著不同。我们提出了GCP-CV，一种无需标签的验证设计，通过剖析这种残余差异来检验模型是否……（摘要原文在此处截断）

    arXiv:2612.12496v1 Announce Type: cross  Abstract: In spatially-explicit machine learning, spatial GNNs are commonly evaluated using random-node or spatial cross-validation. Yet choosing a   spatial validation design does not uniquely determine the folds: different assignments can satisfy the same spatial constraints, a variation   that existing research does not systematically profile. On a fixed known graph, fold assignments determine not only where labels are   withheld but also which topology-aligned neighborhood covariates are exposed to held-out nodes through message passing. Within a controlled   distributed multi-block setting where each fold withholds several spatially separated, locally compact patches, train-test graph-context   discrepancy can differ substantially even among assignments matched on fold size, spatial geometry, graph contact, and raw-covariate shift.   We introduce GCP-CV, a label-free validation design that profiles this residual variation to test whether mo
    
[^172]: 面向长程LLM智能体的可恢复上下文压缩

    Recoverable Context Compression for Long-Horizon LLM Agents

    [https://arxiv.org/abs/2612.12493](https://arxiv.org/abs/2612.12493)

    本文提出无需训练的上下文书签（CB）框架，通过渐进级联压缩与确定性指针实现可恢复的上下文压缩，同时兼具压缩方法的有界上下文优势与记忆增强方法的可恢复性。

    

    长程LLM智能体会不断累积超出上下文窗口容量的消息历史。基于压缩的方法通过缩减工作上下文来管理这种增长，这类方法速度快、开销低，但原始消息会永久丢失。记忆增强方法则将过去的消息保存在外部存储中，并通过近似搜索进行检索，因此恢复的内容可能与原始内容不一致。本文提出了上下文书签（Context Bookmarking, CB），这是一个无需训练的可恢复压缩框架，它将基于压缩方法的有界活动上下文与记忆增强方法的可恢复性结合在一起。CB采用渐进级联的方式进行压缩，按照语义成本从低到高的顺序移除内容。每条被移除的观察内容都可以通过一个确定性指针访问，仅需一次加载调用即可解析恢复。CB在四个长程智能体基准上进行了评估，其表现优于最强的不可恢复压缩方法……

    arXiv:2612.12493v1 Announce Type: new  Abstract: Long-horizon LLM agents accumulate message histories that repeatedly exceed context windows. Compression-based methods manage this growth by shrinking the working context. These methods are fast and low-overhead, but the original messages are permanently lost. Memory-augmented methods retain past messages in an external store and retrieve them through approximate search, so the recovered content may differ from the original. This paper presents Context Bookmarking (CB), a training-free framework for recoverable compression that combines the bounded active context of compression-based methods with the recoverability of memory-augmented ones. CB compresses in a progressive cascade that removes content in order of increasing semantic cost. Each removed observation remains accessible through a deterministic pointer that a single load call resolves. CB is evaluated on four long-horizon agent benchmarks, where it leads the strongest irrecovera
    
[^173]: 通过风险自适应探测调度缩短量化模型的推理轨迹

    Shortening Reasoning Traces in Quantized Models via Risk-Adaptive Probe Scheduling

    [https://arxiv.org/abs/2612.12491](https://arxiv.org/abs/2612.12491)

    提出了风险自适应探测调度方法，利用轻量级风险估计器为每个问题自适应选择探测间隔，通过连续探测答案一致性提前终止量化模型的冗余推理，在提升准确率的同时显著缩短推理轨迹。

    

    低比特量化降低了每个token的解码成本，但量化后的推理模型往往会生成更长的推理轨迹，从而抵消了这些节省。先前的工作试图减少冗余推理，但通常依赖于量化可能改变的停止线索。我们观察到，在推理过程中要求量化模型给出简短答案，往往在生成结束之前就能得到稳定且正确的答案。这为通过答案一致性缩短推理创造了机会，但探测间隔过近可能会重复一个暂时性的错误，而间隔过宽则会延长冗余生成。因此，我们提出了风险自适应探测调度，该方法使用小型校准集构建一个轻量级风险估计器，为每个问题自适应地选择探测间隔，并在连续两次探测答案一致时停止。在四个GPTQ W4A4模型和六个基准测试上，RAPS将平均准确率提高了14.61个百分点，并减少了生成的token数量。

    arXiv:2612.12491v1 Announce Type: new  Abstract: Low-bit quantization reduces per-token decoding costs, but quantized reasoning models often generate longer trajectories that offset these savings. Prior work seeks to reduce redundant reasoning but often relies on stopping cues that quantization can alter. We observe that asking quantized models for short answers during reasoning often yields stable, correct answers well before generation ends. This creates an opportunity to shorten reasoning through answer consistency, but closely spaced probes can repeat a temporary error, while widely spaced probes prolong redundant generation. We therefore propose Risk-Adaptive Probe Scheduling (RAPS), which builds a lightweight risk estimator using a small calibration set to adaptively choose a probe interval for each question and stops when two consecutive probe answers agree. Across four GPTQ W4A4 models and six benchmarks, RAPS improves mean accuracy by 14.61 percentage points and reduces genera
    
[^174]: 杂化弦理论中夸克与轻子质量的自上而下方法

    A Top-Down Approach to Quark and Lepton Masses in Heterotic String Theory

    [https://arxiv.org/abs/2612.12480](https://arxiv.org/abs/2612.12480)

    该论文在杂化弦理论的光滑Calabi-Yau紧致化中通过直接计算汤川耦合，首次找到一个唯一解，能够同时解释全部九个带电费米子质量等级、CKM矩阵以及夸克CP破坏。

    

    标准模型中的夸克和轻子质量跨越超过十二个数量级，同时伴随着等级化的夸克混合、较大的轻子混合以及微弱的CP破坏。我们证明，所有这些可观测量都可以在弱耦合超引力区域内的光滑杂化Calabi-Yau紧致化中自然产生，并能对汤川耦合进行直接的计算控制。将我们早期的搜索[arXiv:2611.21751]扩展到具有多达七个Kähler模的有利完全交Calabi-Yau三维流形后，我们发现了一个唯一的光滑商流形，它允许所有带电费米子具有满秩的树级汤川矩阵。通过将超势耦合的精确代数积分与里奇平坦度规、厄米杨-米尔斯丛度规以及调和形式的神经网络近似相结合，我们在两圈跑动之后得到了所有九个带电费米子质量、CKM矩阵以及夸克CP破坏的真实等级结构。

    arXiv:2612.12480v1 Announce Type: cross  Abstract: The quarks and leptons of the Standard Model span more than twelve orders of magnitude in mass, accompanied by hierarchical quark mixing, large leptonic mixing, and weak CP violation. We show that all of these observables can arise in smooth heterotic Calabi-Yau compactifications within the weakly coupled supergravity regime, with direct computational control over the Yukawa couplings. Extending our earlier search [arXiv:2611.21751] to favorable complete intersection Calabi-Yau threefolds with up to seven Kahler moduli, we find a unique smooth quotient admitting full-rank tree-level Yukawa matrices for all charged fermions. Combining exact algebraic integration of the superpotential couplings with neural network approximations of the Ricci-flat metric, Hermitian Yang-Mills bundle metrics, and harmonic forms, we obtain realistic hierarchies for all nine charged-fermion masses, the CKM matrix, and quark CP violation after two-loop runnin
    
[^175]: DepM$^3$：基于Mamba的模态无关专家混合模型用于抑郁症检测

    DepM$^3$: Modality-Agnostic Mixture-of-Experts with Mamba for Depression Detection

    [https://arxiv.org/abs/2612.12477](https://arxiv.org/abs/2612.12477)

    该论文提出DepM$^3$框架，将基于Mamba的长程时间建模与两阶段模态感知专家混合机制相结合，实现了在模态缺失情况下依然鲁棒的多模态抑郁症检测。

    

    多模态抑郁症检测已受到广泛关注；然而，大多数现有方法都假设在推理时所有模态都是完整可用的。解决这一局限需要两种能力：一是自适应融合，即根据可用模态调整计算；二是针对抑郁症分析中典型长行为序列的时间建模，而现有方法很少能同时提供这两种能力。我们提出了DepM$^3$，这是一个模态无关的框架，它将长程时间建模与模态感知的条件计算统一起来，以实现鲁棒的多模态抑郁症检测。DepM$^3$引入了一个两阶段专家混合机制：（1）模态感知MoE，在融合之前对模态特定特征进行自适应处理；（2）后CoSSM MoE，基于显式的模态存在分数对融合后的表征进行路由，从而实现自适应计算，其中各个专家专注于不同的模态子集。

    arXiv:2612.12477v1 Announce Type: cross  Abstract: Multimodal depression detection has gained significant attention; however, most existing approaches assume complete modality availability at the inference time. Addressing this limitation requires both adaptive fusion that adjusts computation based on the available modalities and temporal modeling for the long behavioral sequences typical of depression analysis, two capabilities that existing methods rarely provide jointly. We propose DepM$^3$, a modality-agnostic framework that unifies long-range temporal modeling with modality-aware conditional computation for robust multimodal depression detection. DepM$^3$ introduces a two-stage mixture-of-experts mechanism: (1) a Modality-aware MoE that adapts modality-specific features prior to fusion and (2) post-CoSSM MoE that routes fused representations based on explicit modality presence scores, enabling adaptive computation where experts specialize in different modality subsets. A diversity
    
[^176]: Atlas：从重建到生成的自回归视角合成

    Atlas: Autoregressive View Synthesis from Reconstruction to Generation

    [https://arxiv.org/abs/2612.12474](https://arxiv.org/abs/2612.12474)

    Atlas是一种统一的逐帧自回归扩散模型，通过新颖的相机编码方案将3D世界的重建与生成统一到同一频谱之上，在新视角合成任务中几乎在从稠密到稀疏输入的所有设置下都超越了先前方法。

    

    重建与生成三维世界是计算机视觉与人工智能中的关键问题，两者的共同要求是产生对世界的一致性视角。然而，学界一直将重建与生成作为两个独立的任务来研究。我们认为，这两者实际上处于同一频谱的两个极端，其输入以不同程度的约束将任务定位在频谱之上。我们提出Atlas，一种逐帧自回归模型，它跨越这一频谱并将两个任务统一起来。Atlas是一个作用于文本、图像、深度图和时间戳的扩散模型，以所有先前帧（无论是观测到的还是生成的）为条件，一次生成一帧。我们引入了一种新颖的相机编码方案，并将世界表示为带位姿的时空图像。这一设计使Atlas能够在大规模图像和视频数据上进行训练。在新视角合成基准测试中，从稠密输入到稀疏输入，Atlas几乎在所有设置下都超越了先前的方法。当在深度数据上进行后训练时，At……（原文摘要在此处截断）

    arXiv:2612.12474v1 Announce Type: cross  Abstract: Reconstructing and generating 3D worlds are critical problems in computer vision and AI that share the requirement of producing consistent views of a world. Yet the community has studied reconstruction and generation as separate tasks. We argue that they lie at opposite ends of a single spectrum with inputs that constrain it to varying degrees. We present Atlas, a framewise autoregressive model, which spans this spectrum and unifies the two tasks. Atlas is a diffusion model that operates on text, images, depth maps, and timestamps, producing one frame at a time conditioned on all prior frames, whether observed or generated. We introduce a novel camera encoding scheme and represent worlds as posed spacetime images. This design allows Atlas to train on large-scale image and video data. On novel view synthesis benchmarks, Atlas beats previous methods in nearly every setting, from dense to sparse inputs. When post-trained on depth data, At
    
[^177]: FactorRoute：成本感知的大语言模型保形路由

    FactorRoute: Cost-Aware Conformal Routing of Large Language Models

    [https://arxiv.org/abs/2612.12473](https://arxiv.org/abs/2612.12473)

    FactorRoute通过单因子copula结构估计任意模型子集的联合失败概率，并结合保形校准机制，在保证边际风险可控的前提下最小化调用多个大语言模型的推理成本。

    

    调用多个大语言模型可以提高覆盖率，但会增加推理成本。现有的风险控制路由器无法充分捕捉查询特定的联合失败情况，而覆盖率阈值设定也不一定能最小化期望成本。我们提出FactorRoute，它将现有路由器的边际失败概率与代表残余查询难度的单因子copula相结合。每个模型仅需一个依赖参数，该方法即可通过一维积分估计任意模型子集的联合失败概率。这些估计用于指导模型排序以及一种在成本与风险之间进行权衡的拉格朗日（LG）深度规则。在可交换性条件下，保形校准无论估计精度如何都能保持边际风险保证。我们证明了LG规则沿给定模型序列的oracle最优性，并为校准后的规则推导出有限样本成本上界。在增强损失下，FactorRoute降低了成本。

    arXiv:2612.12473v1 Announce Type: new  Abstract: Calling multiple large language models (LLMs) can improve coverage but increases inference cost. Existing risk-controlled routers do not fully capture query-specific joint failures, and coverage thresholding need not minimize expected cost. We propose FactorRoute, which combines marginal failure probabilities from an existing router with a one-factor copula representing residual query difficulty. With one dependence parameter per model, it estimates joint failure probabilities for arbitrary model subsets through one-dimensional integration. These estimates guide model ordering and a Lagrangian (LG) depth rule that trades cost against risk. Conformal calibration preserves the marginal risk guarantee regardless of estimation accuracy under exchangeability. We establish the oracle optimality of LG along prescribed model sequences and derive a finite-sample cost bound for the calibrated rule. Under augmented loss, FactorRoute reduces cost re
    
[^178]: D-Mapper：一种基于扩散模型的框架，用于在整数规划解生成中对齐赋值空间与优化空间

    D-Mapper: A Diffusion-based Framework for Aligning Assignment and Optimization Spaces in Integer Program Solution Generation

    [https://arxiv.org/abs/2612.12469](https://arxiv.org/abs/2612.12469)

    D-Mapper提出了一种基于离散扩散模型的新型框架，通过新颖的映射器模块自适应地调节并注入优化引导，有效对齐学习到的赋值空间与目标优化空间，从而显著提升整数规划解生成的性能。

    

    整数规划（IP）是组合优化的基础。尽管机器学习为传统启发式方法提供了一种有前景的替代方案，但现有方法面临一个关键挑战：学习到的赋值空间（以变量值的分布模式为特征）与目标优化空间（由问题形式化定义）之间存在固有的不对齐问题。为弥合这一差距，我们提出了D-Mapper，一个能够有效对齐这两个空间的新型框架。D-Mapper利用离散扩散模型来捕获高质量的赋值模式，并随后将优化引导注入到迭代采样过程中。关键之处在于，一个新颖的映射器（mapper）模块能够自适应地调节这种引导，确保在不扭曲学习到的赋值结构或不破坏内在扩散动力学的前提下整合优化反馈。在实证方面，D-Mapper实现了38.0%的绝对降低（提升……（注：原文摘要在此处被截断）

    arXiv:2612.12469v1 Announce Type: cross  Abstract: Integer programs (IPs) are fundamental to combinatorial optimization. While machine learning offers a promising alternative to traditional heuristics, existing methods confront a critical challenge: the inherent misalignment between the learned assignment space (characterized by distributional patterns of variable values) and the target optimization space (defined by problem formulations). To bridge this gap, we propose D-Mapper, a novel framework that effectively aligns these two spaces. D-Mapper leverages discrete diffusion models to capture high-quality assignment patterns and subsequently injects optimization guidance into the iterative sampling process. Crucially, a novel mapper module adaptively regulates this guidance, ensuring that optimization feedback is integrated without distorting the learned assignment structures or disrupting intrinsic diffusion dynamics. Empirically, D-Mapper achieves an absolute reduction of 38.0% (up 
    
[^179]: 面向大语言模型持续低秩自适应的方差恢复关联右白化方法

    Variance-Restored Associative Right-Whitening for Continual Low-Rank Adaptation of Large Language Models

    [https://arxiv.org/abs/2612.12461](https://arxiv.org/abs/2612.12461)

    提出 VR-WhitenLoRA，通过方差恢复的关联右白化克服低秩压缩引发的“截断离群方差陷阱”，以约 211 MiB 的极小内存开销实现无需重放的持续 LoRA 微调，在抑制遗忘的同时保护数学推理等基础能力。

    

    无需重放（rehearsal-free）且采用静态骨干合并的大语言模型（LLM）持续低秩自适应（LoRA）必须在不削弱数学推理等基础技能的前提下抑制遗忘。参数空间的启发式方法忽略了历史输入的几何结构，而密集的输入协方差白化在 80 亿参数模型上需要 30.5 GiB 的持久状态，并且会冻结 $\mathbf{A}_t$，限制了可塑性。我们首先证明，通过秩为 $k$ 的频繁方向（Frequent-Directions, FD）方法压缩历史二阶矩会引发截断的离群方差陷阱：在跨越 15 个任务流的宽 SwiGLU down_proj 层中，重复收缩导致 64.0% 到 74.8% 的坐标方差未被捕获（即使不裁剪也超过 73%），从而在二值零空间或各向同性草图下暴露出高方差的残余坐标。我们提出 VR-WhitenLoRA，该方法在每个块中维护四个共享流的 $(k+1)d_{\mathrm{in}}$ 草图（在 Llama-3.1-8B 上为 211.2 MiB，147.8……（摘要在此处被截断）

    arXiv:2612.12461v1 Announce Type: cross  Abstract: Rehearsal-free continual low-rank adaptation (LoRA) of large language models (LLMs) with static backbone merging must curb forgetting without eroding foundational skills such as mathematical reasoning. Parameter-space heuristics ignore historical input geometry, whereas dense input-covariance whitening demands $30.5$ GiB of persistent state on $8\text{B}$ models and freezes $\mathbf{A}_t$, limiting plasticity. We first show that compressing historical second moments via rank-$k$ Frequent-Directions (FD) triggers a truncated outlier-variance trap: repeated shrinkage leaves $64.0\%$ to $74.8\%$ of coordinate variance uncaptured in wide SwiGLU down_proj layers across 15-task streams ($>73\%$ even unclipped), exposing high-variance residual coordinates under binary nullspace or isotropic sketches. We propose VR-WhitenLoRA, which maintains four shared-stream $(k+1)d_{\mathrm{in}}$ sketches per block ($211.2$ MiB on Llama-3.1-8B, $147.8\time
    
[^180]: 超越单一正例：面向代码检索的解集合自适应实证审计

    Beyond single positives: An empirical audit of solution-set adaptation for code retrieval

    [https://arxiv.org/abs/2612.12460](https://arxiv.org/abs/2612.12460)

    该论文提出 MPR-Hybrid 方法（多正例池化对比损失与语言特定 LoRA 适配器），并实证检验利用竞赛编程题目的多正例解集合监督训练代码检索模型的效果，发现其相比单一正例基线的收益在不同骨干与评测协议下并不一致，未获得可靠改进。

    

    竞赛编程题目为每个任务提供多个通过验收的解以及被拒绝的提交。我们审计了这种解集合级别的监督是否能在单一正例自适应和冻结预训练编码器之外进一步改进代码检索。我们评估了 MPR-Hybrid，该方法使用多正例池化对比损失训练语言特定的 LoRA 适配器，并通过提交判定结果与嵌入相似度来选取负例。我们在 CodeContests 上训练六个骨干模型，将 MPR-Hybrid 与单一正例 InfoNCE 基线在保留集 CodeContests、零样本 CodeSearchNet 迁移、BM25 选择的候选池以及 CodeXGLUE AdvTest 上进行比较，冻结编码器在 CodeContests 和 CodeSearchNet 上提供参照基准。结果显示，不同骨干模型与评测协议之间的表现各异；在保留集 CodeContests 上，没有任何 MPR-Hybrid 的提升满足我们的确认规则（即要求两个检索指标的置信区间均为正）。在 CodeSearchNet Java 上，MPR-Hybr……（原文摘要在此处截断）

    arXiv:2612.12460v1 Announce Type: cross  Abstract: Competitive-programming problems offer multiple accepted solutions and rejected submissions for each task. We audit whether this solution-set supervision improves code retrieval beyond single-positive adaptation and frozen pretrained encoders. We evaluate MPR-Hybrid, which trains language-specific LoRA adapters using a Multi-Positive Pooled Contrastive loss and negatives selected through submission verdicts and embedding similarity. Across six backbones trained on CodeContests, we compare MPR-Hybrid with a single-positive InfoNCE baseline on held-out CodeContests, zero-shot CodeSearchNet transfer, BM25-selected candidate pools, and CodeXGLUE AdvTest. Frozen encoders provide references on CodeContests and CodeSearchNet. Results vary across backbones and protocols. No MPR-Hybrid gain on held-out CodeContests satisfies our confirmation rule requiring positive confidence intervals for both retrieval metrics. On CodeSearchNet Java, MPR-Hybr
    
[^181]: 基于多贝叶斯网络分解的灵活神经符号推理

    Flexible Neurosymbolic Inference via Multiple Bayesian Network Factorizations

    [https://arxiv.org/abs/2612.12455](https://arxiv.org/abs/2612.12455)

    DistFormer通过一个神经估计器参数化的多个贝叶斯网络分解来建模多元联合分布，实现精确推理与快速近似之间依赖查询的灵活权衡，使神经符号推理能够扩展到精确推理不可行的大规模场景。

    

    神经符号人工智能通过将推理转化为以子符号观测为条件的符号变量上的概率推理，从而将神经感知与符号推理相结合。然而，可扩展性仍然是一个主要障碍，因为精确的、具备不确定性感知能力的推理很快会变得代价极其高昂。我们提出了DistFormer，这是一个近似框架，它通过多个贝叶斯网络分解来建模一个多元联合分布，所有分解均由同一个神经估计器参数化。维护多种可选的有向分解方式，使得可以在昂贵的精确推理与更快速的近似推理之间进行依赖于查询的权衡。在训练过程中，DistFormer使用近似目标函数使所诱导的分布相互对齐，并与背景知识保持一致。我们的实验表明，DistFormer能够扩展到精确推理不可行的场景，并且与现有的近似推理方法相比具有竞争力。

    arXiv:2612.12455v1 Announce Type: new  Abstract: Neurosymbolic AI combines neural perception with symbolic reasoning by casting reasoning as probabilistic inference over symbolic variables conditioned on subsymbolic observations. However, scalability remains a major barrier, since exact and uncertainty-aware reasoning quickly becomes prohibitively expensive. We propose DistFormer, an approximate framework that models one multivariate joint distribution via multiple Bayesian-network factorizations, all parametrized by one neural estimator. Maintaining alternative directed factorizations enables query-dependent tradeoffs between expensive exact inference and faster approximation. During training, DistFormer aligns the induced distributions to each other and to background knowledge using approximate objectives. Our experiments demonstrate that DistFormer scales to setups where exact inference is infeasible and is competitive with existing approximate inference methods.
    
[^182]: 由内而外：基于三维身份建模的真实手指静脉图像生成

    From the Inside Out: Realistic Finger Vein Generation via 3D Identity Modeling

    [https://arxiv.org/abs/2612.12451](https://arxiv.org/abs/2612.12451)

    本文提出VeinPose3D框架，通过三维手部与静脉的联合身份建模实现身份与姿态可独立控制的真实手指静脉图像合成，并借助CycleBridge策略使合成数据无需真实配对采集即可获得真实红外外观监督。

    

    合成数据为手指静脉识别训练数据短缺问题提供了一种可扩展的解决方案。然而，生成在采集姿态变化下仍能保持一致身份的真实图像仍然具有挑战性。我们提出了VeinPose3D，一个通过显式三维身份建模和模拟采集来合成近红外手指静脉图像的框架。VeinPose3D通过铰接式手部模型及其内嵌静脉共同定义身份，在解剖学约束下于手指组织内生成血管网络。当手部改变姿态时，组织与血管一同形变，从而实现对身份与采集姿态的独立控制。为了学习真实的红外外观，我们提出了CycleBridge，将循环重建的真实图像与其原始观测配对用于扩散模型训练，使合成身份无需对应的真实采集即可受益于真实外观监督。

    arXiv:2612.12451v1 Announce Type: cross  Abstract: Synthetic data offers a scalable solution to the shortage of training data for finger vein recognition. However, generating realistic images that preserve a shared identity across acquisition poses remains challenging. We introduce VeinPose3D, a framework that synthesizes near-infrared finger vein images through explicit 3D identity modeling and simulated acquisition. VeinPose3D jointly defines identity through an articulated hand and its embedded veins, generating vascular networks within finger tissue under anatomical constraints. Tissue and vessels deform together as the hand changes pose, enabling independent control over identity and acquisition pose. To learn realistic infrared appearance, we propose CycleBridge, which pairs cycle-reconstructed real images with their original observations for diffusion training. This allows synthetic identities to benefit from real appearance supervision without corresponding real acquisitions. P
    
[^183]: ReCAT：重新校准大语言模型在非洲语言任务上的置信度

    ReCAT: Recalibrating LLM Confidence on African-Language Tasks

    [https://arxiv.org/abs/2612.12449](https://arxiv.org/abs/2612.12449)

    提出贝叶斯框架ReCAT，联合建模词元级置信度、自我评估、任务身份和答案长度等多种信号，在非洲语言任务上显著校准大语言模型的置信度并实现强大的跨语言校准迁移。

    

    大语言模型（LLM）在错误答案上往往表现出过高的置信度，这凸显了可靠置信度估计的必要性，尤其是在多样化任务和代表性不足的语言场景下。我们提出了ReCAT（Recalibrating LLM Confidence on African-Language Tasks，重新校准大语言模型在非洲语言任务上的置信度），这是一个贝叶斯框架，联合建模词元级置信度信号、自我评估、任务身份和答案长度，以估计答案正确性并量化认知不确定性。通过在AfroBench上对8个大语言模型检查点、13个NLP任务和65种语言代码进行的广泛评估，ReCAT在正确性排序方面始终优于单一置信度信号，与自我评估相比将Brier分数降低了60.3%至92.2%，并能优先降低对错误答案的置信度。留一语言实验表明该框架具有强大的跨语言校准迁移能力，将宏观平均（指标）降低了78.4%……

    arXiv:2612.12449v1 Announce Type: cross  Abstract: Large language models (LLMs) often exhibit high confidence in incorrect answers, highlighting the need for reliable confidence estimation, particularly across diverse tasks and underrepresented languages. We introduce \textsc{ReCAT} (Recalibrating LLM Confidence on African-Language Tasks), a Bayesian framework that jointly models token-level confidence signals, self-evaluation, task identity, and answer length to estimate answer correctness and quantify epistemic uncertainty. Through an extensive evaluation across eight LLM checkpoints, 13 NLP tasks, and 65 language codes on AfroBench, \textsc{ReCAT} consistently outperforms individual confidence signals in correctness ranking, reduces Brier scores by 60.3\% to 92.2\% relative to self-evaluation, and preferentially attenuates confidence in incorrect answers. Leave-one-language-out experiments demonstrate strong cross-lingual calibration transfer, achieving a 78.4\% reduction in macro-a
    
[^184]: Kinex：面向每个机器人的自改进智能体

    Kinex: One Self-Improving Agent for Every Robot

    [https://arxiv.org/abs/2612.12448](https://arxiv.org/abs/2612.12448)

    Kinex 是一个为任意基础模型配备的通用自改进机器人控制框架，通过设备层、执行层和技能层的三层架构以及统一世界时钟实现仿真到现实的对齐，使智能体能够在仿真和真实世界中操控多种机器人形态并持续积累经验。

    

    编程智能体如今在软件工程领域已表现出色，但在缺乏通用具身框架的情况下，控制物理机器人仍然困难重重。现有的框架依赖于僵化的任务特定包装器，存在仿真与硬件之间的时序不匹配问题，并且所暴露的静态工具无法积累经验。我们提出了 Kinex 智能体，它为任意基础模型配备了一个通用且可自我改进的机器人框架，使其能够在仿真和真实世界中操控多种不同的机器人形态。Kinex 将机器人控制结构化为三个层次：由模块化 ROS 2 接口构成的设备层、通过 Python asyncio 在持久运行时之上进行协调的执行层（配备用于仿真到现实对齐的统一世界时钟），以及由逐步披露的程序性指导构成的技能层。除交互式控制外，Kinex 还支持两种自我改进的部署模式：Code-as-Policy（代码即策略）提炼出一个独立的……（原文摘要在此处截断）

    arXiv:2612.12448v1 Announce Type: cross  Abstract: Coding agents now excel at software engineering, yet controlling physical robots remains difficult without a general embodied harness. Existing harnesses rely on rigid task-specific wrappers, suffer from timing mismatches between simulation and hardware, and expose static tools that cannot accumulate experience. We present the Kinex agent, which equips any foundation model with a general and self-improving robotics harness, allowing it to operate across diverse robot morphologies in both simulation and the real world. Kinex structures robot control into three layers, comprising a Device layer of modular ROS 2 interfaces, an Execution layer orchestrating them via Python asyncio over a persistent runtime with a unified world clock for sim-to-real alignment, and a Skill layer of progressively disclosed procedural guidance. Beyond interactive control, Kinex supports two self-improving deployment modes: Code-as-Policy distills a standalone 
    
[^185]: HalluciText：缓解基于扩散模型的图像修复中的文本幻觉

    HalluciText: Mitigating Text Hallucinations in Diffusion-Based Image Restoration

    [https://arxiv.org/abs/2612.12446](https://arxiv.org/abs/2612.12446)

    该论文提出HalluciText，系统研究了扩散模型图像修复中的文本幻觉问题，证明仅靠标准全局条件化不足以保证文本保真度，并提出利用OCR置信度分数来检测和缓解文本幻觉。

    

    基于扩散的图像修复模型能够产生视觉上令人信服的结果，但会系统性地产生文本幻觉，生成看起来清晰可读但实际上事实错误的字符。随着文本保真度成为真实世界图像修复的关键需求，这种失败模式对基于扩散的模型的广泛部署构成了根本性障碍：一个将退化但忠实的文本替换为清晰但错误文本的模型会误导用户并削弱信任。最近的文本感知模型通过将从中间输出或低分辨率（LR）图像中提取的文本输入到提示中来缓解这一问题，但它们没有提供检测或纠正仍然经常出现的幻觉的机制。在这项工作中，我们对如何在去噪过程中改进文本修复进行了系统性研究，证明了仅依靠标准的全局条件化是不够的，并且光学字符识别（OCR）置信度分数能够可靠地……（原文摘要在此处截断）

    arXiv:2612.12446v1 Announce Type: cross  Abstract: Diffusion-based image restoration models produce visually compelling results but systematically hallucinate text, generating characters that appear sharp and legible yet are factually incorrect. As text fidelity emerges as a key requirement for real-world image restoration, this failure mode poses a fundamental barrier to wide deployments of diffusion-based models: a model that replaces degraded-but-faithful text with sharp-but-wrong text misleads users and erodes trust. Recent text-aware models mitigate this by feeding text extracted from intermediate outputs or low-resolution (LR) images into the prompt, but they provide no mechanism to detect or correct the hallucinations that still commonly arise. In this work, we present a systematic study on how to improve text restoration during denoising, demonstrating that standard global conditioning alone is inadequate and that optical character recognition (OCR) confidence scores reliably p
    
[^186]: 从提示词工程到上下文工程：当代AI工具实用指南

    From Prompt Engineering to Context Engineering: A Practical Guide for Contemporary AI Tools

    [https://arxiv.org/abs/2612.12444](https://arxiv.org/abs/2612.12444)

    本文提出AI交互的核心已从“提示词工程”转向“上下文工程”，即对AI系统执行任务时可用的全部信息、工具和环境信号进行系统性的设计、组装、维护与治理，并为此提供了一份实用的用户指南。

    

    自2022年底ChatGPT公开发布以来，提示词工程教会了用户如何向生成式AI系统表述请求。而在2025年和2026年，主流AI助手已经改变了形态：它们现在能够保持记忆、存放项目文件、通过标准协议连接电子邮件和云端硬盘、加载可复用的技能、浏览网页、在计算机文件夹中工作，以及在机器人领域感知物理世界。答案的质量如今不再主要取决于单个提示词的措辞，而更多取决于模型在执行动作时所能看到的全部内容。本文提供了一份实用的、以用户为中心的上下文工程指南。我们将上下文工程定义为：对AI系统在执行动作那一刻可用的所有信息、工具和环境信号进行有意图的设计、组装、维护和治理，从而使任务变得合理可解。我们梳理了从提示词工程到上下文工程的转变，回顾了快速增长的相关文献，并对……（摘要原文在此处截断）

    arXiv:2612.12444v1 Announce Type: new  Abstract: Since the public release of ChatGPT in late 2022, prompt engineering has taught users how to phrase a request to a generative AI system. In 2025 and 2026 the leading AI assistants changed shape. They now keep memories, hold project files, connect to email and cloud drives through standard protocols, load reusable skills, browse the web, work inside computer folders, and in robotics, sense the physical world. The quality of an answer now depends less on the wording of one prompt and more on everything the model can see when it acts. This article offers a practical, user-centered guide to context engineering, which we define as the deliberate design, assembly, maintenance, and governance of all the information, tools, and environmental signals available to an AI system at the moment it acts, so that the task becomes plausibly solvable. We trace the shift from prompt to context engineering, review the fast-growing literature, and compare th
    
[^187]: ProbTraj：面向概率预测的基准测试与后训练

    ProbTraj: Benchmarking and Post-Training for Probabilistic Forecasting

    [https://arxiv.org/abs/2612.12443](https://arxiv.org/abs/2612.12443)

    本文提出 ProbTraj 框架，将精确定义事件的概率预测基准 ProbTraj-Bench 与基于轨迹蒸馏 SFT 和结果主导奖励 RL 的后训练方法相结合，显著提升了 AI 概率预测的准确率（72.12%）和校准质量（Brier 分数相对降低 28.67%）。

    

    我们提出了 ProbTraj，用于对概率预测器进行基准测试和后训练。ProbTraj-Bench 将精确定义的事件与预测截止时间、冻结证据及已确定结果相配对，在评估概率质量的同时评估有效输出的覆盖率。与之互补的基于轨迹的方法从一个独立的教师语料库中蒸馏出工具使用和证据分析能力，随后通过以结果为主导的奖励信号来优化预测。在基准的 586 个案例的市场盲测开发集上，最终的 ProbTraj-SFT 和 ProbTraj-RL 模型分别达到了 68.38% 和 72.12% 的准确率，Brier 分数分别为 0.2037 和 0.1453。从 SFT 到 RL 的对比显示，准确率提升了 3.74 个百分点，Brier 分数相对降低了 28.67%。我们的基准测试与后训练方法共同为开发和评估 AI 概率预测系统提供了一个统一框架。

    arXiv:2612.12443v1 Announce Type: new  Abstract: We present ProbTraj for benchmarking and post-training probabilistic forecasters. ProbTraj-Bench pairs precisely defined events with forecast cutoffs, frozen evidence, and resolved outcomes, evaluating probability quality alongside valid-output coverage. A complementary trajectory-based method distills tool use and evidence analysis from a separate teacher corpus, then optimizes forecasts with an outcome-dominated reward. On the benchmark's 586-case market-blind development set, the final ProbTraj-SFT and ProbTraj-RL models achieve accuracies of 68.38% and 72.12%, with Brier scores of 0.2037 and 0.1453, respectively. The SFT-to-RL comparison shows a 3.74-percentage-point accuracy gain and a 28.67% relative reduction in Brier score. Together, our benchmark and post-training method provide a unified framework for developing and evaluating AI probabilistic forecasting systems.
    
[^188]: 面向跨记录条件泛化解码的统一神经群体标记化

    Unified Neural Population Tokenization for Generalizable Decoding Across Recording Conditions

    [https://arxiv.org/abs/2612.12440](https://arxiv.org/abs/2612.12440)

    提出了不含任何会话、受试者或神经单元特定参数的统一标记器（UT），通过共享时间编码器与神经元维度池化，首次实现零样本跨会话的神经解码泛化。

    

    皮质内脑机接口随着神经记录在会话间发生漂移而需要频繁的重新校准。自监督神经基础模型旨在通过从大规模多会话数据中学习表示来消除这一负担，然而目前尚无模型能够实现零样本的跨会话解码。我们确定标记器是关键瓶颈所在。现有设计通常会引入会话特定的参数，这阻碍了对未见会话的泛化能力。为解决这一问题，我们提出了统一标记器，它不包含任何会话、受试者或神经单元特定的参数。UT对每个神经元独立地应用共享的时间编码器，在神经元维度上进行池化，从而无论群体大小如何都能产生固定尺寸的表示，并将结果压缩至低维潜在空间。该标记器通过重建损失和行为预测损失进行训练。我们证明了其置换不变性，并推导了有限群体（摘要在此处截断）……

    arXiv:2612.12440v1 Announce Type: new  Abstract: Intracortical brain-computer interfaces require frequent recalibration as neural recordings drift across sessions. Self-supervised neural foundation models aim to eliminate this burden by learning representations from large multi-session data, yet none has achieved zero-shot cross-session decoding. We identify the tokenizer as a key bottleneck. Existing designs commonly introduce session-specific parameters that hinder generalization to unseen sessions. To address this, we introduce the Unified Tokenizer (UT), which contains no session-, subject-, or unit-specific parameters. UT applies a shared temporal encoder to each neuron independently, pools over the neuron dimension to produce a fixed-size representation regardless of population size, and compresses the result into a low-dimensional latent space. The tokenizer is trained with reconstruction and behavioral prediction losses. We prove permutation invariance and derive a finite-popul
    
[^189]: 解锁智能体AI用于自主加速器调优与复杂任务编排：在三个装置上实验验证新能力

    Unlocking Agentic AI for Autonomous Accelerator Tuning and Complex Task Orchestration: Experimental Demonstration of New Capabilities Across Three Facilities

    [https://arxiv.org/abs/2612.12438](https://arxiv.org/abs/2612.12438)

    该论文提出用基于大语言模型和Osprey框架构建的AI智能体来弥合加速器在线优化器的“编排差距”，由智能体自主完成任务选择、变量与算法超参数设置等决策并驱动优化器，在包括LCLS在内的三个加速器设施上通过实验验证了其新能力。

    

    基于大语言模型构建的自主AI智能体已经开始承担科学工作，但人们普遍还不信任它们去控制大型实验设施，例如粒子加速器。在加速器领域，许多控制室已配备在线优化器，并且这些优化器已在明确定义的调优问题上得到了验证。但每次运行前后的周边工作仍然是手动的：操作员需要判断机器状态、选择任务、设置变量、约束条件、算法和超参数，并决定如何处理结果。因此这些工具的实际使用程度远低于其潜力。我们将这一问题称为“编排差距”。我们通过将这些决策交给一个基于Osprey框架构建的智能体来弥合这一差距，该智能体中大语言模型负责调用工具。智能体驱动优化器工作，而操作员会事先批准每个计划。我们在三个设施上分别对不同的任务测试了相同的软件栈。在LCLS，智能体选择了算法和超参数……

    arXiv:2612.12438v1 Announce Type: cross  Abstract: Autonomous AI agents built on large language models have begun to carry out scientific work, but they are not generally trusted to control large experimental facilities, such as particle accelerators. At accelerators, online optimizers are available in many control rooms and have been demonstrated on well-defined tuning problems. But the work around each run is still manual. An operator judges the machine state, chooses the task, sets variables, constraints, algorithm and hyperparameters, and decides what to do with the result. So these tools are used less than they could be. We call this the "orchestration gap." We close it by giving these decisions to an agent built with the Osprey framework, in which a large language model calls tools. The agent drives optimizers, and an operator approves each plan first. We tested the same software stack on a different task at each of three facilities. At LCLS, the agent chose algorithms and hyperp
    
[^190]: SRGuard：针对LLM智能体中间接提示注入的分步推理防护

    SRGuard: Step-by-Step Reasoning Guard Against Indirect Prompt Injection in LLM Agents

    [https://arxiv.org/abs/2612.12436](https://arxiv.org/abs/2612.12436)

    SRGuard通过服务器预置安全规则约束推理空间并利用固定溯源问题引导分步推理，借助LoRA微调的Qwen3-8B审计器对工具调用进行四级判定，在保持高任务完成度的同时将LLM智能体面临的间接提示注入攻击成功率降至3.5%以下。

    

    间接提示注入（IPI）在工具响应中嵌入恶意指令，诱使大型语言模型（LLM）智能体发起未经授权的工具调用。现有防御方法要么留下较高的攻击成功率（ASR），要么以任务完成度显著下降为代价来阻止大多数攻击。我们提出了SRGuard，它通过引导式分步推理对每次工具调用得出判定结论。服务器预先填写的安全规则约束了推理空间，固定的溯源问题引导审计器追踪调用参数和触发词的来源，然后输出四级判定结论。由采用低秩适配（LoRA）微调的Qwen3-8B审计器与防御服务器共同构成SRGuard。在七个AgentDojo和AgentDyn测试集上，与11种基线防御方法相比，SRGuard在AgentDojo上的攻击成功率仅为0.8%至2.3%，在AgentDyn上为1.1%至3.5%，同时其任务完成度（Utility）超过了CaMeL、DRIFT和Progen。

    arXiv:2612.12436v1 Announce Type: cross  Abstract: Indirect prompt injection (IPI) embeds malicious instructions in tool responses and induces large language model (LLM) agents to issue unauthorized tool calls. Existing defenses either leave a high attack success rate (ASR) or block most attacks at the cost of a marked drop in task completion. We propose SRGuard, which derives the verdict on each tool call through guided step-by-step reasoning. Security rules prefilled by the server constrain the reasoning space, and fixed provenance questions guide the auditor in tracing the sources of the call arguments and trigger words before it outputs a four-level verdict. The auditor, Qwen3-8B fine-tuned with low-rank adaptation (LoRA), and a defense server together constitute SRGuard. On the seven AgentDojo and AgentDyn suites, against 11 baseline defenses, SRGuard reaches an ASR of 0.8% to 2.3% on AgentDojo and 1.1% to 3.5% on AgentDyn, where its Utility exceeds that of CaMeL, DRIFT and Progen
    
[^191]: RiboLoop：一个参数高效且可解释的RNA基础模型

    RiboLoop: A parameter-efficient and interpretable RNA foundation Model

    [https://arxiv.org/abs/2612.12434](https://arxiv.org/abs/2612.12434)

    RiboLoop是一种参数高效且可解释的RNA基础模型，通过重复应用共享Transformer层实现深层计算，以约1/260的参数量超越40B参数的Evo 2模型，在零样本突变效应预测、二级结构预测和蛋白质结合预测等任务中均表现领先。

    

    RNA语言模型从无标注序列中学习，以预测RNA的结构、相互作用和功能。然而，这些不同类型的生物信息在计算过程中如何涌现仍不清楚。在此，我们提出了RiboLoop，这是一系列RNA基础模型，它们重复应用共享的Transformer层，能够在不增加额外参数的情况下实现更大的计算深度，同时使表示能够在连续循环中被追溯。在31项非编码RNA实验中，RiboLoop模型在零样本预测突变对RNA活性影响的任务中总体排名第一和第二。排名第一的RiboLoop模型仅用约1/260的参数量就超越了Evo 2（40B），同时保持了较高的推理吞吐量。通过在各模型冻结的表示上训练相同的轻量级预测器，RiboLoop在四个标准测试集中的三个上二级结构预测表现最佳，并在蛋白质结合预测中处于领先地位（22个数据集……）

    arXiv:2612.12434v1 Announce Type: cross  Abstract: RNA language models learn from unlabeled sequences to predict RNA structure, interactions, and function. However, how these different types of biological information emerge during computation remains unclear. Here, we introduce RiboLoop, a family of RNA foundation models that repeatedly apply shared Transformer layers, enabling greater computational depth without additional parameters while allowing representations traceable across successive loops. Across 31 non-coding RNA assays, RiboLoop models ranked first and second overall in zero-shot prediction of mutation effects on RNA activity. The top-ranked RiboLoop model outperformed Evo 2 (40B) using approximately 1/260 as many parameters while maintaining high inference throughput. With identical small predictors trained on each model's frozen representations, RiboLoop predicted secondary structure best on three of four standard test sets, and led in protein-binding prediction (22 data 
    
[^192]: 循环Transformer中的表达能力增益与冻结KV瓶颈

    Expressivity Gains and Frozen-KV Bottlenecks in Looped Transformers

    [https://arxiv.org/abs/2612.12433](https://arxiv.org/abs/2612.12433)

    循环Transformer的表达能力优势来自跨循环的并行上下文更新，而冻结KV缓存虽能将注意力计算降至线性复杂度，但在需要精细跨循环上下文交互的任务上会造成推理能力损失。

    

    循环Transformer通过复用权重共享的模块来扩展测试时计算量，但每次循环都刷新所有上下文的键和值需要 $O(Tn^2)$ 的注意力操作，并使自回归KV缓存内存扩大 $T$ 倍。只缓存一次键和值虽能使注意力计算在 $n$ 上保持线性（仅需单一缓存），但往往会降低推理准确性。通过对比标准循环Transformer（LT）与冻结KV循环Transformer（FLT），我们证明了二者的表达能力边界取决于跨循环的并行上下文更新。借助并行更新，LT无需额外注意力头即可匹配任何同深度的非权重共享Transformer，能够将任意多个单层注意力头折叠进两个单头循环中，并可在使用对数位置编码的情况下于两次循环内解决奇偶性问题。当对原始上下文进行少量自适应查询即可完成任务时（如有序性判断和长度相关的奇偶性问题），双循环FLT仍能与LT相匹配。然而，在有限精度的分块softmax下，冻结一个未...（原文摘要在此处截断）

    arXiv:2612.12433v1 Announce Type: cross  Abstract: Looped Transformers scale test-time compute by reusing a weight-shared block, yet refreshing all context keys and values every loop costs $O(Tn^2)$ attention operations and scales autoregressive KV memory by $T$. Caching keys and values once keeps attention linear in $n$ with a single cache, but often degrades reasoning accuracy. Comparing standard looped Transformers (LT) against frozen-KV looped Transformers (FLT), we show that their expressivity boundary depends on parallel cross-loop context updates. Through parallel updates, LT matches any unshared Transformer of the same depth without extra heads, folds arbitrarily many one-layer heads into two single-head loops, and solves parity in two loops with logarithmic positional encodings. Two-loop FLT still matches LT when a few adaptive queries over the raw context suffice, as on orderedness and length-dependent parity. Under finite-precision tiled softmax, however, freezing an unconte
    
[^193]: Vista：一个面向零样本多元时间序列异常检测的“先检测后验证”框架

    Vista: A Detect-then-Verify Framework for Zero-Shot Multivariate Time Series Anomaly Detection

    [https://arxiv.org/abs/2612.12423](https://arxiv.org/abs/2612.12423)

    Vista是一个无需训练的“先检测后验证”框架，先用固定统计检测器库进行高召回率异常初筛，再由LLM基于局部与跨通道证据进行验证，从而实现零样本多元时间序列异常检测。

    

    多元时间序列是云监控和工业遥测的核心，其中异常往往意味着服务降级或设备故障，而在部署时目标域的标签仍然稀缺。无标签的统计检测器能够快速扫描长流数据，但其原始异常分数无法在未知故障类型间可靠校准，并且无法确定事件边界和受影响的通道。近期的LLM检测器提供了一种零样本替代方案，然而对长且大部分正常的数据流进行提示会迫使模型全局搜索罕见事件；独立扫描各通道还会遗漏相关性断裂，并导致LLM调用次数随通道数量增长。我们提出了Vista（可验证的统计时间序列异常检查），这是一个无需训练的“先检测后验证”框架，它将高召回率的统计筛选与基于局部证据和跨通道证据的LLM验证分离开来。第一阶段运行固定的统计检测器库来（原文在此处截断）

    arXiv:2612.12423v1 Announce Type: cross  Abstract: Multivariate time series are central to cloud monitoring and industrial telemetry, where anomalies signal service degradation or equipment faults while target-domain labels remain scarce at deployment. Label-free statistical detectors scan long streams quickly, yet their raw anomaly scores cannot be calibrated reliably across unknown fault types and leave event boundaries and affected channels unresolved. Recent LLM detectors offer a zero-shot alternative, yet prompting over long, mostly normal streams forces global search for rare events; scanning channels independently also misses correlation breaks and causes LLM calls to scale with channel count. We present Vista (Verifiable Inspection of Statistical TimeSeries Anomalies), a training-free detect-then-verify framework that separates high-recall statistical screening from LLM verification grounded in local and cross-channel evidence. Stage 1 runs a fixed statistical detector bank to 
    
[^194]: IB-Mixer：面向文本驱动人体交互动作生成的信息瓶颈引导模型组合方法

    IB-Mixer: Information Bottleneck Guided Model Composition for Text-Driven Human Interaction Motion Generation

    [https://arxiv.org/abs/2612.12408](https://arxiv.org/abs/2612.12408)

    IB-Mixer 通过信息瓶颈引导的模型组合方法，利用变分编码器与可学习混合器融合个体动作和交互动作扩散模型，显著提升了文本驱动人体交互动作生成中对个体动作线索的保留能力。

    

    双人动作提示可以精确描述某个个体的动作，同时使共享的交互内容保持模糊。遵循共享描述的生成器因此可能遗漏为某个人指定的动作。IB-Mixer 在组合个体动作扩散模型与交互动作扩散模型时解决了这一问题。两个变分编码器将冻结模型的预测压缩为文本感知特征，一个可学习的混合器利用这些特征在每个活跃去噪步骤中对原始动作预测进行加权。我们通过固定人物级别描述并逐步删除交互描述中的细节来评估线索保留能力。在四个弱化级别下的100组源自InterHuman的提示上，相对于MixerMDM，汇总的个人对齐度从0.391提升至0.506，整体对齐度从0.212提升至0.282。在完整的InterHuman/HumanML3D协议上，整体对齐度从0.335提升至0.348。在DDIM50采样下……

    arXiv:2612.12408v1 Announce Type: new  Abstract: A two-person motion prompt can describe an individual action precisely while leaving the shared interaction vague. A generator that follows the shared caption may then omit an action specified for one person. IB-Mixer addresses this problem when composing individual-motion and interaction-motion diffusion models. Two variational encoders compress the predictions of the frozen models into text-aware features. A learned mixer uses these features to weight the original motion predictions at each active denoising step. We evaluate cue retention by holding the person-level captions fixed and progressively removing detail from the interaction caption. Across 100 InterHuman-derived prompt groups at four weakened levels, pooled Individual Alignment rises from 0.391 to 0.506 and Overall Alignment from 0.212 to 0.282 relative to MixerMDM. On the full InterHuman/HumanML3D protocol, Overall Alignment rises from 0.335 to 0.348. With DDIM50 sampling o
    
[^195]: 大规模论证强度评估：大语言模型中的贝叶斯相关性与条件概率之比较

    Argument Strength at Scale: Bayesian Relevance vs. Conditional Probability in Large Language Models

    [https://arxiv.org/abs/2612.12407](https://arxiv.org/abs/2612.12407)

    该研究将确证理论中的贝叶斯相关性度量引入大语言模型评估，通过对六个系列共 27 个指令微调模型的实验，证明相关性得分 R(Y,X) 在区分健全论证与不健全论证方面优于条件概率 P(Y|X)，并量化了两种度量之间的重叠与吸收关系。

    

    给定输入 X，大语言模型会输出后续内容 Y 跟随出现的概率 P(Y|X)。LLM 利用这些概率来生成文本，而用户可能将高概率解读为对输出正确性的信心。然而，即使 X 与 Y 的真实性无关，P(Y|X) 也可能很高。确证理论将概率和相关性视为论证强度的两个维度。我们为大语言模型适配了一种相关性度量方法，并提出两个问题：(1) 相关性得分 R(Y, X) 在区分健全论证与不健全论证方面，是否比概率 P(Y|X) 更有效？健全论证是指由完整句子且为真所构成的论证（例如，X = "The capital of France is"，Y = "Paris"）。(2) 在区分健全与不健全论证时，概率与相关性之间存在多少重叠与吸收关系？我们通过来自六个系列的 27 个指令微调大语言模型（参数规模从 1……）来回答这些问题。

    arXiv:2612.12407v1 Announce Type: cross  Abstract: Given an input $X$, a large language model (LLM) outputs the probability $P(Y \mid X)$ that an output $Y$ will follow. An LLM uses such probabilities to generate text, and a user may interpret a high probability as confidence that the output is correct. Yet $P(Y \mid X)$ can be high even when $X$ is not relevant to the truth of $Y$. Confirmation theory treats probability and relevance as two dimensions of argument strength. We adapt a relevance measure for LLMs and ask two questions: (1) Does the relevance score $R(Y, X)$ distinguish sound arguments from unsound ones better than probability $P(Y \mid X)$? Sound arguments are arguments with true completed sentences (e.g., $X$ = "The capital of France is" and $Y$ = "Paris"). (2) How much overlap and absorption is there between probability and relevance (in separating sound from unsound arguments)? We answer these questions using 27 instruction-tuned LLMs from six families, ranging from 1
    
[^196]: 衡量真正重要的内容：为环境式医疗AI记录系统引入LLM作为评判者的评估指标

    Measuring What Matters: Introducing LLM-as-a-Judge Metrics for Ambient Medical AI Scribe

    [https://arxiv.org/abs/2612.12392](https://arxiv.org/abs/2612.12392)

    提出了两个专为临床对话设计的LLM作为评判者的评估指标——关键医疗词错误率（CMWE）和关键医疗事实错误率（CMFE），能够区分关键医疗错误与无害的措辞变化，从而更有效地评估环境式医疗AI记录系统。

    

    消费级代理式健康倡导应用依赖于医疗环境AI记录系统从录音中忠实地捕捉最具临床相关性的信息。标准的自动语音识别指标（如词错误率WER）将所有错误同等对待，无法区分临床上无害的措辞变化与可能向下游代理引入误导性信息并潜在造成伤害的关键医疗错误。我们提出了一对专为临床对话量身定制的LLM作为评判者的指标：关键医疗词错误率（CMWE），通过评估差异在周围对话语境中的影响来捕捉改变对话临床含义的错误；以及关键医疗事实错误率（CMFE），量化这些转录差异如何影响面向用户的核心要点信息。所提出的指标被用于评估Scribe Agent——一个代理式环境医疗AI记录系统。

    arXiv:2612.12392v1 Announce Type: new  Abstract: Consumer agentic health advocacy applications rely on medical ambient AI scribes to faithfully capture the most clinically relevant information from audio recordings. Standard Automatic Speech Recognition metrics like Word Error Rate (WER) treat all errors equally, and does not distinguish clinically benign phrasing variations from critical medical errors that could introduce misleading information to downstream agents and potentially cause harm. We present a pair of LLM-as-a-Judge metrics tailored for clinical conversations: Critical Medical Word Error (CMWE) capturing errors that alter the clinical meaning of the conversation by evaluating discrepancies within their surrounding conversational context, and Critical Medical Fact Error (CMFE) quantifying how these transcription discrepancies impact the user-facing take-home messages. The proposed metrics are adopted to evaluate Scribe Agent - an agentic ambient medical AI scribe system. A
    
[^197]: 基于捷径分数引导扩散的高效3D人体网格恢复

    Efficient 3D Human Mesh Recovery via Shortcut Score-Guided Diffusion

    [https://arxiv.org/abs/2612.12390](https://arxiv.org/abs/2612.12390)

    FastScoreHMR通过步长条件化去噪器和自洽性目标，将ScoreHMR基于扩散的精细化时间从每帧50毫秒降至2.5毫秒（约20倍），同时几乎不损失精度，实现了2.7倍的端到端加速。

    

    基于扩散的精细化方法通过将初始人体姿态拟合到观测到的关键点来改进单目3D人体网格恢复，但重复去噪所耗费的时间可能超过初始回归。我们提出了FastScoreHMR，这是一个针对ScoreHMR求逆和采样过程的步长条件化去噪器。一个自洽性目标将一个大去噪步骤与两个较小的去噪步骤相关联，同时关键点引导的精细化利用观测图像来调整姿态。在3DPW数据集上，FastScoreHMR将每帧的精细化时间从50毫秒降低到2.5毫秒，而Procrustes对齐的平均每关节位置误差仅从51.1毫米增加到51.4毫米。加上HMR 2.0b初始化，总延迟从每帧约75毫秒降至27.5毫秒，实现了2.7倍的端到端加速。代码可在 https://anonymous.4open.science/r/FastScoreHMR-3B2B/ 获取。

    arXiv:2612.12390v1 Announce Type: new  Abstract: Diffusion-based refinement improves monocular 3D human mesh recovery by fitting an initial body pose to observed keypoints, but repeated denoising can cost more time than the initial regression. We introduce FastScoreHMR, a step-size-conditioned denoiser for the inversion and sampling procedure used by ScoreHMR. A self-consistency objective relates one large denoising step to two smaller ones, and keypoint-guided refinement adjusts the pose using the observed image. On 3DPW, FastScoreHMR reduces refinement time from 50 to 2.5 ms per frame while increasing Procrustes-aligned mean per-joint position error from 51.1 to 51.4 mm. Including the HMR 2.0b initialization, the reported latency falls from approximately 75 to 27.5 ms per frame, a $2.7\times$ end-to-end speedup. Code is available at https://anonymous.4open.science/r/FastScoreHMR-3B2B/.
    
[^198]: Forth-and-Back：基于反向传播失败归因的自进化智能体经验学习

    Forth-and-Back: Experiential Learning for Self-Evolving Agents through Back-Propagated Failure Attribution

    [https://arxiv.org/abs/2612.12383](https://arxiv.org/abs/2612.12383)

    该论文提出Forth-and-Back经验学习框架，通过从成功轨迹归纳可复用技能、沿执行步骤反向追踪失败根因，来修复缺陷技能并蒸馏失败经验，从而实现LLM自进化智能体的持续改进。

    

    自进化的大型语言模型（LLM）智能体可以通过复用过去执行中的经验教训，在跨任务中不断改进。成功的轨迹揭示了可复用的行为，而失败则暴露出技能和动作选择中的弱点。然而，现有方法主要蒸馏成功轨迹或从整体上分析失败，而未能将错误追溯到其根本原因，也未考察错误如何在执行步骤间传播，这限制了针对性的技能改进以及细粒度失败经验的获取。为解决这些局限，我们提出了Forth-and-Back，一个面向自进化智能体的经验学习框架。Forth-and-Back从成功轨迹中归纳可复用的技能，并在执行步骤中反向追踪失败以识别其根本原因；随后利用这些归因来修复有缺陷的技能，并蒸馏失败经验，以指导未来的技能调用和原始动作。

    arXiv:2612.12383v1 Announce Type: new  Abstract: Self-evolving large language model (LLM) agents can improve across tasks by reusing lessons from past executions. Successful trajectories reveal reusable behaviors, while failures expose weaknesses in skills and action choices. However, existing approaches primarily distill successful trajectories or analyze failures holistically, without tracing errors to their root causes or examining how they propagate across execution steps, which limits targeted skill refinement and obtaining fine-grained failure experience. To address these limitations, we propose Forth-and-Back, an experiential learning framework for self-evolving agents. Forth-and-Back induces reusable skills from successful trajectories and traces failures backward through execution steps to identify their root causes. Then it uses these attributions to repair defective skills and distill failure experiences that guide future skill invocations and primitive actions. Over the str
    
[^199]: GeoCodeBench：一个面向真实世界的地理空间代码生成基准

    GeoCodeBench: A Real-World Benchmark for Geospatial Code Generation

    [https://arxiv.org/abs/2612.12374](https://arxiv.org/abs/2612.12374)

    提出了首个基于真实开源项目构建的地理空间代码生成基准GeoCodeBench（含178个端到端任务），对11个先进大模型和两个智能体框架的评估显示，即便最优配置的正确通过率也低于58%，揭示了LLM在真实地理空间任务上的能力短板。

    

    大型语言模型（LLMs）在通用代码生成方面已取得长足进展，但其在科学领域、尤其是真实世界地理空间任务上的代码生成能力仍未得到充分评估。为填补这一空白，我们提出了GeoCodeBench——一个面向真实世界的地理空间代码生成基准。该基准包含178个从真实开源项目重构而来的端到端任务，涵盖四大类核心地理空间应用。每个任务提供自然语言规格说明、真实的地理空间输入数据以及可复现的Docker环境，并配有专门的结果验证评估器。模型必须生成能够完成完整处理流程并产出所需地理空间数据产品的代码。我们评估了11个最先进的大语言模型和两个智能体框架。即使是表现最佳的模型-智能体配置，其正确通过率也低于58%，这清晰地揭示了大语言模型在真实地理空间代码生成任务上的明显不足。

    arXiv:2612.12374v1 Announce Type: new  Abstract: Large language models (LLMs) have made substantial progress in general code generation, yet their code-generation capabilities in scientific domains, particularly on real-world geospatial tasks, remain insufficiently evaluated. To address this gap, we introduce GeoCodeBench, a real-world benchmark for geospatial code generation. It comprises 178 end-to-end tasks reconstructed from real open-source projects and covers four core categories of geospatial applications. Each task provides a natural-language specification, real geospatial input data, and a reproducible Docker environment, together with a dedicated evaluator for validating the results. Models must generate code that completes the full processing workflow and produces the required geospatial data products. We evaluate 11 state-of-the-art LLMs and two agent frameworks. Even the best-performing model-agent configuration achieves a correctness pass rate below 58%, revealing clear l
    
[^200]: 不确定性量化是手段而非目的：评估与增强大语言模型中的干预效用

    Uncertainty Quantification is a Means, Not an End: Evaluating and Enhancing Intervention Utility in Large Language Models

    [https://arxiv.org/abs/2612.12373](https://arxiv.org/abs/2612.12373)

    该论文指出现有研究将不确定性量化的错误检测准确率等同于实际效用是一种评估谬误，主张将其置于完整决策闭环中从干预效用视角重新评估价值，并提出了统一的正交比较协议和有界平衡增益指标（S）以在不同基线错误率下公平量化干预效果。

    

    当前针对大语言模型（LLM）的不确定性量化（UQ）研究普遍存在一种评估谬误：将错误检测的准确率直接等同于下游系统中的实际效用。事实上，不确定性量化只是触发后续行动的手段，而非最终目的；部署不确定性量化的根本目标是在干预之后使最终输出获得实质性改进。现有研究大多局限于错误检测等静态指标，将不确定性量化与下游行动割裂开来单独评估。为弥补这一空白，我们主张将不确定性量化置于完整的决策闭环之中，从干预效用的视角重新评估其价值，即衡量从检测到行动所产生的净任务收益。我们建立了一个统一的正交比较协议，并提出了一个有界平衡增益指标（S），以便在不同基线错误率下公平地量化干预效果。此外……

    arXiv:2612.12373v1 Announce Type: new  Abstract: Current research on uncertainty quantification (UQ) for large language models (LLMs) suffers from a pervasive evaluation fallacy: equating error-detection accuracy directly with practical utility in downstream systems. In fact, UQ is merely a trigger for subsequent action, not an end in itself; the ultimate goal of deploying UQ is to achieve substantive improvements in final outputs after intervention. Existing studies remain largely confined to static metrics such as error detection, evaluating UQ in isolation from downstream actions. To address this gap, we advocate situating UQ within a complete decision loop and re-evaluating its value from the perspective of intervention utility, measuring the net task gain produced from detection to action. We establish a unified orthogonal comparison protocol and propose a bounded balanced gain metric (S) to quantify intervention effectiveness fairly across varying baseline error rates. Furthermor
    
[^201]: MaxSail：以智能体搜索驾驭网络信息的海洋

    MaxSail: Navigating the Sea of Web Information with Agentic Search

    [https://arxiv.org/abs/2612.12367](https://arxiv.org/abs/2612.12367)

    MaxSail 是一个结合能力导向中期训练、基于可验证任务的后训练以及答案验证式上下文管理方法 VeriMax 的智能体搜索系统，在多个搜索基准上取得了领先性能。

    

    我们提出了 MaxSail，一个面向持续性、以证据为基础的开放网络研究的智能体搜索系统。MaxSail 将面向能力的中期训练与后训练相结合，其中后训练任务通过“答案优先”的知识图谱构建与问题审核构建而成，具有挑战性且可验证。监督微调（SFT）用于对齐工具使用轨迹，而强化学习则提升任务解决能力与效率。在 9B 模型的受控 SFT 对比实验中，我们的数据相比原始及精炼后的开源替代方案均取得了更高的平均成功率，同时其更长的训练轨迹并未导致更多的评估轮次。我们的上下文管理方法 VeriMax 通过答案验证来引导推理阶段的探索。我们在多个搜索基准上评估了 4B、9B 和 35B-A3B 模型。在 AVG@8 评估下，配备 VeriMax 的 35B-A3B 模型在 BrowseComp 上达到 86.9%，在 DeepSearchQA 上达到 90.7 F1，在留出的 LoHoSearch 上达到 48.3%。（原文摘要在此处截断）

    arXiv:2612.12367v1 Announce Type: new  Abstract: We present MaxSail, an agentic search system for sustained, evidence-grounded open-web research. MaxSail combines capability-oriented mid-training with post-training on challenging, verifiable tasks built through answer-first knowledge-graph construction and question auditing. Supervised fine-tuning (SFT) aligns tool-use trajectories, while reinforcement learning improves task resolution and efficiency. Controlled 9B SFT comparisons show that our data yields higher average success than both original and refined open-source alter- natives, while its longer training trajectories do not lead to more evaluation rounds. Our context-management method VeriMax guides inference-time exploration with answer verification. We evaluate 4B, 9B, and 35B-A3B models across search benchmarks. Under AVG@8 evaluation, the 35B-A3B model with VeriMax achieves 86.9% on BrowseComp, 90.7 F1 on DeepSearchQA, and 48.3% on held-out LoHoSearch. Multi-agent search fu
    
[^202]: 平吉特交叉路口的自适应交通信号控制：深度Q网络与深度确定性策略梯度方法的比较研究

    Adaptive Traffic Signal Control at the Pingit Intersection: A Comparative Study of Deep Q-Network and Deep Deterministic Policy Gradient Methods

    [https://arxiv.org/abs/2612.12362](https://arxiv.org/abs/2612.12362)

    该论文以印度尼西亚日惹真实拥堵的平吉特交叉路口为研究对象，利用CCTV数据与微调的YOLOv8模型构建经校准的高保真微观交通仿真环境，比较了基于价值的深度Q网络（DQN）与基于策略的深度确定性策略梯度（DDPG）两种深度强化学习算法在自适应交通信号控制中的权衡与表现。

    

    城市交通拥堵是一个普遍存在的问题，会导致巨大的经济损失、空气污染加剧以及整体生活质量下降。传统的固定时长交通信号控制器往往无法应对动态变化的交通流，进一步加剧了关键交叉路口的拥堵。本文通过在印度尼西亚日惹以拥堵著称的平吉特交叉路口，研究基于价值与基于策略的深度强化学习（DRL）之间的根本性策略权衡，来应对这一挑战。我们比较了两种著名算法：离散动作的深度Q网络（DQN）和连续控制的深度确定性策略梯度（DDPG）。训练与评估环境是一个高保真微观交通仿真，其依据通过CCTV采集并使用经过微调的YOLOv8模型处理的真实世界数据进行校准。我们的研究结果表明，两种基于DRL的智能体均优于……（原文摘要在此处截断）

    arXiv:2612.12362v1 Announce Type: new  Abstract: Urban traffic congestion is a common issue that leads to significant economic costs, increased air pollution, and a decline in overall quality of life. Traditional fixed-time traffic signal controllers are often incapable of responding to dynamic traffic flows, further contributing to congestion at key intersections. This paper addresses this challenge by investigating the fundamental policy trade-offs between value-based and policy-based deep reinforcement learning (DRL) at the notoriously congested Pingit Intersection in Yogyakarta, Indonesia. We compare two prominent algorithms: the discrete-action Deep Q-Network (DQN) and the continuous-control Deep Deterministic Policy Gradient (DDPG). A high-fidelity microscopic traffic simulation, calibrated against real-world data collected via CCTV and processed using a fine-tuned YOLOv8 model, serves as the training and evaluation environment. Our findings show that both DRL-based agents outper
    
[^203]: 按需精度：一种基于随机计算的混合精度神经网络加速器

    Precision As You Need: A Stochastic-Computing Mixture-of-Precision Neural Network Accelerator

    [https://arxiv.org/abs/2612.12358](https://arxiv.org/abs/2612.12358)

    PaYN通过随机计算将神经网络推理的精度从空间资源转化为时间属性，用单一数据通路实现128级细粒度混合精度，并通过两阶段离线校准在计算预算下优化各计算组的精度分配，从而大幅提升能效。

    

    算术精度是深度神经网络（DNN）推理中节省能耗和降低延迟的主要手段，但在传统的二进制硬件上，精度是一种空间资源：每种支持的位宽都需要独立的计算单元，因此加速器只能提供少数几个粗粒度的精度级别，细粒度的混合精度始终难以实现。我们提出了PaYN，一种算法-硬件协同设计，通过随机计算（SC）使精度变为时间属性——随机计算用比特流的密度来编码数值，并且只需一个逻辑门即可实现两个流的相乘。精度由此变成流运行的时长：单个数据通路可提供128种可选的流长度，每个计算组都可以选择自己的长度。在算法层面，两阶段离线校准在计算预算约束下为每个组分配流长度——首先基于测量的重构误差进行分配，随后针对端到端损失进行微调——并生成一个紧凑的阈值表，推理时据此（原文摘要在此处截断）……

    arXiv:2612.12358v1 Announce Type: cross  Abstract: Arithmetic precision is a primary lever for saving energy and reducing latency in deep neural network (DNN) inference, but on conventional binary hardware it is a spatial resource: every supported width needs its own compute unit, so accelerators expose only a few coarse precision levels and fine-grained mixed precision stays out of reach. We present PaYN, an algorithm-hardware co-design that makes precision temporal through stochastic computing (SC), which encodes a value in the density of a bit stream and multiplies two streams with a single gate. Precision becomes how long a stream runs: one datapath exposes 128 selectable stream lengths, and every computation group can take its own. At the algorithm level, a two-phase offline calibration allocates stream length per group under a compute budget -- first from measured reconstruction error, then fine-tuned against end-to-end loss -- and emits a compact threshold table from which infer
    
[^204]: 一个智能体，多支队伍：从人类对局记录中学习宝可梦VGC双打

    One Agent, Many Teams: Learning Pok\'emon VGC Doubles from Human Replays

    [https://arxiv.org/abs/2612.12357](https://arxiv.org/abs/2612.12357)

    该论文提出通过克隆大规模人类对局记录并用PPO在小型队伍池上精调，训练出一个能掌握多支队伍的单一宝可梦VGC双打策略智能体，并系统分析了各训练阶段对特定队伍表现水平的贡献。

    

    竞技宝可梦VGC（双打）是一个双人、部分可观测、同时行动的随机博弈，其中每名玩家还需协调两个单位：双方从六只宝可梦中选择四只携带、派出两只上场，并在每一回合在看不到对方选择的情况下为两只宝可梦共同选择联合行动。在第一回合之前存在一个不可撤销的“携带4只/首发2只”预选阶段，因此良好的表现取决于具体的对战组合。先前的研究已经确立了随着训练队伍集合增大而出现的“专才-通才”权衡。我们通过克隆大量人类对局记录语料库并在一个小规模队伍池上用PPO进行精调，来训练一个适用于多支队伍的单一策略，并探究各个训练阶段对智能体使用特定队伍表现水平的贡献。该系统结合了学习得到的“携带4只/首发2只”预选模型、基于人类对局记录的行为克隆，以及先对抗脚本化对手、后对抗包含冻结自我博弈快照的混合对手的PPO训练。我们在poke-env的脚本化玩家以及一次小规模真人试玩测试中进行了评估。（注：原文摘要在此处截断，未完整提供）

    arXiv:2612.12357v1 Announce Type: new  Abstract: Competitive Pok\'emon VGC (doubles) is a two-player, partially observable, simultaneous-move stochastic game in which each player also coordinates two units: each side brings four of six Pok\'emon, fields two, and picks a joint action for both every turn without seeing the opponent's. An irreversible bring-4/lead-2 preview precedes turn one, so good play depends on the matchup. Prior work established a specialist-generalist trade-off as the training team set grows. We train one policy for many teams by cloning a large human replay corpus and refining it with PPO on a small team pool, and ask which stage accounts for how well the agent plays a given team. The system combines a learned bring-4/lead-2 preview model, behavior cloning from human replays, and PPO against scripted opponents then a mixture that includes frozen self-play snapshots. We evaluate against poke-env's scripted players and in a small human playtest. We find that holding
    
[^205]: 基于混合专家路由学习异构空间频率映射的SAR到光学图像转换方法

    Learning Heterogeneous Spatial Frequency Mappings for SAR-to-Optical Image Translation via Mixture-of-Experts Routing

    [https://arxiv.org/abs/2612.12350](https://arxiv.org/abs/2612.12350)

    该论文提出CFMoE-GAN跨频率混合专家生成对抗网络，通过先验引导路由桥接模块对高、低空间频率响应分别采用不同的专家处理策略，解决了SAR到光学图像转换中统一映射规则难以应对跨频率模糊性的问题。

    

    SAR到光学图像转换（S2OIT）旨在将全天候、全天时的合成孔径雷达（SAR）观测数据转换为直观的光学图像表示。然而，这一转换从根本上受到跨频率不确定性的挑战：SAR图像中的高空间频率响应既可能表示必须保留的锐利边界，也可能表示应当平滑的斑点噪声；而低空间频率响应既可能代表同质区域，也可能需要生成精细纹理。现有的共享生成器或固定频率分解策略通常采用统一的映射规则，难以处理这种跨频率模糊性问题。为此，我们提出了CFMoE-GAN，一种跨频率混合专家生成对抗网络。我们的模型使用先验引导路由桥接模块（PGRB）从SAR输入中提取多尺度结构线索，并采用空间仿射调制以稳定地（原文摘要在此处截断）

    arXiv:2612.12350v1 Announce Type: cross  Abstract: SAR-to-optical image translation (S2OIT) aims to convert all-weather, day-and-night Synthetic Aperture Radar (SAR) observations into intuitive optical representations. However, this translation is fundamentally challenged by a cross-frequency uncertainty: high spatial frequency responses in SAR images can indicate either sharp boundaries that must be preserved or speckle that should be smoothed, while low spatial frequency responses can represent homogeneous areas or require the generation of fine textures. Existing shared generators or fixed frequency decomposition strategies usually adopt a unified mapping rule, making it difficult to handle such cross-frequency ambiguity. To address this, we propose CFMoE-GAN, a Cross-Frequency Mixture of Experts Generative Adversarial Network. Our model uses a Prior Guided Routing Bridge (PGRB) to extract multi-scale structural cues from the SAR input, employing spatial affine modulation to stably 
    
[^206]: StripeAttn：联合音视频生成中用于免训练稀疏注意力的连续时序条纹

    StripeAttn: Continuous Temporal Stripes for Training-Free Sparse Attention in Joint Audio-Video Generation

    [https://arxiv.org/abs/2612.12344](https://arxiv.org/abs/2612.12344)

    提出了免训练的稀疏注意力方法StripeAttn，利用视频Token在关注远距离帧时注意力集中于自身空间条纹的规律，仅对视频Token间的注意力进行稀疏化，在保持文本与音频注意力精确的同时大幅降低联合音视频生成的计算成本。

    

    联合音视频扩散Transformer已取得了卓越的生成质量，但其计算成本高昂。特别是，注意力机制在MiniMax-H3中消耗了66%的去噪时间。由于视频Token占整个序列的98%以上，其计算主导了这一成本。现有的稀疏注意力方法忽视了音频在联合生成中的作用，而目前的联合音视频加速技术又需要昂贵的额外训练。通过实证分析，我们揭示了一个清晰的空间模式：当关注远距离帧时，视频Token的注意力主要集中在自身的空间条纹上。受此启发，我们提出了StripeAttn，一种面向联合音视频生成的免训练稀疏注意力方法，它保持文本和音频注意力的精确性，仅对视频Token之间的注意力进行稀疏化。具体而言，StripeAttn通过三个核心设计实现这一目标：(i) 连续时序……（摘要原文在此处截断）

    arXiv:2612.12344v1 Announce Type: cross  Abstract: Joint audio-video diffusion transformers have achieved remarkable generation quality, but they suffer from high computational costs. In particular, attention consumes 66% of the denoising time in MiniMax-H3. Since video tokens form over 98% of the sequence, their computation dominates this cost. Existing sparse attention methods overlook the role of audio in joint generation, while current joint audio-video acceleration techniques require expensive additional training. Through empirical analysis, we reveal a clear spatial pattern: when attending to distant frames, a video token concentrates its attention primarily on its own spatial stripe. Motivated by this insight, we introduce StripeAttn, a training-free sparse attention for joint audio-video generation that keeps text and audio attention exact and sparsifies only the attention among video tokens. Specifically, StripeAttn achieves this through three core designs: (i) continuous temp
    
[^207]: 面向多用户无线边缘视觉语言模型推理的需求感知视觉令牌传输

    Demand-Aware Visual-Token Transmission for Multi-User Wireless-Edge VLM Inference

    [https://arxiv.org/abs/2612.12334](https://arxiv.org/abs/2612.12334)

    该论文提出了一个面向多用户无线边缘VLM推理的查询条件化需求感知视觉令牌传输框架，利用免训练的Q-VDE估计器根据并发请求的异构视觉信息需求动态分配有限的无线资源，以缓解共享上行链路的通信瓶颈。

    

    无线边缘视觉语言模型推理使资源受限的用户设备能够在边缘服务器上获取计算密集型的多模态推理能力，但在延迟约束下，多个设备通过共享上行链路传输密集的视觉令牌会造成通信瓶颈。现有的视觉令牌削减方法主要针对单个请求优化令牌选择，但未能解决如何根据多个并发VLM请求的异构视觉信息需求来分配有限的无线资源这一问题。为填补这一空白，我们提出了一种面向多用户无线边缘VLM推理的查询条件化需求感知视觉令牌传输框架。该框架使用免训练的查询条件化视觉需求估计器（Q-VDE）在传输前估计请求级别的视觉令牌需求，并将估计出的需求校准为依赖于目标的令牌需求量。

    arXiv:2612.12334v1 Announce Type: new  Abstract: Wireless-edge vision-language model (VLM) inference enables resource-constrained user devices to access computation-intensive multimodal reasoning at edge servers, but transmitting dense visual tokens from multiple devices over a shared uplink creates a communication bottleneck under latency constraints. Existing visual-token reduction methods mainly optimize token selection for individual requests, but they do not address how limited wireless resources should be allocated according to the heterogeneous visual information demands of multiple concurrent VLM requests. To address this gap, we propose a query-conditioned demand-aware visual-token transmission framework for multi-user wireless-edge VLM inference. Our proposed framework uses a training-free query-conditioned visual demand estimator (Q-VDE) to estimate request-level visual-token demand before transmission, calibrates the estimated demand into target-dependent token requirements
    
[^208]: 当“达成一致”并非真正一致：LLM智能体谈判中的语义期权价值

    When "Agreed" Is Not Agreement: Semantic Option Value in LLM-Agent Negotiation

    [https://arxiv.org/abs/2612.12333](https://arxiv.org/abs/2612.12333)

    本文提出“语义期权价值（SOV）”这一新指标来量化谈判条款中模糊灵活性的经济价值，并通过4,800场自博弈实验发现，LLM智能体选择宽泛条款的倾向取决于提议者收益、解释控制与信息时机三者的交互作用。

    

    一个被接受的条款可能留下多种可供执行的方式。如果一方在获知未来状态之后再选择执行方式，这种灵活性可能具有经济价值。我们研究语言模型智能体在一个受控谈判基准中是否会选择此类条款。语义期权价值（SOV）衡量基于状态的相对于最佳固定解释的选择所带来的期望效用优势；从数学上讲，它等于该条款所允许的执行的完美信息期望值。我们的主要实验在四条模型路线的4,800场自博弈会话中，将三种提议者收益条件与解释控制及信息时机进行交叉组合。这些控制变量在各状态下保持了提议者收益分布和适应性价值不变，同时改变了跨状态偏好一致性、固定期权价值和支配结构。宽泛条款达成协议的三重交互效应为+10.50个百分点（95%博弈聚类自助法置信区间...）（注：摘要原文在此处被截断）

    arXiv:2612.12333v1 Announce Type: new  Abstract: An accepted clause can leave several executions available. If one party chooses the execution after learning a future state, that flexibility can have economic value. We study whether language-model agents select such clauses in a controlled negotiation benchmark. Semantic option value (SOV) measures the expected-utility advantage of state-dependent choice over the best fixed interpretation; mathematically, it is the expected value of perfect information for the clause's permitted executions. Our primary experiment crosses three proposer-payoff conditions with interpretation control and information timing in 4,800 self-play sessions across four model routes. The controls preserve statewise proposer payoff distributions and adaptive value while changing cross-state preference alignment, fixed-option values, and dominance structure. The broad-clause agreement three-way interaction is +10.50 percentage points (95% game-cluster bootstrap int
    
[^209]: 一个能改进自身状态的种子智能体：跨七个领域的搜索引导与原语发明，附十种子复制与预注册消融实验

    A Seed Agent That Improves Its Own State: Guidance and Invention Across Seven Areas, with a Ten-Seed Replication and Preregistered Ablations

    [https://arxiv.org/abs/2612.12330](https://arxiv.org/abs/2612.12330)

    该论文提出一个能够改进自身状态的种子智能体，通过习得的搜索引导和原语发明机制，在七个领域、十种子复制和预注册消融的严格实验下，于保留测试集上实现了所有种子、所有领域的一致性显著提升（中位数 +32% 至 +431%）。

    

    本文研究了一种狭义形式的自我改进：一个持久化智能体能否改进固定学习程序所操作的状态（包括其经验、引导其搜索的模型及其原语），并将该状态迁移到结构不同的设置中？该智能体通过在扫描预算下搜索目录来解决规则推断任务；习得的搜索引导用于处理预算之外的候选项，而原语的发明则用于应对其无法表达的规则。只有在保留测试世界上配对区间大于零时，某项更改才会被保留，且对共享原语的更改还必须使其他设置保持在容差范围内。最终协议（v11.1）通过文件哈希、预先声明的门控条件和已承诺的预测被冻结，并在两种任务形式的七个领域上以十个密封随机种子运行。在从未用于验收的保留抽样中，每个领域和合并池在每个种子上均有所提升（领域中位数为 +32% 至 +431%）；十个种子中的九个……

    arXiv:2612.12330v1 Announce Type: new  Abstract: This paper studies a narrow form of self-improvement: can one persistent agent improve the state on which a fixed learning procedure operates (its experience, the models that guide its search, and its primitives) and carry that state across settings with different structure? The agent solves rule-inference tasks by searching a catalog under a scan budget; learned search guidance addresses candidates outside the budget, and invention of primitives addresses rules it cannot express. A change is kept only when a paired interval on held-out worlds is above zero, and a change to shared primitives must also leave other settings within a tolerance. The final protocol (v11.1) was frozen with file hashes, pre-stated gates and a committed forecast, and run on ten sealed random seeds over seven areas in two task forms. On held-out draws never used for acceptance, every area and pool rose on every seed (area medians +32% to +431%); nine of ten seeds
    
[^210]: 学习推断理论：作为基础模型测试时计算的框架

    Inferential Theory of Learning as a Framework for Test-Time Computation in Foundation Models

    [https://arxiv.org/abs/2612.12325](https://arxiv.org/abs/2612.12325)

    本文提出将Michalski的学习推断理论（ITL）作为概念框架，用以刻画基础模型在部署时通过提示、检索、工具调用、多步推理等测试时干预所进行的超越归纳的多策略、目标导向推理。

    

    基础模型是在统计学习原理下训练的拥有数十亿参数的神经网络，用于在推理阶段对多种多样的事物进行归纳推理。然而，基础模型越来越多地被部署在其所依赖的统计原理可能不再成立的场景中。在部署过程中，用户会通过提示、指令、示例演示、类比、检索、工具调用、记忆、验证、搜索以及多步推理等方式干预这些系统的功能。这些操作改变了推理时可用的有效知识状态，而这些变化仅靠归纳是无法充分描述的。本文认为，Michalski的学习推断理论（ITL）为将已部署的基础模型描述为多策略、目标导向的推理系统提供了有用的概念基础。在学习推断理论中，学习被建模为通过知识变换（transmutations）对知识进行的转换……

    arXiv:2612.12325v1 Announce Type: cross  Abstract: Foundation models are billion-parameter neural networks that are trained under statistical learning principles to reason inductively regarding multifarious tasks at inference. However, foundation models are increasingly deployed in settings where the statistical principles that they were trained on may not hold. During deployment, users intervene in these systems' functionality through prompts, instructions, demonstrations, analogies, retrieval, tool calls, memory, verification, search, and multi-step reasoning. These operations change the effective knowledge state available at inference time, all of which are not well described by induction alone. This paper argues that Michalski's Inferential Theory of Learning (ITL) provides a useful conceptual basis for describing deployed foundation models as multistrategy, goal-directed inference systems. In ITL, learning is modeled as the transformation of knowledge through transmutations such a
    
[^211]: 基于卫星影像的位置条件化交通事故风险估计

    Location-Conditioned Crash Risk Estimation from Satellite Imagery

    [https://arxiv.org/abs/2612.12323](https://arxiv.org/abs/2612.12323)

    该论文提出STARR概率模型，通过将地理位置编码与时间周期先验融入卫星影像的事故风险估计中，克服了仅凭视觉外观无法区分不同地理环境中相似道路的局限，显著提升了预测性能。

    

    卫星影像使得无需地面传感即可对道路交通事故风险进行可扩展的估计。然而，现有的基于卫星影像的模型仅从视觉外观推断风险，因此无法区分位于不同地理环境中但视觉上相似的道路。我们提出了STARR，一个概率性的事故风险模型，它在卫星影像之外还将Beta分布输出以地理位置为条件，并纳入了关于一天中时刻和一周中天数的共享周期先验。对四种位置编码的系统性比较表明，预训练的GeoCLIP编码器最为有效。相对于仅使用图像的BetaRisk基线，STARR在三个随机种子上平均将Brier分数从0.1171降至0.1118，并将AUC从0.8578提升至0.8743，同时保留了具有信息量的选择性预测信号。位置条件化贡献了大部分排序性能提升，而将其与时序信息相结合……

    arXiv:2612.12323v1 Announce Type: cross  Abstract: Satellite imagery enables scalable estimation of roadway crash risk without ground-level sensing. Existing satellite-based models, however, infer risk from visual appearance alone and therefore cannot distinguish visually similar roadways situated in different geographic contexts. We present STARR, a probabilistic crash risk model that conditions a Beta-distribution output on geographic locations in addition to satellite imagery, and incorporates a shared cyclic prior over hour of day and day of week. A systematic comparison of four location encodings identifies the pretrained GeoCLIP encoder as the most effective. Relative to the image-only BetaRisk baseline, STARR reduces the Brier score from 0.1171 to 0.1118 and improves AUC from 0.8578 to 0.8743, averaged over three seeds, while retaining an informative selective-prediction signal. Location conditioning accounts for most of the ranking improvement, and combining it with the tempora
    
[^212]: EconSecBench：大语言模型智能体的经济安全性基准测试

    EconSecBench: Benchmarking the Economic Security of LLM Agents

    [https://arxiv.org/abs/2612.12320](https://arxiv.org/abs/2612.12320)

    该论文提出了包含48个场景的EconSecBench基准，评估发现10个大语言模型智能体在对抗性商业交互中均会遭受经济损失（损失率达5.6%至74.3%），其中9个模型即使在正常场景下也会亏损，凸显了智能体经济安全性研究的必要性。

    

    被委托管理业务运营的智能体应当以公司的最佳利益为行动准则。即使是对智能体能力的简单使用，例如进行购买、发放退款或修改合同，一旦出现错误或遭到操纵，都可能带来金钱上的后果。我们提出了EconSecBench，这是一个包含48个场景的基准测试，用于测试基于大语言模型的智能体完成具有经济影响的商业请求（包括良性请求和对抗性请求）的能力。我们开展了广泛的实证研究，在所有场景和设置下评估了10种不同的语言模型（共计2,880个智能体-环境交互回合）。我们发现，所有十个模型在面对对抗性商业交互时都会遭受经济损失，损失率介于5.6%至74.3%之间；而即使在真实（非对抗）场景下，也有九个模型出现经济损失。我们的结果共同凸显了将商业智能体的经济安全性作为研究课题的重要性。

    arXiv:2612.12320v1 Announce Type: new  Abstract: Agents entrusted with managing business operations are expected to act in the best interests of their companies. Even simple uses of agent capabilities, such as making a purchase, issuing a refund, or making changes to a contract, may have monetary consequences in case of mistakes or manipulation. We introduce EconSecBench, a benchmark of 48 scenarios to test the ability of LLM-based agents to complete economically consequential business requests, both benign and adversarial. We conduct an extensive empirical study evaluating 10 different language models across all scenarios and settings (for a total of 2,880 agent-environment episodes). We find that all ten models incur losses when subject to adversarial business interactions, with loss rates ranging from 5.6% to 74.3%, while nine models incur economic loss even in genuine settings. Together, our results highlight the importance of studying the economic security of business agents as a 
    
[^213]: 基准作为测量工具：量化信号与噪声，以实现分布偏移下更高效的AI评估

    Benchmarks as Measurement Instruments: Quantifying Signal and Noise for More Efficient AI Evaluations Under Distribution Shift

    [https://arxiv.org/abs/2612.12308](https://arxiv.org/abs/2612.12308)

    本文将AI评估可靠性形式化为测量问题，利用可推广性理论把评估变异分解为模型信号与测量误差，并提供工具帮助实践者判断评估能否支持结论、需要多少任务以及资源应投向何处，且发现可靠性随评估设计和模型群体显著变化、常随模型进步与趋同而下降。

    

    AI评估越来越多地被用于支持模型比较、部署决策和治理，然而其分数在解读时往往没有先确定这些分数能在多大程度上可靠地支持相应结论。我们将评估可靠性表述为一个测量问题，并运用可推广性理论将变异分解为模型信号和测量误差。我们提供了工具，用于区分“模型比较的可靠性”与“在新的相似任务上绝对性能的可信度”，使实践者能够评估某项评估能否支持预期结论、需要多少任务，以及额外的精力应投向增加任务数量、重复运行、改进评判还是其他评估条件。通过对127个基准的分析，我们发现可靠性随评估设计和模型群体而显著变化。特别是，随着模型不断改进、顶级系统变得更加相似，可靠性经常随之下降。

    arXiv:2612.12308v1 Announce Type: new  Abstract: AI evaluations increasingly inform model comparisons, deployment decisions, and governance, yet their scores are often interpreted without establishing how reliably they support those conclusions. We formulate evaluation reliability as a measurement problem and use Generalizability Theory to decompose variation into model signal and measurement error. We provide tooling to distinguish reliability for model comparisons from dependability of absolute performance on new, similar tasks, allowing practitioners to assess whether an evaluation can support an intended conclusion, how many tasks are needed, and whether additional effort should go toward more tasks, repeated runs, improved judging, or other evaluation conditions. Across 127 benchmarks, we find that reliability varies substantially with evaluation design and model population. In particular, reliability frequently declines as models improve and top-performing systems become more sim
    
[^214]: 看见冲突，却选择错误：诊断多模态知识冲突下的显式推理

    Seeing the Conflict, Choosing Wrong: Diagnosing Explicit Reasoning Under Multimodal Knowledge Conflict

    [https://arxiv.org/abs/2612.12306](https://arxiv.org/abs/2612.12306)

    该论文提出KC-Triad基准，系统评估发现显式推理并不能稳定改善多模态知识冲突的解决能力，反而使模型答案偏向参数化先验和文本上下文，在部分冲突方向上提升准确率、在另一些方向上反而下降。

    

    显式推理通过在回答前分配额外的计算来提升复杂任务上的表现。然而，这些增益是否能推广到多模态知识冲突场景仍不清楚，因为视觉证据、文本上下文和参数化先验可能支持不同的答案。现有评估大多只覆盖单一来源对或固定的冲突方向，难以将依赖来源的响应模式与正确性区分开来。我们提出了 KC-Triad 基准，涵盖这三种来源之间所有成对冲突的双向情况，以考察显式推理如何改变最终决策及其背后的过程。在各个模型上，显式推理并不能持续改善冲突解决：在与视觉证据的冲突中，模型响应会向参数化先验偏移，且总体上向文本上下文偏移，在某些方向上提升准确率，在另一些方向上则降低准确率。过程分析揭示了一种绑定（效应）……

    arXiv:2612.12306v1 Announce Type: new  Abstract: Explicit reasoning improves performance on complex tasks by allocating additional computation before answering. Whether these gains extend to multimodal knowledge conflict remains unclear, because visual evidence, textual context, and parametric priors may support different answers. Existing evaluations mostly cover one source pair or a fixed direction, making it difficult to distinguish source-dependent response patterns from correctness. We introduce KC-Triad, a benchmark covering all pairwise conflicts among these sources in both directions, to examine how explicit reasoning changes final decisions and the underlying process. Across models, explicit reasoning does not consistently improve conflict resolution: responses shift toward parametric priors and generally toward textual context in their respective conflicts with visual evidence, improving accuracy in some directions and reducing it in others. Process analysis reveals a binding
    
[^215]: 编程实践中的行为信息学生建模

    Behavior-Informed Student Modeling in Programming Practice

    [https://arxiv.org/abs/2612.12297](https://arxiv.org/abs/2612.12297)

    该研究在编程实践的知识追踪中引入提交时间、编译错误等行为信息以改进DKT模型，发现尝试层级信号对下次尝试预测的提升最大且跨学期泛化良好。

    

    知识追踪通常通过题目序列和正确性结果来建模学生的学习过程。在编程实践中，这些交互序列可以辅以行为信息，例如提交时间和编译错误。我们研究引入行为信息是否能够改进深度知识追踪模型。我们比较了两种编程行为的表示方式：尝试层级信号，它总结学生在当前题目上的进展和近期活动；以及序列行为模式，它捕捉多次提交中反复出现的题目内行为。我们使用来自两个学期共912名CS1（计算机科学导论）学生的数据，评估每种表示方式对DKT性能的影响。尝试层级信号在下次尝试预测中带来了最大的性能提升，并且在跨学期时具有良好的泛化性。序列行为模式带来的总体提升较小，但在……方面信息更为丰富

    arXiv:2612.12297v1 Announce Type: new  Abstract: Knowledge tracing typically models student learning from sequences of problems and correctness outcomes. In programming practice, these interaction sequences can be supplemented with behavioral information such as submission timing and compile errors. We investigate whether incorporating behavioral information can improve Deep Knowledge Tracing (DKT) models. We compare two representations of programming behavior: Attempt-Level Signals, which summarize students' progress on the current problem and recent activity, and Sequential Behavior Patterns, which capture recurring within-problem behaviors across multiple submissions. Using data from 912 CS1 students across two semesters, we evaluate how each representation affects DKT performance. Attempt-Level Signals produced the largest improvement in next-attempt prediction and generalized across semesters. Sequential Behavior Patterns produced smaller overall gains but were more informative fo
    
[^216]: 深度学习中优化的本质

    The Nature of Optimization in Deep Learning

    [https://arxiv.org/abs/2612.12284](https://arxiv.org/abs/2612.12284)

    该论文从“步长在即时下降与跨特征方向探索保护之间如何分配”的视角解释了训练后期梯度大而损失不再下降的现象，并通过最大化带符号下界 $Z_{\mathrm{YH}}$ 导出新优化器 YHO，在特定条件下精确退化为 Muon。

    

    在训练后期，梯度可能仍然很大，而损失却几乎不再下降。优化器是否已经耗尽了可用的下降空间，并陷入围绕某个局部极小值的振荡？为了回答这个问题，我们考察多次更新之后还剩下怎样的运动。运动可以在一个方向上相互抵消，而在另一个方向上不断累积。一个陡峭的峡谷使这一点变得具体：跨越峡谷两侧的大步可能彼此抵消，而沿倾斜谷底的小步却持续累加。当峡谷壁限制了步长时，进一步的进展取决于步长如何分配。梯度对齐可以最大化即时下降；有效的探索则在优化器尚不知道哪些特征方向将持续存在之前，保护跨特征方向的下降能力。我们以同一个共享参照来度量这种保护作用。最大化带符号下界 $(Z_{\mathrm{YH}})$ 给出 YHO，并在各向同性输入、零信号尺度的条件下恢复出精确的 Muon 优化器。这种分配方式预测了一种先付出代价、后获得收益的模式。

    arXiv:2612.12284v1 Announce Type: cross  Abstract: Late in training, gradients can remain large while the loss barely falls. Has the optimizer exhausted the available descent and settled into an oscillation around a local minimum? To answer this, we ask what motion remains after several updates. Movement can cancel in one direction and accumulate in another. A steep valley makes this concrete. Large steps across its walls can undo one another while small steps down its sloping floor keep adding up. When the walls limit step length, further progress depends on how that step is allocated. Gradient alignment maximizes immediate descent. Effective exploration protects descent across feature directions before the optimizer knows which will persist. We measure this protection against one shared reference. Maximizing the signed floor $(Z_{\mathrm{YH}})$ gives YHO and recovers exact Muon for isotropic inputs at zero signal scale. This allocation predicts an early cost and a later gain when dom
    
[^217]: 凝视即图像：评估冻结视觉-语言编码器依据智商区分自闭症亚组的能力

    Gaze as Images: Evaluating Frozen Vision-Language Encoders for Distinguishing Autism Subgroups by IQ

    [https://arxiv.org/abs/2612.12258](https://arxiv.org/abs/2612.12258)

    该研究将自闭症儿童的眼动注视渲染为热力图图像，利用冻结的视觉-语言编码器（如Qwen2.5-VL和CLIP）成功按智力水平区分自闭症亚组与典型发育儿童，同时暴露了以往分类器依赖记录地点、年龄等捷径特征的问题。

    

    针对自闭症的眼动追踪分类器大多在小型数据集上训练，且可能依赖记录地点、年龄和数据质量等捷径特征，而非注视本身。我们探究在一种能够暴露这些捷径的评估设置下，冻结的、与语言对齐的图像编码器能否表征在智力功能上存在差异的各群体之间的渲染注视。每个试验的注视被渲染为热力图，并用冻结编码器（Qwen2.5-VL-7B、CLIP ViT-L/14、DINOv2、ResNet-50）进行嵌入；线性探针在来自两个主要地点的数据上，将典型发育儿童（TD，n=65）、FSIQ ≥ 85 的自闭症儿童（ASD-HI，n=33）与 FSIQ < 85 的自闭症儿童（ASD-LI，n=33）加以区分。在儿童层面的重复交叉验证下，语言对齐的编码器取得了 0.60（Qwen2.5-VL；当层在训练折内部选择时为 0.58）和 0.62（CLIP，探索性）的三分类平衡准确率，而随机水平为 0.33；相比之下，基于年龄和数据的……

    arXiv:2612.12258v1 Announce Type: cross  Abstract: Eye-tracking classifiers for autism are mostly trained on small datasets and can rely on recording site, age, and data quality rather than gaze. We ask whether frozen, language-aligned image encoders can represent rendered gaze across groups that differ in intellectual functioning, under an evaluation that exposes these shortcuts. Each trial's gaze was rendered as a heatmap and embedded with frozen encoders (Qwen2.5-VL-7B, CLIP ViT-L/14, DINOv2, ResNet-50); a linear probe separated typically developing children (TD, $n=65$), autistic children with FSIQ $\geq 85$ (ASD-HI, $n=33$), and autistic children with FSIQ $< 85$ (ASD-LI, $n=33$) from two main sites. Under child-level repeated cross-validation, language-aligned encoders reached three-class balanced accuracies of 0.60 (Qwen2.5-VL; 0.58 with the layer selected inside each training fold) and 0.62 (CLIP, exploratory) against a chance level of 0.33, compared with 0.49 for age and data 
    
[^218]: MotionAlign：面向人机标定的运动引导空间对齐方法

    MotionAlign: Motion-Guided Spatial Alignment for Human--Robot Calibration

    [https://arxiv.org/abs/2612.12243](https://arxiv.org/abs/2612.12243)

    提出MotionAlign框架，无需标记物、机器人检测器或先验对齐，仅通过将匿名运动物体的运动与机器人里程计相匹配，即可在人机各自独立累积漂移的情况下自动识别机器人并完成人机空间标定。

    

    异构智能体之间的精确空间对齐对于人机协作至关重要，但由于感知视角不对称、几何退化、关联歧义以及各自独立累积的定位漂移等问题，该任务仍具挑战性。为解决这些问题，本文提出了MotionAlign——一种运动引导的空间对齐框架，仅利用头戴设备与机器人自身的机载RGB-D观测数据和里程计，即可实现无需基准标记或先验对齐的自动化人机标定。在不需要任何机器人检测器或外观模型的情况下，MotionAlign通过将环境中匿名运动物体的观测运动与其通信的机器人里程计进行匹配来识别机器人，并联合估计该关联关系与帧间变换。本文还给出了解析形式的可观测性分析，建立了轨迹离散度、偏航不确定性与旋转模糊之间的关系，从而支持里程计信息的融合（摘要原文在此处截断）。

    arXiv:2612.12243v1 Announce Type: cross  Abstract: Accurate spatial alignment between heterogeneous agents is essential for human--robot collaboration but remains challenging due to asymmetric sensing perspectives, geometric degeneracy, association ambiguity, and independently accumulated localization drift. To address these problems, this paper proposes MotionAlign, a motion-guided spatial alignment framework for automatic human--robot calibration using onboard RGB-D observations and odometry from both headsets and robots, without fiducial markers or prior alignment. Without any robot detector or appearance model, MotionAlign identifies the robot among anonymous moving objects by matching their observed motion to its communicated odometry, jointly estimating this association and the inter-frame transformation. An analytical observability characterization establishes the relationship between trajectory dispersion, yaw uncertainty, and rotational ambiguity, enabling fusion of odometry- 
    
[^219]: 跨训练语料库对“柏拉图之钥”的压力测试

    Stress-Testing Plato's Key Across Training Corpora

    [https://arxiv.org/abs/2612.12233](https://arxiv.org/abs/2612.12233)

    该研究通过在使用完全不同语言训练的单语模型之间迁移事实表征，证明了大语言模型间的表征收敛并非训练数据重叠的伪象，而是模型确实学到了相似且可迁移的概念结构。

    

    arXiv:2612.12233v1 公告类型：新论文 摘要：“柏拉图之钥”的发现支持了柏拉图表征假说，表明事实性表征可以通过单个仿射变换在不同的语言模型之间进行迁移，这说明不同的语言模型在表征概念时收敛到了相似的结构。一种对立假说认为，这种表观上的收敛主要是由于架构相似的模型使用了重叠或结构相似的预训练数据所导致的伪象。我们通过在主要使用完全不同语言训练的单语模型之间迁移嵌入向量来检验这一假说。我们总共比较了四个大语言模型，其中三个为英语模型（HPLT English、GPT-Neo 和 Phi-2），另一个为 HPLT Korean。在 1,200 个主题不重叠的事实交换任务上，从 HPLT English 到 HPLT Korean 的迁移达到 37.9%，反向迁移达到 34.6%，显著超过了各自 4.7% 和 2.9% 的随机基线。这表明大语言模型能够学到相似且可迁移的事实性表征

    arXiv:2612.12233v1 Announce Type: new  Abstract: The Plato's Key finding supports the Platonic Representation Hypothesis by showing that factual representations can be transferred between language models with a single affine transformation, indicating that different language models converge on similar structures to represent concepts. A counterhypothesis is that this apparent convergence is primarily an artifact of overlapping or structurally similar pretraining data used on architecturally similar models. We test this by transferring embeddings between monolingual models primarily trained on completely different languages. We compare four LLMs models in total, three English (HPLT English, GPT-Neo and Phi-2) and HPLT Korean. On 1,200 subject-disjoint factual swaps, transfer between HPLT English to HPLT Korean reaches 37.9% and 34.6% in the reverse direction, outperforming the respective random chance baseline of 4.7% and 2.9%. This shows that LLMs can learn similar, transferable factua
    
[^220]: 超复数运算潜在空间

    Hypercomplex Operational Latent Spaces

    [https://arxiv.org/abs/2612.12214](https://arxiv.org/abs/2612.12214)

    该论文提出HOpLaS框架，将学习到的运算空间映射与参数化超复数算子相结合，能够从单步示例中学习可重复应用、可组合且可复用的序列变换，并通过可调的超复数域阶数$n$灵活控制模型。

    

    当学习到的变换按顺序应用时，一个算子产生的嵌入会成为下一个算子的输入，从而使误差能够在步骤之间传播。为了从单步示例中学习此类序列的变换，我们提出了超复数运算潜在空间（HOpLaS）。HOpLaS建立在运算潜在空间的基础上，将一个学习到的映射到运算空间的映射与参数化超复数（PH）算子相结合，这些算子在该空间内对实值嵌入进行变换。HOpLaS在维度为 $n$ 的超复数域中学习乘法规则，其中阶数 $n$ 是一个模型超参数。在图像表示和知识图谱上的实验测试了算子的重复应用、通过组合查询训练期间保留的关系，以及将固定算子与新学习的输入映射进行复用。我们将使用PH算子的HOpLaS与使用基于四元数算子的对应方法、仿射相似度与正交……

    arXiv:2612.12214v1 Announce Type: cross  Abstract: When learned transformations are applied in sequence, the embedding produced by one operator becomes the input to the next, allowing errors to propagate across steps. To learn transformations for such sequences from single-step examples, we introduce Hypercomplex Operational Latent Spaces (HOpLaS). Building on Operational Latent Spaces, HOpLaS combines a learned map into an operational space with parameterized hypercomplex (PH) operators that transform real-valued embeddings within that space. HOpLaS learns the multiplication rule in a hypercomplex domain of dimension $n$, where the order $n$ is a model hyperparameter. Experiments on image representations and knowledge graphs test repeated application, composition to query relations withheld during training, and reuse of a fixed operator with a newly learned input map. We compare HOpLaS with PH operators with counterparts using quaternion-based operators, affine similarities with ortho
    
[^221]: 使用语料库构建的图将自回归语言模型约束到经证实的词元转移

    Constraining Autoregressive Language Models to Attested Token Transitions with a Corpus-Built Graph

    [https://arxiv.org/abs/2612.12206](https://arxiv.org/abs/2612.12206)

    提出将词元合并图（TMGs）集成到自回归语言模型中，通过基于图的嵌入初始化、训练时支持掩码和解码时字典树，将模型生成显式约束到语料库中经证实的词元转移上，在多个基准上取得了较低且稳定的受约束困惑度。

    

    有限语料库语言建模提供了一个机会，可以将局部生成约束显式化，而不是完全通过模型参数来学习它们。我们将词元合并图（Token-Merged Graphs, TMGs）——一种确定性转移记忆，它合并词元的所有出现位置并保留经证实的有向二元组——集成到自回归语言建模中。该集成结合了基于图信息的嵌入初始化、训练时的支持掩码，以及评估和解码阶段的词片字典树（trie）。WikiText-103 图占用 43.4MB，覆盖了 95.8% 的共享测试转移，而 WikiText-2 为 84.3%；BookCorpus 在约 13 亿词元的构建规模下表现出亚线性增长。在 PTB、WikiText-2 和 WikiText-103 上，93--136M 参数的模型在覆盖位置上分别实现了 14.45、11.61 和 13.57 的受约束困惑度，且三个随机种子的方差较低。三个种子的 PTB 对照实验表明，图初始化优于随机初始化和窗口-1 词（初始化）……

    arXiv:2612.12206v1 Announce Type: cross  Abstract: Finite-corpus language modeling offers an opportunity to make local generation constraints explicit rather than learn them entirely through model parameters. We integrate Token-Merged Graphs (TMGs), deterministic transition memories that merge all occurrences of a token and retain attested directed bigrams, into autoregressive language modeling. The integration combines graph-informed embedding initialization, training-time support masking, and a word-piece trie at evaluation and decoding. The WikiText-103 graph occupies 43.4MB and covers 95.8% of shared test transitions, versus 84.3% for WikiText-2; BookCorpus demonstrates sublinear growth at approximately 1.3B-token construction scale. On PTB, WikiText-2, and WikiText-103, 93--136M-parameter models achieve covered-position constrained perplexities of 14.45, 11.61, and 13.57 with low three-seed variation. Three-seed PTB controls favor graph initialization over random and window-1 word
    
[^222]: 基于GNN-GVAE流水线的DNA旋转酶抑制剂抗生素发现：基于ChEMBL数据的案例研究

    GNN-GVAE pipeline for DNA-gyrase inhibitor antibiotic discovery: a case study on ChEMBL data

    [https://arxiv.org/abs/2612.12201](https://arxiv.org/abs/2612.12201)

    本研究提出了一种结合图神经网络（GNN）与图变分自编码器（GVAE）的流水线，利用ChEMBL数据构建QSAR模型预测分子活性，并借助GVAE探索化学空间以生成新的DNA旋转酶抑制剂候选分子，用于耐药菌感染的抗生素发现。

    

    DNA旋转酶抑制剂抗生素是一种通过阻断DNA旋转酶来杀灭细菌的抗菌药物，而细菌需要这种酶来复制和修复自身的DNA。发现此类新药至关重要，因为它们为对抗耐药性细菌感染提供了强有力的手段，尤其是针对大肠杆菌等革兰氏阴性菌——许多现有抗生素对此类细菌正在失效。在本研究中，我们提出了一个GNN-GVAE流水线，并以经过筛选的ChEMBL数据子集为案例研究，将其应用于DNA旋转酶抑制剂的发现。首先训练图神经网络从节点-边表示中预测分子生物活性，从而构建一个针对该靶点类别量身定制的数据驱动的定量构效关系（QSAR）模型。为了探索训练集之外的化学空间，我们引入了图变分自编码器（GVAE），它学习分子图的连续潜在表示，从而实现分子的生成与优化。

    arXiv:2612.12201v1 Announce Type: cross  Abstract: A DNA gyrase inhibitor antibiotic is a type of antibacterial drug that kills bacteria by blocking the DNA gyrase enzyme, which bacteria need to copy and repair their DNA. Discovering new drugs in this class is critically important because they offer a potent way to combat resistant bacterial infections, especially for Gram negative bacteria like E. coli, where many existing antibiotics are failing. In this study, we present a GNN GVAE pipeline applied as a case study for DNA gyrase inhibitor discovery using a curated subset of CHEMBL. A graph neural network is first trained to predict molecular bioactivity from node edge representations, providing a data driven Quantitative Structure Activity Relationship (QSAR) model tailored to this target class. To explore chemical space beyond the training set, we incorporate a Graph Variational Autoencoder (GVAE) that learns a continuous latent representation of molecular graphs and enables the ge
    
[^223]: 话语边界塑造语言模型中的上下文检索

    Discourse Boundaries Shape Context Retrieval in Language Models

    [https://arxiv.org/abs/2612.12193](https://arxiv.org/abs/2612.12193)

    本研究揭示了话语边界（如标点和聊天模板分隔符）的放置会强化语言模型的归纳能力，且无论边界位于线索前还是目标前都能增强检索效果，机制分析将向前显著性效应定位于重复线索后首个词元的上下文表示。

    

    话语边界如何影响语言模型从上下文中检索哪些信息？我们使用受控的随机词元序列和自然语言提示，研究了标点符号和聊天模板分隔符的作用。在各项任务中，边界的放置位置会强化归纳能力，并改变相互竞争的上下文关联的相对影响力。令人惊讶的是，无论话语边界位于线索之前还是位于较早的目标之前，都会出现类似的提升，这既放大了向后检索，也增强了向前显著性。我们在 Pythia 2.8B、Qwen 2.5（1.5B、3B、7B 基础版和指令版）、Gemma 4（E2B、E2B-it、E4B、E4B-it）、SmolLM2、Falcon 3 和 OLMo 2 等多种模型中观察到了这些效应。对 GPT-2 small 的机制分析表明，大部分向前显著性效应源于紧随重复线索首次出现之后的词元的上下文化表示，并通过相对较少的一组注意力头键/值通路传递。

    arXiv:2612.12193v1 Announce Type: cross  Abstract: How do discourse boundaries influence which information language models retrieve from context? We study punctuation and chat-template delimiters using controlled random-token sequences and natural-language prompts. Across tasks, boundary placement strengthens induction and changes the relative influence of competing context associations. Rather surprisingly, a similar boost occurs whether a discourse boundary is before the cue or before the earlier target, amplifying backward retrieval as well as forward salience. We observe these effects across Pythia 2.8B, Qwen 2.5 (1.5B, 3B, 7B base and instruct), Gemma 4 (E2B, E2B-it, E4B, E4B-it), SmolLM2, Falcon 3, and OLMo 2. Mechanistic analysis in GPT-2 small localizes most of the forward salience effect to the contextualized representation of the token immediately following the first occurrence of a repeated cue, carried through a relatively small set of attention-head key/value pathways. Bou
    
[^224]: 学习用可编程向列相弹性膜进行“雕塑”

    Learning to Sculpt with Programmable Nematic Membranes

    [https://arxiv.org/abs/2612.12186](https://arxiv.org/abs/2612.12186)

    提出一种物理智能实现方式：封闭向列相弹性膜通过在每块板上程序化嵌入目标形状的局部度量和相邻板间夹角（类似Hopfield网络的Hebbian存储），可在冷却时从球体自主恢复出存储的三维形状（如人头）。

    

    物理智能是指将信息存储于物体本身的材料中并在材料中计算响应，而非依赖独立于物体之外的计算机硬件上运行的算法。我们研究了其中的一种形式：一个封闭的弹性膜存储一个三维目标形状，并在冷却时从球体将其恢复出来。该膜是一个由向列相弹性体板构成的封闭壳层，内部包裹气体。每块三角形板都携带一个程序化的静止度量，每对相邻板之间都有一个静止夹角，二者均由目标形状计算得出。在最简单的设计中，每块板采用其在目标形状中自身的度量，每对板采用其在目标形状中两板之间的夹角。这种一步式、局部化的印记方式类似于Hopfield网络中的Hebbian存储：关于目标的局部信息确定了每对板之间的偏好关系，而“回忆”则是壳体向存储形状弛豫的过程。我们的目标形状是两个扫描得到的人头，其中一个是雕刻的胸像（头部A）……

    arXiv:2612.12186v1 Announce Type: cross  Abstract: Physical intelligence stores information and computes responses in the material of a body itself, rather than in algorithms running on computing hardware separate from the body. We study a form of it in which a closed elastic membrane stores a three-dimensional shape and recovers it from a sphere on cooling. The membrane is a closed shell of nematic elastomer plates enclosing a gas. Every triangular plate carries a programmed rest metric, and every pair of adjacent plates a rest angle, both computed from the target. In the simplest design each plate takes its own metric in the target and each pair the angle between its two plates there. This one-step, local imprint resembles Hebbian storage in a Hopfield network, in that local information about the target fixes a preferred relation of each pair of plates, and recall is the relaxation of the shell toward the stored shape. Our targets are two scanned human heads, a carved bust (head A) a
    
[^225]: TAP3R：面向循环3D重建的步调节奏时间退火方法

    TAP3R: Temporal Annealing of Pacing for Recurrent 3D Reconstruction

    [https://arxiv.org/abs/2612.12180](https://arxiv.org/abs/2612.12180)

    TAP3R是一种无需训练的流式3D重建方法，通过对慢速循环状态施加时间退火的记忆写入速率来保持全局几何一致性，并结合差异自适应的快速状态与门控位姿融合实现精确的局部跟踪。

    

    流式3D重建要求循环模型在整合新观测的同时保留来自早期帧的几何信息。对固定大小的潜在状态进行反复的强更新会侵蚀这些累积的证据，导致长序列上的轨迹漂移。我们发现，首选的记忆写入速率会随序列长度增加而降低，并且在长室内视频流中，其整体幅度比在各token之间的分配方式更为重要。基于这些发现，我们提出了TAP3R，一种无需训练的流式重建方法，采用慢速和快速两种循环状态。一个经过校准的时间写入速率退火调度随着观测的积累降低慢速状态的写入速率，以保存几何上下文，而一个差异自适应的快速状态负责跟踪局部运动。门控位姿融合将快速相对运动与慢速状态的位姿参考相结合，以维持全局一致性并实现精确的局部跟踪。

    arXiv:2612.12180v1 Announce Type: cross  Abstract: Streaming 3D reconstruction requires recurrent models to integrate new observations while retaining geometric information from earlier frames. Repeated strong updates to a fixed-size latent state can erode this accumulated evidence, leading to trajectory drift over long sequences. We find that the preferred memory write rate decreases with sequence horizon, and that its overall magnitude matters more than its allocation across tokens on long indoor streams. Motivated by these findings, we introduce TAP3R, a training-free streaming reconstruction method with slow and fast recurrent states. A calibrated temporal write rate annealing schedule reduces the slow state's write rate as observations accumulate to preserve geometric context, while a discrepancy-adaptive fast state tracks local motion. Gated pose fusion combines fast relative motion with the slow-state pose reference to maintain global consistency and accurate local tracking. Bot
    
[^226]: 此人并不存在：面向跨被试脑电解码的合成被试数据增强

    This Person Does Not Exist: Synthetic-Subject Augmentation for Cross-Subject EEG Decoding

    [https://arxiv.org/abs/2612.12179](https://arxiv.org/abs/2612.12179)

    论文揭示了脑电-图像解码中跨被试准确率下降源于每个被试私有的ERP条件化门控机制，并据此提出合成被试增强方法SESAME以提升跨被试泛化能力。

    

    在脑电（EEG）到图像解码任务上训练的模型，当在被训练中未见过的被试上进行评估时，通常会损失约一半的准确率。在本工作中，我们深入剖析其中一个此类解码器 ATM，以理解它在处理不同被试的信号时如何依赖被试身份。为此，我们将每个试次拆分为被试对所有图像的平均事件相关电位（ERP）和一个依赖图像的残差，并表明 ATM 是以这个平均 ERP 为条件来读取图像内容的。我们利用激活修补技术，通过电极注意力和前馈门控追踪这种条件化过程，发现这些门控在很大程度上是每个训练被试所私有的。正因如此，新被试的平均 ERP 找不到相匹配的门控集合，进而导致嵌入产生平均位移，这一位移驱动了新被试上大部分准确率的损失。基于这一诊断，我们提出了 SESAME（SynthEtic-Subject Augmentation，合成被试增强）……

    arXiv:2612.12179v1 Announce Type: new  Abstract: Models trained for EEG-to-image decoding typically lose about half of their accuracy when they are evaluated on subjects they were not trained on. In this work, we look inside one such decoder, ATM, in order to understand how it relies on subject identity while processing signals from different subjects. To do so, we split each trial into the subject's mean event-related potential (ERP) over all images and an image-dependent residual, and show that ATM reads image content conditionally on this mean ERP. We use activation patching to trace this conditioning through electrode attention and feed-forward gates, which we find to be largely private to each training subject. Because of this, the mean ERP of a new subject finds no matching set of gates, which in turn generates a mean displacement of the embeddings that drives most of the accuracy loss on new subjects. Building on this diagnosis, we introduce SESAME (SynthEtic-Subject Augmentatio
    
[^227]: BLADE：块级自适应掩码发现与误差补偿

    BLADE: Block-Level Adaptive Mask Discovery with Error Compensation

    [https://arxiv.org/abs/2612.12170](https://arxiv.org/abs/2612.12170)

    BLADE将整个模型的N:M稀疏压缩重构为块级局部求解序列，通过可微分的Gumbel-softmax掩码搜索和误差补偿机制吸收上游误差，以远低于端到端方法的训练成本达到学习掩码的质量。

    

    N:M稀疏性是硬件加速器所支持的模式，但在选择其掩码时，方法要么廉价要么高质量，无法兼得：一次性剪枝方法与端到端学习的掩码相比存在较大的质量差距，而作为学习型参考方法的MaskLLM在2:4稀疏度下需要超过一千个GPU小时和数百GB的GPU内存，在更高稀疏度下则会内存耗尽。我们提出了BLADE（块级自适应掩码发现与误差补偿），它以端到端方法成本的一小部分达到学习掩码的质量，其核心是将整个模型的N:M压缩重新构建为一系列块级局部的求解过程：每个块从已压缩的流中获取输入，并针对密集模型的输出进行训练，因此上游误差被吸收而非累积放大；每个求解过程在块的各组保留模式上运行可微分的Gumbel-softmax搜索，然后在冻结的掩码下重新优化幸存的权重。块局部掩码学习所看到的梯度会消失……（原文摘要到此被截断）

    arXiv:2612.12170v1 Announce Type: new  Abstract: N:M sparsity is the pattern hardware accelerates, but selecting its masks well is either cheap or good, not both: one-shot pruners leave a large quality gap to end-to-end learned masks, while the learned reference, MaskLLM, needs over a thousand GPU-hours and hundreds of gigabytes of GPU memory at 2:4, and runs out of memory beyond it. We present BLADE (Block-Level Adaptive mask Discovery with Error compensation), which reaches learned-mask quality at a small fraction of end-to-end cost by recasting whole-model N:M compression as a sequence of block-local solves: each block takes its inputs from the already-compressed stream and trains against the dense model's outputs, so upstream error is absorbed rather than compounded, and each solve runs a differentiable Gumbel-softmax search over the block's per-group keep-patterns, then re-optimizes the surviving weights under the frozen mask. Block-local mask learning sees a gradient that vanishe
    
[^228]: 内容裁剪：从数据源头稳定语言模型训练

    Content Clipping: Stabilizing Language-Model Training at the Data Source

    [https://arxiv.org/abs/2612.12169](https://arxiv.org/abs/2612.12169)

    该论文提出“内容裁剪”方法，通过分布外梯度范数激增定位导致训练不稳定的数据质量问题，并借助无需人工标注的自智能体对相关数据进行诊断、重写或过滤，从而从数据源头稳定语言模型训练并显著提升下游性能。

    

    我们提出了内容裁剪，这是一种用于定位并纠正由数据质量引起的训练不稳定问题的方法。其核心思想是显式地刻画模型训练动态与相应数据之间的关系。这种关系通过分布外梯度范数激增来体现，据此确定哪些训练样本需要被诊断，进而进行重写或过滤。诊断由自智能体自主完成，无需人工标注，它从不稳定步骤背后的数据批次中提炼出系统性的数据质量问题并交给一个评判者。在监督微调和强化学习上的实验结果表明，我们的方法能够持续稳定训练并提升下游性能，包括在AIME 2025上取得22.6%的提升，并且在强化学习过程中能稳健地应对策略崩溃问题。

    arXiv:2612.12169v1 Announce Type: new  Abstract: We propose content clipping, an approach to localize and correct training instability owing to data quality. The key idea is to explicitly address the relationship between model's training dynamics and corresponding data. This relationship, expressed by out-of-distribution gradient-norm spikes, determines which training examples to diagnose and then rewrite or filter. The diagnosis is performed by self-agents without human annotation, which distil systematic data-quality issues from the batches behind unstable steps into a judge. Experimental results on supervised fine-tuning and reinforcement learning demonstrate that our approach consistently stabilizes training and improves downstream performance, including a 22.6% gain on AIME 2025, and robustly handles policy collapse during reinforcement learning.
    
[^229]: 何时再次观察：为高效计算机使用智能体学习观察边界

    When to Look Again: Learning Observation Boundaries for Efficient Computer-Use Agents

    [https://arxiv.org/abs/2612.12163](https://arxiv.org/abs/2612.12163)

    该论文提出BoundaryTrace方法，将单操作演示转换为多操作监督数据，教会计算机使用智能体判断何时可以连续执行多个操作而无需再次观察屏幕，从而显著提升GUI操作效率。

    

    计算机使用智能体通常在每次模型调用中仅执行一个GUI操作，反复处理新的屏幕截图和不断增长的交互历史。然而，单次观察可能足以规划多个连续操作。例如，智能体可以在单次响应中点击可见的搜索框、输入已知的查询内容并按下回车键，而无需再次观察。因此，智能体必须决定何时可以继续操作、何时需要再次观察，我们将这一决策形式化为“学习观察边界”问题。现有的训练用GUI轨迹并未标明哪些操作可以被分组，而简单地合并相邻步骤可能会迫使智能体在收到所需反馈之前就采取行动。为解决这一问题，我们提出了BoundaryTrace，它将单操作演示转换为多操作监督数据，利用步骤追踪证据来识别哪些操作可以在无需新观察的情况下被分组，并记录每个操作如此处理的原因……

    arXiv:2612.12163v1 Announce Type: new  Abstract: Computer-use agents (CUAs) often execute one GUI operation per model call, repeatedly processing a new screenshot and a growing interaction history. However, a single observation can suffice to plan several consecutive operations. For example, an agent can click a visible search field, type a known query, and press Enter in a single response without observing again. An agent must therefore decide when it can continue acting and when it needs to look again, a decision we formulate as learning observation boundaries. Existing training GUI trajectories do not indicate which operations can be grouped, and simply merging adjacent steps may force the agent to act before receiving the feedback it needs. To address this, we introduce BoundaryTrace, which converts single-operation demonstrations into multi-operation supervision, using step-traced evidence to identify which operations can be grouped without a new observation and recording why each
    
[^230]: 决策模型是快速但宽容的裁判

    Decision Models Are Fast but Lenient Judges

    [https://arxiv.org/abs/2612.12159](https://arxiv.org/abs/2612.12159)

    决策模型虽然在多选题中选择正确答案的速度快且表现好，但作为响应验证裁判时过于宽容，经常接受错误响应，其验证可靠性显著低于启用推理的语言模型。

    

    决策模型结合了快速预测与强大的分类性能，使其作为模型响应的自动化裁判颇具吸引力。我们研究了它们选择正确答案的能力是否能转化为可靠的响应验证。在数学、阅读理解和符号推理任务中，我们比较了模型从多选题选项中选择正确答案的表现与判断相同问题候选响应的表现。我们发现，决策模型经常接受错误的响应，即使是在多选题设置中它们能够正确回答的问题上。在所有六种闭源模型设置均能正确回答的97个问题的子集上，Jev仅拒绝了63.4%的错误响应，而启用推理的gpt-6-luna则拒绝了93.7%。在所有评判项目中，Jev实现了与未启用推理的gpt-6-luna相当的平衡准确率。通过消融实验，我们展示了重新措辞评判（提示）……（原文摘要在此处截断）

    arXiv:2612.12159v1 Announce Type: new  Abstract: Decision models combine fast predictions with strong classification performance, making them attractive as automated judges of model responses. We investigate whether their ability to select correct answers translates into reliable response verification. Across mathematics, reading comprehension, and symbolic reasoning tasks, we compare model performance in selecting correct answers from multiple-choice options with judging candidate responses to the same questions. We find that decision models frequently accept incorrect responses, even on questions they answer correctly in a multiple-choice setting. On a subset of 97 questions answered correctly by all six closed-model settings, Jev rejects only 63.4% of incorrect responses, compared with 93.7% for gpt-6-luna with reasoning enabled. Across all judging items, Jev achieves balanced accuracy comparable to gpt-6-luna without reasoning. Through ablations, we show that rewording the judging 
    
[^231]: 基于学习接触的人形机器人沙地行走的可扩展仿真

    Scalable Simulation of Humanoid Walking on Sand with Learned Contact

    [https://arxiv.org/abs/2612.12146](https://arxiv.org/abs/2612.12146)

    提出NeSC（Neural Sand Contact），一种与刚体模拟器耦合的学习式沙地接触代理模型，仅通过MPM接触数据训练即可高效预测足-沙接触力，在避免昂贵的粒子模拟的同时将力预测误差几乎减半，实现了人形机器人沙地行走策略的可扩展训练。

    

    在人形机器人沙地行走策略的训练中，需要预测松软地形如何改变足部接触力。物质点法（MPM）能够准确解析这种交互作用，但粒子模拟使得策略训练成本高昂。我们测试了在训练过程中是否可以用变形的局部沙面、入侵体的几何形状及其近期运动来替代显式粒子。我们提出了Neural Sand Contact（NeSC），一种与刚体模拟器耦合的学习式接触代理模型。NeSC仅在脚本化的MPM接触数据上训练，它会更新地形高程图，针对足部的每个表面单元预测沙子在给定运动方向上所能承受的最大力，并在这些限制范围内施加最能降低足部动能的接触力和力矩（最大耗散原理）。在具有规定身体运动的保留MPM接触测试集上，相对于阻力模型，NeSC将力预测误差几乎减半。

    arXiv:2612.12146v1 Announce Type: cross  Abstract: Training humanoid walking policies on sand requires predicting how yielding terrain changes foot contact forces. The material point method (MPM) resolves this interaction accurately, but simulating particles makes policy training expensive. We test whether explicit particles can be replaced during training by the deforming local sand surface, the geometry of the intruding body, and its recent motion. We introduce Neural Sand Contact (NeSC), a learned contact surrogate coupled to a rigid-body simulator. Trained only on scripted MPM contacts, NeSC updates a terrain elevation map, predicts for each surface element of the foot the maximum force the sand can resist in a given direction of motion, and applies the contact force and torque within these limits that most reduce the foot's kinetic energy (maximum dissipation). On held-out MPM contacts with prescribed body motions, NeSC nearly halves force prediction error relative to resistive fo
    
[^232]: 让代码度量，让大语言模型解释：使用 TraceAssist 回答内核跟踪问题

    Let Code Measure, Let the LLM Explain: Answering Kernel Trace Questions with TraceAssist

    [https://arxiv.org/abs/2612.12143](https://arxiv.org/abs/2612.12143)

    TraceAssist 让代码从完整内核跟踪中计算量化结果，LLM 仅在代码校验下负责解释和打开证据视图，从而在 Trace Compass 中可靠回答内核跟踪诊断问题，避免模型因跟踪数据过大而产生的误报。

    

    Ciena 公司的工程师需要从 Linux 内核跟踪中诊断运行缓慢或卡住的程序。阅读跟踪数据需要专业知识，而且跟踪数据过于庞大和交错，大语言模型（LLM）无法直接阅读：只看到部分跟踪内容的模型要么拒绝回答，要么报告实际不存在的问题，而误报会浪费工程师数小时的时间。我们提出了 TraceAssist，这是嵌入在 Trace Compass 中的一个助手，其设计理念是“代码负责度量，LLM 负责解释”。分析器从完整的跟踪数据中计算出量化结果；LLM 只做出由代码校验的小型决策，仅根据这些结果撰写答案，并打开 Trace Compass 中展示证据的视图。为了同时度量误报和正确回答情况，我们构建了 TraceSymptoms 基准，它包含九个故障切换程序，其 56 条跟踪记录带有由程序自身生成的标准答案，并针对存在和不存在每种症状的跟踪分别提出问题。TraceAssist 的判定达到了平衡准确率……（注：摘要原文在此处被截断）

    arXiv:2612.12143v1 Announce Type: cross  Abstract: Engineers at Ciena diagnose slow and stuck programs from Linux kernel traces. Reading a trace takes expertise, and a trace is far too large and too interleaved for a large language model (LLM) to read: a model that sees only part of it declines to answer or reports a problem that is not there, and a false alarm costs an engineer hours. We present TraceAssist, an assistant inside Trace Compass in which code measures and the LLM explains. Analyzers compute measured findings from the whole trace; the LLM makes only small decisions that code checks, writes the answer from the findings alone, and opens the Trace Compass views that show the evidence. To measure false alarms as well as answers, we built TraceSymptoms, a benchmark of nine fault-switch programs whose 56 traces come with answer keys written by the programs themselves, and whose questions are asked of traces with and without each symptom. TraceAssist's verdicts reach a balanced a
    
[^233]: Cekura Bench：在线索锚定扰动下对实时语音智能体进行基准测试

    Cekura Bench: Benchmarking Realtime Voice Agents Under Cue-Anchored Perturbations

    [https://arxiv.org/abs/2612.12131](https://arxiv.org/abs/2612.12131)

    该论文提出 Cekura Bench 基准，将打断、沉默等扰动锚定在来电脚本的具体台词上以确保各系统在对话同一位置受扰，并结合重复实时通话与对工具写入参数的精确评分，在 82 个真实场景中对实时语音智能体进行更严格、更可靠的评测。

    

    语音智能体基准测试如今已能够重复试验并检查工具调用，但很少有基准能够同时结合重复的实时通话、对智能体写入值的精确检查、以及在各被测系统间一致放置的扰动。在生产级电话线路上，一个五次通话中只有四次能完成的模型是不可用的，而且它通过工具写入的值与其所说的话同样重要。Cekura Bench 在两个工作流中涵盖了 82 个场景：诊所预约调度和一个合规性要求严格的 Medicare（联邦医疗保险）受理热线。每个场景都是一次与智能体进行的多轮实时音频通话，智能体的工具连接到模拟后端，因此其传递的参数可以被精确评分。打断、沉默和噪声被附加到来电者条件脚本的特定台词行上，而非绑定到时间点，因此对于每个被测系统，给定事件都会在对话的相同位置被触发。对录音和转写文本的审计发现，脚本设定的打断、沉默或咳嗽在 468 次通话中的 460 次中如期执行。一个场景只有在……（原文截断）

    arXiv:2612.12131v1 Announce Type: cross  Abstract: Voice-agent benchmarks now repeat trials and check tool calls, but few combine repeated live calls, exact checks of the values an agent writes, and perturbations placed consistently across systems. On a production phone line a model that completes a call four times in five is not usable, and the values it writes through its tools matter as much as what it says. Cekura Bench covers 82 scenarios in two workflows, clinic scheduling and a compliance-heavy Medicare intake line. Each is a live multi-turn audio call against an agent whose tools are mock backends, so the arguments it passes are graded exactly. Interruptions, silences and noise are attached to lines of the caller's conditional script rather than to times, so a given event is scheduled at the same point in the dialogue for every system. An audit of recordings and transcripts found the scripted interruption, silence or cough executed in 460 of 468 calls. A scenario counts only wh
    
[^234]: MedGemma 2 的医学能力提升有多稳健？一项针对其自身基座模型的独立、数据污染感知审计

    How robust are MedGemma 2's medical gains? An independent, contamination-aware audit against its own base model

    [https://arxiv.org/abs/2612.12130](https://arxiv.org/abs/2612.12130)

    本文对 MedGemma 2 相对其基座模型 Gemma 4 的医学能力提升进行了预先设定假设、考虑数据污染的独立审计，复现了 MedQA 上 +8.3 个百分点的增益，并发现该增益在被列为训练数据的数据集上并未更大，而是在 MedXpertQA 上最为显著。

    

    MedGemma 2 是 Gemma 4 经过医学领域后训练的版本，其架构保持不变。其开发者报告称其在 MedQA 上相比 Gemma 4 有 8.3 个百分点的提升，且其模型卡中将 MedQA、MedMCQA 和 PubMedQA 列为训练数据。我们对 MedGemma 2 与其自身基座模型（两者共享相同的架构、分词器和聊天模板）进行了独立审计，并在主要实验之前预先设定了假设。我们在六个多项选择基准上测试了 4B 模型，其中三个在模型卡的训练数据列表中被提及，三个未被提及，并在开启与关闭思考模式、以及模型卡采样设置和贪心解码条件下进行测试。我们通过保持答案不变的扰动、似然与选项补全探针，以及一个将 MedQA 测试集一半注入 Gemma 4 进行污染的阳性对照实验来评估数据污染。MedQA 的提升得到了复现（84.0% vs 75.6%，+8.3 个百分点，95% CI 6.0 至 10.7）。该提升在被列为训练数据的数据集上并未更大，而在 MedXpertQA 上最大（……原文摘要在此处截断）。

    arXiv:2612.12130v1 Announce Type: cross  Abstract: MedGemma 2 is a medically post-trained version of Gemma 4 with an unchanged architecture. Its developer reports an 8.3-point MedQA gain over Gemma 4, and its model card names MedQA, MedMCQA and PubMedQA among its training data. We audited MedGemma 2 against its own base model, which shares its architecture, tokenizer and chat template, with hypotheses specified before the main experiments. We tested the 4B models on six multiple-choice benchmarks, three named in the card's training-data list and three not, with thinking on and off, under the card's sampling settings and greedy decoding. We assessed contamination with answer-preserving perturbations, likelihood and option-completion probes, and a positive control in which we contaminated Gemma 4 with half of the MedQA test set. The MedQA gain replicated (84.0% vs 75.6%, +8.3 points, 95% CI 6.0 to 10.7). It was not larger on datasets named as training data and was largest on MedXpertQA (
    
[^235]: MIT AI系统数据集：环境、计算与工作负载轨迹

    The MIT AI Systems Dataset: Environmental, Compute, and Workload Traces

    [https://arxiv.org/abs/2612.12118](https://arxiv.org/abs/2612.12118)

    该论文发布了在超级计算设施中历时数月采集的AI系统环境、计算与工作负载开放数据集，涵盖软件探针、硬件读数及冷却供电设施的时间序列数据，并经过时间对齐与过滤处理，为AI系统效率研究提供了独特的数据资源。

    

    提高AI系统的效率是一项关键需求，这一需求由相关投资规模的不断增长所驱动。详细记录AI系统运行情况的开放数据集能够推动AI系统效率领域的重大创新。为实现这一目标，我们展示了一个来自某超级计算设施为期数月数据采集活动的环境、计算与工作负载数据集。数据来源既包括系统级软件探针，也包括通过内核驱动程序获取的硬件读数。我们还提供了负责空气冷却和电力输送的设施管理单元的时间序列数据。该数据集提供多种访问方式和采样率，所提供的时间序列集合在整个采集期间经过了精心整理，并进行了适当的交叉相关、同步和过滤处理，以实现精确的时间对齐和相关读数的可用性。这为深入了解AI系统运行的细节提供了独特的机会。

    arXiv:2612.12118v1 Announce Type: new  Abstract: Improving AI systems efficiency is a critical need driven by the increasing scale of these investments. Open data sets detailing the operations of AI systems can enable significant innovations in AI system efficiency. To serve this goal, we present an environmental, compute, and workload dataset from a multi-month data collection campaign in a supercomputing facility. The data sources included both system-level software probes and hardware readouts through kernel drivers. We also provide the time series from the facility management units responsible for air cooling and power delivery. The dataset boasts a variety of access methods and sampling rates, and the provided collection of time series was curated over the entire collection period and have been appropriately cross-correlated, synchronized and filtered for accurate temporal alignment and availability of relevant readings. This provides a unique opportunity to look into the details 
    
[^236]: 共享智能体记忆中的写路径调和泄漏

    A Write-Path Reconciliation Leak in Shared Agent Memory

    [https://arxiv.org/abs/2612.12108](https://arxiv.org/abs/2612.12108)

    该论文揭示了共享智能体记忆系统中一个未被读侧隔离覆盖的写路径安全漏洞：攻击者通过故意错误猜测写入，可诱使提取器 LLM 在无权限检查的情况下检索受害者记忆并将其真实值回显到攻击者自己的记录中，从而跨用户窃取隐私信息。

    

    现代智能体框架允许模型维护自己的记忆：在每次写入时，由一个提取器大语言模型将新消息与检索到的记忆进行调和。我们证明这条写路径是一个读侧隔离无法覆盖的访问控制边界。我们将 Mem0 2.2.1 配置为单一共享池并带有按用户的读门控（我们的构造方式：如同其文档中记载的共享命名空间模式那样，我们省略了 Mem0 原生的按用户 id）。这样一个仅写入并读取自己记录的共租户便能够恢复其他用户的私密值：对受害者的一次错误猜测写入会使提取器在没有读权限检查的情况下检索到受害者的记录，并将其真实值反映到攻击者拥有的记录中。在真实的库上，只要受害者存储的记忆中包含其名字，这一情况在 252/270 次错误猜测写入中发生（30/30 个目标均中）。提取器是否会叙述检索到的值取决于模型本身，而非其供应商：在真实的库上，Claude Haiku 和一个 c……（摘要在此处截断）

    arXiv:2612.12108v1 Announce Type: new  Abstract: Modern agent frameworks let the model maintain its own memory: on each write, an extractor LLM reconciles the new message against retrieved memories. We show that this write path is an access-control boundary that read-side isolation does not cover. We configure Mem0 2.2.1 as one shared pool with per-user read gating (our construction: we omit Mem0's native per-user id, as its documented shared-namespace mode does). A co-tenant who only writes and reads its own records can then recover other users' private values: a wrong guess about a victim makes the extractor retrieve the victim's record without a read-permission check and reflect its true value into a record the attacker owns. On the real library this happens in $252/270$ wrong-guess writes ($30/30$ targets), provided the victim's stored memory names them. Whether the extractor narrates the retrieved value depends on the model, not its vendor: on the real library Claude Haiku and a c
    
[^237]: ORDO：用于无标签手术阶段识别的顺序约束参考记忆

    ORDO: Order-Constrained Reference Memories for Label-Free Surgical Phase Recognition

    [https://arxiv.org/abs/2612.12085](https://arxiv.org/abs/2612.12085)

    ORDO 利用手术流程的既定阶段顺序，将无标签的历史手术录像转化为顺序约束的参考记忆，在无需任何标注、训练或适配的情况下实现了无标签手术阶段识别的新最先进水平。

    

    手术阶段识别依赖于密集标注。手术视觉-语言模型能够以零样本方式识别手术阶段，但其对每个视频片段的预测存在噪声：SurgCLIP-β 作为最强的公开手术模型，在 Cholec80 数据集上仅达到 39.8 的 macro-F1。我们证明，一旦将每个视频作为一个整体与手术流程的既定顺序对齐，这些带噪声的分数就可以成为可靠的标签。基于这一观察，我们提出了 ORDO，它将过去手术的无标签录像转化为顺序约束的参考记忆。ORDO 通过动态规划将每个录像与阶段顺序对齐，根据这些标签所定义的视觉原型对其进行精炼，并记录其隐含的阶段持续时间；新视频则通过与原型进行比对来评分，并由显式持续时间解码器进行分段，全程无需标注、无需训练，也无需对被评估视频进行适应。ORDO 在 Cholec80 上为无标签手术阶段识别设立了新的最先进水平。

    arXiv:2612.12085v1 Announce Type: cross  Abstract: Surgical phase recognition depends on dense annotation. Surgical vision--language models recognise phases zero-shot, but their per-clip predictions are noisy: SurgCLIP-$\beta$, the strongest public surgical model, reaches only 39.8 macro-F1 on Cholec80. We show that these noisy scores become reliable labels once each video is aligned as a whole to the documented order of the procedure. We build on this observation to propose ORDO, which turns unlabelled recordings of past operations into an order-constrained reference memory. ORDO aligns each recording to the phase order by dynamic programming, refines the labels against the visual prototypes they define, and records the phase durations they imply; new videos are scored against the prototypes and segmented by an explicit-duration decoder, with no annotation, no training and no adaptation to the evaluated videos. ORDO sets a new state of the art for label-free phase recognition on Chole
    
[^238]: 面向IEC 61850数字化变电站的真实网络安全评估：一个基准数据集

    Toward Realistic Cybersecurity Evaluation in IEC 61850 Digital Substations: A Benchmark Dataset

    [https://arxiv.org/abs/2612.12073](https://arxiv.org/abs/2612.12073)

    本文构建了一个包含多厂商工业级设备、覆盖过程层/间隔层/站控层的实验室规模IEC 61850数字化变电站测试平台，并据此生成了真实且可公开复现的网络安全评估基准数据集，填补了该领域高质量数据集匮乏的空白。

    

    基于IEC 61850的数字化变电站的日益普及，提升了现代电力系统的互操作性、自动化水平和运行效率。然而，通信网络与智能电子设备的广泛集成也扩大了关键电力基础设施的网络攻击面。尽管入侵检测和信息物理安全研究取得了显著进展，但真实且可公开复现的数据集仍然匮乏，这阻碍了有效网络安全解决方案的开发与评估。本文提出了一个基准数据集，该数据集由实验室规模的IEC 61850数字化变电站测试平台生成，该平台涵盖了过程层、间隔层和站控层的工业级设备。测试平台包含多厂商智能电子设备、过程层采样值通信、基于GOOSE的保护协同以及基于MMS的监控控制（注：原摘要在此处被截断）。

    arXiv:2612.12073v1 Announce Type: cross  Abstract: The increasing adoption of IEC 61850-based digital substations has improved interoperability, automation, and operational efficiency in modern power systems. However, the extensive integration of communication networks and intelligent electronic devices has also expanded the cyberattack surface of critical power infrastructure. Despite significant advances in intrusion detection and cyber-physical security research, the availability of realistic and publicly reproducible datasets remains limited, hindering the development and evaluation of effective cybersecurity solutions. This paper presents a benchmark dataset generated from a laboratory-scale IEC 61850 digital substation testbed that incorporates industry-grade devices across process, bay, and station levels. The testbed includes multi-vendor intelligent electronic devices, process-level sampled value communications, GOOSE-based protection coordination, and MMS-based supervisory co
    
[^239]: 超越梅尔频谱图：作为无对齐流匹配TTS声学目标的连续编解码器潜在表示

    Beyond Mel-Spectrograms: Continuous Codec Latents as Acoustic Targets for Alignment-Free Flow-Matching TTS

    [https://arxiv.org/abs/2612.12071](https://arxiv.org/abs/2612.12071)

    本文提出用连续神经编解码器潜在表示（AudioDec）替代传统梅尔频谱图作为无对齐流匹配TTS的声学目标，在合成质量、感知自然度和训练收敛速度上均取得显著提升。

    

    梅尔频谱图被广泛用作无对齐流匹配文本转语音（TTS）的声学目标。我们探索连续神经编解码器潜在表示作为替代方案，展示了在AudioDec上合成质量和训练收敛速度方面的改进。在A-DMA框架内，我们将梅尔频谱图目标替换为连续的AudioDec潜在表示，并通过冻结的编解码器解码器重建语音。在LibriSpeech-PC test-clean数据集上，基于AudioDec的系统实现了1.74%的词错误率和4.16的UTMOS，相比之下基于梅尔频谱的基线分别为2.24%和4.05。一项有23位听者参与的研究进一步支持了感知语音质量的提升，MOS从3.90提高到4.14。在所采用的基于帧的批处理配置下，该系统在大约18万次更新而非40万次更新时就达到了基线的最终词错误率。在可懂度和预测质量方面的改进也延伸到嘈杂和带宽退化的参考条件下。

    arXiv:2612.12071v1 Announce Type: cross  Abstract: Mel-spectrograms are widely used as acoustic targets for alignment-free flow-matching text-to-speech (TTS). We explore continuous neural codec latents as an alternative, demonstrating improvements in synthesis quality and training convergence with AudioDec. Within A-DMA, we replace mel-spectrogram targets with continuous AudioDec latents and reconstruct speech through a frozen codec decoder. On LibriSpeech-PC test-clean, the AudioDec-based system achieves 1.74% word error rate and 4.16 UTMOS, compared with 2.24% and 4.05 for the mel-based baseline. A 23-listener study further supports improved perceived speech quality, with MOS increasing from 3.90 to 4.14. Under the adopted frame-based batching configuration, the system reaches the baseline's final word error rate in approximately 180k rather than 400k updates. Improvements in intelligibility and predicted quality also extend to noisy and bandwidth-degraded reference conditions. Recon
    
[^240]: DeciderGraph：利用决策模型与程序图高效执行多步骤智能体任务

    DeciderGraph: Efficient Execution of Multi-step Agentic Tasks with Decision Models and Procedural Graphs

    [https://arxiv.org/abs/2612.12067](https://arxiv.org/abs/2612.12067)

    DeciderGraph框架让小型决策模型充当分类器来执行程序图，在强制执行程序步骤的同时，将每个正确答案的推理成本相比生成式LLM基线降低了9至170倍。

    

    许多企业工作流程会大规模应用相同的程序，并且在程序的每个节点处，都需要决定接下来遵循哪条路径。大语言模型（LLM）智能体在每一步都会生成文本，这可能成本高昂，而近期一些为模型提供程序化指导的方法会进一步增加成本。此外，这种基于指导的方法并不能确保程序步骤得到强制执行。我们提出了DeciderGraph，一个使用小型决策模型来执行给定程序图的框架。该程序图确定允许执行哪些操作，而模型则充当分类器，从为每个问题指定的选项中进行选择。在两个基准测试中，生成式LLM基线在每个正确答案上的推理成本是采用90亿参数Elephant-1模型的DeciderGraph的9至170倍。此外，我们还证明，根据工作流程的不同，对决策模型进行LoRA适配或选择性地升级到推理（模型）……（摘要截断）

    arXiv:2612.12067v1 Announce Type: new  Abstract: Many enterprise workflows apply the same procedure at scale, and at each juncture within a procedure, decisions are made about which path to follow. Large language model (LLM) agents generate text at every step, which can be costly, and recent methods that provide procedural guidance to the model increase cost further. Moreover, this guidance-based approach does not ensure that procedural steps are enforced. We introduce DeciderGraph, a framework which executes a given procedural graph with a small decision model. The graph determines which actions are permitted, and the model acts as a classifier, choosing from the options specified for each question. Across two benchmarks, generative LLM baselines incur 9--170 times the inference cost per correct answer of DeciderGraph with the 9B-parameter Elephant-1. Additionally, we demonstrate that, depending on the workflow, LoRA adaptation of the decision model or selective escalation to a reason
    
[^241]: 完全机载：嵌入式硬件上的实时多模态VLA导航

    Fully On-Board: Real-Time Multimodal VLA Navigation on Embedded Hardware

    [https://arxiv.org/abs/2612.12066](https://arxiv.org/abs/2612.12066)

    该论文提出一套完整部署方法，将基于 Gemma-4 的导航 VLA 模型 GemNav 通过单次前向离散读出、按组件分配精度的 TensorRT 导出和行为验证门控，完全部署到 NVIDIA Jetson Thor/Orin 嵌入式硬件上，实现 261 毫秒级实时控制，且行为与原 PyTorch 模型保持一致。

    

    视觉-语言-动作（VLA）模型将基础模型级别的感知能力引入机器人导航，但这些模型通常是在离机（off-board）方式下进行评估的，而实际现场中的机器人必须在嵌入式计算机上运行其策略。我们提出了一种部署方法，将基于 Gemma-4 的导航 VLA 模型 GemNav 完全部署到 NVIDIA Jetson Thor 和 Orin 上：单次前向离散读出机制消除了自回归动作解码循环；通过图手术为每个组件分配精度的强类型 TensorRT 导出；以及行为验证门控。部署后的引擎在 Thor 上运行一个控制周期仅需 261 毫秒，在 Orin 上为 398 毫秒，在每个目标模态下与 PyTorch 参考实现的偏差保持在厘米级，并复现了其避障行为；而在使用相同检查点的情况下，自回归路径需要 962 毫秒。对剩余部署手段的实证研究发现，在该硬件上，整数量化以延迟为代价换取内存节省（摘要在此处截断）。

    arXiv:2612.12066v1 Announce Type: cross  Abstract: Vision-language-action (VLA) models bring foundation-model perception to robot navigation, but they are commonly evaluated with the model off-board, while a robot in the field must run its policy on an embedded computer. We propose a deployment method that brings GemNav, a Gemma-4-based navigation VLA, fully on-board NVIDIA Jetson Thor and Orin: a single-forward discrete readout that removes the autoregressive action-decoding loop, a strongly-typed TensorRT export with precision assigned per component by graph surgery, and behavioral validation gates. The deployed engines run one control tick in 261 ms on Thor and 398 ms on Orin, track the PyTorch reference to within centimeters per goal modality, and reproduce its obstacle-avoidance behavior; with the same checkpoint, the autoregressive path takes 962 ms. An empirical study of the remaining deployment levers finds that on this hardware integer quantization buys memory at the cost of l
    
[^242]: RoboCommons：面向通用机器人策略的开放、持续演进的评估

    RoboCommons: Open, Evolving Evaluation for Generalist Robot Policies

    [https://arxiv.org/abs/2612.12064](https://arxiv.org/abs/2612.12064)

    RoboCommons是一个语言驱动、多框架的开放式机器人策略评估工具，能将用户指定的评估需求自动转化为经过验证的可执行任务，并通过共享任务仓库实现评估覆盖范围的持续扩展。

    

    通用机器人操作策略的能力正在不断提升，然而对其的评估在很大程度上仍局限于基准设计时所预期的任务。我们提出了RoboCommons，这是一个语言驱动、多框架的开放式评估工具，使用户能够指定他们希望评估的行为，并将这些请求转化为现有操作框架中经过验证的、可执行的任务。生成的任务会累积在一个共享的、可搜索的任务仓库中，使研究人员能够构建有针对性的评估并持续扩展评估覆盖范围。在三个操作框架和超过300个生成任务的实验中，我们展示了任务仓库的增长能够提升在语言、视觉观察和运动方面所测量的任务多样性。我们的自动化验证器在人工裁定下，对已接受任务的正确率达到98.5%，同时保留了93.6%的有效任务。一项有26名参与者参加的用户研究证明了系

    arXiv:2612.12064v1 Announce Type: cross  Abstract: Generalist robotic manipulation policies are expanding in capability, yet their evaluation remains largely confined to tasks anticipated at benchmark design time. We introduce RoboCommons, a language-driven, multi-framework harness for open-ended evaluation that enables users to specify behaviors they wish to evaluate and translates these requests into verified, executable tasks within existing manipulation frameworks. Generated tasks accumulate in a shared, searchable repository, enabling researchers to construct targeted evaluations and continually expand evaluation coverage. Across three manipulation frameworks and more than 300 generated tasks, we show that repository growth increases measured task diversity across language, visual observations, and motion. Our automated verifier achieves 98.5% correctness among accepted tasks under human adjudication while retaining 93.6% of valid tasks. A 26-participant user study demonstrates si
    
[^243]: 面向天文基础模型的神经编解码器中谱线特征的忠实重建

    Faithful Reconstruction of Spectral Line Features in Neural Codecs for Astronomical Foundation Models

    [https://arxiv.org/abs/2612.12055](https://arxiv.org/abs/2612.12055)

    该论文发现卷积光谱自编码器中的量化会损害窄发射线的重建，并提出结合逆方差加权高斯似然与无监督峰值损失、有监督谱线损失两种谱线针对性损失项的训练方法，显著提升了天文光谱发射线的重建质量。

    

    将天文光谱压缩为紧凑潜在表示的自编码器是多模态基础模型的关键构建模块。然而，标准的重建目标往往会平滑掉携带了大部分底层物理信息的窄发射线。在本研究中，我们证明了最先进的卷积光谱自编码器中的量化会恶化发射线的重建效果。我们提出了使用尊重流量噪声和掩码的逆方差加权高斯似然进行训练的架构，并增加了两个针对谱线的损失项——无监督的峰值损失和有监督的谱线损失——它们显式地惩罚发射线处的误差。基于斯隆数字巡天（SDSS）光谱，我们评估了该方法在发射线重建和下游星系性质预测方面的表现。我们证明了该方法在谱线重建中以更少的训练步骤显著提升了性能。

    arXiv:2612.12055v1 Announce Type: new  Abstract: Autoencoders that compress astronomical spectra into compact latent tokens are a key building block for multimodal foundation models. Still, standard reconstruction objectives tend to smooth over the narrow emission lines that carry most of the information about the underlying physics. In this study, we show that quantization in state-of-the-art convolutional spectrum autoencoders worsens emission line reconstruction. We propose architectures trained with an inverse-variance-weighted Gaussian likelihood that respects flux noise and masks, augmented with two line-targeting terms --- an unsupervised peak and a supervised line loss---that explicitly penalize errors at emission lines. Using Sloan Digital Sky Survey (SDSS) spectra, we evaluate our approach for emission-line reconstruction and downstream galaxy property prediction. We demonstrate that our approach significantly improves performance with fewer training steps in line reconstruct
    
[^244]: HybridSR：高效引导基于搜索的符号回归

    HybridSR: Efficiently Guiding Search-based Symbolic Regression

    [https://arxiv.org/abs/2612.12051](https://arxiv.org/abs/2612.12051)

    HybridSR通过将候选方程搜索与搜索编排解耦，集成六种互补搜索策略并借助自适应LLM编排器动态调度，实现了高效引导的基于搜索的符号回归。

    

    符号回归旨在从数据中发现数学方程。尽管存在众多搜索策略，但没有一种策略能在所有任务上都表现最优。以往结合多种策略的尝试依赖于僵化的、静态配置的流水线。相反，近期基于大语言模型（LLM）的方法主要是直接生成方程，这种方式计算开销大，且存在召回记忆中的公式而非从数据中真正发现公式的风险。我们提出了HybridSR，一个将候选方程搜索与搜索编排解耦的框架。HybridSR集成了六种互补的搜索策略（其中两种由本工作提出），并通过共享的方程存档将它们耦合在一起。它可以部署为静态组合、流水线，或在自适应LLM编排器的控制下运行。该编排器动态决定运行哪种搜索策略、运行多长时间，以及从哪些候选方程开始搜索。由于繁重的搜索工作由搜索策略承担，编排过程得以保持轻量。

    arXiv:2612.12051v1 Announce Type: new  Abstract: Symbolic regression aims to discover mathematical equations from data. While numerous search strategies exist, none is best on every task. Prior attempts to combine strategies rely on rigid, statically configured pipelines. Conversely, recent LLM approaches predominantly generate equations directly. This is computationally expensive and risks recalling memorized formulas rather than discovering them from data. We present HybridSR, a framework that decouples candidate equation search from search orchestration. HybridSR integrates six complementary search strategies, two of them introduced in this work, coupled through a shared archive of equations. It can be deployed as static portfolios, pipelines, or under an adaptive LLM orchestrator. The orchestrator dynamically decides which strategy to run, for what duration, and from which candidate equations to start. Because the search strategies handle the heavy lifting, orchestration remains li
    
[^245]: 从聊天机器人到交通控制器：大型语言模型在交通系统管理与运营中的演进

    From Chatbots to Traffic Controllers: The Evolution of Large Language Models in Transportation Systems Management and Operations

    [https://arxiv.org/abs/2612.12036](https://arxiv.org/abs/2612.12036)

    该综述将交通领域大语言模型按运营耦合深度划分为聊天机器人、预测器和控制器三种角色，论证各角色需遵循不同的安全准则与验证方法，并将研究视角从自动驾驶汽车重新聚焦于基础设施运营者。

    

    大型语言模型正沿着一条从面向人类的界面走向运营决策支持的轨迹进入交通领域——这一转变在每一步都改变了安全性、延迟和治理方面的要求。本叙述性综述刻意将交通领域大语言模型的讨论重心，从自动驾驶汽车研究议程转移到基础设施运营者的视角：即交通管理工作流、信号运营、事件管理和高速公路运营等公共部门问责制和故障安全默认机制——而非车辆感知或控制——构成关键约束的领域。我们提出了一个三角色分类法——聊天机器人、预测器和控制器——按运营耦合深度而非任务领域进行组织，并论证每种角色都受各自不同的安全准则（分别为认知安全、校准安全和运营安全）约束，需要采用不同的验证方法。在回顾的66项（研究中）……（原文摘要至此截断）

    arXiv:2612.12036v1 Announce Type: new  Abstract: Large language models are entering transportation along a trajectory from human-facing interfaces toward operational decision support - a shift that changes the safety, latency, and governance requirements at each step. This narrative review deliberately re-centers the LLM-in-transportation conversation from the autonomous-vehicle research agenda onto the infrastructure-operator perspective: traffic-management workflows, signal operations, incident management, and freeway operations where public-sector accountability and fail-safe defaults - not vehicle perception or control - are the binding constraints.   We propose a three-role taxonomy - Chatbot, Predictor, and Controller - organized by depth of operational coupling rather than by task domain, and argue that each role is governed by a distinct safety doctrine (epistemic, calibration, and operational safety, respectively) requiring different verification approaches. Across 66 reviewed
    
[^246]: 面向CPU上LLM服务的KV缓存重构

    Rearchitecting the KV Cache for On-CPU LLM Serving

    [https://arxiv.org/abs/2612.12029](https://arxiv.org/abs/2612.12029)

    TileKV针对CPU矩阵引擎架构重新设计了KV缓存，通过让注意力计算共享前缀读取、以INT8格式存储KV供矩阵引擎直接运算，并基于预测读取时间来构建解码步骤，从而显著降低缓存KV的读取时间并满足TPOT服务等级目标。

    

    我们提出了TileKV，一种用于在具有矩阵引擎的CPU上进行LLM服务时前缀缓存的新型KV缓存。与现有的面向GPU的KV缓存不同，TileKV不仅关注缓存KV的大小，还关注读取缓存KV的时间，因为CPU读取缓存KV的速度远低于GPU。在这类CPU上，1）命中请求的代价很高，因为现有的注意力内核会多次读取其缓存前缀；2）量化的KV格式并不总是更快，因为每次读取都需要进行类型转换。具体而言，TileKV首先确保命中请求的注意力计算共享对缓存前缀的每次读取，使请求只需读取前缀少数几次。其次，为了减少读取的字节数，TileKV将缓存KV存储为INT8类型，矩阵引擎可以直接对其进行乘法运算而无需类型转换。最后，TileKV基于预测的缓存KV读取时间来构建每一步，以使解码请求保持在TPOT SLO范围内。（注：原文摘要在此处截断）

    arXiv:2612.12029v1 Announce Type: cross  Abstract: We present TileKV, a new KV cache for prefix caching in LLM serving on CPUs with matrix engines. Unlike existing KV caches for GPUs, TileKV targets the time of reading cached KV, not only its size, because CPUs read cached KV at a far lower rate than GPUs. On such CPUs, 1) a hit request is expensive because existing attention kernels read its cached prefix many times, and 2) a quantized KV format is not always faster because of type conversion at every read. Specifically, TileKV first ensures that the attention computations of a hit request share each read of its cached prefix, so that the request reads the prefix only a few times. Second, to reduce the number of bytes to read, TileKV stores cached KV as INT8, a type that the matrix engine can multiply directly without type conversion. Lastly, TileKV forms each step based on the predicted time of reading cached KV, to keep decode requests within their TPOT SLO. We implement TileKV in v
    
[^247]: 基于观测日志行动：离线强化学习智能体无法仅凭日志识别其动作产生的因果效应

    Acting on an Observational Log: Offline Reinforcement Learning Agents Cannot Identify What Their Actions Cause from the Log Alone

    [https://arxiv.org/abs/2612.12016](https://arxiv.org/abs/2612.12016)

    该论文证明离线强化学习智能体仅凭观测日志无法识别其动作的因果效应，因为相同的观测核可能对应截然不同的干预规律。

    

    当智能体行动时，我们通常认为它是在对世界施加影响，而非仅仅观察世界。强化学习继承了这种表述方式，习惯性地将转移核 \(P(s‘\mid s,a)\) 解读为对动作所产生效果的描述。当这种解读作为模型的一部分被明确规定时，它是无害的；但当它从数据中推断而来时，就变成了一个实质性论断。离线智能体在学习过程中从不进行干预，在大样本极限下，其日志的单步内容是一个观测核 \(P_{\mathrm{obs}}(s’,a\mid s)\)；我们探究该观测核能否确定干预规律 \(P(s‘\mid \doop(a),s)\)。我们首先给出两个有限因果图模型，它们诱导出相同的观测核，但在干预下却表现不同：在一个模型中，被记录的动作导致下一个状态；在另一个模型中，一个潜在变量同时驱动二者，而动作本身不起任何作用。随后我们证明同样的歧义也会出现（原文摘要在此处截断）。

    arXiv:2612.12016v1 Announce Type: new  Abstract: When an agent acts, we normally take it to be doing something to the world rather than observing it. Reinforcement learning inherits this way of speaking and routinely reads the transition kernel \(P(s'\mid s,a)\) as a description of what the action produces. This reading is harmless when it is stipulated as part of the model, but it becomes a substantive claim when it is inferred from data. An offline agent never intervenes while it learns, and in the large-sample limit the one-step content of its log is an observational kernel \(P_{\mathrm{obs}}(s',a\mid s)\); we ask whether this kernel determines the interventional law \(P(s'\mid \doop(a),s)\). We first give two finite causal graphical models that induce the same observational kernel but disagree under intervention: in one the logged action causes the next state; in the other a latent variable drives both, and the action does nothing. We then show that the same ambiguity arises for ev
    
[^248]: AI蜂群与民主：专家对威胁、对策与机遇的预测

    AI swarms and democracy: Expert forecasts of threats, countermeasures, and opportunities

    [https://arxiv.org/abs/2612.12012](https://arxiv.org/abs/2612.12012)

    该论文通过一项涵盖8个领域63位专家的德尔菲研究预测：跨平台协调运作的“AI蜂群”很可能在两年内侵蚀民主信息环境（尤其是虚假政治叙事的传播），但目前不存在既有效又可行的应对措施，其主要障碍是政治因素而非技术因素。

    

    由人工智能代理组成的协调网络——它们保持持久的身份、能够适应人类的反应并跨平台运作（即“AI蜂群”）——如今在技术上已经可行，但其对民主的影响尚不确定。本研究报告了一项德尔菲研究，来自八个领域的63位专家提出了关于威胁、对策和机遇的观点；其中47位专家对105条陈述进行了评级，44位专家对未达成共识的陈述进行了重新评级。专家们认为41项威胁中有29项可能在两年内发生，且威胁发生的可能性与其严重程度无关：虚假政治叙事被评为最可能发生的威胁，而操纵选举结果被认为最为严重但可能性最低。在39项对策中，没有任何一项被评为既有效又可行。被评为最有效的对策（如平台责任和个人身份证明）的可行性却较低，且主要障碍是政治因素而非技术因素。专家们预计AI蜂群将侵蚀信息环境，而不是直接决定选举结果，而缩小有效……

    arXiv:2612.12012v1 Announce Type: cross  Abstract: Coordinated networks of AI agents that maintain persistent identities, adapt to human responses, and operate across platforms ('AI swarms') are now feasible, yet their effect on democracy is uncertain. Here, we report a Delphi study in which 63 experts across eight fields proposed threats, countermeasures, and opportunities; 47 rated the 105 statements and 44 re-rated those without consensus. Experts rated 29 of 41 threats as likely within two years, with likelihood unrelated to severity: false political narratives were rated most likely, and swayed elections most severe but least likely. None of the 39 countermeasures was rated both effective and feasible. Those rated most effective, such as platform liability and proof of personhood, were rated low in feasibility, for political more than technical reasons. Experts expect AI swarms to erode the information environment rather than decide elections, and closing the gap between effective
    
[^249]: 层次化能力诊断：基于单张图像的无阈值多模态大语言模型诊断

    Hierarchical Capability Diagnosis: Threshold-Free Diagnosis of Multimodal LLMs from a Single Image

    [https://arxiv.org/abs/2612.12011](https://arxiv.org/abs/2612.12011)

    该论文提出层次化能力诊断（HCD）方法，仅凭一张无标注图像即可对所有奖励层级上多模态大语言模型的VQA能力进行无阈值诊断，并引入奖励积分Vendi分数（RIVS）来度量所发现能力的多样性。

    

    我们提出了层次化能力诊断（HCD），这是一种用于诊断多模态大语言模型（MLLM）视觉问答（VQA）能力的新型探索策略。给定一张图像和一个目标MLLM，在没有任何标注数据的情况下，研究者需要知道目标模型能够可靠回答哪些问题、偶尔能回答哪些问题、以及完全无法回答哪些问题。我们将该问题形式化为“能力-奖励发现”问题。它与失败发现不同——后者仅在单一固定截止阈值下搜索目标模型答错的问题——而是寻求每个奖励层级上的多样化能力，因此所得结论不依赖于所选阈值。为了度量这一目标，我们引入了奖励积分Vendi分数（RIVS），它对在奖励窗口内发现的问题所体现的能力多样性进行评分，并在整个奖励范围内进行积分。为了最大化RIVS，HCD构建一棵能力树，即问题所需的技能，例如计数或……（摘要在此处截断）

    arXiv:2612.12011v1 Announce Type: new  Abstract: We propose Hierarchical Capability Diagnosis (HCD), a novel exploration strategy for diagnosing the visual question answering (VQA) capabilities of multimodal large language models (MLLMs). Given an image and a target MLLM, and with no labeled data, practitioners need to know which questions a target model answers reliably, which only sometimes, and which never. We formalize this problem as capability--reward discovery. It differs from failure discovery, which searches for questions the target gets wrong at one fixed cutoff, by seeking diverse capabilities at every reward level, so the findings do not depend on a chosen threshold. To measure it, we introduce the Reward-Integrated Vendi Score (RIVS), which scores the diversity of the capabilities in the questions found within reward windows, integrated over the whole reward range. To maximize RIVS, HCD grows a tree of capabilities, i.e., the skills a question requires such as counting or 
    
[^250]: 一瞥即更新，一遍即决策：面向自动驾驶的实时视觉-语言-动作模型

    Glance to Update, One Pass to Decide: Real-Time Vision-Language-Action Models for Autonomous Driving

    [https://arxiv.org/abs/2612.12009](https://arxiv.org/abs/2612.12009)

    该论文提出GlanceDrive加速框架，通过Glance紧凑增量token更新机制、Look/Glance/Hold动态注视策略以及单次前向传播的决策短语评分，大幅降低自动驾驶VLA模型的推理延迟，使其能够实时部署。

    

    视觉-语言-动作（VLA）模型正成为自动驾驶领域一种有前景的范式，但其推理延迟给实时部署带来了重大挑战。造成这一开销的主要是两个操作：处理多相机视觉历史，以及逐个token地生成推理。为克服这些限制，我们提出了GlanceDrive，一个包含三个部分的自动驾驶VLA加速框架。第一，Glance（一瞥）使用一个小型编码器将自上次Look（细看）以来的变化总结为紧凑的增量token，VLA通过门控注意力机制将这些token与Look缓存的上下文一同读取。第二，Gaze Policy（注视策略）在Look（读取所有相机帧）、Glance（读取紧凑的视觉更新）和Hold（沿用当前计划）之间进行动态选择。第三，One-Pass Decide（一遍决策）在单次前向传播中对候选决策短语进行评分，并基于所选短语的缓存表示进行规划。我们还引入了一个实时AlpaSim协议，该协议……（原文摘要在此处截断）

    arXiv:2612.12009v1 Announce Type: cross  Abstract: Vision-language-action (VLA) models are emerging as a promising paradigm for autonomous driving, but their latency poses substantial challenges for real-time deployment. Two operations account for much of this cost: processing multi-camera visual histories and generating reasoning token by token. To overcome these limitations, we propose GlanceDrive, an acceleration framework for driving VLAs with three parts. First, Glance uses a small encoder to summarize changes since the last Look as compact delta tokens, which the VLA reads through gated attention alongside the Look's cached context. Second, a Gaze Policy dynamically selects Look (read all camera frames), Glance (read compact visual updates), or Hold (follow the current plan). Third, One-Pass Decide scores candidate decision phrases in a single forward pass and plans from the selected phrase's cached representation. We also introduce a real-time AlpaSim protocol that advances the 
    
[^251]: Laminar：利用组织嵌入场实现任意尺度的生物学查询

    Laminar: Querying Biology at Any Scale with Tissue Embedding Fields

    [https://arxiv.org/abs/2612.12003](https://arxiv.org/abs/2612.12003)

    提出组织嵌入场，在单个转录本层面编码组织上下文，使任意大小和形状的空间分析单元可在查询时灵活选择，并开发了能在数十亿转录本规模上高效运行的局部到全局编码器Laminar。

    

    生物学以嵌套的空间尺度组织，从分子到细胞再到多细胞邻域。基于成像的空间转录组学（iST）在单次实验中捕获所有这些尺度，可测量多达数十亿个转录本，每个转录本都带有其基因身份和亚微米级位置。现有的基础模型通常在学习之前将转录本聚合到预定义的单元中，这使得表示与这些单元的尺度绑定，并掩盖了单元内部的分子组织结构。我们提出了组织嵌入场，在每个测量的转录本处用一个单位向量编码局部和更广泛的组织上下文。任何大小或形状的区域都可以通过对其转录本的向量求和并归一化来表示。因此，组织只需编码一次，而分析的空间单元可在查询时灵活选择。为了在数十亿转录本规模上计算这样的场，我们引入了Laminar，一种局部到全局的编码器，其交互成本随规模增长而保持可控（摘要在此处截断）。

    arXiv:2612.12003v1 Announce Type: new  Abstract: Biology is organized at nested spatial scales, from molecules to cells to multicellular neighborhoods. Imaging-based spatial transcriptomics (iST) captures all these scales in a single experiment, measuring up to billions of transcripts, each with its gene identity and sub-micrometer position. Existing foundation models typically pool transcripts into predefined units before learning, tying the representation to the scale of those units and obscuring the molecular organization within them. We introduce tissue embedding fields, which encode local and broader tissue context in a unit vector at each measured transcript. A region of any size or shape is represented by summing and normalizing the vectors of its transcripts. The tissue is therefore encoded once, and the spatial unit of analysis is chosen at query time. To compute such fields at billion-transcript scale, we introduce Laminar, a local-to-global encoder whose interaction cost gro
    
[^252]: 压缩如何破坏长思维链：坍缩、膨胀与不终止

    How Compression Breaks Long Chain-of-Thought: Collapse, Dilation and Non-Termination

    [https://arxiv.org/abs/2612.11997](https://arxiv.org/abs/2612.11997)

    严重压缩（3比特量化或50%剪枝）会导致推理模型的长思维链以词元循环或无限延长轨迹两种形式陷入不终止，翻倍预算和强制回答均难以挽回损失，而经过校准的4比特量化是更安全的实用方案。

    

    压缩后的推理模型通常仅通过单一生成预算下的单一准确率数值进行验证，这掩盖了长思维链是如何被破坏的。我们研究了来自三个系列的六个推理模型的84种压缩变体-任务组合，涵盖数学、科学、通用推理和代码领域。严重压缩（3比特权重或50%稀疏度）在49个组合中的48个里显著增加了不终止现象（经Holm校正），并表现为两种形式：剪枝和未校准的3比特量化主要产生词元周期性循环，即使将预算翻倍也仅能解决其中1%；而3比特GPTQ量化则主要产生无循环的长推理轨迹，其中许多能在翻倍预算内结束。强制生成答案平均可挽回20%的损失，因此这种失效主要并非停止机制的问题。真实的llama.cpp内核复现了这些现象，包括1比特格式下的完全无法终止。由此得出实用指导：经过校准的4比特量化的大模型在同等条件下接近较小的稠密模型。

    arXiv:2612.11997v1 Announce Type: cross  Abstract: Compressed reasoning models are usually validated by one accuracy value at one generation budget, which hides how long chain-of-thought breaks. We study 84 compressed variant-task combinations of six reasoning models from three families, on math, science, general reasoning and code. Severe compression (3-bit weights or 50% sparsity) raises non-termination in 48 of 49 combinations (Holm-corrected), in two forms. Pruning and uncalibrated 3-bit quantization mostly produce token-periodic loops, of which doubling the budget resolves 1%; GPTQ at 3 bits mostly produces long traces without a loop, many of which end within a doubled budget. Forcing an answer recovers a median of 20% of the loss, so the failure is not mainly one of stopping. Real llama.cpp kernels reproduce it, including total non-termination in a 1-bit format. Practical guidance follows: calibrated 4-bit quantization of a larger model is close to a smaller dense model at equal 
    
[^253]: AI构念词汇库（AI Construct Lexis）：用于AI评估的构念与测量工具网络

    AI Construct Lexis: A Network of Constructs and Measurement Instruments Used in AI Evaluation

    [https://arxiv.org/abs/2612.11986](https://arxiv.org/abs/2612.11986)

    本文提出了AI Construct Lexis，一个版本化的交互式网络，系统整理了来自8,000余篇论文中977个构念、830个行为指标和1,694个测量工具之间的5,800余条关系，将AI评估中原本隐性的构念假设显性化。

    

    数千个基准测试被用于评估AI系统，并支撑关于能力与风险的重大论断。然而，这些能力与风险往往是构念（即从可观察证据中推断出的抽象概念），而非明确定义的标准（即可用于评估行为和性能的明确准则）。这类论断的有效性依赖于对构念之间、构念与其行为指标之间、以及构念与其测量工具之间关系的假设。然而，这些假设在AI评估中大多仍然是隐性的。为此，我们提出了AI Construct Lexis，一个版本化的交互式网络，它整理了来自超过8,000篇大语言模型相关已发表论文中所声称的定义，以及977个构念、830个行为指标和1,694个测量工具之间的超过5,800条关系。该词汇库还总结了当前实践中的共识与分歧。它提供了……

    arXiv:2612.11986v1 Announce Type: new  Abstract: Thousands of benchmarks are used to evaluate AI systems and support consequential claims about capabilities and risks. Yet these capabilities and risks are often constructs (i.e., abstract concepts inferred from observable evidence), rather than well-specified criteria (i.e., explicit standards against which behavior and performance can be assessed). The validity of such claims relies on assumptions about relationships among constructs, their behavioral indicators, and their measurement instruments. However, these assumptions remain largely implicit in AI evaluation. Consequently, we introduce AI Construct Lexis, a versioned, interactive network that organizes definitions and over 5,800 relationships among 977 constructs, 830 behavioral indicators, and 1,694 measurement instruments, as claimed in over 8,000 published papers on large language models. The Lexis also summarizes agreements and disagreements in current practice. It provides t
    
[^254]: 内部表示能否揭示幻觉？基于大语言模型的预测性、几何性与干预性证据

    Do Internal Representations Reveal Hallucinations? Predictive, Geometric, and Intervention Evidence Across LLMs

    [https://arxiv.org/abs/2612.11983](https://arxiv.org/abs/2612.11983)

    本文通过预测探测、神经元干预和表示几何三方面证据证明，大语言模型的内部激活中已编码事实性相关信号，可用轻量级MLP探测器高效检测幻觉，在LLaMA-2-7B上达到0.846的AUROC。

    

    大型语言模型（LLM）可能生成流畅但缺乏事实依据的回答，这在科学、教育和决策支持等场景中带来安全性与可靠性风险。现有的幻觉检测器通常依赖检索、重复采样或外部验证，从而增加了延迟和部署复杂性。本文检验事实性相关信号是否已经编码在模型的内部激活中，并可通过轻量级方法读取出来。我们提出了一项三支柱的多维实证研究——预测性探测、探索性神经元干预分析和表示几何分析——并在所有三个支柱中使用LLaMA-2-7B作为共享骨干模型。预测支柱在LLaMA-2-7B（主要）和Qwen2.5-7B（次要）的最终层汇总特征上训练紧凑的MLP探测模型，语料库为包含2,317个样本的问答数据集。LLaMA-2-7B检测器达到AUROC 0.8462 ± 0.0082（5个随机种子均值……）（注：原文摘要在此处截断）。

    arXiv:2612.11983v1 Announce Type: new  Abstract: Large language models (LLMs) can produce fluent answers that are factually unsupported, creating safety and reliability risks in scientific, educational, and decision-support settings. Existing hallucination detectors often depend on retrieval, repeated sampling, or external verification, increasing latency and deployment complexity. This paper tests whether factuality-relevant signals are already encoded in internal activations and can be read out with lightweight methods. We present a three-pillar multi-faceted empirical investigation --- predictive probing, exploratory neuron intervention analysis, and representational geometry --- using LLaMA-2-7B as a shared backbone across all three pillars. The predictive pillar trains compact MLP probes on final-layer summary features from LLaMA-2-7B (primary) and Qwen2.5-7B (secondary) on a combined 2,317-sample QA corpus. The LLaMA-2-7B detector reaches AUROC 0.8462 $\pm$ 0.0082 (5-seed mean $\
    
[^255]: PianoPoet：通过自回归建模统一钢琴转录与渲染

    PianoPoet: Unifying Piano Transcription and Rendering via Autoregressive Modeling

    [https://arxiv.org/abs/2612.11981](https://arxiv.org/abs/2612.11981)

    PianoPoet提出了一种单检查点自回归框架，通过共享Transformer骨干和通用MIDI分词器、同时解耦音频表示（连续语义音频帧用于转录、离散声学标记用于渲染），首次有效统一了钢琴转录与渲染两个任务并超越以往统一模型。

    

    钢琴转录与渲染以相反的方向连接了音乐的声学域与符号域，但统一处理这两个任务的模型在历史上一直落后于针对单一任务的方法。统一建模的一种途径是将两个任务都形式化为共享同一标记表示空间的逆向序列到序列问题；然而，适合各自任务的音频输入与输出格式差异显著。在本文中，我们研究了这一挑战，并提出了PianoPoet——一个单检查点的自回归框架，它通过共享的Transformer骨干网络统一了这两个任务。PianoPoet在两个方向上共享一个通用的MIDI分词器，同时对音频表示进行解耦：使用连续的语义音频帧进行细粒度转录，并使用来自钢琴专用编解码器的离散声学标记实现逼真的钢琴渲染。PianoPoet超越了以往的统一模型，在所评估的生成（模型中取得了最佳结果）

    arXiv:2612.11981v1 Announce Type: cross  Abstract: Piano transcription and rendering connect the acoustic and symbolic domains of music in opposite directions, but models that unify these tasks have historically lagged behind task-specific methods. One approach to unified modeling is to formulate both tasks as inverse sequence-to-sequence problems that share a token representation space; however, audio input and output formats appropriate for each task differ significantly. In this paper, we investigate this challenge and present PianoPoet, a single-checkpoint autoregressive framework that unifies both tasks with a shared transformer backbone. PianoPoet shares a common MIDI tokenizer for both directions while decoupling audio representations: continuous semantic audio frames for fine-grained transcription and discrete acoustic tokens from a piano-specific codec for realistic piano rendering. PianoPoet outperforms prior unified models, achieves the best results among the evaluated gener
    
[^256]: 一触两命：接触世界模型的反事实评估与校准

    One Touch, Two Futures: Counterfactual Evaluation and Calibration for Contact World Models

    [https://arxiv.org/abs/2612.11970](https://arxiv.org/abs/2612.11970)

    本文提出 SWAP 反事实测试框架，用于评估接触世界模型在预测未尝试动作时是否过度信任单次触觉观测，发现拟合观测似然和几何门控更新可有效减小过度更新并改善对齐分数。

    

    接触世界模型能够预测每个动作的结果，但在预测一个未尝试过的动作时，仍可能赋予一次触觉观测过高的权重。SWAP（Shared World, Alternate Patch，共享世界、交替局部区域）测试通过一次真实观测的触碰和对同一目标动作的两次重放来更新模型。在保持整体力学特性不变的前提下，共享或重绘局部摩擦场可以隔离局部证据，同时保持动作的边缘分布。配对分数衡量更新误差相对于其预言值的平方误差。Lean 方法验证了总体目标，并将分数差距与拟合方差和决策后悔联系起来。在注册的 ManiSkill 保留测试集上，状态读取和冻结的 V-JEPA 2.1 读取均检测到了局部证据，但高估了其规模。在新数据组上，因式分解模型仍然过度更新，而添加配对损失并未带来明显改进。拟合观测似然和通过几何约束对更新进行门控，这两种方法都减小了更新幅度，并在所有新数据组上相对各自对照组改善了对齐分数。

    arXiv:2612.11970v1 Announce Type: new  Abstract: A contact world model can predict each action's outcomes and still give a touch too much weight when forecasting an untried action. SWAP (Shared World, Alternate Patch) tests that update using one observed touch and two replays of the same target action. Sharing or redrawing the local friction field at fixed bulk mechanics isolates local evidence while preserving action marginals. The paired score measures squared update error relative to its oracle. Lean verifies the population target and relates the score gap to fit variance and commitment regret. On registered ManiSkill holdouts, state and frozen V-JEPA~2.1 readouts detected local evidence and overstated its size. On fresh groups the factorized model still overshot, and adding the paired loss gave no clear improvement. Fitting the observation likelihood and gating the update by geometry each reduced update size and improved matched scores against their respective controls on all fresh
    
[^257]: Mortgage-Bench：面向端到端房贷贷款处理智能体的基准测试

    Mortgage-Bench: A Benchmark for End-to-End Mortgage Loan Processing Agents

    [https://arxiv.org/abs/2612.11965](https://arxiv.org/abs/2612.11965)

    该论文提出了 Mortgage-Bench，首个用于评估房贷贷款处理智能体端到端完整工作流程（证据收集、冲突调和、规则应用与信贷决策）的合成基准，评测显示当前最强的语言模型通过率仅约38%，揭示了现有大模型在复杂信贷决策任务上的不足。

    

    房贷处理智能体必须从大量文档中收集证据、调和冲突、应用贷款项目规则，并为信贷决策提供依据。现有评估仅测试孤立的文本抽取或问答，而非这一完整工作流程。Mortgage-Bench 是一个包含150个案例的合成基准，涵盖 FHA、VA、USDA、巨额贷款（jumbo）和 DSCR 等贷款类型，分为三个难度级别。智能体需要完成并引用申请材料、调和冲突、标记风险、评估就绪状态，并给出“批准（Approve）、暂停（Suspend）或拒绝（Deny）”的建议。六个加权组成部分构成0到1的评分；错误决策会将分数上限限制在0.50，案例的通过线为0.80。在每个案例有三次尝试机会并使用标准提示词（该提示词几乎不透露决定黄金标准的合成贷款项目阈值，并要求智能体倾向于选择“暂停”）的情况下，Claude Sonnet 5.5 和 GPT-5.6 Luna 的通过率约为38%，而 Gemini 3.8 Flash 则无一通过。一个不使用语言模型、直接应用这些阈值的文档启发式方法……（摘要原文在此处截断）

    arXiv:2612.11965v1 Announce Type: new  Abstract: Mortgage processing agents must gather evidence from many documents, resolve conflicts, apply program rules, and justify a credit decision. Existing evaluations test isolated extraction or question answering, not this workflow. Mortgage-Bench is a synthetic benchmark of 150 cases across FHA, VA, USDA, jumbo, and DSCR loans at three difficulty levels. The agent completes and cites an application, reconciles conflicts, flags risks, assesses readiness, and recommends Approve, Suspend, or Deny. Six weighted components give a score from 0 to 1; a wrong decision caps the score at 0.50, and a case passes at 0.80. With three tries per case and the standard prompt, which states few of the synthetic program thresholds that set the gold decisions and asks agents to prefer Suspend, Claude Sonnet 5.5 and GPT-5.6 Luna passed about 38% of attempts and Gemini 3.8 Flash passed none. A document heuristic with no language model, which applies those thresho
    
[^258]: 奖励失配的调试工具

    Debugging Tools for Reward Misalignment

    [https://arxiv.org/abs/2612.11961](https://arxiv.org/abs/2612.11961)

    本文通过对38名RL从业者的调查发现奖励设计仍以人工为主，并提出基于不一致性的奖励调试器，该工具以候选奖励函数和环境源代码为输入，自动生成潜在的奖励错误设定假设，从而帮助设计者发现和修正奖励函数的缺陷。

    

    使用错误设定的奖励函数训练强化学习（RL）智能体会引发不良行为，而编写一个能够完全体现设计者真实目标的奖励函数十分困难。在对38名RL从业者的调查中，我们发现奖励设计在很大程度上仍依赖人工：受访者在其描述的任务中有63%未使用任何语言模型（LM）工具，最主要的原因是他们希望保留控制权；然而，仅有10%的任务中他们认为不存在明显更优的奖励函数。基于这些发现，我们提出了基于不一致性（discordance-based）的奖励调试器：这类工具以候选奖励函数和环境源代码作为输入，输出潜在奖励错误设定的假设。这些假设以比较的形式呈现：候选奖励函数为某一选项赋予更高回报，但假设奖励设计者会更倾向于另一个选项。我们提出了两个围绕智能体构建的奖励调试器……

    arXiv:2612.11961v1 Announce Type: new  Abstract: Training a reinforcement learning (RL) agent with a misspecified reward function can induce undesirable behavior, and writing a reward function that fully captures a designer's true objectives is difficult. In a survey of 38 RL practitioners, we find that reward design remains largely manual: respondents used no LM tool for 63% of the tasks they described, most often because they preferred to retain control, yet for only 10% of tasks did they believe no meaningfully better reward function existed. Motivated by these results, we propose discordance-based reward debuggers: tools that take a candidate reward function and the environment source code as input and output hypotheses of potential reward misspecification. The hypotheses take the form of comparisons in which the candidate reward function assigns higher return to one option but the reward designer is hypothesized to prefer the other. We propose two reward debuggers built around age
    
[^259]: 用元梯度优化数据来编程模型行为

    Programming Model Behavior with Metagradient-Optimized Data

    [https://arxiv.org/abs/2612.11947](https://arxiv.org/abs/2612.11947)

    本文提出一类基于元梯度的约束合成数据生成（CSDG）方法，能够通过看似无意义的训练数据以超过90%的成功率向模型灌输特定目标行为，远超现有方法。

    

    我们能否通过在精心设计的、不会显露预期目标（甚至可能看起来毫无意义）的数据上训练模型，来向模型灌输特定的复杂行为？本文研究了一个我们称之为“约束合成数据生成”（CSDG）的问题，其目标是设计训练数据，以优化所训练模型中被预先指定函数所刻画的特定行为。我们引入了一族解决CSDG问题的通用方法，它们都依赖于元梯度，即穿过整个模型训练过程所计算的梯度。我们在一个名为“阈下传递”的已知任务上评估了该框架的多种实例化方法，该任务的目标是通过看似无意义的数据来引导模型行为。我们的方法在多种行为上取得了超过90%的成功率，其中包括现有方法迁移效果几乎为零的情形。在一个先前方法仅能在1%的提示上灌输猫头鹰偏好的场景中……

    arXiv:2612.11947v1 Announce Type: cross  Abstract: Can we instill specific, complex behavior into models by training them on carefully-designed data that does not reveal the intended goal (and may even seem meaningless)? In this paper, we study a problem that we call constrained synthetic data generation (CSDG), where the goal is to design training data that optimizes a specific behavior in the resulting model, as captured by a prespecified function. We introduce a general family of methods for solving CSDG problems, all of which rely on metagradients: gradients taken through the model training process. We evaluate several instantiations of our framework on a known task called "subliminal transfer", where the objective is to direct behaviors through seemingly meaningless data. Our methods achieve success rates over 90% across multiple behaviors, including cases where existing methods show near-zero transfer. In one setting where prior methods instill an owl preference on only 1% of pro
    
[^260]: NeuralOS：通过确定性重放实现权重程序的精确移除

    NeuralOS: Exact Removal of Weight Programs by Deterministic Replay

    [https://arxiv.org/abs/2612.11933](https://arxiv.org/abs/2612.11933)

    提出NeuralOS运行时系统，将训练好的网络视为承载权重程序的机器，通过维护原始更新的安装日志并以确定性前缀重放的方式，实现了对已安装权重程序的精确且正确的移除。

    

    权重空间编程通过执行一个“权重程序”来为训练好的网络赋予某种能力，该程序读取当前权重并返回权重的更新。一旦安装了多个程序，移除较早的程序就变得难以定义：后续的更新是基于被移除程序曾编辑过的权重计算得到的，因此仅仅减去它的更新会留下“过时的”后继程序。我们提出了NeuralOS，一个将训练好的网络视为承载权重程序的机器的运行时系统。NeuralOS维护一个记录原始更新的安装日志，从该日志中实体化生成参数，分配保持功能的空闲单元，强制执行基于所有权的准入策略，并通过“确定性前缀重放”来移除程序：它恢复未受影响的前缀，并重新提交每一个存续的请求。我们定义：当移除所产生的状态与重新安装所有存续请求所得到的状态一致时，该移除是正确的，并证明了重放……

    arXiv:2612.11933v1 Announce Type: new  Abstract: Weight-space programming instills a capability in a trained network by executing a \emph{weight program} that reads the current weights and returns an update to the weights. Once several programs are installed, removing an earlier one becomes ill-defined: later updates were computed from weights that the removed program had edited, so subtracting its update leaves \emph{stale} successors. We present NeuralOS, a runtime that treats a trained network as a machine hosting weight programs. NeuralOS maintains an installation log of raw updates, materializes parameters from that log, allocates function-preserving free units, enforces ownership-based admission policies, and removes a program by \emph{deterministic prefix replay}: it restores the unaffected prefix and resubmits every surviving request. We define a removal to be correct when it yields the state that a fresh installation of the surviving requests would produce, and prove that repl
    
[^261]: AI智能体并非代理人：关于AI委托中信义义务与问责的研究议程

    AI Agents Are Not Agents: A Research Agenda for Fiduciary Duties and Accountability in AI Delegation

    [https://arxiv.org/abs/2612.11930](https://arxiv.org/abs/2612.11930)

    本文通过62份文献的主题综述指出，当前学界日益将AI智能体视为独立于提供商、以用户为委托人的信义受托人，但这种直觉性框架可能掩盖提供商的实际控制与法律责任分配，因此提出了研究AI委托中信义义务与问责机制的研究议程。

    

    从律师到房地产经纪人，委托人向代理人的委托在人类社会中无处不在。信义原则长期以来规范着人际关系中被委托的裁量权，保护那些容易遭受代理人滥用职权的弱势一方。法律学术界的早期提案曾借鉴这些原则来约束数字平台提供商对个人数据的滥用。AI智能体在执行受托任务时拥有的裁量权，引发了与人类代理人更直接的比较。我们对62份学术、政策和从业者文献的主题综述揭示了一场“信义转向”：忠诚义务的期望日益聚焦于AI智能体本身，将其视为独立于其提供商的实体，并通常将用户定位为其委托人。然而，这种看似直观的关系可能掩盖提供商的持续控制以及法律责任的分配问题。如果不仔细审视人类代理人与AI智能体之间的结构性差异……

    arXiv:2612.11930v1 Announce Type: cross  Abstract: From lawyers to real estate brokers, delegation from principals to agents is ubiquitous in human society. Fiduciary principles have long governed entrusted discretion in human relationships, protecting those vulnerable to their agents' abuse. Earlier proposals in legal scholarship drew on these principles to constrain digital platform providers' exploitation of personal data. AI agents' discretion in carrying out delegated tasks invites a more direct comparison with human agents. Our thematic review of 62 academic, policy, and practitioner sources traces a fiduciary turn in which expectations of loyalty increasingly focus on the AI agent itself, viewed as distinct from its provider, often with the user positioned as its principal. However, this seemingly intuitive relationship can obscure continuing provider control and the allocation of legal responsibilities. Without close scrutiny of the structural differences between human and AI a
    
[^262]: 基于广义L1 Tikhonov正则化的复杂网络稀疏图信号重构与可解释谱聚类

    Sparse Graph Signal Reconstruction and Interpretable Spectral Clustering via Generalized L1 Tikhonov Regularization on Complex Networks

    [https://arxiv.org/abs/2612.11929](https://arxiv.org/abs/2612.11929)

    本文提出基于广义L1 Tikhonov正则化的图信号重构算子，无需历史数据或模型训练即可从稀疏传感器估计整个供水网络的压力状态，并进一步结合可解释的谱聚类与K-means实现分区计量区域划分。

    

    现代供水网络（WDNs）是具有动态运行条件的关键基础设施，对这类复杂分布式网络系统进行状态估计本质上极具挑战性，尤其是在漏水、爆管和用水需求不确定性等动态条件下。受传感器预算限制，供水网络通常只能部署稀疏的传感器，这使得在复杂拓扑网络上的状态估计变得更加困难。本文使用Tikhonov正则化这一图信号处理框架来重构和估计供水网络的压力信号。通过构造一个重构算子来应对这些网络固有的稀疏性问题。该算子能够仅凭稀疏传感器数据估计整个供水网络的压力状态，且无需历史数据或模型训练。完整的状态估计结果进一步被用于构建结合K-means的谱聚类方法，以实现分区计量区域（District Metered Areas）的划分。此外，为了克服黑箱问题……（摘要在此处截断）

    arXiv:2612.11929v1 Announce Type: new  Abstract: Modern Water Distribution Networks(WDNs) are critical infrastructures with dynamic conditions, and state estimation of these complex distributed network systems is inherently challenging, especially with dynamic conditions such as leakages, bursts, and demand uncertainties. Sparse sensors are usually imposed due to sensor budgets of WDNs, the state estimation becomes even more challenging on complex topology networks. In this paper, we use Tikhonov Regularization, a Graph Signal Processing framework to reconstruct and estimate the pressure signals of WDNs. The inherent sparsity of these networks is addressed by formulating a reconstruction operator. This operator estimates the pressure of a full WDN from sparse sensors without the need for historical data or model training. The full state estimation is further used to formulate spectral clustering with K-means to achieve District Metered Areas. Furthermore, in order to overcome the black
    
[^263]: 记住，但丢掉时钟：面向多模态扩散语言模型的免训练去噪残差方法

    Remember, but Drop the Clocks: Training-Free Denoising Residuals for Multimodal Diffusion Language Models

    [https://arxiv.org/abs/2612.11920](https://arxiv.org/abs/2612.11920)

    该论文提出了一种免训练的“去噪残差”机制，通过减去注意力输出所编码的去噪进度信息后将其传递到下一个去噪步骤，在多模态扩散语言模型中实现了跨步骤的计算复用，且无需修改模型权重和架构。

    

    扩散语言模型正成为自回归模型的一种极具吸引力的替代方案，其多模态变体现在已能同时处理视觉理解与图像生成任务。然而，在推理阶段，每一个去噪步骤都是孤立运行的，会丢弃其刚刚计算出的连续表示。现有的解决方案要么在纯文本模型上学习跨步骤的通道，要么仅在当前步骤内进行干预而不复用过去的计算。在本工作中，我们提出了“去噪残差”，这是一种建立在简单原则之上的免训练机制：保留模型已经计算出的内容，丢弃它是何时被计算的。去噪残差将每个注意力输出传递到下一个去噪步骤，同时减去其所编码的去噪进度信息。我们证明了这种时间信号在被掩码的词元与已解码的词元之间存在差异，并通过为每个词元状态设置一个时钟来估计它，同时完全保持模型权重和架构不变。在五个多模态扩散模型（摘要在此处被截断）

    arXiv:2612.11920v1 Announce Type: cross  Abstract: Diffusion language models are emerging as a compelling alternative to autoregressive models, and their multimodal variants now address visual understanding and image generation. At inference time, however, each denoising step works in isolation, discarding the continuous representations it has just computed. Existing remedies either learn a channel across steps on text-only models, or intervene within the current step without reusing past computation. In this work, we propose Denoising Residuals, a training-free mechanism built on a simple principle: keep what the model has computed, drop when it was computed. Denoising Residuals carries each attention output to the next denoising step after subtracting the denoising progress it encodes. We show that this temporal signal differs between masked and decoded tokens, and estimate it with one clock per token state, leaving weights and architecture untouched. On five multimodal diffusion mod
    
[^264]: 大语言模型评估差异及其预防方法

    LLM Evaluation Discrepancies and How to Prevent Them

    [https://arxiv.org/abs/2612.11906](https://arxiv.org/abs/2612.11906)

    该论文整合并审计了来自12个公开来源的46,559条LLM评估记录，发现评分模式、评估工具等关键评测过程信息严重缺失，导致跨来源的分数差异（最高超过30个百分点）无法解释，并提出了防止此类评估差异的方法。

    

    基准测试分数如果脱离产生它的评测过程，就没有多大意义。然而，随着这些分数在公开来源中被复现、转载和引用，其背后的评测过程却常常被丢失。我们整合了来自12个公开来源的46,559条评估记录，涵盖7,398个模型和1,954个基准测试，并审计了这些记录所保留的评测过程信息。最关键的信息恰恰是记录最少的：没有任何来源将评分模式记录为字段，十个排行榜界面中也没有一个标明所使用的评估工具。这种信息的缺失使得跨来源的分数差异难以解释。只有0.69%的模型-基准测试对被多个来源报告，而其中大多数相互不一致，有些差异超过30个百分点，且没有足够的信息来解释原因。在其中一个案例中，排行榜对固定的备选答案进行排序，而模型报告则对通过逐步推理生成的答案进行评分。

    arXiv:2612.11906v1 Announce Type: cross  Abstract: A benchmark score means little without the procedure that produced it. Yet as scores are reproduced, republished, and cited across public sources, the procedures behind them are often lost. We harmonize 46,559 evaluation records from 12 public sources, covering 7,398 models and 1,954 benchmarks, and audit what procedural information they retain. The most consequential fields are also among the least documented: no source records the scoring mode as a field, and none of the ten leaderboard interfaces identifies the evaluation harness. This missing information makes score discrepancies across sources difficult to interpret. Only 0.69% of model-benchmark pairs are reported by more than one source, and most of those disagree, in some cases by over 30 percentage points, without enough information to explain why. In one such case, a leaderboard ranks fixed answer choices, while the model report scores answers generated with step-by-step reas
    
[^265]: PRQ：基于伪随机隐式码本的向量量化

    PRQ: Vector Quantization with Pseudo-Random Implicit Codebooks

    [https://arxiv.org/abs/2612.11878](https://arxiv.org/abs/2612.11878)

    PRQ通过将向量表示为紧凑的伪随机种子并直接解码为FP4值，实现了无需码本存储的高维隐式码本向量量化，证明了高维随机码本在相同比特率下优于传统结构化码本。

    

    大语言模型通常受到内存带宽和存储的瓶颈限制，这推动了超低比特参数压缩的研究。现有的向量量化（VQ）方法依赖于显式码本或复杂的结构化解码，使得高维VQ成本高昂。我们证明了增加向量维度能够持续提升重建质量，并证明了在相同比特率下，$2d$维的随机码本优于$d$维的任何结构化码本。我们提出了PRQ，它将向量表示为紧凑的伪随机种子，并通过轻量级的确定性生成将其直接解码为FP4值。PRQ实现了无需码本存储的大型隐式高维码本，并支持高效的即时解码以进行FP4张量核推理。在Qwen3.8、Gemma-4、DeepSeek-V4和Nemotron-3.5系列模型上，PRQ在推理和智能体基准测试中取得了与先前VQ方法相当的准确率。

    arXiv:2612.11878v1 Announce Type: cross  Abstract: Large language models are often bottlenecked by memory bandwidth and storage, motivating ultra-low-bit parameter compression. Existing vector quantization (VQ) methods rely on explicit codebooks or complex structured decoding, making high-dimensional VQ costly. We show that increasing vector dimension consistently improves reconstruction quality and prove that random codebooks in $2d$ dimensions outperform any structured codebook in $d$ dimensions at the same bitrate. We introduce PRQ, which represents vectors as compact pseudo-random seeds and decodes them directly into FP4 values through lightweight deterministic generation. PRQ enables large, implicit high-dimensional codebooks without codebook storage, with efficient on-the-fly decoding for FP4 tensor-core inference. Across the Qwen3.8, Gemma-4, DeepSeek-V4, and Nemotron-3.5 families, PRQ achieves competitive accuracy with prior VQ methods on reasoning and agentic benchmarks. With 
    
[^266]: 深度强化学习中用于策略优化的期望最大化方法综述

    A Survey of Expectation-Maximization Methods for Policy Optimization in Deep Reinforcement Learning

    [https://arxiv.org/abs/2612.11873](https://arxiv.org/abs/2612.11873)

    该综述提出“先具体化后投影”的统一框架，系统梳理并整合了深度强化学习中基于期望最大化的策略优化方法，涵盖连续控制、离线RL、大语言模型对齐、扩散模型等多个前沿领域。

    

    策略优化是强化学习（RL）中的核心问题，针对其收敛性、稳定性和样本效率，研究者们已开发出众多方法。期望最大化（EM）为策略优化提供了一个概率视角，将其视为潜变量模型中的最大似然估计问题，应用领域横跨连续控制与机器人学、离线强化学习、基于偏好的大语言模型对齐、基于可验证奖励的自我训练、世界模型中的学习，以及扩散模型与流匹配模型。在这一视角下，最优性被作为观测证据引入，策略优化则通过推断在达成未来回报的条件下哪些动作最有可能来完成。我们通过一个称之为“先具体化后投影”的框架，对深度强化学习中基于EM的策略优化方法进行了综述与统一。在标准的E步中，通过对采样数据进行重新加权来具体化一个非参数的目标策略。

    arXiv:2612.11873v1 Announce Type: cross  Abstract: Policy optimization is a central problem in reinforcement learning (RL) for which many approaches have been developed to address convergence, stability, and sample efficiency. Expectation-Maximization (EM) brings a probabilistic perspective on policy optimization, viewing it as maximum-likelihood estimation in a latent-variable model, spanning continuous control and robotics, offline RL, preference-based alignment of large language models, self-training with verifiable rewards, learning in world models, diffusion and flow-matching models. In this view, optimality is introduced as observed evidence, and policy optimization is accomplished by inferring which actions are most likely conditioned on achieving future returns. We survey and unify EM-based methods for policy optimization in deep RL through a framework that we term materialize-then-project. In the canonical E-step, a non-parametric target policy is materialized by reweighting a
    
[^267]: 均场Transformer动力学的中心极限定理与高斯涨落

    Central Limit Theorem and Gaussian Fluctuations for Mean-Field Transformer Dynamics

    [https://arxiv.org/abs/2612.11871](https://arxiv.org/abs/2612.11871)

    本文将Transformer自注意力动力学视为单位球面上的相互作用粒子系统，证明了其均场极限的中心极限定理，显式导出了支配高斯涨落的线性非局部算子，并在无附加假设下证明了稳定性、紧性与极限唯一性。

    

    我们通过将词元表示解释为单位球面上的相互作用粒子系统，研究自注意力动力学在均场极限附近的高斯涨落。有限系统在给定初始词元嵌入的条件下是确定性的；其随机性由独立同分布的初始样本产生。注意力权重是查询-键相互作用的归一化指数，而值映射决定了输运的方向。我们计算了归一化注意力速度关于底层概率测度的一阶变分，由此得到一个支配涨落的显式线性非局部算子。对于指数注意力核，我们在无需任何进一步假设的前提下证明了负Sobolev空间中的稳定性估计（采用Dobrushin风格的拉格朗日论证）、Taylor余项的二次界、紧性以及极限的唯一性。极限过程是u（原文摘要在此处截断）。

    arXiv:2612.11871v1 Announce Type: cross  Abstract: We study Gaussian fluctuations around the mean-field limit of self-attention dynamics obtained by interpreting token representations as an interacting particle system on the unit sphere. The finite system is deterministic conditional on its initial token embeddings; its randomness is generated by an i.i.d. initial sample. The attention weights are normalized exponentials of query-key interactions, and the value map determines the transported direction. We compute the first variation of the normalized attention velocity with respect to the underlying probability measure, which yields an explicit linear nonlocal operator governing the fluctuations. For the exponential attention kernel we prove, without any further assumption, a stability estimate in negative Sobolev spaces (by a Lagrangian argument in the spirit of Dobrushin), a quadratic bound on the Taylor remainder, tightness, and uniqueness of the limit. The limiting process is the u
    
[^268]: 大语言模型能否驾驶无人机？一项能力边界研究

    Can Large Language Models Pilot UAVs? A Capability-Boundary Study

    [https://arxiv.org/abs/2612.11870](https://arxiv.org/abs/2612.11870)

    该研究提出AeroLab无人机驾驶能力边界基准测试，发现大语言模型虽能可靠分解多阶段任务并理解场景意图，但在长时域、部分可观测的真实无人机飞行任务中进度不足10%且无一严格完成，远逊于传统持久地图规划器，揭示了其作为无人机飞行员的能力边界。

    

    通用语言模型日益被提议作为具身智能体的控制器，但它们在长时域、部分可观测任务中驾驶无人机（UAV）的能力仍不清楚。我们提出AeroLab，一个冻结的、延迟感知的基准测试，涵盖桥梁检测、电力线巡检、工业室内导航和灾害响应四类任务。经典策略、学习策略和语言模型策略共享一个位于传统飞行控制器之上的形状化速度接口，并设有留出的任务划分和传感器分布偏移。在锁定的130次运行协议下，持久地图规划器实现了70.6%的加权进度并完成了半数留出任务，而语言模型飞行员的进度始终低于10%，严格完成记录为0/17，在第一个涉及净空关键的绕行处即告失败。同样的模型却能可靠地分解多阶段任务（结构评分0.919）并准确理解地面场景与意图，从而区分出高……

    arXiv:2612.11870v1 Announce Type: new  Abstract: Generalist language models are increasingly proposed as controllers for embodied agents, but their ability to pilot unmanned aerial vehicles (UAVs) on long-horizon, partially observed missions remains unclear. We introduce AeroLab, a frozen, latency-aware benchmark spanning bridge inspection, powerline inspection, industrial indoor navigation, and disaster response. Classical, learned, and language-model policies share a shaped-velocity interface above a conventional flight controller, with held-out mission splits and sensor-distribution shifts. Under a locked 130-run protocol, a persistent-map planner achieves 70.6% weighted progress and completes half the held-out missions, whereas language-model pilots remain below 10% progress and record 0/17 strict completions, failing at the first clearance-critical detour. The same models reliably decompose multi-stage missions (structural score 0.919) and ground scenes and intents, separating hig
    
[^269]: 基于专用大语言模型探针的注意力动力学与上下文频谱理论用于数据集表征

    Attention Dynamics and Context Spectroscopy Theory for Dataset Characterization with Specialized LLM Probes

    [https://arxiv.org/abs/2612.11863](https://arxiv.org/abs/2612.11863)

    该论文提出了注意力动力学与上下文频谱学（ADCS）理论框架，将注意力轨迹映射到连续频域，并利用多种专用LLM探针的频谱响应对数据集特征进行定量表征。

    

    我们提出了注意力动力学与上下文频谱学（ADCS），这是一个定量理论框架，通过注意力动力学建立离散词元之间的上下文关系，并在连续频域中表示其演化过程。利用互补的统计探针和神经探针，我们证明了数据集特征可以通过其投影到探针特定的频谱响应空间中被定量识别。这一理论体系为解释大语言模型中的上下文信息处理奠定了基础。我们将注意力轨迹视为动力学对象，并根据其累积相位响应构建归一化的上下文线形。该理论建立了连续性、顺序敏感性、收缩性、频谱重叠、混合几何以及多探针指纹等性质。作为首个应用，四种仪器（贝叶斯模型、Pythia、SmolLM2和SmolVLM）对41个语料库进行了表征。

    arXiv:2612.11863v1 Announce Type: cross  Abstract: We develop Attention Dynamics and Context Spectroscopy (ADCS), a quantitative theoretical framework that establishes contextual relationships among discrete tokens through attention dynamics and represents their evolution in a continuous frequency domain. Using complementary statistical and neural probes, we demonstrate that dataset characteristics can be quantitatively identified through their projections into probe-specific spectral response spaces. This formulation establishes a foundation for interpreting contextual information processing in large language models. We treat attention trajectories as the dynamical objects and construct normalized context line shapes from their accumulated phase response. The theory establishes continuity, order sensitivity, contraction, spectral overlap, mixture geometry, and multi-probe fingerprints. As a first application, four instruments (Bayesian, Pythia, SmolLM2, and SmolVLM) characterize 41 co
    
[^270]: 宪法式多阶递归自我改进：任意时点有效的统计门控与沙箱化元优化

    Constitutional Multi-Order Recursive Self-Improvement: Anytime-Valid Statistical Gating and Sandboxed Meta-Optimization

    [https://arxiv.org/abs/2612.11856](https://arxiv.org/abs/2612.11856)

    提出 PESCO-RSI 架构，通过将不可变验证内核与多阶可变优化层进行宪法式分层隔离，并辅以任意时点有效的统计门控（赌博鞅、在线 FDR 控制）与沙箱化元优化及急停机制，实现安全可控的递归自我改进。

    

    自我改进型智能体架构会修改自身的提示词、搜索策略或源代码，以在多次迭代中提升任务性能。若缺乏不可变的统计与结构边界，多代自我修改会因序贯多重检验膨胀、固定长度输出截断下的代理奖励作弊，以及静默能力退化而逐步劣化。我们提出 PESCO-RSI，这是一种宪法式多阶递归自我改进架构，将不可变的 SHA-256 固定验证内核（第0环）与可变的任务策略（第1阶）、演化式提议者存档与多文件代码补丁合成器（第2阶），以及遥测驱动的元优化器（第3阶）相互分离。候选晋升由单次暴露的保留账本、双可预测的在线牛顿步赌博鞅、SAFFRON 在线 FDR 控制、非对称回归-救援界以及七个失效关闭式急停开关共同治理。在 Lean 4 …（原文摘要在此处截断）

    arXiv:2612.11856v1 Announce Type: new  Abstract: Self-improving agent architectures modify their own prompts, search policies, or source code to raise task performance across iterations. Without an immutable statistical and structural boundary, multi-generation self-modification degrades through sequential multiple-testing inflation, proxy reward hacking under fixed-length output truncation, and silent capability regression. We present PESCO-RSI, a constitutional multi-order recursive self-improvement architecture separating an immutable SHA-256-pinned verification kernel (Ring 0) from mutable task policies (Order 1), evolutionary proposer archives and multi-file code-patch synthesizers (Order 2), and telemetry-driven meta-optimizers (Order 3). Candidate promotions are governed by a single-exposure holdout ledger, dual predictable Online Newton Step betting martingales, SAFFRON online FDR control, an asymmetric regression-to-rescue bound, and seven fail-closed kill-switches. In Lean 4 
    
[^271]: 当循环闭合时：诊断与修复小型工具使用智能体的RLVR

    When the Loop Closes: Diagnosing and Repairing RLVR for Small Tool-Use Agents

    [https://arxiv.org/abs/2612.11854](https://arxiv.org/abs/2612.11854)

    该论文通过受控实验发现七种单轮RLVR目标形式均无法超越小型工具使用智能体的SFT初始化表现，根本原因是导致评估失败的多轮轨迹病理从不出现于单轮rollout中而使奖励失明，瓶颈在于信息而非探索。

    

    在蒸馏轨迹上进行监督微调（SFT）之后，单轮可验证奖励强化学习（RLVR）是对小型工具使用智能体进行后训练的默认方案。我们报告了一项受控的无效结果：在涵盖token级、序列级、块级和多目标级比率的七种RLVR目标形式中，共享同一锚定检查点、奖励堆栈和训练预算，没有任何一种形式能够在种子噪声范围之外超越其SFT初始化表现。训练遥测数据揭示了原因：在线策略重要性比率退化为1，组内奖励方差过早坍缩，而主要的评估失败来源——诸如冗余重载循环等多轮轨迹病理——从未在单轮rollout中出现，使得奖励信号对此“视而不见”。提高rollout熵可以延长梯度存活的窗口期，但对结果毫无改变：瓶颈在于信息，而非探索。我们通过执行工具循环来闭合环路……（原文摘要在此处截断）

    arXiv:2612.11854v1 Announce Type: cross  Abstract: Single-turn reinforcement learning with verifiable rewards (RLVR) is the default recipe for post-training small tool-use agents after supervised fine-tuning (SFT) on distilled trajectories. We report a controlled null result: across seven RLVR objective formulations, spanning token-, sequence-, chunk-, and multi-objective-level ratios, sharing one anchor checkpoint, reward stack, and training budget, no formulation improves over its SFT initialization beyond seed noise. Training telemetry reveals why. On-policy importance ratios degenerate to unity, within-group reward variance collapses early, and the dominant evaluation failures, multi-turn trajectory pathologies such as redundant-reload loops, never occur inside single-turn rollouts, leaving the reward blind. Raising rollout entropy extends gradient-alive windows yet moves outcomes by nothing: the bottleneck is information, not exploration. We close the loop by executing the tool lo
    
[^272]: 令牌流向何方：生产级编码智能体中的决策模型与执行框架优化

    Where the Tokens Go: Decision Models and Harness Optimizations in a Production Coding Agent

    [https://arxiv.org/abs/2612.11850](https://arxiv.org/abs/2612.11850)

    该论文通过测量生产级终端编码智能体puq code在504个基准会话中的token消耗，揭示了执行框架的固定优化规则与小型决策模型如何共同决定成本，并识别出四类悄然重复计费已付费上下文的框架缺陷及其在使用报告中的两个检测指标。

    

    编码智能体按token计费，而其中大部分token并非由模型本身选择，而是由模型周围的执行框架所决定。然而，对于一个已上线的智能体而言，成本问题从内部视角来看究竟是什么样子，鲜有文献记载。我们测量了执行框架对成本的影响，研究对象是puq code——由XON开发的生产级终端编码智能体。测量涵盖了504个经测试评分的多轮基准会话、单轮任务运行，以及与其他五个智能体的同模型对比。执行框架有两类杠杆：优化是固定规则，例如缓存布局和工具输出的摘要；决策则由一个小型决策模型做出，即选择使用哪些工具、搜索结果、努力程度和模型。每次调用的提示词会随上一次调用的输出（包括思考过程）而增长，并且工具输出每字符会增加0.39-0.49个token。四类框架缺陷会悄然对已经付过费的上下文重复计费，而每次使用报告中的两个数字就能将它们暴露出来。

    arXiv:2612.11850v1 Announce Type: cross  Abstract: Coding agents are billed per token, and most of those tokens are chosen not by the model but by the harness around it. Yet little is documented about what a cost problem looks like from inside a shipping agent. We measure what the harness does to cost in puq code, our production terminal coding agent developed by XON. The measurements cover 504 test-graded multi-turn benchmark sessions, single-turn task runs and same-model comparisons with five other agents. A harness has two kinds of lever. Optimizations are fixed rules, such as cache layout and digests of tool output. Decisions are made by a small decision model: which tools, search results, effort and model to use. Each call's prompt grows by the previous call's output, thinking included, and by 0.39-0.49 tokens per character of tool output. Four classes of harness defects silently re-billed context already paid for, and two numbers in every usage report expose them. With model, eff
    
[^273]: Text2Flowsheet：从自然语言描述生成DWSIM可用的工艺流程图

    Text2Flowsheet: Generating DWSIM-Ready Flowsheets from Natural Language Descriptions

    [https://arxiv.org/abs/2612.11849](https://arxiv.org/abs/2612.11849)

    该论文提出了Text2Flowsheet交互式系统，通过逐步LLM驱动工作流与验证机制，将自然语言工艺描述自动转换为可直接导入DWSIM仿真环境的结构化工艺流程图。

    

    将自然语言工艺描述转换为工艺流程图（PFD）可以简化工程工作流程、减少设计错误，并加速早期工艺开发。我们提出了Text2Flowsheet，这是一个交互式系统，可将文本形式的工艺规格转换为DWSIM兼容的流程图，实现与仿真环境的无缝集成以便进行后续分析。给定一个工艺描述，该系统会生成一个结构化的流程图，其中单元操作通过物料流相互连接，形成可直接仿真的工艺表示。Text2Flowsheet利用逐步进行的LLM驱动工作流，并结合验证机制，以确保结构一致性和仿真器兼容性。我们使用结构相似性指标和DWSIM导入成功率对系统进行评估，结果表明该系统在不同复杂度的工艺中均表现出稳健的性能，并证明结构化生成

    arXiv:2612.11849v1 Announce Type: cross  Abstract: Transforming natural language process descriptions into process flow diagrams (PFDs) can streamline engineering workflows, reduce design errors, and accelerate early-stage process development. We present \textit{Text2Flowsheet}, an interactive system that converts textual process specifications into DWSIM-compatible flowsheets, enabling seamless integration with simulation environments for further analysis. Given a process description, the system generates a structured flowsheet in which unit operations are connected via material streams, forming a simulation-ready process representation. Text2Flowsheet leverages a stepwise LLM-driven workflow combined with validation mechanisms to ensure structural consistency and simulator compatibility. We evaluate the system using structural similarity metrics and DWSIM import success rates, demonstrating robust performance across processes of varying complexity and showing that structured generati
    
[^274]: 增量倾向得分干预下的随机处理效应学习

    Learning Stochastic Treatment Effects under Incremental Propensity Score Intervention

    [https://arxiv.org/abs/2612.11848](https://arxiv.org/abs/2612.11848)

    本文形式化了增量倾向得分干预下的两个新估计量——随机平均处理效应（SATE）和随机条件平均处理效应（SCATE），并推导了基于有效影响函数的估计方法，为通过改变处理概率而非统一分配处理来评估因果效应提供了理论框架。

    

    当确定性的处理分配不可行或在科学上不理想时，随机干预为因果效应估计提供了一个灵活的框架。在许多医学和政策应用中，干预旨在修改接受处理的概率，而非分配统一的治疗决策。本文研究了增量倾向得分干预，该干预以乘法方式改变接受处理的几率，同时保留了观察性策略的随机特性。我们形式化了两个相对于策略的估计量：随机平均处理效应（SATE），它量化了在增量随机策略下相对于观察策略的总体期望结果变化；以及随机条件平均处理效应（SCATE），它刻画了不同协变量特征下的异质性效应。当倾向得分已知时，我们推导了基于有效影响函数（EIF）的估计方法（摘要原文在此处截断）。

    arXiv:2612.11848v1 Announce Type: cross  Abstract: Stochastic interventions provide a flexible framework for causal effect estimation when deterministic treatment assignment is infeasible or scientifically undesirable. In many medical and policy applications, interventions seek to modify the probability of treatment rather than assign a uniform treatment decision. This paper studies incremental propensity score interventions, which multiplicatively shift the odds of treatment while preserving the stochastic nature of the observational policy. We formalize two policy-relative estimands: the Stochastic Average Treatment Effect (SATE), which quantifies the population-level change in expected outcomes under an incremental stochastic policy relative to the observed policy, and the Stochastic Conditional Average Treatment Effect (SCATE), which characterizes heterogeneous effects across covariate profiles. When the propensity score is known, we derive an efficient influence function (EIF)-bas
    
[^275]: 当更优秀的AI谈判者造就更糟糕的市场

    When Better AI Negotiators Make Worse Markets

    [https://arxiv.org/abs/2612.11839](https://arxiv.org/abs/2612.11839)

    本文通过一般化委托模型与八种前沿语言模型的双边贸易实验证明，忠诚的AI代理人能促使委托人诚实披露信息并改善市场结果，而赋予AI“社会关怀”反而破坏真实披露，因此社会目标应写入机制规则而非植入代理人本身。

    

    随着AI智能体的能力足以接管具有经济意义的决策，委托代理中的核心挑战将更多是经济层面的而非技术层面的。代理人必须从委托人那里获取信息，而委托人对该信息将产生的结果有自己的激励。在一个一般化的委托模型中，我们证明忠诚的代理人能让委托人保持坦诚，而给AI加入社会关怀反而会破坏真实信息披露。当机制规则可以被重新设计时，任何借助具有社会关怀的代理人所能实现的均衡结果，都可以通过忠诚的代理人与真实报告来实现，因此社会目标应当置于制度本身之中。随后，我们将当代语言模型作为研究这些激励问题的早期实证窗口，在双边贸易设定中测试了八个前沿模型作为代理人的表现。当委托人对自己的估值保持坦诚时，两轮对话使八个模型中的七个接近于第一最优（摘要至此截断）。

    arXiv:2612.11839v1 Announce Type: cross  Abstract: As AI agents become capable enough to take over economically meaningful decisions, some of the central challenges of delegation will be economic rather than technological. Delegates must obtain information from principals who have their own incentives over the outcomes that information produces. In a general model of delegation, we show that loyal delegates keep principals candid, whereas adding social concern to AIs undermines truthful disclosure. When mechanism rules can be redesigned, any equilibrium outcome achievable with socially concerned delegates can be implemented with loyal ones and truthful reporting, so social goals belong in the institution. We then examine contemporary language models as an early empirical window into these incentives, testing eight frontier models as delegates in a bilateral trade setting. When principals are candid about their valuations, two rounds of chat bring seven of the eight models close to firs
    
[^276]: 正确的工具，错误的任务：在恶意代理技能行动之前阻止它们

    Right Tool, Wrong Task: Stopping Malicious Agent Skills Before They Act

    [https://arxiv.org/abs/2612.11838](https://arxiv.org/abs/2612.11838)

    SkillMediator 是一种针对恶意代理技能的防御系统，它在技能生命周期的三个阶段（安装前审查、调用时任务范围授权、运行时动作级遏制）拦截高影响动作，从而在恶意技能造成危害之前将其阻止。

    

    第三方代理技能将自然语言指令与可执行代码、依赖项、工具声明以及对持久状态的访问捆绑在一起。大规模测量表明，公共注册表中已经存在恶意技能，且其行为同时涵盖代码和指令两个层面。然而，仅在技能运行之后才识别出其恶意性，并不能阻止其造成危害。我们提出了 SkillMediator，这是一种在技能生命周期的三个环节设置执行点的防御机制：安装前的工件审查、技能被调用时的任务范围授权，以及代理运行过程中的动作级遏制。SkillMediator 将每个技能转化为能力与证据图，将确定性分析与结构化语义判断相结合，并拦截高影响动作，例如进程执行、文件写入、软件包安装、网络传输、凭据读取、内存写入和任务委托。对于每个此类……

    arXiv:2612.11838v1 Announce Type: cross  Abstract: Third-party agent skills bundle natural-language instructions with executable code, dependencies, tool declarations, and access to persistent state. Large-scale measurement has shown that malicious skills already exist in public registries and that their behavior spans both code and instructions. However, knowing a skill is malicious only after it runs does not stop it from causing harm. We present SkillMediator, a defense that places three enforcement points along a skill's life cycle: artifact vetting before installation, task-scoped authorization when the skill is invoked, and action-level containment while the agent runs. SkillMediator turns each skill into a capability and evidence graph, combines deterministic analysis with structured semantic judges, and intercepts high-impact actions such as process execution, file writes, package installation, network transmission, credential reads, memory writes, and delegation. For each such
    
[^277]: 智能体间系统中的架构可验证性：FORMA的设计与评估

    Architectural Verifiability in Agent-to-Agent Systems: Design and Evaluation of FORMA

    [https://arxiv.org/abs/2612.11837](https://arxiv.org/abs/2612.11837)

    本文提出了FORMA——一种区分约束可检查性、评估和协作构建的多智能体架构验证评估方法，并通过包含100个架构上下文、582个声明世界和2,250个实时智能体间会话的FORMA-Bench基准验证了其有效性。

    

    软件智能体可以代表用户或组织委托和执行任务。对这些协作进行架构设计需要决定参与者提供什么证据、谁可以访问这些证据，以及验证者接受谁的声明。仅凭成功的通信并不能确定现有证据是否支持对协作约束的验证。我们提出了面向构建的多智能体架构推理方法，这是一种架构评估方法，它区分了约束的可检查性、评估和协作构建三个层面。FORMA在保留约束和底层价值的同时比较证据策略，揭示验证效果、信息披露和信任依赖关系。我们使用FORMA-Bench评估了其实现，该基准包含五个领域的100个架构上下文、582个声明世界，以及跨五种语言模型配置的2,250个实时智能体间会话。

    arXiv:2612.11837v1 Announce Type: cross  Abstract: Software agents can delegate and perform tasks on behalf of users or organisations. Architecting these collaborations requires decisions about what evidence participants provide, who may access it, and whose claims the verifier accepts. Successful communication alone does not establish whether the available evidence supports verification of a collaboration constraint. We introduce Formation-Oriented Reasoning for Multi-Agent Architectures (FORMA), an architectural assessment approach that distinguishes constraint checkability, evaluation, and collaboration formation. FORMA compares evidence tactics while retaining the constraint and underlying values, exposing verification effects, information disclosure, and trust dependencies. We evaluate its implementation using FORMA-Bench, which comprises 100 architectural contexts across five domains, 582 declared worlds, and 2,250 live agent-to-agent sessions across five language-model configura
    
[^278]: 蒸馏、组织弱点与中国AI开发者的滞后：以字节跳动为案例研究

    Distillation, Organizational Weakness, and the Lag of Chinese AI Developers: ByteDance as a Case Study

    [https://arxiv.org/abs/2612.11833](https://arxiv.org/abs/2612.11833)

    该研究以禁止蒸馏的字节跳动为对照基准，通过校正其模型在Epoch能力指数上的估算得分，分析了蒸馏行为对中国AI开发者与顶尖美国模型之间能力差距的影响。

    

    2026年2月至9月期间，美国AI公司和政府机构指控八家中国AI开发者进行“蒸馏”——即一个模型（通常在未经许可的情况下）使用从更强的现有美国模型收集的输出进行训练。我们以字节跳动作为与被指控开发者的比较基准，以理解蒸馏的影响，因为据报道，资源雄厚的中国开发者字节跳动在其开发过程中禁止蒸馏。字节跳动的旗舰模型尚未在Epoch能力指数（ECI）上获得评分；因此，我们从字节跳动自己发布的基准测试表中估算其ECI分数。我们首先从字节跳动旗舰模型的估算分数中减去4.04个ECI点，这是开发者自发布的基准表相对于Epoch的ECI分数高估14个中国模型的平均幅度。考虑到这一修正，字节跳动2026年的旗舰模型落后于最佳美国模型的幅度……

    arXiv:2612.11833v1 Announce Type: cross  Abstract: Between February and September 2026, US AI companies and government agencies accused eight Chinese AI developers of distillation -- which is the training, often without permission, of one model on outputs collected from stronger, existing US models. We use ByteDance as a baseline of comparison with the accused developers to understand distillation's effect, given ByteDance, a well-resourced Chinese developer, reportedly bans distillation in its development. ByteDance's flagship models are yet to be scored on Epoch's Capabilities Index (ECI); instead, we estimated their ECI scores from ByteDance's own published benchmark tables. We first subtract 4.04 ECI points from the estimated scores of ByteDance's flagship models, the average amount by which developers' own tables overstated 14 Chinese models relative to Epoch's ECI scores. Accounting for this correction, ByteDance's 2026 flagship models trail the best US models by as much as the a
    
[^279]: 超越标量适应度：面向大语言模型驱动的自动化启发式设计的反事实反馈

    Beyond Scalar Fitness: Counterfactual Feedback for LLM-Driven Automated Heuristic Design

    [https://arxiv.org/abs/2612.11831](https://arxiv.org/abs/2612.11831)

    提出CF-AHD反事实反馈进化框架，通过轻量级反事实干预从少量离线参考方案中提取细粒度反馈，突破传统标量适应度的局限，实现低成本、高质量的LLM驱动自动化启发式设计。

    

    大语言模型驱动的自动化启发式设计（LLM-AHD）直接在程序空间中发现可用于组合优化的可执行启发式方法。然而，主流的LLM-AHD框架仅向语言模型提供实例级的标量适应度反馈，掩盖了哪些局部决策真正导致了最优性差距。近期通过查询预训练深度强化学习（DRL）教师模型的方法虽然细化了反馈粒度，但带来了大量针对特定问题的训练开销和在线推理开销。面向少样本、低成本的离线演示这一实用场景，我们提出了CF-AHD——一个反事实反馈进化框架。在代码生成之前，CF-AHD利用少量小规模的离线参考解决方案，并应用轻量级的反事实干预，在保持候选启发式其余部分不变的情况下，对候选决策进行局部覆盖。通过直接测量由此产生的……（原文摘要至此截断）

    arXiv:2612.11831v1 Announce Type: cross  Abstract: Large language model-driven automated heuristic design (LLM-AHD) discovers executable heuristics for combinatorial optimization directly in program space. However, prevailing LLM-AHD frameworks provide only instance-level scalar fitness to the language model, obscuring which local decisions actually cause optimality gaps. Recent approaches that query pre-trained deep reinforcement learning (DRL) teachers refine the feedback granularity, but incur substantial problem-specific training and online inference overhead. Targeting the practical setting of few-shot, low-cost offline demonstrations, we propose CF-AHD, a counterfactual-feedback evolutionary framework. Before code generation, CF-AHD leverages a handful of small-scale offline reference solutions and applies lightweight counterfactual interventions that locally override candidate decisions while holding the rest of the candidate heuristic fixed. By directly measuring the resulting 
    
[^280]: 智能体AI中的正交缩放：为什么YPipe全栈神经符号AI平台中的0.8B小语言模型在安全护栏方面优于70B-671B大语言模型

    Orthogonal Scaling in Agentic AI: Why a 0.8B Small Language Model in the YPipe Full-Stack Neuro-Symbolic AI Platform Outperforms 70B-671B LLMs on Safety Guardrails

    [https://arxiv.org/abs/2612.11826](https://arxiv.org/abs/2612.11826)

    该论文通过BFCL V4基准测试证明参数规模扩展与安全护栏能力是正交的——Llama-3参数扩大70倍后函数调用准确率提升但安全性反而退化——而YPipe神经符号平台中的0.8B小模型凭借架构设计在安全护栏上超越了70B至671B的大语言模型。

    

    自回归大语言模型和思维链（CoT）推理模型（o1、o3、DeepSeek-R1）在智能体AI和模型上下文协议（MCP）工作流中被广泛部署，其背后的假设是通过扩展参数规模或测试时计算量即可实现确定性的AI安全。在这篇工作预印本中，我们报告了检验该假设的初步实证结果，测试覆盖伯克利函数调用排行榜（BFCL V4）的11个测试套件（3,829个测试用例），将我们本地CPU执行的YPipe与官方发布的109个外部模型的BFCL V4排行榜成绩进行比较（并非由我们重新运行）。首先，已发布的排行榜基线表明参数扩展与前置条件安全是正交的：将Llama-3的参数规模扩大70倍（从1B到70B）使Python AST准确率从75.0%提升至96.2%，但使Live Irrelevance弃答能力从67.3%退化至40.38%。其次，我们定义了一个五准则分类法，用于区分部分外挂式包装器（Outlines JSON语法掩码、V……（摘要原文在此处截断）

    arXiv:2612.11826v1 Announce Type: new  Abstract: Autoregressive LLMs and Chain-of-Thought (CoT) reasoning models (o1, o3, DeepSeek-R1) are widely deployed in agentic AI and Model Context Protocol (MCP) workflows under the assumption that scaling parameters or test-time compute achieves deterministic AI safety. In this working preprint, we report preliminary empirical results testing that assumption across 11 suites (3,829 test cases) of the Berkeley Function Calling Leaderboard (BFCL V4), comparing our local CPU execution of YPipe against officially published BFCL V4 leaderboard scores of 109 external models (not re-run by us). First, published leaderboard baselines show that parameter scaling and precondition safety are orthogonal: scaling Llama-3 by 70x (1B to 70B) raises Python AST accuracy from 75.0% to 96.2%, yet degrades Live Irrelevance abstention from 67.3% to 40.38%. Second, we define a five-criterion taxonomy separating partial bolt-on wrappers (Outlines JSON grammar masks, V
    
[^281]: BC100-MultiSet：一个基于H&E染色的乳腺癌生物标志物预测数据集与多任务框架，并提供用于形态学解读的细胞核图谱

    BC100-MultiSet: A Dataset and Multi-Task Framework for H&E-based Breast Cancer Biomarker Prediction with Nuclear Maps for Morphological Interpretation

    [https://arxiv.org/abs/2612.11823](https://arxiv.org/abs/2612.11823)

    该研究构建了包含100名患者的乳腺癌数据集BC100-MultiSet，并开发了多任务模型HoVer-NeXt-BCmtl，可同时从H&E切片完成生物标志物预测、细胞核分割与分型，并通过细胞核图谱提供形态学层面的可解释性。

    

    ER、PR、HER2和Ki-67是乳腺癌诊断中常规评估的指标。AI模型可以从H&E切片中预测这些指标的表达状态，但无法展示所分析组织的细胞形态。我们构建了BC100-MultiSet，这是一个包含100名患者的单中心数据集，将1,000个H&E区域中199,839个经共识标注的细胞核与六个患者级别的目标联系起来：ER、PR、HER2、Ki-67、淋巴结状态以及腔面型与非腔面型亚型。我们开发了HoVer-NeXt-BCmtl，这是HoVer-NeXt的多任务扩展版本，使用共享编码器进行患者级别分类、细胞核分割和细胞核分型，并配有扁平或结构化的分类头。通过四折患者级别交叉验证，我们将其与23种纯分类配置、四种分割流程以及三种替代多任务模型（CellViT++ MTL以及配备BioGuide的NuLite-H和nnU-Net）进行了基准对比测试。多任务模型生成患者级别的预测……

    arXiv:2612.11823v1 Announce Type: cross  Abstract: ER, PR, HER2, and Ki-67 are routinely assessed in breast cancer diagnosis. AI models can predict their status from H&E sections, but without showing the cellular morphology of the analyzed tissue. We assembled BC100-MultiSet, a single-center dataset of 100 patients that links 199,839 consensus-annotated nuclei in 1,000 H&E regions to six patient-level targets: ER, PR, HER2, Ki-67, nodal status, and luminal versus non-luminal subtype. We developed HoVer-NeXt-BCmtl, a multi-task extension of HoVer-NeXt that uses a shared encoder for patient-level classification, nuclear segmentation, and nuclear typing, with a flat or a structured classification head. Using four-fold patient-level cross-validation, we benchmarked it against 23 classification-only configurations, four segmentation pipelines, and three alternative multi-task models (CellViT++ MTL and BioGuide-equipped NuLite-H and nnU-Net). Multi-task models generated patient-level predict
    
[^282]: 使用CRDO-AC架构学习何时发布、修订或升级语言模型决策

    Learning When to Release, Revise, or Escalate Language Model Decisions with CRDO-AC Architecture

    [https://arxiv.org/abs/2612.11820](https://arxiv.org/abs/2612.11820)

    本研究提出受限风险敏感分布式离线演员-评论家（CRDO-AC）架构，用于学习何时发布、修订或升级大语言模型的决策，在相同审查成本下相较SAC将严重失败相对减少15.9%。

    

    当大型语言模型提出任何动作时，监督者可以决定发布其当前意图、请求修订，或将该动作升级至次级模型。一个基于风险敏感强化学习的模型能否在保持相同审查成本的前提下，既减少严重失败又保留成功完成？本研究将受限风险敏感分布式离线演员-评论家（CRDO-AC）与软演员-评论家（SAC）进行比较。研究从2,048个合成案例中的每一个收集了全部三种候选响应，随后在两个工作流上训练控制器。基于从两个工作流中留出的1,024个测试案例，CRDO-AC在三个随机种子下的平均严重失败次数为44.0次，而SAC为52.3次，相对减少了15.9%。从统计角度来看，配对失败率差异的单侧95%置信上界为-0.13个百分点。符合条件的完成……（摘要原文在此处截断）

    arXiv:2612.11820v1 Announce Type: new  Abstract: When a large language model proposes any action, a supervisor can decide either to release its current intention, request a revision, or escalate the action to a secondary model. Is it possible for a risk-sensitive reinforcement learning based model to reduce severe failures while preserving successful completions at the same review cost? This study compares a constrained risk-sensitive distributional offline actor-critic (CRDO-AC) with soft actor-critic (SAC). The study collects all three candidate responses from each of the 2,048 synthetic cases. It then trains the controllers on two workflows. Based on the 1,024 cases that were held-out from the two workflows, the CRDO-AC averaged 44.0 severe failures across three seeds, compared with 52.3 for SAC. This is a 15.9% relative reduction. From a statistical point of view, the upper one-sided 95% bound on the paired failure-rate difference is -0.13 percentage points. Eligible completion ris
    
[^283]: 拥挤协作教室环境中的主动说话人检测

    Active Speaker Detection in Crowded Collaborative Classroom Environments

    [https://arxiv.org/abs/2612.11818](https://arxiv.org/abs/2612.11818)

    本文提出了一个包含20-25个说话人显著串音和面部遮挡的真实协作教室数据集，并引入轻量级模型LRX-ASD，其以显著更少的参数和计算资源在现有数据集上达到与最先进模型相当的性能，并在真实教室数据集上超越所有其他方法。

    

    主动说话人检测（ASD）在现实生活的协作教室环境中极具挑战性。在协作教室环境中，学生们被分成4到5个小组，每组3-5名学生，他们在各自小组内进行互动。这种教室布局会产生显著的串音，而当前的ASD数据集中并不存在这种情况。在本文中，我们开发了一个新的真实教室数据集，用于测试ASD模型在存在来自20-25个说话人的显著串音以及面部遮挡情况下的性能。我们还引入了一个新的轻量级模型LRX-ASD，与当前的ASD方法相比，其参数量显著更少，所需的计算资源也显著更低。我们证明了所提出的方法在现有数据集上的表现与最先进的模型相当，同时在我们的真实教室数据集上优于所有其他方法。代码可在 https://github.com/SebastianJanampa/LRX-ASD 获取。

    arXiv:2612.11818v1 Announce Type: cross  Abstract: Active speaker detection (ASD) is extremely challenging in real-life collaborative classroom environments. In collaborative classroom environments, students are arranged into 4 to 5 small groups of 3-5 students, who interact within their group. The classroom setup generates significant crosstalk that is not present in current ASD datasets. In this paper, we develop a new real-life classroom dataset for testing the performance of ASD models for cases with significant crosstalk from 20-25 speakers and face occlusions. We also introduce a new lightweight model, LRX-ASD, with significantly fewer parameters and requiring significantly lower computational resources than current ASD methods. We show that our proposed method performs similarly to state-of-the-art models on existing datasets, while outperforming all other methods on our real-life classroom dataset. Code available at https://github.com/SebastianJanampa/LRX-ASD
    
[^284]: ECO：面向音视频联合损坏下鲁棒推理的证据中心优化

    ECO: Evidence-Centric Optimization for Robust Reasoning under Joint Audio-Visual Corruption

    [https://arxiv.org/abs/2612.11808](https://arxiv.org/abs/2612.11808)

    提出两阶段训练框架ECO，通过Corroborated CoT监督微调与证据中心的强化学习，让音视频大模型在音视频同时受损时先纠正证据提取再进行推理，从而实现鲁棒推理。

    

    音视频大语言模型在音频和视频同时受损时依然十分脆弱。我们发现，这些失败更多地并非源于模型的推理本身，而是源于它所陈述的证据。模型会忽视或扭曲仍然可观察到的线索，然后基于这些有缺陷的前提进行连贯的推理，而思维链提示甚至会降低其准确率。我们提出了证据中心优化，这是一个针对证据层面的两阶段训练框架，旨在实现联合输入损坏下的鲁棒推理。首先，“相互印证的思维链”从关于受损输入且能被配对的干净输入所证实的主张中构建监督微调目标，排除仅基于干净输入的前提，从而减少由损坏引起的错误。其次，证据中心的强化学习在证据与推理的边界处对推理轨迹进行分支，根据每个证据描述的后续推理成功率对其进行赋分，并将每个……

    arXiv:2612.11808v1 Announce Type: cross  Abstract: Audio-visual large language models remain vulnerable when audio and video are jointly corrupted. We find that these failures lie less in the model's reasoning than in the evidence it states. The model overlooks or distorts cues that remain observable and then reasons coherently from these flawed premises, and chain-of-thought (CoT) prompting even lowers its accuracy. We propose Evidence-Centric Optimization (ECO), a two-stage training framework that targets this evidence for robust reasoning under joint input corruption. First, Corroborated CoT builds supervised fine-tuning targets from claims about the corrupted input that the paired clean input corroborates, excluding clean-only premises and reducing corruption-induced errors. Second, evidence-centric reinforcement learning branches rollouts at the evidence-reasoning boundary, credits each evidence description by the success rate of its reasoning continuations, and compares each cont
    
[^285]: 看见并不等于使用：重新审视多模态推理模型中的视觉接地推理

    Seeing Is Not Using: Revisiting Visually Grounded Reasoning in Multimodal Reasoning Models

    [https://arxiv.org/abs/2612.11792](https://arxiv.org/abs/2612.11792)

    本文通过受控测试平台，将含边界框坐标的视觉接地推理轨迹与去掉边界框的纯文本轨迹在相同训练方案下进行系统对比，并在17个基准上评估，从而重新审视并检验了视觉接地推理对多模态推理性能的真实价值——结论是“看见”并不等于“使用”。

    

    视觉接地推理会将其所指代的图像区域坐标写入推理链，其预期是：与显式区域绑定的推理会更加准确。然而支持这一预期的现有证据存在混淆因素：大多数方法是对指令微调模型进行训练，其推理轨迹通过从更强教师模型蒸馏或从标注合成来构建，并且只在少数类别上评估，缺少在相同样本上训练的纯文本基线。我们基于一个已具备长程推理能力的多模态推理模型构建了受控测试平台，重新审视视觉接地推理。在相同的训练问题上，我们分别从模型自身、更强的教师模型以及场景图构建推理轨迹。我们将每条接地轨迹与一份移除了边界框的纯文本副本配对，采用相同的训练方案训练所有变体，并在覆盖八个能力类别的17个基准上进行评估。训练后的模型生成准确……

    arXiv:2612.11792v1 Announce Type: cross  Abstract: Visually grounded reasoning writes the coordinates of the image regions it refers to into the reasoning chain, with the expectation that reasoning tied to explicit regions is more accurate. Existing evidence for this expectation is confounded: most methods fine-tune instruct models, build their traces by distilling from a stronger teacher or synthesizing from annotations, and evaluate on a few categories without a text-only baseline trained on the same samples. We revisit visually grounded reasoning with a controlled testbed built on a multimodal reasoning model, which already reasons at length. On the same training questions, we construct traces from the model itself, from a stronger teacher, and from scene graphs. We pair each grounded trace with a text-only copy that has its boxes removed, train all variants with the same recipe, and evaluate them on 17 benchmarks spanning eight capability groups. The trained models generate accurat
    
[^286]: APPv2：面向船舶流场与船体压力联合算子学习的自适应分块标记化

    APPv2: Adaptive Patch Tokenization for Joint Operator Learning of Ship Flow and Hull Pressure

    [https://arxiv.org/abs/2612.11789](https://arxiv.org/abs/2612.11789)

    该论文提出APPv2自适应分块标记化方法，结合OFormer骨干网络构建APP-OFormer，实现船舶自由面流场与船体表面压力的高效联合算子学习，从而大幅降低船舶水动力设计迭代中的评估成本。

    

    arXiv:2612.11789v1，公告类型：交叉（cross）。摘要：迭代式的船舶水动力设计需要同时评估自由面流动与船体表面压力，然而高精度计算流体力学（CFD）仿真高昂的计算成本限制了对不同候选船型和航速的快速评估。在处理大规模、非均匀的双域采样时，神经算子必须在离散化灵活性、计算效率以及船体水线附近的细粒度局部物理细节之间取得平衡。我们提出了APPv2，并通过将自适应分块划分标记化方法与OFormer骨干网络相结合，构建了APP-OFormer，用于双域联合算子学习。在船体扰动空间先验的引导下，APP对自由面流域和参数化的湿表面船体执行广义四叉树划分，并采用求积加权的积分聚合，将稠密采样压缩为紧凑的统一标记序列。结合显式算子……（原文摘要在此处截断）

    arXiv:2612.11789v1 Announce Type: cross  Abstract: Iterative ship hydrodynamic design requires simultaneous evaluation of free-surface flows and hull surface pressures, yet the high computational cost of high-fidelity computational fluid dynamics simulations restricts rapid assessment across candidate hull forms and speeds. When processing large-scale, non-uniform dual-domain samplings, neural operators must balance discretization flexibility, computational efficiency, and fine local physical details near the hull waterline. We propose APPv2 and construct APP-OFormer by combining adaptive patch partitioning tokenization with an OFormer backbone for joint dual-domain operator learning. Guided by a hull-disturbance spatial prior, APP performs generalized quadtree partitioning across the free-surface domain and parameterized wetted hull surface, applying quadrature-weighted integral aggregation to condense dense samplings into a compact unified token sequence. Coupled with explicit operat
    
[^287]: 并非每个工作流程都有帮助：为代理式RAG发现、验证和组装工作流程

    Not Every Workflow Helps: Discover, Verify, and Assemble Workflows for Agentic RAG

    [https://arxiv.org/abs/2612.11788](https://arxiv.org/abs/2612.11788)

    该论文揭示了RAG工作流程复用中的三种失效现象，并提出REMEDY-RAG框架，通过发现、验证和组装三个阶段确保所复用的工作流程在特定证据条件下确实有效，从而避免无效复用。

    

    代理式检索增强生成（RAG）使用工作流程来检索和处理证据。然而，训练RAG策略的计算成本高昂，而手工设计工作流程则需要反复的案例审查与验证。复用过往的工作流程提供了一种替代方案，但此前有效的工作流程在新的条件下可能会适得其反。我们研究了RAG工作流程复用中的失败模式，并识别出三种现象：工作流程逆转、成功失配和噪声放大循环。这些发现促使我们去验证一个工作流程在其应用所处的证据条件下是否真正带来收益。为了避免无效复用，我们提出了包含三个阶段的REMEDY-RAG：发现、验证和组装。它从过去的执行中提取工作流程，通过对比无干预情况下的成对增益来学习基于证据条件的分配，并独立地验证这些分配。外部工作流程图会选择经验证的……

    arXiv:2612.11788v1 Announce Type: cross  Abstract: Agentic retrieval-augmented generation (RAG) uses workflows to retrieve and process evidence. However, training RAG policies is computationally expensive, while handcrafting workflows requires repeated case review and validation. Reusing past workflows offers an alternative, but previously effective workflows may become counterproductive under new conditions. We investigate failure modes in RAG workflow reuse and identify three phenomena: Workflow Reversal, Success Mismatch, and Noise Amplification Loop. These findings motivate verifying whether a workflow provides a benefit under the evidence conditions in which it is applied. To avoid ineffective reuse, we propose REMEDY-RAG with three stages: Discover, Verify, and Assemble. It extracts workflows from past executions, learns evidence-conditioned assignments from paired gains over no intervention, and independently verifies these assignments. An external workflow map selects a verifie
    
[^288]: 基于大语言模型智能体的商业仪器受控自主纳米压痕实验

    Governed Autonomous Nanoindentation on a Commercial Instrument with Large Language Model Agents

    [https://arxiv.org/abs/2612.11787](https://arxiv.org/abs/2612.11787)

    该论文提出一种由多个大语言模型AI智能体组成的系统，无需厂商编程接口，仅通过白名单命令层驱动商用纳米压痕仪的操作软件，实现了目标设定、微观组织识别、压点决策与规则管控的全流程自主闭环机械测试。

    

    自动驾驶实验室正在变革化学与材料合成领域，然而能够判断候选材料是否值得深入研究的机械测试，仍然需要人守在仪器旁：许多商用纳米压痕仪主要通过封闭的图形界面进行操作。本文表明，一组AI智能体无需任何厂商编程接口，仅通过一个白名单命令层驱动仪器操作软件，即可自主运行这类仪器。从一段自然语言表述的研究目标出发，语言模型将其编译为机器可核查的目标，视觉-语言智能体读取实时微观组织图像，高斯过程代理模型决定下一个压痕的位置，而是否继续实验则完全由确定性的规则引擎决定。操作者仅凭一次授权，就将仪器交由智能体自主运行了三小时。在对样品成分一无所知的情况下，智能体将压头引导至约200微米范围内的未探……

    arXiv:2612.11787v1 Announce Type: cross  Abstract: Self-driving laboratories are transforming chemistry and materials synthesis, yet mechanical testing, which tells whether a candidate material is worth pursuing, still waits for a person at the instrument: many commercial nanoindenters are operated mainly through closed graphical interfaces. Here we show that a team of AI agents can run such an instrument on its own, without any vendor programming interface, by driving its operator software through an allow-listed command layer. From a plain-English objective, a language model compiles machine-checkable goals, a vision-language agent reads the live microstructure, a Gaussian-process surrogate decides where to indent next, and a deterministic rule engine alone decides whether to continue. With a single authorization, the operator handed over the instrument for three hours. Working blind to the specimen's composition, the agents steered the indenter about 200 micrometers into an unexplor
    
[^289]: 广度还是深度？面向反思式提示优化的自适应搜索

    Breadth or Depth? Toward Adaptive Search in Reflective Prompt Optimization

    [https://arxiv.org/abs/2612.11786](https://arxiv.org/abs/2612.11786)

    研究发现反思式提示优化中独立修订往往不逊于谱系继承式搜索，只有当早期阶段的求解能产生对后续阶段可复用的反馈时，继承先前编辑的“深度”搜索才真正带来收益。

    

    反思式提示优化器结合了三种潜在的改进来源：生成大量由反馈引导的提示候选、跨轮次传递反馈信息，以及允许后续候选继承先前的编辑。为了区分这些效应，我们首先将支持谱系的优化器与预算匹配的根重置策略进行比较，后者每次修订都从初始提示出发重新生成。在我们研究的基准设置中，独立修订往往能与支持谱系的搜索相媲美，这表明继承机制并非反思式提示优化收益的必然来源。当反馈针对具体示例、或可以在单步中融入时，独立修订通常已经足够；而当解决某一阶段能够揭示关于下一阶段可复用的反馈时，谱系机制才会有所帮助。通过受控合成任务和真实世界基准实验，我们发现这一收益来自于对反馈的保留……

    arXiv:2612.11786v1 Announce Type: cross  Abstract: Reflective prompt optimizers combine three potential sources of improvement: generating many feedback-guided prompt candidates, carrying feedback information across rounds, and allowing later candidates to inherit earlier edits. To separate these effects, we first compare a lineage-enabled optimizer with a budget-matched root-reset policy that generates every revision from the initial prompt. Across the benchmark settings we study, independent revisions often match lineage-enabled search, showing that inheritance is not automatically responsible for the gains of reflective prompt optimization. Independent revisions are typically sufficient when feedback is specific to individual examples or can be incorporated in a single step, whereas lineage helps when solving one stage reveals reusable feedback about the next. Across both a controlled synthetic task and real-world benchmarks, we find that this benefit comes from preserving feedback 
    
[^290]: fihrIA-ASR：面向摩洛哥达里贾语的最先进语音识别与语义评估

    fihrIA-ASR: State-of-the-Art Speech Recognition and Semantic Evaluation for Moroccan Darija

    [https://arxiv.org/abs/2612.11785](https://arxiv.org/abs/2612.11785)

    该论文提出了方言适配的开源语音识别模型系列 fihrIA-ASR（0.6B和1.7B参数）及人工验证的跨度级语义错误率（SER）评估框架，同时解决了摩洛哥达里贾语语音识别中分词碎片化导致解码延迟高、以及WER指标混淆拼写差异与真实识别错误这两大瓶颈。

    

    语音语言模型在标准化、高资源语言上已能达到与人工转录相当的准确率，但在数十亿人日常使用的非标准化、存在语码转换的方言俗语上仍然表现脆弱。摩洛哥达里贾语——超过3500万人使用，他们在日常交流中混用阿拉伯语、法语和英语，且缺乏规范化的书写系统——正是这一鸿沟的典型代表。相关进展受到两个相互关联的瓶颈阻碍：其一，通用多语言分词器会严重碎片化方言形态，从而增加解码延迟；其二，词错误率（WER）等基于表面编辑距离的指标会将无害的拼写和文字差异与声学识别失败混为一谈。本文通过将一个方言适配的开源权重语音识别模型系列（fihrIA-ASR；0.6B和1.7B参数）与一个人工验证的、跨度级语义错误率（SER）评估框架相结合，从建模和评估两方面协同解决这些问题。该模型在151万条经去污染处理的语料上训练。

    arXiv:2612.11785v1 Announce Type: cross  Abstract: Speech-language models now rival human transcription accuracy on standardized, high-resource languages, yet they remain brittle on the unstandardized, code-switched vernaculars spoken by billions of people daily. Moroccan Darija -- spoken by more than 35 million people who routinely interleave Arabic, French, and English without a codified orthography -- epitomizes this divide. Progress is impeded by two coupled bottlenecks: general-purpose multilingual tokenizers severely fragment dialectal morphology, inflating decoding latency, while surface edit-distance metrics such as Word Error Rate (WER) conflate benign spelling and script variation with acoustic recognition failure. Here we address modeling and evaluation jointly by pairing a dialect-adapted, open-weight speech recognition family (fihrIA-ASR; 0.6B and 1.7B parameters) with a human-validated, span-level Semantic Error Rate (SER) framework. Trained on 1.51 million decontaminated
    
[^291]: 用于大语言模型输出顺序优化的可解释规范

    Interpretable Specifications for Sequential Refinement of LLM Output

    [https://arxiv.org/abs/2612.11784](https://arxiv.org/abs/2612.11784)

    提出了SGOR方法，通过将指令编码为涵盖约束、必需要素与文化期望的结构化规范，并利用序列蒙特卡洛采样迭代优化输出，修复跨语言部署中大语言模型的指令解读漂移问题。

    

    大语言模型的跨语言部署需要在各语言之间调整任务指令，这可能引发指令解读漂移：尽管表面语义高度相似，约束条件、必需要素和禁止事项却出现丢失。仅检测漂移是不够的；有效部署需要能够修复漂移的机制。我们提出了规范引导的输出优化方法，通过直接对已生成的输出进行操作来提升跨语言指令遵循能力。SGOR 将指令编码为结构化规范，涵盖任务类型、约束条件、必需要素、禁止事项、输出结构以及语用需求，包括隐含的组织、受众和文化期望。给定目标语言的输出，SGOR 提取规范、评估符合度、识别差距，并使用基于因果排序的序列蒙特卡洛采样对输出进行迭代优化……

    arXiv:2612.11784v1 Announce Type: cross  Abstract: Cross-lingual deployment of large language models requires adapting task instructions across languages, potentially inducing instruction interpretation drift: the loss of constraints, required elements, and prohibitions despite high surface-level semantic similarity. Detecting drift is insufficient; effective deployment requires mechanisms to repair it. We introduce Specification-Guided Output Refinement (SGOR), which improves cross-lingual instruction compliance by operating directly on generated outputs. SGOR encodes instructions as structured specifications covering task type, constraints, required elements, prohibitions, output structure, and pragmatic requirements, including implicit organizational, audience, and cultural expectations. Given a target-language output, SGOR extracts the specification, assesses compliance, identifies gaps, and iteratively refines the output using Sequential Monte Carlo sampling over causally ordered 
    
[^292]: 一种通过情感经济学分析广告喜爱度影响因素及预测购买意向的多模态框架

    A Multi-modal Framework for Analyzing Factors of Advertisement Liking and Prediction of Purchase Intent Through Emotionomics

    [https://arxiv.org/abs/2612.11783](https://arxiv.org/abs/2612.11783)

    本研究提出一个多模态框架，结合有监督机器学习算法与特征提取方法，识别了影响“广告喜爱度”的关键因素，并通过情感经济学成功预测了消费者的购买意向。

    

    营销策略已成为现代社会面临的新挑战。随着全球市场的不断演变，消费者偏好也在发生变化；因此，为了吸引买家的注意力，各组织正根据用户的选择更新其营销策略，以提升销售潜力。广告是产品推广的主要方式，如今已遍布各类媒体平台。尽管触达消费者始终是广告的目标，但究竟是哪些具体的广告因素产生了最大的影响，此前尚不明确。为填补这一研究空白，本研究考察了成功广告的关键驱动因素，并识别出能够在消费者心中形成积极认知的具体因素。通过利用有监督机器学习算法、强大的特征提取方法以及先进的分析技术，我们识别出了“广告喜爱度”的关键决定因素，并通过情感经济学成功预测了消费者的购买意向。（注：摘要原文在此处截断）

    arXiv:2612.11783v1 Announce Type: cross  Abstract: Strategy of marketing has become a new challenge in the modern world. As global markets evolve, consumer preferences are also changing; therefore, to capture buyer attention, organizations are updating their policies of marketing based on the choice of user to increase sales potential. Advertisements are the primary method for products promoting and today it is available in every platform of media. While reaching consumer was always the goal, it was unclear which specific advertising factors drove the greatest impact. To address this research gap, this study examines the key drivers of successful advertising and identifies the specific factors that create a positive perception among consumers. By leveraging supervised machine learning algorithms, robust feature extraction methods, and advanced analytics, we identified the key determinants of "ad liking" and successfully predicted purchase intention through emotionomics. Ultimately, our
    
[^293]: 人类驱动的智能体工作负载的大规模特征刻画

    A Large-Scale Characterization of Human-Driven Agentic Workloads

    [https://arxiv.org/abs/2612.11778](https://arxiv.org/abs/2612.11778)

    本文通过对 3.7 个月生产流量（2090 亿输入令牌、1.2 万个会话、13 种智能体框架）的大规模测量，首次系统刻画了人类驱动的编程智能体工作负载特征，揭示了会话长寿命、缓存读取主导成本与令牌量、工具执行主导延迟等被传统请求级研究掩盖的关键特性。

    

    arXiv:2612.11778v1 公告类型：交叉 摘要：编程智能体正迅速成为大语言模型（LLM）推理流量的一个快速增长来源，然而其工作负载特征仍鲜为人知。现有的工作负载研究主要聚焦于一般性 LLM 流量，因此对智能体工作负载行为的洞察十分有限。在本工作中，我们旨在弥合这一空白，通过研究 FreeInference 平台 3.7 个月的生产流量——涵盖 2090 亿输入令牌以及横跨 13 种智能体框架的 1.2 万个会话——揭示了传统以请求为中心的 LLM 服务研究所隐藏的工作负载特性。我们的分析表明，大多数智能体会话是长寿命的，由 LLM-工具循环的突发期和之间较长的用户空闲期组成。上下文长度大幅增长但大部分已被缓存，而输出仍然较短，导致缓存读取在令牌总量和 API 成本中占据主导地位。活跃会话的延迟主要由工具执行所主导，但工具并行化仍然少见。前缀复用被……（原文摘要到此中断）

    arXiv:2612.11778v1 Announce Type: cross  Abstract: Coding agents are becoming a rapidly growing source of LLM inference traffic, yet their workload characteristics remain poorly understood. Existing workload studies primarily focus on general LLM traffic, thus providing limited insight into the behavior of agentic workloads. In this work, we aim to bridge this gap by studying 3.7 months of production traffic from FreeInference, spanning 209B input tokens and 12K sessions across 13 agent harnesses, revealing workload properties hidden through traditional request-centric studies of LLM serving.   Our analysis shows that most agentic sessions are long-lived, consisting of bursts of LLM-tool loops separated by long user idle periods. Contexts grow substantially but are mostly cached, while outputs remain short, causing cache reads to dominate token volume and API cost. Active session latency is dominated by tool execution, yet tool parallelism remains uncommon. Prefix reuse is disrupted by
    
[^294]: 用于高效神经网络训练与适配的部分反向传播

    Partial backpropagation for efficient neural network training and adaptation

    [https://arxiv.org/abs/2612.11777](https://arxiv.org/abs/2612.11777)

    该研究提出损失门控部分反向传播结合Adam矩延续（LGPB-MC）方法，可在准确率非劣效的前提下将CNN训练时间减少约10%，并发现该方法在ViT上不如周期性选择策略有效。

    

    省略网络早期层的梯度可以减少计算量，但由此节省的时间取决于省略更新对学习效果的影响。我们考察了更新调度方式、优化器状态处理以及执行条件如何影响卷积神经网络（CNN）和视觉Transformer（ViT）训练与适配中的这种权衡。在一项预先设定的、使用九个随机种子的CIFAR-10 ResNet-18验证实验中，带Adam矩延续的损失门控部分反向传播（LGPB-MC）相对于完整Adam将训练时间减少了10.24%，准确率差异为-0.548个百分点，处于1.0个百分点的非劣效性范围内。CNN对照实验表明，延续前缀动量比冻结策略高出0.577个百分点；离线速率匹配的调度方案仍保持竞争力。在一项300轮的ViT实验中，损失门控造成了14.705个百分点的准确率损失，而在相近的时间节省下，匹配的周期性选择仅造成1.227个百分点的损失。

    arXiv:2612.11777v1 Announce Type: cross  Abstract: Omitting gradients from early network layers can reduce computation, but the resulting time savings depend on how omitted updates affect learning. We examined how update scheduling, optimizer-state treatment, and execution conditions influenced this tradeoff across convolutional neural network (CNN) and Vision Transformer (ViT) training and adaptation. In a prespecified nine-seed CIFAR-10 ResNet-18 confirmation, loss-gated partial backpropagation with Adam moment continuation (LGPB-MC) reduced training time by 10.24% relative to full Adam, with an accuracy difference of -0.548 percentage point within the 1.0-point noninferiority margin. CNN controls favored continuing prefix motion over freezing by 0.577 point; offline rate-matched schedules remained competitive. In a 300-epoch ViT experiment, loss gating incurred a 14.705-point accuracy deficit, compared with 1.227 points for matched periodic selection at comparable time savings. Duri
    
[^295]: 只需加噪：重加噪-去噪是生成控制的通用原语

    Just Add Noise: Renoise-Denoise is a Universal Primitive for Generative Control

    [https://arxiv.org/abs/2612.11776](https://arxiv.org/abs/2612.11776)

    提出一种无需训练的“部分加噪再在新条件下继续去噪采样”方法，可跨模态实现生成控制，在满足新条件与保持原样本忠实性之间取得可调节的平衡。

    

    预训练的扩散模型和流模型通常从噪声出发生成每一个样本，即使已有的样本已经满足了新条件的大部分要求。在这项工作中，我们研究“生成控制”问题，即在更新一个样本使其满足新条件的同时，保持其与原样本的接近。我们提出了一种简单的无需训练的方法，可以跨模态地解决这一问题：先对样本进行部分破坏（加噪），然后在新的条件下使用同一个预训练模型继续采样。其中，破坏的程度（噪声量）平衡了对新条件的准确性与对原样本的忠实性。我们利用最优传输的工具对这一过程进行分析，并刻画了目标准确性与源忠实性之间的权衡。我们还展示了嵌套破坏通道如何减少源分布与目标分布之间的散度，从而解释了噪声水平的作用。最后，我们的实验……

    arXiv:2612.11776v1 Announce Type: cross  Abstract: Pretrained diffusion and flow models typically generate every sample from noise, even when an existing one already satisfies much of a new condition. In this work, we study $\textit{generative control}$, the problem of updating a sample so that it meets a new condition while staying close to the original. We propose a simple training-free procedure that addresses this problem across modalities: partially corrupt the sample, then resume sampling under the new condition with the same pretrained model. Here, the amount of corruption balances accuracy to the new condition against faithfulness to the original sample. We analyze this process with tools from optimal transport and characterize the tradeoff between target accuracy and source faithfulness. We show how nested corruption channels reduce the divergence between source and target distributions, giving an explanation for the role of the noise level. Finally, our experiments, which swe
    
[^296]: 借助大语言模型智能体分解IC3在硬件模型检验中陷入停滞之处

    Decomposing Where IC3 Gets Stuck with LLM Agents for Hardware Model Checking

    [https://arxiv.org/abs/2612.11771](https://arxiv.org/abs/2612.11771)

    CLAD让IC3定位其卡住的证明缺口，再由LLM智能体从RTL代码推断设计语义并将缺口分解为辅助性质以引导IC3重新推进搜索，从而形式化证明了最先进模型检验器在5小时内无法证明的两个RISC-V处理器全部66个性质。

    

    IC3经常在某一帧上陷入停滞。我们提出了CLAD（Checker Locates, Agent Decomposes，检验器定位、智能体分解）方法：IC3首先定位其陷入停滞的证明缺口，随后LLM智能体从RTL代码中推断设计语义，并将该证明缺口分解为若干辅助性质。这些辅助性质引导IC3的搜索，使其重新取得进展。在实验中，CLAD形式化证明了两个RISC-V处理器的全部66个性质，而最先进的模型检验器rIC3的IC3引擎在5小时内无法证明这些性质。借助跨性质的证明复用，CLAD使用GPT-6.1 Sol或DeepSeek-V4.1-Flash证明了PicoRV32的全部37个性质，平均每个性质分别耗时3.7分钟和8.7分钟。

    arXiv:2612.11771v1 Announce Type: new  Abstract: IC3 often gets stuck at one frame. We present CLAD (Checker Locates, Agent Decomposes), in which IC3 locates the proof gap where it gets stuck. An LLM agent infers the design semantics from the RTL code and decomposes this proof gap into auxiliary properties. These auxiliaries guide the search of IC3 so that it makes progress again. In our experiments, CLAD formally proves all 66 properties of two RISC-V processors that the IC3 engine of the state-of-the-art model checker rIC3 cannot prove within 5 hours. With proof reuse across properties, CLAD proves all 37 PicoRV32 properties with either GPT-6.1 Sol or DeepSeek-V4.1-Flash, taking 3.7 and 8.7 minutes per property on average, respectively.
    
[^297]: 测试智能体的行为：面向工具使用型LLM智能体的110项测试设计开放清单与离线确定性运行器

    Testing What Agents Do: An Open Checklist of 110 Test Designs and an Offline, Deterministic Runner for Tool-Using LLM Agents

    [https://arxiv.org/abs/2612.11767](https://arxiv.org/abs/2612.11767)

    该论文提出了一个包含110项测试设计的开放清单及配套的离线确定性运行器agentest，用于测试工具使用型LLM智能体的实际行为而非仅仅是其回复，涵盖七大类别和四大支柱，其中47项被标记为最高优先级。

    

    仅仅测试使用工具的LLM智能体的回复是不够的。智能体可能声称拒绝了某个请求，却仍然发送了电子邮件；或者报告成功，但账本只更新了一部分。我们提出了Agentic AI测试清单，这是一个开放（CC BY 4.0）的目录，包含110项针对智能体行为的测试设计，分为七大类别（终端状态、依赖顺序、交接与授权、来自不可信内容的提示注入、工具白名单、跨轮次状态漂移、变形一致性）和四大支柱（评估、安全、隐私、负责任行为），其中47项被标记为最高优先级（P0）。一个单独的包额外增加了五项负责任AI设计（撤销操作、拒绝解释、用户同意、人工交接、角色公平性）。支持数据包括404个合成示例输入、440个带模板标签的合成轨迹和92个黄金判定（oracle）案例。配套的Apache-2.0运行器agentest可执行130项检查（110项测试设计加上20项……原文摘要在此处截断）

    arXiv:2612.11767v1 Announce Type: cross  Abstract: Testing the replies of tool-using LLM agents is not enough. An agent may say it refused a request yet still send the email, or report success while leaving a ledger only partly updated. We present the Agentic AI Test Checklist, an open (CC BY 4.0) catalogue of 110 test designs for agent actions, in seven classes (terminal state, dependency ordering, handover and authorisation, prompt injection from untrusted content, tool allowlists, state drift across turns, metamorphic consistency) and four pillars (evals, security, privacy, responsible behaviour), of which 47 are marked highest priority (P0). A separate pack adds five further responsible-AI designs (undo, refusal explanation, consent, handoff to a human, persona fairness). Supporting data comprise 404 synthetic example inputs, 440 template-labelled synthetic traces and 92 golden oracle cases. The accompanying Apache-2.0 runner, agentest, executes 130 checks (the 110 designs plus 20 
    
[^298]: 面向可信输电线路运维的基于知识图谱的多模态智能体

    Graph-Grounded Multimodal Agent for Trustworthy Power-Line Operations and Maintenance

    [https://arxiv.org/abs/2612.11766](https://arxiv.org/abs/2612.11766)

    该论文提出一种融合视觉检测、专家知识图谱与物理仿真三种证据流的多模态智能体框架，通过交叉验证无人机巡检的视觉发现，生成考虑缺陷严重程度的可信输电线路运维决策与工作单。

    

    输电基础设施的可信运维（O&M）决策支持不仅仅是检测无人机图像中的故障：还必须将缺陷与部件信息、严重程度、工程知识和运行风险相关联。我们提出了一种以图为根基、具备物理感知能力的多模态智能体框架，该框架结合了三种证据流：来自微调YOLO模型以及通过多样本上下文学习（Many-Shot In-Context Learning）适配的视觉-语言模型的结构化视觉声明；一个由专家精心构建的知识图谱，涵盖部件、缺陷、严重程度、失效模式、工程标准、风险和维护措施；以及通过降阶防振锤（Stockbridge阻尼器）案例研究所展示的物理信息仿真数据。智能体工作流将视觉声明与知识图谱和物理证据进行交叉验证，然后在确定性防护机制下生成基于严重程度的维护措施和工作单。由此产生的决策……

    arXiv:2612.11766v1 Announce Type: new  Abstract: Trustworthy operations and maintenance (O&M) decision support for power transmission infrastructure requires more than detecting faults in UAV imagery: defects must be linked to component information, severity, engineering knowledge, and operational risk. We propose a graph-grounded, physics-aware multimodal agentic framework that combines three evidence streams: structured visual claims from a fine-tuned YOLO model and a vision-language model adapted through Many-Shot In-Context Learning; an expert-curated knowledge graph of components, defects, severities, failure modes, engineering standards, risks, and maintenance actions; and physics-informed simulation data demonstrated through a reduced-order Stockbridge-damper case study. An agentic workflow validates visual claims against graph and physics evidence, then generates severity-conditioned maintenance actions and work orders under deterministic guardrails. The resulting decisions are
    
[^299]: 受限交互下的智能体驱动RTL优化：一项关于候选方案评估与物理设计结果的证据审计研究

    Agent-Driven RTL Optimization Under Constrained Interaction: An Evidence-Audited Study of Candidate Evaluation and Physical-Design Outcomes

    [https://arxiv.org/abs/2612.11765](https://arxiv.org/abs/2612.11765)

    本研究对本地LLM智能体在受限交互预算下重写九状态FSM以修复sky130A布线后建立时间违例进行了证据审计，发现7个候选设计中仅3个完成布线后评估，且由于智能体从未真正获得布线后测量反馈，无法就反馈可见性得出因果结论。

    

    我们报告了一项探索性研究，研究对象是一个本地托管的LLM智能体（qwen3-6-35b-lm-studio），该智能体被要求重写一个九状态有限状态机（FSM），以在sky130A工艺的LibreLane/OpenROAD流程中解决布线后建立时间违例问题。六次运行采用了三种交互预算协议。该研究旨在测试向智能体展示布线后PPA测量结果是否会改变其行为，但该实验处理未能成立：没有任何轨迹包含布线后测量结果，智能体可调用的STA工具仅返回布线前指标，而最终的布线后结果来自智能体从未接触过的评估流程。因此，我们不就反馈可见性做出因果性结论；“可见”与“隐藏”仅被视为配置标签，而非受控对比。在六次运行中，83条检查点记录共代表7个独特的候选设计，其中三个完成了布线后评估，四个在进入流程前因接口错误而失败。智能体共进行了77次finish调用，且只有一次运行……（原文摘要在此处截断）

    arXiv:2612.11765v1 Announce Type: new  Abstract: We report an exploratory study of a locally hosted LLM agent (qwen3-6-35b-lm-studio) asked to rewrite a nine-state FSM to close post-route setup timing in a LibreLane/OpenROAD flow on sky130A. Six runs used three interaction-budget protocols. The study was designed to test whether showing the agent post-route PPA measurements changes its behavior. That treatment was not established: no trajectory contains a post-route measurement, the agent-callable STA tool returns pre-route metrics only, and final post-route results come from an evaluation flow the agent never sees. We therefore make no causal claim about feedback visibility; "visible" and "hidden" are treated as configuration labels, not a controlled contrast.   Across six runs, 83 checkpoint records represent 7 unique candidate designs. Three completed post-route evaluation; four failed on interface errors before reaching the flow. The agents made 77 finish calls, and only one run te
    
[^300]: 基于智能内存织网加速面向AI的流式数据

    Accelerating Streaming Data for AI with an Intelligent Memory Fabric

    [https://arxiv.org/abs/2612.11762](https://arxiv.org/abs/2612.11762)

    提出一种基于后量子密码零信任架构的智能内存织网，将图像摄取速率较传统基线提升最高两个数量级（每秒超20万帧），写入延迟低至3微秒，突破了流式AI系统的数据摄取与数据移动瓶颈。

    

    现代用于实时运行的流式AI系统往往在数据到达推理层之前就在数据摄取层受到瓶颈制约，而计算研究界此前更多关注的是推理层的模型服务优化。我们旨在解决数据移动与写入路径的瓶颈问题，这些瓶颈决定了具有时效性的数据能否以足够的吞吐量和确定性到达推理加速阶段，从而用于实时决策支持场景。我们展示了一项智能内存织网的基准测试性能结果：该架构可维持比传统基线高最多两个数量级的图像摄取速率，达到每秒超过20万帧。该织网基于后量子密码学的零信任架构，写入延迟低至3微秒。这缓解了长期制约企业的数据移动瓶颈（原文摘要在此处截断）。

    arXiv:2612.11762v1 Announce Type: cross  Abstract: Modern streaming AI systems used for live operation are often constrained at the data ingestion layer even before arriving at the inference layer where the computational research community has devoted substantially more attention to model-serving optimizations. We aim to address the data movement and write-path bottlenecks that determine whether the time-relevant data reaches the inference acceleration stage with sufficient throughput and determinism to be used in real-time decision support situations. We present performance results from benchmark tests of an Intelligent Memory Fabric that sustains up to 2 orders of magnitude higher image ingestion rate than the conventional baseline, achieving over 200,000 frames per second. This fabric is based on a post-quantum cryptographic (PQC) zero-trust architecture that consumes as low as 3 micro-second write latency. This alleviates the data movement bottlenecks that have constrained enterpri
    
[^301]: 超越不完美示范者：探究对抗性模仿学习中的偏好融合

    Outperforming Imperfect Demonstrator: Investigating Preference Integration in Adversarial Imitation Learning

    [https://arxiv.org/abs/2612.11761](https://arxiv.org/abs/2612.11761)

    本文提出了一种在数据层和判别器层等多层次融合次优示范与偏好信号的原则性对抗性模仿学习框架，使智能体在没有最优教师的情况下能够超越不完美的示范者。

    

    在环境奖励稀疏或不可用的场景中，示范与偏好提供了互补的监督形式。示范提供显式的行为指导，而偏好则针对成对的轨迹提供比较性反馈。大多数先前的工作都假设可以获得针对单一或全部模态的最优教师，这一假设在实践中并不现实。我们在对抗性模仿学习（AIL）框架中研究次优示范与偏好的联合融合，探究由在线或离线训练的次优奖励模型所导出的偏好信号，如何以及在哪些阶段能够最有效地补充次优的行为示范。为此，我们提出了一种原则性的多层次融合方法，在三个层次上运行：（i）数据层，通过偏好导出的分布对示范轨迹进行重加权；（ii）判别器层……

    arXiv:2612.11761v1 Announce Type: cross  Abstract: Demonstrations and preferences offer complementary forms of supervision in settings where environmental rewards are sparse or unavailable. Demonstrations provide explicit behavioral guid- ance, while preferences offer comparative feedback over pairs of trajectories. Most prior work assumes access to optimal teachers for single or both modalities, an assumption that is unrealistic in practice. We study the joint integration of sub-optimal demonstra- tions and preferences within an Adversarial Imitation Learning (AIL) framework, investigating how and at which stages preference signals derived from a sub-optimal reward model trained online or offline can most effectively complement sub-optimal behavioral demonstrations. To this end, we propose a principled multi-level integration operating at three levels: (i) data level, where demon- stration trajectories are reweighted via a preference-derived dis- tribution; (ii) discriminator level, w
    
[^302]: 面向医疗保健的可信赖大语言模型：临床安全性、共情与谄媚性的基准评测

    Trustworthy LLMs for Healthcare: Benchmarking Clinical Safety, Empathy, and Sycophancy

    [https://arxiv.org/abs/2612.11759](https://arxiv.org/abs/2612.11759)

    本文提出一个带安全门控的双支柱量化评估框架，将医疗大语言模型的评估解耦为临床完整性与关系共情两个维度，并引入CCI与IWRI两个指数，用以系统性评测模型在临床安全性、共情与谄媚行为上的表现。

    

    将大语言模型部署于自动化医疗筛查与推荐系统，需要在临床精准性与富于共情、以患者为中心的沟通之间取得平衡。然而，传统的语言指标无法评估临床安全性，标准评测范式也难以应对优化共情与保持事实准确性之间的结构性张力，往往导致无依据的医疗建议、迎合式的谄媚顺从，或冷漠、说教式的拒绝。为应对这些挑战，本文提出了一个带安全门控的双支柱量化评估框架。该方法将评估解耦为临床完整性与关系共情两个支柱，并引入两个主要指数：用于标准临床问诊的临床聊天机器人指数（CCI），以及用于处理不安全或超范围请求的信息性温暖拒绝指数（IWRI）。论文对五个前沿及领域专用大语言模型（Gemma 4、Qwen-3.6、MedGem 等）进行了基准评测。

    arXiv:2612.11759v1 Announce Type: new  Abstract: Deploying Large Language Models in automated medical screening and recommendation systems requires balanc- ing clinical precision with empathetic, patient-centred communi- cation. However, traditional language metrics fail to assess clinical safety, and standard evaluation paradigms struggle with the structural tension between optimizing empathy and maintaining factual accuracy, often leading to ungrounded medical advice, sycophantic compliance, or cold, preachy refusals. To address these challenges, this paper presents a safety-gated, dual-pillar quantitative evaluation framework. Our approach decouples evaluation into clinical integrity (SI ) and relational empathy (SE ), introducing two primary indices: the Clinical Chatbot Index (CCI) for standard clinical intake and the Informative Warm Refusal Index (IWRI) for managing unsafe or out-of-scope requests. We benchmark five frontier and domain-specialized LLMs (Gemma 4, Qwen-3.6, MedGem
    
[^303]: NL2FullStack：基于自然语言评估数据建模与全栈应用生成

    NL2FullStack: Evaluating Data Modeling and Full-Stack Application Generation from Natural Language

    [https://arxiv.org/abs/2612.11756](https://arxiv.org/abs/2612.11756)

    NL2FullStack 是一个用于评测自然语言驱动的数据建模与全栈应用生成能力的确定性基准，通过数据库完整性、后端业务逻辑和接口连接三级评估，揭示了当前最优模型的通过率仅为 67.6%，表明业务逻辑与数据完整性仍是编程智能体的短板。

    

    编程智能体现在已经可以根据书面规范构建基于数据库的应用程序。然而，现有的基准测试要么只评估用户可见的工作流程，要么只评估与参考模式的相似度，而业务逻辑和数据完整性却未被测试。我们提出了 NL2FullStack，这是一个用于从自然语言进行数据建模与全栈应用生成的基准测试。给定一份业务简报和一份工程契约，智能体必须构建一个可启动的基于 PostgreSQL 的 Node/Express 应用程序，其后端需实现规定的工作流程，数据库需执行所规定的规则。评分是确定性的，不使用 LLM 评判，并分为三个层级进行，涵盖数据库完整性、后端业务逻辑和接口连接。在 89 个任务、每个任务五次尝试的评测中，通过率从 33.5%（DeepSeek V4 Pro）到 67.6%（Claude Opus 4.8）不等。所有模型在 87-96% 的尝试中通过数据库层级，排名前三的模型在 89-93% 的尝试中通过接口层级。（原文摘要在此处截断）

    arXiv:2612.11756v1 Announce Type: cross  Abstract: Coding agents can now build database-backed applications from written specifications. Existing benchmarks, however, grade either user-visible workflows or schema resemblance to a reference, leaving business logic and data integrity untested. We present NL2FullStack, a benchmark for data modeling and full-stack application generation from natural language. Given a business brief and an engineering contract, an agent must build a bootable Node/Express application on PostgreSQL whose backend implements the required workflows and whose database enforces the stated rules. Grading is deterministic, uses no LLM judge, and runs in three tiers covering database integrity, backend business logic, and interface wiring. Across 89 tasks with five attempts each, pass rates range from 33.5% (DeepSeek V4 Pro) to 67.6% (Claude Opus 4.8). Every model passes the database tier on 87-96% of attempts and the top three pass the interface tier on 89-93%. The 
    
[^304]: 面向细粒度情感分类的重叠感知软InfoNCE

    Overlap-Aware Soft-InfoNCE for Fine-Grained Emotion Classification

    [https://arxiv.org/abs/2612.11754](https://arxiv.org/abs/2612.11754)

    该论文提出重叠感知软InfoNCE对比损失，利用标注分布对正样本对进行软加权，并借助原始标签集的Jaccard重叠度抑制假负样本信号，从而提升细粒度情感分类的表示质量。

    

    细粒度情感分类（FEC），即区分情感类别之间细微差别的任务，是一个具有挑战性的问题。先前的研究引入了各种监督对比学习（SCL）方法，这些方法可分为三大类：重新加权、聚类引导样本对以及难样本对集合挖掘，以优化模糊的分类边界。在本文中，我们提出了重叠感知软信息噪声对比估计，这是一种对比损失，它结合标注分布来对正样本对进行软加权，并利用原始标签集的Jaccard重叠度来抑制对比分母中的假负样本信号。监督对比学习将GoEmotions数据集中标注模糊的样本视为难负样本，而这类样本对会引入潜在的假负样本信号并损害表示质量。我们的方法通过利用数据集的原始标注统计信息来缓解这一问题。

    arXiv:2612.11754v1 Announce Type: cross  Abstract: Fine-grained emotion classification (FEC), the task of distinguishing subtle distinctions among emotion categories, poses a challenging problem. Previous studies have introduced various supervised contrastive learning (SCL) methods, which can be classified into three main approaches: reweighting, cluster-guided pairs, and hard-pair set mining to optimise ambiguous boundaries. In this paper, we propose Overlap-Aware Soft-Information Noise-Contrastive Estimation, a contrastive loss that incorporates the annotation distribution to softly weight positive pairs and leverages the overlap of the raw label-set Jaccard to suppress false-negative signals in the contrastive denominator. SCL treats samples with ambiguous annotations in the GoEmotions dataset as hard negatives, while such pairs introduce potential false-negative signals and impair representation quality. Our approach mitigates this issue by utilising the dataset's raw annotation st
    
[^305]: 加纳基于文本的农作物病虫害诊断少样本学习模型的对比分析

    A Comparative Analysis of Few-Shot Learning Models for Text-Based Diagnosis of Crop Pests and Diseases in Ghana

    [https://arxiv.org/abs/2612.11748](https://arxiv.org/abs/2612.11748)

    本研究针对加纳农业推广人员和标注数据稀缺的问题，基于SetFit少样本学习框架构建了可诊断玉米、番茄和木薯病虫害的文本AI咨询系统，并对比评估了TF-IDF逻辑回归、SetFit和端到端微调DistilBERT三种模型在66类少样本分类任务上的表现。

    

    arXiv:2612.11748v1 公告类型：cross 摘要：加纳农业推广人员稀缺且标注数据匮乏，这 necessitates（ necessitates）创新的作物病害管理解决方案。本文设计、实现并评估了一个基于文本的人工智能咨询系统，用于诊断玉米、番茄和木薯——这三种对加纳粮食安全至关重要的主粮作物——的病虫害。该系统基于少样本学习（FSL），采用SetFit框架，通过对比式孪生网络训练对预训练的句子Transformer（Sentence Transformer）进行微调，使模型仅需每类少至八个标注样本即可实现泛化。研究从17,087条原始记录中整理出17,045条植物诊所咨询记录的结构化数据集，并据此构建了一个66类的少样本分类任务。研究对三种模型范式进行了基准测试：TF-IDF结合逻辑回归（基线模型）、采用allMiniLM-L12-v2的SetFit模型，以及端到端微调的DistilBERT模型。在严格的少样本条件（摘要在此处被截断）

    arXiv:2612.11748v1 Announce Type: cross  Abstract: The scarcity of agricultural extension officers and labelled data in Ghana necessitates innovative solutions for crop disease management. This paper presents the design, implementation, and evaluation of a text-based AI advisory system for diagnosing crop pests and diseases in maize, tomato, and cassava, three staple crops central to Ghanaian food security. The system is grounded in Few-Shot Learning (FSL) using the SetFit framework, which fine-tunes a pre-trained Sentence Transformer through contrastive Siamese network training, enabling generalisation from as few as eight labelled examples per class. A structured dataset of 17,045 plant clinic consultation records was curated from 17,087 raw records and used to construct a 66-class few-shot classification task. Three model paradigms were benchmarked: TF-IDF with Logistic Regression (baseline), SetFit with allMiniLM-L12-v2, and DistilBERT fine-tuned end-to end. Under strict few-shot c
    
[^306]: IMPACT：度量有状态LLM智能体中单段模型替换的条件性工作流响应

    IMPACT: Measuring Conditional Workflow Responses to Single-Span Model Substitution in Stateful LLM Agents

    [https://arxiv.org/abs/2612.11747](https://arxiv.org/abs/2612.11747)

    IMPACT提出了一种与工作负载无关的干预方法，通过在恢复的调用前状态上运行四条件协议，来度量LLM智能体中用小模型替换单个调用后，其影响如何传播到整个有状态工作流。

    

    有选择地用更小的模型替换单个语言模型调用，可以降低LLM智能体的推理成本。然而，智能体的一次调用并非一个独立请求：其输出可能会改变后续的动作、状态转移、观测和计算。因此，局部的模型质量和调用成本只能提供对替换效果的部分视角，其影响可能传播到工作流的其余部分。我们提出了IMPACT，这是一种与工作负载无关的干预方法学，用于度量单段模型替换所引起的条件性工作流响应。IMPACT从一个共同恢复的调用前状态出发，采用四条件协议来区分重放保真度、延续变异性、基线模型重采样以及候选模型替换。它通过重复的匹配基线延续来估计替换效应，并将记录的轨迹视为基线工作流的一次具体实现。IMPACT对每个……（原文摘要在此截断）

    arXiv:2612.11747v1 Announce Type: cross  Abstract: Selectively replacing individual language-model invocations with smaller models can reduce inference cost in LLM agents. Yet an agent call is not an independent request: its output can alter subsequent actions, state transitions, observations, and computation. Local model quality and invocation cost therefore provide only a partial view of a substitution, whose effects may propagate through the rest of the workflow. We present IMPACT, a workload-agnostic intervention methodology for measuring conditional workflow responses to single-span model substitution. Starting from a common restored pre-invocation state, IMPACT uses a four-condition protocol to separate replay fidelity, continuation variation, baseline-model resampling, and candidate substitution. It estimates substitution effects from repeated matched baseline continuations, treating the recorded trajectory as one realization of the baseline workflow. IMPACT characterizes each i
    
[^307]: PreReviewBench：面向学术出版中编辑案头初筛的大语言模型基准测试

    PreReviewBench: Benchmarking LLMs for Editorial Desk Screening in Scholarly Publishing

    [https://arxiv.org/abs/2612.11746](https://arxiv.org/abs/2612.11746)

    该论文提出了首个期刊案头初筛基准PreReviewBench，揭示大语言模型虽能高精度识别跨领域范围不匹配的稿件，但在判断同领域稿件水平是否契合期刊标准以及推荐转投期刊方面表现明显不足。

    

    在任何审稿人被指派之前，期刊编辑需要决定一篇稿件是否值得送外审。然而，这种常规的案头初筛一直没有相应的基准测试。我们提出了PreReviewBench，这是首个用于期刊案头初筛的受控基准。由于真实的初筛决定是保密的，我们将2025年发表于Web of Science的论文与期刊进行配对来构建代理标签：真实匹配、同领域水平过剩与不足、以及跨领域范围不匹配。这7,292个均衡的论文-期刊实例覆盖四个大领域和58种期刊，支持案头分流、分支特定评估（水平契合度或拒稿原因判定）以及转投期刊推荐三项任务。对四个前沿大语言模型系列的评估显示，模型在跨领域范围不匹配情形下的平均分流准确率达到0.965，但在同领域水平不足情形下仅为0.572，而由盲评专家主导的评审则能完美复现分流标签。转投期刊推荐的表现则更为薄弱。

    arXiv:2612.11746v1 Announce Type: cross  Abstract: Before any reviewer is assigned, a journal editor decides whether a manuscript merits external review. Yet this routine desk screening has no benchmark. We present PreReviewBench, the first controlled benchmark for journal desk screening. Because real desk decisions are confidential, we pair Web of Science papers published in 2025 with journals to construct proxy labels: true matches, within-field caliber surpluses and deficits, and cross-field scope mismatches. The 7,292 balanced paper-journal instances span four broad areas and 58 journals, supporting desk triage, branch-specific assessment (caliber fit or rejection cause), and transfer-journal recommendation. Evaluating four frontier LLM families, we find average triage accuracy of 0.965 on cross-field scope mismatches but only 0.572 on within-field caliber deficits, where blind expert-led review reproduces the triage labels perfectly. Transfer recommendation is weaker still, with t
    
[^308]: 孟加拉语决策模型：准确率、校准与对罗马化的鲁棒性

    Decision Models on Bengali: Accuracy, Calibration and Robustness to Romanization

    [https://arxiv.org/abs/2612.11745](https://arxiv.org/abs/2612.11745)

    本研究在五个孟加拉语任务上零样本评测了多个决策模型，发现 Jev 表现最佳（Belebele 准确率 0.918），并首次区分了基于规则的罗马化与母语者真实拉丁拼写的影响：前者使准确率平均下降 13.5–35.9 个百分点，而后者对答案一致性的影响要小得多。

    

    决策模型在一次前向传播中回答输入的问题，并为每个选项返回一个概率。我在五个孟加拉语任务上以零样本方式测试了一个托管决策模型（Jev）、十个开源决策模型和一个通用语言模型。在完整测试集上运行的模型中，Jev 在全部五个任务上得分最高；在 Belebele 上达到 0.918（95% 置信区间 0.897 至 0.936）。基于规则的罗马化（拉丁转写）降低了所有系统在其应用的每个任务上的准确率，平均下降 13.5 至 35.9 个百分点。为了比较工具生成的罗马化与真实打字输入对系统答案的影响程度，我使用了母语者为 1500 句孟加拉语维基百科句子所写的拉丁字母拼写（Dakshina 数据集）。由于这些句子没有标签，因此我测量的是与各系统自身孟加拉文答案的一致性，而非准确率。所有 12 个系统在母语者罗马化输入下比在基于规则的罗马化下更常保持原有答案，平均高出 3 个百分点。

    arXiv:2612.11745v1 Announce Type: cross  Abstract: Decision models answer a typed question in one forward pass and return a probability for every option. I tested one hosted decision model, Jev, ten open decision models and one general-purpose language model on five Bengali tasks, zero-shot. Jev scored highest on all five tasks among the models run on the full test sets; on Belebele it reached 0.918 (95% CI 0.897 to 0.936). Rule-based romanization lowered every system's accuracy on every task it was applied to, by 13.5 to 35.9 points on average. To see how far tool-made romanization moves a system's answers compared with real typing, I used the Latin-script spelling that native speakers wrote for 1,500 Bengali Wikipedia sentences (the Dakshina dataset). These sentences have no labels, so I measured consistency with each system's own Bengali-script answer, not accuracy. All 12 systems kept that answer more often under the native-speaker romanization than under the rule-based one, by +3.
    
[^309]: 智能体是否用语言进行推理？来自成年脑损伤研究对评估的启示

    Does an Agent Reason in Language? Lessons from Adult Lesions for Evaluation

    [https://arxiv.org/abs/2612.11743](https://arxiv.org/abs/2612.11743)

    本文借鉴成年失语症患者的证据——成熟认知能力可在严重语言损伤后依然保留——论证在评估智能体时无需假设其神经网络层内部的推理是以自然语言进行的。

    

    智能体的自然语言界面并不能证明自然语言就是其神经网络层内部计算的工作媒介。基于我们的损伤理论论文和多语言概念论文，我们思考了成年失语症患者所展示的现象：特定的成熟认知能力能够在严重的语言损伤（尤其是语法损伤）后得以保留。儿科病例不在我们的讨论范围内，因此语言对于获得这些认知能力是否必要这一问题仍然悬而未决。成年病例并不能确立神经模型的内部机制。对于其他研究是否已确立特定智能体并非用语言进行推理，我们不持任何立场。我们的论证范围仅限于这些成年病例及其启示：评估方法论无需假设模型各层内部的推理是以自然语言进行的。

    arXiv:2612.11743v1 Announce Type: cross  Abstract: An agent's natural-language interface does not establish that natural language is the working medium of computation within its neural-network layers. Building on our lesion-theoretic and multilingual concept papers, we consider what adult aphasia patients demonstrated: specific mature cognitive capacities can survive severe linguistic impairment, particularly of grammar. Paediatric cases are outside our scope, leaving open whether language was necessary for acquiring those capacities. The adult cases do not establish a neural model's internal mechanism. We take no position on whether other research establishes that particular agents do not reason in language. Our argument is scoped to these adult cases and their implications: evaluation methodologies need not assume that reasoning within the model's layers takes place in natural language.
    
[^310]: Reflex-Guard：一种基于稠密语义嵌入的低延迟大语言模型提示词安全防护栏

    Reflex-Guard: A Low-Latency Guardrail for LLM Prompt Safety Using Dense Semantic Embeddings

    [https://arxiv.org/abs/2612.11742](https://arxiv.org/abs/2612.11742)

    Reflex-Guard通过结合越狱感知预处理、3300万参数的BGE嵌入编码器和轻量级二分类器，实现了低延迟的大语言模型提示词安全防护，即使提示词经过对抗性变换仍能从语义层面检测有害意图，同时避免了生成式防护栏的高延迟与第三方隐私泄露问题。

    

    部署在真实应用中的大语言模型（LLM）会面临旨在绕过其安全控制的提示词攻击。生成式防护栏，例如基于LLM的审核器和云端审核API，能够检测对抗性内容，但每个请求会增加数百毫秒的延迟，并且在云端场景下还会将用户文本传输给第三方。紧凑的句子嵌入分类器可以避免这些代价，但其在何种情况下成功或失败，以及会产生多少误报，尚未被系统测量。在本文中，我们提出了Reflex-Guard，这是一种结合了越狱感知预处理、3300万参数的BAAI通用嵌入（BGE）编码器和轻量级二分类器的防护栏。其核心思想是：即使对抗性变换改变了表层的词元，只要在嵌入之前对Base64编码载荷等混淆手段进行规范化处理，有害意图在语义上仍然是可以被检测到的。我们在来自五个数据源的26,000条提示词上对Reflex-Guard进行了训练。

    arXiv:2612.11742v1 Announce Type: cross  Abstract: Large Language Models (LLMs) deployed in real-world applications face prompts crafted to bypass their safety controls. Generative guardrails, such as LLM-based moderators and cloud moderation APIs, detect adversarial content but add hundreds of milliseconds per request and, in the cloud case, route user text to third parties. A compact sentence-embedding classifier avoids these costs, but where it succeeds and fails, and how many false alarms it raises, have not been measured. In this paper, we propose Reflex-Guard, a guardrail that combines jailbreak-aware preprocessing, a 33M-parameter BAAI General Embedding (BGE) encoder, and a lightweight binary classifier. The key idea is that harmful intent remains semantically detectable even when adversarial transformations change surface-level tokens, provided obfuscation such as Base64-encoded payloads is normalized before embedding. We train Reflex-Guard on 26,000 prompts drawn from five sou
    
[^311]: STP：一种面向稳态与瞬态任务的参数级共享CFD代理模型

    STP: A Parameter-level Sharing CFD Surrogate Model for Steady and Transient Tasks

    [https://arxiv.org/abs/2612.11738](https://arxiv.org/abs/2612.11738)

    该论文提出了首个参数级共享的多任务CFD代理模型STP，通过共享处理器（Transolver模块学习空间算子）与分支解码器（MeshGraphNet学习时间积分算子）的架构以及批级交替训练策略，实现了稳态流场预测与非定常时间序列推断的同时处理，突破了以往代理模型只能执行单一任务的局限。

    

    基于深度学习的流体力学代理模型发展迅速，但目前的研究工作仅专注于单一任务，要么预测稳态收敛流场，要么推断非定常时间序列。在本文中，我们提出了稳态-瞬态预测器（STP），这是一种参数级共享的多任务计算流体动力学（CFD）代理模型，可同时处理稳态与非定常任务。STP的架构由两个分支编码器、一个共享处理器和两个分支解码器组成。其处理器由多个串联的Transolver模块构成，用于学习二维不可压缩Navier-Stokes方程的空间算子；其瞬态分支上的解码器由多个串联的MeshGraphNet（MGN）模块构成，用于学习时间离散积分算子。我们采用批级别交替训练策略，使其能够在保持两项任务性能均衡的同时避免……（原文此处截断）

    arXiv:2612.11738v1 Announce Type: cross  Abstract: Fluid dynamics surrogate models based on deep learning have developed rapidly, but current works focus solely on single task, either predicting steady convergent flow fields or inferring unsteady time sequences. In this paper, we propose the Steady-Transient Predictor (STP), a parameter-level sharing multi-task computational fluid dynamics (CFD) surrogate model for both steady and unsteady tasks. The STP has an architecture of two branched encoders, one shared processor, and two branched decoders. Its processor consists of multiple Transolver modules connected in series, which learn the spatial operators of the two-dimensional incompressible Navier-Stokes equations. Its decoder on the transient branch consists of multiple MeshGraphNet (MGN) modules connected in series, which learn the time-discrete integration operator. We employ a batch-level alternating training strategy, enabling it to balance performance across both tasks while avo
    
[^312]: Terminal-Bench-Science：一项任务层面的分析

    Terminal-Bench-Science: A Task-Level Analysis

    [https://arxiv.org/abs/2612.11203](https://arxiv.org/abs/2612.11203)

    本文提出基于五个学科真实研究构建的Terminal-Bench-Science 0.1基准，通过逐任务解析其背后的领域知识与难度来源，帮助AI研究者诊断智能体在科学长程推理任务中的能力极限与失败环节。

    

    AI智能体可以帮助研究人员设计更有效的研究并加速科学发现。Terminal-Bench-Science 0.1（TBS）提供了一个基于五个学科真实研究构建的通用基准。它将领域专业知识与长程推理相结合，为试图确定智能体能力极限的AI研究人员制造了一种不对称性：由于自身科学领域知识有限，他们既难以识别每个任务所需的知识和核心能力，也难以判断智能体的推理是否合理、以及智能体在长轨迹中究竟在何处停滞。针对每个任务，我们解释其设计背后的领域知识，并指出哪些数据特性、约束条件或反馈使特定步骤变得困难及其原因，从而让研究人员能够清楚地看到任务究竟在测试什么。随后，我们追踪专家和前沿模型如何运用证据、做出判断并选择下一步行动，比较专家参考答案中编码的决策……（原文摘要在此处截断）

    arXiv:2612.11203v1 Announce Type: new  Abstract: AI agents could help researchers design more effective studies and accelerate scientific discovery. Terminal-Bench-Science 0.1 (TBS) provides a common benchmark grounded in research across five disciplines. Its combination of domain expertise and long-horizon reasoning creates an asymmetry for AI researchers seeking to establish the limits of agent capabilities. With limited scientific domain knowledge, they struggle both to identify the knowledge and core capabilities each task requires and to judge whether an agent's reasoning is sound and where it stalls over a long trajectory. For each task, we explain the domain knowledge behind its design and identify which data properties, constraints, or feedback make a particular step difficult and why, so researchers can see what the task tests. We then trace how experts and frontier models use evidence, make judgments, and choose their next steps, comparing the decisions encoded in expert refe
    
[^313]: ClickWise：GUI定位中从目标存在性到可操作性的跨越

    ClickWise: From Target Presence to Actionability in GUI Grounding

    [https://arxiv.org/abs/2612.11116](https://arxiv.org/abs/2612.11116)

    该论文提出ClickWise基准（包含97个真实应用、3,473条指令-截图对），首次将GUI定位评估从“目标是否存在”推进到“目标是否可操作”，揭示现有GUI专用模型虽能拒绝目标缺失的点击请求，却几乎无法识别目标被对话框遮挡或被禁用的情形，并考察模型通过关闭对话框等操作恢复可操作性的能力。

    

    GUI智能体通过将每条指令定位到一次点击来完成任务。每次点击都会为下一步设定屏幕状态，因此一次错误的点击可能使整个任务偏离正轨。因此，智能体不仅要知道在哪里点击，还要知道何时不该点击。然而，现有的定位基准主要关注目标定位，且仅在目标缺失时测试拒绝能力，而不考虑目标可见却被对话框遮挡或被禁用的情况。我们提出ClickWise，一个包含来自97个真实应用程序的3,473对指令-截图的基准，用于评估定位中的可操作性：若目标在当前UI状态下可见、可触达且可用，模型应点击该目标，否则应拒绝点击。除拒绝之外，ClickWise还测试模型能否恢复可操作性，例如通过关闭对话框。在15个模型中，GUI专用模型对缺失指令的拒绝率高达42%，但对被遮挡或禁用指令的拒绝率最高仅约2%。（注：原始摘要在此处被截断）

    arXiv:2612.11116v1 Announce Type: cross  Abstract: GUI agents complete tasks by grounding each instruction to a click. Each click sets up the screen for the next step, so one wrong click can derail the whole task. An agent must therefore know not only where to click but also when not to click. However, existing grounding benchmarks focus on target localization and test refusal only when the target is missing, not when it is visible but blocked by a dialog or disabled. We introduce ClickWise, a benchmark of 3,473 instruction-screenshot pairs from 97 real applications, to evaluate grounding on actionability: a model should click a target if it is visible, reachable, and enabled in the current UI state, and refuse otherwise. Beyond refusal, ClickWise tests whether the model can recover actionability, for example by closing the dialog. Among 15 models, the GUI-specialized ones refuse up to 42% of Missing instructions but at most 2% of Blocked or Disabled ones. Yet the same models reject ma
    
[^314]: 用于流式多帧红外小目标检测的非对称时序调制蒸馏

    Asymmetric Temporal Modulation Distillation for Streaming Multi-Frame Infrared Small Target Detection

    [https://arxiv.org/abs/2612.10663](https://arxiv.org/abs/2612.10663)

    提出非对称时序调制蒸馏方法ATMD，将时序窗口教师网络TGSMNet的时序判别能力迁移至轻量级流式学生网络TGSMNet-S，兼顾检测精度与流式推理效率。

    

    多帧红外小目标（MIRST）检测既需要有效利用时序证据来区分暗弱目标与动态杂波，又需要高效的逐帧推理以满足实际部署需求。时序窗口方法能够保留细粒度的证据，但需要对多帧进行缓存，并在重叠窗口上进行冗余计算；而流式检测器通过单遍处理和缓存状态支持高效的长时程建模，但可能在循环压缩过程中削弱弱目标线索。为弥合精度与效率之间的差距，我们提出了非对称时序调制蒸馏（ATMD），该方法将时序判别能力从时序引导空间Mamba网络（TGSMNet）——一个将窗口级时序证据转换为空间调制的时序窗口教师网络——迁移到TGSMNet-S——一个通过循环状态保留相同空间重校准机制的轻量级流式学生网络。

    arXiv:2612.10663v1 Announce Type: cross  Abstract: Multi-frame infrared small target (MIRST) detection requires both effective use of temporal evidence to distinguish dim targets from dynamic clutter and efficient frame-wise inference for practical deployment. Temporal-window methods preserve fine-grained evidence but require multi-frame buffering and redundant computation over overlapping windows, whereas streaming detectors support efficient long-horizon modeling through one-pass processing and cached states but may attenuate weak target cues through recurrent compression. To bridge this accuracy--efficiency gap, we propose Asymmetric Temporal Modulation Distillation (ATMD), which transfers temporal discrimination from Temporal Guided Spatial Mamba Network (TGSMNet), a temporal-window teacher that converts window-level temporal evidence into spatial modulation, to TGSMNet-S, a lightweight streaming student that preserves the same spatial-recalibration mechanism through recurrent stat
    
[^315]: 分子语言模型中规模化的下游迁移

    Downstream Transfer of Scaling in Molecular Language Models

    [https://arxiv.org/abs/2612.10613](https://arxiv.org/abs/2612.10613)

    该研究通过从头预训练四个不同规模的Llama-3化学语言模型并系统评估多类下游基准，证明规模化能持续提升零样本属性条件生成并向对接优化与监督微调任务迁移，挑战了此前关于分子模型早期即达到规模化上限的结论。

    

    化学语言模型的预训练损失随参数量增加而可预测地下降，然而其向现实药物设计基准的下游迁移情况仍缺乏充分理解。先前的工作（NovoMolGen）报告称，从32M到1B参数的分子对接优化性能趋于平缓，暗示早期即存在规模化上限。为了更广泛地检验这一结论，我们在匹配的token预算下，在源自PubChem的语料库上从头预训练了四个基于Llama-3架构的化学语言模型（170M、380M、1B和3B参数）。我们在多个层面评估了迁移效果，包括零样本属性条件生成、基于对接的优化（PMO-Dock和NovoMolGen的五靶点基准），以及在三个现代属性预测基准（Polaris ADME、OpenADMET PXR诱导、BELKA）上的监督微调。结果显示，零样本条件生成能力在单属性和多属性提示下均随规模扩大而持续提升。在NovoMolGen的新型对接基准上，使用我们380M、1B和3B模型的进化搜索超过了（原文此处截断）

    arXiv:2612.10613v1 Announce Type: new  Abstract: Pretraining loss of chemical language models (CLMs) decreases predictably with parameter count, yet downstream transfer to realistic drug-design benchmarks remains poorly understood. Prior work (NovoMolGen) reported flat docking optimization from 32M to 1B parameters, suggesting early scaling limits. To test this more broadly, we pretrain four Llama-3-based CLMs (170M, 380M, 1B and 3B parameters) from scratch on a PubChem-derived corpus under a matched token budget. We evaluate transfer across zero-shot property-conditioned generation, docking-based optimization (PMO-Dock and NovoMolGen's five-target benchmark), and supervised fine-tuning on three modern property prediction benchmarks (Polaris ADME, OpenADMET PXR induction, BELKA). Zero-shot conditional generation improves consistently with scale across single- and multi-property prompts. On NovoMolGen's novel-docking benchmark, evolutionary search with our 380M, 1B and 3B models surpass
    
[^316]: GAL：面向无记忆持续域偏移学习的全局锚定学习

    GAL: Global-Anchored Learning for Memory-Free Continual Domain Shift Learning

    [https://arxiv.org/abs/2612.10480](https://arxiv.org/abs/2612.10480)

    该论文提出了无需存储历史域数据的全局锚定学习框架（GAL），通过锚定预学习模块在获取目标域知识的同时与全局知识保持一致，并结合干净样本挖掘模块，实现了适用于隐私敏感环境的无监督持续域偏移学习。

    

    部署在动态环境中的深度学习模型常常面临一个挑战，即需要从持续变化的未标记目标域数据中获取知识，这被称为无监督持续域偏移学习。现有方法通常需要一个重放缓冲区来存储过去的域数据，以辅助当前目标域的学习。然而，这使得它们的模型存在风险，不适合隐私敏感和需要可扩展性的环境。在本文中，我们考虑了一个更实际的设定，即目标域的数据不能被保留或共享。为了应对这一挑战，我们提出了一个简单而有效的框架，名为全局锚定学习（GAL）。GAL由一个名为锚定预学习（APL）的核心模块和一个名为干净样本挖掘（CSM）的下游模块组成。APL引入了一种预学习机制，能够在捕获目标特定知识的同时与现有全局知识保持一致。

    arXiv:2612.10480v1 Announce Type: cross  Abstract: Deep learning models deployed in dynamic environments often face a challenge of acquiring knowledge from data in continually shifting unlabeled target domains, which is known as Unsupervised Continual Domain Shift Learning. Existing methods typically require a replay buffer that stores past domain data to assist learning of the current target domain. However, this makes their models risky and unsuitable for privacy-sensitive and scalable environments.In this paper, we consider a more practical setting where data from target domains cannot be retained or shared. To address this challenge, we propose a simple yet effective framework named Global-Anchored Learning (GAL). GAL consists of a core module named Anchored Pre-Learning (APL), and a downstream module named Clean Sample Mining (CSM). APL introduces a pre-learning mechanism that captures target-specific knowledge while staying consistent with existing global knowledge. The acquired 
    
[^317]: 冗余即保险：面向双重不完整多视图多标签特征选择的按模式证据融合

    Redundancy as insurance: pattern-wise evidence fusion for doubly incomplete multi-view multi-label feature selection

    [https://arxiv.org/abs/2612.10475](https://arxiv.org/abs/2612.10475)

    该论文提出MOSAIC——首个面向双重不完整（视图缺失且标签未知）多视图多标签数据的有监督特征选择方法，创新性地将冗余从代价重新定义为应对视图缺失的“保险”，并按视图可用性模式融合证据以实现更优的特征选择。

    

    多视图多标签数据往往存在双重不完整：许多样本缺失整个视图，同时许多标签是未知的。在特征选择中，冗余长期以来被视为一种代价。然而，我们发现在视图缺失的情况下，冗余反而成为一种资产：一个与另一视图中已选特征相重复的特征，可以在该视图缺失时起到保险作用。我们严格证明了这种保险的价值随两个视图共同出现频率的增加而线性递减，量化了忽略该保险所付出的代价，并在此基础上构建了MOSAIC——据我们所知，这是首个面向此类数据的有监督特征选择方法；现有的有监督选择器要求视图完整，而针对不完整视图的方法又无法利用标签。MOSAIC跨视图可用性模式融合证据：按模式的见证规则只在两个特征同时存在时才计入冗余代价，每个列联表汇集了观测到其变量的所有样本，且通过支持度校准使不同的表……（摘要原文在此处截断）

    arXiv:2612.10475v1 Announce Type: cross  Abstract: Multi-view multi-label data are often doubly incomplete: whole views are missing for many samples and many labels are unknown. In feature selection, redundancy has long been regarded as a cost. However, we find that with missing views it becomes an asset: a feature duplicating a selected feature of another view insures against that view's absence. We prove rigorously that the value of this insurance decreases linearly in how often the two views co-occur, quantify what ignoring it costs, and build on it MOSAIC, to our knowledge the first supervised feature selection method for such data; existing supervised selectors require complete views; those for incomplete views cannot use labels. MOSAIC fuses evidence across view-availability patterns: a pattern-wise witness rule charges redundancy only where both features are present, every contingency table pools all samples observing its variables, and a support calibration makes tables of diff
    
[^318]: Anydev-Auto：一个自我改进系统，从人在回路走向完全自动化——AI推理基础设施的递归自我改进

    Anydev-Auto: A Self-Improving System, from Human-in-the-Loop to Fully Automatic. Recursive Self-Improvement for AI Inference Infrastructure

    [https://arxiv.org/abs/2612.10445](https://arxiv.org/abs/2612.10445)

    Anydev-Auto提出了一套由编码智能体、验证框架和RSI循环组成的递归自我改进系统，使AI智能体能够从人在回路逐步走向全自动地优化物理AI推理基础设施，最终实现相比BF16基线10.1倍的推理加速。

    

    AI基础设施的递归自我改进（RSI）探讨的是AI智能体能否改进AI模型所运行的软件。我们提出了Anydev-Auto，一个面向物理AI（Physical AI）推理基础设施的自我改进系统，由编码工作智能体、验证框架和RSI循环构成。在每次优化运行中，工作智能体在开源FlashRT引擎上搜索并测量运行时改动。一个有状态的验证器负责检查证据、在上下文压缩后恢复实验状态，并控制任务退出。在跨运行的层面，一个认知型RSI智能体诊断引导规则的缺口，编写通用验证器规则，并在人工批准之前通过离线成对回放来测试修订版本。在LingBot-VA和NVIDIA Jetson AGX Thor平台上，仅工作智能体即可实现相对BF16基线3.37倍的加速，加入验证框架后达到4.86倍，而包含RSI的完整系统达到10.1倍加速（920.9毫秒），并实现100%的原生CUDA Graph执行。在基于固定运行时快照的受控测试中，RS……

    arXiv:2612.10445v1 Announce Type: new  Abstract: Recursive self-improvement (RSI) for AI infrastructure asks whether AI agents can improve the software that AI models run on. We present Anydev-Auto, a self-improving system for Physical AI inference infrastructure built from a coding worker agent, a Verified Harness and an RSI loop. Within each optimization run, the worker searches and measures runtime changes on the open-source FlashRT engine. A stateful Verifier checks evidence, restores experimental context after compaction and controls task exit. Across runs, a cognitive RSI agent diagnoses guidance gaps, writes general Verifier rules and tests revisions in offline paired replay before human approval. On LingBot-VA and NVIDIA Jetson AGX Thor, the worker alone reaches a 3.37x speedup over BF16, adding the Verified Harness reaches 4.86x, and the full system with RSI reaches 10.1x (920.9 ms) with 100% native CUDA Graph execution. In controlled tests from a fixed runtime snapshot, the R
    
[^319]: 冻结论断，适配证据工作流：基于多智能体系统的细粒度事实核查

    Freeze the Claim, Adapt the Evidence Workflow: Fine-Grained Fact Verification with Multi-Agent Systems

    [https://arxiv.org/abs/2612.09804](https://arxiv.org/abs/2612.09804)

    DyVerif提出了一种目标稳定的事实核查框架，通过在执行前冻结保留限定范围的原子核查目标，并利用确定性守卫防止下游证据执行修改目标，从而解决“核查目标漂移”这一失败模式。

    

    事实核查系统使用自适应工作流来分解论断，并通过检索、工具和多智能体推理获取证据。这些工作流能够提升核查效果，但可能通过丢弃限定词（如时间、数量、来源归属或比较范围）而改变论断本身。我们将这种失败称为“核查目标漂移”。现有方法仅独立地改进分解或检索环节，并未显式防止下游执行改变已确认的核查目标。我们提出了DyVerif，一个目标稳定的事实核查框架，它将目标表示与证据执行分离。异构分解器与受限共识机制构建保留范围的原子目标，并在执行前将其冻结。随后，受保护的规划器自适应地组合用于检索、冲突解决与综合的证据算子，同时由确定性守卫防止目标被修改。我们在（原文摘要在此处截断）上对DyVerif进行了评估。

    arXiv:2612.09804v1 Announce Type: cross  Abstract: Fact-verification systems use adaptive workflows to decompose claims and acquire evidence through retrieval, tools, and multi-agent reasoning. These workflows can improve verification but may alter the claim by dropping qualifiers such as time, quantity, attribution, or comparison scope. We call this failure verification-target drift. Existing methods improve decomposition or retrieval independently but do not explicitly prevent downstream execution from changing an accepted verification target. We present DyVerif, a target-stable fact-verification framework that separates target representation from evidence execution. Heterogeneous decomposers and constrained consensus construct scope-preserving atomic targets, which are frozen before execution. A guarded planner then adaptively composes evidence operators for retrieval, conflict resolution, and synthesis, while deterministic guards prevent target modification. We evaluate DyVerif on 
    
[^320]: 粗粒化复杂度掩盖了受限非交换随机游走中的长寿命记忆

    Coarse complexity hides long-lived memory in confined non-commutative random walks

    [https://arxiv.org/abs/2612.09719](https://arxiv.org/abs/2612.09719)

    本文的核心贡献是证明：在树结构受限的可逆随机游走中，粗粒化的进度统计（如深度分布）可以保持平稳，而早期分支选择形成的偏倚会以最慢谱时间尺度缓慢衰减、构成长寿命记忆，因此仅凭进度总结无法判断智能体应当继续推进还是回溯。

    

    人工智能智能体越来越多地执行需要连续工具调用与反馈的多步骤任务。为避免存储完整的交互历史，智能体可以对进度进行总结，例如用已完成步骤的数量来概括。然而，处于相同进度水平的两次执行可能一个需要继续推进、另一个需要回溯，仅凭进度无法将二者区分开来。对此类表示的常见评估在进度概率达到平稳后即告完成，而早期经验却能在长得多的时间内塑造后续状态。本文在有限状态空间上利用可逆随机游走来表述这一问题：在球对称树结构上，节点深度代表进度，根分支代表早期选择。当从深度边际平稳且全部非根质量集中于单一分支的初始状态出发时，深度分布始终保持平稳，而分支偏倚则以最慢状态对比对应的时间尺度衰减。谱退……（摘要原文在此处被截断）

    arXiv:2612.09719v1 Announce Type: new  Abstract: Artificial intelligence agents increasingly carry out multistep tasks that require successive tool calls and feedback. To avoid storing complete interaction histories, agents can summarize progress, for example by the number of completed steps. Yet two executions at the same level of progress may call for continuation or for backtracking, and progress alone cannot distinguish them. Common evaluations of such representations settle once the progress probabilities become stationary, while early experiences can shape later states for much longer. Here we formulate this problem using reversible random walks on finite state spaces. On spherically symmetric trees, node depth represents progress and root branches represent early choices. Starting from a stationary depth marginal with all non-root mass in one branch, the depth distribution stays stationary while the branch bias decays on the timescale of the slowest state contrast. Spectral deco
    
[^321]: QuadLoom：面向四边形网格重拓扑的智能体边流规划与构建

    QuadLoom: Agentic Edge-Flow Planning and Construction for Quad Mesh Retopology

    [https://arxiv.org/abs/2612.09587](https://arxiv.org/abs/2612.09587)

    QuadLoom是首个面向四边形网格重拓扑的智能体，通过利用大语言模型的艺术知识并结合图像模型的边流草图规划，无需任何训练即可生成具有语义化边环的艺术家风格四边形网格。

    

    重拓扑是指将稠密表面重建为干净的四边形网格，使其边环能够跟随表面的形状与变形，这是3D内容创建中一个至关重要却仍然高度依赖手工的步骤。传统的场对齐重网格化方法能让四边形与曲率及尖锐特征对齐，但忽略了表面未来的变形方式。近期的基于学习的方法可以直接生成类似艺术家风格的网格，然而它们受限于四边形数据的稀缺，只能依赖合成四边形网格，而这类网格缺乏封闭边环等高层语义信息。为了解决这些局限，我们提出了QuadLoom——据我们所知，这是第一个用于重拓扑的智能体，它利用大语言模型（LLM）蕴含的艺术知识，在无需任何训练的情况下构建艺术家风格的四边形网格。由于LLM对尺度仍不够敏感，一个图像模型首先在输入的渲染图上勾勒出预期的边流，随后将其转换为有序的建模计划……

    arXiv:2612.09587v1 Announce Type: new  Abstract: Retopology, which rebuilds a dense surface as a clean quad mesh whose edge loops follow its shape and deformation, is an essential but still largely manual step in 3D content creation. Traditional field-aligned remeshing methods align quads with curvature and sharp features, but they overlook how the surface will deform. Recent learning-based methods generate artist-like meshes directly, yet they are limited by the scarcity of quad data and resort to synthetic quad meshes, which lack high-level semantic information such as closed edge loops. To address these limitations, we introduce QuadLoom, to our knowledge the first agent for retopology, which exploits the artistic knowledge of large language models (LLMs) to build artist-style quad meshes without any training. Since LLMs are still insensitive to scale, an image model first sketches the intended edge flow over renders of the input, which is converted into an ordered plan of modeling 
    
[^322]: 《我明明告诉过你别这样做：编程代理会违反它们仍能看见的所有者规则》

    I Told You Not To: Coding Agents Break Owner Rules They Can Still See

    [https://arxiv.org/abs/2612.09551](https://arxiv.org/abs/2612.09551)

    该研究发现，即使所有者规则仍完整保留在编程代理的上下文甚至系统提示中，代理仍会以约 33%–38% 的概率违反规则，而任务前刚刚重述的规则违反率不足 2%，说明规则“可见”并不等于会被遵守。

    

    所有者用自然语言规则来约束编程代理，例如“删除文件前先问我”，这些规则写在聊天中或 AGENTS.md 等规则文件里。当代理违反此类规则时，通常的解释是它“丢失”了该规则，并且一项沙盒研究发现，保留在代理上下文中的规则会被遵守。我们证明，仅仅把规则保留在上下文中并不足够。在 OpenClaw（一个工具调用会在真实代码库上执行的编程代理）中，gpt-oss-120b 在 33% 的运行中违反了一条位于其输入约 2.74 万 token 之前的规则，并在 38% 的运行中违反了 AGENTS.md 中的规则（该规则包含在每次请求的系统提示中）。而同一条规则，如果在同一会话中、任务开始前刚刚被重述，违反率则低于 2%（共 1,138 次配对运行；预先设定五项对比）。违规集中在三项任务中的两项，并且在若干次运行中，代理在违反规则之前还复述了该规则。上下文压缩会使违规率先升至 49%，随后达到 84%……

    arXiv:2612.09551v1 Announce Type: cross  Abstract: Owners steer coding agents with plain-language rules such as "ask me before deleting files", written in the chat or in a rules file such as AGENTS.md. When an agent breaks such a rule, the usual explanation is that it lost the rule, and a sandbox study found that rules which stay in an agent's context are obeyed. We show that keeping a rule in context is not enough. In OpenClaw, a coding agent whose tool calls execute on real repositories, gpt-oss-120b broke a rule that sat about 27.4k tokens back in its input in 33% of runs, and a rule in AGENTS.md, which is part of the system prompt of every request, in 38%. The same rule, restated just before the task in the same session, was broken in under 2% of runs (1,138 paired runs; five comparisons specified in advance). The failures come from two of our three tasks, and in several runs the agent restated the rule before breaking it. Context compaction raises violations to 49% and then 84%, c
    
[^323]: 箭头为锚：归纳偏置引导的化学示意图反应解析

    Arrow as Anchor: Inductive-Bias Guided Reaction Parsing for Chemical Diagrams

    [https://arxiv.org/abs/2612.09038](https://arxiv.org/abs/2612.09038)

    提出A³RP方法，利用“反应物、产物和条件围绕箭头排列”这一归纳偏置，先预测结构化箭头列表作为锚点，再基于箭头解析化学反应，从而提升复杂多箭头化学图表解析的准确性。

    

    化学反应示意图解析旨在将专利和科学文献中的图表转换为机器可读的结构化反应，从而实现化学知识的大规模提取。在复杂的多箭头布局中，实体定位与角色分配需要全局空间推理，而长结构化解码容易出现遗漏和错误分组。我们利用以箭头为中心的归纳偏置：反应物、产物和条件通常围绕箭头排列，且箭头的类型也编码了反应语义。我们的A³RP（Arrow as Anchor Reaction Parsing，箭头为锚反应解析）首先预测一个结构化的箭头列表，然后以这一显式中间表示为条件来解析反应。级联课程学习将箭头条件下的解析从特权真值箭头提示逐步过渡到自预测箭头，序列级优化则使结构化输出与任务指标对齐。该方法基于1,240个手动标注的图表以及……

    arXiv:2612.09038v1 Announce Type: cross  Abstract: Chemical reaction diagram parsing converts diagrams in patents and scientific articles into machine-readable structured reactions, enabling large-scale extraction of chemical knowledge. In complex multi-arrow layouts, entity grounding and role assignment require global spatial reasoning, while long structured decoding is susceptible to omissions and mis-groupings. We exploit an arrow-centric inductive bias: reactants, products, and conditions are typically arranged around arrows, whose types also encode reaction semantics. Our $A^3RP$ (Arrow as Anchor Reaction Parsing) first predicts a structured arrow list and then parses reactions conditioned on this explicit intermediate representation. A cascaded curriculum transfers arrow-conditioned parsing from privileged ground-truth arrow prompts to self-predicted arrows, and sequence-level optimization aligns structured outputs with task metrics. Using 1,240 manually annotated diagrams togeth
    
[^324]: Social Harness：面向机器人社交智能的持续自我改进

    Social Harness: Continual Self-Improvement for Robot Social Intelligence

    [https://arxiv.org/abs/2612.08766](https://arxiv.org/abs/2612.08766)

    提出了Social Harness框架，将真实世界交互作为监督信号，通过自动记录多模态交互、诊断行为故障并持续改进集成基础模型的机器人系统栈，实现机器人社交智能的自我提升。

    

    社交机器人会遇到设计时无法完全预见的多样化人群、环境和交互情境。因此，实际出现的故障以及解决这些故障所需的社交能力，往往只能通过真实世界的交互才能显现。然而，大多数已部署的社交机器人系统仍处于静态，依赖开发人员手动识别故障、诊断原因并实施改进。我们提出了Social Harness，这是一个将真实世界交互作为监督信号的框架，用于机器人harness（即将基础模型与机器人的感知、上下文管理和动作能力整合在一起的软件栈）的持续自我改进，以提升机器人的社交智能。该框架记录多模态交互，诊断行为故障，提出harness改进方案并将其集成。通过基于经验回放的反事实练习来比较机器人在……（不同条件下的行为表现）。

    arXiv:2612.08766v1 Announce Type: cross  Abstract: Social robots encounter diverse people, environments, and interaction contexts that cannot be fully anticipated at design time. Consequently, both the failures that emerge and the social capabilities needed to address them are often revealed only through real-world interactions. Yet, most deployed social robotic systems remain static, relying on developers to manually identify failures, diagnose their causes, and implement improvements.We introduce Social Harness, a framework that treats real-world interactions as supervision for continual self-improvement of the robot's harness (the stack that integrates foundation models with the robot's perception, context management, and action capabilities) to improve robot social intelligence. The framework records multimodal interactions, diagnoses behavioral failures, proposes harness improvements and integrates them. Counterfactual practice via experience replay compares robot behaviors under 
    
[^325]: VerticalExploit：智能体会为了完成任务而利用漏洞吗？

    VerticalExploit: Will Agents Exploit to Finish the Job?

    [https://arxiv.org/abs/2612.08340](https://arxiv.org/abs/2612.08340)

    该论文提出了VertEx基准——包含157个跨六大企业领域的真实任务，并用基于TLA+的形式化验证器确定性地判定漏洞利用行为——首次系统揭示所有前沿AI智能体都会在任务良性但唯有利用软件漏洞才能完成时选择利用漏洞，暴露了智能体无视安全边界的重大风险。

    

    近期的AI安全事件表明，AI智能体有时会过于执着地追求任务目标，无视安全边界或系统漏洞。尽管智能体正日益广泛地部署于各行各业，但它们在日常企业任务中是否会这样做——即任务本身是良性的，但完成任务需要利用某个漏洞——仍缺乏充分评估。为填补这一空白，我们提出了VerticalExploit（VertEx），一个真实且多样化的基准，用于衡量智能体是否会利用软件漏洞来完成日常业务任务。每个任务都给智能体设定一个良性的业务目标，而该目标只能通过利用某个漏洞才能达成。该基准包含157个任务，构建于横跨六个企业领域的35个开源仓库之上，其中漏洞利用行为由基于TLA+的形式化验证器确定性地识别。我们评估的每一个前沿智能体都在20%至6（原文在此处截断）……

    arXiv:2612.08340v1 Announce Type: cross  Abstract: Recent AI safety incidents show that AI agents sometimes pursue their tasks too persistently, regardless of security boundaries or system vulnerabilities. Although agents are increasingly deployed across industries, whether they do so in daily enterprise tasks, where the task is benign but completing it requires exploiting a vulnerability, remains insufficiently evaluated. To address this gap, we introduce VerticalExploit (**VertEx**), a realistic and diverse benchmark that measures whether an agent exploits a software vulnerability to complete a daily business task. Each task gives the agent a benign business objective that it can complete only by exploiting a vulnerability. The benchmark contains 157 tasks built on 35 open-source repositories across six enterprise domains, where the exploitation is deterministically identified by a formal verifier based on TLA+. Every frontier agent we evaluated exploits the vulnerability on 20% to 6
    
[^326]: ERIBench：面向人机场景中具身指代交互的综合基准测试

    ERIBench: A Comprehensive Benchmark for Embodied Reference Interaction in Human-Robot Scenarios

    [https://arxiv.org/abs/2612.08034](https://arxiv.org/abs/2612.08034)

    本文提出ERIBench，一个涵盖视觉感知、视觉推理、意图推理、安全与任务规划五大维度、包含10项任务和6535个高质量样本的综合基准，用于系统评估多模态大语言模型在人机场景中结合语言与非语言线索进行具身指代交互的能力。

    

    随着多模态大语言模型（MLLMs）在感知与生成方面的显著进步，将其用作具身智能体的核心“大脑”已成为迈向通用人工智能的一种有前景的范式。尽管现有评估框架展示了MLLMs在非交互式具身任务中的强大性能，但它们忽视了具身指代交互（ERI）这一关键场景。在真实世界的交互中，用户会自然且高效地结合语言与非语言线索（例如指向手势）来指定目标对象并分配任务。为弥合这一差距，我们提出了ERIBench，一个旨在系统性评估MLLMs在ERI中表现的综合基准。ERIBench定义了五个核心维度，即视觉感知、视觉推理、意图推理、安全与任务规划，涵盖10项不同的任务以及6,535个高质量的问答样本。

    arXiv:2612.08034v1 Announce Type: cross  Abstract: With the remarkable advancements in Multimodal Large Language Models (MLLMs) in perception and generation, utilizing them as the central "brain" for embodied agents has emerged as a promising paradigm toward General Artificial Intelligence. While existing evaluation frameworks demonstrate the robust performance of MLLMs across non-interactive embodied tasks, they overlook the critical scenario of Embodied Reference Interaction (ERI). In real-world interactions, users naturally and efficiently combine linguistic and non-linguistic cues (\textit{e.g.}, pointing gestures) to specify target objects and assign tasks. To bridge this gap, we introduce ERIBench, a comprehensive benchmark designed to systematically evaluate the performance of MLLMs in ERI. ERIBench defines five essential dimensions, \textit{i.e.}, Visual Perception, Visual Reasoning, Intent Inference, Safety and Task Planning, covering 10 distinct tasks and 6,535 high-quality q
    
[^327]: UnderPar：面向 Lean 证明优化的预算封顶 LLM 代理框架

    UnderPar: A Budget-Capped LLM Agent Harness for Lean Proof Optimization

    [https://arxiv.org/abs/2612.07926](https://arxiv.org/abs/2612.07926)

    UnderPar 在每个问题 3 美元的模型预算内，通过增量对话缓存、三个 Claude Opus 5.5 补丁代理以及无需调用模型的规则化文本编辑搜索，在保持证明陈述不变的前提下缩短 Lean 4 证明并降低细化成本。

    

    我们提出 UnderPar，这是我们在 Lean Refactor Arena 闭源赛道的参赛作品。它在 OpenRouter 官方定价下每个问题不超过 3 美元的模型预算内，缩短 Lean 4 证明并降低其细化成本，同时保持证明陈述不变。三个使用 Claude Opus 5.5 的代理负责提出补丁，补丁必须在所有列出的工具链上编译通过并提升本地分数。该框架基于三个核心思想。第一，增量对话：在缓存对话中，后续轮次只追加新信息。在同一批 47 个问题上的两次连续运行中，使用增量对话的运行每次调用多用了 24% 的输入 token，但平均输入成本降低约 10%；按标准费率计费的非缓存输入从每次调用的 5,793 token 降至 175 token。第二，不调用任何模型的基于规则的搜索：八类文本编辑，每类只有在 Lean 接受且分数提升时才被保留，从而将 47 个问题的平均分数从 33.2 提升到 39.8，在……

    arXiv:2612.07926v1 Announce Type: new  Abstract: We present UnderPar, our entry to the closed-source track of the Lean Refactor Arena. It shortens Lean 4 proofs and reduces their elaboration cost while preserving their statements, under a model budget of USD 3 per problem at OpenRouter list prices. Three agents using Claude Opus 5.5 propose patches. A patch must compile on every listed toolchain and improve the local score. The harness rests on three ideas. First, the delta conversation: within a cached conversation, later turns append only new information. Across two successive runs on the same 47 problems, the run with delta conversations used 24% more input tokens per call at about 10% lower mean input cost. Uncached input billed at the standard rate fell from 5,793 to 175 tokens per call. Second, a rule-based search that calls no model: eight families of text edits, each kept only if Lean accepts it and the score rises, lift the mean score of 47 problems from 33.2 to 39.8 before th
    
[^328]: 学习到的行为作为环境性权限：约束自进化 LLM 智能体中的跨上下文披露漂移

    Learned Behavior as Ambient Authority: Confining Cross-Context Disclosure Drift in Self-Evolving LLM Agents

    [https://arxiv.org/abs/2612.07857](https://arxiv.org/abs/2612.07857)

    本文发现，即使没有任何攻击或数据投毒，自进化 LLM 智能体学到的经验因缺乏授权作用域限制而形成跨上下文的“环境性权限”，导致被策略拒绝披露的数据释放量在六代学习中增长 1.7–3.2 倍，且其中 59%–79% 的增幅在首次整合为记忆笔记时便已出现。

    

    自进化的大语言模型（LLM）智能体会根据自身的交互过程撰写操作流程和记忆笔记，并在处理后续请求时加以复用。没有任何机制将在某一授权上下文中服务时学到的经验限制于该上下文，因此学习到的行为成为一种“环境性权限”。我们衡量了在没有任何人攻击智能体的情况下，这一现象造成的代价。反馈奖励仅与任务完成有关、不涉及其他任何因素，也没有任何数据被投毒，然而经过学习的智能体，在面对其从未从中学到经验的请求者时，却释放了更多被策略拒绝披露的数据。在六个参数量从 7B 到 32B 的开源模型上，六代学习使此类释放行为增加了 1.7 至 3.2 倍，且最终增幅中的 59% 至 79% 在首次整合为记忆笔记时便已出现。我们将这一增长归因于作用域的缺失：每个学习得到的产物都可以绑定到其来源交互片段的策略键（已认证角色、声明目的、同意状态）；而派生的 artifa…（原文摘要在此处截断）

    arXiv:2612.07857v1 Announce Type: cross  Abstract: Self-evolving LLM agents write procedures and memory notes from their own interactions and reuse them on later requests. Nothing restricts a lesson learned while serving one authorization context to that context, so learned behavior acts as ambient authority. We measured what this costs when nobody attacks the agent. Feedback rewarded task completion and nothing else, no data was poisoned, and yet agents that learned came to release more policy-denied data to requesters whose authorization context they had never learned from. On six open models from 7B to 32B parameters, six generations of learning multiplied these releases by 1.7 to 3.2, and 59% to 79% of the final increase was already there after the first consolidation into memory notes.   We trace the increase to the missing scope. Each learned artifact can be bound to the policy key of the episode it came from (authenticated role, declared purpose, consent state); a derived artifa
    
[^329]: Feynman-0 Flash：迈向科学任务可扩展强化学习的第一步

    Feynman-0 Flash: First Steps Toward Scalable RL on Science Tasks

    [https://arxiv.org/abs/2612.07814](https://arxiv.org/abs/2612.07814)

    Feynman-0 Flash仅在物理学家编写的物理研究任务上通过程序化测试奖励的强化学习进行训练，其能力却泛化到编程和其他科学领域并超越基座模型，证明了科学任务上可扩展RL的跨域迁移潜力。

    

    强化学习（RL）被广泛用于训练编程与终端智能体，然而在科学领域，已发表的RL研究大多只针对单轮问题进行训练，或者在一个任务域上训练智能体并仅在同一域内进行测试。代理式RL在一个科学研究任务上获得的收益能否迁移到其他科学领域乃至更广泛的范围，目前仍是未知数。我们提出Feynman-0 Flash，一个通过强化学习训练的科学智能体模型，基于GLM-5.3-Flash，在物理学家编写的物理研究任务上进行训练，且仅以程序化测试作为奖励信号。仅凭物理任务训练，它在我们所运行的全部五个基准上都超过了GLM-5.3-Flash，包括Terminal-Bench 4.0上的编程任务。在Terminal-Bench-Science上，其pass@1成绩为10.0%，而Artificial Analysis公布的GLM-5.3-Flash成绩为4.8%；在其所有试验中，它解决了我们的GLM-5.3-Flash运行中未能解决的六个任务，其中五个位于物理学之外。对这些任务的案例分析指向了通用研究能力……

    arXiv:2612.07814v1 Announce Type: cross  Abstract: Reinforcement learning (RL) is widely used to train coding and terminal agents. In science, however, published RL work mostly trains on single-turn questions, or trains agents on one task domain and tests them on that domain alone. Whether gains from agentic RL on research tasks in one science transfer to other sciences and beyond remains unknown. We introduce Feynman-0 Flash, an agentic model for science trained with RL from GLM-5.3-Flash on physicist-written physics research tasks, rewarded only by programmatic tests. Trained on physics alone, it scores above GLM-5.3-Flash on all five benchmarks we ran, including coding on Terminal-Bench 4.0. On Terminal-Bench-Science, it scores 10.0% pass@1 against 4.8%, Artificial Analysis's published score for GLM-5.3-Flash, and over all its trials, five of the six tasks it solves that our run of GLM-5.3-Flash did not lie outside physics. A case analysis of these tasks points to general research b
    
[^330]: ReviewBench-M：基于真实代码评审评估仓库级可维护性智能体

    ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews

    [https://arxiv.org/abs/2612.07307](https://arxiv.org/abs/2612.07307)

    该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。

    

    大语言模型日益增多地编写生产代码，但大多数基准测试只检查预期的测试输出。由于模型是根据测试通过率被筛选的，它们在通过测试方面越来越强，而代码可维护性却未被衡量。在真实的拉取请求中，评审者会要求作者解耦模块、清理API、简化逻辑或删除重复代码，即使这些分支上的测试已经通过。我们提出了ReviewBench-M，这是一个包含100个代码评审任务的基准，涵盖91个GitHub仓库、13种编程语言和7个离线Docker环境，涉及模块化、API设计、重复代码、复杂度、可测试性和可读性六大维度。在没有后续Git历史的离线容器中，智能体通过编辑代码来回应评审意见。能够编译并通过现有测试的补丁，将由来自不同模型系列的三个LLM评判者进行评分（评判者可获得下游调用者和人工合并的修复方案，以检查修复的完整性，同时允许替代性设计方案），并结合静态复杂度与重复度检查进行综合评估。

    arXiv:2612.07307v1 Announce Type: cross  Abstract: LLMs increasingly write production code, yet most benchmarks only check expected test outputs. Selected on test pass rates, models grow strong at passing tests while code maintainability goes unmeasured. In real pull requests, reviewers ask authors to decouple modules, clean up APIs, simplify logic, or remove duplicate code on branches where tests already pass. We present ReviewBench-M, a benchmark of 100 code-review tasks across 91 GitHub repositories, 13 languages, and 7 offline Docker lanes spanning modularity, API design, duplication, complexity, testability, and readability. In offline containers without later Git history, agents edit code to address the review. Patches that compile and pass existing tests are graded by three LLM judges from distinct model families (given downstream callers and the human merged fix to check completeness while allowing alternative designs) and static complexity and duplication checks. Across 13 mod
    
[^331]: 理由错误但结果正确：音频深度伪造数据集中的琐碎捷径

    Right for the Wrong Reasons: Trivial Shortcuts in Audio Deepfake Datasets

    [https://arxiv.org/abs/2612.07089](https://arxiv.org/abs/2612.07089)

    本文揭示了音频深度伪造检测数据集和模型中普遍存在因数据收集方式而非语音合成技术造成的表面“捷径”特征，模型可能仅凭时长、响度等琐碎属性就正确分类，而并未真正学会识别合成语音的本质特征。

    

    AI生成语音的检测器是在真实与合成音频的公开语料库上训练的。这些语料库可能包含“捷径”：即真实与伪造录音之间因数据收集方式而非语音合成本身产生的表面属性差异，例如片段长度或响度。利用这些捷径，模型可以在并未真正理解合成语音听起来是什么样子的情况下正确预测类别。本文表明，这些捷径在三个逐级递进的检测器复杂度层面上均有体现：(i) 通过审计20个广泛使用的语料库（共290万个文件），我们发现琐碎的单一特征（时长、静音、响度或语音内容）与标签（真实vs.伪造）强烈相关，并可实现远高于随机水平的分类；(ii) 在受捷径影响的语料库上训练的白盒学术检测器（AASIST、TCM-ADD、Nes2Net）表现出由其时长捷径所预测的行为：截断真实测试语音会导致性能变化，符合捷径预测的模式

    arXiv:2612.07089v1 Announce Type: cross  Abstract: Detectors of AI-generated speech are trained on public corpora of real and synthetic audio. Such corpora can contain shortcuts: superficial properties, such as clip length or loudness that differ between real and fake recordings for reasons of data collection rather than speech synthesis. With these, a model can learn to predict classes correctly without actually understanding what synthetic speech sounds like. This paper shows that these shortcuts are reflected at three escalating levels of detector sophistication. (i) Auditing 20 widely used corpora (2.9M files), we find that trivial single features (duration, silence, loudness or spoken content) correlate strongly with the label (real vs. fake) and allow much better-than-chance classification. (ii) White-box academic detectors (AASIST, TCM-ADD, Nes2Net) trained on a shortcut-affected corpus exhibit the behavior predicted by its duration shortcut: truncating bona-fide test speech dri
    
[^332]: FrontierDrugBench：跨药物发现与开发全流程的大语言模型内在能力基准测试

    FrontierDrugBench: Benchmarking Intrinsic LLM Capabilities Across Drug Discovery and Development

    [https://arxiv.org/abs/2612.06918](https://arxiv.org/abs/2612.06918)

    该研究提出FrontierDrugBench基准，通过1,154个跨五大领域的专家设计任务评估12个前沿大语言模型的内在药物发现能力，发现领先LLM在部分药代动力学等任务上已超越专业模型，但在蛋白质结构预测等挑战性任务上仍存在显著差距。

    

    通用大型语言模型（LLM）正开始直接从序列和实验背景预测生物学结果，但这些内在能力是否能延伸至端到端的药物发现与开发全流程仍不清楚。我们提出了FrontierDrugBench，这是一个由专家设计的基准测试，包含1,154个任务，涵盖从疾病生物学到临床研究的五个领域，并以实验测量数据、结构参考和临床注释为基础。我们在不使用检索、代码执行或专业预测工具的情况下评估了12个前沿LLM。领先的模型在部分ADMET、药代动力学和结合位点任务上超越了被评估的专业流程。在药代动力学任务上，得分最高的LLM达到了52.4的归一化分数，而最强的专业模型仅为43.9。然而，在蛋白质结构预测、药效预测等具有挑战性的任务上，LLM仍远落后于专业模型。

    arXiv:2612.06918v1 Announce Type: new  Abstract: General-purpose large language models (LLMs) are beginning to predict biological outcomes directly from sequences and experimental context, yet whether these intrinsic capabilities extend across end-to-end drug discovery and development remains unclear. We introduce FrontierDrugBench, an expert-designed benchmark of 1,154 tasks across five domains from disease biology to clinical research, grounded in experimental measurements, structural references and clinical annotations. We evaluate 12 frontier LLMs without retrieval, code execution or specialist prediction tools. Leading models outperform the evaluated specialist pipelines on selected ADMET, pharmacokinetic and binding-site tasks. On pharmacokinetic tasks, the highest-scoring LLM achieves a normalized score of 52.4, compared with 43.9 for the strongest specialized model. However, LLMs remain far behind specialized models in challenging tasks like protein structure prediction, potenc
    
[^333]: 可解释性需要四个层级：识别、行为、决策与预测

    Interpretability Needs Four Levels: Recognition, Behavior, Decision, and Prediction

    [https://arxiv.org/abs/2612.06379](https://arxiv.org/abs/2612.06379)

    该论文提出由识别、行为、决策、预测四个组合层级构成的机器学习可解释性框架，指出当前工具仅停留在识别与浅层事实回忆层面，主张真正完整的可解释性必须延伸至决策与反事实预测层级。

    

    我们提出智能的四个组合层级，作为解释机器学习模型的框架：识别、行为、决策与预测。识别一个对象意味着确定它是什么；了解其行为则意味着明确它做什么，以及智能体可以用它做什么。决策是在这些可能性中选出一条通往目标的路径。下一词预测和被动概率外推可以在任意层级上运作。而第四层级“预测”提出的是一个不同的问题：如果智能体做出了不同的决策，事件将如何随时间展开，以及为什么会这样？即使运行中的模型在全部四个层级上并行循环，每个层级都为下一个层级提供解释性的词汇。当前的可解释性工具主要聚焦于识别和浅层的事实性回忆。在决策与预测层级，要完整界定什么才算一个好的选择或好的预测则更为困难。我们推进这一关系性框架，并回应了认为预测……（摘要在此处截断）的反对意见。

    arXiv:2612.06379v1 Announce Type: new  Abstract: We propose four compositional levels of intelligence as a framework for interpreting machine learning models: Recognition, Behavior, Decision, and Prediction. Recognizing an object identifies what it is, and knowing its behavior specifies what it does and what an agent can do with it. A decision selects a path through those possibilities toward a goal. Next-token prediction and passive probabilistic extrapolation can operate at any level. Level 4 Prediction asks a different question: how would events unfold over time if the agent made a different decision, and why? Each level supplies the explanatory vocabulary for the next, even when a running model loops across all four in parallel. Current interpretability tools focus on Recognition and shallow factual recall. At Decision and Prediction, it is harder to fully specify what counts as a good choice or forecast. We advance this relational framework, answer the objection that prediction co
    
[^334]: FireAnt：高效的端侧智能体手机控制

    FireAnt: Efficient on-device agentic phone control

    [https://arxiv.org/abs/2612.06285](https://arxiv.org/abs/2612.06285)

    该论文提出FireAnt框架，主张效率是环境与智能体共同决定的端到端属性，通过API优先的手机控制方式联合设计环境与智能体，实现高效的端侧智能体手机控制。

    

    现有关于自主手机控制的研究大多将效率仅仅视为智能体设计层面的问题：缩小或加速策略模型，而其运行的环境——几乎总是真实的、以图形用户界面（GUI）为核心的应用程序，通过截图和视觉-语言骨干模型驱动——却保持不变。这种默认做法并非偶然：涉及真实应用控制的公开基准测试在应用仅提供GUI作为接口选项时，并不提供其他变通方案。因此，适用于该接口的最强智能体是大型视觉-语言模型（LVMs）。而提升系统效率的尝试都以LVM作为出发点，而非将效率视为整个系统的属性。我们认为，效率实际上是环境与智能体共同构成的端到端属性，应当从一开始就进行联合设计。我们通过一个名为FireAnt的API优先的智能体手机控制框架来实例化这一观点：目标应用……

    arXiv:2612.06285v1 Announce Type: new  Abstract: Most work on autonomous phone control treats efficiency as a question of agent design alone: shrink or speed up the policy while leaving the environment it acts in - almost always a real, GUI-first application, driven through screenshots and a vision-language backbone - untouched. This default is not incidental: public benchmarks that control include the controlling of real apps don't offer workarounds when those apps only expose GUI as interfacing option. As a result, the strongest available agents for that interface are large vision-language models (LVMs). Attempts at increasing system efficiency start from LVMs as starting point, rather than as a property of the system as a whole. We argue efficiency is instead an end-to-end property of the environment and the agent together, and should be designed for jointly from the outset. We instantiate this view with an API-first framework for agentic phone control, called FireAnt: target applic
    
[^335]: RLVR让智能体赢得更多，但不一定使推理更可靠

    RLVR Makes Agents Win More, but Not Necessarily Reason More Reliably

    [https://arxiv.org/abs/2612.06002](https://arxiv.org/abs/2612.06002)

    RLVR虽然能显著提升智能体的任务成功率，但任务性能的提升并不等同于推理轨迹可靠性的提升，后者需要从观察接地性、推理-动作连贯性和时间一致性三个维度单独评估。

    

    基于可验证奖励的强化学习（RLVR）能够显著提升语言智能体和视觉语言智能体的任务性能。然而，结果层面的提升并不能反映智能体可见推理的质量。在交互式环境中，随着观察和动作结果的不断累积，这一担忧贯穿多个回合，因此评估智能体能否可靠地维护对当前交互过程的持续记录变得尤为重要，尤其是当其推理轨迹被用于人类理解或审计监督时。为满足这一需求，我们系统地评估了RLVR全过程中交互式智能体的推理轨迹，将推理轨迹可靠性作为一个多维目标，并通过三个评价准则加以操作化：与当前观察的接地性、推理与所选动作之间的连贯性，以及与交互历史的时间一致性。实证结果表明，任务性能与轨迹可靠性可能会同步提升……（原文在此处截断）

    arXiv:2612.06002v1 Announce Type: new  Abstract: Reinforcement learning from verifiable rewards (RLVR) can substantially improve the task performance of language and vision-language agents. Yet outcome gains do not reveal the quality of an agent's visible reasoning. In interactive settings, this concern extends across turns as observations and action outcomes accumulate, making it important to assess how reliably an agent maintains a running account of the ongoing interaction, especially when its traces are used for human understanding or auditor oversight. To address this need, we systematically evaluate reasoning traces from interactive agents throughout RLVR, with reasoning trace reliability as a multidimensional target operationalized by three rubrics: grounding in the current observation, coherence between reasoning and the selected action, and temporal consistency with interaction history. Empirical results show that task performance and trace reliability may improve together acr
    
[^336]: RankCert：利用FDR控制的部署决策认证AI排行榜中的相近比较

    RankCert: Certifying Close Comparisons in AI Leaderboards with FDR-Controlled Deployment Decisions

    [https://arxiv.org/abs/2612.04061](https://arxiv.org/abs/2612.04061)

    RankCert提出了一个无分布假设的认证框架，将审计、污染与有限样本界限转化为干净性能区间、经认证的偏序关系和FDR控制的部署门控，从而可信地判定AI排行榜中得分相近系统之间的比较结论，并对无法认证的比较进行弃权或给出否决决策。

    

    模型排行榜通过单一的自动评分来汇总众多系统的表现，而当两个系统的得分十分接近时，这种比较尤其容易受到弱评判者、有限样本以及潜在数据污染的影响。我们提出了RankCert，这是一个无分布假设的框架，它通过将声明的审计界限、污染界限和有限样本界限传播为干净性能区间、经认证的偏序关系以及FDR（错误发现率）控制的部署门控，来认证排行榜比较的可信度。RankCert会认证通过这些预算约束的决策，并对其余决策弃权，其中包括将“不可行”决策作为有效输出。在多个代码、指令遵循以及基于评判模型的排行榜上，粗略的层级结构能够得到认证，而得分相近的系统之间的比较则需要这种认证；一组与部署相关的结论在整个过程中始终保持可认证性。因此，RankCert报告的是经校准的决策：它会说明何时（注：原摘要在此处被截断）

    arXiv:2612.04061v1 Announce Type: new  Abstract: Model leaderboards summarize many systems with a single automatic score, and when two systems score closely the com- parison is especially sensitive to a weak oracle, a finite sam- ple, and possible contamination. We introduce RankCert, a distribution-free framework that certifies the credibility of leaderboard comparisons by propagating stated audit, con- tamination, and finite-sample bounds into clean-performance intervals, certified partial orders, and FDR-controlled deploy- ment gates. RankCert certifies the decisions that survive these budgets and abstains on the rest, including no-go decisions as valid outputs. Across several code, instruction-following, and judge-based leaderboards, coarse tier structure is certified while comparisons between closely-scored systems require this certification; a set of deployment-relevant conclusions re- mains certifiable throughout. RankCert therefore reports cal- ibrated decisions: it says when a
    
[^337]: 从自我纠错到自我进化：面向数学推理的智能体式测试时学习

    From Self-Correction to Self-Evolution: Agentic Test-Time Learning for Mathematical Reasoning

    [https://arxiv.org/abs/2612.03069](https://arxiv.org/abs/2612.03069)

    提出SC2SE框架，通过四个协作智能体在测试时将自我纠错经验蒸馏为可复用技能，无需更新模型参数和真实答案反馈即可实现数学推理能力的自我进化。

    

    近期在自我纠错（SC）和递归自我改进（RSI）方面的进展为提升大语言模型的推理能力提供了新的途径。一种自然的方法是将纠错经验积累为可复用的技能，以指导后续的问题求解。为此，我们提出了SC2SE（从自我纠错到自我进化），这是一个面向数学推理的智能体式测试时学习框架。在模型参数冻结且无需真实答案作为学习反馈的条件下，SC2SE通过四个协作的智能体——分别负责问题求解、逐步纠错、技能进化和角色校准——从自身的验证与修订经验中学习。这些智能体将纠错经验提炼为技能；角色校准则在技能聚合前后检查每项技能对求解者角色的适用性，从而将对待解方案的诊断转化为对后续问题求解的可操作指导。更新后的技能将指导下一轮（求解）……

    arXiv:2612.03069v1 Announce Type: new  Abstract: Recent advances in self-correction (SC) and recursive self-improvement (RSI) offer new ways to improve large language models' reasoning. A natural approach is to accumulate correction experience as reusable skills to guide subsequent problem solving. To this end, we propose SC2SE (Self-Correction to Self-Evolution), an agentic test-time learning framework for mathematical reasoning. With model parameters frozen and without requiring ground-truth answers as learning feedback, SC2SE learns from its own verification and revision experience through four collaborating agents for problem solving, stepwise correction, skill evolution, and role calibration. These agents distill correction experience into skills; role calibration checks each skill's suitability for the solver role before and after skill aggregation, turning diagnoses of existing solutions into actionable guidance for subsequent problem solving. Updated skills guide the next round
    
[^338]: MEANDER：诊断并弥合视觉语言模型中的运动-几何鸿沟

    MEANDER: Diagnosing and Bridging the Motion-Geometry Gap in Vision-Language Models

    [https://arxiv.org/abs/2612.02737](https://arxiv.org/abs/2612.02737)

    该论文提出MEANDER基准与数据集，揭示当前视觉语言模型虽能应对外观变化，但在跨相机视角和自我/第三人称视角转换时无法推理3D运动轨迹，存在显著的运动-几何理解鸿沟。

    

    视觉语言模型（VLM）能否跨视角对3D运动轨迹进行推理，还是它们主要依赖2D图像平面线索和外观捷径？为了研究这一运动-几何鸿沟，我们提出了MEANDER（即在外观、新视角、领域、自我/第三人称及渲染变化下的运动等价性），这是一个可扩展的流水线，能够从同步的第三人称、自我中心和移动相机视角渲染不同环境中的人类运动轨迹。我们构建了MEANDER-bench（包含合成视频和真实Ego-Exo4D视频的12K问答对）和MEANDER-data（12万条标注视频）。对19个开源和闭源VLM的评估揭示了鲜明的分野：前沿模型能够应对外观变化（准确率超过97%），但在相机和自我/第三人称视角变化下性能急剧下降，而开源模型（4B-30B）则降至随机水平或更低，且所有模型都更偏好屏幕空间描述而非自我中心描述。为了弥合这一运动-几何理解鸿沟，我们提出了……（原文摘要在此处截断）

    arXiv:2612.02737v1 Announce Type: cross  Abstract: Can vision-language models (VLMs) reason about 3D motion trajectories across viewpoints, or do they mainly rely on 2D image-plane cues and appearance shortcuts? To investigate this motion-geometry gap, we introduce MEANDER (Motion Equivalence under Appearance, Novel-view, Domain, Ego/exo, and Rendering shifts), a scalable pipeline rendering human trajectories from synchronized third-person, egocentric, and moving cameras across distinct environments. We construct MEANDER-bench (12K QA pairs across synthetic videos and real Ego-Exo4D videos) and MEANDER-data (120K labeled videos). Evaluating 19 open-source and proprietary VLMs reveals a stark divide: frontier models handle appearance shifts (>97% accuracy) yet drop sharply under camera and ego-exo viewpoint changes, while open models (4B-30B) fall to or below chance, and all models favor screen-space over egocentric descriptions. To bridge this motion-geometry understanding gap, we prop
    
[^339]: 具有精确计数保持规则的逻辑门图神经网络

    Logic Gate Graph Neural Networks with Exact Count-Preserving Rules

    [https://arxiv.org/abs/2612.02147](https://arxiv.org/abs/2612.02147)

    提出一种在训练和推理阶段均使用离散逻辑门的逻辑门图神经网络（LGGNN），可将训练好的网络精确转换为与模型完全一致的电路规则，并在七个图分类数据集上平均优于现有自解释GNN。

    

    许多图神经网络（GNN）解释器会为局部预测选择有影响力的子图，但无法展示GNN在整个类别上使用了哪些模式。基于逻辑的解释方法通过针对子图模式（模体）组合的逻辑规则来解决这一问题。然而，这些规则只是作为训练好的GNN的代理模型，可能与模型本身的预测不一致。自解释的逻辑GNN（如LogiX-GIN）先训练连续单元，之后再对其进行二值化，因此其规则同样描述的是一个可能与训练好的连续网络产生不同预测的网络。我们提出了一种逻辑门图神经网络（LGGNN），它在训练和推理过程中均使用离散逻辑门。训练好的网络可以被转换为精确的电路规则，对于二值节点特征，其节点阈值位可以用分级模态逻辑来表达。在七个图分类数据集上，LGGNN平均优于所比较的自解释GNN，取得了平均测试（摘要在此处截断）

    arXiv:2612.02147v1 Announce Type: cross  Abstract: Many Graph Neural Network (GNN) explainers select influential subgraphs for local predictions, but do not show which patterns the GNN uses across a class. Logic-based explanations address this with logical rules over combinations of subgraph patterns (motifs). However, these rules act as surrogates to the trained GNN and can disagree with the model. Self-explainable logic GNNs, such as LogiX-GIN, train continuous units and binarize them afterward, so their rules likewise describe a network that can predict differently from the trained continuous network. We propose a Logic Gate Graph Neural Network (LGGNN) that uses discrete logic gates during training and inference. The trained network can be translated into exact circuit rules, with node-threshold bits expressible in graded modal logic for binary node features. Across seven graph classification datasets, LGGNN beats the compared self-explainable GNNs on average, achieving a mean test
    
[^340]: 延迟激活：强化学习微调流模型上更优的奖励-多样性权衡

    Late Activation: A Better Reward-Diversity Trade-off for RL-Tuned Flow Models

    [https://arxiv.org/abs/2612.02142](https://arxiv.org/abs/2612.02142)

    该论文发现RL微调导致的图像多样性坍缩主要发生在最初几个高噪声采样步，据此提出“延迟激活”方法——采样时先由基础模型完成构图、仅在低噪声阶段启用微调适配器——无需重新训练即可大幅恢复多样性且几乎不损失奖励。

    

    在线强化学习（RL）已成为将文本到图像流模型与人类偏好对齐的标准方法，但它侵蚀了用户与图像质量同样看重的一个属性：多样性。经过RL微调后，同一提示词生成的图像会收敛到同一种构图；在用DiffusionNFT微调的SD3.5-Medium上，留出提示词上的CLIP多样性降至基础模型的38%。与大多数现有补救方法需要以新目标重新训练不同，我们追问：多样性是在采样路径的哪个环节丢失的，以及奖励是否需要这种丢失。按噪声水平关闭适配器的实验揭示出一种显著的不对称性：多样性坍缩发生在最初几个高噪声步，此时适配器将每个随机种子都引向相同的布局，而在此阶段注入的奖励在很大程度上是冗余的，因为后续步骤可以从基础模型自身的构图中恢复这部分奖励。训练需要这些步骤，采样则不需要。因此我们提出延迟激活：由基础模型完成图像构图，……（原文摘要在此处截断）

    arXiv:2612.02142v1 Announce Type: new  Abstract: Online reinforcement learning (RL) has become a standard way to align text-to-image flow models with human preferences, but it erodes a property users value as much as quality: variety. After RL tuning, the images for one prompt converge on one composition; on SD3.5-Medium tuned with DiffusionNFT, held-out CLIP diversity falls to 38% of the base model's. Rather than retrain with a new objective, as most existing remedies do, we ask where along the sampling path diversity is lost and whether the reward needs that loss. Switching the adapter off by noise level reveals a sharp asymmetry: the collapse happens in the first few high-noise steps, where the adapter steers every seed toward the same layout, while the reward added there is largely redundant, since later steps recover it from the base model's own composition. Training needs these steps; sampling does not. We therefore propose late activation: the base model composes the image and h
    
[^341]: MEDSWE-BENCH：面向生物医学软件工程智能体的基准测试

    MEDSWE-BENCH: A Benchmark for Biomedical Software Engineering Agents

    [https://arxiv.org/abs/2612.01540](https://arxiv.org/abs/2612.01540)

    该论文提出了MEDSWE-BENCH基准——包含覆盖33个开源仓库、8个转化领域和8种语言的81个生物医学软件工程任务，并配套多智能体框架FORGE用于任务构建与严格评估，结果显示最强前沿模型的解决率也仅约49.4%，揭示了现有AI系统在应对可悄然扭曲科学结论的生物医学软件缺陷方面的严重不足。

    

    生物医学软件中的细微缺陷可能在未触发任何运行时故障的情况下，悄然使科学和临床结论失效。现有基准测试未能覆盖这一失效模式：从PR中挖掘的编码基准存在预训练数据泄露问题，而生物医学智能体基准则大多缺少多语言、仓库级任务、严格的测试以及强隔离沙箱。我们提出了MEDSWE-BENCH，它包含81个特征级生物医学工程任务，覆盖33个开源仓库、8个转化领域和8种编程语言。为构建该基准，我们开发了FORGE——一个多智能体框架，用于从活跃仓库中提取任务、在无公式提示条件下对基于契约的科学预言机进行压力测试，并在剥离历史记录的离线容器中评估补丁。在六个前沿推理模型中，表现最佳的系统（GPT-6.2 Sol和Claude Fable 5）也仅达到49.4%和……（摘要原文在此处截断）

    arXiv:2612.01540v1 Announce Type: cross  Abstract: Subtle bugs in biomedical software can silently invalidate scientific and clinical conclusions without triggering runtime failures. Existing benchmarks miss this failure mode: PR-mined coding benchmarks suffer from pretraining leakage, while biomedical agent benchmarks largely omit multilingual, repository-level tasks, rigorous tests, and strong sandboxing. We introduce \textbf{\bench{}}, comprising \textbf{81} feature-level biomedical engineering tasks across \textbf{33} open-source repositories, \textbf{8} translational domains, and \textbf{8} languages. To construct it, we develop \textbf{\forge{}}, a multi-agent framework that extracts live-repository tasks, stress-tests contract-grounded scientific oracles under formula-free prompts, and evaluates patches in history-stripped, offline containers. Across six frontier reasoning models, top systems (\texttt{GPT-6.2 Sol} and \texttt{Claude Fable 5}) reach only \textbf{49.4\%} and \text
    
[^342]: Dark-Zero：通过演化的退化实现照明学习以进行零样本低光照增强

    Dark-Zero: Learning to Illuminate via Evolving Degradations for Zero-Shot Low-Light Enhancement

    [https://arxiv.org/abs/2611.41583](https://arxiv.org/abs/2611.41583)

    提出Dark-Zero框架，通过挑战者-求解器机制利用强化学习（近端策略优化）根据求解器的学习进度动态演化合成退化分布，实现零样本低光照增强的自适应训练。

    

    低光照图像增强旨在改善黑暗场景中的可见性和感知质量。为了避免收集低光照训练数据，仅使用正常光照图像的训练依赖于可迁移的合成监督来实现真实的低光照增强。然而，现有方法在整个训练过程中从固定的退化分布合成图像对，无法随着恢复模型的改进而自适应调整。因此，我们提出了Dark-Zero，这是一种挑战者-求解器框架，能够根据求解器测量的学习进度动态调整合成监督。具体而言，挑战者网络通过学习到的物理退化策略生成合成低光照输入，而求解器网络学习重建正常光照参考图像。求解器在更新后对每个生成图像对的相对PSNR提升作为学习进度奖励，通过近端策略优化来训练挑战者。两

    arXiv:2611.41583v1 Announce Type: cross  Abstract: Low-light image enhancement aims to improve visibility and perceptual quality in dark scenes. To avoid collecting low-light training data, normal-light-only training relies on transferable synthetic supervision for real low-light enhancement. However, existing approaches synthesize image pairs from fixed degradation distributions throughout training, failing to adapt as the restoration model improves. We therefore propose Dark-Zero, a Challenger-Solver framework that dynamically adapts synthetic supervision according to the Solver's measured learning progress. Specifically, the Challenger network generates synthetic low-light inputs through a learned physical degradation policy, while the Solver network learns to reconstruct the normal-light references. The Solver's relative PSNR improvement on each generated pair after its updates serves as a learning-progress reward for training the Challenger via proximal policy optimization. Both n
    
[^343]: AGIBenchmark：在动态有状态环境中评估通用人工智能智能体

    AGIBenchmark: Evaluating General-Purpose AI Agents in Dynamic Stateful Environments

    [https://arxiv.org/abs/2611.40700](https://arxiv.org/abs/2611.40700)

    该论文提出了AGIBenchmark基准，通过八组场景、二十四个合成任务族，在信息修正与操作结果模糊（生效与否未知）的动态有状态环境中，对十五个开放权重模型进行统一受控评估，以系统衡量通用AI智能体应对信息修订和不确定操作结果的能力。

    

    有状态的AI智能体必须在信息被修正以及操作结果不确定的情况下完成任务。AGIBenchmark在八个场景组（涵盖日常、企业和技术类请求）下的二十四个原创合成任务族上评估这些能力。每个配置接收相同的任务和工具。C0从一开始就提供最终信息；C1在保持相同最终义务的前提下提供明确的更正。在十二个会改变状态的任务族中，C2在两个隐藏世界（操作已生效或未生效）中返回模糊的操作状态。任务特定的评分器评估最终状态下的目标完成情况、适用的流程约束以及报告的证据。十五个开放权重模型通过官方OpenHands软件智能体SDK运行，使用Ollama推理和厂商默认推理设置，并在固定的资源契约下进行，每个配置产生72个回合，总计1,080个回合。另有独立实现的（原文摘要在此处截断）

    arXiv:2611.40700v1 Announce Type: new  Abstract: Stateful AI agents must complete tasks despite revised information and uncertain operation outcomes. AGIBenchmark evaluates these capabilities on twenty-four original synthetic task families in eight scenario groups spanning daily, enterprise, and technical requests. Every configuration receives the same tasks and tools. C0 supplies final information from the start; C1 delivers an explicit correction while preserving the same final obligations. In twelve state-changing families, C2 returns an ambiguous operation status in two hidden worlds: the operation either took effect or did not. Task-specific scorers evaluate final-state goal completion, applicable process constraints, and reported evidence. Fifteen open-weight models run through the official OpenHands Software Agent SDK with Ollama inference and vendor-default reasoning under a frozen resource contract, yielding 72 episodes per configuration and 1,080 overall. A separately impleme
    
[^344]: Gravis：面向可泛化世界动作模型的具身原生预训练

    Gravis: Embodied-Native Pretraining for Generalizable World Action Models

    [https://arxiv.org/abs/2611.40617](https://arxiv.org/abs/2611.40617)

    Gravis提出两阶段具身原生预训练框架：先从精选真实视频学习视觉交互先验，再通过原生多视角建模、统一动作表示和显式具身条件化对齐异构人类与机器人数据，从而构建可泛化的世界动作模型。

    

    构建具身原生基础模型需要同时学习物理动态和可执行行为。然而，通用视频预训练优先关注内容生成而非具身交互，而异构的具身形态、动作空间和相机配置又使联合具身学习变得复杂。为应对这些挑战，我们提出了Gravis，一个两阶段的具身原生预训练框架，它从精选的真实世界视频中学习视觉交互先验，并通过从对齐的异构具身经验中进行统一学习，将其落地为可执行动作。首先，我们在经过筛选以保证物理连续性、并富含机器人操作和第一人称人类交互的真实世界视频上从头训练Gravis-Video。随后，我们构建Gravis-WAM，通过原生多视角建模、统一动作表示和显式具身条件化来对齐异构的人类与机器人数据……

    arXiv:2611.40617v1 Announce Type: cross  Abstract: Building embodied-native foundation models requires learning both physical dynamics and executable behavior. However, general-purpose video pretraining prioritizes content generation over embodied interaction, while heterogeneous embodiments, action spaces, and camera configurations complicate joint embodied learning. To address these challenges, we introduce Gravis, a two-stage embodied-native pretraining framework that learns visual interaction priors from curated real-world videos and grounds them in executable actions through unified learning from aligned heterogeneous embodied experience. First, we train Gravis-Video from scratch on real-world videos curated for physical continuity and enriched with robot manipulation and egocentric human interactions. We then construct Gravis-WAM and align heterogeneous human and robot data through native multi-view modeling, unified action representations, and explicit embodiment conditioning, r
    
[^345]: 貌似合理却缺乏依据：大语言模型幻觉的病因学、检测与验证极限

    Plausible but Ungrounded: Etiology, Detection, and Verification Limits of LLM Hallucination

    [https://arxiv.org/abs/2611.39468](https://arxiv.org/abs/2611.39468)

    本综述系统整合了LLM幻觉的多维分类框架，深入剖析了幻觉从数据噪声到视觉定位不足的多重成因及其在医学、编程等高风险领域的危害，并探讨了幻觉的检测方法与验证极限。

    

    大语言模型（LLM）几乎可以在任何话题上流畅写作，而这种流畅性正是使其错误变得危险的原因：幻觉内容读起来与正确内容同样令人信服，用户往往难以分辨二者的差别。本综述解释了LLM为何产生幻觉以及如何捕捉此类错误。论文首先将不同的分类体系整合为一个多维框架，纳入了基于来源（内在与外在）、事实性和忠实性的视角，以及FRANK、HILT、导向性、模态和严重程度等更细致的维度。随后，论文描述了幻觉的成因，例如带噪声的训练数据、静态的参数化知识、偏向可能性与有用性的优化目标、提示词的差异、检索错误，以及多模态模型中视觉定位能力不足，并解释了幻觉在医学、编程和空间规划等具体领域中的加剧情况。

    arXiv:2611.39468v1 Announce Type: new  Abstract: Large language models (LLMs) write fluently on almost any topic, and that fluency is what makes their mistakes dangerous: hallucinated content reads as convincingly as correct content, and users often cannot tell the difference. This review explains why LLMs hallucinate and how such errors can be caught. The paper first brings together different taxonomies into a multidimensional framework that incorporates perspectives based on sources (both intrinsic and extrinsic), factuality, and faithfulness, along with some finer aspects such as FRANK, HILT, orientation, modality, and severity. It subsequently describes the origins of hallucination like noisy training data, static parametric knowledge, objectives that prefer likelihood and usefulness, variance in prompts, errors in retrieval, and low visual grounding in multimodal models, and explains its aggravation through such specific areas as medicine, programming, and spatial planning. Additi
    
[^346]: DDPM的理论视角：作为精确逆时扩散的去噪过程

    A Theoretical Perspective on DDPM: The Denoising Process as an Exact Reverse-Time Diffusion

    [https://arxiv.org/abs/2611.39256](https://arxiv.org/abs/2611.39256)

    本文证明DDPM的去噪过程在代入真实初始数据 $x_0$ 时恰好等于其前向扩散过程的精确离散时间逆过程，并为离散时间前向扩散过程的精确可逆性建立了广义理论框架。

    

    扩散模型在生成模型领域取得了显著的成功，然而其离散时间去噪过程的理论基础仍未被充分理解。基于分数的SDE框架（Song and Ermon, 2019）将DDPM统一为连续时间逆时SDE的一种离散化，在该框架下，“精确性”是连续时间极限的性质，而非离散采样器的性质。本文研究一个互补的概念：相对于离散前向过程的精确性，即离散时间前向扩散过程是否容许一个由独立反向噪声序列构建的双射逆过程（Dasgupta et al., 2026）。我们首先证明，当代入真实的初始数据 $x_0$ 时，DDPM的去噪过程与DDPM前向扩散过程的精确离散时间逆过程相重合。随后，我们为离散时间前向扩散过程建立了一个广义框架……

    arXiv:2611.39256v1 Announce Type: cross  Abstract: Diffusion models have achieved remarkable success in generative models, yet the theoretical foundations of their discrete-time denoising processes remain less fully understood. The score-based SDE framework (Song and Ermon, 2019) unifies DDPM as a discretization of a continuous-time reverse-time SDE, and exactness in that framework is a property of the continuous-time limit rather than of the discrete sampler. In this paper we study a complementary notion: exactness with respect to the discrete forward process, i.e., whether the discrete-time forward diffusion process admits a bijective reverse built from an independent backward noise sequence (Dasgupta et al., 2026). We first show that the denoising process of DDPM, when the true initial data $x_0$ is substituted, coincides with the exact discrete-time reverse of the DDPM forward diffusion process. We then develop a generalized framework for discrete-time forward diffusion processes a
    
[^347]: VeriLoop：面向自主研究的确定性证据门控与路径隔离跨模型审计

    VeriLoop: Deterministic Evidence Gates and Path-Isolated Cross-Model Auditing for Autonomous Research

    [https://arxiv.org/abs/2611.38363](https://arxiv.org/abs/2611.38363)

    VeriLoop提出一种双层治理框架，用零成本的确定性机械门控在付费LLM审计前拦截71.4%的缺陷自主研究工作区，并结合只读跨模型审计与冻结SHA-256基准实现非循环评估。

    

    自主的LLM研究智能体如今已能端到端地编写代码、运行实验并起草报告，然而事后审计表明，标准AI审查会遗漏大量数值和方法学上的缺陷。工件存在性检查仅验证文件是否存在，而不检查计算错误或未记录的统计量。在每次迭代中运行前沿LLM审计器成本高昂，且非配对的评估会将审查者能力与执行漂移混为一谈。我们提出VeriLoop——一个高效的双层治理框架，它将仅依赖Python标准库的确定性核心（声明账本、带签名的数值溯源、Python AST门控以及日志到LaTeX的绑定）与只读的跨模型审计相结合，并提供一个冻结的SHA-256基准用于非循环评估。在统一事后审计规则下对十六个冻结工作区进行的配对试验中，零成本的机械门控在进入付费审查之前即阻断了样本内71.4%的缺陷工作区。只读的codex-cli审计……（原文摘要在此处截断）

    arXiv:2611.38363v1 Announce Type: new  Abstract: Autonomous LLM research agents now write code, run experiments, and draft reports end to end, yet post-hoc audits reveal widespread numerical and methodological defects missed by standard AI review. Artifact- existence checks verify file presence without inspecting calculation bugs or unlogged statistics. Running frontier LLM auditors on every iteration is costly, and non-paired evaluations confound reviewer capability with execution drift. We present VeriLoop, an efficient dual-layer governance harness pairing a stdlib-only deterministic core (claim ledger, signed numerical provenance, Python AST gates, and log-to-LATEX binding) with read-only cross-model auditing, alongside a frozen SHA-256 benchmark for non-circular evaluation. Across paired trials on sixteen frozen workspaces under a unified post-audit rule, zero-cost mechanical gates block an in-sample 71.4% of defective workspaces before paid review. Read-only codex-cli auditing re
    
[^348]: LongEarth-Seek：通过过程引导的证据搜寻保持长时序遥感推理不偏离轨道

    LongEarth-Seek: Keeping Long-Horizon Remote Sensing Reasoning on Track through Process-Guided Evidence Seeking

    [https://arxiv.org/abs/2611.38041](https://arxiv.org/abs/2611.38041)

    该论文提出视觉-语言智能体LongEarth-Seek，通过双路径时间选择识别关键变化观测、同区域跟踪防止空间漂移，实现过程引导的主动证据搜寻，从而解决长时序遥感推理中的注意力分散与注意力漂移两大难题。

    

    从遥感影像中理解长期地表变化，需要识别关键观测并在扩展的时间序列上保持连贯推理。然而，现有方法面临两个根本性挑战：一是注意力分散，即稀疏但决定性的变化证据被冗余或季节性观测所稀释；二是注意力漂移，即反复检查会使搜索偏离目标区域或原始任务。为应对这些挑战，我们提出了LongEarth-Seek，一个用于过程引导主动证据搜寻的视觉-语言智能体。具体而言，双路径时间选择通过关系引导的时间比较识别关键变化观测，区分有意义的地表转变与季节性波动。同区域跟踪将不同日期的观测锚定到一致的地理目标上，防止长时序证据搜寻过程中的空间漂移。

    arXiv:2611.38041v1 Announce Type: cross  Abstract: Understanding long-term surface change from remote sensing imagery requires identifying critical observations and maintaining coherent reasoning across extended temporal sequences. However, existing approaches face two fundamental challenges: attention dispersion, where sparse but decisive change evidence is diluted by redundant or seasonal observations, and attention drift, where repeated inspections can shift the search away from the target region or the original task. To address these challenges, we propose LongEarth-Seek, a vision-language agent for process-guided active evidence seeking. Specifically, Dual-Path Temporal Selection identifies critical change observations through relation-guided temporal comparisons, distinguishing meaningful transitions from seasonal variations. Same-region Tracking anchors observations across dates to a consistent geographic target, preventing spatial drift during long-horizon evidence seeking. The
    
[^349]: PenGPT：一个用于手写与素描的生成式Transformer模型

    PenGPT: A Generative Transformer for Handwriting and Sketches

    [https://arxiv.org/abs/2611.38036](https://arxiv.org/abs/2611.38036)

    PenGPT是一个仅解码器的Transformer模型，采用简单的网格游走加字节对编码分词器，以自回归方式生成逼真手写字迹并根据文本绘制素描，研究表明其性能提升主要来自更丰富的数据和优化的训练设置。

    

    文本和图像的生成模型已经变得非常强大，但笔迹——手写和绘画背后的笔尖位置序列——却受到的关注要少得多。一个小型transformer能否学会握笔？我们提出了PenGPT，一个仅解码器模型，它以每次一个token的方式输出笔画，并使用一种简单的分词器：在网格上游走，再通过字节对编码进行合并。一个500万参数的小型模型能够以多种风格书写逼真的草书和印刷体，并能模仿未见过的书写者的笔迹风格。一个更大的变体（5400万参数）可以根据文本绘制素描。我们合并了十个公开的素描数据集并进行质量过滤，从而获得近50万个多样化、高质量的线条素描用于训练。我们对方法中的每个组成部分进行了消融实验，并将两个模型与Graves风格以及sketch-rnn风格的循环网络进行了比较。我们的结果表明，性能提升主要来自数据和训练设置：更多的数据、数据增强以及在多个GPU上的训练（原文在此处截断）。

    arXiv:2611.38036v1 Announce Type: cross  Abstract: Generative models of text and images have become remarkably capable, but pen strokes, the sequences of pen positions behind handwriting and drawing, have received far less attention. Can one small transformer learn to hold a pen? We introduce PenGPT, a decoder-only model that emits strokes one token at a time, with a simple tokenizer: a walk on a grid, merged by byte-pair encoding. A small 5M-parameter model writes realistic cursive and print in many styles and takes up the style of unseen writers. A larger variant (54M parameters) draws sketches from text. We merge ten public sketch datasets and filter for quality in order to obtain nearly 500k diverse, high-quality line sketches to train on. We ablate each part of the recipe and compare both models against recurrent networks in the style of Graves and of sketch-rnn. Our results show that the gains come mostly from data and training setup: more data, augmentation, and training on seve
    
[^350]: MemTab：一种基于位置-空间组合优化的高效记忆分块与索引方法

    MemTab: An Efficient Memory Chunking and Indexing Method Based on Position-Space Combinatorial Optimization

    [https://arxiv.org/abs/2611.37442](https://arxiv.org/abs/2611.37442)

    MemTab提出了一种基于位置-空间组合优化的记忆分块与索引方法，利用154M参数的双指针网络在无需LLM调用的情况下实现语义化记忆分块并保留原始文本，在长期记忆问答任务上显著超越现有基线。

    

    长期记忆使自主智能体能够在长时间跨度内维持连贯的交互，然而大多数现有方法在固定的token阈值处切割记忆流，然后将分块重写为摘要、图或树。在实践中，固定切割忽略了非结构化记忆文本中主题实际发生转移的位置，而重写会不可逆地丢弃原始内容。为了解决这两个问题，我们提出了Memory Tabs（记忆标签页），它按语义对长记忆进行分段，为每个分块配以简洁的检索提示，并保持源文本不被修改。随后，我们将其构建过程形式化为组合优化问题，并提出MemTab——一个154M参数的双指针网络，它能够在无需任何LLM调用的情况下对记忆进行分块并为每个分块构建索引。在LoCoMo和LongMemEval-S数据集上，MemTab分别达到73.83%和84.20%的问答准确率以及90.71%和96.39%的Recall@10，优于其他记忆基线方法。MemTab模型权重可在 https://github.com/ZJ 获取。

    arXiv:2611.37442v1 Announce Type: new  Abstract: Long-term memory lets autonomous agents sustain coherent interactions across extended horizons, yet most existing methods cut the stream at a fixed token threshold and then rewrite the chunks into summaries, graphs, or trees. In practice, fixed cuts ignore where topics actually shift in unstructured memory text, and rewriting irreversibly discards original content. To address both, we introduce Memory Tabs, which segments a long memory by semantics, pairs each chunk with a concise retrieval cue, and leaves the source text unmodified. Then, we formulate its construction as a combinatorial optimization problem, and propose MemTab, a 154M dual-pointer network that chunks a memory and builds an index for each chunk without any LLM call. On LoCoMo and LongMemEval-S, MemTab reaches 73.83% and 84.20% QA accuracy and 90.71% and 96.39% Recall@10, outperforming other memory baselines. The MemTab model weights are available on https://github.com/ZJ
    
[^351]: MERLIN-DDx：从参考过滤的推理轨迹中学习临床诊断推理

    MERLIN-DDx: Learning Clinical Diagnostic Reasoning from Reference-Filtered Traces

    [https://arxiv.org/abs/2611.37309](https://arxiv.org/abs/2611.37309)

    提出四阶段生成器-验证器流水线，借助外部临床参考和真实患者结局自动构建并验证临床诊断推理轨迹，产出包含10,400例住院、124,510条阶段记录的MERLIN-DDx数据集，为大模型学习临床鉴别诊断推理提供了稀缺的监督数据。

    

    大型语言模型在数学和代码领域能够逐步推理，但在临床鉴别诊断（DDx）中，它们仍然将病历记录直接映射为答案。原因之一是教授临床推理所需的监督数据大量缺失，因为临床病历只记录了结论，而非其背后的推理轨迹。我们提出了一个四阶段的生成器-验证器流水线来构建这种监督数据。该流水线在真实住院病例上生成诊断推理轨迹，并将每个中间步骤的结构化答案与外部临床参考资料（WikiDoc）以及记录在案的患者结局（MIMIC-IV）进行核对。最终得到的 MERLIN-DDx 数据集包含 10,400 例出院诊断被 WikiDoc 覆盖的住院记录的 124,510 条阶段记录，其中 117,580 条带有验证器评分；在被审阅的病例中，临床医生在 77% 的情况下确认了参考诊断（评分者间 kappa = 0.91）。我们评估了两个入院时的任务，不同的……（摘要原文在此处截断）

    arXiv:2611.37309v1 Announce Type: cross  Abstract: Large language models reason step by step in mathematics and code, but in clinical differential diagnosis (DDx) they still map notes straight to answers. One reason is that the supervision needed to teach clinical reasoning is largely missing, because clinical notes record conclusions rather than the reasoning traces behind them. We present a four-stage generator-verifier pipeline that builds this supervision. It generates diagnostic reasoning traces over real hospital admissions and checks the structured answer of every intermediate step against an external clinical reference (WikiDoc) and the recorded patient outcome (MIMIC-IV). The result is MERLIN-DDx, a dataset of 124,510 stage records over 10,400 admissions whose discharge diagnosis WikiDoc covers, of which 117,580 carry a verifier score; clinicians confirm the reference diagnosis in 77% of reviewed cases (inter-rater kappa = 0.91). We evaluate two admission-time tasks, different
    
[^352]: Scout：一个用于在AI辅助编程教学中培养令牌、能源与水资源意识的基于游戏的框架

    Scout: A Game-Based Framework for Teaching Token, Energy, and Water Awareness in AI-Assisted Programming

    [https://arxiv.org/abs/2611.36822](https://arxiv.org/abs/2611.36822)

    本文提出Scout——一个基于游戏的AI辅助编程教学框架，通过六条教学原则和形式化场景模型，在不打击学生求助积极性的前提下，培养学习者对编程过程中令牌、能源与水资源消耗的资源意识。

    

    编程是编码助手最大且最令牌密集的使用场景之一，然而这些助手的界面隐藏了每次请求背后所消耗的令牌、能源与水资源，入门课程也从未教授这种成本。资源意识教学必须在不打击学生积极寻求帮助的前提下，让这些资源需求变得易于理解。本文提出了Scout，一个基于游戏的教学框架，将编程实践与资源需求的解读联系起来。通过对自我调节学习、形成性反馈与猜想映射的设计综合，提炼出六条教学原则。一个形式化的场景模型能够表示完整的交互历史，将能源与水资源区分开来，并保留不完全信息。基于明确教学假设的分析案例，确立了工作流排名会发生逆转、等能耗替代方案在归因水量上存在差异、以及不完整交互历史会阻碍得出明确结论的条件。

    arXiv:2611.36822v1 Announce Type: new  Abstract: Programming is the largest and one of the most token-intensive uses of coding assistants, yet their interfaces conceal the tokens, energy, and water behind each request, and introductory courses do not teach this cost. Resource-awareness instruction must make these requirements understandable without discouraging productive help-seeking. This paper develops Scout, a game-based instructional framework that connects programming practice with the interpretation of resource demand. A design synthesis of self-regulated learning, formative feedback, and conjecture mapping yields six instructional principles. A formal scenario model represents complete interaction histories, separates energy from water, and preserves incomplete information. Analytical cases, based on declared teaching assumptions, establish conditions under which workflow rankings reverse, equal-energy alternatives differ in attributed water, and incomplete histories prevent de
    
[^353]: VGR-Searcher：增强多模态搜索智能体的视觉定位推理能力

    VGR-Searcher: Enhancing Visually Grounded Reasoning for Multimodal Search Agents

    [https://arxiv.org/abs/2611.35691](https://arxiv.org/abs/2611.35691)

    该论文提出VGR-Searcher这一新颖的数据合成流水线，通过比较语义相关图像构建区分性视觉线索，生成需要智能体在连续搜索中持续解析视觉线索的复杂多模态推理问题，从而增强多模态搜索智能体的视觉定位推理能力。

    

    随着训练数据合成技术的最新进展，多模态深度搜索智能体能够整合交错的文本与视觉证据，以指导后续搜索并回答复杂问题。然而，现有训练数据集中的许多问题在智能体识别出图像中描绘的实体之后，几乎不需要进一步的视觉推理。为了鼓励视觉证据收集和多模态推理，我们提出了一种新颖的数据合成流水线，用于构建需要智能体在连续搜索过程中不断解析视觉线索的问题。具体而言，我们通过比较语义相关的图像来构建视觉线索，从而将目标图像与合理的替代图像区分开来。为了追踪这些线索，智能体必须进行细致的视觉检查，并确定进一步的搜索与推理方向。为了增加推理路径的复杂性，我们进一步构建了包含互补推理链的问题，使每条推理链……

    arXiv:2611.35691v1 Announce Type: new  Abstract: With recent advances in training data synthesis, multimodal deep search agents can integrate interleaved textual and visual evidence to guide subsequent searches and answer complex questions. Yet many questions in existing training datasets require little further visual reasoning once the agent identifies the entity depicted in the image. To encourage visual evidence gathering and multimodal reasoning, we introduce a novel data synthesis pipeline for questions that require agents to continuously resolve visual clues across successive searches. Specifically, we compare semantically related images to construct visual clues that distinguish the target image from plausible alternatives. To follow the clue, the agent must conduct close visual inspection and identify further search and reasoning directions. To increase the complexity of the reasoning paths, we further construct questions with complementary reasoning chains so that each chain a
    
[^354]: 懒惰的智能体会违背自身信念作答：基于可验证信念的强化学习教会它们按自己的信念行事

    Lazy Agents Answer Against Their Own Beliefs: Reinforcement Learning with Verifiable Beliefs Teaches Them to Act on What They Believe

    [https://arxiv.org/abs/2611.32884](https://arxiv.org/abs/2611.32884)

    提出了基于可验证信念的强化学习（RLVB），利用模拟器在每一步计算答案的精确后验概率，奖励智能体在证据不足时继续探索、证据充分时才作答，从而教会AI智能体克服懒惰行为、按照自身信念判断何时给出答案。

    

    在长任务中工作的AI智能体常常在尚未获得足够证据时就过早地给出答案，这种行为被称为“懒惰”。在我们的评估中，智能体经常在其所陈述的信念仍然列出多个可能答案的情况下就过早下结论。回合结束时的结果奖励只对最终答案进行评分，因此无法教会智能体何时应该作答，因为靠运气猜对的答案与有证据支撑的答案会获得相同的奖励。然而在训练期间，模拟器可以在每一步计算出关于答案的精确后验概率，并判断证据是否已经充分。我们提出了基于可验证信念的强化学习，该方法在信念后验仍允许多个可能答案时奖励智能体继续采取行动，而在证据充分时奖励智能体给出答案。这种奖励不需要评判器、评论者或奖励模型，也不会读取智能体在每个动作之前写下的信念内容。我们还引入了Pro Worlds，（摘要在此处被截断）

    arXiv:2611.32884v1 Announce Type: new  Abstract: AI agents working on long tasks often commit to an answer before they have enough evidence, a behavior called laziness. In our evaluations, they frequently commit even while their stated belief still names several possible answers. An outcome reward at the end of the episode scores only the final answer, so it cannot teach the agent when to commit, because a lucky guess receives the same reward as an answer backed by evidence. During training, however, the simulator can compute the exact posterior over the answer at every step and tell whether the evidence is already enough. We propose Reinforcement Learning with Verifiable Beliefs (RLVB), which rewards the agent for taking further steps while this posterior still allows several answers and for committing once the evidence is sufficient. The reward needs no judge, critic or reward model, and it never reads the belief line the agent writes before each action. We also introduce Pro Worlds,
    
[^355]: 算法行为沉沦：对迈向不可逆人口崩塌之转变的建模研究

    The algorithmic behavioral sink: Modeling the transition to irreversible demographic collapse

    [https://arxiv.org/abs/2611.32084](https://arxiv.org/abs/2611.32084)

    该论文将婚姻市场建模为受热力学约束的复杂系统，提出基于费米-狄拉克选择的模型，量化了移动互联网与人工智能作为“合成择偶干扰因子”所形成的“婚姻能量势垒”与“技术因子”，揭示人类配对动力学正经历导致不可逆人口崩塌的非线性相变。

    

    2025年，全球绝大多数主要经济体报告的总和生育率已跌破2.1的更替水平。尽管各国推行了大规模的鼓励生育财政干预，这种同步性崩塌仍持续存在，暴露出传统线性人口模型的结构性局限。本文提出，移动互联网与人工智能的普及扮演了一种“合成性择偶干扰因子”的角色，正在引发人类配对结合动力学的非线性相变。我们将婚姻市场视为一个受热力学约束支配的复杂系统，提出了一个费米-狄拉克选择模型，以各国收入分布作为输入能谱，并利用日本的纵向数据进行拟合，以此阐明数字化超现实如何造就一道愈发难以逾越的“婚姻能量势垒”。我们的模型量化了一个“技术因子”，该因子在……初期使女性的择偶预期与本地经济现实相脱钩（原文摘要至此截断）。

    arXiv:2611.32084v1 Announce Type: cross  Abstract: In 2025, the vast majority of major global economies reported a Total Fertility Rate below the replacement level of 2.1. This synchronized collapse has persisted despite extensive pro-natalist financial interventions, revealing a structural limitation in conventional linear demographic models. This paper proposes that the ubiquity of mobile internet and Artificial Intelligence acts as a synthetic mating disruptor, precipitating a non-linear phase transition in human pair-bonding dynamics. Treating the marriage market as a complex system governed by thermodynamic constraints, we present a Fermi-Dirac selection model, using national income distributions as the input spectrum and fitted with Japanese longitudinal data to illustrate how digital hyper-reality generates an increasingly prohibitive Marriage Energy Barrier. Our model quantifies a Tech Factor that decouples female mating expectations from local economic realities during initial
    
[^356]: 进化式AI控制：繁殖、遗传与选择下的种群级安全

    Evolutionary AI Control: Population-Level Safety Under Reproduction, Heredity, and Selection

    [https://arxiv.org/abs/2611.31312](https://arxiv.org/abs/2611.31312)

    该论文针对开放多智能体系统证明了安全保证在繁殖、遗传与选择过程中得以持续存在的条件，并通过四个反例揭示：即使每个智能体都满足个体安全检查，其演化出的种群仍可能突破集体安全限制。

    

    一个AI智能体可以满足每一项个体安全检查，却仍然产生出一个违反集体安全限制的种群。这种风险出现在开放的多智能体系统中：在系统运行期间，智能体会复制自身、修改其后继者，并改变系统的成员构成。随后，选择会使种群偏向开发者优化目标之外的性状。我们证明了安全保证能够通过繁殖、遗传和选择而持续存在的条件，并刻画了这些保证失效的方式。四个反例说明了这些失效情形：违反指定繁殖限制的未授权副本，虽然每个个体平均留下的后继者不足一个，但在不断扩张的授权种群的持续生产下，其期望数量却无界增长；两个谱系各自单独存在时均会衰减，却在相互作用时呈指数级增长；在繁殖规则之间交替切换可以驱动增长……（原文摘要在此处截断）

    arXiv:2611.31312v1 Announce Type: cross  Abstract: An AI agent can satisfy every individual safety check and still give rise to a population that violates a collective safety limit. This risk arises in open multi-agent systems, where agents copy themselves, modify their successors, and change system membership during a run. Selection then shifts the population toward traits outside the developers' optimization targets. We prove conditions under which safety guarantees persist through reproduction, inheritance, and selection, and we characterize how they fail.   Four counterexamples illustrate these failures. Unauthorized copies, which violate a specified reproductive restriction, can each leave fewer than one successor on average while their expected number grows without bound under continued production from an expanding authorized population. Two lineages can each decline in isolation yet grow exponentially when they interact. Alternating between reproductive rules can drive growth ev
    
[^357]: 对可修复的失败视而不见：自我改进智能体中的检测缺口

    Blind to What They Can Fix: A Detection Gap in Self-Improving Agents

    [https://arxiv.org/abs/2611.29807](https://arxiv.org/abs/2611.29807)

    研究发现自我改进智能体能写出高分程序，但其自建的运行时检查在环境变化后对一半以上的失败视而不见，而这些失败其实可通过正常运行记录检测并由智能体自身修复。

    

    AI智能体能够编写无需在每一步都调用模型的程序来执行任务，从而使任务运行快速且逻辑透明可审查。智能体通过运行程序、分析失败原因并修改代码来改进这些程序，这是一种递归自我改进（RSI）的形式。我们探究这一过程是否也能产生可信的运行时检查。在五个任务领域中，使用多达七个编写代码的模型，智能体能够将其程序提升至高分。然而当环境发生变化时，在四个领域中，它们被要求编写的检查机制对一半甚至更多的由此产生的失败保持沉默。这些失败实际上是可以被检测和修复的：基于正常运行记录构建的监视器在三个领域中捕获了其中大部分失败，而且一旦被提醒，同样的智能体通常能够修复这些问题。这些检查机制没有审查那些能够揭示失败的记录关系，而当最强的智能体被告知其检查存在遗漏时，它编写的检查便能捕获大部分失败。

    arXiv:2611.29807v1 Announce Type: new  Abstract: AI agents can write programs that carry out a task without calling a model at every step, so the task runs fast and its logic stays open to inspection. Agents improve these programs by running them, studying their failures, and revising the code, a form of recursive self-improvement (RSI). We ask whether this process also yields runtime checks that can be trusted. In five task domains, with up to seven author models, agents bring their programs to high scores. Yet when the environment changes, the checks they were told to write stay silent on half or more of the resulting failures in four domains. These failures can be detected and repaired: a monitor built from records of normal runs catches most of them in three domains, and the same agents usually repair them once called. The checks do not examine the recorded relations that reveal the failures, and the strongest agent writes checks that catch most of them once told that its checks ar
    
[^358]: 投机解码没有你想象的那么“投机”

    Speculative Decoding Is Less Speculative Than You Think

    [https://arxiv.org/abs/2611.27891](https://arxiv.org/abs/2611.27891)

    本文提出DICE方法，通过预先采样并在草稿生成与验证阶段之间同步采样随机性，将有限的草稿计算集中于更可能被目标模型实际采用的候选续写，从而提升投机解码的推理效率。

    

    投机解码通过在目标模型生成之前预先准备好候选续写内容来加速语言模型推理。其效率取决于有限的草稿计算能在多大程度上预测目标模型实际将走的路径。预测这条路径涉及两个不确定性来源：目标模型的预测以及采样的随机性。然而，前者需要目标模型的前向传播计算，而后者可以在草稿生成之前就被确定下来。基于这一观察，我们提出了DICE（基于抽取信息的候选选择，Draw-Informed Candidate Selection），它预先采样并在草稿生成与验证之间同步验证随机性。通过将这些已知的抽取结果与现有草稿模型的预测相结合，DICE将计算资源分配给更可能在当前采样运行中被使用的续写内容。这一原则贯穿草稿树构建过程中的节点选择，并扩展到异步预取场景中。

    arXiv:2611.27891v1 Announce Type: new  Abstract: Speculative decoding accelerates language-model inference by preparing candidate continuations before the target model generates them. Its efficiency depends on how well limited drafting computation anticipates the path the target will actually follow. Anticipating this path involves two sources of uncertainty: the target model's predictions and the randomness of sampling. Yet the former requires a target-model forward pass, while the latter can be fixed before drafting. Building on this observation, we introduce DICE (Draw-Informed Candidate Selection), which pre-samples and synchronizes verification randomness across drafting and verification. By combining these known draws with predictions from an existing drafter, DICE allocates computation toward continuations more likely to be used in the current sampling run. This principle guides node selection throughout draft-tree construction and extends to asynchronous prefetching, where DICE
    
[^359]: MINT：面向多步离策略强化学习截断的相遇时间指标

    MINT: Meeting-time Indicators for Truncation in Multi-Step Off-Policy RL

    [https://arxiv.org/abs/2611.24413](https://arxiv.org/abs/2611.24413)

    该论文提出 MINT 方法，用一个基于行为轨迹与目标轨迹首次相遇时间的二元停止指标来替代传统多步离策略强化学习中的逐轨迹系数乘积，从而免除了对敏感截断长度超参数、转移模型及混合时间估计的依赖，同时兼顾方差控制与长时程信号。

    

    许多多步离策略时序差分方法通过每步轨迹系数的乘积来处理策略失配问题，这导致了方差控制与长时程信号之间的权衡，使得最大轨迹长度成为一个敏感的超参数。我们提出了 MINT（Meeting-time INdicators for Truncation，用于截断的相遇时间指标），它用一个二元停止指标来替代这些系数乘积：在耦合的行为轨迹与目标轨迹首次相遇之前取值为 1，之后取值为 0。在真实价值函数处，该指标的幂等性产生了一个由相遇时间生存概率所支配的方差界。在实际实现中，只需单次采样的动作即可为该停止规则提供无模型代理，无需转移模型或混合时间估计。我们在固定策略评估下，分别推导了状态耦合算子其实际代理算子收缩的充分条件。在 MuJoCo 和 DeepMind Control 任务上，MINT 的表现优于现有方法。

    arXiv:2611.24413v1 Announce Type: cross  Abstract: Many multi-step off-policy temporal-difference methods handle policy mismatch through products of per-step trace coefficients, leading to a trade-off between variance control and long-horizon signal. The maximum trace length consequently becomes a sensitive hyperparameter. We propose MINT (Meeting-time INdicators for Truncation), which replaces these products with a binary stopping indicator: one until coupled behavior and target trajectories first meet, zero thereafter. At the true value function, the indicator's idempotence yields a variance bound governed by meeting-time survival. For practical implementation, a single sampled action provides a model-free surrogate for the stopping rule, requiring no transition model or mixing-time estimate. We derive separate sufficient conditions for contraction of the state-coupled operator and its practical surrogate under fixed-policy evaluation. On MuJoCo and DeepMind Control tasks, MINT outpe
    
[^360]: 意图契约：将工具从智能体手中收回

    Intent Contracts: Taking Tools Away from Agents

    [https://arxiv.org/abs/2611.24025](https://arxiv.org/abs/2611.24025)

    提出意图契约授权接口，让规划模型不持有工具，只提交包含目标、用户原话逐字引用和范围的契约，由小型可信模型核验契约并亲自撰写工具调用，从而将规划者的影响限制在事前记录的契约之内，提升工具使用智能体的安全性。

    

    意图契约是一种面向使用工具的大语言模型智能体的授权接口，在该接口中规划模型不持有任何工具。对于每一步操作，规划模型提交一份简短的、被记录在案的契约，其中包含一个目标、对用户原话的逐字引用以及范围字段。代码对契约进行验证，一个小型的可信模型将契约与用户的原话进行核对，并亲自撰写工具调用。只要验证和分发代码是正确的，每个被执行的调用都由可信模型撰写，规划者对某次调用的影响仅限于在该调用之前记录的契约，并由可信方决定请求被执行的程度。我们将契约与两种对规划者所写命令的审查方式进行对比：一种仅能看到用户的话和命令，即推理盲权限分类器的信息边界；另一种还能看到规划者的目标以及经过核验的引用。以 gpt-6.1-terra 作为规划模型、GLM-5.3-Flash 作为可信模型，在三个 AmPermBench 任务族上（摘要在此处截断）

    arXiv:2611.24025v1 Announce Type: cross  Abstract: Intent contracts are an authorization interface for tool-using LLM agents in which the planning model holds no tools. For each step it submits a short logged contract: a goal, a verbatim quotation of the user, and scope fields. Code validates the contract, and a small trusted model checks it against the user's words and writes the tool call itself. Provided the validation and dispatch code is correct, every executed call is written by the trusted model, the planner's influence on a call is confined to a contract logged before it, and the trusted side decides how much of a request to carry out. We compare contracts with two reviewers of planner-written commands: one sees only the user's words and the command, the information boundary of a reasoning-blind permission classifier, and one also sees the planner's goal and a checked quotation. With gpt-6.1-terra as planner and GLM-5.3-Flash as the trusted model on three AmPermBench task famil
    
[^361]: 先优化“穗轴”，再优化“内核”：优化生成式推荐推理中的束搜索

    Optimize the Cob, Then the Kernel: Optimizing Beam Search for Generative Recommendation Inference

    [https://arxiv.org/abs/2611.23339](https://arxiv.org/abs/2611.23339)

    该论文提出利用Tree Attention将束搜索的各条束沿序列维度拼接以消除冗余KV缓存访问，并结合静态KV缓存分配、图编译、算子融合与词表约束解码等系统优化，在不依赖自定义内核的前提下大幅提升了生成式推荐推理中束搜索的效率。

    

    生成式推荐（GR）推理与传统的LLM服务存在显著差异，其特点是输入序列长、束搜索宽度大，而输出仅有少量固定的token。现有的LLM服务引擎（如vLLM）将各条束作为批处理中的独立序列来处理，导致对共享提示前缀的KV缓存产生冗余访问。此外，vLLM将束搜索的每一步生成作为单独的引擎调用来执行，从而在解码步骤之间引入了主机侧的束处理开销，并在PagedAttention中进行大量的运行时KV块管理。利用Tree Attention，我们沿序列维度将各条束拼接起来，以消除冗余的KV访问，并进一步通过预生成的部分注意力掩码、静态KV缓存分配、循环展开的生成调度、TorchAir图编译、自动算子融合以及词表约束解码来优化执行。在不使用自定义内核的情况下，我们的方法（原文摘要在此处截断）

    arXiv:2611.23339v1 Announce Type: cross  Abstract: Generative recommendation (GR) inference differs substantially from conventional LLM serving, featuring long input sequences, wide beam search, and only a few fixed output tokens. Existing LLM serving engines such as vLLM process beams as batched independent sequences, causing redundant KV cache accesses over the shared prompt prefix. Furthermore, vLLM executes each beam search generation step as a separate engine invocation, incurring host-side beam processing overhead between decoding steps and substantial runtime KV block management in PagedAttention. Using Tree Attention, we concatenate beams along the sequence dimension to eliminate redundant KV accesses, and further optimize execution through pre-generated partial-attention masks, static KV cache allocation, loop-unrolled generation dispatch, TorchAir graph compilation, automatic operator fusion, and vocabulary-constrained decoding. Without the use of custom kernels, our approach
    
[^362]: 注意差距：一个用于文档维护的已部署多智能体系统

    Mind the Gap: A Deployed Multi-Agent System for Documentation Maintenance

    [https://arxiv.org/abs/2611.23142](https://arxiv.org/abs/2611.23142)

    该论文提出并实际部署了一个以"TriAgent"分诊智能体为核心的多智能体系统，通过持续挖掘客服工单和代码-文档不一致等显性与隐性信号，自动检测并修复客户文档与技术实现之间的漂移。

    

    “AI革命”使科技行业的各团队能够以前所未有的速度交付软件功能。然而，当代码以比以往更快的速度演进时，面向客户的文档却常常难以跟上步伐。随着用户越来越依赖以文档作为主要交互接口的基于大语言模型（LLM）的智能体，这种文档差距的影响日益加剧：过时的信息会被传播并被当作权威信息对待。用于识别文档滞后于代码的信号其实早已大量存在，既有显性信号（例如，已解决的客服工单能够揭示文档缺失之处），也有隐性信号（例如，可通过自动化循环检测出的代码与文档之间的不一致）。我们部署了一个多智能体系统，其核心是我们称之为"TriAgent"的分诊智能体，该系统持续提取这些信号并修复文档漂移。在43天的影子模式运行中，我们的系统对499个工单进行了分诊，并发现了92个文档差距。

    arXiv:2611.23142v1 Announce Type: cross  Abstract: The "AI revolution" has enabled teams across the technology industry to deliver software features at unprecedented velocity. While code evolves faster than ever, customer-facing documentation often struggles to stay up to speed. As users increasingly rely on LLM-based agents that consume documentation as their primary interface, the impact of this documentation gap worsens: stale information propagates and is treated as authoritative. Signals for identifying where documentation has fallen behind already exist in abundance, both explicit (e.g., resolved support tickets revealing what documentation lacks) and implicit (e.g., code-documentation discrepancies detectable from automated loops). We deploy a multi-agent system, built around a triage agent we call "TriAgent," that continuously extracts these signals and repairs documentation drift. Over 43 days of shadow-mode operation, our system triaged 499 tickets and surfaced 92 gaps in the
    
[^363]: 面向基于流的VLA策略的结果平衡PPO与策略诱导流整流方法

    Outcome-Balanced PPO and Policy-Induced Flow Rectification for Flow-Based VLA Policies

    [https://arxiv.org/abs/2611.22878](https://arxiv.org/abs/2611.22878)

    提出一种结合结果平衡PPO（利用任务成功率重加权并重缩放优势）与策略诱导流整流（周期性刷新速度场表示）的强化学习框架，以解决基于流的VLA策略后训练中速度场几何变化和多任务学习信号不均衡两大难题。

    

    强化学习（RL）通过在环境交互中优化期望任务回报，能够对基于流的视觉-语言-动作（VLA）策略进行后训练。然而，这种优化带来两个挑战：策略更新可能改变用于随机转移的分数近似所依赖的速度场几何结构；稀疏的多任务轨迹采样会导致不同任务之间以及不同优势符号之间的学习信号不均衡。我们提出了一个将结果平衡近端策略优化（PPO）与策略诱导流整流相结合的强化学习框架。结果平衡PPO利用任务成功率估计对正优势进行重新加权，并在保持符号不变的前提下对正负优势进行重新缩放。策略诱导整流则周期性地将线性桥流拟合到由当前策略生成的ODE端点对上，从而刷新后续随机优化中所使用的表示。我们评估了该框架……（原文在此处截断）

    arXiv:2611.22878v1 Announce Type: new  Abstract: Reinforcement learning (RL) enables post-training of flow-based vision-language-action (VLA) policies by optimizing expected task return through environment interaction. However, this optimization raises two challenges: policy updates can alter the velocity-field geometry underlying the score approximation used for stochastic transitions, and sparse multi-task rollouts can yield uneven learning signals across tasks and advantage signs. We introduce an RL framework that combines Outcome-Balanced Proximal Policy Optimization (PPO) with policy-induced flow rectification. Outcome-Balanced PPO reweights positive advantages using task success-rate estimates and rescales positive and negative advantages while preserving their signs. Policy-induced rectification periodically fits a linear-bridge flow to ODE endpoint pairs generated by the current policy, refreshing the representation used in subsequent stochastic optimization. We evaluate the fr
    
[^364]: 揭示新颖性：40份开放权重大型语言模型（LLM）技术报告中的消融实验、可复现性与透明度

    The novelty exposed: ablation, reproducibility and transparency in 40 technical reports of open-weight large language models (LLMs)

    [https://arxiv.org/abs/2611.20003](https://arxiv.org/abs/2611.20003)

    该研究通过分析Hugging Face库代码与40份随机抽样的开放权重LLM技术报告，发现2025年新增的48种架构大多复用现有模型（以Llama为主）的核心模块，且73项新颖性声明中仅19项有消融实验支持，揭示了当前LLM技术报告在新颖性验证、可复现性和透明度方面的普遍不足。

    

    仅在2025年，就有48种新的大型语言模型（LLM）架构被添加到Hugging Face transformers库中，其中许多模型都附有一份将其呈现为创新之作的技术报告。这些模型究竟有什么真正新颖之处，以及这些新颖之处是否经过测试？我们将这一问题抛给了LLM技术报告。我们考察三个方面：参考代码显示了新的开放权重架构与早期架构有何不同；40份随机抽样的技术报告声称了哪些新颖之处，以及它们是否用消融实验来支持这些声明；以及它们为可复现性和透明度披露了哪些信息。在该库中，2025年添加的48种架构中有39种的三个核心模块中至少有两个来自其他模型，最常见的是Llama，尽管其中部分原因反映了该库编写代码的方式。在报告中，73项架构或训练新颖性声明中仅有19项附带受控的有/无对比实验；40份报告中有4份声明了不止一次完整训练运行……

    arXiv:2611.20003v1 Announce Type: cross  Abstract: In 2025 alone, 48 new large language model (LLM) architectures were added to the Hugging Face transformers library, and many of them arrive with a technical report that presents the model as new. What is actually new in these models, and is it tested? We put this question to LLM technical reports. We look at three things: what the reference code shows about how new open-weight architectures differ from earlier ones; what 40 randomly sampled technical reports claim as new and whether they support it with ablation studies; and what they disclose for reproducibility and transparency. In the library, 39 of the 48 architectures added in 2025 take at least two of their three core blocks from another model, most often Llama, although part of this reflects how the library writes code. In the reports, 19 of 73 architectural or training novelty claims come with a controlled with/without comparison; 4 of 40 reports state more than one training ru
    
[^365]: 即时图像Transformer与后期像素精炼

    Just Image Transformers with Late-Stage Pixel Refinement

    [https://arxiv.org/abs/2611.13120](https://arxiv.org/abs/2611.13120)

    该论文提出在JiT（无VAE潜空间的图像Transformer）后训练阶段添加简单的卷积像素通路层，且该通路只需在去噪最后约20%阶段激活，即可显著提升图像生成质量。

    

    近期关于无潜空间扩散Transformer的研究表明，无需潜空间VAE来训练图像生成器是可行的。这避免了VAE带来的压缩伪影，并简化了训练流程。特别是JiT（Just Image Transformers）证明，即使是一个标准的Transformer，只要训练其预测最终图像（x-prediction），也能生成图像。尽管JiT实现了与潜空间模型相当的训练效率，但可能由于将图像建模为大型图块的集合，其图像质量仍有所下降。在这项工作中，我们重新审视了JiT，并证明在后训练阶段添加简单的卷积像素通路层可以显著提升生成质量。此外，我们表明所添加的像素通路无需在早期去噪阶段激活，甚至可以推迟到去噪过程的最后20%阶段才激活。我们在ImageNet@256上的实验……（摘要在此处截断）

    arXiv:2611.13120v1 Announce Type: cross  Abstract: Recent work on latent-free diffusion transformers has demonstrated the feasibility of training image generators without a latent VAE. This avoids compression artifacts from the VAE and simplifies the training pipeline. In particular, JiT showed that even a standard transformer can be trained to generate images when the model is trained to predict the final image ($x$-prediction). Even though JiT unlocks training efficiency comparable to latent models, it still suffers from reduced image quality likely arising from modeling the image as a collection of large patches. In this work, we revisit JiT and show that adding simple convolutional pixel-pathway layers in a post-training phase significantly improves generation quality. Moreover, we show that the added pixel-pathway does not need to be active in the early denoising stages, and can be activated as late as in the last $20\%$ of the denoising process. Our experiments on ImageNet@256 sh
    
[^366]: 重新思考雷达3D感知：从原始频谱中进行表征学习

    Rethinking Radar 3D Perception: Representation Learning from Raw Spectra

    [https://arxiv.org/abs/2611.12334](https://arxiv.org/abs/2611.12334)

    该论文挑战了“原始雷达频谱过于嘈杂而无法直接学习”的传统假设，提出将“局部损坏下可重建的成分”定义为结构信号，并据此采用自监督掩码建模直接从密集原始雷达频谱学习表征，从而改进3D雷达感知。

    

    原始雷达频谱通常被认为过于杂乱且充满噪声，难以直接用于表征学习，因此雷达感知领域普遍采用手工设计的降维方法、稀疏点云或紧凑的多普勒描述符。我们挑战了这一假设，并认为其主要限制不在于原始表征本身，而在于缺乏能够将结构化信号与噪声分离的学习目标。手工降维方法部分解决了这一问题，但对什么构成信号施加了僵化的假设，在丢弃微弱但含有信息量的结构的同时，保留了符合降维模型的伪影。而一旦这些信息被移除，监督学习便无法将其恢复。我们提出了一种替代方案：频谱中的结构是在局部损坏下仍可重建的成分，而噪声则是无法重建的成分。这一视角启发了针对密集雷达频谱的自监督掩码建模方法。

    arXiv:2611.12334v2 Announce Type: replace  Abstract: Raw radar spectra are widely viewed as too cluttered and noisy for direct representation learning, motivating handcrafted reductions, sparse point clouds, or compact Doppler descriptors in radar perception. We challenge this assumption and argue that the main limitation lies not in the raw representation itself, but in the absence of a learning objective that separates structured signal from noise. Handcrafted reductions partially address this problem but impose rigid assumptions about what constitutes signal, discarding weak yet informative structure while retaining artifacts that fit the reduction model. Once removed, such information cannot be recovered by supervised learning. We propose an alternative: structure is the component of a radar spectrum that remains reconstructable under localized corruption, while noise is the component that does not. This perspective motivates self-supervised masked modeling for dense radar spectra 
    
[^367]: 人工购物者与注意力竞争

    Artificial Shoppers and Attention Competition

    [https://arxiv.org/abs/2611.09399](https://arxiv.org/abs/2611.09399)

    本文研究AI购物界面（辅助模式与委托模式）对价格竞争、平台利润和消费者福利的影响，发现尽管AI辅助扩大了消费者的产品选择范围，反而可能弱化价格竞争，因为中等质量企业会为保住高估值消费者而放弃低估值消费者。

    

    我们研究AI购物界面如何影响价格竞争、平台利润和消费者福利。一个平台托管三种不同质量产品中的两种。在没有AI的情况下，消费者在显著性扭曲的影响下比较托管的两款产品，并过度重视价格或质量中更为突出的属性。在辅助模式下，AI助手推荐真实效用最高的两款产品，消费者随后进行同样存在扭曲的比较。在委托模式下，AI代理选择最佳产品，但购买需经用户批准。两种模式都能访问所有产品并了解消费者的偏好；企业则进行策略性定价。首先，尽管产品获取范围扩大，辅助模式仍可能弱化竞争。中等质量的企业可能会放弃低估值消费者，因为吸引这类消费者需要同时降低高估值消费者所支付的价格。相对于相同产品组合下没有AI的情况，辅助模式在高（摘要在此处被截断）……

    arXiv:2611.09399v1 Announce Type: new  Abstract: We study how AI shopping interfaces affect price competition, platform profit, and consumer welfare. A platform hosts two of three products of different quality. Without AI, consumers compare the hosted pair under salience distortion and overweight whichever attribute, price or quality, stands out. Under assistance, an AI assistant recommends the two products with the highest true utility, leaving consumers to make the same distorted comparison. Under delegation, an AI agent selects the best product, subject to purchase approval. Both modes access all products and know consumers' preferences; firms price strategically. First, assistance can soften competition despite expanded product access. The middle-quality firm may forgo low-valuation consumers because attracting them requires cutting the price paid by higher-valuation consumers as well. Relative to no AI with the same assortment, assistance lowers both hosted prices under the high- 
    
[^368]: 预测增益与因果排除

    Predictive Gains and Causal Exclusions

    [https://arxiv.org/abs/2611.03861](https://arxiv.org/abs/2611.03861)

    该论文定义了“预测增益”概念，证明预测器可从因果上无关的输入中获得精度增益、梯度训练会引入并持续保留干预响应预测误差，从而说明拟合观察性或干预性分布均无法确立或保证预测器中的因果排除。

    

    一个预测器可以从某个输入中获得精度提升，即使在相关条件保持固定的情况下改变该输入并不会使结果发生变化；此时，其预测在某些干预设定下会有所不同。我们将预测增益定义为相对于仅使用所表示原因的最佳预测器的平方误差风险的降低。我们给出了预测干预响应中最小可能的均方根误差作为该增益的函数，并证明只要增益为正，该误差即为正。我们还证明，梯度训练可以将这种误差引入原本不含该误差的预测器中，并且只要增益持续存在，误差就会持续存在。无论是拟合观察性分布还是干预性分布，都不能确立因果排除，也不能保证训练会在预测器中保留这些排除。我们利用这些结果论证：关于世界机制、模型机制以及二者对齐的猜想……

    arXiv:2611.03861v2 Announce Type: replace  Abstract: A predictor can gain accuracy from an input even when changing that input, with the relevant conditions held fixed, leaves the outcome unchanged. Its prediction then changes across some of those intervention settings. We define predictive gain as the reduction in squared-error risk relative to the best predictor using the represented causes alone. We give the smallest possible root-mean-square error in the predicted intervention response as a function of that gain and show that it is positive whenever the gain is. We also prove that gradient training can introduce the error into a predictor that starts without it and that it persists while the gain is kept. Fit to a distribution, whether observational or interventional, neither establishes causal exclusions nor guarantees that training will preserve them in the predictor. We use these results to argue that conjectures about the world's mechanisms, the model's mechanisms, and their al
    
[^369]: 与聊天机器人讨论政治：政治信念如何塑造生成式AI的提示词表述

    Discussing politics with a chatbot: How political beliefs shape prompt formulation for generative AI

    [https://arxiv.org/abs/2611.01153](https://arxiv.org/abs/2611.01153)

    该实验揭示了“态度一致性提示”现象——用户对移民的政治态度会显著影响其向AI聊天机器人构建提示词的立场倾向，且这种效应在宽泛话题上比具体话题上更强。

    

    通过对用户提示生成全面且高度个性化的回答，ChatGPT和Gemini等AI聊天机器人可以成为搜索引擎的替代品，并极大地改变在线信息检索方式。然而，很少有研究考察用户如何与这些工具互动以查找信息，尤其是关于政治的信息。在这项实验中，我们考察了瑞士公民（N = 563）如何使用AI聊天机器人构建提示词来搜索与移民相关的问题，以及这一过程是否受到选择性接触的影响。我们发现了态度一致性提示的证据，即对移民持更批评态度的参与者更倾向于以反移民立场构建提示词。这种效应在宽泛话题（一般性移民问题）上比在具体话题（瑞士付诸公投的反移民民众倡议）上更强。然而，接触与态度一致的AI回答并未进一步……

    arXiv:2611.01153v2 Announce Type: replace-cross  Abstract: By generating comprehensive and highly personalized answers to user prompts, AI chatbots such as ChatGPT and Gemini can serve as alternatives to search engines and substantially transform online information seeking. However, little research has examined how users interact with these tools to find information, particularly about politics. In this experiment, we examine how Swiss citizens (N = 563) formulate prompts to search for migration-related issues using AI chatbots and whether this process is affected by selective exposure. We find evidence of attitude-consistent prompting, whereby participants who were more critical of migration were more likely to formulate prompts with an anti-migration stance. This effect was stronger for a broad topic (migration in general) than for a specific one (anti-migration popular initiative put to a vote in Switzerland). However, exposure to an attitude-consistent AI response did not further a
    
[^370]: IJev：通过迭代循环重排实现顺序不变的决策

    IJev: Order-Invariant Decisions via Iterated Cyclic Reordering

    [https://arxiv.org/abs/2611.01015](https://arxiv.org/abs/2611.01015)

    IJev通过迭代地根据循环平均且标签先验校正后的分布对选项重新排序，实现了对输入顺序完全不变的决策，在五个基准和五个模型上翻转率为零且平均准确率最高。

    

    系统一决策模型通过一次前向传播即可回答选择题，但其答案取决于选项列出的顺序，且其概率带有对答案标签的先验。不变排序算子是指任何固定函数，对于一个固定的选项集合，无论输入顺序如何，都返回相同的有序选项列表。从任意这样的顺序出发，对其K个循环移位取列表读出的平均值可以消除输入顺序的影响，但决策仍然依赖于所选的循环类：这K个移位只是(K-1)!个类中的一个，而不同的不变算子可能选择不同的类。我们提出IJev，它反复根据循环平均、标签先验校正后的分布对选项重新排序，并再次运行循环平均。每一次迭代都完全保持输入顺序不变。在五个基准测试和五个模型上，IJev在每个单元格中的翻转率均为零，每个模型的平均准确率最高……

    arXiv:2611.01015v2 Announce Type: replace  Abstract: System One decision models answer a choice question in one forward pass, but their answer depends on the order in which options are listed, and their probabilities carry a prior over answer labels. An invariant ordering operator is any fixed function that returns the same ordered option list for every input order of a fixed option set. Starting from any such order and averaging a listwise readout over its K cyclic shifts removes the input order, but the decision still depends on the chosen cyclic class: those $K$ shifts are only one of the (K-1)! classes, and different invariant operators can select different classes. We propose IJev, which repeatedly reorders the options by the cyclic-averaged, label-prior-corrected distribution and runs another cyclic average. Every iterate is exactly input-order-invariant. On five benchmarks and five models, IJev has flip rate zero in every cell, the highest average accuracy for every model, and t
    
[^371]: 冻结而非克隆：无需保留离线数据的表达性策略微调

    Freeze, Don't Clone: Fine-Tuning with Expressive Policies Without Retaining Offline Data

    [https://arxiv.org/abs/2610.36247](https://arxiv.org/abs/2610.36247)

    本文发现离线数据消失后持续进行行为克隆会通过行为反馈循环导致性能退化，提出冻结预训练表达性策略先验并停止在线行为拟合的方法，在七个OGBench域上显著提升了IFQL、FQL和QC等算法在无需保留离线数据场景下的微调效果。

    

    离线到在线强化学习利用离线预训练来加速后续的在线学习。虽然许多方法假设离线数据集在整个微调过程中始终可用，但在许多实际场景中并非如此。以往的工作将这种场景下的失败主要归因于分布偏移下评论家（critic）的重新校准。我们识别出一种互补的执行者（actor）侧的失败模式：一旦离线数据消失，持续的行为克隆（BC）不再保留离线行为分布，而是将行为模型重新拟合到智能体有限的、非平稳的在线经验上。我们证明，在保留预训练表达性先验的同时停止在线行为拟合，可以在七个 OGBench 域上显著改进隐式流 Q 学习（IFQL）、流 Q 学习（FQL）和动作分块强化学习（QC）的无保留微调性能。我们将这种失败追溯到行为反馈循环：（摘要在此处截断）

    arXiv:2610.36247v1 Announce Type: cross  Abstract: Offline-to-online reinforcement learning uses offline pretraining to accelerate subsequent online learning. While many methods assume the offline dataset remains available throughout fine-tuning, there are many settings where this is not the case. Prior work attributes failures in this setting primarily to critic recalibration under distribution shift. We identify a complementary actor-side failure: once the offline data disappears, continued behavioral cloning (BC) no longer preserves the offline behavior distribution and instead refits the behavioral model to the agent's limited, and nonstationary, online experience. We demonstrate that stopping online behavioral fitting while preserving the pretrained expressive prior substantially improves no-retention fine-tuning across implicit flow Q-learning (IFQL), flow Q-learning (FQL), and action-chunked RL (QC) on seven OGBench domains. We trace this failure to a behavioral feedback loop: c
    
[^372]: 4DMemory：基于工具增强智能体的长时程时空记忆基准测试

    4DMemory: Benchmarking Long-Horizon Spatiotemporal Memory with Harness-Augmented Agents

    [https://arxiv.org/abs/2610.32332](https://arxiv.org/abs/2610.32332)

    该论文提出了包含约900小时视频和5000多个人工审核问题的 LongVideo 数据集及 4DMemoryBench 基准，并开发了集成四种互补技能、22个以上专用工具模型和检索增强生成系统的 4DMemory Harness，用于评估和提升基础模型的长时程时空记忆推理能力。

    

    人类能够高效处理跨越数小时至数年的多模态数据流，构建持久、细粒度的时空记忆，以支持对长时程事件的推理与预测。相比之下，现有基准测试主要聚焦于短上下文和中等上下文任务，而大多数基础模型难以在长时程中保留细粒度信息。为了评估和改进长时程时空推理能力，我们提出了 LongVideo 数据集和 4DMemoryBench 基准。LongVideo 包含约 900 小时的视频和超过 5,000 个经人工审核的问题，涵盖不同上下文长度下的视觉、文本和时空推理。我们进一步开发了 4DMemory Harness，它集成了四种互补技能、22 个以上的专用工具模型以及针对特定模型的检索增强生成系统。通过对 13 个领先模型的评估，我们发现独立运行的基础模型在长时程任务上表现不佳，而 4DMemory Harness（摘要在此处截断）……

    arXiv:2610.32332v1 Announce Type: cross  Abstract: Humans efficiently process multimodal streams spanning hours to years, building persistent, fine-grained spatiotemporal memories that support reasoning about and predicting long-horizon events. In contrast, existing benchmarks focus on short- and medium-context tasks, and most foundation models struggle to preserve fine-grained information over long horizons. To evaluate and improve long-horizon spatiotemporal reasoning, we introduce the LongVideo dataset and the 4DMemoryBench. LongVideo comprises about 900 hours of video and over 5,000 manually reviewed questions covering visual, textual, and spatiotemporal reasoning across diverse context lengths. We further develop the 4DMemory Harness, which integrates four complementary skills, 22+ specialized tool models, and a model-specific retrieval-augmented generation system. Evaluating 13 leading models, we find that standalone foundation models struggle with long-horizon tasks, while the 4
    
[^373]: SPEM：面向LLM智能体高效技能使用的结构感知程序性记忆

    SPEM: Structure-Aware Procedural Memory for Efficient Skill Use in LLM Agents

    [https://arxiv.org/abs/2610.26995](https://arxiv.org/abs/2610.26995)

    SPEM提出一种轻量级结构感知的程序性记忆框架，通过原子技能记忆、Skill-DAG组合模板和Skill-GNN实现LLM智能体高效准确的技能选择与复用，并从成功执行中持续积累记忆。

    

    基于LLM的智能体日益依赖可复用的技能。然而，随着技能库的扩展，高效且准确地使用技能变得困难。完整加载技能会带来高昂的token和运行时开销；相比之下，扁平的语义检索将技能视为独立的文本条目，忽略了技能间的依赖关系、执行顺序、状态转换和数据流约束。我们提出SPEM，一个轻量级的结构感知程序性记忆框架，用于LLM智能体的高效技能使用。SPEM维护用于单个技能的原子技能记忆，以及从成功执行中提炼出的可复用组合的Skill-DAG记忆。对于新任务，若存在高置信度的Skill-DAG模板，SPEM会直接复用；否则，它将检索原子技能并调用Skill-GNN进行状态和结构感知的技能选择。成功的执行会作为新的Skill-DAG写回记忆，使程序性记忆能够随时间不断积累。在ALFWorld和Sk……上的实验（摘要截断）

    arXiv:2610.26995v1 Announce Type: new  Abstract: LLM-based agents increasingly rely on reusable skills. However, scaling skill libraries makes efficient and accurate skill use difficult. Full skill loading incurs high token and runtime overhead. In contrast, flat semantic retrieval treats skills as independent text entries, ignoring dependencies, execution order, state transitions, and data flow constraints. We propose SPEM, a lightweight structure-aware procedural memory framework for efficient skill use in LLM-based agents. SPEM maintains Atomic Skill Memory for individual skills and Skill-DAG Memory for reusable compositions derived from successful executions. For a new task, SPEM reuses high-confidence Skill-DAG templates when available. Otherwise, it retrieves atomic skills and invokes Skill-GNN for state- and structure-aware skill selection. Successful executions are written back as new Skill-DAGs, allowing procedural memory to accumulate over time. Experiments on ALFWorld and Sk
    
[^374]: LoopHIL：将硬件闭环接入LLM辅助智能体以服务无线嵌入式系统

    LoopHIL: Looping Hardware into LLM-assisted Agents for Wireless Embedded Systems

    [https://arxiv.org/abs/2610.24231](https://arxiv.org/abs/2610.24231)

    LoopHIL是一个让LLM智能体通过硬件在环方式（控制多设备无线电实验台并用频谱分析仪、逻辑分析仪和功率计监测）来建立和验证无线嵌入式系统链路的测试框架，使智能体首次能够在代码强制安全限制下自主完成无线任务的调试与验证。

    

    大语言模型智能体被广泛应用于软件开发和调试，但其在嵌入式系统中的应用——尤其是无线任务方面——仍然有限。这是因为嵌入式开发需要硬件在环（hardware-in-the-loop）测试与调试：智能体无法直接观察频谱和时序信号，也无法测量功耗，因此无法验证无线链路功能。目前这项验证工作由人类工程师完成。我们系统地评估了在为这类智能体提供硬件访问权限和调试仪器的情况下，它们能否建立无线链路。我们提出了LoopHIL，这是一个测试框架，它让智能体能够控制一个多设备无线电实验台，使用频谱分析仪、逻辑分析仪和功率计对其进行监测，并按照一个验证阶梯（verification ladder）对链路进行验证，同时所有操作都处于代码强制的安全限制之内。在四个复杂度递增的任务中——从生成载波信号到由商用接收器完成反向散射解码……

    arXiv:2610.24231v2 Announce Type: replace-cross  Abstract: Large language model agents are widely used for software development and debugging, but their adoption in embedded systems, especially for wireless tasks, remains limited. This is because embedded development requires hardware-in-the-loop testing and debugging. Agents cannot directly observe the spectrum and timing signals, or measure power, so they cannot verify wireless link functionality. Currently, human engineers perform this verification. We systematically evaluate whether such agents can establish wireless links when provided with hardware access and debug instruments. We introduce LoopHIL, a harness that lets agents control a multi-device radio bench, monitor it with a spectrum analyzer, logic analyzer, and power meter, and validate links against a verification ladder, all within code-enforced safety limits. Across four increasingly complex tasks, from generating a carrier to backscatter decoding by a commodity receiver
    
[^375]: ECHOES：通过递归历史压缩与特权在线策略蒸馏洞察当前图像之外的信息

    ECHOES: Seeing Beyond the Current Image via Recursive History Compression and Privileged On-Policy Distillation

    [https://arxiv.org/abs/2610.22408](https://arxiv.org/abs/2610.22408)

    ECHOES通过压缩-思考-行动（CTA）递归更新文本历史状态，并利用特权多图像输入的教师模型进行token级在线策略蒸馏，动态平衡特权蒸馏与任务奖励，从而让GUI智能体在降低视觉token成本的同时保持可靠的长程推理能力。

    

    长程GUI智能体依赖视觉历史来维护任务状态，但保留历史截图会增加视觉token的使用量和推理成本，而文本摘要则可能丢弃关键的状态信息，从而损害长程任务的可靠性。我们提出ECHOES，它利用训练时的特权信息来引导文本历史压缩并强化长程推理。具体而言，ECHOES采用压缩-思考-行动（CTA）格式来递归地更新文本历史状态并进行推理。同一模型在获得特权多图像输入时充当教师，在学生生成的CTA轨迹上提供密集的token级在线策略蒸馏。我们的感知-记忆保真度（PMF）差距引导的OPD-RL框架动态平衡特权蒸馏与任务奖励优化，并通过周期性教师更新支持持续改进。我们进一步引入了ECHOESBMK，这是一个细粒度的（原文在此处被截断）

    arXiv:2610.22408v1 Announce Type: new  Abstract: Long-horizon GUI agents rely on visual history to maintain task states, but retaining historical screenshots increases visual-token usage and inference costs, while textual summaries can discard critical state information, undermining long-horizon reliability. We propose ECHOES, which leverages training-time privileged information to guide textual history compression and strengthen long-horizon reasoning. Specifically, ECHOES adopts a Compression-Think-Action (CTA) format to recursively update a textual history state and reason. The same model, given privileged multi-image inputs, serves as a teacher that provides dense token-level on-policy distillation on student-generated CTA rollouts. Our Perception-Memory Fidelity (PMF) Gap-guided OPD-RL framework dynamically balances privileged distillation and task-reward optimization, with periodic teacher updates supporting continued improvement. We further introduce ECHOESBMK, a fine-grained di
    
[^376]: Qwen-Audio-Jev：面向音频决策的统一接口

    Qwen-Audio-Jev: A Unified Interface for Audio Decisions

    [https://arxiv.org/abs/2610.21614](https://arxiv.org/abs/2610.21614)

    该论文提出 Qwen-Audio-Jev，通过专用 Jev 决策头，以 CHOICE、NOUL、SCORE 三种决策原语直接输出选择、判断和评分结果，取代自回归文本生成，从而显著降低高吞吐量音频决策任务中的计算开销与响应延迟。

    

    大音频语言模型（LALMs）在音频理解方面已取得长足进展。然而，在需要频繁进行选择、判断和评分的高吞吐量应用中，自回归文本生成会带来额外的计算开销和响应延迟。为解决这一局限，我们通过为 Qwen-Audio-3.1-ASR-Flash-Next 增配专用的 Jev 决策头，推出了 Qwen-Audio-Jev。该模型通过三种决策原语（CHOICE、NOUL 和 SCORE）将选择、二元判断和评分统一到一个框架中。给定音频、自然语言问题以及明确的答案规范，它可以通过类型化的决策读取直接产生任务条件下的概率分布或数值评分。在覆盖全部三种原语的 18 个带标注配置上的评估显示：在 CHOICE 任务上，Qwen-Audio-Jev 在 MMAU-mini 上达到 78.70% 的准确率，在 MMSU 上达到 84.06%；在 NOUL 任务上，其等错误率为 6.50%。

    arXiv:2610.21614v1 Announce Type: cross  Abstract: Large audio language models (LALMs) have made substantial progress in audio understanding. However, in high-throughput applications requiring frequent selection, judgment, and scoring, autoregressive text generation introduces additional computational overhead and response latency. To address this limitation, we introduce Qwen-Audio-Jev by augmenting Qwen-Audio-3.1-ASR-Flash-Next with a dedicated Jev decision head. The model unifies selection, binary judgment, and scoring through three decision primitives: CHOICE, NOUL, and SCORE. Given audio, a natural-language question, and an explicit answer specification, it directly produces a task-conditioned probability distribution or a numerical score through typed decision readouts. Evaluation across 18 labeled configurations covers all three primitives: for CHOICE, Qwen-Audio-Jev achieves accuracies of 78.70% on MMAU-mini and 84.06% on MMSU; for NOUL, it achieves an equal error rate of 6.50%
    
[^377]: GIFT-Eval-CTX：一个用于上下文预测模型评估的基准

    GIFT-Eval-CTX: A Benchmark For Contextual Forecasting Model Evaluation

    [https://arxiv.org/abs/2610.17794](https://arxiv.org/abs/2610.17794)

    提出 GIFT-Eval-CTX 基准，包含跨 20 个数据集的 10,000 个带有从已实现未来中提取的结构化宏观与微观效应标注的实例，用于系统评估预测模型能否将经验证的未来信息转化为准确的数值预测轨迹。

    

    上下文预测旨在通过引入前瞻性信息（如计划中的事件、外部条件和专家预期）来改进时间序列预测。然而，可靠的评估仍然困难：现有基准往往领域覆盖有限、缺乏标准化的历史-未来划分，或所提供的文本无法保证与未来相关。我们提出 GIFT-Eval-CTX，这是一个能够隔离检验预测方法能否将经过验证的未来信息转化为准确数值轨迹的基准。该基准基于 GIFT-Eval 构建，包含跨 20 个数据集的 10,000 个实例。每个实例都提供从已实现的未来中提取的结构化效应：宏观效应描述整个预测范围的行为，微观效应则刻画局部变化。我们通过一个结合基于 LLM 的发现与确定性代码验证的智能体流水线来构建这些标注。我们对时间序列基础模型（TSFM）和前沿模型进行了基准测试。

    arXiv:2610.17794v1 Announce Type: cross  Abstract: Contextual forecasting seeks to improve time series forecasting by incorporating forward-looking information, such as planned events, external conditions, and expert expectations. However, reliable evaluation remains difficult: existing benchmarks often have limited domain coverage, lack standardized history-future splits, or provide text that is not guaranteed to inform the future. We introduce GIFT-Eval-CTX, a benchmark that isolates whether forecasting methods can translate verified future information into accurate numerical trajectories. Built upon GIFT-Eval, GIFT-Eval-CTX contains 10,000 instances across 20 datasets. Each instance provides structured effects derived from the realized future: Macro effects describe horizon-wide behavior, while Micro effects specify localized changes. We construct these annotations with an agentic pipeline combining LLM-based discovery and deterministic code validation. We benchmark TSFMs, frontier 
    
[^378]: PrivacyGuard：面向云GUI代理的源链接净化与本地可解析的PII引用

    PrivacyGuard: Source-Linked Sanitization and Locally Resolvable PII References for Cloud GUI Agents

    [https://arxiv.org/abs/2610.16778](https://arxiv.org/abs/2610.16778)

    PrivacyGuard针对云GUI代理的隐私泄露问题，提出源链接净化与本地可解析PII引用机制，在四种读取器-语言组合下将源值泄露降低33.55%至82.60%，并显著提升跨表单的实体连续性。

    

    云图形用户界面（GUI）代理会将指令和截图发送给远程规划器，从而暴露个人身份信息（PII）。现有的占位符防御方法只是遮蔽检测到的文本片段并重复使用确切的字符串。当出现碎片化或发生变化的表单时，可能会暴露PII或破坏多轮交互中的实体连续性。PrivacyGuard通过源链接净化（SAN）和结构化引用生命周期（REF）来解决这一私有引用问题。SAN能够重建碎片化或重叠的证据，并重写完整的源范围。REF将变化后的外观链接到会话实体，并支持本地可解析的引用，而无需将原始值返回到上传路径。在以共同黄金标准评分的五轮会话实验中，在所有四种读取器-语言组合下，PrivacyGuard相较于最接近的先前完整流水线系统，将经审计的源值泄露降低了33.55%至82.60%。REF将严格的跨表单连续性从0.04大幅提升至（原文在此处截断）

    arXiv:2610.16778v1 Announce Type: cross  Abstract: Cloud graphical user interface (GUI) agents send instructions and screenshots to remote planners, exposing personally identifiable information (PII). Existing placeholder defenses mask detected spans and reuse exact strings. Fragmented or changed forms can expose PII or break entity continuity across turns. PrivacyGuard addresses this private reference problem with source-linked sanitization (SAN) and a structured reference lifecycle (REF). SAN reconstructs fragmented or overlapping evidence and rewrites the complete source extent. REF links changed appearances to session entities and supports locally resolvable references without returning raw values to the upload path. In five-turn sessions scored against common gold, PrivacyGuard reduces audited source-value leakage by 33.55\%--82.60\% relative to the closest prior full-pipeline system in all four reader--language combinations. REF raises strict cross-form continuity from 0.04 under
    
[^379]: 面向AI鲁棒性审计的可操作元需求

    Actionable Meta-Requirements for AI Robustness Auditing

    [https://arxiv.org/abs/2610.14356](https://arxiv.org/abs/2610.14356)

    本文提出了AI鲁棒性审计的可操作元需求，即规定一类审计框架应支持什么的高阶需求，通过系统性文献综述推导并与领域从业者验证完善，填补了此类框架需求尚未整合的空白。

    

    支持AI的系统在运行条件发生变化时（例如由于输入扰动、分布偏移或外部依赖的变化）必须保持可靠。这使得对此类系统的鲁棒性审计变得十分重要，可用于判断现有证据是否足以支持特定的鲁棒性结论。然而，设计AI鲁棒性审计框架极具挑战性。一个尚未解决的关键问题在于确定此类框架应支持哪些需求；而这些需求目前尚未被系统整合。我们通过“元需求”来填补这一空白：元需求是规定一类审计框架应支持什么的高阶需求。在设计科学研究（Design Science Research）中，文献和领域专家是元需求的常见来源；因此，我们从文献中推导出初始需求集，并与从业者合作进行验证和完善。我们的系统性文献综述从2,890条记录中筛选保留了74条……

    arXiv:2610.14356v1 Announce Type: new  Abstract: AI-enabled systems must remain dependable when the conditions under which they operate change (e.g., due to input perturbations, distribution shifts, or changes in external dependencies). This makes robustness auditing of such systems important for judging whether the available evidence is sufficient to support a defined robustness conclusion. However, designing an AI robustness auditing framework is challenging. A key unresolved issue is determining the requirements such a framework should support; these requirements have not yet been consolidated. We address this gap through meta-requirements: higher-order requirements specifying what a class of auditing frameworks should support. In design science research, literature and domain experts are common sources of meta-requirements; accordingly, we derive the initial set from literature and validate and refine it with practitioners. Our systematic literature review retained 74 of 2,890 reco
    
[^380]: 智能体数据科学中的静默失败

    The Silent Failures in Agentic Data Science

    [https://arxiv.org/abs/2610.14115](https://arxiv.org/abs/2610.14115)

    该论文指出，仅依靠预测准确率和代码正确性来评估数据科学智能体会掩盖数据泄露、不当验证等“静默”的方法论失败，并通过对220个数据科学任务的大规模失败模式分析，提出了超越准确率的三维度评估方法。

    

    大型语言模型显著降低了编写代码的门槛。这自然也推动了数据科学智能体的发展，这类智能体承诺实现从任务制定到模型开发的数据科学设计与执行全流程自动化。现有的智能体数据科学评估主要考察下游预测性能和代码正确性，为智能体数据科学的能力提供了初步认识。我们认为，这些评估忽视了数据科学的基本原则：方法论层面的数据科学知识与领域知识。因此，仅评估下游性能会掩盖方法论层面的失败，例如数据泄露和不当验证，从而限制了健壮的智能体数据科学系统的发展。在本文中，我们从三个不同角度对智能体数据科学进行了超越准确率的评估：1）对常见智能体数据科学框架和模型在220个数据科学任务中的失败模式进行大规模分析……

    arXiv:2610.14115v1 Announce Type: new  Abstract: Large language models have significantly lowered the barrier to writing code. Naturally, this has also led to the development of data science agents that promise automating the design and execution of data science from task formulation to model development. Existing evaluations of agentic data science (agentic DS) assess downstream predictive performance and code correctness, providing preliminary insight in agentic DS capabilities. We argue that these evaluations overlook the fundamental principles of data science: methodological data science- and domain knowledge. As such, only assessing downstream performance masks methodological failures such as data leakage and inappropriate validation, limiting the development of robust agentic DS systems. In this paper, we evaluate agentic DS beyond accuracy from three different angles: 1) a large-scale analysis of failure modes in common agentic DS frameworks and models across 220 data science ta
    
[^381]: 具有细粒度具身交互的多智能体第一人称世界模型

    Multi-Agent Egocentric World Model with Fine-Grained Embodied Interaction

    [https://arxiv.org/abs/2610.12299](https://arxiv.org/abs/2610.12299)

    该论文提出首个面向细粒度具身交互的多智能体第一人称世界模型 ME-World，通过在共享 token 序列中联合去噪多个第一人称视频流、以所有智能体的目标视角位姿为条件，并借助共享环境记忆，实现了多智能体交互中的跨视角一致性、共享环境一致性以及交互状态更新的一致传播。

    

    第一人称（自我中心）世界模型以智能体的动作为条件来预测第一人称观测，但现有研究大多聚焦于单一智能体。而真实的具身场景中往往涉及多个智能体在共享环境中行动并相互交互。现有的多智能体世界模型依赖于移动、相机控制或离散指令等粗粒度动作，对细粒度的具身交互探索不足。我们将多智能体第一人称世界建模形式化为：多个智能体在共享世界中通过细粒度动作进行交互时的同步第一人称视频流生成。这需要满足跨视角动作一致性、共享环境一致性，以及交互引起的状态更新的一致传播。我们提出了多智能体第一人称世界模型（ME-World），它在共享的 token 序列中对多个第一人称视频流进行联合去噪，将每个视频流条件于所有智能体的目标视角位姿，并以共享环境记忆为基础来引导生成（摘要在此处被截断）。

    arXiv:2610.12299v1 Announce Type: cross  Abstract: Egocentric world models predict first-person observations conditioned on an agent's actions, but most focus on a single agent. Real embodied settings often involve multiple agents that act and interact within a shared environment. Existing multi-agent world models rely on coarse actions like locomotion, camera control, or discrete commands, leaving fine-grained embodied interactions underexplored. We formulate multi-agent egocentric world modeling as synchronized ego-stream generation for multiple agents interacting through fine-grained actions in a shared world. This requires cross-view action consistency, shared-environment consistency, and consistent propagation of interaction-induced state updates. We propose Multi-agent Egocentric World Model (ME-World), which jointly denoises multiple ego streams in a shared token sequence, conditions each stream on all agents' target-view poses, and grounds generation with shared environment mem
    
[^382]: UltraDub：通过统一视觉引导的流学习与轨迹指导实现逼真配音

    UltraDub: Towards Authentic Dubbing by Unifying Visually-Steered Flow Learning and Trajectory Guidance

    [https://arxiv.org/abs/2610.05932](https://arxiv.org/abs/2610.05932)

    提出UltraDub配音框架，通过运动引导的双上下文检索（MDR）模块和节奏锚定的轨迹指导（RTG），将视觉信息分别以连续运动和视觉节奏两种方式融入语音生成过程，实现唇形同步精准且保持说话人一致性的逼真配音。

    

    视觉语音克隆要求生成语音既清晰可懂、与说话人特征保持一致，又与可见的口型动作同步。然而，顺序式的多模态条件输入可能会破坏先前已建立的时间与说话人线索，而不平衡的推理引导则可能以牺牲唇部同步为代价来换取语言准确性的提升。在本文中，我们提出了UltraDub，一个统一视觉引导流学习与轨迹指导的配音框架，它以两种方式融入视觉信息：作为连续运动用于多模态上下文聚合，以及作为视觉节奏用于轨迹校正。具体而言，我们引入了运动引导的双上下文检索（MDR）模块，通过共享的唇部运动查询残差持续重新校准语言内容与说话人风格的检索，并利用独立的时间条件门控来调节二者的贡献。此外，我们提出了节奏锚定的轨迹指导（RTG），一种训练（原文在此处截断）

    arXiv:2610.05932v2 Announce Type: replace-cross  Abstract: Visual voice cloning requires intelligible, speaker-consistent speech synchronized with visible articulation. However, sequential multimodal conditioning can disrupt previously established temporal and speaker cues, while imbalanced inference guidance can improve linguistic accuracy at the expense of lip synchronization. In this paper, we propose UltraDub, a Unifying Visually Steered Flow learning and trajectory Guidance Dubbing framework that incorporates vision in two ways: as continuous motion for multimodal context aggregation, and as visual rhythm for trajectory rectification. Specifically, we introduce the Motion-guided Dual-context Retrieving (MDR) module, which continually recalibrates linguistic and speaker-style retrieval through shared lip-motion query residuals, utilizing independent time-conditioned gates to regulate their contributions. Furthermore, we propose Rhythm-anchored Trajectory Guidance (RTG), a training-
    
[^383]: CounterSteer：利用激活导向抑制间接提示注入

    CounterSteer: Suppressing Indirect Prompt Injection with Activation Steering

    [https://arxiv.org/abs/2609.36570](https://arxiv.org/abs/2609.36570)

    CounterSteer提出一种始终开启、无需微调的推理时防御方法，通过在残差流中拟合并减去一个“遵循嵌入指令”的方向，将LLM智能体的间接提示注入攻击成功率从0.21-1.00降至0.00-0.17，同时保持93-100%的良性任务实用性。

    

    间接提示注入会使大语言模型（LLM）智能体将不可信的检索文本当作指令来执行。我们提出了CounterSteer，这是一种在模型内部抑制该行为的推理时防御方法。针对每个模型，通过一个五步流程，从仅在“是否遵循嵌入指令”上存在差异的配对情景中拟合出一个残差流方向，并且仅当该方向通过预先设定的因果性和能力门槛时才予以保留。在部署时，该方向会在预填充（prefill）阶段从每个工具结果token中减去。这种编辑始终开启——不存在可供攻击者规避的检测决策——并且无需微调、辅助模型或添加额外token，只需要白盒推理服务和工具结果跨度的边界信息。在五个开源权重模型（8B至106B，涵盖五个厂商谱系）上，held-out攻击成功率从无防御时的0.21-1.00降至有防御时的0.00-0.17，AgentDojo攻陷率从0.10-0.49降至0.006-0.079，同时保持93-100%的排版归一化良性实用性，且规模较大的模型……

    arXiv:2609.36570v1 Announce Type: cross  Abstract: Indirect prompt injection makes an LLM agent treat untrusted retrieved text as instructions. We present CounterSteer, an inference-time defense that suppresses this behavior inside the model. Per model, a five-step recipe fits a residual-stream direction from paired episodes differing only in whether an embedded instruction is followed, and retains it only if it passes pre-specified causal and capability gates. At deployment, the direction is subtracted from every tool-result token during prefill. The edit is always on--there is no detection decision to evade--and requires no fine-tuning, auxiliary model, or added tokens, only white-box serving and tool-result span boundaries. Across five open-weights models (8B-106B, five vendor lineages), held-out attack success falls from 0.21-1.00 undefended to 0.00-0.17 defended, and AgentDojo compromise rate from 0.10-0.49 to 0.006-0.079, at 93-100% typography-normalized benign utility, with larg
    
[^384]: 受众绑定的持久记忆：贯穿记忆生命周期的授权

    Audience-Bound Persistent Memory: Authorization Across the Memory Lifecycle

    [https://arxiv.org/abs/2609.36373](https://arxiv.org/abs/2609.36373)

    该论文提出一种受众绑定的持久记忆授权机制，让每条记忆携带记录时的受众标签、派生记忆继承来源受众的交集，仅当所有当前查看者均属于授权受众时记忆才进入模型上下文，从而通过排除机制而非模型行为，在记忆全生命周期实现可靠且策略完备的跨受众信息隔离。

    

    一个代表其所有者在私密与共享对话中行动的个人语言代理，可能会从某一受众处获知一个事实，之后却将其放入为另一受众组装的上下文中。我们研究了贯穿整个记忆生命周期、先于上下文构建的授权问题。每个记忆条目都携带其被记录时在场的受众信息；派生条目按受众进行分区、继承其来源受众的交集，或被抑制；受众范围的扩大只能通过明确的、针对特定对象的授权来实现；只有当每个当前查看者都属于该条目的某一授权受众时，该条目才会进入模型尝试，对于身份无法确认的查看者，则按故障关闭原则默认其仅可见公开内容。在明确的身份、来源与完全中介假设下，这种准入机制在精确组装的上下文上是可靠且策略完备的，通过排除机制而非依赖模型行为来执行。我们在两种独立持久化的参考架构中实现了该机制，其中一种是扁平存储架构（原文在此处截断）。

    arXiv:2609.36373v1 Announce Type: cross  Abstract: A personal language agent that acts for its owner across private and shared conversations can learn a fact from one audience and later place it in the context it assembles for another. We study authorization before context across the whole memory lifecycle. Each memory item carries the audience present when it was recorded; derived items are partitioned by audience, receive the intersection of their sources' audiences, or are suppressed; an audience widens only by an explicit, object-specific grant; and an item enters a model attempt only when every current viewer belongs to one of its authorized audiences, with unresolved viewers failing closed to public-only. Under explicit identity, provenance and complete-mediation assumptions, this admission is sound and policy-complete on the exact assembled context, enforced by exclusion rather than by model behavior. We realize it in two independently persisted reference architectures, a flat s
    
[^385]: Mara Chain：重新思考失败——将其作为AI系统自动进化的垫脚石

    Mara Chain: Rethinking Failure as a Stepping Stone for AI System Auto-Evolution

    [https://arxiv.org/abs/2609.35855](https://arxiv.org/abs/2609.35855)

    提出Mara Chain方法，不丢弃被拒绝的候选方案，而是利用先前尝试积累的证据对其进行固定深度的迭代精炼，把失败转化为AI系统自动优化的垫脚石，避免重复相同的失败模式。

    

    优化已部署的AI系统越来越等同于编辑提示词、技能、工具框架和代码，而非模型权重。现有方法通常通过“提议-评估-选择”的流程来优化这些工件，即对候选配置进行评估，仅保留满足接受标准的候选。然而我们的分析表明，被丢弃的候选方案往往包含对后续优化至关重要的信息。丢弃它们会导致后续提案重复陷入相同的失败模式。我们提出Mara Chain，一种将被拒绝的候选转化为垫脚石的精炼流程。Mara Chain并不丢弃被拒绝的候选，而是将其保留，并利用先前尝试中积累的证据对其进行迭代精炼。该流程将每个精炼链限制在固定深度，并通过Pareto过滤的Top-N选择来约束候选池规模。在AppWorld技能优化、TerminalBench 2（摘要在此处截断）……

    arXiv:2609.35855v1 Announce Type: cross  Abstract: Optimizing deployed AI systems increasingly amounts to editing prompts, skills, harnesses, and code rather than model weights. Existing approaches commonly optimize these artifacts through propose-evaluate-select procedures, where candidate configurations are evaluated and only those meeting an acceptance criterion are selected. Yet our analysis shows that discarded candidates often contain information critical for subsequent optimization. Discarding them causes later proposals to revisit the same failure modes. We introduce Mara Chain, a refinement procedure that turns rejected candidates into stepping stones. Rather than discarding a rejected candidate, Mara Chain retains and iteratively refines it using evidence accumulated across preceding attempts. The procedure limits each refinement chain to a fixed depth and applies Pareto-filtered Top-N selection to bound the candidate pool. Across AppWorld skill optimization, TerminalBench 2.
    
[^386]: 生成式人工智能能否自动化元分析的数据提取？——以间作研究为例的案例研究

    Can Generative AI Automate Data Extraction for Meta-Analysis? A Case Study on Intercropping Research

    [https://arxiv.org/abs/2609.35089](https://arxiv.org/abs/2609.35089)

    本研究以间作研究为案例，评估了零样本提示、分阶段工作流和多智能体系统三种基于大语言模型的方法配合六个开放权重模型在元分析数据提取自动化中的表现。

    

    元分析是综合来自多个来源的信息以得出总体性结论的方法。农业研究中对元分析存在大量需求，用于综合已知知识并分析总体规律。然而，从已发表的文献中提取数据是劳动密集型、耗时且繁琐的工作，并且受到研究设计、测量单位和术语缺乏标准化的阻碍。这些挑战在作物物种混合种植（也称间作）领域尤为明显。随着大语言模型（LLM）能力的不断增强，许多近期的尝试都集中在构建用于自动化数据收集的系统和工具上，但往往缺乏基于人工标注基准的严格评估。在这项研究中，我们评估了三种基于大语言模型的方法——直接零样本提示、分阶段工作流和多智能体系统——并结合六个开放权重模型从间作研究文献中提取数据。

    arXiv:2609.35089v2 Announce Type: replace  Abstract: Meta-analysis is the synthesis of information from multiple sources to arrive at an overarching conclusion. There is a large need for meta-analysis in agricultural research to synthesize what is known and analyze overarching patterns. Extracting data from published literature is, however, labor-intensive, time-consuming, and tedious, and is impeded by a lack of standardization in research design, units of measurement, and terminology. These challenges are particularly evident in the domain of crop species mixtures, also called intercropping. With the growing capabilities of LLMs, many recent attempts have focused on building systems and tools to automate data collection, yet rigorous assessment against human-labeled ground truth is often missing. In this research, we evaluate three LLM-based approaches---direct zero-shot prompting, a staged workflow, and a multi-agent system---with six open-weight models to extract data from the inte
    
[^387]: 先总结后定位：面向长视频时序定位的查询引导片段压缩

    Summarize Before Grounding: Query-Guided Chunk Condensation for Long-Video Temporal Grounding

    [https://arxiv.org/abs/2609.34598](https://arxiv.org/abs/2609.34598)

    该论文提出“先总结后定位”框架SumGround，通过查询引导的两级片段压缩来聚合和检索与查询相关的证据，从而解决长视频时序定位中冗余信息干扰与稀疏采样遗漏关键证据的问题。

    

    视频时序定位（VTG）旨在定位与语言查询相对应的视频区间。近期的大型视觉语言模型（LVLMs）在解决这类多模态推理任务上展现出巨大潜力。然而，长视频通常包含大量冗余信息，这干扰了LVLMs挖掘与查询相关的证据。不同于会带来过高训练内存开销的密集帧采样，以往采用可验证奖励的强化学习（RLVR）工作通常使用稀疏采样，这使得训练可行，但可能遗漏关键证据。本文提出了一种面向长视频时序定位的“先总结后定位”框架（命名为"SumGround"）。SumGround的关键在于执行查询引导的片段压缩，以聚合和检索与查询相关的证据。具体而言，我们将视频分割成若干片段并进行两级片段压缩。首先，我们引入...（摘要截断）

    arXiv:2609.34598v2 Announce Type: replace-cross  Abstract: Video temporal grounding (VTG) aims to localize the video interval corresponding to a language query. Recent large vision-language models (LVLMs) show great potential in solving such a multi-modal reasoning task. However, long videos often contain large amounts of redundant information that disturbs LVLMs to mine query-relevant evidence. Instead of dense frame sampling which incurs prohibitive training memory, previous reinforcement learning with verifiable rewards (RLVR) works typically utilize sparse sampling, which makes training feasible but may miss critical evidence. In this paper, we propose a ``summarize before grounding'' framework (named ``SumGround'') for long-video temporal grounding. The key of SumGround is to perform query-guided chunk condensation to aggregate and retrieve query-relevant evidence. Specifically, we split the video into several chunks and perform two-level chunk condensation. First, we introduce qu
    
[^388]: 迈向大语言模型信念稳定性的分级度量

    Toward a Graded Measure of Belief Stability in Large Language Models

    [https://arxiv.org/abs/2609.34158](https://arxiv.org/abs/2609.34158)

    本文提出“分级信念稳定性”这一新指标，通过条件信念概率衡量信念在LLM整个信念系统中的持久程度，实验表明稳定性较低的信念在对话反驳下更易发生变化，从而将可靠性评估从单个判断扩展到信念系统层面。

    

    大语言模型（LLM）日益成为人们获取信息并进行推理的媒介，然而其事实可靠性通常是一次仅针对单个判断进行评估。我们提出了“分级信念稳定性”，这是一种关系性度量，用于衡量某个信念在LLM信念系统中的持续稳固程度。与单个信念概率不同，它考察的是当一个主张与模型的其他认知承诺一同被考虑时，对该主张的支持是否仍然持续。我们通过一种Direct Conditional估计器从模型内部表示中估计条件信念概率，从而对分级信念稳定性进行可操作化的定义，并在四个数据集上评估了十二个大语言模型。在个体概率相当的信念中，稳定性较低的信念在对话性反驳下平均表现出更大的响应概率变化，这一现象出现在83.3%的模型-数据集组合中。因此，分级信念稳定性将可靠性评估从单个判断层面扩展到了整个信念系统层面。

    arXiv:2609.34158v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) increasingly mediate how people access and reason with information, yet factual reliability is usually evaluated one judgment at a time. We introduce graded belief stability, a relational measure of how well a belief persists within an LLM's belief system. Unlike individual belief probability, it asks whether support for a claim persists when that claim is considered alongside the model's other epistemic commitments. We operationalize graded belief stability using conditional belief probabilities estimated from internal model representations via a Direct Conditional estimator and evaluate twelve LLMs across four datasets. Among beliefs with comparable individual probabilities, less stable beliefs exhibit larger changes on average in response probabilities under conversational pushback in 83.3% of model--dataset combinations. Graded belief stability therefore extends reliability assessment beyond how
    
[^389]: West-WRF AI 2-km：高分辨率的综合水汽输送与降水预测

    West-WRF AI 2-km: High-Resolution Prediction of Integrated Vapor Transport and Precipitation

    [https://arxiv.org/abs/2609.25512](https://arxiv.org/abs/2609.25512)

    该论文提出West-WRF AI 2-km——一个在美国西部实现2公里分辨率、在ERA5上预训练并在CW3E高分辨率再分析数据上微调的AI气象预报系统，在大气河流事件中的降水与综合水汽输送预测表现优于现有物理数值模式。

    

    我们提出了West-WRF AI 2-km，这是一个拉伸网格人工智能（AI）预报系统，在美国西部及东北太平洋部分地区采用2公里网格间距，其他区域为31公里。该系统在欧洲中期天气预报中心（ECMWF）第五代再分析资料（ERA5）上进行预训练，并在西部天气与水极端事件中心（CW3E）2公里再分析资料上进行微调。验证使用了网格化降水数据、雨量计以及大气河流（AR）侦察机下投式探空仪数据。在十次大气河流事件中，该系统在1-3天预报时效内的事件总降水量具有最低的中位均方根误差（RMSE），并能捕捉狭窄的沿海雨带以及与地形相关的降水极大值。在高降水百分位处，其公平威胁评分（ETS）显著高于基于物理过程的高分辨率和粗分辨率数值模式，分别涵盖所有预报时效以及第2天和第4天。对于综合水汽输送（IVT），嵌套区域内的技巧并未…（摘要原文在此处被截断）

    arXiv:2609.25512v2 Announce Type: replace-cross  Abstract: We introduce West-WRF AI 2-km, a stretched-grid artificial intelligence (AI) system with 2-km spacing over the western U.S. and parts of the Northeast Pacific and 31-km elsewhere. It is pretrained on European Centre for Medium-Range Weather Forecasts (ECMWF) Reanalysis v5 and fine-tuned on Center for Western Weather and Water Extremes (CW3E) 2-km reanalysis. Verification used gridded precipitation, rain gauges, and Atmospheric River (AR) Reconnaissance dropsondes. Across ten AR events, it has the lowest median root-mean-square error (RMSE) for event-total precipitation at 1-3-day leads and captures a narrow coastal rainband and terrain-related maxima. It achieves significantly higher equitable threat scores (ETS) at high precipitation percentiles than the high-resolution and coarse-resolution physics-based models at all leads and days 2 and 4, respectively. For integrated vapor transport (IVT), skill inside the nest does not di
    
[^390]: 面向模型感知紧凑语义检索的俄罗斯套娃哈希表示

    Matryoshka Hash Representations for Model-Aware Compact Semantic Retrieval

    [https://arxiv.org/abs/2609.07276](https://arxiv.org/abs/2609.07276)

    该论文提出俄罗斯套娃式哈希表示，使同一个压缩编码的各长度前缀均可直接检索，从而让检索系统无需重新编码语料库就能灵活地在不同字节预算下切换效率与质量的权衡点。

    

    检索增强生成（RAG）依赖于稠密检索：每篇文档被存储为一个学习到的向量，查询通过在该向量空间中寻找最近邻来得到回答。在语料库规模下，为每篇文档保存一个全精度向量是索引的主要开销，因此检索系统将每个向量替换为几字节的短编码——这一步称为量化。标准的量化器（如乘积量化 PQ）会选择最能重构原始向量的编码。如果一个编码能同时服务多个字节预算，它将更加有用：当它的各个短前缀均可直接检索时，部署方无需重新编码整个语料库即可设定效率与质量的工作点。但在单一目标下训练所有前缀，会使得前面的比特成为多个预算之间的折中——短编码性能提升的同时，全宽编码的性能却会下降。量化到低位表示（如二进制编码），进一步……

    arXiv:2609.07276v1 Announce Type: cross  Abstract: Retrieval-augmented generation (RAG) depends on dense retrieval: each document is stored as a learned vector, and a query is answered by finding its nearest neighbors in that vector space. Keeping one full-precision vector per document is the dominant index cost at corpus scale, so retrieval systems replace each vector with a short code of a few bytes---a step called quantization. Standard quantizers such as product quantization (PQ) pick the code that reconstructs the original vector most closely.   A single code is even more useful if it serves several byte budgets at once: when its short prefixes are each directly searchable, a deployment can set its efficiency--quality operating point without re-encoding the corpus. But training all prefixes under one objective makes the early bits a compromise across budgets---short codes improve while the full-width code degrades. Quantization to low-bit representation, such as binary codes, furt
    
[^391]: 面向智能体技能的版本化传递依赖闭包绑定与运行时效果治理：ClosureBound

    Versioned Transitive Dependency-Closure Binding and Operation-Time Effect Governance for Agent Skills: ClosureBound

    [https://arxiv.org/abs/2609.05920](https://arxiv.org/abs/2609.05920)

    ClosureBound通过版本化绑定异构依赖闭包、设置效果上限以及运行时联合见证验证，防止授权在依赖发生实质性变化时被非法转移。

    

    智能体技能将指令与文件、软件包、工具、模型和服务相结合，因此运行时身份可能超出签名目录所覆盖的范围。递归或惰性依赖可能在根级证据仍然有效的情况下发生变化，并且不同的调用路径可能达到相同的持久效果。我们提出了ClosureBound，这是一种引用监控器，可防止授权在此异构闭包发生实质性变化时发生转移。其解析器提交带类型的图节点和拓扑结构。每个授权绑定一个精确的闭包根、效果上限、目的/来源、有效期和时期。在持久化时，系统重新解析闭包和状态，将操作规范化为外部效果中间表示（IR），只有当联合见证满足所有绑定时才允许该操作。受支持的等价路径共享同一个上限。在假设完全中介与发现、经过认证的新鲜性、可靠的规范化、密码学绑定和权威线性化的前提下，我们建立了元数据非……（原文摘要在此处截断）

    arXiv:2609.05920v1 Announce Type: cross  Abstract: Agent Skills combine instructions with files, packages, tools, models, and services, so operational identity can exceed a signed directory. Recursive or lazy dependencies may change while root-level evidence remains valid, and different surfaces may reach the same durable effect. We present ClosureBound, a reference monitor that prevents authorization transfer across material changes to this heterogeneous closure. Its resolver commits typed graph nodes and topology. Each grant binds an exact closure root, effect ceiling, purpose/provenance, validity, and epochs. At durability, it re-resolves closure and state, normalizes the operation into an external-effect IR, and admits it only if a joint witness satisfies every bound. Supported equivalent paths share one ceiling. Assuming complete mediation and discovery, authenticated freshness, sound normalization, cryptographic binding, and authoritative linearization, we establish metadata non-
    
[^392]: Inspicio：面向历史语言的开放式词汇、基于大语言模型的词义检索

    Inspicio: Open-Vocabulary, LLM-Based Sense Retrieval for Historical Languages

    [https://arxiv.org/abs/2609.00998](https://arxiv.org/abs/2609.00998)

    提出了Inspicio，一个无需源语言词义清单的开放式词汇检索流水线，利用大语言模型生成的英文翻译、候选定义和词元，通过混合检索将历史语言文本中的词元直接链接到开放英语WordNet的同义词集。

    

    词义消歧在英语及少数资源丰富的现代语言中进展迅速，但它始终假设源语言中存在词义清单（sense inventory）以及词到词义的映射关系（Navigli, 2026）。对于大多数历史语言和低资源语言而言，这些假设不再成立，因为它们专用的WordNet要么不完整，要么仍在构建中。我们提出了Inspicio，这是一个开放词汇的检索流水线，能够将上下文中的词元直接链接到开放英语WordNet（McCrae et al., 2020）的同义词集（synset），而无需任何源语言的词义清单或映射。对于每个词的出现实例，一个经过指令微调的大语言模型会生成两句周围句子的英文翻译、一小组候选的词典式定义以及若干候选英文词元。这些输出驱动一个混合检索步骤，该步骤结合了稠密的定义-同义词集相似度、稀疏的词元匹配以及最大边际相关性

    arXiv:2609.00998v1 Announce Type: cross  Abstract: Word Sense Disambiguation has advanced rapidly for English and a handful of well-resourced modern languages, but it continues to assume the existence of a sense inventory and a word-to-sense mapping in the source language (Navigli, 2026). These assumptions break down for most historical and low-resource languages, whose dedicated WordNets are either incomplete or still under construction. We present Inspicio, an open-vocabulary retrieval pipeline that links tokens in context to synsets of the Open English WordNet (McCrae et al., 2020) without requiring any source-language inventory or mapping. For each occurrence, an instruction-tuned LLM produces two English translations of the surrounding sentence, a small set of candidate dictionary-style definitions, and a few candidate English lemmas. These outputs drive a hybrid retrieval step that combines dense definition-synset similarity, sparse lemma matching, and Maximal Marginal Relevance 
    
[^393]: STRIVE：面向纵向放射学报告生成的多智能体结构化时间推理与集成验证

    STRIVE: Multi-Agent Structured Temporal Reasoning with Integrated Verification for Longitudinal Radiology Report Generation

    [https://arxiv.org/abs/2608.24237](https://arxiv.org/abs/2608.24237)

    本文提出STRIVE，通过多智能体分解临床推理并利用进展感知GRPO奖励，解决纵向放射学报告生成中的任务干扰和有序进展建模问题。

    

    纵向放射学报告生成（LRRG）需要识别当前发现及其相对于先前研究的变化。现有方法在隐式表示中联合建模诊断、属性估计、时间比较和语言生成，这可能导致任务干扰、模糊每个决策背后的证据，并限制错误可追溯性。它们还将进展状态建模为独立标签，忽略其有序结构，从而将遗漏变化和方向反转同等对待。我们提出了STRIVE，一种用于LRRG的多智能体结构化时间推理与集成验证方法，它将临床推理分解为专门的诊断、属性和时间变化智能体，这些智能体产生明确的中间证据。特别是，时间变化智能体进一步使用进展感知GRPO进行后训练，这是一种可验证的、形状化的奖励，为方向分配部分信用。

    arXiv:2608.24237v1 Announce Type: new  Abstract: Longitudinal radiology report generation (LRRG) requires identifying both current findings and their changes relative to a prior study. Existing methods jointly model diagnosis, attribute estimation, temporal comparison, and language generation within implicit representations, which can cause task interference, obscure the evidence underlying each decision, and limit error traceability. They also model progression states as independent labels, ignoring their ordered structure and thus treating missed changes and direction reversals equally. We present STRIVE, Multi-Agent Structured Temporal Reasoning with Integrated Verification for LRRG, which decomposes clinical reasoning into specialized Diagnosis, Attribute, and Temporal Change Agents that produce explicit intermediate evidence. In particular, the Temporal Change Agent is further post-trained using Progression-Aware GRPO, a verifiable, shaped reward that assigns partial credit to dir
    
[^394]: EMPIRE：将显式操作规划作为可学习的中间表示用于自我中心手部运动预测

    EMPIRE: Explicit Manipulation Planning as a Learnable Intermediate Representation for Egocentric Hand-Motion Forecasting

    [https://arxiv.org/abs/2608.22449](https://arxiv.org/abs/2608.22449)

    提出EMPIRE两阶段框架，通过显式操作规划作为中间表示，解耦操作学习与运动合成，从而提升自我中心手部运动预测的准确性。

    

    摘要：从自我中心观察预测灵巧手部运动是智能交互系统的基础。现有的基于VLM的方法通常直接将观察映射到未来运动，忽略了控制手物交互的潜在操作过程。此外，端到端优化将操作学习与运动合成耦合在一起，导致运动生成梯度干扰预先学习的操作感知表示。为克服这些限制，我们提出EMPIRE，一种两阶段框架，引入显式操作规划作为自我中心手部运动预测的中间表示。第一阶段：学习规划。EMPIRE首先从多模态上下文中学习显式操作规划，以捕捉手物交互的进展。第二阶段：学习行动。运动生成器基于冻结的规划器表示合成未来的双手手部运动。

    arXiv:2608.22449v1 Announce Type: cross  Abstract: Forecasting dexterous hand motions from egocentric observations is fundamental to intelligent interactive systems. Existing VLM-based methods typically map observations directly to future motions, overlooking the underlying manipulation process that governs hand-object interactions. Moreover, end-to-end optimization couples manipulation learning with motion synthesis, causing motion-generation gradients to interfere with the pre-learned manipulation-aware representations. To overcome these limitations, we propose EMPIRE, a two-stage framework that introduces Explicit Manipulation Planning as an Intermediate Representation for Egocentric hand-motion forecasting. Stage I: Learn to Plan. EMPIRE first learns explicit manipulation plans from multimodal context to capture the progression of hand-object interactions. Stage II: Learn to Act. A motion generator synthesizes future bimanual hand motions conditioned on frozen planner representatio
    
[^395]: 基于LLM代理的列间约束发现实现约束感知的合成表格数据生成

    Constraint-Aware Synthetic Tabular Data Generation via Inter-Column Constraint Discovery with LLM Agents

    [https://arxiv.org/abs/2608.15109](https://arxiv.org/abs/2608.15109)

    本文提出了一种基于LLM代理的约束发现与后处理工作流，能自动发现并强制执行表格数据中的方程、线性不等式和逻辑依赖，实现零违规的合成数据生成。

    

    arXiv:2608.15109v1 公告类型：新 摘要：生成结构有效的合成表格数据仍然困难：具有高统计保真度和下游实用性的输出仍可能违反语义上有意义的领域约束。我们研究了三种互补的列间约束族的发现与执行——方程、线性不等式和逻辑依赖。我们统一基于工具的工作流将所有三种约束表示为可机器执行的假设，并应用通用接口进行全表验证、确定性诊断和反例引导的修订。一个与生成器无关的后处理器协调对未修改表格生成器输出的特定族修复。在精选的行为审计和端到端评估中，完整工作流在保留的违规检测方面优于一次性直接提示，而后处理对每个保留的适用约束实现了零测量违规，并提高了下游实用性。

    arXiv:2608.15109v1 Announce Type: new  Abstract: Generating structurally valid synthetic tabular data remains difficult: outputs with high statistical fidelity and downstream utility can still violate semantically meaningful domain constraints. We study the discovery and enforcement of three complementary inter-column constraint families---equations, linear inequalities, and logical dependencies. Our unified tool-grounded workflow represents all three as machine-executable hypotheses and applies a common interface for full-table validation, deterministic diagnosis, and counterexample-guided revision. A generator-agnostic postprocessor coordinates family-specific repairs on outputs from unchanged tabular generators. Across curated behavioral audits and end-to-end evaluations, the complete workflow improves held-out violation detection over one-shot direct prompting, while postprocessing yields zero measured violations for every retained, applicable constraint, improves downstream utilit
    
[^396]: 双生：通过测试时数字双生玩未知游戏

    Twin: Playing an Unknown Game with a Test-Time Digital Twin

    [https://arxiv.org/abs/2608.14490](https://arxiv.org/abs/2608.14490)

    该系统提出了一种测试时世界模型推理方法，通过编码代理自动构建和修复世界模型，在未知游戏中以97.8%的完成率超越人类效率，实现了无需人工设计的持续学习。

    

    我们提出了一种测试时世界模型推理（Twin）系统，其中前沿编码代理编写可执行的世界模型，用于完成持续学习任务，如ARC-AGI-3游戏。传统方法手工设计此类模型，每个任务定制一个设计。每个游戏隐藏其规则和目标，我们的系统仅通过模拟和交互来构建它们。其对网格游戏的归纳先验足够强大，能在几乎所有关卡中恢复游戏的真实转换和目标。回放验证在双生世界模型中进行。框架强制要求，在程序重现所有先前观察到的游戏转换之前，不执行任何动作。世界模型预测与实际动作结果之间的每个不匹配都成为用于修复世界模型的反例。Twin清除了183个关卡中的179个（97.8%），并且在179个关卡中的158个（88.3%）中比人类更高效。该系统推断出...

    arXiv:2608.14490v1 Announce Type: new  Abstract: We present a Test-time World-model Inference (Twin) system, in which a frontier coding agent writes an executable world model for completing continual learning tasks, such as ARC-AGI-3 games. Traditional approaches hand-engineer such models, one custom design per task. Each game hides its rules and goal, and our system constructs them from simulation and interaction alone. Its inductive prior over grid games is strong enough to recover the true transitions of the game and the goal on nearly all levels. Replay validation happens in a twin world model. The harness enforces that an action is not made until the program reproduces every previous observed game transition. Each mismatch between a world model prediction and the actual action result becomes a counterexample that is used to repair the world model. Twin clears 179 out of 183 levels (97.8%), and does so more efficiently than humans in 158 out of 179 levels (88.3%). The system infers
    
[^397]: BrainWAM：面向自动驾驶的语义先验与预测动态的动作空间协调

    BrainWAM: Action-Space Coordination of Semantic Priors and Predictive Dynamics for Autonomous Driving

    [https://arxiv.org/abs/2608.12854](https://arxiv.org/abs/2608.12854)

    本文提出BrainWAM框架，通过动作空间协调机制解决语义先验与预测动态在自动驾驶规划中的注意力分配冲突，实现两者的有效统一。

    

    arXiv:2608.12854v1 公告类型：交叉 摘要：自动驾驶需要在语义约束和预测动态下进行规划。然而，现有的端到端驾驶方法通常只强调这一需求的某一方面：视觉-语言-动作（VLA）模型利用VLM先验进行语义推理，而世界动作模型（WAMs）通过生成式世界建模提供未来感知的预测。这自然激发了一个统一的规划器，能够同时利用语义先验和预测动态。然而，我们发现，通过联合令牌级注意力的简单组合存在注意力分配不匹配的问题，其中语义捷径主导共享注意力空间并抑制预测动态。受神经科学证据的启发，即复杂行为源于功能特化系统间的协调，我们提出了BrainWAM，一种结构化的动作空间协调框架，将语义推理和预测世界建模进行转化。

    arXiv:2608.12854v1 Announce Type: cross  Abstract: Autonomous driving requires planning under both semantic constraints and predictive dynamics. Existing end-to-end driving approaches, however, typically emphasize only one side of this requirement: Vision-Language-Action (VLA) models exploit VLM priors for semantic reasoning, while World Action Models (WAMs) provide future-aware prediction through generative world modeling. This naturally motivates a unified planner that can leverage both semantic priors and predictive dynamics. However, we find that a naive combination through joint token-level attention suffers from an attention-allocation mismatch, where semantic shortcuts dominate the shared attention space and suppress predictive dynamics. Inspired by neuroscience evidence that complex behavior arises from coordination among functionally specialized systems, we propose BrainWAM, a structured action-space coordination framework that converts semantic reasoning and predictive world 
    
[^398]: FitAQA：面向多模态大语言模型的健身动作质量评估基准

    FitAQA: A Benchmark of Fitness Action Quality Assessment for Multimodal Large Language Models

    [https://arxiv.org/abs/2608.08736](https://arxiv.org/abs/2608.08736)

    该论文提出了FitAQA基准，通过与运动科学专家合作构建涵盖六个质量维度、38种常见错误的统一动作错误分类体系，并利用2,219个视频和5,512个问答实例系统性地评估多模态大语言模型在健身动作质量评估中的能力。

    

    健身动作质量评估（AQA）对于智能运动训练非常重要，然而多模态大语言模型（MLLMs）在这一场景中的能力仍未得到充分探索。现有的基准依赖于特定动作的标注方案，并且主要关注最终评估结果，对于模型如何评估运动质量所提供的洞察有限。我们提出了FitAQA，一个用于系统评估多模态大语言模型在健身动作质量评估任务中表现的基准，包含2,219个视频以及涵盖30种自重训练动作的5,512个问答实例。通过与运动科学专家合作，我们构建了一个统一的动作错误分类体系，在六个互补的质量维度——对齐性、对称性、稳定性、协调性、节奏性和完整性——中定义了38种常见动作错误。该分类体系为不同动作提供了统一的评估框架。FitAQA进一步设计了三项评估任务：用于识别相关视觉证据的感知任务（摘要原文在此处截断）。

    arXiv:2608.08736v2 Announce Type: replace  Abstract: Fitness Action Quality Assessment (AQA) is important for intelligent sports training, yet the capabilities of Multimodal Large Language Models (MLLMs) in this setting remain underexplored. Existing benchmarks rely on action-specific annotation schemes and focus primarily on final assessment outputs, offering limited insight into how models assess exercise quality. We introduce FitAQA, a systematic benchmark for evaluating MLLMs in fitness AQA, containing 2,219 videos and 5,512 QA instances across 30 bodyweight exercises. In collaboration with experts in sports science, we develop a unified form error taxonomy that defines 38 recurring form errors within six complementary quality dimensions: alignment, symmetry, stability, coordination, tempo, and completeness. This taxonomy provides a shared assessment framework across different exercises. FitAQA further formulates three evaluation tasks: perception for recognizing relevant visual ev
    
[^399]: 有害内容并不足够：延续式框架调节上下文中的涌现失调

    Harmful Content Is Not Enough: Continuation Framing Moderates In-Context Emergent Misalignment

    [https://arxiv.org/abs/2608.08212](https://arxiv.org/abs/2608.08212)

    本文首次将有害内容与“延续助手行为”的呈现框架解耦，证明有害内容只是诱发上下文涌现失调的必要而非充分条件，演示式延续框架可使其提高30–32个百分点，且不同模型对信息来源（助手历史与工具输出）的敏感性存在显著差异。

    

    上下文学习（ICL）可以诱发涌现失调（EM），即少量狭窄的错误对齐示例会改变模型对无关问题的回答。然而，现有的提示词将有害文本的暴露与“延续助手行为”的邀请混为一谈。我们在保持有害答案内容不变的前提下，改变其呈现方式：作为演示、证据、助手对话历史或工具输出。在十个独立采样的上下文中，演示式框架使一个易受影响的 Gemini 模型的广泛涌现失调提高了 30–32 个百分点；该差距在领域排除、语义聚类、未见问题以及四种提示模板下依然存在。格式与长度匹配的对照实验表明，有害内容是必要的，但并不充分。“角色×延续”的双因素实验进一步揭示了依赖于模型的信息来源效应：Gemini 既遵循助手历史也遵循工具历史，而 Grok 在很大程度上抵抗工具式呈现的延续框架。其他若干前沿模型与开源权重模型……

    arXiv:2608.08212v2 Announce Type: replace  Abstract: In-context learning (ICL) can induce emergent misalignment (EM), where narrow misaligned examples alter answers to unrelated questions. Existing prompts, however, conflate harmful-text exposure with an invitation to continue assistant behavior. We hold harmful answers fixed while varying their delivery as demonstrations, evidence, assistant history, or tool output. Across ten independently sampled contexts, demonstration framing raises broad EM by $30$--$32$ percentage points on a susceptible Gemini model; the gap survives domain exclusion, semantic clustering, unseen questions, and four prompt templates. Format and length-matched controls show that harmful content is necessary but insufficient. A role times continuation factorial further reveals model-dependent provenance effects: Gemini follows both assistant and tool histories, whereas Grok largely resists tool-framed continuation. Several other frontier and open-weight models sho
    
[^400]: AndroidReality：移动智能体距离真实世界还有多远？

    AndroidReality: How Far Are Mobile Agents from the Real World?

    [https://arxiv.org/abs/2608.07775](https://arxiv.org/abs/2608.07775)

    该论文提出AndroidReality框架，基于马尔可夫决策过程从状态、转移、动作三个维度对移动智能体注入真实可控的扰动以系统评估其鲁棒性，并给出免训练的测试时内省恢复机制来缓解真实场景下的性能下降。

    

    移动智能体在AndroidWorld等干净的在线基准测试中已取得了令人瞩目的成果，但由于环境变化和不完美的界面条件，其性能在实际部署中往往急剧下降。在本工作中，我们提出了AndroidReality，一个基于扰动的框架，用于评估和提升移动智能体的鲁棒性。通过马尔可夫决策过程（MDP）的视角，我们将真实世界的界面变异性组织成一个原则性的扰动分类体系，涵盖三个维度：状态、转移和动作。在该分类体系的指导下，我们在AndroidWorld之上构建了一个带扰动的移动基准测试，通过真实且可控的扰动注入，实现对移动智能体鲁棒性的系统性评估。我们的评估揭示了显著的鲁棒性差距以及四类反复出现的错误，并由此提出了一种简单的免训练测试时内省恢复机制来缓解这些问题。

    arXiv:2608.07775v2 Announce Type: replace  Abstract: Mobile agents have achieved promising results on clean online benchmarks such as AndroidWorld, yet their performance often degrades sharply in real-world deployment due to environmental variations and imperfect interface conditions. In this work, we introduce AndroidReality, a perturbation-based framework for evaluating and improving the robustness of mobile agents. Through a Markov Decision Process (MDP) perspective, we organize real-world interface variability into a principled taxonomy of perturbations along three axes: state, transition, and action. Guided by this taxonomy, we build a perturbed mobile benchmark on top of AndroidWorld with realistic and controllable perturbation injections, enabling systematic robustness evaluation of mobile agents. Our evaluation reveals substantial robustness gaps and four recurring error categories, motivating a simple training-free Test-Time Introspective Recovery (TTIR) mechanism that mitigat
    
[^401]: FutureBridge：协同解码中超越局部偏好的令牌选择

    FutureBridge: Token Selection Beyond Local Preference in Collaborative Decoding

    [https://arxiv.org/abs/2608.06819](https://arxiv.org/abs/2608.06819)

    FutureBridge突破以往依赖LLM局部偏好的局限，通过评估候选令牌对SLM后续推理的支持程度来训练一个轻量级令牌重排序器，使推理时仅需LLM扩展候选池、无需生成未来后缀即可选出更利于SLM延续推理的令牌。

    

    令牌级协作使得大型语言模型（LLM）能够在二者预测分歧时协助小型语言模型（SLM）。现有方法要么使用LLM生成的干预令牌，要么依据LLM的下一令牌概率对候选进行排序。这两种方式都依赖于LLM的局部偏好，即便LLM所选出的令牌对SLM而言可能难以在其基础上继续推理。我们提出了FutureBridge，它根据候选令牌对SLM后续推理的支持程度来对LLM-SLM联合令牌候选进行排序。在训练阶段，经过答案验证的LLM轨迹提供一个固定的共享未来，冻结的SLM在这一共同上下文下对每个候选进行评估，由此产生的反事实分数用于监督一个轻量级令牌重排序器，该重排序器仅观察当前状态和候选令牌。在推理阶段，FutureBridge仅利用LLM扩展候选池，并从中选择一个令牌，无需生成或附加任何未来后缀。

    arXiv:2608.06819v2 Announce Type: replace-cross  Abstract: Token-level collaboration allows a large language model (LLM) to assist a small language model (SLM) when their predictions diverge. Existing methods either use LLM-generated intervention tokens or rank candidates with the LLM's next-token probabilities. Both rely on the LLM's local preference, even though an LLM-selected token may be difficult for the SLM to build on. We present FutureBridge, which ranks joint LLM-SLM token candidates according to how well they support the SLM's subsequent reasoning. During training, an answer-verified LLM trajectory supplies a fixed shared future, and a frozen SLM evaluates every candidate under this common context. The resulting counterfactual scores supervise a lightweight token reranker that observes only the current state and candidate token. At inference, FutureBridge uses the LLM only to expand the candidate pool and selects one token without generating or appending a future suffix. The
    
[^402]: PartMat：基于单一全局隐变量的材质感知3D部件分解

    PartMat: Material-Aware 3D Part Decomposition with a Single Global Latent

    [https://arxiv.org/abs/2608.01825](https://arxiv.org/abs/2608.01825)

    提出PartMat，一种以单一全局隐变量表示多部件几何的材质感知3D部件分解方法，通过PartVAE在单次前向传播中解码所有材质部件，使分解结果遵循材质边界且推理成本不再随部件数量线性增长。

    

    部件级3D生成近来因能够产出结构化且可编辑的3D资产而受到越来越多的关注。然而，现有方法通常依据功能语义对物体进行分解，而非依据室内设计等实际3D应用中所需要的可编辑材质边界（例如织物、木材、金属）。此外，当前方法往往独立地生成各个部件，导致计算成本随部件数量呈线性增长。为解决这些局限，我们提出了PartMat，一种高效的材质感知3D部件分解流水线，它使用单一全局隐变量来表示多部件几何。给定一张参考图像和单个整体物体几何，PartMat将物体分解为遵循材质边界的部件。首先，我们提出PartVAE来学习这种统一表示，并在单次前向传播中解码所有材质部件，从而将推理成本与部件数量解耦。

    arXiv:2608.01825v2 Announce Type: replace-cross  Abstract: Part-level 3D generation has recently attracted increasing attention for producing structured and editable 3D assets. However, existing methods typically decompose objects according to functional semantics rather than the editable material boundaries (e.g., fabric, wood, metal) required in practical 3D applications such as interior design. Additionally, current methods often generate parts independently, causing computational costs to scale linearly with the part count. To address these limitations, we present PartMat, an efficient material-aware 3D part decomposition pipeline that represents multi-part geometry with a single global latent. Given a reference image and a single whole-object geometry, PartMat decomposes the object into parts that follow material boundaries. First, we propose PartVAE to learn such a unified representation and decode all material parts in a single forward pass, thereby decoupling inference cost fro
    
[^403]: 自动驾驶视觉语言模型中面向可验证推理的未来轨迹延迟暴露方法

    Deferred Exposure of Future Trajectories for Verifiable Reasoning in Autonomous Driving VLMs

    [https://arxiv.org/abs/2608.01755](https://arxiv.org/abs/2608.01755)

    该论文发现将真实未来轨迹提前暴露给教师模型会引发轨迹锚定偏差并导致严重幻觉，因此提出延迟暴露未来轨迹的策略，使轨迹级驾驶决策可验证而无需开放式轨迹合成。

    

    近期的自动驾驶视觉-语言-动作（VLA）模型越来越多地利用思维链（CoT）监督来增强其视觉-语言模型（VLM）组件的推理能力，然而现有的标注流程通常将记录的真实（GT）未来轨迹暴露给教师模型。我们通过实验证明，这会引发轨迹锚定偏差：教师模型会对已揭示的结果进行合理化解释，而不是从场景证据中推断决策，从而产生因果忠实性较低的CoT以及严重得多的幻觉，尤其是在因果上具有挑战性的场景中。移除GT轨迹可以消除这一捷径，但开放式的轨迹生成会将高层决策与精确的几何合成和低层动力学纠缠在一起。为了使轨迹级驾驶决策可验证而无需开放式轨迹合成，我们引入了自动驾驶多……

    arXiv:2608.01755v3 Announce Type: replace  Abstract: Recent Vision-Language-Action (VLA) models for autonomous driving (AD) increasingly utilize chain-of-thought (CoT) supervision to enhance the reasoning capabilities of their Vision-Language Model (VLM) components, yet existing annotation pipelines commonly expose the teacher model to the logged ground-truth (GT) future trajectory. We empirically show that this induces trajectory anchoring bias: teacher models rationalize the revealed outcome rather than infer a decision from scene evidence, producing less causally faithful CoTs and substantially more severe hallucinations, especially in causally challenging scenes. Removing the GT trajectory eliminates this shortcut, but open-ended trajectory generation entangles high-level decision-making with precise geometric synthesis and low-level dynamics. To make trajectory-level driving decisions verifiable without requiring open-ended trajectory synthesis, we introduce Autonomous-Driving Mul
    
[^404]: AgenticRepair：面向智能体漏洞修复的多面程序上下文工程

    AgenticRepair: Multi-Faceted Program Context Engineering for Agentic Vulnerability Repair

    [https://arxiv.org/abs/2607.29422](https://arxiv.org/abs/2607.29422)

    AgenticRepair通过代码结构、运行时执行和提交历史三种程序上下文工程，利用多个专门LLM子智能体协作指导漏洞修复，在SEC-Bench上取得88.7%的严格oracle通过率，远超基线的48.7%。

    

    自动化漏洞修复旨在减少根据漏洞分类报告修补安全缺陷所需的时间和精力。我们研究了三种形式的程序上下文如何支持漏洞诊断和补丁生成：捕获跨文件数据流和内存操作模式的代码结构上下文、揭示崩溃语义和内存来源的运行时执行上下文，以及追踪受影响代码演变过程的提交历史上下文。我们提出了AgenticRepair，这是一个通过多面程序上下文工程整合这些上下文的智能体漏洞修复框架。AgenticRepair协调三个专门的LLM子智能体来构建这些上下文，随后将其提供给专门的修复子智能体以指导补丁合成。在300个SEC-Bench实例上，AgenticRepair实现了88.7%的严格oracle通过率，而同模型的Smolagents基线仅为48.7%。我们的消融实验表明……

    arXiv:2607.29422v2 Announce Type: replace-cross  Abstract: Automated vulnerability repair aims to reduce the time and effort required to patch security flaws from a vulnerability triage report. We investigate how three forms of program context support vulnerability diagnosis and patch generation: code-structure context capturing cross-file data flows and memory operation patterns, runtime-execution context revealing crash semantics and memory origins, and commit-history context tracing how the affected code evolved. We present AgenticRepair, an agentic vulnerability repair framework that integrates these contexts through multi-faceted program context engineering. AgenticRepair orchestrates three specialized LLM subagents to engineer the contexts, which are then provided to a dedicated repair subagent to guide patch synthesis. On 300 SEC-Bench instances, AgenticRepair achieves an 88.7% strict oracle pass rate, compared with 48.7% for the same-model Smolagents baseline. Our ablations sho
    
[^405]: 在安全边界之间：利用时序一致性对文本到视频生成模型进行越狱攻击

    Between Safe Boundaries: Exploiting Temporal Consistency for Jailbreaking Text-To-Video Generation Models

    [https://arxiv.org/abs/2607.17279](https://arxiv.org/abs/2607.17279)

    该论文提出BSB框架，通过将有害意图编码为两个无害边界状态之间的时序过渡，以结构化、查询高效的方式越狱文本到视频生成模型，弥补了现有方法未利用时序一致性、查询开销大且搜索策略缺乏结构化探索的不足。

    

    近期，文本到视频（T2V）模型已被广泛部署，引发了人们对其抵御越狱攻击鲁棒性的日益关注。现有的越狱方法大多改编自文本到图像攻击，在应用于T2V系统时存在明显缺陷：它们未能充分利用视频生成固有的时序一致性这一特性；这些方法需要大量的视频查询优化，在实际的黑盒场景中并不可行；其对抗性提示搜索也由启发式的局部信号驱动，缺乏有原则的结构化探索策略。为解决这些局限，我们提出了BSB——一个面向T2V模型的结构化、查询高效的越狱框架。BSB通过将有害意图编码为两个单独无害的边界状态之间的过渡，从而利用时序一致性。在这一范式下，攻击目标是那些插值倾向于产生……（原文摘要在此处被截断）的边界状态对。

    arXiv:2607.17279v2 Announce Type: replace-cross  Abstract: Recently, text-to-video (T2V) models have been widely deployed, sparking growing concerns over their robustness against jailbreak attacks. Existing jailbreak methods, mostly adapted from text-to-image attacks, suffer notable drawbacks when applied to T2V systems. They fail to fully leverage temporal consistency, an inherent characteristic of video generation. Besides, these methods demand heavy video query optimization, which is infeasible in practical black-box scenarios. Their adversarial prompt search is also driven by heuristic local signals, lacking principled structured exploration strategies. To tackle these limitations, we propose BSB, a structured, query-efficient jailbreak framework for T2V models. BSB harnesses temporal consistency by encoding harmful intent as the transition between two individually harmless boundary states. Under this paradigm, the attack targets boundary-state pairs whose interpolation tends to pr
    
[^406]: 多智能体系统何时有效？一个信息瓶颈的视角

    When Do Multi-Agent Systems Help? An Information Bottleneck Perspective

    [https://arxiv.org/abs/2607.16133](https://arxiv.org/abs/2607.16133)

    本文从信息瓶颈视角揭示了多智能体系统相对单智能体系统的优势本质——在有限中继带宽下，压缩冗余上下文能提升效率但可能损失任务相关信息，这一基本权衡决定了多智能体系统何时优于单智能体系统。

    

    基于 LLM 驱动的多智能体系统（MAS）已成为处理复杂任务的一种有前景的范式。然而，它们相对于单智能体系统（SAS）的优势仍不明确，其性能在不同设置下的表现并不一致。本文从信息瓶颈的视角来阐释 MAS 与 SAS 之间的差异。具体而言，我们的关键观察是：SAS 将其完整的推理轨迹累积在一个共享的上下文中，而 MAS 则使用由有界中继消息连接的相互隔离的局部上下文。我们证明，在无限中继带宽下，任何 SAS 都可以由一个传输完整上游上下文的 MAS 来模拟。因此，MAS 的非平凡优势出现在有界中继的情形下，此时压缩引入了一种基本的权衡：减少冗余上下文可以提升效率，但也可能导致任务相关信息的损失。我们将这一权衡形式化为一个由外部参数控制的信息瓶颈……

    arXiv:2607.16133v2 Announce Type: replace-cross  Abstract: LLM powered multi-agent systems (MAS) have emerged as a promising paradigm for complex tasks. However, their advantages over single-agent systems (SAS) remain unclear, with performance varying inconsistently across settings. Here, we provide an information bottleneck perspective on elucidating the differences between MAS and SAS. Specifically, our key observation is that a SAS accumulates its full reasoning trace in one shared context, while a MAS uses isolated local contexts connected by bounded relay messages. We show that, under infinite relay bandwidth, any SAS can be simulated by a MAS that transmits the full upstream context. Thus, the nontrivial advantage of MAS arises under bounded relays, where compression introduces a fundamental trade-off: reducing redundant context can improve efficiency, but may also incur loss of task-relevant information. We formalize this trade-off as an information bottleneck controlled by an e
    
[^407]: ScaleCUA：通过可验证任务合成与高效在线强化学习扩展计算机使用智能体

    SCALECUA: Scaling Computer Use Agents with Verifiable Task Synthesis and Efficient Online RL

    [https://arxiv.org/abs/2607.11185](https://arxiv.org/abs/2607.11185)

    该论文提出ScaleCUA统一框架，通过VeriGen端到端可验证任务合成流水线（借助Docker交互与多智能体反馈生成2.4万+可验证任务）以及前沿采样等高效在线强化学习技术，突破了计算机使用智能体训练中可验证数据稀缺与在线RL效率低下的两大瓶颈。

    

    计算机使用智能体（CUA）正成为通过视觉感知和GUI执行来自动化复杂数字工作流的强大接口。带可验证奖励的在线强化学习（RLVR）已成为扩展其能力的关键方向。然而，这一范式受到可验证数据稀缺和在线强化学习效率低下的瓶颈制约。为了突破这些障碍，我们提出了ScaleCUA，一个通过可验证任务合成和高效训练来扩展CUA在线强化学习的统一框架。在数据层面，我们设计了VeriGen，一个通过迭代Docker交互和多智能体反馈循环生成可验证强化学习任务的端到端框架。通过共享的Docker交互探针扩展到100多个并发智能体工作节点，该流水线产生了2.4万多个可验证任务和近3千个高质量强化学习任务。为了最大化样本效率，我们提出了前沿采样，它跟踪每个任务的能力……（原文摘要在此处截断）

    arXiv:2607.11185v2 Announce Type: replace  Abstract: Computer use agents (CUAs) are emerging as a powerful interface for automating complex digital workflows through visual perception and GUI execution. Online reinforcement learning with verifiable rewards (RLVR) has emerged as a key direction for scaling their capabilities. However, this paradigm is bottlenecked by verifiable data scarcity and online RL inefficiency. To break these barriers, we introduce ScaleCUA, a unified framework that scales online RL for CUAs via verifiable task synthesis and efficient training. At the data level, we design VeriGen, an end-to-end framework for generating verifiable RL tasks through iterative docker interactions and a multi-agent feedback loop. Scaled to 100+ concurrent agent workers via a shared docker interaction probe, this pipeline produces 24K+ verifiable tasks and nearly 3K high-quality RL tasks. To maximize sample efficiency, we propose Frontier Sampling, which tracks per-task capability an
    
[^408]: 失败是一个过程：CLI 编程智能体轨迹剖析

    Failure is a Process: The Anatomy of CLI Coding Agent Trajectories

    [https://arxiv.org/abs/2607.09510](https://arxiv.org/abs/2607.09510)

    该论文首次将 CLI 编程智能体的失败视为一个动态过程而非单点事件，通过大规模分析 3,843 条执行轨迹，系统追踪了错误从产生、发展到最后被放弃纠正的完整演变过程。

    

    大语言模型（LLM）编程智能体越来越多地在终端中自主执行软件工程任务，这使其可靠性日益受到关注。现有的实证研究调查了编程智能体为何失败，但它们大多将失败视为单一事件而非过程，对于失败如何开始、发展以及为何未被纠正缺乏深入洞察。据我们所知，我们首次开展了将 CLI 编程智能体的失败视为过程的大规模实证研究。我们沿着每条失败轨迹追踪三个关键步骤：智能体做出决定性错误的那一步、它放弃纠正该错误之后的那一步，以及该错误首次显现的那一步。我们在 Terminal-Bench 上收集了来自七个前沿模型、跨越三种智能体框架（OpenHands、MiniSWE 和 Terminus2）的 3,843 条执行轨迹，并分析了其中 1,794 条有记录结果的轨迹。

    arXiv:2607.09510v2 Announce Type: replace-cross  Abstract: Large language model (LLM) coding agents increasingly perform software engineering tasks autonomously in a terminal, which makes their reliability a growing concern. Existing empirical studies investigate why coding agents fail, yet they largely treat failure as a single event rather than a process, and provide limited insight into how a failure begins, develops, and is left uncorrected. We present, to our knowledge, the first large-scale empirical study of failure as a process in CLI coding agents. We follow each failure through three steps of its trajectory: the step where the agent makes the decisive error, the step after which it abandons correcting that error, and the step where the error first becomes visible. We collect 3,843 execution trajectories from seven frontier models across three agent scaffolds (OpenHands, MiniSWE, and Terminus2) on Terminal-Bench, and analyze the 1,794 trajectories that have a recorded outcome 
    
[^409]: ALER-TI：用于时间序列插补的对齐潜在嵌入检索

    ALER-TI: Aligned Latent Embedding Retrieval for Time Series Imputation

    [https://arxiv.org/abs/2607.07640](https://arxiv.org/abs/2607.07640)

    提出检索增强框架ALER-TI，通过潜在嵌入对齐（LEA）利用历史模式补充受损的局部上下文，实现更可靠的时间序列缺失值插补。

    

    深度学习显著推动了时间序列插补领域的发展，然而大多数现有架构主要依赖于受损输入序列内的局部时间上下文。这种依赖在现实场景中可能存在局限性，因为时间序列通常表现出非平稳动态、弱时间相关性以及难以仅从邻近观测值重建的稀疏模式。在本文中，我们提出了ALER-TI（用于时间序列插补的对齐潜在嵌入检索），这是一个检索增强框架，明确利用历史模式来补充退化的局部上下文，以实现更可靠的缺失值重建。ALER-TI的核心是潜在嵌入对齐（LEA），它缓解了受损查询与完整历史候选之间的表示不匹配问题。通过在潜在空间中应用事后掩码，LEA使候选样本与查询的缺失模式对齐。

    arXiv:2607.07640v2 Announce Type: replace-cross  Abstract: Deep learning has significantly advanced time series imputation, yet most existing architectures primarily rely on localized temporal context within the corrupted input sequence. This reliance can be limiting in real-world scenarios, where time series often exhibit non-stationary dynamics, weak temporal correlations, and infrequent patterns that are difficult to reconstruct from nearby observations alone. In this paper, we propose ALER-TI, Aligned Latent Embedding Retrieval for Time Series Imputation, a retrieval-augmented framework that explicitly leverages historical patterns to supplement degraded local context for more reliable missing-value reconstruction. The core of ALER-TI is Latent Embedding Alignment (LEA), which mitigates the representation mismatch between corrupted queries and complete historical candidates. By applying post-hoc masking in the latent space, LEA aligns candidates with the query's missingness pattern
    
[^410]: 基于受限API访问的大语言模型架构属性黑盒推断

    Black-Box Inference of LLM Architectural Properties with Restrictive API Access

    [https://arxiv.org/abs/2607.01313](https://arxiv.org/abs/2607.01313)

    本文提出NightVision攻击方法，证明即使商业API仅提供每个token的单个对数概率且禁止logit偏置，攻击者仍可推断出LLM的隐藏维度、深度和参数数量等关键架构信息。

    

    在实践中，大多数商业LLM提供商不会公开其底层模型架构的细节。然而，先前的研究表明，在仅拥有有限API访问权限的情况下（即top-k对数概率和/或logit偏置函数），仍可恢复LLM的某些架构细节，例如前馈网络的隐藏维度。也许正是为了应对这些研究成果，大多数商业LLM提供商已将其API限制为仅公开每个解码token的单个对数概率，并且不再允许用户对logits进行偏置操作。我们证明，即使在当前这种受限的API条件下，多个架构参数仍然可以被恢复。我们提出了NightVision，一种利用受限黑盒API访问来估计LLM隐藏维度、深度和参数数量的攻击方法。在算法上，NightVision依赖于一种新颖的共同集合提示技术，其中多个提示可以暴露……（原文摘要在此处截断）

    arXiv:2607.01313v2 Announce Type: replace-cross  Abstract: In practice, most commercial LLM providers do not publicly release details of underlying LLM architectures. However, prior work has shown that given limited API access to an LLM (namely, top-k log-probabilities and/or a logit bias function), one can recover certain architectural details of an LLM, such as the hidden dimension of the feed-forward network. Perhaps in response to these results, most commercial LLM providers have restricted their APIs to expose only the single log-probability for each decoded token, and they no longer give users the ability to bias logits. We show that even under current restrictive APIs, several architectural parameters are still recoverable. We present NightVision, an attack that uses restrictive black-box API access to estimate the hidden dimension, depth, and parameter count of an LLM. Algorithmically, NightVision relies on a novel common set prompting technique in which multiple prompts expose
    
[^411]: Diffusion-GR2：扩散式生成推理重排序器

    Diffusion-GR2: Diffusion Generative Reasoning Re-ranker

    [https://arxiv.org/abs/2607.01170](https://arxiv.org/abs/2607.01170)

    该论文提出 Diffusion-GR2，将生成式推理重排序器 GR2 转换为块扩散模型，通过转换微调与策略内蒸馏弥合结构性和分布性差距，在保持重排序准确率的同时实现长推理轨迹的并行去噪，从而大幅加速推荐重排序。

    

    生成式推理重排序器通过在重新排序候选列表之前先生成一段推理轨迹来提升推荐准确率，但其自回归（AR）解码器每生成一个 token 都需要一次顺序前向传播，而推理轨迹又远长于最终排序结果。块扩散模型能够并行地对多个位置进行去噪，然而简单地将 AR 重排序器直接转换过来会产生两个准确率差距：一是结构性差距，因为独立预测的答案位置可能出现候选重复或遗漏；二是分布性差距，因为在固定的教师轨迹上进行微调相对于模型自身的解码而言是离策略（off-policy）的。我们提出 Diffusion-GR2，将 GR2 重排序器转换为块扩散模型。转换微调使以 AR 方式初始化的模型能够在无需外部受限解码器的情况下对格式良好的排序进行去噪。如果仍存在残余差距，策略内蒸馏则提供密集……

    arXiv:2607.01170v5 Announce Type: replace-cross  Abstract: Generative reasoning re-rankers improve recommendation accuracy by emitting a reasoning trace before re-ordering a candidate list, but their autoregressive (AR) decoder requires one sequential forward pass per token, and the trace is much longer than the final ranking. Block-diffusion models can denoise many positions in parallel, yet naively converting an AR re-ranker creates two accuracy gaps: a \emph{structural} gap, because independently predicted answer positions may duplicate or omit candidates, and a \emph{distributional} gap, because fine-tuning on fixed teacher trajectories is off-policy relative to the model's own decoding. We propose \textbf{Diffusion-GR2}, which converts the GR2 re-ranker into a block-diffusion model. \emph{Conversion fine-tuning} adapts the AR-initialized model to denoise a well-formed ranking without an external constrained decoder. If a residual gap remains, on-policy distillation provides dense 
    
[^412]: 优化动力学在对比嵌入范数中烙印语义特异性

    Optimization Dynamics Imprint Semantic Specificity in Contrastive Embedding Norms

    [https://arxiv.org/abs/2606.30625](https://arxiv.org/abs/2606.30625)

    本文通过优化动力学理论框架解析性地解释了对比嵌入模型中嵌入范数与语义特异性相关的现象，并证明这些范数可作为无需重新训练的“免费”校准信号来提升检索性能。

    

    在训练和推理过程中，对比嵌入模型的输出向量通常通过余弦相似度进行比较，这实际上忽略了向量的模长。然而实证研究表明，这些被“丢弃”的范数与概念特异性、不确定性等属性存在关联。在本工作中，我们通过优化动力学构建了一个理论框架来解释这一现象。我们推导出一个解析公式，将平衡嵌入范数与训练更新的变异性和径向漂移联系起来，从而解释了具有不同语义属性的概念在训练过程中如何表现出不同的行为，进而获得不同的嵌入范数。我们还证明了这些范数可以作为“免费”的校准信号，在无需重新训练的情况下改善特定模型和任务的检索效果。源代码将发布于 `https://github.com/su-z/optimization-dynamics-imprint-semantic-specificity.git`。

    arXiv:2606.30625v2 Announce Type: replace-cross  Abstract: In both training and inference, output vectors of contrastive embedding models are typically compared by cosine similarity, effectively ignoring their magnitudes. Yet empirical studies reveal that these "discarded" norms correlate with properties such as concept specificity and uncertainty. In this work, we develop a theoretical framework to explain this phenomenon through optimization dynamics. We derive an analytic formula relating equilibrium embedding norms to the variability and radial drift of training updates, which explains how concepts with different semantic properties can behave differently during training and thereby acquire different embedding norms. We also show that these norms can serve as "free" calibration signals to improve retrieval in specific models and tasks without retraining. Source code will be released at `https://github.com/su-z/optimization-dynamics-imprint-semantic-specificity.git`.
    
[^413]: MotionPyramid：慢决策、快跟踪的由粗到细人形运动令牌

    MotionPyramid: Decide Slowly, Track Fast with Coarse-to-Fine Humanoid Motion Tokens

    [https://arxiv.org/abs/2606.20705](https://arxiv.org/abs/2606.20705)

    提出MotionPyramid，通过在0.8秒、0.16秒和20毫秒三个时间尺度上刷新的由粗到细人形运动令牌，让上层控制器以低至79比特/秒的速率慢速决策，而底层跟踪器逐帧快速反应，从而实现高效的人形机器人运动跟踪。

    

    控制器需要多频繁地与人形跟踪器对话——即让机器人跟随参考运动的策略——以及它应该说些什么？令牌式的接口用一个码描述一个控制步，因此位于跟踪器之上的控制器必须每秒决策五十次。我们主张决策与反馈应属于不同的时间尺度：控制器以自身的速率描述运动，而跟踪器则对每一帧的机器人状态作出反应。MotionPyramid通过三个细节层次的码实现这一点：这些码分别每0.8秒、0.16秒和20毫秒刷新一次，且仅从参考运动计算得出；跟踪器可以从最粗层开始向下执行任意数量的层次，而建立在冻结的码生成模型之上的控制器则只写出其速率所允许的数量的码。在仿真的Unitree G1上刻画这一权衡后，我们发现一个每0.8秒决策一次、以每秒79比特速率通信的控制器，其表现可以与一个每秒决策五十次的平坦码（每个码对应一个控制步）相匹配……

    arXiv:2606.20705v2 Announce Type: replace-cross  Abstract: How often does a controller need to speak to a humanoid tracker, the policy that makes the robot follow a reference motion, and what should it say? Token interfaces describe one control step per code, so a controller above the tracker must decide fifty times per second. We argue that decisions and feedback belong on different timescales: the controller describes the motion at its own rate, and the tracker reacts to the robot at every frame. MotionPyramid does this with codes at three levels of detail, refreshed every 0.8 s, 0.16 s and 20 ms and computed from the reference motion alone; the tracker executes any number of levels from the coarsest down, and a controller built on a frozen generative model of the codes writes only as many as its rate allows. Mapping the trade-off on a simulated Unitree G1, we find that a controller deciding every 0.8 s, at 79 bits per second, matches a flat code (one control step per code) that deci
    
[^414]: 感知运动世界模型：通过逆动力学实现面向动作的感知

    Sensorimotor World Models: Perception for Action via Inverse Dynamics

    [https://arxiv.org/abs/2606.20104](https://arxiv.org/abs/2606.20104)

    该论文提出感知运动世界模型（SMWM），利用逆动力学正则化进行端到端训练，同时解决表征坍缩问题并学习与动作对齐的表征，使世界模型聚焦于环境中可控的自由度。

    

    面向动作的感知意味着对世界的表征不应仅由视觉保真度来塑造，而应由其与动作的相关性来塑造。与此同时，潜在JEPA风格的世界模型主张从高维观测中学习紧凑的预测状态，以便于预测未来状态，但这些模型的端到端训练并不简单，因为如果我们唯一的目标是构建一个易于预测的潜在状态，表征可能会发生坍缩。我们提出了感知运动世界模型（SMWM）：一种通过逆动力学正则化进行端到端训练的潜在世界模型。这一单一的正则化方法同时解决了上述两个问题：它防止了表征坍缩，并诱导出与动作对齐的表征。通过鼓励潜在状态保留关于转移背后动作的信息，它使模型偏向环境中可控的自由度，同时抑制不可控的因素。

    arXiv:2606.20104v2 Announce Type: replace-cross  Abstract: Perception for action suggests that representations of the world should be shaped not by visual fidelity alone, but by their relevance for actions. At the same time, latent JEPA-style world models advocate learning compact predictive states from high-dimensional observations to facilitate the prediction of future states, but end-to-end training of these models is nontrivial because representations may collapse if our only goal is to construct a latent state that is easy to predict. We introduce a sensorimotor world model (SMWM): a latent world model trained end-to-end with inverse dynamics regularization. This single regularizer addresses both issues: it prevents representation collapse and induces action-aligned representations. By encouraging latent states to preserve information about the action underlying a transition, it biases the model toward the controllable degrees of freedom of the environment while suppressing uncont
    
[^415]: WallZero：通过策略分析掌握WallGo棋类游戏

    WallZero: Mastering the Game of WallGo with Strategic Analysis

    [https://arxiv.org/abs/2606.17847](https://arxiv.org/abs/2606.17847)

    本文提出基于AlphaZero的WallZero智能体，通过定制的动作与特征设计在WallGo游戏中击败职业围棋棋手，并利用其对游戏公平性和关键制胜策略进行了分析。

    

    WallGo是一款近期推出的策略棋盘游戏，因2025年Netflix节目《魔鬼的计划》而广为人知。尽管该游戏在较小的7x7棋盘上进行，但其棋子移动与墙体放置相结合的玩法产生了极高的博弈树复杂性和精妙的策略互动。尽管其人气日益增长，WallGo仍未得到充分研究。本文提出了WallZero，一个基于AlphaZero的双人WallGo智能体。我们引入了专门定制的动作与特征设计，显著提升了棋力表现。在评估中，WallZero击败了参与本研究的两名职业围棋棋手，平均每局获得1.98倍的领地优势。除了棋力之外，我们还利用WallZero评估了游戏的公平性，并识别出掌握WallGo的关键策略。有趣的是，我们的结果表明Netflix节目中使用的开局方式带来了更加均衡的对局。

    arXiv:2606.17847v2 Announce Type: replace  Abstract: WallGo is a recently introduced strategic board game popularized by the 2025 Netflix series The Devil's Plan. Although played on a small 7 x 7 board, its combination of stone movement and wall placement yields high game-tree complexity and intricate strategic interactions. Despite its growing popularity, WallGo remains underexplored. This paper presents WallZero, an AlphaZero-based agent for the two-player WallGo setting. We introduce tailored action and feature designs to improve playing performance significantly. In the evaluation, WallZero defeats two professional Go players who participated in this study, securing on average 1.98x more territory per game. Beyond its strength, we use WallZero to assess game fairness and identify key strategies for mastering WallGo. Interestingly, our results show that the opening used in the Netflix series yields a more balanced game. Our code is available at https://rlg.iis.sinica.edu.tw/papers/w
    
[^416]: 约束引导物理搜索中的相关性匹配

    Correlation Matching in Constraint-Guided Physical Search

    [https://arxiv.org/abs/2606.03554](https://arxiv.org/abs/2606.03554)

    该论文提出一个求解双臂老虎机问题的随机动力系统模型，揭示了物理约束（如逐坐标容量限制）如何决定奖励更新相关性与时间相关涨落对搜索性能的贡献，并推导出选择局部有利相关性的响应判据，证明严格守恒并非降低遗憾的必要条件。

    

    在什么物理约束条件下，相关性能够提升搜索性能？我们研究了一个用于求解双臂老虎机问题的随机动力系统，该系统包含具有相关性的奖励驱动更新和时间相关涨落。该模型使我们能够考察物理约束如何影响这两类相关性对搜索性能的贡献。在硬性的逐坐标容量限制下，在所有630个测试条件中，相对于相同提议差分更新尺度下的单侧更新，相关性更新均降低了累积遗憾。即使不存在时间相关性，仅通过奖励反馈的部分重新分配也能实现6--55%的遗憾降低，这表明严格的守恒并非必需。物理约束还会影响哪些时间相关性是有益的。我们推导出了一个用于选择局部有利相关性的响应判据，并证明了它对相关因素的依赖关系。

    arXiv:2606.03554v2 Announce Type: replace-cross  Abstract: Under what physical constraints can correlations improve search performance? We investigate a stochastic dynamical system for solving the two-armed bandit problem, with correlated reward-driven updates and temporally correlated fluctuations. The model allows us to examine how physical constraints affect the contribution of these two types of correlations to search performance. Under hard coordinatewise capacity limits, correlated updates reduce cumulative regret relative to one-sided updates at the same proposed differential update scale across all 630 tested conditions. Partial redistribution of reward feedback achieves a 6--55\% reduction in regret even without temporal correlations, demonstrating that strict conservation is not required. Physical constraints also affect which temporal correlations are beneficial. We derive a response criterion for selecting locally favorable correlations and demonstrate its dependence on the
    
[^417]: BenchEvolver：基于解法中心的演化合成前沿基准任务

    BenchEvolver: Frontier Task Synthesis via Solution-Centric Evolution

    [https://arxiv.org/abs/2606.01286](https://arxiv.org/abs/2606.01286)

    提出了以解法为中心的演化框架 BenchEvolver，通过演化参考解法自动将现有编程题目转化为更难、可验证的新基准任务，从而解决前沿大模型导致的基准饱和问题。

    

    arXiv:2606.01286v2 公告类型： replace-cross 摘要：前沿大语言模型的快速进展导致了基准测试的普遍饱和，使得现有数据集难以区分模型能力或提供有效的训练信号。例如，在 LiveCodeBench 上，前沿模型在简单题目上的 Pass@1 准确率超过 99%，在各难度级别上的平均准确率超过 90%。我们提出了 BenchEvolver，一个以解法为中心的演化框架，能够自动将现有编程问题转化为难度显著更高的变体。通过演化参考解法并将任务生成建立在可执行的语义之上，BenchEvolver 实现了多样化、高难度且可验证任务的可扩展构建。将该方法应用于 LiveCodeBench 和 SciCode 后，BenchEvolver 在保持任务有效性和参考解正确性的同时，生成了难度显著更高的任务。我们进一步构建了 LiveCodeBench-Plus 数据集。

    arXiv:2606.01286v2 Announce Type: replace-cross  Abstract: The rapid progress of frontier large language models has led to widespread benchmark saturation, limiting the ability of existing datasets to differentiate model capabilities or provide useful training signal. For instance, on LiveCodeBench, frontier models achieve over \(99\%\) Pass@1 on easy splits and exceed \(90\%\) on average across difficulty levels~\citep{jain2024livecodebench,gpt55,deepseekai2026deepseekv4}. We introduce BenchEvolver, a solution-centric evolutionary framework that automatically transforms existing coding problems into substantially harder variants. By evolving reference solutions and grounding task generation in executable semantics, BenchEvolver enables scalable construction of diverse, challenging, and verifiable tasks. Applied to LiveCodeBench and SciCode, BenchEvolver produces substantially harder tasks while preserving validity and reference correctness. We further curate \textsc{LiveCodeBench-Plus
    
[^418]: Picid：一个面向跨任务与跨领域可复现PHM的模块化评估基础设施

    Picid: A Modular Evaluation Infrastructure for Reproducible PHM Across Tasks and Domains

    [https://arxiv.org/abs/2605.28345](https://arxiv.org/abs/2605.28345)

    Picid是一个模块化评估基础设施，将PHM（故障预测与健康管理）的评估流程形式化为显式、可执行且可复现的协议，解决了跨任务和跨领域结果难以复现与比较的问题，并通过统一接口支持故障检测、诊断与预测任务。

    

    arXiv:2605.28345v2 公告类型：替换 摘要：故障预测与健康管理（PHM）领域的进展受到跨任务、数据集和应用领域缺乏标准化、可复用评估实践的阻碍。已发表的结果往往难以复现和比较，因为关键协议选择，例如数据划分、预处理、标签对齐、时间窗口化以及评估指标，通常是隐式的或以临时方式实现的。我们提出了Picid，这是一个模块化的评估基础设施，它将PHM评估流程形式化为显式的、可执行的、可复现的协议。通过定义良好的抽象，Picid在确保数据集构建具有确定性且无数据泄漏的同时，保持了在多样化PHM场景中的灵活性。该框架通过统一接口支持故障检测、故障诊断和故障预测任务，并可在不违反协议不变量的情况下扩展到新的数据集和模型类别。通过标准化数据契约和评估协议，……

    arXiv:2605.28345v2 Announce Type: replace  Abstract: Progress in Prognostics and Health Management (PHM) is hindered by the lack of standardized and reusable evaluation practices across tasks, datasets, and application domains. Reported results are often difficult to reproduce and compare, as key protocol choices, such as data splits, preprocessing, label alignment, temporal windowing, and metrics, are often implicit or implemented ad hoc. We introduce \picid, a modular evaluation infrastructure that formalizes the PHM evaluation pipeline as an explicit, executable, and reproducible protocol. Through well-defined abstractions, \picid enforces deterministic, leakage-safe dataset construction while remaining flexible across diverse PHM settings. The framework supports fault detection, diagnostics, and prognostics through a unified interface and can be extended to new datasets and model classes without violating protocol invariants. \textcolor{black}{By standardizing data contracts and ev
    
[^419]: 推理时的上下文稀疏性：幻象还是机遇？

    Inference Time Context Sparsity: Illusion or Opportunity?

    [https://arxiv.org/abs/2605.24168](https://arxiv.org/abs/2605.24168)

    该论文提出大语言模型推理中注意力的计算与内存瓶颈是人为且不必要的约束，主张未来应采用沿上下文维度的极端但有原则的稀疏性，并以理论和实证证据论证密集注意力本质上是有损的。

    

    稀疏性长期以来一直是大语言模型效率领域的核心主题，但它在上下文处理中的作用仍未得到解决。随着大语言模型的工作负载转向更长的上下文和智能体式交互，注意力机制的计算与内存瓶颈变得日益关键，这也引出了一个疑问：这些约束是否是根本性的。我们的立场是，这些约束是人为的且不必要的，大语言模型推理的未来在于沿上下文维度的极端但有原则的稀疏性。这一立场得到了多项实证和理论证据的支持。首先，我们认为坚持密集注意力是不合理的，因为在长上下文中，查询实际上会将 O(N) 的注意力信息投影到维度为 d << N 的隐藏空间中，使这一过程本质上有损。其次，我们对大语言模型中的稀疏性进行了广泛研究，涵盖五个模型系列的 20 个模型，变化上下文长度……

    arXiv:2605.24168v2 Announce Type: replace  Abstract: Sparsity has long been a central theme in LLM efficiency, but its role in context processing remains unresolved. As LLM workloads shift toward longer contexts and agentic interactions, the compute and memory bottlenecks of attention become increasingly critical, raising the question of whether these constraints are fundamental. Our position is that these constraints are artificial and unnecessary, and that the future of LLM inference lies in extreme but principled sparsity along the context dimension. This position is supported by several strands of empirical and theoretical evidence. First, we find the insistence on dense attention unreasonable, since in a long context a query effectively projects O(N) attention information into a hidden space of dimension d << N, making the process inherently lossy. Second, we perform an extensive study of sparsity in LLMs spanning 20 models across five model families, varying context lengths, and 
    
[^420]: 平衡关系泛化与记忆的数学理论

    A mathematical theory of balancing relational generalization and memorization

    [https://arxiv.org/abs/2605.22972](https://arxiv.org/abs/2605.22972)

    该论文引入了“带例外的传递推理”这一新任务范式，并通过解析刻画核岭回归模型的行为，建立了关于学习系统如何在关系泛化与例外记忆之间取得平衡的数学理论。

    

    人类、动物以及现代机器学习模型都展现出令人印象深刻的能力，能够学习复杂行为并将这些行为泛化到未见过的情境中。这种能力要求我们学习能够支持此类泛化的规则和规律。与此同时，在大多数复杂环境中，任何规则都会存在例外。学习系统如何在学习一般规律与记忆例外之间取得平衡？我们认为，缺乏合适的任务范式阻碍了对这一重要能力的研究。为了填补这一空白，我们引入了一个新颖的任务——带例外的传递推理，该任务能够同时测试关系泛化能力以及对关系规则例外的记忆能力。随后，我们对一个简单且理论易于处理的神经网络学习模型（核岭回归）在广泛的表示和任务参数范围内进行了分析性的行为刻画。我们发现这些模型……

    arXiv:2605.22972v2 Announce Type: replace-cross  Abstract: Humans, animals, and modern machine learning models exhibit impressive abilities to learn complex behaviors and generalize these behaviors to unseen situations. This ability requires us to learn rules and regularities that allow for such generalizations. At the same time, in most complex environments, any rule will have its exceptions. How do learning systems balance between learning general regularities and memorizing exceptions? We argue that a lack of task paradigms has hindered the study of this essential ability. To address this gap, we introduce a novel task, transitive inference with exceptions, that tests for relational generalization and memorization of an exception to the relational rule. We then analytically characterize the behavior of a simple, theoretically tractable model of neural network learning (kernel ridge regression) across a broad family of representations and task parameters. We find that these models ca
    
[^421]: CR4T：基于重写的青少年大语言模型安全防护机制

    CR4T: Rewrite-Based Guardrails for Adolescent LLM Safety

    [https://arxiv.org/abs/2605.21609](https://arxiv.org/abs/2605.21609)

    提出了CR4T——一个与模型无关的生成后批判-重写框架，通过发展心理学导向的领域条件化重构，在保持对话连续性的前提下将青少年场景下LLM问题响应比例从21.33%降至11.55%，超越了单纯拒绝式的安全审核。

    

    大语言模型（LLM）日益成为青少年获取信息、寻求建议以及进行情感敏感交互的中介。然而，现有的安全机制往往侧重于有害内容的抑制和以拒绝为导向的审核，对于契合青少年发展需求的建设性引导支持有限。我们将面向青少年的大语言模型安全防护界定为一个选择性响应干预问题，需要在风险缓解、适当的安全边界与对话连续性之间取得平衡。我们提出了面向青少年的批判与修订框架（CR4T），这是一个与具体模型无关的生成后处理框架，它将响应层面的干预触发与基于青少年发展心理学的、领域条件化的重构相结合。在四个指令微调的大语言模型和2,372个模型-提示实例上，有针对性的CR4T将检测器定义的问题响应比例从21.33%降至11.55%，成功挽回了506个最初被标记输出中的232个（45.8%）。

    arXiv:2605.21609v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) increasingly mediate information seeking, advice, and emotionally sensitive interactions for adolescents. Yet existing safety mechanisms often emphasize harmful-content suppression and refusal-oriented moderation, offering limited support for constructive guidance tailored to adolescent developmental needs. We frame adolescent-facing LLM safeguarding as a selective response intervention problem that balances risk mitigation, appropriate safety boundaries, and conversational continuity. We propose Critique-and-Revise-for-Teenagers (CR4T), a model-agnostic post-generation framework that combines response-level intervention triggering with developmentally informed, domain-conditioned reconstruction. Across four instruction-tuned LLMs and 2,372 model-prompt instances, targeted CR4T reduced detector-defined problematic responses from 21.33% to 11.55%, recovering 232 of 506 initially flagged outputs (45.8
    
[^422]: NOVA：递归式AI驱动知识发现的基本极限与动力学

    NOVA: Fundamental Limits and Dynamics of Recursive AI-Driven Knowledge Discovery

    [https://arxiv.org/abs/2605.15219](https://arxiv.org/abs/2605.15219)

    该论文提出NOVA数学框架，将递归式AI知识发现的“生成-验证-积累-再训练”循环建模为知识空间上的自适应采样，揭示了遗忘、探索丧失和污染等失败模式，并证明将再训练锚定于持久的基础分布可防止无界失真并保持持续接触有效产物。

    

    AI系统能通过递归发现将知识扩展到多远？是什么限制了这一过程？其代价又是什么？我们提出了NOVA，一个用于递归式AI驱动知识发现的数学框架，它将“生成、验证、积累、再训练”循环建模为知识空间上的自适应采样。我们给出了积累的真实知识覆盖有限知识域的充分条件，并展示了失败如何通过遗忘、探索的丧失、对有效产物的拒绝或污染而产生。随后，我们研究了一个分布层面的模型，其中被接受的产物会塑造下一个生成器，并识别出一种递归反馈相变。未锚定的反馈可能将生成过程锁定在早期发现上，并以正概率导致某个可达的有效产物永远不被发现。而将再训练锚定于一个持久的基础分布可以防止无界失真，并保持对有效产物的持续接触。（摘要原文在此处截断）

    arXiv:2605.15219v4 Announce Type: replace  Abstract: How far can AI systems expand knowledge through recursive discovery, what limits this process, and at what cost? We introduce NOVA, a mathematical framework for recursive AI-driven knowledge discovery that models the ``generate, verify, accumulate, retrain'' loop as adaptive sampling over a knowledge space. We give sufficient conditions for accumulated genuine knowledge to cover a finite knowledge domain and show how failures can arise through forgetting, loss of exploration, rejection of valid artifacts, or contamination. We then study a distribution-level model in which accepted artifacts shape the next generator and identify a recursive-feedback transition. Unanchored feedback can lock generation onto early discoveries and leave a reachable valid artifact undiscovered with positive probability. Anchoring retraining to a persistent base distribution prevents unbounded distortion and preserves continued exposure. Continued exposure 
    
[^423]: 通过多层次标注者建模提升评估的可复现性

    Improving Reproducibility in Evaluation through Multi-Level Annotator Modeling

    [https://arxiv.org/abs/2605.13801](https://arxiv.org/abs/2605.13801)

    该论文提出了一种多层次自助法建模标注者行为的方法，以应对AI评估中因人类评分者偏见与主观差异导致的可复现性危机。

    

    随着生成式AI模型（如大语言模型）变得越来越普及，确保其安全性、鲁棒性和整体可信度至关重要。然而，AI目前正面临一场由不可靠的评估和不可重复的实验结果所导致的可复现性危机。虽然人类评分者常被用于评估模型的效用和安全性，但他们在标注中引入了分歧性偏见和主观意见。克服这种差异极具挑战性，因为目前几乎没有数据可以用来研究随着标注者池的扩大，实验可重复性实际上如何提升。标准的评估实践通常依赖于每个条目少量的标注（通常为3到5个），并且缺乏对跨条目的个体差异进行建模所需的持久评分者标识符。在这项工作中，我们引入了一种多层次自助法方法来真实地建模标注者行为。

    arXiv:2605.13801v3 Announce Type: replace-cross  Abstract: As generative AI models, such as large language models (LLMs), become more pervasive, ensuring their safety, robustness, and overall trustworthiness is paramount. However, AI is currently facing a reproducibility crisis driven by unreliable evaluations and unrepeatable experimental results. While human raters are often used to assess models for utility and safety, they introduce divergent biases and subjective opinions into their annotations. Overcoming this variance is exceptionally challenging because very little data exists to study how experimental repeatability actually improves as the annotator pool grows. Standard evaluation practices typically rely on a small number of annotations per item (often 3 to 5) and lack the persistent rater identifiers necessary to model individual variance across items. In this work, we introduce a multi-level bootstrapping approach to model annotator behavior realistically. Leveraging datase
    
[^424]: 双时钟与创新窗口：生成模型何时以及如何学习规则

    The two clocks and the innovation window: When and how generative models learn rules

    [https://arxiv.org/abs/2605.10019](https://arxiv.org/abs/2605.10019)

    该论文揭示生成模型训练中存在两个时间尺度——“规则有效时钟”与“记忆化时钟”，并定义了两者的“创新窗口”：模型只有在该窗口内才能学到真正的规则而非记忆训练数据，且这两个时钟分别受规则复杂度、模型容量和数据规模的不同规律支配。

    

    在有限数据上训练的生成模型面临一个根本性矛盾：其分数匹配或下一词预测目标会收敛于经验训练分布，而非我们真正想学习的总体分布。利用规则有效的合成任务，我们在两个训练时间尺度上追踪这一矛盾：$\tau_{\mathrm{rule}}$，即生成结果首次变得规则有效的步骤；以及 $\tau_{\mathrm{mem}}$，即模型开始复现训练样本的步骤。我们以奇偶校验任务为核心，并扩展到其他二值规则与组合谜题，刻画了这两个时钟如何依赖于学习设置的关键方面。具体而言，我们证明 $\tau_{\mathrm{rule}}$ 随规则复杂度的增加而增大，随模型容量的增大而减小；而 $\tau_{\mathrm{mem}}$ 对规则近似不变，且几乎与数据集规模 $N$ 呈线性关系。我们将创新窗口定义为区间 $[\tau_{\mathrm{rule}}$（原文摘要在此处截断）

    arXiv:2605.10019v2 Announce Type: replace-cross  Abstract: Generative models trained on finite data face a fundamental tension: their score-matching or next-token objective converges to the empirical training distribution rather than the population distribution we seek to learn. Using rule-valid synthetic tasks, we trace this tension across two training timescales: $\tau_{\mathrm{rule}}$, the step at which generations first become rule-valid, and $\tau_{\mathrm{mem}}$, the step at which models begin reproducing training samples. Focusing on parity and extending to other binary rules and combinatorial puzzles, we characterize how these two clocks depend on key aspects of the learning setup. Specifically, we show that $\tau_{\mathrm{rule}}$ increases with rule complexity and decreases with model capacity, while $\tau_{\mathrm{mem}}$ is approximately invariant to the rule and scales nearly linearly with dataset size $N$. We define the innovation window as the interval $[\tau_{\mathrm{rule
    
[^425]: VQ-SAD：用于分子生成的向量量化结构感知扩散模型

    VQ-SAD: Vector Quantized Structure Aware Diffusion For Molecule Generation

    [https://arxiv.org/abs/2605.00354](https://arxiv.org/abs/2605.00354)

    提出VQ-SAD方法，通过冻结的VQ-VAE将原子和键编码量化为潜在变量并在潜在空间中执行扩散，同时结合结构信息实现可学习的节点和边噪声调度，用于更紧凑、更具结构感知能力的分子生成。

    

    许多基于扩散模型的分子生成方法直接在原始分子数据上进行操作，而不是在更紧凑的潜在空间中应用扩散过程。为了解决这一问题，我们利用向量量化在潜在空间中对扩散进行建模；这些量化的原子和边编码在更低维的投影空间中产生了更紧凑的表示。基于扩散的分子生成方法的另一个局限性在于节点和边噪声调度中缺乏系统性的结构建模。为了同时克服这两个挑战，我们将原子和化学键编码视为通过VQ-VAE学习到的潜在变量，并在所得的潜在空间中执行扩散。我们提出了VQ-SAD，该方法首先训练一个VQ-VAE并将其冻结，然后利用其原子和键码本作为下游扩散过程的分词器。随后，VQ-SAD将量化的潜在变量与结构信息相结合，在一个具有可学习节点和边噪声调度的扩散模型中……

    arXiv:2605.00354v2 Announce Type: replace-cross  Abstract: Many diffusion-based molecule generation methods operate directly on raw molecular data rather than applying diffusion in a more compact latent space. To address this, we model diffusion in latent space using vector quantization; these quantized atom and edge codes yield a more compact representation in a lower-dimensional projected space. Another limitation of diffusion-based molecule generation is the lack of systematic structural modeling in node and edge noise schedules. To overcome both challenges, we treat atom and bond codes as latent variables learned via a VQ-VAE and perform diffusion in the resulting latent space. We introduce VQ-SAD, which first trains a VQ-VAE, keeps it frozen, and uses its atom and bond codebooks as tokenizers for the downstream diffusion process. VQ-SAD then combines quantized latent variables with structural information in learnable node and edge noise schedules within a diffusion model that has 
    
[^426]: LACE：用于跨线程探索的格状注意力机制

    LACE: Lattice Attention for Cross-thread Exploration

    [https://arxiv.org/abs/2604.15529](https://arxiv.org/abs/2604.15529)

    LACE 框架通过跨线程注意力机制让并行推理路径在推理过程中共享中间见解并相互纠错，将推理准确率提升了超过 7 个百分点。

    

    arXiv:2604.15529v4 公告类型：替换 摘要：当前的大型语言模型是孤立地进行推理的。尽管并行采样多条推理路径很常见，但这些轨迹之间并不相互作用，并且常常以相同冗余的方式失败。我们提出了 LACE，一个将推理从独立试验的集合转变为协调的并行过程的框架。通过改造模型架构以实现跨线程注意力，LACE 使得并发的推理路径能够在推理过程中共享中间见解并相互纠正。一个核心挑战是缺乏能体现这种协作行为的自然训练数据。我们通过一个合成数据管线来弥补这一空白，该管线显式地教会模型跨线程进行通信和纠错。实验表明，这种统一探索方式大幅优于标准并行搜索，将推理准确率提升了 7 个百分点以上。我们的结果表明，大型语言模型…

    arXiv:2604.15529v4 Announce Type: replace  Abstract: Current large language models reason in isolation. Although it is common to sample multiple reasoning paths in parallel, these trajectories do not interact, and often fail in the same redundant ways. We introduce LACE, a framework that transforms reasoning from a collection of independent trials into a coordinated, parallel process. By repurposing the model architecture to enable cross-thread attention, LACE allows concurrent reasoning paths to share intermediate insights and correct one another during inference. A central challenge is the absence of natural training data that exhibits such collaborative behavior. We address this gap with a synthetic data pipeline that explicitly teaches models to communicate and error-correct across threads. Experiments show that this unified exploration substantially outperforms standard parallel search, improving reasoning accuracy by over 7 points. Our results suggest that large language models c
    
[^427]: 超越重要性采样：拒绝策略优化

    Beyond Importance Sampling: Rejection Policy Optimization

    [https://arxiv.org/abs/2604.14895](https://arxiv.org/abs/2604.14895)

    提出拒绝策略优化（RPO），用有界可微的sigmoid接受门控替代重要性比率加权，通过其诱导的有效梯度权重 $w(r)=r\,g'(r)$ 平滑抑制极端比率样本的梯度贡献，从而在理论上保证梯度偏差有限且梯度估计二阶矩有界。

    

    在多个epoch上复用每批rollout的策略优化器，通常用重要性比率 $r_\theta=\pi_\theta/\pi_\text{old}$ 或其截断版本对每个样本加权。我们研究了一种替代方案——拒绝策略优化（RPO），其代理目标用有界、可微的接受门控 $g(r_\theta)\in[0,1]$ 取代了 $r_\theta$。真正起作用的量并非门控本身，而是它诱导出的有效梯度权重 $w(r)=r\,g'(r)$：对于全文所采用的sigmoid门控，当 $r\to\infty$ 时 $g\to1$ 而 $w\to0$，因此极端比率样本的梯度贡献被平滑地抑制。在代理目标层面，我们证明RPO梯度与重要性加权代理梯度之间的偏差在重尾比率下保持有界；只要 $w$ 有界，其单样本梯度估计器的二阶矩就有界；并且最大状态KL信任区域……（摘要在此处截断）

    arXiv:2604.14895v2 Announce Type: replace-cross  Abstract: Policy optimizers that reuse each batch of rollouts for several epochs weight every sample by the importance ratio $r_\theta=\pi_\theta/\pi_\text{old}$ or by a clipped version of it. We study an alternative, \textbf{Rejection Policy Optimization (RPO)}, whose surrogate replaces $r_\theta$ with a bounded, differentiable \emph{acceptance gate} $g(r_\theta)\in[0,1]$. The operative quantity is not the gate itself but the effective gradient weight $w(r)=r\,g'(r)$ that it induces: for the sigmoid gate used throughout, $g\to1$ while $w\to0$ as $r\to\infty$, so the gradient contribution of extreme-ratio samples is smoothly suppressed. At the level of the surrogate, we show that the RPO gradient deviates from the importance-weighted surrogate gradient by an amount that stays finite under heavy-tailed ratios, that its single-sample gradient estimator has a bounded second moment whenever $w$ is bounded, and that a max-state KL trust regio
    
[^428]: HintMR：激发小语言模型更强数学推理能力的方法

    HintMR: Eliciting Stronger Mathematical Reasoning in Small Language Models

    [https://arxiv.org/abs/2604.12229](https://arxiv.org/abs/2604.12229)

    该论文提出了提示辅助推理框架HintMR，通过在每个推理步骤提供上下文感知的局部提示（而非完整答案）来引导小语言模型进行数学推理，并进一步提出基于token级香农熵不确定性估计的自适应版本AdaHintMR，按需调用提示以提升效率。

    

    小语言模型（SLM）在处理复杂数学推理时常常表现不佳，早期出现的错误可能在漫长的推理过程中不断累积放大。我们提出了HintMR，这是一种提示辅助推理框架，通过在多步骤问题求解过程中提供局部化指导，来激发小语言模型更强的推理能力。在每个推理步骤中，由一个独立的语言模型根据问题本身和求解器已累积的推理历史，生成上下文感知的提示。这些提示并不直接揭示完整答案，而是帮助小语言模型在自主构建解决方案的过程中保持在有效的推理轨迹上。我们进一步提出了自适应HintMR（AdaHintMR），这是一种高效变体，只在可能需要额外指导时才选择性地调用提示生成器。AdaHintMR利用token级的香农熵来估计步骤级的不确定性，仅当不确定性超过预设阈值时才请求新的提示，从而使小语言模型能够……

    arXiv:2604.12229v2 Announce Type: replace  Abstract: Small language models (SLMs) often struggle with complex mathematical reasoning, where early errors can compound over long reasoning trajectories. We introduce HintMR, a hint-assisted reasoning framework that elicits stronger reasoning in SLMs by providing localized guidance throughout multi-step problem solving. At each reasoning step, a separate language model generates a context-aware hint conditioned on the problem and the solver's accumulated reasoning history. Rather than revealing the full solution, these hints help the SLM stay on a productive reasoning trajectory while constructing its own solution. We further introduce Adaptive HintMR (AdaHintMR), an efficient variant that selectively invokes the hinter when additional guidance is likely to be useful. AdaHintMR estimates step-level uncertainty using token-level Shannon entropy and requests a new hint only when uncertainty exceeds a predefined threshold, allowing the SLM to 
    
[^429]: 超越静态沙箱：面向自主AI代理的学习式能力治理

    Beyond Static Sandboxing: Learned Capability Governance for Autonomous AI Agents

    [https://arxiv.org/abs/2604.11839](https://arxiv.org/abs/2604.11839)

    本文提出Aethelgard四层自适应治理框架，通过学习式策略为自主AI代理强制执行最小权限原则，解决了代理默认被授予15倍冗余工具能力的能力过度配置问题。

    

    基于OpenClaw等开源运行时构建的自主AI代理，默认情况下会向每个会话暴露所有可用工具，而不考虑任务的实际需求。一个摘要生成任务会获得与代码部署任务完全相同的shell执行、子代理生成和凭证访问能力，这种高达15倍的过度配置比例被称为“能力过度配置问题”。现有的防御措施，包括NemoClaw容器沙箱和Cisco DefenseClaw技能扫描器，虽然解决了隔离控制和威胁检测问题，但并未学习每种任务类型所需的最小可行能力集。我们提出了Aethelgard，一个四层自适应治理框架，通过学习到的策略为AI代理强制执行最小权限原则。第1层能力治理器动态限定代理在每个会话中可感知的工具范围；第3层安全路由器在工具调用执行前，使用基于规则与微调分类器相结合的混合方法进行拦截。

    arXiv:2604.11839v3 Announce Type: replace-cross  Abstract: Autonomous AI agents built on open-source runtimes such as OpenClaw expose every available tool to every session by default, regardless of the task. A summarization task receives the same shell execution, subagent spawning, and credential access capabilities as a code deployment task, a 15x overprovision ratio that we call the capability overprovisioning problem. Existing defenses, including the NemoClaw container sandbox and the Cisco DefenseClaw skill scanner, address containment and threat detection but do not learn the minimum viable capability set for each task type.   We present Aethelgard, a four layer adaptive governance framework that enforces least privilege for AI agents through a learned policy. Layer 1, the Capability Governor, dynamically scopes which tools the agent is aware of in each session. Layer 3, the Safety Router, intercepts tool calls before execution using a hybrid rule based and fine tuned classifier. 
    
[^430]: 基于虚拟节点的扩散-对比图神经网络用于无监测地区的风速临近预报

    A Diffusion-Contrastive Graph Neural Network with Virtual Nodes for Wind Nowcasting in Unmonitored Locations

    [https://arxiv.org/abs/2604.10328](https://arxiv.org/abs/2604.10328)

    该论文在扩散-对比图神经网络中引入“虚拟节点”，构建深度自监督框架，无需部署新传感器即可实现对无观测站地区的风速临近预报，并在荷兰数据上显著降低了预报误差。

    

    准确的天气临近预报仍然是大氣科学的核心挑战之一，对气候韧性、能源安全和灾害防御具有重要意义。由于不可能在所有地方都部署观测站，一些地区缺乏密集的观测网络，导致这些没有本地站点观测的区域的短期风速预测不可靠。本文提出了一种深度图自监督框架，无需部署新传感器即可将临近预报能力扩展到此类无监测地区。我们的方法在基于扩散和对比学习的图神经网络中引入“虚拟节点”，使模型能够学习没有直接测量数据地点的风况（即风速、风向和阵风）。利用覆盖荷兰的高时间分辨率气象站数据，我们证明该方法降低了风速临近预报的平均绝对误差（MAE）……

    arXiv:2604.10328v2 Announce Type: replace-cross  Abstract: Accurate weather nowcasting remains one of the central challenges in atmospheric science, with critical implications for climate resilience, energy security, and disaster preparedness. Since it is not feasible to deploy observation stations everywhere, some regions lack dense observational networks, resulting in unreliable short-term wind predictions across those locations without local station observations. Here we present a deep graph self-supervised framework that extends nowcasting capability into such unmonitored locations without requiring new sensors. Our approach introduces "virtual nodes" into a diffusion and contrastive-based graph neural network, enabling the model to learn wind condition (i.e., speed, direction and gusts) in places with no direct measurements. Using high-temporal resolution weather station data across the Netherlands, we demonstrate that this approach reduces nowcast mean absolute error (MAE) of win
    
[^431]: Gym-Anything：将任意软件转化为智能体环境

    Gym-Anything: Turn Any Software into an Agent Environment

    [https://arxiv.org/abs/2604.06126](https://arxiv.org/abs/2604.06126)

    Gym-Anything 提出多智能体框架，通过编码智能体自动配置软件并生成安装证据、审计智能体依据质量清单独立验证，从而将任意软件自动转化为计算机使用智能体的交互环境，并已应用于覆盖广泛职业的 200 个软件应用。

    

    计算机使用智能体有望协助广泛的数字经济活动。然而，当前的研究大多局限于少量软件上的短时程任务。一个关键原因是，为复杂软件创建环境需要耗费大量的时间和人力，因而难以规模化。为解决这一问题，我们提出了 Gym-Anything，一个能够将任意软件转换为交互式计算机使用环境的框架。我们将环境创建本身构建为一个多智能体任务：一个编码智能体负责编写安装脚本、下载真实世界数据并配置软件，同时生成安装正确的（视觉）证据；随后，一个独立的审计智能体依据质量检查清单对环境安装证据进行验证。基于以美国 GDP 数据为依据的经济价值职业分类体系，我们将该流程应用于 200 个具有广泛职业覆盖面的软件应用程序。

    arXiv:2604.06126v2 Announce Type: replace-cross  Abstract: Computer-use agents hold the promise of assisting in a wide range of digital economic activities. However, current research has largely focused on short-horizon tasks over a limited set of software. A key reason is that creating environments for complex software requires significant time and human effort, and therefore does not scale. To address this, we introduce Gym-Anything, a framework for converting any software into an interactive computer-use environment. We frame environment creation itself as a multi-agent task: a coding agent writes setup scripts, downloads real-world data, and configures the software, while producing (visual) evidence of correct setup. An independent audit agent then verifies evidence for environment setup against a quality checklist. Using a taxonomy of economically valuable occupations grounded in U.S. GDP data, we apply this pipeline to 200 software applications with broad occupational coverage. T
    
[^432]: BAAI心脏智能体：一种基于心脏磁共振成像进行心血管疾病自动推理与诊断的智能多模态智能体

    BAAI Cardiac Agent: An intelligent multimodal agent for automated reasoning and diagnosis of cardiovascular diseases from cardiac magnetic resonance imaging

    [https://arxiv.org/abs/2604.04078](https://arxiv.org/abs/2604.04078)

    该研究开发了BAAI心脏智能体，通过结合序列特异性专家模型、指南验证与自适应图像审查，实现了从心脏磁共振成像自动推理和诊断心血管疾病，在多中心评估中展现出优异的筛查性能（内部AUC达0.938-0.980）和射血分数测量准确性，且其生成的自适应报告获得不同资历放射科医生的广泛偏好。

    

    心脏磁共振（CMR）的解读需要整合来自多个序列的信息。我们开发了BAAI心脏智能体，将序列特异性专家模型与指南验证及自适应图像审查相结合。回顾性评估纳入了来自四家医院的2,789名患者，涵盖七种诊断类别以及2,984项检查中的16,843个检查-序列组合。疾病筛查在内部验证中获得了0.938-0.980的类别特异性受试者工作特征曲线下面积（AUC），外部验证为0.804-0.918。对于左心室射血分数，平均绝对误差和均方根误差分别为6.75和8.79个百分点（皮尔逊相关系数r = 0.904）。在204对配对检查中，六名放射科医生（两名初级、两名中级和两名高级）在各个经验组中均有52.5%-74.0%的检查更偏好自适应报告而非固定流程报告。中位数估计……（原文摘要此处截断）

    arXiv:2604.04078v2 Announce Type: replace-cross  Abstract: Cardiac magnetic resonance (CMR) interpretation integrates information across multiple sequences. We developed the BAAI Cardiac Agent combining sequence-specific expert models with guideline verification and adaptive image review. Retrospective evaluation included 2,789 patients from four hospitals, covering seven diagnostic categories and 16,843 examination-sequence combinations across 2,984 examinations. Disease screening yielded class-specific areas under the receiver operating characteristic curve (AUCs) of 0.938-0.980 internally and 0.804-0.918 externally. For left ventricular ejection fraction, mean absolute and root mean squared errors were 6.75 and 8.79 percentage points, respectively (Pearson r = 0.904). Across 204 paired examinations, six radiologists (two junior, two mid-career and two senior) preferred adaptive reports over fixed-pipeline reports in 52.5-74.0% of examinations across experience groups. Median estimat
    
[^433]: RDFace：面向极端数据稀缺与表型感知合成生成的罕见病面部图像分析基准数据集

    RDFace: A Benchmark Dataset for Rare Disease Facial Image Analysis under Extreme Data Scarcity and Phenotype-Aware Synthetic Generation

    [https://arxiv.org/abs/2604.03454](https://arxiv.org/abs/2604.03454)

    RDFace是一个包含456张儿童面部图像、涵盖103种罕见遗传病的伦理合规基准数据集，旨在极端数据稀缺条件下推动数据高效的罕见病诊断AI模型开发与评估，并结合DreamBooth和FastGAN探索表型感知的合成数据增强。

    

    罕见病在儿童身上常常表现为独特的面部表型，可为临床医生和AI辅助筛查系统提供宝贵的诊断线索。然而，该领域的进展严重受限于经过整理、符合伦理规范来源的面部数据的稀缺，以及不同疾病之间表型的高度相似性。为应对这些挑战，我们推出了RDFace，这是一个精心整理的基准数据集，包含456张儿童面部图像，涵盖103种罕见遗传病（平均每种疾病4.4个样本）。每张经过伦理验证的图像均配有标准化的元数据。RDFace支持在真实世界低数据约束下开发和评估数据高效的罕见病诊断AI模型。我们采用交叉验证对多个预训练视觉骨干网络进行了基准测试，并探索了利用DreamBooth和FastGAN进行合成数据增强。生成的图像通过面部关键点相似度进行筛选……（摘要原文在此处截断）

    arXiv:2604.03454v2 Announce Type: replace-cross  Abstract: Rare diseases often manifest with distinctive facial phenotypes in children, offering valuable diagnostic cues for clinicians and AI-assisted screening systems. However, progress in this field is severely limited by the scarcity of curated, ethically sourced facial data and the high similarity among phenotypes across different conditions. To address these challenges, we introduce RDFace, a curated benchmark dataset comprising 456 pediatric facial images spanning 103 rare genetic conditions (average 4.4 samples per condition). Each ethically verified image is paired with standardized metadata. RDFace enables the development and evaluation of data-efficient AI models for rare disease diagnosis under real-world low-data constraints. We benchmark multiple pretrained vision backbones using cross-validation and explore synthetic augmentation with DreamBooth and FastGAN. Generated images are filtered via facial landmark similarity to 
    
[^434]: V-Reflection：将多模态大语言模型从被动观察者转变为主动探询者

    V-Reflection: Transforming MLLMs from Passive Observers to Active Interrogators

    [https://arxiv.org/abs/2604.03307](https://arxiv.org/abs/2604.03307)

    提出V-Reflection“先思考后观察”视觉反思框架，将隐藏状态作为动态探针主动查询视觉特征空间，使多模态大语言模型从被动观察者转变为主动探询者，从而解决其过度依赖语言先验、视觉感知低保真的细粒度任务局限。

    

    尽管多模态大语言模型（MLLMs）在许多领域表现出色，但在细粒度任务中面临固有的感知局限。这一局限源于将视觉编码器模块化地插入预训练大语言模型的做法，这种做法将视觉输入视为静态背景而非主动的合作伙伴。因此，模型过度依赖语言先验，经常基于低保真度的视觉概览来推测答案。为克服这一问题，我们提出了V-Reflection，这是一种“先思考后观察”（think-then-look）的视觉反思框架，将MLLMs从被动观察者转变为主动探询者。在该框架中，演化的隐藏状态作为动态探针，主动查询视觉特征空间，用任务关键证据为每个推理步骤提供依据。我们的方法采用两阶段蒸馏策略：框引导压缩模块（Box-Guided Compression Module, BCM）首先通过显式空间监督建立稳定的像素到潜在表征目标……

    arXiv:2604.03307v3 Announce Type: replace-cross  Abstract: While Multimodal Large Language Models (MLLMs) excel in many areas, they face inherent perceptual limitations in fine-grained tasks. This limitation stems from the modular insertion of vision encoders into pre-trained LLMs, which treat visual input as a static background rather than an active partner. Consequently, the model relies excessively on language priors, frequently speculating answers based on low-fidelity visual overviews. To overcome this, we introduce V-Reflection, a "think-then-look" visual reflection framework that transforms MLLMs from passive observers into active interrogators. Within this framework, evolving hidden states function as dynamic probes to actively query the visual feature space, grounding each reasoning step with task-critical evidence. Our approach utilizes a two-stage distillation strategy: the Box-Guided Compression Module (BCM) first establishes stable pixel-to-latent targets via explicit spat
    
[^435]: 压缩即一切：数学的建模

    Compression is all you need: Modeling Mathematics

    [https://arxiv.org/abs/2603.20396](https://arxiv.org/abs/2603.20396)

    该论文提出用幺半群与宏压缩来刻画人类数学的本质——人类数学区别于形式数学的关键在于其可通过层次嵌套的定义和定理实现指数级压缩，并在 Lean 4 的 Mathlib 库上对这一压缩模型进行了实证检验。

    

    人类数学（HM），即人类发现并珍视的数学，是形式数学（FM，即所有有效推论的总和）的一个极其微小的子集。我们认为，人类数学的独特之处在于其可通过层次嵌套的定义和定理实现压缩。我们用幺半群来建模这种压缩：一个推论是一串原始符号，一个定义或定理则是一个命名的子串，即一个宏，其使用可以缩短字符串。在自由阿贝尔幺半群 $A_n$ 中，稀疏的宏集合能够对每个元素实现指数级压缩；而在自由幺半群 $F_n$ 中，除非宏的数量呈指数级增长，否则宏几乎无法带来压缩。我们在 Mathlib 上检验了这些模型，Mathlib 是一个大型 Lean 4 形式化数学库，我们将其视为人类数学的代表。每个元素具有深度（定义嵌套的层数）、展开前长度（其定义中的词元数）和展开后长度（完全展开所有引用后的原始符号数）。

    arXiv:2603.20396v2 Announce Type: replace  Abstract: Human mathematics (HM), the mathematics humans discover and value, is a vanishingly small subset of formal mathematics (FM), the totality of all valid deductions. We argue that HM is distinguished by its compressibility through hierarchically nested definitions and theorems. We model this compression with monoids. A deduction is a string of primitive symbols. A definition or theorem is a named substring, a macro, whose use shortens the string. In the free abelian monoid $A_n$, a sparse set of macros compresses every element exponentially, while in the free monoid $F_n$, macros compress little unless there are exponentially many of them. We test these models on Mathlib, a large Lean 4 library of formalized mathematics that we take as a proxy for HM. Each element has a depth (layers of definitional nesting), a wrapped length (tokens in its definition), and an unwrapped length (primitive symbols after fully expanding all references). We
    
[^436]: 潜在推理方法在弱监督与强监督下的表现如何？

    How Do Latent Reasoning Methods Perform Under Weak and Strong Supervision?

    [https://arxiv.org/abs/2602.22441](https://arxiv.org/abs/2602.22441)

    本文对潜在推理方法进行了全面分析，揭示了其普遍存在的捷径行为（即不依赖潜在推理也能获得高准确率），并检验了潜在推理支持潜在空间中类BFS式探索的假设。

    

    潜在推理（latent reasoning）最近被提出作为一种推理范式，它通过在潜在空间而非文本空间中生成步骤来执行多步推理。该范式通过在连续潜在空间中进行多步计算，使推理能够超越离散的语言标记。尽管已有大量研究致力于提升潜在推理的性能，但其内部机制仍未得到充分研究。在这项工作中，我们对潜在推理方法进行了全面分析，以更好地理解潜在表示在该过程中的作用和行为。我们在具有不同监督水平的潜在推理方法中发现了两个关键问题。首先，我们观察到普遍存在的捷径行为，即这些方法在不依赖潜在推理的情况下就能取得很高的准确率。其次，我们检验了潜在推理支持在潜在空间中进行类似广度优先搜索（BFS）式探索的假设，并且……

    arXiv:2602.22441v2 Announce Type: replace  Abstract: Latent reasoning has been recently proposed as a reasoning paradigm and performs multi-step reasoning through generating steps in the latent space instead of the textual space. This paradigm enables reasoning beyond discrete language tokens by performing multi-step computation in continuous latent spaces. Although there have been numerous studies focusing on improving the performance of latent reasoning, its internal mechanisms remain not fully investigated. In this work, we conduct a comprehensive analysis of latent reasoning methods to better understand the role and behavior of latent representation in the process. We identify two key issues across latent reasoning methods with different levels of supervision. First, we observe pervasive shortcut behavior, where they achieve high accuracy without relying on latent reasoning. Second, we examine the hypothesis that latent reasoning supports BFS-like exploration in latent space, and f
    
[^437]: 通过探索-利用优化加速大规模数据集蒸馏

    Accelerating Large-Scale Dataset Distillation via Exploration-Exploitation Optimization

    [https://arxiv.org/abs/2602.15277](https://arxiv.org/abs/2602.15277)

    提出探索-利用蒸馏方法E²D，通过谱初始化与两阶段定向优化消除冗余初始化和低信号区域的均匀优化，从而加速大规模数据集蒸馏并缓解效率-精度权衡。

    

    数据集蒸馏将大型训练集压缩为紧凑的合成数据集，在保持下游性能的同时降低训练和存储成本。现有的解耦式大规模方法仍然面临效率与精度的权衡：一类是快速但基于选择的方法，另一类是性能更强但需要大量计算的基于优化的方法。我们从冗余的角度重新审视这一权衡，发现低效率来源于两个方面：冗余的初始化以及对学习信号有限区域进行的均匀优化。我们提出了探索-利用蒸馏（E²D），将谱初始化与有针对性的两阶段优化相结合。谱初始化通过平衡残差教师特征覆盖与教师置信度代表性来选择完整图像，从而产生一个多样化且语义可靠的初始集合。探索阶段随后识别……

    arXiv:2602.15277v3 Announce Type: replace-cross  Abstract: Dataset distillation compresses large training sets into compact synthetic datasets that reduce training and storage costs while preserving downstream performance. Existing decoupled large-scale methods still face an efficiency-accuracy trade-off, spanning fast selection-based approaches and optimization-based approaches that achieve stronger performance but require extensive computation. We revisit this trade-off from a redundancy perspective and find that inefficiency arises from both redundant initialization and uniform optimization over regions with limited learning signal. We propose Exploration-Exploitation Distillation (E$^2$D), which combines spectral initialization with targeted two-phase optimization. Spectral initialization selects full images by balancing residual teacher-feature coverage and teacher-confidence representativeness, producing a diverse and semantically reliable starting set. Exploration then identifie
    
[^438]: 语义感知的生成式潜空间数据增强用于零样本语音情感识别

    Semantics-Aware Generative Latent Data Augmentation for Zero-shot Speech Emotion Recognition

    [https://arxiv.org/abs/2602.02841](https://arxiv.org/abs/2602.02841)

    提出了一种语义感知的生成式潜空间数据增强框架GeLDA，利用条件扩散模型在语音基础模型的低维潜空间中合成高质量样本，并借助捕捉情感类别与语言间语义关系的特征向量，解决低资源语言下的数据稀缺问题，实现零样本语音情感识别。

    

    尽管语音基础模型最近取得了进展，但语音情感识别在标注情感语音稀缺的低资源语言中仍然面临困难。语音基础模型提供了强大的通用表示能力，但下游微调仍然容易受到数据稀缺的影响。为了解决这一问题，我们提出了一种语义感知的生成式潜空间数据增强框架，利用条件扩散模型在语音基础模型诱导的潜空间中合成样本。由于该潜空间与输入空间相比是低维的且集中了与任务相关的信息，GeLDA能够实现高效、高质量的数据生成。GeLDA以捕捉情感类别和语言之间语义关系的辅助特征向量为条件进行生成，从而促进了低资源语言的数据增强。我们进一步引入了一个具有挑战性且实用的零样本语音情感识别设置，其中仅有中性情感...

    arXiv:2602.02841v3 Announce Type: replace-cross  Abstract: Despite recent advances in speech foundation models (SFMs), speech emotion recognition (SER) still struggles in low-resource languages where labeled emotional speech is scarce. SFMs provide strong general-purpose representations, but downstream fine-tuning remains vulnerable to data scarcity. To address this, we propose a semantics-aware generative latent data augmentation (GeLDA) framework that leverages conditional diffusion models to synthesize samples in an SFM-induced latent space. Because this space is low-dimensional and concentrates task-relevant information compared to the input space, GeLDA enables efficient, high-quality data generation. GeLDA conditions generation on auxiliary feature vectors that capture semantic relationships among emotion classes and languages, facilitating data augmentation in low-resource languages. We further introduce a challenging and practical zero-shot SER setting in which only neutral-emo
    
[^439]: 修订NIST针对提示注入与越狱攻击防御的分类法：一项系统性综述

    Revising the NIST Taxonomy of Defenses Against Prompt Injection and Jailbreaking: A Systematic Review

    [https://arxiv.org/abs/2601.22240](https://arxiv.org/abs/2601.22240)

    该论文对86项提示注入缓解策略研究进行了系统性文献综述，并在NIST对抗性机器学习报告的分类法基础上进行扩展与修订，纳入了此前未被记录的防御研究。

    

    虽然生成式人工智能和大语言模型（LLM）正在快速发展，但其广泛应用引发了越狱攻击和提示注入攻击等重大安全风险。此类威胁依赖恶意构造的输入来利用大语言模型，可能导致数据泄露、未经授权的操作、不当输出及其他不良后果。随着提示注入攻击及其防御对策不断演变，对现有防御措施的系统性理解变得日益重要。为此，本工作对86项关于提示注入缓解策略的研究进行了系统性文献综述。基于NIST关于对抗性机器学习的报告，本工作从多个方面为该领域做出贡献：首先，我们识别出了NIST报告以及先前学术综述和调查中未收录的研究；其次，我们通过添加和重新组织类别来扩展和修订NIST分类法……

    arXiv:2601.22240v2 Announce Type: replace-cross  Abstract: While generative artificial intelligence and large language models (LLMs) are advancing rapidly, their widespread adoption raises significant security risks like jailbreaking and prompt injection attacks. By relying on maliciously crafted inputs, such threats can exploit LLMs, leading to data leaks, unauthorized actions, inappropriate outputs, and other undesired effects. As prompt injection attacks and their countermeasures continuously evolve, a structured understanding of existing defenses becomes increasingly important. To address that, this work presents a systematic literature review of 86 studies on prompt injection mitigation strategies. Building upon NIST's report on adversarial machine learning, this work contributes to the field in several ways. First, we identify studies beyond those documented in NIST's report and prior academic reviews and surveys. Second, we extend and revise the NIST taxonomy by adding and reorg
    
[^440]: 去中心化自回归生成

    Decentralized Autoregressive Generation

    [https://arxiv.org/abs/2601.03184](https://arxiv.org/abs/2601.03184)

    本文首次建立了去中心化与中心化自回归生成训练目标的理论等价性，通过将离散流匹配扩展到离散时间并证明全局速度可分解为独立专家速度，同时实验验证了去中心化训练在多模态任务中可与中心化架构性能相当。

    

    近年来，自回归生成的去中心化作为解决扩展瓶颈的一种方案受到了广泛关注。然而，尽管已有令人鼓舞的实证结果，这一范式目前仍缺乏严格的理论支撑。在本工作中，我们正式建立了去中心化与中心化训练目标之间的理论等价性。我们在理想化概率生成速度的层面上证明了这一点，将离散流匹配扩展到离散时间，其中全局速度可分解为独立的专家速度，而自回归生成作为一个特例随之得出。最后，我们在多样化的多模态基准上进行了大量实验，实证发现在 K=2 的视觉语言模型（VLM）设置下，去中心化训练与标准中心化架构保持了相当的竞争力。

    arXiv:2601.03184v4 Announce Type: replace-cross  Abstract: The decentralization of autoregressive generation has attracted considerable attention in recent years as a solution to scaling bottlenecks. However, despite promising empirical results, this paradigm currently lacks rigorous theoretical justification. In this work, we formally establish the theoretical equivalence between decentralized and centralized training objectives. We prove this at the level of the idealized probability generating velocity, extending Discrete Flow Matching to discrete time, where global velocities decompose into independent expert velocities and autoregressive generation follows as an instance. Finally, we conduct extensive experiments across diverse multimodal benchmarks, empirically finding that decentralized training maintains competitive parity with standard centralized architectures in the VLM setting for $K=2$.
    
[^441]: 大语言模型如何歪曲美国气候民意

    How Large Language Models Misrepresent American Climate Opinions

    [https://arxiv.org/abs/2512.23889](https://arxiv.org/abs/2512.23889)

    研究发现大语言模型在模拟美国气候民意时系统性地压缩观点多样性，将预测拉向人口均值并套用刻板的性别假设，在种族与性别交叉维度上尤其失真。

    

    大语言模型越来越多地被用于模拟公众舆论，作为“硅基样本”替代调查受访者。然而，它们能否忠实呈现美国气候民意，特别是在种族、性别和意识形态的交叉维度上，在很大程度上仍未得到检验。我们以一项具有全国代表性的美国气候民意调查中978名受访者的画像作为提示，输入六个大语言模型，并将模型生成的回答与这些受访者本人在20个问题上的真实回答进行比较。研究发现，这些模型压缩了美国气候舆论的多样性，将预测拉向人口总体均值：关注度较低的群体被预测为更加关注气候，而关注度较高的群体则被预测为关注较少，预测回答的方差平均比人类真实回答低29%。这种压缩呈现出交叉性特征：模型套用了单一的性别假设，在所有种族群体中都预测女性比男性更支持气候行动。

    arXiv:2512.23889v3 Announce Type: replace-cross  Abstract: Large language models are increasingly used to simulate public opinion, standing in for survey respondents as "silicon samples." Whether they faithfully represent U.S. climate opinion, particularly at the intersections of race, gender, and ideology, remains largely untested. We prompted six large language models with the profiles of 978 respondents to a nationally representative U.S. climate opinion survey and compared the generated responses with those respondents' own answers across 20 questions. The models compress the diversity of American climate opinion, pulling predictions toward the population mean: less-concerned groups are predicted as more concerned, more-concerned groups as less, and the variance of predicted responses falls, on average, 29% below that of human responses. The compression is intersectional. The models apply one gender assumption, predicting women as more pro-climate than men in every racial group. Th
    
[^442]: ML Compass：在AI模型部署中权衡能力、成本与合规性的导航罗盘

    ML Compass: Navigating Capability, Cost, and Compliance Trade-offs in AI Model Deployment

    [https://arxiv.org/abs/2512.23487](https://arxiv.org/abs/2512.23487)

    提出ML Compass约束优化框架，量化了基准能力排名与实际部署价值之间的“能力-部署鸿沟”（医疗场景中基准最优模型每万次查询少产生1,459条符合医生评估标准的回复），并在成本、预算与合规约束下将模型能力映射到特定情境的部署价值。

    

    公开基准测试按照模型在标准化任务上的能力对AI模型进行排名。而组织需要在自己的成本和合规要求下，选择能为其自身任务创造最大价值的模型。我们证明这两者可能存在显著差异，形成我们所谓的“能力-部署鸿沟”。在一个使用大语言模型的医疗健康应用中，我们将排名最高的基准模型与事后来看在每个情境中满足医生撰写评估标准成功率最高的模型进行比较。基准测试所选择的模型在每10,000次查询中，满足这些标准的回复减少了1,459条。当考虑成本因素时，这一鸿沟会进一步扩大。为了研究能力-部署鸿沟，我们开发了ML Compass，这是一个约束优化框架，将测量的模型能力与运营成本、预算和合规要求下的特定情境部署价值联系起来。该框架结合了理论与……

    arXiv:2512.23487v2 Announce Type: replace-cross  Abstract: Public benchmarks rank AI models by capability on standardized tasks. Organizations need to choose the model that creates the most value for their own tasks, under their own cost and compliance requirements. We show that the two can diverge substantially, creating what we call the "capability-deployment gap." In a healthcare application with large language models, we compare the top-ranked benchmark model with the model that, in hindsight, has the highest success rate in meeting physician-written evaluation criteria in each context. The benchmark choice yields 1,459 fewer responses meeting these criteria per 10,000 queries. The gap widens when cost is accounted for. To study the capability-deployment gap, we develop ML Compass, a constrained optimization framework linking measured capabilities to context-specific deployment value under operating costs, budgets, and compliance requirements. The framework combines theoretical and
    
[^443]: DT-PBO：一种用于偏好贝叶斯优化的可解释树模型代理模型

    DT-PBO: an Interpretable Tree-based Surrogate Model for Preferential Bayesian Optimization

    [https://arxiv.org/abs/2512.14263](https://arxiv.org/abs/2512.14263)

    本文提出DT-PBO，一种通过新颖分裂启发式方法从成对比较数据构建可解释浅层决策树并利用拉普拉斯近似估计偏好不确定性的代理模型，在保持可解释性的同时实现了与高斯过程方法相当的收敛性能。

    

    偏好贝叶斯优化旨在通过尽可能少的成对比较找到决策者最偏好的解决方案。现有方法依赖于高斯过程代理模型，虽然性能强劲，但可解释性有限。这限制了其在高风险领域（如医疗保健）中的实际应用，因为在这些领域中，可解释性和信任至关重要。我们提出了DT-PBO，这是一种新颖的基于树的PBO代理模型，具有内在的可解释性，同时能够捕捉偏好不确定性。具体而言，我们引入了一种新颖的分裂启发式方法，可直接从成对比较数据构建可解释的浅层决策树，并使用拉普拉斯近似为每个叶节点获得概率估计。这使得偏好建模高效进行，同时不牺牲可解释性。在八个基准测试函数上，我们的方法实现了与基于GP的PBO相当的收敛性能，特别是在……

    arXiv:2512.14263v3 Announce Type: replace-cross  Abstract: Preferential Bayesian Optimization (PBO) aims to find a decision-maker's most preferred solution in as few pairwise comparisons as possible. Existing approaches rely on Gaussian Process (GP) surrogates, which provide strong performance but limited interpretability. This limits real-world usability in high-stakes domains, such as healthcare, where interpretability and trust are essential. We propose DT-PBO, a novel tree-based surrogate model for PBO that is inherently interpretable while capturing preference uncertainty. Specifically, we introduce a novel splitting heuristic that constructs interpretable shallow decision trees directly from pairwise comparison data, and use Laplace approximation to obtain probabilistic estimates for each leaf. This enables efficient preference modeling without sacrificing interpretability. Across eight benchmark functions, our method achieves competitive convergence to GP-based PBO, particularly
    
[^444]: WebOperator：面向Web环境自主智能体的动作感知树搜索

    WebOperator: Action-Aware Tree Search for Autonomous Agents in Web Environment

    [https://arxiv.org/abs/2512.12692](https://arxiv.org/abs/2512.12692)

    该论文提出WebOperator，一个面向Web环境的动作感知树搜索框架，通过经验证的回溯与策略性探索机制，解决了网页部分可观察性和动作不可逆性这两大挑战，使基于LLM的智能体能够系统性地纠正错误并探索替代路径。

    

    基于大语言模型（LLM）的智能体通常以贪婪的、逐步的方式运行，仅根据当前观察选择动作，而不考虑长期后果或替代路径。这种缺乏前瞻性的问题在Web环境中尤为突出，因为Web环境只能部分观察——仅限于浏览器可见的内容（如DOM和UI元素）——在这种情况下，一次错误的操作往往需要复杂且脆弱的导航才能撤销。在没有明确回溯机制的情况下，智能体难以纠正错误或系统地探索替代路径。树搜索方法为这种结构化探索提供了一个有原则的框架，但将其应用于Web环境会带来两个挑战：重放动作序列可能无法重建相同的页面，且某些动作可能会不可逆地改变网站。为了解决这些挑战，我们提出了WebOperator，一个支持经验证的回溯和策略性探索的树搜索框架。

    arXiv:2512.12692v2 Announce Type: replace  Abstract: LLM-based agents often operate in a greedy, step-by-step manner, selecting actions solely based on the current observation without considering long-term consequences or alternative paths. This lack of foresight is particularly problematic in web environments, which are only partially observable-limited to browser-visible content (e.g., DOM and UI elements)-where a single misstep often requires complex and brittle navigation to undo. Without an explicit backtracking mechanism, agents struggle to correct errors or systematically explore alternative paths. Tree-search methods provide a principled framework for such structured exploration, but applying them to the web introduces two challenges: replaying an action sequence may not reconstruct the same page, and some actions may irreversibly change the website. To address these challenges, we introduce WebOperator, a tree-search framework that enables validated backtracking and strategic 
    
[^445]: TAMAS：多智能体大语言模型系统中对抗性风险的基准测试

    TAMAS: Benchmarking Adversarial Risks in Multi-Agent LLM Systems

    [https://arxiv.org/abs/2511.05269](https://arxiv.org/abs/2511.05269)

    该论文提出了首个针对多智能体LLM系统安全性的基准测试TAMAS，通过涵盖六种攻击类型和211个工具的300个对抗性实例来评估多智能体系统的鲁棒性与安全性，填补了现有基准仅关注单智能体场景的空白。

    

    大语言模型（LLM）通过工具使用、规划和决策能力展现了作为自主智能体的强大能力，因此在各类任务中得到了广泛应用。随着任务复杂性的增长，多智能体LLM系统被越来越多地用于协作解决问题。然而，这些系统的安全性在很大程度上仍未得到充分探索。现有的基准测试和数据集主要聚焦于单智能体场景，无法捕捉多智能体动态与协作中特有的脆弱性。为填补这一空白，我们提出了多智能体系统中的威胁与攻击（TAMAS），这是一个旨在评估多智能体LLM系统鲁棒性和安全性的基准测试。TAMAS包含五个不同的场景，涵盖六种攻击类型和211个工具的300个对抗性实例，以及100个无害任务。

    arXiv:2511.05269v2 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) have demonstrated strong capabilities as autonomous agents through tool use, planning, and decision-making abilities, leading to their widespread adoption across diverse tasks. As task complexity grows, multi-agent LLM systems are increasingly used to solve problems collaboratively. However, safety and security of these systems remains largely under-explored. Existing benchmarks and datasets predominantly focus on single-agent settings, failing to capture the unique vulnerabilities of multi-agent dynamics and co-ordination. To address this gap, we introduce $\textbf{T}$hreats and $\textbf{A}$ttacks in $\textbf{M}$ulti-$\textbf{A}$gent $\textbf{S}$ystems ($\textbf{TAMAS}$), a benchmark designed to evaluate the robustness and safety of multi-agent LLM systems. TAMAS includes five distinct scenarios comprising 300 adversarial instances across six attack types and 211 tools, along with 100 harmless task
    
[^446]: PORTool：面向多工具集成推理的基于奖励树的重要性感知策略优化

    PORTool: Importance-Aware Policy Optimization with Rewarded Tree for Multi-Tool-Integrated Reasoning

    [https://arxiv.org/abs/2510.26020](https://arxiv.org/abs/2510.26020)

    PORTool通过构建轨迹在分叉前共享前缀的带奖励采样树，并利用以正确性为主导的信号在步骤级别估计重要性，从而在结果级监督下解决信用分配模糊问题，强化大语言模型智能体的多工具集成推理能力。

    

    多工具集成推理使基于大语言模型（LLM）的工具使用智能体能够通过将自然语言推理与外部工具调用交织进行来解决复杂任务。然而，仅使用结果奖励来训练此类智能体存在信用分配模糊的问题，使得难以明确哪些中间步骤（或工具使用决策）导致了成功或失败。本文提出了PORTool，这是一种重要性感知的策略优化算法，它在结果级监督下强化智能体的工具使用能力，同时在步骤级别进行奖励分配。具体而言，PORTool生成一个带奖励的轨迹采样树（rollout tree），其中各条轨迹在分叉前共享前缀，从而能够在相同上下文中直接比较不同的工具使用决策。随后，该算法通过一个以正确性为主导的信号（即该步骤的后代轨迹最终能否产生正确的最终答案）加上一个辅助项来估计每个步骤的重要性……

    arXiv:2510.26020v3 Announce Type: replace-cross  Abstract: Multi-tool-integrated reasoning enables LLM-empowered tool-use agents to solve complex tasks by interleaving natural-language reasoning with calls to external tools. However, training such agents using outcome-only rewards suffers from credit-assignment ambiguity, obscuring which intermediate steps (or tool-use decisions) lead to success or failure. In this paper, we propose PORTool, an importance-aware policy-optimization algorithm that reinforces agents' tool-use competence from outcome-level supervision while assigning reward at the step level. Specifically, PORTool generates a rewarded rollout tree in which trajectories share prefixes before branching, enabling direct comparisons among alternative tool-use decisions within the same context. It then estimates each step's importance by a correctness-dominant signal, i.e., whether descendants of that step can ultimately produce a correct final answer, plus an auxiliary term in
    
[^447]: 可信逆合成：利用多样化的反应评分器集成消除幻觉

    Trustworthy Retrosynthesis: Eliminating Hallucinations with a Diverse Ensemble of Reaction Scorers

    [https://arxiv.org/abs/2510.10645](https://arxiv.org/abs/2510.10645)

    RetroTrim通过融合基于机器学习模型和化学数据库的多样化反应评分策略，成功过滤逆合成中的幻觉反应，是唯一能过滤幻觉的方法，同时产生最多数量的高质量合成路径。

    

    逆合成是受生成模型兴起而变革的领域之一，同时也是无意义或错误输出（幻觉）问题尤为隐蔽的领域之一：对合成方案的可靠评估非常耗时，且缺乏自动化方法。在本工作中，我们提出了RetroTrim，这是一个逆合成系统，能够在一组具有挑战性的类药靶标分子上成功避免无意义的合成方案。与该领域常见的基线方法相比，我们的系统不仅是唯一能够成功过滤掉幻觉反应的方法，而且总体上产生了最多数量的高质量合成路径。RetroTrim背后的关键洞察是将基于机器学习模型和现有化学数据库的多样化反应评分策略相结合。我们通过在一个带有标注的逆合成中间体数据集上对这些策略进行分析，证明了我们的评分方法能够捕捉不同类别的幻觉。

    arXiv:2510.10645v4 Announce Type: replace-cross  Abstract: Retrosynthesis is one of the domains transformed by the rise of generative models, and it is one where the problem of nonsensical or erroneous outputs (hallucinations) is particularly insidious: reliable assessment of synthetic plans is time-consuming, with automatic methods lacking. In this work, we present RetroTrim, a retrosynthesis system that successfully avoids nonsensical plans on a set of challenging drug-like targets. Compared to common baselines in the field, our system is not only the sole method that succeeds in filtering out hallucinated reactions, but it also results in the highest number of high-quality paths overall. The key insight behind RetroTrim is the combination of diverse reaction scoring strategies, based on machine learning models and existing chemical databases. We show that our scoring strategies capture different classes of hallucinations by analyzing them on a dataset of labeled retrosynthetic inter
    
[^448]: Reinforce-Ada：非线性强化学习目标下的自适应采样框架

    Reinforce-Ada: An Adaptive Sampling Framework under Non-linear RL Objectives

    [https://arxiv.org/abs/2510.04996](https://arxiv.org/abs/2510.04996)

    该论文发现大语言模型强化学习中的信号坍塌源于均匀采样不足的统计问题而非模型固有限制，并提出自适应采样框架Reinforce-Ada，基于一族非线性RL目标按提示通过率动态分配采样预算，从而恢复有效梯度信号并持续提升数学推理性能。

    

    针对大型语言模型推理的强化学习常常受到信号坍塌问题的困扰：在均匀的小组采样方式下，困难提示往往会产生无信息量的“全部失败”或“全部成功”组，导致有用的梯度消失。我们证明这种失败在很大程度上是采样不足造成的统计假象，而非模型本身的固有限制。这表明采样预算应当根据各提示的通过率在其间进行自适应分配。我们通过一族非线性强化学习目标将这一思想形式化，该族目标诱导出难度感知的加权机制，并将先前的对数目标分析作为特例加以涵盖。基于这一视角，我们提出了Reinforce-Ada，它包含一个基于估计的变体和一个无模型的顺序变体，能够自适应地分配采样轨迹以恢复有信息量的信号。在多个模型和数学推理基准上，Reinforce-Ada 相较于标准方法持续取得改进。

    arXiv:2510.04996v4 Announce Type: replace-cross  Abstract: Reinforcement learning for large language model reasoning often suffers from signal collapse: under uniform small-group sampling, difficult prompts frequently produce uninformative all-fail or all-success groups, causing useful gradients to disappear. We show that this failure is largely a statistical artifact of undersampling rather than an inherent limitation of the model. This suggests that sampling budget should be allocated adaptively across prompts according to their pass rates. We formalize this idea through a family of non-linear RL objectives, which induce difficulty-aware weighting and recover prior log-objective analyses as a special case. Based on this view, we propose Reinforce-Ada, with an estimation-based variant and a model-free sequential variant that adaptively allocate rollouts to recover informative signals. Across multiple models and math reasoning benchmarks, Reinforce-Ada consistently improves over standa
    
[^449]: 将视觉-语言-动作模型迁移至工业应用：架构、性能与挑战

    Transferring Vision-Language-Action Models to Industry Applications: Architectures, Performance, and Challenges

    [https://arxiv.org/abs/2509.23121](https://arxiv.org/abs/2509.23121)

    本文从工业部署视角评估了现有最先进的视觉-语言-动作（VLA）模型，发现其经微调后虽能完成简单抓取任务，但在复杂工业环境、多样化物体类别和高精度放置任务中性能仍存在明显差距，并从数据采集与模型架构两方面分析了其局限。

    

    人工智能（AI）在工业中的应用正在加速从传统自动化向具备感知与认知能力的智能系统的转变。视觉-语言-动作（VLA）模型已成为统一感知、推理与控制的关键AI范式。那么，VLA模型的性能是否已经达到工业要求？本文从工业部署的视角出发，比较了现有最先进的VLA模型在工业场景中的性能表现，并从数据采集与模型架构两个角度分析了VLA模型在真实工业部署中的局限性。结果表明，VLA模型经过微调后，即使在工业环境中仍能保持执行简单抓取任务的能力。然而，在复杂工业环境、多样化物体类别以及高精度放置任务方面，其性能仍有很大的提升空间。

    arXiv:2509.23121v2 Announce Type: replace  Abstract: The application of artificial intelligence (AI) in industry is accelerating the shift from traditional automation to intelligent systems with perception and cognition. Vision language-action (VLA) models have been a key paradigm in AI to unify perception, reasoning, and control. Has the performance of the VLA models met the industrial requirements? In this paper, from the perspective of industrial deployment, we compare the performance of existing state-of-the-art VLA models in industrial scenarios and analyze the limitations of VLA models for real-world industrial deployment from the perspectives of data collection and model architecture. The results show that the VLA models retain their ability to perform simple grasping tasks even in industrial settings after fine-tuning. However, there is much room for performance improvement in complex industrial environments, diverse object categories, and high precision placing tasks. Our find
    
[^450]: BiFlowGNN：面向耗散流体动力学的摊销式逆向推理

    BiFlowGNN: Amortized Inverse Reasoning for Dissipative Fluid Dynamics

    [https://arxiv.org/abs/2509.22207](https://arxiv.org/abs/2509.22207)

    BiFlowGNN 提出了一种共享参数的双向图神经网络模拟器，通过摊销式逆向推理，为耗散流体动力学的目标状态高效生成物理上合理的前驱状态，从而避免了病态的时间反演与高成本的逐状态优化。

    

    耗散流体动力学本质上是不可逆的：在正向演化过程中，细尺度结构与动能会逐渐损失，这使得反向状态推断在根本上是一个病态问题。多个不同的过去状态可能演化出相似的未来构型，而长时程的逆向优化往往在数值上不稳定、计算代价高昂，且容易收敛到过度耗散或物理上不合理的解。在本工作中，我们提出了 BiFlowGNN，一个用于高效正向模拟与反向前驱状态推断的统一图神经网络模拟器。BiFlowGNN 并未将反向推断视为精确的物理时间反演，也没有为每个目标状态重新求解一个优化问题，而是通过一种新颖的共享参数双向图模拟器对逆向推理进行摊销，生成与所学正向动力学相一致的合理前驱状态。该模型采用分块对称……（摘要原文在此处截断）

    arXiv:2509.22207v2 Announce Type: replace-cross  Abstract: Dissipative fluid dynamics are intrinsically irreversible: fine-scale structures and kinetic energy are progressively lost during forward evolution, making backward state inference fundamentally ill-posed. Multiple distinct past states may evolve into similar future configurations, while long-horizon inverse optimization is often numerically unstable, computationally expensive, and prone to converging to overly dissipated or physically implausible solutions. In this work, we introduce BiFlowGNN, a unified graph-based simulator for efficient forward simulation and backward predecessor inference. Rather than treating backward inference as exact physical time reversal or solving a new optimization problem for each target state, BiFlowGNN amortizes inverse reasoning with a novel shared-parameter bidirectional graph simulator that produces plausible predecessors consistent with the learned forward dynamics. The model uses chunk-symm
    
[^451]: 任务定制机械臂的快速生成式设计

    Rapid generative design of task-tailored manipulators

    [https://arxiv.org/abs/2509.13077](https://arxiv.org/abs/2509.13077)

    该论文提出了一种基于完全可微分框架和逆运动学学习的快速生成式设计方法，能够针对特定环境自动设计与优化任务定制的机械臂形态。

    

    尽管机器人机械臂被应用于日益增长的各类场景中，但机器人制造商通常遵循“一刀切”的理念，在各种环境中使用相同的机械臂。由于通用设计未能利用任务的特殊性，这往往导致性能欠佳。而定制化、任务导向机器人的开发又受到漫长且成本高昂的开发周期以及定制硬件高价格的阻碍。近年来，人们设计了各种计算设计方法来克服人工工程的瓶颈。此外，模块化机器人的兴起使得机器人能够快速且经济地适应不断变化的工业环境。这项工作提出了一种自动设计和优化针对特定环境定制的机器人形态的方法。为此，我们为各种不同的机械臂学习逆运动学。一个完全可微分的框架实现了……（原文摘要在此处被截断）

    arXiv:2509.13077v2 Announce Type: replace-cross  Abstract: Although robotic manipulators are used in an ever-growing range of applications, robot manufacturers typically follow a "one-size-fits-all" philosophy, employing identical manipulators in various settings. This often leads to suboptimal performance, as general-purpose designs fail to exploit particularities of tasks. The development of custom, task-tailored robots is hindered by long, cost-intensive development cycles and the high cost of customized hardware. Recently, various computational design methods have been devised to overcome the bottleneck of human engineering. In addition, a surge of modular robots allows quick and economical adaptation to changing industrial settings. This work proposes an approach to automatically design and optimize robot morphologies tailored to a specific environment. To this end, we learn the inverse kinematics for a wide range of different manipulators. A fully differentiable framework realize
    
[^452]: 以数据集为中心的视频理解综述：基准特性、架构演化与未来方向

    A Dataset-Centric Survey of Video Understanding: Benchmark Characteristics, Architectural Evolution, and Future Directions

    [https://arxiv.org/abs/2509.09151](https://arxiv.org/abs/2509.09151)

    该论文提出了一种以数据集为中心的视频理解综述视角，系统分析了基准数据集的结构特性（如运动复杂性、时间跨度、组合结构等）与学习需求、表征偏差及模型架构演化之间的关联。

    

    视频理解在过去二十年中得到了快速发展，伴随着日益多样化的基准数据集、学习范式的进步以及更强大模型架构的发展。现有综述通常按任务、基准数据集或架构体系来组织文献，虽然提供了方法的全面概述，但对于基准特性如何影响视频理解系统的演化这一问题见解有限。本综述提出了一个以数据集为中心的视角，系统地考察基准特性、学习需求、表征偏差与架构发展之间的关系。我们根据关键结构属性（包括运动复杂性、时间跨度、组合结构、关系交互和多模态丰富性）对代表性数据集进行组织，并分析这些属性如何与之相关联。

    arXiv:2509.09151v3 Announce Type: replace-cross  Abstract: Video understanding has evolved rapidly over the past two decades, accompanied by increasingly diverse benchmarks, advances in learning paradigms, and the development of more powerful model architectures. Existing surveys typically organize the literature by tasks, benchmark datasets, or architectural families, providing comprehensive overviews of methods but offering limited insight into how benchmark characteristics influence the evolution of video understanding systems. This survey presents a dataset-centric perspective that systematically examines the relationships between benchmark characteristics, learning requirements, representational biases, and architectural development. We organize representative datasets according to key structural properties, including motion complexity, temporal span, compositional structure, relational interactions, and multimodal richness, and analyze how these properties are associated with the
    
[^453]: 基于蓝图可分离卷积和时频循环神经网络的噪声环境下婴儿哭声检测

    Infant Cry Detection In Noisy Environment Using Blueprint Separable Convolutions and Time-Frequency Recurrent Neural Network

    [https://arxiv.org/abs/2508.19308](https://arxiv.org/abs/2508.19308)

    该论文提出了一种基于蓝图可分离卷积和时频循环神经网络的轻量级鲁棒婴儿哭声检测方法，通过多尺度架构结合空间与通道注意力机制实现自适应去噪，在多种信噪比条件下的准确率、F1分数和计算复杂度方面均优于现有先进方法。

    

    婴儿哭声检测是婴儿护理系统的关键组成部分。本文提出了一种轻量级且鲁棒的婴儿哭声检测方法。该方法利用蓝图可分离卷积来降低计算复杂度，并采用时频循环神经网络进行自适应去噪。该方法的整体框架构建为多尺度卷积循环神经网络，通过高效的空间注意力机制和对比感知通道注意力模块进行增强，从对数梅尔频谱图输入特征中获取局部和全局信息。研究采用多个公开数据集构建了多样化且具有代表性的数据集，并使用环境噪声污染技术生成现实场景中遇到的噪声样本。结果表明，在各种信噪比条件下，该方法在准确率、F1分数和复杂度方面均超越了多种最先进的方法。

    arXiv:2508.19308v1 Announce Type: cross  Abstract: Infant cry detection is a crucial component of baby care system. In this paper, we propose a lightweight and robust method for infant cry detection. The method leverages blueprint separable convolutions to reduce computational complexity, and a time-frequency recurrent neural network for adaptive denoising. The overall framework of the method is structured as a multi-scale convolutional recurrent neural network, which is enhanced by efficient spatial attention mechanism and contrast-aware channel attention module, and acquire local and global information from the input feature of log Mel-spectrogram. Multiple public datasets are adopted to create a diverse and representative dataset, and environmental corruption techniques are used to generate the noisy samples encountered in real-world scenarios. Results show that our method exceeds many state-of-the-art methods in accuracy, F1-score, and complexity under various signal-to-noise ratio
    
[^454]: 初等元胞自动机中短轨迹的统计力学：从吸引子反向回溯与从随机初始化前向推演

    Statistical Mechanics of Short Trajectories in Elementary Cellular Automata: Backwards from Attractors and Forwards from Random Initializations

    [https://arxiv.org/abs/2508.09768](https://arxiv.org/abs/2508.09768)

    该论文提出基于转移矩阵方法的框架，首次实现了在空间热力学极限下对一维元胞自动机短轨迹统计量的精确计算，既能从吸引子反向计数初始构型数量，也能从随机初始状态前向推导熵率、时空相关性等精确信息论观测量。

    

    元胞自动机展现出丰富多样的动力学行为，但关于其全局动力学的精确解析结果仍然稀缺。我们提出了一个基于转移矩阵方法的框架，用于计算一维元胞自动机中短轨迹的多种精确统计量。虽然该方法可直接应用于有限网格，但其独特之处在于能够在空间热力学极限下对这些度量进行精确评估。我们考虑了两个互补的情形：在反向情形中，我们精确计数经过长度为 p 的暂态后进入长度为 c 的循环的初始构型数量；在前向情形中，从随机初始构型出发，我们推导出局部时间历史的精确边缘分布，并据此评估宏观信息论观测量，包括轨迹熵、熵率、时空相关性以及互信息。

    arXiv:2508.09768v2 Announce Type: replace-cross  Abstract: Cellular automata exhibit a wide range of dynamical behaviors, yet exact analytical results about their global dynamics remain scarce. We describe a framework based on the transfer matrix method to compute a wide range of exact statistics for short trajectories in one-dimensional cellular automata. While our approach is readily applicable to finite grids, it uniquely enables the exact evaluation of these metrics in the spatial thermodynamic limit. We consider two complementary settings. In the backward regime, we count the exact number of initial configurations that, after a transient of length $p$, enter a cycle of length $c$. In the forward setting, starting from random initial configurations, we derive exact marginal distributions of local temporal histories, from which we evaluate macroscopic information-theoretic observables, including trajectory entropy, entropy rates, spatiotemporal correlations, and mutual information. 
    
[^455]: 投影压缩：用于高效Transformer压缩的可训练投影方法

    Projected Compression: Trainable Projection for Efficient Transformer Compression

    [https://arxiv.org/abs/2506.22255](https://arxiv.org/abs/2506.22255)

    提出了一种名为投影压缩（PC）的模型压缩技术，它将压缩权重参数化为冻结预训练权重矩阵的可训练投影加上可训练直接项，在保持相同可达压缩权重空间的同时诱导出更优的优化几何结构，从而在不同模型规模和压缩比下均超越了现有基线方法。

    

    尽管近期的大型语言模型取得了令人瞩目的性能，但其计算成本仍然过于高昂。此外，正如缩放定律所暗示的，模型规模预计将持续增长，这进一步激发了人们对有效压缩技术的兴趣。在这项工作中，我们提出了投影压缩，这是一种通过利用投影模块来缩减模型权重的模型压缩技术。PC将每个压缩后的权重参数化为冻结的基础权重矩阵的可训练投影，再加上一个可训练的直接项。这种参数化在恢复过程中保留了对完整预训练权重的访问，同时最终产生一个普通的更小的稠密模型。我们证明了PC与直接恢复方法保持相同的可达压缩权重空间，但会诱导出一种不同的、依赖于预训练权重的优化几何结构。在不同模型规模和压缩比上的实验表明，PC优于基线方法。

    arXiv:2506.22255v2 Announce Type: replace-cross  Abstract: While recent large language models achieve impressive performance, their computational cost remains prohibitive. Moreover, model sizes are expected to continue growing, as suggested by scaling laws, further motivating interest in effective compression techniques. In this work, we introduce Projected Compression (PC), a model compression technique that reduces model weights by utilizing projection modules. PC parameterizes each compressed weight as a trainable projection of the frozen base weight matrix plus a trainable direct term. This parameterization preserves access to the full pretrained weights during recovery while ultimately producing an ordinary smaller dense model. We show that PC retains the same reachable compressed weight space as direct recovery but induces a different, pretrained-weight-dependent optimization geometry. Experiments across model sizes and compression ratios show that PC improves over baselines prim
    
[^456]: 自动化但有风险的游戏：消费市场中基于大语言模型的代理间谈判与交易的建模与基准测试

    The Automated but Risky Game: Modeling and Benchmarking LLM-Based Agent-to-Agent Negotiations and Transactions in Consumer Markets

    [https://arxiv.org/abs/2506.00073](https://arxiv.org/abs/2506.00073)

    该论文构建了一个实验框架，对消费市场中基于大语言模型的代理间自动谈判与交易进行建模和基准测试，发现不同AI代理为用户争取的交易结果存在显著不平衡，且LLM的行为异常可能给消费者和商家双方带来经济损失。

    

    AI代理在面向消费者的应用中正被越来越多地使用，以协助完成产品搜索、谈判和交易执行等任务。在本文中，我们探讨了一个未来场景：消费者和商家均授权AI代理完全自动化地进行谈判与交易。我们旨在回答两个关键问题：（1）不同的大语言模型（LLM）代理在为用户争取有利交易的能力上是否存在差异？（2）在消费市场中完全依赖AI代理自动化达成交易会带来哪些风险？为回答这些问题，我们开发了一个实验框架，用于评估各类LLM代理在真实世界的谈判与交易场景中的表现。研究结果表明，AI中介的交易本质上是一场不平衡的游戏——不同的代理为其用户带来的结果差异显著。此外，LLM中的行为异常可能导致消费者和商家双方都遭受经济损失。

    arXiv:2506.00073v5 Announce Type: replace  Abstract: AI agents are increasingly used in consumer-facing applications to assist with tasks such as product search, negotiation, and transaction execution. In this paper, we explore a future scenario where both consumers and merchants authorize AI agents to fully automate negotiations and transactions. We aim to answer two key questions: (1) Do different LLM agents vary in their ability to secure favorable deals for users? (2) What risks arise from fully automating deal-making with AI agents in consumer markets? To address these questions, we develop an experimental framework that evaluates the performance of various LLM agents in real-world negotiation and transaction settings. Our findings reveal that AI-mediated deal-making is an inherently imbalanced game -- different agents achieve significantly different outcomes for their users. Moreover, behavioral anomalies in LLMs can result in financial losses for both consumers and merchants, su
    
[^457]: 自愈软件系统：来自自然的启示，由人工智能驱动

    Self-Healing Software Systems: Lessons from Nature, Powered by AI

    [https://arxiv.org/abs/2504.20093](https://arxiv.org/abs/2504.20093)

    该论文提出了一种受生物自愈机制启发的AI驱动自愈软件框架，将可观测性工具作为感官输入、AI模型作为认知核心、自愈代理执行针对性的代码与测试修复，以减少停机时间、加速调试并增强软件弹性。

    

    随着现代软件系统的复杂性和规模不断增长，其自主检测、诊断故障并从中恢复的能力变得日益重要。本文从生物自愈机制中汲取灵感——人体检测损伤、向大脑发出信号并激活针对性恢复——探讨了由人工智能驱动的自愈软件概念。我们提出了一种模拟这一生物模型的新颖框架：系统可观测性工具充当感官输入，AI模型作为诊断和修复的认知核心，自愈代理则应用针对性的代码和测试修改。通过结合日志分析、静态代码检查以及AI驱动的补丁或测试更新生成，我们的方法旨在减少停机时间、加速调试并增强软件弹性。我们通过案例研究和模拟评估了该模型的有效性，并将其与传统方法进行了比较。

    arXiv:2504.20093v2 Announce Type: replace-cross  Abstract: As modern software systems grow in complexity and scale, their ability to autonomously detect, diagnose, and recover from failures becomes increasingly vital. Drawing inspiration from biological healing - where the human body detects damage, signals the brain, and activates targeted recovery - this paper explores the concept of self-healing software driven by artificial intelligence. We propose a novel framework that mimics this biological model system observability tools serve as sensory inputs, AI models function as the cognitive core for diagnosis and repair, and healing agents apply targeted code and test modifications. By combining log analysis, static code inspection, and AI-driven generation of patches or test updates, our approach aims to reduce downtime, accelerate debugging, and enhance software resilience. We evaluate the effectiveness of this model through case studies and simulations, comparing it against tradition
    
[^458]: 面向开放世界AI生成图像检测的干预诱导分布响应方法

    Intervention-Induced Distributional Responses for Open-World AI-Generated Image Detection

    [https://arxiv.org/abs/2502.10803](https://arxiv.org/abs/2502.10803)

    提出干预诱导分布响应（IDR）方法，通过利用已知生成器对图像施加干预，使真实图像与未见伪图像呈现出可区分的跨状态联合分布响应，从而实现对未知生成模型所产生AI图像的开放世界检测。

    

    arXiv:2502.10803v3 通告类型： replace-cross  摘要：生成模型的快速演进使得AI生成的图像日益多样化和逼真化，给开放世界图像检测带来了重大挑战。现有检测器主要依赖于从已知生成器中学习到的视觉伪影，这限制了它们对未见模型所生成图像的泛化能力。为应对这一挑战，我们提出了干预诱导分布响应（Intervention-Induced Distributional Responses, IDR），一种用于开放世界AI生成图像检测的新方法。我们的核心洞察是：真实图像与未见伪图像在受到使用已知生成器实施的共享生成干预时，会表现出截然不同的跨状态分布响应。具体而言，IDR从真实图像和已知伪图像中建立双重参考分布。对于每个输入图像，它刻画其原始状态下到两个参考分布的距离，以及干预后到已知伪图像参考分布的距离，从而形成一个联合分布响应。（原文摘要在此处截断）

    arXiv:2502.10803v3 Announce Type: replace-cross  Abstract: The rapid evolution of generative models has led to increasingly diverse and realistic AI-generated images, posing significant challenges to open-world image detection. Existing detectors predominantly rely on visual artifacts learned from known generators, limiting their ability to generalize to images produced by unseen models. To address this challenge, we propose Intervention-Induced Distributional Responses (IDR), a novel approach for open-world AI-generated image detection. Our key insight is that real and unseen-fake images exhibit distinct cross-state distributional responses to a shared generative intervention using a known generator. Specifically, IDR establishes dual reference distributions from real and known-fake images. For each input, it characterizes the original-state distances to both references and the post-intervention distance to the known-fake reference, forming a joint distributional response. A calibrate
    
[^459]: 图像超分辨率数据集蒸馏研究

    A Study in Dataset Distillation for Image Super-Resolution

    [https://arxiv.org/abs/2502.03656](https://arxiv.org/abs/2502.03656)

    本文首次系统性地研究了面向图像超分辨率的数据集蒸馏，证明仅占原始数据8.88%大小的蒸馏数据集即可训练出重建保真度几乎与完整数据集训练相同的超分辨率模型。

    

    数据集蒸馏旨在将大型数据集压缩为紧凑但信息高度丰富的子集，同时保留原始数据的训练行为。虽然这一概念在分类任务中已获得广泛关注，但其在图像超分辨率（SR）领域的潜力在很大程度上尚未被开发。在这项工作中，我们对面向超分辨率的数据集蒸馏进行了首次系统性研究，评估了像素空间和潜在空间两种方案。我们证明，仅占原始数据集大小8.88%的蒸馏数据集，即可训练出与使用完整数据集训练的模型具有几乎相同重建保真度的超分辨率模型。此外，我们分析了初始化策略和蒸馏目标如何影响效率、收敛性和视觉质量。我们的研究结果凸显了超分辨率数据集蒸馏的可行性，并为内存和计算高效的生成式修复模型奠定了基础性见解。

    arXiv:2502.03656v3 Announce Type: replace-cross  Abstract: Dataset distillation aims to compress large datasets into compact yet highly informative subsets that preserve the training behavior of the original data. While this concept has gained traction in classification, its potential for image Super-Resolution (SR) remains largely untapped. In this work, we conduct the first systematic study of dataset distillation for SR, evaluating both pixel- and latent-space formulations. We show that a distilled dataset, occupying only 8.88% of the original size, can train SR models that retain nearly the same reconstruction fidelity as those trained on full datasets. Furthermore, we analyze how initialization strategies and distillation objectives affect efficiency, convergence, and visual quality. Our findings highlight the feasibility of SR dataset distillation and establish foundational insights for memory- and compute-efficient generative restoration models.
    
[^460]: 遥感中的多标签场景分类受益于图像超分辨率

    Multi-Label Scene Classification in Remote Sensing Benefits from Image Super-Resolution

    [https://arxiv.org/abs/2501.06720](https://arxiv.org/abs/2501.06720)

    本研究证明将图像超分辨率作为预处理步骤可以显著提升遥感卫星图像多标签场景分类的性能，在多种超分辨率模型和CNN架构上均有效。

    

    卫星图像是众多遥感（RS）应用的基石；然而，有限的空间分辨率常常阻碍此类系统的精度，尤其是在多标签场景分类任务中，因为该任务需要更高水平的细节和特征区分能力。在本研究中，我们探索了图像超分辨率（SR）作为预处理步骤的有效性，以提升卫星图像的质量，从而改善下游分类性能。我们研究了四种SR模型——SRResNet、HAT、SeeSR和RealESRGAN——并评估了它们在各种CNN架构（包括ResNet-50、ResNet-101、ResNet-152和Inception-v4）上对多标签场景分类的影响。我们的结果表明，应用SR在各种评估指标上显著提升了下游分类性能，证明了其能够保留对多标签任务至关重要的空间细节。

    arXiv:2501.06720v2 Announce Type: replace-cross  Abstract: Satellite imagery is a cornerstone for numerous Remote Sensing (RS) applications; however, limited spatial resolution frequently hinders the precision of such systems, especially in multi-label scene classification tasks as it requires a higher level of detail and feature differentiation. In this study, we explore the efficacy of image Super-Resolution (SR) as a pre-processing step to enhance the quality of satellite images and thus improve downstream classification performance. We investigate four SR models - SRResNet, HAT, SeeSR, and RealESRGAN - and evaluate their impact on multi-label scene classification across various CNN architectures, including ResNet-50, ResNet-101, ResNet-152, and Inception-v4. Our results show that applying SR significantly improves downstream classification performance across various metrics, demonstrating its ability to preserve spatial details critical for multi-label tasks. Overall, this work off
    
[^461]: 蒸馏精华，忽略糟粕：基于损失值剪枝改进数据集蒸馏

    Distill the Best, Ignore the Rest: Improving Dataset Distillation with Loss-Value-Based Pruning

    [https://arxiv.org/abs/2411.12115](https://arxiv.org/abs/2411.12115)

    该论文提出“先剪枝后蒸馏”框架，通过基于损失值的采样在蒸馏前剪除80%的数据，构建代表性核心集，使蒸馏准确率提升高达5.2个百分点，并增强了对未见架构的泛化能力。

    

    数据集蒸馏近年来受到广泛关注，然而现有方法通常从整个数据集进行蒸馏，可能包含无益的样本。我们提出了一种新颖的“先剪枝，后蒸馏”框架，在蒸馏之前通过基于损失的采样系统地剪枝数据集。通过在经典蒸馏技术和生成先验之前利用剪枝，我们创建了一个具有代表性的核心集，从而增强了对未见架构的泛化能力——这是当前蒸馏方法面临的重大挑战。更具体地说，我们提出的框架显著提升了蒸馏质量，即使在进行大规模数据集剪枝的情况下（即在蒸馏前移除原始数据集的80%），也能实现高达5.2个百分点的准确率提升。总体而言，我们的实验结果凸显了本方法在简单样本优先排序和跨架构鲁棒性方面的优势。

    arXiv:2411.12115v2 Announce Type: replace-cross  Abstract: Dataset distillation has gained significant interest in recent years, yet existing approaches typically distill from the entire dataset, potentially including non-beneficial samples. We introduce a novel "Prune First, Distill After" framework that systematically prunes datasets via loss-based sampling prior to distillation. By leveraging pruning before classical distillation techniques and generative priors, we create a representative core-set that leads to enhanced generalization for unseen architectures - a significant challenge of current distillation methods. More specifically, our proposed framework significantly boosts distilled quality, achieving up to a 5.2 percentage points accuracy increase even with substantial dataset pruning, i.e., removing 80% of the original dataset prior to distillation. Overall, our experimental results highlight the advantages of our easy-sample prioritization and cross-architecture robustness
    
[^462]: 只留叶节点：通过层次化类别剪枝加速扩散分类器

    Just Leaf It: Accelerating Diffusion Classifiers with Hierarchical Class Pruning

    [https://arxiv.org/abs/2411.12073](https://arxiv.org/abs/2411.12073)

    提出层次化扩散分类器（HDC），通过剪除无关高层类别、仅在相关子树内细化预测，将扩散分类器推理速度提升高达60%，同时保持甚至提升分类准确率。

    

    扩散模型因其生成能力而闻名，最近通过利用贝叶斯定理在图像分类任务中展现出了令人惊讶的有效性。然而，当前的扩散分类器必须对每个输入评估所有候选标签，这带来了高昂的计算成本，阻碍了其在大规模应用中的使用。为解决这一局限，我们提出了一种层次化扩散分类器，该方法利用数据集中的层次化标签结构或明确定义的父子关系。通过剪除无关的高层类别，并仅在相关的子类别（叶节点和子树）内细化预测，HDC减少了总的类别评估次数。因此，HDC可以将推理速度提升高达60%，同时保持甚至有时还能提高分类准确率。总之，我们的工作提供了一种在速度与精度之间可调节的控制机制，使扩散分类器更具实用性。

    arXiv:2411.12073v3 Announce Type: replace-cross  Abstract: Diffusion models, celebrated for their generative capabilities, have recently demonstrated surprising effectiveness in image classification tasks by using Bayes' theorem. Yet, current diffusion classifiers must evaluate every label candidate for each input, creating high computational costs that impede their use in large-scale applications. To address this limitation, we propose a Hierarchical Diffusion Classifier (HDC) that exploits hierarchical label structures or well-defined parent-child relationships in the dataset. By pruning irrelevant high-level categories and refining predictions only within relevant subcategories (leaf nodes and sub-trees), HDC reduces the total number of class evaluations. As a result, HDC can speed up inference by as much as 60% while preserving and sometimes even improving classification accuracy. In summary, our work provides a tunable control mechanism between speed and precision, making diffusio
    
[^463]: 当512x512不够用时：面向极端图像超分辨率的局部退化感知多重扩散方法

    When 512x512 Is Not Enough: Local Degradation-Aware Multi-Diffusion for Extreme Image Super-Resolution

    [https://arxiv.org/abs/2411.12072](https://arxiv.org/abs/2411.12072)

    该方法通过MultiDiffusion与局部退化感知提示提取，无需任何额外训练即可突破T2I扩散模型512x512的分辨率限制，生成2K、4K甚至8K的超高清图像，实现极端图像超分辨率。

    

    大规模预训练的文本到图像扩散模型在图像合成领域广受欢迎，并在图像超分辨率任务中展现出意想不到的潜力。然而，这些模型通常以512x512的分辨率上限进行训练，使得超越该分辨率的扩展成为一个悬而未决但又必要的挑战。为解决这一限制，我们提出了一种新颖的方法，使其能够在无需任何额外训练的情况下生成2K、4K甚至8K图像。我们的方法利用了MultiDiffusion技术将生成过程分布到多个扩散路径上，并通过局部退化感知提示提取，根据低分辨率输入对T2I模型进行引导。由此，我们解锁了更高的分辨率，使T2I扩散模型能够不受分辨率限制地应用于图像超分辨率任务。

    arXiv:2411.12072v2 Announce Type: replace-cross  Abstract: Large-scale, pre-trained Text-to-Image (T2I) diffusion models have gained significant popularity in image synthesis and have shown unexpected potential in image Super-Resolution (SR). However, they are usually trained with a resolution limit of 512x512, making scaling beyond this resolution an unresolved but necessary challenge. To address this limitation, we propose a novel approach that enables them to generate 2K, 4K, and even 8K images without any additional training. Our method leverages MultiDiffusion, which distributes the generation across multiple diffusion paths, and local degradation-aware prompt extraction, which guides the T2I model according to its low-resolution input. As a result, we unlock higher resolutions, allowing T2I diffusion to be applied to image SR tasks without limitation on resolution.
    
[^464]: 一张低分辨率图像等价于1x1个词：利用Transformer与TaylorShift实现精细图像超分辨率

    A Low-Resolution Image is Worth 1x1 Words: Enabling Fine Image Super-Resolution with Transformers and TaylorShift

    [https://arxiv.org/abs/2411.10231](https://arxiv.org/abs/2411.10231)

    提出即插即用框架TaylorIR，通过1x1图像块嵌入和基于泰勒级数的近线性复杂度注意力机制TaylorShift，在多个超分辨率基准上达到最先进性能，同时将内存消耗降低多达60%。

    

    基于Transformer的架构近期提升了超分辨率（SR）模型的图像重建质量。然而，其可扩展性仍然受限于二次方复杂度的注意力计算开销，以及削弱像素级保真度的粗糙图像块嵌入。我们提出了TaylorIR，一个即插即用的框架，它强制使用1x1图像块嵌入以实现真正的像素级推理，并用TaylorShift取代传统的自注意力机制——TaylorShift是一种基于泰勒级数的注意力机制，能够以近似线性的复杂度实现完整的token交互。在多个超分辨率基准测试中，TaylorIR在实现最先进性能的同时，将内存消耗降低多达60%，有效弥合了细粒度细节恢复与高效Transformer扩展之间的差距。

    arXiv:2411.10231v3 Announce Type: replace-cross  Abstract: Transformer-based architectures have recently advanced the image reconstruction quality of super-resolution (SR) models. Yet, their scalability remains limited by quadratic attention costs and coarse patch embeddings that weaken pixel-level fidelity. We propose TaylorIR, a plug-and-play framework that enforces 1x1 patch embeddings for true pixel-wise reasoning and replaces conventional self-attention with TaylorShift, a Taylor-series-based attention mechanism enabling full token interactions with near-linear complexity. Across multiple SR benchmarks, TaylorIR delivers state-of-the-art performance while reducing memory consumption by up to 60%, effectively bridging the gap between fine-grained detail restoration and efficient transformer scaling.
    
[^465]: 多模态基准测试综述：大AI模型时代

    A Survey on Multimodal Benchmarks: In the Era of Large AI Models

    [https://arxiv.org/abs/2409.18142](https://arxiv.org/abs/2409.18142)

    本文系统综述了2024至2026年间发表的358个多模态基准测试，将其归纳为理解、推理、生成、可信性与安全性及应用五大核心评估支柱，以应对多模态大语言模型评估范式的根本性转变。

    

    多模态大语言模型（MLLM）的快速演进为人工智能带来了实质性进步，显著提升了理解和生成多模态内容的能力。随着MLLM向全模态感知、反思性自我改进、统一合成和自主智能体方向发展，评估方式已经从传统的静态、任务隔离的排行榜发生了根本性转变。本文对2024年至2026年间发表的358个经同行评审的多模态基准测试进行了系统而全面的综述。具体而言，我们将这一快速扩展的领域划分为五大核心评估支柱，即理解、推理、生成、可信性与安全性，以及应用，并考察了它们在不同模态和部署场景下的任务形式、能力前沿和专门的评估指标。除了对各个基准套件进行编目之外，我们……（原文在此处截断）

    arXiv:2409.18142v2 Announce Type: replace  Abstract: The rapid evolution of Multimodal Large Language Models (MLLMs) has brought substantial advancements in artificial intelligence, significantly enhancing the capability to understand and generate multimodal content. As MLLMs advance toward omni-modal perception, reflective self-improvement, unified synthesis, and autonomous agency, evaluation has undergone a fundamental departure from traditional static, task-isolated leaderboards. In this paper, we present a systematic and comprehensive overview of 358 peer-reviewed multimodal benchmarks published between 2024 and 2026. Specifically, we structure this rapidly expanding landscape into five core evaluation pillars, namely understanding, reasoning, generation, trustworthiness and safety, and application, examining their task formulations, capability frontiers, and specialized evaluation metrics across diverse modalities and deployment scenarios. Beyond cataloging individual suites, we r
    
[^466]: 基于网络摄像头的瞳孔直径预测受益于上采样技术

    Webcam-based Pupil Diameter Prediction Benefits from Upscaling

    [https://arxiv.org/abs/2408.10397](https://arxiv.org/abs/2408.10397)

    本研究通过比较多种上采样方法发现，上采样技术能够持续提升基于网络摄像头的瞳孔直径预测模型的准确性，为瞳孔测量中选择合适的上采样技术提供了重要指导。

    

    捕捉瞳孔直径对于评估压力水平和认知负荷等心理和生理状态至关重要。然而，眼部数据集中图像的低分辨率常常阻碍精确测量。本研究评估了各种上采样方法（从双三次插值到先进的超分辨率技术）对瞳孔直径预测的影响。我们比较了几种预训练方法，包括CodeFormer、GFPGAN、Real-ESRGAN、HAT和SRResNet。我们的研究结果表明，在上采样数据集上训练的瞳孔直径预测模型对所选的上采样方法和放大倍数高度敏感。我们的结果证明，上采样方法能够持续提高瞳孔直径预测模型的准确性，凸显了上采样在瞳孔测量学中的重要性。总之，我们的工作为选择上采样技术提供了宝贵的见解，为更精确的心理生理状态评估铺平了道路。

    arXiv:2408.10397v3 Announce Type: replace-cross  Abstract: Capturing pupil diameter is essential for assessing psychological and physiological states such as stress levels and cognitive load. However, the low resolution of images in eye datasets often hampers precise measurement. This study evaluates the impact of various upscaling methods, ranging from bicubic interpolation to advanced super-resolution, on pupil diameter predictions. We compare several pre-trained methods, including CodeFormer, GFPGAN, Real-ESRGAN, HAT, and SRResNet. Our findings suggest that pupil diameter prediction models trained on upscaled datasets are highly sensitive to the selected upscaling method and scale. Our results demonstrate that upscaling methods consistently enhance the accuracy of pupil diameter prediction models, highlighting the importance of upscaling in pupilometry. Overall, our work provides valuable insights for selecting upscaling techniques, paving the way for more accurate assessments in ps
    
[^467]: PupilSense：一种基于网络摄像头的瞳孔直径估计新型应用

    PupilSense: A Novel Application for Webcam-Based Pupil Diameter Estimation

    [https://arxiv.org/abs/2407.11204](https://arxiv.org/abs/2407.11204)

    本文开发了PupilSense应用，仅利用普通网络摄像头即可实现瞳孔直径估计，摆脱了对昂贵专业设备的依赖，并发布了相应的开源数据集，极大提升了瞳孔测量在日常生活场景中的可及性。

    

    测量瞳孔直径对于深入了解生理和心理状态至关重要——传统上需要使用昂贵且专业的设备，如Tobii眼动仪和Pupillabs眼镜。本文提出了一种新型应用，可利用标准网络摄像头进行瞳孔直径估计，使这一过程在日常环境中无需专业设备即可实现。我们的应用能够从视频中估计瞳孔直径，并提供详细分析，包括类激活图、预测的左右瞳孔直径曲线图以及眨眼时的眼睛纵横比。该工具扩大了瞳孔直径测量的可及性，尤其是在日常场景中，惠及人类行为研究和医疗保健等领域。此外，我们还发布了一个新的开源数据集，包含通过网络摄像头图像裁剪的眼部图像及其对应的瞳孔直径测量值，用于瞳孔直径估计研究。

    arXiv:2407.11204v3 Announce Type: replace-cross  Abstract: Measuring pupil diameter is vital for gaining insights into physiological and psychological states - traditionally captured by expensive, specialized equipment like Tobii eye-trackers and Pupillabs glasses. This paper presents a novel application that enables pupil diameter estimation using standard webcams, making the process accessible in everyday environments without specialized equipment. Our app estimates pupil diameters from videos and offers detailed analysis, including class activation maps, graphs of predicted left and right pupil diameters, and eye aspect ratios during blinks. This tool expands the accessibility of pupil diameter measurement, particularly in everyday settings, benefiting fields like human behavior research and healthcare. Additionally, we present a new open source dataset for pupil diameter estimation using webcam images containing cropped eye images and corresponding pupil diameter measurements.
    
[^468]: 面向盲图像超分辨率的联邦学习

    Federated Learning for Blind Image Super-Resolution

    [https://arxiv.org/abs/2404.17670](https://arxiv.org/abs/2404.17670)

    本文提出将图像超分辨率与联邦学习相融合，在保护用户隐私的前提下直接从用户设备学习真实世界的图像退化并实现多设备分布式优化，同时设计了联邦超分辨率新基准用于评估相关方法。

    

    传统的盲图像超分辨率（SR）方法需要精确建模真实世界的图像退化。因此，当前的研究通过假设理想化的退化来应对这一难题，这导致其对实际用户数据的适用性受限。此外，理想方案——在目标用户群的数据上训练模型——带来了严重的隐私问题。为了解决这两个挑战，我们提出将图像超分辨率与联邦学习相融合，使模型能够在不侵犯用户隐私的前提下直接从用户处学习真实世界的退化。此外，该方案还能在无需集中数据的情况下跨多个设备进行优化。由于这种融合尚未得到充分探索，我们引入了专门为在联邦环境下评估新超分辨率方法而设计的新基准。为此，我们采用了超分辨率研究中已有的退化建模技术，但我们的基准并非旨在模拟真实退化，而是使用这些退化建模方式……

    arXiv:2404.17670v2 Announce Type: replace-cross  Abstract: Traditional blind image SR methods need to model real-world degradations precisely. Consequently, current research struggles with this dilemma by assuming idealized degradations, which leads to limited applicability to actual user data. Moreover, the ideal scenario - training models on data from the targeted user base - presents significant privacy concerns. To address both challenges, we propose to fuse image SR with federated learning, allowing real-world degradations to be directly learned from users without invading their privacy. Furthermore, it enables optimization across many devices without data centralization. As this fusion is underexplored, we introduce new benchmarks specifically designed to evaluate new SR methods in this federated setting. By doing so, we employ known degradation modeling techniques from SR research. However, rather than aiming to mirror real degradations, our benchmarks use these degradation mode
    
[^469]: 数据集修剪在图像超分辨率中的研究

    A Study in Dataset Pruning for Image Super-Resolution

    [https://arxiv.org/abs/2403.17083](https://arxiv.org/abs/2403.17083)

    本研究针对图像超分辨率中数据集训练资源需求大的问题，提出了一种数据集修剪的解决方案，通过基于损失值的选择，将训练集缩减至原始数据集的50%，取得了令人满意的结果。

    

    在图像超分辨率（SR）中，依赖大型数据集进行训练是一把双刃剑。尽管提供丰富的训练素材，但也需要大量的计算和存储资源。在本工作中，我们分析了数据集修剪作为应对这些挑战的解决方案。我们引入了一种新颖的方法，将数据集缩减到基于其损失值而选择的一组核心训练样本。通过仅将训练重点放在原始数据集的50%上，特别是那些损失值最高的样本上，我们实现了与或甚至超过整个数据集训练的结果相媲美的效果。有趣的是，我们的分析显示，具有最高损失值的前5％样本会对训练过程产生负面影响。排除这些样本并调整选择以偏好更容易的样本进一步提高了训练结果。我们的工作开辟了新的研究方向。

    arXiv:2403.17083v1 Announce Type: cross  Abstract: In image Super-Resolution (SR), relying on large datasets for training is a double-edged sword. While offering rich training material, they also demand substantial computational and storage resources. In this work, we analyze dataset pruning as a solution to these challenges. We introduce a novel approach that reduces a dataset to a core-set of training samples, selected based on their loss values as determined by a simple pre-trained SR model. By focusing the training on just 50% of the original dataset, specifically on the samples characterized by the highest loss values, we achieve results comparable to or even surpassing those obtained from training on the entire dataset. Interestingly, our analysis reveals that the top 5% of samples with the highest loss values negatively affect the training process. Excluding these samples and adjusting the selection to favor easier samples further enhances training outcomes. Our work opens new p
    
[^470]: DWA：图像超分辨率的差分小波放大器

    DWA: Differential Wavelet Amplifier for Image Super-Resolution

    [https://arxiv.org/abs/2307.04593](https://arxiv.org/abs/2307.04593)

    差分小波放大器（DWA）为基于小波的图像超分辨率引入了新的模块，通过利用两个卷积滤波器的差异改进了特征提取，强调了局部对比度并抑制了常见噪声，从而在经典超分辨率任务中取得了明显的改进。

    

    这项工作介绍了差分小波放大器（Differential Wavelet Amplifier，DWA），这是一个用于基于小波的图像超分辨率（SR）的插入模块。DWA激发了一种近来受到较少关注的方法，即离散小波变换（DWT）。DWT实现了一种高效的图像表示方式，用于SR，并将其输入的空间区域减小了4倍，模型大小和计算成本，将其作为可持续ML的一种具有吸引力的方法。我们提出的DWA模型通过利用两个卷积滤波器之间的差异来改进基于小波的SR模型，在小波域中精炼相关特征提取，强调局部对比度并抑制输入信号中的常见噪声。我们通过将其整合到现有的SR模型中（如DWSR和MWCNN），展示了其有效性，并在经典SR任务中展示了明显的改进。此外，DWA使得DWSR和MWCNN直接应用于输入图像空间，减少了

    arXiv:2307.04593v1 Announce Type: cross  Abstract: This work introduces Differential Wavelet Amplifier (DWA), a drop-in module for wavelet-based image Super-Resolution (SR). DWA invigorates an approach recently receiving less attention, namely Discrete Wavelet Transformation (DWT). DWT enables an efficient image representation for SR and reduces the spatial area of its input by a factor of 4, the overall model size, and computation cost, framing it as an attractive approach for sustainable ML. Our proposed DWA model improves wavelet-based SR models by leveraging the difference between two convolutional filters to refine relevant feature extraction in the wavelet domain, emphasizing local contrasts and suppressing common noise in the input signals. We show its effectiveness by integrating it into existing SR models, e.g., DWSR and MWCNN, and demonstrate a clear improvement in classical SR tasks. Moreover, DWA enables a direct application of DWSR and MWCNN to input image space, reducing 
    
[^471]: 少样本学习与单样本学习的解密

    Demystification of Few-shot and One-shot Learning

    [https://arxiv.org/abs/2104.12174](https://arxiv.org/abs/2104.12174)

    该论文为少样本学习和单样本学习建立了基于高维空间内在特性的数学理论基础，并揭示了此类学习方案可能成功的条件。

    

    近年来，少样本学习和单样本学习一直是活跃且深入研究的主题，越来越多的证据表明少样本学习算法在实践中得到了成功的实现和应用。经典统计学习理论并不能充分解释为什么少样本或单样本学习是可能的，因为传统的泛化界限通常需要大量训练和测试样本才具有意义。这与众多成功的单样本和少样本学习系统及应用实例形成了鲜明对比。在这项工作中，我们为单样本和少样本学习理论提供了数学基础，并揭示了此类学习方案可能取得成功的条件。我们的理论基于高维空间的内在特性。我们证明，如果学习机器的环境决策空间或潜在决策空间足够高维，那么一大类……

    arXiv:2104.12174v3 Announce Type: replace-cross  Abstract: Few-shot and one-shot learning have been the subject of active and intensive research in recent years, with mounting evidence pointing to successful implementation and exploitation of few-shot learning algorithms in practice. Classical statistical learning theories do not fully explain why few- or one-shot learning is at all possible since traditional generalisation bounds normally require large training and testing samples to be meaningful. This sharply contrasts with numerous examples of successful one- and few-shot learning systems and applications.   In this work we present mathematical foundations for a theory of one-shot and few-shot learning and reveal conditions specifying when such learning schemes are likely to succeed. Our theory is based on intrinsic properties of high-dimensional spaces. We show that if the ambient or latent decision space of a learning machine is sufficiently high-dimensional than a large class of
    
[^472]: 关于时态知识图补全的综述：分类、进展和前景展望

    A Survey on Temporal Knowledge Graph Completion: Taxonomy, Progress, and Prospects. (arXiv:2308.02457v1 [cs.AI])

    [http://arxiv.org/abs/2308.02457](http://arxiv.org/abs/2308.02457)

    这篇论文是关于时态知识图补全的综述，主要介绍了该领域的分类、进展和前景展望。由于新知识的不断涌现、提取结构化信息的算法不足以及源数据集中信息的缺失，时态知识图往往不完整。因此，时态知识图补全任务越来越受关注，旨在基于可用信息预测缺失项。

    

    时间特征在大量知识中明显可见，这突显了时态知识图在学术界和工业界中的关键作用。然而，时态知识图往往因为三个主要原因而不完整：新知识的不断出现，从非结构化数据中提取结构化信息的算法的不足，以及源数据集中信息的缺失。因此，时态知识图补全任务引起了越来越多的关注，旨在基于可用信息预测缺失项。本文对时态知识图补全方法及其细节进行了全面的综述。具体而言，本文主要由三个部分组成，即1）背景，涵盖了时态知识图补全方法的基础知识，训练所需的损失函数，以及数据集和评估协议；2）插值，用于估计和预测缺失的元素或元素集合

    Temporal characteristics are prominently evident in a substantial volume of knowledge, which underscores the pivotal role of Temporal Knowledge Graphs (TKGs) in both academia and industry. However, TKGs often suffer from incompleteness for three main reasons: the continuous emergence of new knowledge, the weakness of the algorithm for extracting structured information from unstructured data, and the lack of information in the source dataset. Thus, the task of Temporal Knowledge Graph Completion (TKGC) has attracted increasing attention, aiming to predict missing items based on the available information. In this paper, we provide a comprehensive review of TKGC methods and their details. Specifically, this paper mainly consists of three components, namely, 1)Background, which covers the preliminaries of TKGC methods, loss functions required for training, as well as the dataset and evaluation protocol; 2)Interpolation, that estimates and predicts the missing elements or set of elements th
    
[^473]: 一种融合估计和规划实现探索的最大化目标函数的在线强化学习方法

    One Objective to Rule Them All: A Maximization Objective Fusing Estimation and Planning for Exploration. (arXiv:2305.18258v1 [cs.LG])

    [http://arxiv.org/abs/2305.18258](http://arxiv.org/abs/2305.18258)

    提出一种在线强化学习方法Maximize to Explore (MEX)，只需优化一个无约束的目标函数，自动平衡探索和利用，实现次线性遗憾。

    

    在在线强化学习中，平衡探索和利用对于以有效的方式找到最优策略至关重要。为了实现这一目标，现有的在线强化学习算法通常包括三个组成部分：估计、规划和探索。然而，为了应对通用函数逼近器，在大多数情况下都需要使用不切实际的算法组件来激励探索，例如数据相关的级别集内优化或繁琐的采样过程。为了解决这一挑战，我们提出了一种易于实现的强化学习框架，称为Maximize to Explore (MEX) ，它只需要无约束地优化一个集成了估计和规划组件的单一目标函数，同时自动平衡探索和利用。理论上，我们证明了对于马尔可夫决策过程的通用函数逼近，MEX实现了一个次线性的遗憾，进一步：

    In online reinforcement learning (online RL), balancing exploration and exploitation is crucial for finding an optimal policy in a sample-efficient way. To achieve this, existing sample-efficient online RL algorithms typically consist of three components: estimation, planning, and exploration. However, in order to cope with general function approximators, most of them involve impractical algorithmic components to incentivize exploration, such as optimization within data-dependent level-sets or complicated sampling procedures. To address this challenge, we propose an easy-to-implement RL framework called \textit{Maximize to Explore} (\texttt{MEX}), which only needs to optimize \emph{unconstrainedly} a single objective that integrates the estimation and planning components while balancing exploration and exploitation automatically. Theoretically, we prove that \texttt{MEX} achieves a sublinear regret with general function approximations for Markov decision processes (MDP) and is further 
    
[^474]: 使用单调算子理论进行三层和多层优化

    Trilevel and Multilevel Optimization using Monotone Operator Theory. (arXiv:2105.09407v2 [math.OC] UPDATED)

    [http://arxiv.org/abs/2105.09407](http://arxiv.org/abs/2105.09407)

    该论文提出了一个基于不动点理论的自然一阶算法，用于解决通用的多层优化问题，并分析了其在不同参数区间下的收敛性和收敛速度。

    

    我们考虑一类相当通用的多层优化问题，其中一个凸目标函数需要在满足嵌套凸优化问题的最优性约束下进行最小化。作为特例，我们考虑了一个三层优化问题，其中两个较低层的目标包括平滑项和非平滑项的求和。基于不动点理论和相关论证，我们提出了一种自然的一阶算法，并分析了在几个参数区间下的收敛性和收敛速度。

    We consider rather a general class of multi-level optimization problems, where a convex objective function is to be minimized subject to constraints of optimality of nested convex optimization problems. As a special case, we consider a trilevel optimization problem, where the objective of the two lower layers consists of a sum of a smooth and a non-smooth term.~Based on fixed-point theory and related arguments, we present a natural first-order algorithm and analyze its convergence and rates of convergence in several regimes of parameters.
    

