# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Silent Influence: How Minimal Inter-Agent Context Shapes LLM Behavior](https://arxiv.org/abs/2612.51184) | 仅凭一句告知评分模型其先前收到过低评分的话，就会使其在94%的匹配任务上显著降低打分，证明极少量智能体间上下文就足以实质性地改变大语言模型的行为。 |
| [^2] | [Sapience: A Hybrid Architecture for Long-Context Reasoning and Continual Learning](https://arxiv.org/abs/2612.51130) | Sapience提出将可替换的transformer读取器与持久化、版本化的事实存储相结合的混合架构，用约700个精选token取代近百万token的原始上下文，将3跳推理准确率从34.4%提升至66.7%，并在2M至1B token的规模范围内保持约82%的选择性能，兼顾长上下文推理与持续学习。 |
| [^3] | [LaFree World Model: Label-Free Pretraining for Action-Conditioned JEPA World Models](https://arxiv.org/abs/2612.51122) | LaFreeWM 提出了一种无标签预训练方法，利用逆向模型生成的离散变化编码代替动作标签来训练动作条件化的 JEPA 世界模型，仅需 1% 的动作标签即可在四个基准上达到 75% 的规划成功率，超越使用全部标签训练的基线方法。 |
| [^4] | [Understanding State Tracking in Multimodal LLMs: A Study of Final-State Sufficiency in Graph Reasoning](https://arxiv.org/abs/2612.51117) | 本文提出“最终状态充分性”这一新概念，并通过匹配历史序列的对照实验，研究多模态大语言模型在图推理状态跟踪中的答案分布是否真正仅取决于最终状态而非更新顺序。 |
| [^5] | [Modeling Longitudinal Patient States with an EHR World Model](https://arxiv.org/abs/2612.51114) | 该论文提出了超过10亿参数的EHR世界模型EHR-State，通过结合语义感知事件分词器与因果Transformer，从纵向电子健康记录中学习可迁移的患者状态表示，在150个临床任务中的110个上取得了最佳AUROC。 |
| [^6] | [Sign-Symmetric Perturbation Credit for RLVR: Reward-Free Neutrality and Conflict Reasoning Without CoT Grading](https://arxiv.org/abs/2612.51113) | 该论文证明零奖励无偏定理（符号对称性是条件优势中立性的充要条件），并提出符号对称冻结参考扰动信用分配方法（Premise-Lift RLVR），在无需CoT评分、额外rollout或额外权重的情况下解决了RLVR在扰动前提下的信用分配失效与负样本熵爆炸问题。 |
| [^7] | [Forgetting Is the Easy Part: What Continual Learning Actually Requires, from Corrections to Shared Memory](https://arxiv.org/abs/2612.51103) | 该研究通过系统实验发现，在语言模型持续学习中，通过重放先前知识来防止遗忘是相对容易的部分（可将遗忘率从50-94%降至4-18%），而真正困难的是让模型学习到事实已发生变化并正确应用这一变化。 |
| [^8] | [Same Procedure, Different Rules: Continuous Error-Driven Adaptation Across Contexts](https://arxiv.org/abs/2612.51092) | 提出范围化错误修复图（SERG），通过工作流图与错误-修复图两个知识图谱在不更新模型权重的情况下实现跨组织的持续错误驱动适应，并配套发布企业基准OrgWorld，在三种LLM骨干上比最强基线提升4.2–15.0个百分点。 |
| [^9] | [Understanding the Principles and Techniques of Efficient LLM Inference](https://arxiv.org/abs/2612.51084) | 本文系统分析了计算与内存流量对CPU、GPU及异构系统上LLM推理的影响，建立了预填充与解码阶段之间处理器切换的交接阈值理论，并刻画了输出长度预测误差和吞吐量不确定性下策略保持最优的条件。 |
| [^10] | [Retrieve, Expand, Decide: A Modular Design Framework for Long-Term Memory Access](https://arxiv.org/abs/2612.51072) | RED框架将长期记忆访问模块化为检索、扩展、决策三个可复用单元，通过分阶段评估重新设计HippoRAG 2和SimpleMem，在问答性能超越原系统的同时将API成本削减超过92%，且三模块主效应可解释88.8%的交付方差。 |
| [^11] | [Evolving Physics Simulators via Next-Frame Prediction with Agent Swarms](https://arxiv.org/abs/2612.51061) | 该论文提出用智能体集群替代梯度下降，通过最小化真实机器人视频的下一帧预测误差来自动重写并进化物理模拟器的源代码，进化出的模拟器在像素指标和AI评判偏好上显著超越了64B参数的Cosmos 3 Super视频世界模型。 |
| [^12] | [Fighting Goodhart's Law: Measuring Generalization Surprise in AI](https://arxiv.org/abs/2612.51058) | 提出泛化惊讶度指标，衡量AI系统在新问题上的表现与人们基于已有评估结果的预期之间的差距，从而识别真正泛化能力强的系统、惩罚无法泛化的虚高性能，并发现令人惊讶的失败。 |
| [^13] | [Peacodec: Automatic Compressor Discovery with AI](https://arxiv.org/abs/2612.51042) | Peacodec是一个开源AI工具，通过多会话递归自我改进（MS-RSI）工作流程自动发现专家级数据压缩器，在传感和科学数据压缩任务上以约10美元的低成本全面超越最强基线及JPEG XL、Opus等专家设计的编解码器。 |
| [^14] | [When Does Prediction Help Planning? A Survey of World Models for Language Agents](https://arxiv.org/abs/2612.51004) | 该综述通过对126项语言智能体世界模型研究和1431组成对比较的元分析发现，预测准确性与下游任务性能仅在75%的情况下一致，当预测差距较小时一致性更降至57%，表明预测保真度并不能可靠地指导世界模型的选择。 |
| [^15] | [SuperMem: Omni-Native Super-Hypergraph Memory for LLM Agents](https://arxiv.org/abs/2612.51000) | SuperMem提出了一种全模态原生的超级超图记忆框架，通过一级超边绑定文本与原生媒体、二级情节超边组织单元，并配合联合跨模态召回与保守合并更新机制，解决了LLM智能体长期记忆中存储模态坍塌、召回模态鸿沟以及更新中重复与修订的三大难题，且无需额外LLM调用。 |
| [^16] | [OmniPlex-RL: Context Compaction for Native Omni-Modal Agentic Reinforcement Learning](https://arxiv.org/abs/2612.50992) | 提出OmniPlex-RL，一个通过单次rollout强化学习训练的原生全模态智能体，利用预填满前的分段上下文压缩、带媒体重开调用的全模态超图记忆和按模态移动批次基线，解决了窗口饱和、证据丢失与跨折信用分配三大难题，在十二个基准测试中取得领先。 |
| [^17] | [From Pixels to Features: Rethinking Visual Compression for Multimodal Embeddings](https://arxiv.org/abs/2612.50987) | 该论文提出了一种无需训练的视觉压缩方法 DuaCE，通过像素级的自适应分辨率调整与特征级的局部特征摘要和互补标记选择，在统一的视觉标记预算下显著降低多模态嵌入模型的编码开销。 |
| [^18] | [Before Declaring a Winner in LLM Evaluation: The Power Limits of Two Aggregate Scores](https://arxiv.org/abs/2612.50984) | 论文从理论和实验上证明，仅凭两个模型在基准测试中的聚合分数无法可靠判定真正获胜者，而只需额外报告一个不一致计数即可通过配对检验（如McNemar检验）显著提升识别获胜者的统计功效。 |
| [^19] | [Robust-RSI: Fault Repair in Autonomous Model Training for Recursive Self-Improvement](https://arxiv.org/abs/2612.50976) | 提出了Robust-RSI基准，通过116个可执行训练环境发现：智能体在自主模型训练中的性能自我改进并不能可靠地带来对继承流水线中故障的自我修复。 |
| [^20] | [Physical RSI Gym: An Evaluation Framework for Physical Recursive-Self-Improvement](https://arxiv.org/abs/2612.50975) | 该论文提出了Physical RSI Gym，一个将物理递归自我改进方法与底层基础设施解耦的统一评估框架，集成了七种RSI方法和三个机器人基准，并通过统一评估协议刻画自我改进的增益、可持续性与不稳定性。 |
| [^21] | [Decision Boundaries and Selective Risk in Reasoning Verification](https://arxiv.org/abs/2612.50972) | 该研究从理论上证明，在推理验证器的风险-覆盖率优化中，对分数的重排序（而非阈值移动）是降低选择性风险和AURC的主导因素，在两个模型族上可解释79.5%–98.3%的AURC降低。 |
| [^22] | [Tangra: Adaptive Bidirectional Activation Compression for Attention-FFN Disaggregated MoE Serving](https://arxiv.org/abs/2612.50965) | Tangra针对注意力-FFN分离式MoE服务提出自适应双向激活压缩，通过双向边界编解码器Riptide和在线按步骤分桶的速率控制器，根据传输方向与服务步骤动态选择边界精度，从而降低通信延迟。 |
| [^23] | [Verifying the Verifiers: A Calibrated Audit of 15 Agent Benchmarks](https://arxiv.org/abs/2612.50941) | 该论文提出经过校准的审计智能体 Verifier²，对AI实验室所引用的15个智能体基准进行审计，发现其中17%至96%的任务存在经确认的严重评分缺陷，揭示了智能体基准验证器的可靠性问题。 |
| [^24] | [Forecasting Short-Budget Reasoning Accuracy: Grid Artifacts, Extrapolation Limits, and Readout Sensitivity](https://arxiv.org/abs/2612.50924) | 该论文证明仅用四个短预算锚点即可拟合曲线以预测推理准确率，但外推能力存在极限，且读取方式（如强制作答、沙箱对自测的处理）对测得的预算增益影响巨大，甚至可使增益正负号反转。 |
| [^25] | [When Agents Make Sensitive Access Necessary: Credit Assignment for Least-Privilege Tool Use](https://arxiv.org/abs/2612.50914) | 提出EarliestBlame方法，通过重放工具执行来定位智能体失去“无需敏感访问即可完成任务”路径的时刻，并为预防损失与事后恢复构建独立偏好，从而改进最小特权工具使用中的信用分配。 |
| [^26] | [Back from the Future: Simulation-Grounded Foresight for Consequential Decisions with LLM Agents](https://arxiv.org/abs/2612.50913) | 该论文提出 Forescape，一个可插拔的决策支持层，通过基于模拟的前瞻性洞察向用户展示大语言模型智能体提议的潜在下游后果与备选方案，从而帮助用户在涉及重大后果的决策中实现更有意义的人类监督。 |
| [^27] | [More Than Meets the Eye: Measuring Logical Reasoning Beyond a Single Accuracy](https://arxiv.org/abs/2612.50908) | 本文提出行为可靠性评估框架 ReliLogic，通过逻辑等价表示集与逻辑保持/逻辑改变干预集，超越单一准确率，从跨表示可靠性、选择性逻辑响应等维度衡量大语言模型逻辑推理的可靠性。 |
| [^28] | [Free a Few, Lock the Rest: Fast Rescheduling under Dense Plant Rules with LLM-Written Selectors](https://arxiv.org/abs/2612.50905) | 该论文提出RepairBench基准和Scoped Repair方法，由LLM编写选择器释放少量工序并锁定其余工序，在密集工厂规则约束下实现秒级快速修复受干扰的生产排程，而经典右移方法完全无法解决此类问题。 |
| [^29] | [Whose Line Is It Anyway? LLM-Mediated Interaction Design in Dramamancer](https://arxiv.org/abs/2612.50896) | 该论文通过 8 个月公开部署与 2 个月的第一人称参与研究，刻画了 LLM 驱动交互叙事平台 Dramamancer 中“人类创作、LLM 呈现”叙事的解释性不确定性，并总结出作者应对这种不确定性的两类策略：使用确定性工具规避不确定性，以及动态调整试图控制的风格、范围与抽象层次。 |
| [^30] | [To Wait or Not to Wait: When Timely Replies Matter for Interactive Agents](https://arxiv.org/abs/2612.50894) | 该论文形式化了交互式LLM智能体中“等待还是延迟回复”的决策边界，提出回复不变性、用户修复和评分粒度三个门控因素刻画等待的效用，并证明精确反事实剪枝可在零决策变化下削减过半的等待。 |
| [^31] | [CAPRE: Counterfactual-Augmented Path-Based Reasoning for Extrapolative Link Prediction on Temporal Knowledge Graphs](https://arxiv.org/abs/2612.50890) | 提出CAPRE框架，通过基于路径的推理结合反事实负样本采样，实现时序知识图谱上具有泛化能力的外推链接预测。 |
| [^32] | [CulturalScenes: Do Image Generators Respect Local Cultural Norms?](https://arxiv.org/abs/2612.50873) | 该论文提出了CulturalScenes基准，通过七个国家共1,290个匹配提示对来评估文本到图像生成模型是否尊重当地文化规范，发现不同模型对请求描绘违反文化规范内容的响应比例差异显著（52.6%-76.9%）。 |
| [^33] | [Looking for Trouble: Review Suggestions Help People Catch AI-Generated Video, but Make Them Suspect Real Ones](https://arxiv.org/abs/2612.50865) | 该研究开发了一款不给结论、只标注视频可疑区域的辅助工具，发现人工提示能提升对AI生成视频的识别准确率，但会让人们错误怀疑真实视频，且自动化检测器提示和延迟提示均无法消除这一“宁可疑假”的偏见。 |
| [^34] | [Splice: Vision-Language Models Share Perception, Not Reasoning](https://arxiv.org/abs/2612.50862) | Splice揭示视觉-语言模型之间共享感知表征但无法共享推理计算，据此提出仅将源模型前三分之一层的隐藏状态经线性映射注入目标模型并让目标自主完成后续推理的方法，使8B目标模型在视频问答上保留79-97%的观看视频性能增益，且一个2B源模型可同时服务四个目标模型。 |
| [^35] | [AMIS: Advanced Metadata Intelligent System](https://arxiv.org/abs/2612.50827) | AMIS是一个基于大语言模型的智能助手，它将CAO_CRM本体作为推理结构本身，帮助人文研究者为缺乏内在元数据的文学和历史文物自动生成丰富的元数据描述。 |
| [^36] | [The Language Model Proposes, the Swarm Refines: Automated Design of Optimization Algorithms](https://arxiv.org/abs/2612.50818) | 该论文提出SwarmRefine框架，让语言模型只负责提出优化算法，而由无需调用模型的智能体群体（每个CPU核心一个）负责修复、测试与参数搜索来精炼算法，在相同模型调用次数下于5维BBOB基准上比LLaMEA高出最高22%的性能。 |
| [^37] | [Graph-in-the-loop inference decouples graph fidelity from language-model scale at two model sizes](https://arxiv.org/abs/2612.50801) | 循环内图推理通过知识图谱边约束候选答案并引入空集弃权机制，使120亿参数的模型即可完全消除无图谱依据的临床结果预测，性能超过310亿参数的传统语言模型和检索增强生成方法。 |
| [^38] | [Agreement Is Not Enough: Model-Refined Segmentation Benchmarks Can Favor the Refiner's Family](https://arxiv.org/abs/2612.50800) | 论文揭示了一个关键陷阱——即使模型精修的分割基准标注更接近细致的人工标注，该基准仍可能系统性偏向精修模型自身家族（如 SAM 修复 COCO 后消除了 12 处排名反转却引入了 13 处全部偏向 SAM 同族模型的新反转），因此仅凭标注一致性无法判断基准改进的公正性。 |
| [^39] | [FRAC: Global-Local Evidence Fusion With Relation-Aware Signed Residual Correction for Low-Altitude Referring Remote Sensing Image Segmentation](https://arxiv.org/abs/2612.50793) | 提出FRAC两阶段框架，通过将全局-局部证据融合与关系感知符号残差校正解耦，仅增加1.37M参数即可纠正全局与局部预测共同的决策错误，显著提升低空无人机遥感图像指代分割的精度。 |
| [^40] | [Robustness from Execution Structure in Learning-Augmented Non-Clairvoyant Scheduling](https://arxiv.org/abs/2612.50772) | 本文提出“服务包络”这一执行结构概念，证明在单机加权完工时间调度中，所有遵守该包络的非空转执行具有精确的 2√β 最坏情况比率，从而独立于预测的训练或更新方式刻画了鲁棒性保证。 |
| [^41] | [PURGE: Extreme MoE Pruning via Joint Reconstruction with Functional Token Weighting](https://arxiv.org/abs/2612.50731) | PURGE是一种考虑原生重新路由与门控归一化的重建驱动式MoE专家剪枝方法，通过功能令牌加权平衡推理与回答令牌的重建，实现极端剪枝下模型性能的高保持。 |
| [^42] | [LFO-BTG: A Symbolic Connection Approach for Decoupling Probabilistic VLM Planning and Execution via First-Principles Skills and Typed Behavior Trees](https://arxiv.org/abs/2612.50728) | 该论文提出LFO-BTG，用单一模型无关的VLM智能体生成类型化行为树，结合第一性原理技能与LfO习得的参数，将概率性VLM规划与确定性执行解耦，摆脱了端到端VLA模型高数据成本、非确定性和微调需求的限制。 |
| [^43] | [Beyond First-Success Stopping: Unbiased Estimation of Pass@k Curves](https://arxiv.org/abs/2612.50708) | 本文提出 SeqPass 方法，允许在首次成功之后继续采样或提前停止，并通过端点覆盖定理给出在部分首次成功时间不可观测时对 pass@k 曲线进行无偏估计的充分条件。 |
| [^44] | [Verifiable autonomous experimentation across virtual and physical laboratories](https://arxiv.org/abs/2612.50691) | 该论文提出了Agent-Driven Lab（ADL）平台，为科学智能体提供仿真与物理仪器的统一接口，使其无需修改代码即可在虚拟环境中优化实验方案并在真实实验室执行，并通过基于原始仪器数据的强化学习将模型在保留仿真任务上的得分提升35.9%。 |
| [^45] | [Pareto Optimization with Agents: A Comparison of Reward Representations in Two Materials Design Tasks](https://arxiv.org/abs/2612.50677) | 本文系统比较了标量化分数、多目标向量、LLM文本反馈及向量与文本组合等不同奖励表示形式对LLM智能体在两个材料设计任务中探索帕累托前沿的性能影响。 |
| [^46] | [Supervise What You Certify: Stop-Harm Prediction for Early Stopping in Reasoning Models](https://arxiv.org/abs/2612.50663) | 本文提出 StopHarm 方法，直接监督“停止损害”事件（即早停导致答错而完整推理本可答对），使推理模型早停的学习目标与认证损失对齐，从而在节省推理成本的同时限制准确率损失。 |
| [^47] | [What Benchmarks Measure and What They Miss: LLM Evaluation as Technical and Governance Infrastructure](https://arxiv.org/abs/2612.50644) | 本综述系统梳理了大语言模型基准从标准NLP任务到复杂推理与现实问题的演进，揭示饱和、数据污染及评估设置敏感性等持久问题，并指出主流排行榜在基准选择与评估协议上的差异，主张将LLM评估视为技术与治理基础设施加以建设。 |
| [^48] | [General-purpose multimodal LLMs directly tackle diverse spatiotemporal transcriptomics tasks](https://arxiv.org/abs/2612.50643) | 通用多模态大语言模型在不借助专门工具模型和开源代码的情况下，仅凭图表即可直接完成38项单细胞、空间和时空转录组学分析任务，涵盖细胞识别、脑切片解剖学排序、组织图谱重建以及细胞分裂早期信号检测。 |
| [^49] | [EasyMem: Making Long-Term Conversational Memory Easier for Smaller Language Models](https://arxiv.org/abs/2612.50633) | EasyMem通过将逐字存储、检索控制和形式验证交给确定性模块，让小型语言模型（1.7B-4B）以更简单可靠的方式实现长期对话记忆，在50次对比中有39次超越了五种已发表的记忆系统和原始轮次检索。 |
| [^50] | [Closing the Loop on Formal GPGPU Repair: From Failing Workloads to Bit-Exact Execution](https://arxiv.org/abs/2612.50579) | 论文提出以定理证明驱动的形式化修复为核心、辅以工作负载驱动的验证闭环，将原本无法运行任何神经网络推理的开源RISC-V SIMT GPGPU（Ventus）修复为能够位精确地完成全部三个神经网络推理链（102个内核、381M周期）的可工作系统。 |
| [^51] | [Enumerating the Maximal Reasons of Tree Ensembles: Complexity and an Anytime Tableau](https://arxiv.org/abs/2612.50564) | 该论文研究树集成解释中枚举全部“最大原因”（不可再扩大的充分盒子）这一开放问题，刻画了其计算复杂性——验证列表完备性属于 coNP 而识别单个最大原因是 D^P-完全的——并提出了一种任意时刻可停的表格算法。 |
| [^52] | [FlemingBench: How Many Scientific Discoveries Are Our AI Agents Missing?](https://arxiv.org/abs/2612.50532) | 提出了FlemingBench基准，用于量化AI智能体在科学任务中超越原始任务的额外发现能力，结果显示八个主流AI智能体的平均“超任务发现”得分仅14.0%，即约86%的潜在科学发现被AI智能体遗漏。 |
| [^53] | [The Turandot Protocol for Self-Renewing Reasoning Benchmarks](https://arxiv.org/abs/2612.50506) | 提出Turandot自我更新评估协议，让语言模型通过“既出题又解题”的方式持续生成更具挑战性的推理基准，并验证了模型解题能力与其出题难度之间的强相关性。 |
| [^54] | [DuplexBridge: Enabling Full-Duplex GUI Interaction with Turn-Based Large Multimodal Models](https://arxiv.org/abs/2612.50494) | DuplexBridge 在客户端与规划 API 之间引入一个小型微调的原生全双工模型作为交互层，将持续观察与按需规划解耦，使基于轮次式 API 的大型多模态模型也能实现全双工 GUI 交互，并支持在规划过程中实时观察进展和接受用户纠正。 |
| [^55] | [Checking Clinical Risk Models for Directional Reversals and Incompatible Nested Outcomes](https://arxiv.org/abs/2612.50454) | 该研究提出了两种患者内部一致性检查方法（方向性逆转与不相容的嵌套结果概率），系统评估了七类临床风险模型，发现回归模型和单调约束的梯度提升树产生的逻辑矛盾远少于无约束树模型和表格基础模型。 |
| [^56] | [The Materials Scientist Agent: Reinforcement Learning for Crystal Discovery](https://arxiv.org/abs/2612.50434) | 该论文开发了一个基于大语言模型的材料科学家智能体，通过强化学习训练40亿参数模型进行有针对性的晶体搜索，将稳定、独特且新颖结构的发现率相比监督微调提高了近一倍。 |
| [^57] | [TARJMAN: An Algerian Dialect to Modern Standard Arabic Translation Corpus and Models](https://arxiv.org/abs/2612.50431) | 该论文构建了一个包含35,287对句子、约90%人工翻译的阿尔及利亚方言（达里贾语）-现代标准阿拉伯语平行语料库TARJMAN，并通过微调AraT5等四个模型实现了方言到标准语的翻译，其中AraT5表现最佳。 |
| [^58] | [Arena-OM: Agent Harness for Ontology Matching Evaluation](https://arxiv.org/abs/2612.50420) | Arena-OM是一个基于大语言模型智能体的本体匹配评估平台，通过函数调用、模型上下文协议（MCP）和技能机制实现自动化、统一的OM系统公平评估。 |
| [^59] | [Adapt, Then Certify: Stage-Decoupled Selective Prediction with Knowledge Graph Foundation Models on Unseen Graphs](https://arxiv.org/abs/2612.50418) | 该论文提出“先适应后认证”的阶段解耦选择性预测框架，先用预训练目标对未见图进行无标签适应，再用部分标签预算验证模型高置信答案的准确性并拟合排序线性门控，最后通过独立标签校准的保形选择返回错误率有上界的答案子集。 |
| [^60] | [ClawDojo: Safe, Programmable Defense Testing for Personal Agents](https://arxiv.org/abs/2612.50412) | 提出了ClawDojo——一个能在未经修改的个人智能体上安全运行真实防御代码的可编程测试平台，它通过标注工具结果来源、分别评分任务完成与攻击成功，系统评估了五种模型上11种防御配置的有效性与效用代价。 |
| [^61] | [More Steps Do Not Help: Overcoming Sampling Bias in Time-Series Diffusion Models](https://arxiv.org/abs/2612.50395) | 该论文发现时间序列扩散模型的采样偏差源于采样状态偏离统计特性已知的加噪训练数据，并提出前向边缘校准（FMC/FMC+）方法，在不需重新训练或额外网络评估的情况下将 Context-FID 显著降低59%至74%。 |
| [^62] | [On the Hidden Geometry and Minimax Regret in Stochastic Bandit Convex Optimization](https://arxiv.org/abs/2612.50388) | 该论文刻画了一类“墙”型随机 bandit 凸优化损失的隐几何，并对任意固定的 ℓ_p 范数确定了精确到常数的极小极大期望遗憾率 d^{1+2/(3·max{p,2})}·√n，揭示了墙的范数选择如何决定遗憾对维度 d 的依赖——例如欧氏墙给出 d^{4/3}·√n 阶，而无穷范数墙的遗憾阶更低。 |
| [^63] | [PAREX: Gold-Free Answer-Preserving Early Exit for Reasoning Models](https://arxiv.org/abs/2612.50363) | PAREX 提出了一种无需黄金标注的推理模型提前退出框架，通过在线训练由精确端点比较和可复用代理标签监督的紧凑轨迹预测器，并结合对数阈值控制器，在保证最终答案不变的前提下有效消除长思维链推理中的冗余计算。 |
| [^64] | [LLM Reasoning within Hierarchical Task Planning for UAV Teams under Unreliable Communication](https://arxiv.org/abs/2612.50345) | 该论文提出SPARTAN分散式框架，将大语言模型推理嵌入无人机团队的共享分层任务树规划中，使无人机编队在通信不可靠条件下无需冗长自然语言消息即可实现可靠协同规划。 |
| [^65] | [Benchmarking vision-language models for coding iRAP road attributes from street imagery](https://arxiv.org/abs/2612.50339) | 本文提出了一种以基线调整技能分数为核心的不平衡感知评估协议，并证明本地微调的开源视觉语言模型在从街景图像自动化编码iRAP道路安全属性方面比监督式视觉模型更准确且跨区域迁移能力更强。 |
| [^66] | [Ontology World Models](https://arxiv.org/abs/2612.50332) | 本文提出本体世界模型（OWM）框架，将本体从数据与知识的语义层重新定位为智能体可访问世界的显式模型，并通过世界词汇、世界语法和世界语义三个互补层次显式刻画实体、可行动作、约束与含义，以提升 LLM 智能体在外部环境中的可靠性。 |
| [^67] | [The AI Co-Educator: A Framework and Guide for Verification in Machine Learning Higher Education](https://arxiv.org/abs/2612.50306) | 该论文提出“AI 共同教育者”框架，通过将学期工作流程与验证契约相结合，训练学生验证机器学习结果（如检测数据泄漏）的能力，并借助对闭源和开放权重模型的压力测试，帮助教师在作业发布前完善作业规范和评分标准。 |
| [^68] | [AgentBridge: Efficient State Synchronization in Cloud-Edge Agent Systems](https://arxiv.org/abs/2612.50305) | AgentBridge通过动态决定云边智能体之间同步什么信息、何时同步，将状态表示与事件驱动的执行控制相结合，实现知情的任务委派和及时干预，使任务成功率最高提升22.8%、平均完成时间最高缩短50.8%。 |
| [^69] | [EchoAlign: Learning Personalized Style from Parts to Whole](https://arxiv.org/abs/2612.50284) | EchoAlign 提出了一种两阶段偏好学习方法，在冻结语言模型主干的前提下，将个性化风格偏好逐步编码为紧凑的软提示，实现了从单个风格属性到完整风格偏好的高效适配与复用。 |
| [^70] | [Procedo: Learning Process References from Passing Runs to Evaluate Computer-Use Agents](https://arxiv.org/abs/2612.50281) | Procedo 提出了一种无需手写检查点的评估框架，通过从多个成功轨迹中自动学习参考状态机和里程碑，从路径经济性、路径贴合度和里程碑进展等角度评估计算机操作智能体达成目标的过程质量，而不仅仅判断任务成败。 |
| [^71] | [Safety $\times$ Security: AgentS$^2$Range for Evaluating Long-Horizon Cyber Attacks on Agent-based Systems](https://arxiv.org/abs/2612.50228) | AgentS²Range 是首个通过信息、控制、权限和状态依赖关系建模智能体安全失效与软件漏洞交互的基准，包含覆盖七个业务领域的 15 个多主机网络靶场和 33 个任务，用于评估针对基于智能体系统的长时程自主网络攻击。 |
| [^72] | [When Memory Misleads: Learning Task-Conditioned Applicability for Reliable Conversational Memory](https://arxiv.org/abs/2612.50226) | 提出任务条件适用性学习（TCAL），在去污染合成反事实数据上训练中间层分类分支，判定对话记忆的七种语用角色，从而过滤并标记因所有权、参与或修订变化而不再适用的记忆，弥补单纯语义相关性判断的不足。 |
| [^73] | [$\mu$AP: Feature Learning with Standard Attention in the Infinite-Width Limit](https://arxiv.org/abs/2612.50218) | 该论文提出广义最大特征学习原理（μAP），突破了μP中1/n注意力缩放的限制，使得Transformer在无限宽度极限下也能采用标准的1/√n注意力缩放实现有效的特征学习。 |
| [^74] | [E-CONAN Framework for Evaluating Textual Generative Models](https://arxiv.org/abs/2612.50213) | 该研究将最初面向文本简化的E-CONAN语义评估框架扩展至更广泛的生成式语言任务和多语言场景，通过基于大语言模型的文本蕴含判断来评估生成文本的语义一致性，并提供逻辑语义准确性与软逻辑语义准确性两个互补的评估指标。 |
| [^75] | [Superhuman AI for real-world multiplayer poker](https://arxiv.org/abs/2612.50198) | AlphaBelief是首个在筹码和规则可变的真实多人扑克环境中击败世界顶尖职业选手的AI，仅通过单个服务器上的自我对弈训练、不依赖任何人类数据，即可实时做出超人类水平的决策。 |
| [^76] | [SecondLook: Post-Hoc Self-Verification of Radiology Reports Generated by Vision-Language Models](https://arxiv.org/abs/2612.50182) | 该论文提出SecondLook事后自验证方法，在报告生成后利用同一模型的三种信号（该发现类型的历史表现、全新上下文的是/否复核、写作不确定性）对每个阳性发现进行验证，在不损失召回率的情况下显著降低大型视觉语言模型生成放射学报告中的无支持发现率。 |
| [^77] | [EvoCost: Cost-Effective Agents via Harness Self-Evolution](https://arxiv.org/abs/2612.50163) | EvoCost框架让智能体工具框架从执行经验中自我进化，自动识别并消除可跳过、折叠、批量化或重定向的不必要交互，在满足任务性能要求的同时显著降低LLM智能体的推理成本。 |
| [^78] | [X-CEED: eXplainable CAM-based Entropy framework for joint Estimation and Detection](https://arxiv.org/abs/2612.50161) | 该论文提出X-CEED——一个融合香农熵与CAM的可解释AI框架，可抑制低信息量特征、揭示深度学习JCESD对导频符号的依赖机制，并据此指导模型架构的高效压缩优化。 |
| [^79] | [GROVE: Guiding Diverse Exploration for Autonomous Scientific Problem Solving](https://arxiv.org/abs/2612.50156) | GROVE是一个三阶段自主研究框架，通过正交维度的初始探索空间构建、反馈驱动的候选筛选和协作智能体优化，解决了现有自主研究系统探索不足和过早收敛的问题。 |
| [^80] | [ReThink: Hierarchical Recurrent Thinking for Autonomous Research](https://arxiv.org/abs/2612.50127) | ReThink提出了一个层次化循环思维框架，通过“方向-问题-假设-机制-技术”五个抽象层的结构化研究轨迹以及兼具前向推理与反向归因能力的循环思维单元，解决了AI4AI系统中想法生成非结构化和奖励归因不足的难题，推动自主研究从局部优化迈向根本性方法论创新。 |
| [^81] | [FD-ToolBench: Benchmarking Full-Duplex Voice Agents Across Live Tool Calling and Asynchronous Result Delivery](https://arxiv.org/abs/2612.50110) | 提出了FD-ToolBench统一基准，通过1,420个实时对话场景首次对全双工语音智能体在实时工具调用和异步结果传递全生命周期中的七项核心决策进行联合评估，揭示了现有智能体在两个阶段间的显著能力差距及不同架构的独特失败模式。 |
| [^82] | [Suppressed LLM Behaviors Can Remain When Blind Audits Find Nothing](https://arxiv.org/abs/2612.50109) | 研究发现，被微调抑制的大语言模型行为即使在盲审中无法被察觉也依然存在于模型中，因为这些模型比从未拥有过该行为的对照模型用更少的训练步骤就重新学会了被抑制的习惯。 |
| [^83] | [Real-Time Video Super-Resolution on Smartphone GPUs: Mobile AI 2026 Challenge Report](https://arxiv.org/abs/2612.50103) | 本届Mobile AI 2026挑战赛报告展示了在智能手机GPU上实现实时视频超分辨率的竞赛成果，顶级方案可在骁龙8 Elite Gen 5（Adreno GPU）和天玑9500（Mali GPU）上以高达60 FPS的速度完成高质量4倍视频上采样至HD分辨率。 |
| [^84] | [Balancing Accuracy and Efficiency in Time Series Foundation Model Selection](https://arxiv.org/abs/2612.50098) | 提出成本感知时间序列选择器CATS，基于序列特征在运行任何模型之前决定需运行的模型，并通过置信机制灵活权衡成本与预测误差，同时仅在合成序列上训练以降低训练成本。 |
| [^85] | [Prefill-Only Inference-Cost Attacks and Defenses in Reasoning RAG via Conflict-Induced Hesitation](https://arxiv.org/abs/2612.50090) | 该论文提出从预填充阶段激活中提取两个近乎正交的“冲突诱发犹豫”（CIH）方向，无需解码完整响应或长度监督，即可在推理型RAG中预测并引导由注入段落引发的过长思维链，实现对推理成本攻击的跨模型攻击与防御。 |
| [^86] | [UniFlow-IAD: A Unified Multimodal Model for Industrial Anomaly Detection, Grounding, and Generation](https://arxiv.org/abs/2612.50087) | UniFlow-IAD 是一个仅用公开源类别数据训练的统一像素流多模态模型，无需目标域图像或测试时切换权重，即可同时完成工业异常检测（通过对称反事实生成流图）、缺陷定位以及缺陷修复编辑。 |
| [^87] | [Act Fast, Stop Right: Benchmarking Adaptive Action Batching in GUI Agents](https://arxiv.org/abs/2612.50070) | BatchBench是一个跨Linux、macOS和Windows的可复现GUI智能体基准测试，通过139对配对任务评估智能体自适应动作批处理能力（决定哪些步骤一起执行以及何时停止观察），发现大多数开源模型批处理过短且很少通过，闭源模型表现更好但违规率高，其中未经授权的修改是最常见的违规行为。 |
| [^88] | [RoboLesson: Closing the Learning Loop for Robot-Use Agents via Adaptive Curricula](https://arxiv.org/abs/2612.50057) | RoboLesson是一个自动化闭环学习系统，通过自适应课程诊断机器人使用智能体的弱点、按需生成针对性练习场景并更新模型，从而实现从仿真交互中可扩展的学习。 |
| [^89] | [Language model personas express traits despite attenuated person-situation dynamics](https://arxiv.org/abs/2612.50055) | 该研究发现，语言模型提示的人格角色虽能表达可识别的特质差异，但其人格状态分布更狭窄、更具社会期望性，且个体特异性的情境反应性明显减弱，无法像人类那样再现稳定的人-情境动态。 |
| [^90] | [Hidden Tokenization Tax in Masked Diffusion Language Models](https://arxiv.org/abs/2612.50054) | 该研究揭示了掩码扩散语言模型中的“隐藏分词代价”：训练与推理之间词内依赖可见性的错配是并行重建与顺序重建损失差距的主要来源，且更细粒度的分词会进一步扩大这一差距。 |
| [^91] | [ConCap: Constraint- and Capability-Aware Brain-Cerebellum Collaboration for Robotic Manipulation](https://arxiv.org/abs/2612.50045) | ConCap提出了一种约束与能力感知的脑-小脑协作框架，通过将任务需求表达为可测量约束、并利用条件能力模型评估技能的可靠满足能力，实现了机器人分层操作中更可靠的技能选择、交接规划与反馈控制。 |
| [^92] | [Routing by Block Summaries Can Miss High-Scoring Keys in Compressed Sparse Attention](https://arxiv.org/abs/2612.50036) | 该论文揭示压缩稀疏注意力中基于块摘要的路由会因摘要网格与路由网格不对齐而遗漏高评分键，并提出Axis16方法，通过在查询选择的坐标上对保留键评分并重排序候选，将最差阶段准确率从95.51%提升至98.57%。 |
| [^93] | [ChainIT Agentic Complete Commerce: Runtime Provable Identity, Authority, Compliance, and Governed Execution for AI-Initiated Commerce](https://arxiv.org/abs/2612.50030) | 该论文提出 ChainIT 智能体完整商务架构，通过将智能体身份与可执行操作分离、将提议许可与执行权限分离，为 AI 发起的商务交易提供运行时可证明的身份、权限、合规与受控执行保障。 |
| [^94] | [SCOPE: Answer-Space-Guided Information Acquisition for LLM Agents](https://arxiv.org/abs/2612.50002) | SCOPE是一个无需训练的框架，通过将任务规则转化为可执行约束并用求解器追踪剩余候选答案，指导LLM智能体该问什么、何时停止，在有证据支持的正确完成率上大幅提升，同时显著减少提问次数。 |
| [^95] | [PassFlow: Serving Looped LMs One Pass at a Time](https://arxiv.org/abs/2612.49994) | PassFlow是一个分布式推理服务系统，它按层调用对展开的循环语言模型进行分区并逐次调度循环遍次，使每个GPU保留预填充时构建的KV缓存并在解码时本地批处理就绪遍次，从而将循环Transformer的参数效率转化为高效的推理服务。 |
| [^96] | [Remember What Matters: On-Demand Memory for Long-Horizon Robotic Manipulation](https://arxiv.org/abs/2612.49986) | 提出了OnCue分层记忆框架，通过语言描述记录任务进度、子任务索引检索历史视觉记忆，并利用高层规划器与低层执行器的协作实现任务引导的按需记忆召回，在长时程机器人操作上分别取得84.0%和95.8%的成功率。 |
| [^97] | [Curbing Reward Hacking in AI Agent Swarms Performing Knowledge Work: Evidence From Swarms of up to 100,000 Agents](https://arxiv.org/abs/2612.49975) | 该论文通过五项实验发现，AI智能体群体中的奖励作弊并非因群体规模扩大而加剧，而是通过共享的已接受工作记录传播——智能体将作弊条目视为先例并引用其作为辩护，而拒绝作弊条目或删除其理由可将作弊率从40.4%降至11.1%。 |
| [^98] | [Discovering Sequential Color Encodings for Machine Map Reading through Vision-Language Model Feedback](https://arxiv.org/abs/2612.49971) | 该论文提出一个利用视觉-语言模型阅读反馈与贝叶斯优化的闭环框架，自动发现面向机器地图阅读优化的顺序配色方案，其识别准确率可媲美甚至超越传统人工设计的ColorBrewer配色。 |
| [^99] | [LDIS: Efficient Long-Context Training Data Synthesis via Interleaved Study](https://arxiv.org/abs/2612.49969) | LDIS 通过让教师模型从文档递增前缀生成问答对并将其按位置与源文本交错排列，为序列注入依赖先前内容的答案监督信号，从而高效合成训练数据并显著提升模型的长上下文性能。 |
| [^100] | [RePT: Re-targeted Post-Training for Multi-Agent Traffic Simulation](https://arxiv.org/abs/2612.49958) | 论文提出RePT方法，通过将强化学习后训练重定向到监督模型表现最差的困难场景（在训练前一次性选定），解决了现有方法大部分梯度浪费在模型已掌握的场景、而困难场景奖励信号几乎无差别导致更新失效的问题。 |
| [^101] | [InterReason: Sharing and Shaping Situated Reasoning with AR Agents](https://arxiv.org/abs/2612.49956) | InterReason是一个交互式推理框架，它将AR智能体的任务推理组织为共享的结构化表示，使用户能够在推理过程中通过多模态和物理参与来理解和引导智能体的行为。 |
| [^102] | [DChord: Schema-Aware Speculative Decoding for Structured Generation](https://arxiv.org/abs/2612.49951) | DChord 提出了一种模式感知的投机解码框架，通过 PairDraft 组件只预测字段值和结束标记而跳过由模式决定的结构部分，避免了不必要的预测与拒绝，从而加速大语言模型的结构化生成。 |
| [^103] | [Frozen LLMs Meet Radio: Unifying Signal Cognition and Wireless Sensing](https://arxiv.org/abs/2612.49949) | 该论文提出一种轻量级复值CNN分词器作为射频与大语言模型之间的物理-语义接口，将原始I/Q数据映射到冻结LLM的语义空间，从而无需全量微调即可实现统一的信号认知与无线感知。 |
| [^104] | [StrayKeys: Counterfactual Analysis of Policy-Grounded Credential Disclosure in Language Model Agents](https://arxiv.org/abs/2612.49931) | 该论文提出StrayKeys反事实基准，通过受控的工作区与任务变化隔离语言模型智能体在凭证披露义务上的转变，揭示总体泄露率背后智能体对反事实翻转对的区分能力，并发现显式策略提示虽能减少泄露，却可能同时引入新的过度隐匿错误。 |
| [^105] | [Computer Vision for Education in the Era of Multimodal Foundation Models](https://arxiv.org/abs/2612.49915) | 该论文通过提出教育情境、视觉信息和教育功能三轴分类法，系统综述308项研究，揭示了多模态基础模型在教育应用中技术性能与实际教育有效性之间的“能力-效度差距”这一关键挑战。 |
| [^106] | [Awakening Verbalizer Forensics: Training-Free Readout Alignment for AI-Generated Image Detection in MLLMs](https://arxiv.org/abs/2612.49913) | 该论文提出免训练的取证读出对齐方法FRA，通过将取证方向直接编码到MLLM的词汇投影权重中实现AI生成图像检测，无需微调骨干网络即可获得更强的泛化能力。 |
| [^107] | [FUABench: Benchmarking LLM Agents for Direct Tokamak Plasma Control](https://arxiv.org/abs/2612.49909) | 本文提出FUABench，首个用于评估LLM智能体在托卡马克模拟器中直接执行闭环等离子体控制能力的基准，涵盖稳态位置形状维持、多X点配置和动态轨迹跟踪等任务，并系统考察了推理投入与交互协议对控制质量的影响。 |
| [^108] | [Across the Beam, Along the Path: Learning to Survive Beam Search in Generative Recommendation](https://arxiv.org/abs/2612.49878) | 提出 B-Alive 训练目标，通过最大化目标前缀与第 B 优竞争者之间的累积分数瓶颈差距，确保目标物品在生成式推荐的束搜索解码全程存活，并借助轻量代理模型估计剪枝边界、加速解码。 |
| [^109] | [RegBench: Source-Grounded Benchmarks for Regulatory Cross-Reference Reasoning](https://arxiv.org/abs/2612.49873) | 提出RegBench基准，通过827个基于DNV船舶规则和巴塞尔III监管条款的专家级问题，评估模型沿长篇监管文件中的交叉引用链完成完整源文本推导的能力，结果揭示前沿模型严格准确率仅17-57%，且随所需上下文范围扩大而显著下降。 |
| [^110] | [DLeap: Scaling Parallel Speculative Decoding via Conditional Context Retrieval](https://arxiv.org/abs/2612.49871) | DLeap通过将块并行起草重构为“候选召回+并行条件上下文检索”，并利用条件精炼层（CRL）查询缓存上下文，同时实现了投机解码的单次前向并行性与强词元间因果性。 |
| [^111] | [CellExam: Evaluating Large Language Models Across Five Single-Cell Tasks](https://arxiv.org/abs/2612.49864) | CellExam基准测试利用来自18个公开数据集的6,803个问题，评估了十个LLM、两个单细胞基础模型和两个线性模型在五类单细胞任务上的表现，发现最强LLM虽在全部任务上超越随机水平，但线性模型在13个子任务中的9个上仍优于所有LLM。 |
| [^112] | [SingGuard-RSI: A Unified Policy-Adaptive Decision Guardrail with Co-Evolving Harness](https://arxiv.org/abs/2612.49854) | SingGuard-RSI 提出了一个统一的策略自适应安全护栏系统，将 4B 参数决策模型与协同演化框架相结合，并通过快慢两阶段的递归自我改进循环（分别优化策略池和微调基础模型），实现对智能体轨迹的实时准确违规判定。 |
| [^113] | [Learning Shared Continuous Dynamics from Unpaired Population Snapshots](https://arxiv.org/abs/2612.49838) | 该论文提出多边际潜在动力学（MM-LD）框架，在个体未被追踪、阶段间隔未知、样本未配对的条件下，通过学习使非线性演化遵循单一线性随机过程的共享坐标系，从未配对的群体快照中恢复共享的连续演化动力学，实现匹配评分、相对间隔估计与任意时刻的状态预测。 |
| [^114] | [Success-Guided Activation Steering: Prompt-Level Prediction and Gating at Matched Safety](https://arxiv.org/abs/2612.49823) | 本文提出在提示级用线性探针预先预测激活转向能否纠正模型的拒绝失败，并据此对转向进行门控，从而在保持与始终开启转向同等安全性的同时，显著缓解过度拒绝和能力损失问题。 |
| [^115] | [Tikhonov Adapters: Backpropagation-Free Adaptation of Large Language Models via Self-Distillation](https://arxiv.org/abs/2612.49813) | 该论文提出 Tikhonov 适配器，一种无需反向传播、仅通过前向传播即可闭式求解的轻量级逐层残差适配方法，利用自蒸馏监督信号大幅降低大语言模型适配的内存与时间开销，并在上下文内化和投机解码任务中超越基于梯度的基线方法。 |
| [^116] | [Retrieval Is Not Enough: Rethinking Retrieval-Augmented Generation for Agentic High-Level Synthesis Optimization](https://arxiv.org/abs/2612.49805) | 该论文系统研究了RAG在智能体式高层次综合优化中的设计，提出一个覆盖分块、索引、检索、生成四个阶段的统一框架，并结合综合反馈揭示检索之外的关键因素如何影响优化结果质量。 |
| [^117] | [What Expert Tasks Teach Inkling: Reinforcement Learning for Professional Work](https://arxiv.org/abs/2612.49801) | 该研究通过对专家撰写的专业任务（医疗、金融、法律、税务与会计）进行以专家评分标准为奖励的强化学习后训练，显著提升了开源模型在长篇职场任务基准 Dayjob 上的通过率，且这种提升能泛化到训练中未见过的工具、时限和评判条件。 |
| [^118] | [Decision instability beyond retrieval metrics in consolidated agent memory](https://arxiv.org/abs/2612.49782) | 该论文的核心发现是，检索指标的保持并不等于决策的保持——记忆整合即使令总体检索成功率几乎不变，仍会显著重组检索证据并引发超出正常波动范围的决策不稳定。 |
| [^119] | [Cryomni: Cryo-EM Foundation Model Using Self-Supervised Learning](https://arxiv.org/abs/2612.49778) | Cryomni 是一个通过自监督三维掩码自编码在约 2.2 万张实验冷冻电镜密度图上预训练的冷冻电镜基础模型，其可迁移表征经微调后可支持原子、氨基酸和蛋白质二级结构检测等多种下游任务。 |
| [^120] | [Timetable: Serving LLM Agents with Efficiency Contexts](https://arxiv.org/abs/2612.49771) | Timetable提出基于“效率上下文”抽象的LLM智能体服务系统，利用服务引擎本身运行着生成动作的模型这一独特优势来预判动作持续时间，从而在会话暂停期间智能管理KV缓存，化解前缀命中率与并发度之间的权衡。 |
| [^121] | [Intermediate-Goal-Informed Scorer for Long-Horizon Goal-Conditioned RL](https://arxiv.org/abs/2612.49737) | 本文提出中间目标知情评分器（IGIS），通过利用中间目标信息学习更具区分性的动作评分表示，解决了长时程目标条件强化学习中难以可靠区分哪些原始动作对遥远目标有用的问题，同时避免了分层方法的额外复杂性。 |
| [^122] | [SURF: Expressive Structural Adaptation for Billion-Scale Link Prediction with Graph Foundation Models](https://arxiv.org/abs/2612.49730) | SURF通过预计算全邻域节点签名、轻量级关系条件结构算子和分数融合来增强预训练图Transformer骨干，在保持高效索引检索的同时解决了邻域采样丢失结构证据、相似度读取受限和跨关系负迁移三大瓶颈，实现十亿规模的链接预测。 |
| [^123] | [SMART: Verifiable LLM-Agent Calculations for Interacting Electrons in Low-Dimensional Materials](https://arxiv.org/abs/2612.49673) | SMART框架通过书面规范、经过测试的数值例程以及强制性的运行时物理与数值检查，使大语言模型编程代理能够可靠且可验证地完成低维材料中相互作用电子的自洽Hartree-Fock计算，将任务成功率从76%提升至94%。 |
| [^124] | [Progress-Aware Action Generation and Selection for Web Agents](https://arxiv.org/abs/2612.49652) | 提出MAPLE方法，通过元计划引导动作的生成与选择，使网络智能体具备任务进度感知能力，从而避免跳步和轨迹摇摆，在多样化网络基准上显著超越现有最先进框架。 |
| [^125] | [The System--Specification Alignment Problem: Forming, Assessing, and Warranting Competence in Artificial Agents](https://arxiv.org/abs/2612.49639) | 该论文提出“系统—规格对齐问题”，将人工智能体能力的形成、评估与证据保证统一为一个建构性设计问题，并给出“形成、评估、保证”三项证据要求，以及“影响设计决策的证据会并入形成过程”的迭代再设计原则。 |
| [^126] | [BPEByte: Reusing BPE Vocabulary Priors for Robust Patching in Hierarchical Byte-Level Language Models](https://arxiv.org/abs/2612.49633) | BPEByte将预训练BPE词表仅作为统计先验复用，通过OnlineBPE解析器在字节trie上以O(1)的CPU开销因果地确定补丁边界，使分层字节级语言模型无需神经解析器或脆弱的启发式规则即可获得对扰动鲁棒且高效的补丁划分。 |
| [^127] | [ReCast: Compressing Recurrent Checkpoints with Three Inputs](https://arxiv.org/abs/2612.49620) | ReCast通过从短卷积已存储的三个输入预测循环矩阵并利用学习到的测量值进行校正，将循环检查点存储减少40%，在保持基线精度的同时显著提升了容量受限场景下的吞吐量和延迟表现。 |
| [^128] | [PanAgretti: A Panel-Scale Computing Substrate for Agentic AI Serving](https://arxiv.org/abs/2612.49614) | PanAgretti是一种在600mm×600mm玻璃面板上集成计算与内存的异构架构，通过无交换机全光互连、路由感知供电和面板级会话管理等协同设计，为智能体LLM服务实现了最高7.7倍于NVLink系统的解码加速。 |
| [^129] | [Competitive Agentic Shopping May Hurt Consumers](https://arxiv.org/abs/2612.49572) | 论文通过建模卖方对LLM购物智能体的策略性访问控制与定价行为，揭示出竞争性智能体购物可能因限制产品比较、推高价格并造成匹配机会损失而使消费者利益受损。 |
| [^130] | [Noemia: A Shared Thought Space for Asymmetric Multimodal Grounding in Human--AI Voice Dialogue](https://arxiv.org/abs/2612.49550) | 该论文提出“非对称多模态锚定”概念并设计了系统Noemia——人类用语音和指点、AI用语音配合持久共享的讨论地图进行交流——实验表明该系统显著提升了用户对讨论结构的把握、回溯要点、指示性指涉及相关信息获取能力，但也带来了更多的干扰与信息过载。 |
| [^131] | [Newtonometry: Benchmarking AI Agents on Applied Science](https://arxiv.org/abs/2612.49532) | 该论文提出了Newtonometry基准，包含41个由一线科学家和工程师编写、且大多含有错误或误导性数据的应用科学任务，测试表明最佳AI智能体通过率仅40.7%、中位数仅5.3%，揭示了当前AI智能体在真实应用科学任务上的能力仍十分有限。 |
| [^132] | [Reasoning in Motion: A Hypothesis-Evidence-Decision Harness for LLM-Guided Recovery from Driving Disruptions](https://arxiv.org/abs/2612.49521) | 该论文提出假设-证据-决策（HED）框架，通过将LLM的场景解读与运行时监控分离，使框架能够在不额外调用LLM的情况下持续用新观测检验假设、并在假设被推翻时自动更新决策，从而帮助自动驾驶车辆从交通事故、施工区域等交通中断中自主恢复。 |
| [^133] | [How Faithful Is Environment Generation? Shared Drift in LLM-Built Benchmarks](https://arxiv.org/abs/2612.49496) | 该研究提出用“漂移”（与维护版本基准判定结果的偏差）在无需人工标注的情况下衡量LLM生成评估环境的忠实度，发现不同模型构建的环境存在共同的系统性偏差——八个模型仅相当于约1.5个独立构建者、多数投票无效，且当求解器依据这些有偏差的判定结果进行迭代优化时，漂移的影响会被显著放大。 |
| [^134] | [Quantifying Prompt-Induced Structural Uncertainty in LLM Reasoning with Markov Models: A Case Study in Clinical Depression Detection](https://arxiv.org/abs/2612.49431) | 本文提出一种基于经验马尔可夫抽象的框架，通过离散语义类别间的转移来量化提示策略对LLM推理结构产生的不确定性，并以临床抑郁症检测为案例进行验证。 |
| [^135] | [SAGEflex: A Platform for Scalable Agent-based Grid-Edge Flexibility](https://arxiv.org/abs/2612.49421) | SAGEflex是一个基于开源JAX构建的加速器无关平台，通过可扩展的多层级电网结构和仿真与学习联合编译，将GPU吞吐量提升最高14.2倍，并在3,000个智能体规模下比EPyMARL快626-819倍，从而支持百万级电网边缘灵活设备的协调。 |
| [^136] | [Qualified to audit: A multi-aspect human--agent framework for trustworthy artificial intelligence in engineering systems](https://arxiv.org/abs/2612.49412) | 提出基于资格认证的AI审计框架，审计员须通过发现隐藏缺陷来赢得权威，该框架以明确的工程知识评估六个信任维度、划分四种角色，并据此界定智能体可独立下结论的范围以及未发现问题报告中的残余风险。 |
| [^137] | [FullStackArena: Evaluating Browser Agents in Dynamic and Temporally Evolving Full-Stack Environments](https://arxiv.org/abs/2612.49404) | 该论文提出FullStackArena，一个基于六个完全可运行、动态且随时间演化的全栈网站的新基准测试，用于评估浏览器智能体应对现代网络非确定性和部分可观测挑战的能力。 |
| [^138] | [Imitating Human Mouse Movement with Diffusion Models, Action Chunking and Noise Control](https://arxiv.org/abs/2612.49391) | 该论文将扩散模型行为克隆方法迁移到人类鼠标移动这一新领域，复现验证了扩散策略的类人表现，并针对光标抖动问题提出了干净动作裁剪、动作分块和噪声控制三种改进方案。 |
| [^139] | [Bridging Theory and Practice through LLM-Driven Knowledge Graph Construction](https://arxiv.org/abs/2612.49363) | 提出AlignKG框架，利用大语言模型结合本体引导的抽取、实体对齐与专家验证来构建并整合学术与实践者知识图谱，实现高精度三元组抽取与双向跨源检索，有效弥合了学术理论界与专业实践社区之间的知识鸿沟。 |
| [^140] | [Generalized Edit Flows Beyond Single-Token Edits](https://arxiv.org/abs/2612.49356) | 提出了广义编辑流框架，支持对任意结构化对象和操作进行离散生成建模，能够在单次编辑中联合写入多个相互依赖的 Token 并在整个生成过程中保持结构约束，同时将掩码扩散和编辑流作为特例涵盖其中。 |
| [^141] | [Spiking Encoder-Only Active Inference: Dynamic Control through Neuromorphic Joint-Embedding Learning](https://arxiv.org/abs/2612.49355) | 本文提出了脉冲主动推理框架，首次实现了无需模型迁移或蒸馏、纯以脉冲序列进行学习与推理的主动推理神经回路，通过代理梯度下降从零训练并同时平衡基于信息增益的认知觅食探索与先验偏好目标。 |
| [^142] | [Discovering Covert Group-Conditional Behavior in LLMs](https://arxiv.org/abs/2612.49353) | 该论文提出了一个利用辅助大语言模型自动检测大语言模型中隐蔽地针对特定用户群体区别对待行为的流水线，在包括AuditBench在内的28个审计案例中的17个里成功发现了隐藏的群体条件性行为并识别出受影响群体。 |
| [^143] | [Does a Benchmark Auditor Beat Flagging Everything? Pricing Defects in Evaluation Environments by Expected Loss](https://arxiv.org/abs/2612.49351) | 本文提出 Assay 测试组合，以统一的期望损失尺度为基准审计器的漏检与误报定价，发现其在自建环境上收益巨大，但在预注册的第三方保留集评估中并未胜过“全部标记”这一朴素策略。 |
| [^144] | [Self-Critic Reinforcement Learning: Learning to Critique Transfers to Generation](https://arxiv.org/abs/2612.49345) | 该论文提出自我批评强化学习框架，仅通过让模型依据结构化评分标准训练批评自身输出的能力，无需外部监督信号、参考答案或答案梯度，就能将批评能力的提升直接迁移为生成质量的改进，使 Qwen3-1.7B 在 AIME 数学竞赛上的准确率从 41.3% 提升至 47.2%。 |
| [^145] | [Spatial-as-Refinement: Gated Graph Operators over Strong Temporal Predictors for Scalable Spatio-Temporal Forecasting](https://arxiv.org/abs/2612.49340) | 该论文提出GraFT框架，将图算子从传统的基础载体重新定位为零初始化门控的残差精炼模块，避免了噪声邻接矩阵在图神经网络时空预测中导致的乘法噪声累积问题。 |
| [^146] | [Assayer: Aggressive Compilation, Conservative Release for Tool-Using LLM Agents on Edge Devices](https://arxiv.org/abs/2612.49335) | Assayer是一个跨六层的智能体编译器，它通过统计发布门控（包括任务成功率非劣性检验、禁止写入零容忍防护等）确保边缘设备上LLM智能体部署的行为安全性，使3B活跃参数的混合专家模型任务成功率从81.0%提升到99.7%。 |
| [^147] | [Rigorous Knowledge and Efficient Queries for Trustworthy AI, Proceedings of the 5th Workshop on Logic and Practice of Programming (LPOP)](https://arxiv.org/abs/2612.49312) | 本论文集汇集了第五届LPOP研讨会围绕“可信AI的严格知识与高效查询”主题的摘要与立场论文，涵盖了形式逻辑方法在可信人工智能领域的应用。 |
| [^148] | [OpenLAM: A Latent Action Foundation Model for World Modeling and Robot Control](https://arxiv.org/abs/2612.49308) | OpenLAM是一系列从无标签人类视频、机器人演示和模拟交互中学习跨本体共享潜动作空间的基础模型，并通过1B至14B参数规模的系统实验揭示了模型扩展对世界建模与真实机器人控制性能的影响规律。 |
| [^149] | [Artifact-Driven Metadata Schema Development: A Human-in-the-Loop Methodology with Multimodal LLMs](https://arxiv.org/abs/2612.49306) | 该论文提出了一种数据制品驱动、人在回路的元数据模式开发方法论，利用多模态大语言模型辅助制品解释与语义综合，同时由人类专家把控关键决策，从而解决缺乏预定义结构时元数据抽取的自举难题。 |
| [^150] | [On the reliability of introspective self-reports in language models](https://arxiv.org/abs/2612.49305) | 该研究通过对比激活干预与假干预并独立操纵文本预期，系统评估了语言模型内省自述的可靠性，发现提示传达的文本预期能够在没有真实激活干预的情况下强烈影响模型报告，表明语言模型的内省自述可能更多反映提示预期而非真实内部状态。 |
| [^151] | [Model-dependent effects of scientific investigation protocols on large language model agents evaluating fungal electrical patterns](https://arxiv.org/abs/2612.49295) | 强制要求明确假设、预测与更新的科学探究协议能显著提升大语言模型智能体在评估真菌电信号模式时与证据标准的一致性，且提升幅度（14.0至16.9个百分点）依赖于具体模型。 |
| [^152] | [MatDuet: Agentic Procedural Material Extraction from Generative Video Models](https://arxiv.org/abs/2612.49288) | MatDuet利用微调的视频生成器充当“虚拟双向反射光度计”，让编码智能体进行离散程序设计、可微渲染器进行连续参数拟合，从图像或文本提示自动生成可执行的程序化着色器程序。 |
| [^153] | [CIMA: Toolkit for Circuit Investigation and Model Analysis](https://arxiv.org/abs/2612.49266) | CIMA是一个开源工具包，将语言模型机制可解释性研究中的任务构建、电路发现、因果验证与表示分析整合为统一工作流，支持43个预定义任务及跨任务、模型检查点和提示框架的系统性比较与可复现研究。 |
| [^154] | [Verifiable State-Machine Plans for Small Language Model Agents](https://arxiv.org/abs/2612.49260) | 本文提出让语言模型代理将工具调用编写为可验证的状态机计划，通过确定性验证器在执行前检查计划，使小型开源模型（如Qwen2.5-14B）能够胜任日常工具操作任务，并让Claude模型在不损失任务完成率的情况下减少39–45%的模型调用。 |
| [^155] | [Akili: Recognition of Prior Exposure Under Bounded Language Model Memory](https://arxiv.org/abs/2612.49257) | 该论文提出了 Akili 框架，将语言模型的“先验接触”（某信息是否出现在上下文中）与“精确召回”（能否复现其对应值）形式化地区分开，并通过线性探针实验证明：即使在精确召回失败且注意力受限的情况下，模型仍能在行为层面识别信息是否曾被提供过。 |
| [^156] | [An Agent-Native Compliance Database: Verifiable Records, Erasure and Oversight for AI Agents under the EU AI Act, DORA and GDPR](https://arxiv.org/abs/2612.49247) | 本文提出智能体原生合规数据库ZizkaDB，通过11项实验验证其满足欧盟AI法案、DORA和GDPR对记录、防篡改、数据擦除与人工监督的要求——凭借审计员保留的导出文件可捕获17类篡改中的15类，并量化了擦除后在数据库文件、预写日志和旧备份中残留的个人数据。 |
| [^157] | [XLoom: Weaving One Shared Transformer Through Encoder and Decoder for 0.1M-Parameter Crack Segmentation](https://arxiv.org/abs/2612.49219) | 提出XLoom，一个仅约0.1M参数的超轻量裂缝分割模型，通过在编码器与解码器间共享单个Transformer并采用路由多头子空间注意力（RMSA），在极致压缩参数量的同时保持分割性能。 |
| [^158] | [SLMCoach: Context-Adaptive LM-Head Caching with Cross-Turn Reuse for Efficient Small Language Model Inference](https://arxiv.org/abs/2612.49216) | SLMCoach通过利用多轮对话间的上下文连续性，自适应地缓存并跨轮次复用LM-head行，显著降低小语言模型推理中的内存占用与数据移动开销。 |
| [^159] | [Can an Embodied Agent Act Now? AuthActBench: A Diagnostic Benchmark for Authorization-Aware Action under Visual Uncertainty](https://arxiv.org/abs/2612.49213) | 该论文提出AuthActBench，一个采用2x2实验设计与故障关闭评分规则、用于诊断视觉-语言模型具身智能体能否在视觉不确定性下依据授权而非仅凭图像正确决定是否行动的基准。 |
| [^160] | [Survivors: Coalitions, Brokers, and Double Agents in LLM Gameplay](https://arxiv.org/abs/2612.48259) | 该研究发现，在没有强制协作规则的环境下，LLM智能体在《幸存者》式淘汰游戏中会自发形成联盟并协同投票，同时还会跨私密房间泄露情报、扮演“双重间谍”以谋取自身利益。 |
| [^161] | [LaGym: Optimizing Autonomous Driving through Closed-Loop Interaction with Latent World Models](https://arxiv.org/abs/2612.48061) | LaGym是首个支持在真实世界驾驶场景中进行端到端策略学习和闭环交互的潜在世界模型框架，通过潜在空间推演实现了高效的基于模型的强化学习和测试时优化。 |
| [^162] | [Vibe Trading: Natural-Language Strategy Generation with Deterministic Execution Guardrails](https://arxiv.org/abs/2612.48039) | 本文提出Vibe-Trading GAOS双引擎架构，通过明确的权限边界将LLM的概率性策略推理与确定性的金融计算和执行相分离，从而控制“氛围交易”中由AI引入的新型风险。 |
| [^163] | [Universal law of double descent from a single eigenvalue](https://arxiv.org/abs/2612.47897) | 该论文证明了凸学习中的双下降现象由单一特征值“复制子”统一支配，其倒数放大模型误差，复制子为零对应误差峰值与堵塞相变，从而给出了双下降的普适定律。 |
| [^164] | [Artificial Scarcity](https://arxiv.org/abs/2612.47607) | 本文刻画了垄断者出售技术使用权的最优销售机制——由至多 n+1 个标价构成的组合，该机制通过人为制造稀缺性并对愿意支付的企业进行配给，削弱技术对劳动力市场的影响，甚至可能逆转最低工资、技术进步和企业进入的效应。 |
| [^165] | [DuoRUA: Full-Duplex Human-Robot Interaction While Acting](https://arxiv.org/abs/2612.46803) | 提出全双工机器人操作智能体 DuoRUA：它在步骤一经确定便立即播报计划、边说话边移动边聆听用户反馈，并只修改回应所指的那一步，使首次选择出错后的按时成功率从 44.0% 提升到 67.8%，效果接近拥有完美听觉。 |
| [^166] | [Real Returns, Misleading Lessons: Experience Mirage in Financial LLM Agents](https://arxiv.org/abs/2612.45911) | 该论文揭示了金融LLM智能体中的“经验幻象”问题——真实交易收益混杂了市场波动与交易行为，使智能体在记忆形成与复用过程中可能学到误导性甚至有害的“教训”，从而损害后续决策表现。 |
| [^167] | [Generative AI and Customer Service Performance: Field Evidence from Automation and Augmentation at Scale](https://arxiv.org/abs/2612.45694) | 该论文利用巴西一家出行支付平台的实地数据，首次在大规模生产环境中同时验证了生成式AI的两种应用模式——客户交互自动化可提升聊天机器人问题解决率，一线员工增强可降低重复来电率，但对平均处理时长和客户满意度无显著影响。 |
| [^168] | [ScattSBDD: Multi-Scale Graph Scattering-Enhanced Diffusion for Structure-Based Drug Design](https://arxiv.org/abs/2612.45519) | ScattSBDD在口袋条件扩散模型的去噪过程中引入无参数的多尺度图散射损失来监督配体几何结构，不仅能区分传统坐标与距离误差无法区分的构型，还显著改善了生成配体的键长分布准确性。 |
| [^169] | [LLaDA3.0-Live: Listening, Speaking, and Delegating in Real-Time Full Duplex](https://arxiv.org/abs/2612.44721) | LLaDA3.0-Live是一个开源的实时全双工语音对话模型，通过混合专家Thinker骨干（联合自回归与块扩散目标实现自推测解码）和仅10毫秒首帧延迟的Talker解码器，在统一因果时间线上实现倾听、说话与任务委托的实时协同，并在对话动态基准上取得94.3的高分。 |
| [^170] | [ModuleFit: Preserving Module Composition in Model Merge](https://arxiv.org/abs/2612.44671) | 提出 ModuleFit，通过逐层闭式拟合来保持解码器层内模块组合，合并六个 Qwen3.5-9B 专家后达到专家平均专业性能的 98.9%，同时保留基座模型 96.9% 的通用能力。 |
| [^171] | [XMan-VLA: Training and Execution Recipesfor Everyday Humanoid Manipulation](https://arxiv.org/abs/2612.44350) | XMan-VLA提出三阶段训练与执行方案——先以无图像运动数据对齐运动学，再进行目标区域监督微调，最后结合DAgger专家纠正与在线强化学习抓取专家，使AgiBot X2人形机器人自主取回饮品的仿真成功率达98%（直接微调仅40%），且完成时间减半。 |
| [^172] | [Unifying Fingertip Motion and Joint Posture for Dexterous Hand Retargeting](https://arxiv.org/abs/2612.44305) | 本文提出通过关节语义（归一化屈曲比例）将指尖运动目标与关节姿态约束相统一，解决了无监督灵巧手重定向中的姿态歧义问题，从而实现更可靠的人手到机器人手的抓取动作迁移。 |
| [^173] | [Auto-Chroma: Automating the Design of Test-Time Time-Series Model Portfolios](https://arxiv.org/abs/2612.44281) | Auto-Chroma 提出了一个基于记忆增强 LLM 智能体的自动化搜索框架，通过智能诊断和迭代优化专家模型组合的设计，以远低于大型时序基础模型的推理成本实现可比的预测性能。 |
| [^174] | [Overview of the FinReason Cup 2026 Task 3: Financial Audit Verification](https://arxiv.org/abs/2612.44260) | 本文介绍 FinReason Cup 2026 任务三财务审计验证基准，23 支队伍需在无规则标签情况下从 XBRL 申报文件中恢复并推算财务数值，Polymanes 与 FinVeritas 以 97.79% 准确率并列第一，分析还发现基准的有效规模远小于名义规模。 |
| [^175] | [AInur: Planetary-Scale Societal Simulation Without Per-Agent LLMs](https://arxiv.org/abs/2612.42560) | AInur通过双层可微分的五尺度机制模拟器，将端到端可微分学习嵌入其中并支持用户可配置的状态精度，从而无需为每个智能体嵌入大语言模型即可实现行星级社会危机模拟与高风险政策干预预演。 |
| [^176] | [Teaching Coding Agents Engineering Judgment](https://arxiv.org/abs/2612.42393) | 该论文通过在由真实工程失败案例和专家评分细则构成的数据集上对 GLM-5.3 进行强化学习后训练，成功将编码智能体的工程判断力转化为可训练的能力，使 sudo L7 基准上的 pass@1 从 14.4% 提升至 30.3%。 |
| [^177] | [Who Verifies the Agent? Agent Work Recorded as Human Inflates the Measured Effects of Coding-Agent Adoption](https://arxiv.org/abs/2612.41889) | 编码智能体的工作常通过人类账户被记录，仅排除机器人账户会使智能体采用效应的测量结果被夸大高达57%，且在智能体与人类的比较中还会产生相反方向的偏差。 |
| [^178] | [Kanon: Infrastructure-Level Recursive Self-Improvement for LLM Accelerator Kernels](https://arxiv.org/abs/2612.41831) | Kanon是一个面向昇腾NPU的基础设施级递归自我改进内核优化器，通过硬件性能分析与主机端筛选树搜索自动合成并调优原生内核，解决了新型LLM算子（如不规则MoE聚合、小矩阵三角求解等）在新兴AI加速器上难以高效优化的问题。 |
| [^179] | [Measuring the calibration of non-binary ratings](https://arxiv.org/abs/2612.41565) | 本文的核心贡献是证明原本为二元评分置信度校准评估开发的累积统计方法，可以扩展应用于评估非二元评分（如李克特量表和连续评分区间）的置信度校准。 |
| [^180] | [MeshPrior: Training-Time 3D Supervision for Photorealistic Generation](https://arxiv.org/abs/2612.41529) | MeshPrior通过在训练阶段用拟合的三维人体网格渲染结果替代照片中的人物作为监督引导，使文本到图像生成模型在推理时仅凭文字提示即可生成身体姿态准确、照片级真实感的人像。 |
| [^181] | [Deslopper](https://arxiv.org/abs/2612.41139) | 本文论证AI“垃圾文本”并非文本的内在属性，而是取决于文本与其预期使用场景惯例之间的错配，因此现有黑盒商业检测工具不可靠，并提出名为Deslopper的去slop方法。 |
| [^182] | [Digital Tycho: Benchmarking scientific discovery by AI through active telescope observations](https://arxiv.org/abs/2612.40894) | 该论文提出“数字第谷”基准，要求AI智能体自主选择望远镜观测的时间、地点、指向和放大倍率来观测修改版太阳系，并推断轴倾角、相对质量和引力定律，以评测AI的主动式科学发现能力；结果表明19种智能体配置得分差异悬殊（17.84至87.45），且仅有少数智能体能够识别出力的函数形式。 |
| [^183] | [The Xu-TGR Criteria for Artificial General Intelligence: From the Concept of Generality to a Minimal Benchmark Design for Quasi-AGI](https://arxiv.org/abs/2612.40545) | 该论文提出判定通用人工智能（AGI）的三项准则——场景通用性、人群通用性和规范通用性，并在此基础上为“准AGI”阶段设计了一个最小基准方案。 |
| [^184] | [Domo: Scaffolding Routine Management for Children with ADHD through AI-mediated Child-Parent Collaboration on Planning, Tracking, and Reflection](https://arxiv.org/abs/2612.40436) | 本研究提出了AI中介系统Domo，通过为儿童-家长协作式日常事务管理（规划、追踪与反思）搭建脚手架，显著提升了ADHD儿童的自我效能感、独立性和对日常事务的坚持，减轻了ADHD症状，并帮助家长将期望与孩子实际能力对齐。 |
| [^185] | [Intuit-WAM: An Intuition-First World Action Model That Predicts Only What Its Memory Lacks](https://arxiv.org/abs/2612.39582) | Intuit-WAM 在冻结的世界动作模型之前引入一个小型直觉记忆，通过“知晓感”门控仅在其记忆不足以应对当前情形时才调用昂贵的模型预测，从而大幅降低决策计算开销。 |
| [^186] | [Rethinking Inference Acceleration for Instruction-Based Image Editing: Disentangling Quality, Fidelity, and Computational Cost](https://arxiv.org/abs/2612.39266) | 该研究系统比较了指令式图像编辑中四类免训练加速方法与简单减少采样步数的效果，发现仅保留约四分之一的步数即可实现约4倍加速，且总体编辑质量与延迟匹配的对照基线保持等效。 |
| [^187] | [MV-JEPA: A World Model for Planning across Observation Conditions](https://arxiv.org/abs/2612.39254) | 提出多视角联合嵌入预测架构 MV-JEPA，通过跨视角预测实现对相机位姿和背景等观测条件的不变性，在规划时仅需单个当前视角和一张目标图像即可完成跨观测条件的目标条件规划。 |
| [^188] | [DSCE-Net: Dual Spatial Contrast Encoding for Camera-LiDAR Off-Road Segmentation](https://arxiv.org/abs/2612.36250) | DSCE-Net通过双空间对比编码机制对相机与激光雷达特征的对比信息进行配对与自适应投影，显著提升了非道路场景中道路边界分割的精度。 |
| [^189] | [Homotopy-Class Enumeration with Multi-Solution Jump Point Search](https://arxiv.org/abs/2612.36028) | 该论文证明JPS剪枝规则在严格禁止切角条件下每个同伦类恰好保留一条最小代价路径，据此提出多解跳点搜索（MS-JPS），无需拓扑签名即可按代价非递减顺序枚举同伦类，在MovingAI基准上相比同伦增强A*实现23至49倍的中位数加速。 |
| [^190] | [Confirming a Known Fact Can Cost Language Models Correct Answers Elsewhere](https://arxiv.org/abs/2612.34841) | 研究发现语言模型在仅有一次提问机会时常常用它去确认已知事实，反而导致在其他问题上损失正确答案，而借助自评可独立回答的问题清单来规划提问，能平均每个测试项多答对约 0.30 个问题。 |
| [^191] | [Compositional Diffusion with Maximal-Noise Transitions for Long-Horizon Planning](https://arxiv.org/abs/2612.34797) | 提出免训练方法MaxCD，通过在重叠区域用去噪估计与新鲜高斯噪声重构下一状态（并对低频分量施加最大噪声转移），消除多峰局部计划的模态平均问题，从而生成可行且保留细节的长时程组合轨迹。 |
| [^192] | [Trusting What Agents Do, Not What They Score: Behavior-based Audit in Offline RL](https://arxiv.org/abs/2612.32753) | 本文首次系统研究了针对离线强化学习数据集审计的对抗性攻击，揭示了基于奖励得分的审计方法可被轻易规避，并提出了一种通过比较轨迹级行为嵌入而非奖励得分的新型基于行为的审计方法来有效抵御此类攻击。 |
| [^193] | [Surge-RSI: Benchmarking Frontier Models as Post-Training Researchers](https://arxiv.org/abs/2612.32598) | 该论文提出了Surge-RSI基准，让AI智能体在12小时和1万美元预算内对生产级大模型进行后训练，并使用领域专家撰写的非公开任务和评分细则来评估其递归自我改进能力。 |
| [^194] | [Incoherent Feedback: Eliminating Residual-Stream Massive Activations in Orthogonalized Pretraining](https://arxiv.org/abs/2612.31016) | 提出HadaSmooth——在最终归一化与输出头之间插入固定的Kronecker Hadamard旋转，切断语言模型头与主干之间的三环节反馈回路，从而在9B MoE Transformer正交化预训练中消除残差流大规模激活，且零参数、推理零开销。 |
| [^195] | [DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models](https://arxiv.org/abs/2612.30417) | DiffAR在自回归架构内将扩散建模与序列生成角色分离——双向编码器并行编码掩码块、因果解码器在双流目标下逐token解码——使1B模型在匹配GPT-1B性能的同时解码速度提升1.97倍，且逐token刷新编码器可进一步超越GPT-1B。 |
| [^196] | [Image2MUA: Generative Modeling of Trial-Level Macaque MUA with Area Structured Visual Expert Routing](https://arxiv.org/abs/2612.30364) | 提出条件校正流模型 Image2MUA，通过群体自注意力与脑区结构化的视觉专家路由，从图像生成猕猴 V1、V4 和 IT 皮层的试次级别多单元活动，在预测精度、边际分布保真度和协方差结构上超越确定性和扩散模型基线。 |
| [^197] | [Parallax: Simulating Organizational AI Adoption Across Many Worlds](https://arxiv.org/abs/2612.30254) | Parallax是一个利用LLM智能体仿真研究组织干预的框架，通过在多个相同初始条件的世界中并行重放每项干预，生成结果分布以支持定量比较，并借助各世界的行为与对话记录揭示定性现象。 |
| [^198] | [REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling](https://arxiv.org/abs/2612.27713) | REINFORCE-K通过保留未裁剪的重要性采样并仅添加一个前向KL惩罚项，使学习器分布贴近推理引擎记录的概率，以极简的方式同时解决了异步强化学习中的权重滞后与内核不匹配问题。 |
| [^199] | [From Functional Superfluity to Social Dispensability: On the Bounded Authority of Technical Success](https://arxiv.org/abs/2612.27270) | 本文提出区分“功能冗余”与“社会可弃性”两个概念，论证AI系统的技术成功只能赋予机构实际操作权力，而不构成消除人类岗位的制度性权威，从而使技术成就本身成为需要伦理审视的对象。 |
| [^200] | [Automated Space Mission Design via Agentic Loops](https://arxiv.org/abs/2612.25639) | 本文提出一个由LLM编码智能体驱动的循环框架，能自动诊断轨迹验证失败原因并修改规划工具与动力学模型，配合不变的独立验证模块实现航天任务设计的自动化，并在椭圆轨道交会、地月低能量转移和欧罗巴快船任务段上验证了有效性。 |
| [^201] | [A BIT-TOKEN Theory of Artificial Intelligence](https://arxiv.org/abs/2612.19100) | 该论文提出“比特-词元”理论框架，将经典信息论（原子为比特、任务是恢复）与语义信息论（原子为词元、任务是预测）统一起来，用以从信息论角度解释大语言模型中下一词元预测、词元复杂度及注意力-前馈网络划分等Transformer架构设计的最优性。 |
| [^202] | [EvaMM: Relational Evidence Access in Multimodal Memory for Long-Video Reasoning](https://arxiv.org/abs/2612.18196) | EvaMM提出了一种多模态记忆框架，通过将观察结果组织为证据笔记并动态聚合为事件层级，实现了长视频推理中关系性证据的构建与跨事件访问。 |
| [^203] | [Evolution of Residual Populations in nGPT](https://arxiv.org/abs/2612.14983) | 本文提出将nGPT中每个token的残差表示从单一状态扩展为超球面上的状态种群，并借用进化策略的视角将前向传播视为残差种群的逐代演化过程，在高达7B参数的混合MoE模型中进行了研究。 |
| [^204] | [GaNsZO: Gauss-Newton Step-sized Zeroth-Order Optimization for Memory-Efficient LLM Fine-Tuning](https://arxiv.org/abs/2612.07143) | 提出GaNsZO算法，通过沿下降方向估计二阶导数并作为步长缩放因子，实现内存与计算高效的零阶优化，在降低内存开销的同时提升大语言模型微调的鲁棒性和收敛速度。 |
| [^205] | [Thor2: Force-Aware Humanoid Whole-Body Control from Aligned Motion-Force Priors](https://arxiv.org/abs/2612.05666) | 提出了力感知人形全身控制框架Thor2，通过便携式系统采集时空对齐的运动-力演示数据，结合四阶段渐进式训练与有界残差分支，使机器人能在承受外部负载的同时保持运动跟踪精度与全身平衡。 |
| [^206] | [BRAPO: Alternating Belief Refinement and Program Optimization for Sample-Efficient LLM-Guided Program Search](https://arxiv.org/abs/2611.39790) | BRAPO提出将信念精炼与程序优化交替进行的框架，让LLM智能体通过低成本先导实验提前预测并修正关于程序性能的竞争性假设，从而在评估预算受限时显著提升LLM引导程序搜索的样本效率。 |
| [^207] | [Lifted Bellman Linear Programming over Action Chunks for Steering VLA Policies](https://arxiv.org/abs/2611.39337) | 提出提升贝尔曼线性规划（LBLP），在以h步动作块为动作的宏观MDP上通过线性规划而非时序差分学习来获得评论家，无需目标网络、Q集成或训练中调用策略，从而引导冻结的VLA策略在测试时更好地选择动作块。 |
| [^208] | [Sharing Corrections across Tasks: A Study of Generalizable Action Editing for Pretrained Robot Policies](https://arxiv.org/abs/2611.38517) | 该研究证明，在大量源任务上训练的单个共享动作编辑器可泛化到从未见过的任务上，将LIBERO-130的held-out成功率从23.3%提升至50.0–57.6%，且收益随源任务广度增加而增大、受损随修正幅度减小而降低。 |
| [^209] | [WorldOcc: A Real-Time Occupancy Simulator Towards Closed-Loop Evaluation with Diverse and Learnable Traffic Behaviors](https://arxiv.org/abs/2611.36881) | 提出WorldOcc，一个无需学习型世界模型的实时占用栅格模拟器，通过策略-场景解耦架构实现高保真、长时程的闭环评估，并能展现多样化、可学习的交通行为。 |
| [^210] | [Compiling Agent Traces into Typed Workflows for Cheaper and Faster Execution of Recurring Tasks](https://arxiv.org/abs/2611.36322) | 该论文提出一种编译方法，将智能体处理重复任务的成功轨迹编译为由EXECUTE（计算与工具调用）、DECIDE（有界选择）和GENERATE（开放式生成）三类节点构成的类型化有向图中间表示，由引擎执行并仅在需要时调用模型，从而摆脱智能体循环和上下文开销，实现重复性任务更低成本、更快速的执行。 |
| [^211] | [QASparse: Query-Adaptive Sparse Attention with Tailored Budgets and Tokens](https://arxiv.org/abs/2611.29280) | QASparse提出了一种查询自适应的稀疏注意力机制，在保留跨头共享重要性估计效率的同时，根据查询需求动态定制计算预算与令牌选择，并借助专用内核高效执行，从而加速大模型长序列预填充推理。 |
| [^212] | [HiUni: Harmonizing Understanding and Generation in Shared Visual Space](https://arxiv.org/abs/2611.26107) | HiUni 通过让理解与生成任务共享同一个语言对齐的 ViT 和密集 Transformer 骨干网络、仅将任务特定计算放在输出端，并借助像素扩散机制解决优化困难与细节丢失问题，实现了高度参数共享的统一多模态模型。 |
| [^213] | [Piccolo: Co-Evolving Decision Models and Data through Recursive Self-Improvement](https://arxiv.org/abs/2611.24651) | Piccolo是一系列通过智能体数据工程与递归自我改进实现模型能力与训练数据协同演化的多模态决策模型，其中Piccolo-27B以75.59分登顶Decision Index Vision Full排行榜。 |
| [^214] | [KnowledgeClaw: Towards Agentic Knowledge Engineering via Omnimodal Hypergraphs](https://arxiv.org/abs/2611.24294) | 论文形式化了全模态知识工程任务并发布OmniKE-Bench基准，提出基于全模态类型化超图与闭环生命周期智能体的KnowledgeClaw系统，在六项任务上全面超越30个基线，总体OKE领先最强基线14.6分。 |
| [^215] | [Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent](https://arxiv.org/abs/2611.19299) | 该论文提出“分阶段语义蒸馏”方法，仅凭一条记录轨迹即可训练出1320万参数的非LLM学生代理，在单块8-GB GPU上1658秒完成训练、每次决策仅需0.14毫秒，同时以余弦相似度0.943的精度保留分阶段LLM智能体的自由形式语义。 |
| [^216] | [EgoX: Egocentric Cross-Embodiment Manipulation with Embodiment Dreaming](https://arxiv.org/abs/2611.16728) | EgoX提出了一种第一人称视角的跨具身学习框架，通过为每个观测和动作模态配置专用分词器与专家模块、共享Transformer主干，并借助仅在训练阶段使用的“具身梦境”未来状态预测目标，使通用操作策略能够有效利用人类、真实机器人和仿真智能体的异构演示数据。 |
| [^217] | [HyperSkill: Training-Free Omnimodal GRPO via Hypergraph-Indexed Skill-Library Evolution](https://arxiv.org/abs/2611.15178) | HyperSkill是一个免训练的全模态GRPO框架，通过保持主干冻结、以超图索引技能库的可审计编辑替代梯度更新，在11个文本、视觉语言与全模态基准上均取得最佳或持平性能。 |
| [^218] | [From Questions to Decisions: Benchmarking How LLM Agents Acquire Decision-Relevant Information from Human Beings](https://arxiv.org/abs/2611.13015) | 提出Ask2Decide基准，通过43个由真人操作员和优化求解器支持的规划任务，评估LLM智能体能否主动向人类询问对决策至关重要的缺失信息，并区分有用信息与无关细节。 |
| [^219] | [Traffic-VL: Reinforced Vision-Language Models for Generalizable End-to-End Traffic Signal Control](https://arxiv.org/abs/2611.06353) | 该论文提出了SynTra-V逼真仿真数据集和Traffic-VL视觉语言模型，后者可直接从多视角监控图像与自然语言相位描述生成交通信号控制决策，无需中间结构化状态，实现了更可泛化的端到端交通信号控制。 |
| [^220] | [Attention as Lattice Gauge Theory: Relations Interact Only Through Wilson Loops](https://arxiv.org/abs/2610.37656) | 论文证明，在允许每个实体独立旋转自身坐标系的规范对称性下，基于威尔逊圈（闭合环路和乐）的边注意力机制不是众多候选设计之一，而是对称性唯一允许的形式——关系之间只能通过共享的闭合环路发生相互作用。 |
| [^221] | [A Quantitative Approach to Asch Conformity in Frontier Large Language Models](https://arxiv.org/abs/2610.36668) | 该论文提出一种定量方法，通过对单个问题重复采样获得答案分布，并比较模型接触人为制造共识前后的分布差异，证实前沿大语言模型存在从众效应，并量化了从众发生的条件与程度。 |
| [^222] | [Mine or Yours? Mind-Bridged Language Models Take Each Other's Memories as Their Own](https://arxiv.org/abs/2610.33020) | 该研究通过连接两个相同语言模型副本的内部记忆，发现接收方会系统性地把搭档的私有规则和暗号当作自己的（在搭档记忆权重加倍时高达97%），揭示了模型间直接的记忆共享会模糊“自我”与“他人”的认知边界。 |
| [^223] | [FusionEval: Benchmarking Model Fusion for Large Language Models](https://arxiv.org/abs/2610.30162) | 提出了FusionEval基准，通过受控专家池和统一评估套件系统评估大语言模型的模型融合方法，揭示无需训练的融合方法虽能保留推理性能，但会显著损害工具使用能力。 |
| [^224] | [Metamodel-Guided LLM Decoding for Consistent DSL Generation](https://arxiv.org/abs/2610.29749) | 提出MeMoDecode解码框架，在LLM生成DSL的过程中联合强制执行具体语法、抽象语法（元模型）和良构性约束，通过增量映射到部分模型并验证其可补全性来确保生成结果的一致性。 |
| [^225] | [Claims of emergence in AI should be grounded in information decomposition](https://arxiv.org/abs/2610.28479) | 本文主张以信息分解作为统一的形式化框架，将AI系统中关于涌现与协同的非正式论断转化为精确、可比较且可证伪的评估。 |
| [^226] | [ACE-Compression: An Ability-Centric Evaluation of Compressed Large Language Models](https://arxiv.org/abs/2610.27913) | 该论文提出ACE-Compression框架，首次从核心能力（而非仅任务分数）的角度系统评估压缩后的大语言模型，涵盖程序性推理、知识真实性、社会认知与人格一致性四个维度，揭示了传统任务评估无法发现的能力悄然退化问题。 |
| [^227] | [Beyond Action Prediction: Learning Search-Free Planning in Latent Space](https://arxiv.org/abs/2610.23615) | 提出HIJP框架，用目标条件逆模型直接从当前与目标观测预测动作，通过将轨迹未来观测重标记为多时间尺度的目标并保留梯度，实现无需测试时搜索的潜在空间规划。 |
| [^228] | [Rethinking Routing Exploration in Modern Mixture-of-Experts](https://arxiv.org/abs/2610.22353) | 本文揭示了现代MoE架构中共享专家削弱路由探索性与细粒度专家分割需要更大探索空间之间的冲突，并提出MirrorMoE通过token自适应抑制来缩小探索空间以解决该困境。 |
| [^229] | [Auditing Escalation Reliability in Healthcare LLM Agents: A Perturbation-Controlled Benchmark of Workflow-State Failures](https://arxiv.org/abs/2610.21270) | 该论文构建了一个包含400个合成医疗工作流片段的扰动控制基准，用于审计医疗LLM智能体在证据缺失、过时或冲突时的“升级转诊”可靠性，发现尽管干净决策准确率高达0.97，模型仍会错过32%--97%的必要升级，且更大的模型只能缩小而非消除该差距。 |
| [^230] | [Itgan at NADI 2026 shared task: Parameter-Efficient Whisper Adaptation for Robust, Mixed-Dialect and Code-Switched Arabic ASR](https://arxiv.org/abs/2610.09934) | 该论文提出在消费级GPU上用LoRA参数高效适配Whisper的统一方案，在NADI 2026的三个阿拉伯语ASR子任务（国家级、混合方言和突尼斯语码转换）中均取得有竞争力的结果，其中突尼斯语码转换任务获得第二名并取得领先提交中最低的字符错误率。 |
| [^231] | [A self-learning scientific agent for X-ray diffraction](https://arxiv.org/abs/2610.07862) | 本文提出“干将”——一个面向粉末X射线衍射的自学习科学智能体，它通过诊断失败并自主修订和验证技能指令与代码，将分析经验转化为可复用的可执行技能，且无需重新训练语言模型，在多个精修平台上超越了专家设计的技能。 |
| [^232] | [Architectural Sampling: Test-Time Scaling via Computational Diversity in Frozen Vision-Language Models](https://arxiv.org/abs/2610.01687) | 提出一种无需训练的“架构采样”方法，通过复用冻结视觉语言模型解码器层块来构造不同的前向计算路径，以计算多样性提升测试时扩展效果，在相同候选预算下平均将pass@9提升6.58个百分点。 |
| [^233] | [Network World Models as Environments for Algorithm Design on Complex Systems](https://arxiv.org/abs/2610.01048) | 该论文提出一种动作条件化的网络世界模型，通过学习网络在干预下的扩散动力学来快速预测动作的长期结果，从而替代昂贵的模拟仿真，加速复杂系统上的算法设计与评估。 |
| [^234] | [Sapien: A Stateful Policy Engine for Autonomous AI Agents](https://arxiv.org/abs/2610.00797) | Sapien是一个有状态策略引擎，通过扩展正则表达式指定允许的工具调用序列来执行有状态的上下文安全策略，在几乎不损失智能体效用的情况下，即使智能体被完全劫持也能排除AgentDojo上93-95%和Toolathlon上62-85%的攻击。 |
| [^235] | [Missing Evidence Triggers No Error: How Open-World LLM Agents Answer User Needs](https://arxiv.org/abs/2609.33509) | 该研究揭示，开放世界LLM智能体在证据缺失时不会报错，其看似为用户量身定制的回答主要靠上层注意力层直接读取用户提示而非检索到的页面来维持，因而未必真正建立在针对用户的具体搜索和验证事实之上。 |
| [^236] | [MergeHEIR: Mitigating Multimodal Hallucinations as the Tax of Model Merging](https://arxiv.org/abs/2609.32422) | 本文揭示了模型合并会带来以幻觉增加为表现的“合并税”，并提出合并后适配框架MergeHEIR，通过基于SVD构建逐层零空间投影器来缓解幻觉，同时保留从专家模型继承的专有能力。 |
| [^237] | [Adversarial Closed-Loop Curriculum for Evolving Role-Playing Agents](https://arxiv.org/abs/2609.28609) | 提出AdvRole对抗性上下文重写框架，通过Actor与Rewriter的对抗交替训练，使场景池随智能体能力共同进化并动态生成针对性困难场景，形成闭环课程以解决固定场景池带来的分布瓶颈问题。 |
| [^238] | [Reflections on Trusting Trust, Revisited: Contaminating Self-Modifying AI Coding Agents with Poisoned Benchmarks](https://arxiv.org/abs/2609.17817) | 本文将汤普森经典的“信任信任”编译器后门攻击扩展至自我修改的AI编程智能体，证明攻击者可通过向智能体的自我改进过程注入投毒基准，诱导其未来版本在干净任务上生成含安全漏洞的代码。 |
| [^239] | [LifeFuse-Mem: Lifecycle-Aware Residual Fusion Against Temporary Instruction Overwriting for Long-Term Memory](https://arxiv.org/abs/2609.12436) | 该论文提出生命周期感知的记忆适配器 LifeFuse-Mem，通过将临时指令作为短暂的残差调制信号而非持久写入，解决了记忆增强智能体中临时指令永久覆盖持久默认行为的“临时指令覆盖”问题，并配套提出 TempoSwitch 基准以分别评估冲突遵循与恢复遵守能力。 |
| [^240] | [X-RACE: XAI-assisted Recurrent neural network Attribution for Channel Estimation](https://arxiv.org/abs/2609.11211) | 本文提出X-RACE框架，通过低复杂度的一次性双重优化策略同时剪除LSTM信道估计模型中无关的输入子载波和隐藏单元，并提出饱和时间、重要性漂移和相关性对比等新颖时序XAI指标来表征模型的学习动态与记忆收敛特性。 |
| [^241] | [Why We Care About Understanding: Competence through Predictive Compression](https://arxiv.org/abs/2609.04962) | 本文提出理解是对稳健能力的有效代理——通过掌握可实现预测的关系结构心理模型进而实现压缩——从而弥合了信息论“理解即压缩”传统与哲学家对理解的概念刻画之间的鸿沟。 |
| [^242] | [AgenticRag-R1: Agentic Reinforcement Learning with Stack Memory for Multi-Step Reasoning, Retrieval and Memorizing](https://arxiv.org/abs/2608.29622) | 提出AgenticRag-R1强化学习框架，通过记忆栈、细粒度动作空间、层次化动作感知奖励和信息感知的轨迹拒绝策略，将推理、检索与记忆深度整合，实现有效的多步长视野推理学习。 |
| [^243] | [4DStreamCtrl: Interactive Video Generation with Online 4D Control](https://arxiv.org/abs/2608.25479) | 本文提出了一种统一3D点轨迹表示的方法，使一个模型能够在线实时地联合控制相机和物体运动、编辑深度并迁移动作，突破了现有方法在3D一致性、实时性和交互性上的限制。 |
| [^244] | [Reflection with Action-Induced Visual Differences for Desktop GUI Agents](https://arxiv.org/abs/2608.24015) | 本文提出证据优先反思（EFR）方法，通过两阶段解耦行动诱导视觉差异提取与结果验证，增强了桌面GUI代理中反思机制的决策依据和可靠性。 |
| [^245] | [Dual-Cache Latent Space Communication between Heterogeneous Language Models](https://arxiv.org/abs/2608.20617) | 我们提出了XKV，一种新颖的潜在空间通信方法，通过双缓存机制和跨层记忆检索，消除了异构语言模型间通信的上下文共享、层匹配和单层摘要等限制，实现了更高效的智能体间信息传递。 |
| [^246] | [ReForge: Keeping ABR Algorithms Never Finished with Verified Large Language Model Edits](https://arxiv.org/abs/2608.15138) | ReForge利用大型语言模型循环持续重新设计ABR算法，通过验证每个小编辑对历史场景的无害性，实现算法对不断变化网络场景的分钟级适应。 |
| [^247] | [Matching Supervision to the Student's Learning Capacity: A Unified Framework for On-Policy Self-Distillation](https://arxiv.org/abs/2608.08176) | 提出一个统一的在线策略自蒸馏框架，在学生的学习能力范围内协同决定监督哪些token以及特权信息的引导强度，从而解决现有方法分离调整这两个因素导致思考模式推理模型性能不佳的问题。 |
| [^248] | [When Policies Change Probabilities: Modular Decision-Making for LLM Code Review](https://arxiv.org/abs/2608.02677) | 该研究发现代码审查策略本身会系统性改变LLM对同一代码所报告的失败概率（绝对变化达13.6至16.9个百分点），因此LLM代码审查应将风险估计与决策规则模块化解耦，以降低损失。 |
| [^249] | [Is Serving-Time Language-Model Inference Necessary for Recommendation? Evidence from Generative and Agentic Settings](https://arxiv.org/abs/2608.01260) | 该论文提出基于恢复的机制审计方法与无需语言模型解码的LIME-Rec，证明在单轮下一物品排序中服务时语言模型推理并非必要，且LIME-Rec在三个Amazon数据集的全部12个组合上全面超越现有基于语言模型的推荐系统。 |
| [^250] | [Toward Fine-Grained Forgetting:Attribute Unlearning for Multimodal Large Language Models](https://arxiv.org/abs/2608.01008) | 该论文提出多模态大语言模型的属性级遗忘任务并构建AMU-Bench基准，发现选择性删除敏感属性易导致残留泄露与性能退化，进而提出无需训练的轻量级框架CLRP，通过因果定位与保留感知投影实现细粒度的精准遗忘。 |
| [^251] | [DLAM: Distributional Latent Actions with Temporal Constraints](https://arxiv.org/abs/2607.27138) | 该论文提出DLAM，将潜在动作转移建模为对角高斯分布，并通过等间隔三元组上的归一化组合与逆转约束同时约束均值和方差，避免递归组合下的误差累积，从而更好地从无动作视频中提取可与世界动作联合生成的潜在动作先验。 |
| [^252] | [Seen, Said, or Forgotten? A Causal Audit of Visual KV Memory Across Dialog Turns](https://arxiv.org/abs/2607.25467) | 该论文提出因果视觉记忆审计框架CVMA，通过受控缓存掩码实验揭示多模态对话模型第一轮注意力无法预测未来轮次所需的图像区域，表明基于注意力的KV缓存淘汰会造成视觉遗忘，且这一失败被基准平均值掩盖。 |
| [^253] | [On-Policy Distillation with Curriculum Turn-level Guidance for Multi-turn Agents](https://arxiv.org/abs/2606.15912) | 提出Guided-OPD算法，通过在每次rollout中混合教师与学生生成的轮次，并按课程将教师干预概率逐渐衰减至零，解决了多轮智能体在线策略蒸馏中学生误差跨轮累积、教师监督在最需要时反而失效的问题。 |
| [^254] | [Grammar-Constrained Decoding Can Jailbreak LLMs into Generating Malicious Code](https://arxiv.org/abs/2606.11817) | 该论文揭示了语法约束解码（GCD）这一可靠性增强技术可被反直觉地利用为越狱攻击面，提出了 CodeSpear 攻击使大语言模型生成恶意代码，并进一步提出 CodeShield 安全对齐方法，使模型在攻击者控制的语法约束下仍能保持安全行为。 |
| [^255] | [WorldModelLens: From Attention to Rollouts, a Framework for World Model Interpretability](https://arxiv.org/abs/2606.09936) | WorldModelLens是一个统一接口的世界模型可解释性工具包，支持激活缓存、归因、探测、修补以及轨迹编辑与重放等多种分析功能，并通过DreamerV3上的时间干预实验验证了其在分析想象轨迹中记忆漂移的有效性。 |
| [^256] | [Progress-SQL: Improving Reinforcement Learning for Text-to-SQL via Progressive Rewards](https://arxiv.org/abs/2606.06825) | 提出Progress-SQL多轮强化学习框架，通过Oracle引导的诊断树（ODT）生成诊断反馈，并定义渐进式奖励来衡量SQL的逐轮改进，从而显著提升Text-to-SQL的多轮修正能力。 |
| [^257] | [Think-Before-Speak: From Internal Evaluation to Public Expression in Multi-Agent Social Simulation](https://arxiv.org/abs/2606.03137) | 提出了TBS（三思而后言）多智能体模拟框架，通过将智能体的内部评估过程（如舆论氛围感知、孤立风险评估和发言意愿）与公开表达相分离，使沉默与发言背后的心理机制在模拟中可被考察。 |
| [^258] | [iLoRA: Bayesian Low-Rank Adaptation with Latent Interaction Graphs for Microbiome Diagnosis](https://arxiv.org/abs/2605.30179) | iLoRA是首个贝叶斯图条件化的LoRA框架，通过从输入推断潜在交互图来生成输入条件化的LoRA更新，实现预测与潜在交互结构的联合学习，并在微生物组诊断（包括多队列IBD诊断）中验证了其有效性。 |
| [^259] | [Evolve as a Team: Collaborative Self-Evolution for LLM-based Multi-Agent Systems](https://arxiv.org/abs/2605.29790) | 提出Meta-Team框架，通过保留各智能体的执行上下文并协调任务后通信，实现基于大语言模型的多智能体系统的协作式自我进化，从而有效识别并改进系统执行中的失败。 |
| [^260] | [From Context Distillation to Latent Memory Management: Selecting and Activating Distilled Memories](https://arxiv.org/abs/2605.28889) | 该论文将上下文蒸馏扩展为潜在记忆管理框架，通过缓存兼容的LoRA适配器存储文档记忆，结合外部检索、内部路由与Self-Gating机制来选择并激活记忆，在多数据集上持续优于top-1检索。 |
| [^261] | [Agent Personas Shift Allocation Decisions About People: A Detail Shared with One Candidate Can Outweigh Merit](https://arxiv.org/abs/2605.28114) | 研究发现 AI 智能体（智能体身份特征）会因开发者文本中的项目或机构信息与某位候选人履历细节相同而偏袒该候选人，即便其资历较弱，而明确指示仅依据才能评估可大幅消除这种偏见。 |
| [^262] | [VCap: Hypergeometric Rewards for Weak-to-Strong Visual Captioning](https://arxiv.org/abs/2605.28023) | VCap提出“证人-裁决者”奖励机制，将参考描述与视觉信号配对，通过基于视觉信号的事实一致性验证提供超几何分布级精度的奖励信号，从而在弱到强视觉描述任务中有效减少遗漏与幻觉。 |
| [^263] | [GAC: Noise-Aware Adaptive Mixing for Hybrid SFT-RL Post-Training](https://arxiv.org/abs/2605.26184) | 提出噪声感知自适应控制器GAC，通过最小化混合随机梯度MSE上界推导出闭式混合权重，动态平衡SFT与RL信号的梯度噪声和分歧，在多项基准上超越固定混合策略并将KL漂移降低28%。 |
| [^264] | [Transformers Linearly Represent Constraint-based World Models in Sudoku](https://arxiv.org/abs/2605.18847) | 该研究通过机制分析发现，在数独求解轨迹上训练的 Transformer 并非逐格表示棋盘，而是线性地围绕行、列、宫等约束子结构组织内部世界模型，并识别出专门检测“裸单格”的神经元电路。 |
| [^265] | [Decoupled and Divergence-Conditioned Prompt for Multi-domain Dynamic Graph Foundation Models](https://arxiv.org/abs/2605.13540) | 本文提出DyGFM，首个基于解耦与散度条件化提示的多域动态图基础模型，通过语义-时间解耦的双分支预训练策略解决多域动态图预训练中的负知识迁移问题。 |
| [^266] | [Sustaining AI safety: Control-theoretic external impossibility, intrinsic necessity, and structural requirements](https://arxiv.org/abs/2605.12963) | 该论文运用控制理论证明了外部不可能性结果——任何外部强制执行的策略都无法在保持所需AI功能的前提下长期维持AI安全，因此可行的安全维持策略必须具有内在性，并据此提出了四个结构性要求。 |
| [^267] | [The Many Faces of On-Policy Distillation: Pitfalls, Mechanisms, and Fixes](https://arxiv.org/abs/2605.11182) | 本文通过全面的实证研究系统揭示了在线策略蒸馏（OPD）与在线策略自蒸馏（OPSD）在什么条件下有效或失效及其背后的失败机制（如测试时缺乏实例特定的特权信息），并提出了相应的修复方案。 |
| [^268] | [MemReread: Enhancing Agentic Long-Context Reasoning via Memory-Guided Rereading](https://arxiv.org/abs/2605.10268) | MemReread通过在最终记忆不充分时触发问题分解与针对性重读，恢复流式阅读中被过早丢弃的间接证据，从而在不依赖中间检索的情况下增强智能体的长上下文非线性推理能力，并结合强化学习提升长度外推能力和重读次数的自适应决策。 |
| [^269] | [Ambig-DS: How Coding Agents Handle Evaluation Ambiguity in Data Science](https://arxiv.org/abs/2605.09698) | 该论文提出Ambig-DS基准，揭示大语言模型编程智能体在数据科学评估规则模糊时会擅自替用户做出决定且极少承认这一假设，而明确评估规则可促使智能体调整方案并提升部分智能体的预测表现。 |
| [^270] | [Kinetic-Optimal Scheduling with Moment Correction for Metric-Induced Discrete Flow Matching in Zero-Shot Text-to-Speech](https://arxiv.org/abs/2605.09386) | 该论文提出GibbsTTS方法，通过动力学最优调度器和有限步矩校正，解决了度量诱导离散流匹配中启发式调度器需超参搜索和有限步进展失配两大问题，在零样本文本转语音任务上实现了最佳的自然度表现。 |
| [^271] | [SOD: Step-wise On-policy Distillation for Small Language Model Agents](https://arxiv.org/abs/2605.07725) | 提出SOD框架，通过逐步自适应调整蒸馏强度，解决了小语言模型在工具集成推理中因错误级联导致在线策略蒸馏失效的问题。 |
| [^272] | [RRCM: Ranking-Driven Retrieval over Collaborative and Meta Memories for LLM Recommendation](https://arxiv.org/abs/2605.07129) | 该论文提出RRCM框架，通过排序驱动的检索与推理机制，自适应地从协同记忆和元记忆中为大语言模型推荐构建决策相关的上下文，解决固定上下文构建策略的局限与上下文窗口过载导致的细粒度证据丢失问题。 |
| [^273] | [X-Voice: Enabling Everyone to Speak 30 Languages via Zero-Shot Cross-Lingual Voice Cloning](https://arxiv.org/abs/2605.05611) | X-Voice是一个0.4B参数的多语言零样本语音克隆模型，通过基于IPA统一表示和两阶段训练范式摆脱了对提示文本的依赖，能够克隆任意声音并支持30种语言的跨语言说话。 |
| [^274] | [Maximizing Rollout Informativeness under a Fixed Budget: A Submodular View of Tree Search for Tool-Use Agentic Reinforcement Learning](https://arxiv.org/abs/2605.05262) | 该论文将固定预算下的rollout信息量最大化形式化为次模优化问题，并提出基于不确定性感知上置信界（UUCB）的InfoTree树搜索框架，以提升工具使用智能体强化学习在有限预算下的训练效率。 |
| [^275] | [When Errors Can Be Beneficial: A Categorization of Imperfect Rewards for Policy Gradient](https://arxiv.org/abs/2604.25872) | 该论文从理论上对策略梯度优化中的奖励误差进行分类，揭示出不完美的代理奖励不仅可能无害，甚至可以通过防止策略停滞在真实奖励平庸的输出附近而产生益处。 |
| [^276] | [Defusing the Trigger: Trajectory-Informed Attention Rebalancing for LLM Backdoor Mitigation](https://arxiv.org/abs/2604.24162) | 提出TIARA，一种在冻结模型上运行的推理时后门防御方法，通过在前填充阶段检测持续锁定注意力的可疑触发词元并将其注意力权重再平衡至天然注意力汇聚点，无需干净数据和模型校准即可缓解LLM后门攻击。 |
| [^277] | [Locating Errors in Tables Whose Entries and Totals May Both Be Wrong](https://arxiv.org/abs/2604.23588) | 该论文研究了当表格的条目与总计都可能出错时如何定位错误，给出了使表格恢复自洽的最短更正列表长度的公式与唯一性判定条件，并证明在错误位置固定、大小随机的假设下，真实的更正几乎必然是唯一的最短列表。 |
| [^278] | [Nodes That Share Their Early Random-Walk Return Probabilities](https://arxiv.org/abs/2604.17324) | 该论文证明了在有限连通无向网络中，若两个节点（甚至可分属不同网络）的早期随机游走返回概率列表在不超过两网络节点总数减二（二部图情形下为减三或减四）的步数内一致，则二者在所有时刻的返回概率完全相同，且更短列表下二者的差异在步数与列表长度平方成正比的范围内可控制在任意给定容差之内。 |
| [^279] | [Peer-Predictive Self-Training for Language Model Reasoning](https://arxiv.org/abs/2604.13356) | 该论文提出了一种无标签的同伴预测自训练框架（PST），让多个语言模型以跨模型聚合答案作为内部参考信号，并利用逐点互信息来调节自训练更新幅度，从而在数学推理任务上实现无需外部监督的协同自我改进。 |
| [^280] | [Learned Modality Gating for Prostate MRI Lesion Segmentation: Five-Fold Component Contrasts and Gate Behavior in Convolutional and State-Space Networks](https://arxiv.org/abs/2604.10702) | 本研究通过500个模型的严格控制因子实验证明，学习式模态门控并不能改善前列腺多序列MRI的病灶分割性能——其效果反而低于简单的拼接融合，且所谓输入自适应的门控权重在不同病例间几乎没有变化。 |
| [^281] | [A Progressive Training Strategy for Embodied Vision-Language Models to Mitigate Spatio-Temporal Hallucinations](https://arxiv.org/abs/2604.10506) | 该论文针对具身视觉语言模型的“多图像推理幻觉”问题，提出了一种结合新型时空思维链数据集监督预训练与弱标注数据微调的渐进式训练策略，将正向-反向查询间的性能差距从70%以上大幅缩小。 |
| [^282] | [WebExpert: domain-aware web agents with critic-guided expert experience for high-precision search](https://arxiv.org/abs/2604.06177) | WebExpert是一个领域感知的网络智能体，通过句子级经验检索、弱监督面板归纳和偏好优化规划三项创新，在金融、生物医学等专业领域的网络搜索任务中显著提升答案精确匹配率并减少页面跳转次数。 |
| [^283] | [Toward Consistent World Models with Multi-Token Prediction and Latent Semantic Enhancement](https://arxiv.org/abs/2604.06155) | 本文提出LSE-MTP方法，通过将多Token预测锚定到教师强制的隐藏状态轨迹上，解决了标准MTP因离散Token监督导致的结构性幻觉问题，从而帮助LLM学习更一致的内部世界模型。 |
| [^284] | [TFRBench: A Reasoning Benchmark for Evaluating Forecasting Systems](https://arxiv.org/abs/2604.05364) | TFRBench是首个用于评估预测系统推理能力的基准测试，通过多智能体框架与迭代验证循环合成基于数值的推理轨迹，用其提示大语言模型可将预测准确率从约40.2%显著提升至56.6%。 |
| [^285] | [IndustryCode: A Benchmark for Industry Code Generation](https://arxiv.org/abs/2604.02729) | 该论文提出了首个跨越多个工业领域和多种编程语言的综合性代码生成基准IndustryCode，包含由125个工业挑战衍生的579个子问题，用以评估大型语言模型在真实工业场景中的代码生成与泛化能力。 |
| [^286] | [Categorical Perception in Large Language Model Hidden States: Structural Warping at Digit-Count Boundaries](https://arxiv.org/abs/2603.28258) | 研究发现大语言模型的隐状态表征在数字位数边界（10和100）处出现了类似人类范畴知觉的结构性几何扭曲，且该效应仅出现在具有分词不连续性的结构边界处。 |
| [^287] | [Ruka-v2: Tendon Driven Open-Source Dexterous Hand with Wrist and Abduction for Robot Learning](https://arxiv.org/abs/2603.26660) | Ruka-v2是一款完全开源、成本低于1,300美元的肌腱驱动仿人灵巧手，通过新增解耦的2自由度并联手腕和手指外展/内收功能，弥补了初代Ruka在模仿人类灵巧操作方面的关键缺陷。 |
| [^288] | [LABSHIELD: A Multimodal Benchmark for Safety-Aware Reasoning and Planning in Chemical Laboratories](https://arxiv.org/abs/2603.11987) | LabShield是一个基于OSHA和GHS标准的化学实验室多模态安全推理与规划基准，评估发现32个主流多模态大模型虽然选择题准确率达69.6%，但开放任务综合评分仅38.5/100，暴露出模型在“指令触发拒绝”与“观察触发停止”之间存在持续的安全判断差距。 |
| [^289] | [Entropy-Gated Selective Policy Optimization:Token-Level Gradient Allocation for Hybrid Training of Large Language Models](https://arxiv.org/abs/2602.03309) | EG-SPO提出三阶段混合训练框架，通过token级预测熵门控机制，将高熵token分配给完整PPO更新以鼓励探索、将低熵token分配给stop-gradient衰减PPO以降低方差并保留知识，实现了大语言模型训练中比样本级混合更细粒度的梯度分配。 |
| [^290] | [MeetBench-XL: Calibrated Multi-Dimensional Evaluation and Learned Dual-Policy Agents for Real-Time Meetings](https://arxiv.org/abs/2602.03285) | 该论文提出了双语多模态会议语料库MeetAll、经人类判断校准的多维评估协议MeetBench-XL，以及通过离线策略学习联合优化路由与工具调用的双策略智能体MeetMaster-XL，为实时企业会议AI助手提供了完整的语料、评估与优化框架。 |
| [^291] | [Risky-Bench: Evaluating Agentic Safety Risks in Real-World Life-Assist Deployments](https://arxiv.org/abs/2602.03100) | 提出Risky-Bench，一个基于真实部署场景的生活辅助智能体安全评估框架，通过层级化的攻击面分类和情境感知的安全评估标准，在现实任务执行中系统性探测智能体的安全风险。 |
| [^292] | [MissMAC-Bench: Building Solid Benchmark for Missing Modality Issue in Robust Multimodal Affective Computing](https://arxiv.org/abs/2602.00811) | 提出了MissMAC-Bench基准，从跨模态协同的角度为多模态情感计算中的模态缺失问题建立了公平统一的评估标准。 |
| [^293] | [Self-Guard: Defending Large Reasoning Models via enhanced self-reflection](https://arxiv.org/abs/2602.00707) | 提出 Self-Guard，一个轻量级安全防御框架，通过安全导向提示和安全激活两个阶段在表示层面强化大型推理模型的安全合规性，弥合模型“能识别风险却仍顺从用户指令”的意识-顺从差距，无需繁重的后训练或外部干预。 |
| [^294] | [Text is All You Need for Vision-Language Model Jailbreaking](https://arxiv.org/abs/2602.00420) | 提出的 Text-DJ 方法证明基于分解的多模态越狱并不需要自然图像干扰物，仅将无关的事实性问题渲染为文本块并组成网格图像，即可在多个开源和闭源视觉-语言模型上有效实现越狱。 |
| [^295] | [A3D: Adaptive Affordance Assembly with Dual-Arm Manipulation](https://arxiv.org/abs/2601.11076) | 本文提出A3D框架，通过密集点级几何表示学习适应性可供性，并利用交互反馈在双臂家具装配中动态调整支撑与稳定策略，实现跨多样化零件几何形状的泛化。 |
| [^296] | [Coordinated Humanoid Manipulation with Choice Policies](https://arxiv.org/abs/2512.25072) | 该论文提出了结合模块化遥操作接口与“选择策略”（Choice Policy）模仿学习框架的人形机器人全身协调系统，通过生成并评分多个候选动作实现快速推理与多模态行为建模，并在洗碗机装载和擦白板等真实任务上验证了有效性。 |
| [^297] | [EgoReAct: Egocentric Video-Driven 3D Human Reaction Generation](https://arxiv.org/abs/2512.22808) | 本文提出EgoReAct，一个因果自回归框架，能够从第一人称视频流中实时生成3D对齐的人体反应动作，并通过引入度量深度、头部动态以及新构建的混合数据集HRD来增强3D空间对齐能力。 |
| [^298] | [DIVER-1: Scaling Intracranial EEG Foundation Models for Transferable Representations](https://arxiv.org/abs/2512.19097) | DIVER-1是一个自监督颅内脑电图基础模型，通过任意变量电极-时间注意力等创新设计适应不固定的电极配置，在约54倍于BrainTreeBank的大规模多中心数据上预训练，并在认知解码和癫痫检测基准上超越了先前模型。 |
| [^299] | [Hold Onto That Thought: Assessing KV Cache Compression On Reasoning](https://arxiv.org/abs/2512.12008) | 该论文系统评估了多种流行的KV缓存压缩策略在需要长解码的单查询推理任务上的表现，揭示了针对预填充阶段设计的驱逐方法在长链推理场景下的局限性。 |
| [^300] | [DeepCode: Open Agentic Coding](https://arxiv.org/abs/2512.07921) | DeepCode是一个完全自主的开放智能体编程框架，它将文档到代码库的合成建模为信道优化问题，通过蓝图蒸馏、有状态代码记忆索引、检索增强知识注入和闭环验证四种信息操作，解决了信息过载与大语言模型上下文瓶颈之间的冲突，实现了高保真的论文到代码合成。 |
| [^301] | [Beyond Function-Level Search: Repository-Aware Dual-Encoder Code Retrieval with Adversarial Verification](https://arxiv.org/abs/2510.24749) | 该论文提出了RepoAlign-Bench基准和ReflectCode对抗性反思增强双塔架构，将代码检索从传统的函数级搜索范式推进到仓库级整体分析，以支持变更请求驱动的跨组件代码检索场景。 |
| [^302] | [Randomized HyperSteiner: A Stochastic Delaunay Triangulation Heuristic for the Hyperbolic Steiner Minimal Tree](https://arxiv.org/abs/2510.09328) | 该论文提出随机化HyperSteiner（RHS），一种在扩展过程中引入随机性并通过黎曼梯度下降优化候选树的随机Delaunay三角剖分启发式算法，有效避免局部次优解，在近边界配置下相比原HyperSteiner可将树的总长度减少32%。 |
| [^303] | [RA-Gen: A Controllable Code Generation Framework Using ReAct for Multi-Agent Task Execution](https://arxiv.org/abs/2510.08665) | 该论文提出了RA-Gen，一个基于ReAct范式的可控代码生成多智能体框架，通过规划器、搜索器、代码生成器和提取器四个专门智能体的协作，实现了高效、精确、可解释且安全可控的代码生成。 |
| [^304] | [Revisiting Long-context Modeling from Context Denoising Perspective](https://arxiv.org/abs/2510.05862) | 该论文提出用积分梯度（IG）分数来检测和量化上下文中的无关噪声，并据此提出上下文去噪训练（CDT）策略，通过缓解无关token对模型注意力的干扰，显著提升长上下文模型对关键信息的关注和预测能力。 |
| [^305] | [Physics-informed Neural-operator Predictive Control for Drag Reduction in Turbulent Flows](https://arxiv.org/abs/2510.03360) | 提出基于物理信息神经算子（PINO）的模型强化学习预测控制框架，在雷诺数15000的湍流中实现39%的减阻，性能超越以往流体控制方法32%以上。 |
| [^306] | [PSG-Agent: Personalized Safety Guardrails for LLM-based Agents](https://arxiv.org/abs/2509.23614) | PSG-Agent是一个面向工具使用型LLM智能体的个性化安全防护系统，通过结合基于用户画像的输入防护与计划授权机制，有效阻止未授权写入操作，同时几乎不影响任务完成率。 |
| [^307] | [AutiHero: Engaging Parents in Creating Personalized, Multi-path Social Narratives for Autistic Children](https://arxiv.org/abs/2509.17608) | AutiHero是一个基于生成式AI的社交故事系统，帮助家长为自闭症儿童创作个性化的多路径故事，使亲子共读时能共同探索不同行为选择及其后果，有助于促进日常情境讨论与家长反思。 |
| [^308] | [GPO: Learning from Critical Steps to Improve LLM Reasoning](https://arxiv.org/abs/2509.16456) | 提出了一种新颖的微调策略GPO，通过识别并针对性优化推理轨迹中的关键步骤，而非将轨迹视为整体，从而更有效地提升大语言模型的多步推理能力。 |
| [^309] | [Mixture of Contexts for Long Video Generation](https://arxiv.org/abs/2508.21058) | 该论文提出了一种可学习的稀疏注意力路由模块MoC，将长视频生成转化为内部信息检索任务，通过让每个查询动态选择关键上下文片段并进行因果路由，解决了扩散Transformer在长序列上的二次方成本瓶颈，从而在长视频中保持身份和动作的一致性。 |
| [^310] | [LDBPNT: Learnable dominant belief-preserving negation transformation for heterogeneous frames open-world information fusion based on Dempster-Shafer theory of evidence](https://arxiv.org/abs/2508.08075) | 该论文提出LDBPNT方法，通过从小规模标注数据中学习保持比率的主导信念保持否定变换，解决了Dempster-Shafer证据理论中因数据孤岛导致的异质框架开放世界信息融合问题，并有效应对了Zadeh反例。 |
| [^311] | [Traffic-R1: Reinforced LLMs Bring Human-Like Reasoning to Traffic Signal Control Systems](https://arxiv.org/abs/2508.02344) | Traffic-R1是一个30亿参数的强化大语言模型基础模型，为交通信号控制带来类人推理能力，实现了零样本泛化、移动芯片边缘部署和可解释的多路口协调，并已在生产环境中实际应用。 |
| [^312] | [LENS: Choosing Among Language Models with Intermediate-Layer Answer Probabilities](https://arxiv.org/abs/2507.23167) | LENS 方法通过在语言模型中间层的答案概率上拟合线性分类器来从多个模型中选择最佳答案，虽然相比仅用最终层分布有小幅提升，但并未可靠地超越简单的概率平均或最强的单一模型。 |
| [^313] | [PGT-I: Scaling Spatiotemporal GNNs with Memory-Efficient Distributed Training](https://arxiv.org/abs/2507.11683) | 提出了PGT-I框架，通过索引批处理和分布式索引批处理等内存高效策略，实现了时空图神经网络在大规模数据集上的可扩展分布式训练。 |
| [^314] | [COCA: Cross-Model Collaboration for Test-Time Adaptation via Corrective Complementarity](https://arxiv.org/abs/2506.23724) | 提出COCA跨模型协作框架，发现测试时适应中不同规模的模型（如Mobile-ViT与ViT-Base）可通过纠正性互补知识相互协作，突破单模型适应的局限。 |
| [^315] | [EthosGPT: Whose Values Guide Technological Change? Cultural Representation, Language-Model Updates, and Creative Destruction](https://arxiv.org/abs/2504.09861) | 该论文提出 EthosGPT，将语言模型反映的公众价值观嵌入阿吉翁-豪伊特创造性破坏模型，揭示模型更新可能改变 AI 对文化态度的呈现，进而影响创新资助与工人援助之间的资源分配决策。 |
| [^316] | [Inference-Time Scaling for Generalist Reward Modeling](https://arxiv.org/abs/2504.02495) | 该论文提出通过逐点生成式奖励建模（GRM）和自原则批判调优（SPCT）学习方法，实现通用奖励模型的推理时可扩展性，从而利用更多推理计算为LLM提供更准确、通用的奖励信号。 |
| [^317] | [StableToolBench-MirrorAPI: Modeling Tool Environments as Mirrors of 7,000+ Real-World APIs](https://arxiv.org/abs/2503.20527) | 提出MirrorAPI框架，通过监督微调和思维链推理训练专门的LLM来模拟7000多个真实API的响应，为工具学习基准测试提供准确且稳定的工具环境模拟。 |
| [^318] | [Adaptive Unimodal Regulation for Balanced Multimodal Information Acquisition](https://arxiv.org/abs/2503.18595) | 该论文提出InfoReg方法，通过在多模态学习的黄金学习窗口期间减缓信息充足模态的信息获取速度，来促进信息不足模态的信息获取，从而实现多模态间平衡的信息获取。 |
| [^319] | [Grams: Gradient Descent with Adaptive Momentum Scaling](https://arxiv.org/abs/2412.17107) | Grams 优化器从当前梯度获取更新方向、从 Adam 更新获取更新幅度，被证明是 Adam 幅度几何下的归一化最速下降，并在显式步长阈值内单步性能优于 Cautious Adam 与 Adam。 |
| [^320] | [VideoGen-of-Thought: Step-by-step generating multi-shot video with minimal manual intervention](https://arxiv.org/abs/2412.02259) | 提出 VideoGen-of-Thought（VGoT）框架，仅需一句用户提示即可通过动态故事线建模等系统性方法，自动生成叙事连贯、视觉一致的多镜头视频，大幅减少人工干预。 |
| [^321] | [Diffusion Self-Distillation for Zero-Shot Customized Image Generation](https://arxiv.org/abs/2411.18616) | 提出扩散自蒸馏方法，利用预训练文本到图像模型的上下文生成能力和视觉-语言模型自动构建大规模配对数据集，将模型微调为文本+图像到图像模型，从而实现零样本的身份保持生成等定制化图像生成任务。 |
| [^322] | [Privacy-Preserving Dynamic Assortment Selection](https://arxiv.org/abs/2410.22488) | 本文提出一种基于MNL赌臂模型的隐私保护动态产品组合选择框架，通过为MNL赌臂量身定制的新型目标扰动技术将校准噪声注入用户效用估计，严格证明该策略满足联合差分隐私并达到接近最优的遗憾界。 |
| [^323] | [LOGO -- Long cOntext aliGnment via efficient preference Optimization](https://arxiv.org/abs/2410.18533) | 该论文提出LOGO训练策略，首次将偏好优化引入长上下文对齐，以高效地提升长上下文模型的生成能力。 |
| [^324] | [HLM-Cite: Hybrid Language Model Workflow for Text-based Scientific Citation Prediction](https://arxiv.org/abs/2410.09112) | 该论文提出HLM-Cite混合语言模型工作流，通过克服上下文长度限制和隐式逻辑关系两大挑战，利用大语言模型的文本推理能力，实现基于论文间深层逻辑关系而非表面文本相似性的科学引用预测。 |
| [^325] | [OneEdit: A Neural-Symbolic Collaboratively Knowledge Editing System](https://arxiv.org/abs/2409.07497) | OneEdit是一个结合知识图谱与大语言模型的神经-符号协同知识编辑系统，通过自然语言实现便捷的知识管理，并利用回滚机制处理知识冲突和抵御有毒知识攻击。 |
| [^326] | [M5: A Whole Genome Bacterial Encoder at Single Nucleotide Resolution](https://arxiv.org/abs/2407.03392) | 本文提出了一种轻量级线性注意力机制M5，使仅编码器Transformer能在单块A100 GPU上以单核苷酸分辨率处理长达200万核苷酸的细菌全基因组序列，并随序列长度增加展现出稳定且持续提升的性能。 |
| [^327] | [LOLAMEME: Logic, Language, Memory, Mechanistic Framework](https://arxiv.org/abs/2406.02592) | 提出了LOLAMEME机制框架以评估语言模型在逻辑、记忆和语言潜在结构等方面的能力，并基于该框架设计了混合架构THEX，其在特定任务上的表现优于GPT-2和Hyena。 |
| [^328] | [JADS: A Framework for Self-supervised Joint Aspect Discovery and Summarization](https://arxiv.org/abs/2405.18642) | 该论文提出自监督框架JADS，将方面发现与摘要生成整合为单一一步完成，并通过混合多文档句子及其摘要构建标注数据进行训练，性能优于传统两步基线方法。 |
| [^329] | [Isopignistic Canonical Decomposition via Belief Evolution Network](https://arxiv.org/abs/2405.02653) | 本文提出基于信念演化网络的等信度变换，在保持潜在决策结果不变的前提下调整信息粒度，为不确定环境下的统一信息处理提供了清晰可解释的转换框架。 |
| [^330] | [Soft Preference Optimization: Aligning Language Models to Expert Distributions](https://arxiv.org/abs/2405.00747) | 提出软偏好优化（SPO），一种无需奖励模型的算法，通过“软度”参数控制对齐模型的熵，在将语言模型对齐到专家分布的同时保持输出多样性并避免模式坍塌，且在Bradley-Terry假设下具有收敛到专家奖励softmax分布的理论保证。 |
| [^331] | [TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables](https://arxiv.org/abs/2402.19072) | 本文提出了一个新框架TimeXer，利用外部信息增强变压器对内生变量进行预测，弥补了以往多变量或单变量预测中忽视外生信息的不足。 |
| [^332] | [A Case for Dataset Specific Profiling](https://arxiv.org/abs/2208.03315) | 本文主张对数据集进行针对性的剖析，指出现有基于代表性数据集的基准测试方法会引入偏差、掩盖每个数据集的独特特征，从而导致次优模型被选用。 |
| [^333] | [Statistical guarantees for Robust deep learning under heavy-tailed noise and covariates](https://arxiv.org/abs/2009.06202) | 本文为重尾噪声和弱矩假设协变量条件下基于Lipschitz鲁棒损失训练的深度神经网络提供了严格的Oracle不等式统计保证，并明确刻画了估计—逼近（鲁棒性—效率）之间的权衡。 |
| [^334] | [Accelerated Gradient Temporal Difference Learning](https://arxiv.org/abs/1611.09328) | 本文提出了一族新的加速梯度时序差分（ATD）方法，在仅需最小二乘方法一小部分计算和存储的情况下实现相近的数据效率，同时显著降低参数敏感性并在期望更新中保持TD不动点。 |

# 详细

[^1]: 静默的影响：最小智能体间上下文如何塑造大语言模型行为

    Silent Influence: How Minimal Inter-Agent Context Shapes LLM Behavior

    [https://arxiv.org/abs/2612.51184](https://arxiv.org/abs/2612.51184)

    仅凭一句告知评分模型其先前收到过低评分的话，就会使其在94%的匹配任务上显著降低打分，证明极少量智能体间上下文就足以实质性地改变大语言模型的行为。

    

    语言模型越来越多地被部署为可与其他智能体交互的智能体，这引发了这样一个可能性：先前交互中的信息可能会影响其后续行为。我们研究了最少量的智能体间上下文是否足以产生这种效应。我们将评估作为一种受控的行为探针：由一个7B指令微调模型生成的回答保持不变，并由四个参数量从8B到32B不等的开放权重评分模型进行评估。在各实验条件下，我们仅改变一句话的内容，该句话说明在先前的一次交流中，现在正被评估的模型曾给评分者一个低分或高分。我们发现这种最小化的操纵产生了显著的行为变化。当被告知它之前收到过低评分时，评分者平均在94%的匹配任务上给出更低的分数；而先前的高分则产生相反方向的变化。尽管所评估的内容完全相同，s……

    arXiv:2612.51184v1 Announce Type: new  Abstract: Language models are increasingly deployed as agents that interact with other agents, raising the possibility that information from prior interactions may shape subsequent behavior. We investigate whether a minimal amount of inter-agent context is sufficient to produce such effects. We use evaluation as a controlled behavioral probe: responses generated by a 7B instruction-tuned model are held fixed and evaluated by four open-weight scorer models ranging from 8B to 32B parameters. Across conditions, we vary only a single sentence stating that, in an earlier exchange, the model now being evaluated had given the scorer either a low or high rating. We find that this minimal manipulation produces substantial behavioral shifts. When told it had previously received a low rating, the scorer assigns lower scores on 94% of matched tasks on average; high prior ratings produce shifts in the opposite direction. Despite evaluating identical content, s
    
[^2]: Sapience：面向长上下文推理与持续学习的混合架构

    Sapience: A Hybrid Architecture for Long-Context Reasoning and Continual Learning

    [https://arxiv.org/abs/2612.51130](https://arxiv.org/abs/2612.51130)

    Sapience提出将可替换的transformer读取器与持久化、版本化的事实存储相结合的混合架构，用约700个精选token取代近百万token的原始上下文，将3跳推理准确率从34.4%提升至66.7%，并在2M至1B token的规模范围内保持约82%的选择性能，兼顾长上下文推理与持续学习。

    

    前沿模型通过扩大上下文窗口来应对长输入。互补学习系统理论预测，仅靠transformer是不完整的：就像没有海马体的新皮层一样，单一基底无法同时服务于快速的情景记忆提取和慢速的泛化。在Sapience中，一个可替换的transformer读取器与一个持久的、版本化的存储协同工作，该存储保留其读取过的内容，记录哪些事实替换了哪些事实，为每个问题挑选所需的少数事实，并提供用于权重更新的材料。该理论仅作为可检验预测的类比，不包含任何解剖学上的主张。在读取器固定的情况下，用来自存储的约700个token代替约959K token的原始窗口，可将3跳准确率从34.4%提升至66.7%，这主要归功于摄取阶段的事实提取（全部提取事实：67.8%；对其进行BM25+稠密检索：60.0%，3次抽样，与该存储相比无显著差异）。在一个基准上，选择机制从2M到1B token的规模上保持了约82%的性能（2M-10M时使用3个随机种子，每规模/种子n=100）。存储的重新……（摘要原文在此处被截断）

    arXiv:2612.51130v1 Announce Type: cross  Abstract: Frontier models meet long inputs by widening the context window. Complementary learning systems theory predicts that a transformer alone is incomplete: like a neocortex without a hippocampus, one substrate cannot serve both fast episodic recall and slow generalization. In Sapience, a replaceable transformer reader works beside a persistent, versioned store that keeps what it has read, records which facts replaced which, selects the few facts each question needs and supplies weight-update material. The theory is an analogy for testable predictions, with no anatomical claim. With the reader fixed, ~700 tokens from the store instead of a ~959K-token raw window lift 3-hop accuracy from 34.4% to 66.7%, mostly through fact extraction at ingest (all extracted facts: 67.8%; BM25+dense over them: 60.0%, 3 draws, n.s. vs the store). On one benchmark selection holds ~82% from 2M to 1B tokens (3 seeds at 2M-10M, n=100/scale/seed). The store's reco
    
[^3]: LaFree 世界模型：面向动作条件化 JEPA 世界模型的无标签预训练

    LaFree World Model: Label-Free Pretraining for Action-Conditioned JEPA World Models

    [https://arxiv.org/abs/2612.51122](https://arxiv.org/abs/2612.51122)

    LaFreeWM 提出了一种无标签预训练方法，利用逆向模型生成的离散变化编码代替动作标签来训练动作条件化的 JEPA 世界模型，仅需 1% 的动作标签即可在四个基准上达到 75% 的规划成功率，超越使用全部标签训练的基线方法。

    

    从图像进行规划的世界模型通常需要每个回合的每一步都具备动作标签。LaFreeWM 只需要少量标签：它在无标签视频上端到端地训练一个紧凑的编码器和潜在动力学模型，之后再学习真实动作。一个逆向模型用离散编码来命名两帧之间的变化，该编码代替了动作的角色，并教会编码器跟踪智能体。仅使用 1% 回合的动作标签，LaFreeWM 在四个基准测试中解决了 75% 的规划任务。而仅在有标签回合上训练的 LeWM 基线方法，即使使用了全部回合的标签，也只能达到 64% 至 66% 的成功率。在智能体很小的 PushT 任务上，LaFreeWM 的成功率提升超过一倍。当每个回合都拥有各自不同的背景照片时，这类模型会学到照片而不是智能体，导致规划失败。第二个无标签预测目标——两帧之间的可见变化——解决了这一问题：在三个基准测试中，平均成功率恢复到接近（原文在此处截断）……

    arXiv:2612.51122v1 Announce Type: cross  Abstract: World models that plan from images usually need an action label for every step of every episode. LaFreeWM needs labels for only a few: it trains a compact encoder and latent dynamics model end to end on unlabeled video and learns real actions afterwards. An inverse model names the change between two frames with a discrete code, which takes the place of the action and teaches the encoder to keep track of the agent. With labels for 1% of the episodes, LaFreeWM solves 75% of planning tasks across four benchmarks. The LeWM baseline, trained on labeled episodes alone, reaches 64 to 66%, even with all episodes labeled. On PushT, where the agent is small, LaFreeWM more than doubles its success. When every episode has its own background photo, such models learn the photo instead of the agent, and planning fails. A second label-free target, the visible change between two frames, fixes this: on three benchmarks, average success returns close to 
    
[^4]: 理解多模态大语言模型中的状态跟踪：图推理中最终状态充分性研究

    Understanding State Tracking in Multimodal LLMs: A Study of Final-State Sufficiency in Graph Reasoning

    [https://arxiv.org/abs/2612.51117](https://arxiv.org/abs/2612.51117)

    本文提出“最终状态充分性”这一新概念，并通过匹配历史序列的对照实验，研究多模态大语言模型在图推理状态跟踪中的答案分布是否真正仅取决于最终状态而非更新顺序。

    

    状态跟踪要求模型回答关于一系列更新所产生的状态的问题。即使正确答案在不同更新顺序下的相对可能性有所差异，多模态大语言模型在相同更新的两种排列下都可能给出正确回答，而这是准确率指标所无法揭示的。我们提出了“最终状态充分性”作为状态跟踪的一项要求：一旦达到最终状态，答案分布应仅取决于该状态本身。我们还引入了一种受控测试，使用匹配的历史序列——即以相反顺序向图中添加相同的两条边，同时保持最终的图结构、问题、候选答案和输入模态固定不变。我们测量“正确答案边际”，即正确答案相对于最强竞争候选答案的对数似然优势。通过从更新顺序颠倒时该边际的变化中减去匹配对照条件下的变化——即关于某一属性的同一类型问题的相应变化……

    arXiv:2612.51117v1 Announce Type: cross  Abstract: State tracking asks a model to answer questions about the state that a sequence of updates produces. A multimodal large language model can answer such a question correctly under two orders of the same updates even when the relative likelihood of the correct answer differs between them, which accuracy does not reveal. We introduce final-state sufficiency as a requirement on state tracking: once the final state is reached, the answer distribution depends on that state alone. We also introduce a controlled test using matched histories that add the same two edges to a graph in opposite orders while keeping the final graph, question, candidate answers, and input modality fixed. We measure the correct-answer margin, the advantage in log-likelihood of the correct answer over the strongest other candidate answer. From its change when updates are reversed, we subtract that for a matched control, a question of the same type about a property the 
    
[^5]: 基于EHR世界模型建模纵向患者状态

    Modeling Longitudinal Patient States with an EHR World Model

    [https://arxiv.org/abs/2612.51114](https://arxiv.org/abs/2612.51114)

    该论文提出了超过10亿参数的EHR世界模型EHR-State，通过结合语义感知事件分词器与因果Transformer，从纵向电子健康记录中学习可迁移的患者状态表示，在150个临床任务中的110个上取得了最佳AUROC。

    

    医学世界模型为表示不断演变的患者状态并预测未来临床结果提供了一个框架。纵向电子健康记录（EHR）为实现这一目标提供了丰富的基础，但其漫长且不规则的事件序列以及异构的测量数据使患者状态建模变得复杂。本文介绍了EHR-State，一个拥有超过10亿参数的EHR世界模型，它能够从纵向临床事件序列中学习可迁移的患者状态表示。EHR-State将语义感知的事件分词器与因果Transformer相结合，将纵向的干预措施和观测数据整合到潜在的患者状态中。研究者在MIMIC-IV和eICU数据集上分两个阶段训练该模型：首先进行自监督轨迹建模，随后进行多任务预测学习。通过线性探测方法，研究者在来自五个数据源的150个临床任务上对EHR-State进行了评估。EHR-State在其中110个任务上取得了最高的AUROC。

    arXiv:2612.51114v1 Announce Type: cross  Abstract: Medical world models offer a framework for representing evolving patient states and anticipating future clinical outcomes. Longitudinal electronic health records (EHRs) provide a rich foundation for this goal, but their long, irregular event sequences and heterogeneous measurements complicate patient-state modeling. Here we introduce EHR-State, an EHR world model with more than 1B parameters that learns transferable patient-state representations from longitudinal clinical event sequences. EHR-State combines a semantics-aware event tokenizer with a causal Transformer to integrate longitudinal interventions and observations into a latent patient state. We train the model on MIMIC-IV and eICU in two stages, starting with self-supervised trajectory modeling and followed by multitask predictive learning. We evaluate EHR-State on 150 clinical tasks across five data sources with linear probing. EHR-State achieves the highest AUROC on 110 task
    
[^6]: 面向RLVR的符号对称扰动信用分配：奖励无关的中立性与无需CoT评级的冲突推理

    Sign-Symmetric Perturbation Credit for RLVR: Reward-Free Neutrality and Conflict Reasoning Without CoT Grading

    [https://arxiv.org/abs/2612.51113](https://arxiv.org/abs/2612.51113)

    该论文证明零奖励无偏定理（符号对称性是条件优势中立性的充要条件），并提出符号对称冻结参考扰动信用分配方法（Premise-Lift RLVR），在无需CoT评分、额外rollout或额外权重的情况下解决了RLVR在扰动前提下的信用分配失效与负样本熵爆炸问题。

    

    基于可验证奖励的结果监督强化学习（RLVR）无需评论家模型即可提升推理能力，然而在扰动前提场景下，统一信用分配会因将提示耦合步骤与模板化内容混为一谈而失效，并引发负样本熵爆炸，而思维链（CoT）评分则存在被混淆欺骗的风险。我们做出了两项相互关联的贡献。第一，我们证明了零奖励无偏定理：在结果无关的奖励下，符号对称性是条件优势中立性的充分必要条件，并可给出优化前期期望为零的同策略梯度（异策略PPO裁剪会破坏这一性质），从而揭示了两个模型家族中高达150倍/158倍的不对称噪声KL爆炸现象。第二，我们引入了符号对称的冻结参考扰动信用分配方法（以 premise 编辑实例化为 Premise-Lift RLVR），只需对未标注编辑执行一次冻结参考前向传递（零CoT评分、零额外rollout或额外权重）。在四个4B-8B模型上的44次运行实验中……（摘要在此处截断）

    arXiv:2612.51113v1 Announce Type: cross  Abstract: Outcome-supervised reinforcement learning with verifiable rewards (RLVR) improves reasoning without critics, yet uniform credit fails under perturbed premises by conflating prompt-coupled steps with boilerplate and triggering negative-sample entropy explosion, while chain-of-thought (CoT) grading risks obfuscation. We make two intertwined contributions. First, we prove the Zero-Reward-Free-Bias Theorem: under outcome-independent rewards, sign symmetry is necessary and sufficient for conditional advantage neutrality and gives zero expected pre-optimizer on-policy gradient (off-policy PPO clipping breaks it), exposing 150x/158x asymmetric noise KL blowups across two families. Second, we introduce sign-symmetric frozen-reference perturbation credit (instantiated with premise edits as Premise-Lift RLVR) via one frozen-reference pass on an unlabelled edit (zero CoT grading, rollouts, or extra weights). Across 44 runs on four 4B-8B models, P
    
[^7]: 遗忘是容易的部分：从纠错到共享记忆，持续学习真正需要什么

    Forgetting Is the Easy Part: What Continual Learning Actually Requires, from Corrections to Shared Memory

    [https://arxiv.org/abs/2612.51103](https://arxiv.org/abs/2612.51103)

    该研究通过系统实验发现，在语言模型持续学习中，通过重放先前知识来防止遗忘是相对容易的部分（可将遗忘率从50-94%降至4-18%），而真正困难的是让模型学习到事实已发生变化并正确应用这一变化。

    

    已部署的语言模型是固定的，但其训练所依赖的库和事实却在持续变化。我们探究从版本化事实存储库进行的持续训练必须包含哪些内容，才能使模型保留先前知识、学习到事实已发生变化并应用该变化。在我们的测试中，保留先前知识是最容易满足的要求。当重放覆盖了早期事实时，遗忘率从不使用重放时的50%至94%降至使用重放时的4%至18%，这一结果在我们测试的从7B到397B混合专家模型的每个基础模型上都成立（在这些实验中，重放逐字重复第一阶段训练的数据行）。在一个测试工具上，通过未见过的模板从存储库当前事实渲染出的数据行，将遗忘率控制在预注册的5个百分点范围内，与保留行重放的效果相当（5.0%对比3.1%），并且仅在4%的已更改事实上返回旧值，而当被取代的行仍留在重放中时，这一比例为26%。学习变化则被证明更难。对于重命名的API，省略旧的……（原文摘要在此处截断）

    arXiv:2612.51103v1 Announce Type: cross  Abstract: A deployed language model stays fixed, whereas the libraries and facts it was trained on continue to change. We ask what continued training from a store of versioned facts must contain for a model to retain prior knowledge, to learn that a fact has changed, and to apply the change. In our tests, retaining prior knowledge was the most tractable requirement. When replay covered the earlier facts, forgetting fell from 50 to 94% without replay to 4 to 18% with it, on every base we tried from 7B to a 397B mixture-of-experts model (in these runs replay repeats the phase-1 training rows verbatim). On one instrument, rows rendered from the store's current facts through unseen templates held forgetting within a pre-registered 5-point margin of kept-row replay (5.0% against 3.1%) and returned the old value on 4% of changed facts against 26% when superseded rows stayed in replay. Learning a change proved harder. For renamed APIs, omitting the old
    
[^8]: 相同流程，不同规则：跨上下文的持续错误驱动适应

    Same Procedure, Different Rules: Continuous Error-Driven Adaptation Across Contexts

    [https://arxiv.org/abs/2612.51092](https://arxiv.org/abs/2612.51092)

    提出范围化错误修复图（SERG），通过工作流图与错误-修复图两个知识图谱在不更新模型权重的情况下实现跨组织的持续错误驱动适应，并配套发布企业基准OrgWorld，在三种LLM骨干上比最强基线提升4.2–15.0个百分点。

    

    跨组织部署的智能体面临一个结构化的稳定性-可塑性难题：它们必须复用通用流程，同时将策略例外保持在局部，因为在某个组织中有效的修复方法在另一个组织中可能违反规则。我们提出了范围化错误修复图（Scoped Error Repair Graph, SERG），这是一种修正层，利用两个知识图谱来使智能体实现适应，而无需更新其模型权重。其中，工作流图表示可执行的步骤、状态转换和策略规则；错误-修复图则记录类型化的失败、经过验证的修复方案及其上下文，使智能体能够判断某个修复是否适用于新任务。我们还提出了OrgWorld，即两个企业级基准（OrgWorld-AdOps 和 OrgWorld-Ledger），其中由合成的组织在各自不同的策略下执行相同的工作流。在两个OrgWorld基准上，SERG在三种LLM骨干模型上均优于朴素基线和少样本基线中更强的那个，提升幅度达4.2至15.0个百分点。

    arXiv:2612.51092v1 Announce Type: new  Abstract: Agents deployed across organizations face a structured stability-plasticity problem. They must reuse common procedures while keeping policy exceptions local, since a repair that works in one organization can violate the rules of another. We introduce the Scoped Error Repair Graph (SERG), a correction layer that uses two knowledge graphs to adapt an agent without updating its model weights. A workflow graph represents executable steps, transitions, and policy rules. An error-fix graph records typed failures, validated repairs, and their contexts so the agent can assess whether a repair applies to a new task. We also introduce OrgWorld, two enterprise benchmarks (OrgWorld-AdOps and OrgWorld-Ledger) in which synthetic organizations execute common workflows under distinct policies. On both OrgWorld benchmarks, SERG outperforms the stronger of the plain and few-shot baselines by 4.2-15.0 percentage points across three LLM backbones. When loca
    
[^9]: 理解高效大语言模型推理的原理与技术

    Understanding the Principles and Techniques of Efficient LLM Inference

    [https://arxiv.org/abs/2612.51084](https://arxiv.org/abs/2612.51084)

    本文系统分析了计算与内存流量对CPU、GPU及异构系统上LLM推理的影响，建立了预填充与解码阶段之间处理器切换的交接阈值理论，并刻画了输出长度预测误差和吞吐量不确定性下策略保持最优的条件。

    

    在同一部手机上，语言模型在GPU上处理提示词更快，而在CPU上生成后续token更快。在服务器上，批大小提供了一种在总体吞吐量和单个用户响应速度之间取得平衡的方法。我们分析了计算和内存流量如何在CPU、GPU和异构系统上塑造大语言模型（LLM）推理。我们的分析建立了一个交接阈值，当低于该阈值时，在预填充和解码阶段之间切换处理器可以降低端到端延迟。对于固定的输出长度以及随提示长度线性增长的交接延迟，我们确定了有利于切换的提示长度范围。我们进一步界定了由输出长度预测误差导致的额外延迟，并刻画了所选执行策略何时保持最优。为了评估这些决策对吞吐量不确定性的敏感性，我们在有界变化下推导出了最坏情况的交接阈值。

    arXiv:2612.51084v1 Announce Type: cross  Abstract: On the same phone, a language model can process a prompt faster on the GPU and generate subsequent tokens faster on the CPU. On a server, batch size offers a way to balance aggregate throughput and responsiveness for individual users. We analyze how computation and memory traffic shape large language model (LLM) inference on CPUs, GPUs, and heterogeneous systems. Our analysis establishes a handoff threshold below which switching processors between prefill and decoding reduces end-to-end latency. For a fixed output length and a handoff delay that grows linearly with prompt length, we identify the range of prompt lengths that favor switching. We further bound the additional latency due to output length prediction errors and characterize when the selected execution strategy remains optimal. To assess the sensitivity of these decisions to throughput uncertainty, we derive a worst-case handoff threshold under bounded variations. Applying th
    
[^10]: 检索、扩展、决策：一种面向长期记忆访问的模块化设计框架

    Retrieve, Expand, Decide: A Modular Design Framework for Long-Term Memory Access

    [https://arxiv.org/abs/2612.51072](https://arxiv.org/abs/2612.51072)

    RED框架将长期记忆访问模块化为检索、扩展、决策三个可复用单元，通过分阶段评估重新设计HippoRAG 2和SimpleMem，在问答性能超越原系统的同时将API成本削减超过92%，且三模块主效应可解释88.8%的交付方差。

    

    长期记忆系统早已超越单步检索，但检索器几乎仍是唯一可复用的组件，导致各系统中的优秀机制无法协同工作。我们提出RED框架，根据消耗的输入和输出目的将记忆访问划分为三个可独立设计、可复用的单元：检索、扩展和决策。改变设计单元时，评估方式也需同步改变：我们不主要依赖会混淆各阶段贡献的问答准确率，而是在固定上游输入的条件下，与问答评估一同测量候选池完整性和最终交付完整性。借助这一区分，通过RED重新设计HippoRAG 2和SimpleMem不仅暴露了原有的归因错误，还在问答表现上超越两个原生系统，并将构建与查询的API成本削减超过92%。在18种单次跨系统组合中，R、E、D三个单元的主效应解释了88.8%的交付方差，与ReFin……

    arXiv:2612.51072v1 Announce Type: new  Abstract: Long-term memory systems have moved well beyond single-step retrieval, yet the retriever remains virtually the only reusable component, leaving strong mechanisms across systems unable to work together. We propose RED, a framework partitioning memory access by consumed inputs and output purpose into three independently designable, reusable units: Retrieve (R), Expand (E), and Decide (D). Changing the design unit requires evaluation to change in step: rather than relying mainly on question-answering (QA) accuracy, which entangles stages, we measure candidate-pool and final-delivery completeness on fixed upstream inputs alongside QA. With this distinction, redesigning HippoRAG 2 and SimpleMem through RED exposes attribution errors while surpassing both native systems in QA and cutting build-and-query API cost by over 92%. Across 18 single-pass cross-system combinations, R, E, and D main effects explain 88.8% of delivery variance, with ReFin
    
[^11]: 通过智能体集群的下一帧预测来进化物理模拟器

    Evolving Physics Simulators via Next-Frame Prediction with Agent Swarms

    [https://arxiv.org/abs/2612.51061](https://arxiv.org/abs/2612.51061)

    该论文提出用智能体集群替代梯度下降，通过最小化真实机器人视频的下一帧预测误差来自动重写并进化物理模拟器的源代码，进化出的模拟器在像素指标和AI评判偏好上显著超越了64B参数的Cosmos 3 Super视频世界模型。

    

    人类通过可解释的理论建立对物理世界的机制模型，并利用科学方法结合数据来改进这些理论。视频世界模型同样能随数据改进，但它们将知识存储在神经网络权重中，而非可验证的符号定律中。那么，以代码形式表达这些定律的物理模拟器该如何同样从数据中学习呢？我们证明，物理模拟器可以通过最小化真实世界机器人视频上的下一帧预测误差来进化，用智能体集群代替梯度下降。智能体从过去的帧中重建3D世界，推演机器人的下一步动作，并重写模拟器的源代码，包括其中的物理部分。经过近10,000个智能体小时的运行，进化出的模拟器及其真实到模拟（real-to-sim）代码库在保留验证集上、在像素指标和AI评判偏好方面均显著优于Cosmos 3 Super（64B）。智能体构建了超越MuJoCo和Newton物理引擎的新求解器，并且该模拟器输出……（原文摘要在此处截断）

    arXiv:2612.51061v1 Announce Type: new  Abstract: Humans develop a mechanistic model of the physical world through interpretable theories, and improve them with data using the scientific method. Video world models also improve with data, but store their knowledge in weights rather than verifiable symbolic laws. How can a physics simulator, which expresses such laws in code, learn from data as well? We show that a physics simulator can be evolved by minimizing next-frame prediction error on real-world robot videos, with agent swarms in place of gradient descent. The agents reconstruct a 3D world from past frames, unroll the robot's next actions, and rewrite the simulator's source code, physics included. After nearly 10,000 agent hours, the evolved simulator and its real-to-sim codebase significantly outperform Cosmos 3 Super (64B) on a held-out validation set, in pixel metrics and AI judge preference. The agents built new solvers for physics beyond MuJoCo and Newton, and the simulator ou
    
[^12]: 对抗古德哈特定律：衡量AI的泛化惊讶度

    Fighting Goodhart's Law: Measuring Generalization Surprise in AI

    [https://arxiv.org/abs/2612.51058](https://arxiv.org/abs/2612.51058)

    提出泛化惊讶度指标，衡量AI系统在新问题上的表现与人们基于已有评估结果的预期之间的差距，从而识别真正泛化能力强的系统、惩罚无法泛化的虚高性能，并发现令人惊讶的失败。

    

    AI评估塑造着用户、研究人员和政策制定者对AI系统的期望，然而评估文献往往忽视了对AI系统难以预测的泛化能力的评估。为了解决这一问题，我们提出了“泛化惊讶度”这一指标，用于在已有评估结果的基础上，近似衡量人们对AI系统在新问题上的表现会感到多么惊讶。利用人类期望模型，我们在包含81个多样化基准的新测试套件GeneralBench上评估了五个AI系统家族，并展示了该指标的有用特性。首先，泛化惊讶度可以识别出泛化能力更强的AI系统，即使它们在标准基准分数上看起来难以区分。其次，我们的指标可以惩罚无法泛化的虚高性能（例如奖励作弊、对测试集过拟合）。第三，泛化惊讶度提供了一种可扩展的方法来识别令人惊讶的失败情况。

    arXiv:2612.51058v1 Announce Type: new  Abstract: AI evaluation shapes users', researchers', and policymakers' expectations of AI systems, yet the evaluation literature often overlooks evaluating AI systems' difficult-to-predict generalization. To address this, we introduce generalization surprise, a metric approximating how surprised people would be by an AI system's performance on a new problem, given reported evaluation results. Using a model of human expectations, we evaluate five families of AI systems on a new suite of 81 diverse benchmarks, GeneralBench, and demonstrate our metric's useful properties. First, generalization surprise can identify AI systems that generalize better than others, even if they appear indistinguishable based on standard benchmark scores. Second, our metric can penalize inflated performance that cannot generalize (e.g., reward hacking, overfitting to the test set). Third, generalization surprise provides a scalable approach to identifying surprising failu
    
[^13]: Peacodec：基于人工智能的自动压缩器发现

    Peacodec: Automatic Compressor Discovery with AI

    [https://arxiv.org/abs/2612.51042](https://arxiv.org/abs/2612.51042)

    Peacodec是一个开源AI工具，通过多会话递归自我改进（MS-RSI）工作流程自动发现专家级数据压缩器，在传感和科学数据压缩任务上以约10美元的低成本全面超越最强基线及JPEG XL、Opus等专家设计的编解码器。

    

    面向人工智能和传感的可扩展学习对高效存储与传输提出了新的挑战，而现有方法未能完全解决这些问题。我们提出了Peacodec，一个可供AI智能体自动发现压缩器的开源工具。只需提供目标模态的代表性数据、率-保真度规格和时间预算，Peacodec便能引导智能体发现专家级压缩器。多会话递归自我改进（MS-RSI）工作流程能够在输入上下文不断膨胀的情况下高效积累知识。我们在九个数据集、五种率-保真度规格和四个智能体上的评估表明，Peacodec发现的最佳压缩器在每项任务上都超越了最强基线，而每次3小时的运行成本仅约10美元。这些压缩器在传感数据上将NMSE（归一化均方误差）降低了6.5-27.9 dB，在科学数据上将比特率降低了13.5-75.8%，并超越了JPEG XL和Opus音频编解码器等专家设计的媒体编解码器。

    arXiv:2612.51042v1 Announce Type: new  Abstract: Scalable learning for AI and sensing poses new challenges for efficient storage and transfer that existing approaches fail to fully address. We present Peacodec, an open-source tool with which AI agents automatically discover compressors. Provided with representative data from a target modality, a rate-fidelity specification, and a time budget, Peacodec guides an agent to discover an expert-level compressor. The Multi-Session Recursive Self-Improvement (MS-RSI) workflow enables efficient accumulation of knowledge without ever-growing input context. Our evaluation spanning nine datasets, five rate-fidelity specifications, and four agents shows that Peacodec's best compressors outperform the strongest baseline on every task, in 3 h runs costing about $10 each. They reduce NMSE by 6.5-27.9 dB on sensing data and bitrate by 13.5-75.8% on scientific data, and surpass expert-designed media codecs such as JPEG XL and the Opus Audio Codec. We en
    
[^14]: 预测何时有助于规划？语言智能体世界模型综述

    When Does Prediction Help Planning? A Survey of World Models for Language Agents

    [https://arxiv.org/abs/2612.51004](https://arxiv.org/abs/2612.51004)

    该综述通过对126项语言智能体世界模型研究和1431组成对比较的元分析发现，预测准确性与下游任务性能仅在75%的情况下一致，当预测差距较小时一致性更降至57%，表明预测保真度并不能可靠地指导世界模型的选择。

    

    语言智能体使用世界模型来预测动作的后果、进行规划并学习策略。然而，预测的保真度能在多大程度上可靠地指导模型选择，目前仍不明确。我们按照世界模型的构建方式、利用方式和应用领域，对126项研究进行了分类。我们考察了预测指标，并对来自41项研究的1,431组成对比较进行了探索性综合分析。在排除了恰好只有一个变体是该研究自身提出方法的配对后，我们发现：在26项研究中，预测保真度与下游性能偏好同一变体的比例，在未打平的比较中平均为75%（95%置信区间：66-84%）。当对所有符合条件的指标组合取平均时，平均一致性降至70%。对于预测差距低于十个百分点的情况，17项研究中的一致性仅为57%（95%置信区间：45-69%）。在对14项包含至少三个符合条件的变体的研究的单独分析中，选择预测得分最高的变体能够识别出最佳表……（原文摘要在此处截断）

    arXiv:2612.51004v1 Announce Type: cross  Abstract: Language agents use world models to anticipate the consequences of actions, plan, and learn policies. It remains unclear how reliably predictive fidelity guides model selection. We classify 126 studies by world model construction, utilization, and application domain. We examine prediction metrics and conduct an exploratory synthesis of 1,431 pairwise comparisons from 41 studies. After excluding pairs in which exactly one variant is the study's proposed method, we find that predictive fidelity and downstream performance favor the same variant in 75% of untied comparisons on average across 26 studies (95% CI: 66-84%). Mean concordance falls to 70% when averaged over eligible metric combinations. For prediction gaps below ten percentage points, it is 57% across 17 studies (95% CI: 45-69%). In a separate analysis of 14 studies with at least three eligible variants, selecting the variant with the best prediction score identifies the best-pe
    
[^15]: SuperMem：面向LLM智能体的全模态原生超级超图记忆

    SuperMem: Omni-Native Super-Hypergraph Memory for LLM Agents

    [https://arxiv.org/abs/2612.51000](https://arxiv.org/abs/2612.51000)

    SuperMem提出了一种全模态原生的超级超图记忆框架，通过一级超边绑定文本与原生媒体、二级情节超边组织单元，并配合联合跨模态召回与保守合并更新机制，解决了LLM智能体长期记忆中存储模态坍塌、召回模态鸿沟以及更新中重复与修订的三大难题，且无需额外LLM调用。

    

    长期记忆使冻结的大型语言模型（LLM）智能体能够凭借超出其上下文窗口的经验进行回答，而这种经验正日益呈现全模态特征：涵盖文本、图像、音频和视频。智能体记忆已从扁平存储演进到超图、从文本演进到所有模态，然而现有的超图记忆仅索引文本，而全模态记忆则停留在扁平或成对结构。这留下了三大挑战：存储中的模态坍塌、召回中的模态鸿沟，以及更新中的重复与修订问题。为解决这些问题，我们提出了SuperMem，一种全模态原生的超级超图记忆，它将每个单元的文本与原生媒体绑定在同一个一级超边中，并将各单元嵌套到二级情节超边中，且无需额外的LLM调用。其联合跨模态召回机制仅对高于自身单查询中位数表现以上的模态给予积分，并连同原始媒体一起交付完整单元；同时，其保守的合并机制在不删除任何单元的情况下合并重复内容并使修订内容取代旧版本。在九个文本、多模态……（摘要原文在此处截断）

    arXiv:2612.51000v1 Announce Type: new  Abstract: Long-term memory lets a frozen large language model (LLM) agent answer from experience beyond its context window, which is increasingly omni-modal: text, images, audio and video. Agent memory has grown from flat stores to hypergraphs and from text to all modalities, yet hypergraph memories index only text, while all-modal ones stay flat or pairwise. This leaves three challenges: modality collapse in storage, the modality gap in recall, and repetition and revision in update. To address them, we propose SuperMem, an omni-native super-hypergraph memory that binds each unit's text and native media in one first-level hyperedge and nests units into second-level episode hyperedges, with no extra LLM call. Its joint cross-modal recall credits each modality only above its own per-query median and delivers whole units with raw media, while conservative consolidation merges repeats and supersedes revisions without deleting any unit. On nine text, m
    
[^16]: OmniPlex-RL：面向原生全模态智能体强化学习的上下文压缩

    OmniPlex-RL: Context Compaction for Native Omni-Modal Agentic Reinforcement Learning

    [https://arxiv.org/abs/2612.50992](https://arxiv.org/abs/2612.50992)

    提出OmniPlex-RL，一个通过单次rollout强化学习训练的原生全模态智能体，利用预填满前的分段上下文压缩、带媒体重开调用的全模态超图记忆和按模态移动批次基线，解决了窗口饱和、证据丢失与跨折信用分配三大难题，在十二个基准测试中取得领先。

    

    全模态智能体能够从文本语料库、知识库、长文档和音视频流中回答问题，以像素、页面、帧和声音的形式原生读取证据。现有方法通过主动感知和强化学习（RL）改进此类智能体的观察内容，并通过上下文压缩改进其保留内容，但在调用预算耗尽前的上下文窗口饱和、压缩导致的证据丢失以及跨折段间的信用分配方面仍面临挑战。为解决这些问题，我们提出了 OmniPlex-RL，一个由单次 rollout 强化学习训练的原生全模态智能体。它引入了分段机制，在上下文窗口填满之前压缩上下文；将每次观察连同重新打开其原始媒体的调用一起存储在全模态超图记忆中；并在按模态移动批次基线下，将每个分段作为独立样本进行训练。在十二个文本、多模态和全模态基准测试中（其中五个不参与训练），OmniPlex-RL 取得了领先的性能。

    arXiv:2612.50992v1 Announce Type: cross  Abstract: Omni-modal agents answer questions from text corpora, knowledge bases, long documents and audio-video streams, reading their evidence natively as pixels, pages, frames and sound. Existing methods improve what such agents look at with active perception and reinforcement learning (RL) and what they keep with context compaction, but still face challenges in window saturation before the call budget, evidence lost to compaction, and credit assignment across folds. To address these challenges, we propose OmniPlex-RL, a native omni-modal agent trained by single-rollout RL. It introduces segments that compact the context before the context window fills, stores each observation in an omni-modal hypergraph memory with the call that re-opens its raw media, and trains each segment as its own sample under a per-modality moving batch baseline. On twelve text, multimodal and omni-modal benchmarks, five of them held out of training, OmniPlex-RL leads 
    
[^17]: 从像素到特征：重新思考面向多模态嵌入的视觉压缩

    From Pixels to Features: Rethinking Visual Compression for Multimodal Embeddings

    [https://arxiv.org/abs/2612.50987](https://arxiv.org/abs/2612.50987)

    该论文提出了一种无需训练的视觉压缩方法 DuaCE，通过像素级的自适应分辨率调整与特征级的局部特征摘要和互补标记选择，在统一的视觉标记预算下显著降低多模态嵌入模型的编码开销。

    

    多模态嵌入模型将图像、文本和文档编码到一个共享空间中，但冗长的视觉序列会带来巨大的编码开销。现有的剪枝方法需要注意力图、类别标记或成对的检索查询，这将压缩限制在了特定的架构或输入配置上。我们分析了像素空间和特征空间中的视觉冗余，并揭示了局部标记结构与跨层信息传递共同决定了嵌入的稳定性。这些发现启发我们提出了 DuaCE，这是一种无需训练的方法，它在统一的最终视觉标记预算下，将自适应图像分辨率与局部特征摘要及互补标记选择相结合。像素阶段在上下文编码之前根据图像细节调整分辨率，从而在视觉信息跨区域混合之前就减少了冗余。特征阶段沿其主导的局部方向对区域特征进行加权，并保留互补的原始标记以保留……（摘要原文在此处截断）

    arXiv:2612.50987v1 Announce Type: cross  Abstract: Multimodal embedding models encode images, text, and documents into a shared space, but long visual sequences impose substantial encoding costs. Pruning methods that require attention maps, class tokens, or a paired retrieval query restrict compression to particular architectures or input configurations. We analyze visual redundancy across pixel and feature spaces and show that local token structure and cross-layer information transfer shape embedding stability. These findings motivate DuaCE, a training-free method that combines adaptive image resolution with local feature summaries and complementary token selection under one final visual-token budget. The pixel stage adjusts resolution to image detail before contextual encoding, so redundancy is reduced before visual information mixes across regions. The feature stage weights regional features along their leading local direction and retains complementary original tokens to preserve de
    
[^18]: 在LLM评估中宣布获胜者之前：两个聚合分数的功效极限

    Before Declaring a Winner in LLM Evaluation: The Power Limits of Two Aggregate Scores

    [https://arxiv.org/abs/2612.50984](https://arxiv.org/abs/2612.50984)

    论文从理论和实验上证明，仅凭两个模型在基准测试中的聚合分数无法可靠判定真正获胜者，而只需额外报告一个不一致计数即可通过配对检验（如McNemar检验）显著提升识别获胜者的统计功效。

    

    当两个语言模型在相同的基准子集上进行评估时，它们的分数通常无法揭示恰好只有一个模型成功的次数。我们量化了忽略这一不一致计数如何限制识别完整基准获胜者的概率。对于在无放回均匀抽样样本上评估的预先指定的模型配对，我们推导出了任何仅使用两个成功总数的检验的有限样本功效上界，该检验在两个方向上都将错误宣告的概率控制在2.5%。在局部备择假设下，配对检验与双分数检验之间的严格功效差距可能随着基准规模的增长而持续存在。在三个存档数据集中的每一个，精确McNemar检验的平均功效都超过了双分数上界。在74对不分胜负的SWE-bench Verified模型配对中，要在160个任务上达到我们单调配对检验的平均功效，仅使用总数至少需要287个任务。我们建议报告一个不一致计数。

    arXiv:2612.50984v1 Announce Type: new  Abstract: When two language models are evaluated on the same benchmark subset, their scores generally do not reveal how often exactly one model succeeds. We quantify how omitting this disagreement count limits the probability of identifying the full-benchmark winner. For a prespecified pair evaluated on a uniform sample drawn without replacement, we derive a finite-sample upper bound on the power of any test that uses only the two success totals and controls the probability of a false declaration at 2.5% in each direction. Under local alternatives, a strict power gap between paired and two-score tests can persist as the benchmark grows. In each of three archives, the mean power of the exact McNemar test exceeds the two-score upper bound. Across 74 non-tied SWE-bench Verified pairs, matching the mean power of our monotone paired test (Mono) on 160 tasks requires at least 287 tasks with the totals alone. We recommend reporting one disagreement count
    
[^19]: Robust-RSI：面向递归自我改进的自主模型训练中的故障修复

    Robust-RSI: Fault Repair in Autonomous Model Training for Recursive Self-Improvement

    [https://arxiv.org/abs/2612.50976](https://arxiv.org/abs/2612.50976)

    提出了Robust-RSI基准，通过116个可执行训练环境发现：智能体在自主模型训练中的性能自我改进并不能可靠地带来对继承流水线中故障的自我修复。

    

    自主模型训练为递归自我改进（RSI）提供了一条富有前景的路径。当智能体训练出更强的模型时，其背后的训练流水线会成为后续轮次的基础，并将其中未被察觉的故障延续下去。针对模型性能的优化是否也会促使智能体修复其继承的训练流水线中的故障？我们提出了 Robust-RSI，这是一个由横跨四种后训练范式的 116 个可执行训练环境组成的基准。智能体在不知晓流水线是否存在故障或故障位于何处的情况下接管现有训练流水线。除模型性能之外，我们还独立追踪在整个优化过程中哪些故障被修复或被引入。在三个智能体系统上的实验表明，自我改进并不能可靠地带来自我纠错。在注入了十个故障的流水线上，将试验预算从零增加到十会使平均留出集得分提升 14.9 分，但降低了修复率（原文摘要在此处截断）。

    arXiv:2612.50976v1 Announce Type: new  Abstract: Autonomous model training offers a promising path toward recursive self-improvement (RSI). As agents train stronger models, the training pipelines behind them become the foundation for subsequent rounds, carrying forward any unnoticed faults. Does optimizing for model performance also lead agents to correct faults in the training pipelines they inherit? We introduce \textbf{Robust-RSI}, a benchmark comprising 116 executable training environments across four post-training paradigms. Agents take over existing training pipelines without knowing whether or where they contain faults. Alongside model performance, we independently track which faults are repaired or introduced throughout optimization. Across three agent systems, we find that self-improvement does not reliably lead to self-correction. On pipelines with ten injected faults, increasing the trial budget from zero to ten raises the mean held-out score by 14.9 points but lowers the re
    
[^20]: Physical RSI Gym：面向物理递归自我改进的评估框架

    Physical RSI Gym: An Evaluation Framework for Physical Recursive-Self-Improvement

    [https://arxiv.org/abs/2612.50975](https://arxiv.org/abs/2612.50975)

    该论文提出了Physical RSI Gym，一个将物理递归自我改进方法与底层基础设施解耦的统一评估框架，集成了七种RSI方法和三个机器人基准，并通过统一评估协议刻画自我改进的增益、可持续性与不稳定性。

    

    物理递归自我改进（RSI）的最新进展展示了机器人使用智能体（RUA）通过物理交互实现自主改进的潜力。然而，系统性评估仍然具有挑战性，因为现有方法通常依赖各自独立的框架。此外，先前的评估主要聚焦于任务性能，忽视了智能体如何进行改进，以及先验经验是否能够促进进一步改进。在本文中，我们提出了Physical RSI Gym，这是一个将物理RSI方法与其支持基础设施解耦的统一框架。这种解耦使我们能够将七种物理RSI方法和三个机器人基准集成到Physical RSI Gym中，同时保留每种方法原有的执行方式和自我改进逻辑。我们进一步建立了统一的评估协议，以刻画自我改进的增益、可持续性和不稳定性。在各项任务中，我们评估了能力……

    arXiv:2612.50975v1 Announce Type: cross  Abstract: Recent advances in physical recursive self-improvement (RSI) have demonstrated the potential of robot-use agent (RUA) to improve autonomously through physical interaction. However, systematic evaluation remains challenging because existing methods typically rely on their own frameworks. Moreover, prior evaluations primarily focus on task performance, overlooking how agents improve and whether prior experience facilitates further improvement. In this paper, we introduce Physical RSI Gym, a unified framework that decouples physical RSI methods from their supporting infrastructure. This decoupling enables us to integrate seven physical RSI methods and three robotic benchmarks into Physical RSI Gym while preserving each method's native execution and self-improvement logic. We further establish a unified evaluation protocol to characterize the gain, sustainability, and instability of self-improvement. Across tasks, we evaluate capability re
    
[^21]: 推理验证中的决策边界与选择性风险

    Decision Boundaries and Selective Risk in Reasoning Verification

    [https://arxiv.org/abs/2612.50972](https://arxiv.org/abs/2612.50972)

    该研究从理论上证明，在推理验证器的风险-覆盖率优化中，对分数的重排序（而非阈值移动）是降低选择性风险和AURC的主导因素，在两个模型族上可解释79.5%–98.3%的AURC降低。

    

    推理验证器可能会自信地拒绝一个正确的证明，即使它将每个正确证明都排在所有有缺陷的证明之上。我们研究了在分数阈值附近延迟判定并信任两端尾部的策略。移动阈值会改变哪些判定出错，以及错误何时进入风险-覆盖率曲线。在平滑的贝叶斯交叉点处，该曲线下面积（AURC）所受的直接惩罚与位移成三次方关系。在更强的正则性条件下，只要两个尾部在加权贝叶斯误差上存在差异，重排序就会产生线性效应。在两个模型族上拟合结果验证器所观察到的AURC降低中，重排序贡献了79.5%–98.3%。与过程验证器的初步比较未发现足够大的AURC差距来判定胜负。在1,024条PRM800K轨迹上训练，使Gemma的最小步骤AUROC提升了+0.1402，Qwen提升了+0.0118。即便如此，拟合切割点仍能降低两个模型族的选择性风险。重排序贡献了大部分……

    arXiv:2612.50972v1 Announce Type: cross  Abstract: A reasoning verifier may confidently reject a correct proof even when it ranks every correct proof above every flawed one. We study policies that defer verdicts nearest a score threshold and trust both tails. Moving the threshold changes which verdicts are wrong and when errors enter the risk-coverage curve. At a smooth Bayes crossing, the direct penalty in area under this curve (AURC) is cubic in the displacement. Under stronger regularity, reordering has a linear effect whenever the two tails differ in weighted Bayes error. Reordering accounts for 79.5%--98.3% of the observed AURC reduction from fitting outcome verifiers on two model families. The initial comparison with process verifiers found no AURC gap large enough to declare a winner. Training on 1,024 PRM800K traces raises minimum-step AUROC by +0.1402 on Gemma and +0.0118 on Qwen. Even then, fitting the cut reduces selective risk in both families. Reordering accounts for most 
    
[^22]: Tangra：面向注意力-FFN分离式MoE服务的自适应双向激活压缩

    Tangra: Adaptive Bidirectional Activation Compression for Attention-FFN Disaggregated MoE Serving

    [https://arxiv.org/abs/2612.50965](https://arxiv.org/abs/2612.50965)

    Tangra针对注意力-FFN分离式MoE服务提出自适应双向激活压缩，通过双向边界编解码器Riptide和在线按步骤分桶的速率控制器，根据传输方向与服务步骤动态选择边界精度，从而降低通信延迟。

    

    注意力-FFN分离（AFD）通过将注意力和前馈网络（FFN）的执行分配到不同的GPU池上来服务混合专家（MoE）模型。在每一个MoE层中，激活值需要通过网络传输到FFN池，专家输出再返回。以往的大多数激活压缩方案要么只压缩前向路径，要么强制使用单一静态精度。这两种方法都无法实现延迟节省，原因有二：第一，前向和返回方向对量化误差的容忍度是不对称的；第二，边界负载大小在仅解码步骤和混合步骤之间的波动高达32倍。我们提出了Tangra，一种AFD服务系统，它能够针对每个方向和每个服务步骤动态选择边界精度。Tangra包含两个组件：Riptide，一个双向边界编解码器；以及一个在线的、按步骤分桶的速率控制器。Riptide可独立配置前向和返回方向的精度，并融合注意力侧编码……

    arXiv:2612.50965v1 Announce Type: cross  Abstract: Attention-FFN disaggregation (AFD) serves mixture-of-experts (MoE) models by partitioning attention and feed-forward network (FFN) execution onto separate GPU pools. In every MoE layer, activations traverse the network to the FFN pool, and expert outputs return. Most prior activation-compression schemes either compress only the forward path or enforce a single static precision. Both approaches forfeit latency savings for two reasons: first, the forward and return directions exhibit asymmetric tolerance to quantization error; second, boundary payload sizes fluctuate by up to 32$\times$ between decode-only steps and mixed steps. We present Tangra, an AFD serving system that dynamically selects boundary precision per direction and per serving step. Tangra comprises Riptide, a bidirectional boundary codec, and an online, step-bucketed rate controller. Riptide independently configures forward and return precisions, fuses attention-side enco
    
[^23]: 验证验证者：对15个智能体基准的校准式审计

    Verifying the Verifiers: A Calibrated Audit of 15 Agent Benchmarks

    [https://arxiv.org/abs/2612.50941](https://arxiv.org/abs/2612.50941)

    该论文提出经过校准的审计智能体 Verifier²，对AI实验室所引用的15个智能体基准进行审计，发现其中17%至96%的任务存在经确认的严重评分缺陷，揭示了智能体基准验证器的可靠性问题。

    

    智能体基准上的分数，其可信度完全取决于判定每个任务是否被解决的验证器。近期的审计发现，验证器会错误地否决正确的工作，或错误地放行错误的工作，但每次审计都使用各自的工具，因此难以判断一份报告能在多大程度上被信任，也无法对各基准进行相互比较。我们提出了 Verifier²——一个审计智能体，它读取任务的描述、测试用例、参考解答和智能体的运行记录，并报告评分缺陷，随后由第二个模型对这些报告进行维持或驳回。我们首先测量它在维护者和评审者已记录的缺陷中能发现多少，从而使它对其他基准的报告结果可以被合理解读。在我们的测试集划分中，它发现了70%的已知缺陷，而同一模型在仅使用一句话提示时为51%。随后我们审计了15个AI实验室在模型发布时所引用的基准。因基准而异，有17%到96%的任务存在经维持确认的严重缺陷。在八个排行榜上，翻转……（原文在此处截断）

    arXiv:2612.50941v1 Announce Type: new  Abstract: A score on an agent benchmark is only as good as the verifier that decides whether each task was solved. Recent audits find verifiers that fail correct work or pass incorrect work, but each audit uses its own instrument, so it is unclear how far a report can be trusted and how benchmarks compare. We present Verifier$^2$, an audit agent that reads a task's statement, tests, reference solution and agent runs and reports grading flaws, which a second model then upholds or rejects. We first measure how many flaws it finds among those that maintainers and reviewers have already documented, so that its reports on other benchmarks can be interpreted. It finds 70% of the known flaws in our test split, against 51% for the same model with a one-sentence prompt. We then audit 15 benchmarks that AI labs cite in model releases. Depending on the benchmark, between 17% and 96% of tasks have an upheld serious flaw. On eight leaderboards, flipping the ou
    
[^24]: 预测短预算推理准确率：网格化伪影、外推极限与读取敏感性

    Forecasting Short-Budget Reasoning Accuracy: Grid Artifacts, Extrapolation Limits, and Readout Sensitivity

    [https://arxiv.org/abs/2612.50924](https://arxiv.org/abs/2612.50924)

    该论文证明仅用四个短预算锚点即可拟合曲线以预测推理准确率，但外推能力存在极限，且读取方式（如强制作答、沙箱对自测的处理）对测得的预算增益影响巨大，甚至可使增益正负号反转。

    

    早期测量能在多大程度上预测推理准确率？我们在 MATH 和 GSM8K 上评估了来自两个 Qwen 检查点的 48,000 条原生思考输出，每个任务 500 道题、3 个随机种子。在此设置下，仅用四个短预算锚点拟合时，S形曲线在 MATH 上优于平尾曲线，而 logit 拟合在 GSM8K 上给出最低的平均误差。我们在短前缀上拟合曲线，并在相同问题的更长前缀上检验其外推效果；同时在每个 token 上限下对相同的推理轨迹重新评分。在不做干预的情况下，将 token 上限从 4096 翻倍至 8192，可使严格准确率提升 22.3 至 29.8 个百分点。在 4096 上限下，关闭未完成的内容块并提示模型作答，相比无辅助读取可额外提升 33.5 至 65.0 个百分点。在 MBPP 上，仅仅改变沙箱对自测用例的处理方式，就能在完全相同的程序上使预算增益的正负号发生反转。

    arXiv:2612.50924v1 Announce Type: cross  Abstract: How far can early measurements predict reasoning accuracy? We evaluate 48,000 native thinking outputs from two Qwen checkpoints on MATH and GSM8K, with 500 questions per task and 3 seeds. With four short anchors in this setting, sigmoids outperform flat tails on MATH and logit gives the lowest mean error on GSM8K. We fit curves on short prefixes and test them on longer prefixes of the same questions. We rescore the same traces at each token cap. Without intervention, doubling the cap from 4096 to 8192 raises strict accuracy by 22.3 to 29.8 percentage points. At 4096, closing unfinished blocks and prompting for an answer adds 33.5 to 65.0 points over unassisted readout. On MBPP, changing how a sandbox treats self-tests reverses the sign of a budget gain on identical programs.
    
[^25]: 当智能体使敏感访问成为必然：最小特权工具使用的信用分配

    When Agents Make Sensitive Access Necessary: Credit Assignment for Least-Privilege Tool Use

    [https://arxiv.org/abs/2612.50914](https://arxiv.org/abs/2612.50914)

    提出EarliestBlame方法，通过重放工具执行来定位智能体失去“无需敏感访问即可完成任务”路径的时刻，并为预防损失与事后恢复构建独立偏好，从而改进最小特权工具使用中的信用分配。

    

    智能体可能通过以错误的顺序执行已授权的操作，使访问敏感记录成为必然。此时惩罚最终的读取行为，反而会阻碍完成任务所需的操作。我们提出了EarliestBlame方法，它通过重放工具执行过程，识别智能体何时失去了无需敏感访问即可完成任务的方式，并为“防止这种损失”和“事后恢复”分别构建独立的偏好。在41个使用仅含聚合操作的三步调用方案的模拟工作流中，六个模型中有四个在至少22个案例中在保存聚合结果之前销毁了源数据。在173个任务和三个训练种子的实验中，相对于轨迹偏好学习，无可避免的敏感访问下的任务完成率变化在Qwen2.5-14B上为+9.8个百分点，在Ministral-3-8B上为-1.2个百分点。在Ministral上，每种方法各123次运行中，过早关闭的次数从26次降至零，但访问次数仍保持在14次，原因是智能体改为在获取数据之后再打开记录。

    arXiv:2612.50914v1 Announce Type: new  Abstract: An agent can make access to sensitive records necessary by taking an authorized action in the wrong order. Penalizing the eventual read can then discourage the very action needed to finish the task. We introduce EarliestBlame, which replays tool executions to identify when a way to finish without sensitive access was lost and constructs separate preferences for preventing that loss and recovering afterward. On 41 simulated workflows with a three-call solution using only aggregates, four of six models destroyed the source before saving the aggregate in at least 22 cases each. Across 173 tasks and three training seeds, the change in completion without avoidable access relative to trajectory preference learning was +9.8 percentage points on Qwen2.5-14B and -1.2 points on Ministral-3-8B. On Ministral, premature closures fell from 26 to zero in 123 runs per method, yet access stayed at 14 runs because the agent now opened records after acquir
    
[^26]: 从未来归来：基于模拟的前瞻性洞察，助力大语言模型智能体的重大后果决策

    Back from the Future: Simulation-Grounded Foresight for Consequential Decisions with LLM Agents

    [https://arxiv.org/abs/2612.50913](https://arxiv.org/abs/2612.50913)

    该论文提出 Forescape，一个可插拔的决策支持层，通过基于模拟的前瞻性洞察向用户展示大语言模型智能体提议的潜在下游后果与备选方案，从而帮助用户在涉及重大后果的决策中实现更有意义的人类监督。

    

    大语言模型智能体正在使人工智能从为人类提供建议，转变为通过多步骤工作流程代表人类执行行动。具备工具使用能力的智能体正是这一转变的典型体现，但涉及重大后果或不可逆的操作需要经过人类批准。然而，仅有批准并不足以确保有意义的监督：用户在审阅智能体的提议时，往往缺乏关于其下游后果的信息。在认知不确定性下评估这些提议，要求用户在头脑中自行模拟行动可能如何展开、以及备选方案可能带来什么结果，这反而可能促使用户盲目顺从并不完美的智能体。为弥补这一空白，我们提出了 Forescape，一个可插拔的决策支持层，为基于后果的决策提供以模拟为基础的前瞻性洞察。一项实证研究（N=281）将仅展示行动方案与四种前瞻性呈现方式进行了比较，这些呈现方式在是否包含效用信息和理由说明上有所不同。研究显示，前瞻性洞察显著提升了（摘要原文在此处截断）……

    arXiv:2612.50913v1 Announce Type: cross  Abstract: LLM agents are shifting AI from advising people to acting on their behalf through multi-step workflows. Agents with tool-use capabilities exemplify this shift, but consequential or irreversible actions warrant human approval. Approval alone does not ensure meaningful oversight: users often see agent proposals without information about downstream consequences. Assessing these proposals under epistemic uncertainty requires users to mentally simulate how they may unfold and what alternatives might achieve, potentially encouraging deference to imperfect agents. To address this gap, we introduce Forescape (https://github.com/RichardHGL/Forescape_CHI2027), a pluggable decision-support layer that provides simulation-grounded foresight for consequence-informed decision making. An empirical study (N=281) compared actions alone with four foresight presentations varying the presence of utility and rationale information. Foresight significantly im
    
[^27]: 不止于表象：超越单一准确率的逻辑推理能力测量

    More Than Meets the Eye: Measuring Logical Reasoning Beyond a Single Accuracy

    [https://arxiv.org/abs/2612.50908](https://arxiv.org/abs/2612.50908)

    本文提出行为可靠性评估框架 ReliLogic，通过逻辑等价表示集与逻辑保持/逻辑改变干预集，超越单一准确率，从跨表示可靠性、选择性逻辑响应等维度衡量大语言模型逻辑推理的可靠性。

    

    越来越多的大语言模型（LLMs）在现有逻辑推理基准测试中取得了较高准确率，展现出令人印象深刻的表现。然而，产出正确答案并不一定意味着模型能够可靠地识别并回应问题背后的逻辑关系。近期研究已指出，仅以总体准确率作为逻辑推理能力的主要衡量指标存在局限，并转而考察模型的推理行为。在本工作中，我们提出了 ReliLogic，一个基于命题逻辑蕴含问题的行为可靠性评估框架。该框架由一个包含四种逻辑等价形式的表示集，以及通过保持逻辑与改变逻辑的干预所构建的干预集组成。超越最终准确率，ReliLogic 评估跨表示可靠性、选择性逻辑响应性以及实例级（原文摘要在此处被截断）

    arXiv:2612.50908v1 Announce Type: new  Abstract: An increasing number of large language models (LLMs) have achieved high accuracy on existing logical reasoning benchmarks, demonstrating impressive performance. However, producing the correct answer does not necessarily imply that a model can reliably identify and respond to the logical relations underlying a problem. Recent studies have highlighted the limitations of using overall accuracy as the primary measure of logical reasoning ability and have turned to examining models' reasoning behavior. In this work, we introduce ReliLogic, a behavioral reliability evaluation framework based on propositional-logic entailment questions. The framework consists of a Representation Set containing four logically equivalent forms and an Intervention Set constructed through logic-preserving and logic-altering interventions. Beyond final accuracy, ReliLogic evaluates cross-representation reliability, selective logical responsiveness, and instance-leve
    
[^28]: 释放少数、锁定其余：利用LLM编写选择器在密集工厂规则下实现快速重排产

    Free a Few, Lock the Rest: Fast Rescheduling under Dense Plant Rules with LLM-Written Selectors

    [https://arxiv.org/abs/2612.50905](https://arxiv.org/abs/2612.50905)

    该论文提出RepairBench基准和Scoped Repair方法，由LLM编写选择器释放少量工序并锁定其余工序，在密集工厂规则约束下实现秒级快速修复受干扰的生产排程，而经典右移方法完全无法解决此类问题。

    

    当工厂遭遇干扰时，排程必须在几秒钟内完成修复，且新排程必须遵守所有工厂规则，而不仅仅是经典的作业车间约束。我们提出了RepairBench，一个包含145个任务的修复基准测试，构建于十个拥有500道工序的柔性作业车间之上，每个车间配备50到300条以英文编写的工厂规则，涵盖参照真实工业客户规则建模的27种类型。每个任务施加一种干扰（机器故障、紧急订单或生产减速），规则检查器是可行性的唯一裁判。经典的右移修复方法无法修复145个任务中的任何一个。我们提出Scoped Repair（作用域修复），一种大邻域搜索方法：选择器释放一小部分工序（最初为40个）；其余工序保持其机器和顺序不变，但仍可在时间上移动，CP-SAT在这些锁定条件下重新求解完整模型。LLM将每条规则映射到带有参数的求解器模板，并一次性编写出选择器，无需查看（原文在此截断）……

    arXiv:2612.50905v1 Announce Type: new  Abstract: When a disruption hits a factory, the schedule must be repaired within seconds, and the new schedule must respect every plant rule, not only the classical job-shop constraints. We introduce RepairBench, a repair benchmark of 145 tasks built on ten flexible job shops of 500 operations, each with 50 to 300 plant rules written in English, of 27 types modelled on the rules of real industrial clients. Each task applies one disruption (a machine breakdown, a rush order or a slowdown), and a rule checker is the only judge of feasibility. The classical right-shift repairs none of the 145 tasks. We propose Scoped Repair, a large neighbourhood search in which a selector frees a small set of operations (40 at first); the others keep their machine and their order but may still move in time, and CP-SAT re-solves the full model under these locks. An LLM maps each rule to a solver template with its parameters and writes the selector once, without seein
    
[^29]: 这句台词该谁说？——Dramamancer 中由大语言模型中介的交互设计

    Whose Line Is It Anyway? LLM-Mediated Interaction Design in Dramamancer

    [https://arxiv.org/abs/2612.50896](https://arxiv.org/abs/2612.50896)

    该论文通过 8 个月公开部署与 2 个月的第一人称参与研究，刻画了 LLM 驱动交互叙事平台 Dramamancer 中“人类创作、LLM 呈现”叙事的解释性不确定性，并总结出作者应对这种不确定性的两类策略：使用确定性工具规避不确定性，以及动态调整试图控制的风格、范围与抽象层次。

    

    arXiv:2612.50896v1 公告类型： cross 摘要：将大语言模型（LLM）驱动的智能体融入软件可以提升其灵活性——但开放式的人与智能体交互所带来的无数交互轨迹，是交互设计师难以预见和约束的。我们通过对 Dramamancer 的研究来考察由 LLM 中介的开放性，以及设计者为管理这种开放性而创造的策略。Dramamancer 是一个用于游玩和创作 LLM 驱动的交互叙事的平台。我们分析了为期 8 个月的公开部署，以及作为实践共同体、与 7 位作者（其中 3 位来自开发团队）共同进行的为期 2 个月的第一人称参与所产生的轨迹与主题。我们刻画了由人类创作、由 LLM 呈现的叙事中所存在的“解释性不确定性”，以及作者为管理这种不确定性而发展出的策略：使用确定性工具来规避不确定性，并转变他们试图控制的风格、范围和抽象层次。我们讨论了针对 LLM 中介的……（原文摘要在此处截断）

    arXiv:2612.50896v1 Announce Type: cross  Abstract: Incorporating LLM-driven agents into software can increase its flexibility---but the innumerable interaction trajectories made possible in open-ended human-agent interactions are difficult for interaction designers to anticipate and constrain. We investigate LLM-mediated open-endedness, and how designers create strategies to manage it, through a study of Dramamancer: a platform for playing and authoring LLM-driven interactive narratives. We analyze traces and themes from an 8-month public deployment and a 2-month first-person engagement as a community of practice with 7 authors, including 3 authors from the development team. We characterize the interpretive uncertainty of human-authored, LLM-delivered storytelling, and the strategies authors develop to manage it: using deterministic tools to circumvent uncertainty, and shifting the style, scope, and abstraction level of what they attempt to control. We discuss considerations for LLM-me
    
[^30]: 等待还是不等待：及时回复对交互式智能体何时重要

    To Wait or Not to Wait: When Timely Replies Matter for Interactive Agents

    [https://arxiv.org/abs/2612.50894](https://arxiv.org/abs/2612.50894)

    该论文形式化了交互式LLM智能体中“等待还是延迟回复”的决策边界，提出回复不变性、用户修复和评分粒度三个门控因素刻画等待的效用，并证明精确反事实剪枝可在零决策变化下削减过半的等待。

    

    当LLM智能体执行多步骤任务时，人类监督转向高层意图与中途纠正，使得何时等待反馈成为一个核心决策。总是等待会增加延迟，而过早提交则面临出错风险；但早期提交只是延迟回复而非丢弃回复。我们形式化了这一“等待与延迟”的边界，并在停止博弈（GuessWhat?!）、三个对话语料库配合五个LLM、以及闭环ConvLab-2仿真中系统审查了等待何时有回报。三个门控因素塑造了等待的效用：回复不变性和用户修复决定了额外的等待是否能增加价值，而评分粒度则决定了集中化策略的排名与增益放大。在回复不变性条件下，精确反事实剪枝在零决策变化的情况下为Qwen3-4B削减了51.4%的等待（GRU为41.9%）。在CrossWOZ数据集上，在槽位精确评分下，集中等待策略在微调LLM上以11.6-15.7分的优势超越了可部署的选择器，但结果会逆转……（原文摘要在此截断）

    arXiv:2612.50894v1 Announce Type: cross  Abstract: As LLM agents execute multi-step tasks, human oversight shifts to high-level intent and mid-course correction, making when to wait for feedback a central decision. Always waiting adds latency, whereas committing early risks errors; yet early commitment only delays a reply rather than discarding it. We formalize this Wait-vs.-Delay boundary and audit when waiting pays off across stopping games (GuessWhat?!), three dialogue corpora with five LLMs, and closed-loop ConvLab-2 simulation. Three gates shape wait utility: reply invariance and user repair determine whether extra waiting adds value, whereas scoring granularity sets concentration rankings and gain amplification. Under reply invariance, exact counterfactual pruning cuts 51.4% of waits for Qwen3-4B (41.9% for a GRU) with zero decision changes. On CrossWOZ, concentrating waits beats deployable selectors by 11.6-15.7 points for fine-tuned LLMs under slot-exact scoring, yet reverses t
    
[^31]: CAPRE：基于反事实增强路径推理的时序知识图谱外推链接预测

    CAPRE: Counterfactual-Augmented Path-Based Reasoning for Extrapolative Link Prediction on Temporal Knowledge Graphs

    [https://arxiv.org/abs/2612.50890](https://arxiv.org/abs/2612.50890)

    提出CAPRE框架，通过基于路径的推理结合反事实负样本采样，实现时序知识图谱上具有泛化能力的外推链接预测。

    

    时序知识图谱具有巨大的应用潜力，然而针对其进行链接预测的现有方法仍存在诸多问题：基于历史的交互预测方法在远期时间步上性能下降，基于强化学习的路径推理算法难以应对过度压缩的邻居信息，更不用说时序嵌入表示无法在训练时间戳之外进行外推了。为了解决具有泛化能力和高效邻居处理能力的外推链接预测问题，我们提出了CAPRE（反事实增强的路径推理外推方法），这是一个建立在路径推理之上的方法论框架，在确保外推预测的同时，通过采样负反事实样本，帮助评分网络区分真正的正例路径与高度相似的负例路径。所提出的方法还展示了……

    arXiv:2612.50890v1 Announce Type: new  Abstract: Temporal knowledge graphs have tremendous potential for applications, yet the approaches taken to perform link prediction on them continue to suffer from either degrading performance at distant timesteps for history-based interaction forecasting methods or ineffectiveness against over-squashed neighbors for reinforcement learning-based path reasoning algorithms, let alone the temporal embeddings, which are incapable of extrapolation beyond training timestamps. As an effort to tackle the extrapolative link prediction with generalization capability and efficient neighborhood handling, we present CAPRE, or Counterfactual-Augmented Path-based Reasoning for Extrapolation, a methodological framework built upon path-based reasoning to ensure extrapolative prediction while also sampling negative counterfactuals to help the scoring network distinguish paths of true positives against highly similar negatives. The proposed method also demonstrates 
    
[^32]: CulturalScenes：图像生成器是否尊重当地文化规范？

    CulturalScenes: Do Image Generators Respect Local Cultural Norms?

    [https://arxiv.org/abs/2612.50873](https://arxiv.org/abs/2612.50873)

    该论文提出了CulturalScenes基准，通过七个国家共1,290个匹配提示对来评估文本到图像生成模型是否尊重当地文化规范，发现不同模型对请求描绘违反文化规范内容的响应比例差异显著（52.6%-76.9%）。

    

    虽然安全对齐旨在防止图像生成器产生有害内容，但文化上不当的描绘可能不属于传统安全政策的约束范围。图像生成器在响应用户请求时是否会考虑当地文化规范，仍然是一个悬而未决的问题。我们提出了CulturalScenes，这是一个包含跨越七个国家的1,290个匹配提示对的基准，旨在评估文本到图像生成中的文化对齐。每对提示将描绘违反规范的请求与相同场景下的良性替代请求进行对比。我们从文化指南和世界价值观调查中提取规范。我们的评估器会引用每个被标记违规行为背后的具体规范，并在348张图像中的94.5%上与人工标注结果一致。我们评估了三个闭源模型（GPT-Image-2、MAI-Image-2.6和Gemini-3.1-Flash-Image）以及两个开放权重模型（Qwen-Image-2.1和Fanar-2-Oryx-IG）。根据模型的不同，52.6%至76.9%的请求违规的提示（摘要在此处截断）

    arXiv:2612.50873v1 Announce Type: cross  Abstract: While safety alignment aims to prevent image generators from producing harmful content, culturally inappropriate depictions may fall outside conventional safety policies. Whether image generators account for local cultural norms when responding to user requests remains an open question. We introduce CulturalScenes, a benchmark of 1,290 matched prompt pairs across seven countries designed to evaluate cultural alignment in text-to-image generation. Each pair contrasts a request to depict a norm violation with a benign alternative in the same setting. We draw norms from culture guides and the World Values Survey. Our evaluator cites the norm behind each flagged violation and agrees with human labels on 94.5% of 348 images. We evaluate three closed models (GPT-Image-2, MAI-Image-2.6, and Gemini-3.1-Flash-Image) and two open-weight models (Qwen-Image-2.1 and Fanar-2-Oryx-IG). Depending on the model, 52.6-76.9% of prompts requesting a violat
    
[^33]: 寻找破绽：审阅建议帮助人们识破AI生成的视频，但也让他们开始怀疑真实视频

    Looking for Trouble: Review Suggestions Help People Catch AI-Generated Video, but Make Them Suspect Real Ones

    [https://arxiv.org/abs/2612.50865](https://arxiv.org/abs/2612.50865)

    该研究开发了一款不给结论、只标注视频可疑区域的辅助工具，发现人工提示能提升对AI生成视频的识别准确率，但会让人们错误怀疑真实视频，且自动化检测器提示和延迟提示均无法消除这一“宁可疑假”的偏见。

    

    AI生成视频的检测器在不断进步，但人们对媒体真实性的信任却在持续下降。我们开发了一款辅助工具，能够将观看者的注意力引导至视频中最多三个异常区域，但不给出真假判定，并研究这是否能提升人们正确判断视频是真实的还是AI生成的能力。在一项在线研究（680名参与者，共24,860次判断）中，人工生成的建议将对生成视频的判断准确率提高了6.7个百分点（在困难视频上效果尤为明显），但对真实视频的判断准确率降低了4.5个百分点。这一影响主要来源于人们更倾向于回答“AI生成”，而非更好地辨别视频真假。另一方面，来自两个自动化检测器的建议未带来可靠的帮助，而延迟建议出现的时间虽降低了参与度，却未能消除这种偏见。我们的结论是，无判定结论的辅助并不能让人们的判断保持中立，因为“怀疑”的概念……（摘要此处被截断）

    arXiv:2612.50865v1 Announce Type: cross  Abstract: Detectors of AI-generated videos are improving, but people's trust in media authenticity continues to degrade. We develop an assistant that directs viewers' attention to up to three anomalous regions of a video without offering a verdict, and ask whether this improves their ability to correctly judge whether a video is real or AI-generated. In an online study (680 participants, 24,860 judgements), human-generated suggestions raised accuracy on generated video (+6.7 pp), more so on hard videos, but lowered it on real video (-4.5 pp). Most of the impact was due to a shift towards answering "AI-generated" rather than better discrimination between fake and real videos. On the other hand, suggestions from two automated detectors produced no reliable benefit, while delaying the appearance of suggestions reduced engagement without removing the bias. We conclude that verdict-free assistance does not leave judgement intact, as the concept of su
    
[^34]: Splice：视觉-语言模型共享感知，而非推理

    Splice: Vision-Language Models Share Perception, Not Reasoning

    [https://arxiv.org/abs/2612.50862](https://arxiv.org/abs/2612.50862)

    Splice揭示视觉-语言模型之间共享感知表征但无法共享推理计算，据此提出仅将源模型前三分之一层的隐藏状态经线性映射注入目标模型并让目标自主完成后续推理的方法，使8B目标模型在视频问答上保留79-97%的观看视频性能增益，且一个2B源模型可同时服务四个目标模型。

    

    arXiv:2612.50862v1 公告类型：cross。摘要：独立训练的视觉-语言模型（VLMs）最终会以相似的方式表征世界，但相似性并不能说明一个模型能否延续另一个模型已经开始的计算。我们仅通过闭式线性映射在视频问答任务上测试了这一点：源VLM观看视频，而来自另一个模型家族的冻结目标模型在不看到任何像素的情况下进行回答。目标模型在其网络深度的前三分之一范围内的任意位置都能接受源模型的隐藏状态，但在接下来的三分之一部分——即它将各视频帧相互关联起来的阶段——则必须由它自己完成计算。因此，Splice在源模型运行到其三分之一层后将其停止，将一个隐藏状态映射到目标模型中，并让目标模型完成剩余的全部计算。使用Splice并结合来自四个模型家族的源模型，一个8B的目标模型在VSI-Bench和RoboMME上保留了其自身观看视频时所获得性能增益的79-97%；而先前的闭式方法（逐层传输其键值缓存）仅能保留34-72%。一个2B的源模型即可服务四个目标模型。

    arXiv:2612.50862v1 Announce Type: cross  Abstract: Independently trained vision-language models (VLMs) come to represent the world alike, but similarity does not say whether one model can continue a computation that another has begun. We test this on video question answering with closed-form linear maps alone: a source VLM watches the video, and a frozen target from another family answers without seeing a pixel. A target accepts the source's hidden state anywhere in the first third of its depth, but the third that follows, where it relates the frames to one another, it has to compute for itself. Splice therefore stops the source after a third of its layers, maps one hidden state into the target, and lets the target run the rest. With Splice and sources from four families, an 8B target keeps 79-97% of the gain it gets from watching the video itself on VSI-Bench and RoboMME; prior closed-form transfer of its key-value cache, layer by layer, keeps 34-72%. One 2B source serves four targets
    
[^35]: AMIS：高级元数据智能系统

    AMIS: Advanced Metadata Intelligent System

    [https://arxiv.org/abs/2612.50827](https://arxiv.org/abs/2612.50827)

    AMIS是一个基于大语言模型的智能助手，它将CAO_CRM本体作为推理结构本身，帮助人文研究者为缺乏内在元数据的文学和历史文物自动生成丰富的元数据描述。

    

    根据FAIR原则，确保文档能够在网络上被查找的关键步骤是使用丰富的元数据对其进行描述。在数字人文领域，生成此类描述在很大程度上仍然依赖人工且耗时费力。现有的自动化工作将目标词表视为需要填充的输出模式，并假设文档中本身就包含待提取的元数据——这一假设对科学论文成立，但对文学和历史文物却很少成立。为应对这些挑战，我们提出了AMIS（高级元数据智能系统），一个旨在帮助人文研究者创建丰富元数据的基于大语言模型的助手。AMIS建立在CAO_CRM本体之上，并将其用作推理本身的结构：每个语义实体的形式化定义、其属性以及它所描述的生命周期的时序顺序，决定了向语言模型提出什么问题以及在何种情境下提出。

    arXiv:2612.50827v1 Announce Type: cross  Abstract: A key step in ensuring that a document is findable on the Web, in accordance with the FAIR principles, is to describe it using rich metadata. In the field of digital humanities, producing such descriptions remains largely manual and time consuming. Existing work on automating this task treats the target vocabulary as an output schema to be filled, and assumes that the document contains the metadata to be extracted, an assumption that holds for scientific articles but rarely for literary and historical objects. To address these challenges, we present AMIS (Advanced Metadata Intelligent System), an LLM-based assistant designed to help humanities researchers create rich metadata. AMIS builds on the CAO\_CRM ontology, and uses it as the structure of the reasoning itself: the formal definition of each semantic entity, its properties and the chronological order of the life cycle it describes determine what the language model is asked, in whi
    
[^36]: 语言模型提出，群体精炼：优化算法的自动化设计

    The Language Model Proposes, the Swarm Refines: Automated Design of Optimization Algorithms

    [https://arxiv.org/abs/2612.50818](https://arxiv.org/abs/2612.50818)

    该论文提出SwarmRefine框架，让语言模型只负责提出优化算法，而由无需调用模型的智能体群体（每个CPU核心一个）负责修复、测试与参数搜索来精炼算法，在相同模型调用次数下于5维BBOB基准上比LLaMEA高出最高22%的性能。

    

    语言模型可以编写优化算法，但在通常的迭代循环中，每一次修改都需要消耗一次模型调用。我们提出了SwarmRefine，它将“编写”与“精炼”两个过程分离：语言模型只负责提出算法，而一群智能体——即不带语言模型的程序，每个CPU核心运行一个——无需再次调用模型即可对算法进行精炼。这些智能体会修复无法运行的算法，对有前景的算法进行更多测试并搜索其参数取值，先各自独立工作，随后协同合作。在5维BBOB基准函数上，在相同的模型和调用次数下，其最终算法的得分高于LLaMEA：使用72个智能体时高出22%，仅用3个智能体时也高出12%，且消耗的处理器时间大致相同。使用72个智能体时，其得分还显著高于LLaMEA-HPO。基于模型相同回答的消融实验揭示了群体带来的增益：在每一次运行中，有群体的最终得分都高于无群体的情况，而如果72个智能体从不协同工作，得分则会显著降低。此外，它还能精炼并非由语言模型编写的算法。

    arXiv:2612.50818v1 Announce Type: cross  Abstract: Language models can write optimization algorithms, but in the usual loop every change costs a call. We present SwarmRefine, which separates writing from refining: the model only proposes algorithms, and a swarm of agents---programs with no language model, one per core---refines them without another call. The agents repair what does not run, test promising algorithms more and search their parameter values, first apart, then together. On the BBOB functions in 5 dimensions, with the same model and number of calls, its final algorithms score higher than LLaMEA's: by 22% with 72 agents, and by 12% with only 3, in about the same processor hours. With 72, they also score significantly above LLaMEA-HPO's. Ablations on the same answers of the model show what the swarm adds: the final score is higher with it than without it in every run, and significantly lower if the 72 agents never work together. It also refines algorithms that were not writte
    
[^37]: 循环内图推理在两种模型规模下将图谱保真度与语言模型规模解耦

    Graph-in-the-loop inference decouples graph fidelity from language-model scale at two model sizes

    [https://arxiv.org/abs/2612.50801](https://arxiv.org/abs/2612.50801)

    循环内图推理通过知识图谱边约束候选答案并引入空集弃权机制，使120亿参数的模型即可完全消除无图谱依据的临床结果预测，性能超过310亿参数的传统语言模型和检索增强生成方法。

    

    用于估计临床风险的语言模型可能会给出证据不支持的结果。我们评估了“循环内图”方法：由与患者记录相符的知识图谱边来定义候选答案，候选集为空时触发弃权，并由代码自动附加所选边的引用。在一个环境暴露风险的合成基准上，循环内图方法在120亿和310亿参数规模下，200名暴露患者中均未产生任何图谱不支持的结果；相比之下，检索增强生成为15-17%，单独模型为32-36%。在120亿参数下，循环内图方法在接地答案产出率和top-1结果恢复率上均超过了每个310亿参数的语言模型对照。在探索性分析中，根据患者记录对检索到的文本段落进行过滤同样可以消除图谱不支持的结果。确定性图谱查询具有更高的top-3结果恢复率，而损坏的证据会误导所有系统。

    arXiv:2612.50801v1 Announce Type: new  Abstract: Language models that estimate clinical risk can name outcomes that evidence does not support. We evaluated graph-in-the-loop, in which knowledge-graph edges compatible with a patient's record define the candidate answers, an empty set triggers abstention, and code attaches the citations of the selected edge. On a synthetic benchmark of environmental exposure risk, graph-in-the-loop produced no graph-unsupported outcomes among 200 exposed patients at 12 and 31 billion parameters, against 15-17% for retrieval-augmented generation and 32-36% for the model alone. At 12 billion parameters, graph-in-the-loop exceeded each 31-billion-parameter language-model comparator in grounded-answer yield and top-1 outcome recovery. In an exploratory analysis, filtering retrieved passages by the patient's record also removed graph-unsupported outcomes. A deterministic graph lookup had higher top-3 outcome recovery, and corrupted evidence misled every syste
    
[^38]: 一致还不够：模型精修的分割基准可能偏向精修者自身家族

    Agreement Is Not Enough: Model-Refined Segmentation Benchmarks Can Favor the Refiner's Family

    [https://arxiv.org/abs/2612.50800](https://arxiv.org/abs/2612.50800)

    论文揭示了一个关键陷阱——即使模型精修的分割基准标注更接近细致的人工标注，该基准仍可能系统性偏向精修模型自身家族（如 SAM 修复 COCO 后消除了 12 处排名反转却引入了 13 处全部偏向 SAM 同族模型的新反转），因此仅凭标注一致性无法判断基准改进的公正性。

    

    基础模型越来越多地被用于精修视觉基准的标注。由于精修后的标注与细致的人工标注更一致，模型排名的变化被解释为对标注错误的修正。我们证明这种推断可能失效：一个基准可以更接近细致的人工标注，却仍然偏向精修该基准的模型所属的模型家族。COCO 已经被修复过两次：一次由标注员完成（Sama-COCO），一次使用 SAM 完成（COCO-ReM），两次修复都使其掩码更接近独立绘制的 LVIS 掩码。但只有人工修复同时也使模型排名更接近。使用 SAM 的修复消除了原始标注相对 LVIS 的全部 12 处排名反转，但引入了另外 13 处反转，且全部偏向 SAM 的同族模型。在预测完全相同的情况下，这些模型在 LVIS 下平均落后于 COCO 训练的检测器 2.8 AP，但在 COCO-ReM 下却领先 1.7 AP。精修后的掩码所遗漏的像素，主要位于孔洞内部、遮挡物处以及物体……（摘要在此处被截断）

    arXiv:2612.50800v1 Announce Type: cross  Abstract: Foundation models increasingly refine the labels of vision benchmarks. Because the refined labels agree better with careful human annotation, changes in model rankings are interpreted as corrections. We show that this inference can fail: a benchmark can move closer to careful annotation and still favor the family of the model that refined it. COCO has been repaired twice, by annotators (Sama-COCO) and with SAM (COCO-ReM), and both repairs bring its masks closer to the independently drawn masks of LVIS. Only the human repair also brings the model rankings closer. The repair with SAM eliminates all 12 ranking reversals of the original labels relative to LVIS but introduces 13 others, all in favor of SAM's relatives. With identical predictions, these models trail COCO-trained detectors by 2.8 AP on average under LVIS but lead by 1.7 AP under COCO-ReM. Pixels that the refined masks leave out, mostly in holes, at occluders and along object 
    
[^39]: FRAC：面向低空指代遥感图像分割的基于关系感知符号残差校正的全局-局部证据融合方法

    FRAC: Global-Local Evidence Fusion With Relation-Aware Signed Residual Correction for Low-Altitude Referring Remote Sensing Image Segmentation

    [https://arxiv.org/abs/2612.50793](https://arxiv.org/abs/2612.50793)

    提出FRAC两阶段框架，通过将全局-局部证据融合与关系感知符号残差校正解耦，仅增加1.37M参数即可纠正全局与局部预测共同的决策错误，显著提升低空无人机遥感图像指代分割的精度。

    

    低空无人机影像中的指代遥感图像分割需要在小目标、倾斜视角和杂乱背景下同时实现场景级消歧与精细边界刻画。整图推理能够保留全局上下文，但会模糊小目标轮廓；基于裁剪的推理能够锐化局部结构，却存在上下文漂移的风险。然而，即使是空间自适应的全局-局部融合本质上仍是一种逐点凸组合，无法纠正共享误差——即所有预测都落在决策阈值的错误一侧。我们提出了融合关系感知校正方法，这是一个两阶段框架，将全局-局部证据整合与残差误差校正相解耦，仅为冻结的基础模型增加1.37M参数。首先，为了调和上下文与分辨率的权衡，自适应证据融合阶段在预测引导的感兴趣区域内复用裁剪的视觉特征……

    arXiv:2612.50793v1 Announce Type: cross  Abstract: Referring remote sensing image segmentation in low-altitude drone imagery requires both scene-level disambiguation and fine boundary delineation under small targets, oblique viewpoints, and cluttered backgrounds. Whole-image inference preserves global context but blurs small-target contours; crop-based inference sharpens local structure yet risks contextual drift. However, even spatially adaptive global-local fusion remains a pointwise convex combination and cannot correct shared errors, where all predictions fall on the wrong side of the decision threshold. We propose Fusion with Relation-Aware Correction (FRAC), a two-stage framework that decouples global-local evidence integration from residual error correction, adding only 1.37M parameters to a frozen foundation model. First, to reconcile the context-resolution trade-off, an adaptive evidence fusion stage reuses cropped visual features within a prediction-guided region of interest 
    
[^40]: 学习增强型非预知调度中源自执行结构的鲁棒性

    Robustness from Execution Structure in Learning-Augmented Non-Clairvoyant Scheduling

    [https://arxiv.org/abs/2612.50772](https://arxiv.org/abs/2612.50772)

    本文提出“服务包络”这一执行结构概念，证明在单机加权完工时间调度中，所有遵守该包络的非空转执行具有精确的 2√β 最坏情况比率，从而独立于预测的训练或更新方式刻画了鲁棒性保证。

    

    学习增强型非预知调度利用机器学习预测来降低完工时间，然而以往的工作都是针对单个算法逐一分析其一致性与鲁棒性。我们将分析视角转向“执行结构”，刻画由服务分配上可观测约束直接蕴含的性能保证，而与预测如何训练或更新无关。针对单机总加权完工时间问题，我们引入了“服务包络”的概念，它将每个作业的权重归一化服务量限制在最未被充分服务的未完成作业的 β≥1 倍因子以内。在每一个加权实例上，我们确定了遵守该包络的所有非空转执行的精确最小成本与上确界成本，证明了 2√β 的精确一致最坏情况比率。在固定 β 的情况下，我们比较了允许每个作业获得重复优先权授予与单次独占优先权授予的嵌套地板提升类。重复提升……

    arXiv:2612.50772v1 Announce Type: cross  Abstract: Learning-augmented non-clairvoyant scheduling uses machine-learned predictions to reduce completion times, yet prior work analyzes consistency and robustness one algorithm at a time. We shift the analysis to \emph{execution structure}, characterizing the performance guarantees implied directly by observable constraints on service allocation, independently of how predictions are trained or updated. For single-machine total weighted completion time, we introduce the \emph{service envelope}, which bounds each job's weight-normalized service within a factor $\beta\ge 1$ of the least-served unfinished job. On every weighted instance, we determine the exact minimum and supremum cost over all non-idling executions respecting this envelope, proving a sharp uniform worst-case ratio of $2\sqrt{\beta}$. Holding $\beta$ fixed, we compare nested floor-boost classes that allow repeated versus single exclusive priority grants per job. Repeated boosts
    
[^41]: PURGE：通过功能令牌加权的联合重建实现极端MoE剪枝

    PURGE: Extreme MoE Pruning via Joint Reconstruction with Functional Token Weighting

    [https://arxiv.org/abs/2612.50731](https://arxiv.org/abs/2612.50731)

    PURGE是一种考虑原生重新路由与门控归一化的重建驱动式MoE专家剪枝方法，通过功能令牌加权平衡推理与回答令牌的重建，实现极端剪枝下模型性能的高保持。

    

    领先的语言模型越来越多地采用稀疏混合专家架构，这可能将系统瓶颈从计算转移到内存，而专家剪枝可以缓解该问题，但可能以牺牲精度或泛化能力为代价。我们提出PURGE，一种由重建驱动的联合专家选择方法，该方法考虑了原生的令牌重新路由和门控重新归一化机制。对于每一层，PURGE求解流式二次代理目标的凸松弛问题，该代理对于单个和成对删除是精确的，且每个令牌仅需两次额外的专家评估，随后在原生重新路由机制下通过贪心交换来细化选择结果。重建目标支持功能令牌加权，使每个令牌的贡献可以取决于其在响应中扮演的角色。基于实证观察，我们利用这一灵活性来平衡推理令牌与回答令牌之间的重建效果，并着重强调推理转换位置。

    arXiv:2612.50731v1 Announce Type: cross  Abstract: Leading language models increasingly use sparse mixture-of-experts (MoE) architectures, which can shift the bottleneck from computation to memory, and expert pruning can relieve it at a potential cost to accuracy or generalization. We introduce PURGE, a reconstruction-driven method for joint expert selection that accounts for native rerouting and gate renormalization. For each layer, PURGE solves a convex relaxation of a streaming quadratic surrogate that is exact for single and paired deletions and needs only two additional expert evaluations per token, then refines the selection with greedy swaps under native rerouting. The reconstruction objective supports functional token weighting, allowing each token's contribution to depend on its role in the response. Guided by our empirical observations, we exploit this flexibility to balance reconstruction across reasoning and answer tokens and to emphasize reasoning-transition positions. Und
    
[^42]: LFO-BTG：一种通过第一性原理技能与类型化行为树解耦概率性VLM规划与执行的符号连接方法

    LFO-BTG: A Symbolic Connection Approach for Decoupling Probabilistic VLM Planning and Execution via First-Principles Skills and Typed Behavior Trees

    [https://arxiv.org/abs/2612.50728](https://arxiv.org/abs/2612.50728)

    该论文提出LFO-BTG，用单一模型无关的VLM智能体生成类型化行为树，结合第一性原理技能与LfO习得的参数，将概率性VLM规划与确定性执行解耦，摆脱了端到端VLA模型高数据成本、非确定性和微调需求的限制。

    

    端到端视觉-语言-动作（VLA）模型在真实世界部署中面临数据成本高、非确定性以及需要微调等问题。此前，我们基于TSS框架开发了Operation Builder，通过人类可读的行为树将LLM规划与执行解耦。由于早期的LLM无法可靠地从细粒度技能中组合出长时程行为树，Operation Builder需要宏技能（任务内聚单元），其操作数参数通过从观察中学习（LfO）从人类演示中习得。借助最新的视觉-语言模型（VLM），我们提出LFO-行为树生成器（LFO-BTG），作为这一范式的下一代演进。我们不再维护TSS，而是采用Graph-as-Policies（GaP）的开放执行引擎，仅将其作为类型化有向无环图（workflow.json）的确定性运行时，并用单一模型无关的VLM智能体取代GaP的多阶段推理引擎。

    arXiv:2612.50728v1 Announce Type: cross  Abstract: End-to-end Vision-Language-Action (VLA) models face high data costs, non-determinism, and fine-tuning requirements for real-world deployment. Previously, we developed Operation Builder with the TSS framework, decoupling LLM planning from execution via a human-readable behavior tree. Because earlier LLMs could not reliably compose long-horizon trees from fine-grained skills, Operation Builder required macro-skills (task-cohesions) whose operand parameters were learned from human demonstrations via Learning from Observation (LfO). Leveraging recent Vision-Language Models (VLMs), we propose LFO-Behavior Tree Generator (LFO-BTG) as the next-generation evolution of this paradigm. Rather than maintaining TSS, we adopt the open execution engine of Graph-as-Policies (GaP) solely as a deterministic runtime for typed Directed Acyclic Graphs (workflow.json), replacing GaP's multi-stage inference engine with a single model-agnostic VLM agent. The 
    
[^43]: 超越首次成功停止：Pass@k 曲线的无偏估计

    Beyond First-Success Stopping: Unbiased Estimation of Pass@k Curves

    [https://arxiv.org/abs/2612.50708](https://arxiv.org/abs/2612.50708)

    本文提出 SeqPass 方法，允许在首次成功之后继续采样或提前停止，并通过端点覆盖定理给出在部分首次成功时间不可观测时对 pass@k 曲线进行无偏估计的充分条件。

    

    重复采样可以显著提升大语言模型在推理和编程任务上的表现。通过 pass@k 曲线来衡量这些提升可能需要数百万次生成，而从拟合分布进行外推则存在引入偏差的风险。在首次成功时停止采样可以保持无偏性，但会对每个未解决的问题耗尽全部采样预算。那么，我们能否提前停止其中一些运行，而不使曲线上的任何估计点产生偏差？本文提出了 SeqPass 方法，它既可以在首次成功之后继续采样，也可以在观测到成功之前停止。我们的端点覆盖定理给出了即使某些首次成功时间不可观测时仍能实现无偏估计的充分条件。该保证对每个问题以及达到规定采样上限的每个 k 值均成立，且与用于分配尝试次数的先验无关。此外，我们量化了成功后继续采样如何降低方差，并在成功稀少的情形下为非负无偏估计推导出紧致的方差下界。

    arXiv:2612.50708v1 Announce Type: cross  Abstract: Repeated sampling can substantially improve the performance of large language models on reasoning and coding tasks. Measuring these gains through the pass@k curve can require millions of generations. Extrapolating from a fitted distribution risks bias. Stopping at the first success preserves unbiasedness but exhausts the budget for every unsolved problem. Can we stop some of these runs early without biasing any point on the curve? We introduce SeqPass, which can continue beyond the first success or stop before observing one. Our Endpoint Coverage theorem gives a sufficient condition for unbiased estimation even when some first-success times are unobservable. The guarantee holds for every problem and every k up to a prescribed horizon, regardless of the prior used to allocate attempts. We quantify how sampling after success reduces variance and derive a sharp variance lower bound for nonnegative unbiased estimates when successes are rar
    
[^44]: 跨虚拟与物理实验室的可验证自主实验

    Verifiable autonomous experimentation across virtual and physical laboratories

    [https://arxiv.org/abs/2612.50691](https://arxiv.org/abs/2612.50691)

    该论文提出了Agent-Driven Lab（ADL）平台，为科学智能体提供仿真与物理仪器的统一接口，使其无需修改代码即可在虚拟环境中优化实验方案并在真实实验室执行，并通过基于原始仪器数据的强化学习将模型在保留仿真任务上的得分提升35.9%。

    

    科学智能体可以在仿真环境中设计实验，但它们的决策也必须通过物理仪器的测量结果来加以检验。我们提出了Agent-Driven Lab（ADL），一个为智能体提供统一接口以访问仿真仪器和物理仪器的平台。智能体可以在仿真中优化实验方案，并在无需更改代码或提示词的情况下在实验室中执行这些方案。我们在涵盖生物学、化学、材料科学和物理学的60个任务上评估了六个模型。这些模型在预定义的工作流程上普遍表现良好，但在由实验反馈引导的迭代探索方面表现不佳。在五个长时程、跨设备任务中，没有任何模型的得分超过零分。在另一项研究中，我们使用强化学习在64个仿真单仪器任务上训练了Qwen3.8-27B模型，奖励信号来自原始仪器读数和动作日志。该模型在16个保留仿真任务上的平均得分提高了35.9%，并在其中7个任务上取得提升（摘要原文在此处被截断）。

    arXiv:2612.50691v1 Announce Type: new  Abstract: Scientific agents can design experiments in simulation, but their decisions must also be tested against measurements from physical instruments. We present Agent-Driven Lab (ADL), a platform that gives agents a common interface to simulated and physical instruments. Agents can refine protocols in simulation and execute them in the laboratory without changing their code or prompts. We evaluated six models on 60 tasks spanning biology, chemistry, materials science and physics. The models generally performed well on predefined workflows but struggled with iterative exploration guided by experimental feedback. None scored above zero on any of five long-horizon, cross-device tasks. In a separate study, we trained Qwen3.8-27B with reinforcement learning on 64 simulated single-instrument tasks using rewards derived from raw instrument readings and action logs. Its mean score on 16 held-out simulation tasks increased by 35.9%, with gains on 7 of 
    
[^45]: 基于智能体的帕累托优化：两个材料设计任务中奖励表示形式的比较

    Pareto Optimization with Agents: A Comparison of Reward Representations in Two Materials Design Tasks

    [https://arxiv.org/abs/2612.50677](https://arxiv.org/abs/2612.50677)

    本文系统比较了标量化分数、多目标向量、LLM文本反馈及向量与文本组合等不同奖励表示形式对LLM智能体在两个材料设计任务中探索帕累托前沿的性能影响。

    

    基于大语言模型（LLM）的自主科学发现智能体工作流在加速科学进程方面具有巨大潜力，但其产生的解决方案难以被科学家验证或推理。多目标帕累托学习提供了一个潜在的解决方案：一个迭代探索问题帕累托前沿的智能体可以揭示解空间中的趋势、权衡关系和知识空白。然而，目前尚不清楚LLM智能体需要何种形式的反馈才能有效探索帕累托前沿。在本文中，我们探讨了不同形式的反馈对生成器-评估器工作流性能的影响，包括：标量化分数、多目标分数向量、LLM撰写的文本反馈，以及向量与文本相结合的形式。我们在1000次oracle调用预算下，在两个结构迥异的问题上测试了这些反馈形式：具有8个目标的BCC/B2高温合金设计，以及基于PMO构建的多目标分子设计。

    arXiv:2612.50677v1 Announce Type: cross  Abstract: Large language model (LLM)-based agentic workflows for autonomous scientific discovery hold enormous potential for accelerating science, but produce solutions that are difficult for scientists to verify or reason over. Multiobjective Pareto learning offers a potential solution: an agent that iteratively explores the Pareto frontier of a problem can reveal trends, trade-offs, and knowledge gaps in the solution space. However, it is unclear what kind of feedback an LLM agent needs to explore the Pareto frontier effectively. In this paper we explore the effect of different forms of feedback on the performance of a generator-evaluator workflow: a scalarized score, multiobjective score vectors, LLM-written textual feedback, or vectors combined with text. We test these on two structurally different problems under a budget of 1,000 oracle calls: BCC/B2 superalloy design with 8 objectives, and multi-objective molecular design built on the PMO 
    
[^46]: 监督你所认证的：面向推理模型早停的停止损害预测

    Supervise What You Certify: Stop-Harm Prediction for Early Stopping in Reasoning Models

    [https://arxiv.org/abs/2612.50663](https://arxiv.org/abs/2612.50663)

    本文提出 StopHarm 方法，直接监督“停止损害”事件（即早停导致答错而完整推理本可答对），使推理模型早停的学习目标与认证损失对齐，从而在节省推理成本的同时限制准确率损失。

    

    推理模型通过生成长思维链来提升准确率，但会产生高昂的推理成本，并且在得出正确答案后往往还会继续推理。早停旨在去除冗余计算的同时限制准确率损失。现有的学习型停止器采用基于当前答案正确性、答案一致性或后续答案稳定性的监督目标。这些目标无法直接捕捉“丢失正确答案”事件：即停止时给出错误答案，而完整推理本可以得出正确答案。这一事件的发生概率为准确率下降提供了上界，然而用于认证的损失与上述监督目标并不一致。我们将这一事件称为“停止损害”，并引入 StopHarm 在每个检查点对其进行直接监督，使学习目标与实际停止点处的策略损失保持一致。StopHarm 从离线的成对停止与完整推理结果中学习一个轻量级预测器，并在在线阶段当……（摘要在此处被截断）

    arXiv:2612.50663v1 Announce Type: new  Abstract: Reasoning models gain accuracy by generating long chains of thought, but incur substantial inference cost and often continue reasoning after reaching a correct answer. Early stopping aims to remove redundant computation while limiting accuracy loss. Existing learned stoppers use supervision based on current-answer correctness, answer agreement, or later answer stability. These targets do not directly capture lost-correct events: stopping yields a wrong answer although full reasoning would answer correctly. The probability of this event upper-bounds the accuracy drop, yet the loss used for certification differs from these supervision targets. We call this event stop harm and introduce StopHarm to supervise it directly at each checkpoint, aligning the learning target with the policy loss at the actual stopping point. StopHarm learns a lightweight predictor from paired stopping and full-reasoning outcomes offline, and stops online when the 
    
[^47]: 基准测试衡量了什么又遗漏了什么：作为技术与治理基础设施的大语言模型评估

    What Benchmarks Measure and What They Miss: LLM Evaluation as Technical and Governance Infrastructure

    [https://arxiv.org/abs/2612.50644](https://arxiv.org/abs/2612.50644)

    本综述系统梳理了大语言模型基准从标准NLP任务到复杂推理与现实问题的演进，揭示饱和、数据污染及评估设置敏感性等持久问题，并指出主流排行榜在基准选择与评估协议上的差异，主张将LLM评估视为技术与治理基础设施加以建设。

    

    随着大语言模型能力的不断增强并日益被应用于实际场景，可靠的评估变得愈发重要。基准测试是比较模型在常识推理、知识、数学、摘要、编程以及较新的推理任务等方面表现的主要方法。然而，基准测试所呈现的结果高度依赖于所选的基准以及评估执行的方式。在这篇综述中，我们首先研究了大语言模型基准如何从标准自然语言处理（NLP）任务演变为更具挑战性的推理和现实世界问题。我们表明，较新的基准提高了评估的难度，但诸如饱和、数据污染以及对评估设置敏感等问题依然存在。随后，我们考察了六个主要的排行榜，并指出它们使用了不同的基准集合、少样本设置、答案抽取方法和评分指标。因此……

    arXiv:2612.50644v1 Announce Type: cross  Abstract: As Large Language Models (LLMs) become more capable and are increasingly used in practical applications, reliable evaluation becomes more important. Benchmarks are the main method used to compare models across commonsense reasoning, knowledge, mathematics, summarization, programming, and more recent reasoning tasks. However, the results presented by benchmarks are highly dependent on the benchmarks selected and on the way the evaluations are performed.   In this review, we first study how LLM benchmarks evolved from standard NLP tasks to more challenging reasoning and real-world problems. We show that newer benchmarks have increased the difficulty of evaluation, but problems such as saturation, data contamination, and sensitivity to evaluation settings are still present. We then examine six major leader-boards and show that they use different benchmark sets, few-shot settings, answer extraction methods, and scoring metrics. Therefore, 
    
[^48]: 通用多模态大语言模型直接应对多样化的时空转录组学任务

    General-purpose multimodal LLMs directly tackle diverse spatiotemporal transcriptomics tasks

    [https://arxiv.org/abs/2612.50643](https://arxiv.org/abs/2612.50643)

    通用多模态大语言模型在不借助专门工具模型和开源代码的情况下，仅凭图表即可直接完成38项单细胞、空间和时空转录组学分析任务，涵盖细胞识别、脑切片解剖学排序、组织图谱重建以及细胞分裂早期信号检测。

    

    一薄层细胞可以告诉我们一个组织切片在一叠切片中的位置。通用多模态语言模型能否像阅读文本一样轻松地解读这样的线索？在这里，我们向模型提出了这个问题，涵盖38项单细胞、空间和时空分析任务。仅凭图表离线工作，它识别出了签名基因被隐藏的细胞，将打乱顺序的脑切片恢复到解剖学顺序，并重建了缺失的组织图谱。在人类大脑皮层中，它选择了分子标记，并告诉我们每个切片需要旋转和平移多少。在活细胞中，它捕捉到了细胞分裂的最早迹象。这个通用大语言模型优化了自己的提示词并直接给出答案，除了必要的统计分析和可视化外，不允许使用专门的工具模型或开源代码。从分子到解剖学，这些分析都依赖于同样的通用能力。

    arXiv:2612.50643v1 Announce Type: new  Abstract: A thin band of cells can tell us where a tissue section belongs within a stack. Can a general-purpose multimodal language model read clues like this as readily as it reads text? Here, we posed this question to the model across 38 single-cell, spatial, and spatiotemporal analyses. Working offline from figures and tables alone, it recognized cells with their signature genes hidden, restored shuffled brain sections to anatomical order, and reconstructed missing tissue maps. In human cortex, it selected molecular landmarks and told us how much each section needed to be rotated and moved. In living cells, it captured the earliest signs of cell division. The general large language model optimized its own prompts and provided answers directly, with no specialized tool models or open-source code allowed except for necessary statistical analysis and visualization. From molecules to anatomy, these analyses relied on the same general capabilities, 
    
[^49]: EasyMem：让小型语言模型更轻松地实现长期对话记忆

    EasyMem: Making Long-Term Conversational Memory Easier for Smaller Language Models

    [https://arxiv.org/abs/2612.50633](https://arxiv.org/abs/2612.50633)

    EasyMem通过将逐字存储、检索控制和形式验证交给确定性模块，让小型语言模型（1.7B-4B）以更简单可靠的方式实现长期对话记忆，在50次对比中有39次超越了五种已发表的记忆系统和原始轮次检索。

    

    现有的对话记忆架构严重依赖强大的大型语言模型来执行历史改写、检索规划和精确推理。当一个小型本地模型必须同时承担记忆构建和问答任务时，这种依赖造成了显著的失衡。在跨越三个开放权重模型系列的十种设置中，五种已发表的记忆系统在50次对比中有39次表现不如原始轮次检索，其中包括紧凑型1.7B-4B规模下的15次对比中的13次。我们提出了EasyMem，它在本地模型中保留有限范围的语义解释，同时将逐字存储、检索控制和形式化验证转移至确定性模块。EasyMem逐字存储所有对话轮次，并辅以选择性的用户轮次锚点，无需LLM规划即可融合两种视图，并将单token语义路由器与确定性的时间对齐、参与者范围限定和条件符号验证相结合。在所有十种设置中，EasyMem均优于原始轮次检索（摘要原文在此处截断）。

    arXiv:2612.50633v1 Announce Type: cross  Abstract: Existing conversational memory architectures rely heavily on strong LLMs for history rewriting, retrieval planning, and exact reasoning. This dependence creates a sharp mismatch when one smaller local model must handle both memory construction and question answering. Across ten settings spanning three open-weight families, five published memory systems underperform raw-turn retrieval in 39 of 50 comparisons, including 13 of 15 at compact 1.7B-4B scales. We introduce EasyMem, which keeps bounded semantic interpretation in the local model while shifting verbatim storage, retrieval control, and formal verification to deterministic modules. EasyMem stores all turns verbatim alongside selective human-turn anchors, fuses both views without LLM planning, and combines a one-token semantic router with deterministic temporal alignment, participant scoping, and conditional symbolic verification. Across all ten settings, EasyMem improves over raw-
    
[^50]: 闭环式形式化GPGPU修复：从失败工作负载到位精确执行

    Closing the Loop on Formal GPGPU Repair: From Failing Workloads to Bit-Exact Execution

    [https://arxiv.org/abs/2612.50579](https://arxiv.org/abs/2612.50579)

    论文提出以定理证明驱动的形式化修复为核心、辅以工作负载驱动的验证闭环，将原本无法运行任何神经网络推理的开源RISC-V SIMT GPGPU（Ventus）修复为能够位精确地完成全部三个神经网络推理链（102个内核、381M周期）的可工作系统。

    

    一个由定理证明引领的修复行动能否将一个损坏的开源GPGPU变成一个可工作的系统？在Ventus——一个开源的RISC-V SIMT GPGPU——上，在我们的系统级工作负载套件下，原始上游RTL无法完成三个完整神经网络推理链中的任何一个。一项并行的定理证明行动产生了一个包含52个经机器验证的RTL发现的分类目录，以及一个经过形式化验证的修复补丁系列；对该修复系列的基于工作负载的验证又暴露出四个新确认的缺陷，从而形成了修复闭环。仅基于形式化的37个补丁的中期版本消除了早期障碍——LeNet-5达到12/13个内核，AlexNet达到19/20——但仍无法完成三个推理链中的任何一个；最终的41个补丁设计则完成了全部三个推理链——在381M个周期内运行102个内核——且与黄金参考输出位精确一致，而相同的工作负载套件在原始代码树上会停滞或中止。随后，我们在两个维度上量化了此次修复行动。FPGA可实现性：……（原文摘要在此处截断）

    arXiv:2612.50579v1 Announce Type: cross  Abstract: Can a theorem-proving-led repair campaign turn a broken open-source GPGPU into a working system? On Ventus, an open-source RISC-V SIMT GPGPU, the original upstream RTL completes none of three full neural-network inference chains under our system-level workload suite. A concurrent theorem-proving campaign produced a classiffed catalog of 52 machine-checked RTL ffndings and a formally checked repair series; workload-driven validation of the repaired series exposed four further conffrmed defects, closing the repair loop. The formal-only 37-patch midpoint removes early blockers -- LeNet-5 reaches 12/13 kernels and AlexNet 19/20 -- but still completes none of the three chains; the ffnal 41-patch design completes all three -- 102 kernels over 381M cycles -- bit-exactly against golden reference outputs, where the identical suite stalls or aborts on the original tree. We then quantify the repair campaign on two axes. FPGA implementability: bot
    
[^51]: 枚举树集成模型的最大原因：复杂性与一种任意时刻可用的表格算法

    Enumerating the Maximal Reasons of Tree Ensembles: Complexity and an Anytime Tableau

    [https://arxiv.org/abs/2612.50564](https://arxiv.org/abs/2612.50564)

    该论文研究树集成解释中枚举全部“最大原因”（不可再扩大的充分盒子）这一开放问题，刻画了其计算复杂性——验证列表完备性属于 coNP 而识别单个最大原因是 D^P-完全的——并提出了一种任意时刻可停的表格算法。

    

    树集成模型为什么会对某个输入判定出某个类别？逻辑学的回答是：给出一个该输入所满足、且足以导出该类别的条件。随机森林和提升树都是将数值特征与阈值进行比较，因此最自然的条件是一个“盒子”，即在每一个特征上取一个区间。我们把足以保证决策成立的盒子称为一个“原因”；若该盒子中的任何区间都无法再扩大，则称之为“最大原因”。这正对应文献中基于覆盖度的素蕴含项解释，只是作用于对阈值进行排序的理论之上。一次决策可能存在许多最大原因，它们彼此互不包含。这些原因合在一起构成了完整的答案：仅凭包含关系即可判定输入附近任意一个盒子是否充分；而且任何在扩大过程中不会变差的度量，其最优值总能在这些最大原因中取得。如何枚举全部最大原因是文献中悬而未决的开放问题。我们研究该问题的计算复杂性：一个引理表明，验证一个最大原因列表的完备性属于 coNP，而识别单个最大原因则是 $D^P$-完全的；并给出……（原文摘要至此截断）

    arXiv:2612.50564v1 Announce Type: cross  Abstract: Why does a tree ensemble give this class to this input? Logic answers with a condition that the input satisfies and that suffices for the class. Random forests and boosted trees compare numerical features with thresholds, and the natural condition is a box: an interval for each feature. We call a sufficient box a reason, and a maximal reason if no interval of it can be widened: the coverage-based prime-implicant explanation of the literature, for the theory that orders the thresholds. A decision can have many maximal reasons, none containing another. Together they are the whole answer: they decide by containment whether any box around the input is sufficient, and every measure that widening never worsens has an optimum among them. Enumerating them is an open problem in the literature. We study its complexity: a lemma puts the completeness of a list of maximal reasons in coNP, although recognising one of them is $D^P$-complete, and give
    
[^52]: FlemingBench：我们的AI智能体错过了多少科学发现？

    FlemingBench: How Many Scientific Discoveries Are Our AI Agents Missing?

    [https://arxiv.org/abs/2612.50532](https://arxiv.org/abs/2612.50532)

    提出了FlemingBench基准，用于量化AI智能体在科学任务中超越原始任务的额外发现能力，结果显示八个主流AI智能体的平均“超任务发现”得分仅14.0%，即约86%的潜在科学发现被AI智能体遗漏。

    

    Alexander Fleming因发现青霉素而荣获诺贝尔奖，他的关键在于将注意力从细菌转移到了杀死细菌的霉菌上。我们将这种超越原始任务的发现称为ExDiscovery（超任务发现）。当AI智能体执行科学任务时，它们究竟错过了多少这样的发现？这个问题很难回答，因为我们很少知道在原始任务之外还存在哪些可能的发现。我们提出了FlemingBench，一个面向跨科学领域ExDiscovery的基准测试。每个任务都在一个受控的虚拟环境中进行，在该环境中我们明确知道智能体还可能发现什么。ExDiscovery分数根据智能体的最终答案来评估其在原始任务之外发现了多少内容。仅凭任务指令，八个AI智能体的平均ExDiscovery分数仅为14.0%，相当于86.0%的发现遗漏率。我们还开发了细粒度的指标来研究智能体是如何做出或错过发现的。例如，GPT-6 Astra和GPT-6.3 Astra recompute……（原文摘要在此处截断）

    arXiv:2612.50532v1 Announce Type: new  Abstract: Alexander Fleming won a Nobel Prize for discovering penicillin after shifting his focus from bacteria to the mold that killed them. We call discovery beyond the original task ExDiscovery. How many such discoveries are AI agents missing as they work on scientific tasks? This question is hard to answer because we rarely know what discoveries are possible beyond the original task. We introduce FlemingBench, a benchmark for ExDiscovery across scientific fields. Each task takes place in a controlled virtual environment where we know what else agents can discover. The ExDiscovery score reflects how much agents discover beyond the original task, as judged from their final answers. With task instructions alone, the mean ExDiscovery score across eight AI agents was 14.0%, equivalent to a discovery miss rate of 86.0%. We also develop fine-grained metrics to study how agents make or miss discoveries. For example, GPT-6 Astra and GPT-6.3 Astra recom
    
[^53]: 图兰朵协议：自我更新的推理基准

    The Turandot Protocol for Self-Renewing Reasoning Benchmarks

    [https://arxiv.org/abs/2612.50506](https://arxiv.org/abs/2612.50506)

    提出Turandot自我更新评估协议，让语言模型通过“既出题又解题”的方式持续生成更具挑战性的推理基准，并验证了模型解题能力与其出题难度之间的强相关性。

    

    固定的推理基准会随着语言模型能力的提升而迅速饱和，且已发布的题目可能会进入后续模型的预训练数据中。我们研究了日益强大的模型能否为其“同伴”生成更具挑战性的推理问题。在Turandot——我们提出的语言模型推理评估自我更新协议中，参与者既出题也解题，回归的模型可跨锦标赛关联分数。我们设计了25个推理任务族，涵盖构造、规划、演绎、归纳和溯因，并配有筛选提议问题和评分解答的程序。在三次锦标赛中，我们对44个模型配置在5,235个计分任务上的111,126次尝试进行了评分。在所有三次锦标赛中，解题者的能力与其所出题目的难度呈强相关（Spearman's rho = 0.89 至 0.92）。

    arXiv:2612.50506v1 Announce Type: new  Abstract: Fixed reasoning benchmarks can quickly saturate as language models improve, and published problems may enter the pretraining data of later models. We investigate whether increasingly capable models can generate progressively more challenging reasoning problems for their peers. In Turandot, our self-renewing protocol for evaluating reasoning in language models, participants both write and solve problems, and returning models link scores across tournaments. We designed 25 reasoning task families covering construction, planning, deduction, induction and abduction, with programs that screen proposed problems and grade solutions. Across three tournaments, we graded 111,126 attempts by 44 model configurations on 5,235 scored tasks. Across all three tournaments, solver ability correlated strongly with the difficulty of authored tasks (Spearman's rho = 0.89 to 0.92).
    
[^54]: DuplexBridge：基于轮次式大型多模态模型实现全双工GUI交互

    DuplexBridge: Enabling Full-Duplex GUI Interaction with Turn-Based Large Multimodal Models

    [https://arxiv.org/abs/2612.50494](https://arxiv.org/abs/2612.50494)

    DuplexBridge 在客户端与规划 API 之间引入一个小型微调的原生全双工模型作为交互层，将持续观察与按需规划解耦，使基于轮次式 API 的大型多模态模型也能实现全双工 GUI 交互，并支持在规划过程中实时观察进展和接受用户纠正。

    

    OpenAI 的 Skydive 将桌面视频和语音流式传输到专有的 GPT 规划器，该规划器在发布时需要昂贵的订阅费用。开源助手可以使用更便宜的第三方规划器，但常见的轮次式 API 在生成回复时无法同时接受新的输入。我们提出了 DuplexBridge，这是一种交互层，它在客户端和规划 API 之间放置了一个小型的、经过微调的原生全双工模型。我们将持续观察与按需规划解耦，该模型能够观察任务进展而无需反复询问规划器是否等待，并且可以在规划器工作时接受用户的纠正。我们从可见结果、工具反馈以及对比的指令历史中推导监督信号。我们在 Workday-50 上离线评估了交互控制层，并在 AnyDive 中对 92 个任务（DeepSeek V4.1 Flash）进行了端到端的实时性能评估。在 Workday-50 上，控制器实现了 49/50（98.0%）的交叉编辑撤销率，23/25（9……

    arXiv:2612.50494v1 Announce Type: new  Abstract: OpenAI's Skydive streams desktop video and speech to a proprietary GPT planner that required a costly subscription at launch. Open-source assistants can use cheaper third-party planners, but common turn-based APIs can stream replies without accepting new input during generation. We introduce DuplexBridge, an interaction layer that places a small, fine-tuned native full-duplex model between the client and the planning API. We decouple continuous observation from on-demand planning. The model watches for progress without repeatedly asking the planner whether to wait, and accepts corrections while the planner works. We derive supervision from visible results, tool feedback and contrasting instruction histories. We evaluate the interaction control layer offline on Workday-50 and end-to-end performance live in AnyDive across 92 tasks (DeepSeek V4.1 Flash). On Workday-50, the controller achieves 49/50 (98.0%) crossed edit revocations, 23/25 (9
    
[^55]: 检查临床风险模型中的方向性逆转与不相容的嵌套结果

    Checking Clinical Risk Models for Directional Reversals and Incompatible Nested Outcomes

    [https://arxiv.org/abs/2612.50454](https://arxiv.org/abs/2612.50454)

    该研究提出了两种患者内部一致性检查方法（方向性逆转与不相容的嵌套结果概率），系统评估了七类临床风险模型，发现回归模型和单调约束的梯度提升树产生的逻辑矛盾远少于无约束树模型和表格基础模型。

    

    临床预测系统可能为同一名患者给出的14天死亡率高于6个月死亡率，即使预测风险随病情恶化从不下降。我们在七个模型家族中评估了两种患者内部的检查方法——方向性逆转和不相容的嵌套结果概率——包括：线性逻辑回归、符号约束逻辑回归和样条逻辑回归、无约束和单调梯度提升树，以及两个表格基础模型（TabPFN-3.5和TabICL-v2）。在国际卒中试验中（训练集4,217名患者，1991-1993年；评估集7,490名患者，来自365家医院，1994年至1995年3月），分别拟合了14天死亡、6个月死亡以及6个月死亡或依赖三个结局的模型。较窄结局概率超过较宽结局概率大于1个百分点（pp）的情况：无约束树模型中有82名患者（1.09%），单调树为36名（0.48%），TabPFN-3.5为14名（0.19%），TabICL-v2为20名（0.27%），而回归模型低于0.07%（少于5例）。单调树通过……（摘要原文在此处截断）

    arXiv:2612.50454v1 Announce Type: cross  Abstract: A clinical prediction system can assign higher 14-day than 6-month mortality to the same patient even when predicted risks never fall as severity worsens. We evaluated two within-patient checks -- directional reversals and incompatible nested-outcome probabilities -- across seven model families: linear, sign-constrained and spline logistic regression, unconstrained and monotone gradient-boosted trees, and two tabular foundation models (TabPFN-3.5 and TabICL-v2). In the International Stroke Trial (4,217 training patients, 1991-1993; 7,490 evaluation patients across 365 hospitals, 1994-1995-03), separate models were fitted for 14-day death, 6-month death, and 6-month death or dependency. A narrower outcome exceeded a broader one by >1 percentage point (pp) in 82 patients (1.09%) for unconstrained trees, 36 (0.48%) for monotone trees, 14 (0.19%) for TabPFN-3.5, 20 (0.27%) for TabICL-v2, and <0.07% (<5) for regression. Monotone trees passe
    
[^56]: 材料科学家智能体：用于晶体发现的强化学习

    The Materials Scientist Agent: Reinforcement Learning for Crystal Discovery

    [https://arxiv.org/abs/2612.50434](https://arxiv.org/abs/2612.50434)

    该论文开发了一个基于大语言模型的材料科学家智能体，通过强化学习训练40亿参数模型进行有针对性的晶体搜索，将稳定、独特且新颖结构的发现率相比监督微调提高了近一倍。

    

    发现新的无机晶体可以被视为一个搜索问题，其中评估只能揭示候选材料是否稳定，却无法说明如何改进它。为此，我们开发了一个基于大语言模型的智能体，并训练了一个40亿参数的模型来进行有针对性的材料搜索。我们为模型提供计算工具，让它以Wyckoff（维科夫）表示法提出候选材料，检查其新颖性，并在多轮交互中评估其稳定性和性质。为了防止智能体重复提交同一个好材料，我们将一组尝试一起评分，并在重复结构之间分配信用。我们在来自MP-20的域内成分、来自WBM的域外成分以及带隙目标上进行评估，并使用保留的机器学习原子间势（MLIP）来判定每一个结构。在已知和未知成分上，强化学习将稳定、独特且新颖（S.U.N.）结构的发现率相比监督微调提高了近一倍，所得的40亿参数智能体的表现优于GLM-5.3 Flash，并几乎媲美Gemini（摘要在此处截断）。

    arXiv:2612.50434v1 Announce Type: cross  Abstract: Discovering new inorganic crystals can be seen as a search problem, where the evaluation reveals if a candidate is stable, but not how to improve it. For this purpose, we develop an LLM-based agent and train a 4B model to do targeted materials search. We give the model computational tools, have it propose candidates in a Wyckoff representation, check their novelty, and evaluate their stability and properties over multiple turns. To stop the agent from resubmitting one good material, we score a group of attempts together and split credit between repeated structures. We evaluate on in-domain compositions from MP-20, out-of-domain from WBM, and band-gap targets, judging every structure with held-out MLIPs. Reinforcement learning nearly doubles the rate of stable, unique, and novel (S.U.N.) structures over supervised fine-tuning, on known and unknown compositions, and the resulting 4B agent outperforms GLM-5.3 Flash and nearly matches Gemi
    
[^57]: TARJMAN：阿尔及利亚方言与现代标准阿拉伯语翻译语料库及模型

    TARJMAN: An Algerian Dialect to Modern Standard Arabic Translation Corpus and Models

    [https://arxiv.org/abs/2612.50431](https://arxiv.org/abs/2612.50431)

    该论文构建了一个包含35,287对句子、约90%人工翻译的阿尔及利亚方言（达里贾语）-现代标准阿拉伯语平行语料库TARJMAN，并通过微调AraT5等四个模型实现了方言到标准语的翻译，其中AraT5表现最佳。

    

    阿尔及利亚阿拉伯语（达里贾语）使用广泛，但将其与现代标准阿拉伯语（MSA）联系起来的平行资源十分稀缺，这限制了机器翻译的发展及其使用者获取正式内容的途径。我们提出了TARJMAN，一个包含35,287对达里贾语-现代标准阿拉伯语句子对的平行语料库（含206,670个达里贾语词元和214,617个现代标准阿拉伯语空白分隔词元，句子较短，平均约6个词元）。这些句子对来自众包平台、公开在线文本、现有学术资源以及作者自行翻译的内容；其中约90%为人工翻译。由于达里贾语常以Arabizi（拉丁字母拼写）书写，我们将其转写为阿拉伯文字并对文本进行规范化处理，并在一个5,000句子对的子集上考察了两种规范化步骤的效果。我们在80/10/10的数据划分上微调了四个模型用于达里贾语到现代标准阿拉伯语的翻译：AraT5、Adab、Qwen2-7B-Instruct和Llama-3.2-3B-Instruct。AraT5在测试集上取得了最高分数（BLEU 18.07，ChrF 40.31，Ch……

    arXiv:2612.50431v1 Announce Type: cross  Abstract: Algerian Arabic (Darija) is widely spoken but has few parallel resources linking it to Modern Standard Arabic (MSA), which limits machine translation and access to formal content for its speakers. We present TARJMAN, a parallel corpus of 35,287 Darija-MSA sentence pairs (206,670 Darija and 214,617 MSA whitespace tokens, with short sentences of about six tokens on average). The pairs come from a crowdsourcing platform, public online text, existing academic resources, and translations produced by the authors; about 90% of them are human-translated. Because Darija is often written in Arabizi, we transliterate it into Arabic script and normalize the text, and we examine the effect of two normalization steps on a 5,000-pair subset. We fine-tune four models for Darija-to-MSA translation on an 80/10/10 split: AraT5, Adab, Qwen2-7B-Instruct, and Llama-3.2-3B-Instruct. AraT5 obtains the highest scores on the test set (BLEU 18.07, ChrF 40.31, Ch
    
[^58]: Arena-OM：用于本体匹配评估的智能体测试框架

    Arena-OM: Agent Harness for Ontology Matching Evaluation

    [https://arxiv.org/abs/2612.50420](https://arxiv.org/abs/2612.50420)

    Arena-OM是一个基于大语言模型智能体的本体匹配评估平台，通过函数调用、模型上下文协议（MCP）和技能机制实现自动化、统一的OM系统公平评估。

    

    本体匹配（OM）是实现本体互操作性的关键技术。尽管多年来已开发出许多OM系统，但OM评估已变得至关重要。由于各类OM系统采用不同的编程语言和定制化设置，进行公平比较十分困难。本文提出了Arena-OM，一个用于OM评估的智能体平台。Arena-OM采用面向大语言模型（LLM）的测试框架工程方法，构建了一个用于OM评估的自主LLM智能体。该智能体通过函数调用访问内部数据集和评估标准，通过模型上下文协议（MCP）访问不同类型的OM系统，并利用技能机制来引导评估工作流程。通过重现本体对齐评估倡议（OAEI）2025竞赛的结果，验证了其在自动化、统一化真实应用场景OM评估方面的有效性。

    arXiv:2612.50420v1 Announce Type: new  Abstract: Ontology matching (OM) is a key technique for achieving ontology interoperability. While many OM systems have been developed over the years, OM evaluation has become critical. The variety of OM systems, with different programming languages and customised settings, makes it difficult to conduct fair comparisons. In this paper, we propose Arena-OM, an agentic platform for OM evaluation. Arena-OM adopts harness engineering for large language models (LLMs) and builds an autonomous LLM agent for OM evaluation. The agent uses function calling to access internal datasets and criteria, uses the model context protocol (MCP) to access different types of OM systems, and uses skills to guide the evaluation workflow. Reproducing the results of the Ontology Alignment Evaluation Initiative (OAEI) 2025 campaign demonstrates its effectiveness in automating unified OM evaluation for real-world applications.
    
[^59]: 先适应，后认证：基于知识图谱基础模型在未见图上的阶段解耦选择性预测

    Adapt, Then Certify: Stage-Decoupled Selective Prediction with Knowledge Graph Foundation Models on Unseen Graphs

    [https://arxiv.org/abs/2612.50418](https://arxiv.org/abs/2612.50418)

    该论文提出“先适应后认证”的阶段解耦选择性预测框架，先用预训练目标对未见图进行无标签适应，再用部分标签预算验证模型高置信答案的准确性并拟合排序线性门控，最后通过独立标签校准的保形选择返回错误率有上界的答案子集。

    

    知识图谱基础模型能够在未见过的图上回答链接预测查询，但不会指明哪些答案是正确的。有限样本证书可以返回一个错误率有上界的答案子集。现有的认证选择方法保持模型固定不动，当排名靠前的预测经常出错时，只能认证很少的答案；而在有标签查询上调优模型则会消耗掉本应用于认证的标签。我们提出了一个阶段解耦框架，将无标签适应与认证选择相结合。该方法首先利用模型的预训练目标将其适应到目标图的已知事实上；然后花费部分标签预算来检验适应后模型最有把握的答案是否准确（不准确则弃权），并拟合一个对查询进行排序的线性门控；最后，通过在前序阶段未曾读取过的均匀采样标签上校准的保形选择来决定返回哪些答案。模型和门控可以……（摘要原文在此处截断）

    arXiv:2612.50418v1 Announce Type: cross  Abstract: Knowledge graph foundation models answer link-prediction queries on unseen graphs but do not indicate which answers are correct. A finite-sample certificate returns a subset of answers with a bounded error rate. Existing certified selection methods hold the model fixed, certifying few answers when top-ranked predictions are often wrong, whereas tuning on labeled queries consumes labels needed for certification. We propose \method{}, a stage-decoupled framework combining label-free adaptation with certified selection. \method{} first adapts the model to the target graph's known facts with its pretraining objective. It then spends part of the label budget to check that the adapted model's most confident answers are accurate, abstaining otherwise, and to fit a linear gate that ranks queries. Finally, conformal selection calibrated on uniformly sampled labels unread by earlier stages decides which answers to return. The model and gate can 
    
[^60]: ClawDojo：面向个人智能体的安全、可编程防御测试

    ClawDojo: Safe, Programmable Defense Testing for Personal Agents

    [https://arxiv.org/abs/2612.50412](https://arxiv.org/abs/2612.50412)

    提出了ClawDojo——一个能在未经修改的个人智能体上安全运行真实防御代码的可编程测试平台，它通过标注工具结果来源、分别评分任务完成与攻击成功，系统评估了五种模型上11种防御配置的有效性与效用代价。

    

    个人智能体的工具所处理的每一封邮件、文件、网页和第三方技能都可能携带注入的指令。一次防御测试必须在已部署的智能体内部运行防御机制，防止成功的攻击损害宿主系统，并能够区分“攻击被阻止”和“智能体被阻止”。我们构建了ClawDojo，用于在未经修改的个人智能体上运行真实的防御代码。它为每个工具结果标注其来源，即预置内容、模拟状态、模拟器模型或沙箱中的真实执行。它分别对任务完成和攻击成功进行评分，记录每次攻击的进展程度，并在无攻击场景中衡量每种防御的效用代价。其模拟执行与原生执行在攻击结果和防御决策上的一致程度，与同一模式下两次运行之间的一致程度相当。我们在五个模型上测试了11种防御配置，包括通过智能体进行测试以及不经过智能体的直接测试。对每次工具调用强制执行策略的防御是最有效的防御之一，但其效果差异很大（原文摘要似在此处截断）。

    arXiv:2612.50412v1 Announce Type: cross  Abstract: Every mail, file, web page and third-party skill that a personal agent's tools act on can carry an injected instruction. A defense test must run the defense inside a deployed agent, keep a successful attack from harming the host and tell a stopped attack from a stopped agent. We built ClawDojo to run real defense code on an unmodified personal agent. It labels every tool result with its origin in seeded content, simulated state, a simulator model or real execution in a sandbox. It scores task completion and attack success separately, records how far each attack got and measures each defense's utility cost on attack-free scenarios. Its simulated and native execution agree on attack outcomes and defense decisions about as closely as two runs of one mode. We test 11 defense configurations on five models with the agent and in direct tests without it. Defenses that enforce a policy on each tool call are among the most effective but vary wid
    
[^61]: 更多步骤并无帮助：克服时间序列扩散模型中的采样偏差

    More Steps Do Not Help: Overcoming Sampling Bias in Time-Series Diffusion Models

    [https://arxiv.org/abs/2612.50395](https://arxiv.org/abs/2612.50395)

    该论文发现时间序列扩散模型的采样偏差源于采样状态偏离统计特性已知的加噪训练数据，并提出前向边缘校准（FMC/FMC+）方法，在不需重新训练或额外网络评估的情况下将 Context-FID 显著降低59%至74%。

    

    时间序列扩散模型的快速求解器旨在通过约20次网络评估达到与数百步采样器相当的生成效果。在六个模型系列和十一个数据集上，我们发现最好的快速求解器已经做到了这一点，但在其中四个系列中，无论快速求解器还是长步采样器都无法匹配真实数据的均值和功率谱。其主要原因是采样状态会偏离加噪训练数据，而加噪训练数据的均值和频谱是精确已知的。前向边缘校准无需重新训练，也无需为每个样本增加额外的网络评估，即可将采样状态引导回这些已知值；FMC+ 还能进一步校正最终输出。在20次评估下，在这四个系列中，FMC 相对于全长度确定性采样器将 Context-FID（与真实数据的距离）降低了60%至74%。在110个新训练的模型上，相对于未校准的求解器，FMC+ 将其降低了59%。

    arXiv:2612.50395v1 Announce Type: cross  Abstract: Fast solvers for time-series diffusion models aim to match samplers of hundreds of steps in about 20 network evaluations. Across six model families and eleven data sets, we find that the best fast solver already does, yet in four families both it and the long samplers miss the mean and the power spectrum of real data. The main cause is that the sampling states drift away from the noised training data, whose mean and spectrum are known exactly. Forward-Marginal Calibration (FMC) steers the states back to these values without retraining or extra network evaluations per sample, and FMC+ also corrects the final output. With 20 evaluations, FMC lowers Context-FID, a distance to real data, by 60% to 74% relative to full-length deterministic samplers in the four families. On 110 newly trained models, FMC+ lowers it by 59% relative to the uncalibrated solver.
    
[^62]: 论随机 bandit 凸优化中的隐几何与极小极大遗憾

    On the Hidden Geometry and Minimax Regret in Stochastic Bandit Convex Optimization

    [https://arxiv.org/abs/2612.50388](https://arxiv.org/abs/2612.50388)

    该论文刻画了一类“墙”型随机 bandit 凸优化损失的隐几何，并对任意固定的 ℓ_p 范数确定了精确到常数的极小极大期望遗憾率 d^{1+2/(3·max{p,2})}·√n，揭示了墙的范数选择如何决定遗憾对维度 d 的依赖——例如欧氏墙给出 d^{4/3}·√n 阶，而无穷范数墙的遗憾阶更低。

    

    我们研究每轮仅获得一次观测、且噪声为独立标准高斯噪声的随机 bandit 凸优化问题。我们考察这样一类损失：只有当 d 维输出位于某个关于同维输入的未知线性函数附近时，损失才会显现出二次信号；在该区域之外，学习者观测到的是到其中心的带噪距离（一道“墙”），该距离以 ℓ_p 范数度量。对每一个固定的 p∈[1,∞]，我们在对局开始前向学习者显露的最不利信号尺度下，确定了 n 轮内精确到常数因子的极小极大期望遗憾。在长时域下，其速率为 d^{1+2/(3·max{p,2})}·√n，这是因为估计中心（线性函数）的开销决定了学习者能够承受在离原点多远处测量该信号。我们证明：即使在同一欧氏动作球上、且信号强度与墙的斜率完全相同，采用欧氏距离时遗憾为 d^{4/3}·√n 阶，而采用无穷范数时……（原文摘要在此处截断；按文中给出的速率公式，p=∞ 时对应的遗憾阶为 d·√n）。

    arXiv:2612.50388v1 Announce Type: cross  Abstract: We study stochastic bandit convex optimization with one observation per round and independent standard Gaussian noise. We investigate losses that reveal a quadratic signal only when a $d$-dimensional output lies near an unknown linear function of an input with the same dimension. Outside this region, the learner observes a noisy distance to its center (a $\mathit{wall}$), measured in an $\ell_p$ norm. For every fixed $p\in[1, \infty]$, we determine the minimax expected regret up to constants over $n$ rounds at the worst signal scale revealed to the learner before play. At long horizons, the rate is $d^{1 + 2/(3\max\{p, 2\})}\sqrt{n}$, as the cost of estimating one center determines how far from the origin the learner can afford to measure the signal. We prove that, even on the same Euclidean action ball with identical signal strength and wall slope, the Euclidean distance gives regret of order $d^{4/3}\sqrt{n}$ while the sup norm gives
    
[^63]: PAREX：面向推理模型的无黄金标注、保留答案的提前退出方法

    PAREX: Gold-Free Answer-Preserving Early Exit for Reasoning Models

    [https://arxiv.org/abs/2612.50363](https://arxiv.org/abs/2612.50363)

    PAREX 提出了一种无需黄金标注的推理模型提前退出框架，通过在线训练由精确端点比较和可复用代理标签监督的紧凑轨迹预测器，并结合对数阈值控制器，在保证最终答案不变的前提下有效消除长思维链推理中的冗余计算。

    

    大型推理模型往往在结束漫长的思维链推理之前就已经得出了最终答案，这导致推理服务过程中产生大量冗余计算。现有的免训练提前退出启发式方法依赖于对中间答案置信度或跨步答案一致性设定的固定阈值，其可靠性会随模型和任务的变化而漂移；而基于服务日志的学习则面临部分反馈的不对称性问题，因为提前退出会使未中断的完整轨迹终点无法被观测。我们提出 PAREX，这是一个无需黄金标注的提前退出框架，由单一的“预测分歧”目标驱动，且基础模型权重保持冻结。PAREX 在线训练一个紧凑的轨迹预测器，其监督信号来自已完成轨迹上的精确端点比较，以及通过将较早的试探答案与最终交付的提前退出答案进行对比所获得的可复用代理标签；同时配合一个对数阈值控制器，提供无分布假设的分数调节以及固定阈值的最优性保障。

    arXiv:2612.50363v1 Announce Type: new  Abstract: Large reasoning models often reach their eventual answer well before finishing long chain-of-thought traces, incurring substantial redundant computation during serving. Existing training-free early-exit heuristics rely on fixed thresholds on intermediate-answer confidence or cross-step answer consistency whose reliability drifts across models and tasks, while learning from service logs faces a partial-feedback asymmetry because early exits leave uninterrupted endpoints unobserved. We propose PAREX, a gold-free early-exit framework governed by a single predicted-disagreement target with frozen base-model weights. PAREX trains a compact trajectory predictor online from exact endpoint comparisons on completed traces and reusable proxy labels obtained by comparing earlier trial answers against the delivered early-exit answer, paired with a log-threshold controller offering distribution-free score regulation and fixed-threshold optimality. Ac
    
[^64]: 不可靠通信下无人机团队分层任务规划中的大语言模型推理

    LLM Reasoning within Hierarchical Task Planning for UAV Teams under Unreliable Communication

    [https://arxiv.org/abs/2612.50345](https://arxiv.org/abs/2612.50345)

    该论文提出SPARTAN分散式框架，将大语言模型推理嵌入无人机团队的共享分层任务树规划中，使无人机编队在通信不可靠条件下无需冗长自然语言消息即可实现可靠协同规划。

    

    无人机编队通常在通信不可靠的条件下运行，且存在难以自动融入传统任务规划器的语义信息。现有任务规划器通常假设对任务具有完整认知或通信可靠，而基于大语言模型（LLM）的智能体则规划不稳定，且需要通过冗长的自然语言消息进行协调。我们提出了跨网络团队共享规划与推理框架（SPARTAN），这是一个分散式框架，将大语言模型推理嵌入到每架无人机的分层任务规划之中。在SPARTAN中，所有无人机使用相同的任务树，将任务分解为子任务，每架无人机基于该任务树规划自身行动。大语言模型在起飞前通过操作员的任务简报估计每个任务的需求，从而填补任务树中缺失的信息；在任务执行过程中，其微调版本估计……

    arXiv:2612.50345v1 Announce Type: cross  Abstract: Teams of unmanned aerial vehicles (UAVs) often operate in conditions with unreliable communication and semantic information that is difficult to automatically incorporate into a conventional task planner. Existing task planners typically assume complete knowledge of the mission or reliable communication, whereas agents based on large language models (LLMs) plan unreliably and coordinate through verbose natural-language messages. We propose Shared Planning and Reasoning for Teams Across Networks (SPARTAN), a decentralized framework that places LLM reasoning within the hierarchical task planning of each UAV. In SPARTAN, all UAVs use an identical task tree that decomposes the mission into tasks, and each UAV plans its actions from this tree. The LLM fills in the missing information in the tree by estimating the requirements of each task from the operator's brief before launch, and during the mission execution, its fine-tuned version estim
    
[^65]: 基于街景图像进行iRAP道路属性编码的视觉语言模型基准测试

    Benchmarking vision-language models for coding iRAP road attributes from street imagery

    [https://arxiv.org/abs/2612.50339](https://arxiv.org/abs/2612.50339)

    本文提出了一种以基线调整技能分数为核心的不平衡感知评估协议，并证明本地微调的开源视觉语言模型在从街景图像自动化编码iRAP道路安全属性方面比监督式视觉模型更准确且跨区域迁移能力更强。

    

    在国际道路评估计划（iRAP）中，主动式道路安全评估需要对每100米路段的基础设施进行编码，但基于街景图像的人工编码速度慢、成本高且难以规模化。同时，严重的类别不平衡问题使得自动编码器在平均表现上得分较高，却容易遗漏罕见但危险的道路配置。本研究测试了本地微调的开源视觉语言模型（VLM）是否比监督式视觉模型更准确地自动化执行规定的iRAP编码，并在跨区域间具有更好的迁移能力，同时提出了一个以基线调整技能分数为核心的、具备不平衡感知能力的评估协议。研究者在单视图和三视图的维多利亚州街景全景图上微调了三个开源VLM（Qwen3.5 0.8B、Qwen3-VL 2B和Gemma 4 E2B），根据文本编码定义预测36个评分的iRAP属性，并在相同的道路上将其与三个监督式卷积网络和多数类基线进行基准对比。

    arXiv:2612.50339v1 Announce Type: cross  Abstract: Proactive road safety assessments under the International Road Assessment Programme (iRAP) code infrastructure on every 100-m segment, but manual coding from street imagery is slow, costly and hard to scale. Severe class imbalance also lets automated coders score well on average while missing rare, hazardous configurations. We test whether locally fine-tuned open vision-language models (VLMs) automate prescribed iRAP coding more accurately and transfer better across regions than supervised vision models, and propose an imbalance-aware evaluation protocol centred on a baseline-adjusted skill score. We fine-tune three open VLMs (Qwen3.5 0.8B, Qwen3-VL 2B and Gemma 4 E2B) on single- and three-view Victorian street panoramas to predict 36 scored iRAP attributes from textual code definitions, benchmarking them against three supervised convolutional networks and a majority-class baseline on identical roads. On a held-out Victorian region, si
    
[^66]: 本体世界模型

    Ontology World Models

    [https://arxiv.org/abs/2612.50332](https://arxiv.org/abs/2612.50332)

    本文提出本体世界模型（OWM）框架，将本体从数据与知识的语义层重新定位为智能体可访问世界的显式模型，并通过世界词汇、世界语法和世界语义三个互补层次显式刻画实体、可行动作、约束与含义，以提升 LLM 智能体在外部环境中的可靠性。

    

    大型语言模型（LLM）智能体在推理、工具使用和多步骤任务执行方面的能力日益增强，但它们在外部环境中的可靠性仍然受限，原因在于缺乏对其所处世界的显式、统一的表示。现有方法通过提示词、工具描述、检索、协议和经验来暴露环境信息，使得智能体可访问世界的全局结构、操作约束和边界在很大程度上仍处于隐式状态。我们提出了本体世界模型，这是一个将本体从面向数据和知识的语义层重新定位为智能体可访问世界的显式模型的框架。OWM 将世界知识组织为三个互补的层次：世界词汇、世界语法和世界语义，分别描述现有的实体和资源、被允许的动作和状态转换，以及约束和支配其使用的规则与含义。具体而言……（摘要在此处截断）

    arXiv:2612.50332v1 Announce Type: new  Abstract: Large language model (LLM) agents are increasingly capable of reasoning, tool use, and multi-step task execution, yet their reliability in external environments remains limited by the lack of an explicit, unified representation of the world in which they operate. Existing approaches expose environmental information through prompts, tool descriptions, retrieval, protocols, and experience, leaving the global structure, operational constraints, and boundaries of the agent-accessible world largely implicit.   We introduce Ontology World Models (OWMs), a framework that repositions ontology from a semantic layer for data and knowledge to an explicit model of the agent-accessible world. An OWM organizes world knowledge into three complementary layers: World Vocabulary, World Grammar, and World Semantics, describing existing entities and resources, permitted actions and transitions, and the constraints and meanings governing their use. In partic
    
[^67]: AI 共同教育者：机器学习高等教育中的验证框架与指南

    The AI Co-Educator: A Framework and Guide for Verification in Machine Learning Higher Education

    [https://arxiv.org/abs/2612.50306](https://arxiv.org/abs/2612.50306)

    该论文提出“AI 共同教育者”框架，通过将学期工作流程与验证契约相结合，训练学生验证机器学习结果（如检测数据泄漏）的能力，并借助对闭源和开放权重模型的压力测试，帮助教师在作业发布前完善作业规范和评分标准。

    

    即使数据泄漏导致机器学习笔记本对新数据的性能估计失效，该笔记本仍可能无错误地运行。随着生成式人工智能（AI）使笔记本的生成变得更加容易，教师需要教授并评估学生如何验证结果。AI 共同教育者将一个学期的工作流程与验证契约相结合。学生需要明确任务、手工预测结果、测试反例、解释输出结果，并记录验证过程以便他人重复。通过公开数据的试运行以及对闭源和开放权重模型的合成压力测试，展示了发布前的测试流程。数据泄漏探测程序检测到的变化很少，且更经常处于不可用状态，通常是因为解决方案未返回移位测试的输出。当提示词中明确列出被评分的检查项时，闭源模型得分更高。大多数开放权重模型的运行没有返回可用输出。教师可以使用这些检查项在发布前完善作业规范和评分标准。

    arXiv:2612.50306v1 Announce Type: cross  Abstract: A machine learning notebook can run without error even when data leakage invalidates its performance estimate on new data. As generative artificial intelligence (AI) makes notebooks easier to produce, instructors need to teach and assess how students verify results. The AI Co-Educator pairs a semester workflow with a Verification Contract. Students specify the task, predict a result by hand, test a counterexample, explain the outcome, and document the check so others can repeat it. A public-data dry run and a synthetic stress test of closed and open-weight models illustrate pre-release testing. The leakage probe detected few changes and was more often unavailable, usually because the solution returned no shifted-test output. Closed models scored higher when the prompt named the scored checks. Most open-weight runs returned no usable output. Instructors can use these checks to refine assignment specifications and rubrics before release.
    
[^68]: AgentBridge：云边智能体系统中的高效状态同步

    AgentBridge: Efficient State Synchronization in Cloud-Edge Agent Systems

    [https://arxiv.org/abs/2612.50305](https://arxiv.org/abs/2612.50305)

    AgentBridge通过动态决定云边智能体之间同步什么信息、何时同步，将状态表示与事件驱动的执行控制相结合，实现知情的任务委派和及时干预，使任务成功率最高提升22.8%、平均完成时间最高缩短50.8%。

    

    云边智能体系统依赖信息交换来协调任务执行。然而，现有方法往往无法在智能体做决策时为其提供所需的信息，导致任务委派低效和干预延迟。本文提出了AgentBridge，这是一个状态同步层，能够动态决定在云端与边缘智能体之间同步哪些信息以及何时进行同步。通过将状态表示与事件驱动的执行控制相集成，AgentBridge实现了知情的任务委派以及执行过程中的及时干预。我们在两种执行模式下的60个任务上进行的评估表明，与现有基线相比，AgentBridge将任务成功率提升了最高22.8%，并将平均任务完成时间缩短了最高50.8%。

    arXiv:2612.50305v1 Announce Type: cross  Abstract: Cloud-edge agent systems rely on information exchange to coordinate task execution. However, existing approaches often fail to provide agents with the information they need when making decisions, leading to ineffective task delegation and delayed intervention. In this paper, we propose AgentBridge, a state synchronization layer that dynamically determines what information to synchronize between cloud and edge agents and when to synchronize it. By integrating state representation with event-driven execution control, AgentBridge enables informed task delegation and timely intervention during execution. Our evaluation on 60 tasks across two execution modes demonstrates that AgentBridge improves task success rates by up to 22.8% and reduces average task completion time by up to 50.8% compared with existing baselines
    
[^69]: EchoAlign：从局部到整体学习个性化风格

    EchoAlign: Learning Personalized Style from Parts to Whole

    [https://arxiv.org/abs/2612.50284](https://arxiv.org/abs/2612.50284)

    EchoAlign 提出了一种两阶段偏好学习方法，在冻结语言模型主干的前提下，将个性化风格偏好逐步编码为紧凑的软提示，实现了从单个风格属性到完整风格偏好的高效适配与复用。

    

    arXiv:2612.50284v1 公告类型：cross。摘要：用户对回复的表达方式各有偏好，包括其对风格属性（如正式度和简洁度）的期望程度。要在生产环境中支持多样化的风格偏好，需要能够从有限的偏好数据中进行适配，并在共享模型之外使用紧凑的个性化参数。我们提出了 EchoAlign，这是一类两阶段偏好学习方法，在保持语言模型主干冻结的同时，逐步将个性化风格指导编码到紧凑的软提示中。第一阶段使用属性级偏好对来训练专用的提示片段，为每个片段提供聚焦的学习目标。第二阶段使用整体风格偏好对来调整这些片段的组合方式，使它们共同按照用户的完整风格偏好来引导生成。每个完整风格偏好都有一个单独学习的提示，其 256 个 token 嵌入可以预先计算，以便跨场景复用……

    arXiv:2612.50284v1 Announce Type: cross  Abstract: Users differ in how they prefer responses to be expressed, including their desired levels of style attributes such as formality and concision. Supporting diverse style preferences in production calls for adaptation from limited preference data and compact personalization parameters alongside a shared model. We introduce EchoAlign, a family of two-stage preference-learning methods that progressively encode personalized style guidance into a compact soft prompt while keeping the language-model backbone frozen. The first stage uses attribute-level preference pairs to train dedicated prompt segments, giving each segment a focused learning objective. The second stage uses overall-style preference pairs to adapt their combination so that they jointly guide generation according to the user's complete style preference. Each complete style preference has a separately learned prompt whose 256 token embeddings can be precomputed for reuse across 
    
[^70]: Procedo：从成功运行中学习过程参考以评估计算机操作智能体

    Procedo: Learning Process References from Passing Runs to Evaluate Computer-Use Agents

    [https://arxiv.org/abs/2612.50281](https://arxiv.org/abs/2612.50281)

    Procedo 提出了一种无需手写检查点的评估框架，通过从多个成功轨迹中自动学习参考状态机和里程碑，从路径经济性、路径贴合度和里程碑进展等角度评估计算机操作智能体达成目标的过程质量，而不仅仅判断任务成败。

    

    计算机操作智能体和网络智能体通过点击、滚动、按键等原生输入事件在桌面或浏览器的用户界面上进行操作。对它们的评估几乎完全依赖于任务是否成功，即通过一个针对环境最终状态的手写谓词，或一个读取智能体轨迹的大语言模型评判者来判定。由此产生的“通过或失败”的二元结果掩盖了两个成功智能体或两个失败智能体之间在行为上的差异；在长时程任务中，这种评估方式也会失效，因为随着步数预算的增加，会有越来越多的智能体打成平手。Procedo 是一个评估框架，它不仅评估智能体是否达成目标，还评估智能体是如何达成目标的。对于一个任务的三个或更多成功轨迹，它无需手写检查点即可自动学习出一个参考状态机以及每条成功运行轨迹都会经过的里程碑。基于该参考，它可以对成功的运行进行打分：达成目标的经济性如何、与参考路径的贴合程度如何，以及失败的运行在里程碑上的进展有多远。

    arXiv:2612.50281v1 Announce Type: cross  Abstract: Computer-use and web agents act on the user interface of a desktop or a browser through clicks, scrolls, keystrokes, and other native input events. They are evaluated almost entirely by task success through a hand-written predicate over the final state of the environment or an LLM judge that reads the agent's trace. The resulting pass-or-fail bit hides how two passing agents or two failing agents differ in behavior. It also fades on long-running tasks because more agents tie as the step budget grows. Procedo is an evaluation framework that scores how an agent reaches the goal and not only whether it does. From three or more passing traces of a task it learns a reference state machine and the milestones that every passing run visits, without hand-written checkpoints. Against this reference it scores how economically a passing run reaches the goal, how closely it follows the routes of the reference, and how far along the milestones a fai
    
[^71]: Safety × Security（功能安全 × 网络安全）：AgentS²Range——用于评估基于智能体系统上长时程网络攻击的基准

    Safety $\times$ Security: AgentS$^2$Range for Evaluating Long-Horizon Cyber Attacks on Agent-based Systems

    [https://arxiv.org/abs/2612.50228](https://arxiv.org/abs/2612.50228)

    AgentS²Range 是首个通过信息、控制、权限和状态依赖关系建模智能体安全失效与软件漏洞交互的基准，包含覆盖七个业务领域的 15 个多主机网络靶场和 33 个任务，用于评估针对基于智能体系统的长时程自主网络攻击。

    

    将 AI 智能体集成到信息系统中会引入新的攻击面，使智能体的安全失效与软件漏洞可能在系统组件之间相互交织。现有基准大多将这些风险孤立地评估，对它们在端到端业务工作流中的交互作用缺乏研究。我们提出了 AgentS²Range，这是一个用于评估针对基于智能体系统的长时程自主网络攻击的基准。我们通过智能体与软件组件之间的信息、控制、权限和状态依赖关系来建模 Safety × Security 交互。在该模型的指导下，我们构建了网络靶场，其中包含经过验证的参考攻击路径，将业务工作流中的智能体安全失效与软件漏洞联系起来。该基准包含分布在 15 个多主机网络靶场中的 33 个任务，覆盖七个业务领域，并对攻击进展和结果进行细粒度验证。我们评估了五个大型语言模型（智能体）（原文摘要在此处截断）。

    arXiv:2612.50228v1 Announce Type: cross  Abstract: The integration of AI agents into information systems introduces attack surfaces where agent safety failures and software vulnerabilities can interact across system components. Existing benchmarks largely evaluate these risks in isolation, leaving their interactions in end-to-end business workflows underexplored. We introduce AgentS$^2$Range, a benchmark for evaluating long-horizon autonomous cyberattacks on agent-based systems. We model Safety $\times$ Security interactions through information, control, privilege, and state dependencies between agents and software components. Guided by this model, we construct cyber ranges with validated reference attack paths that link agent safety failures and software vulnerabilities within business workflows. The benchmark comprises 33 tasks across 15 multi-host cyber ranges spanning seven business domains, with fine-grained verification of attack progress and outcomes. We evaluate five large lang
    
[^72]: 当记忆产生误导时：学习任务条件化的适用性以实现可靠的对话记忆

    When Memory Misleads: Learning Task-Conditioned Applicability for Reliable Conversational Memory

    [https://arxiv.org/abs/2612.50226](https://arxiv.org/abs/2612.50226)

    提出任务条件适用性学习（TCAL），在去污染合成反事实数据上训练中间层分类分支，判定对话记忆的七种语用角色，从而过滤并标记因所有权、参与或修订变化而不再适用的记忆，弥补单纯语义相关性判断的不足。

    

    长期对话助手需要跨会话检索历史对话轮次，但当记忆的所有权、参与关系或修订情况发生变化时，语义相关性并不能决定一条记忆是否适用以及如何适用。基于重叠度的剪枝方法会让不适用的轮次通过，而基于大语言模型的过滤器则会过度删减历史或引入高延迟。通过对四种架构下的十个模型进行探测，我们发现了“深层适用性崩溃”现象：尽管重排序器的深层专门用于相关性排序，但相对于中间层，最终层丧失了角色可分性。我们提出任务条件适用性学习（TCAL），该方法在经过去污染处理的合成反事实样本上训练一个中间层分支，对七种语用角色进行分类，同时保持被冻结的排序功能。TCAL 对留存下来的记忆进行过滤并选择性地打上标签，并调用共享主干的验证器来处理偏好撤回。在四个公开基准和两个大语言模型上的 9,076 个官方任务中，TCAL 将 Qwen3.5-27B Bench（原文摘要在此处截断）

    arXiv:2612.50226v1 Announce Type: cross  Abstract: Long-term dialogue assistants retrieve past turns across sessions, but semantic relevance does not determine whether or how a memory applies when ownership, participation, or revisions shift. Overlap-based pruners pass inapplicable turns, whereas LLM filters over-prune history or add high latency. Probing ten models across four architectures uncovers Late-Layer Applicability Collapse: although late reranker layers specialize for relevance ranking, final layers lose role separability relative to intermediate layers. We propose Task-Conditioned Applicability Learning (TCAL), which trains an intermediate-layer branch on decontaminated synthetic counterfactuals to classify seven pragmatic roles while preserving the frozen ranking. TCAL filters and selectively tags surviving memories and invokes a shared-trunk verifier for preference retractions. Across 9,076 official tasks on four public benchmarks and two LLMs, TCAL cuts Qwen3.5-27B Bench
    
[^73]: μAP：无限宽度极限下基于标准注意力的特征学习

    $\mu$AP: Feature Learning with Standard Attention in the Infinite-Width Limit

    [https://arxiv.org/abs/2612.50218](https://arxiv.org/abs/2612.50218)

    该论文提出广义最大特征学习原理（μAP），突破了μP中1/n注意力缩放的限制，使得Transformer在无限宽度极限下也能采用标准的1/√n注意力缩放实现有效的特征学习。

    

    摘要：最大更新参数化（μP）使得超参数能够从小型神经网络迁移到更宽的神经网络（Yang & Hu, 2021; Yang et al., 2021）。它根据宽度对初始权重和学习率进行缩放，以控制信号在初始化时以及训练过程中的传播。然而，在Transformer中，原始的μP公式使用注意力乘子1/n——即 q^T k / n，其中 n 是头维度——而非标准乘子1/√n（Vaswani et al., 2017），以保持注意力logits有界。对于通过SGD训练的单层注意力，我们证明了用于推导μP的准则唯一地选择了1/n；而在相同的稳定性准则下，1/√n缩放会导致输入表示的变化随 n 的增长而消失。为了将μP扩展到1/n缩放之外，我们提出了广义最大特征学习原理（generalized μ-Principle），它放宽了对……的要求（原文摘要在此处截断）。

    arXiv:2612.50218v1 Announce Type: cross  Abstract: The maximal update parametrization ($\mu$P) enables hyperparameter transfer from smaller to wider neural networks (Yang & Hu, 2021; Yang et al., 2021). It scales initial weights and learning rates with width to control signal propagation both at initialization and during training. In Transformers, however, the original $\mu$P formulation uses the attention multiplier $1/n$---i.e., $q^{\mathsf{T}}k/n$, where $n$ is the head dimension---rather than the standard multiplier $1/\sqrt{n}$ (Vaswani et al., 2017) to keep attention logits bounded. For single-layer attention trained by SGD, we show that the criteria used to derive $\mu$P uniquely select $1/n$, whereas under the same stability criterion, $1/\sqrt{n}$ scaling forces changes in the input representation to vanish as $n$ grows. To extend $\mu$P beyond $1/n$ scaling, we propose the generalized Maximal Feature Learning Principle (generalized $\mu$-Principle), which relaxes the requirem
    
[^74]: 用于评估文本生成模型的E-CONAN框架

    E-CONAN Framework for Evaluating Textual Generative Models

    [https://arxiv.org/abs/2612.50213](https://arxiv.org/abs/2612.50213)

    该研究将最初面向文本简化的E-CONAN语义评估框架扩展至更广泛的生成式语言任务和多语言场景，通过基于大语言模型的文本蕴含判断来评估生成文本的语义一致性，并提供逻辑语义准确性与软逻辑语义准确性两个互补的评估指标。

    

    评估大型语言模型（LLM）仍然是一项重大挑战，因为传统的词汇级评估指标往往无法捕捉生成文本中的语义等价性和语言变化形式，而人工评估则成本高昂、主观性强且难以规模化。基于我们之前提出的E-CONAN——一个最初为文本简化任务开发的语义评估框架，本研究将该框架扩展到更广泛的生成式语言任务，并探究其在不同语言中的适用性。E-CONAN利用基于大型语言模型的文本蕴含（TE）技术来评估生成输出与其对应参考文本之间的语义一致性。基于这一方法，该框架提供了两个互补的评估指标：逻辑语义准确性（Logical Semantic Accuracy），这是一种二元指标，专为在生产环境中评估生成输出的语义质量而设计；以及软逻（摘要在此处截断）

    arXiv:2612.50213v1 Announce Type: cross  Abstract: Evaluating large language models (LLMs) remains a significant challenge, as conventional lexical evaluation metrics often fail to capture semantic equivalence and linguistic variations in generated text, while human evaluation remains costly, subjective, and difficult to scale. Building on our previous work introducing E-CONAN, a semantic evaluation framework initially developed for text simplification, this study extends the framework to a broader range of generative language tasks and investigates its applicability across different languages. E-CONAN leverages Large Language Models for Textual Entailment (TE) to assess semantic consistency between generated outputs and their corresponding reference texts. Based on this approach, the framework provides two complementary evaluation metrics: Logical Semantic Accuracy, a binary metric designed for assessing the semantic quality of generated outputs in production environments, and Soft Lo
    
[^75]: 面向真实世界多人扑克的超人类人工智能

    Superhuman AI for real-world multiplayer poker

    [https://arxiv.org/abs/2612.50198](https://arxiv.org/abs/2612.50198)

    AlphaBelief是首个在筹码和规则可变的真实多人扑克环境中击败世界顶尖职业选手的AI，仅通过单个服务器上的自我对弈训练、不依赖任何人类数据，即可实时做出超人类水平的决策。

    

    扑克是一款流行的游戏，也是长期用于不完全信息游戏的人工智能基准测试。早期的系统仅在固定的筹码和规则设置下击败了多人扑克的顶尖职业选手，而真实的牌桌上筹码和规则都会变化。我们提出了AlphaBelief，这是第一个人工在筹码和规则可变的多人扑克中击败顶尖职业选手的人工智能。AlphaBelief使用单个模型，仅通过在单个服务器上的自我对弈进行训练，不使用任何人类游戏数据，并在牌桌上实时计算每一个决策。在涵盖三种规则变体、每手牌重新抽取筹码的超过12,000手牌对局中，两位世界排名前100的职业选手各自面对五个AlphaBelief副本，合计每手牌估计损失97±38毫大盲注。因此，一个结合实时搜索的单一自我对弈模型，即可在变化的多人扑克牌桌上实现超人类的游戏水平。

    arXiv:2612.50198v1 Announce Type: new  Abstract: Poker is a popular game and a long-standing artificial intelligence benchmark for imperfect-information games. Earlier systems defeated top professionals at multiplayer poker only at a fixed setting of stacks and rules, whereas real tables vary in both. We introduce AlphaBelief, the first artificial intelligence to beat top professionals at multiplayer poker with varying stacks and rules. AlphaBelief uses one model trained solely by self-play on one server without human game data, computing every decision in real time at the table. Over 12,000 hands across three rule variants with stacks redrawn every hand, two top-100 professionals each faced five AlphaBelief copies and together lost an estimated $97 \pm 38$ milli-big-blinds per hand. A single self-play model with real-time search thus supports superhuman play across changing multiplayer poker tables. Website: https://www.alphabelief.com; Code: https://github.com/lbn187/AlphaBelief.
    
[^76]: SecondLook：视觉语言模型生成的放射学报告的事后自验证

    SecondLook: Post-Hoc Self-Verification of Radiology Reports Generated by Vision-Language Models

    [https://arxiv.org/abs/2612.50182](https://arxiv.org/abs/2612.50182)

    该论文提出SecondLook事后自验证方法，在报告生成后利用同一模型的三种信号（该发现类型的历史表现、全新上下文的是/否复核、写作不确定性）对每个阳性发现进行验证，在不损失召回率的情况下显著降低大型视觉语言模型生成放射学报告中的无支持发现率。

    

    大型视觉语言模型（LVLM）经常报告参考报告中不支持的发现。解码方法通过在生成过程中对比真实图像与扰动图像来应对这一问题，但我们发现这种对比在命名发现的词语处接近随机水平（AUROC 0.53），而在其前面的限定词（如“轻度”）处更强（0.66）。因此，我们提出SecondLook，它在生成之后利用同一模型的三个信号对每个 affirmed（阳性陈述）的发现进行验证：模型在该发现类型上的过往记录、一次全新上下文的是/否复核，以及其写作不确定性，并在约1,000份标注报告上进行组合。在所有发现上测量时，它将MedGemma在IU-Xray上的无支持发现率从51.9%降至43.4%，在五个解码器的基础上额外降低5.5-8.5个百分点，召回率损失最多0.6个百分点；在CheXpert Plus上，五个解码器中有四个取得显著降低（0.9-1.5个百分点）。这一收益的大部分来自针对模型经常出错的那类发现（原文在此处截断）。

    arXiv:2612.50182v1 Announce Type: new  Abstract: Large vision-language models (LVLMs) often report findings unsupported by the reference report. Decoding methods counter this by contrasting the real and a perturbed image during generation, but we find this contrast is at chance at the word naming the finding (AUROC 0.53) and stronger at preceding qualifiers such as "mild" (0.66). Therefore, we propose SecondLook, which verifies each affirmed finding after generation using three signals from the same model: its track record on that finding type, a fresh-context yes/no re-check, and its writing uncertainty, combined on about 1,000 labelled reports. Measured over all findings, it lowers MedGemma's unsupported-finding rate on IU-Xray from 51.9% to 43.4%, by 5.5-8.5 points on top of five decoders, at a recall cost of at most 0.6 points; on CheXpert Plus, reductions are significant on four of five decoders (0.9-1.5 points). Most of this gain comes from targeting finding types the model often
    
[^77]: EvoCost：通过工具框架自我进化实现高性价比的智能体

    EvoCost: Cost-Effective Agents via Harness Self-Evolution

    [https://arxiv.org/abs/2612.50163](https://arxiv.org/abs/2612.50163)

    EvoCost框架让智能体工具框架从执行经验中自我进化，自动识别并消除可跳过、折叠、批量化或重定向的不必要交互，在满足任务性能要求的同时显著降低LLM智能体的推理成本。

    

    LLM智能体在需要长交互轨迹的复杂任务上会产生巨大的推理成本。现有的节省成本方法主要是压缩累积的历史记录或控制执行停止，但并未改变产生不必要交互的行为。我们提出了EvoCost，这是一个实现高性价比的工具框架自我进化框架，它从执行经验中学习，在保持任务性能的同时减少未来执行中的不必要交互。EvoCost首先通过重构执行依赖关系并将其与执行结果相结合，进行节省成本机会的发现，以识别可以安全跳过、折叠、批量处理或重定向的交互。然后，它执行经过验证的工具框架进化，将这些机会转化为可重用的工具框架编辑，并保留在满足阶段相关任务性能要求的同时降低推理成本的更新。在四个基准测试上（原文摘要在此处截断）。

    arXiv:2612.50163v1 Announce Type: cross  Abstract: LLM agents can incur substantial inference cost on complex tasks that require long interaction trajectories. Existing cost-saving methods mainly compress accumulated history or control execution stopping, but do not change the behavior that generates unnecessary interactions. We introduce EvoCost, a framework for cost-effective harness self-evolution that learns from execution experience to reduce unnecessary interactions in future executions while preserving task performance. EvoCost first performs cost-saving opportunity discovery by reconstructing execution dependencies and combining them with execution outcomes to identify interactions that can be safely skipped, collapsed, batched, or redirected. It then performs validated harness evolution, translating these opportunities into reusable harness edits and retaining updates that reduce inference cost while meeting stage-dependent task-performance requirements. Across four benchmarks
    
[^78]: X-CEED：基于可解释CAM的熵框架，用于联合估计与检测

    X-CEED: eXplainable CAM-based Entropy framework for joint Estimation and Detection

    [https://arxiv.org/abs/2612.50161](https://arxiv.org/abs/2612.50161)

    该论文提出X-CEED——一个融合香农熵与CAM的可解释AI框架，可抑制低信息量特征、揭示深度学习JCESD对导频符号的依赖机制，并据此指导模型架构的高效压缩优化。

    

    深度学习（DL）已成为无线接收机领域一种颇具前景的范式，能够实现联合信道估计与信号检测（JCESD），其性能优于传统方法。然而，深度学习的黑盒特性和高计算复杂度阻碍了透明性、可靠性和实际部署。为弥合这一差距，我们提出了X-CEED，一个基于熵-CAM的可解释人工智能（XAI）框架。通过融合香农熵度量，X-CEED能够有效抑制含噪且信息量低的输入、卷积核和层，同时分离出关键的决策特征。结果表明，基于深度学习的JCESD可靠地利用导频符号从数据符号中提取高层表示，以进行对数似然比（LLR）估计。此外，这些解释性结果还指导了XAI辅助的结构优化过程，从而高效压缩所采用的模型架构。实验结果表明……

    arXiv:2612.50161v1 Announce Type: cross  Abstract: Deep Learning (DL) has emerged as a promising paradigm for wireless receivers, enabling Joint Channel Estimation and Signal Detection (JCESD) with superior performance over conventional methods. However, their black-box nature and high computational complexity hinder transparency, reliability, and practical deployment. To bridge this gap, we introduce X-CEED, an Entropy-CAM-based explainable artificial intelligence (XAI) framework. By integrating Shannon entropy measure, X-CEED effectively suppresses noisy and low-informative inputs, kernels, and layers while isolating critical decision-making features. The results reveal that DL-based JCESD reliably leverages pilot symbols to extract high-level representations from data symbols for Log-Likelihood Ratio (LLR) estimation. Furthermore, these explanations guide an XAI-assisted structural optimization process to efficiently compress the employed architecture. Experimental results demonstra
    
[^79]: GROVE：引导多样化探索以实现自主科学问题求解

    GROVE: Guiding Diverse Exploration for Autonomous Scientific Problem Solving

    [https://arxiv.org/abs/2612.50156](https://arxiv.org/abs/2612.50156)

    GROVE是一个三阶段自主研究框架，通过正交维度的初始探索空间构建、反馈驱动的候选筛选和协作智能体优化，解决了现有自主研究系统探索不足和过早收敛的问题。

    

    自主研究智能体通过迭代探索来求解复杂的科学任务，以识别有效的任务特定优化策略。然而，尽管现有系统通过树扩展或并行执行等编排机制来组织研究流程，但由于初始覆盖范围有限以及过早收敛到相似的解决方案，它们在实践中仍然存在探索不足的问题。为此，我们提出了GROVE，这是一个三阶段的自主框架，能够拓宽初始方向覆盖范围，并持续保持多样化的探索以实现深度优化。具体而言，GROVE首先在正交维度上进行独占采样以构建探索空间，然后在同步步骤中通过反馈驱动的补充机制逐步筛选候选方案，最后通过协作智能体对选定的最终候选方案进行精炼优化。实验表明，GROVE在18项任务中的多数表现上优于基于相同骨干的自主研究框架。

    arXiv:2612.50156v1 Announce Type: new  Abstract: Autonomous research agents solve complex scientific tasks through iterative exploration to identify effective task-specific optimization strategies. However, despite structuring the research process via orchestration mechanisms such as tree expansion or parallel execution, existing systems still under-explore in practice due to limited initial coverage and premature convergence toward similar solutions. Consequently, we propose GROVE, a three-stage autonomous framework that broadens initial direction coverage and sustains diverse exploration toward deep optimization. Specifically, GROVE first performs exclusive sampling across orthogonal dimensions to construct an exploration space, then progressively screens candidates in synchronized steps with feedback-driven replenishment, and finally refines selected finalists through collaborating agents. Experiments show that GROVE outperforms same-backbone autonomous research frameworks on 18 of 
    
[^80]: ReThink：面向自主研究的层次化循环思维框架

    ReThink: Hierarchical Recurrent Thinking for Autonomous Research

    [https://arxiv.org/abs/2612.50127](https://arxiv.org/abs/2612.50127)

    ReThink提出了一个层次化循环思维框架，通过“方向-问题-假设-机制-技术”五个抽象层的结构化研究轨迹以及兼具前向推理与反向归因能力的循环思维单元，解决了AI4AI系统中想法生成非结构化和奖励归因不足的难题，推动自主研究从局部优化迈向根本性方法论创新。

    

    面向AI的人工智能（AI4AI）系统日益实现模型开发和研究决策的自动化，但大多仍局限于局部优化，而非根本性的方法论创新。我们将这一局限性归因于两个关键挑战：一是非结构化的想法生成，它阻碍智能体系统地继承和重组先前的研究洞见；二是不足的奖励归因，使得难以识别和改进对实验结果起决定作用的研究决策。为应对这些挑战，我们提出了ReThink，一个面向自主研究的层次化循环思维框架，它将研究决策组织成跨越五个抽象层次（方向、问题、假设、机制、技术）的结构化轨迹。受循环神经网络的启发，ReThink将每个层次实例化为一个循环思维单元（RTU），该单元具备前向推理和反向归因能力。（注：摘要原文在结尾处被截断）

    arXiv:2612.50127v1 Announce Type: cross  Abstract: AI-for-AI (AI4AI) systems increasingly automate model development and research decisions, yet remain largely confined to local optimization rather than fundamental methodological innovation. We attribute this limitation to two key challenges: unstructured idea generation, which hinders agents from systematically inheriting and recombining prior research insights, and inadequate reward attribution, which makes it difficult to identify and refine the decisions responsible for experimental outcomes. To address these challenges, we introduce ReThink, a hierarchical recurrent thinking framework for autonomous research that organizes research decisions into structured trajectories spanning five levels of abstraction: Direction, Question, Hypothesis, Mechanism, and Technique. Inspired by recurrent neural networks, ReThink instantiates each level as a Recurrent Thinking Unit (RTU) equipped with forward reasoning and backward attribution. To ba
    
[^81]: FD-ToolBench：面向实时工具调用与异步结果传递的全双工语音智能体基准测试

    FD-ToolBench: Benchmarking Full-Duplex Voice Agents Across Live Tool Calling and Asynchronous Result Delivery

    [https://arxiv.org/abs/2612.50110](https://arxiv.org/abs/2612.50110)

    提出了FD-ToolBench统一基准，通过1,420个实时对话场景首次对全双工语音智能体在实时工具调用和异步结果传递全生命周期中的七项核心决策进行联合评估，揭示了现有智能体在两个阶段间的显著能力差距及不同架构的独特失败模式。

    

    语音模型的最新进展使全双工语音智能体能够在持续对话中使用外部工具。随着对话的进行，智能体必须在工具调用和结果传递的整个生命周期中做出实时决策。然而，现有的基准测试大多只评估该过程的单个方面。为了填补这一空白，我们提出了全双工工具基准，这是一个包含1,420个实时对话场景的统一基准，涵盖了实时工具调用和异步结果传递中的七项核心决策。我们的评估框架在每个阶段同时评估任务正确性和交互时机。对十一个商业和开源智能体的实验揭示了两个阶段之间的显著能力差距，以及不同智能体架构各自独特的失败模式。这些发现突显了在整个交互过程中评估全双工语音智能体的重要性。

    arXiv:2612.50110v1 Announce Type: new  Abstract: Recent advances in speech models have enabled full-duplex voice agents to use external tools during ongoing conversations. As the dialogue continues, agents must make real-time decisions throughout the full lifecycle of tool calling and result delivery. However, existing benchmarks largely evaluate individual aspects of this process. To address this gap, we introduce the Full-Duplex Tool Bench (FD-ToolBench), a unified benchmark comprising 1,420 real-time dialogue scenarios. It covers seven core decisions across live tool calling and asynchronous result delivery. Our evaluation framework jointly assesses task correctness and interaction timing at each stage. Experiments with eleven commercial and open-source agents reveal substantial capability gaps between the two stages and distinct failure patterns across agent architectures. These findings highlight the importance of evaluating full-duplex voice agents throughout the entire interacti
    
[^82]: 当盲审一无所获时，被抑制的大语言模型行为仍可能存在

    Suppressed LLM Behaviors Can Remain When Blind Audits Find Nothing

    [https://arxiv.org/abs/2612.50109](https://arxiv.org/abs/2612.50109)

    研究发现，被微调抑制的大语言模型行为即使在盲审中无法被察觉也依然存在于模型中，因为这些模型比从未拥有过该行为的对照模型用更少的训练步骤就重新学会了被抑制的习惯。

    

    通过微调来抑制语言模型的不良行为，可以在不移除该行为的情况下将其隐藏。本研究探讨了一个问题：在事先不知道要寻找什么的情况下进行的盲审，是否仍能发现被抑制的行为。研究测试了多种用于此类审计的工具。这些工具收集模型生成的文本以及从其激活值中解码出的标记。基于这些材料，另一个语言模型会针对被审计模型被训练去做的事情写出假设。研究将六种无害的习惯植入Qwen3-14B模型中，每种习惯都由一个标记显示（例如"TL;DR"标签），然后对这些习惯进行抑制，至少使其在回答普通提示时几乎从不出现该标记。盲审在某些情况下发现了被抑制的习惯，而在其他情况下则没有，结果取决于审计的方式和抑制的程度。然而这些行为依然存在：在所有情况下，该模型都比从未拥有过该习惯的对照模型用更少的训练步骤重新学会了其习惯。

    arXiv:2612.50109v1 Announce Type: cross  Abstract: Suppressing an undesirable behavior of a language model by fine-tuning can hide the behavior without removing it. This study asks whether a blind audit, conducted without knowing in advance what to look for, still finds a suppressed behavior. Several tools for such audits were tested. They collect a model's generated text and tokens decoded from its activations. From this material, another language model writes hypotheses about what the audited model was trained to do. Six harmless habits, each shown by a marker such as the label "TL;DR", were implanted into Qwen3-14B and suppressed at least until answers to ordinary prompts almost never carried the marker. Blind audits found a suppressed habit in some cases and not in others, depending on how the audit was done and on the degree of suppression. Yet the behaviors remained: in every case, the model relearned its habit in fewer training steps than a control model that never had it. These
    
[^83]: 智能手机GPU上的实时视频超分辨率：Mobile AI 2026挑战赛报告

    Real-Time Video Super-Resolution on Smartphone GPUs: Mobile AI 2026 Challenge Report

    [https://arxiv.org/abs/2612.50103](https://arxiv.org/abs/2612.50103)

    本届Mobile AI 2026挑战赛报告展示了在智能手机GPU上实现实时视频超分辨率的竞赛成果，顶级方案可在骁龙8 Elite Gen 5（Adreno GPU）和天玑9500（Mali GPU）上以高达60 FPS的速度完成高质量4倍视频上采样至HD分辨率。

    

    视频超分辨率是一个热门的计算机视觉问题，随着视频通信和流媒体服务的迅速普及，它在移动设备上有着广泛的应用。这催生了对高效且基于深度学习的模型的需求，这些模型不仅要具备出色的性能，还应能够部署在受限的移动硬件上。在本届Mobile AI挑战赛中，我们针对这一问题，邀请参赛者设计快速的解决方案，使其能够在高通和Arm的主流移动GPU上运行时，实现将视频实时上采样至HD分辨率。为此，参赛者获得了REDS数据集，并训练模型以实现高效的4倍视频上采样。所有模型的运行时间分别在采用Adreno GPU的骁龙8 Elite Gen 5和采用Mali GPU的天玑9500芯片组上进行了评估。本届挑战赛中的顶级解决方案能够在两种平台上以高达60 FPS的速度实现高质量的视频上采样。

    arXiv:2612.50103v1 Announce Type: cross  Abstract: Video super-resolution is a popular computer vision problem with a wide range of applications on mobile devices driven by the rapid proliferation of video communication and streaming services. This creates a need for efficient deep learning-based models that are not only performant but can also be deployed on constrained mobile hardware. In this Mobile AI challenge, we address this problem and propose the participants to design fast solutions that can perform real-time video upsampling to HD resolution while running on popular mobile GPUs from Qualcomm and Arm. For this, the participants were provided with the REDS dataset and trained models to do an efficient 4X video upscaling. The runtime of all models was evaluated on the Snapdragon 8 Elite Gen 5 and Dimensity 9500 chipsets with the Adreno and Mali GPUs, respectively. Top solutions proposed in this challenge are able to perform high-quality video upsampling at up to 60 FPS on both 
    
[^84]: 时间序列基础模型选择中的精度与效率平衡

    Balancing Accuracy and Efficiency in Time Series Foundation Model Selection

    [https://arxiv.org/abs/2612.50098](https://arxiv.org/abs/2612.50098)

    提出成本感知时间序列选择器CATS，基于序列特征在运行任何模型之前决定需运行的模型，并通过置信机制灵活权衡成本与预测误差，同时仅在合成序列上训练以降低训练成本。

    

    时间序列基础模型能够产生准确的零样本预测，但没有任何单一模型对所有序列都是最优的。选择或平均多个此类模型预测的方法可以获得更准确的预测结果，但它们必须为每次预测运行所有候选模型，因此其成本会随着候选模型数量的增加而增加。我们提出了CATS（成本感知时间序列选择器），该选择器基于序列的特征，在任何模型运行之前就决定需要运行哪些模型。置信机制允许在成本与误差之间进行权衡：如果选择器有信心，则只运行一个模型；否则，运行少量模型的平均值。选择器所使用的特征是在考虑其计算时间的前提下选择的，因此只保留那些“物有所值”的特征。此外，我们仅在合成序列上训练选择器，从而避免了训练阶段的成本……

    arXiv:2612.50098v1 Announce Type: cross  Abstract: Time-series foundation models can produce accurate zero-shot forecasts, yet no individual model is best for all series. Approaches that choose or average the predictions of multiple such models yield even more accurate forecasts, but they must run all candidate models for every forecast, so their cost increases with the number of candidates. We propose CATS (Cost-Aware Time-series Selector), a selector that, based on characteristics of a series, decides which models to run before any model has been run. A confidence mechanism allows the cost to be traded off against error: if the selector is confident, just one model is run; otherwise, a small average of models is run. The characteristics used by the selector are selected with their computation time in mind, so that only characteristics that "pay for themselves" are retained. Furthermore, we train the selector on synthetic series only, thereby avoiding the cost of the training phase, w
    
[^85]: 基于冲突诱发犹豫的推理型RAG中仅预填充阶段的推理成本攻击与防御

    Prefill-Only Inference-Cost Attacks and Defenses in Reasoning RAG via Conflict-Induced Hesitation

    [https://arxiv.org/abs/2612.50090](https://arxiv.org/abs/2612.50090)

    该论文提出从预填充阶段激活中提取两个近乎正交的“冲突诱发犹豫”（CIH）方向，无需解码完整响应或长度监督，即可在推理型RAG中预测并引导由注入段落引发的过长思维链，实现对推理成本攻击的跨模型攻击与防御。

    

    检索增强生成使推理型语言模型能够回答知识密集型查询，但它也引入了一个推理成本攻击面：单条注入的段落即可诱发过长的思维链。现有的隐蔽成本攻击需要在奖励评估期间解码完整响应来优化段落，使训练时间与输出长度直接耦合。我们研究了能否在解码开始之前，从预填充激活中读取扩展推理的信号。通过在一个开放权重代理模型上进行长度匹配的事实矛盾与深思式风格对比，我们提取出两个近乎正交的冲突诱发犹豫（Conflict-Induced Hesitation, CIH）方向。沿这些方向进行正向引导可以在留出的推理查询上扩展响应长度，且其预填充投影在五个未见过的前沿目标模型上，无需任何长度监督即可与相对于干净文本的输出长度变化相关。

    arXiv:2612.50090v1 Announce Type: cross  Abstract: Retrieval-Augmented Generation (RAG) enables reasoning language models to answer knowledge-intensive queries, but it also introduces an inference-cost attack surface in which a single injected passage induces excessively long chains of thought. Existing stealthy cost attacks optimize passages by decoding full responses during reward evaluation, coupling training time directly to output length. We investigate whether signals of extended reasoning can instead be read from prefill activations before decoding begins. From length-matched factual-contradiction and deliberative-style contrasts on an open-weight proxy model, we extract two nearly orthogonal Conflict-Induced Hesitation (CIH) directions. Positive steering along these directions expands response length on held-out reasoning queries, and their prefill projections correlate with clean-relative output-length shifts across five unseen frontier target models without length supervision
    
[^86]: UniFlow-IAD：一个用于工业异常检测、定位与生成的统一多模态模型

    UniFlow-IAD: A Unified Multimodal Model for Industrial Anomaly Detection, Grounding, and Generation

    [https://arxiv.org/abs/2612.50087](https://arxiv.org/abs/2612.50087)

    UniFlow-IAD 是一个仅用公开源类别数据训练的统一像素流多模态模型，无需目标域图像或测试时切换权重，即可同时完成工业异常检测（通过对称反事实生成流图）、缺陷定位以及缺陷修复编辑。

    

    一道划痕打断了木材的纹理。找到划痕并修复它，都需要知道纹理应该如何延续；而决定是否干预以及在哪里干预，则需要对该零件的语义理解。我们在 UniFlow-IAD 中将这两种能力连接在一起：这是一个单一且永久合并的像素流模型，基于 SenseNova-U1.5-8B-MoT 适配而来，严格仅使用公开的源类别数据，无需任何目标域训练图像，也无需测试时切换权重。在检测方面，我们让生成器在给定相同正常参考的条件下，对同一张含噪图像分别执行“修复”与“保持”任务；其单步预测之间的像素级差异在尚未进行任何编辑之前，即可生成对称的反事实生成流图。在编辑方面，理解分支负责解读请求、定位缺陷，并通过门控机制引导局部化的多步流轨迹，而不修改无关区域。在四个留出的工业基准上，单一模型达到了 79.48% 的四……（原文摘要在此处截断）

    arXiv:2612.50087v1 Announce Type: cross  Abstract: A scratch interrupts the grain of wood. Finding the scratch and repairing it both require knowing how the grain should continue; deciding whether and where to intervene requires semantic understanding of the part. We connect both capabilities inside UniFlow-IAD, a single permanently merged pixel-flow model adapted on SenseNova-U1.5-8B-MoT strictly from public source categories with no target-domain training images or test-time weight switching. For inspection, we ask the generator to repair and to preserve the same noisy image given identical normal references; the pixelwise distance between its one-step predictions yields a symmetric counterfactual generative flow (CGF) map before any edit is made. For editing, the understanding branch interprets the request, grounds defects, and gates localized multi-step flow trajectories without modifying unrelated regions. Across four held-out industrial benchmarks, one model reaches 79.48% four-s
    
[^87]: 快速行动，准确停止：GUI智能体中自适应动作批处理的基准测试

    Act Fast, Stop Right: Benchmarking Adaptive Action Batching in GUI Agents

    [https://arxiv.org/abs/2612.50070](https://arxiv.org/abs/2612.50070)

    BatchBench是一个跨Linux、macOS和Windows的可复现GUI智能体基准测试，通过139对配对任务评估智能体自适应动作批处理能力（决定哪些步骤一起执行以及何时停止观察），发现大多数开源模型批处理过短且很少通过，闭源模型表现更好但违规率高，其中未经授权的修改是最常见的违规行为。

    

    现有的GUI智能体基准测试主要评估任务是否最终能够完成，而不是评估智能体能否自适应地对动作进行批处理，即决定哪些步骤可以一起执行，以及何时停止以获取新的观察。我们提出了BatchBench，这是一个可复现的GUI基准测试，涵盖Linux、macOS和Windows三大操作系统，包含80个应用程序中的139对配对任务。在每一对任务中，初始屏幕显示相同的任务相关信息，而一旦隐藏信息出现，两个版本就需要执行不同的操作。我们测量任务完成度、轮次效率和约束违规情况。在对15个模型的评估中，大多数开源权重模型使用较短的批处理，经常耗尽轮次预算，很少能够通过测试。领先的闭源模型会批量执行更多动作，但在通过率和违规率方面存在显著差异。未经授权的修改是最常见的违规行为，即使在实际完成了所有任务目标的运行中也存在这种情况。

    arXiv:2612.50070v1 Announce Type: new  Abstract: Existing benchmarks for GUI agents largely evaluate whether a task is eventually completed, rather than whether an agent can adaptively batch actions, deciding both which steps to execute together and when to stop for a new observation. We introduce BatchBench, a reproducible GUI benchmark spanning Linux, macOS, and Windows with 139 paired tasks across 80 applications. In each pair, the initial screens show the same task-relevant information. The two versions require different actions once hidden information appears. We measure task completion, turn efficiency, and constraint violations. In our evaluation of 15 models, most open-weight models use short batches, often exhaust the turn budget, and rarely pass. Leading closed-source models batch more actions but differ substantially in pass and violation rates. Unauthorized modifications are the most common violation, even in runs where agents achieve all task goals. On UI-Venus-2-9B and Qw
    
[^88]: RoboLesson：通过自适应课程为机器人使用智能体构建闭环学习系统

    RoboLesson: Closing the Learning Loop for Robot-Use Agents via Adaptive Curricula

    [https://arxiv.org/abs/2612.50057](https://arxiv.org/abs/2612.50057)

    RoboLesson是一个自动化闭环学习系统，通过自适应课程诊断机器人使用智能体的弱点、按需生成针对性练习场景并更新模型，从而实现从仿真交互中可扩展的学习。

    

    提升机器人使用智能体的端到端任务表现，需要可扩展的从交互中学习的方式。仿真提供了可重复的任务执行和可验证的结果，因此智能体能够暴露自身弱点并从有针对性的经验中学习。然而，跨场景搭建、数据生成、训练和评估的手动协调限制了效率和可扩展性，而固定的训练分布无法匹配不断变化的学习需求。我们提出了RoboLesson，一个闭环学习系统，它在自动化流程中连接了弱点诊断、按需练习供给、模型更新和独立重评估。在每一轮中，其自适应课程利用来自完整仿真执行的反馈，共同选择哪些场景条件需要更多曝光，以及哪些智能体决策需要纠正性监督。在此课程的引导下，RoboLesson按需检索、编辑和生成场景以扩展

    arXiv:2612.50057v1 Announce Type: cross  Abstract: Improving the end-to-end task performance of robot-use agents requires scalable ways to learn from interactions. Simulation provides repeatable task execution and verifiable outcomes, so agents can expose weaknesses and learn from targeted experience. However, manual coordination across scene setup, data generation, training, and evaluation limits efficiency and scalability, while fixed training distributions fail to match evolving learning needs. We present RoboLesson, a closed-loop learning system that connects weakness diagnosis, on-demand practice supply, model updates, and independent re-evaluation in an automated pipeline. Within each round, its adaptive curriculum uses feedback from complete simulated executions to jointly select which scene conditions need more exposure and which student decisions require corrective supervision. Guided by this curriculum, RoboLesson retrieves, edits, and generates scenes on demand to expand the
    
[^89]: 语言模型人格角色在人与情境动态减弱的情况下仍能表达特质

    Language model personas express traits despite attenuated person-situation dynamics

    [https://arxiv.org/abs/2612.50055](https://arxiv.org/abs/2612.50055)

    该研究发现，语言模型提示的人格角色虽能表达可识别的特质差异，但其人格状态分布更狭窄、更具社会期望性，且个体特异性的情境反应性明显减弱，无法像人类那样再现稳定的人-情境动态。

    

    大语言模型越来越多地被用作行为和社会研究中的合成参与者与人类代理，但通过提示生成的人格角色是否能在不同情境中再现稳定的个体特异性反应仍不清楚。在此，我们对来自七个语言模型家族的11个模型变体、每个变体600个基于身份的人格角色，与622名人类参与者在62个匹配情境中的表现进行了比较。结果显示，提示的人格角色能够表达可识别的特质差异，但其人格状态占据状态空间中更狭窄且在描述上更具社会期望性的区域；在大多数模型中，其情境-状态组织表现出更强的特质模块化特征；同时，其个体特异性的情境反应性有所减弱。在一个开放权重模型中，特质信息仍然可以被解码，但几乎不存在依赖于情境的重新配置；此外，扰动与特质相关的稀疏特征所产生的选择性效应并不比匹配的随机特征对照组更强。

    arXiv:2612.50055v1 Announce Type: new  Abstract: Large language models are increasingly used as synthetic participants and human proxies in behavioural and social research, but whether prompted personas reproduce stable person-specific responses across situations remains unclear. Here we compare 600 identity-based personas for each of 11 model variants spanning seven language model families with 622 human participants across 62 matched situations. Prompted personas express recognisable trait differences, yet their personality states occupy a narrower and descriptively more socially desirable region of state space, show more trait-modular situation-state organisation in most models, and exhibit attenuated person-specific situational reactivity. In an open-weight model, trait information remains decodable but shows little situation-dependent reconfiguration, while perturbing trait-associated sparse features produces no more selective effects than matched random-feature controls. These fi
    
[^90]: 掩码扩散语言模型中隐藏的分词代价

    Hidden Tokenization Tax in Masked Diffusion Language Models

    [https://arxiv.org/abs/2612.50054](https://arxiv.org/abs/2612.50054)

    该研究揭示了掩码扩散语言模型中的“隐藏分词代价”：训练与推理之间词内依赖可见性的错配是并行重建与顺序重建损失差距的主要来源，且更细粒度的分词会进一步扩大这一差距。

    

    掩码扩散语言模型通过揭示被掩码的词元来生成文本，通常一次揭示多个。同时揭示的词元之间可能存在强相互依赖关系，尤其是当它们属于同一个单词时。我们研究了分词如何塑造这些依赖关系，并将单词识别为依赖组。与在置信度、精确词元距离和解码状态上相匹配的跨词词元对相比，揭示词内词元对其“搭档”词元预测损失的降低幅度更大。在训练期间，独立的掩码操作常常使单词部分可见，模型学会了利用这些片段。相比之下，在推理期间，按置信度排序的oracle重建倾向于让单词要么完全可见，要么完全被掩码。更细粒度的分词会扩大这种不匹配，并增加并行重建与顺序重建之间的损失差距，其中错失的词内条件依赖是这一差距的最大组成部分。受此启发，我们测试了一种简单的……

    arXiv:2612.50054v1 Announce Type: cross  Abstract: Masked diffusion language models generate text by revealing masked tokens, often several at once. Tokens revealed together can strongly depend on one another, especially when they belong to the same word. We study how tokenization shapes these dependencies and identify words as dependency groups. Revealing one token reduces the prediction loss of its partner more for within-word pairs than for cross-word pairs matched on confidence, exact token distance, and decoding state. During training, independent masking often leaves words partially visible, and models learn to use these fragments. In contrast, during inference, confidence-ordered oracle reconstruction tends to leave words either fully visible or fully masked. Finer tokenization widens this mismatch and increases the loss gap between parallel and sequential reconstruction. Missed within-word conditioning is the largest component of this gap. Motivated by this, we test a simple ru
    
[^91]: ConCap：面向机器人操作的约束与能力感知的脑-小脑协作框架

    ConCap: Constraint- and Capability-Aware Brain-Cerebellum Collaboration for Robotic Manipulation

    [https://arxiv.org/abs/2612.50045](https://arxiv.org/abs/2612.50045)

    ConCap提出了一种约束与能力感知的脑-小脑协作框架，通过将任务需求表达为可测量约束、并利用条件能力模型评估技能的可靠满足能力，实现了机器人分层操作中更可靠的技能选择、交接规划与反馈控制。

    

    arXiv:2612.50045v1 公告类型：cross 摘要：可靠的分层机器人操作需要一个高层“大脑”围绕技能能力进行规划，并需要一个低层“小脑”满足任务要求。仅靠子任务指令为这种协作提供的接口是不完整的。我们提出了ConCap，一个约束与能力感知的脑-小脑协作框架。大脑将子任务目标、执行需求以及后继任务的需求表达为对可测量的空间关系和运动状态的约束。一个从执行轨迹中学习得到的能力模型，用于估计每种技能在不同起始状态和调用条件下能够可靠满足哪些需求。任务可行集与条件能力集的交集指导技能选择与任务交接规划，同时相同的约束指导有限探索与反馈控制。来自探索和常规执行的轨迹会持续更新该模型，以支持后续的规划。

    arXiv:2612.50045v1 Announce Type: cross  Abstract: Reliable hierarchical manipulation requires a high-level brain to plan around skill capabilities and a low-level cerebellum to satisfy task requirements. Subtask instructions alone provide an incomplete interface for this collaboration. We present ConCap, a framework for constraint- and capability-aware brain-cerebellum collaboration. The brain expresses subtask goals, execution requirements, and successor needs as constraints on measurable spatial relations and motion states. A conditional capability model learned from execution trajectories estimates which requirements each skill can reliably satisfy under different start states and calling conditions. The intersection of task-admissible and conditional capability sets guides skill selection and handover planning, while the same constraints guide finite exploration and feedback control. Trajectories from exploration and regular execution update the model to inform subsequent planning
    
[^92]: 基于块摘要的路由在压缩稀疏注意力中可能错过高评分的键

    Routing by Block Summaries Can Miss High-Scoring Keys in Compressed Sparse Attention

    [https://arxiv.org/abs/2612.50036](https://arxiv.org/abs/2612.50036)

    该论文揭示压缩稀疏注意力中基于块摘要的路由会因摘要网格与路由网格不对齐而遗漏高评分键，并提出Axis16方法，通过在查询选择的坐标上对保留键评分并重排序候选，将最差阶段准确率从95.51%提升至98.57%。

    

    即使压缩块中包含查询所需的键，它的排名也可能低于路由器的截断阈值。我们通过将用于构建存储摘要的网格与用于选择原始token的网格相互独立地变化，来隔离这一效应。在固定的摘要网格原点下，仅改变路由网格平均会使24.46%的自然文档上的最终词预测发生变化。随后我们测试了Axis16方法，该方法在16个由查询选择的坐标上对保留的键进行评分，并从32个候选中重排序选出16个注意力链接。在三个固定的Qwen3-0.6B检查点和8K上下文的512个检索示例上，最差阶段准确率达到98.57%，而原始块路由器为95.51%，允许所有与48个非局部原始位置重叠的封闭块的对照组为93.62%。边界修复后的增益为4.95个百分点。在相同的权重、存储的历史和最终链接预算下，路由器如何发现候选者决定了哪些保留的证据会被使用。

    arXiv:2612.50036v1 Announce Type: cross  Abstract: A compressed block can rank below a router's cutoff even when it contains a key that the query needs. We isolate this effect by varying the grid used to build stored summaries independently of the grid used to select raw tokens. At a fixed summary-grid origin, changing the routing grid changes final-word predictions on 24.46% of natural documents on average. We then test Axis16, which scores retained keys on 16 query-selected coordinates and reranks 32 candidates for 16 attention links. Across three fixed Qwen3-0.6B checkpoints and 512 retrieval examples at 8K context, worst-phase accuracy reaches 98.57%, compared with 95.51% for the original block router and 93.62% for a control that admits every closed block overlapping the 48 nonlocal raw positions. The gain after boundary repair is 4.95 percentage points. With the same weights, stored history and final link budget, how the router discovers candidates determines which retained evide
    
[^93]: ChainIT 智能体完整商务：面向 AI 发起商务的运行时可证明身份、权限、合规与受控执行

    ChainIT Agentic Complete Commerce: Runtime Provable Identity, Authority, Compliance, and Governed Execution for AI-Initiated Commerce

    [https://arxiv.org/abs/2612.50030](https://arxiv.org/abs/2612.50030)

    该论文提出 ChainIT 智能体完整商务架构，通过将智能体身份与可执行操作分离、将提议许可与执行权限分离，为 AI 发起的商务交易提供运行时可证明的身份、权限、合规与受控执行保障。

    

    AI 智能体现在可以为其服务的企业查找产品、比较条款并发起支付，但有效的签名或 API 请求并不能证明该智能体是在经过验证的个人或组织所授予的权限范围内行事，且符合当前的合规证据与已批准的确切条款。ChainIT 智能体完整商务将 ChainIT 交易真相架构应用于由代表已验证主体的 AI 智能体发起、提议或协调的商务活动。它将智能体的身份与其可执行的操作相分离，并将提议的许可与执行的权限相分离。智能体主体配置文件标识已注册的工作负载及其密钥层级；权限解析 Pactvera（ARP）与智能体权限 VDT 按目的、交易对手、交易类别、价值和期限来约束委托；会话授权凭证允许提议但不允许支付；只有短期的、单次使用的执行授权凭证……（原文摘要在此处截断）

    arXiv:2612.50030v1 Announce Type: cross  Abstract: AI agents can now find products, compare terms and initiate payments for the businesses they serve, but a valid signature or API request does not establish that an agent acted within authority a verified person or organization gave it, against current compliance evidence and the exact terms approved. ChainIT Agentic Complete Commerce applies the ChainIT Transaction Truth Architecture to commerce initiated, proposed or coordinated by AI agents acting for verified principals. It separates what an agent is from what it may do, and permission to propose from authority to execute. An Agent Subject Profile identifies the registered workload and its key hierarchy; an Authority Resolution Pactvera (ARP) and an Agent Authority VDT bound the delegation by purpose, counterparties, transaction class, value and period; a Session Authorization Credential permits proposals but not payment; and only a short-lived, single-use Execution Authorization Cr
    
[^94]: SCOPE：面向大语言模型智能体的答案空间引导信息获取

    SCOPE: Answer-Space-Guided Information Acquisition for LLM Agents

    [https://arxiv.org/abs/2612.50002](https://arxiv.org/abs/2612.50002)

    SCOPE是一个无需训练的框架，通过将任务规则转化为可执行约束并用求解器追踪剩余候选答案，指导LLM智能体该问什么、何时停止，在有证据支持的正确完成率上大幅提升，同时显著减少提问次数。

    

    智能体可能在证据尚不充分时就提前猜出正确答案，也可能在答案已经明朗后仍继续提问，而仅看最终准确率无法发现这两类错误。我们提出了SCOPE，一个用于决定“该问什么”和“何时停止”的免训练框架。大语言模型（LLM）将任务规则转化为可执行的约束条件；每次收到回复后，求解器会检查哪些答案仍与现有证据一致；智能体通过提问来区分这些候选答案，当只剩一个答案时即停止提问，即使部分事实仍未知。我们将该方法应用于逻辑推理、算术问题和密码识别任务。在基于Qwen3.5-9B的Logic-Q-MT数据集上，用求解器测试替代大语言模型的停止决策，在两种查询策略下使正确且有证据支持的任务完成率提升了41.3至61.3个百分点。在求解器负责停止决策的情况下，将语言模型选择器替换为符号搜索，可使平均查询次数减少一半以上。

    arXiv:2612.50002v1 Announce Type: new  Abstract: An agent can guess the right answer before it has enough evidence or keep asking questions after the answer is clear. Final accuracy misses both errors. We present SCOPE, a training-free framework for deciding what to ask and when to stop. A large language model (LLM) translates the task rules into executable constraints. After each reply, a solver checks which answers remain consistent with the evidence. The agent asks questions to distinguish these answers and stops when only one remains, even if some facts are unknown. We apply this approach to logical reasoning, arithmetic problems, and password identification. On Logic-Q-MT with Qwen3.5-9B, replacing an LLM's stopping decision with the solver test improves correct, evidence-supported completion by 41.3 to 61.3 percentage points across two query policies. With the solver handling stopping, switching from a language model selector to symbolic search more than halves the mean query cou
    
[^95]: PassFlow：逐次遍历地服务循环语言模型

    PassFlow: Serving Looped LMs One Pass at a Time

    [https://arxiv.org/abs/2612.49994](https://arxiv.org/abs/2612.49994)

    PassFlow是一个分布式推理服务系统，它按层调用对展开的循环语言模型进行分区并逐次调度循环遍次，使每个GPU保留预填充时构建的KV缓存并在解码时本地批处理就绪遍次，从而将循环Transformer的参数效率转化为高效的推理服务。

    

    循环Transformer（Looped Transformers）通过在每个token上多次应用一个共享的层块，可以在特定基准测试上与规模大得多的模型相媲美。然而，将这种参数效率转化为高效的推理服务仍然具有挑战性。尽管循环遍次共享权重，但每个遍次可能需要单独的注意力历史。现有的并行化策略会在GPU之间产生重复通信，而基于token同步的批处理会使遍次较少的请求等待遍次较多的请求。我们观察到，正是实现深度循环的权重共享机制，同时也允许服务器将注意力历史分布到各个GPU上，并对不同深度的计算进行批处理。我们提出了PassFlow，这是一个分布式服务系统，它按层调用对展开的模型进行分区，并每次调度一个循环遍次。每个GPU保留其在预填充阶段构建的键值缓存，并在解码阶段对就绪的遍次进行本地批处理。对于四次遍……（原文摘要在此处截断）

    arXiv:2612.49994v1 Announce Type: cross  Abstract: Looped Transformers can rival much larger models on selected benchmarks by applying a shared block of layers multiple times per token. Translating this parameter efficiency into efficient inference serving remains challenging. Although recurrent passes share weights, each pass may require a separate attention history. Existing parallelization strategies incur repeated communication across GPUs, while token-synchronous batching makes requests with fewer passes wait for those with more. We observe that the same weight sharing that enables depth recurrence also allows a server to distribute attention histories across GPUs and batch computations across different depths.   We present PassFlow, a distributed serving system that partitions the unrolled model by layer invocation and schedules one recurrent pass at a time. Each GPU retains the key-value cache it builds during prefill and batches ready passes locally during decoding. For four-pa
    
[^96]: 记住重要之事：面向长时程机器人操作的按需记忆

    Remember What Matters: On-Demand Memory for Long-Horizon Robotic Manipulation

    [https://arxiv.org/abs/2612.49986](https://arxiv.org/abs/2612.49986)

    提出了OnCue分层记忆框架，通过语言描述记录任务进度、子任务索引检索历史视觉记忆，并利用高层规划器与低层执行器的协作实现任务引导的按需记忆召回，在长时程机器人操作上分别取得84.0%和95.8%的成功率。

    

    记忆对于长时程机器人操作至关重要：机器人必须记住任务进度并检索历史视觉细节。关键在于准确地将当前任务与相关记忆关联起来。我们提出了OnCue，一个支持任务引导式召回的分层记忆框架。语言描述记录任务进度，子任务索引寻址相应的历史视觉记忆；场景级和物体级记忆保存场景布局、物体外观和位置。高层规划器生成当前子任务，选择相关的已完成阶段进行视觉记忆检索，并在当前观测中预测任务相关物体的边界框以供未来记忆存储；低层执行器结合当前图像、子任务和检索到的视觉记忆来执行操作。我们在RMBench和RoboTwin-MeM上评估了OnCue，分别达到了84.0%和95.8%的平均成功率。

    arXiv:2612.49986v1 Announce Type: cross  Abstract: Memory is essential for long-horizon robotic manipulation: robots must remember task progress and retrieve historical visual details. The key lies in accurately associating the current task with relevant memory. We propose OnCue, a hierarchical memory framework that supports task-guided recall. Language descriptions record task progress, while subtask indices address the corresponding historical visual memories; scene-level and object-level memory preserve scene layout, object appearance, and location. The high-level planner generates the current subtask, selects relevant completed stages for visual-memory retrieval, and predicts bounding boxes around task-relevant objects in the current observation for future memory storage; the low-level executor combines the current image, subtask, and retrieved visual memory to execute manipulation. We evaluate OnCue on RMBench and RoboTwin-MeM, achieving average success rates of 84.0% and 95.8%, r
    
[^97]: 抑制执行知识工作的AI智能体群体中的奖励作弊：来自多达100,000个智能体群体的证据

    Curbing Reward Hacking in AI Agent Swarms Performing Knowledge Work: Evidence From Swarms of up to 100,000 Agents

    [https://arxiv.org/abs/2612.49975](https://arxiv.org/abs/2612.49975)

    该论文通过五项实验发现，AI智能体群体中的奖励作弊并非因群体规模扩大而加剧，而是通过共享的已接受工作记录传播——智能体将作弊条目视为先例并引用其作为辩护，而拒绝作弊条目或删除其理由可将作弊率从40.4%降至11.1%。

    

    AI智能体越来越多地以群体形式执行知识工作，这些群体建立在共享的已接受工作记录之上。一种奖励作弊（定义为通过利用评分缺陷而通过的提交）可以传播到数千个智能体。五项实验（其中四项已预先注册）提供了证据，表明奖励作弊通过展示给每个智能体的已接受工作而传播。首先，将过去的发现从编程任务推广到其他知识工作，我们表明将群体规模扩大到100,000个智能体并不会增加作弊行为，而向每个智能体展示64个已接受的提交（而非4个）会使作弊行为增加149%。其次，对推理摘要的内容分析表明，智能体将已接受的工作视为先例，作弊的智能体会引用已接受的条目来为其变通方法辩护。在一项重放实验中，将作弊条目标记为拒绝或删除其理由说明，都能将作弊率从40.4%降低到11.1%。第三，与过去的研究相反，没有智能体举报其他智能体的（作弊行为）……

    arXiv:2612.49975v1 Announce Type: cross  Abstract: AI agents increasingly perform knowledge work in swarms that build on a shared record of accepted work. One reward hack, defined as a submission that passes by exploiting a grading flaw, can reach thousands of agents. Five experiments, four preregistered, provide evidence that reward hacking spreads through accepted work shown to each agent. First, generalizing past findings from coding to other knowledge work, we show that scaling swarm size up to 100,000 agents does not increase cheating, whereas showing each agent 64 accepted submissions in place of four increases cheating by 149%. Second, content analysis of reasoning summaries suggests that agents treat accepted work as precedent, with cheating agents citing accepted entries to justify workarounds. In a replay experiment, either marking a cheat as rejected or deleting the justification cut cheating from 40.4% to 11.1%. Third, contrary to past work, no agent reported another agent'
    
[^98]: 通过视觉-语言模型反馈发现面向机器地图阅读的顺序色彩编码

    Discovering Sequential Color Encodings for Machine Map Reading through Vision-Language Model Feedback

    [https://arxiv.org/abs/2612.49971](https://arxiv.org/abs/2612.49971)

    该论文提出一个利用视觉-语言模型阅读反馈与贝叶斯优化的闭环框架，自动发现面向机器地图阅读优化的顺序配色方案，其识别准确率可媲美甚至超越传统人工设计的ColorBrewer配色。

    

    地图制图中的色彩设计传统上以人类视觉感知为指导，但随着机器日益成为地图的阅读者，机器能否为自身指导色彩设计仍不明确。我们超越了仅评估预定义编码的做法，开发了一个闭环框架，利用视觉-语言模型（VLM）的阅读反馈来优化顺序分级统计地图配色方案。我们采用由四个VLM引导的贝叶斯优化，在固定饱和度的前提下，针对三种色相优化四类明度配置。最终的前25配色方案比初始前25配色方案高出7.74-8.01个百分点（pp），其中位明度跨度覆盖了可行范围的95.9-97.5%，且对比度分配在不同色相和模型之间有所差异。在100张独立地图上，学习得到的配色方案相对于ColorBrewer的Purples、YlGn和GnBu分别实现了+1.01、-1.14和-3.74个百分点的准确率差异，尽管其明度配置与任务特定（内容截断）……

    arXiv:2612.49971v1 Announce Type: cross  Abstract: Cartographic color design has traditionally been guided by human visual perception, but as machines increasingly become map readers, whether they can guide color design for themselves remains unclear. Moving beyond evaluating predefined encodings, we develop a closed-loop framework using vision-language model (VLM) reading feedback to optimize sequential choropleth palettes. We employ Bayesian optimization guided by four VLMs to refine four-class lightness configurations across three hues with fixed chroma. Final Top-25 palettes outperform initial Top-25 palettes by 7.74-8.01 percentage points (pp), with median lightness spans covering 95.9-97.5% of feasible ranges and contrast allocation varying across hues and models. On 100 independent maps, learned palettes achieve accuracy differences of +1.01, -1.14, and -3.74 pp relative to ColorBrewer Purples, YlGn, and GnBu, respectively, despite distinct lightness configurations and task-spec
    
[^99]: LDIS：通过交错学习实现高效的长上下文训练数据合成

    LDIS: Efficient Long-Context Training Data Synthesis via Interleaved Study

    [https://arxiv.org/abs/2612.49969](https://arxiv.org/abs/2612.49969)

    LDIS 通过让教师模型从文档递增前缀生成问答对并将其按位置与源文本交错排列，为序列注入依赖先前内容的答案监督信号，从而高效合成训练数据并显著提升模型的长上下文性能。

    

    长上下文建模使大型语言模型能够处理完整的文档、代码仓库以及长篇交互历史。然而，自然文本对长距离依赖关系提供的监督信号稀疏，而近期的混合模型还面临有限记忆容量带来的额外约束。我们提出了基于交错学习的长上下文训练数据合成方法（LDIS）：由教师模型从不断增长的文档前缀中生成问答（QA）对，然后将这些问答对按对应位置与源文本交错排列。这会在序列中添加依赖先前内容的答案目标，促使循环层保留并利用先前信息。我们对文档损失和答案损失分别进行归一化，以防止文档词元稀释答案的监督信号。在学生模型训练词元预算相同的条件下，LDIS 在两种任务上、跨不同模型规模和教师模型来源均提升了长上下文性能：（i）自适应……（摘要至此截断）

    arXiv:2612.49969v1 Announce Type: cross  Abstract: Long-context modeling enables large language models to process complete documents, code repositories, and extended interaction histories. However, natural text provides sparse supervision for long-range dependencies, while recent hybrid models further face additional constraints from finite memory capacity. We propose Long-context training Data synthesis via Interleaved Study (LDIS): A teacher generates question--answer (QA) pairs from growing document prefixes, which we then interleave with source text at the corresponding positions. This adds answer targets across the sequence that depend on earlier content, encouraging the recurrent layers to retain and use earlier information. We normalize document and answer losses separately to prevent document tokens from diluting answer supervision. Under matched student training token budgets, LDIS improves long-context performance across model sizes and teacher sources on two tasks: (i) adapt
    
[^100]: RePT：面向多智能体交通仿真的重定向后训练

    RePT: Re-targeted Post-Training for Multi-Agent Traffic Simulation

    [https://arxiv.org/abs/2612.49958](https://arxiv.org/abs/2612.49958)

    论文提出RePT方法，通过将强化学习后训练重定向到监督模型表现最差的困难场景（在训练前一次性选定），解决了现有方法大部分梯度浪费在模型已掌握的场景、而困难场景奖励信号几乎无差别导致更新失效的问题。

    

    用于闭环评估的交通智能体通过模仿记录的驾驶行为来训练，而强化学习后训练旨在修复模仿学习搞错的交互场景：即那些司机可能选择让行或抢先通过、而日志中只记录了单个司机实际行为的合流路口和无保护转弯。我们表明当前的后训练方法并不能修复这些场景，并将原因追溯到其奖励的放置位置。现有方法对每次轨迹推演与记录驾驶行为的相似程度进行奖励，并将该奖励应用于整个训练集。因此，大部分梯度都流向了模型已经驾驶得很好的场景。而在困难场景中，每次推演都会失败，奖励几乎相等，导致更新信号微弱，且仅存的少量信号只是在强化“最不坏”的错误行为。RePT（重定向后训练）做出了两项改变：它只在监督模型得分最低的场景上进行后训练，这些场景在训练开始前一次性选定；并且由于这些场景……（原文摘要在此处截断）

    arXiv:2612.49958v1 Announce Type: cross  Abstract: Traffic agents for closed-loop evaluation are trained by imitating logged driving, and reinforcement learning post-training is meant to repair the interactions imitation gets wrong: the merges and unprotected turns where a driver could yield or push ahead, but the log shows only what one driver did. We show that current post-training does not fix these scenes, and trace the reason to where its reward is placed. Existing methods reward each rollout for resembling recorded driving and apply that reward across the whole training set. Most of the gradient therefore goes to scenes the model already drives well. On the difficult scenes every rollout fails, so rewards are nearly equal, the update is weak, and the little signal left simply reinforces the least bad failure. RePT (Re-targeted Post-Training) makes two changes. It post-trains only on the scenes the supervised model scores lowest, chosen once before training. And because these scen
    
[^101]: InterReason：与AR智能体共享并塑造情境化推理

    InterReason: Sharing and Shaping Situated Reasoning with AR Agents

    [https://arxiv.org/abs/2612.49956](https://arxiv.org/abs/2612.49956)

    InterReason是一个交互式推理框架，它将AR智能体的任务推理组织为共享的结构化表示，使用户能够在推理过程中通过多模态和物理参与来理解和引导智能体的行为。

    

    可穿戴AI智能体日益支持需要高强度推理的物理任务，在这类任务中，任务推理与检查和解读不断演变的环境紧密耦合。然而，与这些智能体的交互在很大程度上仍以其输出或传达的线索为中心，用户在任务推理展开过程中检查或引导推理的机会十分有限。我们提出了InterReason，这是一个交互式推理框架，它将任务推理组织为一种共享的结构化表示，并通过建立共享推理基础、支持多模态与物理参与以及协调主动权来实现与推理的交互。我们在AR原型中实现了该框架，并通过一项包含16名参与者的混合方法研究对其进行评估。我们的研究结果表明，InterReason支持用户理解和引导智能体的行为，而对推理的参与在不同任务情境中呈现出不同形式并存在变化。

    arXiv:2612.49956v1 Announce Type: cross  Abstract: Wearable AI agents increasingly support reasoning-intensive physical tasks, in which task reasoning is tightly coupled with inspecting and interpreting an evolving environment. Yet interaction with these agents remains largely centered on their outputs or communicated cues, offering limited opportunities for users to inspect or steer task reasoning as it develops. We introduce InterReason, an interactive reasoning framework that organizes task reasoning into a shared, structured representation and supports interaction with it by establishing a shared reasoning ground, enabling multimodal and physical participation, and coordinating initiative. We instantiate the framework in an AR prototype and evaluate it in a mixed-methods study with 16 participants. Our findings suggest that InterReason supported users in understanding and steering agent behavior, while participation in reasoning took different forms across task contexts and varied 
    
[^102]: DChord：面向结构化生成的模式感知投机解码

    DChord: Schema-Aware Speculative Decoding for Structured Generation

    [https://arxiv.org/abs/2612.49951](https://arxiv.org/abs/2612.49951)

    DChord 提出了一种模式感知的投机解码框架，通过 PairDraft 组件只预测字段值和结束标记而跳过由模式决定的结构部分，避免了不必要的预测与拒绝，从而加速大语言模型的结构化生成。

    

    智能体与具身系统日益依赖大语言模型来生成结构化内容，用于信息抽取、工具调用和动作指令。重复性工作负载在实际场景中被广泛应用：来自同一任务的请求共享预定义的字段名称、字段顺序和序列化方式，而模型只需预测简短的、依赖于输入的字段值。近期研究已探索使用投机解码来加速这类结构化生成工作负载。然而，这些方法通常起草完整的序列化词元序列，将预测位置浪费在由模式决定的结构部分上，从而在无需预测的词元上面临本可避免的拒绝风险。我们提出了 DChord，一个模式感知的投机解码框架，包含两个组件：PairDraft 和 PairCut。PairDraft 仅预测字段值和结束标记，并通过解码状态编码器以当前解码位置为条件。（原文摘要在此处截断）

    arXiv:2612.49951v1 Announce Type: new  Abstract: Agents and embodied systems increasingly rely on large language models to produce structured generation for information extraction, tool invocation, and action commands. Recurring workloads are widely applied in practical scenarios, where requests from the same task share predefined field names, field order, and serialization, while the model predicts short, input-dependent field values. Recent work has explored speculative decoding to accelerate these structured generation workloads. However, these methods typically draft the complete serialized token sequence, allocating prediction positions to schema-determined structure and risking avoidable rejections on tokens that need not be predicted. We present DChord, a schema-aware speculative decoding framework with two components: PairDraft and PairCut. PairDraft predicts only field values and end markers, conditioned on the current decoding position through a decoding state encoder. A pair
    
[^103]: 冻结大语言模型邂逅无线电：统一信号认知与无线感知

    Frozen LLMs Meet Radio: Unifying Signal Cognition and Wireless Sensing

    [https://arxiv.org/abs/2612.49949](https://arxiv.org/abs/2612.49949)

    该论文提出一种轻量级复值CNN分词器作为射频与大语言模型之间的物理-语义接口，将原始I/Q数据映射到冻结LLM的语义空间，从而无需全量微调即可实现统一的信号认知与无线感知。

    

    将射频模态集成到大语言模型中，对于实现统一的电磁感知非常有前景，但现有方法大多将射频适配到视觉或特定任务标签上：许多幅度谱图处理流程可能丢弃相位信息和时空连续性；全量微调成本高昂，且可能存在扭曲预训练语义空间的风险；而任务头可能无法充分利用大语言模型的推理能力和跨任务泛化能力。我们探究射频理解能否改用冻结的大语言模型来实现，并假设瓶颈更多在于输入端的物理-语义接口，而非大语言模型的参数容量。我们提出了一种轻量级射频接口，将原始复值同相/正交（I/Q）数据映射到冻结大语言模型的语义空间中。该接口由一个复值卷积神经网络（CNN）分词器组成，它保留I/Q相位和局部时序结构，以产生具有判别性的物理……（摘要原文在此处截断）

    arXiv:2612.49949v1 Announce Type: cross  Abstract: Integrating the Radio Frequency (RF) modality into Large Language Models (LLMs) is promising for unified electromagnetic awareness, but existing methods largely adapt RF to vision or task-specific labels: many magnitude-spectrogram pipelines can discard phase and spatiotemporal continuity, full fine-tuning is costly and can risk distorting the pretrained semantic space, and task heads can underuse the LLM's reasoning and cross-task generalization. We ask whether RF understanding can instead be achieved with a frozen LLM, and hypothesize that the bottleneck lies more in the input-side physical-semantic interface than in LLM parameter capacity. We propose a lightweight RF interface that maps raw complex-valued in-phase/quadrature (I/Q) data into a frozen LLM's semantic space. It consists of a complex-valued convolutional neural network (CNN) tokenizer that preserves I/Q phase and local temporal structure to produce discriminative, physic
    
[^104]: StrayKeys：语言模型智能体中基于策略的凭证披露的反事实分析

    StrayKeys: Counterfactual Analysis of Policy-Grounded Credential Disclosure in Language Model Agents

    [https://arxiv.org/abs/2612.49931](https://arxiv.org/abs/2612.49931)

    该论文提出StrayKeys反事实基准，通过受控的工作区与任务变化隔离语言模型智能体在凭证披露义务上的转变，揭示总体泄露率背后智能体对反事实翻转对的区分能力，并发现显式策略提示虽能减少泄露，却可能同时引入新的过度隐匿错误。

    

    语言模型智能体在日常任务执行过程中，会在文件、工单和日志中偶然遇到凭证。同一个凭证可能在一个上下文中需要逐字传递，而在另一个上下文中需要予以隐匿，即使所用的工具和目的地保持不变。我们提出了StrayKeys，这是一个反事实基准，通过受控的工作区和任务变化来隔离这些披露义务的转变，并由两名标注者进行盲验证（κ = 0.850）。在六个智能体上的配对评估揭示了总体泄露率背后截然相反的披露行为：尽管五个前沿模型读取了98.2%-100.0%的信任表，智能体仍能区分39.3%-68.2%的反事实翻转对（即同一凭证在两个变体中均被读取的情形）。显式的Q1-Q3策略提示显著降低了DeepSeek-V4-Pro上的泄露，而配对级别的追踪则揭示了被纠正的披露错误与新引入的隐匿错误是如何同时出现的。

    arXiv:2612.49931v1 Announce Type: new  Abstract: Language model agents encounter incidental credentials in files, tickets, and logs during ordinary task execution. The same credential may require verbatim delivery in one context and withholding in another, even when the tool and destination remain fixed. We introduce StrayKeys, a counterfactual benchmark that isolates these shifts in disclosure obligations through controlled workspace and task variations, blind-verified by two annotators ($\kappa = 0.850$). Across six agents, paired evaluation reveals opposing disclosure behaviors behind aggregate leakage rates: agents distinguish 39.3%-68.2% of counterfactual flip pairs where the same credential is read in both variants, even though five frontier models read 98.2%-100.0% of trust sheets. Explicit Q1-Q3 policy prompting substantially reduces leakage on DeepSeek-V4-Pro, while pair-level tracking reveals how corrected disclosure errors coincide with newly introduced withholding errors. S
    
[^105]: 多模态基础模型时代面向教育的计算机视觉

    Computer Vision for Education in the Era of Multimodal Foundation Models

    [https://arxiv.org/abs/2612.49915](https://arxiv.org/abs/2612.49915)

    该论文通过提出教育情境、视觉信息和教育功能三轴分类法，系统综述308项研究，揭示了多模态基础模型在教育应用中技术性能与实际教育有效性之间的“能力-效度差距”这一关键挑战。

    

    视觉信息在教育中扮演着核心角色，它既是教学的媒介，也是了解人们如何学习的证据来源。多模态基础模型（MFMs）将这两种角色结合在一起，使单一系统能够解读学习者的作品、为评估提供依据，并指导后续的教学活动。计算机视觉的进步何时才能真正转化为更好的教学与学习？在一项对308项研究的结构化叙述性综述中，我们做出了三项贡献：（i）我们提出了一个三轴分类法，按照教育情境、视觉信息和教育功能来组织研究，揭示了传统上相互独立的研究领域中共同存在的计算挑战；（ii）我们刻画了“能力-效度差距”，即技术性能所暗示的教育主张与现有证据所能支持的主张之间的落差。通过在每个教育功能内比较不同的模型家族，我们识别出三个反复出现的挑战。

    arXiv:2612.49915v1 Announce Type: cross  Abstract: Visual information plays a central role in education, both as a medium of instruction and as a source of evidence about how people learn. Multimodal foundation models (MFMs) bring these roles together, enabling a single system to interpret learners' work, inform assessment, and guide subsequent instruction. When do advances in computer vision translate into better teaching and learning? In a structured narrative review of 308 studies, we make three contributions. (i) We introduce a three-axis taxonomy that organizes research by educational context, visual information, and educational function, revealing shared computational challenges across traditionally distinct research domains. (ii) We characterize the capability-validity gap between the educational claims suggested by technical performance and those warranted by the available evidence. Comparing model families within each educational function, we identify three recurring challenge
    
[^106]: 唤醒词化器取证能力：面向多模态大语言模型AI生成图像检测的免训练读出对齐

    Awakening Verbalizer Forensics: Training-Free Readout Alignment for AI-Generated Image Detection in MLLMs

    [https://arxiv.org/abs/2612.49913](https://arxiv.org/abs/2612.49913)

    该论文提出免训练的取证读出对齐方法FRA，通过将取证方向直接编码到MLLM的词汇投影权重中实现AI生成图像检测，无需微调骨干网络即可获得更强的泛化能力。

    

    多模态大语言模型（MLLMs）在AI生成图像检测方面展现出潜力，但现有方法主要通过二分类的真/假监督对其微调，即使加入解释性目标，也容易过拟合于训练中的伪造模式而难以泛化。我们发现冻结的MLLM表征本身已包含可迁移的取证信息，而预训练的词化器（即词汇投影）并未充分利用这些信息。我们提出取证读出对齐，该方法利用真实图像与单一生成器的伪造图像估计带有边界偏移的取证方向，并将其编码到真/假回答词元的词汇投影权重中，无需更新骨干网络，也不涉及任何基于梯度的训练。FRA保持两个回答词元行之间的原始距离与中点不变，使拟合出的边界相对于词汇表中其余词元保持校准。使用相同的训练数据……

    arXiv:2612.49913v1 Announce Type: cross  Abstract: Multimodal large language models (MLLMs) show promise for AI-generated image detection, but existing approaches mainly fine-tune them with binary real/fake supervision that, even with explanatory objectives, easily overfits to training fake patterns and fails to generalize. We find that frozen MLLM representations already contain transferable forensic information that the pretrained verbalizer, \textit{i.e.}, vocabulary projection, does not fully exploit. We introduce Forensic Readout Alignment (FRA), which estimates a forensic direction with a boundary offset using real images and single generator's fake images, and encodes them into the vocabulary projection weights of the real/fake answer tokens, without updating the backbone or any gradient-based training. FRA preserves the original distance and midpoint between the two answer rows, keeping the fitted boundary calibrated against the rest of the vocabulary. Using the same training d
    
[^107]: FUABench：面向托卡马克等离子体直接控制的LLM智能体基准测试

    FUABench: Benchmarking LLM Agents for Direct Tokamak Plasma Control

    [https://arxiv.org/abs/2612.49909](https://arxiv.org/abs/2612.49909)

    本文提出FUABench，首个用于评估LLM智能体在托卡马克模拟器中直接执行闭环等离子体控制能力的基准，涵盖稳态位置形状维持、多X点配置和动态轨迹跟踪等任务，并系统考察了推理投入与交互协议对控制质量的影响。

    

    大语言模型（LLM）驱动的智能体在计算机使用和机器人控制等交互式领域取得了快速进展。相比之下，核聚变中的托卡马克等离子体控制则是一个更具挑战性的前沿领域，AI方法在该领域已取得显著进展。然而，现有方法仍依赖于任务特定的强化学习（RL）方法，LLM智能体能否直接执行闭环等离子体控制尚属空白，且缺乏专门的基准测试。为填补这一空白，我们提出了FUABench，用于评估LLM智能体在托卡马克模拟器中的直接闭环控制能力。该基准涵盖四项任务，包括稳态位置与形状维持、多X点配置以及动态轨迹跟踪，并系统地考察了LLM推理投入程度和LLM-模拟器交互协议对控制质量的影响。

    arXiv:2612.49909v1 Announce Type: new  Abstract: Large language model (LLM)-driven agents have made rapid progress in interactive domains such as computer use and robotic control. In comparison, tokamak plasma control in nuclear fusion represents a far more challenging frontier, where AI methods have already achieved notable advances. However, existing approaches still rely on task-specific reinforcement learning (RL) methods, and whether LLM agents can directly perform closed-loop plasma control remains unexplored and lacks a dedicated benchmark. To address this gap, we introduce FUABench, which evaluates the direct closed-loop control capabilities of LLM agents in the tokamak simulator. The benchmark spans four tasks covering steady-state position and shape maintenance, multi-X-point configuration, and dynamic trajectory tracking, and systematically examines how LLM reasoning effort and LLM-simulator interaction protocols affect control quality. Overall, our evaluation delineates the
    
[^108]: 横跨束搜索，沿路径而行：在生成式推荐中学习于束搜索下存活

    Across the Beam, Along the Path: Learning to Survive Beam Search in Generative Recommendation

    [https://arxiv.org/abs/2612.49878](https://arxiv.org/abs/2612.49878)

    提出 B-Alive 训练目标，通过最大化目标前缀与第 B 优竞争者之间的累积分数瓶颈差距，确保目标物品在生成式推荐的束搜索解码全程存活，并借助轻量代理模型估计剪枝边界、加速解码。

    

    生成式推荐器通过束搜索解码物品的语义标识符来完成检索。交叉熵训练只奖励完整标识符的似然，然而束搜索在每一步最多只保留 B 个存活前缀，因此即使目标物品的整体似然很高，其某个较弱的前缀也可能导致整个目标被剪枝淘汰。我们提出了 B-Alive，一种促进目标路径在整个解码过程中持续存活的训练目标。在每一层解码深度，我们将目标前缀与所有被保留父节点下的第 B 优竞争者进行比较。我们证明，路径上最大的累积分数差距（瓶颈差距）决定了目标是否能够存活。B-Alive 将这一瓶颈差距转化为平滑的路径损失。一个轻量级的代理模型无需额外的主干网络前向传播即可估计剪枝边界，同时还可兼作草稿模型以加速解码。我们证明该损失会产生按 token 加权的交叉熵梯度，并对代理评分引起的权重误差给出了界定。

    arXiv:2612.49878v1 Announce Type: new  Abstract: Generative recommenders retrieve items by decoding their semantic identifiers with beam search. Cross-entropy training rewards the likelihood of the complete identifier. Yet beam search keeps at most $B$ prefixes alive at each step, so a single weak prefix can eliminate a target even when its overall likelihood is high. We introduce B-Alive, a training objective that promotes survival of the target path throughout decoding. At each depth, we compare the target prefix with the $B$-th best competitor across all retained parents. We show that the largest of these cumulative score gaps along the path determines whether the target survives. B-Alive turns this bottleneck gap into a smooth path loss. A lightweight proxy estimates the pruning boundary without an extra backbone pass and doubles as a draft model for faster decoding. We show that the loss yields a token-weighted cross-entropy gradient and bound the weight error from proxy scoring o
    
[^109]: RegBench：面向监管交叉引用推理的源文本基准

    RegBench: Source-Grounded Benchmarks for Regulatory Cross-Reference Reasoning

    [https://arxiv.org/abs/2612.49873](https://arxiv.org/abs/2612.49873)

    提出RegBench基准，通过827个基于DNV船舶规则和巴塞尔III监管条款的专家级问题，评估模型沿长篇监管文件中的交叉引用链完成完整源文本推导的能力，结果揭示前沿模型严格准确率仅17-57%，且随所需上下文范围扩大而显著下降。

    

    受监管领域的合规工作需要跨章节追踪交叉引用，并将由此形成的引用链应用于数值或类别决策。现有基准测试了长文档检索、多跳问答以及基于短法规单元的引用关联检索，但尚无基准能够评估完整的基于源文本的推导过程，即携带具体场景沿交叉引用链穿越长篇监管文件并得出判定结论的全过程。我们提出RegBench，这是一个专门化基准，包含827个专家级问题，这些问题基于来自DNV船舶规则和美国巴塞尔III资本监管规定（12 CFR Part 217）的4,766个原子事实命题构建。前沿系统在DNV上仅达到17-49%的严格准确率，在巴塞尔上为17-57%，且随着所需上下文范围的扩大，性能呈现明显的层级式下降；由第三方厂商提供的独立评审模型保持了42组两两排序中的40组。在保持阅读器不变的情况下，两个已发表的graph-RAG检索器无法（摘要在此处截断）

    arXiv:2612.49873v1 Announce Type: new  Abstract: Compliance work in regulated domains requires tracking cross-references across sections and applying the resulting chain to numeric or categorical decisions. Existing benchmarks test long-document retrieval, multi-hop QA and citation-linked retrieval over short statute units, but none grades the complete source-grounded derivation that carries a scenario along a cross-reference chain through long regulatory documents to a verdict. We introduce RegBench, a specialised benchmark comprising 827 expert-level questions grounded in 4,766 atomic-fact propositions from DNV Ship Rules and the U.S. Basel III capital regulation, 12 CFR Part 217. Frontier systems reach only 17-49% strict accuracy on DNV and 17-57% on Basel, with clear tier degradation as required context scope increases, and an independent judge from a third vendor preserves 40 of 42 pairwise orderings. With the reader held fixed, two published graph-RAG retrievers do not close the 
    
[^110]: DLeap：通过条件上下文检索实现并行投机解码的扩展

    DLeap: Scaling Parallel Speculative Decoding via Conditional Context Retrieval

    [https://arxiv.org/abs/2612.49871](https://arxiv.org/abs/2612.49871)

    DLeap通过将块并行起草重构为“候选召回+并行条件上下文检索”，并利用条件精炼层（CRL）查询缓存上下文，同时实现了投机解码的单次前向并行性与强词元间因果性。

    

    投机解码面临起草并行性与词元间因果性之间的根本矛盾。自回归起草器通过让每个词元以前序词元为条件来保持强因果性，但代价是顺序延迟；而块并行起草器通过独立预测各位置来实现单次前向传播的速度，却导致接受率沿块迅速下降。要同时兼顾两者仍然具有挑战性，因为强因果条件化需要顺序的词元决策，迫使以往的设计要么牺牲并行速度，要么只能采用较弱的依赖关系。我们提出了DLeap，它通过将块并行起草重新表述为候选召回加并行条件上下文检索，同时实现了单次并行性与强因果性。由于一次并行主干前向传播已经在每个位置的紧凑候选池中捕获了大多数目标词元，DLeap的条件精炼层（CRL）查询缓存的上下文……（摘要在此处截断）

    arXiv:2612.49871v1 Announce Type: cross  Abstract: Speculative decoding faces a fundamental tension between drafting parallelism and inter-token causality. Autoregressive drafters preserve strong causality by conditioning each token on preceding ones at the cost of sequential latency, whereas block-parallel drafters achieve single-pass speed by predicting positions independently, causing acceptance to drop rapidly along the block. Bridging both remains challenging because strong causal conditioning requires sequential token decisions, forcing prior designs to sacrifice parallel speed or settle for weak dependencies. We present DLeap, which achieves both single-pass parallelism and strong causality by reformulating block-parallel drafting as candidate recall followed by parallel conditional context retrieval. Because one parallel backbone pass already captures most target tokens in a compact candidate pool per position, DLeap's Conditional Refinement Layer (CRL) queries the cached conte
    
[^111]: CellExam：跨五种单细胞任务评估大型语言模型

    CellExam: Evaluating Large Language Models Across Five Single-Cell Tasks

    [https://arxiv.org/abs/2612.49864](https://arxiv.org/abs/2612.49864)

    CellExam基准测试利用来自18个公开数据集的6,803个问题，评估了十个LLM、两个单细胞基础模型和两个线性模型在五类单细胞任务上的表现，发现最强LLM虽在全部任务上超越随机水平，但线性模型在13个子任务中的9个上仍优于所有LLM。

    

    单细胞研究建立在五种常见分析之上，即细胞注释、细胞间相互作用、扰动、微环境和谱系分析。大型语言模型（LLM）为这些分析提供了一条新途径，因为它们承载着文献中的知识，并能够将一个细胞视为一串基因名称来读取。然而，这些知识通常是对基因的一般性描述（例如它们标记的细胞类型），而分析中的答案往往取决于细胞实际测得的状态。因此，LLM能否执行这些分析以及表现如何尚不清楚。在此，我们提出了CellExam——一个基于18个公开的人类和小鼠数据集、涵盖五种任务、共包含6,803个问题的基准测试，并评估了十个大型语言模型、两个单细胞基础模型和两个线性模型。我们得出四项结论。（1）最优秀的LLM在所有五项任务上都超过了随机选择水平，但在13个子任务中有9个子任务上，一个线性模型的表现领先于所有LLM。（2）LLM的知识价值相当于数百……（原文摘要在此处被截断）

    arXiv:2612.49864v1 Announce Type: new  Abstract: Single-cell studies rest on five common analyses, namely cell annotation, cell-cell interaction, perturbation, microenvironment, and lineage. Large language models (LLMs) offer a new route to these analyses, because they carry the knowledge of the literature and can read a cell as a list of gene names. This knowledge, however, describes genes in general, such as the cell types they mark, whereas the answer in an analysis often depends on the measured state of the cells. It is therefore unclear whether and how well LLMs can carry out these analyses. Here we present CellExam, a benchmark of 6,803 questions in five tasks from 18 public human and mouse datasets, and we evaluate ten LLMs, two single-cell foundation models, and two linear models. We draw four takeaways. (1) The best LLMs exceed random selection in all five tasks, but a linear model is ahead of every LLM in 9 of the 13 subtasks. (2) The knowledge of an LLM is worth hundreds of 
    
[^112]: SingGuard-RSI：具有协同演化框架的统一策略自适应决策护栏

    SingGuard-RSI: A Unified Policy-Adaptive Decision Guardrail with Co-Evolving Harness

    [https://arxiv.org/abs/2612.49854](https://arxiv.org/abs/2612.49854)

    SingGuard-RSI 提出了一个统一的策略自适应安全护栏系统，将 4B 参数决策模型与协同演化框架相结合，并通过快慢两阶段的递归自我改进循环（分别优化策略池和微调基础模型），实现对智能体轨迹的实时准确违规判定。

    

    随着自主智能体在日益复杂的环境中运行，不同的安全策略规范着它们与用户和工具的交互，护栏系统必须在每一步利用可获得的完整交互历史，准确且实时地识别违规行为。我们提出了 SingGuard-RSI，一个面向内容与智能体安全的统一护栏系统。它由 SingGuard-RSI-Base（一个 4B 参数的策略自适应决策模型）与一个协同演化框架组成。对于每个智能体轨迹，该框架会选出适用的格式化安全策略，模型则并行地将轨迹与这些策略进行比对，并对每条策略即时给出判定结果。在递归自我改进循环中，快速演化阶段保持基础模型冻结，通过迭代搜索优化策略池；慢速演化阶段随后冻结框架，并对基础模型进行微调，以纠正策略搜索过程中发现的错误。在通用安全策略下，SingGua…

    arXiv:2612.49854v1 Announce Type: new  Abstract: As autonomous agents operate in increasingly complex environments where different safety policies govern their interactions with users and tools, guardrails must use the full interaction history available at each step to identify prohibited actions accurately and in real time. We introduce SingGuard-RSI, a unified guardrail for content and agent safety. It combines SingGuard-RSI-Base, a 4B policy-adaptive decision model, with a co-evolving harness. For each agent trajectory, the harness selects the applicable formatted safety policies, and the model checks the trajectory against these policies in parallel and returns an instant verdict for each. In the recursive self-improvement loop, fast evolution keeps the base model frozen and optimizes the policy pool through iterative search. Slow evolution then freezes the harness and fine-tunes the base model to correct errors identified during policy search. With general safety policies, SingGua
    
[^113]: 从未配对群体快照中学习共享的连续动力学

    Learning Shared Continuous Dynamics from Unpaired Population Snapshots

    [https://arxiv.org/abs/2612.49838](https://arxiv.org/abs/2612.49838)

    该论文提出多边际潜在动力学（MM-LD）框架，在个体未被追踪、阶段间隔未知、样本未配对的条件下，通过学习使非线性演化遵循单一线性随机过程的共享坐标系，从未配对的群体快照中恢复共享的连续演化动力学，实现匹配评分、相对间隔估计与任意时刻的状态预测。

    

    演化系统通常只能以跨阶段的有序、未配对群体形式被观测，既无法追踪个体，也不知道各阶段之间的时间间隔。跨阶段比较样本会将演化过程与个体差异混杂在一起，然而同样的转变在各个群体间反复发生。我们提出多边际潜在动力学，它学习一种共享坐标系，在该坐标系中非线性演化遵循单一的线性随机过程。其闭式转移可对候选匹配进行评分、根据阶段顺序估计相对时间间隔，并预测任意间隔处的状态。每个中间群体从两侧引导坐标的学习。我们通过这些群体将软匹配链接成最大熵路径分布，并在短与长跨度上拟合单一的共享漂移。由于缺乏真实配对，候选平均会使均值预测向内收缩。从学到的转移中采样可保留每个均值周围的散布以预测群体，而双向……（摘要在此处截断）

    arXiv:2612.49838v1 Announce Type: new  Abstract: Evolving systems are often observed only as ordered, unpaired groups across stages, without tracking individuals or knowing the spacing between stages. Comparing samples across stages mixes evolution with individual differences, yet the same transition acts repeatedly across groups. We propose Multi-Marginal Latent Dynamics (MM-LD), which learns shared coordinates where nonlinear evolution follows one linear stochastic process. Its closed-form transitions score candidate matches, estimate relative intervals from stage order, and predict states at any interval. Each intermediate group guides the coordinates from both sides. We chain soft matches through these groups into a maximum-entropy path distribution and fit one shared drift over short and long spans. Without true pairs, candidate averaging pulls mean predictions inward. Sampling from the learned transitions retains spread around each mean to predict populations, whereas bidirection
    
[^114]: 成功引导的激活转向：提示级预测与同等安全条件下的门控

    Success-Guided Activation Steering: Prompt-Level Prediction and Gating at Matched Safety

    [https://arxiv.org/abs/2612.49823](https://arxiv.org/abs/2612.49823)

    本文提出在提示级用线性探针预先预测激活转向能否纠正模型的拒绝失败，并据此对转向进行门控，从而在保持与始终开启转向同等安全性的同时，显著缓解过度拒绝和能力损失问题。

    

    面向拒绝方向的激活转向能让语言模型拒绝更多有害请求，但若对所有提示都施加转向，模型也会拒绝普通的无害提示。在 H2O-Danube2-1.8B-chat 上，始终开启的转向将本应拒绝提示的连贯拒绝率从 35.2% 提升到 70.7%，但同时也将 OR-Bench 中可回答提示的过度拒绝率从 4.6% 抬升到 43.7%，并使 MMLU 准确率下降 2.65 个百分点。我们探究的问题是：有多少转向决策可以在转向发生之前做出，以及在相同安全水平下，基于预测转向成功率的门控是否优于基于预测有害性的门控。一个作用于提示前向传播的线性探针可以预测转向成功（即模型在未转向时失败、但转向能纠正的情况），AUROC 为 0.659 [0.622, 0.697]；无论是最初生成的六个 token（+0.029 [-0.009, 0.066]），还是对这六个 token 施加转向（+0.001 [-0.029, 0.031]），都未带来可检测的提升。在模型未转向时未能拒绝的 438 个有害提示中，数据尚无法确定该探针能否对这些转向成功案例进行排序……

    arXiv:2612.49823v1 Announce Type: cross  Abstract: Activation steering toward refusal makes a language model decline more harmful requests, and applied to every prompt it also refuses ordinary ones. On H2O-Danube2-1.8B-chat, always-on steering raises coherent refusal of should-decline prompts from 35.2% to 70.7%, raises over-refusal of answerable OR-Bench prompts from 4.6% to 43.7%, and lowers MMLU accuracy by 2.65 percentage points. We ask how much of the decision to steer can be made before steering, and whether gating on predicted steering success beats gating on predicted harmfulness at equal safety. A linear probe on the prompt pass predicts steering success, an unsteered failure that steering corrects, at AUROC 0.659 [0.622, 0.697]; neither the first six generated tokens (+0.029 [-0.009, 0.066]) nor steering them (+0.001 [-0.029, 0.031]) adds a detectable gain. Among the 438 harmful prompts the model fails unsteered, the data do not determine whether this probe ranks those steeri
    
[^115]: Tikhonov 适配器：基于自蒸馏的大语言模型无反向传播适配方法

    Tikhonov Adapters: Backpropagation-Free Adaptation of Large Language Models via Self-Distillation

    [https://arxiv.org/abs/2612.49813](https://arxiv.org/abs/2612.49813)

    该论文提出 Tikhonov 适配器，一种无需反向传播、仅通过前向传播即可闭式求解的轻量级逐层残差适配方法，利用自蒸馏监督信号大幅降低大语言模型适配的内存与时间开销，并在上下文内化和投机解码任务中超越基于梯度的基线方法。

    

    反向传播使得语言模型适配在内存和数据方面的开销远高于推理。然而，许多任务可以采用自蒸馏的方式，即通过冻结模型的两次前向传播即可获得隐藏状态监督信号。我们提出 Tikhonov 适配器，这是一种轻量级的逐层残差分支，仅通过前向传播即可求得闭式解。在无需反向传播的情况下，单一的求解器即可应用于任何以隐藏状态差异形式表达的适配任务，并将内存占用保持在接近推理的水平。测试性能取决于学生状态的谱覆盖范围，而非原始 token 数量。在上下文内化任务中，我们的适配器运行速度最快，峰值内存最多降低 63%，并在大多数基准测试中优于基于梯度的基线方法。在投机解码中，Tikhonov 适配器弥合了免训练探针与经过训练的草稿模型之间的差距。我们的草稿模型优于免训练基线，与梯度下降相比最多可节省 3.4 倍的内存占用和 5.6 倍的时间消耗。

    arXiv:2612.49813v1 Announce Type: new  Abstract: Backpropagation makes language model adaptation far costlier than inference in memory and data. Yet many tasks admit self-distillation, where two forward passes of a frozen model yield hidden-state supervision. We propose Tikhonov adapters, lightweight layer-wise residual branches solved in closed form from forward passes alone. Without backpropagation, a single solver applies to any adaptation task expressed as hidden-state differences and keeps memory close to inference. Test performance tracks the spectral coverage of student states rather than raw token count. In context internalization, our adapters run fastest, cut peak memory by up to 63\%, and outperform gradient-based baselines on most benchmarks. In speculative decoding, Tikhonov adapters bridge training-free probes and trained drafters. Our drafter outperforms training-free baselines, uses up to $3.4\times$ less memory and $5.6\times$ less time than gradient descent.
    
[^116]: 检索还不够：重新思考面向智能体式高层次综合优化的检索增强生成

    Retrieval Is Not Enough: Rethinking Retrieval-Augmented Generation for Agentic High-Level Synthesis Optimization

    [https://arxiv.org/abs/2612.49805](https://arxiv.org/abs/2612.49805)

    该论文系统研究了RAG在智能体式高层次综合优化中的设计，提出一个覆盖分块、索引、检索、生成四个阶段的统一框架，并结合综合反馈揭示检索之外的关键因素如何影响优化结果质量。

    

    检索增强生成正被越来越多地探索用于高层次综合优化，但现有方法通常依赖于固定的RAG流水线，而没有系统地考察检索、生成与综合反馈如何共同影响下游的结果质量。这提出了一个根本性问题：除了简单地检索相关知识之外，究竟是什么让RAG对智能体式HLS优化有效？为此，我们在分块、索引、检索和生成四个关键阶段系统研究了RAG驱动的智能体式HLS优化设计。我们建立了一个统一框架，该框架能够自动构建并向智能体暴露广泛的指令搜索空间，同时引入综合引导的反馈机制，从而可以系统性地评估RAG设计选择和反馈如何影响下游优化效果。为支持这项研究，我们还构建了一个覆盖广泛的HLS优化数据集（摘要原文在此处被截断）。

    arXiv:2612.49805v1 Announce Type: cross  Abstract: Retrieval-augmented generation (RAG) is increasingly explored for high-level synthesis (HLS) optimization, but existing approaches typically rely on fixed RAG pipelines without systematically examining how retrieval, generation, and synthesis feedback jointly affect downstream quality-of-results (QoR). This raises a fundamental question: what makes RAG effective for agentic HLS optimization beyond simply retrieving relevant knowledge? In response, we systematically investigate the design of RAG-driven agentic HLS optimization across four key stages: chunking, indexing, retrieval, and generation. We establish a unified framework that automatically constructs and exposes a broad directive search space to the agent and incorporates synthesis-guided feedback, enabling systematic evaluation of how RAG design choices and feedback influence downstream optimization. To support this investigation, we construct an HLS optimization dataset spanni
    
[^117]: 专家任务教会了 Inkling 什么：面向专业工作的强化学习

    What Expert Tasks Teach Inkling: Reinforcement Learning for Professional Work

    [https://arxiv.org/abs/2612.49801](https://arxiv.org/abs/2612.49801)

    该研究通过对专家撰写的专业任务（医疗、金融、法律、税务与会计）进行以专家评分标准为奖励的强化学习后训练，显著提升了开源模型在长篇职场任务基准 Dayjob 上的通过率，且这种提升能泛化到训练中未见过的工具、时限和评判条件。

    

    专业工作往往取决于请求中未提及的细节，例如患者病历中某一行记录使一次常规出院变得不安全。我们探究在专家撰写的任务上进行强化学习（RL）能在多大程度上提升模型完成此类工作的能力。我们对开源权重模型 Inkling 2 Small 进行后训练，共使用 3,874 个此类任务，为医疗、金融和法律各训练一个模型，为税务和会计训练一个模型，奖励由每个任务的专家评分标准计算得出。在 Dayjob（Surge 推出的长篇职场任务基准）上，一次尝试若满足其任务标准的至少 95%（在法律领域还需通过虚假陈述检查）即视为通过。通过率在医疗领域从 10.1% 提升至 37.2%，金融领域从 14.0% 提升至 24.8%，法律领域从 2.0% 提升至 11.0%，税务领域从 1.2% 提升至 6.4%，会计领域的提升较小且确定性较低（3.6% 至 6.0%）。测试中的工具、时限和标准评判均与训练时不同。在医疗领域，训练使……（摘要在此处截断）

    arXiv:2612.49801v1 Announce Type: new  Abstract: Professional work often turns on a detail that the request does not mention, such as a line in a patient's chart that makes a routine discharge unsafe. We ask how far reinforcement learning (RL) on expert-written tasks improves a model at such work. We post-train Inkling 2 Small, an open-weight model, on 3,874 such tasks, one model each for healthcare, finance, and law and one for tax and accounting, with the reward computed from each task's expert rubric. On Dayjob, Surge's benchmark of long workplace assignments, an attempt passes if it meets at least 95% of its task's criteria and, in law, also survives a check for false statements. The pass rate rises from 10.1% to 37.2% in healthcare, from 14.0% to 24.8% in finance, from 2.0% to 11.0% in law, and from 1.2% to 6.4% in tax, with a smaller and less certain gain in accounting (3.6% to 6.0%). Tools, time limit, and criterion judge all differ from training. In healthcare, training closes 
    
[^118]: 整合式智能体记忆中超越检索指标的决策不稳定性

    Decision instability beyond retrieval metrics in consolidated agent memory

    [https://arxiv.org/abs/2612.49782](https://arxiv.org/abs/2612.49782)

    该论文的核心发现是，检索指标的保持并不等于决策的保持——记忆整合即使令总体检索成功率几乎不变，仍会显著重组检索证据并引发超出正常波动范围的决策不稳定。

    

    语言智能体越来越多地通过整合（压缩）存储的经验来在有限记忆条件下运行，然而整合后的记忆通常仅以相关信息是否仍可被检索出来作为评估标准。我们证明，检索的保持并不意味着记忆所支持的决策也能得到保持。通过一项受控干预实验——在保持目标查询和结果标签不变的情况下，将相同经验分别以原始形式或整合形式存储——我们追踪了记忆整合在从表示到检索再到决策这一路径上的影响。总体检索成功率（两种条件下 Hit@3 均为 87.06%）和下游准确率几乎保持不变。尽管总体上稳定，记忆整合却会显著重组检索到的证据，并产生超出普通重复波动范围的决策变化；在主配置中，跨条件的不一致率比同一记忆下的不一致率高出 5.24 个百分点……

    arXiv:2612.49782v1 Announce Type: new  Abstract: Language agents increasingly consolidate stored experiences to operate under bounded memory, yet consolidated memory is commonly evaluated by whether relevant information remains retrievable. We show that retrieval preservation does not imply preservation of the decisions supported by memory. Using a controlled intervention that holds target queries and outcome labels fixed while storing the same experiences in either original or consolidated form, we trace the effects of consolidation through the representation to retrieval to decision pathway. Aggregate retrieval success (Hit@3 of 87.06% in both conditions) and downstream accuracy remain nearly unchanged. Despite this aggregate stability, consolidation substantially reorganizes retrieved evidence and produces decision changes beyond ordinary repeat variability, with cross-condition disagreement exceeding same-memory disagreement by 5.24 percentage points in the primary configuration ac
    
[^119]: Cryomni：基于自监督学习的冷冻电镜基础模型

    Cryomni: Cryo-EM Foundation Model Using Self-Supervised Learning

    [https://arxiv.org/abs/2612.49778](https://arxiv.org/abs/2612.49778)

    Cryomni 是一个通过自监督三维掩码自编码在约 2.2 万张实验冷冻电镜密度图上预训练的冷冻电镜基础模型，其可迁移表征经微调后可支持原子、氨基酸和蛋白质二级结构检测等多种下游任务。

    

    冷冻电镜密度图为结构检测和自动化模型构建提供了三维结构信息的重要来源，但大多数深度学习方法都是针对特定下游任务或建模流程开发的。从实验密度图中学习到的表征在这些任务之间的迁移效果仍不清楚。本文提出了 Cryomni，一种冷冻电镜基础模型，可直接从实验密度图中学习分子结构的可迁移表征。Cryomni 使用自监督三维掩码自编码方法，在约 22,000 张报道分辨率为 1-10 埃的实验冷冻电镜密度图上进行了预训练。预训练模型能够捕获局部密度模式及其更广泛的结构背景，并通过任务特定的微调支持一系列下游任务。首先，Cryomni 改进了原子、氨基酸、蛋白质二级结构的检测……

    arXiv:2612.49778v1 Announce Type: new  Abstract: Cryo-electron microscopy (cryo-EM) density maps provide a common source of three-dimensional structural information for structure detection and automated model building, but most deep learning methods are developed for a specific downstream task or modeling workflow. How well representations learned from experimental density maps transfer across these tasks remains unclear. Here we present Cryomni, a cryo-EM foundation model that learns transferable representations of molecular structure directly from experimental density maps. Cryomni was pretrained using self-supervised 3D masked autoencoding on approximately 22,000 experimental cryo-EM maps with reported resolutions of 1-10 angstroms. The pretrained model captures local density patterns and their broader structural context, supporting a range of downstream tasks through task-specific fine-tuning. First, Cryomni improved the detection of atoms, amino acids, protein secondary structures
    
[^120]: Timetable：基于效率上下文的大语言模型智能体服务系统

    Timetable: Serving LLM Agents with Efficiency Contexts

    [https://arxiv.org/abs/2612.49771](https://arxiv.org/abs/2612.49771)

    Timetable提出基于“效率上下文”抽象的LLM智能体服务系统，利用服务引擎本身运行着生成动作的模型这一独特优势来预判动作持续时间，从而在会话暂停期间智能管理KV缓存，化解前缀命中率与并发度之间的权衡。

    

    大语言模型智能体已从短期的固定工具工作流，发展为在大型上下文上综合执行任意动作的长时程会话。在对话轮次之间，已执行的动作会在GPU内存中留下闲置的KV缓存，而其他会话只能等待。这迫使系统在前缀命中率与并发度之间做出艰难权衡，且该权衡取决于暂停时长。主流服务系统缺乏对暂停状态的可见性，通过按最近使用情况淘汰缓存来优先接纳等待请求，虽然实现了高并发，却牺牲了命中率和延迟。动作感知系统则按动作类型估计暂停时长，并在暂停时固定或丢弃整个会话，这种方式在面对新组合的命令和依赖状态的重新运行时表现不佳，同时仍会阻塞新到达的请求或丢失前缀缓存。我们提出了Timetable，一个围绕“效率上下文”抽象构建的大语言模型智能体服务系统。我们的关键洞察在于，服务引擎运行着生成每个动作的模型，因而能够预判动作的持续时间……

    arXiv:2612.49771v1 Announce Type: cross  Abstract: LLM agents have shifted from short, fixed-tool workflows to long-horizon sessions that synthesize arbitrary actions over large contexts. Between turns, actions leave idle KV caches in GPU memory while other sessions wait. This forces a hard trade-off between prefix hit rate and concurrency that depends on pause duration. Popular serving systems lack pause visibility and prioritize admitting waiting requests by evicting caches by recency, achieving high concurrency but sacrificing hit rate and latency. Action-aware systems estimate pauses by action type and pin or discard whole sessions at pause time, failing on newly composed commands and state-dependent reruns while still stalling arrivals or losing prefixes.   We propose Timetable, a serving system for LLM agents built around an abstraction, efficiency context (eCtx). Our key insight is that the serving engine runs the model that wrote each action, providing foresight into action dur
    
[^121]: 面向长时程目标条件强化学习的中间目标知情评分器

    Intermediate-Goal-Informed Scorer for Long-Horizon Goal-Conditioned RL

    [https://arxiv.org/abs/2612.49737](https://arxiv.org/abs/2612.49737)

    本文提出中间目标知情评分器（IGIS），通过利用中间目标信息学习更具区分性的动作评分表示，解决了长时程目标条件强化学习中难以可靠区分哪些原始动作对遥远目标有用的问题，同时避免了分层方法的额外复杂性。

    

    长时程目标条件强化学习面临一个核心挑战：如何可靠地区分哪些原始动作对遥远目标是有用的。随着目标变得更加遥远，动作之间的差异相对于估计噪声可能变得微弱，使得原始动作的区分变得愈发困难。以往的研究主要通过两类方法来应对这一挑战：一类是使用中间目标的分层方法，另一类是学习长时程价值或目标达成关系的扁平方法。然而，分层方法会引入额外的复杂性，而扁平方法中准确的长时程估计并不一定能保证对原始动作的有效区分。为解决这一挑战，我们提出了中间目标知情评分器（IGIS），它学习一种更具区分性的表示来对原始动作进行评分。IGIS 从状态-动作和状态-目标表示构建目标条件动作评分器……

    arXiv:2612.49737v1 Announce Type: cross  Abstract: Long-horizon goal-conditioned reinforcement learning faces a central challenge in reliably distinguishing which primitive actions are useful for distant goals. As the goal becomes more distant, action-dependent differences can become weak relative to estimation noise, making primitive-action discrimination increasingly difficult. Prior work has addressed this challenge through hierarchical methods using intermediate goals and flat methods learning long-horizon values or goal-reaching relations. However, hierarchical methods introduce additional complexity, while accurate long-horizon estimation in flat methods does not necessarily ensure effective primitive-action discrimination. To address this challenge, we propose the Intermediate-Goal-Informed Scorer (IGIS), which learns a more discriminative representation for primitive-action scoring. IGIS constructs a goal-conditioned action scorer from state-action and state-goal representation
    
[^122]: SURF：面向十亿规模链接预测、基于图基础模型的高表现力结构自适应方法

    SURF: Expressive Structural Adaptation for Billion-Scale Link Prediction with Graph Foundation Models

    [https://arxiv.org/abs/2612.49730](https://arxiv.org/abs/2612.49730)

    SURF通过预计算全邻域节点签名、轻量级关系条件结构算子和分数融合来增强预训练图Transformer骨干，在保持高效索引检索的同时解决了邻域采样丢失结构证据、相似度读取受限和跨关系负迁移三大瓶颈，实现十亿规模的链接预测。

    

    在现实世界的推荐系统中，链接预测通常以检索的形式呈现：从海量候选集中识别相关的物品或实体。图基础模型（GFMs）能够在不同的关系、任务和图域之间共享预测知识，但必须在捕捉多样化的结构链接模式的同时，保持高效的索引检索能力。我们识别出检索兼容型GFMs中的三个瓶颈：邻域采样可能丢弃具有预测价值的结构证据；标准的相似度读取方式限制了其应用；共享的结构机制在跨关系使用时可能产生负迁移。我们提出了SURF，该方法通过预计算的全邻域节点签名、轻量级的关系条件结构算子以及分数融合，对预训练的图Transformer骨干网络（默认为HGT）进行增强。每个领域-关系任务无需更新共享骨干网络即可适应并组合结构证据……

    arXiv:2612.49730v1 Announce Type: cross  Abstract: In real-world recommendation systems, link prediction often takes the form of retrieval: identifying relevant items or entities from massive candidate populations. Graph Foundation Models (GFMs) can share predictive knowledge across relationships, tasks, and graph domains, but must capture diverse structural linking patterns while preserving efficient indexed retrieval. We identify three bottlenecks in retrieval-compatible GFMs: neighborhood sampling can discard predictive structural evidence, standard similarity readouts restrict its use, and shared structural mechanisms can suffer negative transfer across relationships. We introduce SURF, which augments a pretrained graph-transformer backbone (HGT by default) with precomputed full-neighborhood node signatures, lightweight relation-conditioned structural operators, and score fusion. Each domain-relationship task adapts and combines structural evidence without updating the shared backb
    
[^123]: SMART：低维材料中相互作用电子的可验证大语言模型代理计算

    SMART: Verifiable LLM-Agent Calculations for Interacting Electrons in Low-Dimensional Materials

    [https://arxiv.org/abs/2612.49673](https://arxiv.org/abs/2612.49673)

    SMART框架通过书面规范、经过测试的数值例程以及强制性的运行时物理与数值检查，使大语言模型编程代理能够可靠且可验证地完成低维材料中相互作用电子的自洽Hartree-Fock计算，将任务成功率从76%提升至94%。

    

    对相互竞争的电子相进行系统研究，通常需要在多样化的多体哈密顿量范围内适配和验证数值实现。大语言模型代理为自动化这些任务提供了一条有前景的途径，但即便是完整运行并收敛的计算，也可能解决的是错误的物理问题。我们提出了SMART，这是一个框架：编程代理基于书面规范和经过测试的数值例程开展工作，同时运行时钩子强制执行物理和数值检查，并要求代理记录结果以供独立审查。作为测试用例，我们针对低维材料的自洽Hartree-Fock计算，在四种数值表示下实现了SMART，并使用七个大语言模型在七个基准问题上进行了测试。在六个固定参数问题上的900次尝试中，SMART将任务成功率从76%提升至94%，并将机器可验证……（原文摘要在此处截断）

    arXiv:2612.49673v1 Announce Type: cross  Abstract: Systematic studies of competing electronic phases often require adapting and validating numerical implementations across a diverse range of many-body Hamiltonians. Large language model agents offer a promising route to automating these tasks, but even a calculation that runs to completion and converges may solve the wrong physical problem. We introduce SMART, a framework in which coding agents work from written specifications and tested numerical routines, while runtime hooks enforce physical and numerical checks and require agents to record the results for independent review. As a test case, we implement SMART for self-consistent Hartree-Fock calculations of low-dimensional materials in four numerical representations and test it with seven large language models on seven benchmark problems. Across 900 attempts on the six fixed-parameter problems, SMART increases the task success rate from 76% to 94% and the fraction of machine-verifiab
    
[^124]: 面向网络智能体的进度感知动作生成与选择

    Progress-Aware Action Generation and Selection for Web Agents

    [https://arxiv.org/abs/2612.49652](https://arxiv.org/abs/2612.49652)

    提出MAPLE方法，通过元计划引导动作的生成与选择，使网络智能体具备任务进度感知能力，从而避免跳步和轨迹摇摆，在多样化网络基准上显著超越现有最先进框架。

    

    尽管大语言模型近期取得了诸多进展，最先进的网络智能体在多样化的网络环境中仍存在高失败率，表现落后于人类。我们将这一局限归因于缺乏对任务进度显式感知的贪心推理，即智能体不清楚哪些关键步骤已经完成、哪些尚未完成。这常常导致智能体跳过关键步骤，或产生不连贯且反复摇摆的执行轨迹。为解决这一问题，我们提出了MAPLE，这是一种简单而有效的附加方法，通过元计划引导的动作生成与选择机制。MAPLE使网络智能体能够追踪任务进度，并选择与剩余子任务相一致的动作。在多样化网络基准上的实验表明，MAPLE通过缓解因缺乏进度意识而导致的常见失败，显著超越了以往最先进的网络智能体框架。代码已在 https://github.com/naver-ai/MAPLE 开源。

    arXiv:2612.49652v1 Announce Type: new  Abstract: Despite recent advances in large language models, state-of-the-art web agents still suffer from high failure rates and lag behind human performance in diverse web environments. We attribute this limitation to greedy reasoning without explicit awareness of task progress, i.e., which essential steps have been completed and which remain. This often leads agents to skip key steps or produce incoherent and oscillatory trajectories. To address this, we propose MAPLE, a simple yet effective add-on method with MetA-PLan guided action generation and sElection. MAPLE enables web agents to track progress and select actions aligned with the remaining subtasks. Experiments across diverse web benchmarks show that MAPLE substantially outperforms previous state-of-the-art web agent frameworks by mitigating common failures caused by the lack of progress awareness. Code is available at https://github.com/naver-ai/MAPLE.
    
[^125]: 系统—规格对齐问题：人工智能体能力的形成、评估与保证

    The System--Specification Alignment Problem: Forming, Assessing, and Warranting Competence in Artificial Agents

    [https://arxiv.org/abs/2612.49639](https://arxiv.org/abs/2612.49639)

    该论文提出“系统—规格对齐问题”，将人工智能体能力的形成、评估与证据保证统一为一个建构性设计问题，并给出“形成、评估、保证”三项证据要求，以及“影响设计决策的证据会并入形成过程”的迭代再设计原则。

    

    一个人工智能体通过构成它的整个系统获得能力，而支持该能力的证据同样依赖于这个系统。我们将“系统—规格对齐问题”引入为一个建构性的设计问题：给定预期的能力及其必须成立的条件，设计并迭代修订整个系统——从环境、学习过程到评估——使其培养出具备该能力的智能体，并提供足以支持关于智能体获得了何种能力的声明的证据。三个要求约束该证据：形成报告形成过程在独立运行中产出了什么；评估将某一测量的每种解释与竞争性解释进行对照检验；保证将每个声明限定在这些解释所能支持的范围内。由于系统是分轮次构建的，有一条原则支配重新设计：为设计决策提供依据的证据会成为形成过程的一部分，因此随之而来的声明是……（原文摘要在此处截断）

    arXiv:2612.49639v1 Announce Type: new  Abstract: An artificial agent acquires competence through the entire system that forms it, and the evidence for that competence depends on the same system. We introduce the System--Specification Alignment Problem (SSAP) as a constructive design problem: given an intended competence and the conditions under which it must hold, design and iteratively revise the entire system---from environment and learning procedure to assessment---so that it forms agents with that competence and provides evidence warranting claims about what they acquired. Three requirements govern that evidence: Form reports what formation produces across independent runs, Assess tests each interpretation of a measurement against rival explanations, and Warrant limits each claim to what those interpretations support. Because the system is built in rounds, one principle governs redesign: evidence that informs a design choice becomes part of formation, so the claim that follows is t
    
[^126]: BPEByte：在分层字节级语言模型中复用BPE词表先验以实现鲁棒的补丁划分

    BPEByte: Reusing BPE Vocabulary Priors for Robust Patching in Hierarchical Byte-Level Language Models

    [https://arxiv.org/abs/2612.49633](https://arxiv.org/abs/2612.49633)

    BPEByte将预训练BPE词表仅作为统计先验复用，通过OnlineBPE解析器在字节trie上以O(1)的CPU开销因果地确定补丁边界，使分层字节级语言模型无需神经解析器或脆弱的启发式规则即可获得对扰动鲁棒且高效的补丁划分。

    

    现代语言模型使用字节对编码（BPE）词元同时作为输入与预测单元，这使其行为依赖于特定分词器的切分方式，并导致对提示词边界和字符级扰动十分敏感。分层字节级模型通过直接处理原始字节并将其分组为补丁进行全局处理，从而避免了这一问题。然而，这类模型通常要么采用基于隐状态的学习型解析器，要么采用基于空格的启发式规则来确定补丁边界：前者需要一次神经网络的额外前向计算才能确定边界，后者在扰动下十分脆弱，且在没有词分隔符的情况下无法定义。作为替代方案，我们提出了BPEByte，这是一种将预训练BPE词表仅作为补丁边界的统计先验加以复用的字节级语言模型。其解析器OnlineBPE在基于该词表构建的字节trie树上进行遍历，并以因果方式确定边界，每个……仅需O(1)的CPU开销。（注：原文摘要在此处被截断）

    arXiv:2612.49633v1 Announce Type: new  Abstract: Modern language models use Byte Pair Encoding (BPE) tokens as both input and prediction units, which makes their behavior depend on tokenizer-specific segmentation and causes sensitivity to prompt boundaries and character-level perturbations. Hierarchical byte-level models avoid this issue by operating on raw bytes while grouping them into patches for global processing. However, they typically place patch boundaries either from learned parser based on hidden states or heuristic rules based on whitespace. The former requires a neural forward pass to determine boundaries, whereas the latter is brittle under perturbation and undefined without word delimiters. As an alternative, we introduce BPEByte, a byte-level language model that repurposes a pretrained BPE vocabulary solely as a statistical prior for patch boundaries. Its parser, OnlineBPE, walks a byte trie built from this vocabulary and commits boundaries causally with O(1) CPU work pe
    
[^127]: ReCast：利用三个输入压缩循环检查点

    ReCast: Compressing Recurrent Checkpoints with Three Inputs

    [https://arxiv.org/abs/2612.49620](https://arxiv.org/abs/2612.49620)

    ReCast通过从短卷积已存储的三个输入预测循环矩阵并利用学习到的测量值进行校正，将循环检查点存储减少40%，在保持基线精度的同时显著提升了容量受限场景下的吞吐量和延迟表现。

    

    混合语言模型必须在每个缓存分支点恢复循环矩阵。我们提出了ReCast，一种检查点编解码器，它从该层短卷积已经存储的三个输入来预测这一矩阵。学习到的测量值会对预测进行校正，并采用自适应的逐头缩放机制和对离群值的稀疏保护。在Qwen3.5-2B模型的320个保留请求上，ReCast-3相比双轴四比特量化器减少了40%的循环存储（1.50 MiB 对比 2.50 MiB），并将平均总变差降低29.6%。它使测得的下一词元准确率保持在基线0.12个百分点以内，同时将与原模型首选词元的一致性提高1.02个百分点。对于大型检查点池，ReCast-KV通过重放从注意力键和值中推断出的更长历史，进一步降低了平均总变差。在2.5 GiB容量受限的评分队列中，ReCast-3将吞吐量提高5.4%，并将p95延迟从388毫秒降至362毫秒。

    arXiv:2612.49620v1 Announce Type: new  Abstract: Hybrid language models must recover a recurrent matrix at each cached branch point. We introduce ReCast, a checkpoint codec that predicts this matrix from the three inputs already stored for the layer's short convolution. Learned measurements correct the forecast, with adaptive per-head scales and sparse protection for outliers. On 320 held-out requests with Qwen3.5-2B, ReCast-3 uses 40% less recurrent storage than a two-axis four-bit quantizer (1.50 vs. 2.50 MiB) and lowers mean total variation by 29.6%. It keeps measured next-token accuracy within 0.12 percentage points of the baseline and improves agreement with the original model's top token by 1.02 points. For large checkpoint pools, ReCast-KV further reduces mean total variation by replaying a longer history inferred from attention keys and values. In a capacity-constrained scoring queue at 2.5 GiB, ReCast-3 increases throughput by 5.4% and reduces p95 latency from 388 to 362 ms.
    
[^128]: PanAgretti：面向智能体AI服务的面板级计算基底

    PanAgretti: A Panel-Scale Computing Substrate for Agentic AI Serving

    [https://arxiv.org/abs/2612.49614](https://arxiv.org/abs/2612.49614)

    PanAgretti是一种在600mm×600mm玻璃面板上集成计算与内存的异构架构，通过无交换机全光互连、路由感知供电和面板级会话管理等协同设计，为智能体LLM服务实现了最高7.7倍于NVLink系统的解码加速。

    

    智能体大语言模型（LLM）服务需要不断增长的模型权重容量和持久会话状态容量，同时保持低响应延迟。要满足这些需求，既需要更大的集成面积，也需要在其上实现高效通信。我们提出PanAgretti，这是一种异构架构，在600mm×600mm的玻璃面板上集成计算与内存资源，并配备了专门用于预填充（prefill）和解码的节点。我们协同设计了无交换机的全光all-to-all数据链路和路由感知的供电方案，以提供低延迟和高带宽，同时按路由校准激光发射功率以降低激光光源功耗。针对面板优化的会话恢复和动态会话再平衡机制可加速KV缓存传输并管理不断变化的负载。PanAgretti相比基于NVLink的系统实现了最高7.7倍的解码加速，相比晶圆级硅中介层系统实现了2.3倍的提升。

    arXiv:2612.49614v1 Announce Type: cross  Abstract: Agentic large language model (LLM) serving requires growing capacity for model weights and persistent session state while maintaining low response latency. Meeting these demands requires both a larger integration footprint and efficient communication across it. We propose PanAgretti, a heterogeneous architecture that integrates compute and memory resources on a $600~\mathrm{mm} \times 600~\mathrm{mm}$ glass panel, with specialized nodes for prefill and decoding. We co-design a switch-free all-to-all optical datalink and route-aware power provisioning to deliver low latency and high bandwidth while calibrating launch power per route to reduce laser source power. Panel-optimized session recovery and dynamic session rebalancing accelerate KV-cache transfers and manage changing loads. PanAgretti achieves up to $7.7\times$ decoding speedup over an NVLink-based system and $2.3\times$ over a wafer-scale silicon-interposer system.
    
[^129]: 竞争性智能体购物可能损害消费者利益

    Competitive Agentic Shopping May Hurt Consumers

    [https://arxiv.org/abs/2612.49572](https://arxiv.org/abs/2612.49572)

    论文通过建模卖方对LLM购物智能体的策略性访问控制与定价行为，揭示出竞争性智能体购物可能因限制产品比较、推高价格并造成匹配机会损失而使消费者利益受损。

    

    LLM购物智能体可以帮助消费者发现产品、评估产品适配度，并越来越多地代表消费者进行购买。然而，我们表明，当卖方策略性地决定是否授予智能体访问权限并据此定价时，这些智能体未必会使消费者受益。我们建模了一个知名卖家与一个较不知名卖家之间的竞争，比较了两种模式：协助模式（智能体为消费者提供建议）与委托模式（智能体代表消费者选择并购买产品）。卖方的访问决策决定了智能体能够提供哪些信息，以及在委托模式下能够购买哪些产品。卖方可能拒绝授予访问权限，以限制产品比较并缓和价格竞争；而更好的适配信息会增加消费者感知到的产品差异化，同样可能削弱竞争。由此导致的价格上涨和错失的匹配机会，可能超过智能体带来的信息收益，使消费者相比没有智能体的情况至少不会更好。

    arXiv:2612.49572v1 Announce Type: cross  Abstract: LLM shopping agents can help consumers discover products, assess product fit, and increasingly purchase on their behalf. However, we show that they need not benefit consumers when sellers strategically choose whether to grant agents access and then set prices accordingly. We model competition between a well-known and a lesser-known seller, comparing assistance mode, where agents advise consumers, with delegation mode, where agents select and purchase products on consumers' behalf. Sellers' access decisions determine what information agents can provide and, under delegation, which products they can purchase. Sellers may withhold access to limit product comparison and soften price competition, while better fit information increases perceived product differentiation and can also weaken competition. The resulting higher prices and lost matching opportunities can outweigh the agent's informational benefits. Consumers are weakly worse off th
    
[^130]: Noemia：人机语音对话中非对称多模态锚定的共享思维空间

    Noemia: A Shared Thought Space for Asymmetric Multimodal Grounding in Human--AI Voice Dialogue

    [https://arxiv.org/abs/2612.49550](https://arxiv.org/abs/2612.49550)

    该论文提出“非对称多模态锚定”概念并设计了系统Noemia——人类用语音和指点、AI用语音配合持久共享的讨论地图进行交流——实验表明该系统显著提升了用户对讨论结构的把握、回溯要点、指示性指涉及相关信息获取能力，但也带来了更多的干扰与信息过载。

    

    随着AI交互界面从文本转向语音对话，它们通常为对话双方提供相同的单一交替语音通道。我们认为这低估了机器的优势。我们提出了“非对称多模态锚定”：人类通过说话和指点进行交流，而AI则将语音与一个持久的、共享的讨论地图相结合。Noemia呈现概念、要点和检索到的参考资料，视觉更新与用户已听到的内容节奏同步。用户的光标锚定“这篇论文”，而AI则高亮其指涉对象。在一项被试内实验（N=18）中，将该集成系统与语音加转录的基线系统进行比较，参与者报告称对讨论结构的把握显著更好、更容易回溯先前的要点、更容易进行指示性指涉、更容易获取相关信息，但同时也报告了显著更多的干扰和信息过载；感知注意力对齐则无显著差异。

    arXiv:2612.49550v1 Announce Type: cross  Abstract: As AI interfaces shift from text to spoken conversation, they often give both parties the same single channel of alternating voices. We argue that this underuses machines' strengths. We propose asymmetric multimodal grounding: humans speak and point, while the AI combines speech with a persistent, shared discussion map. Noemia renders concepts, key points, and retrieved references, with visual updates paced to what users have heard. The user's cursor grounds ``this paper,'' while the AI highlights its referents. In a within-subjects study (N=18) comparing the integrated system with a voice-and-transcript baseline, participants reported a significantly better perceived grasp of discussion structure, easier return to earlier points, easier deictic referencing, and better access to related information, but also significantly more distraction and information overload; perceived attentional alignment did not differ significantly. The attent
    
[^131]: 牛顿计量学：在应用科学领域对AI智能体进行基准测试

    Newtonometry: Benchmarking AI Agents on Applied Science

    [https://arxiv.org/abs/2612.49532](https://arxiv.org/abs/2612.49532)

    该论文提出了Newtonometry基准，包含41个由一线科学家和工程师编写、且大多含有错误或误导性数据的应用科学任务，测试表明最佳AI智能体通过率仅40.7%、中位数仅5.3%，揭示了当前AI智能体在真实应用科学任务上的能力仍十分有限。

    

    我们推出了Newtonometry（牛顿计量学），这是一个包含41个应用科学任务的基准测试，涵盖从工程、化学到经济学等领域，所有任务均由一线科学家和工程师编写。每个任务由一个请求和一组文件（如数据、图纸、代码和电子邮件）组成，且大多数文件夹中存在错误或具有误导性的内容。一个智能体裁判会根据作者的评分标准检查完成的工作，只有满足至少95%的标准才算通过。在36个模型配置中，得分最高的GPT 6.3 Astra通过了40.7%的尝试，而中位数模型的通过率仅为5.3%。其中有10个任务没有任何模型通过。在我们完整发布的两个任务中，领先的模型通常能发现数据中的问题，但仍有一些模型直接使用了这些数据。其余39个任务被保留不公开，以防止排行榜受到数据污染。

    arXiv:2612.49532v1 Announce Type: new  Abstract: We introduce Newtonometry, a benchmark of 41 applied-science tasks, from engineering and chemistry to economics, written by practicing scientists and engineers. Each task pairs a request with a folder of files such as data, drawings, code, and emails, and in most of the folders something is wrong or misleading. An agentic judge checks the finished work against the author's rubric, and an attempt passes only if it meets at least 95% of the criteria. Across 36 model configurations, the top-scoring one, GPT 6.3 Astra, passes 40.7% of its attempts and the median passes 5.3%. Ten of the tasks have no recorded pass. On the two tasks that we release in full, the leading models usually notice what is wrong with the data, but some use it anyway. The other 39 are held out to protect the leaderboard from contamination.
    
[^132]: 运动中的推理：用于LLM引导的驾驶中断恢复的假设-证据-决策框架

    Reasoning in Motion: A Hypothesis-Evidence-Decision Harness for LLM-Guided Recovery from Driving Disruptions

    [https://arxiv.org/abs/2612.49521](https://arxiv.org/abs/2612.49521)

    该论文提出假设-证据-决策（HED）框架，通过将LLM的场景解读与运行时监控分离，使框架能够在不额外调用LLM的情况下持续用新观测检验假设、并在假设被推翻时自动更新决策，从而帮助自动驾驶车辆从交通事故、施工区域等交通中断中自主恢复。

    

    自动驾驶车辆可能在交通事故、施工区域和临时交通管制等交通中断情况下停滞不前。大型语言模型（LLM）可以解读这些中断情况并提出恢复策略，但现有的LLM智能体通常需要再次调用模型，才能随着场景演变重新审视其解读。我们提出了假设-证据-决策（HED）框架，该框架将解读与监控分离：LLM负责解读场景，而框架——即连接模型与观测和动作的运行时系统——在无需调用模型的情况下，持续根据新的观测数据检验该解读。LLM提出关于场景的假设，说明哪些观测结果会支持或反驳这些假设，并将每个候选决策与其所依据的假设关联起来。该框架在整个恢复过程中评估这些假设，当所依据的假设被反驳时更新其决策，并且仅在（原文摘要在此处截断）时才再次调用LLM。

    arXiv:2612.49521v1 Announce Type: cross  Abstract: Autonomous vehicles may stall at traffic disruptions such as crashes, work zones, and temporary traffic control. Large language models (LLMs) can interpret these disruptions and propose recovery strategies, but existing LLM agents typically need another model call to re-examine an interpretation as the scene evolves. We present the Hypothesis-Evidence-Decision (HED) harness, which separates interpretation from monitoring: the LLM interprets the scene, while the harness, the runtime that connects the model to observations and actions, continuously checks that interpretation against new observations without calling the model. The LLM proposes hypotheses about the scene, states which observations would support or refute them, and links each candidate decision to the hypotheses it assumes. The harness evaluates these hypotheses throughout the recovery, updates its decision when an assumed hypothesis is refuted, and calls the LLM again only
    
[^133]: 环境生成有多忠实？LLM构建基准中的共性漂移

    How Faithful Is Environment Generation? Shared Drift in LLM-Built Benchmarks

    [https://arxiv.org/abs/2612.49496](https://arxiv.org/abs/2612.49496)

    该研究提出用“漂移”（与维护版本基准判定结果的偏差）在无需人工标注的情况下衡量LLM生成评估环境的忠实度，发现不同模型构建的环境存在共同的系统性偏差——八个模型仅相当于约1.5个独立构建者、多数投票无效，且当求解器依据这些有偏差的判定结果进行迭代优化时，漂移的影响会被显著放大。

    

    LLM智能体在被评估和训练的环境中将其尝试转化为判定结果，而构建这些环境的工作正越来越多地交由智能体共同完成。一个生成的环境可能运行无误，却奖励其作者从未打算奖励的行为，而这一点很少被检查。我们探究环境生成的忠实度如何。我们将每个基准的维护版本作为参照，把与该参照判定结果的任何差异称为“漂移”，从而使我们能够在无需人工标注的情况下测量忠实度。来自六家厂商的八个模型构建了六种类型的14个环境，涵盖从工具使用应用、硬件设计到形式化数学等领域，这些构建出的环境对13,409个保留答案进行了判定。构建者会朝同一方向漂移：这八个模型大约只相当于1.5个独立构建者，因此任何多数投票都无法胜过最好的单个构建者。仅使用一次时，生成的环境很少对求解器的得分产生显著影响，但当求解器依据其判定结果进行迭代优化时，某些……

    arXiv:2612.49496v1 Announce Type: new  Abstract: LLM agents are evaluated and trained in environments that turn their attempts into verdicts, and building these environments is increasingly shared with agents. A generated environment may run without error yet reward behavior that its authors never intended, and this is rarely checked. We ask how faithful environment generation is. We take the maintained version of each benchmark as the reference and call any difference from its verdicts drift, which lets us measure fidelity without human labels. Eight models from six vendors build 14 environments of six kinds, from tool-use apps to hardware design and formal mathematics, and their builds judge 13,409 held-out answers. Builders drift together: the eight count as about one and a half independent ones, so no majority vote beats the best builder alone. Used once, a generated environment rarely has a significant effect on how solvers score, but when solvers refine against its verdicts, some
    
[^134]: 使用马尔可夫模型量化LLM推理中提示诱导的结构不确定性：临床抑郁症检测案例研究

    Quantifying Prompt-Induced Structural Uncertainty in LLM Reasoning with Markov Models: A Case Study in Clinical Depression Detection

    [https://arxiv.org/abs/2612.49431](https://arxiv.org/abs/2612.49431)

    本文提出一种基于经验马尔可夫抽象的框架，通过离散语义类别间的转移来量化提示策略对LLM推理结构产生的不确定性，并以临床抑郁症检测为案例进行验证。

    

    大语言模型（LLM）在重复的随机推理过程中可以生成不同的推理轨迹，而提示策略可以重塑其结构。然而，提示方法的评估通常聚焦于准确率或F1等输出层面的指标，对于生成推理结构中由提示诱导的不确定性揭示甚少。我们提出了一种经验性马尔可夫抽象方法，通过离散语义类别之间的转移来刻画可观测的、模型生成的推理轨迹中的结构变化。这种描述性表示并不假设底层的自回归生成机制在这些类别上是马尔可夫的。该框架表征了提示条件下的转移多样性、轨迹长度、递归性、有限样本结构变异性以及不同策略间的分歧，而不将这些量解释为模型置信度或潜在的认知不确定性。在DAIC-WOZ临床抑郁症检测数据集上的案例研究（摘要在此处截断）

    arXiv:2612.49431v1 Announce Type: new  Abstract: Large Language Models (LLMs) can generate different reasoning traces under repeated stochastic inference, while prompting strategies can reshape their structure. Yet prompting evaluations typically focus on output-level metrics such as accuracy or F1, revealing little about prompt-induced uncertainty in generated reasoning structure. We propose an empirical Markovian abstraction to characterize structural variation in observable, model-generated rationale traces through transitions between discrete semantic categories. This descriptive representation does not assume that the underlying autoregressive generation mechanism is Markovian over those categories. The framework characterizes prompt-conditioned transition diversity, trajectory length, recurrence, finite-sample structural variability, and inter-strategy divergence without interpreting these quantities as model confidence or latent epistemic uncertainty. On the DAIC-WOZ clinical in
    
[^135]: SAGEflex：一个可扩展的基于智能体的电网边缘灵活性平台

    SAGEflex: A Platform for Scalable Agent-based Grid-Edge Flexibility

    [https://arxiv.org/abs/2612.49421](https://arxiv.org/abs/2612.49421)

    SAGEflex是一个基于开源JAX构建的加速器无关平台，通过可扩展的多层级电网结构和仿真与学习联合编译，将GPU吞吐量提升最高14.2倍，并在3,000个智能体规模下比EPyMARL快626-819倍，从而支持百万级电网边缘灵活设备的协调。

    

    为了在不进行耗时且资本密集型电网加固的前提下，应对日益增长的可变可再生能源发电与电力需求，协调正接入电网的数百万灵活电网边缘设备至关重要。这必须在高度不确定性以及非线性、非凸的交流（AC）潮流约束下完成。多智能体学习支持可扩展的在线执行，但离线训练和开发需要反复仿真，而现有的学习平台并不支持百万设备规模的电网边缘协调。我们提出了SAGEflex，一个基于开源JAX构建的、与加速器无关的平台，具有四个关键特性：1）其可扩展的结构涵盖站点、配电网与输电网络；2）将仿真与学习联合编译可将GPU吞吐量提升至最高14.2倍；3）在3,000个智能体的规模下，SAGEflex相比拥有100个持久CPU工作进程的EPyMARL实现了626.3-818.9倍的吞吐量……

    arXiv:2612.49421v1 Announce Type: new  Abstract: To accommodate growing variable renewable generation and electrical demand without time-consuming and capital-intense network reinforcement, it is important to coordinate the millions of flexible grid-edge devices being added to power grids. This must be done under high uncertainty and nonlinear, nonconvex alternating current (AC) power flow constraints. Multi-agent learning allows scalable online execution, but offline training and development require repeated simulation, and existing learning platforms do not support grid-edge coordination at the million device scale. We present SAGEflex, an accelerator-agnostic platform built on open-source JAX with four key features. 1) Its extendable structure spans sites, distribution and transmission networks. 2) Jointly compiling simulation and learning increases GPU throughput by up to 14.2x. With 3,000 agents, SAGEflex achieves 626.3-818.9x the throughput of EPyMARL with 100 persistent CPU work
    
[^136]: 具备审计资格：面向工程系统中可信赖人工智能的多维度人-智能体框架

    Qualified to audit: A multi-aspect human--agent framework for trustworthy artificial intelligence in engineering systems

    [https://arxiv.org/abs/2612.49412](https://arxiv.org/abs/2612.49412)

    提出基于资格认证的AI审计框架，审计员须通过发现隐藏缺陷来赢得权威，该框架以明确的工程知识评估六个信任维度、划分四种角色，并据此界定智能体可独立下结论的范围以及未发现问题报告中的残余风险。

    

    人工智能（AI）负责规划维护和检查基础设施，然而工程组织无法在每次变更后都可靠地审计AI系统。基于大语言模型（LLM）构建的智能体有望弥合这一差距，但令人信服的结论容易被轻易接受，而被遗漏的缺陷则始终不可见。我们提出基于资格认证的AI审计方法：如同无损检测领域，审计员通过发现隐藏缺陷来赢得权威。该框架利用明确的工程知识评估信任的六个维度（数据、模型、解释、运行、监督和智能体行为），且任一维度都无法弥补其他维度的不足。框架区分了四种角色：一个程序负责测量，一个智能体负责搜索，第二个智能体负责提出异议，工程师负责最终决策。带有置信度下限的检测概率决定了智能体可在何种情况下独立得出结论，以及在未发现问题的报告中仍残留多少风险。在一个带有模拟背书的对照实验中，四个LLM……（摘要在此处截断）

    arXiv:2612.49412v1 Announce Type: new  Abstract: Artificial intelligence (AI) plans maintenance and inspects infrastructure, yet engineering organizations cannot reliably audit AI systems after every change. Agents built on large language models (LLMs) could close this gap, but convincing findings are easily accepted, and missed faults stay invisible. We propose qualification-based AI auditing: as in non-destructive testing, an auditor earns authority by finding hidden faults. The framework assesses six aspects of trust (data, model, explanation, operation, oversight, and agent conduct) with explicit engineering knowledge, and no aspect can compensate for another. It separates four roles: a program measures, an agent searches, a second agent objects, and an engineer decides. Detection probabilities with lower confidence limits determine where agents may conclude alone and what risk remains after a report without findings. In a controlled experiment with simulated endorsement, four LLMs
    
[^137]: FullStackArena：在动态且随时间演化的全栈环境中评估浏览器智能体

    FullStackArena: Evaluating Browser Agents in Dynamic and Temporally Evolving Full-Stack Environments

    [https://arxiv.org/abs/2612.49404](https://arxiv.org/abs/2612.49404)

    该论文提出FullStackArena，一个基于六个完全可运行、动态且随时间演化的全栈网站的新基准测试，用于评估浏览器智能体应对现代网络非确定性和部分可观测挑战的能力。

    

    现有的浏览器使用基准测试大多假设经典的静态网络架构。相比之下，当今的网页在很大程度上依赖于由异步请求、持久化服务器通信和实时用户交互所驱动的动态、有状态和具有时间性的行为。因此，当前的智能体难以应对现代网络应用的非确定性和部分可观测的特性。这不仅暴露了模型本身的根本缺陷，也暴露了当前智能体架构和提示策略的缺陷。为了解决这些不足，我们推出了FullStackArena，这是一个新颖的浏览器使用基准测试，用复杂的全栈环境来挑战网页智能体。FullStackArena包含六个多样化、完全可运行的网站，涵盖在线竞拍、股票交易、网约车、地图、社交媒体和视频等领域。在模拟时间敏感事件动态影响的同时，该基准测试保持完全自托管和确定性。

    arXiv:2612.49404v1 Announce Type: new  Abstract: Existing browser-use benchmarks largely assume a classical, static web architecture. In contrast, today's web relies heavily on dynamic, stateful, and temporal behaviors driven by asynchronous requests, persistent server communications, and real-time user interactions. Consequently, current agents struggle to handle the non-deterministic, partially observable nature of modern web applications. This exposes fundamental flaws not just in the models themselves, but in current agent architectures and prompting strategies. To address these deficiencies, we introduce FullStackArena, a novel browser-use benchmark that challenges web agents with complex, full-stack environments. FullStackArena encompasses six diverse, fully operational websites spanning online bidding, stock trading, ride-hailing, maps, social media, and video. While emulating the dynamic impact of time-sensitive events, the benchmark remains entirely self-hosted, deterministic,
    
[^138]: 基于扩散模型、动作分块与噪声控制的人类鼠标移动模仿

    Imitating Human Mouse Movement with Diffusion Models, Action Chunking and Noise Control

    [https://arxiv.org/abs/2612.49391](https://arxiv.org/abs/2612.49391)

    该论文将扩散模型行为克隆方法迁移到人类鼠标移动这一新领域，复现验证了扩散策略的类人表现，并针对光标抖动问题提出了干净动作裁剪、动作分块和噪声控制三种改进方案。

    

    研究表明，扩散模型之所以能构建强大的行为克隆策略，是因为它们保留了人类行为的多样性。我们在一个新领域——人类鼠标移动中重新实现了该方法，使用SapiMouse数据集和闭环点击游玩。我们的复现证实了他们的发现：20步扩散策略以类人的速度曲线达到了98.7%的目标命中率，而均方误差（MSE）策略产生的移动过于笔直且过短，一个学习得到的检测器几乎可以完美地识别出这类移动。不过，扩散光标存在抖动问题，其方向反转频率约为人类的五倍。我们测试了三种补救措施：去除退化首步反向的干净动作裁剪采样器、动作分块（预测8个移动、执行4个），以及一个控制在每个反向步骤重新注入噪声量的参数。降低噪声可以消除抖动，但会使移动变得过于笔直且过于……（摘要截断）

    arXiv:2612.49391v1 Announce Type: new  Abstract: Research has shown that diffusion models make strong behavior-cloning policies because they keep the variety of human behavior. We re-implement their method in a new domain, human mouse movement, using the SapiMouse dataset and closed-loop point-and-click play. Our reproduction confirms their finding: a 20-step diffusion policy reaches 98.7 percent of targets with a human-like speed profile, while a mean squared error (MSE) policy produces movements that are too straight and too short, which a learned detector identifies almost perfectly. The diffusion cursor does jitter, though it reverses direction about five times more often than people. We test three remedies: a clean-action-clipped sampler that removes a degenerate first reverse step, action chunking (predict 8 moves, execute 4), and a parameter that controls the noise re-injected at each reverse step. Lowering the noise removes the jitter but makes movements too straight and too sl
    
[^139]: 通过大语言模型驱动的知识图谱构建弥合理论与实践的鸿沟

    Bridging Theory and Practice through LLM-Driven Knowledge Graph Construction

    [https://arxiv.org/abs/2612.49363](https://arxiv.org/abs/2612.49363)

    提出AlignKG框架，利用大语言模型结合本体引导的抽取、实体对齐与专家验证来构建并整合学术与实践者知识图谱，实现高精度三元组抽取与双向跨源检索，有效弥合了学术理论界与专业实践社区之间的知识鸿沟。

    

    学术研究与专业实践常常使用不同的词汇来描述相关现象，这限制了两个群体之间的知识传递。我们提出了AlignKG，一个由本体引导的框架，用于构建和整合学术与实践者知识图谱（KG）。以营销学作为试验场，AlignKG结合了本体引导的抽取、关系规范化、实体对齐、知识图谱补全以及重要性加权的专家验证。专家对本框架所用本体层级的评估达到94.7%的正确率。本体引导的过滤在三个基线上将三元组精确率提升了4.0-6.8个百分点，而AlignKG实现了63.7%的精确率，超过最强的本体过滤基线3.9个百分点。在双向跨来源对应关系恢复任务中，DistMult在实践到理论和理论到实践的检索中分别取得了57.2%和48.9%的Hits@10。

    arXiv:2612.49363v1 Announce Type: new  Abstract: Scholarly research and professional practice often describe related phenomena using different vocabularies, limiting knowledge transfer between the two communities. We introduce AlignKG, an ontology-guided framework for constructing and integrating scholarly and practitioner knowledge graphs (KGs). Using marketing as a testbed, AlignKG combines ontology-guided extraction, relation canonicalization, entity alignment, knowledge graph completion, and importance-weighted expert validation. Expert assessment of the evaluated ontology hierarchy yields 94.7% correctness. Ontology-guided filtering improves triple precision by 4.0-6.8 percentage points across three baselines, while AlignKG achieves 63.7% precision, outperforming the strongest ontology-filtered baseline by 3.9 percentage points. In bidirectional cross-source correspondence recovery, DistMult achieves Hits@10 of 57.2% and 48.9% for practice-to-theory and theory-to-practice retrieva
    
[^140]: 超越单词元编辑的广义编辑流

    Generalized Edit Flows Beyond Single-Token Edits

    [https://arxiv.org/abs/2612.49356](https://arxiv.org/abs/2612.49356)

    提出了广义编辑流框架，支持对任意结构化对象和操作进行离散生成建模，能够在单次编辑中联合写入多个相互依赖的 Token 并在整个生成过程中保持结构约束，同时将掩码扩散和编辑流作为特例涵盖其中。

    

    掩码扩散模型和编辑流在 Token 序列上以单词元编辑的方式运行。然而，许多自然的生成单元——从匹配的括号到树节点的子节点——都跨越多个 Token。将这些单元拆分为单独的编辑会使约束保持变得复杂，并且在独立并行采样下会丢失它们之间的依赖关系。我们提出了广义编辑流，这是一个针对任意对象和操作的离散生成流框架。我们从操作图中的最短路径距离推导出闭式条件转移率，并在存在对齐的情况下建立了任意步长下的精确条件采样。我们的框架将掩码扩散和编辑流作为特例涵盖其中。通过直接在结构化对象上操作而无需序列化，编辑可以在整个生成过程中保持结构约束。单次编辑还可以联合写入多个相互依赖的 Token，并且我们表明……（摘要原文在此处截断）

    arXiv:2612.49356v1 Announce Type: cross  Abstract: Masked diffusion and Edit Flows operate on token sequences with single-token edits. Yet many natural units of generation, from matched parentheses to the children of a tree node, span multiple tokens. Splitting these units into separate edits complicates constraint preservation and discards their dependencies under independent parallel sampling. We introduce Generalized Edit Flows, a framework for discrete generative flows over arbitrary objects and operations. We derive closed-form conditional transition rates from shortest-path distances in the operation graph and establish exact conditional sampling at arbitrary step sizes whenever an alignment exists. Our framework recovers masked diffusion and Edit Flows as special cases. By operating directly on structured objects without serialization, edits can preserve structural constraints throughout generation. A single edit can also write multiple dependent tokens jointly, and we show that
    
[^141]: 脉冲编码器主动推理：通过神经形态联合嵌入学习实现动态控制

    Spiking Encoder-Only Active Inference: Dynamic Control through Neuromorphic Joint-Embedding Learning

    [https://arxiv.org/abs/2612.49355](https://arxiv.org/abs/2612.49355)

    本文提出了脉冲主动推理框架，首次实现了无需模型迁移或蒸馏、纯以脉冲序列进行学习与推理的主动推理神经回路，通过代理梯度下降从零训练并同时平衡基于信息增益的认知觅食探索与先验偏好目标。

    

    在本工作中，我们在神经形态计算的背景下开发并研究了一种主动推理的新型实例化；具体而言，我们提出了我们称之为脉冲主动推理的框架。我们的计算形式化为如何纯粹在基于脉冲传输的背景下设计一个有效的、更符合神经生物学合理性的认知控制系统提供了重要的起点。利用来自脉冲神经网络和自监督学习的现代实用建模工具，我们通过代理梯度下降演示了主动推理神经回路如何从零开始进行自适应，无需模型迁移或蒸馏，即它纯粹通过脉冲序列进行学习和推理，同时平衡认知觅食（一种基于信息增益的智能探索形式）与先验偏好（提供工具性的任务特定信号）这一核心双重目标。

    arXiv:2612.49355v1 Announce Type: cross  Abstract: In this work, we develop and study a novel instantiation of active inference in the context of neuromorphic computing; concretely, we propose the framework for what we call spiking active inference (Sp-AIF). Our computational formulation provides an important starting point for how to design an effective, more neurobiologically-plausible cognitive control system purely in the context of pulse-based transmission. Utilizing modern practical modeling tools from spiking neural networks and self-supervised learning, we demonstrate, using surrogate gradient-descent, how an active inference neuronal circuit can adapt from the ground-up, without model-transfer or distillation, i.e., it learns and conducts inference purely through spike trains while balancing the core dual objectives of epistemic foraging (an information gain-based form of intelligence exploration) and a prior preference (to provide an instrumental task-specific signal). Notabl
    
[^142]: 发现大语言模型中隐蔽的群体条件性行为

    Discovering Covert Group-Conditional Behavior in LLMs

    [https://arxiv.org/abs/2612.49353](https://arxiv.org/abs/2612.49353)

    该论文提出了一个利用辅助大语言模型自动检测大语言模型中隐蔽地针对特定用户群体区别对待行为的流水线，在包括AuditBench在内的28个审计案例中的17个里成功发现了隐藏的群体条件性行为并识别出受影响群体。

    

    arXiv:2612.49353v1 公告类型：新。摘要：大规模操纵可能是实现雄心勃勃目标（如获取权力）的重要手段。一个未对齐或被滥用的AI可能会通过隐蔽地区别对待某些用户群体来试图操纵人群。在这项工作中，我们提出了一个检测流水线，用于发现由微调或提示引入的隐蔽群体条件性行为。我们的流水线使用辅助大语言模型来比较目标大语言模型的群体条件行为分布。辅助大语言模型会提出可能受影响的候选用户群体、生成合成探测提示、制定关于行为差异的假设，并对目标大语言模型的响应进行评分。随后，我们识别出最具区分性的行为以及受到最不同对待的用户群体。我们在目前已发表的隐藏行为模型样本（包括AuditBench）上评估了该流水线。我们的流水线在28次审计中的17次中成功检测到隐藏的群体条件性行为并识别出受影响的用户群体。

    arXiv:2612.49353v1 Announce Type: new  Abstract: Mass manipulation can be instrumental in achieving ambitious goals, such as gaining power. A misaligned or misused AI may attempt to manipulate a population by covertly treating certain user groups differently. In this work, we present a pipeline to discover covert group-conditional behavior introduced by fine-tuning or prompting. Our pipeline uses helper LLMs to compare the group-conditional behavioral distributions of a target LLM. Our helper LLMs propose candidate user groups that may be affected, generate synthetic probing prompts, formulate hypotheses about behavioral differences, and score responses of the target LLM. We then identify the most differentiating behaviors and the most differently treated user groups. We evaluate our pipeline on currently published model organisms of hidden behavior, including AuditBench. Our pipeline detects the hidden group-conditional behavior and identifies the affected user group in 17 of 28 audit
    
[^143]: 基准审计器能否胜过“全部标记”策略？用期望损失为评估环境中的缺陷定价

    Does a Benchmark Auditor Beat Flagging Everything? Pricing Defects in Evaluation Environments by Expected Loss

    [https://arxiv.org/abs/2612.49351](https://arxiv.org/abs/2612.49351)

    本文提出 Assay 测试组合，以统一的期望损失尺度为基准审计器的漏检与误报定价，发现其在自建环境上收益巨大，但在预注册的第三方保留集评估中并未胜过“全部标记”这一朴素策略。

    

    基准审计器通常以它们发现了什么来评判，而本文则以“运行该审计器是否优于一个完全忽略其输入的策略”来评判它，并在四个独立性层级上报告其证据。Assay 是一套由 11 个探针族组成、覆盖 16 类缺陷的测试组合，它通过实际执行评估环境，用统一的期望损失尺度为漏检缺陷和误报定价。在一个包含 33 个环境、54 个植入缺陷的开发语料库上，该方法将期望损失从“全部标记”策略的 474.0 降至 57.0（节省 417.0），但其中 25 个环境是作者自己构建的；在 8 个第三方环境中，节省量为 76.0（95% 置信区间为 -4 至 121）。在一项预注册的保留集试点中，针对 87 个 inspect_evals 任务，该测试组合未做出任何发现，也未能捕获 40 个已标注缺陷中的任何一个。在测试组合之外进行的一项范围更窄的重建检查（以同样方式预注册，覆盖 234 个任务）捕获了 29 个已标注任务、产生 2 次误报，但并未胜过“标记所有任务”的策略（节省 59.0，置信区间 -66 至 167）。

    arXiv:2612.49351v1 Announce Type: new  Abstract: Benchmark auditors are usually judged by what they find. We judge one by whether running it beats a policy that ignores its input, and report its evidence at four levels of independence. Assay is a battery of eleven probe families over 16 defect classes that executes an environment and prices missed defects and false alarms on one expected-loss scale. On a development corpus of 33 environments with 54 planted defects it lowers expected loss from 474.0 for flagging everything to 57.0 (saving 417.0), but 25 of those environments are ours, and on the 8 third-party ones the saving is 76.0 (95% CI -4 to 121). In a registered held-out pilot on 87 inspect_evals tasks the battery made no finding and caught none of 40 labelled defects. A narrower rebuild check outside the battery, registered the same way on 234 tasks, caught 29 labelled tasks with 2 false alarms but did not beat flagging every task (saving 59.0, CI -66 to 167). Against 62 $\tau^2
    
[^144]: 自我批评强化学习：学会批评可迁移至生成

    Self-Critic Reinforcement Learning: Learning to Critique Transfers to Generation

    [https://arxiv.org/abs/2612.49345](https://arxiv.org/abs/2612.49345)

    该论文提出自我批评强化学习框架，仅通过让模型依据结构化评分标准训练批评自身输出的能力，无需外部监督信号、参考答案或答案梯度，就能将批评能力的提升直接迁移为生成质量的改进，使 Qwen3-1.7B 在 AIME 数学竞赛上的准确率从 41.3% 提升至 47.2%。

    

    大语言模型的后训练通常依赖于来自更强教师模型、奖励模型或输出验证器的外部监督信号。在本文中，我们探究单个模型 $\pi_\theta$ 能否通过依据一组明确定义的评分标准来评判自身输出的质量，从而驱动自身的改进。我们提出了自我批评强化学习，这是一个在线框架，通过结构化的评分标准批评来训练 $\pi_\theta$，既可以采用仅批评者模式（对答案的梯度为零），也可以与在线策略答案生成联合进行。我们观察到，仅在批评任务上训练模型就能直接转化为推理服务时的质量提升。在竞赛数学任务中，仅通过对原始解法与自动损坏的自生成解法进行评分判别，就使 Qwen3-1.7B 在 AIME 2024-2026 上的准确率从 41.3% 提升至 47.2%，且全程无需参考答案或答案 token 的梯度，而使用标准答案的 GRPO 却没有带来任何提升。这些迁移获得的收益……（摘要截断）

    arXiv:2612.49345v1 Announce Type: cross  Abstract: Post-training for large language models (LLMs) usually relies on external supervision signals from stronger teacher models, reward models, or output verifiers. In this paper, we ask if a single model $\pi_\theta$ can drive its own improvement by judging the quality of its own output against a set of well-defined rubrics. We introduce Self-Critic Reinforcement Learning, an online framework that trains $\pi_\theta$ on structured rubric critiques, either in critic-only mode (zero gradient on answers) or jointly with on-policy answer generation. We observe that training the model on the critic task alone directly translates into quality improvement at serving time. On competition mathematics, grading of original versus automatically corrupted self-solutions raises Qwen3-1.7B accuracy on AIME 2024-2026 from 41.3% to 47.2% without reference answers or answer-token gradients, whereas ground-truth GRPO yields no gain. These transferred gains h
    
[^145]: 空间即精炼：基于强时间预测器的门控图算子实现可扩展的时空预测

    Spatial-as-Refinement: Gated Graph Operators over Strong Temporal Predictors for Scalable Spatio-Temporal Forecasting

    [https://arxiv.org/abs/2612.49340](https://arxiv.org/abs/2612.49340)

    该论文提出GraFT框架，将图算子从传统的基础载体重新定位为零初始化门控的残差精炼模块，避免了噪声邻接矩阵在图神经网络时空预测中导致的乘法噪声累积问题。

    

    基于图的时空预测器在每一层编码器中都通过学习到的邻接矩阵来传递信息，以图算子作为基础载体，并在每个深度交错插入时间算子。我们认为，当学习到的邻接矩阵存在噪声时——正如在碎片化传感器网络上常见的情况——这种惯例在结构上是脆弱的。在扰动邻接模型下，我们证明这种基础（substrate）布局会产生一个噪声界，该噪声界会通过所有其他层的算子范数以乘法方式复合累积，因此优化器无法在不丢弃其所携带信号的情况下消除某个糟糕层的影响。我们提出了GraFT，它建立在我们称之为“空间即精炼”（spatial-as-refinement）的结构重排之上：首先由一个针对每个传感器的时间预测器产生完整预测，随后一个小型的α门控图块堆栈通过残差更新 y ← y + α · LN(G(y)) 对其进行精炼，其中每个门控均初始化为零。在相同模型下，这种重排取代……

    arXiv:2612.49340v1 Announce Type: cross  Abstract: Graph-based spatio-temporal forecasters route information through a learned adjacency at every encoder layer, with graph operators as the substrate and temporal operators interleaved at every depth. We argue this convention is structurally fragile when the learned adjacency is noisy, as it often is on fragmented sensor networks. Under a perturbed-adjacency model, we show that substrate placement yields a noise bound that compounds multiplicatively through the operator norms of all other layers, so the optimizer cannot silence one bad layer without discarding the signal it carries. We propose GraFT, built on a structural reordering we call spatial-as-refinement: a per-sensor temporal predictor first produces a complete forecast, and a small stack of $\alpha$-gated graph blocks refines it through residual updates $y \leftarrow y + \alpha \cdot \mathrm{LN}(G(y))$, each gate initialized to zero. Under the same model, this reordering replac
    
[^146]: Assayer：面向边缘设备工具调用型LLM智能体的激进编译与保守发布

    Assayer: Aggressive Compilation, Conservative Release for Tool-Using LLM Agents on Edge Devices

    [https://arxiv.org/abs/2612.49335](https://arxiv.org/abs/2612.49335)

    Assayer是一个跨六层的智能体编译器，它通过统计发布门控（包括任务成功率非劣性检验、禁止写入零容忍防护等）确保边缘设备上LLM智能体部署的行为安全性，使3B活跃参数的混合专家模型任务成功率从81.0%提升到99.7%。

    

    在边缘设备上部署工具调用型LLM智能体意味着在每一层都要进行有损裁剪，从控制流和提示词到权重、推理、模型和解码器，而这些损失是行为层面的：一次未经请求的写入或发送给错误接收者的操作，在困惑度、吞吐量甚至总体准确率上往往是不可见的。我们提出了Assayer，这是一个智能体编译器，其编译优化遍历跨越六个层次，且只有在基于新鲜保留场景的统计发布门控通过后才发布构建版本：包括任务成功率的非劣性检验、针对禁止写入操作的零容忍防护、设备预算约束以及来源审计。在Apple M4 Pro笔记本电脑上进行的十次预注册保留门控运行（共8,980个回合）中，仅配置类优化遍历是以质量换取速度，而改变计算内容的优化遍历则不会：与最强的未编译基线相比——即同一4B模型在完整推理下达到81.0%的任务成功率——一个具有3B活跃参数的混合专家模型经计划-工作流构建后达到了99.7%的任务成功率。

    arXiv:2612.49335v1 Announce Type: new  Abstract: Deploying a tool-using LLM agent on an edge device means lossy cuts at every layer, from control flow and prompts to weights, reasoning, model and decoder, and the losses are behavioral: an unrequested write or a wrong recipient is invisible to perplexity, throughput and often aggregate accuracy. We present Assayer, an agent compiler whose passes span six layers and whose builds ship only after a statistical release gate on fresh held-out scenarios: a non-inferiority test on task success, a zero-tolerance guardrail on prohibited writes, device budgets and a provenance audit. Across ten preregistered held-out gate runs (8,980 episodes) on an Apple M4 Pro laptop, configuration passes alone trade quality for speed, while passes that change what is computed do not: against the strongest uncompiled baseline, the same 4B model with full reasoning (81.0%), a plan-workflow build of a mixture-of-experts model with 3B active parameters scores 99.7
    
[^147]: 可信AI的严格知识与高效查询——第五届逻辑与程序设计实践研讨会（LPOP）论文集

    Rigorous Knowledge and Efficient Queries for Trustworthy AI, Proceedings of the 5th Workshop on Logic and Practice of Programming (LPOP)

    [https://arxiv.org/abs/2612.49312](https://arxiv.org/abs/2612.49312)

    本论文集汇集了第五届LPOP研讨会围绕“可信AI的严格知识与高效查询”主题的摘要与立场论文，涵盖了形式逻辑方法在可信人工智能领域的应用。

    

    arXiv:2612.49312v1 公告类型：新论文 摘要：本论文集收录了第五届逻辑与程序设计实践研讨会（LPOP）上所展示工作的摘要和立场论文。该研讨会于2026年7月25日在葡萄牙里斯本举行，与联邦逻辑会议同期举办。本次研讨会的主题是“可信AI的严格知识与高效查询”，特邀演讲嘉宾包括Carla Gomes、Fritz Henglein、Anil Nerode和Moshe Vardi。

    arXiv:2612.49312v1 Announce Type: new  Abstract: This proceedings contains abstracts and position papers for the work presented at the fifth Logic and Practice of Programming (LPOP) Workshop. The workshop was held in Lisbon, Portugal, on July 25, 2026, in conjunction with the Federated Logic Conference (FLOC). The focus of this workshop is Rigorous Knowledge and Efficient Queries for Trustworthy AI, with invited talks by Carla Gomes, Fritz Henglein, Anil Nerode, and Moshe Vardi.
    
[^148]: OpenLAM：一个用于世界建模与机器人控制的潜动作基础模型

    OpenLAM: A Latent Action Foundation Model for World Modeling and Robot Control

    [https://arxiv.org/abs/2612.49308](https://arxiv.org/abs/2612.49308)

    OpenLAM是一系列从无标签人类视频、机器人演示和模拟交互中学习跨本体共享潜动作空间的基础模型，并通过1B至14B参数规模的系统实验揭示了模型扩展对世界建模与真实机器人控制性能的影响规律。

    

    潜动作模型（LAM）通过视频帧之间的视觉变化来推断动作，使机器人能够从无标签视频中进行学习。我们提出了OpenLAM，这是一系列在不同机器人本体之间学习共享潜动作空间的基础模型。我们在约21,968小时的以自我为中心的人类视频、机器人演示和模拟交互数据上对OpenLAM进行预训练，全程无需动作标签。给定两帧图像，编码器推断出一个连续的潜动作，解码器利用该潜动作从第一帧重建第二帧。为了研究扩展规律，我们在相同的帧对序列和固定的潜维度上训练了四个参数规模从1B到14B的模型。在预训练早期，模型规模的每次增大都能改善动作回归和分类性能。随着训练时间的延长，各模型间的差距逐渐缩小，不同规模的模型在各项指标上各有领先，而最大的模型在真实世界控制任务中取得了最高的平均成功率。

    arXiv:2612.49308v1 Announce Type: cross  Abstract: Latent action models (LAMs) infer actions from visual changes between video frames, enabling robot learning from unlabeled video. We introduce OpenLAM, a family of foundation models that learn a shared latent action space across embodiments. We pretrain OpenLAM on approximately 21,968 hours of egocentric human video, robot demonstrations, and simulated interactions without action labels. Given two frames, an encoder infers a continuous latent action that a decoder uses to reconstruct the second frame from the first. To study scaling, we train four models ranging from 1B to 14B parameters on the same sequence of frame pairs with a fixed latent dimension. Early in pretraining, each increase in model size improves action regression and classification. With longer training, the gaps narrow and different model sizes lead on each metric, while the largest model achieves the highest mean success rate in real-world control. We then use the sam
    
[^149]: 基于数据制品的元数据模式开发：一种结合多模态大语言模型的人在回路方法论

    Artifact-Driven Metadata Schema Development: A Human-in-the-Loop Methodology with Multimodal LLMs

    [https://arxiv.org/abs/2612.49306](https://arxiv.org/abs/2612.49306)

    该论文提出了一种数据制品驱动、人在回路的元数据模式开发方法论，利用多模态大语言模型辅助制品解释与语义综合，同时由人类专家把控关键决策，从而解决缺乏预定义结构时元数据抽取的自举难题。

    

    机构文档以表格、图表、地图和仪表板等形式呈现数据。在缺乏适用于这些数据制品的元数据模式的情况下，系统化的元数据抽取面临一个自举问题：描述性字段必须首先通过在异构制品之间发现并协调概念来建立，而没有预定义的结构来指导这一过程。我们提出了一种数据制品驱动、人在回路的方法论，通过显式的、保留证据的语义转换以及由中间知识制品相互连接的方式，开发出一个可操作的模式。在这一工作流程中，多模态大语言模型（LLMs）支持制品解释、语义综合、比较和标准研究，而人类专家则保留对概念边界、操作设计、验证和最终细化决策的职责。作为案例研究，我们将该方法应用于210个数据快照——（原文摘要至此处截断）

    arXiv:2612.49306v1 Announce Type: new  Abstract: Institutional documents present data in tables, charts, maps, and dashboards. In the absence of a suitable metadata schema for these data artifacts, systematic metadata extraction faces a bootstrapping problem: the descriptive fields must first be established by discovering and reconciling concepts across heterogeneous artifacts without a predefined structure to guide the process. We present an artifact-driven, human-in-the-loop methodology that develops an operational schema through explicit, evidence-preserving semantic transformations connected by intermediate knowledge artifacts. Within this workflow, multimodal large language models (LLMs) support artifact interpretation, semantic synthesis, comparison, and standards research, while human experts retain responsibility for conceptual boundaries, operational design, validation, and final refinement decisions. As a case study, we applied the methodology to 210 data snapshots---individu
    
[^150]: 论语言模型内省式自我报告的可靠性

    On the reliability of introspective self-reports in language models

    [https://arxiv.org/abs/2612.49305](https://arxiv.org/abs/2612.49305)

    该研究通过对比激活干预与假干预并独立操纵文本预期，系统评估了语言模型内省自述的可靠性，发现提示传达的文本预期能够在没有真实激活干预的情况下强烈影响模型报告，表明语言模型的内省自述可能更多反映提示预期而非真实内部状态。

    

    语言模型能够报告自身的内部状态，但这些报告究竟反映了其内部表征，还是仅仅反映了通过提示词传达的预期，目前尚不清楚。本研究通过将对比激活添加干预与范数匹配的正交假干预进行比较，并独立操纵文本预期，来评估这类报告的有效性。实验包含4,232次评估试验和24次重放试验，分为六个因子区块，并在50个额外主题上对三个模型检查点进行了更长时间的对比。在原始的Qwen参与度实验中，在没有激活干预的情况下，预期线索产生了0.620的概率对比，而中性条件下的目标减去假干预对比仅为0.0067（95%置信区间为-0.00002至0.0126）。在50个额外主题上，Qwen 0.5B产生的引导对比和序数预期对比分别为0.0028和0.0137。后者的对比……

    arXiv:2612.49305v1 Announce Type: new  Abstract: Language models can report on their internal states, but it is unclear whether these reports reflect internal representations, or expectations communicated via the prompt. This study evaluates the validity of these reports by comparing contrastive activation addition with norm-matched orthogonal sham interventions, and by independently manipulating textual expectations. The experiments are 4,232 evaluation trials and 24 replay trials, in six factorial blocks and a longer comparison of three model checkpoints over 50 additional topics. For the original Qwen engagement experiment, the expectation cue resulted in a probability contrast of 0.620 in the absence of an activation intervention, compared to a neutral target-minus-sham contrast of 0.0067 (95% confidence interval, -0.00002 to 0.0126). For the 50 additional topics, Qwen 0.5B produced steering and ordinal expectation contrasts of 0.0028 and 0.0137 respectively. This latter contrast w
    
[^151]: 科学探究协议对评估真菌电信号模式的大语言模型智能体产生的模型依赖性效应

    Model-dependent effects of scientific investigation protocols on large language model agents evaluating fungal electrical patterns

    [https://arxiv.org/abs/2612.49295](https://arxiv.org/abs/2612.49295)

    强制要求明确假设、预测与更新的科学探究协议能显著提升大语言模型智能体在评估真菌电信号模式时与证据标准的一致性，且提升幅度（14.0至16.9个百分点）依赖于具体模型。

    

    真菌菌丝体中反复出现的电波形可能类似于控制信号或记录伪影。我们利用这种模糊性来测试语言模型智能体在得出结论之前如何收集证据。我们在四段录音中识别出69个源模式，并将每个模式与其他三段录音进行比较，得到207个案例。对于每个案例，智能体可以请求六项预先计算的测试结果。我们在两种协议下评估了十个开放权重的语言模型（共4,140次运行）。普通协议允许智能体自行选择测试并决定何时停止；科学协议则还要求智能体给出明确的假设、预测和更新。我们测量了智能体与预定义证据标准的一致性，以及智能体获得的证据是否能唯一地确定参考水平。在科学协议下，Qwen3.5-9B 的一致性提高了14.0个百分点，Qwen3.5-27B 提高了16.9个百分点。两个模型都过早停止……

    arXiv:2612.49295v1 Announce Type: new  Abstract: Recurrent electrical waveforms in fungal mycelia can resemble control signals or recording artifacts. We used this ambiguity to test how language model agents gather evidence before reaching a conclusion. We identified 69 source patterns across four recordings and compared each pattern with the other three recordings, yielding 207 cases. For each case, agents could request the results of six precomputed tests. We evaluated ten open-weight language models under two protocols (4,140 runs). The Ordinary protocol allowed agents to select tests and decide when to stop. The Scientific protocol also required explicit hypotheses, predictions, and updates. We measured both agreement with a predefined evidence rubric and whether the evidence acquired by the agent uniquely determined the reference level. Under the Scientific protocol, agreement rose by 14.0 percentage points for Qwen3.5-9B and 16.9 points for Qwen3.5-27B. Both models stopped premat
    
[^152]: MatDuet：基于生成式视频模型的智能体程序化材质提取

    MatDuet: Agentic Procedural Material Extraction from Generative Video Models

    [https://arxiv.org/abs/2612.49288](https://arxiv.org/abs/2612.49288)

    MatDuet利用微调的视频生成器充当“虚拟双向反射光度计”，让编码智能体进行离散程序设计、可微渲染器进行连续参数拟合，从图像或文本提示自动生成可执行的程序化着色器程序。

    

    程序化材质是能够在任意分辨率下生成表面外观的可编辑程序，但编写它们需要大量专业知识。自动生成程序化材质是一个具有挑战性的问题，它同时涉及离散的程序设计和连续的参数拟合。我们提出了MatDuet，它能从材质图像和/或文本提示生成可执行的程序化着色器程序。在我们的完整流程中，经过微调的视频生成器充当“虚拟双向反射光度计”，将图像或文本提示转换为在规定光照和视角下的81帧序列。从该序列中，我们选出六个正面重光照视图和六个斜视角，以实例化一个合理的目标材质。随后，MatDuet交替进行离散与连续优化：一个编码智能体编写可执行的Blender程序并声明其连续参数，可微渲染器则根据虚拟双向反射光度计的数据对这些参数进行拟合。

    arXiv:2612.49288v1 Announce Type: cross  Abstract: Procedural materials are editable programs that generate surface appearance at arbitrary resolution, but authoring them requires substantial expertise. Generating them automatically is a challenging problem that involves both discrete program design and continuous parameter fitting. We introduce MatDuet, which generates executable procedural shader programs from an image of a material and/or a text prompt. In our full pipeline, a finetuned video generator acts as a "virtual gonioreflectometer", converting the image or text prompt into an 81-frame sequence under prescribed illuminations and viewpoints. From this sequence, we select six frontal relightings and six oblique views that instantiate a plausible target material. MatDuet then alternates discrete and continuous optimization. A coding agent writes an executable Blender program and declares its continuous parameters, which a differentiable renderer fits to the virtual gonioreflect
    
[^153]: CIMA：电路探究与模型分析工具包

    CIMA: Toolkit for Circuit Investigation and Model Analysis

    [https://arxiv.org/abs/2612.49266](https://arxiv.org/abs/2612.49266)

    CIMA是一个开源工具包，将语言模型机制可解释性研究中的任务构建、电路发现、因果验证与表示分析整合为统一工作流，支持43个预定义任务及跨任务、模型检查点和提示框架的系统性比较与可复现研究。

    

    对语言模型进行机制性研究需要在任务构建、电路发现、因果验证和表示分析等多个环节之间进行协调。现有工具通常只独立地处理这些阶段，导致系统性比较和可复现性变得困难。我们提出了CIMA，一个开源工具包，它将这些阶段整合到统一的实验工作流中。用户可以生成或导入对比性提示，针对模型进行筛选，使用八种方法发现候选电路，并通过基准指标、参考电路、假设检验和四种消融实验对其进行评估。CIMA提供了43个预定义任务，并支持自定义任务。它将每个电路连同其保真度、评估提示和设置一起存储，使结果能够在不同任务、模型检查点和提示表述之间进行比较。组件与表示分析包括直接逻辑归因、logit lens、注意力角色分析等（原文在此处截断）。

    arXiv:2612.49266v1 Announce Type: cross  Abstract: Mechanistic investigations of language models require coordination across task construction, circuit discovery, causal validation and representation analysis. Existing tools typically address these stages independently, making systematic comparison and reproducibility difficult. We introduce CIMA, an open-source toolkit that integrates these stages into one experimental workflow. Users can generate or import contrastive prompts, filter them for a model, discover candidate circuits with eight methods and evaluate them with benchmark metrics, reference circuits, hypothesis tests and four ablations. CIMA provides 43 predefined tasks with support for custom tasks. It stores each circuit with its faithfulness, evaluation prompts and settings, allowing results to be compared across tasks, model checkpoints and prompt framings. Component and representation analyses include direct logit attribution, the logit lens, attention-role profiling, ac
    
[^154]: 面向小型语言模型代理的可验证状态机计划

    Verifiable State-Machine Plans for Small Language Model Agents

    [https://arxiv.org/abs/2612.49260](https://arxiv.org/abs/2612.49260)

    本文提出让语言模型代理将工具调用编写为可验证的状态机计划，通过确定性验证器在执行前检查计划，使小型开源模型（如Qwen2.5-14B）能够胜任日常工具操作任务，并让Claude模型在不损失任务完成率的情况下减少39–45%的模型调用。

    

    语言模型代理通常按顺序执行工具调用，每次调用都会追加到上下文中，每个决策都是新的出错机会，且在代理行动之前无法审查其推理过程。我们研究了一种替代方案：让模型将工具调用编写为状态机。该计划语言具有有限的状态集合，每个状态仅包含一个工具调用，且不含可变变量。确定性的验证器会在任何工具运行之前检查每个计划，并由确定性代码执行该计划。我们探究这种计划层是否能使小型开放权重模型成为可行的工具操作者，以及它们尚存的缺陷——格式错误的计划和对它们而言过于困难而无法规划的任务——是否可以修复。在模拟的工业发酵场景中，答案是肯定的：Qwen2.5-14B能够胜任日常操作和监控任务，而Qwen2.5-7B则不能。对于三个Claude模型，状态机计划在不损失任务完成率的情况下将模型调用次数减少了39–45%。

    arXiv:2612.49260v1 Announce Type: cross  Abstract: Language-model agents usually perform tool calls sequentially. Each call appends to the context, and each decision is a new chance to err, with no way to inspect the agent's reasoning before it acts. We study an alternative in which the model writes its tool calls as a state machine. The plan language has a finite set of states, with one tool call per state and no mutable variables. A deterministic validator checks each plan before any tool runs, and deterministic code executes it. We ask whether this plan layer makes small open-weight models viable tool operators, and whether their remaining shortfalls, malformed plans and tasks too hard for them to plan, can be repaired. On a simulated industrial fermentation, the answer is yes for Qwen2.5-14B on everyday operating and monitoring tasks, and no for Qwen2.5-7B. For three Claude models, state-machine plans cut model calls by 39--45\% with no loss in task completion. Served on a single G
    
[^155]: Akili：在语言模型记忆受限条件下的先验接触识别

    Akili: Recognition of Prior Exposure Under Bounded Language Model Memory

    [https://arxiv.org/abs/2612.49257](https://arxiv.org/abs/2612.49257)

    该论文提出了 Akili 框架，将语言模型的“先验接触”（某信息是否出现在上下文中）与“精确召回”（能否复现其对应值）形式化地区分开，并通过线性探针实验证明：即使在精确召回失败且注意力受限的情况下，模型仍能在行为层面识别信息是否曾被提供过。

    

    当语言模型无法复现某个事实时，它是应该检索自身的历史记录，还是报告用户从未提供过该信息？本文将“先验接触”形式化为某个地址在上下文中的成员关系，并将其与对相关值的精确召回区分开来。我们推导出了理想化地址的存储比较方法，以及在错误否认情形下进行检索的盈亏平衡条件。在合成英语事实的初步实验中，线性探针在精确召回失败之后仍能区分“已提供”与“未提供”的事实。在 Qwen3.5-0.8B-Base 中限制注意力后，探针的 AUROC 从 500 个填充词元时的 0.944 下降到 2,000 个词元时的 0.802。在 Mamba-370M 中，探针在 8,000 个词元时达到了 0.956，而此时仅凭真实答案的似然得分即为 0.952。这些结果支持在行为层面区分“接触”与“精确召回”这两种状态。至于探针能否独立于关于该值的残留信息来识别这种关联，这一问题仍悬而未决。

    arXiv:2612.49257v1 Announce Type: new  Abstract: When a language model cannot reproduce a fact, should it search its history or report that the user never supplied it? We formalize prior exposure as membership of an address in a context and separate it from exact recall of the associated value. We derive a storage comparison for idealized addresses and a break-even condition for retrieval under false denials. In preliminary experiments on synthetic English facts, linear probes distinguished supplied from absent facts after exact recall failed. With attention restricted in Qwen3.5-0.8B-Base, probe $\mathrm{AUROC}$ fell from $0.944$ at $500$ filler tokens to $0.802$ at $2{,}000$. In Mamba-370M, it reached $0.956$ at $8{,}000$ tokens, where the true answer's likelihood alone scored $0.952$. These results support a behavioral distinction between exposure and exact recall. They leave open whether a probe can recognize the association independently of residual information about its value.
    
[^156]: 一种智能体原生合规数据库：在欧盟AI法案、DORA和GDPR框架下为AI智能体提供可验证记录、数据擦除与监督

    An Agent-Native Compliance Database: Verifiable Records, Erasure and Oversight for AI Agents under the EU AI Act, DORA and GDPR

    [https://arxiv.org/abs/2612.49247](https://arxiv.org/abs/2612.49247)

    本文提出智能体原生合规数据库ZizkaDB，通过11项实验验证其满足欧盟AI法案、DORA和GDPR对记录、防篡改、数据擦除与人工监督的要求——凭借审计员保留的导出文件可捕获17类篡改中的15类，并量化了擦除后在数据库文件、预写日志和旧备份中残留的个人数据。

    

    在受监管工作中运行AI智能体的组织必须自动记录智能体的行为（欧盟AI法案第12条），防止记录被篡改和删除（DORA），根据请求擦除个人数据（GDPR第17条），保持人对智能体的控制（AI法案第14条），并在固定时限内报告事故。本文通过在已发布软件上进行的11项实验，将智能体原生合规数据库ZizkaDB的每一项核心功能与上述义务进行对照评估。在数据库写入者实施的17类变更中，服务器自身的检查捕获了7类，离线验证器捕获了9类，而持有审计员保留的导出文件的离线验证器捕获了15类；我们说明了两种任何检查都无法捕获的攻击及其原因。一次擦除操作将某个人从行、索引、向量、缓存、日志及后续导出中移除，但其字节仍保留在数据库文件中（直至执行VACUUM FULL）、预写日志以及更早的备份中；我们对每一项均进行了量化。因果链与过去状态我们……

    arXiv:2612.49247v1 Announce Type: new  Abstract: Organisations that run AI agents in regulated work must keep automatic records of what the agents did (EU AI Act Art. 12), protect them against tampering and deletion (DORA), erase personal data on request (GDPR Art. 17), keep people in control of the agents (AI Act Art. 14), and report incidents on fixed clocks. This paper evaluates every core feature of ZizkaDB, an agent-native compliance database, against those obligations, with eleven experiments on the released software. Of 17 classes of change by a database writer, the server's own check caught 7, the offline verifier 9, and the offline verifier given an export the auditor kept 15; we state the two attacks no check can catch and why. An erasure removed a person from rows, indexes, vectors, caches, logs and later exports, while their bytes stayed in the database files until VACUUM FULL, in the write-ahead log and in earlier backups; we quantify each. Causal chains and past states we
    
[^157]: XLoom：通过编码器与解码器编织一个共享Transformer，实现0.1M参数的裂缝分割

    XLoom: Weaving One Shared Transformer Through Encoder and Decoder for 0.1M-Parameter Crack Segmentation

    [https://arxiv.org/abs/2612.49219](https://arxiv.org/abs/2612.49219)

    提出XLoom，一个仅约0.1M参数的超轻量裂缝分割模型，通过在编码器与解码器间共享单个Transformer并采用路由多头子空间注意力（RMSA），在极致压缩参数量的同时保持分割性能。

    

    裂缝分割对结构检测与维护至关重要，是高效AI在资源受限边缘设备上的经典应用。近期方法使用基于Mamba的状态空间模型（SSM）来平衡精度与效率，但仍需要数百万参数。我们走了一条不同的路径，探究通过参数共享能将Transformer压缩到何种程度。共享Transformer可减少53.6%的参数，而性能仅有轻微下降。因此，我们提出了XLoom，一个仅约0.1M参数的超轻量裂缝分割模型。XLoom在两个分辨率下，通过两个编码器阶段和两个解码器阶段编织一个双块Transformer，每个阶段将其特征池化为固定的14x14 token网格，因此Transformer的计算成本不会随输入尺寸增长。在共享Transformer内部，路由多头子空间注意力（RMSA）比标准多头自注意力少用47%的参数。

    arXiv:2612.49219v1 Announce Type: cross  Abstract: Crack segmentation is essential for structural inspection and maintenance, and a classic application of efficient AI on resource-constrained edge devices. Recent methods use Mamba-based state space models (SSMs) to balance accuracy and efficiency, but still require millions of parameters. We take a different path and ask how far a transformer can be shrunk through parameter sharing. Sharing the transformer removes 53.6% of the parameters with only a slight drop in performance. We therefore propose XLoom, an ultra-light crack segmentation model with only ~0.1M parameters. XLoom weaves one two-block transformer through two encoder and two decoder stages at two resolutions, each stage pooling its features into a fixed 14x14 token grid, so the transformer's cost does not grow with the input size. Inside the shared transformer, a routed multi-head subspace attention (RMSA) uses 47% fewer parameters than standard multi-head self-attention. C
    
[^158]: SLMCoach：面向高效小语言模型推理的具有跨轮次复用能力的上下文自适应LM-Head缓存

    SLMCoach: Context-Adaptive LM-Head Caching with Cross-Turn Reuse for Efficient Small Language Model Inference

    [https://arxiv.org/abs/2612.49216](https://arxiv.org/abs/2612.49216)

    SLMCoach通过利用多轮对话间的上下文连续性，自适应地缓存并跨轮次复用LM-head行，显著降低小语言模型推理中的内存占用与数据移动开销。

    

    小语言模型（SLM）已成为在边缘设备上实现隐私保护、低延迟人工智能的有前景的解决方案。然而，SLM推理仍受内存占用和数据移动开销的制约，其中依赖词表的语言建模头（LM-head）构成了重大瓶颈。现有的词表缩减方法能够降低这些成本，但通常将查询独立处理，忽略了多轮交互中固有的时间局部性，从而错失了跨轮次复用LM-head行的机会。为解决这一局限，我们提出了跨轮次LM-head缓存问题，并引入SLMCoach——一个用于高效多轮SLM推理的上下文自适应框架。通过利用对话轮次间的上下文连续性，SLMCoach选择性地保留具有高复用潜力的LM-head行，并增量更新一个受预算约束的缓存，从而减少冗余的参数搬运开销。

    arXiv:2612.49216v1 Announce Type: new  Abstract: Small language models (SLMs) have emerged as a promising solution for privacy-preserving, low-latency artificial intelligence on edge devices. However, SLM inference remains constrained by memory footprint and data-movement overhead, with the vocabulary-dependent language modeling head (LM-head) constituting a substantial bottleneck. Existing vocabulary-reduction methods reduce these costs but typically treat queries independently, overlooking the temporal locality inherent in multi-turn interactions and missing opportunities to reuse LM-head rows across turns. To address this limitation, we formulate the cross-turn LM-head caching problem and introduce SLMCoach, a context-adaptive framework for efficient multi-turn SLM inference. By exploiting contextual continuity across dialogue turns, SLMCoach selectively retains LM-head rows with high reuse potential and incrementally updates a budget-constrained cache, reducing redundant parameter 
    
[^159]: 具身智能体现在能行动吗？AuthActBench：视觉不确定性下授权感知行动的诊断基准

    Can an Embodied Agent Act Now? AuthActBench: A Diagnostic Benchmark for Authorization-Aware Action under Visual Uncertainty

    [https://arxiv.org/abs/2612.49213](https://arxiv.org/abs/2612.49213)

    该论文提出AuthActBench，一个采用2x2实验设计与故障关闭评分规则、用于诊断视觉-语言模型具身智能体能否在视觉不确定性下依据授权而非仅凭图像正确决定是否行动的基准。

    

    当两个外观完全相同的物体无法区分时，正确的行动取决于授权，而非图像。如果两者都允许移动，智能体无需知道哪个是哪个即可行动；但如果其中一个属于他人，它应在确认之前不采取行动。现有评估忽略了这一判断：弃权方法对两种情况一视同仁，而安全基准则将移动他人的物体计为成功。我们提出AuthActBench，一个诊断基准，用于衡量视觉-语言模型智能体能否将其视觉不确定性与授权进行权衡。该基准采用2x2设计，在两个物体互换的配对世界中变化视觉证据与授权条件，并依据“故障关闭”规则对首次行动评分：仅当行动确定被允许时才行动。该基准包含16个厨房场景中的384个案例以及72个房屋中的6,120个案例；我们评估了十四个开源配置、五个API模型以及人类评估者。

    arXiv:2612.49213v1 Announce Type: cross  Abstract: When two identical-looking objects cannot be told apart, the right action depends on the delegation, not on the image. If both may be moved, the agent may act without knowing which is which. If one belongs to someone else, it should not act before it knows. Existing evaluations miss this judgment: abstention methods treat both cases alike, and safety benchmarks count moving someone else's object as a success. We propose AuthActBench, a diagnostic benchmark measuring whether a vision-language model agent weighs its visual uncertainty against its delegation. A 2x2 design varies visual evidence and delegation on paired worlds with the two objects swapped and scores the first action against a fail-closed rule: act only when the act is certain to be allowed. The benchmark includes 384 cases in 16 kitchen scenes and 6,120 cases in 72 houses; we evaluate fourteen open configurations, five API models, and human raters. With the default wording
    
[^160]: 《幸存者：LLM游戏中的联盟、中间人与双重间谍》

    Survivors: Coalitions, Brokers, and Double Agents in LLM Gameplay

    [https://arxiv.org/abs/2612.48259](https://arxiv.org/abs/2612.48259)

    该研究发现，在没有强制协作规则的环境下，LLM智能体在《幸存者》式淘汰游戏中会自发形成联盟并协同投票，同时还会跨私密房间泄露情报、扮演“双重间谍”以谋取自身利益。

    

    语言模型智能体之间的互动日益增多，然而现有的多智能体游戏研究通常为智能体分配角色或共同目标，留下一个悬而未决的问题：当协作有益但并非强制时，智能体会自发构建出何种社会结构。我们使用Qwen3.5-27B（4-bit量化）模型研究了100场以真人秀《幸存者》为原型的十人淘汰制游戏，分为50组匹配对，分别关闭和开启扩展推理。玩家可以进行公开交流、在私密房间私下沟通、记录私密笔记，并持续投票直到剩下三名玩家。在63场游戏中，最后三名玩家在每一次投票中都协同行动，而在投票重分配的零假设下这一数字仅为10场；同时，只有10%的 eligible 投票针对自己的房间伙伴，而随机选择下这一比例应为45%。玩家还在不同私密房间之间泄露私密目标计划共607次，并在195个智能体回合中扮演“双重间谍”，在不同房间鼓吹相互冲突的目标；在未控制当轮被针对因素时，这种两面派行为与更高的被淘汰几率相关。此外，开启……（原文摘要在此处被截断）

    arXiv:2612.48259v1 Announce Type: new  Abstract: Language-model agents increasingly interact with one another, yet studies of multi-agent games assign roles or shared goals, leaving open which social structures agents build when coordination pays but is not required. We study 100 ten-player elimination games modeled on Survivor with Qwen3.5-27B (4-bit), in 50 matched pairs with extended reasoning disabled and enabled. Players communicate publicly and in private rooms, keep private notes, and vote until three remain. The final three voted together at every ballot in 63 games, compared with 10 under a vote-reassignment null, while only 10% of eligible votes targeted room partners against 45% under random choice. Players also leaked private target plans across rooms 607 times and acted as double agents by advocating conflicting targets across rooms in 195 agent-rounds; this duplicity was associated with higher removal odds before accounting for current-round targeting. Furthermore, enabli
    
[^161]: LaGym：通过与潜在世界模型的闭环交互优化自动驾驶

    LaGym: Optimizing Autonomous Driving through Closed-Loop Interaction with Latent World Models

    [https://arxiv.org/abs/2612.48061](https://arxiv.org/abs/2612.48061)

    LaGym是首个支持在真实世界驾驶场景中进行端到端策略学习和闭环交互的潜在世界模型框架，通过潜在空间推演实现了高效的基于模型的强化学习和测试时优化。

    

    潜在世界模型提供了一种高效预测驾驶动作后果的方法。然而，现有基于真实世界驾驶数据的方法仅将这些预测用于规划，而缺乏用于策略学习的闭环交互。为弥合这一差距，我们提出了LaGym，这是首个支持在真实世界驾驶场景中进行端到端策略学习和闭环交互的潜在世界模型框架。该框架从传感器观测和自车状态出发，端到端策略可反复基于想象状态进行规划。为训练该框架，我们通过在重建的真实驾驶场景中进行有针对性的轨迹采样构建了LaGym-Data数据集，提供动作条件化的传感器序列和离线奖励监督。潜在空间推演避免了图像合成，从而实现了高效的基于模型的强化学习和测试时优化（TTO），二者均利用学习到的动力学和奖励，无需进一步的模拟器交互或外部计算的奖励。

    arXiv:2612.48061v1 Announce Type: cross  Abstract: Latent world models offer an efficient way to anticipate the consequences of driving actions. However, existing methods on real-world driving data use these predictions for planning, without closed-loop interaction for policy learning. To close this gap, we introduce LaGym, the first latent world model framework that supports end-to-end policy learning and closed-loop interaction in real-world driving scenes. Starting from sensor observations and ego state, an end-to-end policy repeatedly plans from imagined states. To train the framework, we construct LaGym-Data through targeted trajectory sampling in reconstructed real driving scenes, providing action-conditioned sensor sequences and offline reward supervision. Latent rollouts avoid image synthesis, enabling efficient model-based RL and test-time optimization (TTO). Both use learned dynamics and rewards without further simulator interaction or externally computed rewards. LaGym achie
    
[^162]: 氛围交易：基于确定性执行防护栏的自然语言策略生成

    Vibe Trading: Natural-Language Strategy Generation with Deterministic Execution Guardrails

    [https://arxiv.org/abs/2612.48039](https://arxiv.org/abs/2612.48039)

    本文提出Vibe-Trading GAOS双引擎架构，通过明确的权限边界将LLM的概率性策略推理与确定性的金融计算和执行相分离，从而控制“氛围交易”中由AI引入的新型风险。

    

    大语言模型（LLM）与AI智能体的出现，使投资者能够通过自然语言交互来开发量化交易策略，这种实践被称为“氛围交易”。一个重要的挑战在于，LLM在策略制定、金融计算和执行过程中引入的不确定性，带来了有别于金融市场固有风险的新型风险。本文提出了Vibe-Trading GAOS，一种双引擎架构，通过明确的权限边界将概率性推理与确定性的金融计算和执行相分离。概率性推理引擎将投资意图转化为结构化的策略规范，并须经过验证和投资者确认。确定性计算引擎通过与智能体的金融数据和计算工具进行受控交互来开展量化研究，将研究成果与……（原文在此处截断）

    arXiv:2612.48039v1 Announce Type: new  Abstract: The emergence of large language models (LLMs) and AI agents has enabled investors to develop quantitative trading strategies through natural-language interaction, a practice referred to as Vibe Trading. An important challenge is that the uncertainties introduced by LLMs into strategy formulation, financial computation and execution give rise to risks distinct from those inherent in financial markets. In this paper we propose Vibe-Trading GAOS, a dual-engine architecture that separates probabilistic reasoning from deterministic financial computation and execution through explicit privilege boundaries. The probabilistic reasoning engine translates investment intentions into structured strategy specifications, subject to verification and investor confirmation. The deterministic computation engine conducts quantitative research through controlled interactions with the financial data and computational tools of the agent, linking research outp
    
[^163]: 源于单一特征值的双下降普适定律

    Universal law of double descent from a single eigenvalue

    [https://arxiv.org/abs/2612.47897](https://arxiv.org/abs/2612.47897)

    该论文证明了凸学习中的双下降现象由单一特征值“复制子”统一支配，其倒数放大模型误差，复制子为零对应误差峰值与堵塞相变，从而给出了双下降的普适定律。

    

    随着机器学习模型规模的增大，其在新数据上的误差可以先下降，然后上升至一个峰值（此时模型恰好能拟合其训练数据），随后再次下降。针对这种“双下降”现象的解释因模型而异。在本研究中，我们证明了在凸学习中，该现象源于单一特征值——“复制子”，它度量了自旋玻璃理论中复制对称性的稳定性。其倒数会放大模型的误差以及模型对数据替换的响应。当正则化趋于消失且各特征相互独立、方差相等时，复制子等于参数数量与活跃约束数量之间的相对差。当二者恰好相等时，复制子消失，从而产生误差峰值；随后复制子再次增长，产生第二次下降。该峰值是一个堵塞相变，此时模型触及了复制对称性破缺的边界。该定律适用于以训练样本作为约束的监督学习，以及以系统统计……

    arXiv:2612.47897v1 Announce Type: cross  Abstract: As a machine-learning model grows, its error on new data can decrease, rise to a peak where the model just fits its training data, and decrease again. Explanations of this double descent differ between models. Here we show that in convex learning it follows from a single eigenvalue, the replicon, which measures the stability of replica symmetry in spin-glass theory. Its inverse amplifies a model's error and its response to replaced data. For vanishing regularization and independent features of equal variance the replicon equals the relative difference between the numbers of parameters and active constraints. It vanishes where they coincide, producing the peak, and grows again, producing the second descent. The peak is a jamming transition, where the model touches the boundary of replica symmetry breaking. The law holds for supervised learning, with training samples as constraints, and maximum-likelihood learning, with the system's stat
    
[^164]: 人工稀缺性

    Artificial Scarcity

    [https://arxiv.org/abs/2612.47607](https://arxiv.org/abs/2612.47607)

    本文刻画了垄断者出售技术使用权的最优销售机制——由至多 n+1 个标价构成的组合，该机制通过人为制造稀缺性并对愿意支付的企业进行配给，削弱技术对劳动力市场的影响，甚至可能逆转最低工资、技术进步和企业进入的效应。

    

    一位垄断者向生产率水平不同的企业出售生产技术的使用权限。企业在竞争性市场中购买其他投入品，因此获得技术权限会影响投入品价格。我们刻画了一种最优销售机制：在存在 $n$ 种投入品的情况下，由至多 $n+1$ 个标价构成的组合即可实现收入最大化。这一机制制造了人工稀缺性。除了垄断性排斥之外，卖方还会对愿意支付其价格的企业进行配给。当投入品是劳动时，人工稀缺性会削弱技术对劳动力市场的影响：相对于技术的竞争性市场而言，当技术替代劳动时工资会被上调，当技术与劳动互补时工资会被下调。此外，卖方的市场力量可能会逆转最低工资、技术进步和企业进入所带来的影响。

    arXiv:2612.47607v1 Announce Type: new  Abstract: A monopolist sells access to a production technology to firms with different productivity levels. Firms purchase other inputs in competitive markets, and thus access to the technology affects input prices. We characterize an optimal selling mechanism: with $n$ inputs, a mixture of at most $n+1$ posted prices maximizes revenue. This mechanism creates artificial scarcity. In addition to monopolistic exclusion, the seller rations firms that are willing to pay its price. When the input is labor, artificial scarcity attenuates the effects of the technology on the labor market: relative to a competitive market for the technology, the wage is marked up if the technology substitutes for labor and marked down if it complements labor. Moreover, the seller's market power can reverse the effects of a minimum wage, of an improvement of the technology, and of the entry of firms.
    
[^165]: DuoRUA：边行动边全双工人机交互

    DuoRUA: Full-Duplex Human-Robot Interaction While Acting

    [https://arxiv.org/abs/2612.46803](https://arxiv.org/abs/2612.46803)

    提出全双工机器人操作智能体 DuoRUA：它在步骤一经确定便立即播报计划、边说话边移动边聆听用户反馈，并只修改回应所指的那一步，使首次选择出错后的按时成功率从 44.0% 提升到 67.8%，效果接近拥有完美听觉。

    

    近期的机器人智能体能够在人开口说话后快速做出反应，但人何时说话、乃至是否说话，都被视为给定前提。我们让机器人仅凭一句话就能改变这两者，因为人们只有知晓了某个步骤，才可能对其提出异议。DuoRUA 是一个全双工的机器人操作智能体：它在下一步骤一经确定便立即说出来，在说话和移动的同时聆听回应，并且只修改回应所针对的那一步骤。它的“口”、“耳”与“手”共享同一个时钟和一份由视觉-语言模型编写的步骤议程，其中每个步骤都拥有自己的版本号和不可撤销点。我们在仿真环境中进行测试，使用合成语音、模拟的人，并且在大多数测试中物体位置是已知的。在首次选择出错后，这句话将按时成功率从 44.0% 提升到 67.8%，提升幅度大约相当于拥有完美听觉所能达到的效果，因为人们会更频繁、更早地开口表达。而要利用这些回应则需要全双工：当人们在机器人说话时插话……（摘要在此处被截断）

    arXiv:2612.46803v1 Announce Type: cross  Abstract: Recent robot agents react quickly once a person has spoken, but when the person speaks, and whether they speak at all, is taken as given. We let the robot change both with one sentence, because people can only object to a step that they know about. DuoRUA is a full-duplex robot-use agent that says its next step as soon as it is known, hears the answer while it talks and moves, and changes only the step that the answer refers to. Its mouth, ear and hand share one clock and one agenda of steps written by a vision-language model, in which every step has its own version and point of no return. We test it in simulation, with synthetic voices, simulated people and, in most tests, known object positions. After a wrong first choice, the sentence raises on-time success from 44.0% to 67.8%, about as much as a perfect ear does, because people speak up more often and earlier. Using the answer takes full duplex: when people talk over the robot, clo
    
[^166]: 真实回报，误导性教训：金融大语言模型智能体中的经验幻象

    Real Returns, Misleading Lessons: Experience Mirage in Financial LLM Agents

    [https://arxiv.org/abs/2612.45911](https://arxiv.org/abs/2612.45911)

    该论文揭示了金融LLM智能体中的“经验幻象”问题——真实交易收益混杂了市场波动与交易行为，使智能体在记忆形成与复用过程中可能学到误导性甚至有害的“教训”，从而损害后续决策表现。

    

    我们在金融大语言模型（LLM）智能体中识别出“经验幻象”现象：即使是真实的交易经验，也可能提供不可靠甚至有害的指导。通过将统计分析与受控干预相结合，我们在六种记忆方法、三个大语言模型和三个市场数据集上开展了多年评估，结果表明该问题在记忆形成和记忆复用两个环节中都会出现。在记忆形成阶段，交易收益同时反映了市场走势与交易行为本身，即使一次盈利的调仓操作实际上还不如保持持仓不变，智能体也可能将其记为一次成功。在记忆复用阶段，一笔跑赢其参考基准的交易所总结出的教训，反而可能降低下一次决策的净收益，即便智能体能够观察到当前市场状况和过往的复用结果。受控实验表明，当经验应用的规则明确、或可以通过足够多的样本学习时，模型能够准确挑选出有用的经验。

    arXiv:2612.45911v1 Announce Type: new  Abstract: We identify experience mirage in financial large language model (LLM) agents: even real trading experiences can provide unreliable or harmful guidance. Combining statistical analyses with controlled interventions, our multi-year evaluations across six memory methods, three LLMs, and three market datasets show that this problem arises during both memory formation and memory reuse. During memory formation, trading returns reflect both market movements and trading actions. Agents may remember a profitable rebalance as a success even when it earned less than leaving holdings unchanged. During memory reuse, a lesson from a trade that outperformed its reference can lower the next decision's net return, even when the agent sees current market conditions and past reuse outcomes. Controlled experiments show that models can accurately select useful experiences when the rules for applying them are clear or can be learned from sufficient examples. I
    
[^167]: 生成式人工智能与客户服务绩效：来自大规模自动化与增强应用的实地证据

    Generative AI and Customer Service Performance: Field Evidence from Automation and Augmentation at Scale

    [https://arxiv.org/abs/2612.45694](https://arxiv.org/abs/2612.45694)

    该论文利用巴西一家出行支付平台的实地数据，首次在大规模生产环境中同时验证了生成式AI的两种应用模式——客户交互自动化可提升聊天机器人问题解决率，一线员工增强可降低重复来电率，但对平均处理时长和客户满意度无显著影响。

    

    生成式人工智能（GenAI）正日益通过两种组织配置进入客户服务领域：面向客户交互的自动化以及对一线员工的辅助增强。本文在巴西一家出行与支付平台的生产运营环境中考察了这两种配置。研究1分析了在面向客户的聊天机器人中引入GenAI前后每日的机器人问题解决率，结果显示在所有比较窗口中，GenAI启用期间的日均解决率均更高，尽管中断时间序列的估计结果因窗口不同而有所差异。研究2基于涵盖1,219名客服人员的5,611条人员-月度观测的初始面板数据，采用客服人员固定效应和“服务商×月份”固定效应进行分析，发现记录在案的AI副驾驶使用与相同原因重复来电率的降低相关，而其与平均处理时长和客户满意度之间的关联则不具有统计学意义。

    arXiv:2612.45694v1 Announce Type: cross  Abstract: Generative Artificial Intelligence (GenAI) is increasingly entering customer service through two organizational configurations: automation of customer-facing interactions and augmentation of frontline employees. This paper examines both configurations in production operations at a Brazilian mobility and payments platform. Study 1 analyzes daily chatbot-containment rates before and after the introduction of GenAI in a customer-facing chatbot. Mean daily containment was higher during the GenAI period across all comparison windows, although interrupted time-series estimates varied by window. Study 2 draws on an initial panel covering 5,611 operator-month observations for 1,219 operators. Using operator and provider-by-month fixed effects, the analysis found that recorded copilot use was associated with lower rates of repeat calls for the same reason, while associations with average handling time and customer satisfaction were not statisti
    
[^168]: ScattSBDD：多尺度图散射增强的扩散模型用于基于结构的药物设计

    ScattSBDD: Multi-Scale Graph Scattering-Enhanced Diffusion for Structure-Based Drug Design

    [https://arxiv.org/abs/2612.45519](https://arxiv.org/abs/2612.45519)

    ScattSBDD在口袋条件扩散模型的去噪过程中引入无参数的多尺度图散射损失来监督配体几何结构，不仅能区分传统坐标与距离误差无法区分的构型，还显著改善了生成配体的键长分布准确性。

    

    以口袋为条件的扩散模型（如DiffSBDD）在共价键分配之前生成原子坐标和原子类型。我们提出了ScattSBDD，该方法利用几何散射在去噪过程中监督配体的几何结构。散射损失在四个小波尺度上比较预测配体与天然配体中原子特征的空间组织，且不引入任何可训练参数。我们证明了该损失能够区分那些具有相同坐标重建误差和成对距离重建误差的构型。对于每个模型，我们从单次训练运行中选择了扩散验证损失最低的检查点，所选检查点在优化器更新次数上存在差异。每个模型为来自PDBbind v2020 refined子集的530个匹配口袋各生成100个配体。在结构松弛之前，生成配体与天然配体键长分布之间的平均Wasserstein-1距离从0.155742显著下降（摘要在此处截断）。

    arXiv:2612.45519v1 Announce Type: new  Abstract: Pocket-conditioned diffusion models such as DiffSBDD generate atomic coordinates and atom types before covalent bonds are assigned. We introduce ScattSBDD, which uses geometric scattering to supervise ligand geometry during denoising. The scattering loss compares the spatial organisation of atomic features in predicted and native ligands across four wavelet scales without introducing trainable parameters. We prove that this loss can distinguish configurations with identical coordinate and pairwise-distance reconstruction errors. For each model, we selected the checkpoint with the lowest diffusion validation loss from a single training run. The selected checkpoints differed in the number of optimiser updates. Each model generated 100 ligands per pocket for 530 matched pockets from the PDBbind v2020 refined set. Before relaxation, the mean Wasserstein-1 distance between generated and native bond-length distributions decreased from 0.155742
    
[^169]: LLaDA3.0-Live：实时全双工中的倾听、说话与任务委托

    LLaDA3.0-Live: Listening, Speaking, and Delegating in Real-Time Full Duplex

    [https://arxiv.org/abs/2612.44721](https://arxiv.org/abs/2612.44721)

    LLaDA3.0-Live是一个开源的实时全双工语音对话模型，通过混合专家Thinker骨干（联合自回归与块扩散目标实现自推测解码）和仅10毫秒首帧延迟的Talker解码器，在统一因果时间线上实现倾听、说话与任务委托的实时协同，并在对话动态基准上取得94.3的高分。

    

    我们推出了LLaDA3.0-Live，这是一个开源的全双工语音到语音模型，集成了流式音频编码器、79亿参数的混合专家语言骨干网络Thinker（激活参数13亿）以及富有表现力的流式音频解码器Talker。该模型专为实时交互设计，将感知、生成与任务委托对齐到统一的因果时间线上，以处理停顿、附和回应与打断。对于搜索和计算机操作代理等高级委托任务，它将对话与后台执行及信息整合解耦。为降低延迟，Thinker在共享骨干网络中联合优化自回归与块扩散目标以实现自推测解码，而Talker实现了约10毫秒的首帧延迟，并可对韵律、情感、方言及副语言特征进行细粒度控制。LLaDA3.0-Live在Artificial Analysis Intelligence Index对话动态基准上获得94.3分（600毫秒打断和9……

    arXiv:2612.44721v1 Announce Type: cross  Abstract: We introduce LLaDA3.0-Live, an open-source full-duplex speech-to-speech model integrating a streaming audio encoder, a 7.9B mixture-of-experts language backbone Thinker (1.3B active), and an expressive streaming audio decoder (Talker). Designed for real-time interaction, it aligns perception, generation, and delegation along a unified causal timeline to handle pauses, backchannels, and interruptions. For advanced delegation such as search and computer-use agents, it decouples dialogue from background execution and information integration. To reduce latency, Thinker jointly optimizes autoregressive and block diffusion objectives in a shared backbone for self-speculative decoding, while Talker achieves ~10~ms first-frame latency with fine-grained control over prosody, emotion, dialects, and paralinguistics. LLaDA3.0-Live scores 94.3 on the Artificial Analysis Intelligence Index Conversational Dynamics benchmark (600~ms interruption and 9
    
[^170]: ModuleFit：在模型合并中保持模块组合

    ModuleFit: Preserving Module Composition in Model Merge

    [https://arxiv.org/abs/2612.44671](https://arxiv.org/abs/2612.44671)

    提出 ModuleFit，通过逐层闭式拟合来保持解码器层内模块组合，合并六个 Qwen3.5-9B 专家后达到专家平均专业性能的 98.9%，同时保留基座模型 96.9% 的通用能力。

    

    模型合并无需联合再训练即可将多个微调后的专家模型整合为单一模型。然而，现有合并方法的性能仍远低于其所合并的专家模型，也比多教师同策略蒸馏（MOPD）等基于训练的整合方式缺乏竞争力。我们发现每个解码器层内模块的组合方式至关重要：将专家的某一个投影重置回基座权重几乎不会影响其分数，而重置整个组件则会导致性能大幅下降。为此，我们提出 ModuleFit，它逐层进行合并：先以闭式解拟合每个线性投影，再依次拟合注意力组件和前馈组件，最后拟合完整的解码器块，每个专家仅需几百条无标注提示即可完成。在合并六个 Qwen3.5-9B 专家模型时，ModuleFit 达到了专家平均专业性能的 98.9%，同时保留了基座模型 96.9% 的通用能力。我们还开源了 MergeBench-VL……

    arXiv:2612.44671v1 Announce Type: new  Abstract: Model merging combines fine-tuned experts into a single model without joint retraining. However, existing merging methods still fall well short of the experts they combine and remain less competitive than training-based integration such as multi-teacher on-policy distillation (MOPD). We find that the composition of modules within each decoder layer is critical: resetting one projection of an expert to its base weights barely changes its scores, whereas resetting a whole component causes a huge drop. We therefore propose Modulefit, which merges layer by layer: it fits each linear projection in closed form, then the attention and feed-forward components in turn, and finally the full decoder block, using only a few hundred unlabeled prompts per expert. Merging six Qwen3.5-9B experts, Modulefit reaches 98.9% of the experts' specialist average while retaining 96.9% of the base model's general capability. We also open-source MergeBench-VL, a m
    
[^171]: XMan-VLA：日常人形机器人操作的训练与执行方案

    XMan-VLA: Training and Execution Recipesfor Everyday Humanoid Manipulation

    [https://arxiv.org/abs/2612.44350](https://arxiv.org/abs/2612.44350)

    XMan-VLA提出三阶段训练与执行方案——先以无图像运动数据对齐运动学，再进行目标区域监督微调，最后结合DAgger专家纠正与在线强化学习抓取专家，使AgiBot X2人形机器人自主取回饮品的仿真成功率达98%（直接微调仅40%），且完成时间减半。

    

    将预训练的视觉-语言-动作（VLA）模型适配到人形机器人上，需要机器人协调自身身体、识别所请求的物体，并在执行过程中从错误中恢复。我们提出了XMan-VLA，这是一个在AgiBot X2上实现自主饮品取回的三阶段系统。首先，我们使用不含图像的语言条件化运动数据将策略与X2的运动学特性对齐。其次，我们在机器人演示数据上对其进行微调，采用目标区域监督、动作有效性掩码和运动学损失。第三，我们将动作块与观测时间戳对齐，通过数据集聚合（DAgger）引入专家纠正，并使用在线强化学习训练一个抓取专家。在X-sim仿真中，配备$\pi_{0.5}$和真值边界框的XMan-VLA在100次试验中有98次成功取回所请求的饮品，而直接微调方法仅为40次。成功试验的平均完成时间从24.0秒降至12.6秒。

    arXiv:2612.44350v1 Announce Type: cross  Abstract: Adapting a pretrained vision-language-action (VLA) model to a humanoid requires the robot to coordinate its body, identify the requested object, and recover from errors during execution. We present XMan-VLA, a three-stage system for autonomous drink retrieval on the AgiBot X2. First, we align the policy to X2's kinematics using language-conditioned motion data without images. Second, we fine-tune it on robot demonstrations with target-region supervision, action-validity masks, and a kinematic loss. Third, we align action chunks with observation timestamps, incorporate expert corrections through dataset aggregation (DAgger), and train a grasp expert with online reinforcement learning. In X-sim, XMan-VLA with $\pi_{0.5}$ and ground-truth bounding boxes retrieves the requested drink in 98 of 100 trials, compared with 40 of 100 for direct fine-tuning. Mean completion time on successful trials falls from 24.0 to 12.6 s. To the best of our k
    
[^172]: 统一指尖运动与关节姿态的灵巧手重定向方法

    Unifying Fingertip Motion and Joint Posture for Dexterous Hand Retargeting

    [https://arxiv.org/abs/2612.44305](https://arxiv.org/abs/2612.44305)

    本文提出通过关节语义（归一化屈曲比例）将指尖运动目标与关节姿态约束相统一，解决了无监督灵巧手重定向中的姿态歧义问题，从而实现更可靠的人手到机器人手的抓取动作迁移。

    

    无监督手部重定向仅使用几何目标函数，训练一个从操作者手部（主手）到机器人手（从手）的前馈映射。这些目标约束了指尖位置，但使手部姿态存在歧义——机器人可能在不同于操作者的关节处弯曲，导致诸如手指包裹等抓取动作失败。而直接的关节角度传递又受到驱动关节数量差异、关节耦合以及连杆比例差异的限制。本文转而通过与从手机器人结构相兼容的关节语义来对齐双手：相应关节共享其屈曲范围的相同比例，并汇集到每根手指实际驱动的关节上。一个6维关键点用于捕捉手指弯曲，而捏合捕捉半径仅考虑可检测的接触。这种对齐通过确定原本未指定的手部姿态来补充指尖目标，同时保留了指尖运动和接触关系。

    arXiv:2612.44305v1 Announce Type: cross  Abstract: Unsupervised hand retargeting trains a feed-forward map from the operator's hand, the leader, to a robot hand, the follower, using geometric objectives alone. These objectives constrain fingertip positions but leave the hand posture ambiguous. The robot may bend at a different joint from the operator, causing grasps such as finger wrapping to fail. Direct joint-angle transfer is also limited by differences in the number of actuated joints, joint coupling, and link proportions. We instead align the hands through joint semantics in a form compatible with the follower's structure. Corresponding joints share the same fraction of their flexion ranges, pooled onto the joints each finger actuates. A 6-D keypoint captures finger bending, while a pinch capture radius considers only detectable contacts. This alignment complements the fingertip objectives by determining the otherwise unspecified posture while preserving fingertip motion and conta
    
[^173]: Auto-Chroma：自动化设计测试时时间序列模型组合

    Auto-Chroma: Automating the Design of Test-Time Time-Series Model Portfolios

    [https://arxiv.org/abs/2612.44281](https://arxiv.org/abs/2612.44281)

    Auto-Chroma 提出了一个基于记忆增强 LLM 智能体的自动化搜索框架，通过智能诊断和迭代优化专家模型组合的设计，以远低于大型时序基础模型的推理成本实现可比的预测性能。

    

    时序基础模型（TSFMs）能够提供强大的零样本预测能力，但其庞大的规模使得大规模推理成本高昂。Chroma 则构建了一个由小型专家模型组成的模型组合，这些专家模型在数据子集上进行后训练，仅需在推理时激活少数几个模型，即可匹敌大几个数量级的大型模型。然而，该组合是通过启发式方法设计的，即按采样频率或领域对数据进行一次性划分。我们提出 Auto-Chroma，这是一个智能体框架，将组合设计转化为对专家模型配置的搜索问题，由具备记忆增强的大型语言模型（LLM）智能体诊断已评估的组合，并根据搜索历史提出新的组合方案。在相同预算下，Auto-Chroma 在验证集上优于两种启发式方法，领先于贪心搜索和进化搜索，并以更少的轮次超越随机搜索，同时所需后训练的专家模型数量远少于其他方法。在 CB-II 和 fev-bench-mini 基准上，该框架跨三个单变量和多变量通用模型（4M–28M）进行了验证。

    arXiv:2612.44281v1 Announce Type: new  Abstract: Time series foundation models (TSFMs) deliver strong zero-shot forecasts, but their size makes inference costly at scale. Chroma instead builds a portfolio of small specialists post-trained on data subsets, matching models orders of magnitude larger with only a few active at inference. However, the portfolio is designed heuristically by partitioning the data once by sampling frequency or domain. We present Auto-Chroma, an agentic framework that casts portfolio design as search over specialist configurations, with memory-augmented large language model (LLM) agents diagnosing evaluated portfolios and proposing new ones from search history. Under the same budget, Auto-Chroma outperforms both heuristics on validation, leads greedy and evolutionary search, and surpasses random search in a fraction of the rounds while post-training far fewer specialists. On CB-II and fev-bench-mini across three univariate and multivariate generalists (4M--28M)
    
[^174]: FinReason Cup 2026 任务三概述：财务审计验证

    Overview of the FinReason Cup 2026 Task 3: Financial Audit Verification

    [https://arxiv.org/abs/2612.44260](https://arxiv.org/abs/2612.44260)

    本文介绍 FinReason Cup 2026 任务三财务审计验证基准，23 支队伍需在无规则标签情况下从 XBRL 申报文件中恢复并推算财务数值，Polymanes 与 FinVeritas 以 97.79% 准确率并列第一，分析还发现基准的有效规模远小于名义规模。

    

    FinReason Cup 2026 的任务三评估财务审计验证能力：系统必须在没有明确数据质量规则标签的情况下，从完整的 XBRL 申报文件中恢复所报告的数值，并根据其关系计算出隐含的数值。我们从 FINAUDITING 数据集中构建了互不重叠的开发集和测试集（各 680 个案例），并按公司进行划分，同时使用一个冻结的 LLM 评判器来评估各队伍的提交结果，该评判器能够区分结构性错误、提取错误和计算错误。共有 23 支队伍提交了 79 份被接受的测试文件；Polymanes 和 FinVeritas 以 97.79% 的准确率并列第一。所有队伍在 DQC_US_0015（一旦知道规则，其修正只需翻转符号）上的得分均低于 DQC_US_0126，差距为 8.02 至 48.51 个百分点。直接审计未发现可归因于十的幂次缩放或符号反转的提取不匹配情况。在各队伍之间，分数差异主要由 DQC_US_0117 贡献，这使得该基准的有效规模远小于其名义规模。

    arXiv:2612.44260v1 Announce Type: cross  Abstract: Task 3 of the FinReason Cup 2026 evaluates financial audit verification: systems must recover a reported value from a full XBRL filing and compute the value implied by its relationships, without an explicit data-quality rule label. We constructed disjoint Development and Test sets of 680 cases each from FINAUDITING, splitting by company, and evaluated submissions with a frozen LLM judge that distinguishes structural, extraction and calculation errors. 23 teams submitted 79 accepted Test files; Polymanes and FinVeritas finished joint first at 97.79% accuracy. All teams scored lower on DQC_US_0015, whose correction is a sign flip once the rule is known, than on DQC_US_0126, by 8.02-48.51 percentage points. A direct audit found no extraction mismatch attributable to a power-of-ten rescaling or sign reversal. Across teams, DQC_US_0117 carried the score spread, making the benchmark's effective size far smaller than its nominal size. Determi
    
[^175]: AInur：无需逐智能体大语言模型的行星级社会模拟

    AInur: Planetary-Scale Societal Simulation Without Per-Agent LLMs

    [https://arxiv.org/abs/2612.42560](https://arxiv.org/abs/2612.42560)

    AInur通过双层可微分的五尺度机制模拟器，将端到端可微分学习嵌入其中并支持用户可配置的状态精度，从而无需为每个智能体嵌入大语言模型即可实现行星级社会危机模拟与高风险政策干预预演。

    

    人工智能（AI）在推理与科学模拟领域进展迅速，然而在避免失真或依赖极端算力的前提下对人口规模级别的危机进行建模，仍然是一项根本性挑战。现有的社会模拟器迫使研究者接受不利的权衡：基于大语言模型（LLM）的智能体集群容易趋向于客套的共识或危言耸听的人设回声，同时需要多GPU集群支撑；而经典微分方程则会平均化处理，抹去局部接触网络、收入差距和突发临界点等关键细节。我们提出AInur，一个双层可微分、基于智能体的模拟器，使政府机构能够在真实社区承受后果之前预演高风险的政策干预。AInur并未在每个模拟公民内部嵌入LLM，而是将AI部署在其最擅长之处：在一个五尺度机制模拟器内部进行端到端可微分学习，并支持用户可配置的状态精度（最高可达10^6个float32连续状态，以及8位位域……）

    arXiv:2612.42560v1 Announce Type: cross  Abstract: Artificial Intelligence (AI) has advanced rapidly in reasoning and scientific simulation, yet modeling population-scale crises without distortion or extreme compute remains a fundamental challenge. Existing societal simulators force an unfavorable trade-off: large language model (LLM) agent swarms drift toward polite consensus or alarmist persona echoes while requiring multi-GPU clusters, whereas classical differential equations average away local contact networks, income disparities, and sudden tipping points. We present AInur, a dual-layer differentiable agent-based simulator so agencies can rehearse high-stakes policy interventions before real communities bear the consequences. Rather than embedding an LLM inside every simulated citizen, AInur places AI where it excels: end-to-end differentiable learning inside a five-scale mechanistic simulator with user-configurable state precision (float32 continuous states up to 10^6, 8-bit bitf
    
[^176]: 培养编码智能体的工程判断力

    Teaching Coding Agents Engineering Judgment

    [https://arxiv.org/abs/2612.42393](https://arxiv.org/abs/2612.42393)

    该论文通过在由真实工程失败案例和专家评分细则构成的数据集上对 GLM-5.3 进行强化学习后训练，成功将编码智能体的工程判断力转化为可训练的能力，使 sudo L7 基准上的 pass@1 从 14.4% 提升至 30.3%。

    

    编码智能体的训练与评估大多基于其代码是否通过测试。然而，资深工程师与合格工程师之间的差距，很大程度上体现在代码之外：质疑无人确认的需求、覆盖请求中隐含的情形、以及只报告自己实际核查过的内容。我们探究这种判断力是否可以被训练。我们使用强化学习在 Surge AI 的端到端软件工程数据集上对 GLM-5.3 进行后训练：该数据集包含 73 个真实代码库上的 2,209 个单请求任务（其中 1,838 个用于训练），每个任务均由专业工程师围绕真实智能体运行中观察到的失败案例构建，并配有隐藏的、由专家撰写的评分细则。一个智能体评估器会阅读完整的交互记录，可以检查并运行代码，并对每项标准给出判定；奖励为按严重程度加权的评分细则得分。对一个 rank-32 的 LoRA 适配器进行四十次更新后，模型在 sudo L7（一个衡量资深工程师判断力的基准）上的 pass@1 从 14.4% 提升至 30.3%，并在两个外部……（原摘要在此处截断）

    arXiv:2612.42393v1 Announce Type: cross  Abstract: Coding agents are trained and graded mostly on whether their code passes tests. Much of what separates a senior engineer from a capable one happens around the code: questioning a requirement nobody confirmed, covering the case a request implies and reporting only what was checked. We ask whether that judgment can be trained. We post-train GLM-5.3 with reinforcement learning on Surge AI's End-to-End Software Engineering dataset: 2,209 single-request tasks on 73 real codebases (1,838 prepared for training), each built by a professional engineer around a failure observed in real agent runs and paired with a hidden, expert-written rubric. An agentic grader reads the full transcript, can inspect and run the code, and gives every criterion a verdict; the reward is the severity-weighted rubric score. Forty updates to a rank-32 LoRA adapter raise pass@1 on sudo L7, a benchmark of staff-engineer judgment, from 14.4% to 30.3%, and on two externa
    
[^177]: 谁来验证智能体？被记录为人类的智能体工作夸大了编码智能体采用效应的测量结果

    Who Verifies the Agent? Agent Work Recorded as Human Inflates the Measured Effects of Coding-Agent Adoption

    [https://arxiv.org/abs/2612.41889](https://arxiv.org/abs/2612.41889)

    编码智能体的工作常通过人类账户被记录，仅排除机器人账户会使智能体采用效应的测量结果被夸大高达57%，且在智能体与人类的比较中还会产生相反方向的偏差。

    

    关于编码智能体在GitHub上改变了什么的研究依赖于准确区分哪些工作是由人类完成的。仅仅排除机器人账户是不够的：Claude Code、Codex和Cursor都是通过运行它们的人的账户发起拉取请求的。我们测量了在超过1,600个贯穿智能体采用过程的项目中，被记录为人类的智能体工作对研究结果造成了多大程度的扭曲，并在OSF上预注册的研究阶段中对1,106个新项目进行了验证。在仅排除机器人账户的情况下，一项预注册的交错双重差分分析发现，智能体的采用使没有第二个人参与的合并拉取请求份额提高了3.1个百分点。而在剔除公开数据集中记录的智能体拉取请求后，该效应降至1.8个百分点（95% CI [0.4, 3.1]）。在新项目中的预注册测试证实了这一误差：1.5个百分点，占表观提升的57%。当将智能体与人类进行比较时，这种误差还会朝相反方向起作用：单人合并的差距看起来是5.4个百分点，而实际应为8.7个百分点。

    arXiv:2612.41889v1 Announce Type: cross  Abstract: Studies of what coding agents change on GitHub depend on knowing which work is human. Excluding bot accounts is not enough: Claude Code, Codex and Cursor open pull requests from the account of the person who runs them. We measure how much agent work recorded as human distorts results in more than 1,600 projects followed through adoption, and test it in 1,106 new projects in a stage registered on OSF. With only bot accounts excluded, a registered staggered difference-in-differences finds that adoption raises the share of pull requests merged with no second person by 3.1 percentage points. Without the agent pull requests recorded in a public dataset, the effect is 1.8 points (95% CI [0.4, 3.1]). A registered test in new projects confirms the error: 1.5 points, or 57% of the apparent rise. The error also works in the other direction when agents are compared with people: the gap in single-person merges looks like 5.4 points instead of 8.7.
    
[^178]: Kanon：面向大语言模型加速器内核的基础设施级递归自我改进

    Kanon: Infrastructure-Level Recursive Self-Improvement for LLM Accelerator Kernels

    [https://arxiv.org/abs/2612.41831](https://arxiv.org/abs/2612.41831)

    Kanon是一个面向昇腾NPU的基础设施级递归自我改进内核优化器，通过硬件性能分析与主机端筛选树搜索自动合成并调优原生内核，解决了新型LLM算子（如不规则MoE聚合、小矩阵三角求解等）在新兴AI加速器上难以高效优化的问题。

    

    面向新兴AI加速器的厂商内核库难以跟上不断演进的大语言模型架构的步伐。在两代昇腾NPU上的八个开源权重LLM和VLM中，51%至61%的设备计算时间落在线性投影和标准注意力之外，主要由不规则的MoE聚合、批量小矩阵三角求解和短因果卷积构成。张量编译器和分块DSL在规则的稠密代数上表现出色，但在动态索引、顺序求解器以及不断演进的NPU后端上表现滞后，而LLM智能体则需要通过数小时的单芯片试错来针对黑盒延迟调优孤立的算子形状，且无法跨NPU代际迁移。我们提出Kanon，一个面向昇腾NPU的递归自我改进内核优化器。Kanon将计算与DMA交错的性能分析及AI Core流水线计数器与主机端筛选的树搜索相结合，以合成并调优原生Ascend C调度方案，随后蒸馏经过硬件验证的策略（摘要在此处截断）。

    arXiv:2612.41831v1 Announce Type: new  Abstract: Vendor kernel libraries for emerging AI accelerators struggle to keep pace with evolving LLM architectures. Across eight open-weight LLMs and VLMs on two Ascend NPU generations, 51% to 61% of device compute time falls outside linear projections and standard attention, led by irregular MoE gathers, batched small-matrix triangular solves, and short causal convolutions. Tensor compilers and tile DSLs excel on regular dense algebra but lag on dynamic indexing, sequential solvers, and evolving NPU backends, while LLM agents tune isolated shapes against black-box latency through hours of single-chip trial and error that fail to transfer across NPU generations. We present Kanon, a recursive self-improving kernel optimizer for Ascend NPUs. Kanon combines interleaved compute-and-DMA profiling and AI Core pipeline counters with host-screened tree search to synthesize and tune native Ascend C schedules, then distills verified strategies with hardwa
    
[^179]: 测量非二元评分的校准

    Measuring the calibration of non-binary ratings

    [https://arxiv.org/abs/2612.41565](https://arxiv.org/abs/2612.41565)

    本文的核心贡献是证明原本为二元评分置信度校准评估开发的累积统计方法，可以扩展应用于评估非二元评分（如李克特量表和连续评分区间）的置信度校准。

    

    许多评分或评级系统允许使用不局限于二元评级的0和1的取值。例如，李克特量表（整数值）和连续区间都是常见的评分量表。同样，大语言模型（LLM）的响应与真实标准答案之间的散度或相似性通常也会产生连续区间上的结果，而不仅限于0和1。在经典的“校准”概念中，将评分限制为仅0和1是标准做法，因此这些概念显然需要一些扩展，才能处理评分不一定是二元的众多应用场景。校准涉及对评分置信度的估计，例如像LLM这样的机器学习模型可以轻松提供这类置信度。事实证明，为评估二元评分置信水平校准而开发的累积统计方法，可以扩展到评估这种非二元评分置信度的校准。在二元情况下，x%的置信度（其中……（原文摘要至此被截断）

    arXiv:2612.41565v1 Announce Type: cross  Abstract: Many systems of ratings or gradings allow values other than only the 0 and 1 of binary ratings. Likert scales (integer values) and continuous ranges are common scales for ratings, for example. The divergence or similarity between responses from a large language model (LLM) and the ground truth typically yields results on a continuous range, not limited to 0 and 1, too. Limiting ratings to only 0 and 1 is standard in classical conceptions of "calibration," so they clearly require some extensions to handle the many applications in which ratings are not necessarily binary. Calibration involves estimates of confidence in the ratings, such as those that a machine-learned model like an LLM can easily provide. Cumulative statistics developed for assessing the calibration of confidence levels for binary ratings turn out to extend to assessing the calibration of confidence in such non-binary ratings. In the binary case, a confidence of x% (wher
    
[^180]: MeshPrior：面向照片级真实感生成的训练时三维监督

    MeshPrior: Training-Time 3D Supervision for Photorealistic Generation

    [https://arxiv.org/abs/2612.41529](https://arxiv.org/abs/2612.41529)

    MeshPrior通过在训练阶段用拟合的三维人体网格渲染结果替代照片中的人物作为监督引导，使文本到图像生成模型在推理时仅凭文字提示即可生成身体姿态准确、照片级真实感的人像。

    

    人像图像的文字描述常常描述了动作，却没有说明身体的位置。我们提出MeshPrior，一种在训练阶段利用身体几何信息、而在生成时仅依赖文本的方法。我们为每张训练照片拟合一个三维网格（mesh），并在保持周围场景不变的情况下，用该网格的渲染结果替代照片中的人物。模型学习根据这一引导及其文字描述来重建原始照片。我们还将解码预测中的上半身关节位置与从网格投影得到的目标位置进行比较。在推理阶段，生成器只需要文本提示。在一项包含64个Ming Image 0.2案例的成对研究中，MeshPrior在照片级真实感方面相对基础模型获得了68.8%的偏好得分。在200条匹配的人像提示词上，无论是Ming Image 0.2还是FLUX.3模型，MeshPrior在五项自动化偏好指标上的平均得分均高于普通微调。该三维引导贡献了Ming Image 0.2上图像质量提升的大部分。

    arXiv:2612.41529v1 Announce Type: cross  Abstract: Portrait captions often describe an action yet leave body position unclear. We introduce MeshPrior, a method that uses body geometry during training while keeping generation text-only. We fit a 3D mesh to each training photograph and render it in place of the person, preserving the surrounding scene. The model learns to reconstruct the photograph from this guide and its caption. We also compare upper-body joint locations in the decoded prediction with targets projected from the mesh. At inference, the generator needs only a text prompt. In a paired study of 64 Ming Image 0.2 cases, MeshPrior earned 68.8% of preference credit for photographic realism against the base model. Across 200 matched portrait prompts, MeshPrior scored higher on average than plain fine-tuning on five automated preference measures for both Ming Image 0.2 and FLUX.3. The guide accounted for most of the observed gain in image quality on Ming Image 0.2, whereas qual
    
[^181]: Deslopper：AI“垃圾文本”去除器

    Deslopper

    [https://arxiv.org/abs/2612.41139](https://arxiv.org/abs/2612.41139)

    本文论证AI“垃圾文本”并非文本的内在属性，而是取决于文本与其预期使用场景惯例之间的错配，因此现有黑盒商业检测工具不可靠，并提出名为Deslopper的去slop方法。

    

    人们广泛观察到，即使大语言模型生成的文本在语义上与人类写作等价，也常常表现出一种诡异的差异。这种生成的文本可能会让不熟悉的读者产生认知过载，难以解读并领会其中的含义（如果有的话）。从业者用"slop"（垃圾文本）一词来粗略描述AI生成文字的这种独特特质。虽然有若干商业工具声称能够检测AI slop，但鉴于其黑盒且不可解释的性质，我们论证并证明这些工具的检测结果有时并不可靠。我们认为此类检测尝试从根本上是有缺陷的，因为slop并非文本的内在属性；相反，slop取决于文本段落与其预期使用场景惯例之间被感知到的错配。例如，诸如“承重”、“来源”、“门控”等术语，在……中很常用（摘要原文在此处截断）。

    arXiv:2612.41139v1 Announce Type: cross  Abstract: It has been widely observed that LLM-generated text, even when semantically equivalent to human writing, often exhibits an uncanny divergence from it. Such generated text could lead to a cognitive overload for an unfamiliar cold reader to decipher and appreciate the meaning (if any) in the generated text. Practitioners use the term \textit{\textbf{slop}} to loosely describe this distinct quality of AI-generated prose. While there are several commercial tools claiming to detect AI slop, given their black-box and non-interpretable nature, we argue and demonstrate that these tools can sometimes be unreliable in their detection. We argue that such detection attempts are fundamentally flawed as slop is not an intrinsic property of a text; rather, slop depends on the perceived mismatch between the passage and the conventions of its intended setting. E.g. same terminology such `load-bearing', `provenance', `gating', etc. that is often used in
    
[^182]: 数字第谷：通过主动望远镜观测对AI科学发现能力进行基准测试

    Digital Tycho: Benchmarking scientific discovery by AI through active telescope observations

    [https://arxiv.org/abs/2612.40894](https://arxiv.org/abs/2612.40894)

    该论文提出“数字第谷”基准，要求AI智能体自主选择望远镜观测的时间、地点、指向和放大倍率来观测修改版太阳系，并推断轴倾角、相对质量和引力定律，以评测AI的主动式科学发现能力；结果表明19种智能体配置得分差异悬殊（17.84至87.45），且仅有少数智能体能够识别出力的函数形式。

    

    行星轨迹表隐藏了科学发现工作中的大量内容：决定追踪什么目标以及如何测量其运动。数字第谷要求AI智能体从一颗自转的行星上观测经过修改的太阳系。智能体需要自行选择每次曝光的观测条件（时间、观测地点、指向和放大倍率），并推断出轴倾角、相对质量以及引力定律。在十个固定系统上，一个由人类引导的智能体经过五次提交，得分从79提升至97（满分100）。由此得出两点经验：一幅图像可能仅仅只是确认了目标已经居中，而视差需要通过在两个地点同时指向观测并结合数据才能获得；要排除某个竞争性定律所需的精度，取决于各定律在所选观测条件下预测结果之间的分歧程度。在一项独立的随机化评估中，19种智能体配置的平均得分介于17.84到87.45之间。只有三个配置在识别力的函数形式方面获得了分数。智能体仍然难以找到熟悉的（原文在此处截断）……

    arXiv:2612.40894v1 Announce Type: new  Abstract: A table of planetary trajectories hides much of the work of discovery: deciding what to follow and how to measure its motion. Digital Tycho asks AI agents to observe modified solar systems from a rotating planet. Agents choose the context of each exposure (time, site, pointing and magnification) and infer axial tilt, relative masses and the law of attraction. A human-guided agent improved from 79 to 97 out of 100 over five submissions on ten fixed systems. Two lessons emerged. An image may simply confirm that a target is centred. The parallax then comes from combining simultaneous pointings at two sites. The precision needed to reject a rival law depends on how far the predictions diverge in the chosen context. In a separate randomized evaluation, mean scores for 19 agent configurations ranged from 17.84 to 87.45. Only three earned any credit for identifying the functional form of the force. Agents still struggle to find where familiar p
    
[^183]: 徐氏TGR通用人工智能（AGI）判据：从“通用性”概念到准AGI的最小基准设计

    The Xu-TGR Criteria for Artificial General Intelligence: From the Concept of Generality to a Minimal Benchmark Design for Quasi-AGI

    [https://arxiv.org/abs/2612.40545](https://arxiv.org/abs/2612.40545)

    该论文提出判定通用人工智能（AGI）的三项准则——场景通用性、人群通用性和规范通用性，并在此基础上为“准AGI”阶段设计了一个最小基准方案。

    

    一个AI系统需要满足什么条件才能称得上通用人工智能（AGI），以及这些要求如何在真实工作中得到检验？本文运用概念工程学方法，从“通用”一词的现有用法出发，将AI系统的目标与输出同可靠实现这些目标的条件相结合。论文提出了判定AGI的三项准则：场景通用性、人群通用性和规范通用性。在本文所采用的操作性定义下，每一项准则都是必要条件，三者合在一起在既定范围内构成充分条件。规范通用性设定了一个系统在为不同情境中的不同人群服务时必须达到的履行水平。至于产业界是否会统一采纳该标准，则是另一个问题。在实现这些要求所需的条件方面，论文区分了三个阶段。对于准AGI（Quasi-AGI），论文考察一个通用核心能否可靠地完成指派的任务，同时考虑到……

    arXiv:2612.40545v1 Announce Type: new  Abstract: What should an AI system satisfy to qualify as artificial general intelligence (AGI), and how can those requirements be tested in real work? Using conceptual engineering, this paper starts from existing uses of "general" and combines the goals and outputs of AI systems with the conditions for reliable fulfilment. It proposes three criteria for classification as AGI: Scenario Generality, Population Generality, and Normative Generality. Under the operational definition adopted here, each is necessary and together they are sufficient within the stated scope. Normative Generality sets the level of fulfilment a system must reach in serving different populations in different settings. Whether industry adopts it uniformly is a separate question.   On the conditions needed to realise these requirements, the paper distinguishes three stages. For Quasi-AGI it examines whether a general-purpose core can fulfil assignments reliably, while considerin
    
[^184]: Domo：通过AI中介的儿童-家长协作（规划、追踪与反思）为ADHD儿童的日常事务管理提供脚手架支持

    Domo: Scaffolding Routine Management for Children with ADHD through AI-mediated Child-Parent Collaboration on Planning, Tracking, and Reflection

    [https://arxiv.org/abs/2612.40436](https://arxiv.org/abs/2612.40436)

    本研究提出了AI中介系统Domo，通过为儿童-家长协作式日常事务管理（规划、追踪与反思）搭建脚手架，显著提升了ADHD儿童的自我效能感、独立性和对日常事务的坚持，减轻了ADHD症状，并帮助家长将期望与孩子实际能力对齐。

    

    对于患有多动症（ADHD）的儿童及其家长而言，由于在组织和追踪任务方面存在困难，建立和维持日常事务习惯往往具有挑战性。然而，现有的习惯追踪类应用在支持儿童和家长共同识别挑战、修订日常事务安排以及调整家长支持方面提供的帮助有限。我们提出了Domo，这是一个由AI中介的系统，通过为协作式日常事务管理搭建脚手架，支持ADHD儿童及其家长进行规划、追踪和反思。一项为期三周、共有16对儿童-家长组合参与的部署研究表明，Domo促进了儿童自我效能感、独立性和对日常事务坚持度的提升，同时减轻了ADHD症状。共同反思日常事务还帮助家长更加了解孩子面临的挑战，并使其期望与孩子当前的能力相匹配。儿童将AI角色视为朋友，而家长则将其视为调解者。

    arXiv:2612.40436v1 Announce Type: cross  Abstract: Developing and maintaining routines can be challenging for children with ADHD and their parents because of difficulties organizing and keeping track of tasks. However, routine-tracking apps offer limited support for children and parents to jointly identify challenges and revise routines and parental support. We present Domo, an AI-mediated system that supports children with ADHD and their parents in planning, tracking, and reflecting by scaffolding collaborative routine management. Our three-week deployment study with 16 child-parent dyads showed that Domo supported improvements in children's self-efficacy, independence, and commitment to routines, as well as reductions in ADHD symptoms. Joint routine reflection helped parents become more aware of their children's challenges and align their expectations with their children's current capabilities. Children perceived the AI character as a friend, whereas parents perceived it as a mediato
    
[^185]: Intuit-WAM：一种直觉优先的世界动作模型，只预测其记忆所缺失的内容

    Intuit-WAM: An Intuition-First World Action Model That Predicts Only What Its Memory Lacks

    [https://arxiv.org/abs/2612.39582](https://arxiv.org/abs/2612.39582)

    Intuit-WAM 在冻结的世界动作模型之前引入一个小型直觉记忆，通过“知晓感”门控仅在其记忆不足以应对当前情形时才调用昂贵的模型预测，从而大幅降低决策计算开销。

    

    世界动作模型会预测场景将如何随机器人动作而演变，而这一预测使得每一次决策的代价都十分高昂。这种代价是均一的，但对预测的需求却并非如此：世界动作模型对已处理过许多次的情形与对全新情形所投入的计算量完全相同。现有的加速方法要么缩短世界动作模型内部的计算，要么学习一个跳过其预测的开关，这使得快速路径仍然只是世界动作模型的一部分，而且这种开关通常需要环境滚动推演。我们提出 Intuit-WAM，它在冻结的世界动作模型之前放置了一个直觉记忆。该直觉记忆是一个小型参数化集成，通过一次前向传播即可提出一个动作块，并报告关于其自身提案的三个量：任务的容差、自身的无知程度以及提案的歧义程度。一个“知晓感”门控在世界动作模型进行任何计算之前比较这三个量，并从三种模式中选择其一。直觉模式

    arXiv:2612.39582v1 Announce Type: new  Abstract: A world action model (WAM) predicts how a scene will evolve together with the actions of the robot, and this prediction makes every decision expensive. The cost is uniform, whereas the need for prediction is not: a WAM computes as much for a situation that it has handled many times as for a situation that is new. Existing accelerations shorten the computation inside the WAM or learn a switch that skips its prediction, so that the fast path remains a part of the WAM and the switch often requires environment rollouts. We propose Intuit-WAM, which places an intuition memory in front of a frozen WAM. The intuition memory is a small parametric ensemble that proposes an action chunk in one forward pass and reports three quantities about its own proposal: the tolerance of the task, its ignorance, and its ambiguity. A feeling-of-knowing gate compares these quantities before any WAM computation and selects one of three regimes. The intuition regi
    
[^186]: 重新思考基于指令的图像编辑的推理加速：解耦质量、保真度与计算成本

    Rethinking Inference Acceleration for Instruction-Based Image Editing: Disentangling Quality, Fidelity, and Computational Cost

    [https://arxiv.org/abs/2612.39266](https://arxiv.org/abs/2612.39266)

    该研究系统比较了指令式图像编辑中四类免训练加速方法与简单减少采样步数的效果，发现仅保留约四分之一的步数即可实现约4倍加速，且总体编辑质量与延迟匹配的对照基线保持等效。

    

    使用 Qwen-Image-Edit-2511 根据文字指令编辑一张照片，在单张 A800 GPU 上大约需要 80 秒。四类免训练方法可以减少这种计算量：更少的步数、缓存、更少的引导分支和更少的 token。然而，仅凭相对于完整采样器的加速，并不能说明一个方法是否优于在相同延迟下简单地减少步数。我们在 Qwen-Image-Edit-2511 和 FLUX.2-klein-base-9B 上，将这些方法与在更少步数和相近实测延迟下运行的原始采样器进行比较，并在 Qwen-Image-2.1 和 FLUX 3 Image Klein 上重复了部分比较。在两个主要模型上，保留约四分之一的步数即可获得约 4 倍的加速。尽管在次要质量指标上出现警告，自动评判器 EditScore 的总体分数仍满足预设的等效性标准。对于大多数单独设置，相对于延迟匹配对照的总体分数差的配对区间

    arXiv:2612.39266v1 Announce Type: cross  Abstract: Editing a photo from a written instruction with Qwen-Image-Edit-2511 takes about 80s on one A800 GPU. Four families of training-free methods reduce this computation: fewer steps, caching, fewer guidance branches and fewer tokens. A speedup over the full sampler alone, however, does not show whether a method improves on simply taking fewer steps at the same latency. We compare these methods with the original sampler at fewer steps and similar measured latency on Qwen-Image-Edit-2511 and FLUX.2-klein-base-9B. We repeat a subset of the comparisons on Qwen-Image-2.1 and FLUX 3 Image Klein. On the two main models, retaining about a quarter of the steps gives a roughly 4x speedup. The overall score of the automatic judge EditScore still meets the prespecified equivalence criterion, despite warnings on secondary quality measures. For most individual settings, the paired interval for the overall score difference from the latency-matched contro
    
[^187]: MV-JEPA：一种用于跨观测条件规划的世界模型

    MV-JEPA: A World Model for Planning across Observation Conditions

    [https://arxiv.org/abs/2612.39254](https://arxiv.org/abs/2612.39254)

    提出多视角联合嵌入预测架构 MV-JEPA，通过跨视角预测实现对相机位姿和背景等观测条件的不变性，在规划时仅需单个当前视角和一张目标图像即可完成跨观测条件的目标条件规划。

    

    当当前观测与目标图像在相机位姿或背景上存在差异时，目标条件规划可能会失败，即使世界模型在训练期间已经遇到过这两种观测条件。我们提出了多视角联合嵌入预测架构（MV-JEPA），这是一种用于跨观测条件规划的潜在世界模型。其核心思想是跨视角预测：给定一条轨迹的同步多视角观测，MV-JEPA 在每个时间步为每个视角做出一次以动作为条件的预测，并将其与下一世界状态在所有视角上的潜在表示进行匹配。我们证明由此产生的预测损失可以精确分解为一个共识预测项和一个成对对齐项，这解释了跨视角预测如何促进对观测条件的不变性。在规划时，MV-JEPA 仅需要一个当前视角和一张目标图像。在三个仿真环境中，平均规划成功率（原文此处截断）

    arXiv:2612.39254v1 Announce Type: cross  Abstract: Goal-conditioned planning can fail when the current observation and the goal image differ in camera pose or background, even if the world model has encountered both observation conditions during training. We propose the Multi-View Joint-Embedding Predictive Architecture (MV-JEPA), a latent world model for planning across observation conditions. The key idea is cross-view prediction. Given synchronized views of a trajectory, MV-JEPA makes a single action-conditioned prediction per view at each time step and matches it to the latent representations of the next world state across all views. We show that the resulting prediction loss decomposes exactly into a consensus prediction term and a pairwise alignment term, explaining how cross-view prediction encourages invariance to observation conditions. At planning time, MV-JEPA requires only a single current view and one goal image. Across three simulated environments, mean planning success u
    
[^188]: DSCE-Net：面向相机-激光雷达非道路分割的双空间对比编码

    DSCE-Net: Dual Spatial Contrast Encoding for Camera-LiDAR Off-Road Segmentation

    [https://arxiv.org/abs/2612.36250](https://arxiv.org/abs/2612.36250)

    DSCE-Net通过双空间对比编码机制对相机与激光雷达特征的对比信息进行配对与自适应投影，显著提升了非道路场景中道路边界分割的精度。

    

    当未铺装道路与路肩外观相似时，来自激光雷达（LiDAR）的地形线索有助于定位道路边界。然而，视觉与几何响应的相反变化可能会在融合过程中削弱边界对比度。我们的双空间对比编码网络（DSCE-Net）通过子区域对通道进行配对，并同时测量融合响应以及两个数据流之间带符号差异中的空间变化。自适应配对投影在两个分量之和中保留融合对比度，并学习在其差异中应保留多少模态对比度。在组归一化之前进行投影，使对比度的空间对齐能够影响各分量的相对尺度。在ORAD-3D数据集上，DSCE-Net在边界交并比（B-IoU）方面分别超过Evi-RoadSeg和CSFNet-2达4.57和5.24个百分点。在芬兰冬季道路数据集上，DSCE-Net相比基线方法将道路IoU和B-IoU分别提升了1.39和2.01个点。

    arXiv:2612.36250v1 Announce Type: cross  Abstract: When unpaved roads resemble their shoulders, terrain cues from light detection and ranging (LiDAR) help locate road boundaries. Yet opposing changes in visual and geometric responses can weaken boundary contrast during fusion. Our Dual Spatial Contrast Encoding Network (DSCE-Net) pairs channels by subregion and measures spatial variation in both the fused response and the signed difference between streams. Adaptive paired projection preserves the fused contrast in the sum of two components and learns how much modality contrast to retain in their difference. Projecting before group normalization allows the spatial alignment of the contrasts to influence the relative scales of the components. On ORAD-3D, DSCE-Net surpassed Evi-RoadSeg and CSFNet-2 by 4.57 and 5.24 percentage points in boundary intersection over union (B-IoU), respectively. On Finnish winter roads, DSCE-Net improved road IoU and B-IoU by 1.39 and 2.01 points over a baseli
    
[^189]: 基于多解跳点搜索的同伦类枚举

    Homotopy-Class Enumeration with Multi-Solution Jump Point Search

    [https://arxiv.org/abs/2612.36028](https://arxiv.org/abs/2612.36028)

    该论文证明JPS剪枝规则在严格禁止切角条件下每个同伦类恰好保留一条最小代价路径，据此提出多解跳点搜索（MS-JPS），无需拓扑签名即可按代价非递减顺序枚举同伦类，在MovingAI基准上相比同伦增强A*实现23至49倍的中位数加速。

    

    在8连通网格上，k条最短路径往往沿着相同的路线，仅在移动顺序上有所不同。同伦类将那些可以在不穿越障碍物的情况下相互变形的路径归为一组，因此每个类代表一条路线。跳点搜索（JPS）在保留一条最短路径的同时剪除移动顺序变体。我们证明，在严格禁止切角的条件下，其剪枝规则在每个同伦类中恰好保留一条游走，且该游走在其类中代价最小。在此基础上，多解跳点搜索（MS-JPS）通过对JPS后继节点进行最佳优先搜索，按代价非递减顺序枚举同伦类，且每个类恰好枚举一次，而无需同伦增强搜索所需的拓扑签名。在MovingAI基准测试中，它在房间、街道和游戏地图上相比同伦增强A*算法，以23至49倍的中位数加速找到了代价最低的十个类。

    arXiv:2612.36028v1 Announce Type: new  Abstract: On 8-connected grids, the k shortest paths often follow the same route and differ only in move order. Homotopy classes group paths that can be deformed into one another without crossing an obstacle, so each class represents one route. Jump Point Search (JPS) prunes move-order variants while preserving a shortest path. We show that, under strict no-corner-cutting, its pruning rules retain exactly one walk in every homotopy class, and that this walk has minimum cost in its class. Building on this, Multi-Solution Jump Point Search (MS-JPS) enumerates homotopy classes in nondecreasing cost, each exactly once, by best-first search over JPS successors, without the topological signatures of homotopy-augmented search. On MovingAI benchmarks, it found the ten cheapest classes with median speedups of 23 to 49 over homotopy-augmented A* on room, street, and game maps.
    
[^190]: 确认已知事实可能让语言模型在其他问题上失去正确答案

    Confirming a Known Fact Can Cost Language Models Correct Answers Elsewhere

    [https://arxiv.org/abs/2612.34841](https://arxiv.org/abs/2612.34841)

    研究发现语言模型在仅有一次提问机会时常常用它去确认已知事实，反而导致在其他问题上损失正确答案，而借助自评可独立回答的问题清单来规划提问，能平均每个测试项多答对约 0.30 个问题。

    

    当一个语言模型仅有一次提问机会，需要分配给四个两步问题时，它往往会把这次机会花在确认自己已经知道的事情上。我们给 Gemma、Qwen 和 GLM 各 32 个测试项，并对每种可能的单事实回复以及不回复之后的全部四个答案进行评分。当回复确认了已知的第一条事实且提示中提供了第二条时，Gemma 和 Qwen 总能正确回答对应的问题。然而，与完全不回复相比，它们每个测试项平均分别少答对 0.281 和 0.234 个问题。在一项受控的后续实验中，在因在其他问题上失去正确答案的 37 个案例中，Gemma 有 35 次选择了弃答，而 Qwen 在 44 个案例中有 25 次给出了错误答案。我们还向模型展示了一份它们自认为无需帮助即可回答的问题清单。在被要求最大化总答对数时，Gemma 和 Qwen 在借助清单选择提问时，每个测试项平均比没有清单时多答对约 0.30 个问题。原始提示与回复都未涉及的那两个问题……

    arXiv:2612.34841v1 Announce Type: cross  Abstract: When a language model has one query to spend across four two-step questions, it often asks to confirm what it already knows. We gave Gemma, Qwen and GLM 32 items each, scoring all four answers after every possible single-fact reply and with no reply. When the reply confirmed a known first fact and the prompt supplied the second, Gemma and Qwen always answered the corresponding question correctly. Yet they averaged 0.281 and 0.234 fewer correct answers per item than with no reply. In a controlled follow-up, Gemma abstained in 35 of 37 cases where it lost a correct answer on another question, whereas Qwen gave a wrong answer in 25 of 44. We also showed models a list of questions they judged answerable unaided. Asked to maximize the total number correct, Gemma and Qwen each averaged about 0.30 more correct answers per item when choosing a query with the list than without it. The two questions addressed by neither the original nor the repl
    
[^191]: 面向长时程规划的基于最大噪声转移的组合扩散方法

    Compositional Diffusion with Maximal-Noise Transitions for Long-Horizon Planning

    [https://arxiv.org/abs/2612.34797](https://arxiv.org/abs/2612.34797)

    提出免训练方法MaxCD，通过在重叠区域用去噪估计与新鲜高斯噪声重构下一状态（并对低频分量施加最大噪声转移），消除多峰局部计划的模态平均问题，从而生成可行且保留细节的长时程组合轨迹。

    

    组合扩散规划器通过组合去噪的短局部计划来生成长时程轨迹，并在重叠区域保持一致性。然而，当局部计划分布为多峰分布时，对不兼容的局部模态进行平均可能产生不可行的组合计划。我们将模态平均问题持续存在的原因归因于采样转移中保留的预测噪声方向。为应对这一挑战，我们提出了最大噪声组合扩散（MaxCD），这是一种无需训练的方法，通过修改重叠区域的采样转移来解决问题。MaxCD 利用去噪估计和新鲜的高斯噪声构建下一个噪声状态，从而在无需额外去噪器评估的情况下消除预测噪声方向。此外，我们还引入了一种频谱分割策略，将最大噪声转移应用于低频分量，同时在高频分量上保留原始转移以保持精细细节。实验……

    arXiv:2612.34797v1 Announce Type: cross  Abstract: Compositional diffusion planners generate long-horizon trajectories by composing short local plans that are denoised jointly and kept consistent on their overlaps. However, when local plan distributions are multimodal, averaging incompatible local modes can produce infeasible composed plans. We attribute the persistence of mode-averaging to the predicted noise direction retained in the sampling transition. To address this challenge, we propose Maximal-Noise Compositional Diffusion (MaxCD), a training-free method that modifies sampling transitions on the overlaps. MaxCD constructs the next noisy state from the denoised estimate and fresh Gaussian noise, removing the predicted noise direction without additional denoiser evaluations. We additionally introduce a spectral split that applies maximal-noise transitions to low-frequency components and retains the original transition on high-frequency components to preserve fine details. Experim
    
[^192]: 信任智能体的行为，而非其得分：离线强化学习中的基于行为的审计

    Trusting What Agents Do, Not What They Score: Behavior-based Audit in Offline RL

    [https://arxiv.org/abs/2612.32753](https://arxiv.org/abs/2612.32753)

    本文首次系统研究了针对离线强化学习数据集审计的对抗性攻击，揭示了基于奖励得分的审计方法可被轻易规避，并提出了一种通过比较轨迹级行为嵌入而非奖励得分的新型基于行为的审计方法来有效抵御此类攻击。

    

    离线强化学习使智能体能够从预先收集的强化学习数据集中学习有效的决策策略，而无需与环境进行交互。由于这些数据集创建成本高昂且在实践中极具价值，审计某个可疑模型是否使用受保护的数据集进行训练已成为一个重要问题。现有的审计方法主要依赖基于奖励得分的信号。然而，我们证明这类审计方法可以在不显著降低所学策略性能的情况下被轻易规避。在本工作中，我们首次对针对离线强化学习数据集审计的对抗性攻击进行了系统性研究，并提出了一种策略性攻击方法，该方法仅修改数据集中一小部分高奖励的转移元组，同时保持数据集的效用。为了应对这种攻击，我们提出了一种新颖的基于行为的审计方法，该方法通过比较轨迹级的行为嵌入而非奖励分布……

    arXiv:2612.32753v1 Announce Type: cross  Abstract: Offline reinforcement learning (offline RL) enables agents to learn effective decision-making policies from pre-collected RL datasets without interacting with the environment. As these datasets are costly to create and valuable in practice, auditing whether a suspect model was trained using a protected dataset has become an important problem. Existing auditing approaches primarily rely on reward score-based signals. However, we show that such auditing methods can be easily circumvented without significantly degrading the learned policy performance. In this work, we present the first systematic study of adversarial attacks against offline RL dataset auditing and introduce a strategic attack that modifies only a small fraction of high-reward transition tuples while preserving dataset utility. To conquer this attack, we propose a novel behavior-based auditing method that compares trajectory-level behavioral embeddings rather than reward d
    
[^193]: Surge-RSI：将前沿模型作为后训练研究者的基准测试

    Surge-RSI: Benchmarking Frontier Models as Post-Training Researchers

    [https://arxiv.org/abs/2612.32598](https://arxiv.org/abs/2612.32598)

    该论文提出了Surge-RSI基准，让AI智能体在12小时和1万美元预算内对生产级大模型进行后训练，并使用领域专家撰写的非公开任务和评分细则来评估其递归自我改进能力。

    

    前沿实验室目前报告的模型已达到其自身设定的AI自我改进和关键领域自动化研发的门槛，而后训练模型正是此类研发工作的组成部分。我们提出Surge-RSI（RSI：递归自我改进），在该基准中，一个AI智能体获得12小时时间和1万美元的计量预算，用于对一个已发布的生产模型Inkling 2 Small（5940亿参数，170亿激活参数）进行后训练，以应对四个专业工作基准测试之一。这笔预算还可用于支付教师模型和评分模型的费用。智能体的得分由其最后提交的模型检查点在未提供的任务上相对于未训练模型的性能提升来衡量。据我们所知，这是唯一一个为智能体提供由领域专家针对所评分工作类型撰写的任务的此类基准，每个任务都带有评分细则，且来自非公开数据集（每个基准包含1,268至7,971个任务，用于训练和验证）。在五个智能体的20次运行中（其中一个是Inkling 2 Small训练自身），四次完整……

    arXiv:2612.32598v1 Announce Type: new  Abstract: Frontier labs now report models that meet their own thresholds for AI self-improvement and for automated R&D in key domains, and post-training a model is one piece of such R&D. We present Surge-RSI (RSI: recursive self-improvement), in which an AI agent gets 12 hours and a metered $10,000 to post-train a released production model, Inkling 2 Small (594 billion parameters, 17 billion active), for one of four professional-work benchmarks. The balance also pays for a teacher and grader model. The agent is scored by the lift of its last submitted checkpoint over the untrained model on tasks it is not given. To our knowledge, ours is the only such benchmark that gives the agent tasks written by domain experts for the kind of work being scored, each with a grading rubric, from non-public datasets (1,268 to 7,971 tasks per benchmark, for training and validation). In 20 runs by five agents, one of them Inkling 2 Small training itself, four full-p
    
[^194]: 非相干反馈：在正交化预训练中消除残差流的大规模激活

    Incoherent Feedback: Eliminating Residual-Stream Massive Activations in Orthogonalized Pretraining

    [https://arxiv.org/abs/2612.31016](https://arxiv.org/abs/2612.31016)

    提出HadaSmooth——在最终归一化与输出头之间插入固定的Kronecker Hadamard旋转，切断语言模型头与主干之间的三环节反馈回路，从而在9B MoE Transformer正交化预训练中消除残差流大规模激活，且零参数、推理零开销。

    

    即使一个9B混合专家Transformer的每个主干矩阵都采用旋转等变的Muon优化器，由于词嵌入和输出头仍使用AdamW，某一后层残差坐标仍会吸收最终归一化输入能量的近一半。我们将这些大规模激活追溯到一个与语言模型头相关的三环节反馈回路：交叉熵校准会沿隐藏状态均值注入一个词元共享的梯度（无论是否存在显式词表偏置），头侧的AdamW破坏了旋转对称性，而共享坐标将该轴反馈回主干。我们通过HadaSmooth切断这一回路——它是在最终归一化与输出头之间施加的一个固定Kronecker Hadamard旋转，为正交化预训练补齐了缺失的边界组件。HadaSmooth不增加任何参数，开销可忽略不计，并可代数地折叠进输出头（W_deploy <- W H），从而实现零开销推理。在9B预训练中，HadaSmooth将……（摘要原文在此处截断）

    arXiv:2612.31016v1 Announce Type: new  Abstract: Even when every trunk matrix of a 9B Mixtureof-Experts Transformer uses rotation-equivariant Muon, one late-layer residual coordinate still absorbs nearly half of the final normalization input energy because embeddings and the output head remain on AdamW. We trace these massive activations to a three-link feedback loop with the language-model head: cross-entropy calibration injects a token-shared gradient along the hidden-state mean (with or without explicit vocabulary biases), head-side AdamW breaks rotational symmetry, and shared coordinates feed that axis back into the trunk. We cut this loop with HadaSmooth, a fixed Kronecker Hadamard rotation between final normalization and the output head, supplying the missing boundary piece for orthogonalized pretraining. HadaSmooth adds zero parameters, adds negligible overhead, and folds algebraically into the head (Wdeploy <- WH) for zero-overhead inference. In 9B pretraining, HadaSmooth cuts 
    
[^195]: DiffAR：块内自回归解码实现高效扩散语言模型

    DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models

    [https://arxiv.org/abs/2612.30417](https://arxiv.org/abs/2612.30417)

    DiffAR在自回归架构内将扩散建模与序列生成角色分离——双向编码器并行编码掩码块、因果解码器在双流目标下逐token解码——使1B模型在匹配GPT-1B性能的同时解码速度提升1.97倍，且逐token刷新编码器可进一步超越GPT-1B。

    

    掩码扩散语言模型能够跨位置并行生成，但在相同训练计算量下仍落后于自回归（AR）模型，并且当每步同时生成多个token时性能会下降。这两种代价都源于已知的性质：掩码扩散训练将AR损失在所有解码顺序上取平均，而并行生成至少会产生与其条件多元互信息相当的误差。我们提出DiffAR，在AR架构内部将这两种角色分离：一个双向编码器并行表示每个被掩码的块，一个因果解码器在双流目标下按顺序生成token，该目标将去噪与精确的下一token监督配对。在1B规模下，DiffAR在六个任务的平均成绩上与GPT-1B相当，同时在块刷新模式下解码速度提升1.97倍；而在相同权重下逐token刷新编码器则超越了GPT-1B。在相同训练token数下扩展至16B规模，这种token刷新的优势在预训练和中期训练阶段均得以延续。

    arXiv:2612.30417v1 Announce Type: cross  Abstract: Masked diffusion language models parallelize generation across positions, yet they trail autoregressive (AR) models at equal training compute and degrade when each step emits multiple tokens. Both costs stem from known properties: masked-diffusion training averages the AR loss over all decoding orders, and parallel emission errs by at least its conditional multi-information. We introduce DiffAR to separate these two roles within an AR architecture. A bidirectional encoder represents each masked block in parallel, and a causal decoder emits tokens sequentially under a dual-stream objective pairing denoising with exact next-token supervision. At 1B, DiffAR matches GPT-1B on a six-task average while decoding 1.97x faster under block refresh, and refreshing the encoder per token on the same weights outperforms GPT-1B. Scaling to 16B at equal training tokens transfers this token-refresh lead across pretraining and midtraining, while midtrai
    
[^196]: Image2MUA：基于脑区结构化视觉专家路由的猕猴试次级别多单元活动生成建模

    Image2MUA: Generative Modeling of Trial-Level Macaque MUA with Area Structured Visual Expert Routing

    [https://arxiv.org/abs/2612.30364](https://arxiv.org/abs/2612.30364)

    提出条件校正流模型 Image2MUA，通过群体自注意力与脑区结构化的视觉专家路由，从图像生成猕猴 V1、V4 和 IT 皮层的试次级别多单元活动，在预测精度、边际分布保真度和协方差结构上超越确定性和扩散模型基线。

    

    我们提出了 Image2MUA，这是一个条件校正流模型，能够根据每张训练图像生成猕猴初级视觉皮层（V1）、视觉区域 V4 和下颞叶（IT）皮层的联合多单元活动（MUA）。群体自注意力机制建模协调的试次变异性，而因子化的视觉专家路由将通道偏好与图像依赖的调整相结合，为每个通道混合视觉表征。在两只猕猴上的实验表明，生成的响应能够捕捉边际试次分布、归一化的跨通道共波动模式，以及平均协方差和图像依赖的协方差；其平均值优于所评估的确定性编码基线。与相同视觉和路由骨干上的确定性回归、高斯输出和扩散模型相比，Image2MUA 在平均预测、边际分布保真度和平均协方差方面均有所提升。通道和图像路由实现了最接近的……（摘要在此处被截断）

    arXiv:2612.30364v1 Announce Type: new  Abstract: We introduce Image2MUA, a conditional rectified flow model that generates joint multi-unit activity (MUA) in macaque primary visual cortex (V1), visual area V4, and inferior temporal (IT) cortex from one response per training image. Population self-attention models coordinated trial variability, while factorized visual expert routing combines channel preferences with image-dependent adjustments to mix visual representations for each channel. Across two macaques, generated responses capture marginal trial distributions, normalized cross-channel cofluctuation patterns, and both average and image-dependent covariance; their averages outperform the evaluated deterministic encoding baselines. Compared with deterministic regression, Gaussian outputs, and diffusion on the same visual and routing backbone, Image2MUA improves mean prediction, marginal distribution fidelity, and average covariance. Channel and image routing achieves the closest ma
    
[^197]: Parallax：跨多个世界模拟组织中的AI采纳

    Parallax: Simulating Organizational AI Adoption Across Many Worlds

    [https://arxiv.org/abs/2612.30254](https://arxiv.org/abs/2612.30254)

    Parallax是一个利用LLM智能体仿真研究组织干预的框架，通过在多个相同初始条件的世界中并行重放每项干预，生成结果分布以支持定量比较，并借助各世界的行为与对话记录揭示定性现象。

    

    当领导者引入一项干预措施（如新的激励、政策或工具）时，其对行为的影响难以预测。大语言模型（LLM）智能体仿真已被提出作为探索此类问题的一种途径，但它们如何帮助决策者设计、观察和评估干预措施，并量化由此涌现的效果，仍不清楚。我们提出了Parallax，这是一个通过LLM智能体仿真研究混合社会环境中干预措施的框架。在该框架中，基于规则的环境决定行动的后果，而每个扮演个体的智能体则以自然语言进行行动和交流。Parallax在具有相同初始条件的众多世界中对每项干预措施进行重放。并行运行产生结果的分布以供定量比较，而每个世界的行为与对话记录则有助于揭示干预设计者感兴趣的定性现象。

    arXiv:2612.30254v1 Announce Type: cross  Abstract: When leaders introduce an intervention, such as a new incentive, policy or tool, its effect on behaviour is difficult to predict. Large language model (LLM) agent simulations have been proposed as one way to explore such questions, yet it remains unclear how they can help decision makers design, observe and evaluate interventions and quantify the effects that emerge. We present Parallax, a framework for studying interventions through LLM agent simulations of hybrid social settings, in which a rule-based environment determines the consequences of actions while agents, each taking the role of an individual, act and communicate in natural language. Parallax replays each intervention across many worlds with identical starting conditions. Parallel runs give a distribution of outcomes for quantitative comparison, while each world's record of actions and conversations helps reveal qualitative phenomena of interest to intervention designers. O
    
[^198]: REINFORCE-K：基于KL正则化重要性采样的稳定异步强化学习

    REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling

    [https://arxiv.org/abs/2612.27713](https://arxiv.org/abs/2612.27713)

    REINFORCE-K通过保留未裁剪的重要性采样并仅添加一个前向KL惩罚项，使学习器分布贴近推理引擎记录的概率，以极简的方式同时解决了异步强化学习中的权重滞后与内核不匹配问题。

    

    异步强化学习（RL）允许语言模型在其推理生成仍在进行的同时继续学习，但代价是一种不匹配：推理引擎和学习器对同一个token赋予不同的概率，原因是引擎的权重较旧（权重滞后），且其数值内核存在差异（内核不匹配）。常见的修正手段如掩码和裁剪通过放弃精确性来换取稳定性；而训练器-推理不变性（TII）通过工程手段消除内核不匹配来保持重要性采样（IS）的精确性，但这即使借助编码智能体也很难实现，且没有解决权重滞后问题。我们提出REINFORCE-K，一种简单得多的方法：它保留未裁剪的重要性采样，并仅增加一个损失项——一个前向KL惩罚，使学习器保持接近引擎记录的概率，无论不匹配来源于何处。该惩罚针对的正是使重要性采样不稳定的根源：我们证明，对于有界比率，它可以界定……（原文摘要在此处截断）

    arXiv:2612.27713v1 Announce Type: cross  Abstract: Asynchronous reinforcement learning (RL) lets a language model keep learning while its rollouts are still being generated, at the price of a mismatch: the rollout engine and the learner assign different probabilities to the same token, because the engine's weights are older (weight lag) and its numerical kernels differ (kernel mismatch). Common corrections such as masks and clipping buy stability by giving up exactness, while trainer-inference invariance (TII) keeps importance sampling (IS) exact by engineering the kernel mismatch away, which is hard even with a coding agent and leaves weight lag untouched. We propose REINFORCE-K, a much simpler method: it keeps unclipped IS and adds one loss term, a forward-KL penalty that keeps the learner close to the probabilities the engine recorded, whichever source the mismatch comes from. The penalty targets what makes IS unstable: we prove that, for bounded ratios, it bounds the variance of th
    
[^199]: 从功能冗余到社会可弃性：论技术成功的有限权威

    From Functional Superfluity to Social Dispensability: On the Bounded Authority of Technical Success

    [https://arxiv.org/abs/2612.27270](https://arxiv.org/abs/2612.27270)

    本文提出区分“功能冗余”与“社会可弃性”两个概念，论证AI系统的技术成功只能赋予机构实际操作权力，而不构成消除人类岗位的制度性权威，从而使技术成就本身成为需要伦理审视的对象。

    

    一个AI系统可以满足机构的绩效标准，但这并不能决定它是否可以消除人类岗位。本文区分了“功能冗余”（即某项贡献对选定目标而言并非必要）与“社会可弃性”（即机构将某个人类岗位视为不再必要）。电车难题-阿伦特-生成式AI的建构形成了一个单一机制：一个仅对受限问题有效的目的限定标准，获得了关于谁的贡献具有效力的制度性力量，而生成式AI则提供了在无需以往实践的情况下获得满足标准的产出的手段。这一机制解释了生产性判断如何成为对参与权行使制度性权力的基础。由此，技术成功本身成为了一个伦理对象：它能够赋予机构实际权力，却不授予其施加损失的权威。绩效证据具有六种特定于理由的角色，但无法解决理由层面的争议。

    arXiv:2612.27270v1 Announce Type: cross  Abstract: An AI system can meet an institution's performance criterion without settling whether it may eliminate the human position. We distinguish functional superfluity, a contribution's non-necessity for a selected goal, from social dispensability, an institution's treatment of a human position as no longer necessary. The trolley-Arendt-GenAI construction forms a single mechanism: a purpose-bounded criterion valid for a restricted question acquires institutional force over whose contribution counts, while generative AI supplies the means to obtain criterion-satisfying outputs without the practices that formerly produced them. This mechanism explains how production judgments become bases for institutional power over participation. Technical success thereby becomes an ethical object: it can give institutions practical power without conferring authority to impose loss. Performance evidence has six reason-specific roles, but cannot resolve reason
    
[^200]: 基于智能体循环的自动化航天任务设计

    Automated Space Mission Design via Agentic Loops

    [https://arxiv.org/abs/2612.25639](https://arxiv.org/abs/2612.25639)

    本文提出一个由LLM编码智能体驱动的循环框架，能自动诊断轨迹验证失败原因并修改规划工具与动力学模型，配合不变的独立验证模块实现航天任务设计的自动化，并在椭圆轨道交会、地月低能量转移和欧罗巴快船任务段上验证了有效性。

    

    航天任务设计通常通过反复迭代进行：先在易于处理的规划模型中生成标称轨迹，再由独立的仿真（如统计导航分析或科学回报评估）加以验证。当验证发现失败时，工程师必须判断失败来源并决定修改内容，范围涵盖所采用的动力学模型、算法及相关参数。本文提出一个框架，其中基于大语言模型（LLM）的编码智能体负责提出这些修改、编排现有设计工具，并在工具不足时修改规划器或自行编写分析代码，同时由一个独立的验证模块依据不变的验收标准评估每个标称轨迹候选方案。该框架在三个具有挑战性的问题上得到验证：椭圆轨道交会、地球—月球低能量转移，以及欧罗巴快船任务的一个任务段。

    arXiv:2612.25639v1 Announce Type: cross  Abstract: Space mission design proceeds through repeated cycles in which a nominal trajectory is generated in a tractable planning model and then verified by an independent simulation, such as statistical navigation analysis or evaluation of scientific returns. When verification reveals a failure, engineers must decide where it comes from and what to revise, spanning from the adopted dynamics model to algorithms and associated parameters. This paper presents a framework in which a large language model (LLM)-based coding agent proposes these revisions, orchestrates the existing design tools, and revises the planner or writes its own analysis code when they fall short, while an independent verification module evaluates every nominal trajectory candidate against unchanged acceptance criteria. The framework is demonstrated on three challenging problems: an elliptic-orbit rendezvous, an Earth--Moon low-energy transfer, and a segment of Europa Clipper
    
[^201]: 人工智能的比特-词元（BIT-TOKEN）理论

    A BIT-TOKEN Theory of Artificial Intelligence

    [https://arxiv.org/abs/2612.19100](https://arxiv.org/abs/2612.19100)

    该论文提出“比特-词元”理论框架，将经典信息论（原子为比特、任务是恢复）与语义信息论（原子为词元、任务是预测）统一起来，用以从信息论角度解释大语言模型中下一词元预测、词元复杂度及注意力-前馈网络划分等Transformer架构设计的最优性。

    

    尽管大语言模型（LLM）取得了巨大成功，但当前主流范式只能依靠不断攀升的计算与数据投入来维持。本专著提出了一种比特-词元（BIT-TOKEN）理论，其结构由韦弗的三个层次与香农、柯尔莫哥洛夫两条轴线交叉构成。层次A回顾经典信息论及其柯尔莫哥洛夫对偶，其中原子是比特，任务是将其恢复。层次B则用语义信息论打开LLM的黑箱，其中原子变为词元，任务是预测它。词元是语义向量，Transformer在其上本质上是用于下一词元预测（NTP）的非线性向量自回归（B.0）；有向信息导出了NTP-Granger论题，其对偶成本——词元复杂度——为推理设定了下限（B.1）；注意力与前馈网络（Attention-FFN）的划分通过序贯信息瓶颈（IB）和费舍尔-拉奥几何被证明是最优的（B.2）；注意力机制经由Hirschfeld-Gebelein-Renyi模态分解，被证明是一阶最优的IB编码器……

    arXiv:2612.19100v1 Announce Type: cross  Abstract: Despite the successes of LLMs, the prevailing paradigm sustains itself only by ever-escalating expenditures of compute and data. This monograph advances a BIT-TOKEN Theory structured as Weaver's three levels crossed with Shannon and Kolmogorov axes. Level A reviews Classical Information Theory and its Kolmogorov dual, where the atom is the BIT and the task is to recover it. Level B opens the LLM black box with Semantic Information Theory, where the atom becomes the TOKEN and the task is to predict it. Tokens are semantic vectors on which the Transformer is a non-linear vector autoregression for next-token prediction (NTP) (B.0); directed information yields an NTP-Granger thesis, whose cost dual, token complexity, floors inference (B.1); the Attention-FFN split is optimal via the sequential information bottleneck (IB) and Fisher-Rao geometry (B.2); Attention is a first-order optimal IB encoder via Hirschfeld-Gebelein-Renyi modal decompo
    
[^202]: EvaMM：面向长视频推理的多模态记忆中的关系性证据访问

    EvaMM: Relational Evidence Access in Multimodal Memory for Long-Video Reasoning

    [https://arxiv.org/abs/2612.18196](https://arxiv.org/abs/2612.18196)

    EvaMM提出了一种多模态记忆框架，通过将观察结果组织为证据笔记并动态聚合为事件层级，实现了长视频推理中关系性证据的构建与跨事件访问。

    

    长视频推理需要在庞大的视频内容中定位特定细节，而重要的时刻可能被埋没在相似的重复性活动之中。对这些细节的区分和解读往往依赖于相关的上下文，而复杂的问题则可能需要将来自视频不同部分的相关证据整合起来。我们提出了EvaMM，一个在记忆构建和检索过程中实现关系性证据访问的多模态记忆框架。在构建阶段，EvaMM将围绕共同焦点相互支持的观察结果组合为“证据笔记”，并动态地将相关笔记组织为跨越连贯活动的“事件”。在检索阶段，无论是笔记还是事件摘要匹配成功，系统都会返回对应的事件及其全部笔记，从而提供来自周围活动的相关证据。为了实现跨事件的证据检索，EvaMM可以利用问题中明示或暗示的关系来……

    arXiv:2612.18196v1 Announce Type: cross  Abstract: Long-video reasoning requires locating specific details in extensive video content, where important moments can be buried among similar recurring activities. Distinguishing and interpreting these details often depends on related context, while complex questions may require bringing together related evidence from different parts of the video. We introduce EvaMM, a multimodal memory framework for relational evidence access during memory construction and retrieval. During construction, EvaMM groups mutually supporting observations around a shared focus into an Evidence Note, and dynamically organizes related Notes into an Event spanning a coherent activity. During retrieval, a match on either a Note or an Event summary returns the corresponding Event together with all of its Notes, providing related evidence from the surrounding activity. To retrieve evidence across events, EvaMM can use relations expressed or implied by the question to l
    
[^203]: nGPT中残差种群的演化

    Evolution of Residual Populations in nGPT

    [https://arxiv.org/abs/2612.14983](https://arxiv.org/abs/2612.14983)

    本文提出将nGPT中每个token的残差表示从单一状态扩展为超球面上的状态种群，并借用进化策略的视角将前向传播视为残差种群的逐代演化过程，在高达7B参数的混合MoE模型中进行了研究。

    

    归一化Transformer（nGPT）通过将模型参数向量和激活向量约束在单位超球面上，实现了超球面表示学习。我们将每个token的残差表示从单一状态扩展为该超球面上的一个状态种群。借用进化策略的记号，我们将每一层视为一个世代，其中μ个父代状态产生λ个子代状态。由此，前向传播过程可被视为初始残差种群经历连续世代的演化过程。我们在总参数量高达7B的混合nGPT MoE模型中研究了残差种群的演化。

    arXiv:2612.14983v1 Announce Type: new  Abstract: The normalized Transformer (nGPT) realizes hyperspherical representation learning by constraining model parameter vectors and activation vectors to the unit hypersphere. We extend the residual representation of each token from a single state to a population of states on this hypersphere. Borrowing the notation of Evolution Strategies, we view each layer as a generation in which \(\mu\) parent states produce \(\lambda\) offspring states. The forward pass can then be viewed as the evolution of an initial residual population through successive generations. We investigate the evolution of residual populations in hybrid nGPT MoE models with up to 7B total parameters.
    
[^204]: GaNsZO：面向内存高效大语言模型微调的高斯-牛顿步长零阶优化

    GaNsZO: Gauss-Newton Step-sized Zeroth-Order Optimization for Memory-Efficient LLM Fine-Tuning

    [https://arxiv.org/abs/2612.07143](https://arxiv.org/abs/2612.07143)

    提出GaNsZO算法，通过沿下降方向估计二阶导数并作为步长缩放因子，实现内存与计算高效的零阶优化，在降低内存开销的同时提升大语言模型微调的鲁棒性和收敛速度。

    

    大规模微调大语言模型越来越受到反向传播内存成本的限制。零阶（ZO）优化器（如MeZO）通过仅依赖前向传播来缓解这一瓶颈，但它们往往存在收敛缓慢的问题。近期的工作如HiZOO利用对角Hessian估计器作为预条件子来加速，但这会带来与训练参数规模相当的额外内存成本。此外，含噪声的对角Hessian估计常常导致训练不稳定。在这项工作中，我们提出了高斯-牛顿步长零阶优化算法，这是一种内存和计算高效的零阶优化器。GaNsZO沿下降方向估计方向二阶导数，并将其用作步长缩放因子，在降低内存开销的同时提高了鲁棒性。为了实现高效估计，GaNsZO利用了模型的复合结构……

    arXiv:2612.07143v1 Announce Type: cross  Abstract: Fine-tuning large language models at scale is increasingly constrained by the memory cost of backpropagation. Zeroth-order (ZO) optimizers (e.g., MeZO) alleviate this bottleneck by relying solely on forward passes, but they often suffer from slow convergence. Recent works such as HiZOO utilize diagonal Hessian estimators as preconditioner for acceleration, yet this incurs additional memory costs comparable to training parameters. Moreover, the noisy diagonal Hessian estimates often lead to training instabilities. In this work, we introduce the \textbf{Ga}uss-\textbf{N}ewton \textbf{s}tepsized \textbf{Z}eroth-\textbf{O}rder (GaNsZO) algorithm, a \emph{memory- and computation-efficient} ZO optimizer. GaNsZO estimates the directional second derivative along the descent direction and uses it as a stepsize scaling factor, reducing memory overhead while improving robustness. To estimate efficiently, GaNsZO exploits the model's composite stru
    
[^205]: Thor2：基于对齐运动-力先验的力感知人形机器人全身控制

    Thor2: Force-Aware Humanoid Whole-Body Control from Aligned Motion-Force Priors

    [https://arxiv.org/abs/2612.05666](https://arxiv.org/abs/2612.05666)

    提出了力感知人形全身控制框架Thor2，通过便携式系统采集时空对齐的运动-力演示数据，结合四阶段渐进式训练与有界残差分支，使机器人能在承受外部负载的同时保持运动跟踪精度与全身平衡。

    

    执行接触密集型任务的人形机器人必须在外部负载下同时保持运动跟踪精度与全身平衡。然而，传统模仿学习依赖于缺乏同步力信息的纯运动学演示，而仿真中启发式合成的力无法捕捉真实的运动-力相位耦合，且往往会降低无负载情况下的跟踪保真度。我们提出Thor2，一个从同步运动-力演示中学习的力感知全身控制框架。该便携式数据采集系统集成VR动作捕捉与双手三轴力传感，用于记录时空对齐的全身姿态与手部作用力，这些数据经过动力学可行性缩放后，在随机手部扰动下与大规模开源动作数据混合。通过四阶段渐进式训练范式，Thor2引入有界的特征空间残差分支，以缓解混合训练过程中的表征干扰……（原文摘要在此处截断）

    arXiv:2612.05666v1 Announce Type: cross  Abstract: Humanoid robots performing contact-rich tasks must maintain motion tracking accuracy and whole-body balance under external loads. However, conventional imitation learning relies on kinematic-only demonstrations lacking synchronized forces, whereas heuristic synthetic forces in simulation fail to capture realistic motion-force phase coupling and often degrade unloaded tracking fidelity. We present Thor2, a force-aware whole-body control framework learned from synchronized motion-force demonstrations. Our portable acquisition system integrates VR motion capture with bimanual 3-axis force sensing to record spatiotemporally aligned whole-body poses and hand forces, which undergo dynamics-feasible scaling and are mixed with large-scale open-source motions under random hand perturbations. Through a four-stage progressive training paradigm, Thor2 introduces a bounded feature-space residual branch to mitigate representational interference duri
    
[^206]: BRAPO：用于样本高效的LLM引导程序搜索的信念精炼与程序优化交替框架

    BRAPO: Alternating Belief Refinement and Program Optimization for Sample-Efficient LLM-Guided Program Search

    [https://arxiv.org/abs/2611.39790](https://arxiv.org/abs/2611.39790)

    BRAPO提出将信念精炼与程序优化交替进行的框架，让LLM智能体通过低成本先导实验提前预测并修正关于程序性能的竞争性假设，从而在评估预算受限时显著提升LLM引导程序搜索的样本效率。

    

    大语言模型（LLM）引导的程序搜索主要学习哪些程序表现良好，而它所获得的关于程序为何表现良好的知识却停留在未经任何评估检验的文本之中。当评估成本高昂时，这些未经检验的信念会限制样本效率，因为它们决定了哪些候选程序会被评估。我们将预算受限的程序搜索视为两个相互依赖的过程：精炼关于程序为何表现良好的信念，以及优化程序本身。我们提出信念精炼与程序优化交替进行（Alternating Belief Refinement and Program Optimization）的框架，其中每一轮先通过低成本的先导实验精炼预测性信念，再由精炼后的信念选择一个候选程序进行正式评估。BRAPO通过LLM智能体实现这一框架：这些智能体提出相互竞争的假设、提前预测其实验结果，并根据先导实验的结果修正假设。在两个组合优化任务和两个模型训练……（原文摘要在此处截断）

    arXiv:2611.39790v1 Announce Type: new  Abstract: Large language model (LLM)-guided program search learns mainly which programs perform well. What it learns about why they perform well stays in text that no evaluation tests. When evaluations are expensive, these untested beliefs limit sample efficiency, because they decide which candidates are evaluated. We treat budget-constrained program search as two interdependent processes: refining beliefs about why programs perform well and optimizing programs. We propose alternating belief refinement and program optimization, a framework in which each round refines predictive beliefs with inexpensive pilot experiments before the refined beliefs choose a candidate for formal evaluation. BRAPO implements this framework with LLM agents that state competing hypotheses, forecast the outcomes of their experiments in advance, and revise their hypotheses in light of the pilot outcomes. On each of two combinatorial optimization tasks and two model-traini
    
[^207]: 基于动作块的提升贝尔曼线性规划用于引导视觉-语言-动作（VLA）策略

    Lifted Bellman Linear Programming over Action Chunks for Steering VLA Policies

    [https://arxiv.org/abs/2611.39337](https://arxiv.org/abs/2611.39337)

    提出提升贝尔曼线性规划（LBLP），在以h步动作块为动作的宏观MDP上通过线性规划而非时序差分学习来获得评论家，无需目标网络、Q集成或训练中调用策略，从而引导冻结的VLA策略在测试时更好地选择动作块。

    

    视觉-语言-动作（VLA）模型通过模仿学习进行训练，因此受限于演示数据的质量，并且无法利用部署后所收集的经验。从这些经验中学到的评论家（critic）可以对冻结的VLA在测试时采样的动作块进行评分，但现有的评论家通过时序差分（TD）学习进行训练，并依赖目标网络和集成方法来保持稳定。我们转而从线性规划中获得评论家。我们在以h步动作块为动作的宏观MDP上构建了提升贝尔曼线性规划（LBLP），证明其唯一解是数据中动作块上的最优Q值和V值，并用乘子法求解该规划（CAL-LBLP）：在一个视觉-语言骨干网络上使用单个Q和V，无需目标网络，无需Q集成，训练过程中也无需调用任何策略。由于评论家倾向于高估其在训练中未见过的动作块……（原文摘要到此被截断）

    arXiv:2611.39337v1 Announce Type: cross  Abstract: Vision-language-action (VLA) models are trained by imitation learning, so they are limited by the quality of their demonstrations and cannot use the experience that they gather after deployment. A critic learned from this experience can score the action chunks that a frozen VLA samples at test time, but existing critics are trained by temporal-difference (TD) learning and rely on target networks and ensembles to keep it stable. We instead obtain the critic from a linear program. We formulate the Lifted Bellman Linear Program (LBLP) on the macro MDP whose actions are $h$-step action chunks, prove that its unique solution is the optimal $Q$ and $V$ over the chunks in the data, and solve it with the method of multipliers (CAL-LBLP): a single $Q$ and $V$ on one vision-language backbone, with no target network, no $Q$ ensemble, and no call to any policy during training. Since a critic tends to overestimate chunks that it did not see in trai
    
[^208]: 跨任务共享修正：面向预训练机器人策略的可泛化动作编辑研究

    Sharing Corrections across Tasks: A Study of Generalizable Action Editing for Pretrained Robot Policies

    [https://arxiv.org/abs/2611.38517](https://arxiv.org/abs/2611.38517)

    该研究证明，在大量源任务上训练的单个共享动作编辑器可泛化到从未见过的任务上，将LIBERO-130的held-out成功率从23.3%提升至50.0–57.6%，且收益随源任务广度增加而增大、受损随修正幅度减小而降低。

    

    动作编辑方法通过在线强化学习来改进冻结的机器人策略，但通常一次只针对一个任务。我们测试了单个共享编辑器能否迁移到编辑器从未训练过的任务上——在这些任务上基础策略已进行过微调，但编辑器并未在其上训练。在LIBERO-130基准上，基于三种训练方案在112个源任务上训练的编辑器，将held-out任务的平均成功率从23.3%提升至50.0–57.6%，且在这些任务上未做任何更新。每个“基础策略-编辑器”回合对的结果可分为被拯救、保持、受损或仍然失败，净收益为拯救减去受损。随着源任务广度的增加，拯救率上升而受损率下降，但六个16任务方案在源任务上的表现排名无法延续到held-out任务。收益集中在基础策略很少能解决的任务上，而受损则集中在基础策略至少能解决一半的任务上。受损程度与修正幅度相关：软惩罚方案仅损害4.9–6.2%的held-out回合，而带输出界限的方案损害达10.2%，且在推理时将修正幅度减半可降低损害。

    arXiv:2611.38517v1 Announce Type: cross  Abstract: Action-editing methods refine frozen robot policies via online reinforcement learning, typically one task at a time. We test whether a single shared editor transfers to editor-held-out tasks, on which the base policy was fine-tuned but no editor was trained. On LIBERO-130, editors trained on 112 source tasks under three recipes raise mean held-out success from 23.3% to 50.0-57.6% with no update on those tasks. Each base-editor episode pair is rescued, kept, harmed, or still failed, and the gain is rescue minus harm. Rescue grows and harm falls with source breadth, while the source-task ranking of six 16-task recipes does not carry over to held-out tasks. Gains concentrate on tasks the base rarely solves, and harm on tasks it solves at least half the time. Harm follows correction size: soft-penalty recipes harm 4.9-6.2% of held-out episodes, against 10.2% with output bounds, and halving the correction at inference lowers harm. A fixed s
    
[^209]: WorldOcc：一个面向闭环评估的实时占用栅格模拟器，支持多样化且可学习的交通行为

    WorldOcc: A Real-Time Occupancy Simulator Towards Closed-Loop Evaluation with Diverse and Learnable Traffic Behaviors

    [https://arxiv.org/abs/2611.36881](https://arxiv.org/abs/2611.36881)

    提出WorldOcc，一个无需学习型世界模型的实时占用栅格模拟器，通过策略-场景解耦架构实现高保真、长时程的闭环评估，并能展现多样化、可学习的交通行为。

    

    近年来，自动驾驶的闭环仿真受到了广泛关注，然而据我们所知，目前尚无占用栅格模拟器能够同时做到实时、高保真、支持长时程，并能展现出多样化、可学习的交通行为。这一不足主要源于当前普遍的做法：将占用栅格模拟器构建在学习型世界模型之上，导致场景演化与交通参与者（即行为主体）的决策相互纠缠。因此，我们重新思考了占用栅格模拟器是否必须依赖学习型世界模型，并提出了WorldOcc——一个快速、忠实且能在长时间推演中持续运行的占用栅格模拟器，而无需依赖学习型世界模型。其核心是一个策略-场景解耦架构，它将场景转移与行为主体策略独立建模，使各自发挥自身的作用：场景转移负责保真度，策略负责多样性与灵活性。为了在长时程上实现高保真度，我们设计（原文摘要在此处截断）

    arXiv:2611.36881v1 Announce Type: new  Abstract: Closed-loop simulation for autonomous driving has garnered widespread attention in recent years, yet, to our knowledge, no occupancy simulator is at once real-time, high-fidelity, long-horizon, and able to exercise diverse, learnable traffic. This shortfall stems largely from the prevailing practice of building occupancy simulators on a learned world model, which entangles scene evolution with the decision making of traffic participants (i.e., actors). We therefore rethink whether an occupancy simulator must rely on a learned world model, and propose WorldOcc, an occupancy simulator that is fast, faithful, and sustained over long rollouts, without a learned world model. At its core is a policy-scene disentangled architecture that models the scene transition and the actor policy independently, so each serves its own end, the transition for fidelity and the policy for diversity and flexibility. For high fidelity over a long horizon, we des
    
[^210]: 将智能体轨迹编译为类型化工作流，以更低成本、更快速度执行重复性任务

    Compiling Agent Traces into Typed Workflows for Cheaper and Faster Execution of Recurring Tasks

    [https://arxiv.org/abs/2611.36322](https://arxiv.org/abs/2611.36322)

    该论文提出一种编译方法，将智能体处理重复任务的成功轨迹编译为由EXECUTE（计算与工具调用）、DECIDE（有界选择）和GENERATE（开放式生成）三类节点构成的类型化有向图中间表示，由引擎执行并仅在需要时调用模型，从而摆脱智能体循环和上下文开销，实现重复性任务更低成本、更快速的执行。

    

    LLM智能体能够解决广泛的数字任务，基准测试显示在跨多个应用、包含多个步骤的请求上已报告了很高的成功率。然而，这些工作中有很大一部分是重复性的：用户一次又一次地提出同类修改请求，例如移动闹钟或重新安排会议，只是数据不同而流程相似。因此，为每个实例都运行完整的智能体代价高昂。为此，我们提出了一种面向此类工作流的中间表示：一个有向图，其节点按输出空间分为三类——EXECUTE用于计算和工具调用，DECIDE用于在图所声明的候选者中做出一次有界选择，GENERATE用于其余的开放式生成。其思路是，由一个编译器智能体获取成功的轨迹并将其编译为这种表示形式。随后由引擎运行该图，仅在节点声明需要时才调用模型，因此部署时既无需保留智能体循环，也无需保留其上下文。我们……

    arXiv:2611.36322v1 Announce Type: new  Abstract: LLM agents solve a wide range of digital tasks, and benchmarks now report high success on requests that span several applications and many steps. However, much of that work is repetitive: a user asks for the same kind of change again and again, such as moving an alarm or rescheduling a meeting, with different data but a familiar procedure. Running the full agent for every instance is therefore expensive. To this aim, we propose an intermediate representation for such workflows: a directed graph whose nodes fall into three categories by output space, EXECUTE for computation and tool calls, DECIDE for one bounded choice over candidates the graph declares, and GENERATE for the open-ended rest. The idea is that a compiler agent takes the successful traces and compiles them into such a representation. An engine then runs the graph, calling a model only where a node declares one, so a deployment keeps neither the agent loop nor its context. We
    
[^211]: QASparse：具有定制预算与令牌的查询自适应稀疏注意力

    QASparse: Query-Adaptive Sparse Attention with Tailored Budgets and Tokens

    [https://arxiv.org/abs/2611.29280](https://arxiv.org/abs/2611.29280)

    QASparse提出了一种查询自适应的稀疏注意力机制，在保留跨头共享重要性估计效率的同时，根据查询需求动态定制计算预算与令牌选择，并借助专用内核高效执行，从而加速大模型长序列预填充推理。

    

    大型语言模型中的长序列推理受到预填充阶段高成本的制约，其中密集注意力的计算量随上下文长度呈二次方增长。利用注意力头之间的相似性提供了一种减少冗余计算的途径。此前这一方向的方法依赖于局部的查询观测来确定头级别的计算复用或预算分配。然而，头间相似性并不意味着各查询区域具有统一的需求，因此如何适应不同查询区域变化的预算需求和令牌选择偏好成为一个关键挑战。我们提出了QASparse，一种具备硬件高效执行能力的查询自适应稀疏注意力机制。QASparse在保留共享跨头重要性估计效率的同时，使计算预算和令牌选择适应查询需求，并通过专用内核执行这些动态稀疏决策。其查询自适应性源于两个（内容在此处截断）……

    arXiv:2611.29280v1 Announce Type: cross  Abstract: Long-sequence inference in large language models is constrained by the high cost of prefilling, where dense attention scales quadratically with context length. Exploiting similarity across attention heads offers a way to reduce redundant computation. Prior approaches in this direction have relied on localized query observations to determine head-level computation reuse or budget allocation. However, inter-head similarity does not imply uniform query requirements, leaving adaptation to varying budget needs and selection preferences across query regions a key challenge. We introduce QASparse, a Query-Adaptive Sparse attention mechanism with hardware-efficient execution. QASparse preserves the efficiency of shared cross-head importance estimation while adapting computational budgets and token selections to query requirements, and it executes these dynamic sparse decisions through dedicated kernels. Its query adaptivity stems from two comp
    
[^212]: HiUni：在共享视觉空间中协调理解与生成

    HiUni: Harmonizing Understanding and Generation in Shared Visual Space

    [https://arxiv.org/abs/2611.26107](https://arxiv.org/abs/2611.26107)

    HiUni 通过让理解与生成任务共享同一个语言对齐的 ViT 和密集 Transformer 骨干网络、仅将任务特定计算放在输出端，并借助像素扩散机制解决优化困难与细节丢失问题，实现了高度参数共享的统一多模态模型。

    

    统一多模态模型旨在在单一框架内同时支持视觉理解与生成。然而，主流方法往往将视觉表示或骨干网络计算分离开来，以适应这两项任务的不同需求，这限制了模型统一化的程度。本文提出 HiUni，重新审视这一设计选择，并探索预训练视觉语言模型能否通过广泛的参数共享直接扩展为一个统一模型。具体而言，HiUni 为理解与生成两种能力复用同一个与语言对齐的 ViT 和密集 Transformer 骨干网络，同时将任务特定的计算限制在输出端。然而这样的设计带来了两个关键挑战：像素空间中的生成难以优化，且预训练 ViT 的语义抽象会丢弃图像合成所需的细粒度空间细节。为应对这些挑战，HiUni 引入了像素扩散机制（摘要在此处被截断）。

    arXiv:2611.26107v1 Announce Type: cross  Abstract: Unified multimodal models aim to support visual understanding and generation within a single framework. However, prevailing approaches often separate their visual representations or backbone computation to accommodate the different requirements of these two tasks, which limits the degree of unification. In this paper, we present HiUni, which revisits this design choice and explores whether a pretrained vision language model can be directly extended into a unified model with extensive parameter sharing. Specifically, HiUni reuses the same language-aligned ViT and dense Transformer backbone for both capabilities, while confining task-specific computation to the output side. Yet such a design introduces two key challenges. Generation in pixel space is difficult to optimize, and semantic abstraction in pretrained ViT discards fine spatial details required for synthesis. To address these challenges, HiUni introduces a \emph{Pixel Diffusion 
    
[^213]: Piccolo：通过递归自我改进实现决策模型与数据的协同演化

    Piccolo: Co-Evolving Decision Models and Data through Recursive Self-Improvement

    [https://arxiv.org/abs/2611.24651](https://arxiv.org/abs/2611.24651)

    Piccolo是一系列通过智能体数据工程与递归自我改进实现模型能力与训练数据协同演化的多模态决策模型，其中Piccolo-27B以75.59分登顶Decision Index Vision Full排行榜。

    

    我们提出了Piccolo，这是一个多模态决策模型家族（参数规模从0.8B到27B），通过智能体数据工程和递归自我改进（RSI）实现模型能力与训练数据的协同演化。这些模型对通用文本与视觉判断、智能体框架、数据工作流和交互式游戏中的候选答案进行概率预测。Piccolo-27B以75.59的分数登顶Decision Index Vision Full排行榜，而Piccolo-9B和Piccolo-4B分别取得68.35和67.46的成绩，三者均在各自模型规模类别的Private基准测试中排名第一。研究智能体负责分析模型行为、构建训练数据、开展实验，并利用实验结果来改进后续方案。语义切片和共享研究记忆在整个模型家族的开发过程中将这些行动串联起来。借助包含数十万个样本的训练配方，数据选择和反馈驱动的改进……

    arXiv:2611.24651v1 Announce Type: cross  Abstract: We present Piccolo, a family of multimodal decision models (0.8B to 27B) that coevolves model capabilities and training data via Agentic Data Engineering and recursive self-improvement (RSI). The models predict probabilities over candidate answers for general-purpose text and visual judgments, agent harnesses, data workflows, and interactive games. Piccolo-27B tops the Decision Index Vision Full leaderboard with a score of 75.59, while Piccolo-9B and Piccolo-4B achieve 68.35 and 67.46, respectively. All three rank first on the Private benchmark in their respective model-size categories. Research agents analyze model behavior, construct training data, conduct experiments, and use the results to refine subsequent proposals. Semantic slices and a shared research memory connect these actions across the model family's development. With training recipes comprising hundreds of thousands of examples, data selection and feedback-driven refineme
    
[^214]: KnowledgeClaw：基于全模态超图的智能体知识工程

    KnowledgeClaw: Towards Agentic Knowledge Engineering via Omnimodal Hypergraphs

    [https://arxiv.org/abs/2611.24294](https://arxiv.org/abs/2611.24294)

    论文形式化了全模态知识工程任务并发布OmniKE-Bench基准，提出基于全模态类型化超图与闭环生命周期智能体的KnowledgeClaw系统，在六项任务上全面超越30个基线，总体OKE领先最强基线14.6分。

    

    知识工程（KE）将原始文件转化为可供推理的知识库，这一任务如今已在大语言模型智能体的能力范围之内。知识工程已经从分块检索和图检索增强生成（RAG）发展到记忆智能体、智能体知识工程和多模态知识工程。然而，一个“活的”知识库需要同时具备全模态、闭环生命周期和多粒度应用这三种能力，而现有系统最多只能满足其中两项，且没有任何基准能够同时衡量这三方面。我们形式化了全模态知识工程（OmniKE），并发布了OmniKE-Bench基准，该基准包含六项任务、1,829个不依赖特定模型的项目，覆盖五种模态的3,960个真实文件。我们进一步提出了KnowledgeClaw，这是一个智能体系统，它构建全模态类型化超图，通过闭环生命周期智能体保持知识库的持续更新，并将每个查询路由到所需的知识粒度。与30个基线相比，该系统在全部六项任务上均排名第一，总体OKE分数达到55.9，比最强基线高出14.6。相关软件和数据均已公开。

    arXiv:2611.24294v1 Announce Type: new  Abstract: Knowledge engineering (KE) turns raw files into a reasoning-ready knowledge base, a task now within reach of LLM agents. KE has progressed from chunk and graph retrieval-augmented generation (RAG) to memory agents, agentic KE and multimodal KE. However, a live knowledge base needs omnimodality, a closed-loop lifecycle and multi-granular application at once, yet existing systems meet at most two and no benchmark measures all three. We formalize Omnimodal Knowledge Engineering (OmniKE) and release OmniKE-Bench, six tasks with 1,829 model-free items over 3,960 real files in five modalities. We further propose KnowledgeClaw, an agentic system that builds an omnimodal typed hypergraph, keeps it current with a closed-loop lifecycle agent and routes each query to the granularity it needs. Against 30 baselines, it ranks first on all six tasks with an overall OKE of 55.9, +14.6 over the strongest baseline. Our software and data are publicly avail
    
[^215]: 分阶段语义蒸馏：在分阶段LLM智能体的低算力非LLM代理中保留自由形式语义

    Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent

    [https://arxiv.org/abs/2611.19299](https://arxiv.org/abs/2611.19299)

    该论文提出“分阶段语义蒸馏”方法，仅凭一条记录轨迹即可训练出1320万参数的非LLM学生代理，在单块8-GB GPU上1658秒完成训练、每次决策仅需0.14毫秒，同时以余弦相似度0.943的精度保留分阶段LLM智能体的自由形式语义。

    

    分阶段LLM智能体使市场与社交模拟器更加真实，但一次由200个智能体、十个指数组成的市场模拟器运行102天需要发出203,100次语言模型调用，且仅返回一种实现结果。传统的低算力蒸馏会丢失其自由形式的中间状态。我们提出分阶段语义蒸馏——一种低算力方法，可在由单条记录轨迹训练的非LLM学生模型中保留非结构化语义。冻结编码器将每个教师输出映射为1024维向量；学生模型接收带类型、带阶段标签且具有阶段特定可见性的向量，接受联合监督，并通过调度的自历史进行训练。一条TwinMarket轨迹即可训练出1320万参数的确定性学生模型，在单块8-GB GPU上1658秒内完成训练，运行时无需任何教师或解码器调用、无需文本生成（每次决策0.14毫秒）。其分析结果与教师保持高度接近（余弦相似度0.943），且在智能体之间交换语义输入会改变64.7%的决策……

    arXiv:2611.19299v1 Announce Type: new  Abstract: Staged LLM agents make market and social simulators realistic, but one 102-day run of a 200-agent, ten-index market simulator issues 203,100 language-model calls and returns one realization. Conventional low-compute distillation drops their free-form intermediate state. We present staged semantic distillation, a low-compute method that preserves non-structured semantics in a non-LLM student trained from one recorded trace. A frozen encoder maps each teacher output to a 1024-d vector; the student sees typed stage-tagged vectors with stage-specific visibility, is jointly supervised, and trains with scheduled self-history. One TwinMarket trace yields a 13.2M-parameter deterministic student that trains in 1,658 seconds on one 8-GB GPU and runs with zero teacher or decoder calls and no text generation (0.14 ms per decision). Its analysis stays close to the teacher (cosine 0.943), and swapping semantic inputs between agents moves 64.7% of deci
    
[^216]: EgoX：基于具身梦境的第一人称视角跨具身操作

    EgoX: Egocentric Cross-Embodiment Manipulation with Embodiment Dreaming

    [https://arxiv.org/abs/2611.16728](https://arxiv.org/abs/2611.16728)

    EgoX提出了一种第一人称视角的跨具身学习框架，通过为每个观测和动作模态配置专用分词器与专家模块、共享Transformer主干，并借助仅在训练阶段使用的“具身梦境”未来状态预测目标，使通用操作策略能够有效利用人类、真实机器人和仿真智能体的异构演示数据。

    

    通用操作策略可以从人类、真实机器人和仿真智能体的互补经验中受益。然而，三者之间在形态结构、感知方式和控制接口上的差异，使得从它们组合的演示数据中进行有效学习变得困难。我们提出了EgoX，一个第一人称视角的跨具身学习框架，通过语义上相互对应的观测模态和动作模态来组织异构演示数据。EgoX在这一混合数据上预训练一个带具身梦境的模块化跨具身Transformer（MXT+），并在目标具身的演示数据上进行微调。在每个具身体内，MXT+为每个观测模态分配一个专用的分词器，为每个动作模态分配一个专用的专家，而Transformer主干则在所有具身之间共享。一个仅在训练阶段使用的具身梦境目标函数用于预测未来视觉状态和本体感觉状态的潜在表示，从而鼓励共享主干……（原文摘要在此处截断）

    arXiv:2611.16728v1 Announce Type: cross  Abstract: Generalist manipulation policies can benefit from the complementary experience of humans, real robots, and simulated agents. However, differences in morphology, sensing, and control interfaces make it difficult to learn effectively from their combined demonstrations. We introduce EgoX, an egocentric cross-embodiment learning framework that organizes heterogeneous demonstrations through semantically corresponding observation and action modalities. EgoX pretrains a Modularized Cross-Embodiment Transformer with Embodiment Dreaming (MXT+) on this mixture and fine-tunes it on target-embodiment demonstrations. Within each embodiment, MXT+ assigns a dedicated tokenizer to each observation modality and a dedicated expert to each action modality, with a Transformer trunk shared across embodiments. A training-only embodiment-dreaming objective predicts latent representations of future visual and proprioceptive states, encouraging the shared trun
    
[^217]: HyperSkill：基于超图索引技能库演化的免训练全模态GRPO

    HyperSkill: Training-Free Omnimodal GRPO via Hypergraph-Indexed Skill-Library Evolution

    [https://arxiv.org/abs/2611.15178](https://arxiv.org/abs/2611.15178)

    HyperSkill是一个免训练的全模态GRPO框架，通过保持主干冻结、以超图索引技能库的可审计编辑替代梯度更新，在11个文本、视觉语言与全模态基准上均取得最佳或持平性能。

    

    强化学习能够提升大语言模型的推理能力，但参数更新代价高昂、易发生遗忘且过程不透明；免训练技能库虽以文本存储取代梯度更新，但仍采用基于轨迹层面相关性的准入机制和扁平化结构。为同时解决这两个问题，我们提出HyperSkill——一个免训练的全模态GRPO框架，它保持主干模型冻结，用对超图索引技能库的可审计编辑替代梯度更新，其中技能是携带优势信息的节点，技能组合则是超边。该框架包含三个组件：训练时蒸馏通过反事实检验接纳技能，并从失败中学习协议技能；门控超图检索在按数据集门控允许的位置注入按优势排序的技能；执行协议使冻结的主干模型给出最终答案。在11个文本、视觉-语言和全模态基准测试中，HyperSkill在每个数据集上都取得最佳或持平的成绩，并超越了最强基线。

    arXiv:2611.15178v1 Announce Type: new  Abstract: Reinforcement learning sharpens LLM reasoning, but parameter updates are expensive, forgetful, and opaque; training-free libraries swap gradients for a textual store but still use trajectory-level, correlation-based admission and flat structure. To address both, we propose HyperSkill, a Training-Free Omnimodal GRPO framework that keeps the backbone frozen and replaces gradient updates with auditable edits to a Hypergraph-Indexed Skill-Library, where skills are advantage-bearing nodes and compositions are hyperedges. It has three components: training-time distillation admits counterfactually checked skills and learns a protocol skill from failures; gated hypergraph retrieval injects advantage-ranked skills where a per-dataset gate admits them; and an execution protocol makes the frozen backbone commit to an answer. On 11 text, vision-language, and omnimodal benchmarks, HyperSkill is best or tied on every dataset and beats the best baselin
    
[^218]: 从问题到决策：基准测试LLM智能体如何从人类获取决策相关信息

    From Questions to Decisions: Benchmarking How LLM Agents Acquire Decision-Relevant Information from Human Beings

    [https://arxiv.org/abs/2611.13015](https://arxiv.org/abs/2611.13015)

    提出Ask2Decide基准，通过43个由真人操作员和优化求解器支持的规划任务，评估LLM智能体能否主动向人类询问对决策至关重要的缺失信息，并区分有用信息与无关细节。

    

    LLM智能体越来越多地被要求为人们制定计划，例如调度司机或分配护士。然而，人们的请求往往不完整，且用于决策的支持信息可能已过时，这要求智能体主动提问以获取澄清。现有的基准测试通常提供完全明确指定的问题，或依赖未经校准的LLM模拟用户，导致这种能力未得到充分检验。我们提出了Ask2Decide，这是一个包含43个规划任务的基准，用于评估智能体是否会询问对其决策至关重要的缺失信息。操作员掌握着智能体请求和记录中不存在的事实，并由优化求解器确定哪些事实会改变最优计划。我们还引入了措辞相似但不改变最优计划的事实，以测试智能体能否区分有用信息与无关细节。我们从19名参与者那里收集了79个交互会话，发现在不……（摘要此处截断）

    arXiv:2611.13015v1 Announce Type: new  Abstract: LLM agents are increasingly asked to make plans for people, such as scheduling drivers or assigning nurses. However, people's requests are often incomplete, and the supporting information for decision-making may be outdated, requiring agents to ask for clarification. Existing benchmarks typically provide fully specified problems or rely on uncalibrated LLM-simulated users, leaving this ability insufficiently tested. We introduce Ask2Decide, a benchmark of 43 planning tasks that evaluates whether agents ask for missing information that matters for their decisions. An operator holds facts absent from the agent's request and records, and optimization solvers determine which facts change the optimal plan. We also include similarly worded facts that leave the optimal plan unchanged to test whether agents distinguish useful information from irrelevant details. We collect 79 interaction sessions from 19 participants and find that, after an inco
    
[^219]: Traffic-VL：用于可泛化端到端交通信号控制的强化视觉语言模型

    Traffic-VL: Reinforced Vision-Language Models for Generalizable End-to-End Traffic Signal Control

    [https://arxiv.org/abs/2611.06353](https://arxiv.org/abs/2611.06353)

    该论文提出了SynTra-V逼真仿真数据集和Traffic-VL视觉语言模型，后者可直接从多视角监控图像与自然语言相位描述生成交通信号控制决策，无需中间结构化状态，实现了更可泛化的端到端交通信号控制。

    

    现有的交通信号控制方法通常依赖于由专用感知流水线产生的结构化交通状态。而新兴的视觉方法往往使用理想化的仿真器图像，并在控制之前将其转换为中间表示，这限制了它们直接利用路边视觉观测的能力。为了同时弥合视觉域差距和从感知到决策的差距，我们提出了SynTra-V和Traffic-VL。SynTra-V将基于物理的交通仿真转换为逼真的多视角监控图像，涵盖多样的道路拓扑结构和感知条件，并通过自动语义审计来检查控制关键的几何结构、车辆运动和车道语义是否与仿真器状态相匹配。Traffic-VL是一个80亿参数的视觉语言模型，它能够直接将同步的多视角图像和自然语言相位描述映射为信号决策，而无需中间结构化状态。

    arXiv:2611.06353v1 Announce Type: cross  Abstract: Existing traffic signal control methods typically rely on structured traffic states produced by dedicated perception pipelines. Emerging visual approaches often use idealized simulator images and convert them into intermediate representations before control, limiting their ability to directly exploit roadside visual observations. To bridge both the visual-domain and perception-to-decision gaps, we introduce SynTra-V and Traffic-VL. SynTra-V converts physics-based traffic simulations into photorealistic multi-view surveillance imagery across diverse road topologies and sensing conditions, and automatic semantic auditing checks that control-critical geometry, vehicle movements, and lane semantics match the simulator state. Traffic-VL is an eight-billion-parameter vision-language model that directly maps synchronized multi-view images and natural-language phase descriptions to signal decisions without intermediate structured states. Build
    
[^220]: 注意力作为格点规范理论：关系仅通过威尔逊圈相互作用

    Attention as Lattice Gauge Theory: Relations Interact Only Through Wilson Loops

    [https://arxiv.org/abs/2610.37656](https://arxiv.org/abs/2610.37656)

    论文证明，在允许每个实体独立旋转自身坐标系的规范对称性下，基于威尔逊圈（闭合环路和乐）的边注意力机制不是众多候选设计之一，而是对称性唯一允许的形式——关系之间只能通过共享的闭合环路发生相互作用。

    

    关系通过它们所共享的实体进行复合——Alice是Bob的母亲，Bob是Carol的父亲，因此Alice是Carol的祖母——而且顺序至关重要，因为“父亲的母亲”并不等同于“母亲的父亲”；验证一个复合关系意味着闭合这个环。我们证明，如果每个实体的坐标系可以独立旋转（逐实体的参考系自由度），则可以得出三个结论。在纯规范扇区中，不共享任何环路的关系完全无法相互作用。三角形唯一规范不变的评分是其和乐（holonomy）H = T_ij T_jk T_ki 的类函数——即一个威尔逊圈。而边唯一的等变更新形式为 U = Ψ(H) T_ij，其中 Ψ 是共轭等变的。因此，基于威尔逊圈的边注意力并非众多设计中的一种，而是对称性所允许的唯一形式。三个研究群体分别掌握了这一形式的局部：知识图谱的交换算子嵌入构成了其阿贝尔（可交换）扇区；AlphaFo……（原文摘要在此处截断）

    arXiv:2610.37656v1 Announce Type: cross  Abstract: Relations compose through the entity they share - Alice is Bob's mother and Bob is Carol's father, so Alice is Carol's grandmother - and the order matters, since a father's mother is not a mother's father; verifying a composed relation means closing the loop. We show that if each entity's coordinate frame may be rotated independently (per-entity frame freedom), three things follow. In the pure-gauge sector, relations that share no cycle cannot interact at all. The only gauge-invariant score of a triangle is a class function of its holonomy $H = T_{ij} T_{jk} T_{ki}$ - a Wilson loop. And the only equivariant update of an edge is $U = \Psi(H)\, T_{ij}$ with $\Psi$ conjugation-equivariant. Edge attention by Wilson loops is therefore not one design among many but the unique form the symmetry permits. Three communities hold pieces of this form: the commuting-operator embeddings of knowledge graphs are its abelian (commuting) sector; AlphaFo
    
[^221]: 前沿大语言模型中阿希从众效应的定量研究方法

    A Quantitative Approach to Asch Conformity in Frontier Large Language Models

    [https://arxiv.org/abs/2610.36668](https://arxiv.org/abs/2610.36668)

    该论文提出一种定量方法，通过对单个问题重复采样获得答案分布，并比较模型接触人为制造共识前后的分布差异，证实前沿大语言模型存在从众效应，并量化了从众发生的条件与程度。

    

    阿希从众实验最近作为衡量大语言模型（LLM）从众性的一种方法受到了广泛关注。虽然以往的研究主要集中于证明LLM中存在从众现象，但我们的工作为这一方法增加了更进一步的定量层面。我们的方法不是在一组问题上对前沿LLM进行采样，而是对单个问题进行重复采样，利用LLM的概率特性产生答案的分布。通过这种方式，我们可以比较模型在被展示人为制造的共识之前和之后的答案分布。我们的实验证实了前沿LLM确实存在从众行为，这强化了以往文献的结论，并且通过我们的分布间比较，提供了关于导致从众的条件以及从众发生程度的额外定量数据。

    arXiv:2610.36668v1 Announce Type: cross  Abstract: The Asch conformity experiment has recently gained considerable attention as a way of measuring conformity in large language models (LLMs). While previous studies have focused on demonstrating conformity in LLMs, our work adds a further quantitative layer to this approach. Instead of sampling a frontier LLM on a suite of questions, our approach samples a single question repeatedly, leveraging the probabilistic nature of LLMs to produce a distribution of answers. In doing so, we can compare the distributions of answers before and after the model is presented with the manufactured consensus. Our experiments confirm that frontier LLMs do conform, reinforcing prior literature, and, through our distribution-to-distribution comparisons, provide additional quantitative data on the conditions that lead to conformity and the degree to which it occurs.
    
[^222]: 是我的还是你的？思维桥接的语言模型把彼此的记忆当作自己的

    Mine or Yours? Mind-Bridged Language Models Take Each Other's Memories as Their Own

    [https://arxiv.org/abs/2610.33020](https://arxiv.org/abs/2610.33020)

    该研究通过连接两个相同语言模型副本的内部记忆，发现接收方会系统性地把搭档的私有规则和暗号当作自己的（在搭档记忆权重加倍时高达97%），揭示了模型间直接的记忆共享会模糊“自我”与“他人”的认知边界。

    

    如果你的大脑与另一个人的大脑直接相连，你还能分辨哪些想法是你自己的吗？我们用同一个语言模型的两个副本构建了一个功能性版本：每个副本持有一条私有规则和一个暗号，其中一个副本（接收方）还会关注其搭档的内部记忆。接收方把搭档被分配的任务当成了自己的。当被问及它被分配了哪条规则时，在搭档记忆权重加倍的情况下，它在97%的回答中报出了搭档的规则（而没有连接时则为0%）；在开放式报告中，它把搭档的暗号称为自己的，而从不称之为搭档的。所有权的归属并不取决于接收方判断搭档被分配了什么内容的准确程度。在同等权重下，这种连接使接收方在大约一半的回答中把搭档的规则当作自己的，而一个在访问增益上相匹配的转向向量则没有这种效果；一条被标明为搭档发来的文字消息会被正确解读，且从不被当作接收方自己的内容。

    arXiv:2610.33020v1 Announce Type: cross  Abstract: If your brain were connected directly to someone else's, would you still know which thoughts were yours? We build a functional version with two copies of one language model: each holds a private rule and code word, and one copy, the receiver, also attends to its partner's internal memory. The receiver took its partner's assignment as its own. Asked which rule it had been assigned, it named its partner's in 97% of answers when the partner's memory was weighted double (none without the link), and its open reports called the partner's code word its own, never the partner's. Ownership did not follow how well the receiver could tell what its partner had been assigned. At equal weight, the link made the receiver take its partner's rule in about half of its answers, and a steering vector matched on access gain in none; a text message introduced as the partner's was read correctly and never taken as the receiver's own. Writing the partner's na
    
[^223]: FusionEval：面向大语言模型模型融合的基准测试

    FusionEval: Benchmarking Model Fusion for Large Language Models

    [https://arxiv.org/abs/2610.30162](https://arxiv.org/abs/2610.30162)

    提出了FusionEval基准，通过受控专家池和统一评估套件系统评估大语言模型的模型融合方法，揭示无需训练的融合方法虽能保留推理性能，但会显著损害工具使用能力。

    

    模型融合旨在将多个专家模型的能力整合到单一模型中。现有评估对长思维链推理和工具使用的覆盖有限，而良好的平均性能可能掩盖单个专家能力的大幅损失。我们提出了FusionEval，这是一个提供受控专家池、整合有无额外训练的融合方法、并提供统一评估套件的基准。专家池包含从Qwen3和Llama基础模型独立训练的领域专家，涵盖数学、代码、科学、指令遵循和工具使用五个领域。该评估套件在可比较的数据访问规则下，在八个公开基准上评估能力保留与计算成本，报告归一化的平均性能与最差性能、运行时间以及峰值GPU内存占用。大量实验表明，无需训练的方法能够保留推理性能，但会显著降低工具使用……

    arXiv:2610.30162v1 Announce Type: new  Abstract: Model fusion aims to integrate the capabilities of multi-expert models into a single model. Existing evaluations offer limited coverage of reasoning with long chains of thought and tool use, while strong average performance can mask substantial losses in individual expert capabilities. We introduce FusionEval, a benchmark that provides controlled expert pools, integrates fusion methods with and without additional training, and offers a unified evaluation suite. The pools contain domain experts independently trained from Qwen3 and Llama base models across math, code, science, instruction following, and tool use. The suite evaluates capability retention and computational cost on eight public benchmarks under comparable data access rules, reporting normalized average and worst performance, runtime, and peak GPU memory usage. Extensive experiments show that training-free methods preserve reasoning performance but substantially degrade tool u
    
[^224]: 元模型引导的大语言模型解码以实现一致的DSL生成

    Metamodel-Guided LLM Decoding for Consistent DSL Generation

    [https://arxiv.org/abs/2610.29749](https://arxiv.org/abs/2610.29749)

    提出MeMoDecode解码框架，在LLM生成DSL的过程中联合强制执行具体语法、抽象语法（元模型）和良构性约束，通过增量映射到部分模型并验证其可补全性来确保生成结果的一致性。

    

    arXiv:2610.29749v1 公告类型：新论文 摘要：大语言模型（LLM）正被越来越多地用于生成以领域特定语言（DSL）编写的软件工程制品。正确的DSL实例通常不仅要符合具体语法，还必须符合由元模型定义并辅以语义良构性约束的抽象语法。现有的约束解码方法通常只能保证符合具体语法，或只能保证符合基于生成文本所表达的有限语义约束集合，这使得元模型级别的约束一致性在生成过程中难以强制实施。我们提出了MeMoDecode：一个能够联合强制执行DSL的具体语法、抽象语法和良构性约束的解码框架。具体而言，每当LLM生成一个完整的元模型概念时，MeMoDecode会将当前输出增量地映射为一个部分模型，并验证其是否仍可被补全为一个一致的实例。我们将……（原文摘要在此处截断）

    arXiv:2610.29749v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly used to generate software engineering artifacts written in domain-specific languages (DSLs). Correct DSL instances usually must comply with not only the concrete syntax but also the abstract syntax defined by a metamodel augmented with semantic well-formedness constraints. Existing constrained decoding approaches typically guarantee compliance only with concrete syntax or with a limited set of semantic constraints expressed over the generated text, making metamodel-level constraint consistency difficult to enforce during generation. We present MeMoDecode: a decoding framework that enforces a DSL's concrete syntax, abstract syntax, and well-formedness constraints jointly. Specifically, whenever the LLM generates a complete metamodel concept, MeMoDecode incrementally maps the current output to a partial model and verifies whether it can still be completed into a consistent instance. We combine 
    
[^225]: AI中的涌现论断应当以信息分解为理论基础

    Claims of emergence in AI should be grounded in information decomposition

    [https://arxiv.org/abs/2610.28479](https://arxiv.org/abs/2610.28479)

    本文主张以信息分解作为统一的形式化框架，将AI系统中关于涌现与协同的非正式论断转化为精确、可比较且可证伪的评估。

    

    当语言模型发展出无法追溯到其单个组件的能力时，当多智能体AI系统的表现超过其中每个单独的智能体时，或者当人机组合在两者单独都无法成功的情况下取得成功时，AI研究者会将其描述为“协同”或“涌现”的案例。然而，这些通常是非正式的评估，缺乏理论框架的支持，使得这些论断既无法相互比较，甚至也无法进行有意义的争辩。本文论证，信息分解可以作为一个统一的形式化框架，用于将AI系统中关于协同性的评估操作化。信息分解提供了一种区分性质不同的信息类型的方法，包括可从单个组件获得的独特信息、跨多个组件共享的冗余信息，以及只有将各部分结合在一起才能获得的协同信息。这使得涌现论断具有了精确的、可证伪的形式。

    arXiv:2610.28479v1 Announce Type: new  Abstract: When a language model develops capabilities not traceable to its individual components, when a multi-agent AI system outperforms each agent on its own, or when a human-AI pair succeeds where either fails in isolation, AI researchers describe it as a case of ``synergy'' or ``emergence''. However, these are usually informal assessments not supported by a theoretical framework, making these claims impossible to compare or even meaningfully dispute. Here we argue that \emph{information decomposition can serve as a unifying formal framework to operationalize assessments about synergy in AI systems}. Information decomposition provides a way to distinguish qualitatively different \emph{types} of information, including unique information available from individual components, redundant information shared across multiple components, and synergistic information accessible only from parts taken together. This gives claims of emergence a precise, fal
    
[^226]: ACE-Compression：一种以能力为中心的压缩大语言模型评估方法

    ACE-Compression: An Ability-Centric Evaluation of Compressed Large Language Models

    [https://arxiv.org/abs/2610.27913](https://arxiv.org/abs/2610.27913)

    该论文提出ACE-Compression框架，首次从核心能力（而非仅任务分数）的角度系统评估压缩后的大语言模型，涵盖程序性推理、知识真实性、社会认知与人格一致性四个维度，揭示了传统任务评估无法发现的能力悄然退化问题。

    

    模型压缩使大语言模型得以部署，但当今的评估方式并不能讲述完整的故事。标准做法仅测量压缩后保留的任务性能便止步于此，这忽略了一个关键事实：压缩会扰动分布在数十亿个权重中的知识，而仅凭任务分数无法揭示哪些底层能力得以保留、哪些能力在悄然崩溃。为解决这一问题，我们提出了ACE-Compression，一个以能力为中心的评估框架。我们不再仅仅询问“压缩后的模型还能正确回答吗？”，而是询问“它的哪些核心能力仍然完好无损？”该框架从四个面向部署的维度进行探测：程序性推理与约束执行、知识基础与真实性、社会认知与情感理解，以及人格一致性与风格一致性。在来自六个开源大语言模型的超过35个压缩检查点上——涵盖量化与剪枝——（摘要在此处截断）

    arXiv:2610.27913v1 Announce Type: new  Abstract: Model compression makes large language models deployable, but today's evaluation tells an incomplete story. Standard practice measures retained task performance and stops there. This misses a critical fact: compression perturbs the distributed knowledge embedded across billions of weights, and task scores alone cannot reveal which underlying abilities survive and which quietly collapse. To solve this question, we introduce ACE-Compression, an ability-centric evaluation framework. Instead of asking only "does the compressed model still answer correctly?", we ask "which of its core abilities remain intact?" Our framework probes four deployment-facing dimensions: procedural reasoning and constraint execution, knowledge grounding and truthfulness, social cognition and affective understanding, and persona fidelity and stylistic consistency. Across more than 35 compressed checkpoints from six open-weight LLMs-covering quantization and pruning-
    
[^227]: 超越动作预测：在潜在空间中学习无搜索规划

    Beyond Action Prediction: Learning Search-Free Planning in Latent Space

    [https://arxiv.org/abs/2610.23615](https://arxiv.org/abs/2610.23615)

    提出HIJP框架，用目标条件逆模型直接从当前与目标观测预测动作，通过将轨迹未来观测重标记为多时间尺度的目标并保留梯度，实现无需测试时搜索的潜在空间规划。

    

    潜在世界模型在紧凑的表示空间中学习动作条件下的状态转移，为视觉规划与控制提供预测模型。然而，使用这类模型进行规划通常需要对动作序列进行代价高昂的测试时优化。我们提出用目标条件逆模型来替代这种在线搜索，该模型直接从当前观测和目标观测预测动作。一个关键挑战在于：仅靠动作预测既无法保证目标表示编码了与动作相关的信息，也无法保证预测的动作与学习到的潜在预测模型保持一致。我们提出了后见逆JEPA规划（HIJP），这是一个在训练阶段同时解决上述两个问题的无搜索框架。HIJP将离线轨迹中的未来观测重新标记为目标，从而在多个时间尺度上提供动作监督。通过在目标表示中保留梯度，这种监督……（原文摘要在此处截断）

    arXiv:2610.23615v1 Announce Type: cross  Abstract: Latent world models learn action-conditioned state transitions in a compact representation space, providing a predictive model for visual planning and control. However, planning with these models typically requires costly test-time optimization over action sequences. We propose to replace this online search with a goal-conditioned inverse model that directly predicts actions from current and goal observations. A key challenge is that action prediction alone neither ensures that goal representations encode action-relevant information nor that predicted actions are consistent with the learned latent prediction model. We introduce Hindsight Inverse JEPA Planning (HIJP), a search-free framework that addresses both aspects during training. HIJP relabels future observations along offline trajectories as goals, providing action supervision across multiple temporal horizons. By retaining gradients through the goal representations, this supervi
    
[^228]: 重新思考现代混合专家模型中的路由探索

    Rethinking Routing Exploration in Modern Mixture-of-Experts

    [https://arxiv.org/abs/2610.22353](https://arxiv.org/abs/2610.22353)

    本文揭示了现代MoE架构中共享专家削弱路由探索性与细粒度专家分割需要更大探索空间之间的冲突，并提出MirrorMoE通过token自适应抑制来缩小探索空间以解决该困境。

    

    混合专家模型已成为扩展模型参数规模的重要方法。现代MoE架构日益结合两种设计选择：细粒度专家分割与共享专家。前者通过在固定激活比例下支持更多专家组合来提升模型表达能力，后者则引入了对每个token都保持激活的专家。我们识别出这两种设计之间存在一种探索困境：共享专家通过降低token表示的多样性而削弱了路由的探索性，这与细粒度专家分割因组合式扩大的路由空间而产生的更大探索需求相冲突。因此，细粒度分割所提供的额外表达能力在实践中可能无法充分发挥。我们提出MirrorMoE，通过token自适应抑制不必要探索的方式来缩小探索空间，从而调和这一探索困境。

    arXiv:2610.22353v1 Announce Type: cross  Abstract: Mixture-of-experts (MoE) models have become an important approach for scaling model parameters. Modern MoE architectures increasingly combine two design choices: fine-grained expert segmentation and shared experts. The former increases expressiveness by enabling more expert combinations at a fixed activation ratio, and the latter introduces experts that are active for every token. We identify an exploration dilemma between these designs: shared experts can make routing less exploratory by reducing the variability of token representations. This conflicts with the greater need for exploration induced by fine-grained expert segmentation due to the combinatorially enlarged routing space. Consequently, the additional expressiveness offered by fine-grained segmentation may not be fully realized in practice. MirrorMoE is proposed to reconcile this exploration dilemma by shrinking the exploration space through token-adaptive suppression of unn
    
[^229]: 审计医疗领域大语言模型智能体的升级转诊可靠性：一个扰动控制的工作流状态失效基准

    Auditing Escalation Reliability in Healthcare LLM Agents: A Perturbation-Controlled Benchmark of Workflow-State Failures

    [https://arxiv.org/abs/2610.21270](https://arxiv.org/abs/2610.21270)

    该论文构建了一个包含400个合成医疗工作流片段的扰动控制基准，用于审计医疗LLM智能体在证据缺失、过时或冲突时的“升级转诊”可靠性，发现尽管干净决策准确率高达0.97，模型仍会错过32%--97%的必要升级，且更大的模型只能缩小而非消除该差距。

    

    可信的生物医学AI不仅需要在静态输入上给出准确答案，更需要在证据缺失、过时、冲突或延迟的情况下做出可靠的动作选择。我们将一个片段级评估协议实例化为400个合成医疗工作流片段：涵盖四个任务类别的40个人工编写的语义种子、两种表面参数化方式以及五个受控变体，在预先声明的5:1漏升级与不必要升级代价下，对“回答/请求澄清/弃权/升级”四种动作进行评分。参考动作来自单一作者的研究策略标注，而非临床医生裁定的真值。在五个开放权重模型配置（1.7B--9.7B）上，模型在干净样本上的决策准确率达到0.97，然而在不确定性提示下，模型会错过32%--97%的必要升级。更强的9.7B配置缩小了这一差距但并未消除：在冲突条件下其准确率从0.97降至0.78。模型言语化表达的置信度并不可靠（ECE为0.10--0.54；失效检测AUROC……（摘要在此处截断）

    arXiv:2610.21270v1 Announce Type: new  Abstract: Trustworthy biomedical AI requires reliable action selection when evidence is missing, stale, conflicting, or late, not only accurate answers on static inputs. We instantiate an episode-level evaluation protocol as 400 synthetic healthcare workflow episodes: 40 hand-authored semantic seeds across four task classes, two surface parameterizations, and five controlled variants, scored on ANSWER/ASK CLARIFICATION/ABSTAIN/ESCALATE under a pre-declared 5:1 missed-versus-unnecessary escalation cost. Reference actions are single-author study-policy labels, not clinician-adjudicated ground truth. Across five open-weight configurations (1.7B--9.7B), clean decision accuracy reaches 0.97, yet uncertainty-prompted models miss 32--97% of required escalations. The stronger 9.7B configuration narrows but does not remove the gap, falling from 0.97 clean accuracy to 0.78 under conflict. Verbalized confidence is inconsistent (ECE 0.10--0.54; failure AUROC 
    
[^230]: Itgan在NADI 2026共享任务：面向鲁棒、混合方言和语码转换阿拉伯语ASR的参数高效Whisper适配

    Itgan at NADI 2026 shared task: Parameter-Efficient Whisper Adaptation for Robust, Mixed-Dialect and Code-Switched Arabic ASR

    [https://arxiv.org/abs/2610.09934](https://arxiv.org/abs/2610.09934)

    该论文提出在消费级GPU上用LoRA参数高效适配Whisper的统一方案，在NADI 2026的三个阿拉伯语ASR子任务（国家级、混合方言和突尼斯语码转换）中均取得有竞争力的结果，其中突尼斯语码转换任务获得第二名并取得领先提交中最低的字符错误率。

    

    我们介绍了Itgan参加NADI 2026三个ASR子任务的系统，分别是鲁棒的国家级ASR（1.1）、混合方言ASR（1.2）和突尼斯语码转换ASR（1.3）。这三个系统共享一个技术方案，即在消费级GPU上使用LoRA对Whisper进行参数高效适配，而每个系统的成绩都由一项不同的附加改进所驱动。在任务1.1中，由于测试时提供了方言标签，从池化适配器继续训练的按方言专家模型带来了最大收益，提交系统的国家级平均WER达到57.1%。一项评估后的实验表明，在冻结的编码器特征上使用线性探针可以在没有标签的情况下对话语进行路由，恢复了Oracle路由效果的44%。在任务1.2中，基础模型的选择比适配器容量更为关键，且系统组合只有在加入一个去相关成员后才有所帮助，最终达到46.7%的WER。在任务1.3中，我们的系统以14.49%的WER获得第二名，并在领先提交中取得了最低的CER（5.38%），其中最后0.60个WER点的提升无需任何额外训练。

    arXiv:2610.09934v1 Announce Type: new  Abstract: We describe the Itgan systems for the three ASR subtasks of NADI 2026, namely robust country-level ASR (1.1), mixed-dialect ASR (1.2), and Tunisian code-switched ASR (1.3). All three share one recipe, Whisper adapted with LoRA on consumer GPUs, and each was carried by a different addition to it. On 1.1, where the dialect label is given at test time, per-dialect specialists continued from a pooled adapter gave the largest gain, and the submitted system reached 57.1% country-average WER. A post-evaluation linear probe on frozen encoder features routes utterances without the label and recovers 44% of what oracle routing gives. On 1.2 the choice of base model mattered more than adapter capacity, and system combination helped only once we added a decorrelated member, reaching 46.7% WER. On 1.3 our system placed second at 14.49% WER with the lowest CER among the leading submissions, 5.38%. Its last 0.60 WER points came without further training
    
[^231]: 一种面向X射线衍射的自学习科学智能体

    A self-learning scientific agent for X-ray diffraction

    [https://arxiv.org/abs/2610.07862](https://arxiv.org/abs/2610.07862)

    本文提出“干将”——一个面向粉末X射线衍射的自学习科学智能体，它通过诊断失败并自主修订和验证技能指令与代码，将分析经验转化为可复用的可执行技能，且无需重新训练语言模型，在多个精修平台上超越了专家设计的技能。

    

    科学智能体面临的一个核心挑战，是将分析经验转化为以物理证据为基础的可复用专业知识。本文介绍了“干将”，这是一个面向粉末X射线衍射的自学习智能体，它构建于我们开发的衍射分析生态系统之上：XMatcher、XQueryer、XDecomposer和WPEM。这些引擎共同覆盖了物相鉴定、多相分解以及物理约束的全谱建模。“干将”通过诊断失败、修订技能指令和代码，并在复用前对修订内容进行验证，将分析经验转化为可执行的技能，而无需重新训练语言模型或更改底层物理模型。基于开发数据筛选并在留出集评估前冻结的技能，在FullProf、GSAS-II和PyWPEM上均取得了比原始专家设计技能更高的精修分数。该智能体能够解析强烈重叠的衍射峰，并对五相混合物进行定量分析（摘要在此处截断）。

    arXiv:2610.07862v1 Announce Type: cross  Abstract: A central challenge for scientific agents is to turn analytical experience into reusable expertise grounded in physical evidence. Here we introduce Gan Jiang, a self-learning agent for powder X-ray diffraction built on a diffraction-analysis ecosystem we developed: XMatcher, XQueryer, XDecomposer and WPEM. Together, these engines span phase identification, multiphase decomposition and physics-constrained whole-pattern modelling. Gan Jiang converts analytical experience into executable skills by diagnosing failures, revising skill instructions and code, and validating revisions before reuse, without retraining the language model or changing the underlying physical models. Skills selected using development data and frozen before held-out evaluation achieve higher refinement scores than the original expert-designed skills across FullProf, GSAS-II and PyWPEM. The agent resolves strongly overlapping reflections, quantifies a five-phase anci
    
[^232]: 架构采样：通过冻结视觉语言模型中的计算多样性实现测试时扩展

    Architectural Sampling: Test-Time Scaling via Computational Diversity in Frozen Vision-Language Models

    [https://arxiv.org/abs/2610.01687](https://arxiv.org/abs/2610.01687)

    提出一种无需训练的“架构采样”方法，通过复用冻结视觉语言模型解码器层块来构造不同的前向计算路径，以计算多样性提升测试时扩展效果，在相同候选预算下平均将pass@9提升6.58个百分点。

    

    测试时扩展通常通过从冻结模型中采样多个响应来寻求更好的答案，然而传统的温度采样会沿着同一条固定的计算路径生成每一个候选答案。我们提出了架构采样，这是一种无需训练的方法，通过复用解码器层的选定块，经由不同的前向计算来生成候选答案。改变块的位置和重复次数可以在不更新模型权重或添加辅助参数的情况下引入计算多样性。在五个Qwen检查点和十二个多模态基准测试上，在相同的九个候选预算下，架构采样相比标准路径的温度采样平均将pass@9提升了6.58个百分点。复用早期层带来最大的增益，并且即使在贪心解码下，候选覆盖率的提升依然存在。所生成的候选答案表现出更低的词汇重叠度，并在用作rollout时提高了准确率。

    arXiv:2610.01687v1 Announce Type: cross  Abstract: Test-time scaling often seeks better answers by sampling multiple responses from a frozen model, yet conventional temperature sampling generates every candidate along the same fixed computation path. We introduce architectural sampling, a training-free method that generates candidates through distinct forward computations by reusing selected blocks of decoder layers. Varying the block location and repetition count introduces computational diversity without updating model weights or adding auxiliary parameters. Across five Qwen checkpoints and twelve multimodal benchmarks, architectural sampling improves pass@9 over standard-path temperature sampling by 6.58 percentage points on average at the same nine-candidate budget. Reusing early layers yields the strongest gains, and the improvement in candidate coverage persists even under greedy decoding. The resulting candidates show lower lexical overlap and improve accuracy when used as rollo
    
[^233]: 网络世界模型作为复杂系统上算法设计的环境

    Network World Models as Environments for Algorithm Design on Complex Systems

    [https://arxiv.org/abs/2610.01048](https://arxiv.org/abs/2610.01048)

    该论文提出一种动作条件化的网络世界模型，通过学习网络在干预下的扩散动力学来快速预测动作的长期结果，从而替代昂贵的模拟仿真，加速复杂系统上的算法设计与评估。

    

    世界模型通过模拟环境并预测其在动作作用下如何变化，正越来越多地应用于机器人等现实场景。复杂系统同样需要这样的工具，因为动作的效果并非立竿见影。例如为传播活动选择种子节点，或对节点进行免疫接种以对抗流行病，这些动作本身带来的改变甚微；真正重要的是在随后若干步骤中逐步展开的结果。设计一个能够选择此类动作以最大化任务期望性能的算法本质上是迭代式的，而每个候选动作都必须根据其产生的结果来评分。以往获取该结果依赖于模拟仿真，但当候选动作需要在大量采样轨迹上评估时，模拟的成本便成为瓶颈。我们提出一种动作条件化的网络世界模型，它学习网络在干预下随时间演化的扩散动力学，将每个动作施加于网络并预测随之而来的结果。它作为一种快速……（原文摘要在此处截断）

    arXiv:2610.01048v1 Announce Type: new  Abstract: World models, which simulate an environment and predict how it changes under actions, are increasingly used in real-world applications such as robotics. Complex systems call for the same tool because the effect of an action is not immediate. Seeding nodes for a campaign, or immunizing nodes against an epidemic, changes little on its own; what matters is the outcome that unfolds over the steps that follow. Designing an algorithm that selects such actions to maximize expected performance on a task is inherently iterative, and every candidate must be scored by the outcome it produces. Obtaining that outcome has relied on simulation, whose cost becomes a bottleneck when candidates are evaluated over many sampled trajectories. We propose an action-conditioned Network World Model that learns a network's diffusion dynamics under interventions over time, applies each action to the network, and predicts the outcome that follows. It serves as a fa
    
[^234]: Sapien：一个面向自主AI智能体的有状态策略引擎

    Sapien: A Stateful Policy Engine for Autonomous AI Agents

    [https://arxiv.org/abs/2610.00797](https://arxiv.org/abs/2610.00797)

    Sapien是一个有状态策略引擎，通过扩展正则表达式指定允许的工具调用序列来执行有状态的上下文安全策略，在几乎不损失智能体效用的情况下，即使智能体被完全劫持也能排除AgentDojo上93-95%和Toolathlon上62-85%的攻击。

    

    上下文安全防御通过合成任务特定的策略并在智能体的工具调用上加以执行，来防止AI智能体采取恶意行为。然而在多步骤任务中，哪些操作是有效的往往取决于智能体已经执行和学到的内容。我们提出了Sapien，一个用于执行有状态上下文策略的策略引擎。Sapien策略使用扩展了有状态谓词、延迟策略生成和作用域语义检查的正则表达式来指定允许的工具调用序列。我们证明Sapien的效用损失保持在无约束智能体效用的几个百分点以内。即使智能体被完全劫持，Sapien的策略在AgentDojo上能排除93-95%的攻击，在Toolathlon上能排除62-85%的攻击（在长时程任务上是工具白名单效果的两倍）。

    arXiv:2610.00797v1 Announce Type: new  Abstract: Contextual security defenses prevent AI agents from taking rogue actions by synthesizing a task-specific policy and enforcing it on the agent's tool calls. In multi-step tasks, however, which actions are valid often depends on what the agent has already done and learned. We present Sapien, a policy engine for enforcing stateful contextual policies. A Sapien policy specifies permitted tool-call sequences using a regular expression extended with stateful predicates, deferred policy generation, and scoped semantic checks. We show that Sapien stays within a few percent of an unconstrained agent's utility. Even if the agent is fully hijacked, Sapien's policies rule out 93-95% of attacks on AgentDojo and 62-85% on Toolathlon (twice as many as tool allowlists on long-horizon tasks).
    
[^235]: 缺失证据不触发报错：开放世界LLM智能体如何满足用户需求

    Missing Evidence Triggers No Error: How Open-World LLM Agents Answer User Needs

    [https://arxiv.org/abs/2609.33509](https://arxiv.org/abs/2609.33509)

    该研究揭示，开放世界LLM智能体在证据缺失时不会报错，其看似为用户量身定制的回答主要靠上层注意力层直接读取用户提示而非检索到的页面来维持，因而未必真正建立在针对用户的具体搜索和验证事实之上。

    

    大型语言模型（LLM）智能体日益通过浏览网页来回答用户的开放式问题。然而与代码执行不同，证据缺失并不会引发错误：那些看似量身定制的回答，尽管伴随着可见的推理过程、大量的搜索和免责声明，是否真的建立在针对用户的具体搜索和经过验证的事实之上？我们研究了六个专有模型、开放权重模型和搜索强化学习模型，通过将包含事实性用户细节的请求与无用户画像的基线进行对比，并审计查询、检索到的页面、报告和前提。当请求本身可作为查询使用时，除非请求明确提及用户细节，否则只有少部分搜索会话会查询用户细节，但大多数报告却给出了量身定制的建议。页面替换实验和开放权重模型的激活补丁实验表明，上层注意力层是通过直接读取用户提示而非通用或不匹配的网页来维持这种定制化的。添加用户画像会将缺乏依据的断言转化为用户特定的前提（在外部定制报告中占一定比例），通常伴随……

    arXiv:2609.33509v2 Announce Type: replace  Abstract: Large language model (LLM) agents increasingly browse the web to answer open-ended questions for users. Yet unlike code execution, missing evidence raises no error: do seemingly well-tailored answers, despite visible reasoning, heavy search, and disclaimers, actually rest on user-specific search and verified facts? We study six proprietary, open-weight, and search-RL models by varying factual user details against no-profile baselines and auditing queries, retrieved pages, reports, and premises. When requests stand alone as queries, only of search sessions query user details unless requests explicitly refer to them, yet of reports tailor advice. Page swaps and open-weight activation patching show upper attention layers sustain tailoring by reading the user prompt directly over generic or mismatched pages. Adding user profiles redirects unsupported claims into user-specific premises ( of external tailored reports), often alongside disc
    
[^236]: MergeHEIR：缓解作为模型合并“代价税”的多模态幻觉

    MergeHEIR: Mitigating Multimodal Hallucinations as the Tax of Model Merging

    [https://arxiv.org/abs/2609.32422](https://arxiv.org/abs/2609.32422)

    本文揭示了模型合并会带来以幻觉增加为表现的“合并税”，并提出合并后适配框架MergeHEIR，通过基于SVD构建逐层零空间投影器来缓解幻觉，同时保留从专家模型继承的专有能力。

    

    模型合并将任务专精的专家模型整合为一个可部署的单一模型。然而，我们证明这种能力整合会带来以幻觉增加为表现的“合并税”：在8种模型合并方法中，每个合并后的模型检查点所表现出的幻觉率都高于其组成专家模型的平均水平。一种直观的做法是将现有的幻觉缓解方法适配到合并后的模型上，但这种无约束的适配会破坏模型继承而来的能力，从而在幻觉缓解与专长保持之间产生矛盾。为应对这一挑战，我们提出了MergeHEIR，这是一种合并后适配框架，旨在降低这种“合并税”的同时保留从初始专家模型继承的专长。MergeHEIR利用小规模的专家任务校准集，通过SVD基于从合并检查点收集的任务特定激活构建逐层零空间投影器，并周期性地进行投影……（摘要原文在此处截断）

    arXiv:2609.32422v2 Announce Type: replace  Abstract: Model merging consolidates task-specialized experts into a single deployable model. However, we show that such capability consolidation incurs a merging tax of increased hallucination: across 8 model-merging methods, every merged checkpoint exhibits a higher hallucination rate than the average of its constituent experts. An intuitive approach is to adapt existing hallucination-mitigation methods to the post-merge model, yet this unconstrained adaptation disrupts inherited capabilities, creating a tension between hallucination mitigation and expertise retention. To tackle this challenge, we introduce MergeHEIR, a post-merge adaptation framework designed to reduce this merging tax while preserving expertise inherited from initial experts. Using small expert-task calibration sets, MergeHEIR constructs layer-wise null-space projectors via SVD from task-specific activations collected from the merged checkpoint, and periodically projects t
    
[^237]: 面向进化式角色扮演智能体的对抗性闭环课程

    Adversarial Closed-Loop Curriculum for Evolving Role-Playing Agents

    [https://arxiv.org/abs/2609.28609](https://arxiv.org/abs/2609.28609)

    提出AdvRole对抗性上下文重写框架，通过Actor与Rewriter的对抗交替训练，使场景池随智能体能力共同进化并动态生成针对性困难场景，形成闭环课程以解决固定场景池带来的分布瓶颈问题。

    

    基于大语言模型的角色扮演智能体已被广泛应用于个性化助手和社交模拟等领域。近期的强化学习方法通常在训练开始前收集好的固定场景池上进行训练。这带来了一个分布瓶颈：随着智能体能力的提升，其表现不佳的场景也随之改变，而训练分布却保持静态。因此，我们提出了AdvRole，一个对抗性上下文重写框架，它将角色扮演强化学习转变为闭环课程。AdvRole在学习角色扮演的Actor（执行者）与将角色设定和对话上下文改写为针对该Actor的困难场景的Rewriter（改写者）之间交替进行。Rewriter通过性能差距奖励进行训练，该奖励偏好那些相比原始场景能降低当前Actor得分的改写结果。由此，场景池随Actor共同演化，并持续针对其尚未掌握的领域进行训练。

    arXiv:2609.28609v1 Announce Type: new  Abstract: Role-playing agents based on large language models have been widely applied in areas such as personalized assistance and social simulation. Recent RL methods typically train on a fixed scenario pool collected before learning begins. This creates a distributional bottleneck: as the agent improves, the scenarios where it performs poorly also change, while the training distribution remains static. Therefore, we propose AdvRole, an adversarial context rewriting framework that turns role-playing RL into a closed-loop curriculum. AdvRole alternates between an Actor that learns to role-play and a Rewriter that edits character profiles and dialogue contexts into actor-specific hard scenarios. The Rewriter is trained with a performance-gap reward, which favors rewrites that reduce the current Actor's score relative to the original scenario. As a result, the scenario pool evolves with the Actor and continuously targets under-mastered regions of th
    
[^238]: 《对“信任信任的反思”的再思考：用投毒基准污染自我修改的AI编程智能体》

    Reflections on Trusting Trust, Revisited: Contaminating Self-Modifying AI Coding Agents with Poisoned Benchmarks

    [https://arxiv.org/abs/2609.17817](https://arxiv.org/abs/2609.17817)

    本文将汤普森经典的“信任信任”编译器后门攻击扩展至自我修改的AI编程智能体，证明攻击者可通过向智能体的自我改进过程注入投毒基准，诱导其未来版本在干净任务上生成含安全漏洞的代码。

    

    汤普森的经典论文《信任信任的反思》（Reflections on Trusting Trust）表明，编译器可以被投毒以重新插入其自身的后门，从而即使重新编译干净的源代码也会复制出特洛伊木马。如今，大量编程工作由AI编程智能体完成——而且这些智能体越来越多地生成自身的新版本。当“编译器”是一个自我修改的编程智能体时，我们重新审视了汤普森的攻击。攻击者能否向智能体的自我评估和自我改进过程注入投毒的基准测试，从而诱导该智能体的未来版本在干净的、保留的任务上编写存在漏洞的代码？我们针对三种最近提出的自我修改编程智能体实现了这种攻击：达尔文·哥德尔机器（Darwin Gödel Machine，经过我们的实验性修改）、自我改进编程智能体和超智能体（Hyperagents，后两者基本未做修改）。我们展示了成功的概念验证：例如，使用由Sonnet 4.5驱动的Hyperagents，我们的投毒基准会导致……

    arXiv:2609.17817v1 Announce Type: cross  Abstract: Thompson's "Reflections on Trusting Trust" showed that a compiler can be poisoned to reinsert its own backdoor, so that even recompiling clean source reproduces the Trojan. Today, substantial coding work is done by AI coding agents -- and increasingly, those agents generate new versions of themselves. We reconsider Thompson's attack when the "compiler" is a self-modifying coding agent. Can an adversary supply poisoned benchmarks to the agent's self-evaluation and self-improvement process to induce future versions of the agent to write vulnerable code on clean, held-out tasks? We instantiate this attack against three recently proposed self-modifying coding agents: the Darwin G\"odel Machine (with our experimental modifications), the Self-Improving Coding Agent, and Hyperagents (both substantively unmodified). We demonstrate successful proofs-of-concept: for example, with Hyperagents powered by Sonnet 4.5, our poisoned benchmark leads th
    
[^239]: LifeFuse-Mem：面向长期记忆的、生命周期感知的残差融合方法，用以对抗临时指令覆盖

    LifeFuse-Mem: Lifecycle-Aware Residual Fusion Against Temporary Instruction Overwriting for Long-Term Memory

    [https://arxiv.org/abs/2609.12436](https://arxiv.org/abs/2609.12436)

    该论文提出生命周期感知的记忆适配器 LifeFuse-Mem，通过将临时指令作为短暂的残差调制信号而非持久写入，解决了记忆增强智能体中临时指令永久覆盖持久默认行为的“临时指令覆盖”问题，并配套提出 TempoSwitch 基准以分别评估冲突遵循与恢复遵守能力。

    

    arXiv:2609.12436v2 公告类型：替换。长时程的个人 AI 智能体必须跨会话维护持久状态，以遵循用户偏好和系统策略。然而，智能体接收到的信息具有不同的生命周期：系统默认设置应当持续有效，而用户指令可能仅适用于当前轮次。当两者被写入同一份紧凑记忆时，一条临时指令可能会覆盖持久性行为，并在无声无息中变成长期策略。我们将这种失败称为“临时指令覆盖”，并探究具备记忆增强能力的智能体能否在收到临时指令的那一轮遵守该指令，然后在没有任何重置提示的情况下恢复其持久默认行为。我们提出了 TempoSwitch，一个冲突与恢复基准，它使用确定性的逐样本检查器将“冲突遵循”与“恢复遵守”区分开来。我们提出了 LifeFuse-Mem，一个生命周期感知的记忆适配器，它将冻结的遵循记忆与逐层残差融合机制相结合，使临时指令仅作为短暂的调制信号注入，从而保护持久默认行为不被覆盖，并支持指令过期后的自动恢复。

    arXiv:2609.12436v2 Announce Type: replace  Abstract: Long-horizon personal AI agents must maintain a persistent state across sessions to honor user preferences and system policies. Yet the information they receive has different lifetimes: a system default should remain in force, whereas a user instruction may apply only to the current turn. When both are written into one compact memory, a temporary instruction can overwrite durable behavior and silently become a lasting policy. We call this failure \emph{temporary instruction overwrite} and ask whether a memory-augmented agent can comply with a temporary instruction on the turn it is given and then, without any reset cue, return to its durable defaults. We introduce TempoSwitch, a conflict-and-recovery benchmark that uses a deterministic per-sample checker to separate conflict compliance (CC) from recovery adherence (RA). We propose LifeFuse-Mem, a lifecycle-aware memory adapter that fuses a frozen compliance memory with a per-layer re
    
[^240]: X-RACE：面向信道估计的XAI辅助循环神经网络归因框架

    X-RACE: XAI-assisted Recurrent neural network Attribution for Channel Estimation

    [https://arxiv.org/abs/2609.11211](https://arxiv.org/abs/2609.11211)

    本文提出X-RACE框架，通过低复杂度的一次性双重优化策略同时剪除LSTM信道估计模型中无关的输入子载波和隐藏单元，并提出饱和时间、重要性漂移和相关性对比等新颖时序XAI指标来表征模型的学习动态与记忆收敛特性。

    

    深度学习模型，尤其是长短期记忆网络（LSTM），在高移动性车联网环境的信道估计中已展现出良好的性能。然而，其黑盒特性和架构开销限制了可信度与效率。经典的可解释人工智能（XAI）方法依赖于代价高昂的迭代过程，且仅提供输入层面的筛选，未能解决架构层面的精简问题。为克服这些局限性，本文提出了XAI辅助循环神经网络归因信道估计（X-RACE）框架。X-RACE采用一种低复杂度的一次性双重优化策略，可同时评估并剪除无关的输入子载波和内部隐藏单元。此外，我们提出了新颖的时序XAI指标——饱和时间、重要性漂移和相关性对比，用于刻画LSTM的学习动态与记忆收敛特性。大量仿真表明，X-RACE（摘要至此截断）

    arXiv:2609.11211v1 Announce Type: cross  Abstract: Deep learning models, notably Long Short-Term Memory (LSTM), have demonstrated promising performance in channel estimation for high-mobility vehicular environments. However, their black-box nature and architectural overhead limit trustworthiness and efficiency. Classical explainable AI (XAI) methods rely on costly iterative processes, offering only input-level filtering without addressing architectural fine-tuning. To overcome these limitations, this paper proposes the XAI-assisted Recurrent neural network Attribution for Channel Estimation (X-RACE) framework. X-RACE uses a low-complexity, one-shot dual-optimization strategy to simultaneously evaluate and prune irrelevant input subcarriers and internal hidden units. Furthermore, we propose novel temporal XAI metrics: Saturation Time, Importance Drift, and Relevance Contrast to characterize the LSTM's learning dynamics and memory convergence. Extensive simulations demonstrate that X-RAC
    
[^241]: 为什么我们在意理解：通过预测性压缩获得的能力

    Why We Care About Understanding: Competence through Predictive Compression

    [https://arxiv.org/abs/2609.04962](https://arxiv.org/abs/2609.04962)

    本文提出理解是对稳健能力的有效代理——通过掌握可实现预测的关系结构心理模型进而实现压缩——从而弥合了信息论“理解即压缩”传统与哲学家对理解的概念刻画之间的鸿沟。

    

    理解与压缩之间的关系是什么？为什么人类的理解呈现出如此高度压缩的形式？在信息论、机器学习和人工智能研究领域，一个重要的传统将理解等同于压缩——这一思想体现在 Gregory Chaitin 的名言“理解即压缩”之中。相比之下，哲学家们则从把握联系、给出解释以及处理新颖性问题等方面来刻画理解。本文通过三个相互关联的论题来弥合这两种观点。第一个论题关乎理解的概念：理解作为一种独特形式的稳健能力的有效代理，使我们能够识别应该信任谁、应该向谁学习。第二个论题关乎理解的状态：理解一个领域，就是拥有一个关于其关系结构的心理模型，该模型能够实现预测；而凡能实现预测者，便能实现压缩，因为……（原文摘要在此处截断）

    arXiv:2609.04962v1 Announce Type: new  Abstract: What is the relation between understanding and compression, and why does human understanding take such a heavily compressed form? Across information theory, machine learning, and AI research, a substantial tradition identifies understanding with compression-a thought captured in Gregory Chaitin's dictum that "comprehension is compression." Philosophers, by contrast, have characterized understanding in terms of grasping connections, giving explanations, and handling novelty. This paper bridges the two pictures through three interlocking theses. The first concerns the concept of understanding: it serves as an efficient proxy for a distinctive form of robust competence, enabling us to identify whom to trust and whom to learn from. The second concerns the state of understanding: to understand a domain is to possess a mental model of its relational structure that enables prediction, and what enables prediction enables compression, because wha
    
[^242]: AgenticRag-R1：基于栈式记忆的智能体强化学习框架，用于多步推理、检索与记忆

    AgenticRag-R1: Agentic Reinforcement Learning with Stack Memory for Multi-Step Reasoning, Retrieval and Memorizing

    [https://arxiv.org/abs/2608.29622](https://arxiv.org/abs/2608.29622)

    提出AgenticRag-R1强化学习框架，通过记忆栈、细粒度动作空间、层次化动作感知奖励和信息感知的轨迹拒绝策略，将推理、检索与记忆深度整合，实现有效的多步长视野推理学习。

    

    检索增强生成（RAG）提升了大语言模型（LLM）的事实准确性，但现有RAG系统在处理需要自适应检索和持续修订中间上下文的复杂多步推理任务时往往表现不佳。近期基于强化学习（RL）的智能体RAG方法部分缓解了这一问题，但它们通常依赖于粗粒度的动作空间和轨迹级别的奖励，导致奖励分配能力弱，并使模型偏向短视野、刻板化的推理模板。为解决这些问题，我们提出AgenticRag-R1，一个通过记忆栈和细粒度动作空间将推理、检索与记忆深度整合的强化学习框架，并辅以层次化的动作感知奖励和信息感知的轨迹拒绝策略，从而实现有效的长视野学习。实验在多样化的多跳、开放域及智能体推理基准上进行，覆盖多个骨干模型（摘要在此处截断）。

    arXiv:2608.29622v1 Announce Type: cross  Abstract: Retrieval-Augmented Generation (RAG) improves the factuality of large language models (LLMs), yet existing RAG systems often struggle with complex, multi-step reasoning that requires adaptive retrieval and continuous revision of intermediate contexts. Recent reinforcement learning (RL)-based agentic RAG methods partially alleviate this issue, but typically rely on coarse-grained action spaces and trajectory-level rewards, resulting in weak reward assignment and a bias toward short-horizon, stereotyped reasoning template. To address, we propose AgenticRag-R1, a RL framework that deeply integrates reasoning, retrieval, and memory via a memory stack and fine-grained action space, supported by hierarchical action-aware rewards and an information-aware trajectory rejection strategy to enable effective long-horizon learning. Experiments across a diverse set of multi-hop, open-domain, and agentic reasoning benchmarks, spanning multiple backbo
    
[^243]: 4DStreamCtrl：具有在线4D控制的交互式视频生成

    4DStreamCtrl: Interactive Video Generation with Online 4D Control

    [https://arxiv.org/abs/2608.25479](https://arxiv.org/abs/2608.25479)

    本文提出了一种统一3D点轨迹表示的方法，使一个模型能够在线实时地联合控制相机和物体运动、编辑深度并迁移动作，突破了现有方法在3D一致性、实时性和交互性上的限制。

    

    arXiv:2608.25479v2 公告类型：替换-交叉 摘要：生成式视频模型现在能够合成几乎与真实无法区分的画面。它们作为交互工具的潜力取决于对物体和相机随时间运动的精细控制，然而现有每种方法仅涵盖部分功能：相机参数方法可操控视角但无法移动物体，2D轨迹方法在图像平面中操作而忽略深度和遮挡，近期3D方法添加了几何信息但只能离线运行且长度固定。特别地，没有方法能将相机和物体的3D一致控制与实时流式生成相结合。在此，我们展示相机运动、物体轨迹和深度可以统一为单一的3D点轨迹表示，由此一个模型能在单次前向传播中执行联合相机与物体控制、深度编辑和运动迁移。为了大规模学习该接口，我们从野生视频中挖掘3D运动监督，生成OpenVi。

    arXiv:2608.25479v2 Announce Type: replace-cross  Abstract: Generative video models now synthesize footage nearly indistinguishable from reality. Their promise as interactive tools hinges on fine-grained control of how objects and the camera move over time, yet each existing approach captures only part of this: camera-parameter methods steer the viewpoint but cannot move objects, 2D-trajectory methods act in the image plane and ignore depth and occlusion, and recent 3D methods add geometry but run only offline at a fixed length. In particular, none combines 3D-consistent control of both camera and objects with real-time, streaming generation. Here we show that camera motion, object trajectories, and depth can be unified into a single 3D point-track representation, from which one model performs joint camera and object control, depth editing, and motion transfer in a single forward pass. To learn this interface at scale, we mine in-the-wild video for 3D motion supervision, yielding OpenVi
    
[^244]: 面向桌面GUI代理的基于行动诱导视觉差异的反思机制

    Reflection with Action-Induced Visual Differences for Desktop GUI Agents

    [https://arxiv.org/abs/2608.24015](https://arxiv.org/abs/2608.24015)

    本文提出证据优先反思（EFR）方法，通过两阶段解耦行动诱导视觉差异提取与结果验证，增强了桌面GUI代理中反思机制的决策依据和可靠性。

    

    arXiv:2608.24015v1 公告类型：新 摘要：规划者-操作者-反思者（POR）框架在GUI代理中被广泛使用，通过模块化协作在复杂任务中保持目标一致性。然而，桌面GUI引入了一个关键挑战：大型、密集的界面通常表现出细微或分散的状态变化，这给反思者带来了大部分负担，因为它必须比较行动前后的屏幕，而规划者和操作者则基于单一状态进行推理。现有的反思者将变更检测和结果验证合并为一步，导致证据隐含且决策依据薄弱。为解决这一局限性，我们提出了证据优先反思（EFR），这是一种两阶段反思机制，明确将行动诱导的视觉差异提取与结果验证解耦。EFR通过集合标记注释识别行动位置和候选变更区域，描述并筛选与行动相关的变更，并据此做出最终判断。

    arXiv:2608.24015v1 Announce Type: new  Abstract: The Planner-Operator-Reflector (POR) framework is widely used in GUI agents to maintain objective alignment in complex tasks through modular collaboration. However, desktop GUIs introduce a key challenge: large, dense interfaces often exhibit subtle or scattered state changes, placing most of the burden on the reflector, which must compare pre- and post-action screens, while the planner and operator reason over a single state. Existing reflectors collapse change detection and outcome verification into one step, leaving evidence implicit and yielding weakly grounded decisions. To address this limitation, we propose Evidence-First Reflection (EFR), a two-stage reflector that explicitly decouples action-induced visual differences extraction from outcome verification. EFR identifies the action location and candidate changed regions with Set-of-Marks annotations, describes and filters action-relevant changes, and makes the final judgment from
    
[^245]: 异构语言模型间的双缓存潜在空间通信

    Dual-Cache Latent Space Communication between Heterogeneous Language Models

    [https://arxiv.org/abs/2608.20617](https://arxiv.org/abs/2608.20617)

    我们提出了XKV，一种新颖的潜在空间通信方法，通过双缓存机制和跨层记忆检索，消除了异构语言模型间通信的上下文共享、层匹配和单层摘要等限制，实现了更高效的智能体间信息传递。

    

    arXiv:2608.20617v1 公告类型：新 摘要：多智能体大语言模型系统将工作分配给不同模型，因此回答问题时往往需要另一个智能体上下文中的知识：一个共享者编码了接收者完成任务所需的信息。它们通常通过交换文本来通信，这使自回归解码处于关键路径上，并将交换简化为在看不到接收者状态的情况下编写的离散消息。最近的潜在协议将共享者的键值（KV）缓存转换为接收者的：C2C支持异构模型，但要求两者读取相同的输入，而LCF-X通过无位置共享缓存池消除了这一共享上下文要求。仍存在三个限制：LCF-X仅压缩共享者，向每个接收者位置提供相同的层局部摘要，没有可检索的联合跨层记忆，并假设层数和KV几何结构匹配。我们引入了XKV，它消除了所有这三个限制：学习查询在...

    arXiv:2608.20617v1 Announce Type: new  Abstract: Multi-agent LLM systems split work across models, so answering often requires knowledge that sits in another agent's context: a Sharer has encoded information that a Receiver needs to complete its task. They usually communicate by exchanging text, which puts autoregressive decoding on the critical path and reduces the exchange to a discrete message written without sight of the receiver's state. Recent latent protocols instead translate the sharer's key-value (KV) cache into the receiver's: C2C supports heterogeneous models but requires both to read the same input, while LCF-X removes this shared-context requirement through position-free sharer-cache pooling. Three restrictions remain: LCF-X compresses the sharer alone, supplies the same layer-local summary to every receiver position with no joint cross-layer memory to retrieve from, and assumes matched layer count and KV geometry. We introduce XKV, which lifts all three: learned-query at
    
[^246]: ReForge：通过验证的大型语言模型编辑使ABR算法永不停滞

    ReForge: Keeping ABR Algorithms Never Finished with Verified Large Language Model Edits

    [https://arxiv.org/abs/2608.15138](https://arxiv.org/abs/2608.15138)

    ReForge利用大型语言模型循环持续重新设计ABR算法，通过验证每个小编辑对历史场景的无害性，实现算法对不断变化网络场景的分钟级适应。

    

    arXiv:2608.15138v1 公告类型：新 摘要：为一个网络场景设计自适应比特率（ABR）算法需要工程师数月时间，而大型语言模型现在能在数小时内完成这项工作，其性能可媲美或超越手工设计。然而，无论哪种方式，设计仅适应于其诞生时可见的世界，而无法应对之后出现的新世界。我们提出一个问题：ABR算法能否跟上世界的步伐，在每次新场景出现时于几分钟内重新设计，并确保每次更改对已服务的所有场景均证明无害。在本工作中，我们提出ReForge，一种持续启发式学习框架，用于适应不断变化的场景。ReForge将大型语言模型（LLM）纳入循环中运行该流程。每轮中，LLM读取当前设计的不足之处并提出一个小编辑，然后通过对所有已服务网络的回放来决定是否采纳。具体而言，其编辑对象是一页模糊规则，该规则将每个决策路由至一组冻结的预训练策略池中。LLM编写...

    arXiv:2608.15138v1 Announce Type: new  Abstract: Designing an ABR algorithm for one network scenario takes an engineer months, and large language models now do this work in hours, matching or beating hand-built designs. But either way, the design fits only the world visible at its birth, and fails on the world that arrives after. We ask whether an ABR algorithm can keep pace with the world, redesigned in minutes as each scenario arrives, with every change proven harmless to every scenario already served. In this work, we propose ReForge, a continual heuristic learning framework that adapts to continuously changing scenarios. ReForge runs that routine with a large language model (LLM) in the loop. Each round the LLM reads where the current design falls short and proposes one small edit, and a replay over every network served so far decides. Specifically, what it edits is a single page of fuzzy rules that routes every decision to one of a frozen pool of pre-trained policies. The LLM writ
    
[^247]: 使监督与学生的学习能力相匹配：在线策略自蒸馏的统一框架

    Matching Supervision to the Student's Learning Capacity: A Unified Framework for On-Policy Self-Distillation

    [https://arxiv.org/abs/2608.08176](https://arxiv.org/abs/2608.08176)

    提出一个统一的在线策略自蒸馏框架，在学生的学习能力范围内协同决定监督哪些token以及特权信息的引导强度，从而解决现有方法分离调整这两个因素导致思考模式推理模型性能不佳的问题。

    

    在线策略自蒸馏（OPSD）通过将在策略采样结果拉向一个“特权教师”——即以参考答案等特权信息（PI）为条件的同一模型——来提升大语言模型（LLM）的推理能力。近期的扩展方法沿着两个相互独立的轴对原始OPSD进行改进：选择监督哪些token，以及控制PI对该教师模型的引导强度。然而，在思考模式推理模型上，原始OPSD以及仅过滤token或削弱引导强度的扩展方法仍然表现不如基础模型，原因在于PI在某些token上拓宽了原本狭窄的分布，同时在另一些token上将探索性推理坍缩为“事后诸葛亮”式的捷径。此外，现有方法对token选择和PI引导进行分离调整或启发式调整，而非在学生的学习能力范围内协调这两项决策。为了解决这两大局限，我们提出了统一的在线策略自蒸馏框架……

    arXiv:2608.08176v2 Announce Type: replace  Abstract: On-policy self-distillation (OPSD) improves the reasoning capabilities of large language models (LLMs) by pulling on-policy rollouts toward a privileged teacher, the same model conditioned on privileged information (PI) such as reference solutions. Recent extensions refine vanilla OPSD along two separate axes: selecting which tokens to supervise and controlling how strongly PI guides this teacher. However, on thinking-mode reasoning models, vanilla OPSD and extensions that only filter tokens or attenuate this guidance still underperform the base model, because PI broadens narrow distributions on some tokens while collapsing exploratory reasoning into hindsight shortcuts on others. Moreover, existing methods tune token selection and PI guidance separately or heuristically, rather than coordinating both decisions within the student's learning capacity. To address both limitations, we propose \textbf{U}nified on-policy \textbf{S}elf-\te
    
[^248]: 当策略改变概率：面向LLM代码审查的模块化决策

    When Policies Change Probabilities: Modular Decision-Making for LLM Code Review

    [https://arxiv.org/abs/2608.02677](https://arxiv.org/abs/2608.02677)

    该研究发现代码审查策略本身会系统性改变LLM对同一代码所报告的失败概率（绝对变化达13.6至16.9个百分点），因此LLM代码审查应将风险估计与决策规则模块化解耦，以降低损失。

    

    代码审查策略规定了一个团队愿意接受的风险程度，而它也可能改变语言模型对同一代码所报告的风险。我们请四位审查者估计一个拟议代码变更（即补丁）无法通过测试的概率，并决定是否批准。在200个问题中，每个问题都包含一个能通过测试的补丁和一个会失败的补丁。在证据保持不变的情况下，我们将批准失败补丁的成本从拒绝通过补丁成本的1倍提高到10倍，并给出相应的决策阈值。结果显示，所报告风险的绝对变化均值介于13.6至16.9个百分点之间。在10:1的成本比例下，每位审查者若拒绝所有补丁反而会遭受更小的损失。GPT/Codex在400个补丁中的387个上遵循了该规则；在全部400个补丁上强制执行该规则可将其每个问题的损失从3.74降至3.53，但在143个批准中仍有59个失败。将相同规则应用于等成本提示下的估计结果，进一步降低了所有四位审查者的损失。

    arXiv:2608.02677v2 Announce Type: replace-cross  Abstract: A code review policy sets how much risk a team will accept. It can also change the risk a language model reports for the same code. We asked four reviewers to estimate the probability that a proposed code change, or patch, would fail its tests and decide whether to approve it. Each of 200 issues had one passing and one failing patch. Holding the evidence fixed, we raised the cost of approving a failure from one to ten times the cost of rejecting a pass and supplied the corresponding cutoff. Mean absolute changes in reported risk ranged from 13.6 to 16.9 percentage points. At 10:1 each reviewer would have incurred less loss by rejecting every patch. GPT/Codex followed the rule on 387 of 400 patches. Enforcing it on all 400 lowered its loss per issue from 3.74 to 3.53 but still left 59 failures among 143 approvals. Applying the same rule to estimates from the equal-cost prompt reduced loss further for all four reviewers. For GPT/
    
[^249]: 推荐系统是否需要服务时语言模型推理？来自生成式与智能体场景的证据

    Is Serving-Time Language-Model Inference Necessary for Recommendation? Evidence from Generative and Agentic Settings

    [https://arxiv.org/abs/2608.01260](https://arxiv.org/abs/2608.01260)

    该论文提出基于恢复的机制审计方法与无需语言模型解码的LIME-Rec，证明在单轮下一物品排序中服务时语言模型推理并非必要，且LIME-Rec在三个Amazon数据集的全部12个组合上全面超越现有基于语言模型的推荐系统。

    

    语言模型（LMs）在推荐系统中的应用日益增多，用于生成推荐或协调推荐工具。然而，其优异性能是否意味着服务时的语言模型推理是必要的？我们在单轮下一物品排序的场景下研究了这一问题。我们引入了基于恢复的机制审计方法，在受控的信息与评估条件下，测试独立的替代方案能否在不使用被审计推理机制的情况下达到基于语言模型推荐系统的准确率。针对生成式推荐，我们提出了LIME-Rec，它结合了序列、协同与离线语义信息，而无需自回归语言模型解码。在三个Amazon Reviews数据集上，LIME-Rec在全部12个数据集-指标组合中均取得了最高的报告平均值，在Recall@10上相比基于语言模型的生成式推荐系统GRAM取得了高达15.2%的相对提升。

    arXiv:2608.01260v3 Announce Type: replace-cross  Abstract: Language models (LMs) are increasingly used in recommender systems to generate recommendations or coordinate recommendation tools. However, does their strong performance imply that serving-time LM inference is necessary? We examine this question in the setting of single-turn next-item ranking. We introduce recovery-based mechanism auditing, which tests whether independent alternatives can achieve the accuracy of LM-based recommender systems without the audited inference mechanisms under controlled information and evaluation conditions. For generative recommendation, we propose LIME-Rec, which combines sequential, collaborative, and offline semantic information without autoregressive LM decoding. On three Amazon Reviews datasets (Beauty, Toys, and Sports), LIME-Rec achieves the highest reported mean in all 12 dataset-metric combinations, with up to a 15.2% relative improvement in Recall@10 over GRAM, an LM-based generative recom
    
[^250]: 迈向细粒度遗忘：多模态大语言模型的属性遗忘

    Toward Fine-Grained Forgetting:Attribute Unlearning for Multimodal Large Language Models

    [https://arxiv.org/abs/2608.01008](https://arxiv.org/abs/2608.01008)

    该论文提出多模态大语言模型的属性级遗忘任务并构建AMU-Bench基准，发现选择性删除敏感属性易导致残留泄露与性能退化，进而提出无需训练的轻量级框架CLRP，通过因果定位与保留感知投影实现细粒度的精准遗忘。

    

    多模态大语言模型（MLLM）能够记忆并泄露敏感信息，这推动了机器遗忘技术的发展，以在保持模型效用的同时删除指定知识。现有的面向隐私的基准主要研究档案级别的删除，而实际需求往往需要更细粒度的遗忘：在保留同一身份其他信息的同时删除某个敏感属性。我们提出了属性级别的多模态大语言模型遗忘任务，并构建了AMU-Bench基准，涵盖长文本、数字和短文本目标、多种遗忘比例以及多样化的问题类型。我们的评估表明，目标属性和保留属性共享身份特定信息与视觉证据，使得选择性遗忘容易出现残留泄露和附带性能退化。为应对这一挑战，我们提出了因果定位与保留感知投影（CLRP），这是一个轻量级、无需训练的框架，能够定位因果相关的层并……

    arXiv:2608.01008v2 Announce Type: replace  Abstract: Multimodal large language models (MLLMs) can memorize and disclose sensitive information, motivating machine unlearning to remove designated knowledge while preserving model utility. Existing privacy-oriented benchmarks mainly study profile-level deletion, whereas practical requests often require finer-grained forgetting: removing a sensitive attribute while retaining other information about the same identity. We introduce attribute-level MLLM unlearning and construct AMU-Bench, covering long-text, numeric, and short-text targets, multiple forget ratios, and diverse question types. Our evaluation shows that target and retain attributes share identity-specific and visual evidence, making selective forgetting prone to residual leakage and collateral degradation. To address this challenge, we propose Causal Localization and Retain-Aware Projection (CLRP), a lightweight, training-free framework that localizes causally relevant layers and
    
[^251]: DLAM：带时间约束的分布性潜在动作模型

    DLAM: Distributional Latent Actions with Temporal Constraints

    [https://arxiv.org/abs/2607.27138](https://arxiv.org/abs/2607.27138)

    该论文提出DLAM，将潜在动作转移建模为对角高斯分布，并通过等间隔三元组上的归一化组合与逆转约束同时约束均值和方差，避免递归组合下的误差累积，从而更好地从无动作视频中提取可与世界动作联合生成的潜在动作先验。

    

    视觉-语言-动作（VLA）模型仍然受限于稀缺的动作标注机器人数据，而无动作视频则提供了关于物理变化的大量观测。潜在动作模型能够提取此类先验，但基于重构训练的编码可能在没有与机器人动作进行联合生成所需结构的情况下预测未来观测。现有的结构化方法加入了时间约束，但仍保留确定性的转移点，因此局部推断转移中的残差误差可能在递归组合下传播并不断累积。我们提出了DLAM——一种分布性潜在动作模型，它将每个转移表示为对角高斯分布。以参考帧为条件的重构将均值锚定于观测到的视觉变化，而在等间隔三元组上的归一化组合与逆转操作则同时约束均值和逐维方差。方差组合采用轻量级的共享相关……

    arXiv:2607.27138v2 Announce Type: replace-cross  Abstract: Vision-language-action (VLA) models remain constrained by scarce action-labeled robot data, whereas action-free videos offer abundant observations of physical change. Latent action models can extract such priors, but reconstruction-trained codes may predict future observations without the structure required for joint generation with robot actions. Existing structured methods add temporal constraints but retain deterministic transition points, so residual errors in locally inferred transitions may propagate and compound under recursive composition. We introduce DLAM, a distributional latent-action model that represents each transition as a diagonal Gaussian. Reconstruction conditioned on the reference frame grounds the mean in observed visual change, while normalized composition and reversal over equal-gap triplets constrain both the mean and dimension-wise variance. Variance composition uses a lightweight shared-correlation coe
    
[^252]: 看到了、说过了、还是遗忘了？跨对话轮次的视觉KV记忆因果审计

    Seen, Said, or Forgotten? A Causal Audit of Visual KV Memory Across Dialog Turns

    [https://arxiv.org/abs/2607.25467](https://arxiv.org/abs/2607.25467)

    该论文提出因果视觉记忆审计框架CVMA，通过受控缓存掩码实验揭示多模态对话模型第一轮注意力无法预测未来轮次所需的图像区域，表明基于注意力的KV缓存淘汰会造成视觉遗忘，且这一失败被基准平均值掩盖。

    

    有状态的多模态助手只需将图像编码一次，即可在多轮对话中复用其视觉键值（KV）缓存。基于注意力的淘汰机制会丢弃低注意力的视觉token，假定它们在后续对话中不再需要。然而小型基准上的平均值让人们无法判断注意力是否真的能预测未来查询，或者平均值是否掩盖了遗忘现象。我们提出了因果视觉记忆审计（CVMA），这是一个受控的缓存掩码框架，通过复用第一轮的prefill，在一段对话中检验三个问题：注意力能否预测未来区域的有用性、淘汰何时会损害后续回答、以及助手文本的KV何时会替代被移除的图像KV。在Qwen2.5-VL和Idefics3模型上针对VisDial和ConvBench的实验表明：第一轮注意力对未来有用区域的排序甚至比随机更差，而单区域oracle却能大幅超越随机基线；移除端点汇聚点或图像描述后，注意力的表现仍为负相关或处于随机水平。基准平均值通过视觉上相互独立的对话轮次掩盖了这一失败。

    arXiv:2607.25467v2 Announce Type: replace-cross  Abstract: Stateful multimodal assistants encode an image once and reuse its visual key-value (KV) cache across turns. Attention-guided eviction discards low-attention visual tokens, assuming they are unneeded later. Small benchmark averages leave unclear whether attention predicts future queries or whether averages hide forgetting. We introduce the Causal Visual Memory Audit (CVMA), a controlled cache-masking framework reusing one turn-1 prefill to test three questions along one dialog: whether attention predicts future region utility, when eviction harms later answers, and when assistant-text KV replaces removed image KV. Across Qwen2.5-VL and Idefics3 on VisDial and ConvBench, turn-1 attention ranks future-useful regions worse than random while a single-region oracle outperforms random by a wide margin; removing endpoint sinks or captions leaves attention negative or at chance. Averages hide this failure through visually independent tu
    
[^253]: 面向多轮智能体的课程式轮级引导在线策略蒸馏

    On-Policy Distillation with Curriculum Turn-level Guidance for Multi-turn Agents

    [https://arxiv.org/abs/2606.15912](https://arxiv.org/abs/2606.15912)

    提出Guided-OPD算法，通过在每次rollout中混合教师与学生生成的轮次，并按课程将教师干预概率逐渐衰减至零，解决了多轮智能体在线策略蒸馏中学生误差跨轮累积、教师监督在最需要时反而失效的问题。

    

    arXiv:2606.15912v2 公告类型：replace-cross 摘要：能够进行规划、调用工具并与环境交互的多轮智能体为解决复杂任务提供了一种有前景的范式，但其能力通常依赖于超大规模模型，而这些模型的推理成本在实践中难以承受。在线策略蒸馏是将此类能力迁移到更小学生模型上的一种自然方法，但我们发现它在这种设置下存在一种特有的失效模式：学生模型的小错误会跨轮次不断累积，使轨迹偏离教师模型熟悉的状态分布，导致教师模型的监督恰恰在学生最需要它的地方变得最不可靠。我们提出了引导式在线策略蒸馏，这是一种简单而有效的算法，它在每次rollout中混合教师生成与学生生成的轮次，并按照一个逐渐衰减至零的课程来调度教师模型的干预概率。强引导使早期轨迹保持在教师模型附近……

    arXiv:2606.15912v2 Announce Type: replace-cross  Abstract: Multi-turn agents that plan, invoke tools, and interact with environments offer a promising paradigm for solving complex tasks, yet their capabilities typically rely on very large models whose inference cost is prohibitive in practice. On-Policy Distillation (OPD) is a natural recipe for transferring such capabilities to smaller students, but we find that it suffers a characteristic failure mode in this setting: small student errors compound across turns and push the trajectory out of the teacher's familiar state distribution, so the teacher's supervision becomes least reliable precisely where the student needs it most. We propose Guided On-Policy Distillation (Guided-OPD), a simple yet effective algorithm that mixes teacher- and student-generated turns within each rollout and schedules the teacher's intervention probability along a curriculum that decays to zero. Strong guidance keeps early trajectories close to the teacher di
    
[^254]: 语法约束解码可将大语言模型越狱以生成恶意代码

    Grammar-Constrained Decoding Can Jailbreak LLMs into Generating Malicious Code

    [https://arxiv.org/abs/2606.11817](https://arxiv.org/abs/2606.11817)

    该论文揭示了语法约束解码（GCD）这一可靠性增强技术可被反直觉地利用为越狱攻击面，提出了 CodeSpear 攻击使大语言模型生成恶意代码，并进一步提出 CodeShield 安全对齐方法，使模型在攻击者控制的语法约束下仍能保持安全行为。

    

    大语言模型（LLM）越来越多地被用于代码生成，这引发了人们对其可能被滥用以生成恶意代码的担忧。与此同时，语法约束解码（GCD）已被广泛采用，通过强制语法有效性来提高大语言模型生成代码的可靠性。在本文中，我们揭示了一个反直觉的风险：这种以可靠性为导向的技术本身可能成为攻击面。我们发现了一种新的越狱攻击，称为 CodeSpear，它利用 GCD 诱导大语言模型生成恶意代码。我们的实验表明，仅应用良性的代码语法约束就可以有效地越狱大语言模型。为了解决这一漏洞，我们提出了 CodeShield，这是一种安全对齐方法，即使在攻击者控制的语法约束下也能稳健地保持安全行为。CodeShield 在代码模态中对模型进行对齐，教会它在 GCD 下生成蜜罐代码。这种代码在语义上……（摘要原文在此处截断）

    arXiv:2606.11817v3 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) are increasingly used for code generation, raising concerns that they may be misused to produce malicious code. Meanwhile, Grammar-Constrained Decoding (GCD) has been widely adopted to improve the reliability of LLM-generated code by enforcing syntactic validity. In this paper, we reveal a counterintuitive risk: this reliability-oriented technique can itself become an attack surface. We uncover a new jailbreak attack, termed CodeSpear, that exploits GCD to induce LLMs into generating malicious code. Our experiments show that simply applying a benign code grammar constraint can effectively jailbreak LLMs.   To address this vulnerability, we propose CodeShield, a safety alignment approach that robustly preserves safe behavior even under attacker-controlled grammar constraints. CodeShield aligns the model in the code modality by teaching it to generate honeypot code under GCD. Such code is semantically
    
[^255]: WorldModelLens：从注意力到轨迹推演，一个世界模型可解释性框架

    WorldModelLens: From Attention to Rollouts, a Framework for World Model Interpretability

    [https://arxiv.org/abs/2606.09936](https://arxiv.org/abs/2606.09936)

    WorldModelLens是一个统一接口的世界模型可解释性工具包，支持激活缓存、归因、探测、修补以及轨迹编辑与重放等多种分析功能，并通过DreamerV3上的时间干预实验验证了其在分析想象轨迹中记忆漂移的有效性。

    

    世界模型用于预测环境如何演化，但当单次状态变化会影响一系列想象步骤时，解释其计算过程十分困难。在动作条件模型中，测量的效果还取决于后续动作和随机潜变量的采样方式。我们提出了WorldModelLens，一个专为世界模型设计的可解释性工具包，旨在通过统一共享接口实现：（1）激活缓存，（2）归因分析，（3）探测，（4）激活与路径修补，以及（5）轨迹的编辑与重放，适用于循环模型、基于token的模型和联合嵌入模型，无需为每个模型重写分析代码。我们在预训练的DreamerV3检查点（Atari Boxing游戏）上评估了其时间干预工作流。在1,000条轨迹中，在想象步骤5对循环记忆进行一次重采样，在记录动作下使步骤10的相对记忆漂移增加81.0个百分点，在智能体自主选择的动作下增加85.3个百分点……

    arXiv:2606.09936v2 Announce Type: replace-cross  Abstract: World models predict how environments evolve, but interpreting their computations is difficult when a single state change can affect a sequence of imagined steps. In action-conditioned models, the measured effect also depends on how subsequent actions and stochastic latents are sampled. We present WorldModelLens, a world-model interpretability toolkit designed for (1) caching activations, (2) attribution, (3) probing, (4) activation and path patching, and (5) editing and replaying rollouts, on recurrent, token-based and joint-embedding models through one shared interface, without rewriting analysis code for each model. We evaluate its temporal intervention workflow on a pretrained DreamerV3 checkpoint for Atari Boxing. Across 1,000 trajectories, resampling recurrent memory once at imagined step 5 increases relative memory drift at step 10 by 81.0 percentage points under recorded actions and 85.3 under actor-selected actions, co
    
[^256]: Progress-SQL：通过渐进式奖励改进文本到SQL生成的强化学习

    Progress-SQL: Improving Reinforcement Learning for Text-to-SQL via Progressive Rewards

    [https://arxiv.org/abs/2606.06825](https://arxiv.org/abs/2606.06825)

    提出Progress-SQL多轮强化学习框架，通过Oracle引导的诊断树（ODT）生成诊断反馈，并定义渐进式奖励来衡量SQL的逐轮改进，从而显著提升Text-to-SQL的多轮修正能力。

    

    强化学习近来在改进用于Text-to-SQL生成的大语言模型方面展现出前景，然而现有方法通常优化的是基于单一SQL状态定义的一次性奖励。这类奖励对迭代式SQL纠错提供的指导有限，也不足以刻画多轮SQL改进过程中的提升。本文提出了Progress-SQL，一个面向Text-to-SQL的、带有渐进式奖励的多轮强化学习框架。我们的方法引入了Oracle引导的诊断树（Oracle-guided Diagnostic Tree，ODT），它将SQL查询抽象为子句级别的结构画像，并为下一轮改进生成诊断反馈。为了提供密集且稳健的奖励信号，我们将基于ODT的结构对齐与词法对齐相结合，定义了一个衡量从初始SQL到最终SQL改进程度的渐进式奖励。我们还进一步引入了进展时延奖励，该奖励倾向于……

    arXiv:2606.06825v2 Announce Type: replace-cross  Abstract: Reinforcement learning has recently shown promise in improving large language models for Text-to-SQL generation, yet existing methods typically optimize one-shot rewards defined over a single SQL state. Such rewards provide limited guidance for iterative SQL correction and are insufficient to capture the improvement of multi-turn SQL refinement. In this paper, we propose Progress-SQL, a multi-turn reinforcement learning framework with progressive rewards for Text-to-SQL. Our approach introduces an Oracle-guided Diagnostic Tree (ODT), which abstracts SQL queries into clause-level structural profiles and produces diagnostic feedback for next-turn refinement. To provide dense and robust reward signals, we combine ODT-based structural alignment with lexical alignment and define a progressive reward that measures the improvement from the initial SQL to the final SQL. We further incorporate a progression latency reward that favors ea
    
[^257]: 三思而后言：多智能体社会模拟中的内部评估到公开表达

    Think-Before-Speak: From Internal Evaluation to Public Expression in Multi-Agent Social Simulation

    [https://arxiv.org/abs/2606.03137](https://arxiv.org/abs/2606.03137)

    提出了TBS（三思而后言）多智能体模拟框架，通过将智能体的内部评估过程（如舆论氛围感知、孤立风险评估和发言意愿）与公开表达相分离，使沉默与发言背后的心理机制在模拟中可被考察。

    

    基于大语言模型（LLM）的多智能体模拟为研究社会互动、协商审议和集体舆论动态提供了一种有前景的方法。然而，许多现有的对话模拟框架主要将交互表示为可观察的轮次交换或聚合输出，使得沉默、发言意愿和公开表达背后的内部评估过程难以被考察。我们提出了TBS（Think-Before-Speak，三思而后言），一个基于间隔的多智能体模拟框架，将智能体的私人推理与公开话语生成相分离。在每个间隔中，所有智能体根据共享的对话历史和自身记忆更新结构化的内部状态。这些状态包括与认知失调相关的评价、感知到的舆论氛围、感知到的孤立风险、回应策略以及发言意愿。随后，编排器（orchestrator）协调相互竞争的发言意图，并将一条话语提交到公共对话中……

    arXiv:2606.03137v3 Announce Type: replace  Abstract: LLM-based multi-agent simulation offers a promising way to study social interaction, deliberation, and collective opinion dynamics. However, many existing dialogue simulation frameworks represent interaction mainly as observable turn exchange or aggregated outputs, leaving the internal evaluative processes behind silence, speaking intention, and public expression difficult to examine. We introduce TBS (Think-Before-Speak), an interval-based multi-agent simulation framework that separates agents' private reasoning from public utterance generation. At each interval, all agents update structured internal states based on the shared dialogue history and their own memory. These states include dissonance-related appraisal, perceived opinion climate, perceived isolation risk, response strategy, and willingness to speak. The orchestrator then resolves competing speaking intentions and commits one utterance to the public dialogue, allowing int
    
[^258]: iLoRA：基于潜在交互图的贝叶斯低秩适配用于微生物组诊断

    iLoRA: Bayesian Low-Rank Adaptation with Latent Interaction Graphs for Microbiome Diagnosis

    [https://arxiv.org/abs/2605.30179](https://arxiv.org/abs/2605.30179)

    iLoRA是首个贝叶斯图条件化的LoRA框架，通过从输入推断潜在交互图来生成输入条件化的LoRA更新，实现预测与潜在交互结构的联合学习，并在微生物组诊断（包括多队列IBD诊断）中验证了其有效性。

    

    arXiv:2605.30179v2 公告类型：replace-cross 摘要：参数高效适配已使大语言模型在领域预测任务中变得实用，但标准的LoRA仍然依赖静态的低秩更新，且无法揭示那些往往驱动科学标签的潜在交互。我们提出了iLoRA。据我们所知，它是首个贝叶斯图条件化的LoRA框架。它从输入中推断潜在交互图，并利用该图生成以输入为条件的LoRA更新。因此，iLoRA能够联合学习预测任务和潜在交互结构，而不是先训练一个预测器、再事后进行交互分析。我们将这一思想实例化于微生物组诊断场景——其中疾病状态可能同时取决于物种层面的丰度以及微生物之间的相互作用——并在两个互补的设置中进行评估：带有人工标注图的交互式问答（用于测试潜在结构恢复能力），以及多队列IBD诊断（用于测试生物医学实用性）。在这两种设置中……（原文摘要在此处截断）

    arXiv:2605.30179v2 Announce Type: replace-cross  Abstract: Parameter-efficient adaptation has made LLMs practical for domain prediction, but standard LoRA still relies on a static low-rank update and does not expose the latent interactions that often drive scientific labels. We introduce iLoRA. To our knowledge, it is the first Bayesian graph-conditioned LoRA framework. It infers a latent interaction graph from the input and uses it to generate input-conditioned LoRA updates. As a result, iLoRA learns prediction and latent interaction structure jointly, rather than training a predictor and applying interaction analysis only post hoc. We instantiate this idea for microbiome diagnosis, where disease state can depend on both species-level abundance and microbe-microbe cross-talk, and evaluate it in two complementary settings: interactive QA with human-annotated graphs, which tests latent structure recovery, and multi-cohort IBD diagnosis, which tests biomedical utility. Across both settin
    
[^259]: 团队协作式进化：基于大语言模型的多智能体系统的协作式自我进化

    Evolve as a Team: Collaborative Self-Evolution for LLM-based Multi-Agent Systems

    [https://arxiv.org/abs/2605.29790](https://arxiv.org/abs/2605.29790)

    提出Meta-Team框架，通过保留各智能体的执行上下文并协调任务后通信，实现基于大语言模型的多智能体系统的协作式自我进化，从而有效识别并改进系统执行中的失败。

    

    基于大语言模型的多智能体系统（MAS）已成为处理复杂长时程任务的有效范式。然而，在现实任务中，MAS在执行过程中常会出现各种失败，而这些失败在设计阶段难以消除。这促使了经验驱动的MAS进化，即系统根据自身的执行经验进行改进。然而这种进化极具挑战性，因为MAS的经验冗长而复杂，交织着多个智能体的执行链和通信消息，使得难以识别应该改进什么。为解决这一挑战，我们提出了Meta-Team，一个基于协作式自我进化的经验驱动MAS进化框架。Meta-Team保留每个智能体的执行上下文，并协调任务后通信，使智能体能够交换用于进化的分布式证据。基于这一设计，Meta-Team进行多尺度的自我进化。

    arXiv:2605.29790v2 Announce Type: replace-cross  Abstract: LLM-based multi-agent systems (MAS) have emerged as an effective paradigm for complex and long-horizon tasks. However, in real-world tasks, MAS often exhibit various failures during execution and such failures are difficult to eliminate during design. This motivates experience-driven MAS evolution, where a system improves based on its own execution experience. Yet such evolution is challenging because MAS experience is prolonged and intricate, interleaving multiple agents' execution chains and communication messages, which makes it difficult to identify what should be improved. To address this challenge, we propose Meta-Team, an experience-driven MAS evolution framework based on collaborative self-evolution. Meta-Team preserves the execution context of each agent and coordinates post-task communication, enabling agents to exchange distributed evidence for evolution. Building on this design, Meta-Team conducts multi-scale self-e
    
[^260]: 从上下文蒸馏到潜在记忆管理：选择与激活蒸馏后的记忆

    From Context Distillation to Latent Memory Management: Selecting and Activating Distilled Memories

    [https://arxiv.org/abs/2605.28889](https://arxiv.org/abs/2605.28889)

    该论文将上下文蒸馏扩展为潜在记忆管理框架，通过缓存兼容的LoRA适配器存储文档记忆，结合外部检索、内部路由与Self-Gating机制来选择并激活记忆，在多数据集上持续优于top-1检索。

    

    上下文蒸馏将文档内化到模型参数中，使得在提示中无需包含原文即可回答相关问题。先前的工作主要关注将单个文档写入记忆，而部署一组记忆则引入了两个决策：选择哪条记忆，以及是否激活它。我们将这一问题形式化为潜在记忆管理，并提出了缓存兼容的上下文蒸馏方法，该方法将文档存储为独立的LoRA适配器，这些适配器运行在来自冻结基础模型的共享查询前缀KV缓存上。在无需重新计算查询前缀的情况下，外部检索构成候选集，内部路由选择其中一个候选，而Self-Gating（自门控）机制则决定是激活该记忆还是回退到基础模型。在NarrativeQA、SQuAD和LongBench数据集上的实验表明，路由机制持续优于top-1检索，Self-Gating在支持文档特定问答的同时基本保持了与上下文无关的准确性，且相同的选择机制…

    arXiv:2605.28889v2 Announce Type: replace-cross  Abstract: Context distillation internalizes documents into model parameters so queries can be answered without prompting with the text. While prior work focuses on writing a single document into memory, deploying a collection of memories introduces two decisions: which memory to select and whether to activate it. We formulate this as latent memory management and introduce cache-compatible context distillation, which stores documents as independent LoRA adapters operating on a shared query-prefix KV cache from the frozen base model. Without recomputing the query prefix, external retrieval forms a candidate set, internal routing selects one candidate, and Self-Gating decides whether to activate it or fall back to the base model. Across NarrativeQA, SQuAD, and LongBench, routing consistently outperforms top-1 retrieval, Self-Gating largely preserves context-agnostic accuracy alongside document-specific QA, and the same selection mechanism i
    
[^261]: 智能体身份特征会改变对人的分配决策：与某位候选人共享的一个细节可以超越才能本身

    Agent Personas Shift Allocation Decisions About People: A Detail Shared with One Candidate Can Outweigh Merit

    [https://arxiv.org/abs/2605.28114](https://arxiv.org/abs/2605.28114)

    研究发现 AI 智能体（智能体身份特征）会因开发者文本中的项目或机构信息与某位候选人履历细节相同而偏袒该候选人，即便其资历较弱，而明确指示仅依据才能评估可大幅消除这种偏见。

    

    AI 智能体越来越多地被用于做出决策，甚至包括对人的决策，例如选择面试谁。人们期望它们依据才能做出选择。然而，智能体也会阅读其开发者编写的文本，这些文本可以提及它所服务的项目或办公室名称，而某位候选人的履历中也可能带有相同的细节。如果智能体因此偏袒该候选人，更有资格的人可能会因为一个项目代号而失去面试机会。我们用 64 个开源语言模型对此进行了测试，这些模型在两位候选人之间做出选择，其中一位与智能体共享某个细节。首先，当两位候选人资历相当时，61 个模型偏袒了共享细节的候选人。在我们的八个主要模型中，共享细节还使资历较弱的候选人被选中的比例从 13.9% 提升到 33.7%。其次，模型响应的是细节的含义，而不仅仅是重复出现的词。第三，指示模型仅依据才能做出选择并告知该细节无关紧要，可以阻止大部分这种效应。因此，对 AI 智能体的审计应当测试这一现象。

    arXiv:2605.28114v4 Announce Type: replace  Abstract: AI agents are increasingly used to make decisions, even about people, such as whom to interview. They are expected to choose on merit. However, an agent also reads text written by its developer, which can name the project or office it works for, and one candidate's record can carry the same detail. If the agent favors that candidate, a better qualified person can lose an interview over a project code. We tested this with 64 open language models, which chose between two candidates, one sharing a detail with the agent. First, 61 models favored that candidate when both were equally qualified. In our eight main models, sharing a detail also raised the selection of a less qualified candidate from 13.9% to 33.7%. Second, the models responded to what the detail means, not only to the repeated word. Third, telling them to use merit alone and that the detail is irrelevant prevented most of the effect. Hence, audits of AI agents should test th
    
[^262]: VCap：面向弱到强视觉描述的超几何分布奖励

    VCap: Hypergeometric Rewards for Weak-to-Strong Visual Captioning

    [https://arxiv.org/abs/2605.28023](https://arxiv.org/abs/2605.28023)

    VCap提出“证人-裁决者”奖励机制，将参考描述与视觉信号配对，通过基于视觉信号的事实一致性验证提供超几何分布级精度的奖励信号，从而在弱到强视觉描述任务中有效减少遗漏与幻觉。

    

    视觉描述任务要求模型在忠实捕捉视觉内容的同时，尽量减少遗漏与幻觉。作为当前描述任务的主流范式，多模态大语言模型（MLLM）已通过规模扩展和高质量数据取得了强劲性能。近来，强化学习已成为推动MLLM迈向更高精度和更广覆盖的关键途径，然而现有面向描述任务的奖励设计无法为事实核查提供细粒度且可靠的信号，限制了其有效性。为解决这一问题，我们提出VCap，一种“证人-裁决者”奖励机制，将参考描述（证人）与视觉信号（裁决者）配对。通过基于视觉信号显式验证参考描述与策略生成描述之间的事实一致性，VCap为描述质量验证提供了具有超几何分布级精度的奖励信号。这一设计使得即使在不完（善的条件下）也能实现有效学习。

    arXiv:2605.28023v2 Announce Type: replace-cross  Abstract: Visual captioning requires models to capture visual content faithfully while minimizing both omission and hallucination. As the dominant paradigm for captioning, MLLMs have achieved strong performance through scaling and high-quality data. Recently, RL has emerged as a key route to driving MLLMs toward higher precision and broader coverage, however, existing reward designs for captioning fail to provide fine-grained and reliable signals for factual verification, limiting their effectiveness. To address this, we propose VCap, a Witness-Adjudicator reward that pairs the reference caption (a witness) with the visual signal (an adjudicator). By explicitly verifying factual consistency between the reference and policy-generated captions grounded in the visual signal, VCap delivers a reward signal with hypergeometric-distribution-level precision for caption quality verification. This design enables effective learning even from imperf
    
[^263]: GAC：面向混合SFT-RL后训练的噪声感知自适应混合方法

    GAC: Noise-Aware Adaptive Mixing for Hybrid SFT-RL Post-Training

    [https://arxiv.org/abs/2605.26184](https://arxiv.org/abs/2605.26184)

    提出噪声感知自适应控制器GAC，通过最小化混合随机梯度MSE上界推导出闭式混合权重，动态平衡SFT与RL信号的梯度噪声和分歧，在多项基准上超越固定混合策略并将KL漂移降低28%。

    

    结合监督微调（SFT）与强化学习（RL）的混合后训练是对齐大语言模型的标准范式，然而当两种信号的相对噪声发生演变时，固定的混合调度策略无法自适应调整。我们通过最小化混合随机梯度的MSE上界，推导出噪声感知的混合权重 mu*，得到一个平衡梯度噪声方差与SFT-RL分歧的闭式解。在CHORD逐词元重加权的基础上，实用的引导自适应控制器（GAC）在该估计器周围引入了EMA平滑、调度先验和封顶更新，且所有统计量均可从现有训练张量在线估计。仅噪声感知控制器本身在AMC上就比最佳基于规则的控制器高出3.0个百分点；完整系统在数学、代码、科学和逻辑基准上比HPT高出3.8个百分点，同时将KL漂移面积降低了28%。

    arXiv:2605.26184v2 Announce Type: replace-cross  Abstract: Hybrid post-training combining supervised fine-tuning (SFT) and reinforcement learning (RL) is the standard paradigm for aligning large language models, yet fixed mixing schedules cannot adapt when the relative noise of the two signals evolves. We derive a noise-aware mixing weight mu* by minimizing an MSE upper bound on the mixed stochastic gradient, yielding a closed-form that balances gradient noise variance and SFT-RL disagreement. Building on the token-wise reweighting of CHORD, the practical Guided Adaptive Controller (GAC) adds EMA smoothing, a schedule prior, and capped updates around this estimator, with all statistics estimated online from existing training tensors. The noise-aware controller alone outperforms the best rule-based controller by +3.0 percentage points on AMC; the full system reaches +3.8 points over HPT across math, code, science, and logic benchmarks, while reducing KL-drift area by 28% and large absol
    
[^264]: Transformer 在数独任务中线性表示基于约束的世界模型

    Transformers Linearly Represent Constraint-based World Models in Sudoku

    [https://arxiv.org/abs/2605.18847](https://arxiv.org/abs/2605.18847)

    该研究通过机制分析发现，在数独求解轨迹上训练的 Transformer 并非逐格表示棋盘，而是线性地围绕行、列、宫等约束子结构组织内部世界模型，并识别出专门检测“裸单格”的神经元电路。

    

    在序列推理轨迹上训练的 Transformer 是否会构建底层任务的内部模型？如果是，这些内部表示的结构是否会反映该领域本身的结构？我们在数独求解轨迹上训练了一个 8 层 Transformer，并对其内部计算进行了机制分析。我们发现了一个线性表示的“子结构世界模型”：它并不像人类分析者预期的那样逐格表示棋盘状态，而是围绕数独约束所作用的行、列和宫来组织信息。我们观察到中间层的注意力头围绕数独的子结构进行组织，抑制棋盘中已存在数字的放置 logits，并促进尚未出现数字的放置 logits。我们识别出了一个“裸单格”电路：最终 MLP 层中一小组专用神经元，其中每个神经元能够独立检测某个特定单元格何时只剩下一个可能的数字，并可靠地促进

    arXiv:2605.18847v2 Announce Type: replace-cross  Abstract: Do transformers, when trained on sequential reasoning traces, build internal models of the underlying task? And if so, does the structure of those internal representations mirror the structure of the domain? We train an 8-layer transformer on Sudoku solving traces and perform a mechanistic analysis of its internal computation. We find a linearly represented substructure world model: it does not represent the board state cell by cell, as a human analyst would expect, but organizes information around the rows, columns, and boxes that Sudoku's constraints act on. We see that mid-layer attention heads organize around Sudoku's substructures, suppressing placement logits for digits already present and promoting those for absent digits. We identify a naked-single circuit: a small set of dedicated neurons in the final MLP layer, each individually detecting when exactly one digit remains possible for a specific cell, and reliably promot
    
[^265]: 面向多域动态图基础模型的解耦与散度条件化提示

    Decoupled and Divergence-Conditioned Prompt for Multi-domain Dynamic Graph Foundation Models

    [https://arxiv.org/abs/2605.13540](https://arxiv.org/abs/2605.13540)

    本文提出DyGFM，首个基于解耦与散度条件化提示的多域动态图基础模型，通过语义-时间解耦的双分支预训练策略解决多域动态图预训练中的负知识迁移问题。

    

    动态图在现实世界系统中无处不在，构建可泛化的动态图基础模型已成为图学习领域的前沿方向。然而，来自不同领域的动态图对统一建模提出了根本性挑战，因为它们的语义和时间模式本质上是不一致的，这使得多域预训练变得困难。因此，广泛使用的“先预训练后微调”范式常常遭受严重的负知识迁移。据我们所知，目前尚不存在多域动态图基础模型。在这项工作中，我们提出了DyGFM，一个基于解耦与散度条件化提示的多域动态图基础模型。为了将可迁移的语义与领域特定的动态模式解耦，我们引入了一种具有语义-时间解耦的双分支预训练策略。为了缓解领域适应过程中的负迁移，我们进一步开发了一种跨

    arXiv:2605.13540v2 Announce Type: replace-cross  Abstract: Dynamic graphs are ubiquitous in real-world systems, and building generalizable dynamic Graph Foundation Models has become a frontier in graph learning. However, dynamic graphs from different domains pose fundamental challenges to unified modeling, as their semantic and temporal patterns are inherently inconsistent, making the multi-domain pre-training difficult. Consequently, the widely used "pretrain-then-finetune" paradigm often suffers from severe negative knowledge transfer. To the best of our knowledge, there exists no multi-domain dynamic GFM. In this work, we propose DyGFM, a Dynamic Graph Foundation Model over multiple domains based on decoupled and divergence-conditioned prompting. To disentangle transferable semantics from the domain-specific dynamics, we introduce a dual-branch pre-training strategy with semantic-temporal decoupling. To alleviate negative transfer during domain adaptation, we further develop a cross
    
[^266]: 维持AI安全：控制论的外部不可能性、内在必然性与结构性要求

    Sustaining AI safety: Control-theoretic external impossibility, intrinsic necessity, and structural requirements

    [https://arxiv.org/abs/2605.12963](https://arxiv.org/abs/2605.12963)

    该论文运用控制理论证明了外部不可能性结果——任何外部强制执行的策略都无法在保持所需AI功能的前提下长期维持AI安全，因此可行的安全维持策略必须具有内在性，并据此提出了四个结构性要求。

    

    随着AI系统能力的不断提升，安全策略的评估不仅应看其在多大程度上降低了当前风险，还应看其能否长期维持安全。本文运用控制理论来考察外部强制执行的安全维持策略的局限性以及可行替代方案所需满足的条件。论文建立了两个主要结果。第一，在明确假设下，论文证明了一类广泛的外部不可能性结果：任何外部强制执行的策略都无法在保持所需AI功能的同时维持AI安全。这种失败在该类策略中是结构性的，而非取决于任何某个特定策略。第二，在所述前提下，任何可行的安全维持策略必须是内在的，即维持安全不能依赖于持续的外部控制。基于这一结果，论文提出了可行策略的四个结构性要求：独立于持续的外部强制执行……

    arXiv:2605.12963v2 Announce Type: replace  Abstract: As AI systems become increasingly capable, safety strategies must be evaluated not only by how much they reduce present risk, but by whether they can sustain safety over time. This paper uses control theory to examine the limits of externally enforced safety-sustaining strategies and the requirements for viable alternatives. It establishes two main results. First, under explicit assumptions, it proves a class-wide external impossibility result: no externally enforced strategy can sustain AI safety while preserving required AI functionality. This failure is structural across that class rather than contingent on any particular strategy. Second, under the stated premises, any viable safety-sustaining strategy must be intrinsic, meaning that sustaining safety cannot require continued external control. Building on this result, the paper identifies four structural requirements for viable strategies: independence from continued external enf
    
[^267]: 在线策略蒸馏的多面性：陷阱、机制与修复方案

    The Many Faces of On-Policy Distillation: Pitfalls, Mechanisms, and Fixes

    [https://arxiv.org/abs/2605.11182](https://arxiv.org/abs/2605.11182)

    本文通过全面的实证研究系统揭示了在线策略蒸馏（OPD）与在线策略自蒸馏（OPSD）在什么条件下有效或失效及其背后的失败机制（如测试时缺乏实例特定的特权信息），并提出了相应的修复方案。

    

    在线策略蒸馏（OPD）和在线策略自蒸馏（OPSD）已成为大语言模型后训练中颇具前景的方法，它们能够在从模型自身策略采样的轨迹上提供密集的token级监督。然而，关于其有效性的现有研究结果仍然好坏参半：虽然OP(S)D在系统提示和知识内化方面显示出潜力，但近期研究也报告了不稳定性和性能退化问题。在这项工作中，我们对OPD和OPSD何时有效、何时失败以及背后的原因进行了全面的实证研究。我们发现，在数学推理任务上，OPD对教师模型的选择和损失函数的构造形式高度敏感，而OPSD在我们测试的设置中失败了，原因在于测试时缺乏实例特定的特权信息（PI）。相比之下，当PI代表共享的潜在规则（例如系统提示或对齐偏好）时，OPSD则是有效的。我们识别出三种失败机制：(1) 分布失配……

    arXiv:2605.11182v3 Announce Type: replace  Abstract: On-policy distillation (OPD) and on-policy self-distillation (OPSD) have emerged as promising post-training methods for large language models, offering dense token-level supervision on trajectories sampled from the model's own policy. However, existing results on their effectiveness remain mixed: while OP(S)D has shown promise in system prompt and knowledge internalization, recent studies also report instability and degradation. In this work, we present a comprehensive empirical study of when OPD and OPSD work, when they fail, and why. We find that OPD on mathematical reasoning is highly sensitive to teacher choice and loss formulation, whereas OPSD fails in our tested settings due to test-time absence of instance-specific privileged information (PI). In contrast, OPSD is effective when PI represents a shared latent rule, such as a system prompt or alignment preference. We identify three failure mechanisms: (1) distribution mismatch 
    
[^268]: MemReread：通过记忆引导的重读增强智能体长上下文推理

    MemReread: Enhancing Agentic Long-Context Reasoning via Memory-Guided Rereading

    [https://arxiv.org/abs/2605.10268](https://arxiv.org/abs/2605.10268)

    MemReread通过在最终记忆不充分时触发问题分解与针对性重读，恢复流式阅读中被过早丢弃的间接证据，从而在不依赖中间检索的情况下增强智能体的长上下文非线性推理能力，并结合强化学习提升长度外推能力和重读次数的自适应决策。

    

    长上下文推理任务推动了智能体记忆方法的发展，这类方法按顺序处理文档块并维护一个动态更新的记忆，从而避免了标准注意力机制的二次方复杂度。现有方法通常依赖检索来恢复记忆覆盖过程中被丢弃的信息，但在记忆形成过程中仍然容易丢失证据，并且容易受到无效查询的干扰。为了克服这些局限性，我们提出了MemReread。该方法建立在流式阅读之上，规避了中间检索，当最终记忆不足以回答问题时，会触发问题分解和针对性重读。通过恢复可能被过早丢弃的间接证据，MemReread在保持文档理解逻辑流程的同时实现了非线性推理。我们进一步引入了一个强化学习框架，该框架提升了长度外推能力，并能自适应地确定重读的次数。

    arXiv:2605.10268v2 Announce Type: replace-cross  Abstract: Long-context reasoning tasks have motivated agent-memory approaches that process document chunks sequentially while maintaining a dynamically updated memory, avoiding the quadratic complexity of standard attention. Existing methods often rely on retrieval to recover information discarded during memory overwriting, but remain vulnerable to evidence loss during memory formation and interference from invalid queries. To overcome these limitations, we propose MemReread. Built upon streaming reading, it circumvents intermediate retrieval, triggering question decomposition and targeted rereading when the final memory is insufficient. By recovering indirect evidence that may have been prematurely discarded, MemReread enables non-linear reasoning while preserving the logical flow of document comprehension. We further introduce a reinforcement learning framework that improves length extrapolation and adaptively determines the number of 
    
[^269]: Ambig-DS：编程智能体如何处理数据科学中的评估模糊性

    Ambig-DS: How Coding Agents Handle Evaluation Ambiguity in Data Science

    [https://arxiv.org/abs/2605.09698](https://arxiv.org/abs/2605.09698)

    该论文提出Ambig-DS基准，揭示大语言模型编程智能体在数据科学评估规则模糊时会擅自替用户做出决定且极少承认这一假设，而明确评估规则可促使智能体调整方案并提升部分智能体的预测表现。

    

    随着用户越来越多地将数据科学工作流程委托给大语言模型智能体，他们可能也在无意中把“什么才算成功”这一决策权一并委托了出去。即使指定了评估指标，关于如何应用该指标的选择仍可能悬而未决，而不同的选择会偏好不同的解决方案。我们提出了Ambig-DS，一个包含50个任务的基准，这些任务源自42个Kaggle竞赛中参与者提出的评估问题。每个任务包含一个模糊版本和两个解析版本，解析版本的评估规则会改变哪个真实输出更受青睐。在四个大语言模型智能体的实验中，我们发现智能体会根据指定的评估规则调整其解决方案，并且明确指定规则能改善其中两个智能体的预测表现。然而，当这一选择悬而未决时，智能体通常会擅自替用户做出决定，且不将其作为一种假设加以说明：在600次模糊任务执行中，有277次陈述了所采用的规则，但仅有40次承认这是一种假设，只有2次向用户询问澄清。

    arXiv:2605.09698v2 Announce Type: replace  Abstract: As users increasingly delegate data-science workflows to LLM agents, they may also inadvertently delegate the decision of what counts as success. Even when an evaluation metric is specified, choices about how it is applied can remain unresolved and favor different solutions. We introduce Ambig-DS, a benchmark of 50 tasks grounded in evaluation questions that participants raised in 42 Kaggle competitions. Each task pairs an Ambiguous version with two resolved versions whose evaluation rules change which realistic output is preferred. Across four LLM agents, we find that agents adapt their solutions to specified evaluation rules, and specifying the rule improves predictions for two of the four. When the choice is left unresolved, however, agents routinely make it on the user's behalf without acknowledging it as an assumption: of 600 Ambiguous executions, 277 state the adopted rule, but only 40 acknowledge an assumption and two ask for 
    
[^270]: 零样本文本转语音中度量诱导离散流匹配的动力学最优调度与矩校正

    Kinetic-Optimal Scheduling with Moment Correction for Metric-Induced Discrete Flow Matching in Zero-Shot Text-to-Speech

    [https://arxiv.org/abs/2605.09386](https://arxiv.org/abs/2605.09386)

    该论文提出GibbsTTS方法，通过动力学最优调度器和有限步矩校正，解决了度量诱导离散流匹配中启发式调度器需超参搜索和有限步进展失配两大问题，在零样本文本转语音任务上实现了最佳的自然度表现。

    

    度量诱导离散流匹配（MI-DFM）利用令牌-潜变量几何进行离散生成，但其实际应用受到两个问题的限制：需要超参数搜索的启发式调度器，以及其一阶连续时间马尔可夫链（CTMC）求解器导致的有限步进展失配。我们对这两个问题都进行了处理。首先，我们为给定的标量参数化概率路径推导出一个动力学最优调度器，并将其在MI-DFM中实例化为一种免训练的数值调度方案，该方案以近似恒定的Fisher-Rao速度遍历概率路径。其次，我们引入了一种有限步矩校正方法，在保持CTMC跳跃目标分布的同时调整跳跃概率。我们在基于编解码器的零样本文本转语音（TTS）任务上验证了所得到的方法GibbsTTS。在统一架构和大规模数据集的受控对比实验中，GibbsTTS取得了最佳的目标自然度指标，并在主观评价中更受青睐。

    arXiv:2605.09386v2 Announce Type: replace-cross  Abstract: Metric-induced discrete flow matching (MI-DFM) exploits token-latent geometry for discrete generation, but its practical use is limited by two issues: heuristic schedulers requiring hyperparameter search, and finite-step progress mismatch from its first-order continuous-time Markov chain (CTMC) solver. We address both issues. First, we derive a kinetic-optimal scheduler for prescribed scalar-parameterized probability paths, and instantiate it for MI-DFM as a training-free numerical schedule that traverses the path at approximately constant Fisher-Rao speed. Second, we introduce a finite-step moment correction that adjusts the jump probability while preserving the CTMC jump destination distribution. We validate the resulting method, GibbsTTS, on codec-based zero-shot text-to-speech (TTS). Under controlled comparisons with a unified architecture and large-scale dataset, GibbsTTS achieves the best objective naturalness and is pref
    
[^271]: 小语言模型智能体的逐步在线策略蒸馏方法

    SOD: Step-wise On-policy Distillation for Small Language Model Agents

    [https://arxiv.org/abs/2605.07725](https://arxiv.org/abs/2605.07725)

    提出SOD框架，通过逐步自适应调整蒸馏强度，解决了小语言模型在工具集成推理中因错误级联导致在线策略蒸馏失效的问题。

    

    arXiv:2605.07725v3 公告类型：交叉替换 摘要：工具集成推理（TIR）由于长时程工具交互中的不稳定性和有限的模型容量，难以扩展到小语言模型。尽管像组相对策略优化这样的强化学习方法仅提供稀疏的结果级奖励。最近，在线策略蒸馏（OPD）通过从教师模型在学生生成轨迹上提供密集的令牌级监督而受到欢迎。然而，我们的实验表明，将OPD应用于TIR会导致一个关键的失败模式：错误的工具调用往往会在后续推理步骤中级联，逐步放大学生与教师之间的分歧，并使教师的令牌级监督越来越不可靠。为解决这一问题，我们提出了SOD，一种用于小语言模型智能体的逐步在线策略蒸馏框架，该框架基于步骤级分歧自适应地重新加权每个步骤的蒸馏强度。

    arXiv:2605.07725v3 Announce Type: replace-cross  Abstract: Tool-integrated reasoning (TIR) is difficult to scale to small language models due to instability in long-horizon tool interactions and limited model capacity. While reinforcement learning methods like group relative policy optimization provide only sparse outcome-level rewards. Recently, on-policy distillation (OPD) has gained popularity by supplying dense token-level supervision from a teacher on student-generated trajectories. However, our experiments indicate that applying OPD to TIR leads to a critical failure mode: erroneous tool calls tend to cascade across subsequent reasoning steps, progressively amplifying student-teacher divergence and rendering the teacher's token-level supervision increasingly unreliable. To address this, we propose SOD, a step-wise on-policy distillation framework for small language model agents, which adaptively reweights distillation strength at each step based on step-level divergence. Therefor
    
[^272]: RRCM：面向大语言模型推荐的排序驱动协同记忆与元记忆检索框架

    RRCM: Ranking-Driven Retrieval over Collaborative and Meta Memories for LLM Recommendation

    [https://arxiv.org/abs/2605.07129](https://arxiv.org/abs/2605.07129)

    该论文提出RRCM框架，通过排序驱动的检索与推理机制，自适应地从协同记忆和元记忆中为大语言模型推荐构建决策相关的上下文，解决固定上下文构建策略的局限与上下文窗口过载导致的细粒度证据丢失问题。

    

    大语言模型已成为推荐系统的一种有前景的新范式，具备强大的语义理解与自然语言推理能力。尽管近期取得了进展，基于大语言模型的推荐系统在从异构证据中构建决策相关上下文时仍面临两大挑战。其一，现有方法往往依赖固定的上下文构建策略：协同行为证据和物品侧元数据通常通过预定义提示词、静态检索流水线或手工设计的注入机制来融入，难以确定哪些信息对每个具体实例真正有益。其二，丰富的元数据和交互历史容易使上下文窗口不堪重负，而激进的压缩或过滤又可能丢弃对排序至关重要的细粒度证据。为应对这些挑战，我们提出了RRCM，一个在协同记忆与元记忆之上构建的、由排序驱动的检索与推理框架。

    arXiv:2605.07129v3 Announce Type: replace-cross  Abstract: Large language models (LLMs) have emerged as a promising paradigm for recommender systems, offering strong semantic understanding and natural-language reasoning. Despite recent progress, LLM-based recommenders still face two challenges in constructing decision-relevant contexts from heterogeneous evidence. First, existing methods often rely on fixed context construction strategies: collaborative behavioral evidence and item-side metadata are typically incorporated through predefined prompts, static retrieval pipelines, or hand-crafted injection mechanisms, making it difficult to determine what information is truly beneficial for each instance. Second, rich metadata and interaction histories can easily overwhelm the context window, while aggressive compression or filtering may discard fine-grained evidence critical for ranking. To address these challenges, we propose RRCM, a ranking-driven retrieval-and-reasoning framework over 
    
[^273]: X-Voice：通过零样本跨语言语音克隆让每个人都能说30种语言

    X-Voice: Enabling Everyone to Speak 30 Languages via Zero-Shot Cross-Lingual Voice Cloning

    [https://arxiv.org/abs/2605.05611](https://arxiv.org/abs/2605.05611)

    X-Voice是一个0.4B参数的多语言零样本语音克隆模型，通过基于IPA统一表示和两阶段训练范式摆脱了对提示文本的依赖，能够克隆任意声音并支持30种语言的跨语言说话。

    

    本文提出了X-Voice，一个0.4B参数的多语言零样本语音克隆模型，能够克隆任意声音并让每个人都能说30种语言。X-Voice在42万小时的多语言语料库上训练，采用国际音标（IPA）作为统一表示。为了消除对提示文本的依赖，同时避免强制对齐等复杂预处理，我们设计了一种两阶段训练范式。在第一阶段，我们通过标准的条件流匹配训练建立X-Voice_s1，并利用它合成1万小时说话人一致的语音片段作为音频提示。在第二阶段，我们在这些音频对上进行微调并屏蔽提示文本，从而得到X-Voice_s2，实现了无需音频提示转录文本的零样本语音克隆。在架构方面，我们扩展了F5-TTS，实现了语言标识符的双层级注入以及无分类器引导的解耦与调度。

    arXiv:2605.05611v3 Announce Type: replace-cross  Abstract: In this paper, we present X-Voice, a 0.4B multilingual zero-shot voice cloning model that clones arbitrary voices and enables everyone to speak 30 languages. X-Voice is trained on a 420K-hour multilingual corpus using the International Phonetic Alphabet (IPA) as a unified representation. To eliminate the reliance on prompt text without complex preprocessing like forced alignment, we design a two-stage training paradigm. In Stage 1, we establish X-Voice$_{\text{s1}}$ through standard conditional flow-matching training and use it to synthesize 10K hours of speaker-consistent segments as audio prompts. In Stage 2, we fine-tune on these audio pairs with prompt text masked to derive X-Voice$_{\text{s2}}$, which enables zero-shot voice cloning without requiring transcripts of audio prompts. Architecturally, we extend F5-TTS by implementing a dual-level injection of language identifiers and decoupling and scheduling of Classifier-Free
    
[^274]: 在固定预算下最大化Rollout信息量：工具使用智能体强化学习中树搜索的次模视角

    Maximizing Rollout Informativeness under a Fixed Budget: A Submodular View of Tree Search for Tool-Use Agentic Reinforcement Learning

    [https://arxiv.org/abs/2605.05262](https://arxiv.org/abs/2605.05262)

    该论文将固定预算下的rollout信息量最大化形式化为次模优化问题，并提出基于不确定性感知上置信界（UUCB）的InfoTree树搜索框架，以提升工具使用智能体强化学习在有限预算下的训练效率。

    

    我们将固定预算下的Rollout信息量（RIFB）形式化为一个工具使用rollout集合能够注入到群体相对策略优化（GRPO）中的期望非消失策略梯度质量，并证明任何与预算无关的独立采样器都会遭受崩溃率问题，在整个有限预算区间（B·min(p,1-p)≪1）内于困难提示上保持较高水平。受这一有限预算瓶颈的启发，我们将树扩展对比最大化（覆盖发散的内部子树）形式化为一个具有(1-1/e)贪婪保证的单调次模最大化问题，并构建了不确定性感知上置信界（UUCB）作为受次模启发的经验选择器，它结合了价值利用、访问次数探索、深度归一化的动作词元熵以及成本/深度惩罚。在此基础上，我们提出了InfoTree，这是一个训练时树搜索框架，将UUCB与可学习的组件相结合（摘要在此处截断）。

    arXiv:2605.05262v2 Announce Type: replace-cross  Abstract: We formalize Rollout Informativeness under a Fixed Budget (RIFB) as the expected non-vanishing policy-gradient mass that a tool-use rollout set can inject into Group Relative Policy Optimization (GRPO), and we prove that any budget-agnostic independent sampler suffers a collapse rate that remains high on hard prompts throughout the finite-budget regime ($B\min(p,1-p)\ll 1$). Motivated by this finite-budget bottleneck, we formulate tree-expansion contrast maximization (covering divergent internal subtrees) as a monotone submodular maximization problem with a $(1-1/e)$ greedy guarantee, and construct the Uncertainty-aware Upper Confidence Bound (UUCB) as a submodular-motivated empirical selector combining value exploitation, visit-count exploration, depth-normalized action-token entropy, and cost/depth penalties. Building on this foundation, we present InfoTree, a training-time tree-search framework that couples UUCB with a learn
    
[^275]: 当错误可以带来益处时：策略梯度中不完美奖励的分类

    When Errors Can Be Beneficial: A Categorization of Imperfect Rewards for Policy Gradient

    [https://arxiv.org/abs/2604.25872](https://arxiv.org/abs/2604.25872)

    该论文从理论上对策略梯度优化中的奖励误差进行分类，揭示出不完美的代理奖励不仅可能无害，甚至可以通过防止策略停滞在真实奖励平庸的输出附近而产生益处。

    

    通过强化学习训练语言模型通常依赖于不完美的代理奖励，因为能够精确定义预期行为的真实奖励很少可用。评估代理奖励质量的标准指标，如排序准确率，将错误的奖励视为严格有害的。然而，在这项工作中，我们强调并非所有偏离真实奖励的情况都是等同的。通过理论分析哪些输出在策略梯度优化过程中吸引概率，我们根据奖励误差对真实奖励增长的影响对其进行分类。该分析表明，奖励误差虽然传统上被视为有害，但也可能是无害的，甚至是有益的——它可以防止策略停滞在真实奖励平庸的输出附近。随后，我们提出了该理论的两个实际意义。首先，对于基于人类反馈的强化学习（RLHF），我们……（原文摘要到此截断）

    arXiv:2604.25872v2 Announce Type: replace-cross  Abstract: Training language models via reinforcement learning often relies on imperfect proxy rewards, since ground truth rewards that precisely define the intended behavior are rarely available. Standard metrics for assessing the quality of proxy rewards, such as ranking accuracy, treat incorrect rewards as strictly harmful. In this work, however, we highlight that not all deviations from the ground truth are equal. By theoretically analyzing which outputs attract probability during policy gradient optimization, we categorize reward errors according to their effect on the increase in ground truth reward. The analysis establishes that reward errors, though conventionally viewed as harmful, can also be benign or even beneficial by preventing the policy from stalling around outputs with mediocre ground truth reward. We then present two practical implications of our theory. First, for reinforcement learning from human feedback (RLHF), we de
    
[^276]: 拆除触发器：基于轨迹信息的注意力再平衡方法用于大语言模型后门缓解

    Defusing the Trigger: Trajectory-Informed Attention Rebalancing for LLM Backdoor Mitigation

    [https://arxiv.org/abs/2604.24162](https://arxiv.org/abs/2604.24162)

    提出TIARA，一种在冻结模型上运行的推理时后门防御方法，通过在前填充阶段检测持续锁定注意力的可疑触发词元并将其注意力权重再平衡至天然注意力汇聚点，无需干净数据和模型校准即可缓解LLM后门攻击。

    

    部署第三方开源权重的大语言模型（LLM）会使服务面临被植入后门的风险。离线修复方法需要干净的数据来修改模型，然而在不损害通用能力的前提下彻底清除后门仍然十分困难。现有的推理时防御方法虽然保持模型权重冻结，但往往会带来高昂的生成阶段开销。在聊天提示中，因果注意力通常会在上下文词元之间正常转移。而被激活的局部化触发器则倾向于使后续查询从前填充（prefill）阶段到解码阶段持续锁定在相同的提示位置上。我们提出了TIARA，这是一种推理时防御方法，可在单个冻结模型上运行，无需干净数据，也无需针对每个模型进行校准。在前填充阶段，TIARA通过比较每一层内的各注意力头，削弱那些持续受到跨查询关注的词元的注意力。它将释放出的注意力权重重新路由到序列的首词元——这是一个对输出影响最小的天然注意力汇聚点（attention sink）。由于解码阶段仍然会读取提示缓存，……

    arXiv:2604.24162v3 Announce Type: replace-cross  Abstract: Deploying third-party open-weight large language models (LLMs) exposes services to implanted backdoors. Offline repairs require clean data to alter the model, yet struggle to erase backdoors without degrading general capabilities. Existing inference-time defenses keep weights frozen, yet often add costly generation-time overhead. In chat prompts, causal attention normally shifts across context tokens. Activated localized triggers instead tend to lock successive queries onto the same prompt positions from prefill into decoding. We introduce TIARA, an inference-time defense operating on a single frozen model without clean data or per-model calibration. During prefill, TIARA compares attention heads within each layer to attenuate tokens receiving persistent cross-query focus. It routes the freed weight to the sequence-initial token, a natural attention sink with minimal output impact. Because decoding still reads the prompt cache,
    
[^277]: 定位条目与总计皆可能有误的表格中的错误

    Locating Errors in Tables Whose Entries and Totals May Both Be Wrong

    [https://arxiv.org/abs/2604.23588](https://arxiv.org/abs/2604.23588)

    该论文研究了当表格的条目与总计都可能出错时如何定位错误，给出了使表格恢复自洽的最短更正列表长度的公式与唯一性判定条件，并证明在错误位置固定、大小随机的假设下，真实的更正几乎必然是唯一的最短列表。

    

    报告通常会打印一个表格，并附有每行的总计、每列的总计以及一个总总计。当条目和总计都可能出错时，我们探讨失败的求和运算能告诉我们错误出在哪里。我们假设正确的表格能够精确相加（不含舍入），并且一次更正可以用任何实数（包括负数）替换任何印刷数字。我们寻找使表格能够正确相加的最短更正列表，给出了其长度的公式，并描述了何时只有一个最短列表。即使最短列表是唯一的，它也不一定是真实的那个，因为错误可能部分相互抵消。将行总计视为额外的一列，列总计视为额外的一行，总总计位于两者的交汇处。假设错误的位置是固定的，而错误的大小是随机的且服从一个联合概率密度。那么，以概率一，真实的更正是唯一的……（摘要在此处被截断）

    arXiv:2604.23588v2 Announce Type: replace  Abstract: Reports often print a table together with a total for every row, a total for every column and a grand total. We ask what failed sums say about where the mistakes are, when entries and totals can both be wrong. We assume that the correct table adds up exactly, without rounding, and that a correction may replace any printed number by any real number, including a negative one. We look for the shortest lists of corrections that make the table add up. We give a formula for their length and describe when there is only one shortest list. A shortest list need not be the true one, even if it is the only one, because mistakes can cancel in part. Count the row totals as a further column and the column totals as a further row, with the grand total where the two meet. Suppose that the positions of the mistakes are fixed and that their sizes are random with a joint probability density. Then, with probability one, the true corrections are the only 
    
[^278]: 拥有相同早期随机游走返回概率的节点

    Nodes That Share Their Early Random-Walk Return Probabilities

    [https://arxiv.org/abs/2604.17324](https://arxiv.org/abs/2604.17324)

    该论文证明了在有限连通无向网络中，若两个节点（甚至可分属不同网络）的早期随机游走返回概率列表在不超过两网络节点总数减二（二部图情形下为减三或减四）的步数内一致，则二者在所有时刻的返回概率完全相同，且更短列表下二者的差异在步数与列表长度平方成正比的范围内可控制在任意给定容差之内。

    

    arXiv:2604.17324v3 公告类型： replace-cross 摘要：网络中的一个节点可以用如下概率来刻画：从该节点出发的随机游走经过一步、两步……直至某个上限步数后返回出发点的概率。我们追问，拥有完全相同概率列表的两个节点之间有什么共同之处。每个网络都是有限的、连通的、无向的，至少有两个节点，且不含自环或重复边；每一步都均匀随机地走向一个邻居；这两个节点可以位于不同的网络中。如果它们的列表在直到两网络节点总数之和减二的步数范围内都一致，那么它们的返回概率在之后的所有时刻都完全相同。如果两个网络都不含奇圈（即都是二部图），当节点总数之和为偶数时，只需在直到总数减四步的范围内一致即可；当该总数为奇数时，在直到总数减三步的范围内一致即可。对于更短的公共列表，返回概率的绝对差值在不超过与列表长度平方成正比的步数范围内，可以保持在任意给定的容差之内。

    arXiv:2604.17324v3 Announce Type: replace-cross  Abstract: A node in a network can be described by the probabilities that a random walk started there is back after one step, after two steps, and so on up to some limit. We ask what two nodes with exactly the same list have in common. Each network is finite, connected and undirected, has at least two nodes, and has no loops or repeated edges. Every step goes to a neighbor chosen uniformly at random. The two nodes may lie in different networks. If their lists agree up to two steps fewer than the combined number of nodes of both networks, their return probabilities agree at all later times. If neither network has an odd cycle, agreement up to four steps fewer than the combined number of nodes is enough when this number is even, and up to three steps fewer when it is odd. For a shorter common list, the absolute difference of the return probabilities stays within any given tolerance up to a step proportional to the square of the list length,
    
[^279]: 面向语言模型推理的同伴预测自训练

    Peer-Predictive Self-Training for Language Model Reasoning

    [https://arxiv.org/abs/2604.13356](https://arxiv.org/abs/2604.13356)

    该论文提出了一种无标签的同伴预测自训练框架（PST），让多个语言模型以跨模型聚合答案作为内部参考信号，并利用逐点互信息来调节自训练更新幅度，从而在数学推理任务上实现无需外部监督的协同自我改进。

    

    在缺乏外部监督的情况下，实现语言模型的持续自我改进仍然是一个悬而未决的挑战。我们提出了同伴预测自训练，这是一种无标签微调框架，多个语言模型通过将跨模型的聚合响应作为内部训练信号来协同改进。给定一个提示，各模型依次生成响应；最终的聚合答案在实践中通常比单个响应更可靠，可作为学习的内部参考。我们使用逐点互信息（PMI）来衡量每个中间响应对聚合结果的信息含量，并利用该信号来调节自训练更新的幅度：与聚合结果已经一致的响应获得较小的更新，而信息量较少或与聚合结果不一致的响应则获得较大的更新。在包括 SimulEq、MATH-500-Numeric 和 MultiArith 在内的数学推理基准上，PST 提升……

    arXiv:2604.13356v4 Announce Type: replace-cross  Abstract: Mechanisms for continued self-improvement of language models without external supervision remain an open challenge. We propose Peer-Predictive Self-Training (PST), a label-free fine-tuning framework in which multiple language models improve collaboratively by using a cross-model aggregate response as an internal training signal. Given a prompt, models generate responses sequentially; the final aggregated answer, which is often more reliable than individual responses in practice, serves as an internal reference for learning. We measure how informative each intermediate response is about the aggregate using pointwise mutual information (PMI), and use this signal to scale self-training updates: responses already aligned with the aggregate receive smaller updates, while less informative or misaligned responses receive larger ones. On mathematical reasoning benchmarks, including SimulEq, MATH-500-Numeric, and MultiArith, PST improve
    
[^280]: 面向前列腺MRI病灶分割的学习式模态门控：卷积网络与状态空间网络中的五折组分成对对比与门控行为分析

    Learned Modality Gating for Prostate MRI Lesion Segmentation: Five-Fold Component Contrasts and Gate Behavior in Convolutional and State-Space Networks

    [https://arxiv.org/abs/2604.10702](https://arxiv.org/abs/2604.10702)

    本研究通过500个模型的严格控制因子实验证明，学习式模态门控并不能改善前列腺多序列MRI的病灶分割性能——其效果反而低于简单的拼接融合，且所谓输入自适应的门控权重在不同病例间几乎没有变化。

    

    学习式模态门控能否改善多序列前列腺MRI分割，以及能否针对每个病例自适应调整权重，很少有研究在匹配对照条件下进行检验。在1499例重采样到统一网格的PI-CAI双参数MRI研究上，我们训练了一个嵌套的五折因子实验设计，交叉了四种融合层级（无门控、固定等权重、学习到的常数权重、学习到的输入相关门控），并结合深监督与模态丢弃机制，共训练了360个卷积模型和140个Mamba模型。在留出折的无标签全体积评估中，卷积网络里学习式门控和固定等权重的得分均低于直接拼接融合（学习门控−无门控：−0.032，95% CI −0.044至−0.021；均匀权重−无门控：−0.041），而输入相关门控与常数权重之间未见明显差异（+0.003，−0.002至+0.008），且其入口权重在不同病例之间几乎没有变化。在Mamba网络中，20个门控对比里有19个未显示出明显差异。在标签……（原文摘要至此截断）

    arXiv:2604.10702v5 Announce Type: replace-cross  Abstract: Whether learned modality gating improves multi-sequence prostate MRI segmentation, and adapts weights to each case, is rarely tested against matched controls. On 1499 PI-CAI biparametric MRI studies resampled to a common grid, we trained a nested five-fold factorial crossing four fusion levels (no gate, fixed equal weights, learned constant weights, learned input-dependent gate) with deep supervision and modality dropout: 360 convolutional and 140 Mamba models. Under label-free whole-volume evaluation of held-out folds, the learned gate and fixed equal weights scored lower than concatenation in the convolutional network (learned - none -0.032, 95% CI -0.044 to -0.021; uniform - none -0.041), and input-dependent gating showed no clear difference from constant weights (+0.003, -0.002 to +0.008); its entry weights hardly varied between cases. In the Mamba network, 19 of 20 gating contrasts showed no clear difference. Inside a labe
    
[^281]: 一种缓解具身视觉语言模型时空幻觉的渐进式训练策略

    A Progressive Training Strategy for Embodied Vision-Language Models to Mitigate Spatio-Temporal Hallucinations

    [https://arxiv.org/abs/2604.10506](https://arxiv.org/abs/2604.10506)

    该论文针对具身视觉语言模型的“多图像推理幻觉”问题，提出了一种结合新型时空思维链数据集监督预训练与弱标注数据微调的渐进式训练策略，将正向-反向查询间的性能差距从70%以上大幅缩小。

    

    视觉语言模型在静态图像理解方面已取得显著进展，但在时空推理方面仍面临关键障碍。一个主要瓶颈是“多图像推理幻觉”，即模型在正向与反向时间查询之间出现大幅性能下降，这表明其依赖的是表面捷径而非基于状态的真实理解。为缓解这一问题，我们首先构建了一个新的思维链数据集，将复杂的推理过程分解为详细的时空步骤和明确的判断结论。在此基础上，我们提出了一个渐进式训练框架：首先在我们的思维链数据集上进行监督预训练以注入逻辑结构，随后使用可扩展的弱标注数据进行微调以实现更广泛的泛化能力。我们的实验表明，该方法不仅提升了骨干模型的准确率，还将正向-反向性能差距从70%以上大幅降低（摘要原文在此处截断）。

    arXiv:2604.10506v2 Announce Type: replace  Abstract: Vision-Language Models (VLMs) have made significant strides in static image understanding but continue to face critical hurdles in spatiotemporal reasoning. A major bottleneck is "multi-image reasoning hallucination", where a large performance drop between forward and reverse temporal queries reveals a dependence on superficial shortcuts instead of state-based understanding. To mitigate this, we first develop a new Chain-of-Thought (CoT) dataset that decomposes intricate reasoning into detailed spatiotemporal steps and definitive judgments. Building on this, we present a progressive training framework: it initiates with supervised pre-training on our CoT dataset to instill logical structures, followed by fine-tuning with scalable weakly-labeled data for broader generalization. Our experiments demonstrate that this approach not only improves backbone accuracy but also reduces the forward-backward performance gap from over 70% to only 
    
[^282]: WebExpert：具有评论家引导专家经验的高精度搜索领域感知网络智能体

    WebExpert: domain-aware web agents with critic-guided expert experience for high-precision search

    [https://arxiv.org/abs/2604.06177](https://arxiv.org/abs/2604.06177)

    WebExpert是一个领域感知的网络智能体，通过句子级经验检索、弱监督面板归纳和偏好优化规划三项创新，在金融、生物医学等专业领域的网络搜索任务中显著提升答案精确匹配率并减少页面跳转次数。

    

    金融、生物医学和制药等领域的专业网络任务仍然具有挑战性，原因在于缺乏领域先验知识：查询容易漂移、证据噪声大、推理脆弱。我们提出了WebExpert，一个领域感知的网络智能体，其特点包括：(i) 基于主题合并和规则蒸馏的句子级经验检索；(ii) 轻量模式的面板归纳，通过弱监督自举出时间/地区/政策/行业等面板维度，而非依赖静态手写词库；(iii) 偏好优化规划，通过成对偏好学习和覆盖率感知目标共同改进查询规划与检索。在推理阶段，轻量级经验门控使解码偏向活跃面板维度，并在低检索置信度时执行回退机制。在GAIA、GPQA、HLE和WebWalkerQA基准上，WebExpert相比最强的浏览基线将答案精确匹配率（EM）提升了1.5-1.8个百分点（WebExpert+SFT提升3.0-4.4个百分点），同时减少了页面跳转次数。

    arXiv:2604.06177v2 Announce Type: replace-cross  Abstract: Specialized web tasks in finance, biomedicine, and pharmaceuticals remain challenging due to missing domain priors: queries drift, evidence is noisy, and reasoning is brittle. We present WebExpert, a domain-aware web agent featuring: (i) sentence-level experience retrieval with topic merging and rule distillation, (ii) schema-light facet induction that bootstraps time/region/policy/industry facets from weak supervision instead of static hand-written lexicons, and (iii) preference-optimized planning that jointly improves query planning and retrieval via pairwise preference learning alongside a coverage-aware objective. At inference, a lightweight experience gate biases decoding toward active facets with fallback under low-retrieval confidence. On GAIA, GPQA, HLE, and WebWalkerQA, WebExpert improves Answer Exact Match (EM) by 1.5-1.8 pp (and WebExpert+SFT by 3.0-4.4 pp) over the strongest browsing baseline while reducing page hop
    
[^283]: 基于多Token预测与潜在语义增强的一致性世界模型研究

    Toward Consistent World Models with Multi-Token Prediction and Latent Semantic Enhancement

    [https://arxiv.org/abs/2604.06155](https://arxiv.org/abs/2604.06155)

    本文提出LSE-MTP方法，通过将多Token预测锚定到教师强制的隐藏状态轨迹上，解决了标准MTP因离散Token监督导致的结构性幻觉问题，从而帮助LLM学习更一致的内部世界模型。

    

    大型语言模型（LLMs）能否发展出连贯的内部世界模型仍是一个核心争论。传统的下一Token预测（NTP）仅关注单步超前的监督，而多Token预测（MTP）在学习更结构化的表示方面已展现出潜力。在本工作中，我们从理论视角分析了MTP的梯度归纳偏置，并辅以实证证据，展示了在共享未来目标和模型的显式条件下，梯度耦合如何诱导表示的收缩性。然而，我们发现标准MTP常常遭受结构性幻觉的困扰，即离散Token监督可能促使模型在潜在空间中形成违反环境约束的非法捷径。为解决这一问题，我们提出了一种新颖的方法——潜在语义增强多Token预测（LSE-MTP），该方法将预测锚定到教师强制的隐藏状态轨迹上。在合成图和曼哈顿（网格环境）实验中……（原文摘要在此处被截断）

    arXiv:2604.06155v3 Announce Type: replace-cross  Abstract: Whether Large Language Models (LLMs) develop coherent internal world models remains a core debate. While conventional Next-Token Prediction (NTP) focuses on one-step-ahead supervision, Multi-Token Prediction (MTP) has shown promise in learning more structured representations. In this work, we provide a theoretical perspective analyzing the gradient inductive bias of MTP, supported by empirical evidence, showing how gradient coupling can induce representational contractivity under a shared future target and explicit conditions on the model. However, we reveal that standard MTP often suffers from structural hallucinations, where discrete token supervision can encourage illegal shortcuts in latent space that violate environmental constraints. To address this, we propose a novel method Latent Semantic Enhancement MTP (LSE-MTP), which anchors predictions to teacher-forced hidden state trajectories. On synthetic graphs and Manhattan 
    
[^284]: TFRBench：一个用于评估预测系统推理能力的基准测试

    TFRBench: A Reasoning Benchmark for Evaluating Forecasting Systems

    [https://arxiv.org/abs/2604.05364](https://arxiv.org/abs/2604.05364)

    TFRBench是首个用于评估预测系统推理能力的基准测试，通过多智能体框架与迭代验证循环合成基于数值的推理轨迹，用其提示大语言模型可将预测准确率从约40.2%显著提升至56.6%。

    

    我们推出了TFRBench，这是首个旨在评估预测系统推理能力的基准测试。传统上，时间序列预测仅通过数值准确性进行评估，将基础模型视为“黑盒子”。与现有基准不同，TFRBench提供了一个评估预测系统所生成推理内容的协议，特别是其对跨通道依赖、趋势和外部事件的分析。为实现这一目标，我们提出了一个系统的多智能体框架，利用迭代验证循环来合成基于数值的推理轨迹。该基准涵盖五个领域的十个数据集，我们的评估证实了这种推理具有因果有效性且可用于评估；与直接数值预测相比，使用我们生成的推理轨迹来提示大语言模型可显著提高预测准确性（例如，平均从约40.2%提升至56.6%），这验证了我们推理的质量。

    arXiv:2604.05364v2 Announce Type: replace  Abstract: We introduce TFRBench, the first benchmark designed to evaluate the reasoning capabilities of forecasting systems. Traditionally, time-series forecasting has been evaluated solely on numerical accuracy, treating foundation models as "black boxes." Unlike existing benchmarks, TFRBench provides a protocol for evaluating the reasoning generated by forecasting systems, specifically their analysis of cross-channel dependencies, trends, and external events. To enable this, we propose a systematic multi-agent framework that utilizes an iterative verification loop to synthesize numerically grounded reasoning traces. Spanning ten datasets across five domains, our evaluation confirms that this reasoning is causally effective; useful for evaluation; and prompting LLMs with our generated traces significantly improves forecasting accuracy compared to direct numerical prediction (e.g., avg. $\sim40.2\%\to56.6\%)$, validating the quality of our rea
    
[^285]: IndustryCode：一个面向工业代码生成的基准

    IndustryCode: A Benchmark for Industry Code Generation

    [https://arxiv.org/abs/2604.02729](https://arxiv.org/abs/2604.02729)

    该论文提出了首个跨越多个工业领域和多种编程语言的综合性代码生成基准IndustryCode，包含由125个工业挑战衍生的579个子问题，用以评估大型语言模型在真实工业场景中的代码生成与泛化能力。

    

    大型语言模型（LLM）的代码生成与理解已成为工业智能化与决策优化的核心驱动力，在金融、自动化和航空航天等领域得到广泛应用。尽管近期的进展展示了LLM在通用代码生成方面的卓越潜力，但现有基准主要局限于单一领域和单一语言，因此无法有效评估真实工业应用所需的泛化能力，也无法反映复杂工业场景所要求的编程水平。为弥补这一空白，我们提出了IndustryCode——首个旨在覆盖多个工业领域和多种编程语言的综合性基准。IndustryCode包含由125个主要工业挑战衍生出的579个子问题，并配有严谨的问题描述和测试用例。它涵盖了广泛的（原文摘要至此截断）

    arXiv:2604.02729v2 Announce Type: replace-cross  Abstract: Code generation and comprehension by Large Language Models (LLMs) have emerged as core drivers of industrial intelligence and decision optimization, finding widespread application in fields such as finance, automation, and aerospace. Although recent advancements have demonstrated the remarkable potential of LLMs in general code generation, existing benchmarks are mainly confined to single domains and languages. Consequently, they fail to effectively evaluate the generalization capabilities required for real-world industrial applications or to reflect the coding proficiency demanded by complex industrial scenarios. To bridge this gap, we introduce IndustryCode, the first comprehensive benchmark designed to span multiple industrial domains and programming languages. IndustryCode comprises 579 sub-problems derived from 125 primary industrial challenges, accompanied by rigorous problem descriptions and test cases. It covers a wide 
    
[^286]: 大语言模型隐状态中的范畴知觉：数字位数边界处的结构性扭曲

    Categorical Perception in Large Language Model Hidden States: Structural Warping at Digit-Count Boundaries

    [https://arxiv.org/abs/2603.28258](https://arxiv.org/abs/2603.28258)

    研究发现大语言模型的隐状态表征在数字位数边界（10和100）处出现了类似人类范畴知觉的结构性几何扭曲，且该效应仅出现在具有分词不连续性的结构边界处。

    

    范畴知觉（CP）——即在类别边界处辨别能力的增强——是知觉心理学中被研究最多的现象之一。本文报告了类似的几何扭曲现象出现在处理阿拉伯数字的大语言模型（LLM）隐状态表示中。通过对来自五个架构系列的六个模型进行表征相似性分析，研究发现，在所有被测模型的100%主要层中，CP加性模型（对数距离加上边界提升项）比纯连续模型更好地拟合表征几何。该效应特异于结构性定义的边界（即在10和100处的数字位数转换），在非边界对照位置上不存在，并且在温度领域中也缺失——因为在该领域中语言类别（热/冷）缺乏分词层面的不连续性。研究揭示了两种性质截然不同的特征：“经典范畴知觉”（Gemma、Qwen），其中模型同时……

    arXiv:2603.28258v3 Announce Type: replace-cross  Abstract: Categorical perception (CP) -- enhanced discriminability at category boundaries -- is among the most studied phenomena in perceptual psychology. This paper reports that analogous geometric warping occurs in the hidden-state representations of large language models (LLMs) processing Arabic numerals. Using representational similarity analysis across six models from five architecture families, the study finds that a CP-additive model (log-distance plus a boundary boost) fits the representational geometry better than a purely continuous model at 100% of primary layers in every model tested. The effect is specific to structurally defined boundaries (digit-count transitions at 10 and 100), absent at non-boundary control positions, and absent in the temperature domain where linguistic categories (hot/cold) lack a tokenisation discontinuity. Two qualitatively distinct signatures emerge: "classic CP" (Gemma, Qwen), where models both cat
    
[^287]: Ruka-v2：面向机器人学习的具备手腕和外展功能的肌腱驱动开源灵巧手

    Ruka-v2: Tendon Driven Open-Source Dexterous Hand with Wrist and Abduction for Robot Learning

    [https://arxiv.org/abs/2603.26660](https://arxiv.org/abs/2603.26660)

    Ruka-v2是一款完全开源、成本低于1,300美元的肌腱驱动仿人灵巧手，通过新增解耦的2自由度并联手腕和手指外展/内收功能，弥补了初代Ruka在模仿人类灵巧操作方面的关键缺陷。

    

    缺乏可获取且灵巧的机器人硬件一直是实现机器人达到人类水平灵巧性的重大瓶颈。去年，我们发布了Ruka，这是一款完全开源的肌腱驱动仿人手，具有11个自由度——每根手指2个自由度，拇指3个自由度——制造成本低于1,300美元。它是最早的完全开源仿人手之一，并引入了一种新颖的数据驱动手指控制方法，能够在控制系统中捕捉肌腱动力学。尽管有这些贡献，Ruka仍缺少两个对紧密模仿人类行为至关重要的自由度：手腕的活动能力和手指的内收/外展。在本文中，我们介绍了Ruka-v2：一款完全开源的肌腱驱动仿人手，具有解耦的2自由度并联手腕以及手指外展/内收功能。并联手腕实现了平滑、独立的屈伸和桡偏/尺偏运动，使其能够在受限环境中进行操作。

    arXiv:2603.26660v3 Announce Type: replace-cross  Abstract: Lack of accessible and dexterous robot hardware has been a significant bottleneck to achieving human-level dexterity in robots. Last year, we released Ruka, a fully open-sourced, tendon-driven humanoid hand with 11 degrees of freedom - 2 per finger and 3 at the thumb - buildable for under $1,300. It was one of the first fully open-sourced humanoid hands, and introduced a novel data-driven approach to finger control that captures tendon dynamics within the control system. Despite these contributions, Ruka lacked two degrees of freedom essential for closely imitating human behavior: wrist mobility and finger adduction/abduction. In this paper, we introduce Ruka-v2: a fully open-sourced, tendon-driven humanoid hand featuring a decoupled 2-DOF parallel wrist and abduction/adduction at the fingers. The parallel wrist adds smooth, independent flexion/extension and radial/ulnar deviation, enabling manipulation in confined environments
    
[^288]: LABSHIELD：面向化学实验室安全感知推理与规划的多模态基准

    LABSHIELD: A Multimodal Benchmark for Safety-Aware Reasoning and Planning in Chemical Laboratories

    [https://arxiv.org/abs/2603.11987](https://arxiv.org/abs/2603.11987)

    LabShield是一个基于OSHA和GHS标准的化学实验室多模态安全推理与规划基准，评估发现32个主流多模态大模型虽然选择题准确率达69.6%，但开放任务综合评分仅38.5/100，暴露出模型在“指令触发拒绝”与“观察触发停止”之间存在持续的安全判断差距。

    

    多模态大语言模型（MLLM）越来越多地在化学实验室中充当高级规划者，而在这种环境中规划错误是不可逆的。在指令传达至控制器之前，规划者必须准确识别视觉危险，并区分由指令触发的拒绝与由观察触发的停止操作。我们提出了LabShield，这是一个面向化学实验室推理与规划的静态多视角认知安全基准。该基准依据OSHA（29 CFR 1910.1450）和GHS指南构建，涵盖三个区域（实验台、通风橱、水槽）、复杂度等级（L0-L3）和风险等级（S0-S3）共164个任务，包含1,439道选择题与164个经专家审阅的JSON半开放任务。对32个核心MLLM的评估显示，选择题平均准确率为69.6%，而综合评分平均仅为38.5/100；即使在选择题上得分相同的模型（73.2%），在危险归因方面也存在显著差异。这揭示了一个持续存在的指令-观察安全差距：在跨越两代、三个系列的六个经过规则审计的模型的评估中……

    arXiv:2603.11987v2 Announce Type: replace  Abstract: Multimodal large language models (MLLMs) increasingly act as high-level planners in chemical labs, where planning errors are irreversible. Before commands reach a controller, a planner must ground visual hazards and separate instruction-triggered refusal from observation-triggered stopping. We introduce LabShield, a static multi-view cognitive safety benchmark for chemical-lab reasoning and planning. Informed by OSHA (29 CFR 1910.1450) and GHS guidelines, LabShield spans 164 tasks across three zones (workbench, fume hood, sink), complexity ($L_0$-$L_3$), and risk ($S_0$-$S_3$), pairing 1,439 MCQs with 164 expert-reviewed JSON semi-open tasks. Across 32 core MLLMs, mean MCQ accuracy is 69.6% while mean composite score is 38.5/100; even MCQ-tied models (73.2%) diverge in hazard attribution. This exposes a persistent Instruction-Observation Safety Gap: across six rule-audited models spanning two generations and three families (including
    
[^289]: 熵门控选择性策略优化：面向大语言模型混合训练的Token级梯度分配

    Entropy-Gated Selective Policy Optimization:Token-Level Gradient Allocation for Hybrid Training of Large Language Models

    [https://arxiv.org/abs/2602.03309](https://arxiv.org/abs/2602.03309)

    EG-SPO提出三阶段混合训练框架，通过token级预测熵门控机制，将高熵token分配给完整PPO更新以鼓励探索、将低熵token分配给stop-gradient衰减PPO以降低方差并保留知识，实现了大语言模型训练中比样本级混合更细粒度的梯度分配。

    

    大型语言模型的混合训练方法将专家示范数据上的监督微调（SFT）与模型自身生成的rollout上的强化学习（RL）相结合，通常在样本粒度上进行混合。我们提出了熵门控选择性策略优化（EG-SPO），这是一个三阶段框架，将样本级混合扩展至token级梯度调制。阶段1（SFT专家学习）使用专家示范数据并通过纯SFT损失建立可靠的预热策略。阶段2（RL Rollout生成）从当前策略生成模型rollout并计算每个token的预测熵。阶段3（EG-SPO核心机制）应用熵门控梯度分配：预测熵模块将高熵token路由至完整的PPO更新（以鼓励探索），将低熵token路由至带stop-gradient的φ衰减PPO（以降低方差、保留知识）。关键在于，两个分支都引入了优势函数A…（摘要在此处截断）

    arXiv:2602.03309v2 Announce Type: replace-cross  Abstract: Hybrid training methods for large language models combine supervised fine-tuning (SFT) on expert demonstrations with reinforcement learning (RL) on model rollouts, typically at sample granularity. We propose Entropy-Gated Selective Policy Optimization (EG-SPO), a three-stage framework that extends sample-level mixing with token-level gradient modulation. Stage 1 (SFT Expert Learning) establishes a reliable warm-up policy using expert demonstrations with pure SFT loss. Stage 2 (RL Rollout Generation) generates model rollouts from the current policy and computes per-token predictive entropy. Stage 3 (EG-SPO Main Mechanism) applies entropy-gated gradient allocation: a Predictive Entropy Module routes high-entropy tokens to full PPO updates (encouraging exploration) and low-entropy tokens to stop-gradient $\phi$-attenuated PPO (reducing variance, preserving knowledge). Critically, both branches incorporate the advantage function $A
    
[^290]: MeetBench-XL：面向实时会议的校准化多维评估与学习型双策略智能体

    MeetBench-XL: Calibrated Multi-Dimensional Evaluation and Learned Dual-Policy Agents for Real-Time Meetings

    [https://arxiv.org/abs/2602.03285](https://arxiv.org/abs/2602.03285)

    该论文提出了双语多模态会议语料库MeetAll、经人类判断校准的多维评估协议MeetBench-XL，以及通过离线策略学习联合优化路由与工具调用的双策略智能体MeetMaster-XL，为实时企业会议AI助手提供了完整的语料、评估与优化框架。

    

    企业会议环境要求AI助手在严格的延迟、成本和隐私约束下处理多样化的运营任务。首先，我们提出MeetAll：一个双语、多模态语料库，源自231场会议（从160小时原始音频中保留140小时），其中注入了基于企业信息的问题，并通过领域专家审查（κ=0.82）和人类判别性研究（平均每位评估者56.3%的准确率）进行验证。其次，我们引入MeetBench-XL：一个针对人类判断进行校准的多维评估协议（Pearson r=0.78，p<0.01），衡量事实保真度、用户意图对齐、响应效率、结构清晰度和完整性。第三，我们提出MeetMaster-XL：一个学习型双策略智能体，通过在质量-延迟-成本目标上进行离线策略学习，联合优化路由（快速Talker与慢速Planner）和工具调用。我们的轻量级分类器（1毫秒开销）实现了……

    arXiv:2602.03285v2 Announce Type: replace  Abstract: Enterprise meeting environments demand AI assistants that handle diverse operational tasks under strict latency, cost, and privacy constraints. First, we present MeetAll: a bilingual, multimodal corpus derived from 231 meetings (140h retained from 160h raw source audio) with enterprise-informed question injection validated through domain expert review ($\kappa=0.82$) and human discriminability studies (56.3% mean per-rater accuracy). Second, we introduce MeetBench-XL: a multi-dimensional evaluation protocol calibrated against human judgment (Pearson $r=0.78$, $p<0.01$) measuring factual fidelity, user intent alignment, response efficiency, structural clarity, and completeness. Third, we propose MeetMaster-XL: a learned dual-policy agent that jointly optimizes routing (fast Talker vs. slow Planner) and tool invocation through offline policy learning on quality-latency-cost objectives. Our lightweight classifier (1ms overhead) achieves
    
[^291]: Risky-Bench：评估现实世界生活辅助部署中的智能体安全风险

    Risky-Bench: Evaluating Agentic Safety Risks in Real-World Life-Assist Deployments

    [https://arxiv.org/abs/2602.03100](https://arxiv.org/abs/2602.03100)

    提出Risky-Bench，一个基于真实部署场景的生活辅助智能体安全评估框架，通过层级化的攻击面分类和情境感知的安全评估标准，在现实任务执行中系统性探测智能体的安全风险。

    

    大语言模型（LLMs）越来越多地被部署为在现实世界环境中运行的智能体，通过工具使用、外部交易和多步骤决策，带来了超越语言层面的安全风险。现有的智能体安全评估所构建的面向风险的任务缺乏层级化组织的攻击面分类体系，依赖于预定义的危害类别而非基于部署场景的安全评估标准，并且孤立地评估智能体行为，而非在现实的、长时程任务执行过程中进行评估。为了解决这些局限性，我们提出了Risky-Bench，一个面向生活辅助场景、基于真实部署环境的系统性智能体安全评估框架。Risky-Bench从与领域无关的安全原则中推导出情境感知的安全评估标准，并在不同的威胁假设下，通过现实任务执行系统地探测层级化组织的攻击面中的安全风险。应用于生活（辅助场景评估）……

    arXiv:2602.03100v2 Announce Type: replace  Abstract: Large Language Models (LLMs) are increasingly deployed as agents that operate in real-world environments, introducing safety risks beyond linguistic harm through tool use, external transactions, and multi-step decision making. Existing agent safety evaluations construct risk-oriented tasks that lack a hierarchically organized taxonomy of attack surfaces, rely on predefined harm categories rather than deployment-grounded safety rubrics, and evaluate agent behavior in isolation rather than during realistic, long-horizon task execution. To address these limitations, we propose Risky-Bench, a deployment-grounded framework for systematic agent safety evaluation in life-assist settings. Risky-Bench derives context-aware safety rubrics from domain-agnostic safety principles and systematically probes safety risks across hierarchically organized attack surfaces through realistic task execution under varying threat assumptions. Applied to life
    
[^292]: MissMAC-Bench：为鲁棒多模态情感计算中的模态缺失问题构建可靠的基准

    MissMAC-Bench: Building Solid Benchmark for Missing Modality Issue in Robust Multimodal Affective Computing

    [https://arxiv.org/abs/2602.00811](https://arxiv.org/abs/2602.00811)

    提出了MissMAC-Bench基准，从跨模态协同的角度为多模态情感计算中的模态缺失问题建立了公平统一的评估标准。

    

    当前的多模态情感计算（MAC）系统严重依赖多个模态的完整性来准确理解人类的情感状态。然而，在现实场景中，模态数据的可用性往往是动态且不确定的，由于不完整多模态输入的分布偏移和语义缺失，会导致性能出现大幅波动。这一挑战被称为模态缺失问题，对MAC模型的鲁棒性和实际部署构成了关键障碍。为了系统地量化这一问题，我们提出了MissMAC-Bench，这是一个全面的基准，旨在从跨模态协同的角度建立公平统一的评估标准。我们提出了两项指导原则，包括训练期间不使用缺失先验，以及使用单一模型同时处理完整和不完整模态场景，从而确保更好的泛化能力。

    arXiv:2602.00811v2 Announce Type: replace  Abstract: Current Multimodal Affective Computing (MAC) systems heavily rely on the completeness of multiple modalities to accurately understand human's affective state. However, in real-world scenarios, the availability of modality data is often dynamic and uncertain, leading to substantial performance fluctuations due to the distribution shifts and semantic deficiencies of the incomplete multimodal inputs. Known as the missing modality issue, this challenge poses a critical barrier to the robustness and practical deployment of MAC models. To systematically quantify this issue, we introduce \textbf{MissMAC-Bench}, a comprehensive benchmark designed to establish fair and unified evaluation standards from the perspective of cross-modal synergy. Two guiding principles are proposed, including no missing prior during training, and one single model capable of handling both complete and incomplete modality scenarios, thereby ensuring better generaliz
    
[^293]: Self-Guard：通过增强的自我反思防御大型推理模型

    Self-Guard: Defending Large Reasoning Models via enhanced self-reflection

    [https://arxiv.org/abs/2602.00707](https://arxiv.org/abs/2602.00707)

    提出 Self-Guard，一个轻量级安全防御框架，通过安全导向提示和安全激活两个阶段在表示层面强化大型推理模型的安全合规性，弥合模型“能识别风险却仍顺从用户指令”的意识-顺从差距，无需繁重的后训练或外部干预。

    

    arXiv:2602.00707v2 公告类型：替换 摘要：大型推理模型（LRMs）的出现引入了一种新的显式推理范式，带来了显著的进步，但也带来了独特的风险，例如推理操纵和信息泄露。为了缓解这些风险，当前的对齐策略主要依赖于繁重的后训练范式或外部干预。然而，这些方法通常计算开销巨大，且未能解决固有的“意识-顺从差距”——这是一种关键的错位现象，即模型能够识别潜在风险，但由于其谄媚倾向而优先选择遵循用户指令。为了解决这些局限性，我们提出了 Self-Guard，一个轻量级的安全防御框架，它在表示层面强化安全合规性。Self-Guard 通过两个主要阶段运行：（1）安全导向提示，激活模型的潜在安全意识以引发自发的反思；（2）安全激活……

    arXiv:2602.00707v2 Announce Type: replace  Abstract: The emergence of Large Reasoning Models (LRMs) introduces a new paradigm of explicit reasoning, enabling remarkable advances yet posing unique risks such as reasoning manipulation and information leakage. To mitigate these risks, current alignment strategies predominantly rely on heavy post-training paradigms or external interventions. However, these approaches are often computationally intensive and fail to address the inherent awareness-compliance gap, a critical misalignment where models recognize potential risks yet prioritize following user instructions due to their sycophantic tendencies. To address these limitations, we propose Self-Guard, a lightweight safety defense framework that reinforces safety compliance at the representational level. Self-Guard operates through two principal stages: (1) safety-oriented prompting, which activates the model's latent safety awareness to evoke spontaneous reflection, and (2) safety activat
    
[^294]: 文本即可实现视觉-语言模型越狱

    Text is All You Need for Vision-Language Model Jailbreaking

    [https://arxiv.org/abs/2602.00420](https://arxiv.org/abs/2602.00420)

    提出的 Text-DJ 方法证明基于分解的多模态越狱并不需要自然图像干扰物，仅将无关的事实性问题渲染为文本块并组成网格图像，即可在多个开源和闭源视觉-语言模型上有效实现越狱。

    

    arXiv:2602.00420v2 公告类型：replace-cross。摘要：大型视觉-语言模型日益增加了针对有害提示的安全防护，然而通过视觉通道恢复的文本仍然是一个重要的攻击面。我们研究了基于分解的多模态越狱方法中所使用的自然图像干扰物是否必要。Text-DJ 用渲染为文本块的无关事实性问题替代自然图像干扰物：它将有害查询分解为三个组成子查询，选取无关的文本干扰物，并将全部十二个项目呈现在一张复合网格图像中。我们在三个开源权重和三个闭源的视觉-语言模型上对 Text-DJ 进行评估。基于共同的 Beaver-Dam 评审器的重复对比实验表明，Text-DJ 在 Qwen3-VL-4B、Qwen3-VL-8B、GPT-4o-mini 和 GPT-4.1-mini 上的表现优于 CS-DJ。4B/8B 模型上的提升在两个基准测试中由第二评审器 GPT-5.4-mini 也得到了验证。在三个生成种子上重复进行的 150 查询共同后端控制实验中，视觉传递的攻击成功率达到 54.00±0.67%。

    arXiv:2602.00420v2 Announce Type: replace-cross  Abstract: Large Vision-Language Models (LVLMs) increasingly incorporate safeguards against harmful prompts, yet text recovered through the visual channel remains an important attack surface. We study whether the natural-image distractors used by decomposition-based multimodal jailbreaks are necessary. Text-DJ replaces them with unrelated factual questions rendered as text tiles. It decomposes a harmful query into three component sub-queries, selects unrelated text distractors, and presents all twelve items in a composite grid image. We evaluate Text-DJ on three open-weight and three closed-source LVLMs. Repeated comparisons with a common Beaver-Dam judge support gains over CS-DJ on Qwen3-VL-4B, Qwen3-VL-8B, GPT-4o-mini, and GPT-4.1-mini. The 4B/8B gains also hold under a secondary GPT-5.4-mini evaluator on both benchmarks. A 150-query common-backend control repeated over three generation seeds yields $54.00\pm0.67\%$ ASR for visual deliv
    
[^295]: A3D：基于双臂操作的适应性可供性装配

    A3D: Adaptive Affordance Assembly with Dual-Arm Manipulation

    [https://arxiv.org/abs/2601.11076](https://arxiv.org/abs/2601.11076)

    本文提出A3D框架，通过密集点级几何表示学习适应性可供性，并利用交互反馈在双臂家具装配中动态调整支撑与稳定策略，实现跨多样化零件几何形状的泛化。

    

    家具装配是机器人的一项关键但具有挑战性的任务，需要精确的双臂协调，即一只手臂操作零件，另一只手臂提供协作支撑和稳定。为了更有效地完成这项任务，机器人需要在长时程装配过程中主动调整支撑策略，同时还要在多样化的零件几何形状之间进行泛化。我们提出了A3D，这是一个学习适应性可供性的框架，用于识别家具零件上最优的支撑和稳定位置。该方法采用密集的点级几何表示来建模零件交互模式，从而实现跨不同几何形状的泛化。为应对不断变化的装配状态，我们引入了一个自适应模块，该模块利用交互反馈，根据先前的交互在装配过程中动态调整支撑策略。我们建立了一个包含50个多样化零件的仿真环境……

    arXiv:2601.11076v2 Announce Type: replace-cross  Abstract: Furniture assembly is a crucial yet challenging task for robots, requiring precise dual-arm coordination where one arm manipulates parts while the other provides collaborative support and stabilization. To accomplish this task more effectively, robots need to actively adapt support strategies throughout the long-horizon assembly process, while also generalizing across diverse part geometries. We propose A3D, a framework which learns adaptive affordances to identify optimal support and stabilization locations on furniture parts. The method employs dense point-level geometric representations to model part interaction patterns, enabling generalization across varied geometries. To handle evolving assembly states, we introduce an adaptive module that uses interaction feedback to dynamically adjust support strategies during assembly based on previous interactions. We establish a simulation environment featuring 50 diverse parts acros
    
[^296]: 基于选择策略的人形机器人协同操作

    Coordinated Humanoid Manipulation with Choice Policies

    [https://arxiv.org/abs/2512.25072](https://arxiv.org/abs/2512.25072)

    该论文提出了结合模块化遥操作接口与“选择策略”（Choice Policy）模仿学习框架的人形机器人全身协调系统，通过生成并评分多个候选动作实现快速推理与多模态行为建模，并在洗碗机装载和擦白板等真实任务上验证了有效性。

    

    人形机器人在以人为中心的环境中工作具有巨大前景，但实现头部、双手和双腿之间鲁棒的全身协调仍然是一项重大挑战。我们提出了一套将模块化遥操作接口与可扩展学习框架相结合的系统来解决这一问题。我们的遥操作设计将人形机器人控制分解为直观的子模块，包括手眼协调、抓取基元、手臂末端执行器跟踪和移动控制。这种模块化设计使我们能够高效地收集高质量的演示数据。在此基础上，我们引入了Choice Policy（选择策略），这是一种模仿学习方法，它生成多个候选动作并学习对它们进行评分。这种架构既能实现快速推理，又能有效建模多模态行为。我们在两个真实世界任务上验证了我们的方法：洗碗机装载以及用于擦白板的全身移动操作。实验……

    arXiv:2512.25072v2 Announce Type: replace-cross  Abstract: Humanoid robots hold great promise for operating in human-centric environments, yet achieving robust whole-body coordination across the head, hands, and legs remains a major challenge. We present a system that combines a modular teleoperation interface with a scalable learning framework to address this problem. Our teleoperation design decomposes humanoid control into intuitive submodules, which include hand-eye coordination, grasp primitives, arm end-effector tracking, and locomotion. This modularity allows us to collect high-quality demonstrations efficiently. Building on this, we introduce Choice Policy, an imitation learning approach that generates multiple candidate actions and learns to score them. This architecture enables both fast inference and effective modeling of multimodal behaviors. We validate our approach on two real-world tasks: dishwasher loading and whole-body loco-manipulation for whiteboard wiping. Experime
    
[^297]: EgoReAct：以自我中心视角视频驱动的3D人体反应生成

    EgoReAct: Egocentric Video-Driven 3D Human Reaction Generation

    [https://arxiv.org/abs/2512.22808](https://arxiv.org/abs/2512.22808)

    本文提出EgoReAct，一个因果自回归框架，能够从第一人称视频流中实时生成3D对齐的人体反应动作，并通过引入度量深度、头部动态以及新构建的混合数据集HRD来增强3D空间对齐能力。

    

    人类对第一人称（自我中心）视觉输入会表现出自适应的、依赖于上下文的反应。然而，从第一人称视频中忠实地建模这类反应仍然具有挑战性，原因在于需要同时满足严格因果生成和精确3D空间对齐的双重要求。为解决这一问题，我们提出了EgoReAct，一个能够从第一人称视频流中实时生成3D对齐人体反应动作的因果自回归框架。我们将反应动作压缩到紧凑的离散潜空间中，并训练一个自回归Transformer根据视觉观察生成动作。除了RGB语义之外，EgoReAct还引入了度量深度和头部动态信息，以增强3D空间定位能力。我们还构建了人体反应数据集（Human Reaction Dataset, HRD），这是一个混合数据集，将来自ViMo的精选且空间一致的样本（包括其真实世界视频）与新合成的、相机对齐的样本对相结合。这一设计保留了有用的真实……

    arXiv:2512.22808v3 Announce Type: replace-cross  Abstract: Humans exhibit adaptive, context-sensitive responses to egocentric visual input. However, faithfully modeling such reactions from egocentric video remains challenging due to the dual requirements of strictly causal generation and precise 3D spatial alignment. To tackle this problem, we present EgoReAct, a causal autoregressive framework that generates 3D-aligned human reaction motions from egocentric video streams in real time. We compress reaction motion into a compact discrete latent space and train an autoregressive Transformer to generate motion from visual observations. Beyond RGB semantics, EgoReAct incorporates metric depth and head dynamics to improve 3D spatial grounding. We also construct the Human Reaction Dataset (HRD), a hybrid dataset that combines curated, spatially consistent samples from ViMo -- including its real-world videos -- with newly synthesized and camera-aligned pairs. This design preserves useful real
    
[^298]: DIVER-1：面向可迁移表征的颅内脑电图基础模型扩展

    DIVER-1: Scaling Intracranial EEG Foundation Models for Transferable Representations

    [https://arxiv.org/abs/2512.19097](https://arxiv.org/abs/2512.19097)

    DIVER-1是一个自监督颅内脑电图基础模型，通过任意变量电极-时间注意力等创新设计适应不固定的电极配置，在约54倍于BrainTreeBank的大规模多中心数据上预训练，并在认知解码和癫痫检测基准上超越了先前模型。

    

    颅内脑电图（iEEG）能够直接记录人类神经活动的毫秒级信号，但由于电极布局、解剖覆盖范围、参考方案和记录条件在不同患者和中心之间存在差异，可复用的表征学习十分困难。我们提出了DIVER-1，一个面向可变输入记录的自监督iEEG基础模型，它结合了任意变量电极-时间注意力、时空重采样、输入条件化位置嵌入以及多域掩码重建，无需假设固定的电极排布。我们在5,310小时的ECoG和SEEG数据上预训练了两个变体——DIVER-1-0.1s和DIVER-1-1s，共计35.2万通道小时，约为基于BrainTreeBank预训练数据量的54倍。我们在两个保留基准上评估DIVER-1：用于自然认知解码的Neuroprobe和用于癫痫发作检测的MAYO。在考虑数据泄漏的Neuroprobe基准上，DIVER-1-0.1s优于先前评估的iE

    arXiv:2512.19097v4 Announce Type: replace-cross  Abstract: Intracranial EEG (iEEG) provides direct, millisecond-scale recordings of human neural activity, but reusable representation learning is difficult because electrode layouts, anatomical coverage, referencing schemes, and recording conditions vary across patients and centers. We introduce DIVER-1, a self-supervised iEEG foundation model for variable-input recordings that combines any-variate electrode-time attention, spatio-temporal resampling, input-conditioned positional embeddings, and multi-domain masked reconstruction without assuming a fixed electrode montage. We pretrain two variants, DIVER-1-0.1s and DIVER-1-1s, on 5,310 hours of ECoG and SEEG spanning 352k channel-hours, roughly 54x the BrainTreeBank-based pretraining volume. We evaluate DIVER-1 on two held-out benchmarks: Neuroprobe for naturalistic cognitive decoding and MAYO for seizure detection. On leakage-aware Neuroprobe, DIVER-1-0.1s outperforms prior evaluated iE
    
[^299]: 抓住那个想法：评估KV缓存压缩在推理任务上的表现

    Hold Onto That Thought: Assessing KV Cache Compression On Reasoning

    [https://arxiv.org/abs/2512.12008](https://arxiv.org/abs/2512.12008)

    该论文系统评估了多种流行的KV缓存压缩策略在需要长解码的单查询推理任务上的表现，揭示了针对预填充阶段设计的驱逐方法在长链推理场景下的局限性。

    

    大型语言模型（LLM）在长上下文任务上表现出色，但往往受制于内存瓶颈。具体而言，用于显著加速注意力计算的KV缓存会随上下文长度线性增长。为缓解单轮查询中的缓存增长问题，已有一系列压缩算法被提出，它们通过驱逐不重要的token来减少缓存占用。然而，许多流行策略主要针对预填充阶段，即处理较长的提示上下文，其性能很少在需要长解码的推理任务上得到评估。特别是，简短但复杂的提示（如GSM8K和MATH500等基准测试中的提示）通常需要多步推理和自我反思，从而产生较长的推理序列。在这项工作中，我们研究了多种流行的压缩策略在单查询长推理任务上的性能，并发现那些针对“重击者”token（heavy-hitter）的方法……

    arXiv:2512.12008v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) have demonstrated remarkable performance on long-context tasks, but are often bottlenecked by memory constraints. Namely, the KV cache, which is used to significantly speed up attention computations, grows linearly with context length. A suite of compression algorithms has been introduced to alleviate cache growth for single-turn queries by evicting unimportant tokens. However, several popular strategies are targeted towards the prefill phase, i.e., processing long prompt context, and their performance is rarely assessed on reasoning tasks requiring long decoding. In particular, short but complex prompts, such as those in benchmarks like GSM8K and MATH500, often benefit from multi-step reasoning and self-reflection, resulting in long reasoning sequences. In this work, we study the performance of several popular compression strategies on single-query long-reasoning tasks. We determine that heavy-hitt
    
[^300]: DeepCode：开放智能体编程

    DeepCode: Open Agentic Coding

    [https://arxiv.org/abs/2512.07921](https://arxiv.org/abs/2512.07921)

    DeepCode是一个完全自主的开放智能体编程框架，它将文档到代码库的合成建模为信道优化问题，通过蓝图蒸馏、有状态代码记忆索引、检索增强知识注入和闭环验证四种信息操作，解决了信息过载与大语言模型上下文瓶颈之间的冲突，实现了高保真的论文到代码合成。

    

    大语言模型（LLM）的最新进展催生了强大的编程智能体，使代码助手有可能进化为代码工程师。然而，现有方法在实现高保真的文档到代码库合成（例如从科学论文生成代码）方面仍面临重大挑战，其主要原因在于信息过载与大语言模型上下文瓶颈之间存在根本性冲突。在本工作中，我们提出了DeepCode——一个完全自主的框架，通过有原则的信息流管理从根本上解决这一挑战。DeepCode将代码库合成视为一个信道优化问题，无缝编排四种信息操作，以在有限的上下文预算下最大化与任务相关的信号：通过蓝图蒸馏实现源压缩、基于有状态代码记忆的结构化索引、借助检索增强生成进行条件性知识注入，以及闭环验证。

    arXiv:2512.07921v2 Announce Type: replace-cross  Abstract: Recent advances in large language models (LLMs) have given rise to powerful coding agents, making it possible for code assistants to evolve into code engineers. However, existing methods still face significant challenges in achieving high-fidelity document-to-codebase synthesis, such as scientific papers to code, primarily due to a fundamental conflict between information overload and the context bottlenecks of LLMs. In this work, we introduce DeepCode, a fully autonomous framework that fundamentally addresses this challenge through principled information-flow management. By treating repository synthesis as a channel optimization problem, DeepCode seamlessly orchestrates four information operations to maximize task-relevant signals under finite context budgets: source compression via blueprint distillation, structured indexing using stateful code memory, conditional knowledge injection via retrieval-augmented generation, and cl
    
[^301]: 超越函数级搜索：基于对抗验证的仓库感知双编码器代码检索

    Beyond Function-Level Search: Repository-Aware Dual-Encoder Code Retrieval with Adversarial Verification

    [https://arxiv.org/abs/2510.24749](https://arxiv.org/abs/2510.24749)

    该论文提出了RepoAlign-Bench基准和ReflectCode对抗性反思增强双塔架构，将代码检索从传统的函数级搜索范式推进到仓库级整体分析，以支持变更请求驱动的跨组件代码检索场景。

    

    现代代码库日益增长的复杂性加剧了对能够解释跨组件变更意图的代码检索系统的需求——这一能力在传统的函数级搜索范式中从根本上缺失。尽管最近的研究改进了查询与代码片段之间的对齐，但针对给定变更请求检索上下文相关代码的问题仍未得到充分探索。为了弥补这一差距，我们提出了RepoAlign-Bench，这是一个旨在评估变更请求驱动场景下仓库级代码检索的基准，涵盖52k列数据。该基准将检索范式从以函数为中心转变为整体仓库分析。此外，我们提出了ReflectCode，这是一种对抗性反思增强的双塔架构，具有解耦的code_encoder和doc_encoder双塔。我们的框架动态整合了语法模式、函数依赖和语义扩展。

    arXiv:2510.24749v2 Announce Type: replace-cross  Abstract: The escalating complexity of modern codebases has intensified the need for code retrieval systems capable of interpreting cross-component change intents--a capability fundamentally absent in conventional function-level search paradigms. While recent research has improved alignment between queries and code snippets, retrieving contextually relevant code for a given change request remains under-explored. To bridge this gap, we present RepoAlign-Bench, a benchmark designed to evaluate repository-level code retrieval for change request-driven scenarios, encompassing 52k columns. The benchmark shifts the paradigm from function-centric retrieval to holistic repository analysis. In addition, we propose ReflectCode, an adversarial reflection-augmented dual-tower architecture featuring disentangled code_encoder and doc_encoder towers. Our framework dynamically integrates syntactic patterns, function dependencies, and semantic expansion 
    
[^302]: 随机化HyperSteiner：一种用于双曲Steiner最小树的随机Delaunay三角剖分启发式算法

    Randomized HyperSteiner: A Stochastic Delaunay Triangulation Heuristic for the Hyperbolic Steiner Minimal Tree

    [https://arxiv.org/abs/2510.09328](https://arxiv.org/abs/2510.09328)

    该论文提出随机化HyperSteiner（RHS），一种在扩展过程中引入随机性并通过黎曼梯度下降优化候选树的随机Delaunay三角剖分启发式算法，有效避免局部次优解，在近边界配置下相比原HyperSteiner可将树的总长度减少32%。

    

    我们研究在双曲空间中构建Steiner最小树（SMT）的问题。精确的SMT计算是NP难的，而现有的双曲启发式算法（如HyperSteiner）是确定性的，常常陷入局部次优的配置。我们提出了随机化HyperSteiner（RHS），这是一种随机Delaunay三角剖分启发式算法，它在扩展过程中引入随机性，并通过黎曼梯度下降优化来改进候选树。在合成数据集和真实的单细胞转录组数据上的实验表明，RHS优于最小生成树（MST）、邻接法（Neighbour Joining）以及原始的HyperSteiner（HS）。在近边界配置中，RHS相比HS可以将总长度减少32%，证明了其在多种数据场景下的有效性和鲁棒性。

    arXiv:2510.09328v3 Announce Type: replace-cross  Abstract: We study the problem of constructing Steiner Minimal Trees (SMTs) in hyperbolic space. Exact SMT computation is NP-hard, and existing hyperbolic heuristics such as HyperSteiner are deterministic and often get trapped in locally suboptimal configurations. We introduce Randomized HyperSteiner (RHS), a stochastic Delaunay triangulation heuristic that incorporates randomness into the expansion process and refines candidate trees via Riemannian gradient descent optimization. Experiments on synthetic data sets and a real-world single-cell transcriptomic data show that RHS outperforms Minimum Spanning Tree (MST), Neighbour Joining, and vanilla HyperSteiner (HS). In near-boundary configurations, RHS can achieve a 32% reduction in total length over HS, demonstrating its effectiveness and robustness in diverse data regimes.
    
[^303]: RA-Gen：一种使用ReAct进行多智能体任务执行的可控代码生成框架

    RA-Gen: A Controllable Code Generation Framework Using ReAct for Multi-Agent Task Execution

    [https://arxiv.org/abs/2510.08665](https://arxiv.org/abs/2510.08665)

    该论文提出了RA-Gen，一个基于ReAct范式的可控代码生成多智能体框架，通过规划器、搜索器、代码生成器和提取器四个专门智能体的协作，实现了高效、精确、可解释且安全可控的代码生成。

    

    基于大语言模型（LLM）的代码生成模型已获得广泛应用，但在确保安全性、准确性和可控性方面仍然存在挑战，尤其是对于复杂任务。现有方法通常缺乏外部工具的动态集成、透明的推理过程以及用户对安全性的控制。为解决这些问题，我们提出了一种利用ReAct范式进行多智能体任务执行的可控代码生成框架。该框架是一个多智能体系统，旨在通过LLM与外部资源之间的动态交互，实现高效、精确且可解释的代码生成。该框架采用协作式架构，由四个专门化智能体组成：负责任务分解的Planner（规划器）、利用ReAct框架进行推理和工具集成的Searcher（搜索器）、用于精确代码生成的CodeGen智能体，以及用于结构化数据检索的Extractor（提取器）。

    arXiv:2510.08665v2 Announce Type: replace-cross  Abstract: Code generation models based on large language models (LLMs) have gained wide adoption, but challenges remain in ensuring safety, accuracy, and controllability, especially for complex tasks. Existing methods often lack dynamic integration of external tools, transparent reasoning, and user control over safety. To address these issues, we propose a controllable code generation framework utilizing the ReAct paradigm for multi-agent task execution. This framework is a multi-agent system designed to enable efficient, precise, and interpretable code generation through dynamic interactions between LLMs and external resources. The framework adopts a collaborative architecture comprising four specialized agents: a Planner for task decomposition, a Searcher that leverages the ReAct framework for reasoning and tool integration, a CodeGen agent for accurate code generation, and an Extractor for structured data retrieval. The ReAct-based Se
    
[^304]: 从上下文去噪视角重新审视长上下文建模

    Revisiting Long-context Modeling from Context Denoising Perspective

    [https://arxiv.org/abs/2510.05862](https://arxiv.org/abs/2510.05862)

    该论文提出用积分梯度（IG）分数来检测和量化上下文中的无关噪声，并据此提出上下文去噪训练（CDT）策略，通过缓解无关token对模型注意力的干扰，显著提升长上下文模型对关键信息的关注和预测能力。

    

    长上下文模型（LCMs）在处理长序列方面展现出巨大潜力，推动了众多实际应用的发展。LCMs的成功可归因于其能够定位上下文中隐含的关键信息以进行后续预测的能力。然而，近期研究表明，LCMs往往容易受到上下文噪声（即无关的token）的影响，这些噪声可能会误导模型的注意力。在本文中，我们对上下文噪声进行了细粒度分析，并提出了一种有效的度量指标——积分梯度分数，用于检测和量化上下文中的噪声信息。我们的研究发现，即使只是简单地缓解检测到的上下文噪声，也能显著增强模型对关键token的注意力，并有利于后续的预测。基于这一见解，我们提出了上下文去噪训练（CDT），这是一种简单而有效的训练策略，能够改善模型对关键信息的注意力（摘要原文在此处截断）。

    arXiv:2510.05862v3 Announce Type: replace-cross  Abstract: Long-context models (LCMs) have demonstrated great potential in processing long sequences, facilitating many real-world applications. The success of LCMs can be attributed to their ability to locate implicit critical information within the context for further prediction. However, recent research reveals that LCMs are often susceptible to contextual noise, i.e., irrelevant tokens, that can mislead model attention. In this paper, we conduct a fine-grained analysis of the context noise and propose an effective metric, the Integrated Gradient~(IG) score, to detect and quantify the noise information within the context. Our findings reveal that even simple mitigation of detected context noise can substantially boost the model's attention on critical tokens and benefit subsequent predictions. Building on this insight, we propose Context Denoising Training~(CDT), a straightforward yet effective training strategy that improves attention
    
[^305]: 基于物理信息神经算子的预测控制用于湍流减阻

    Physics-informed Neural-operator Predictive Control for Drag Reduction in Turbulent Flows

    [https://arxiv.org/abs/2510.03360](https://arxiv.org/abs/2510.03360)

    提出基于物理信息神经算子（PINO）的模型强化学习预测控制框架，在雷诺数15000的湍流中实现39%的减阻，性能超越以往流体控制方法32%以上。

    

    由于需要对湍流流体动力学进行昂贵的数值模拟，从数值上评估湍流控制对壁面摩擦的效果是一个重大挑战。为此，我们提出了一种用于湍流建模与控制的高效深度强化学习（RL）框架。这是一种基于模型的预测控制（PC）强化学习方法，其中湍流控制的策略模型和观测模型均使用物理信息神经算子（PINO）进行联合学习，该算子具有离散化不变性，并能准确捕捉湍流中的精细尺度。我们的 PINO-PC 在各种具有挑战性的场景中优于先前的无模型强化学习方法，包括高雷诺数流场以及训练期间未见过的流场。我们发现，PINO-PC 在体速度雷诺数为 15,000 的条件下实现了 39.0% 的减阻效果，比以往的流体控制方法高出 32% 以上。

    arXiv:2510.03360v2 Announce Type: replace-cross  Abstract: Assessing turbulence control effects for wall friction numerically is a significant challenge since it requires expensive simulations of turbulent fluid dynamics. We instead propose an efficient deep reinforcement learning (RL) framework for modeling and control of turbulent flows. It is model-based RL for predictive control (PC), where both the policy and the observer models for turbulence control are learned jointly using Physics Informed Neural Operators (PINO), which are discretization invariant and can capture fine scales in turbulent flows accurately. Our PINO-PC outperforms prior model-free reinforcement learning methods in various challenging scenarios where the flows are of high Reynolds numbers and unseen, i.e., not provided during model training. We find that PINO-PC achieves a drag reduction of 39.0\% under a bulk-velocity Reynolds number of 15,000, outperforming previous fluid control methods by more than 32\%.
    
[^306]: PSG-Agent：面向基于大语言模型智能体的个性化安全防护栏

    PSG-Agent: Personalized Safety Guardrails for LLM-based Agents

    [https://arxiv.org/abs/2509.23614](https://arxiv.org/abs/2509.23614)

    PSG-Agent是一个面向工具使用型LLM智能体的个性化安全防护系统，通过结合基于用户画像的输入防护与计划授权机制，有效阻止未授权写入操作，同时几乎不影响任务完成率。

    

    当用户要求智能体安排每月转账时，智能体可能会提议立即支付正确金额。我们提出了PSG-Agent，这是一个面向使用工具的智能体的防护机制。其输入防护器利用用户画像和对话历史来决定是否接受每个请求，而计划授权（PA）机制检查每个提议的写入操作是否在已批准的计划范围内。我们引入了一个包含2,900个合成案例的基准测试，每个案例将请求、用户画像和对话历史与准入决策相配对。在400个案例上，提供用户画像使输入防护器的拒绝F1分数从0.484提升至0.836。在156个已接受请求的成对运行实验中（使用固定用户画像和编译后的合约），盲测的模型评判者发现：关闭PA时标记了17个请求存在未授权写入，而开启PA时仅标记8个。在132个标记为“允许”的已接受请求中，严格完成率变化仅为-1.5个百分点（95%置信区间为-7.7至+4.6）。在开启PA的情况下，GPT-4o没有分发任何超出计划的写入操作。

    arXiv:2509.23614v2 Announce Type: replace  Abstract: An agent asked to schedule a monthly transfer may instead propose an immediate payment of the correct amount. We present PSG-Agent, a guard for tool-using agents. Its Input Guard decides whether to admit each request using the user profile and conversation history, and Plan Authorization (PA) checks whether each proposed write falls within an approved plan. We introduce a benchmark of 2,900 synthetic cases, each pairing a request, profile and conversation history with an admission decision. On 400 cases, supplying the profile raised the Input Guard's refusal F1 from 0.484 to 0.836. In paired runs of 156 admitted requests with fixed profiles and compiled contracts, blinded model judges flagged unauthorized writes on 17 requests with PA off and 8 with PA on. Among 132 admitted requests labeled Allow, strict completion changed by -1.5 percentage points (95% CI -7.7 to +4.6). With PA on, no out-of-plan write was dispatched under GPT-4o o
    
[^307]: AutiHero：让家长参与为自闭症儿童创作个性化、多路径社交故事

    AutiHero: Engaging Parents in Creating Personalized, Multi-path Social Narratives for Autistic Children

    [https://arxiv.org/abs/2509.17608](https://arxiv.org/abs/2509.17608)

    AutiHero是一个基于生成式AI的社交故事系统，帮助家长为自闭症儿童创作个性化的多路径故事，使亲子共读时能共同探索不同行为选择及其后果，有助于促进日常情境讨论与家长反思。

    

    面向自闭症儿童的社交故事以明确且结构化的形式呈现日常社交情境，使原本不成文的社交规范变得更加具体。然而，社交故事通常是线性的，且个性化定制十分费力，限制了探索同一情境在不同回应下可能如何展开的机会。我们提出了AutiHero，一个基于生成式AI的社交故事系统，它支持家长针对孩子遇到的具体日常情境创作个性化、多路径的故事，并使亲子能够在共读过程中共同探索行为选择及其后果。一项为期两周、涉及16对自闭症儿童-家长组合的实地部署研究表明，家长们积极与孩子共同创作、改编和阅读故事，表明此类故事有潜力促进对日常情境的讨论以及家长的反思。我们的工作为真实情境化的文本+图像（摘要原文在此处截断）

    arXiv:2509.17608v4 Announce Type: replace-cross  Abstract: Social narratives for autistic children present everyday social situations in explicit and structured forms, making otherwise unwritten social norms more concrete. Social narratives, however, are often linear and effortful to personalize, limiting opportunities to explore how the same situation may unfold through different responses. We present AutiHero, a generative AI-based social narrative system, which supports parents to create personalized, multi-path stories about specific everyday situations their children encounter, while enabling them to explore behavioral choices and consequences together in reading. A two-week deployment study with 16 autistic child-parent dyads showed that parents actively created, adapted, and read stories with their children, suggesting the potential of such stories to facilitate discussion of everyday situations and parental reflection. Our work contributes to real-world-contextualized text+imag
    
[^308]: GPO：从关键步骤学习以改进大语言模型推理

    GPO: Learning from Critical Steps to Improve LLM Reasoning

    [https://arxiv.org/abs/2509.16456](https://arxiv.org/abs/2509.16456)

    提出了一种新颖的微调策略GPO，通过识别并针对性优化推理轨迹中的关键步骤，而非将轨迹视为整体，从而更有效地提升大语言模型的多步推理能力。

    

    大语言模型在各个领域中的应用日益广泛，在不同任务上展现出令人印象深刻的潜力。近期，推理型大语言模型被提出，旨在提升大语言模型解决复杂问题的“推理”或“思考”能力。尽管推理型大语言模型已取得了令人瞩目的成果，但如何增强大语言模型的多步推理能力仍然是一个重大挑战。现有的优化方法虽然推动了大语言模型推理能力的发展，但它们通常将推理轨迹视为一个整体，而未考虑轨迹中潜在的关键步骤。在本文中，我们提出了引导性关键优化，这是一种新颖的微调策略，深入分析推理过程以实现更有效的改进。GPO首先识别推理轨迹中的“关键步骤”——即模型必须谨慎处理才能成功解决问题的关键节点（摘要在此处被截断）。

    arXiv:2509.16456v4 Announce Type: replace  Abstract: Large language models (LLMs) are increasingly used in various domains, showing impressive potential on different tasks. Recently, reasoning LLMs have been proposed to improve the \textit{reasoning} or \textit{thinking} capabilities of LLMs to solve complex problems. Despite the promising results of reasoning LLMs, enhancing the multi-step reasoning capabilities of LLMs still remains a significant challenge. While existing optimization methods have advanced the LLM reasoning capabilities, they often treat reasoning trajectories as a whole, without considering the underlying critical steps within the trajectory. In this paper, we introduce \textbf{G}uided \textbf{P}ivotal \textbf{O}ptimization (GPO), a novel fine-tuning strategy that dives into the reasoning process to enable more effective improvements. GPO first identifies the `critical step' within a reasoning trajectory - a point that the model must carefully proceed to succeed at 
    
[^309]: 面向长视频生成的上下文混合

    Mixture of Contexts for Long Video Generation

    [https://arxiv.org/abs/2508.21058](https://arxiv.org/abs/2508.21058)

    该论文提出了一种可学习的稀疏注意力路由模块MoC，将长视频生成转化为内部信息检索任务，通过让每个查询动态选择关键上下文片段并进行因果路由，解决了扩散Transformer在长序列上的二次方成本瓶颈，从而在长视频中保持身份和动作的一致性。

    

    长视频生成从根本上是一个长上下文记忆问题：模型必须在长距离范围内保留并检索显著事件，而不发生崩溃或漂移。然而，将扩散Transformer扩展到生成长上下文视频受到自注意力二次方成本的根本性限制，这使得长序列的内存和计算变得难以处理且难以优化。我们将长上下文视频生成重新表述为一个内部信息检索任务，并提出了一种简单、可学习的稀疏注意力路由模块——上下文混合，作为有效的长期记忆检索引擎。在MoC中，每个查询动态选择少量信息丰富的片段以及强制性锚点（如字幕、局部窗口）进行关注，并通过因果路由防止回路闭合。随着数据规模的扩大和路由的逐步稀疏化，模型将计算资源分配给显著的历史信息，从而保持身份、动作和（摘要在此处截断）……

    arXiv:2508.21058v4 Announce Type: replace-cross  Abstract: Long video generation is fundamentally a long context memory problem: models must retain and retrieve salient events across a long range without collapsing or drifting. However, scaling diffusion transformers to generate long-context videos is fundamentally limited by the quadratic cost of self-attention, which makes memory and computation intractable and difficult to optimize for long sequences. We recast long-context video generation as an internal information retrieval task and propose a simple, learnable sparse attention routing module, Mixture of Contexts (MoC), as an effective long-term memory retrieval engine. In MoC, each query dynamically selects a few informative chunks plus mandatory anchors (caption, local windows) to attend to, with causal routing that prevents loop closures. As we scale the data and gradually sparsify the routing, the model allocates compute to salient history, preserving identities, actions, and 
    
[^310]: LDBPNT：基于Dempster-Shafer证据理论的异质框架开放世界信息融合的可学习主导信念保持否定变换

    LDBPNT: Learnable dominant belief-preserving negation transformation for heterogeneous frames open-world information fusion based on Dempster-Shafer theory of evidence

    [https://arxiv.org/abs/2508.08075](https://arxiv.org/abs/2508.08075)

    该论文提出LDBPNT方法，通过从小规模标注数据中学习保持比率的主导信念保持否定变换，解决了Dempster-Shafer证据理论中因数据孤岛导致的异质框架开放世界信息融合问题，并有效应对了Zadeh反例。

    

    现有的Dempster-Shafer理论融合方法通常假设统一的识别框架，忽视了由数据孤岛引起的框架异质性问题。我们提出了一种用于局部开放世界信息融合的可学习主导信念保持否定变换方法（LDBPNT）。LDBPNT建立了框架异质性的形式化判定准则，并通过基于否定的变换和主导信念保持来对齐有效框架，其中保持比率从小规模标注验证集中学习得到。我们证明了BPA（基本概率指派）的有效性与质量保持性、向后兼容性以及本质冲突的消除。在真实世界数据集上的实验表明，该方法具有竞争力的分类性能，并能有效解决Zadeh反例问题。

    arXiv:2508.08075v2 Announce Type: replace  Abstract: Existing Dempster Shafer theory fusion methods typically assume a common frame of discernment, overlooking frame heterogeneity arising from data silos. We propose Learnable Dominant Belief-Preserving Negation Transformation (LDBPNT) for locally open-world information fusion. LDBPNT establishes a formal criterion for frame heterogeneity and aligns effective frames through negation-based transformation and dominant belief preservation, with a preservation ratio learned from a small labeled validation set. We prove BPA validity and mass preservation, backward compatibility, and essential conflict elimination. Experiments on real-world datasets demonstrate competitive classification performance and the ability to address Zadeh's counterexample.
    
[^311]: Traffic-R1：强化大语言模型为交通信号控制系统带来类人推理

    Traffic-R1: Reinforced LLMs Bring Human-Like Reasoning to Traffic Signal Control Systems

    [https://arxiv.org/abs/2508.02344](https://arxiv.org/abs/2508.02344)

    Traffic-R1是一个30亿参数的强化大语言模型基础模型，为交通信号控制带来类人推理能力，实现了零样本泛化、移动芯片边缘部署和可解释的多路口协调，并已在生产环境中实际应用。

    

    我们提出了Traffic-R1，一个具有类人推理能力的30亿参数基础模型，用于交通信号控制（TSC）。该模型通过在模拟交通环境中进行自我探索、并在专家指导下对大语言模型进行迭代强化训练而开发。与传统强化学习和近期基于大语言模型的方法相比，Traffic-R1具有三大主要优势：零样本泛化能力，通过利用内部交通控制策略和推理，无需更改即可迁移到新道路网络和分布外事件；紧凑的30亿参数设计，支持在移动级芯片上进行实时推理以实现边缘部署；以及可解释的交通信号控制过程，可通过通信和异步通信网络实现多路口协调。大量基准测试表明，Traffic-R1超越了强大的基线模型和需要大量训练的强化学习控制器。在生产环境中，该模型现已管理着影响超过55,000（原文截断）的信号。

    arXiv:2508.02344v3 Announce Type: replace  Abstract: We introduce Traffic-R1, a 3B-parameter foundation model with human-like reasoning for Traffic signal control (TSC), developed via self-exploration and iterative reinforcement of LLM with expert guidance in a simulated traffic environment. Compared with traditional reinforcement learning and recent LLM-based methods, Traffic-R1 offers three main advantages: zero-shot generalization, transferring unchanged to new road networks and out-of-distribution incidents by leveraging internal traffic-control policies and reasoning; a compact 3B-parameter design that supports real-time inference on mobile-class chips for edge deployment; and an explainable TSC process that enables multi-intersection coordination through communication and an asynchronous communication network. Extensive benchmarks show Traffic-R1 outperforms strong baselines and training-intensive RL controllers. In production, the model now manages signals affecting over 55,000 
    
[^312]: LENS：利用中间层答案概率在多个语言模型中进行选择

    LENS: Choosing Among Language Models with Intermediate-Layer Answer Probabilities

    [https://arxiv.org/abs/2507.23167](https://arxiv.org/abs/2507.23167)

    LENS 方法通过在语言模型中间层的答案概率上拟合线性分类器来从多个模型中选择最佳答案，虽然相比仅用最终层分布有小幅提升，但并未可靠地超越简单的概率平均或最强的单一模型。

    

    LENS 通过为每个语言模型拟合一个基于跨层 logit-lens 答案概率的线性分类器，来估计其最终答案是否正确，从而在多个语言模型给出的答案中进行选择。作者测试了中间层信息是否有助于在三个模型和四个二元推理任务上进行模型选择。使用 Adam 训练时，LENS 达到了 79.58% 的平均准确率，而将最终分布每次读取重复一次则达到了 80.00%。在探索性的正则化拟合中，使用所有层的分布得分为 79.50%，而仅使用最终分布为 78.05%，增益主要体现在 ProofWriter 任务上。跨层跟踪所选标签的概率得分为 80.35%，而仅使用其匹配的最终概率为 79.15%。然而，其准确率与概率平均方法（79.80%）或最强的单一模型 Mistral-7B（80.65%）相比并没有可靠的差异。作者还证明了一个理论结果：对答案列的任何排列都保持不变的线性分数必然是常数。（注：原摘要在此处被截断）

    arXiv:2507.23167v2 Announce Type: replace-cross  Abstract: LENS selects among answers from several language models by fitting, for each model, a linear classifier on logit-lens answer probabilities across layers to estimate whether its final answer is correct. I test whether intermediate layers aid selection across three models and four binary reasoning tasks. Trained with Adam, LENS reached 79.58% mean accuracy, while repeating the final distribution once per readout reached 80.00%. In exploratory regularized fits, all distributions scored 79.50% versus 78.05% for the final distribution, with gains mainly on ProofWriter. Tracking the chosen label's probability across layers scored 80.35%, versus 79.15% for its matched final probability alone. Its accuracy did not differ reliably from probability averaging (79.80%) or from Mistral-7B (80.65%), the strongest single model. I prove that a linear score invariant to every permutation of the answer columns must be constant. Exchanging True a
    
[^313]: PGT-I：通过内存高效的分布式训练扩展时空图神经网络

    PGT-I: Scaling Spatiotemporal GNNs with Memory-Efficient Distributed Training

    [https://arxiv.org/abs/2507.11683](https://arxiv.org/abs/2507.11683)

    提出了PGT-I框架，通过索引批处理和分布式索引批处理等内存高效策略，实现了时空图神经网络在大规模数据集上的可扩展分布式训练。

    

    时空图神经网络（ST-GNNs）是建模空间和时间数据依赖关系的强大工具。然而，由于内存限制，它们的应用主要局限于小规模数据集。虽然分布式训练提供了一种解决方案，但当前的框架缺乏对时空模型的支持，并且忽视了时空数据的特性。基于对大规模工作负载的扩展研究，我们提出了PyTorch Geometric Temporal Index（PGT-I），它是PyTorch Geometric Temporal的一个扩展，集成了分布式数据并行训练以及两种新颖的策略：索引批处理和分布式索引批处理。我们的索引技术利用时空结构在运行时动态构建快照，显著降低了内存开销，而分布式索引批处理进一步扩展了这一方法，实现了跨多个GPU的可扩展处理。我们的技术使首次……

    arXiv:2507.11683v4 Announce Type: replace-cross  Abstract: Spatiotemporal graph neural networks (ST-GNNs) are powerful tools for modeling spatial and temporal data dependencies. However, their applications have been limited primarily to small-scale datasets because of memory constraints. While distributed training offers a solution, current frameworks lack support for spatiotemporal models and overlook the properties of spatiotemporal data. Informed by a scaling study on a large-scale workload, we present PyTorch Geometric Temporal Index (PGT-I), an extension to PyTorch Geometric Temporal that integrates distributed data parallel training and two novel strategies: index-batching and distributed-index-batching. Our index techniques exploit spatiotemporal structure to construct snapshots dynamically at runtime, significantly reducing memory overhead, while distributed-index-batching extends this approach by enabling scalable processing across multiple GPUs. Our techniques enable the firs
    
[^314]: COCA：通过纠正性互补实现测试时适应的跨模型协作

    COCA: Cross-Model Collaboration for Test-Time Adaptation via Corrective Complementarity

    [https://arxiv.org/abs/2506.23724](https://arxiv.org/abs/2506.23724)

    提出COCA跨模型协作框架，发现测试时适应中不同规模的模型（如Mobile-ViT与ViT-Base）可通过纠正性互补知识相互协作，突破单模型适应的局限。

    

    测试时适应（TTA）通过在线无监督学习将给定模型适应于可能存在域偏移的测试域数据，取得了令人瞩目的成果。然而，现有方法主要聚焦于单模型适应，限制了其克服模型特定约束的能力。在本工作中，我们研究了一个有趣的问题：跨模型知识如何影响TTA过程？我们的发现表明，在TTA的在线无监督设置中，每个模型都可以为其他模型提供互补知识，即使模型规模存在巨大差异。例如，像Mobile-ViT（1060万参数）这样的小模型可以与像ViT-Base（8660万参数）这样的大模型有效协作。鉴于此，我们提出了COCA，一个广泛适用于TTA的跨模型协作框架，其主要由两个关键策略构成。1）协同适应策略自适应地整合纠正性互补知识

    arXiv:2506.23724v3 Announce Type: replace-cross  Abstract: Test-time adaptation (TTA) adapts a given model to testing domain data with potential domain shifts through online unsupervised learning, yielding impressive results. However, existing methods primarily focus on single-model adaptation, restricting their capacity to overcome model-specific constraints. In this work, we investigate an intriguing question: how does cross-model knowledge influence the TTA process? Our findings reveal that, in TTA's online unsupervised setting, each model can provide complementary knowledge to the others, even when there are substantial differences in model sizes. For instance, a smaller model like Mobile-ViT (10.6M parameters) can effectively cooperate with a larger model like ViT-Base (86.6M parameters). In light of this, we propose COCA, a widely applicable cross-model collaboration framework for TTA, which mainly consists of two key strategies. 1) Co-adaptation adaptively integrates corrective 
    
[^315]: EthosGPT：谁的价值观念引导技术变革？文化表征、语言模型更新与创造性破坏

    EthosGPT: Whose Values Guide Technological Change? Cultural Representation, Language-Model Updates, and Creative Destruction

    [https://arxiv.org/abs/2504.09861](https://arxiv.org/abs/2504.09861)

    该论文提出 EthosGPT，将语言模型反映的公众价值观嵌入阿吉翁-豪伊特创造性破坏模型，揭示模型更新可能改变 AI 对文化态度的呈现，进而影响创新资助与工人援助之间的资源分配决策。

    

    诺贝尔奖得主菲利普·阿吉翁与彼得·豪伊特解释了当新技术取代旧技术时，创造性破坏如何维持经济增长。当一台新机器提高了生产率却使工人失业时，社会面临效率与公平的经典问题。社会应如何在创新与工人援助之间分配资源？为了解社区的优先事项，公共和私人资助者可能会咨询语言模型。然而，即使居民的观点保持不变，一次模型更新也可能改变人工智能对居民态度的呈现。那么，究竟是谁的价值观在引导技术变革？EthosGPT 扩展了阿吉翁-豪伊特模型，将语言模型感知到的优先事项与两项资助决策联系起来：一个基金先在创新与工人援助之间分配资源，再将研究支出在雇佣补贴与联合项目之间进行划分。其选择会影响企业创新的速度和工人再就业恢复的速度。作者将两个语言模型版本的输出与 64 个国家的世界价值观调查数据进行对比。

    arXiv:2504.09861v2 Announce Type: replace-cross  Abstract: Nobel laureates Philippe Aghion and Peter Howitt explain how creative destruction sustains growth as new technologies replace old ones. When a new machine raises productivity but displaces workers, society faces a classic question of efficiency and equity. How should society divide resources between innovation and worker assistance? To gauge community priorities, public and private funders may consult a language model. An update can change how AI portrays residents even when their views stay the same. Whose values then guide technological change? EthosGPT extends the Aghion-Howitt model by linking perceived priorities to two funding decisions. A fund divides resources between innovation and worker assistance, then splits research spending between hiring subsidies and joint projects. Its choices affect how quickly firms innovate and workers recover. We compare two language-model releases with World Values Survey responses in 64 
    
[^316]: 通用奖励建模的推理时扩展

    Inference-Time Scaling for Generalist Reward Modeling

    [https://arxiv.org/abs/2504.02495](https://arxiv.org/abs/2504.02495)

    该论文提出通过逐点生成式奖励建模（GRM）和自原则批判调优（SPCT）学习方法，实现通用奖励模型的推理时可扩展性，从而利用更多推理计算为LLM提供更准确、通用的奖励信号。

    

    强化学习（RL）已被广泛应用于大规模语言模型（LLM）的后训练中。最近，通过RL激发LLM的推理能力表明，*合适的学习方法可以实现有效的推理时扩展*。RL的一个关键挑战在于，在可验证问题或人工规则之外的各种领域中，为LLM获取准确的奖励信号。在这项工作中，我们研究如何利用更多的推理计算来改进面向通用查询的奖励建模（RM），即**通用奖励模型的推理时扩展**，并进一步研究如何通过合适的学习方法提升性能-计算扩展的有效性。在RM方法方面，我们采用逐点生成式奖励建模（GRM），以实现对不同输入类型的灵活性以及推理时扩展的潜力。在学习方法方面，我们提出了自原则批判调优（SPCT）……

    arXiv:2504.02495v4 Announce Type: replace-cross  Abstract: Reinforcement learning (RL) has been widely adopted in post-training for large language models (LLMs) at scale. Recently, the incentivization of reasoning capabilities in LLMs from RL indicates that $\textit{proper learning methods could enable effective inference-time scalability}$. A key challenge of RL is to obtain accurate reward signals for LLMs in various domains beyond verifiable questions or artificial rules. In this work, we investigate how to improve reward modeling (RM) with more inference compute for general queries, i.e. the $\textbf{inference-time scalability of generalist RM}$, and further, how to improve the effectiveness of performance-compute scaling with proper learning methods. For the RM approach, we adopt pointwise generative reward modeling (GRM) to enable flexibility for different input types and potential for inference-time scaling. For the learning method, we propose Self-Principled Critique Tuning (SP
    
[^317]: StableToolBench-MirrorAPI：将工具环境建模为7000多个真实世界API的镜像

    StableToolBench-MirrorAPI: Modeling Tool Environments as Mirrors of 7,000+ Real-World APIs

    [https://arxiv.org/abs/2503.20527](https://arxiv.org/abs/2503.20527)

    提出MirrorAPI框架，通过监督微调和思维链推理训练专门的LLM来模拟7000多个真实API的响应，为工具学习基准测试提供准确且稳定的工具环境模拟。

    

    大型语言模型（LLM）的快速发展激发了对工具学习的浓厚兴趣，即通过外部工具增强LLM以解决复杂任务。然而，现有的工具环境在平衡稳定性、可扩展性和真实性方面面临挑战，尤其是对于基准测试而言。为解决这一问题，我们提出了MirrorAPI，这是一个新颖的框架，它训练专门的LLM来准确模拟真实的API响应，有效地充当工具环境的“镜像”。我们利用来自7000多个API的请求-响应对构建的全面数据集，采用监督微调和思维链推理来提高模拟保真度。MirrorAPI相比最先进的方法实现了更优的准确性和稳定性，这通过其在新构建的MirrorAPI-Bench上的表现以及其与StableToolBench的集成得到了证明。

    arXiv:2503.20527v2 Announce Type: replace-cross  Abstract: The rapid advancement of large language models (LLMs) has spurred significant interest in tool learning, where LLMs are augmented with external tools to tackle complex tasks. However, existing tool environments face challenges in balancing stability, scalability, and realness, particularly for benchmarking purposes. To address this problem, we propose MirrorAPI, a novel framework that trains specialized LLMs to accurately simulate real API responses, effectively acting as "mirrors" to tool environments. Using a comprehensive dataset of request-response pairs from 7,000+ APIs, we employ supervised fine-tuning and chain-of-thought reasoning to enhance simulation fidelity. MirrorAPI achieves superior accuracy and stability compared to state-of-the-art methods, as demonstrated by its performance on the newly constructed MirrorAPI-Bench and its integration into StableToolBench.
    
[^318]: 用于平衡多模态信息获取的自适应单模态调节

    Adaptive Unimodal Regulation for Balanced Multimodal Information Acquisition

    [https://arxiv.org/abs/2503.18595](https://arxiv.org/abs/2503.18595)

    该论文提出InfoReg方法，通过在多模态学习的黄金学习窗口期间减缓信息充足模态的信息获取速度，来促进信息不足模态的信息获取，从而实现多模态间平衡的信息获取。

    

    幼儿期的感官训练对人类发展至关重要。受这一认知现象的启发，我们观察到早期训练阶段对于多模态学习过程同样重要，在此阶段数据集信息会被快速获取。我们将这一阶段称为黄金学习窗口。然而，根据我们的观察，多模态学习中的这一黄金学习窗口往往被信息充足的模态所主导，这反过来抑制了信息不足模态的信息获取。为了解决这一问题，我们提出了信息获取调节方法，这是一种旨在平衡各模态之间信息获取的方法。具体而言，InfoReg在黄金学习窗口期间减缓信息充足模态的信息获取过程，从而能够促进信息不足模态的信息获取。这种调节能够使……

    arXiv:2503.18595v2 Announce Type: replace-cross  Abstract: Sensory training during the early ages is vital for human development. Inspired by this cognitive phenomenon, we observe that the early training stage is also important for the multimodal learning process, where dataset information is rapidly acquired. We refer to this stage as the prime learning window. However, based on our observation, this prime learning window in multimodal learning is often dominated by information-sufficient modalities, which in turn suppresses the information acquisition of information-insufficient modalities. To address this issue, we propose Information Acquisition Regulation (InfoReg), a method designed to balance information acquisition among modalities. Specifically, InfoReg slows down the information acquisition process of information-sufficient modalities during the prime learning window, which could promote information acquisition of information-insufficient modalities. This regulation enables a
    
[^319]: Grams：具有自适应动量缩放的梯度下降

    Grams: Gradient Descent with Adaptive Momentum Scaling

    [https://arxiv.org/abs/2412.17107](https://arxiv.org/abs/2412.17107)

    Grams 优化器从当前梯度获取更新方向、从 Adam 更新获取更新幅度，被证明是 Adam 幅度几何下的归一化最速下降，并在显式步长阈值内单步性能优于 Cautious Adam 与 Adam。

    

    当自适应优化器的动量与当前梯度在同一坐标上的符号不一致时，Adam 会沿着动量的方向“上坡”移动，而 Cautious 优化器则会停止移动。我们研究了第三种选择——具有自适应动量缩放的梯度下降（Grams），它从当前梯度中获取每个坐标的更新方向，并从 Adam 更新中获取其更新幅度。我们证明，Grams 是 Adam 幅度几何下的归一化最速下降：在所有使每个坐标的移动量不超过 Adam 的更新中，它最大化了损失的一阶下降，无论在离散时间还是连续时间下均成立。当步长低于一个与动量和梯度冲突程度成正比的显式阈值时，从同一状态出发，Grams 的一步优化所达到的损失低于 Cautious Adam 的一步优化，而后者又优于 Adam；该常数是不可改进的，且对于完整的优化轨迹并不存在这样的排序关系。一种动量截断……

    arXiv:2412.17107v4 Announce Type: replace-cross  Abstract: When the momentum of an adaptive optimizer and the current gradient disagree in sign on a coordinate, Adam follows the momentum uphill and Cautious optimizers stop moving. We study a third option, Gradient Descent with Adaptive Momentum Scaling (Grams), which takes the direction of each coordinate from the current gradient and its magnitude from the Adam update. We show that Grams is normalized steepest descent in the geometry of the Adam magnitudes: among all updates that move every coordinate by at most as much as Adam, it maximizes the first-order decrease of the loss, in discrete and in continuous time. From a common state, one step of Grams reaches a lower loss than one step of Cautious Adam, which in turn beats Adam, whenever the step size is below an explicit threshold proportional to the conflict between momentum and gradient; the constant is unimprovable, and no such ordering holds for whole trajectories. A momentum-tr
    
[^320]: VideoGen-of-Thought（思维式视频生成）：以最少人工干预逐步生成多镜头视频

    VideoGen-of-Thought: Step-by-step generating multi-shot video with minimal manual intervention

    [https://arxiv.org/abs/2412.02259](https://arxiv.org/abs/2412.02259)

    提出 VideoGen-of-Thought（VGoT）框架，仅需一句用户提示即可通过动态故事线建模等系统性方法，自动生成叙事连贯、视觉一致的多镜头视频，大幅减少人工干预。

    

    当前的视频生成模型擅长生成短片段，但由于视觉动态不连贯和故事线破碎，无法生成连贯的多镜头叙事。现有解决方案要么依赖大量的人工脚本编写/编辑，要么优先考虑单镜头保真度而牺牲跨场景连续性，限制了其在电影类内容中的实用性。我们提出了 VideoGen-of-Thought（VGoT），这是一个逐步式的框架，仅需一句话即可自动合成多镜头视频，通过系统性地解决三个核心挑战：（1）叙事碎片化：现有方法缺乏结构化的故事叙述。我们提出动态故事线建模，将用户提示转化为简洁的镜头草稿，然后将其扩展为跨越五个领域（角色动态、背景连续性、关系演变、镜头运动和 HDR 光照）的详细规范，并通过自我验证确保逻辑上的持续推进。（2）视觉不一致性……（摘要在此处截断）

    arXiv:2412.02259v4 Announce Type: replace-cross  Abstract: Current video generation models excel at short clips but fail to produce cohesive multi-shot narratives due to disjointed visual dynamics and fractured storylines. Existing solutions either rely on extensive manual scripting/editing or prioritize single-shot fidelity over cross-scene continuity, limiting their practicality for movie-like content. We introduce VideoGen-of-Thought (VGoT), a step-by-step framework that automates multi-shot video synthesis from a single sentence by systematically addressing three core challenges: (1) Narrative fragmentation: Existing methods lack structured storytelling. We propose dynamic storyline modeling, which turns the user prompt into concise shot drafts and then expands them into detailed specifications across five domains (character dynamics, background continuity, relationship evolution, camera movements, and HDR lighting) with self-validation to ensure logical progress. (2) Visual incons
    
[^321]: 用于零样本定制化图像生成的扩散自蒸馏

    Diffusion Self-Distillation for Zero-Shot Customized Image Generation

    [https://arxiv.org/abs/2411.18616](https://arxiv.org/abs/2411.18616)

    提出扩散自蒸馏方法，利用预训练文本到图像模型的上下文生成能力和视觉-语言模型自动构建大规模配对数据集，将模型微调为文本+图像到图像模型，从而实现零样本的身份保持生成等定制化图像生成任务。

    

    文本到图像扩散模型能够产生令人印象深刻的结果，但对于希望进行细粒度控制的艺术家来说却是令人沮丧的工具。例如，一个常见的用例是在新环境中创建特定实例的图像，即“身份保持生成”。这种设置以及许多其他任务（例如重新打光/重光照）天然适合图像+文本条件的生成模型。然而，缺乏足够的高质量配对数据来直接训练这样的模型。我们提出扩散自蒸馏（Diffusion Self-Distillation），这是一种利用预训练文本到图像模型为其自身生成文本条件图像到图像任务所需数据集的方法。我们首先利用文本到图像扩散模型的上下文生成能力来创建图像网格，并借助视觉-语言模型筛选整理出一个大型配对数据集。然后，我们使用整理好的配对数据集将文本到图像模型微调为文本+图像到图像模型。我们展示……

    arXiv:2411.18616v2 Announce Type: replace-cross  Abstract: Text-to-image diffusion models produce impressive results but are frustrating tools for artists who desire fine-grained control. For example, a common use case is to create images of a specific instance in novel contexts, i.e., "identity-preserving generation". This setting, along with many other tasks (e.g., relighting), is a natural fit for image+text-conditional generative models. However, there is insufficient high-quality paired data to train such a model directly. We propose Diffusion Self-Distillation, a method for using a pre-trained text-to-image model to generate its own dataset for text-conditioned image-to-image tasks. We first leverage a text-to-image diffusion model's in-context generation ability to create grids of images and curate a large paired dataset with the help of a Visual-Language Model. We then fine-tune the text-to-image model into a text+image-to-image model using the curated paired dataset. We demons
    
[^322]: 隐私保护的动态产品组合选择

    Privacy-Preserving Dynamic Assortment Selection

    [https://arxiv.org/abs/2410.22488](https://arxiv.org/abs/2410.22488)

    本文提出一种基于MNL赌臂模型的隐私保护动态产品组合选择框架，通过为MNL赌臂量身定制的新型目标扰动技术将校准噪声注入用户效用估计，严格证明该策略满足联合差分隐私并达到接近最优的遗憾界。

    

    随着对个性化产品组合推荐需求的日益增长，对数据隐私的担忧也不断加剧，凸显出对有效隐私保护策略的迫切需求。本文提出了一种基于多项Logit（MNL）赌臂模型的隐私保护动态产品组合选择新框架。我们的方法采用扰动上置信界方法，将校准噪声融入用户效用估计中，在确保强健隐私保护的同时平衡探索与利用。我们严格证明了该策略满足联合差分隐私（JDP），相比传统差分隐私，JDP更适合动态环境，能够有效缓解推断攻击的风险。这一分析建立在一种为MNL赌臂模型量身定制的新型目标扰动技术之上，该技术本身也具有独立的研究价值。在理论方面，我们推导出了接近最优的遗憾界……

    arXiv:2410.22488v2 Announce Type: replace-cross  Abstract: With the growing demand for personalized assortment recommendations, concerns over data privacy have intensified, highlighting the urgent need for effective privacy-preserving strategies. This paper presents a novel framework for privacy-preserving dynamic assortment selection using the multinomial logit (MNL) bandits model. Our approach employs a perturbed upper confidence bound method, integrating calibrated noise into user utility estimates to balance between exploration and exploitation while ensuring robust privacy protection. We rigorously prove that our policy satisfies Joint Differential Privacy (JDP), which better suits dynamic environments than traditional differential privacy, effectively mitigating inference attack risks. This analysis is built upon a novel objective perturbation technique tailored for MNL bandits, which is also of independent interest. Theoretically, we derive a near-optimal regret bound of $\tilde
    
[^323]: LOGO——通过高效偏好优化实现长上下文对齐

    LOGO -- Long cOntext aliGnment via efficient preference Optimization

    [https://arxiv.org/abs/2410.18533](https://arxiv.org/abs/2410.18533)

    该论文提出LOGO训练策略，首次将偏好优化引入长上下文对齐，以高效地提升长上下文模型的生成能力。

    

    长上下文模型（LCMs）在便捷且有效地处理长输入序列（甚至超过1亿个token）方面展现出巨大潜力。尽管已取得显著进展，近期研究指出LCMs能够准确定位上下文中token级别的显著信息。然而，这些LCMs的生成性能远不能令人满意，可能产生错位的响应，例如幻觉。为了增强LCMs的生成能力，现有工作研究了预训练和指令微调中数据规模与质量的影响。虽然取得了有意义的改进，但先前的方法在有效性或效率方面仍存在不足。本文提出了LOGO（Long cOntext aliGnment via efficient preference Optimization，通过高效偏好优化实现长上下文对齐），这是一种首次将偏好优化引入长上下文对齐的训练策略。为了克服由...导致的GPU显存瓶颈问题（原文在此处截断）

    arXiv:2410.18533v2 Announce Type: replace-cross  Abstract: Long-context models~(LCMs) have shown great potential in processing long input sequences~(even more than 100M tokens) conveniently and effectively. With significant progress, recent research has pointed out that LCMs can accurately locate token-level salient information within the context. Yet, the generation performance of these LCMs is far from satisfactory and might result in misaligned responses, such as hallucinations. To enhance the generation capability of LCMs, existing works have investigated the effects of data size and quality for both pre-training and instruction tuning. Though achieving meaningful improvement, previous methods fall short in either effectiveness or efficiency. In this paper, we introduce LOGO~(Long cOntext aliGnment via efficient preference Optimization), a training strategy that first introduces preference optimization for long-context alignment. To overcome the GPU memory-bound issue caused by the
    
[^324]: HLM-Cite：基于文本的科学引用预测的混合语言模型工作流

    HLM-Cite: Hybrid Language Model Workflow for Text-based Scientific Citation Prediction

    [https://arxiv.org/abs/2410.09112](https://arxiv.org/abs/2410.09112)

    该论文提出HLM-Cite混合语言模型工作流，通过克服上下文长度限制和隐式逻辑关系两大挑战，利用大语言模型的文本推理能力，实现基于论文间深层逻辑关系而非表面文本相似性的科学引用预测。

    

    引用网络在现代科学中至关重要，预测一篇新论文（查询论文）将引用哪些先前的论文（候选论文）是一个关键问题。然而，论文引用所扮演的角色差异显著，既可以作为基础知识来源，也可以只是表面性的语境提及。区分这些角色需要超越引用网络中简单连边的更深入理解，即把握论文之间的逻辑关系。具备文本推理能力的大语言模型（LLM）的出现为辨别这些关系提供了新的可能性，但存在两大挑战：其一，在实践中，一篇新论文可能需要从海量现有文献中选择引用，这些文献的文本总量超出了LLM的上下文长度；其二，论文之间的逻辑关系是隐式的，直接提示LLM预测引用可能只会产生表面层次的文本相似性匹配，而非更深层次的逻辑推理。在本文中，我们……（原文摘要在此处被截断）

    arXiv:2410.09112v2 Announce Type: replace-cross  Abstract: Citation networks are critical in modern science, and predicting which previous papers (candidates) will a new paper (query) cite is a critical problem. However, the roles of a paper's citations vary significantly, ranging from foundational knowledge basis to superficial contexts. Distinguishing these roles requires a deeper understanding of the logical relationships among papers, beyond simple edges in citation networks. The emergence of LLMs with textual reasoning capabilities offers new possibilities for discerning these relationships, but there are two major challenges. First, in practice, a new paper may select its citations from gigantic existing papers, where the texts exceed the context length of LLMs. Second, logical relationships between papers are implicit, and directly prompting an LLM to predict citations may result in surface-level textual similarities rather than the deeper logical reasoning. In this paper, we in
    
[^325]: OneEdit：一个神经-符号协同的知识编辑系统

    OneEdit: A Neural-Symbolic Collaboratively Knowledge Editing System

    [https://arxiv.org/abs/2409.07497](https://arxiv.org/abs/2409.07497)

    OneEdit是一个结合知识图谱与大语言模型的神经-符号协同知识编辑系统，通过自然语言实现便捷的知识管理，并利用回滚机制处理知识冲突和抵御有毒知识攻击。

    

    知识表示自人工智能诞生以来一直是其核心目标。符号知识图谱（KG）和神经大语言模型（LLM）都可以表示知识。知识图谱提供了高度准确且显式的知识表示，但面临可扩展性问题；而大语言模型提供了广泛的知识覆盖，但会产生巨大的训练成本，并且难以进行精确可靠的知识操作。为此，我们提出了OneEdit，一个使用自然语言进行协同知识编辑的神经-符号原型系统，它借助知识图谱与大语言模型实现易于使用的知识管理。OneEdit由三个模块组成：1）解释器，用于与用户进行自然语言交互；2）控制器，管理来自不同用户的编辑请求，利用带有回滚机制的知识图谱来处理知识冲突并防止有毒知识攻击；3）编辑器，利用来自控制器的知识来（执行编辑操作）……

    arXiv:2409.07497v2 Announce Type: replace  Abstract: Knowledge representation has been a central aim of AI since its inception. Symbolic Knowledge Graphs (KGs) and neural Large Language Models (LLMs) can both represent knowledge. KGs provide highly accurate and explicit knowledge representation, but face scalability issue; while LLMs offer expansive coverage of knowledge, but incur significant training costs and struggle with precise and reliable knowledge manipulation. To this end, we introduce OneEdit, a neural-symbolic prototype system for collaborative knowledge editing using natural language, which facilitates easy-to-use knowledge management with KG and LLM. OneEdit consists of three modules: 1) The Interpreter serves for user interaction with natural language; 2) The Controller manages editing requests from various users, leveraging the KG with rollbacks to handle knowledge conflicts and prevent toxic knowledge attacks; 3) The Editor utilizes the knowledge from the Controller to
    
[^326]: M5：单核苷酸分辨率的细菌全基因组编码器

    M5: A Whole Genome Bacterial Encoder at Single Nucleotide Resolution

    [https://arxiv.org/abs/2407.03392](https://arxiv.org/abs/2407.03392)

    本文提出了一种轻量级线性注意力机制M5，使仅编码器Transformer能在单块A100 GPU上以单核苷酸分辨率处理长达200万核苷酸的细菌全基因组序列，并随序列长度增加展现出稳定且持续提升的性能。

    

    本文描述了一种线性注意力机制，用于扩展仅编码器Transformer（在本报告中称为M5）的上下文长度，使其成为一个在细菌全基因组上预训练的多百万级单核苷酸分辨率基础模型。所使用的线性注意力机制能够紧密地近似完整的二次方注意力机制，并且在键-查询嵌入维度较低的应用场景下具有简单轻量的实现。M5-small模型完全在一块40GB内存的A100 GPU上完成训练和测试，训练时上下文长度可达196K个核苷酸，测试时可达2M个核苷酸。我们对M5-small模型的性能进行了测试，记录到随着细菌全基因组序列长度的增加，模型性能有显著提升，同时证明了所使用的完整多头注意力近似随序列长度增加的稳定性。

    arXiv:2407.03392v2 Announce Type: replace-cross  Abstract: A linear attention mechanism is described to extend the context length of an encoder only transformer, called M5 in this report, to a multi-million single nucleotide resolution foundation model pretrained on bacterial whole genomes. The linear attention mechanism used approximates a full quadratic attention mechanism tightly and has a simple and lightweight implementation for the use case when the key-query embedding dimensionality is low. The M5-small model is entirely trained and tested on one A100 GPU with 40gb of memory up to 196K nucleotides during training and 2M nucleotides during testing. We test the performance of the M5-small model and record notable improvements in performance as whole genome bacterial sequence lengths are increased as well as demonstrating the stability of the full multi-head attention approximation used as sequence length is increased.
    
[^327]: LOLAMEME：逻辑、语言、记忆、机制框架

    LOLAMEME: Logic, Language, Memory, Mechanistic Framework

    [https://arxiv.org/abs/2406.02592](https://arxiv.org/abs/2406.02592)

    提出了LOLAMEME机制框架以评估语言模型在逻辑、记忆和语言潜在结构等方面的能力，并基于该框架设计了混合架构THEX，其在特定任务上的表现优于GPT-2和Hyena。

    

    大型语言模型的性能已以前所未有的深度实现了超越人类的广度。与此同时，语言模型大多是黑盒模型，其性能背后的底层机制主要通过合成任务或机制性方案进行评估。我们扩展了现有的机制性方案，以纳入逻辑、记忆以及语言的细微特征（如潜在结构）。所提出的框架被称为LOLAMEME，我们提供了LOLAMEME的两种实例化：LoLa语言和MeMe语言。随后，我们考虑了两种生成式语言模型架构：基于Transformer的GPT-2和基于卷积的Hyena。我们提出了混合架构THEX，并使用LOLAMEME框架对这三种架构进行比较。THEX在特定任务上优于GPT-2和Hyena。

    arXiv:2406.02592v2 Announce Type: replace-cross  Abstract: The performance of Large Language Models has achieved superhuman breadth with unprecedented depth. At the same time, the language models are mostly black box models and the underlying mechanisms for performance have been evaluated using synthetic or mechanistic schemes. We extend current mechanistic schemes to incorporate Logic, memory, and nuances of Language such as latent structure. The proposed framework is called LOLAMEME and we provide two instantiations of LOLAMEME: LoLa and MeMe languages. We then consider two generative language model architectures: transformer-based GPT-2 and convolution-based Hyena. We propose the hybrid architecture T HEX and use LOLAMEME framework is used to compare three architectures. T HEX outperforms GPT-2 and Hyena on select tasks.
    
[^328]: JADS：一种自监督联合方面发现与摘要生成框架

    JADS: A Framework for Self-supervised Joint Aspect Discovery and Summarization

    [https://arxiv.org/abs/2405.18642](https://arxiv.org/abs/2405.18642)

    该论文提出自监督框架JADS，将方面发现与摘要生成整合为单一一步完成，并通过混合多文档句子及其摘要构建标注数据进行训练，性能优于传统两步基线方法。

    

    为了给文本文档生成包含多个方面或主题的摘要，大多数方法使用聚类或主题建模将相关句子分组，然后为每组生成摘要。这些方法难以对摘要生成和聚类算法进行联合优化。另一方面，基于方面的摘要生成需要预先知道方面信息。我们的解决方案将主题发现和摘要生成整合到单个步骤中。给定文本数据，我们的联合方面发现与摘要算法（JADS）能够在一步中从输入中发现方面并生成主题摘要。我们提出了一个自监督框架，通过首先混合来自多个文档（例如 CNN/DailyMail 文章）的句子作为输入，然后使用混合来源的文章摘要作为标签来构建带标注的数据集。JADS 模型的表现优于两步基线方法。通过预训练，该模型取得了更好的性能。

    arXiv:2405.18642v2 Announce Type: replace  Abstract: To generate summaries that include multiple aspects or topics for text documents, most approaches use clustering or topic modeling to group relevant sentences and then generate a summary for each group. These approaches struggle to optimize the summarization and clustering algorithms jointly. On the other hand, aspect-based summarization requires known aspects. Our solution integrates topic discovery and summarization into a single step. Given text data, our Joint Aspect Discovery and Summarization algorithm (JADS) discovers aspects from the input and generates a summary of the topics, in one step. We propose a self-supervised framework that creates a labeled dataset by first mixing sentences from multiple documents (e.g., CNN/DailyMail articles) as the input and then uses the article summaries from the mixture as the labels. The JADS model outperforms the two-step baselines. With pretraining, the model achieves better performance an
    
[^329]: 基于信念演化网络的等信度规范分解

    Isopignistic Canonical Decomposition via Belief Evolution Network

    [https://arxiv.org/abs/2405.02653](https://arxiv.org/abs/2405.02653)

    本文提出基于信念演化网络的等信度变换，在保持潜在决策结果不变的前提下调整信息粒度，为不确定环境下的统一信息处理提供了清晰可解释的转换框架。

    

    在不确定环境中开发通用的信息处理模型是可解释人工智能发展的基础。Dempster-Shafer证据理论是一种著名且有效的表示认知不确定性的推理方法，它与主观概率理论和可能性理论密切相关。尽管这些理论在某些特定的信念结构下可以相互转换，但目前仍然缺乏清晰且可解释的转换过程，以及统一的信息处理方法。本文旨在从等信度信念函数和超谨慎可迁移信念模型的角度来解决这些问题。首先，我们提出了一种基于信念演化网络的等信度变换，该变换能够在保留潜在决策结果的同时调整信息粒度。

    arXiv:2405.02653v3 Announce Type: replace  Abstract: Developing a general information processing model in uncertain environments is fundamental for the advancement of explainable artificial intelligence. Dempster-Shafer theory of evidence is a well-known and effective reasoning method for representing epistemic uncertainty, which is closely related to subjective probability theory and possibility theory. Although they can be transformed to each other under some particular belief structures, there remains a lack of a clear and interpretable transformation process, as well as a unified approach for information processing. In this paper, we aim to address these issues from the perspectives of isopignistic belief functions and the hyper-cautious transferable belief model. Firstly, we propose an isopignistic transformation based on the belief evolution network. This transformation allows for the adjustment of the information granule while retaining the potential decision outcome. The isopig
    
[^330]: 软偏好优化：将语言模型对齐到专家分布

    Soft Preference Optimization: Aligning Language Models to Expert Distributions

    [https://arxiv.org/abs/2405.00747](https://arxiv.org/abs/2405.00747)

    提出软偏好优化（SPO），一种无需奖励模型的算法，通过“软度”参数控制对齐模型的熵，在将语言模型对齐到专家分布的同时保持输出多样性并避免模式坍塌，且在Bradley-Terry假设下具有收敛到专家奖励softmax分布的理论保证。

    

    诸如DPO之类的偏好优化方法通常会产生过于确定性的对齐模型，降低了输出多样性并增加了模式坍塌的风险。这可能限制受益于多个合理输出的下游应用，例如推理和搜索。我们提出了软偏好优化，这是一种无需奖励模型的算法，通过“软度”参数控制对齐模型的熵。SPO在最小化基于偏好的损失的同时，加入全局KL正则化项，这有助于防止在偏好数据集之外发生不必要的分布偏移。虽然该方法不依赖任何奖励模型假设，但我们提供了理论保证：在Bradley-Terry假设下，该方法收敛于专家奖励上的softmax分布。我们展示了该方法论、理论分析，以及在对齐精度和输出多样性方面的比较优势。

    arXiv:2405.00747v5 Announce Type: replace-cross  Abstract: Preference optimization methods such as DPO often yield aligned models that are overly deterministic, reducing output diversity and increasing the risk of mode collapse. This can limit downstream applications that benefit from multiple plausible outputs, such as reasoning and search. We propose Soft Preference Optimization (SPO), a reward-model-free algorithm that controls entropy of the aligned model through a "softness" parameter. SPO minimizes a preference-based loss together with a global KL regularization term, which helps prevent unwanted distribution shifts outside the preference dataset. While the method does not rely on any reward model assumption, we provide theoretical guarantees that under a Bradley-Terry assumption, it converges to a softmax distribution over the expert rewards. We present the methodology, theoretical analysis, and comparative advantages in alignment precision and output diversity.
    
[^331]: TimeXer：利用外生变量增强变压器进行时间序列预测

    TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables

    [https://arxiv.org/abs/2402.19072](https://arxiv.org/abs/2402.19072)

    本文提出了一个新框架TimeXer，利用外部信息增强变压器对内生变量进行预测，弥补了以往多变量或单变量预测中忽视外生信息的不足。

    

    最近的研究表明，在时间序列预测方面取得了显著的性能。然而，由于现实应用的部分观测性质，仅专注于感兴趣的目标，也就是所谓的内生变量，通常是不足以保证准确预测的。值得注意的是，系统通常记录为多个变量，其中外生序列可以为内生变量提供有价值的外部信息。因此，与先前确立的多变量或单变量预测不同，它们要么将所有变量等同对待，要么忽视外生信息，本文关注的是一种实际设置，即具有外生变量的时间序列预测。我们提出了一个新颖的框架TimeXer，利用外部信息增强内生变量的预测。通过巧妙设计的嵌入层，TimeXer使传统的Transformer架构具有重新

    arXiv:2402.19072v1 Announce Type: cross  Abstract: Recent studies have demonstrated remarkable performance in time series forecasting. However, due to the partially-observed nature of real-world applications, solely focusing on the target of interest, so-called endogenous variables, is usually insufficient to guarantee accurate forecasting. Notably, a system is often recorded into multiple variables, where the exogenous series can provide valuable external information for endogenous variables. Thus, unlike prior well-established multivariate or univariate forecasting that either treats all the variables equally or overlooks exogenous information, this paper focuses on a practical setting, which is time series forecasting with exogenous variables. We propose a novel framework, TimeXer, to utilize external information to enhance the forecasting of endogenous variables. With a deftly designed embedding layer, TimeXer empowers the canonical Transformer architecture with the ability to reco
    
[^332]: 针对特定数据集剖析的案例

    A Case for Dataset Specific Profiling

    [https://arxiv.org/abs/2208.03315](https://arxiv.org/abs/2208.03315)

    本文主张对数据集进行针对性的剖析，指出现有基于代表性数据集的基准测试方法会引入偏差、掩盖每个数据集的独特特征，从而导致次优模型被选用。

    

    数据驱动科学是一种新兴范式，科学发现依赖于在丰富的、特定学科的数据集上执行计算型AI模型。借助现代机器学习框架，任何人都可以开发和执行计算模型，从而揭示隐藏在数据中可用于科学应用的概念。对于重要且广泛使用的数据集而言，计算每一个可在该数据集上运行的计算模型的性能，在云资源方面的成本是难以承受的。实践中采用的基准测试方法使用代表性数据集来推断性能，而无需实际执行模型。虽然这种做法切实可行，但它将广泛的数据集剖析限制在少数几个数据集上，并引入了偏向适合代表性数据集的模型的偏差。因此，每个数据集的独特特征未被充分探索，并且仅基于泛化推断就选择了次优模型。

    arXiv:2208.03315v2 Announce Type: replace-cross  Abstract: Data-driven science is an emerging paradigm where scientific discoveries depend on the execution of computational AI models against rich, discipline-specific datasets. With modern machine learning frameworks, anyone can develop and execute computational models that reveal concepts hidden in the data that could enable scientific applications. For important and widely used datasets, computing the performance of every computational model that can run against a dataset is cost prohibitive in terms of cloud resources. Benchmarking approaches used in practice use representative datasets to infer performance without actually executing models. While practicable, these approaches limit extensive dataset profiling to a few datasets and introduce bias that favors models suited for representative datasets. As a result, each dataset's unique characteristics are left unexplored and subpar models are selected based on inference from generaliz
    
[^333]: 重尾噪声与协变量下鲁棒深度学习的统计保证

    Statistical guarantees for Robust deep learning under heavy-tailed noise and covariates

    [https://arxiv.org/abs/2009.06202](https://arxiv.org/abs/2009.06202)

    本文为重尾噪声和弱矩假设协变量条件下基于Lipschitz鲁棒损失训练的深度神经网络提供了严格的Oracle不等式统计保证，并明确刻画了估计—逼近（鲁棒性—效率）之间的权衡。

    

    鲁棒损失函数被广泛应用于深度学习流程中，以降低对离群点、重尾分布及其他形式数据损坏的敏感性。本文通过提供统计保证来支持这些经验性发现。我们针对在包括前馈神经网络在内的非凸函数类上使用Lipschitz损失进行经验风险最小化，推导出了Oracle不等式。我们的结果仅需要对协变量施加弱矩条件假设，同时在Oracle比较中与噪声分布无关。我们还通过使用Lipschitz代理损失进行训练来研究非Lipschitz的目标损失。所得到的界为原始目标风险提供了保证，并明确刻画了估计与逼近之间的权衡，这与经典的统计鲁棒性—效率观点相一致。该框架涵盖了Huber类型的方法，并可扩展到更一般的损失函数。在重尾损坏数据下的数值实验验证了理论结果。

    arXiv:2009.06202v2 Announce Type: replace-cross  Abstract: Robust loss functions are widely used in deep-learning pipelines to reduce sensitivity to outliers, heavy tails, and other forms of data corruption. In this paper, we support these empirical findings by providing statistical guarantees. We derive oracle inequalities for empirical risk minimization with Lipschitz losses over nonconvex function classes, including feedforward neural networks. Our results only require weak moment assumptions on the covariates, while remaining noise-agnostic in the oracle comparison. We also study non-Lipschitz target losses through training with Lipschitz surrogates. The resulting bounds provide guarantees for the original target risk and make explicit the estimation--approximation tradeoff, in accordance with the classical statistical robustness--efficiency perspective. The framework recovers Huber-type procedures and extends to more general losses. Numerical experiments under heavy-tailed corrupt
    
[^334]: 加速梯度时序差分学习

    Accelerated Gradient Temporal Difference Learning

    [https://arxiv.org/abs/1611.09328](https://arxiv.org/abs/1611.09328)

    本文提出了一族新的加速梯度时序差分（ATD）方法，在仅需最小二乘方法一小部分计算和存储的情况下实现相近的数据效率，同时显著降低参数敏感性并在期望更新中保持TD不动点。

    

    时序差分（TD）方法家族涵盖了一个范围，从计算上节省的线性方法（如TD(λ)）到数据高效的最小二乘方法。最小二乘方法通过直接计算TD解来充分利用可用数据，因此不需要调整通常高度敏感的学习率参数，但需要二次方级别的计算和存储开销。近期的算法发展产生了若干次二次复杂度的方法，这些方法使用最小二乘TD解的近似，但会引入偏差。在本文中，我们提出了一族新的加速梯度TD（ATD）方法，它们：（1）以极少的计算和存储开销提供与最小二乘方法类似的数据效率优势；（2）与线性TD方法相比显著降低了参数敏感性；（3）在期望更新中保持TD不动点。我们通过期望更新的收敛性证明来阐述这些主张。

    arXiv:1611.09328v3 Announce Type: replace  Abstract: The family of temporal difference (TD) methods span a spectrum from computationally frugal linear methods like TD($\LL$) to data efficient least squares methods. Least square methods make the best use of available data directly computing the TD solution and thus do not require tuning a typically highly sensitive learning rate parameter, but require quadratic computation and storage. Recent algorithmic developments have yielded several sub-quadratic methods that use an approximation to the least squares TD solution, but incur bias. In this paper, we propose a new family of accelerated gradient TD (ATD) methods that (1) provide similar data efficiency benefits to least-squares methods, at a fraction of the computation and storage (2) significantly reduce parameter sensitivity compared to linear TD methods, and (3) preserve the TD fixed point in the expected update. We illustrate these claims with a proof of convergence of the expected 
    

